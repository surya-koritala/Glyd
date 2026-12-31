//! Layer kinds as data (`docs/design/runtime.md` §3). A model description is a list of blocks; a block is a pre-norm, a body (a mixer
//! or a feed-forward), an optional post-norm and a residual rule. Every family-specific part is a kind with parameters, not a pipeline. A parallel block
//! (attention and the feed-forward on one normed input, both outputs added in one step) is two blocks, the mixer's of the rule `Residual::Parallel`.
//!
//! Weights are named by their role in the kind (`q`, `k`, `o`, `conv`, ...), not by the checkpoint's names; the description builder
//! (R3a) maps one to the other. Each kind's roles and shapes are listed on its type. A product role `x` may also be given as a
//! low-rank pair `x_a` [rank, in] and `x_b` [out, rank], applied as `x_b (x_a v)`.

/// Where a value is rounded to bf16 inside a kind, for references that hold bf16 tensors between operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Everything in f32.
    F32,
    /// The kind's result rounded once.
    Once,
    /// RMSNorm: the normed value rounded, then times the weight and rounded again (KimiRMSNorm, `research/kimi-k3.md` §2.1). Residual streams
    /// (`StreamsP`): transformers' bf16 tensors between operations, the collapse's norm so too.
    Twice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// x / sqrt(mean(x^2) + eps)
    Rms,
    /// (x - mean) / sqrt(var + eps), plus a bias (role `bias`) when the weight is `Plain`
    Layer,
    /// x / sqrt(sum(x^2) + eps)
    L2,
    /// No norm: the value itself (a branch that reads the residual as it is, as the per-layer input's does).
    Identity,
    /// The RMS norm (and its weight) times a low-rank sigmoid gate of the normed value (A.X-K2's `GatedRMSNorm`, Megatron's `GatedNormWrapper`): y =
    /// rms(x) w, then y sigmoid(`gate_up` silu(`gate_down` y)), the gate's products of no bias, a channel each. A block's norm (`norm_in` or `norm_out`)
    /// alone: its roles `{norm}_gate_down` [rank, dim] and `{norm}_gate_up` [dim, rank] beside the weight. Where the norm rounds (`Rounding::Twice`), as
    /// the release's bf16 module does: the normed value and its product by the weight, each product of the gate and its SiLU rounded to bf16, the sigmoid
    /// f32, and y times it rounded once.
    GatedRms,
}

impl NormKind {
    /// The refusal of a gated RMS norm (`NormKind::GatedRms`) by a lowering that does not run one: the CPU reference computes it, and the executor runs it
    /// before a block of a model of the latent attention on plain residuals (`dynamic::lower::latent_moe`, `Op::NormGate`).
    pub const GATED_NOT_RUN: &'static str = "an RMS norm times a low-rank sigmoid gate of the normed value, after a block or outside a model of the latent \
                                             attention on plain residuals, which the executor does not run yet";
}

/// How a norm's weight (role `w`, [dim]) scales the normed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormWeight {
    /// No weight (Gemma 4's v norm, Muse's q/k norm).
    None,
    /// y = norm(x) w
    Plain,
    /// y = norm(x) (1 + w): Qwen3.5/3.8, Muse's centred norm.
    PlusOne,
    /// y = norm(x (1 + w)): the weight scales the input (Muse's post-expert and post-feed-forward norms).
    InputPlusOne,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub kind: NormKind,
    pub weight: NormWeight,
    pub eps: f32,
    pub rounding: Rounding,
}

impl Norm {
    /// The refusal of a block's output times one plus a weight a channel before its add (a block's `norm_out` of `NormKind::Identity` with a weight: a
    /// layer scale): the CPU reference computes it, the executor's blocks add their outputs as they are or through a norm.
    pub const SCALE_OUT_NOT_RUN: &'static str = "a block's output times one plus a scale a channel before its add, which the executor does not run yet";

    pub const fn rms(eps: f32) -> Norm {
        Norm { kind: NormKind::Rms, weight: NormWeight::Plain, eps, rounding: Rounding::F32 }
    }
    pub const fn rms_plus_one(eps: f32) -> Norm {
        Norm { kind: NormKind::Rms, weight: NormWeight::PlusOne, eps, rounding: Rounding::F32 }
    }
    pub const fn rms_bare(eps: f32) -> Norm {
        Norm { kind: NormKind::Rms, weight: NormWeight::None, eps, rounding: Rounding::F32 }
    }
    /// No norm and no weight: the value as it is (the block after a parallel block's, `Residual::Parallel`).
    pub const fn identity() -> Norm {
        Norm { kind: NormKind::Identity, weight: NormWeight::None, eps: 0.0, rounding: Rounding::F32 }
    }
}

/// How the rotated dimensions are paired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// (i, i + dim/2): transformers' `rotate_half` (Llama, Qwen, Gemma, Muse).
    Half,
    /// (2i, 2i + 1): GPT-J, DeepSeek-V4's rotary.
    Interleaved,
}

/// Rotary scaling (transformers' `rope_type`).
#[derive(Clone, Debug, PartialEq)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f64,
    },
    DynamicNtk {
        factor: f64,
        max_positions: u32,
    },
    Yarn {
        factor: f64,
        original_max: u32,
        beta_fast: f64,
        beta_slow: f64,
        mscale: Option<f64>,
        mscale_all_dim: Option<f64>,
        attention_factor: Option<f64>,
        truncate: bool,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max: u32,
    },
    LongRope {
        short: Vec<f64>,
        long: Vec<f64>,
        original_max: u32,
        max_positions: u32,
        attention_factor: Option<f64>,
    },
}

impl RopeScaling {
    /// transformers' `rope_type` of the scaling ("default" for none).
    pub fn name(&self) -> &'static str {
        match self {
            RopeScaling::None => "default",
            RopeScaling::Linear { .. } => "linear",
            RopeScaling::DynamicNtk { .. } => "dynamic",
            RopeScaling::Yarn { .. } => "yarn",
            RopeScaling::Llama3 { .. } => "llama3",
            RopeScaling::LongRope { .. } => "longrope",
        }
    }
}

/// Rotary position embedding on the first `dim` dimensions of a head (the rest pass through).
///
/// `dim` is the rotated span; `freqs` of its `dim / 2` angles have a frequency (the rest are 0, which leaves their pairs as they are:
/// Gemma 4's proportional rope on global layers rotates the whole head with a quarter of the angles); the exponent's denominator is
/// `freq_dim` (`dim` for plain and partial rope, the head dim for proportional rope).
///
/// Its `Debug` text is part of a description's digest (`addfamily::digests`): `alternate` is said only where it is so.
#[derive(Clone, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub dim: usize,
    pub freqs: usize,
    pub freq_dim: usize,
    pub style: RopeStyle,
    pub scaling: RopeScaling,
    /// M-RoPE: the angles split into sections for temporal, height and width positions (Qwen3.8 vision); text positions use one. The sections
    /// interleave (`mrope_axis`): a config whose sections follow one another (no `mrope_interleaved`) is refused where its positions differ,
    /// with a vision tower.
    pub mrope: Option<[usize; 3]>,
    /// The sections of `mrope` laid as Ling 3 lays them (its `apply_video_rope`): the first sections[1] + sections[2] angles turn by the row and the
    /// column in turn (the row's first), the last sections[0] by the temporal position. False: interleaved in threes, as above.
    pub alternate: bool,
}

impl std::fmt::Debug for Rope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Rope");
        d.field("theta", &self.theta).field("dim", &self.dim).field("freqs", &self.freqs).field("freq_dim", &self.freq_dim);
        d.field("style", &self.style).field("scaling", &self.scaling).field("mrope", &self.mrope);
        if self.alternate {
            d.field("alternate", &self.alternate);
        }
        d.finish()
    }
}

impl Rope {
    /// The position an M-RoPE angle `i` turns by: 0 the temporal one, 1 the row's, 2 the column's. The sections interleave as transformers'
    /// `apply_interleaved_mrope` lays them (Qwen3-VL's, Qwen3.5's and Qwen 4's `mrope_interleaved`): angle i takes the row where i mod 3 is 1 and
    /// i < 3 sections[1], the column where i mod 3 is 2 and i < 3 sections[2], else the temporal position; or as `alternate` says. 0 for every angle of
    /// a rope with no sections.
    pub fn mrope_axis(&self, i: usize) -> usize {
        match self.mrope {
            Some([_, h, w]) if self.alternate => match i < h + w {
                true => 1 + i % 2,
                false => 0,
            },
            Some([_, h, _]) if i % 3 == 1 && i < 3 * h => 1,
            Some([_, _, w]) if i % 3 == 2 && i < 3 * w => 2,
            _ => 0,
        }
    }

    /// The transformers `rope_type` this rope is where it is not the plain rotary of its `dim` (frequencies over the rotated span, no scaling): "proportional" where the
    /// exponents' denominator is the head's, else the scaling's; None for the plain rotary (the one a layer kind's tables hold).
    pub fn not_plain(&self) -> Option<&'static str> {
        if self.freq_dim != self.dim {
            Some("proportional")
        } else if self.scaling != RopeScaling::None {
            Some(self.scaling.name())
        } else {
            None
        }
    }

    /// Plain rope over `dim` dimensions of each head (partial when `dim` is less than the head dim).
    pub fn plain(theta: f64, dim: usize) -> Rope {
        Rope { theta, dim, freqs: dim / 2, freq_dim: dim, style: RopeStyle::Half, scaling: RopeScaling::None, mrope: None, alternate: false }
    }
    /// transformers' `proportional` rope: the whole head rotates; `fraction` of its angles have a frequency, with exponents over the head dim.
    pub fn proportional(theta: f64, head_dim: usize, fraction: f64) -> Rope {
        Rope {
            theta,
            dim: head_dim,
            freqs: (fraction * head_dim as f64 / 2.0) as usize,
            freq_dim: head_dim,
            style: RopeStyle::Half,
            scaling: RopeScaling::None,
            mrope: None,
            alternate: false,
        }
    }
}

/// The activation of an output gate or a gated MLP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Sigmoid,
    Silu,
    GeluTanh,
    Gelu,
    /// x sigmoid(1.702 x), the GELU's first approximation (transformers' "quick_gelu": Step 5's vision tower's MLP).
    QuickGelu,
    Relu2,
    /// Kimi-K3's situ, a gated pair's act(g, u) = beta tanh(g / beta) sigmoid(g) linear tanh(u / linear); as a single activation, its
    /// gate factor.
    Situ {
        beta: f32,
        linear: f32,
    },
    /// The SwiGLU of gpt-oss, the gate's sigmoid sharpened and the up shifted: a gated pair's act(g, u) = g sigmoid(alpha g) (u + 1); as a single
    /// activation, its gate factor g sigmoid(alpha g) (alpha 1: SiLU). With an MLP's `Clamp::Gate(l)` the gate is min(g, l) and the up clamp(u, -l, l)
    /// before both, so the shifted up is within 1 - l and 1 + l (MiniMax M3's `hidden_act` "swigluoai" with `swiglu_alpha` and `swiglu_limit`).
    SwigluOai {
        alpha: f32,
    },
    /// The xIELU of Apertus (`hidden_act` "xielu"), an MLP's with no gate: x > 0, a_p x^2 + beta x; else (expm1(min(x, eps)) - x) a_n + beta x, with a_p =
    /// softplus(alpha_p) and a_n = beta + softplus(alpha_n). Its four numbers are learned a layer and stored beside the MLP's products: the MLP's roles
    /// `act_alpha_p`, `act_alpha_n` ([1]), `act_beta` and `act_eps` ([] or [1]), read as f32; the activation in f32 (llama.cpp's `op_xielu`; transformers'
    /// and vLLM's Python form computes it in the model's bf16).
    Xielu,
}

impl Act {
    /// The refusal of the forms of the gpt-oss SwiGLU no kernel has: the executor's activation runs it gated, its limit on the gate before the activation
    /// (`Clamp::Gate`) or none (kernels/moe.cu MOE_SILU_OAI: the experts', a shared expert's and a dense MLP's); the CPU reference computes the others too
    /// (`reference::gated`).
    pub const SWIGLU_OAI_NOT_RUN: &'static str =
        "the SwiGLU whose gate is g sigmoid(alpha g) and whose up is shifted by 1 (swigluoai) with no gate or with its limit on the activated gate, which the executor does not run yet";

    /// The refusal of the xIELU in a form neither the reference nor the executor takes: with a gate, biases or a limit (Apertus's MLP has none of them).
    pub const XIELU_NOT_RUN: &'static str = "the xIELU activation with a gate, biases or a limit, which the executor does not run yet";

    /// The name transformers' configs give the activation (`hidden_act`, `output_gate_type`).
    pub fn name(&self) -> &'static str {
        match self {
            Act::Sigmoid => "sigmoid",
            Act::Silu => "silu",
            Act::GeluTanh => "gelu_pytorch_tanh",
            Act::Gelu => "gelu",
            Act::QuickGelu => "quick_gelu",
            Act::Relu2 => "relu2",
            Act::Situ { .. } => "situ",
            Act::SwigluOai { .. } => "swigluoai",
            Act::Xielu => "xielu",
        }
    }
}

/// Where an attention output gate's values come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateFrom {
    /// Its own product, role `g` [heads * v_head_dim, hidden] (Muse, Kimi-K3's MLA).
    Own,
    /// Its own product plus a bias a head, roles `g` [heads * v_head_dim, hidden] and `g_head_bias` [heads]: each channel of head h's output times the
    /// activation of its value plus the head's bias (Beam's `self_attn.gate_proj` and `gate_bias`), the sum rounded where the attention rounds.
    OwnBias,
    /// Interleaved with the queries in `q`: per head, head_dim query rows then head_dim gate rows (Qwen3.5/3.8 `q_proj`). On a latent attention, in
    /// the queries' product of the query latent, `q_b` [heads (nope + rope_dim + v_dim), its input]: per head, the head's nope + rope_dim query rows then
    /// its v_dim gate rows, a value a channel of the head's output (A.X-K2's fused `q_gate_proj`); the gate's activation in f32 and its product with the
    /// output rounded once, where the model's tensors are bf16.
    InQuery,
    /// Its own product of one value a head, role `g` [heads, hidden]: every channel of a head's output times the head's one gate (LFM's
    /// `self_attn.gate_proj` on plain attention, Ling's `attention.g_proj` on the latent attention: its "head_wise" gate).
    Head,
    /// Its own product of the attention's normed query latent (the low rank the queries are made from), not of the block's input, role `g` (ERNIE's
    /// `self_attn.gate_proj`). On a latent attention [heads v_dim, q_lora]: each channel of the heads' outputs times the activation of its value,
    /// before the output product. On a compressed attention [o_groups o_lora, q_lora]: the grouped low-rank output (after `o_a`) times it, before
    /// `o_b`. An attention with no query latent has no such gate.
    Latent,
}

impl GateFrom {
    /// The refusal of an output gate from the query latent: the CPU reference computes it, the executor's gates are products of the block's input.
    pub const LATENT_NOT_RUN: &'static str = "an attention's output gate from the query latent, which the executor does not run yet";
}

/// The refusal of an attention whose heads' outputs are mixed with each other in a low rank (`Comp::head_mix`, `Mla::head_mix`): the CPU reference computes
/// it, the executor's attentions hand each head's output on as it is.
pub const HEAD_MIX_NOT_RUN: &str = "the low-rank mix of an attention's heads' outputs, which the executor does not run yet";

/// An attention output gate: `o = norm(o_head) * act(gate)` per head before the output product.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutGate {
    pub act: Act,
    pub from: GateFrom,
    /// A per-head norm of the output before the gate (Muse: weightless RMS).
    pub norm: Option<Norm>,
}

/// A sparse-attention indexer: per query, a score sum_h w_h relu(q_h . k) of each past key (one key a token, a pooled key a block of
/// `block` tokens, or a compressed entry), the best kept. Ibis's block indexer, GLM's pooled-key indexer and DeepSeek-V4's
/// compressed-entry indexer are this kind with parameters. In `Ref`: a latent attention's (`reference::mla`, GLM-5.3-Flash),
/// DeepSeek-V4's (`reference::comp`), and on a GQA attention (`reference::attention`) Ibis's (`IndexForm::Mean`) and MiniMax M3's, whose score is not
/// this sum: each index head keeps blocks of its own by the best dot product in each (`IndexForm::Max`). Hunyuan's compressed indexer is the form
/// `IndexForm::Grouped` on a latent attention.
#[derive(Clone, PartialEq)]
pub struct Indexer {
    pub heads: usize,
    pub head_dim: usize,
    /// What a query keeps. A latent attention: `top_k` tokens, as the `top_k / block` best complete pools of `block` tokens and the tokens
    /// of the incomplete last pool (GLM-5.3-Flash's `index_topk`; `block` 1: the best `top_k` tokens; Ibis's `indexer_budget` in pools of
    /// `indexer_compress_ratio`). DeepSeek-V4: `top_k` compressed entries (`block` is its ratio). The block-max form: the `top_k / block` best blocks of
    /// `block` positions, the query's own among them (MiniMax M3's `sparse_topk_blocks` blocks of `sparse_block_size`).
    pub top_k: usize,
    /// Tokens a pooled key covers (GLM-5.3-Flash's `index_kpool`; 1: a key per token).
    pub block: usize,
    /// The layer reuses the previous indexer layer's choice and has no indexer weights (GLM's `indexer_types` "shared").
    pub shared: bool,
    pub form: IndexForm,
    /// The gated form's rotary: the first `rope` channels of each query head and of each token's key rotated to their positions by the attention's rotary
    /// (the full-size GLM's indexer, its `qk_rope_head_dim`); 0: none (GLM-5.3-Flash, Kimi-K3.1). A compressed attention's indexer (DeepSeek-V4's, V4.1's) says 0
    /// here and is turned all the same: its queries and its entries' keys by the layer's own rotary, on its trailing channels. The mean form's
    /// queries and pools are rotated as `IndexForm::Mean` says, whatever this is. The grouped form's: the TRAILING `rope` channels of each query head and
    /// of each group's key (`IndexForm::Grouped`).
    pub rope: usize,
    /// How the indexer's own rotary pairs its `rope` channels where that is not the attention's pairing (the same frequencies and positions): ERNIE's
    /// latent attention turns interleaved pairs and its indexer halves, (i, i + rope / 2). None: as the attention's rotary.
    pub rope_style: Option<RopeStyle>,
    /// The gated form's queries from the block's input and not from the attention's query latent: the input through this norm (roles `indexer_q_norm`
    /// [hidden], and a LayerNorm's bias `indexer_q_norm_bias`), then `indexer_wq_b` [heads head_dim, hidden] (Mistral Large's, whose attention has no query
    /// latent). None: the query latent's (GLM's, Kimi's).
    pub q_in: Option<Norm>,
    /// The gated form's queries scaled by their position before their rotary: head h's values times `indexer_scale_s`[h] ln(pos + 1) + `indexer_scale_b`[h]
    /// (roles [heads]; pos the query's position, the first token's 0), as `Mla::pos_scale` scales the attention's (Mistral Large's).
    pub pos_scale: bool,
    /// The gated form's rotary on the TRAILING `rope` channels of each query head and of each token's key, where it is otherwise on the first (Hy4's
    /// first release: transformers' `HYV4Indexer`, "the later portion instead of the first").
    pub rope_tail: bool,
    /// Another reader's epsilon of the key's norm where the family's readers differ on it (`IndexForm::Gated`'s `key` holds transformers'; Hy4's first
    /// release: transformers norms a key at `rms_norm_eps`, vLLM at 1e-6). The two read the same wherever the indexer keeps every key, which is the
    /// first `top_k` positions of a sequence; past them the keys' norms, so the scores and the picks, are a reader's own, and the CPU reference refuses
    /// the position in these words (`Indexer::KEY_EPS_APART`). None: the readers agree (the config's epsilon is the other's too).
    pub key_eps_other: Option<f32>,
}

impl Indexer {
    /// The norms of its queries and keys, whichever its form has.
    fn norms_mut(&mut self) -> Vec<&mut Norm> {
        let of = match &mut self.form {
            IndexForm::Gated { key } => vec![key],
            IndexForm::Mean { norm } | IndexForm::Max { norm, .. } => vec![norm],
            IndexForm::Grouped { key, pool } => vec![key, pool],
            IndexForm::Regions { query, key } => vec![query, key],
            IndexForm::Dash(d) => vec![&mut d.norm],
        };
        of.into_iter().chain(self.q_in.as_mut()).collect()
    }

    /// The positions of a sequence within which an indexer of the regions form (`IndexForm::Regions`) keeps every key, so that its attention is the
    /// attention over every key: `top_k + block`, from the kind's own rule. The query at position p is in region p / block, the regions closed before
    /// it number p / block, and it keeps every one of them while they number no more than the `top_k / block` it keeps, with its own region whatever
    /// that scores: every key at or before p where p / block <= top_k / block, which is p < (top_k / block + 1) block. At the next position one
    /// closed region more than it keeps is before the query, and a region is left out. None for any other form, and for one that keeps no whole
    /// region. `reference::attention`'s test holds the reference's own choices to it on both sides.
    pub fn regions_whole(&self) -> Option<usize> {
        match self.form {
            IndexForm::Regions { .. } if self.block > 0 && self.top_k >= self.block && self.top_k % self.block == 0 => Some(self.top_k + self.block),
            _ => None,
        }
    }

    /// The positions of a sequence within which an indexer whose key norm's epsilon the family's readers differ on (`key_eps_other`) keeps every key,
    /// so that the readers are one model: a query with `n` keys at or before it keeps them all while their complete pools, n / block, number no more
    /// than the `top_k / block` it keeps (`reference::mla::picks`), which is n < (top_k / block + 1) block. None where the readers agree.
    pub fn eps_whole(&self) -> Option<usize> {
        let b = self.block.max(1);
        self.key_eps_other.map(|_| (self.top_k / b + 1) * b - 1)
    }

    /// The refusal of a gated indexer whose rotary turns the trailing channels of its queries and keys (`Indexer::rope_tail`, Hy4's first release) by a
    /// lowering that does not run one: the CPU reference computes it, and the executor runs it in a model of the latent attention on streams that do
    /// not mix (`dynamic::lower::latent_streams`: the rotary at the channels' offset, `MlaRot::tail`).
    pub const ROPE_TAIL_NOT_RUN: &'static str = "an indexer of a key a token whose rotary turns the trailing channels of its queries and keys, outside a \
                                                 model of the latent attention on streams that do not mix, which the executor does not run yet";
    /// The refusal of a position past those where an indexer whose key norm's epsilon its readers differ on keeps every key (`Indexer::key_eps_other`).
    pub const KEY_EPS_APART: &'static str = "past the positions where the indexer keeps every key, the family's readers norm its keys at two epsilons \
                                             (transformers at rms_norm_eps, vLLM at 1e-6) and their picks are not one model's";
    /// The refusal of an indexer whose rotary pairs its channels otherwise than its attention's: the CPU reference computes it, the executor turns the
    /// indexer's channels by the attention's table.
    pub const ROPE_STYLE_NOT_RUN: &'static str = "an indexer's rotary of another pairing than its attention's, which the executor does not run yet";
    /// The refusal of an indexer of the grouped form (`IndexForm::Grouped`) beside an attention or a compressed attention, or shared by a later layer: the
    /// CPU reference computes it, the executor runs it as a latent attention's own (`dynamic::mla::IdxGroups`).
    pub const GROUPED_NOT_RUN: &'static str =
        "an indexer whose closed groups of tokens are each one key pooled from the tokens' normed keys, beside an attention that is not a latent attention \
         or shared, which the executor does not run yet";
    /// The refusal of an indexer of the regions form (`IndexForm::Regions`, Step5's sparse attention) by every lowering but the dense one, and by the
    /// dense one for a layer its kernels do not take (a window or sinks beside the indexer, another layer's keys, a rotary whose frequencies a scaling
    /// changes, heads that are no multiple of 32). The dense lowering runs the kind at any length (`dynamic::lower::dense`: `Op::IdxRegions`, the
    /// index queries normed and turned, each token's key by its LayerNorm and its gate into a ring, a closed region's summary into another,
    /// kernels/qwen4x.cu `qx_rg_prep` and `qx_rg_sum`; `Op::IdxPick` of `IdxKeys::Regions`, `qx_rg_pick`, a mask of the regions a key-value head
    /// keeps; and the attention that reads the masks, `AttnOp::kept`, kernels/attn.cu), in fp32 from the index product's bf16 values, held to the
    /// CPU reference (`reference::attention::region_choices`) on its own choices. The masks are the warp kernels' alone, as the block-max
    /// indexer's: a ring of 12-bit pages is not one of such a layer's, and a pass that verifies a draft's rows refuses a model with one.
    pub const REGIONS_NOT_RUN: &'static str = "an indexer over closed regions of positions (a region's summary its keys weighed a channel by the softmax \
                                               of their gates, each key-value head's index heads keeping the best regions by their weighted scores and \
                                               the query's own), outside the dense lowering of an attention over every key of its own, which the \
                                               executor does not run yet";
}

/// The derived form, with `form` said only where it is not the gated form with LayerNorm-ed keys (`IndexForm::LAYER_KEYS`), `rope` only where it
/// rotates, `rope_style` only where it is its own, `q_in` only where the queries are the block's input's and `pos_scale` only where they are scaled:
/// those indexers' descriptions read as they did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Indexer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Indexer");
        s.field("heads", &self.heads).field("head_dim", &self.head_dim).field("top_k", &self.top_k).field("block", &self.block).field("shared", &self.shared);
        if self.form != IndexForm::LAYER_KEYS {
            s.field("form", &self.form);
        }
        if self.rope != 0 {
            s.field("rope", &self.rope);
        }
        if let Some(st) = &self.rope_style {
            s.field("rope_style", st);
        }
        if let Some(n) = &self.q_in {
            s.field("q_in", n);
        }
        if self.pos_scale {
            s.field("pos_scale", &self.pos_scale);
        }
        if self.rope_tail {
            s.field("rope_tail", &self.rope_tail);
        }
        if let Some(e) = &self.key_eps_other {
            s.field("key_eps_other", e);
        }
        s.finish()
    }
}

/// How an indexer makes its queries, its pooled keys and its scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IndexForm {
    /// Queries and a key a token from their own products, each token's key normed by `key` (role `indexer_k_norm`, and with a LayerNorm its
    /// bias `indexer_k_norm_bias`); a pool's key the softmax(gate + ape)-weighted sum of its tokens' keys; the heads' scores weighed by a learned
    /// product of the block's input. The key's norm: a LayerNorm at 1e-6 (GLM-5.3-Flash and the full-size GLM: `LAYER_KEYS`), an RMS norm at the
    /// model's eps (Kimi-K3.1's `dsa_config.index_k_norm_type` rmsnorm, its LayerNorm otherwise; DeepSeek-V4's compressed entries, normed by
    /// their compressor's `idx_norm`).
    Gated { key: Norm },
    /// Ibis's Qwen Sparse Attention (Qwen3.8-Flash-Next): the `heads` queries and ONE key from one product of the block's input (role
    /// `index_qk` [(heads + 1) head_dim, hidden]); each query head normed by `norm` (role `index_q_norm` [head_dim]) and rotated as the
    /// attention's queries (its rope, on the first `dim` channels of the head); the raw keys cached, a pool's key the mean of its tokens'
    /// raw keys, normed by `norm` (role `index_k_norm`) and rotated at the pool's first position; a pool's score sum_h relu(q_h . k) /
    /// sqrt(head_dim), the heads unweighted.
    Mean { norm: Norm },
    /// Hunyuan's compressed indexer, on a latent attention. A key a token from its own product of the block's input (`indexer_wk`), normed by `key`
    /// (role `indexer_k_norm`) and not turned. Each closed group of `block` tokens (tokens g block .. (g + 1) block of the sequence) is one key: the
    /// softmax over the group's tokens, a channel at a time, of `indexer_pool_gate` of the token's normed key plus `indexer_pool_ape` [block,
    /// head_dim] weighs `indexer_pool_value` of it (both [head_dim, head_dim]: products of the key, not of the block's input); the sum normed by
    /// `pool` (role `indexer_pool_norm`), and its TRAILING `Indexer::rope` channels turned to the group's first token's position by the attention's
    /// rotary. The queries are a product of the attention's query latent (`indexer_wq_b`), each head's trailing `rope` channels turned to the query's
    /// position. A group's score is sum_h w_h relu(q_h . key), w the weights' product of the block's input (`indexer_weights`) times heads^-0.5
    /// head_dim^-0.5. A query scores the groups closed before its own (g < its index / block), keeps the best `top_k / block` - 1 of them whole and,
    /// whatever they score, every token of its own group up to itself, full or not: `top_k` tokens at most. A group's key is made once, when its last
    /// token arrives.
    ///
    /// This is the f32 form. The family's readers round each token's key, each group's key (after its norm, and again after its rotary) and each
    /// query (after its rotary) to bf16, then turn every key and query by an orthonormal Hadamard transform and quantize it to FP8 with a
    /// power-of-two scale a vector before they score; and they leave the turned channels de-interleaved, the same order in keys and queries, which
    /// moves no score.
    Grouped { key: Norm, pool: Norm },
    /// MiniMax M3's sparse attention: the `heads` queries from one product of the block's input (role `index_q` [heads head_dim, hidden]) and ONE key a
    /// token from another (`index_k` [head_dim, hidden]); each query head normed by `norm` (role `index_q_norm` [head_dim]) and the key by `norm` (role
    /// `index_k_norm`), each rotated at its own token's position by the attention's rope (on the first `dim` channels of the head); a token's normed and
    /// rotated key is what the cache holds. Blocks are of `block` POSITIONS (a token at position p is in block p / block, whatever the cache holds before
    /// it), the last one incomplete as often as not. Index head h scores a block by the largest q_h . k among the block's tokens at or before the query
    /// (no relu, no factor, no sum over the heads), keeps the query's own block and the `local` - 1 before it whatever they score, and with them the best
    /// up to `top_k / block` blocks in all. Each index head chooses for one KV head (`heads` is the attention's `kv_heads`): the query heads of KV head h
    /// attend to the tokens of the blocks index head h kept, and to no other. While the blocks number no more than `top_k / block`, every token is
    /// attended to. The indexer has no values and adds nothing to the output. Equal scores keep the earlier block.
    ///
    /// On the executor: `dynamic::lower::dense`'s sparse attention (kernels/qwen4x.cu `qx_ix_max`, a mask of the blocks an index head keeps, which the
    /// attention kind's warp kernels read).
    Max { norm: Norm, local: usize },
    /// Unlimited OCR's DASH sparse attention (its second release's `sparse_attention_config`): a router of one head beside the attention (`Dash`).
    Dash(Dash),
    /// Step5's sparse attention (its full layers' `sparse_config`, `csa_block_compress`), as the family's release computes it (the `inference/kernel.py`
    /// of its repository, whose roundings are the model's: "part of the semantics and not an optimization we can decline"). On a GQA attention, a
    /// choice a key-value head.
    ///
    /// Four products of the block's normed input, the one the attention's queries read: the `heads` index queries (role `index_q` [heads head_dim,
    /// hidden]), ONE key a token (`index_k` [head_dim, hidden]), a gate a channel of that key (`index_z` [head_dim, hidden]) and a weight an index head
    /// (`index_w` [heads, hidden]). Each query head is normed by `query` (role `index_q_norm` [head_dim]) and the key by `key` (roles `index_k_norm`
    /// and, a LayerNorm's bias, `index_k_norm_bias`; its variance the mean square less the mean's square); then the first `Indexer::rope` channels of
    /// each are turned at the token's own position, in pairs (i, i + rope / 2), by a rotary of the attention's theta and scaling whose span is those
    /// channels alone (angle i's frequency theta^(-2i / rope)): the indexer's own table, not the attention's. The gate is the product as it is. The
    /// cache holds each token's turned key and its gate.
    ///
    /// Regions are of `Indexer::block` POSITIONS (position p is in region p / block). A region is closed once the token at its last position is there, and
    /// its summary is then, a channel at a time, the sum of its tokens' keys weighed by the softmax over those tokens of their gates' values in that
    /// channel. The index heads are in as many groups as the attention has key-value heads, `heads / kv_heads` each, in order: group g's heads choose
    /// for key-value head g. For the query at position p, of region o = p / block, group g scores each closed region before its own (r < o) by
    /// sum_h w_h relu(q_h . summary_r) over its heads, w_h the head's value of `index_w` times (heads / kv_heads)^-0.5; it keeps the `top_k / block`
    /// best of them (every one while they number no more; equal scores keep the earlier region) and, whatever it would score, its own region. The query
    /// heads of key-value head g attend to the tokens at or before p of the regions group g kept, and to no other. The indexer has no values and adds
    /// nothing to the output.
    ///
    /// What is rounded, in the release's order, whatever the attention's own rounding:
    /// - bf16: the four products; the norms' weights and bias; each normed value; the rotary's cos and sin; each turned value (from the rounded normed
    ///   values and the rounded table, its two products and their sum f32). So a token's key and gate are bf16, and so are a query and a weight.
    /// - A region's summary: f32 from the bf16 keys and gates (every gate less the region's largest gate of any channel, the weights' sum held to 1e-20
    ///   at least, a channel with no weight left 0), rounded to bf16 and that bf16 to FP8 (E4M3, no scale). The two roundings are not one: the bf16
    ///   can land on a point halfway between two E4M3 values that the f32 was to one side of. A summary is held as that E4M3 value.
    /// - A query: its bf16 to E4M3, when it is scored.
    /// - f32, never rounded: a score (the products of E4M3 values and their sum over the channels, the relu, the weight times
    ///   (heads / kv_heads)^-0.5, the sum over a group's heads in the heads' order) and the comparison of scores.
    ///
    /// To E4M3 is to the nearest value of the format, a tie to the one whose last fraction bit is 0; one of 2^-10 or less in size is 0 (the values
    /// below 2^-6 are 2^-9 apart), and the sign is kept (`glyd_gpu::fp8::to_e4m3`). Past the format's range the release's file does not say: it
    /// holds neither cast to 448, and says of another FP8 cast of its own, which it does hold, that a value just above 448 "would otherwise wrap to
    /// NaN" (the GPU's conversion that Triton 3.8 compiles a summary's cast to saturates). Here a size of 448 or more is 448. A normed value is
    /// not of that size unless a norm's weight is near thirty or more (a head of 256 normed is 16 at most before its weight).
    ///
    /// Not the release's own: the order of an f32 sum where its file leaves it to its compiler (a region's tokens, a score's channels: here in
    /// order; a score's products of E4M3 values are mostly exact in f32, and then no order matters), and whether a product and a sum are fused.
    /// vLLM's readers of the family round at the same points and sum a group's heads in four chains, which is theirs and not the release's.
    ///
    /// The CPU reference computes it (`reference::attention::region_choices`). On the executor the dense lowering runs it (`dynamic::picked`:
    /// `Op::IdxRegions`, `IdxKeys::Regions`, the attention over the pick's masks); no other lowering does (`Indexer::REGIONS_NOT_RUN`).
    Regions { query: Norm, key: Norm },
}

/// DASH sparse attention's router (Unlimited OCR's second release), as the family's two readers compute it (vLLM's `dash_attention`, SGLang's
/// `unlimited_ocr_v2` backend). The indexer has one head of `head_dim`, the attention's head width.
///
/// A token's router query and key are two products of the block's normed input (roles `index_q`, `index_k` [head_dim, hidden]), each normed by `norm`
/// (an RMS norm times one plus its weight: roles `index_q_norm`, `index_k_norm` [head_dim]), held to +-1e4, and turned at the token's own position by
/// the attention's rotary; the cache holds each token's turned key. A learned vector weighs a block's keys (role `index_cls` [head_dim]).
///
/// Blocks are of `Indexer::block` POSITIONS (position p is in block p / block). A block's summary is the weighted mean of its keys, the weights the
/// softmax over those keys of (key . index_cls) / sqrt(head_dim) held to +-1e4. For the query at position p, the LOCAL window is the last
/// `local` x block positions, p among them; a block b is REMOTE where b <= p / block - `local` (so every key of it is at or before p). The query scores
/// each remote block (query . summary) / sqrt(head_dim), held to +-1e4, times `scale` / sqrt(head_dim). Of the remote blocks the `top_m` of the best
/// scores are kept (equal scores: the earlier), x their scores: z = (x - max x) / 2, their prior the 1.5-entmax of them, max(z - tau, 0)^2 with tau the
/// threshold at which the priors sum to 1 (by the sorted values' running mean and mean square, in f32). The best `Indexer::top_k / block` of them by
/// score are the blocks the query reads, each with a bias (ln max(prior, `floor`) - the mean of those logs over the blocks read) / `sigma`: a block of
/// prior 0 is read all the same, at the floor.
///
/// The attention is then ONE softmax a head over: the keys of the blocks read that are at positions <= p - `local` x block, each score plus its block's
/// bias, and the keys of the local window, with none (a key of a block read that is in the window is the window's). Nothing else is attended to. While
/// p / block < `local` there is no remote block and this is the attention over every key.
///
/// With the attention's window that keeps the prompt (`Attn::prompt_kept`, its window the local one: the family's output window, vLLM's `rswa_window`),
/// the keys a token the model writes left behind its window are no remote keys: a block is remote only where it holds a key of the prompt (b x block <
/// P, the prompt's length), its summary is of its prompt's keys alone, and its keys from P on are read by no query but through a local window.
///
/// Where the two readers differ, this is: the entmax over the `top_m` best blocks (vLLM's, which says the release's own code does so; SGLang's is over
/// every candidate block, the same priors while no more than `top_m` take part); only the prompt's keys remote (vLLM's default, the window the
/// release's `_ring_window` and `sliding_window_size` say; SGLang's reads written keys remotely too, which is this kind with no window); the router's
/// normed values held to +-1e4 (vLLM's; SGLang's norm has no clamp); the entmax's threshold by the sorted running sums in f32 (vLLM's; SGLang's a
/// bisection).
///
/// ROUNDING, as vLLM's reader states it (SGLang's rounds at the same three points, its norm with no clamp); the model's dtype is bf16, and the
/// rounding is the router's own, whatever the attention's (`Attn::rounding`):
///  - the two products are bf16 values (a linear layer of the model on its bf16 input);
///  - the norm is f32 on those values (the mean square plus eps, its reciprocal root, the value held to +-1e4, times one plus the weight read as it is
///    stored, held to +-1e4 again), and the normed value is rounded to bf16;
///  - the rotary is bf16 arithmetic on the normed values: the angle and its cos and sin f32, the cos and sin rounded to bf16, each product of a
///    value and a cos or sin rounded to bf16, and the sum of the two rounded to bf16. The cache holds that bf16 key, and the query is that bf16 row;
///  - everything after is f32 and rounded nowhere: the keys' products with the learned vector (read as it is stored) and their clamp, the softmax
///    weights and a block's summary; a query's score of a summary, its clamp and the layer's scale; the entmax (the sorted values' running sums, the
///    threshold, the priors); the floor, the logs, their mean and the biases, which the attention's scores take in f32.
/// A block whose score lies at the edge of the entmax's support has a prior near 0, and its bias, a log of it, is as steep in the score as one over
/// the prior's root: there a rounding of a bf16 value's size in a query or a key is tens of times that in the bias. So the points above are the
/// kind's, and the CPU reference and the GPU's kernels round at each of them and at no other.
///
/// PAGES. The readers' rotary has two axes: of a head's `head_dim / 2` pairs the first turn by the token's position within its page and the last
/// `pages.pairs` by its page (theta `pages.theta`, the page folded modulo `pages.modulo` where that is not 0), a page being an image the prompt holds
/// after a `<PAGE>` marker; and where `image_only`, a query's remote blocks are those that hold an image token of the query's own page where any does.
/// A prompt of text alone has no page: every token is in page 0 and its position within it is its position in the sequence (SGLang's reader, which
/// says so and warns that such coordinates are not the training's; vLLM's refuses such a prompt), so the page pairs do not turn (the attention's
/// `Rope` gives them no frequency) and every remote block is a candidate. That is the whole of what the CPU reference computes. A prompt with images,
/// beside a tower whose images are pages (`ImagePositions::Pages`), is the executor's alone: each token's place, page and the image tokens of the page it
/// reads are the sequence's walk's (`vision::walk`), the kernels turn both axes by them and route by the blocks of those tokens.
///
/// On the executor the dense lowering runs it (`dynamic::picked`: `Op::IdxDash`, `IdxKeys::Dash`, the attention over the pick's masks and biases,
/// `AttnOp::dash`); no other lowering does (`Dash::NOT_RUN`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dash {
    /// The router's norm of its queries and keys (roles `index_q_norm`, `index_k_norm`).
    pub norm: Norm,
    /// The local window, in blocks (`sparse_local_block`).
    pub local: usize,
    /// The remote blocks the 1.5-entmax is over, the best by score (the readers' inference top-M, 16).
    pub top_m: usize,
    /// The scores' scale before the entmax, over sqrt(head_dim) (`dash_scale_per_layer`, the layer's).
    pub scale: f32,
    /// The least prior a block read is biased by (`dash_floor_per_layer`, the layer's).
    pub floor: f32,
    /// The divisor of the centred log priors (`dash_sigma`).
    pub sigma: f32,
    /// The rotary's page axis.
    pub pages: PageAxis,
    /// A query's remote blocks are those holding an image token of its page, where any does (`dash_image_only` with `image_bucket_constraint`).
    pub image_only: bool,
}

/// The page axis of DASH's rotary (`Dash`): the last `pairs` pairs of a head turn by the token's page at `theta`, the page modulo `modulo` (0: as it is).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageAxis {
    pub pairs: usize,
    pub theta: f64,
    pub modulo: usize,
}

impl Dash {
    /// The refusal of DASH sparse attention by every lowering but the dense one, and by the dense one for a layer its kernels do not take (a router
    /// that is not one head a head wide, blocks of positions that neither divide a page's 16 nor are a multiple of them, a window that is not the
    /// local one keeping the prompt, sinks, relative logits or a soft-cap beside it, a rotary with a scaling, a vision tower). The dense lowering runs
    /// the kind for a prompt of text (`dynamic::lower::dense`: `Op::IdxDash`, the router's query and each token's key normed, held to the clamp and
    /// turned, a block's summary into a ring, kernels/qwen4x.cu `qx_ds_prep` and `qx_ds_sum`; `Op::IdxPick` of `IdxKeys::Dash`, `qx_ds_pick`, the
    /// blocks read by the entmax of the best scores, a mask of the keys a row reads and a bias a block; and the attention that reads them,
    /// `AttnOp::dash`, kernels/attn.cu `AttnArgs::pbias`), rounded at the kind's three points and fp32 after them, held to the CPU reference
    /// (`reference::attention::dash_picks`) on its own choices. The masks and the biases are the warp kernels' alone: no ring of 12-bit pages, and
    /// under the window that keeps the prompt the pick is told each sequence's prompt length, so no graph is captured, no draft model runs beside it
    /// and it runs on one GPU. The page coordinates of a prompt with images are the vision towers' work: an image is refused.
    pub const NOT_RUN: &'static str = "DASH sparse attention (a router that reads the best remote blocks of keys by the 1.5-entmax of their summaries' \
                                       scores, each with a bias of its log prior, beside a local window), outside the dense lowering of a prompt of \
                                       text, which the executor does not run yet";
}

impl IndexForm {
    /// The gated form whose keys are LayerNorm-ed with a bias at 1e-6 (GLM-5.3-Flash's and the full-size GLM's).
    pub const LAYER_KEYS: IndexForm = IndexForm::Gated { key: Norm { kind: NormKind::Layer, weight: NormWeight::Plain, eps: 1e-6, rounding: Rounding::F32 } };
}

/// Where an attention rounds to bf16 inside: the arithmetic of the implementation a family's engine follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnRounding {
    /// Everything in f32 (transformers in float32: the fixtures of `tests/runtime`, `ModelDesc::f32_arithmetic`). No builder names it: no family's
    /// release is served in f32.
    F32,
    /// `F32`, but the keys and values kept bf16, each rounded once as the cache takes it (the normed and rotated key, the value): the Metal backend's
    /// (`ModelDesc::f32_over_bf16_keys`). No builder names it either.
    Kept,
    /// FlashAttention's: each product's output, the normed and rotated queries and keys and the values bf16 (as a bf16 cache holds them),
    /// the scores and their softmax f32, the probabilities rounded to bf16 before they weigh the values, the output rounded, and again after
    /// its norm and its gate; a rotary's cos and sin f32. The families with no rotary name it (Inkling, Inkling 2, the Nemotron-H layout): with
    /// none it is `FlashTable`'s function.
    Flash,
    /// `Flash` with the rotary's cos and sin bf16 values, as the family's readers in bf16 hold them (transformers' `cos.to(dtype)`, vLLM's and
    /// SGLang's `cos_sin_cache` in the activations' type) and as the executor's table does: each product and their sum f32, the turned query or
    /// key rounded once. Every family with a rotary whose readers run FlashAttention or SDPA in bf16 names it: Granite's release was the first
    /// held to it on its own tensors (the f32 function put five of its attention blocks past the layer check's bound), and a builder that names
    /// less than its readers round hides a release's real fault behind the rounding's difference.
    FlashTable,
    /// transformers' eager attention in bf16: as `Flash`, the rope in bf16 arithmetic (cos and sin bf16, each product and their sum
    /// rounded), and each score the bf16 of its dot product, times the scale and rounded again (and so through a soft-cap). No builder names it: a class
    /// that has a scaled-dot-product attention takes that one unless it is told otherwise, and a score of tens is a sixteenth to an eighth from the next bf16.
    Eager,
    /// transformers in bf16 around an attention whose scores and softmax are f32 (SDPA): the queries times the scale before the rope,
    /// rounded; the rope in bf16 arithmetic; the probabilities f32; the output rounded, its norm rounded, the gate's activation rounded and
    /// its product rounded (Muse Spark; Gemma 4, whose scale is 1).
    Sdpa,
}

/// MHA, GQA, MQA attention.
///
/// Roles: `q` [heads * head_dim (x2 with an `InQuery` gate), hidden], `k` [kv_heads * head_dim, hidden], `v` [kv_heads * v_head_dim,
/// hidden] (absent with `k_eq_v`), `o` [hidden, heads * v_head_dim]; `q_bias`, `k_bias`, `v_bias` with `bias` (and `o_bias` [hidden] where the family's class puts one on the output product too); `q_norm`, `k_norm`
/// [head_dim] where those norms have a weight; `g` with an `Own` gate ([heads, hidden] with a `Head` one); `sinks` [heads] with `sinks`. With
/// `kv_from` no `k`, `v`, `k_norm`. With an `OwnBias` gate, `g` and `g_head_bias` [heads] (not `g_bias`, which is a bias a row of the product `g`). With `v_res`,
/// `v_res` [1].
#[derive(Clone, PartialEq)]
pub struct Attn {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    /// Sliding window: a query at position p attends to positions p - window + 1 ..= p.
    pub window: Option<usize>,
    /// A learned logit per head that takes part in the softmax and attends to nothing (gpt-oss, DeepSeek-V4).
    pub sinks: bool,
    /// None: no position embedding (NoPE).
    pub rope: Option<Rope>,
    pub q_norm: Option<Norm>,
    pub k_norm: Option<Norm>,
    pub v_norm: Option<Norm>,
    pub gate: Option<OutGate>,
    /// Scores soft-capped as cap * tanh(s / cap).
    pub softcap: Option<f32>,
    pub bias: bool,
    /// The scores' factor (1 / sqrt(head_dim) usually; Gemma 4: 1; Muse: its qk scale / sqrt(head_dim)).
    pub scale: f32,
    /// Gemma 4's global layers: the values are the keys' projection (before the k norm and rope), through the v norm.
    pub k_eq_v: bool,
    pub indexer: Option<Indexer>,
    pub rounding: AttnRounding,
    /// KV sharing (Gemma 4's `num_kv_shared_layers`): the queries attend to the keys and values that block `kv_from`'s attention (an earlier
    /// block of the same heads, window and rope) holds for the sequence; this attention has no keys or values of its own and no cache.
    pub kv_from: Option<usize>,
    /// The values' factor: each value times it after its product, before it is cached and weighed (MiMo V2's `attention_value_scale`); 1 elsewhere.
    pub v_scale: f32,
    /// The queries scaled by their position, (`base`, `power`): each query value times (1 + (pos + 1) / base)^power, pos the query's own position (the first
    /// token's 0), after its norm and its rotary, computed exp(power log1p((pos + 1) / base)) in f32 and the product rounded where the attention rounds
    /// (Beam's layers with no rotary: 2048 and 0.1, its "scalable softmax" factor). The keys are not scaled: every score of the query moves by the one
    /// factor. No state: a prompt's rows and a step's are the same. None elsewhere.
    pub q_pos_scale: Option<(f32, f32)>,
    /// The value residual (Ricursive's `use_valres`): the values' product reads not the block's normed input h but its blend with the model's value
    /// source x0, the token's embedding as the first block's norm reads it (times the embedding's scale, after the embedding's norm where it has one),
    /// the same row in every layer: v = `v` (x0 + s (h - x0)), s = sigmoid(`v_res`) (role [1], a number a layer), the blend a channel at a time. The
    /// queries, the keys and an output gate read h as they are. Where the attention rounds, s is rounded to bf16 and the blend once (the executor's
    /// arithmetic; a bf16 tensor's lerp rounds each of its three operations). The cache holds the values as any attention's: nothing of another layer is
    /// read at a later token, and no value is held twice.
    pub v_res: bool,
    /// The queries scaled a channel after their norm and rotary (nGPT's `sqk`, Dory's): query channel c times (q_chan[c] f)^2, the role `q_chan`
    /// [heads head_dim] and f this factor (the release's `sqrt(head_dim) / initializer_range`), the scale in fp32 and the product rounded where the
    /// attention rounds. The keys are not scaled. None elsewhere.
    pub q_chan: Option<f32>,
    /// The output gate's values scaled a channel before its activation (Dory's `s_gate`): gate value c times (g_scale[c] f)^2, the role `g_scale`
    /// [heads v_head_dim] and f this factor (`hidden^0.25 / initializer_range`), in fp32. Only with a gate of a value a channel of its own product. None elsewhere.
    pub gate_scale: Option<f32>,
    /// A norm of the attention's whole output (every head, after the gate), before the output product (Dory's `attn_sub_norm`: a weightless L2 norm over
    /// heads v_head_dim values). None elsewhere.
    pub o_norm: Option<Norm>,
    /// Relative-position logits (Inkling's): a bias added to each scaled score by the distance from the key to the query (`RelPos`). None elsewhere.
    pub rel: Option<RelPos>,
    /// A log-scaled temperature (Inkling's `log_scaling_n_floor` and `log_scaling_alpha`, (alpha, floor)): each query value after its norm and rotary times
    /// tau = 1 + alpha ln(max(1, (pos + 1) / floor)), pos the query's position (the first token's 0), computed in f32 and the product rounded where the
    /// attention rounds; the relative-position bias of the query's scores times tau too, so that a score is tau (q . k scale + bias). The keys are not
    /// scaled. No state: a prompt's rows and a step's are the same. None elsewhere.
    pub log_scale: Option<(f32, f32)>,
    /// A short convolution of this many taps on the keys, the values and the output (Inkling's `k_sconv`, `v_sconv` and the layer's `attn_sconv`): the keys
    /// and the values after their products, before the keys' norm, and the attention's output after `o`, each channel through its own causal depthwise
    /// convolution with its residual, y = conv(u) + u (no bias, no activation; zeros before the sequence's first token), in f32, the result rounded where
    /// the attention rounds. Roles `k_conv` and `v_conv` [kv_heads head_dim, taps], `o_conv` [hidden, taps] (each channel's taps, the oldest first). A
    /// sequence's state: each convolution's last taps - 1 inputs a channel (`ConvRes`). None elsewhere.
    pub conv: Option<ConvRes>,
    /// Queries, keys and relative states clipped to an L2 length (Inkling 2's, `L2Clip`), in the place of the queries' and the keys' norms (none with it).
    /// None elsewhere.
    pub clip: Option<L2Clip>,
    /// The keys' and the values' convolutions dynamic (Inkling 2's full layers' `DynamicShortConvolution`): channel c of KV head h takes the token j back
    /// (j = 0 the token itself, up to taps - 1) times w[j][c] + p[h][j], w the static taps (roles `k_dconv`, `v_dconv` [taps, kv_heads head_dim], the
    /// token's own tap first) and p [kv_heads, taps] the token's own product of the keys' (the values') input (roles `k_dconv_proj`, `v_dconv_proj`
    /// [kv_heads taps, hidden], a head's taps together); the output (sum_j + u) / sqrt(2 taps + 1), in f32, then the keys' clip and the values' norm. The
    /// taps and the state are `conv`'s, whose `k_conv` and `v_conv` roles it has not; the output's convolution is `conv`'s own. Only with `conv`. False
    /// elsewhere.
    pub kv_dyn: bool,
    /// The sink logit a token's own (Inkling 2's `attn_sink_proj`): head h's sink, beside the scaled scores in its softmax and attending to nothing, is
    /// value h of the token's own product of the block's (the queries') input, role `sink_proj` [heads, hidden], rounded where the attention's products
    /// are; not times the temperature. With it `sinks` is false (no learned logit a head). False elsewhere.
    pub token_sinks: bool,
    /// The keys and the values read inputs of their own (Inkling 2's full layers' `q_input_layernorm`, `k_input_layernorm`, `v_input_layernorm`): the
    /// block's residual rule makes three inputs, the queries', the keys' and the values' (`DepthMixP::queries` 3), each normed by its own weight of the
    /// block's norm kind (the block's `norm_in`, then roles `k_in_norm` and `v_in_norm` [hidden]); the keys' product and its dynamic taps (`kv_dyn`) read
    /// the keys' input, the values' the values', and every other product (the queries, the relative states, the sink, the output gate) the queries'.
    /// False elsewhere.
    pub kv_in: bool,
    /// The window keeps the prompt (Unlimited OCR's reference sliding window, R-SWA): with `window`, a query at position p of a sequence whose prompt is
    /// its first P tokens attends to the key at position j <= p where j < P or p - j < window. So a token of the prompt attends to every token before it
    /// and to itself, as with no window; a token the model writes attends to the whole prompt and to the last `window` positions, its own among them, and
    /// the keys between, from P to p - window, are masked. P is the sequence's own state, the length of the prompt of the request it runs
    /// (`reference::attention::KvCache::prompt`; on the executor `Dyn::prompt_is`): until it is said, every token is the prompt's. The ring holds every
    /// key, as an attention's over the whole context does. Only with `window`. False elsewhere.
    pub prompt_kept: bool,
    /// The window reaches as far after a query as before it (EmbeddingGemma 2's bidirectional sliding window, transformers'
    /// `create_bidirectional_sliding_window_mask`): with `window` w, a query at position p attends to the key at position j where |p - j| < w (the
    /// release's `sliding_window` is the inclusive radius, w - 1). The keys after a query are read only where the input is read both ways (an embedding
    /// model's pass, `reference::model::RefModel::hidden_rows`); a pass that reads in order has none after it, and the window is the plain one. Only with
    /// `window`. False elsewhere.
    pub two_sided: bool,
    /// The attention of a model that writes a block of tokens at a time (`BlockSteps`): the sequence is cut into blocks of this many positions from its
    /// first token, and a query at position p attends to every key up to the end of its own block, those after it in the block too: j < (p / n + 1) n.
    /// A block runs whole, in a pass of its own or among whole blocks. Only with no `window`. None elsewhere: a key at or before the query.
    pub block: Option<usize>,
}

/// How a model writes its text a block of tokens at a time (a text diffusion model): the sequence is cut into blocks of `size` positions, every attention
/// is over whole blocks (`Attn::block`), and a new block begins as `size` positions of the token `mask`. Each pass runs the block as it stands; what the
/// next pass is fed is made of its logits by a rule (`crate::denoise::Rule`), not by the model; when the block is settled its keys and values stand and
/// the next block begins. With `edits` the model was trained to say two tokens that change the block's length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSteps {
    pub size: usize,
    pub mask: u32,
    pub edits: Option<BlockEdits>,
}

/// The two tokens a block's position may say instead of a token of the text (LLaDA2's `delete_token_id` and `split_token_id`): `delete` takes the position
/// out, `split` puts a masked position before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockEdits {
    pub delete: u32,
    pub split: u32,
}

/// Inkling 2's L2 clips (`Inkling2L2Clip`, `Inkling2ScaledL2Clip`): a vector v becomes v min(1, t / (|v| + 1e-6)), |v| its L2 length, in f32, the
/// result rounded where the attention rounds. Each query head's values times their learned scale first (role `q_scale` [heads, head_dim]), then clipped
/// at `qk`, then times the log-scaled temperature where the attention has one (`Attn::log_scale`); each key head clipped at `qk` after its convolution,
/// with no scale; each head's relative states (`Attn::rel`) times their scale (role `rel_scale` [heads, dim]), then clipped at `rel`. A long vector is
/// shortened to the threshold, a short one left as it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct L2Clip {
    pub qk: f32,
    pub rel: f32,
}

impl L2Clip {
    /// `v` clipped to the L2 length `t` in place: v min(1, t / (|v| + 1e-6)), its length summed in f64 and the factor f32.
    pub fn clip(v: &mut [f32], t: f32) {
        let n = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() as f32;
        let f = (t / (n + 1e-6)).min(1.0);
        v.iter_mut().for_each(|x| *x *= f);
    }
}

/// Relative-position logits (Inkling's `rel_logits_proj`): head h's bias of the score of the key at distance r = (the query's position) - (the key's) is
/// sum_j s[h][j] table[j][r] for 0 <= r < `extent`, and 0 farther away; s = `rel` x, the query token's own product of the block's input ([heads dim, hidden],
/// `dim` values a head), `rel_table` [dim, extent] the learned bank of biases by distance. The product's values are rounded where the attention rounds; the
/// bias is summed in f32 and added to the scaled score (times the log-scaled temperature, `Attn::log_scale`, where the attention has one). A key past the
/// query's window is masked as without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelPos {
    pub dim: usize,
    pub extent: usize,
}

/// A causal depthwise short convolution with its residual (Inkling's `InklingShortConvolution`), an option of a kind on one of its activations
/// (`Attn::conv`, `Mlp::conv`, `Moe::conv`): u [channels] each token, y = conv(u) + u, a channel's convolution its `taps` taps over the token's u and the
/// taps - 1 before it (zeros before the sequence's first), the oldest tap first, no bias and no activation, in f32. A sequence's state: the last taps - 1
/// inputs a channel, zeros at its start. With `scaled` (Inkling 2's `Inkling2ShortConvolution`), y = (conv(u) + u) / sqrt(taps + 1), the division in f32.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ConvRes {
    pub taps: usize,
    pub scaled: bool,
}

/// The derived form, with `scaled` said only where it is set: Inkling's descriptions read as they did before the field (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for ConvRes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ConvRes");
        s.field("taps", &self.taps);
        if self.scaled {
            s.field("scaled", &self.scaled);
        }
        s.finish()
    }
}

impl ConvRes {
    /// A convolution of `taps` taps with its plain residual, y = conv(u) + u (Inkling's).
    pub const fn plain(taps: usize) -> ConvRes {
        ConvRes { taps, scaled: false }
    }

    /// The factor of the sum (conv(u) + u): 1, or with `scaled` 1 / sqrt(taps + 1) (and for a dynamic convolution, `Attn::kv_dyn`, 1 / sqrt(2 taps + 1)),
    /// the root in f64 and the factor's divisor f32, as a Python float divides an f32 tensor.
    pub fn divisor(&self, dynamic: bool) -> f32 {
        match (self.scaled, dynamic) {
            (_, true) => ((2 * self.taps + 1) as f64).sqrt() as f32,
            (true, false) => ((self.taps + 1) as f64).sqrt() as f32,
            (false, false) => 1.0,
        }
    }

    /// The values a sequence's state holds over `channels` channels: the last taps - 1 inputs of each.
    pub fn state(&self, channels: usize) -> usize {
        channels * self.taps.saturating_sub(1)
    }

    /// The refusal of a short convolution with its residual on an attention's keys, values or output, or on a feed-forward's output, by a lowering that does
    /// not run one: the CPU reference computes it.
    pub const NOT_RUN: &'static str =
        "a short convolution with its residual on an attention's keys, values or output, or on a feed-forward's output (a state a \
                                       sequence), which the executor does not run yet";
}

impl Attn {
    /// The refusal of the normalized attention's parts (`q_chan`, `gate_scale`, `o_norm`, Dory's) by a lowering that does not run them: the CPU reference
    /// computes them, the executor runs them in a model of the normalized residual (`dynamic::ngpt`).
    pub const NORMED_NOT_RUN: &'static str = "an attention whose queries are scaled a channel after the rotary, whose gate is scaled a channel or whose whole \
                                              output is normed, outside a model of the normalized residual, which the executor does not run yet";

    /// The refusal of a value residual (`Attn::v_res`) where the executor does not blend the values' input: it runs one in a model of plain residuals with
    /// a norm after each block, the values a product of their own and an output gate of a value a channel or none (`dynamic::lower::dense`).
    pub const V_RES_NOT_RUN: &'static str = "an attention whose values read a blend of the block's input and the embedding (a value residual), outside a                                              model of plain residuals with a norm after each block, which the executor does not run yet";

    /// The refusal of relative-position logits (`Attn::rel`) by a lowering that does not run them: the CPU reference computes them.
    pub const REL_NOT_RUN: &'static str =
        "an attention's relative-position logits (a bias by distance a token's own product mixes from a learned bank), which the executor does not run yet";

    /// The refusal of a log-scaled temperature (`Attn::log_scale`) by a lowering that does not run one: the CPU reference computes it.
    pub const LOG_SCALE_NOT_RUN: &'static str =
        "an attention whose queries and relative bias are scaled by a log of their position (a log-scaled temperature), which the executor does not run yet";

    /// The refusal of queries, keys and relative states clipped to an L2 length (`Attn::clip`) by a lowering that does not run them: the CPU reference
    /// computes them.
    pub const CLIP_NOT_RUN: &'static str =
        "an attention whose queries, keys and relative states are clipped to an L2 length after a learned scale, which the executor does not run yet";

    /// The refusal of dynamic convolutions on the keys and the values (`Attn::kv_dyn`) by a lowering that does not run them: the CPU reference computes them.
    pub const KV_DYN_NOT_RUN: &'static str = "short convolutions on an attention's keys and values whose taps are each token's own product plus static \
                                              ones, divided by sqrt(2 taps + 1), which the executor does not run yet";

    /// The refusal of a sink logit a token's own (`Attn::token_sinks`) by a lowering that does not run one: the CPU reference computes it.
    pub const TOKEN_SINKS_NOT_RUN: &'static str = "an attention sink of each token's own product of its input, which the executor does not run yet";

    /// The refusal of keys and values that read inputs of their own (`Attn::kv_in`) by a lowering that does not run them: the CPU reference computes them.
    pub const KV_IN_NOT_RUN: &'static str = "an attention whose queries, keys and values read three inputs, each its own mix of the residual and its own \
                                             norm, which the executor does not run yet";

    /// The refusal of a window that keeps the prompt (`Attn::prompt_kept`) by a lowering that does not run one: the CPU reference computes it, the
    /// executor runs it in the dense lowering of plain layers (`dynamic::lower::dense`, `split::DENSE_RUNS`: the attention kind's own operation over a
    /// mask it writes of each row's prompt and window, `AttnOp::prompt_kept`), on one GPU with no draft model (`Dyn::build`).
    pub const PROMPT_KEPT_NOT_RUN: &'static str = "an attention whose window keeps the prompt (a token the model writes attends to the whole prompt and to \
                                                   its last positions, the keys between masked), which the executor does not run yet";

    /// The refusal of an attention over whole blocks (`Attn::block`) by a lowering that does not run one: the CPU reference computes it, the executor runs
    /// it in the dense lowering of plain layers (`dynamic::lower::dense`), a pass of whole blocks at a time (`Dyn::pass_blocks`).
    pub const BLOCK_NOT_RUN: &'static str = "an attention that reads a whole block of tokens both ways (a model that writes a block at a time), which this \
                                              route does not run yet";

    /// Why a model with a window that keeps the prompt keeps no finished sequence in its slot and finds no start in the cache (the scheduler's step,
    /// `dynamic::rows`: `keeps`, `shares_starts`; what `keepcheck` says of such a case): what a token computed turns on where its sequence's prompt
    /// ended. A token the model wrote read the prompt and its last positions alone (and, with DASH, the prompt's blocks alone remotely); as a token of
    /// a later request's prompt it reads every key before it. A cache of the first is not the second's, so each request runs its prompt whole.
    pub const PROMPT_KEPT_NOT_KEPT: &'static str = "a model whose attention's window keeps the prompt keeps no finished sequence and finds no start in \
                                                    its cache: a token it wrote read the prompt and its last positions alone, which is not what a later \
                                                    request's prompt's token reads, so each request runs its prompt whole";
}

/// The derived form, with `kv_from`, `q_pos_scale`, `v_res`, `q_chan`, `gate_scale`, `o_norm`, `rel`, `log_scale`, `conv`, `clip`, `kv_dyn`, `token_sinks`, `kv_in`, `prompt_kept`, `two_sided` and `block` said only where they are set and `v_scale` only where it is not 1: the other attentions' descriptions read as
/// they did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Attn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Attn");
        s.field("heads", &self.heads).field("kv_heads", &self.kv_heads).field("head_dim", &self.head_dim).field("v_head_dim", &self.v_head_dim);
        s.field("window", &self.window).field("sinks", &self.sinks).field("rope", &self.rope).field("q_norm", &self.q_norm).field("k_norm", &self.k_norm);
        s.field("v_norm", &self.v_norm).field("gate", &self.gate).field("softcap", &self.softcap).field("bias", &self.bias).field("scale", &self.scale);
        s.field("k_eq_v", &self.k_eq_v).field("indexer", &self.indexer).field("rounding", &self.rounding);
        if let Some(j) = self.kv_from {
            s.field("kv_from", &j);
        }
        if self.v_scale != 1.0 {
            s.field("v_scale", &self.v_scale);
        }
        if let Some(ps) = &self.q_pos_scale {
            s.field("q_pos_scale", ps);
        }
        if self.v_res {
            s.field("v_res", &self.v_res);
        }
        if let Some(f) = &self.q_chan {
            s.field("q_chan", f);
        }
        if let Some(f) = &self.gate_scale {
            s.field("gate_scale", f);
        }
        if let Some(n) = &self.o_norm {
            s.field("o_norm", n);
        }
        if let Some(r) = &self.rel {
            s.field("rel", r);
        }
        if let Some(l) = &self.log_scale {
            s.field("log_scale", l);
        }
        if let Some(c) = &self.conv {
            s.field("conv", c);
        }
        if let Some(c) = &self.clip {
            s.field("clip", c);
        }
        if self.kv_dyn {
            s.field("kv_dyn", &self.kv_dyn);
        }
        if self.token_sinks {
            s.field("token_sinks", &self.token_sinks);
        }
        if self.kv_in {
            s.field("kv_in", &self.kv_in);
        }
        if self.prompt_kept {
            s.field("prompt_kept", &self.prompt_kept);
        }
        if self.two_sided {
            s.field("two_sided", &self.two_sided);
        }
        if let Some(n) = &self.block {
            s.field("block", n);
        }
        s.finish()
    }
}

/// Multi-head latent attention (DeepSeek-V2/V3 style, Kimi-K3, GLM-5.3).
///
/// Roles: `q` [heads * (nope + rope_dim), hidden] or with `q_lora` `q_a` [q_lora, hidden], `q_a_norm` [q_lora], `q_b` [heads * (nope +
/// rope_dim), q_lora]; `kv_a` [kv_lora + rope_dim, hidden], `kv_a_norm` [kv_lora], `kv_b` [heads * (nope + v_dim), kv_lora], `o` [hidden,
/// heads * v_dim]; `g` [heads * v_dim, hidden] with a gate ([heads, hidden] with a `Head` one, [heads * v_dim, q_lora] with a `Latent` one; none with
/// an `InQuery` one, whose rows are `q_b`'s: [heads * (nope + rope_dim + v_dim), q_lora]). With `q_raw`, `q_b` has 2 q_lora columns.
/// The cache holds per token the normed latent and the
/// shared key part (kv_lora + rope_dim values); `absorbed` names how a backend computes it (the same function). With a `head_mix`, `mix_u` and `mix_v`
/// [heads, head_mix]; with `sinks`, `sinks` [heads].
///
/// Mistral Large's forms of it: `pos_scale` (`q_scale_s`, `q_scale_b` [heads]), `kv_from` (no `kv_a`, no `kv_a_norm`, no cache of latents of its own) and
/// `rope_learned` (`rope_alpha` [rope_dim / 2]).
#[derive(Clone, PartialEq)]
pub struct Mla {
    pub heads: usize,
    pub q_lora: Option<usize>,
    pub kv_lora: usize,
    pub nope: usize,
    pub rope_dim: usize,
    pub v_dim: usize,
    /// None: the rope part is not rotated (Kimi's NoPE MLA).
    pub rope: Option<Rope>,
    pub q_norm: Norm,
    pub kv_norm: Norm,
    pub gate: Option<OutGate>,
    pub scale: f32,
    pub absorbed: bool,
    pub indexer: Option<Indexer>,
    /// The rank of the low-rank mix of the heads' outputs with each other, before the gate and the output product: o <- (I + V U^T) o over the head
    /// axis, each head's output plus sum_r V[h][r] (sum_g U[g][r] o_g), channel by channel (ERNIE's `vha_postmix_U`, `vha_postmix_V`); 0: none.
    pub head_mix: usize,
    /// The heads' mix held whole, as the GGUF converter stores it (ERNIE 5.5's GGUF files, `gguf_arch::Row::merged`): role `mix` [heads, heads], the
    /// matrix I + V U^T the converter computed, o_h <- sum_g mix[h][g] o_g, in place of `mix_u` and `mix_v` (which cannot be had back from it). With
    /// `head_mix` the release's rank, which it no longer bounds.
    pub mix_whole: bool,
    /// A learned logit a head that takes part in the softmax and attends to nothing (role `sinks`; ERNIE's `softmax_offset`): the value itself beside
    /// the scaled scores, as `Attn::sinks`.
    pub sinks: bool,
    /// With an indexer of the layer's own: the query attends to its last `window` tokens whatever the indexer picks, and the indexer picks its
    /// `top_k` among the tokens before them (ERNIE's latent layers: the model's `sliding_window`, so a query reads up to `top_k` + `window` tokens in
    /// one softmax). With no indexer: the query attends to its last `window` tokens alone, itself the last of them (Hunyuan's sliding layers: a query
    /// at p reads p - window + 1 ..= p, as `Attn::window`). None: the indexer picks among every token the query sees, or the query reads them all.
    pub window: Option<usize>,
    /// The queries scaled by their position ("scalable softmax"): each query head h, after its rotary, times `q_scale_s`[h] ln(pos + 1) + `q_scale_b`[h],
    /// pos the query's own position (the first token's 0, whose factor is the bias alone); the keys are not scaled, so every score of the query, and the
    /// sharpness of its softmax, moves with the logarithm of where the query stands, a factor a head. No state: a prompt's rows and a step's are the same.
    pub pos_scale: bool,
    /// Latent sharing (Mistral Large's `kv_source_layers`): the queries attend to the latents block `kv_from`'s latent attention (an earlier block of the
    /// same latent width, shared key part and rotary) holds for the sequence, each token's normed latent and its shared key part as that block made and
    /// turned them; this attention expands them by its OWN `kv_b`, has no `kv_a` and no `kv_a_norm`, and caches no latents. An indexer of its own
    /// keeps its own keys.
    pub kv_from: Option<usize>,
    /// Learned rotary frequencies (Mistral Large's LeRoPE): angle i's inverse frequency, as the rotary's scaling makes it, times exp(`rope_alpha`[i])
    /// (role [rope_dim / 2], one tensor of the model that every rotating layer reads; the indexer's rotary is the attention's and turns by them too).
    pub rope_learned: bool,
    /// The queries' product reads the normed query latent and the raw one side by side: `q_b` [.., 2 q_lora] multiplies [norm(`q_a` x) | `q_a` x], the
    /// normed latent's columns first (A.X-K2's `q_gate_proj(cat[q_resid, q_compressed])`). An indexer's queries, and a gate of the query latent, read the
    /// normed latent alone, as without it. Only with a query latent (`q_lora`).
    pub q_raw: bool,
    /// The normed latents scaled (LongCat-Flash's `mla_scale_q_lora` and `mla_scale_kv_lora`, dots3.note's `apply_mla_qkv_lora_rescale`): the query latent
    /// after its norm times the first factor (sqrt(hidden / q_lora): every query value after `q_b`, which is linear, so scaled, and an indexer's queries,
    /// which read the scaled latent), the key-value latent after its norm times the second (sqrt(hidden / kv_lora)); the shared key part is not scaled. In
    /// fp32. None elsewhere.
    pub lora_scales: Option<(f32, f32)>,
    /// The shared key part RMS-normed by a weight of its own before its rotary (dots3.note's `k_rope_only_layernorm`, role `k_rope_norm` [rope_dim]): the
    /// key-value latent's product's last `rope_dim` values normed, then turned and cached. None elsewhere.
    pub k_rope_norm: Option<Norm>,
    /// The latents and their shared key part kept bf16, each value rounded once as it is cached, over f32 arithmetic (`AttnRounding::Kept`'s of keys and
    /// values: the Metal backend's caches). No description says it: a check's copy of one does (`ModelDesc::f32_over_bf16_keys`).
    pub kept: bool,
}

impl Mla {
    /// The refusal of a latent attention with a window beside an indexer (its last tokens attended whatever the indexer picks): the CPU reference
    /// computes it, the executor's indexer picks among every token. A window alone, with no indexer, the executor runs (`dynamic::mla::MlaOp::window`).
    pub const WINDOW_NOT_RUN: &'static str =
        "a latent attention that reads a window of its last tokens beside its indexer's picks, which the executor does not run yet";
}

/// The derived form, with `head_mix`, `sinks`, `window`, `pos_scale`, `kv_from`, `rope_learned`, `q_raw`, `lora_scales` and `k_rope_norm` said only where
/// they are set: the other latent attentions' descriptions read as they did before the fields (the digests of tests/fixtures/descriptions.json are of this
/// text).
impl std::fmt::Debug for Mla {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Mla");
        s.field("heads", &self.heads).field("q_lora", &self.q_lora).field("kv_lora", &self.kv_lora).field("nope", &self.nope);
        s.field("rope_dim", &self.rope_dim).field("v_dim", &self.v_dim).field("rope", &self.rope).field("q_norm", &self.q_norm);
        s.field("kv_norm", &self.kv_norm).field("gate", &self.gate).field("scale", &self.scale).field("absorbed", &self.absorbed);
        s.field("indexer", &self.indexer);
        if self.head_mix != 0 {
            s.field("head_mix", &self.head_mix);
        }
        if self.mix_whole {
            s.field("mix_whole", &self.mix_whole);
        }
        if self.sinks {
            s.field("sinks", &self.sinks);
        }
        if let Some(w) = &self.window {
            s.field("window", w);
        }
        if self.pos_scale {
            s.field("pos_scale", &self.pos_scale);
        }
        if let Some(j) = self.kv_from {
            s.field("kv_from", &j);
        }
        if self.rope_learned {
            s.field("rope_learned", &self.rope_learned);
        }
        if self.q_raw {
            s.field("q_raw", &self.q_raw);
        }
        if let Some(f) = &self.lora_scales {
            s.field("lora_scales", f);
        }
        if let Some(n) = &self.k_rope_norm {
            s.field("k_rope_norm", n);
        }
        if self.kept {
            s.field("kept", &self.kept);
        }
        s.finish()
    }
}

impl Mla {
    /// Mistral Large's forms of a latent attention (`pos_scale`, `kv_from`, `rope_learned`, an indexer with `q_in` or `pos_scale`): the executor runs them
    /// in models of plain residuals (`dynamic::lower::latent_moe`, which names their tensors and makes their rotary's table); its other lowerings of a latent
    /// attention refuse them by this name. A.X-K2's (`q_raw`, a gate in the queries' product) likewise, by their own name. None where the kind has none of
    /// them.
    pub fn plain_only(&self) -> Option<&'static str> {
        let forms = self.pos_scale || self.kv_from.is_some() || self.rope_learned || self.indexer.as_ref().is_some_and(|x| x.q_in.is_some() || x.pos_scale);
        // (A.X-K2's: the queries' product of the normed and the raw latent, the gate's rows in it)
        let fused = self.q_raw || self.gate.is_some_and(|g| g.from == GateFrom::InQuery);
        forms.then_some(Mla::PLAIN_ONLY).or(fused.then_some(Mla::FUSED_PLAIN_ONLY))
    }

    /// The refusal of A.X-K2's forms of a latent attention (`q_raw`, a gate `GateFrom::InQuery`) by a lowering that names their matrix otherwise: the
    /// executor runs them in models of plain residuals (`dynamic::lower::latent_moe`).
    pub const FUSED_PLAIN_ONLY: &'static str = "a latent attention whose queries' product reads the raw query latent beside the normed one or holds its \
                                                output gate's rows, outside a model of plain residuals, which the executor does not run yet";

    /// The refusal of a latent attention whose normed latents are scaled (`Mla::lora_scales`) by a lowering that does not run one: the CPU reference
    /// computes it, and the executor runs it in a model of the latent attention on plain residuals (`dynamic::lower::latent_moe`: the norms' weights
    /// scaled at load, `SmallForm::Scaled`).
    pub const LORA_SCALES_NOT_RUN: &'static str =
        "a latent attention whose normed latents are scaled, outside a model of the latent attention on plain residuals, which the executor does not run yet";

    /// The refusal of a latent attention whose shared key part is normed before its rotary (`Mla::k_rope_norm`) by a lowering that does not run one: the
    /// CPU reference computes it, and the executor runs it in a model of the latent attention on plain residuals (`dynamic::lower::latent_moe`).
    pub const K_ROPE_NORM_NOT_RUN: &'static str = "a latent attention whose shared key part is normed before its rotary, outside a model of the latent \
                                                   attention on plain residuals, which the executor does not run yet";

    pub const PLAIN_ONLY: &'static str = "a latent attention whose queries are scaled by their position, whose latents are another layer's, whose rotary's \
                                          frequencies are learned or whose indexer reads the block's input, outside a model of plain residuals, which the \
                                          executor does not run yet";
}

/// DeepSeek-V4's attention: one KV head of `head_dim` whose keys are its values (K = V), `heads` query heads, rope on the trailing
/// `rope_dim` of each head (interleaved pairs), learned sinks, a sliding window, and on compressing layers the compressed entries of every
/// closed window of `ratio` tokens: each entry the per-channel softmax-weighted sum of its tokens' projections (`overlap`: the previous
/// window's tokens' first half of the channels with this window's second half, over 2 `ratio` tokens), normed and rotated at the window's
/// first position. With an indexer a query sees only the `top_k` entries it scores highest. The output is rotated back at the query's
/// position, then goes through `o_groups` grouped low-rank products (`o_a`) and `o_b`.
///
/// Roles: `q_a` [q_lora, hidden], `q_a_norm` [q_lora], `q_b` [heads head_dim, q_lora], `kv` [head_dim, hidden], `kv_norm` [head_dim],
/// `o_a` [o_groups o_lora, heads head_dim / o_groups], `o_b` [hidden, o_groups o_lora], `sinks` [heads]; with a ratio `comp_kv`,
/// `comp_gate` [(1 + overlap) head_dim, hidden], `comp_ape` [ratio, (1 + overlap) head_dim], `comp_norm` [head_dim]; with an indexer
/// the same four as `idx_kv`, `idx_gate`, `idx_ape`, `idx_norm` at the indexer's head dim, `idx_q_b` [heads head_dim, q_lora] and
/// `idx_weights` [heads, hidden]. The query's per-head norm has no weight. With a `gate` (`GateFrom::Latent`), `g` [o_groups o_lora, q_lora]; with a
/// `head_mix`, `mix_u` and `mix_v` [heads, head_mix].
///
/// DeepSeek-V4.1's form of it (CSA2): ratio 1 (each token its own entry, no gate) or 2 (windows of 2, no overlap), no position bias (`ape`
/// false: no `comp_ape`), no per-head query norm (`q_head_norm` false), and the entries, the indexer's keys and its picks shared across
/// layers (`share`). A query reads entry j only once its window has closed: j < (pos + 1) / ratio.
#[derive(Clone, PartialEq)]
pub struct Comp {
    pub heads: usize,
    pub head_dim: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub window: usize,
    /// 0: the window alone.
    pub ratio: usize,
    pub overlap: bool,
    /// Rope of the window's queries and keys (DeepSeek-V4's "main" on window-only layers, "compress" with YaRN on compressing ones),
    /// over the trailing `dim` of each head; the compressed entries and the indexer use it too.
    pub rope: Rope,
    pub indexer: Option<Indexer>,
    pub norm_eps: f32,
    /// The compressed windows' learned position bias (`comp_ape`, `idx_ape`): DeepSeek-V4's; V4.1's have none.
    pub ape: bool,
    /// The query's per-head weightless RMS norm: DeepSeek-V4's; V4.1 has none.
    pub q_head_norm: bool,
    /// V4.1's sharing across layers; None: every part the layer's own (V4).
    pub share: Option<CompShare>,
    /// An output gate from the query latent (`GateFrom::Latent`, the one source this attention has; no norm): the grouped low-rank output times the
    /// activation of `g`'s product of the normed query latent, between `o_a` and `o_b` (ERNIE's); None: DeepSeek-V4's and V4.1's.
    pub gate: Option<OutGate>,
    /// The rank of the low-rank mix of the heads' outputs with each other (`Mla::head_mix`: the same rule), on the heads' outputs before they are
    /// rotated back and grouped (the mix is over the heads and the rotation is each head's own, the same for all: the two commute); 0: none.
    pub head_mix: usize,
    /// The heads' mix held whole (`Mla::mix_whole`: role `mix` [heads, heads], the GGUF converter's I + V U^T, in place of `mix_u` and `mix_v`).
    pub mix_whole: bool,
    /// The window's keys kept bf16, each value rounded once as it is cached, over f32 arithmetic (`Mla::kept`). No description says it.
    pub kept: bool,
}

/// Where a V4.1 compressed attention's parts come from: None, the layer's own; Some(b), block b's of the description (the most recent source
/// at or below the layer).
///
/// The entries: a kv source's compressor (`comp_kv`, `comp_gate` with ratio 2, `comp_norm`: `kv_source_layer_ids`), each entry normed, then
/// rotated at its window's first position; and, where the source has the indexer's key product, the indexer's keys: `idx_k` [index head_dim,
/// head_dim] of each entry before its rotation, normed by the indexer's key norm (`idx_k_norm`), rotated as the entry. The picks: an index
/// source's (`index_source_layer_ids`), whose queries are its own (`idx_q_b` of the q latent, rotated at the query's position; `idx_weights`):
/// score(j) = sum_h w_h relu(q_h . k_j) / sqrt(index head_dim) / sqrt(heads) over the visible entries, the best `top_k` kept in order; a layer
/// that is no index source reads that source's picks of the same position. `candidates`: the candidate source's block, inside whose published
/// blocks an index source after it scores (the rest masked before its top-k).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompShare {
    pub entries: Option<usize>,
    pub picks: Option<usize>,
    pub candidates: Option<usize>,
    /// On the candidate source (`candidate_source_layer_id`): each query's visible scores max-pooled over blocks of `block` entries, the block
    /// of its newest visible entry kept whatever its score, the best `top` blocks published (`candidate_block_size`, `candidate_topk_blocks`).
    pub publish: Option<(usize, usize)>,
}

/// The derived form, with V4.1's fields said only where they differ from DeepSeek-V4's and `gate` and `head_mix` only where there is one: V4's descriptions
/// read as they did before them (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Comp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Comp");
        s.field("heads", &self.heads)
            .field("head_dim", &self.head_dim)
            .field("q_lora", &self.q_lora)
            .field("o_groups", &self.o_groups)
            .field("o_lora", &self.o_lora)
            .field("window", &self.window)
            .field("ratio", &self.ratio)
            .field("overlap", &self.overlap)
            .field("rope", &self.rope)
            .field("indexer", &self.indexer)
            .field("norm_eps", &self.norm_eps);
        if !self.ape || !self.q_head_norm || self.share.is_some() {
            s.field("ape", &self.ape).field("q_head_norm", &self.q_head_norm).field("share", &self.share);
        }
        if let Some(g) = &self.gate {
            s.field("gate", g);
        }
        if self.head_mix != 0 {
            s.field("head_mix", &self.head_mix);
        }
        if self.mix_whole {
            s.field("mix_whole", &self.mix_whole);
        }
        s.finish()
    }
}

/// Which delta rule a linear-attention layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearKind {
    /// Gated DeltaNet (Qwen3.5/3.8, Ibis): one decay per value head.
    GatedDeltaNet,
    /// Kimi delta attention (Kimi-K3, GLM-5.3): one decay per key channel.
    KimiDelta,
}

/// The decay's form, g = log of the factor the state is multiplied by each token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// g = -exp(A_log) softplus(a + dt_bias)
    Softplus,
    /// g = bound sigmoid(exp(A_log) (a + dt_bias)), bound < 0 (Kimi-K3's and GLM-5.3's `gate_lower_bound`)
    Bounded(f32),
}

/// Gated DeltaNet and Kimi delta attention.
///
/// Roles: `qkv` [2 k_heads k_dim + v_heads v_dim, hidden] (queries, keys, values; or `q`, `k`, `v` apart), `conv` [that width, conv]
/// (each channel's taps, oldest first), `beta` [v_heads, hidden], `decay` [v_heads (GDN) or v_heads k_dim (KDA), hidden] (often low-rank),
/// `a_log` [v_heads], `dt_bias` [v_heads or v_heads k_dim], `gate` [v_heads v_dim, hidden] (often low-rank), `norm` [v_dim], `o`
/// [hidden, v_heads v_dim]. The state is [v_heads, k_dim, v_dim] per sequence, plus the convolution's last `conv - 1` inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub kind: LinearKind,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv: usize,
    pub decay: Decay,
    /// The output's gate after the per-head norm: SiLU (GDN) or sigmoid (KDA).
    pub gate_act: Act,
    pub norm_eps: f32,
    /// f32 on every family today.
    pub state_f32: bool,
    pub rounding: LinearRounding,
}

/// Where a linear attention rounds to bf16 inside: the arithmetic of the family's readers in bf16 and of the executor's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearRounding {
    /// Everything in f32 (transformers in float32: the fixtures of `tests/runtime`, `ModelDesc::f32_arithmetic`).
    F32,
    /// Each value a reader in bf16 stores is a bf16 value: the products' outputs (the queries, keys and values into the convolution, the
    /// gates', beta's and the decay's), the convolution's output after its activation (the sum and the activation f32, rounded once), beta
    /// (the sigmoid of a bf16 tensor), the rule's output, and the normed and gated output (f32, rounded once). The l2 norms of q and k, the
    /// decay and the state stay f32: transformers' rule and vLLM's decode step (`qwen35_ref`) between the same roundings. The executor's
    /// kernels round at the same points but beta, which they hold in f32. MiniCPM-V 4.7's 1B release was the first held to it on its own
    /// tensors: the f32 function put one Gated DeltaNet block's decode steps past the layer check's bound (3.65e-2 against 3e-2). The Qwen3.5 layout's builder names it (Qwen3.5
    /// to Qwen3.8, MiniCPM, Intern); the other builders of a linear attention (AliceAI, Qwen4's experimental layout, Kimi, GLM, Ling) name
    /// `F32` until their readers' points are read and a release of theirs is held on its own tensors.
    Stored,
}

/// Mamba-2 (Nemotron-H, Granite 4).
///
/// The inner width is `heads head_dim`; the convolution runs over the scan's inputs and the `groups` groups of B and C, `inner + 2
/// groups state` channels. Roles: `in` [inner + (inner + 2 groups state) + heads, hidden] (the rows of z, then the convolution's
/// channels x, B, C, then dt, a value a head), `conv` [inner + 2 groups state, conv] (each channel's taps, oldest first) and
/// `conv_bias` [that width], `a_log`, `d`, `dt_bias` [heads], `norm` [inner] (the gated norm's weight: RMS over each of `groups`
/// groups of the channels of y silu(z)), `o` [hidden, inner]. The state is [heads, head_dim, state] f32 per sequence, plus the
/// convolution's last `conv - 1` inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba2 {
    pub heads: usize,
    pub head_dim: usize,
    pub state: usize,
    pub groups: usize,
    pub conv: usize,
    /// The tokens of a chunk of the reference's chunked scan (the same function at any chunk; rounding differs).
    pub chunk: usize,
    /// The gated norm's eps.
    pub norm_eps: f32,
}

impl Mamba2 {
    /// The refusal, at the hummingbird level, of a model whose mixture-of-experts layers are not all alike (a puzzle Nemotron-H's: Nemotron 3.5 Bolt's
    /// `block_configs`, each layer its own count of experts, their width inside and how many a token takes). Every other level takes each layer by its
    /// own numbers: the description's blocks, the loader's packs, the expert cache's places and the plan's bytes. The hummingbird level's packer
    /// (src/hbpack.rs), its directory's index and its places (src/moe_hb.rs) hold one count and one width for every layer.
    pub const MOE_LAYERS_DIFFER_HB_NOT_RUN: &'static str = "mixture-of-experts layers that are not all alike (a puzzle Nemotron-H's block_configs: each \
         layer its own count of experts, their width and how many a token takes) at the hummingbird level, whose packs and places hold one count and \
         one width for every layer; penguin and the kestrel, linnet and wren levels take each layer by its own";
}

/// The gated short convolution (LFM's `conv` layers): one product of the block's input gives three vectors of the hidden width, B, C and x, in that
/// order; u = B x, channel by channel; each channel of u through its own causal convolution of `taps` taps over the sequence (a token reads its own u
/// and the `taps` - 1 before it, zeros before the sequence's first; no activation); y = C conv(u); then the output product. No state but the
/// convolution's.
///
/// Roles: `in` [3 hidden, hidden] (the rows of B, then C, then x), `conv` [hidden, taps] (each channel's taps, oldest first), `o` [hidden, hidden]; with
/// `bias`, `in_bias` [3 hidden], `conv_bias` [hidden] and `o_bias` [hidden]. The state is the last `taps` - 1 values of u (the gated product, not the
/// input) a channel, per sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConv {
    pub taps: usize,
    pub bias: bool,
}

impl ShortConv {
    /// The values a sequence's state holds in a layer of `hidden` channels: the last `taps` - 1 gated products of each.
    pub fn state(&self, hidden: usize) -> usize {
        hidden * self.taps.saturating_sub(1)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mixer {
    Attention(Attn),
    Mla(Mla),
    Compressed(Comp),
    Linear(Linear),
    Mamba2(Mamba2),
    ShortConv(ShortConv),
}

/// A dense MLP: `down(act(gate x) * (up x))` when gated, `down(act(up x))` otherwise.
///
/// Roles `gate` and `up` [inter, in] (or `gate_up` [2 inter, in], the gate's rows first), `down` [out, inter], and their `_bias` with
/// `bias`. In a MoE the same roles prefixed `shared_` are the shared expert. With `scales`, `gate_scale` and `up_scale` [inter].
#[derive(Clone, Copy, PartialEq)]
pub struct Mlp {
    pub act: Act,
    pub gated: bool,
    pub bias: bool,
    /// SwiGLU limits: the gate held to the limit above and the up both ways (`Clamp`: where the gate is held).
    pub clamp: Option<Clamp>,
    /// The gate's and the up's sums scaled a channel before the activation (nGPT's `suv`, Dory's): gate channel c times gate_scale[c] f and up channel c
    /// times up_scale[c] f, the roles [inter] and f this factor (the release's `sqrt(hidden)`), in fp32. A dense gated MLP's alone. None elsewhere.
    pub scales: Option<f32>,
    /// A norm of the activated product before `down` (Dory's `ffn_sub_norm`: a weightless L2 norm over its inter values). A dense MLP's alone. None
    /// elsewhere.
    pub norm: Option<Norm>,
    /// The output (after `down`) times a learned scalar, role `out_scale` [1] (Inkling's dense MLP's `global_scale`): the product rounded where the model's
    /// tensors are bf16. A dense MLP's alone. False elsewhere.
    pub out_scale: bool,
    /// The output (after `down`, and its scalar where it has one) through a short convolution with its residual (`ConvRes`; Inkling's `mlp_sconv`), role
    /// `out_conv` [out, taps]. A dense MLP's alone (a block of experts has its own, `Moe::conv`). None elsewhere.
    pub conv: Option<ConvRes>,
}

impl Mlp {
    /// A gated MLP of `act`, no bias, no limit, none of the normalized MLP's parts.
    pub const fn gated(act: Act) -> Mlp {
        Mlp { act, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None }
    }

    /// The refusal of an MLP's learned output scalar (`Mlp::out_scale`) by a lowering that does not run one: the CPU reference computes it.
    pub const OUT_SCALE_NOT_RUN: &'static str = "an MLP whose output is times a learned scalar, which the executor does not run yet";

    /// The refusal of the normalized MLP's parts (`scales`, `norm`) outside a dense MLP of a model of the normalized residual (`dynamic::ngpt`): the CPU
    /// reference computes them in a dense MLP; an expert's are no model's.
    pub const NORMED_NOT_RUN: &'static str =
        "an MLP whose gate and up are scaled a channel, or whose activated product is normed, outside a model of the normalized residual, which the executor \
         does not run yet";
}

/// The derived form, with `scales`, `norm`, `out_scale` and `conv` said only where they are set: the other MLPs' descriptions read as they did before the
/// fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Mlp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Mlp");
        s.field("act", &self.act).field("gated", &self.gated).field("bias", &self.bias).field("clamp", &self.clamp);
        if let Some(x) = &self.scales {
            s.field("scales", x);
        }
        if let Some(n) = &self.norm {
            s.field("norm", n);
        }
        if self.out_scale {
            s.field("out_scale", &self.out_scale);
        }
        if let Some(c) = &self.conv {
            s.field("conv", c);
        }
        s.finish()
    }
}

impl Mlp {
    /// What of an MLP the executor has no operation for yet (the CPU reference computes it), in words; None where it has none of them: the gpt-oss SwiGLU
    /// with no gate, or with its limit on the activated gate; the xIELU with a gate, a bias or a limit.
    pub fn not_run(&self) -> Option<&'static str> {
        if self.act == Act::Xielu && (self.gated || self.bias || self.clamp.is_some()) {
            return Some(Act::XIELU_NOT_RUN);
        }
        (matches!(self.act, Act::SwigluOai { .. }) && (!self.gated || matches!(self.clamp, Some(Clamp::Activated(_))))).then_some(Act::SWIGLU_OAI_NOT_RUN)
    }
}

/// A gated MLP's SwiGLU limit l: the up is clamp(up, -l, l) in both forms; the gate is held to l before its activation or after it, which are two
/// functions (silu(l) is under l).
#[derive(Clone, Copy, PartialEq)]
pub enum Clamp {
    /// act(min(gate, l)): the gate before its activation (DeepSeek-V4's `swiglu_limit`, GLM-5.3-Flash's).
    Gate(f32),
    /// min(act(gate), l): the activated gate (Ling's `expert_swiglu_limit_list` and `share_expert_swiglu_limit_list`).
    Activated(f32),
}

impl Clamp {
    /// The limit, whichever value of the gate it holds.
    pub fn limit(&self) -> f32 {
        match *self {
            Clamp::Gate(l) | Clamp::Activated(l) => l,
        }
    }

    /// The limit where a block's kernels hold the gate before its activation alone (DeepSeek-V4's weighed activation, GLM-5.3-Flash's dense MLP); the
    /// other form is refused there by its name. The experts' core and the plain residual's dense MLP take both (`moe::Act::SwiGluAfter`).
    pub fn before(c: Option<Clamp>) -> crate::ffi::Result<Option<f32>> {
        match c {
            None => Ok(None),
            Some(Clamp::Gate(l)) => Ok(Some(l)),
            Some(Clamp::Activated(l)) => crate::ffi::err(format!("{}: {l}", Clamp::ACTIVATED_NOT_RUN)),
        }
    }

    /// The refusal of a SwiGLU whose limit holds the activated gate, by a block whose kernels hold the gate before its activation alone (`before`).
    pub const ACTIVATED_NOT_RUN: &'static str = "a SwiGLU limit on the activated gate (min(silu(gate), limit)), which this layout's kernels do not run yet";
}

/// The limit alone where the gate is held before its activation: descriptions of that form read as they did when the limit was a number (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Clamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Clamp::Gate(l) => write!(f, "{l:?}"),
            Clamp::Activated(l) => write!(f, "Activated({l:?})"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScore {
    Softmax,
    Sigmoid,
    /// sqrt(softplus(x)) (DeepSeek-V4)
    SqrtSoftplus,
    /// The top k of the raw logits chosen, each chosen expert's weight the softmax over those k logits alone (Cohere2 MoE's `expert_selection_fn`
    /// "softmax": `torch.topk` of the logits, then `softmax` of the k). The softmax over every expert divided by the chosen ones' sum is the same function,
    /// rounded otherwise. No choice bias; `renorm` divides the weights, which sum to 1 already, by their sum again.
    SoftmaxChosen,
}

/// How a MoE layer picks a token's experts and weighs them. Roles `router` [experts, hidden] ([routers experts, hidden] with several routers, each
/// router's rows together); `choice_bias` [experts] with `bias`; `hash` [vocab, top_k] (expert ids as values) with `hash`; `expert_scale` [experts]
/// with `expert_scale`.
#[derive(Clone, PartialEq)]
pub struct Router {
    pub score: RouterScore,
    /// The logits' factor before the score (Muse: its output multiplier).
    pub logit_scale: f32,
    /// A per-expert bias added to the scores for the choice only (sigmoid and sqrt-softplus routers); to the logits with `bias_on_logits`.
    pub bias: bool,
    /// (groups, groups kept): a group's score is the sum of its two best (biased) scores; experts of the other groups are not chosen.
    pub groups: Option<(usize, usize)>,
    pub top_k: usize,
    /// The chosen scores divided by their sum (+ 1e-20).
    pub renorm: bool,
    pub scale: f32,
    /// Hash routing (DeepSeek-V4's first layers): the token id picks the experts from the table, the scores still weigh them.
    pub hash: bool,
    /// Routers that score the same experts, each its own product of the block's input: an expert's score is the sum of the routers' scores of it
    /// (ERNIE's two, sigmoid(`gate.weight` x) + sigmoid(`gate.weight_1` x)); 1 elsewhere.
    pub routers: usize,
    /// A learned factor an expert (role `expert_scale`): each chosen expert's weight times its own, after the chosen scores are divided by their sum
    /// (ERNIE's `gate.routed_scaling_factor_param`, where the others' weights take the one `scale`).
    pub expert_scale: bool,
    /// The choice bias (`bias`) added to the logits (times `logit_scale`) and not to the scores: the experts chosen are the `top_k` largest of logit +
    /// bias, and each is weighed by its score of the logit alone (Kolibri-1's `e_score_correction_bias`: topk(logits + bias), then sigmoid of the chosen
    /// logits). The scores' order is the logits' (a sigmoid's is), but the bias moves the two differently, so this is another choice. Only with `bias`, one
    /// router and no groups.
    pub bias_on_logits: bool,
    /// The experts of the groups not kept rank 0 in the choice and are not out of it (A.X-K2's router, `masked_fill(~score_mask, 0.0)` on the scores plus the
    /// bias): where fewer than `top_k` experts of the kept groups rank above 0, experts of the other groups are chosen, the smaller expert first among them, each
    /// weighed by its own score as any chosen one. Only with `groups`. Where every kept expert ranks above 0 (a sigmoid's scores beside a small bias) the
    /// choice is the one without it.
    pub groups_zero: bool,
    /// Every weight times a learned scalar after `scale`, role `router_scale` [1], read in fp32 (Inkling's `gate.global_scale`). False elsewhere.
    pub learned_scale: bool,
    /// The router as a reader that holds the model in bf16 computes it (Ergo's: transformers' `ErgoLinearWithFP32Output` and `ErgoTopkRouter`; vLLM's and
    /// SGLang's routers of the family round the matrix at load as well): its matrix's values, stored fp32, rounded to bf16 before the product, which is
    /// accumulated in fp32, and each chosen weight rounded to bf16 after the scale. False elsewhere: a router is read as stored, its weights fp32.
    pub rounded: bool,
    /// (n, c): the tokens of a block of n positions choose among the same c experts (LLaDA2's `block_size` and `expert_capacity`): an expert's score of the
    /// block is its largest choice score (its sigmoid plus its bias) over the block's tokens, the c largest stay (equal scores: the smaller expert), and each
    /// token takes its `top_k` among them, weighed by its own scores as without it. Only with sigmoid scores, a bias, one router and no groups, and
    /// top_k <= c. None elsewhere: a token chooses alone.
    pub capacity: Option<(usize, usize)>,
}

impl Router {
    /// The refusal of a choice a block of tokens makes together (`Router::capacity`) by a route that does not run one: the CPU reference computes it.
    pub const CAPACITY_NOT_RUN: &'static str = "experts a block of tokens chooses together, which this route does not run yet";
    /// The refusal of a router's learned scalar (`Router::learned_scale`) by a lowering that does not run one: the CPU reference computes it.
    pub const LEARNED_SCALE_NOT_RUN: &'static str = "a router whose weights are times a learned scalar, which the executor does not run yet";

    /// The refusal of several routers whose scores add: the CPU reference computes them, the executor's routers score an expert by one product.
    pub const ROUTERS_NOT_RUN: &'static str = "routers whose scores of the same experts add, which the executor does not run yet";
    /// The refusal of a learned scale an expert: the CPU reference computes it, the executor's routers weigh by one factor.
    pub const EXPERT_SCALE_NOT_RUN: &'static str = "a router's learned scale an expert, which the executor does not run yet";
    /// The refusal of a choice bias on the logits beside a softmax or a sqrt-softplus score: the CPU reference computes it, the executor's selection adds
    /// a bias on the logits beside sigmoid scores alone (kernels/moe.cu `MOE_LBIAS`).
    pub const BIAS_ON_LOGITS_NOT_RUN: &'static str =
        "a choice bias added to the router's logits beside scores that are not their sigmoid, which the executor does not run yet";

    /// The router as the executor's operations take one (one product's scores, one factor), or the refusal of the form they do not run, by its name.
    pub fn one_scored(&self) -> crate::ffi::Result<()> {
        if self.routers != 1 {
            return crate::ffi::err(format!("{}: {}", Router::ROUTERS_NOT_RUN, self.routers));
        }
        if self.expert_scale {
            return crate::ffi::err(Router::EXPERT_SCALE_NOT_RUN);
        }
        Ok(())
    }
}

/// The derived form, with `routers` said only where there are several, and `expert_scale`, `bias_on_logits` and `groups_zero` only where they are set: the other routers'
/// descriptions read as they did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Router {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Router");
        s.field("score", &self.score).field("logit_scale", &self.logit_scale).field("bias", &self.bias).field("groups", &self.groups);
        s.field("top_k", &self.top_k).field("renorm", &self.renorm).field("scale", &self.scale).field("hash", &self.hash);
        if self.routers != 1 {
            s.field("routers", &self.routers);
        }
        if self.expert_scale {
            s.field("expert_scale", &self.expert_scale);
        }
        if self.bias_on_logits {
            s.field("bias_on_logits", &self.bias_on_logits);
        }
        if self.groups_zero {
            s.field("groups_zero", &self.groups_zero);
        }
        if self.learned_scale {
            s.field("learned_scale", &self.learned_scale);
        }
        if self.rounded {
            s.field("rounded", &self.rounded);
        }
        if let Some(c) = &self.capacity {
            s.field("capacity", c);
        }
        s.finish()
    }
}

/// A latent MoE: experts run in a smaller space between two projections. Roles `latent_down` [dim, hidden], `latent_up` [hidden, dim],
/// and the norms' weights `latent_norm_in`, `expert_norm`, `latent_norm_out` [dim].
#[derive(Clone, Debug, PartialEq)]
pub struct Latent {
    pub dim: usize,
    /// On the projected input (Muse's pre-expert norm).
    pub norm_in: Option<Norm>,
    /// On each expert's output before it is weighed (Muse's post-expert norm).
    pub expert_norm: Option<Norm>,
    /// On the weighed sum before the up projection (Kimi-K3).
    pub norm_out: Option<Norm>,
}

/// A mixture of experts. Roles: the router's; `experts_gate_up` [experts, 2 inter, in] (or `experts_up` [experts, inter, in] when the
/// expert MLP is not gated), `experts_down` [experts, out, inter]; the shared expert's `shared_*`; with `shared_gate`, `shared_router`
/// [1, hidden] (the shared output times sigmoid of it: Qwen3.5/3.8 MoE, Ibis).
#[derive(Clone, PartialEq)]
pub struct Moe {
    pub router: Router,
    pub experts: usize,
    pub expert: Mlp,
    pub shared: Option<Mlp>,
    pub shared_gate: bool,
    pub latent: Option<Latent>,
    /// The routed experts' sum and the shared expert's output averaged, (routed + shared) / 2, where they are otherwise added (Cohere2 MoE's
    /// `shared_expert_combination_strategy` "average"). Only with a shared expert.
    pub shared_average: bool,
    /// The router and the routed experts are block `experts_from`'s, an earlier block of experts of the same router and experts (a bank several layers
    /// read: Intern-S2-Mobius's `meta_mlp`, each read by every `num_blocks`-th layer). This block has no `router`, no `choice_bias` and no `experts_*`
    /// roles; its shared expert and that expert's gate are its own, on its own input. None: the block's own.
    pub experts_from: Option<usize>,
    /// Experts that are the identity (LongCat-Flash's `zero_expert_num`, "identity"): the router scores this many more experts after the routed ones (its
    /// `router` [experts + zero, hidden], `choice_bias` likewise), and a chosen one adds its weight times the block's input, with no weights of its own.
    /// 0 elsewhere.
    pub zero_experts: usize,
    /// The block's input is block j's normed input, an earlier block's in the model's order, not a norm of the residual of its own (its `norm_in` the
    /// identity): LongCat-Flash's shortcut-connected experts, which read the normed input of the layer's first MLP and whose output the layer adds after its
    /// second attention and MLP (the block is last in its layer, its rule the plain add). None: the block's own norm of the residual.
    pub input_of: Option<usize>,
    /// Experts every token takes, scored by the router after the routed ones (Inkling's shared experts in its router, `shared_expert_sink`): the router's
    /// `router` [experts + sink, hidden]; the choice is of the routed experts alone (their scores plus the choice bias, `choice_bias` [experts]); each chosen
    /// expert's weight and each of these experts' is its score, divided by the sum over them all where the router renormalizes, times the router's scale;
    /// the block's output is the weighted sum of the chosen experts' and these experts' outputs. Their gated MLPs are of the routed experts' kind and width,
    /// roles `sink_gate_up` [sink, 2 inter, hidden] (the gate's rows first) and `sink_down` [sink, hidden, inter]. 0 elsewhere.
    pub sink: usize,
    /// The block's output (the weighted sum, a shared expert added) through a short convolution with its residual (`ConvRes`; Inkling's `mlp_sconv`), role
    /// `out_conv` [hidden, taps]. None elsewhere.
    pub conv: Option<ConvRes>,
    /// Each expert's output normed by this norm and its own weight before it is weighed (Ergo's `post_expert_norm`): routed expert e's output (after its
    /// `down`) normed and times row e of role `expert_out_norm` [experts, out], then times its weight in the sum; and the shared expert's output normed
    /// and times role `shared_out_norm` [out] before it is added, where the block has a shared expert. Not with a latent (whose `Latent::expert_norm` is
    /// the norm of a latent's experts) or experts every token takes. None elsewhere.
    pub out_norm: Option<Norm>,
}

impl Moe {
    /// The description's block whose router and routed experts block `b` (a block of this kind) runs: the bank's holder's where it reads one
    /// (`experts_from`), else `b` itself. Where the CPU reference's bank takes them from (`reference::ffn::moe_banked`); the layers as they run take it
    /// through `experts_owner`.
    pub fn experts_block(&self, b: usize) -> usize {
        self.experts_from.unwrap_or(b)
    }

    /// The refusal of experts whose outputs are each normed by a weight of their own (`Moe::out_norm`) by a lowering that does not run them: the CPU
    /// reference computes them, and the executor runs them in a model of described layers (`dynamic::lower::dense`: `MoeOp::out_norm`).
    pub const OUT_NORM_NOT_RUN: &'static str =
        "experts whose outputs are each normed by a weight of their own before they are weighed, outside a model of described layers, which the executor \
         does not run yet";
    /// The refusal of a block of experts that reads another block's router and experts (`Moe::experts_from`) by a lowering that does not run one: the CPU
    /// reference computes it, and the executor runs it in the Qwen3.5 layout's layers (`dynamic::lower::qwen35`, `split::GATED_DELTA_RUNS`: a reader's
    /// `MoeOp::bank`), its other lowerings' blocks of experts each holding their own.
    pub const BANK_NOT_RUN: &'static str = "a router and experts that several layers read (a bank), which the executor does not run yet";
    /// The refusal of a bank (`Moe::experts_from`) whose experts are held otherwise than at a level of the core's layer, every one on the GPU of its
    /// readers or in the expert cache: the executor runs a bank's readers beside the block that holds it (`MoeOp::bank`), through the holder's own layer
    /// (its places and its layer of the expert cache where its experts are there, one layer of the cache a bank), and holds no bank as a hummingbird
    /// directory's or a codes pack's experts, FP8 as released or across GPUs.
    pub const BANK_HELD_NOT_RUN: &'static str = "a router and experts that several layers read (a bank) held as a hummingbird directory's or a codes pack's \
                                                  experts, FP8 as released or across GPUs, which the executor does not run yet";
    /// The refusal of a stage that holds a reader of a bank and not the block that holds the bank (a split over GPUs between them): the executor runs a
    /// bank's readers on the GPU that holds it.
    pub const BANK_APART_NOT_RUN: &'static str =
        "layers that read a bank of experts another GPU holds (a split between a bank and its readers), which the executor does not run yet";
    /// The refusal of experts that are the identity (`Moe::zero_experts`) by a lowering that does not run them: the CPU reference computes them, and the
    /// executor runs them in a model of the latent attention on plain residuals (`dynamic::lower::latent_moe`: `moe::Router::zero`, their weights times
    /// the input added in the routed sum).
    pub const ZERO_NOT_RUN: &'static str = "experts that are the identity (a chosen one adds its weight times the input), outside a model of the latent \
                                            attention on plain residuals, which the executor does not run yet";
    /// The refusal of a block of experts that reads an earlier block's normed input and whose output is added later (`Moe::input_of`) by a lowering that
    /// does not run one: the CPU reference computes it, and the executor runs it in a model of the latent attention on plain residuals
    /// (`dynamic::lower::latent_moe`, `SHORTCUT`), its other lowerings' blocks reading the norm of the residual they are handed.
    pub const INPUT_OF_NOT_RUN: &'static str = "experts that read an earlier block's normed input and are added after the blocks between (a shortcut), \
                                                outside a model of the latent attention on plain residuals, which the executor does not run yet";
    /// The refusal of experts every token takes, scored by the router after the routed ones (`Moe::sink`) by a lowering that does not run them: the CPU
    /// reference computes them.
    pub const SINK_NOT_RUN: &'static str =
        "experts every token takes, weighed by the router beside the routed ones (shared experts in the router), which the executor does not run yet";
}

/// The derived form, with `shared_average`, `experts_from`, `zero_experts`, `input_of`, `sink`, `conv` and `out_norm` said only where they are set: the other blocks of experts'
/// descriptions read as they did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Moe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Moe");
        s.field("router", &self.router).field("experts", &self.experts).field("expert", &self.expert).field("shared", &self.shared);
        s.field("shared_gate", &self.shared_gate).field("latent", &self.latent);
        if self.shared_average {
            s.field("shared_average", &self.shared_average);
        }
        if let Some(j) = self.experts_from {
            s.field("experts_from", &j);
        }
        if self.zero_experts != 0 {
            s.field("zero_experts", &self.zero_experts);
        }
        if let Some(j) = self.input_of {
            s.field("input_of", &j);
        }
        if self.sink != 0 {
            s.field("sink", &self.sink);
        }
        if let Some(c) = &self.conv {
            s.field("conv", c);
        }
        if let Some(n) = &self.out_norm {
            s.field("out_norm", n);
        }
        s.finish()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ffn {
    Mlp(Mlp),
    Moe(Moe),
}

/// A hashed n-gram embedding added to the residual streams (Ibis's per-layer embedding, Qwen3.8-Flash-Next's `ple`).
///
/// Per position, for each order n of 2..=`order`, the token and the n - 1 tokens before it inside its segment (a segment ends at the
/// token `eos`; a token before the segment's start, or before the sequence, reads as `eos`) hashed: mixed = XOR over p < n of
/// (token_p mult_p), the multipliers from splitmix64 of `seed` + 10007 `index` (`index`: the layer's place among the model's n-gram
/// layers; `vocab` bounds them so no product overflows); each of the order's `heads` tables takes mixed mod its size at its offset (table g
/// of the model's: the (g + 1)-th prime past `base` - 1; the offsets cumulative). The tables' rows concatenated are e [dim]. Then, per
/// stream s of the block's normed input q (the block's `norm_in`, each stream normed on its own): k_s = `norm_key`(`key` e)_s, v =
/// `value` e, gate_s = <k_s, q_s> / sqrt(hidden), made sign(gate_s) sqrt(max(|gate_s|, 1e-6)), g_s = sigmoid(gate_s) v; the output is g +
/// silu(conv(`norm_conv`(g))), a depthwise causal convolution over the streams' channels of `conv` taps `dilation` positions apart; the
/// residual adds it to the streams. Roles: `ngram` [rows, dim / ((order - 1) heads)] (the checkpoint's shards stacked), `key` [streams
/// hidden, dim], `value` [hidden, dim], `norm_key` and `norm_conv` [streams hidden] (their kind `norm`, a stream at a time), `conv`
/// [streams hidden, conv]; and the hash's own int64 tensors, what the parameters make: `ngram_mult` [order], `ngram_sizes`,
/// `ngram_offsets` [(order - 1) heads]. A sequence's state: its last `order` - 1 tokens and the convolution's last (conv - 1) dilation
/// inputs. `form` says where a family's differs (DeepSeek-V4.1's Engram: `NgramForm::Engram`; Hunyuan's: `NgramForm::EngramNormed`); `table` where the
/// tables are held.
#[derive(Clone, Copy, PartialEq)]
pub struct Ngram {
    pub order: usize,
    pub heads: usize,
    pub dim: usize,
    pub base: u64,
    pub vocab: usize,
    pub seed: u64,
    pub index: usize,
    pub eos: u32,
    pub streams: usize,
    pub conv: usize,
    pub dilation: usize,
    pub norm: Norm,
    pub form: NgramForm,
    pub table: TableAt,
}

/// Where an embedding kind's table, read by rows, is held (`Embed::table`, `Ngram::table`): on the GPU, or on the host: the checkpoint's files mapped, a
/// row read alone where the system's page cache does not hold it (no read-ahead: a prompt's rows are at random), each pass's rows gathered by the host and
/// copied up with it, nothing of the table on the GPU. Any description may hold a table there that no GPU holds beside its model (Qwen3.8-Flash-Next's
/// n-gram tables, 95 GiB; its embedding with them). An embedding that is the head too stays on the GPU, which multiplies by it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TableAt {
    #[default]
    Gpu,
    Host,
}

/// Where an n-gram embedding's hash and output differ, by mechanism.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NgramForm {
    /// Segments ended by `eos`, multipliers from splitmix64, a convolution after the gate: as `Ngram` says (Qwen3.8-Flash-Next's).
    Segmented,
    /// DeepSeek-V4.1's Engram: each token first mapped to a compressed vocabulary of `vocab` ids (tokens that normalise alike, one id: a table
    /// the tokenizer makes, the loader's role `ngram_map` [the model's vocabulary], not a checkpoint tensor), and the hash over those ids; the
    /// multipliers numpy's `default_rng(seed)` draws below (2^63 - 1) / vocab / 2, times 2 plus 1 (`seed`: 10007 times the layer's number); no
    /// segments: a position before the sequence reads as `eos` (its pad id) and the end token is a token like another; no convolution (`conv`
    /// 0): the output is g. The key and the value may be one product, role `kv` [(streams + 1) hidden, dim], the keys' rows first.
    Engram,
    /// Hunyuan's n-gram memory: `Engram`'s hash, gate and stream-by-stream add (compressed ids, numpy's multipliers, no segments, no convolution), with
    /// these of its own. The compressed vocabulary is a tensor of the checkpoint (role `ngram_map`, int32 [its length]: a token past its length is its
    /// own id), and the multipliers' bound is of its largest id plus one, (2^63 - 1) / (largest + 1) / 2, not of `vocab`, which is the model's vocabulary;
    /// `seed` is the config's seed plus 10007 times the layer's number counted from 1. A position whose token is `eos` (the pad id) adds nothing to the
    /// streams, and is a token like another in the n-grams of the positions after it. Each table's row is RMS-normed on its own before the products, r
    /// w / sqrt(mean r^2 + f32's epsilon) (role `ngram_norm` [tables row], a table's weights in turn). The keys and the value are products with a bias
    /// (`kv` and `kv_bias` [(streams + 1) hidden], the keys' first). The gate is `Engram`'s on the keys normed by `norm` (`norm_key`) and the streams normed
    /// by the block's `norm_in`, its signed root of 0 being 0. The value is normed with a weight: signal = `value_gamma` v / sqrt(mean v^2 + f32's
    /// epsilon) (role [hidden]); stream s adds (sigmoid(gate_s) + `stream_scale`_s) signal, the scale a value a channel (role [streams hidden]).
    EngramNormed,
}

impl Ngram {
    /// The refusal of Hunyuan's form of the n-gram memory by a lowering of another family's layers: the lowering of the latent attention on streams that do
    /// not mix runs it (`dynamic::lower::latent_streams`), the others the other two forms.
    pub const NORMED_ELSEWHERE: &'static str = "an n-gram memory whose rows and value are normed, with a compressed vocabulary from the checkpoint, \
         which the executor runs beside a latent attention on streams that do not mix alone";
}

/// The derived form, with `form` said only where it is not `Segmented` and `table` only where it is not `Gpu`: descriptions of that form read as they did
/// before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Ngram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Ngram");
        s.field("order", &self.order)
            .field("heads", &self.heads)
            .field("dim", &self.dim)
            .field("base", &self.base)
            .field("vocab", &self.vocab)
            .field("seed", &self.seed)
            .field("index", &self.index)
            .field("eos", &self.eos)
            .field("streams", &self.streams)
            .field("conv", &self.conv)
            .field("dilation", &self.dilation)
            .field("norm", &self.norm);
        if self.form != NgramForm::Segmented {
            s.field("form", &self.form);
        }
        if self.table != TableAt::Gpu {
            s.field("table", &self.table);
        }
        s.finish()
    }
}

/// Per-layer inputs (Gemma 4's E2B and E4B, `hidden_size_per_layer_input`): beside its residual each token carries `layers` vectors of `dim` values, made at
/// the embedding from the token and its scaled embedding e: the token's part `ple_embed`[token] (role [vocab, layers dim]) times sqrt(dim); the context's
/// `ple_proj` e (role [layers dim, hidden]) times hidden^-0.5, each layer's `dim` values normed by `norm` (weight `ple_norm` [dim]); the input their sum
/// times 2^-0.5. A token past `vocab` has no token's part (the context's alone). Without `own` (EmbeddingGemma 2's projection-only inputs) there is no
/// token's part and no table: the input is the context's part alone, not scaled (`vocab` is then the model's). Roles of the model (`Described::extra`).
#[derive(Clone, Copy, PartialEq)]
pub struct PerLayerIn {
    pub dim: usize,
    pub layers: usize,
    pub vocab: usize,
    pub norm: Norm,
    /// The token's own part from its table `ple_embed` (Gemma 4's); false: the context's part alone (EmbeddingGemma 2's).
    pub own: bool,
    /// Where that table is held (`TableAt`; a model without one: `Gpu`).
    pub table: TableAt,
}

impl PerLayerIn {
    /// The refusal of a model with a table of its own cut over GPUs or machines: every stage's layers read the tokens' rows and the scaled embedding, which the first alone makes.
    pub const SPLIT_NOT_RUN: &'static str =
        "per-layer inputs from a table by token (Gemma 4 E2B and E4B) on more than one GPU or machine: this release runs them whole on one GPU";
}

/// The derived form, `own` said only where it is false and `table` only where it is not `Gpu`: the other descriptions read as they did before the fields.
impl std::fmt::Debug for PerLayerIn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("PerLayerIn");
        s.field("dim", &self.dim).field("layers", &self.layers).field("vocab", &self.vocab).field("norm", &self.norm);
        if !self.own {
            s.field("own", &self.own);
        }
        if self.table != TableAt::Gpu {
            s.field("table", &self.table);
        }
        s.finish()
    }
}

/// The gated branch of a per-layer input: o = `proj` (act(`gate` x) input[`layer`]), x the block's input (its `norm_in` `NormKind::Identity`: the residual
/// as it is). Roles `gate` [dim, hidden], `proj` [hidden, dim].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerLayer {
    pub layer: usize,
    pub act: Act,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    Mixer(Mixer),
    Ffn(Ffn),
    Ngram(Ngram),
    PerLayer(PerLayer),
}

impl Body {
    /// The products a block of this kind multiplies by, each the roles whose matrices it stacks by rows into one (q, k and v; gate and up; Gated DeltaNet's
    /// queries, keys and values with its output gate z, and its b with its a), as the executor's lowerings read them: a role in none is no matrix of the
    /// kind (a norm, a convolution, a router, an indexer's tensors). A block has the roles of its own (a layer that reads another's keys and values has no
    /// k or v; a shared expert without a gate no `shared_gate`): a product is those of its roles it has. A block of experts' routed experts (its
    /// `experts_*` roles) are each expert's matrices besides these. None for a kind with no products of this form (the compressed attention, the n-gram
    /// embedding). What a lossy save packs (src/pack.rs `walk`). An attention's gate matrix of its own (`g`, LFM's: a value a
    /// head) is in none, though the dense lowering stacks it after q, k and v with zero rows to 64: its rows are fewer than the library packs alone,
    /// so a save keeps it as saved, and the loader packs it and joins it to the save's pack of q, k and v (src/weights.rs `read_v7_joined`). An attention with a
    /// value residual multiplies its values apart: its queries, keys and gate are one product, as its lowering stacks them, and its values another.
    pub fn products(&self) -> Option<&'static [&'static [&'static str]]> {
        Some(match self {
            // (a value residual's values are a product of another input than the queries', the keys' and the gate's: `Attn::v_res`)
            Body::Mixer(Mixer::Attention(a)) if a.v_res => &[&["q", "k", "g"], &["v"], &["o"]],
            // (a gate scaled a channel before its activation, Dory's: its own product, which the lowering multiplies apart from q, k and v)
            Body::Mixer(Mixer::Attention(a)) if a.gate_scale.is_some() => &[&["q", "k", "v"], &["g"], &["o"]],
            // (keys and values of inputs of their own, Inkling 2's full layers: the queries' input's products together, the keys' and the values' each with
            // its dynamic taps' product)
            Body::Mixer(Mixer::Attention(a)) if a.kv_in => &[&["q", "rel", "g", "sink_proj"], &["k", "k_dconv_proj"], &["v", "v_dconv_proj"], &["o"]],
            // (Inkling 2's sliding layers: every product of the one input together)
            Body::Mixer(Mixer::Attention(a)) if a.rel.is_some() && a.token_sinks => &[&["q", "k", "v", "rel", "g", "sink_proj"], &["o"]],
            // (relative-position logits, Inkling's: their product of the block's input stacked after q, k and v, where the lowering reads it)
            Body::Mixer(Mixer::Attention(a)) if a.rel.is_some() => &[&["q", "k", "v", "rel"], &["o"]],
            Body::Mixer(Mixer::Attention(_)) => &[&["q", "k", "v"], &["o"]],
            Body::Mixer(Mixer::Linear(l)) if l.kind == LinearKind::GatedDeltaNet => &[&["qkv", "gate"], &["beta", "decay"], &["o"]],
            Body::Mixer(Mixer::Linear(_)) => {
                &[&["q", "k", "v"], &["o"], &["decay"], &["decay_a"], &["decay_b"], &["gate"], &["gate_a"], &["gate_b"], &["beta"]]
            }
            Body::Mixer(Mixer::Mla(_)) => &[&["q_a"], &["q_b"], &["q"], &["kv_a"], &["kv_b"], &["g"], &["o"]],
            Body::Mixer(Mixer::Mamba2(_) | Mixer::ShortConv(_)) => &[&["in"], &["o"]],
            Body::Ffn(Ffn::Mlp(_)) => &[&["gate", "up"], &["down"]],
            Body::Ffn(Ffn::Moe(_)) => &[&["latent_down"], &["latent_up"], &["shared_gate", "shared_up"], &["shared_down"]],
            // (the segmented n-gram embedding's key and value, one product as its lowering stacks them (`dynamic::lower::qwen4x`); its table is read by
            // rows, no product)
            Body::Ngram(n) if n.form == NgramForm::Segmented => &[&["key", "value"]],
            // (a per-layer input's branch: its gate, then its projection back, each a product of its own)
            Body::PerLayer(_) => &[&["gate"], &["proj"]],
            Body::Mixer(Mixer::Compressed(_)) | Body::Ngram(_) => return None,
        })
    }
}

/// Muse's gated residual X = a X + b O, the factors from role `res_gate` [hidden] and the temperature: with w = res_gate / temperature, b = sigmoid(w) and
/// a = sqrt(max((1 - b)(1 + b), 1e-3)) (`reference::residual_gate`), a channel each, in fp32.
#[derive(Clone, Copy, PartialEq)]
pub struct GateP {
    pub temperature: f32,
    /// The residual's factor with no floor under (1 - b)(1 + b): a = sqrt(1 - b^2) whatever b is (Ergo's `ErgoResidualGate`, which writes it
    /// sqrt(1 + sigmoid(w)) exp(-softplus(w) / 2), the same function). False: Muse's floor of 1e-3.
    pub unfloored: bool,
    /// The gate as the GGUF converter folds it into the block (Ergo's GGUF files, `gguf_arch::Row::merged`): role `res_gate` holds the residual's factor
    /// a itself (sqrt(1 - b^2), computed and stored by the converter), and b is already in the weight of the block's output norm (w b): x = a x +
    /// norm(o). The release's w and b cannot be had back from the file; this is the file's model, not the release's.
    pub merged: bool,
}

impl GateP {
    /// Muse's gated residual at `temperature`: its residual's factor floored.
    pub const fn muse(temperature: f32) -> GateP {
        GateP { temperature, unfloored: false, merged: false }
    }
}

/// The derived form, with `unfloored` said only where it is set: Muse's descriptions read as they did before the field (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for GateP {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("GateP");
        s.field("temperature", &self.temperature);
        if self.unfloored {
            s.field("unfloored", &self.unfloored);
        }
        if self.merged {
            s.field("merged", &self.merged);
        }
        s.finish()
    }
}

/// n residual streams mixed per block: mHC (GLM-5.3, DeepSeek-V4). The block's input is a weighted sum of the streams; its output is
/// spread back over them with the Sinkhorn-projected mixing of the streams. Roles `hc_fn` [(2 + n) n, n hidden], `hc_base` [(2 + n) n],
/// `hc_scale` [3]. Ibis's gated residuals are the other rule of several streams (`GatedStreamsP`). Streams that keep apart (`apart`: Hunyuan's) are
/// this kind without the mixing: `hc_fn` [2 n, n hidden], `hc_base` [2 n], `hc_scale` [2].
#[derive(Clone, Copy, PartialEq)]
pub struct StreamsP {
    pub streams: usize,
    pub sinkhorn_iters: usize,
    /// hc_eps
    pub eps: f32,
    /// The weightless RMS norm of the flattened streams before the mixing weights.
    pub norm_eps: f32,
    /// Where the mixing rounds: `Once`, the release's fp32 mixing projection and update, each result rounded once, the collapse's norm
    /// the weight times the normed value rounded once (DeepSeek-V4); `Twice`, transformers' bf16 tensors between operations: a bf16
    /// projection, post and comb rounded before they weigh, each term of the update rounded, the collapse's norm rounding the normed
    /// value before its weight (GLM-5.3-Flash). The final collapse and norm (`Collapse::Weighted`, `Collapse::Mean`) round as the blocks'.
    pub rounding: Rounding,
    /// Lagged mHC (DeepSeek-V4.1): the block's input is the streams weighed by the previous lagged block's input weights (`pre`), the first
    /// block's by one-hot weights on stream 0 (the streams being copies of the embedding, its embedding unscaled); the weights the block's own
    /// projection makes go to the next block (the model's last ones to the head: `Collapse::LastPre`). Its output's weights and the streams'
    /// mixing are its own, as mHC's.
    pub lagged: bool,
    /// The weightless norm's epsilon outside the root: the flattened streams times 1 / (sqrt(mean x^2) + norm_eps), where the others' is
    /// 1 / sqrt(mean x^2 + norm_eps) (ERNIE's residual streams, in its blocks and in its hyper-head: `Collapse::Weighted` norms as the model's streams do).
    pub eps_outside: bool,
    /// Streams that do not mix with each other (Hunyuan's independent hyper-connections): no mixing matrix and no Sinkhorn pass (`sinkhorn_iters` 0),
    /// so the roles hold an input weight and an output weight a stream and two scales. With w = (`hc_fn` x) r, x the token's flattened streams and r
    /// their weightless norm's factor (the product first, then the factor): the block's input is sum_i pre_i x_i, pre_i = sigmoid(w[i] scale[0] +
    /// base[i]) + eps, as mHC's; stream i then adds post_i times the block's output to itself, post_i = this magnitude times sigmoid(w[n + i] scale[1]
    /// + base[n + i]) + eps (mHC's is 2 sigmoid, no eps, beside the mix of the streams). None: mHC's.
    pub apart: Option<f32>,
}

impl StreamsP {
    /// The refusal of streams that do not mix by a lowering whose streams are mHC's (beside the Kimi delta attention, or a compressed attention): the
    /// CPU reference computes them, and the executor runs them around a latent attention alone (`dynamic::lower::latent_streams`).
    pub const APART_NOT_RUN: &'static str =
        "residual streams that do not mix with each other beside a mixer that is not a latent attention, which the executor does not run yet";

    /// The refusal of streams whose norm has its epsilon outside the root: the CPU reference computes it, the executor's kernels the other form.
    pub const EPS_OUTSIDE_NOT_RUN: &'static str =
        "residual streams whose norm has its epsilon outside the root (1 / (rms + eps)), which the executor does not run yet";

    /// The factor of the streams' weightless norm for one token's flattened streams `x` (`eps_outside`).
    pub fn norm_factor(&self, x: &[f32]) -> f32 {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        if self.eps_outside {
            1.0 / (mean.sqrt() + self.norm_eps)
        } else {
            1.0 / (mean + self.norm_eps).sqrt()
        }
    }
}

/// The derived form, with `lagged`, `eps_outside` and `apart` said only where they are set: the other blocks' descriptions read as before the fields (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for StreamsP {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("StreamsP");
        s.field("streams", &self.streams)
            .field("sinkhorn_iters", &self.sinkhorn_iters)
            .field("eps", &self.eps)
            .field("norm_eps", &self.norm_eps)
            .field("rounding", &self.rounding);
        if self.lagged {
            s.field("lagged", &self.lagged);
        }
        if self.eps_outside {
            s.field("eps_outside", &self.eps_outside);
        }
        if let Some(m) = &self.apart {
            s.field("apart", m);
        }
        s.finish()
    }
}

/// Kimi-K3's depth mix: a block's input is a softmax mix of the sources so far (the embedding and each completed group of layers'
/// sum) and the current group's partial sum, scored by the query `mix_norm` * `mix_proj` (roles, [hidden]) against each source's RMS
/// norm; the block's output adds to the partial sum. The executor keeps the sources: a block that `starts` a group first closes the
/// partial sum into a source.
///
/// Inkling 2's block attention residuals are this rule in another form (`normed`): each source (and the partial sum) normed by its RMS with no weight
/// (eps `NORMED_MIX_EPS`, in f32), scored q . n / sqrt(hidden) by a learned query q (role `mix_query` [queries, hidden], fp32), and the softmax of the
/// scores weighing the NORMED sources' sum. Its groups are of `n_layers_per_attn_res_block` layers; the first layer's attention, which no group precedes,
/// reads the embedding as it is (no `mix_query`). With `queries` 3 the block reads three mixes of the same sources, each by its own query (the rows of
/// `mix_query` in turn): its attention's queries', keys' and values' inputs (`Attn::kv_in`).
#[derive(Clone, Copy, PartialEq)]
pub struct DepthMixP {
    pub starts: bool,
    pub normed: bool,
    pub queries: usize,
}

/// The weightless RMS norm's epsilon of the normed depth mix (`DepthMixP::normed`): Inkling 2's `Inkling2UnweightedRMSNorm()` default, whatever the model's.
pub const NORMED_MIX_EPS: f32 = 1e-6;

impl DepthMixP {
    /// Kimi-K3's depth mix (one query, the sources as they are weighed), the block opening a group of layers where it `starts` one.
    pub const fn kimi(starts: bool) -> DepthMixP {
        DepthMixP { starts, normed: false, queries: 1 }
    }

    /// The refusal of the normed depth mix (`normed`, Inkling 2's block attention residuals) by a lowering that does not run it: the CPU reference computes it.
    pub const NORMED_NOT_RUN: &'static str = "residuals mixed by attention over blocks of layers, each source normed and the mix of the normed sources \
                                              (block attention residuals), which the executor does not run yet";
}

/// The derived form, with `normed` and `queries` said only where they are set: Kimi-K3's descriptions read as they did before the fields (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for DepthMixP {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("DepthMixP");
        s.field("starts", &self.starts);
        if self.normed {
            s.field("normed", &self.normed);
        }
        if self.queries != 1 {
            s.field("queries", &self.queries);
        }
        s.finish()
    }
}

/// Ibis's gated residuals (Qwen3.8-Flash-Next's `GatedResidual`): `streams` copies of the hidden width, flattened. The block's `norm_in`
/// (role [streams hidden], a weight a stream) norms each stream on its own (n), and there is no other pre-norm; the block's input is the
/// mean over the streams of m_s n_s, m = sigmoid(`mix_up` silu(`mix_down` n / streams)) a value per stream and channel; after the block
/// each stream s adds w_s o, w = 2 sigmoid(`inject` n / streams). No mixing of the streams with each other (mHC's has). Roles `mix_down`
/// [lowrank, streams hidden], `mix_up` [streams hidden, lowrank], `inject` [streams, streams hidden].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedStreamsP {
    pub streams: usize,
    pub lowrank: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Residual {
    Add,
    /// Granite's residual multiplier.
    AddScaled(f32),
    Gated(GateP),
    Streams(StreamsP),
    GatedStreams(GatedStreamsP),
    DepthMix(DepthMixP),
    /// x = (x + o) s with the scalar of role `res_scale` [1]: gemma-4's per-layer scalar after the feed-forward block.
    AddThenScale,
    /// Both terms times a constant: x = `keep` x + `add` o (Beam's depth-scaled residual: its add number i, counted from 2 at the first layer's attention,
    /// keeps the residual times sqrt((i - 1) / i) and adds the block's output times 1 / sqrt(i), so every add leaves the residual's scale as it was). The
    /// constants are the builder's, in fp32 (a Python number beside a bf16 tensor on a GPU: the number in fp32, the product rounded to bf16).
    Mixed {
        keep: f32,
        add: f32,
    },
    /// The parallel block (Cohere's: Command A+'s and North's): this block's body and the next block's both read the input this block's norm makes of the
    /// residual as it was before either of them, and the residual adds both outputs, this block's first, x + o + o' (transformers' `residual +
    /// hidden_states_attention + hidden_states_mlp`, summed left to right). The next block has no norm of its own: its `norm_in` is `Norm::identity` (no
    /// role) and it takes this block's normed input as it is; its rule is the plain add. A mixer's block, the next a feed-forward's; no norm after either.
    Parallel,
    /// The normalized residual of nGPT (Dory's): the residual is first replaced by the block's own norm of it (its `norm_in`, a weightless L2 norm:
    /// the block's input is that norm too), then moved toward the block's output (after its `norm_out`) at a learned rate a channel: x = n + |r s| (o -
    /// n), n the norm of x, r the role `rate` [hidden] and s this `scale` (the release's `ngpt_alpha_init / initializer_range`, in fp32). The next
    /// block's norm takes the result back to the unit sphere: the residual is not normed after the step.
    Lerp {
        scale: f32,
    },
}

impl Residual {
    /// The refusal of a parallel block (`Residual::Parallel`) by a lowering that does not run one: the CPU reference computes it, and the executor runs it in a
    /// model of plain residuals, one attention and one feed-forward a layer (`dynamic::lower::dense`).
    pub const PARALLEL_NOT_RUN: &'static str =
        "a parallel block (attention and the feed-forward on one normed input, both added in one step) outside a model of \
                                                 plain residuals of one attention and one feed-forward a layer, which the executor does not run yet";

    /// The refusal of the normalized residual (`Residual::Lerp`) by a lowering that does not run it: the CPU reference computes it, and the executor runs
    /// it in a model of one attention and one gated MLP a layer, every block of it (`dynamic::ngpt`, which the dense lowering hands such a model).
    pub const LERP_NOT_RUN: &'static str = "the normalized residual (the residual normed, then moved toward the block's normed output at a learned rate a \
                                            channel) outside a model of one attention and one gated MLP a layer, which the executor does not run yet";

    /// The roles the residual reads around its block's body (the block's norms `norm_in` and `norm_out` beside them).
    pub fn roles(&self) -> &'static [&'static str] {
        match self {
            Residual::Lerp { .. } => &["rate"],
            Residual::Add | Residual::AddScaled(_) | Residual::Mixed { .. } | Residual::Parallel => &[],
            Residual::Gated(_) => &["res_gate"],
            Residual::Streams(_) => &["hc_fn", "hc_base", "hc_scale"],
            Residual::GatedStreams(_) => &["mix_down", "mix_up", "inject"],
            Residual::DepthMix(p) if p.normed => &["mix_query"],
            Residual::DepthMix(_) => &["mix_norm", "mix_proj"],
            Residual::AddThenScale => &["res_scale"],
        }
    }
}

/// Norm roles in a block: `norm_in`, `norm_out`.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub norm_in: Norm,
    pub body: Body,
    /// Sandwich (Gemma 4, Muse) or post-norm (OLMo 2).
    pub norm_out: Option<Norm>,
    pub residual: Residual,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Embed {
    /// Gemma: x sqrt(hidden).
    pub scale: f32,
    /// A norm of the embedding (Muse: weightless RMS; Inkling: RMS times its weight, the model's role `embed_norm` [hidden]).
    pub norm: Option<Norm>,
    /// Residual streams the embedding is copied into (mHC: 4); 1 for a plain residual.
    pub streams: usize,
    /// The per-layer inputs made beside the residual (Gemma 4's E2B, E4B).
    pub per_layer: Option<PerLayerIn>,
    /// Where its table is held (`TableAt`).
    pub table: TableAt,
    /// Hashed n-gram tables averaged with the token's row (LongCat-Flash-Lite's): `NgramMean`.
    pub ngram: Option<NgramMean>,
}

/// A hashed n-gram embedding averaged with the word embedding (LongCat-Flash-Lite's): `splits` tables for each order o of 2..=`order`, table i = (o - 2)
/// `splits` + j of `base` + 2 i + 1 rows, each row hidden / ((order - 1) splits) values with a projection of its own to the hidden width. A token t with the
/// tokens t_1, t_2, ... before it in its sequence reads row (t + sum over d of 1..o of t_d (`radix`^d mod rows)) mod rows of each table of order o, the sum
/// in int64; the walk back stops at the sequence's start and before an earlier token `eos` (that token and those before it add nothing; a token that is
/// `eos` itself reads its own n-grams, as SGLang's kernel and unsloth's reader take it; vLLM's kernel gives that token row 0 of every table). The
/// embedding is (word + sum over the tables of projection_i row_i) / (1 + (order - 1) splits), before the embedding's scale and norm. Roles of the model
/// (`Described::extra`): `ngram` [the tables' rows summed, hidden / tables] (the tables stacked in order), `ngram_proj` [tables hidden, hidden / tables]
/// (the projections stacked in order). A sequence's state: its last `order` - 1 tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramMean {
    pub order: usize,
    pub splits: usize,
    pub base: u64,
    pub radix: u64,
    pub eos: u32,
    /// Where the tables are held (`TableAt`).
    pub table: TableAt,
}

impl NgramMean {
    /// The refusal of the averaged n-gram embedding by a lowering that does not run it: the CPU reference computes it (`reference::ngram::mean`), and the
    /// executor runs it in a model of the latent attention on plain residuals (`dynamic::lower::latent_moe`: the tables' rows gathered by the host,
    /// `NgramRows::mean`, a product a table, their adds and the mean's scale before the first norm).
    pub const NOT_RUN: &'static str = "a hashed n-gram embedding averaged with the word embedding (a table an order and a split, each row projected), \
                                       outside a model of the latent attention on plain residuals, which the executor does not run yet";

    /// The tables: (order - 1) splits.
    pub fn tables(&self) -> usize {
        (self.order - 1) * self.splits
    }
}

/// The derived form, with `per_layer` and `ngram` said only where they are set and `table` only where it is not `Gpu`: the other descriptions read as they did before the
/// fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Embed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Embed");
        s.field("scale", &self.scale).field("norm", &self.norm).field("streams", &self.streams);
        if let Some(p) = &self.per_layer {
            s.field("per_layer", p);
        }
        if self.table != TableAt::Gpu {
            s.field("table", &self.table);
        }
        if let Some(g) = &self.ngram {
            s.field("ngram", g);
        }
        s.finish()
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Head {
    pub tied: bool,
    pub softcap: Option<f32>,
    /// The logits' factor before the soft-cap (Muse's output multiplier).
    pub scale: f32,
    /// How the residual becomes the final norm's input.
    pub collapse: Collapse,
    /// Where the logits round to bf16: `F32` nowhere; `Once` the product's output alone; `Twice` a bf16 tensor between operations, as
    /// transformers' head of a bf16 model makes them: the product's output, then the scale's product and each of the soft-cap's three operations
    /// (the division, the tanh, the product) rounded (Gemma 4 as released: models/gemma4/modeling_gemma4.py takes `lm_head`'s bf16 output through
    /// `/ cap`, `tanh`, `* cap`; vLLM's head in the model's type does the same).
    pub rounding: Rounding,
    /// The logits' four-part correction (ERNIE's `multimax` on its head), after the scale and the soft-cap, with the model's roles `logit_ranges` [4]
    /// (r) and `logit_ts` [4] (t): y = x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, the four terms added in that
    /// order. Where the head rounds `Twice` every operation of it rounds to bf16: each relu, each square, each product by a t, each sum (a bf16
    /// tensor between operations, as the family's one reader computes it). A draft head's logits take it too, before its own biases.
    pub correction: bool,
    /// The logits scaled a vocabulary entry (Dory's `DoryLMHead`): logit v times logit_scale[v] f after the product (rounded where the head rounds it),
    /// before the head's `scale` and soft-cap, with the model's role `logit_scale` [vocab] and f this factor (the release's `1 / initializer_range`), in
    /// fp32. None elsewhere.
    pub vocab_scale: Option<f32>,
    /// Vocabulary entries [from, to) the model never writes: their logits are `Head::MASKED` after everything else of the head, so no sampler picks one
    /// and none has a probability. Inkling's and Inkling 2's rows past `unpadded_vocab_size` (the head's padding, which transformers' and llama.cpp's
    /// readers drop), Alpamayo 2 Super's trajectory tokens (prompts hold them; vLLM's reader masks their logits). None elsewhere.
    pub masked: Option<(u32, u32)>,
}

impl Head {
    /// A masked entry's logit (`masked`): the bf16 value of the bytes fe fe, -1.984375 x 2^126, which the executor writes with a byte fill over the
    /// entries' logits. Its probability is 0 in f32 beside any logit a head makes, and it is a number, where a log-probability must be one.
    pub const MASKED: f32 = f32::from_bits(0xfefe_0000);
    /// The refusal of a head with masked entries (`masked`) by a lowering that does not mask them: the dense lowering and Inkling 2's do.
    pub const MASK_NOT_RUN: &'static str = "vocabulary entries the head never writes, which this layout of the executor does not mask yet";
    /// The refusal of a head whose logits take the four-part correction: the CPU reference computes it, the executor's head is the product, its scale and its cap.
    pub const CORRECTION_NOT_RUN: &'static str = "the logits' four-part correction, which the executor does not run yet";
    /// The refusal of logits scaled a vocabulary entry (`vocab_scale`) by a lowering whose head does not scale them: the CPU reference computes it, the
    /// executor's head scales them in a model of the normalized residual (`dynamic::ngpt`).
    pub const VOCAB_SCALE_NOT_RUN: &'static str =
        "the logits scaled a vocabulary entry, outside a model of the normalized residual, which the executor does not run yet";
}

/// The derived form, with `rounding` said only where the logits round, `correction` only where they are corrected and `masked` only where entries are: the other heads' descriptions
/// read as they did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Head");
        s.field("tied", &self.tied).field("softcap", &self.softcap).field("scale", &self.scale).field("collapse", &self.collapse);
        if self.rounding != Rounding::F32 {
            s.field("rounding", &self.rounding);
        }
        if self.correction {
            s.field("correction", &self.correction);
        }
        if let Some(f) = &self.vocab_scale {
            s.field("vocab_scale", f);
        }
        if let Some(m) = &self.masked {
            s.field("masked", m);
        }
        s.finish()
    }
}

/// The residual stream(s) into the final norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Collapse {
    /// The one stream.
    None,
    /// The streams' mean (GLM-5.3-Flash).
    Mean,
    /// The depth mix of every source with the model's roles `out_mix_norm`, `out_mix_proj` (Kimi-K3).
    DepthMix,
    /// The normed depth mix (`DepthMixP::normed`) of every source by the model's role `out_mix_query` [hidden] (Inkling 2's `final_input`).
    NormedMix,
    /// DeepSeek-V4's hyper-head: a weighted sum of the streams, the weights sigmoid(`out_hc_fn` rms(streams) `out_hc_scale` +
    /// `out_hc_base`) + eps (roles [n, n hidden], [1], [n]); rms the weightless norm of the flattened streams at `norm_eps`, its epsilon where the model's
    /// streams have theirs (`StreamsP::eps_outside`). Over streams that keep apart (`StreamsP::apart`) the product is of the streams as they are and the
    /// norm's factor multiplies it after, as their blocks' weights are made.
    Weighted { eps: f32, norm_eps: f32 },
    /// Ibis's final mixer: the gated residuals' input mix (`GatedStreamsP`) with the model's roles `out_mix_down`, `out_mix_up`, each stream
    /// normed by the final norm (its weight [n hidden], a stream's each) before the mix, and no norm after it.
    GatedMix,
    /// Lagged mHC's (DeepSeek-V4.1, no hyper-head): the streams weighed by the last block's own input weights (`StreamsP::lagged`).
    LastPre,
}

/// A draft head: a few blocks after a projection of [embedding of the next token, the model's last hidden state] (R6); or DSpark's form
/// (`dspark`), whose blocks draft a block of tokens in one pass; `input` says how the head takes the model's state and the next token.
#[derive(Clone, PartialEq)]
pub struct MtpHead {
    pub blocks: Vec<Block>,
    pub norm_embed: Norm,
    pub norm_hidden: Norm,
    pub final_norm: Norm,
    pub dspark: Option<DSpark>,
    pub input: MtpInput,
}

/// How a draft head (`MtpHead`) takes the model's state and the next token's embedding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MtpInput {
    /// `eh_proj` [hidden, 2 hidden] of [norm_embed(embedding), norm_hidden(hidden)] (the embedding first), the model's final normed hidden state the
    /// head continues; its blocks on one residual stream, then `final_norm` into the model's head (DeepSeek-V3's form).
    Joined,
    /// The model's last residual streams (n of the hidden width, before its collapse): norm_hidden over the n hidden values as one vector, each
    /// stream's part by `fc_hidden` [hidden, hidden], `fc_embedding` [hidden, hidden] of norm_embed(embedding) added to every stream; the head's
    /// blocks on those streams (the model's residual rule), its streams after them the next draft's input; then the model's collapse with the
    /// head's own roles (`Collapse::GatedMix`: `final_norm` on each stream, `out_mix_down`, `out_mix_up`) into the model's head (Qwen3.8-Flash-Next's
    /// `residual_linear_shared` head: vLLM models/qwen4_exp/nvidia/mtp.py, SGLang models/qwen4_exp_mtp.py).
    Streams,
}

/// The derived form, with `input` said only where it is not `Joined`: the other heads' descriptions read as they did before the field (the digests
/// of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for MtpHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("MtpHead");
        s.field("blocks", &self.blocks)
            .field("norm_embed", &self.norm_embed)
            .field("norm_hidden", &self.norm_hidden)
            .field("final_norm", &self.final_norm)
            .field("dspark", &self.dspark);
        if self.input != MtpInput::Joined {
            s.field("input", &self.input);
        }
        s.finish()
    }
}

/// DSpark (DeepSeek-V4's 0731 release, DeepSeek-V4.1): `block` tokens drafted in one pass, the anchor (the last token the target chose) then
/// `block` - 1 `noise` tokens, each position predicting the next. The context: main_x = `main_norm`(`main_proj` [hidden, targets hidden] of the
/// target's streams at the layers `targets`, before each or after it (`after`), concatenated) at each position before the anchor; each draft layer's keys (= values) of
/// the context are its own `kv` product of main_x, normed and rotated at the position. The head's blocks are the model's decoder layers with
/// the window alone (`Comp` of ratio 0), their queries attending to the context keys in the window and to every token of the block (not
/// causal inside it); then the streams' collapse (the model's: a hyper-head of the head's own `out_hc_*` roles, or lagged mHC's last weights),
/// `final_norm`, the model's head: the base logits. Sequentially, position j's logits add `markov_head` [vocab, rank] `markov_embed`[prev]
/// ([vocab, rank]: the Markov embedding of the token before it, the anchor at j = 0) and the token is chosen; with `confidence`,
/// sigmoid(`confidence` [1, hidden + rank] [pre-norm hidden, Markov embedding]) estimates its acceptance.
#[derive(Clone, PartialEq)]
pub struct DSpark {
    pub block: usize,
    pub noise: u32,
    pub targets: Vec<usize>,
    pub markov_rank: usize,
    pub confidence: bool,
    /// Where a target layer's features are read, the mean over the streams either way: false, the streams the layer's attention reads (before the
    /// layer: DeepSeek-V4.1's); true, the streams the layer leaves (after its feed-forward: DeepSeek-V4's, ERNIE's).
    pub after: bool,
    /// The parts of a DFlash drafter (`DFlash`), whose block is laid out and chosen from in its own way. None: DSpark's.
    pub flash: Option<DFlash>,
}

/// What a DFlash or DFlash2 drafter's block has that DSpark's has not. Its context is DSpark's (main_x = `main_norm`(`main_proj` [the hidden states of the
/// target's layers `DSpark::targets`, side by side])), its blocks plain attentions and gated MLPs on one residual stream: each attention's keys and values
/// of the context are its own `k` and `v` products of main_x, normed and rotated at the context's position, and its rows read every key of the block, those
/// after them too (`Attn::two_sided` under a window, which counts from each row's own position), but in the layers `causal` names.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash {
    /// Each noise row predicts the token at its own position, the anchor's row none: a block of n rows drafts n - 1 tokens. False: every row predicts the
    /// token after its own, the anchor's the first (DSpark's layout): n tokens.
    pub fill: bool,
    /// The drafter's layers in which a row of the block reads no row after it. The context comes before every row and is read by all.
    pub causal: Vec<usize>,
    /// The convolutions over the block's rows around each block's body. None: none.
    pub conv: Option<BlockConv>,
    /// The choice among pairs of candidates. None: each row's largest logit, whatever the other rows choose.
    pub pairs: Option<PairPick>,
    /// The factor on the embedding rows of the anchor and the noise.
    pub embed_scale: f32,
    /// The drafter's own arithmetic on the model's head's product: the factor, then cap tanh(z / cap) where it has a cap. The model's own (its scale, its
    /// cap) is not applied.
    pub logit_scale: f32,
    pub logit_cap: Option<f32>,
    /// Beside a model of several residual streams: what a target layer leaves is read as the one row that the next layer's first mixer makes of the streams (after an n-gram embedding before it),
    /// and after the model's last layer as its final mixer's. False: as the streams' mean. A model of one residual has that alone.
    pub mixed: bool,
}

/// The convolution a DFlash2 block has on either side of its body, over the rows of the drafted block: y[row][c] = the sum over the taps t of
/// (`conv_base`[side][t][c] + w[side][t][c / group]) x[row - t][c], no tap before the block's first row, in f32. Side 0 is of the body's
/// normed input, side 1 of its output. w = `conv_proj` [2 taps hidden/group, hidden] of the normed input before side 0, a row's own, serves both sides.
/// Roles of each block: `conv_base` [2, taps, hidden], `conv_proj`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockConv {
    pub taps: usize,
    pub group: usize,
}

/// A DFlash2 drafter's choice of its tokens, left to right: each row's `top` tokens of the largest logits are its candidates, and candidate c after the
/// token p chosen before it (the anchor at first) scores logit(c) + the sum over the rank of `pair_before`[p] (`pair_hidden` h) `pair_after`[c], h the
/// row's final normed state; the largest is the token. Roles of the drafter: `pair_hidden` [rank, hidden], `pair_before` and `pair_after` [vocab, rank].
///
/// A DSpark drafter of plain layers has the same choice without the row's state (`state` false, no `pair_hidden`): its Markov head, whose `markov_w1` is `pair_before` and
/// `markov_w2` is `pair_after`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairPick {
    pub rank: usize,
    pub top: usize,
    /// The row's state is a factor of the score.
    pub state: bool,
}

impl DSpark {
    /// The refusal of a drafter beside a model whose logits take the four-part correction (`Head::correction`): its base logits are that head's, which the
    /// executor's block of drafts does not make.
    pub const CORRECTED_NOT_RUN: &'static str = "a drafter of a model whose logits take the four-part correction, which the executor does not run yet";

    /// The tokens one pass drafts.
    pub fn guesses(&self) -> usize {
        self.block - self.flash.as_ref().is_some_and(|f| f.fill) as usize
    }
}

/// The derived form, with `after` and `flash` said only where they are set: the other drafters' descriptions read as they did before the field (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for DSpark {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("DSpark");
        s.field("block", &self.block).field("noise", &self.noise).field("targets", &self.targets).field("markov_rank", &self.markov_rank);
        s.field("confidence", &self.confidence);
        if self.after {
            s.field("after", &self.after);
        }
        if let Some(f) = &self.flash {
            s.field("flash", f);
        }
        s.finish()
    }
}

/// A vision tower: the Qwen-VL vision transformer (Qwen3.8-Flash-Next's `Qwen4ExpVisionModel`). An image's patches of `channels` x `frames` x `patch` x `patch`
/// pixels projected to `hidden` (role `patch`, a bias), plus the learned position table of `table` x `table` rows (role `pos`) resampled bilinearly (corners
/// aligned) to the image's grid of patches; `blocks` pre-norm blocks (LayerNorms with a bias, eps `eps`) of full attention over the image's patches (`heads` of
/// hidden / heads, q, k and v one product with a bias, a 2-D axial rotary: a quarter of a head's channels turning by the patch's row, a quarter by its column,
/// twice over (`rotate_half`), frequencies theta^(-4j / head) for `theta`) and of an MLP (`inter` neurons, `act`, biases); then the merger: a LayerNorm, each
/// `merge` x `merge` block of patches as one row, two products with a bias and a GELU (erf) between, into `out` (the text model's width): the image's tokens,
/// `image_token` in the text, one a row, in their blocks' order. Its tensors are the description's `vision` roles (`names::part::VISION`, `VISION_BLOCK`).
/// In the text its tokens take M-RoPE positions (the attention's `Rope::mrope`): see `vision::positions`.
///
/// With `deep` (Qwen3-VL's deepstack, North's): after each block it names, a merger of its own reads the patches' rows: each `merge` x `merge` block
/// of them as one row, a LayerNorm with a bias of that row (eps `eps`), then the merger's two products with the GELU (erf) between (roles
/// `deep{k}_norm`, `deep{k}_norm_bias`, `deep{k}_up`, `deep{k}_down` and their `_bias`). The image then gives the text 1 + `deep.len()` sets of rows,
/// the merger's first: the image's tokens' embeddings are set 0's rows, and set k's rows (k >= 1) are added to the residual at the image's tokens
/// after the text model's layer k - 1, before layer k reads it.
///
/// Ling 3's (`disable_merger_proj`) has a merger that is its LayerNorm alone and a projector beside the tower, the same two products with the GELU (erf)
/// between, of another width there (`mid`, the text's): one merger here, its products the projector's tensors.
#[derive(Clone, PartialEq)]
pub struct VisionDesc {
    pub blocks: usize,
    pub hidden: usize,
    pub heads: usize,
    pub inter: usize,
    pub act: Act,
    pub channels: usize,
    pub patch: usize,
    pub frames: usize,
    pub merge: usize,
    pub out: usize,
    pub table: usize,
    pub theta: f64,
    pub eps: f32,
    pub image_token: u32,
    /// The blocks after which a deepstack merger reads the rows, in order (empty: none).
    pub deep: Vec<usize>,
    /// The text the chat's image part is written as before the template runs (`kinds::Splice::place`'s, for this tower).
    pub place: &'static str,
    /// The rows between the merger's two products are this wide: a block of patches' row (`hidden` x `merge`^2), or the projector's own width (Ling 3's).
    pub mid: usize,
    /// An image's rows and columns take positions about the image's own (Ling 3's `get_rope_index`): from position p, a token at row r and column c of
    /// rows x columns takes (p, p + r - (rows - 1) / 2, p + c - (columns - 1) / 2), below 0 near a prompt's start, and the text after it goes on from
    /// p + 1. False: (p, p + r, p + c), and the text after it from p + the larger of the two.
    pub centred: bool,
}

/// An image's place in the text as Qwen's chat templates write it (the Qwen-VL tower's place where a family says no other).
pub const QWEN_IMAGE_PLACE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The derived form, with `deep`, `place`, `mid` and `centred` said only where they are not Qwen3.8-Flash-Next's (none, and Qwen's place): its description reads as
/// it did before the fields (the digests of tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for VisionDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("VisionDesc");
        d.field("blocks", &self.blocks).field("hidden", &self.hidden).field("heads", &self.heads).field("inter", &self.inter).field("act", &self.act);
        d.field("channels", &self.channels).field("patch", &self.patch).field("frames", &self.frames).field("merge", &self.merge).field("out", &self.out);
        d.field("table", &self.table).field("theta", &self.theta).field("eps", &self.eps).field("image_token", &self.image_token);
        if !self.deep.is_empty() {
            d.field("deep", &self.deep);
        }
        if self.place != QWEN_IMAGE_PLACE {
            d.field("place", &self.place);
        }
        if self.mid != self.hidden * self.merge * self.merge {
            d.field("mid", &self.mid);
        }
        if self.centred {
            d.field("centred", &self.centred);
        }
        d.finish()
    }
}

impl VisionDesc {
    /// The sets of rows an image gives the text: the merger's, then one a deepstack merger.
    pub fn sets(&self) -> usize {
        1 + self.deep.len()
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// A patch's pixels, as the patch product reads them: channels x frames x patch x patch.
    pub fn patch_dim(&self) -> usize {
        self.channels * self.frames * self.patch * self.patch
    }
}

/// A vision tower of stages, each a described kind (LFM3-VL's is the first, Granite Vision's the second, MiniCPM-V 4.7's the third): an image's patches
/// (`patches`, of the whole image, of its `tiles` or of its `slices`) made rows of `hidden` (`embed`), the rows through `layers` in order, then the `projector` into the text model's width and
/// the `splice` of its rows into the text. What a stage is not said to do, it does not: no class token, no position added to the rows but where the
/// patch stage says one. Its tensors are the description's `vision` roles (`names::part::TOWER`, `TOWER_ATTENTION`, `TOWER_CONV`, a layer's by its
/// mixer; `names::part::TILE_TOWER` and its parts for a tower of tiles). The CPU reference is src/runtime/reference/tower.rs; the executor's is
/// src/tower.rs.
///
/// Its `Debug` text is what a description's digest is made of (`addfamily::digests`): a tower with no tiles and an MLP projector is written as it was
/// before a tower could have either, so that its recorded digest stands.
#[derive(Clone, PartialEq)]
pub struct TowerDesc {
    pub patches: Patches,
    pub hidden: usize,
    pub embed: PatchEmbed,
    pub layers: Vec<TowerLayer>,
    pub projector: TowerOut,
    pub splice: Splice,
    /// The image read as tiles (None: the whole image resized, `patches` its cut).
    pub tiles: Option<Tiles>,
    /// The image read as a thumbnail and slices (None: as `tiles` says).
    pub slices: Option<Slices>,
    /// The image read as crops and an overview (None: as `tiles` and `slices` say).
    pub crops: Option<Crops>,
    /// The image read as crops and an overview laid out as lines (None: as the fields above say).
    pub views: Option<Views>,
}

impl std::fmt::Debug for TowerDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("TowerDesc");
        d.field("patches", &self.patches)
            .field("hidden", &self.hidden)
            .field("embed", &self.embed)
            .field("layers", &self.layers)
            .field("projector", &self.projector)
            .field("splice", &self.splice);
        if let Some(t) = &self.tiles {
            d.field("tiles", t);
        }
        if let Some(s) = &self.slices {
            d.field("slices", s);
        }
        if let Some(c) = &self.crops {
            d.field("crops", c);
        }
        if let Some(v) = &self.views {
            d.field("views", v);
        }
        d.finish()
    }
}

/// An image read as crops and an overview whose rows are laid out as lines (Unlimited OCR's processor, vLLM's `DeepseekOCRProcessor`; `vision::ViewCut` has
/// its arithmetic): the overview the whole image fitted into a square of `whole` pixels keeping its shape, the rest gray; before it, where a side of the
/// image is over `side` pixels, its crops, the squares of `side` pixels of a grid of 2 to `most` of them the image is resized to with no regard for its
/// shape. With `each` every image of a prompt is so read; without, only an image alone in its prompt has crops, and each of several is first resized to
/// one square of `side`. The tower reads each square alone, its patches in row order.
///
/// In the text an image is one run of `Splice::image_token`: the crops' tokens as one picture, each row of it ended by the learned row of a line's end
/// (role `newline`), then the overview's likewise, then a learned row that closes the image (role `closing`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Views {
    pub whole: usize,
    pub side: usize,
    pub most: usize,
    pub each: bool,
}

/// An image read as crops and an overview (Step 5's processor, vLLM's `Step3VLImageProcessor`; `vision::CropCut` has its arithmetic): the overview the
/// whole image resized to a square of `whole` pixels with no regard for its shape; before it, where the image is large or long enough, its crops, windows
/// of a grid laid over it, each resized to a square of `side` pixels. The tower reads each of them alone, its patches in the row order of
/// `Patches::merge` x `Patches::merge` blocks, a block a token.
///
/// In the text an image is its crops in row order, each between the tokenizer's two marks of a crop, a mark of its own after each row of the grid but the
/// last; then the overview's tokens between the two marks of an image. A square's tokens are its blocks, each `Splice::image_token`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crops {
    pub whole: usize,
    pub side: usize,
}

impl Crops {
    /// The most patches the tower has on the GPU at once, of patches of `patch` pixels: two overviews' (an image of more is read some squares at a time).
    pub fn at_once(&self, patch: usize) -> usize {
        2 * (self.whole / patch.max(1)).pow(2)
    }
}

/// An image read as a thumbnail and slices (MiniCPM-V's processor, its arithmetic): the image resized whole to the thumbnail, a crop whose area is
/// about `scale` x `scale` pixels (larger images shrunk to it, smaller ones grown to it when they are not sliced), keeping its shape, each side a whole
/// number of `block` pixels (rounded half to even, a block at least); an image of more than `scale` x `scale` pixels is also cut into a grid of up to
/// `most` slices (of the counts about its area over `scale` squared, the grid whose shape is nearest the image's, the more rows of two alike), the
/// image resized so that each slice is such a crop of its own, the slices in row order. Each crop (the thumbnail first) is read by the tower alone,
/// its patches of `Patches::patch` pixels cut in blocks of `block` x `block` pixels in row order. A block is a token's patches (`Slices::cell` a
/// side): with a window merge (`TowerMixer::WindowMerge`, the processor's "16x" mode) 4 x 4 patches, a block's in its quarters in row order (each
/// quarter `Patches::merge` patches a side, a window of the merge), a quarter's patches in theirs; with none (the "4x" mode, MiniCPM-OCR's) 2 x 2
/// patches, the projector's block, in their row order.
///
/// In the text an image is `image[0]`, the thumbnail's tokens, `image[1]`; then each row of slices, rows apart by `newline`, a slice `slice[0]`, its
/// tokens, `slice[1]`; a crop's tokens are its blocks, each `Splice::image_token`. Before it, where the processor says so, the image's number in its
/// prompt between the tokenizer's image id marks. The marks are the config's (MiniCPM-V 4.7's) or, where it says none (`marks` None), the
/// tokenizer's, which the image processor's loader reads (`vision::Prep`).
#[derive(Clone, PartialEq)]
pub struct Slices {
    pub scale: usize,
    pub most: usize,
    pub block: usize,
    pub marks: Option<SliceMarks>,
}

/// The marks of an image of slices in the text (`Slices`): the thumbnail's two, a slice's two and the newline between rows of slices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceMarks {
    pub image: [u32; 2],
    pub slice: [u32; 2],
    pub newline: u32,
}

/// The derived form of the struct before its marks could be the tokenizer's (the digests of tests/fixtures/descriptions.json are of this text): the
/// marks' fields where the config said them.
impl std::fmt::Debug for Slices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Slices");
        d.field("scale", &self.scale).field("most", &self.most).field("block", &self.block);
        match &self.marks {
            Some(m) => d.field("image", &m.image).field("slice", &m.slice).field("newline", &m.newline),
            None => d.field("marks", &"tokenizer"),
        };
        d.finish()
    }
}

impl Slices {
    /// A token's patches a side (`block` over a patch's pixels): 4 where a window merge halves the rows' sides before the projector's 2 x 2, else 2.
    pub fn cell(&self, patch: usize) -> usize {
        self.block / patch.max(1)
    }

    /// The marks, where they are known (the config's, or the tokenizer's once the loader has read them).
    pub fn marks(&self) -> crate::ffi::Result<SliceMarks> {
        self.marks.ok_or_else(|| crate::ffi::Error("an image of slices whose marks were not read from the tokenizer".into()))
    }
}

/// How an image is cut for a tower: patches of `channels` x `frames` x `patch` x `patch` pixels (a still image's pixels `frames` times over), in blocks of
/// `merge` x `merge` patches, a block after a block in the image's row order and a block's patches in theirs (the Qwen-VL processors' order). The image
/// is resized so that each side is a whole number of blocks. A patch's pixels are each channel's frames in turn (the Qwen-VL processors'), or with
/// `frame_major` each frame's channels in turn (Muse Glimmer's and Muse Spark's processor: `frames` x `channels` x `patch` x `patch`), or with
/// `channel_last` each pixel's channels in turn (SigLIP 2's NaFlex cut, Cosmos3-Edge's processor: `patch` x `patch` x `channels`, one frame).
#[derive(Clone, Copy, PartialEq)]
pub struct Patches {
    pub channels: usize,
    pub patch: usize,
    pub frames: usize,
    pub merge: usize,
    pub frame_major: bool,
    pub channel_last: bool,
}

/// The derived form, with `frame_major` and `channel_last` said only where they are set: the towers before the fields read as they did (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Patches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Patches");
        d.field("channels", &self.channels).field("patch", &self.patch).field("frames", &self.frames).field("merge", &self.merge);
        if self.frame_major {
            d.field("frame_major", &self.frame_major);
        }
        if self.channel_last {
            d.field("channel_last", &self.channel_last);
        }
        d.finish()
    }
}

impl Patches {
    /// A patch's pixels: channels x frames x patch x patch.
    pub fn dim(&self) -> usize {
        self.channels * self.frames * self.patch * self.patch
    }
}

/// An image read as square tiles of `side` pixels (the LLaVA-NeXT processors' "anyres"): the image resized whole to one tile, the base tile, with no
/// regard for its shape; then, of `grids` (each a height and a width in pixels, whole tiles), the one that keeps the most of the image's pixels (and
/// wastes the fewest of its own): the image resized into it keeping its shape, centred, the rest black, cut into its tiles in row order. The tower
/// reads each tile alone, the base tile first. With no `grids`, a page of tiles (Granite Docling's processor, `Routes`' tower): the grid the image
/// processor's settings choose for the image's shape, the image resized to it whole with no regard for its shape, its tiles in row order, then the
/// image resized to one tile, where the grid is more than one (`vision::PageCut`).
#[derive(Clone, Debug, PartialEq)]
pub struct Tiles {
    pub side: usize,
    pub grids: Vec<(usize, usize)>,
}

/// A tower's first stage: a patch's pixels to a row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PatchEmbed {
    /// One product with no bias (role `patch`), then an RMS norm with a weight (role `embed_norm`, eps `eps`): the square mean in f32, the normed row
    /// rounded, then the weight's product rounded (LFM3-VL's `patchifier` and `embedding_norm`).
    LinearRms { eps: f32 },
    /// One product with a bias (roles `patch`, `patch_bias`: a convolution of a patch's stride), then the learned row of the patch's place in its tile
    /// added (role `pos`, `side` x `side` rows in row order): SigLIP's embeddings at the size they were trained at.
    BiasPositions { side: usize },
    /// As `BiasPositions`, the learned rows' table `side` x `side`, for a crop of any number of patches a side (NaViT's packing, MiniCPM-V's): the
    /// patch at row r of a crop of h rows takes the table's row b, b the count of the boundaries k / side (k = 1 .. side - 1, each the f32 multiply-add
    /// of 1 / side, as a GPU's arange makes them) at or below r / h (f32), and likewise its column (`bucket`).
    BiasBuckets { side: usize },
    /// Muse Glimmer's and Muse Spark's (Kimi-K2.5's patch stage): one product with no bias (role `patch`), the product rounded; plus the learned table of
    /// `side` x `side` rows (role `pos`) resampled bilinearly to the image's grid of patches, half-pixel centres, a tap outside the table weighing
    /// nothing (`table_taps`: the release reads the table with its grid's sides crossed), the four taps' weighted sum in f32 rounded; the sum of the
    /// two rounded; then a LayerNorm with a bias (roles `embed_norm`, `embed_norm_bias`, eps `eps`: the tower's `ln_pre`).
    LinearTable { side: usize, eps: f32 },
    /// Hy4's (HunYuan-VL's patch stage): one product with a bias (roles `patch`, `patch_bias`: the convolution of a patch's stride); plus the learned
    /// table (role `pos`: a first row the class drops, then `side` x `side` rows in row order) resized bilinearly to the image's grid of patches by the
    /// scale (its side + 0.1) / `side` (`scaled_taps`), the four taps' weighted sum in f32 rounded; the two summed and rounded. No norm after it.
    BiasTable { side: usize },
    /// RADIO's (Nemotron 3.5 Super-VL's tower, transformers' `RadioPatchEmbeddings`): one product with no bias (role `patch`), the product rounded; plus
    /// the learned table of `side` x `side` rows (role `pos`) resized bilinearly to a square of the image's longer side in patches and cut to the
    /// image's grid from its top left (`crop_taps`), the four taps' weighted sum in f32 rounded; the two summed and rounded. Then `prefix` learned rows
    /// (role `prefix`: the class's tokens and registers) before the patches' rows: the layers read them with the patches, the last stage drops them.
    LinearCropTable { side: usize, prefix: usize },
    /// GLM-5.3's (transformers' `Glm5NextVisionPatchEmbed`): one product with a bias (roles `patch`, `patch_bias`: the convolution of a patch's stride
    /// over its frames), the f32 sums and the bias rounded once; no norm and no table (the layers' rotary is the patch's place).
    LinearBias,
    /// SigLIP 2's NaFlex (Cosmos3-Edge's, transformers' `Cosmos3EdgeVisionEmbeddings`): one product with a bias (roles `patch`, `patch_bias`), the f32 sums
    /// and the bias rounded once; plus the learned table of `side` x `side` rows (role `pos`) resized to the image's grid of patches, bilinear, corners
    /// not aligned, with antialiasing (`smooth_taps`: a side of fewer patches than the table's averages the rows it passes over), the taps' weighted sum
    /// in f32 rounded; the two summed and rounded. No norm after it.
    BiasSmooth { side: usize },
    /// Inkling 2's (transformers' `Inkling2VisionEmbeddings`) and Step 5's: one product with no bias (role `patch`), the product rounded; plus the learned
    /// table of `side` x `side` rows (role `pos`) resized to the image's grid of patches, bilinear, corners not aligned, a tap past the table's edge the
    /// edge's row (`edge_taps`), the four taps' weighted sum in f32 rounded; the sum of the two rounded. With `class`, one row before the patches': the
    /// sum of two learned rows (roles `class`, `class_pos`), rounded, which the layers read with them and the last stage drops. Then, where `eps` says
    /// one, a LayerNorm with a bias of every row (roles `embed_norm`, `embed_norm_bias`, this eps: the tower's `ln_pre`); none in Kimi-K3's.
    LinearEdgeTable { side: usize, eps: Option<f32>, class: bool },
    /// MiniMax-M3.1's (transformers' `MiniMaxM3VLVisionEmbeddings` and the tower's `pre_layrnorm`): one product with no bias (role `patch`, a convolution of
    /// a patch's stride over its frames), the product rounded; then a LayerNorm with a bias (roles `embed_norm`, `embed_norm_bias`, eps `eps`). No table.
    LinearNorm { eps: f32 },
    /// Unlimited OCR's: a tower of its own before this one's layers, whose rows are these layers' patches (`DeepStem`).
    Deep(DeepStem),
    /// dots3.note's (transformers' `Dots3NoteVisionPatchEmbed`): one product with a bias (roles `patch`, `patch_bias`: the convolution of a patch's
    /// stride), the f32 sums and the bias rounded once, then `LinearRms`'s norm (role `embed_norm`, eps `eps`).
    BiasRms { eps: f32 },
}

impl PatchEmbed {
    /// The learned rows' table's side, where the stage adds one.
    pub fn table_side(&self) -> Option<usize> {
        match *self {
            PatchEmbed::BiasPositions { side }
            | PatchEmbed::BiasBuckets { side }
            | PatchEmbed::LinearTable { side, .. }
            | PatchEmbed::BiasTable { side }
            | PatchEmbed::BiasSmooth { side }
            | PatchEmbed::LinearEdgeTable { side, .. }
            | PatchEmbed::LinearCropTable { side, .. } => Some(side),
            PatchEmbed::Deep(d) => Some(d.side),
            PatchEmbed::LinearRms { .. } | PatchEmbed::LinearBias | PatchEmbed::BiasRms { .. } | PatchEmbed::LinearNorm { .. } => None,
        }
    }

    /// The learned rows the stage puts before an image's patches (`LinearCropTable`'s, `LinearEdgeTable`'s class row), which the layers read and the last
    /// stage drops.
    pub fn prefix(&self) -> usize {
        match *self {
            PatchEmbed::LinearCropTable { prefix, .. } => prefix,
            PatchEmbed::LinearEdgeTable { class, .. } => usize::from(class),
            PatchEmbed::Deep(_) => 1,
            _ => 0,
        }
    }

    /// The tower before the layers, where the stage is one.
    pub fn deep(&self) -> Option<&DeepStem> {
        match self {
            PatchEmbed::Deep(d) => Some(d),
            _ => None,
        }
    }
}

/// Unlimited OCR's first tower and the patch stage of its second (vLLM's `ImageEncoderViT` and `DeepCLIPVisionEmbeddings`: SAM's image encoder, whose rows
/// CLIP's layers read as their patches). A square of g x g patches:
///  - the patch stage: a product with a bias (roles `patch`, `patch_bias`), rounded once; plus the learned table of `side` x `side` rows (role `pos`),
///    for another g resized to g x g (torch's bicubic, antialiased, in f32, rounded: `reference::tower::deep::square_table`); the sum rounded;
///  - `layers` layers of `heads` heads over `hidden` channels (layer i's roles `stem.{i}.*`): x += o(attention(norm x)), x += down(gelu(up(norm x))), both
///    norms LayerNorms with a bias at `eps`, q, k and v one product (`qkv`), every product with a bias, the GELU erf's, `inter` neurons. Layer i
///    attends over the whole square where i + 1 is a multiple of `every`, else within windows of `window` x `window` patches laid from its top left, the
///    windows past its edges filled with rows of zeros after the norm (whose keys count as any other's). A score is q . k head^-0.5 plus q . R_h[row of q
///    - row of k + S - 1] plus the same of the columns by R_w, S the window's side or g, R_h and R_w learned rows a head wide (`rel_h`, `rel_w`,
///    2 S - 1 of them; a whole square of another g than the table's: resized to 2 g - 1 linearly, corners not aligned, in f32, rounded), each of the two
///    dots rounded, and within windows their sum; the probabilities for the values and the sum as a flash attention rounds them;
///  - the neck: a 1 x 1 convolution into `neck` channels (`neck`), a LayerNorm of each place's channels (`neck_norm`), a 3 x 3 convolution with a border
///    of one (`neck_mix`), another such norm (`neck_mix_norm`), then two 3 x 3 convolutions of stride 2 with a border of one into `mid` channels
///    (`half`) and into the tower's width (`quarter`): (g / 4)^2 rows. No convolution here has a bias;
///  - the second tower's patch stage: a learned row (`class`) before them, plus the learned table (`class_pos`: the class's row, then `table` x `table` rows,
///    these resized as `pos` is), the sum rounded, then a LayerNorm with a bias (`embed_norm`, eps `pre_eps`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepStem {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub inter: usize,
    pub window: usize,
    pub every: usize,
    pub neck: usize,
    pub mid: usize,
    pub side: usize,
    pub eps: f32,
    pub table: usize,
    pub pre_eps: f32,
}

impl DeepStem {
    /// The patches a side a token of a square is.
    pub const CELL: usize = 4;

    /// Whether layer `i` attends over the whole square.
    pub fn whole(&self, i: usize) -> bool {
        (i + 1).is_multiple_of(self.every.max(1))
    }

    /// The patch each row of the windows of `window` x `window` patches over a square of `g` x `g` is, a window after a window in row order and a window's
    /// rows in theirs; None past the square's edges.
    pub fn windows(&self, g: usize) -> Vec<Option<usize>> {
        let (w, n) = (self.window, g.div_ceil(self.window));
        (0..n * n * w * w)
            .map(|i| {
                let (at, j) = (i / (w * w), i % (w * w));
                let (r, c) = (at / n * w + j / w, at % n * w + j % w);
                (r < g && c < g).then_some(r * g + c)
            })
            .collect()
    }
}

/// The four taps of `PatchEmbed::LinearCropTable`'s table (rows of a `side` x `side` table in row order) and their weights for the patch at `row`, `col`
/// of an image of `gh` x `gw` patches, as transformers' RADIO resizes the table (`nn.functional.interpolate` of the grid to size (s, s), s the larger
/// of gh and gw, bilinear, corners not aligned; then its top left gh x gw kept): along each axis the source place max(r (i + 0.5) - 0.5, 0) in f32, r
/// = side / s in f32 (torch's scale where a size is given), its floor (at most the last) and the next (the last place its own next), weighted 1 - the
/// fraction and the fraction; a tap's weight the product of its two. A square of the table's own side reads the table as it is.
pub fn crop_taps(row: usize, col: usize, gh: usize, gw: usize, side: usize) -> [(usize, f32); 4] {
    let s = gh.max(gw);
    let axis = |i: usize| -> [(usize, f32); 2] {
        let r = side as f32 / s as f32;
        let src = (r * (i as f32 + 0.5) - 0.5).max(0.0);
        let lo = (src as usize).min(side - 1);
        let hi = if lo < side - 1 { lo + 1 } else { lo };
        let frac = (src - lo as f32).clamp(0.0, 1.0);
        [(lo, 1.0 - frac), (hi, frac)]
    };
    let (rt, ct) = (axis(row), axis(col));
    [0, 1, 2, 3].map(|k| (rt[k / 2].0 * side + ct[k % 2].0, rt[k / 2].1 * ct[k % 2].1))
}

/// The four taps of `PatchEmbed::LinearTable`'s table (rows of a `side` x `side` table in row order) and their weights for the patch at `row`, `col` of
/// an image of `gh` x `gw` patches, as transformers' Muse Glimmer reads the table (`get_vision_interpolation_indices_and_weights` of the grid with its
/// sides crossed, bilinear, half-pixel centres, zeros outside): the patch's place in the row order of its grid, i = row gw + col, read as the place of
/// a grid of gw rows of gh, a = i / gh down and b = i % gh across, its table row from a over gw rows and its column from b over gh (in f32, as
/// the release computes them: (a + 0.5) side / gw - 0.5, its floor and the next, each weighted 1 - its distance, a tap outside the table weighing 0).
/// A square image's patch takes the table at its own row and column.
pub fn table_taps(row: usize, col: usize, gh: usize, gw: usize, side: usize) -> [(usize, f32); 4] {
    let i = row * gw + col;
    let (a, b) = (i / gh, i % gh);
    let axis = |idx: usize, size: usize| -> [(usize, f32); 2] {
        let src = (idx as f32 + 0.5) * side as f32 / size as f32 - 0.5;
        let floor = src.floor();
        let mut out = [(0usize, 0f32); 2];
        for (o, slot) in out.iter_mut().enumerate() {
            let tap = floor as i64 + o as i64;
            let w = (1.0 - (src - floor - o as f32).abs()).max(0.0);
            let inside = tap >= 0 && tap <= side as i64 - 1;
            *slot = (tap.clamp(0, side as i64 - 1) as usize, if inside { w } else { 0.0 });
        }
        out
    };
    let (rt, ct) = (axis(a, gw), axis(b, gh));
    [0, 1, 2, 3].map(|k| (rt[k / 2].0 * side + ct[k % 2].0, rt[k / 2].1 * ct[k % 2].1))
}

/// The four taps of `PatchEmbed::BiasTable`'s table and their weights for the patch at `row`, `col` of an image of `gh` x `gw` patches: rows of the
/// role's tensor (its first row, which the class drops, counted: a tap of the table's row r, column c is 1 + r side + c). As transformers' HunYuan-VL
/// patch stage resizes the table (`nn.functional.interpolate` of the `side` x `side` grid with `scale_factor` (size + 0.1) / side, bilinear, corners not
/// aligned): along each axis the source place max(s (i + 0.5) - 0.5, 0) in f32, s = 1 / the scale (its f64 inverse rounded to f32, as torch's kernel
/// takes it), its floor and the next (the last place its own next), weighted 1 - the fraction and the fraction; a tap's weight the product of its two. A
/// grid of the table's own size is the table as it is (torch's kernels copy where both sides are the input's).
pub fn scaled_taps(row: usize, col: usize, gh: usize, gw: usize, side: usize) -> [(usize, f32); 4] {
    if gh == side && gw == side {
        let at = 1 + row * side + col;
        return [(at, 1.0), (at, 0.0), (at, 0.0), (at, 0.0)];
    }
    let axis = |i: usize, size: usize| -> [(usize, f32); 2] {
        let s = (1.0f64 / ((size as f64 + 0.1) / side as f64)) as f32;
        let src = (s * (i as f32 + 0.5) - 0.5).max(0.0);
        let lo = (src as usize).min(side - 1);
        let hi = if lo < side - 1 { lo + 1 } else { lo };
        let frac = (src - lo as f32).clamp(0.0, 1.0);
        [(lo, 1.0 - frac), (hi, frac)]
    };
    let (rt, ct) = (axis(row, gh), axis(col, gw));
    [0, 1, 2, 3].map(|k| (1 + rt[k / 2].0 * side + ct[k % 2].0, rt[k / 2].1 * ct[k % 2].1))
}

/// The four taps of `PatchEmbed::LinearEdgeTable`'s table (rows of a `side` x `side` table in row order) and their weights for the patch at `row`, `col`
/// of an image of `gh` x `gw` patches, as transformers' Inkling 2 reads the table (`get_vision_interpolation_indices_and_weights`, bilinear, corners not
/// aligned, the border's rows past the edge; Step 5's `nn.functional.interpolate` is the same resize): along each axis the source place (i + 0.5) side
/// / size - 0.5 in f32, its floor and the next, each clamped into the table and weighted 1 - its distance; a tap's weight the product of its two.
pub fn edge_taps(row: usize, col: usize, gh: usize, gw: usize, side: usize) -> [(usize, f32); 4] {
    let axis = |i: usize, size: usize| -> [(usize, f32); 2] {
        let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
        let floor = src.floor();
        [0i64, 1].map(|o| ((floor as i64 + o).clamp(0, side as i64 - 1) as usize, (1.0 - (src - floor - o as f32).abs()).max(0.0)))
    };
    let (rt, ct) = (axis(row, gh), axis(col, gw));
    [0, 1, 2, 3].map(|k| (rt[k / 2].0 * side + ct[k % 2].0, rt[k / 2].1 * ct[k % 2].1))
}

/// The taps of `PatchEmbed::BiasSmooth`'s table (rows of a `side` x `side` table in row order) and their weights for the patch at `row`, `col` of an image
/// of `gh` x `gw` patches, as torch resizes the table (`nn.functional.interpolate` to the grid, bilinear, corners not aligned, antialiased): along each
/// axis the scale s = side / the grid's side and the reach max(s, 1), the centre s (i + 0.5); a table's place j within the reach of it weighs 1 -
/// |j + 0.5 - centre| / reach, the weights divided by their sum, all in f32; a tap's weight the product of its two axes'. Four taps where neither side
/// of the grid is under the table's, more where one is; a grid of the table's own size is the table as it is.
pub fn smooth_taps(row: usize, col: usize, gh: usize, gw: usize, side: usize) -> Vec<(usize, f32)> {
    let axis = |i: usize, size: usize| -> Vec<(usize, f32)> {
        let s = side as f32 / size as f32;
        let reach = s.max(1.0);
        let centre = s * (i as f32 + 0.5);
        let from = (centre - reach + 0.5).floor().max(0.0) as usize;
        let to = ((centre + reach + 0.5).floor().max(0.0) as usize).min(side);
        let inv = 1.0 / reach;
        let mut taps: Vec<(usize, f32)> = (from..to).map(|j| (j, (1.0 - ((j as f32 + 0.5 - centre) * inv).abs()).max(0.0))).collect();
        let sum: f32 = taps.iter().map(|t| t.1).sum();
        taps.iter_mut().for_each(|t| t.1 /= sum);
        taps.retain(|t| t.1 > 0.0);
        taps
    };
    let (rt, ct) = (axis(row, gh), axis(col, gw));
    rt.iter().flat_map(|&(r, a)| ct.iter().map(move |&(c, b)| (r * side + c, a * b))).collect()
}

/// The bucket of `BiasBuckets` the place `i` of `n` takes in a table of `side` a side: the count of its boundaries at or below i / n (torch's
/// bucketize with right=True over arange(1 / side, 1, 1 / side) on a GPU: each boundary 1 / side + k / side in one f32 rounding; i / n as a GPU
/// divides a tensor by a number, i times the f32 inverse of n).
pub fn bucket(i: usize, n: usize, side: usize) -> usize {
    let s = 1.0f64 / side as f64;
    // (arange's length: ceil((end - start) / step) in f64)
    let bounds = ((1.0 - s) / s).ceil().max(0.0) as usize;
    let (step, x) = (s as f32, i as f32 * (1.0f32 / n as f32));
    (0..bounds).take_while(|&k| step.mul_add(k as f32, step) <= x).count()
}

/// A layer of a tower: x += mixer(norm(x)), then x += mlp(norm(x)), each norm an RMS norm with a weight (roles `norm_in`, `norm_ffn`, eps `eps`, rounded
/// as `PatchEmbed::LinearRms`'s), the MLP a gated one of `inter` neurons with no bias: down(silu(gate x) * (up x)) (roles `gate`, `up`, `down`). A
/// layer whose mixer is `TowerMixer::Plain` is the plain vision transformer's instead, as that mixer says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TowerLayer {
    pub mixer: TowerMixer,
    pub inter: usize,
    pub eps: f32,
}

/// The routed experts of a tower's layer (`TowerMixer::Fused`; dots3.note's `Dots3NoteVisionMoE`): each patch's normed row times the router's matrix in f32
/// (role `router`, a row an expert), the sigmoid of each sum its score; the `picks` experts of the best score plus a number of its own (role
/// `router_bias`, f32); their scores, without it, divided by their sum plus 1e-20 and times `scale` (`expert_picks`). Each picked expert's output times its
/// weight, rounded, added in the experts' order, each sum rounded. No shared expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TowerExperts {
    pub count: usize,
    pub picks: usize,
    pub scale: f32,
}

impl TowerExperts {
    /// The experts a patch takes and each one's weight, in the experts' order, by the router's sums of it (`sums`, one an expert) and the experts' own
    /// numbers (`bias`): of two of one score the earlier.
    pub fn expert_picks(&self, sums: &[f32], bias: &[f32]) -> Vec<(usize, f32)> {
        let score: Vec<f32> = sums.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        let mut by: Vec<usize> = (0..score.len().min(bias.len())).collect();
        by.sort_by(|&a, &b| (score[b] + bias[b]).total_cmp(&(score[a] + bias[a])).then(a.cmp(&b)));
        by.truncate(self.picks);
        by.sort_unstable();
        let total = by.iter().map(|&e| score[e]).sum::<f32>() + 1e-20;
        by.into_iter().map(|e| (e, score[e] / total * self.scale)).collect()
    }
}

/// What a tower's layer mixes its rows with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TowerMixer {
    /// Attention of each patch over every patch of its image, no mask: `heads` query heads of hidden / heads over `kv_heads` key and value heads (a key
    /// head serves heads / kv_heads consecutive query heads), products with no bias (roles `q`, `k`, `v`, `o`); each query and key head through an RMS norm
    /// of its own weight (roles `q_norm`, `k_norm`, the layer's eps), then turned by the 2-D axial rotary of the patch's row and column: a quarter of a
    /// head's channels by the row, a quarter by the column, twice over (`rotate_half`), frequencies theta^(-4j / head). The scores scaled by head^-0.5.
    Attention { heads: usize, kv_heads: usize, theta: f64 },
    /// A gated depthwise convolution over the image's grid of patches: one product (role `conv_in`, no bias) makes three rows of `hidden`, an input
    /// gate, an output gate and the input; each channel of gate * input through its own `kernel` x `kernel` taps over the patch's neighbours in the grid
    /// (role `conv`, zeros outside the image, no bias); the output gate times that through a product (role `conv_out`, no bias).
    GatedConv { kernel: usize },
    /// The plain vision transformer's layer (SigLIP's), the whole of it: both norms LayerNorms with a bias (roles `norm_in`, `norm_in_bias`,
    /// `norm_ffn`, `norm_ffn_bias`, the layer's eps); attention of each patch over every patch of its tile, no mask and no rotary, `heads` heads of
    /// hidden / heads, every product with a bias (roles `q`, `k`, `v`, `o` and their `_bias`), the scores scaled by head^-0.5; the MLP two products
    /// with a bias and `act` between (roles `up`, `up_bias`, `down`, `down_bias`), of the layer's `inter` neurons. A tower of slices
    /// (`Slices`): each patch over every patch of its crop.
    Plain { heads: usize, act: Act },
    /// The window merge (MiniCPM-V's `vit_merger`), a layer that makes the grid `window` times smaller a side: x += o(attention of each patch over the
    /// patches of its window of `window` x `window`, no mask and no rotary, `heads` heads of hidden / heads, every product with a bias; roles `q`, `k`,
    /// `v`, `o` and their `_bias`) of the LayerNorm with a bias of x (`norm_in`, `norm_in_bias`, the layer's eps); then each window's rows side by side
    /// as one row (window^2 hidden): its rows' mean plus down(act(up(the LayerNorm with a bias of that row (`norm_ffn`, `norm_ffn_bias`, the layer's
    /// eps)))), both products with a bias (`up`, `down`, of the layer's `inter` neurons). A window's patches are consecutive rows (the cut of `Slices`).
    WindowMerge { heads: usize, window: usize, act: Act },
    /// The plain vision transformer's layer turned by a 2-D rotary, over windows (Muse Glimmer's and Muse Spark's, Kimi-K2.5's): as `Plain` (both norms
    /// LayerNorms with a bias, every product with a bias, roles as `Plain`'s), but the queries and keys, each head's, turned by the patch's place: the
    /// first quarter of a head's channels by its column + 1 and the second by its row + 1, twice over (`rotate_half`), frequencies theta^(-4j / head),
    /// each angle's cos and sin rounded to bf16 (the release's tables are bf16), the turn in f32 rounded once; and each patch attends over the patches
    /// of its window of `window` x `window` (windows laid from the image's top left, a row of them after a row, the last of a row or a column cut by the
    /// image's edge), or over every patch of its image where `window` is 0. Where `theta` is 0 nothing is turned (Hy4's layers: the plain layer over
    /// the whole image, heads of up to 96).
    Windowed { heads: usize, act: Act, theta: f64, window: usize },
    /// Pixtral's attention (Mistral 3's and Mistral Large's towers: transformers' `PixtralAttention`): `Attention`'s with as many key heads as query
    /// heads, products with no bias (roles `q`, `k`, `v`, `o`) and no norm of a head; the queries and keys turned by Pixtral's 2-D rotary of the
    /// patch's row and column (from 0): the first quarter of a head's channels by its row on the even frequencies of theta^(-2j / head) (j < head / 2),
    /// the second quarter by its column on the odd ones, twice over (`rotate_half`), each angle's cos and sin rounded to bf16 (the class casts its tables
    /// to the rows' type), the turn in f32 rounded once. Each patch attends over every patch of its image; the scores scaled by head^-0.5. Where
    /// `interleaved`, the release keeps each head's q and k rows in the pairs Mistral's own code turns (channels 2i and 2i + 1 the pair of angle i:
    /// transformers' conversion permutes them for `rotate_half`), and they are turned so: the same scores.
    Axial { heads: usize, theta: f64, interleaved: bool },
    /// GLM-5.3's layer, the whole of it (transformers' `Glm5NextVisionBlock`): `Attention`'s with as many key heads as query heads, but q, k and v one
    /// product with a bias (roles `qkv`, `qkv_bias`) and the output's product with a bias (`o`, `o_bias`); each query and key head through its RMS norm
    /// (`q_norm`, `k_norm`, the layer's eps) and turned by `Attention`'s 2-D rotary; both norms RMS norms (`norm_in`, `norm_ffn`); the MLP's three
    /// products each with a bias (`gate`, `up`, `down` and their `_bias`), the gate's clamped above at `limit` and the up's to within +-`limit`, then
    /// bf16(silu(gate)) times up (the release's `swiglu_limit`). Every product's f32 sums and its bias rounded once.
    Clamped { heads: usize, theta: f64, limit: f32 },
    /// dots3.note's layer, the whole of it (transformers' `Dots3NoteVisionBlock`): `Attention`'s with as many key heads as query heads, q, k and v one
    /// product with no bias (role `qkv`), its norms, its rotary and its output's product as `Attention`'s; the feed-forward the gated MLP of `inter`
    /// neurons (`gate`, `up`, `down`), or, with `experts`, that many of them of `inter` neurons each (expert e's roles `gate.{e}`, `up.{e}`, `down.{e}`),
    /// picked a patch (`TowerExperts`).
    Fused { heads: usize, theta: f64, experts: Option<TowerExperts> },
    /// The plain vision transformer's layer with layer scales, turned by a 2-D rotary over pairs of channels, over the whole image (Inkling 2's,
    /// transformers' `Inkling2VisionEncoderLayer`; Step 5's perception encoder): as `Plain` (both norms LayerNorms with a bias, every product with a
    /// bias, roles as `Plain`'s, or `qkv` and `qkv_bias` the q, k and v products stacked by rows), but each part's output, rounded, times a learned
    /// number a channel (roles `scale_in`, `scale_ffn`), rounded, before it is added; and the queries and keys, each head's, turned by the patch's place
    /// in the pairs of channels 2i and 2i + 1: the pairs of the head's first half by its column + `first` and those of its second by its row + `first`, a
    /// half's pair j at the frequency theta^(-4j / head), each angle's cos and sin as `angles` says, the turn in f32 rounded once. The rows before the
    /// patches (`PatchEmbed::prefix`) are not turned.
    Scaled { heads: usize, act: Act, theta: f64, first: usize, angles: Angles },
    /// Kimi-K3's layer, the whole of it (MoonViT-3d's): `Plain`'s shape with no bias anywhere and both norms RMS norms with a weight alone (roles
    /// `norm_in`, `norm_ffn`, the layer's eps; the normed row times the weight in f32, rounded once: torch's `RMSNorm`); q, k and v one product (role
    /// `qkv`) of three times `width` values, `heads` heads of width / heads, `width` not the tower's own; the output's product `o` back to it; each
    /// query and key head turned by the patch's place in the pairs of channels 2i and 2i + 1: the even pairs by its column and the odd by its row, both
    /// from 0, pairs 2j and 2j + 1 at the frequency theta^(-4j / head), the cos and sin in f32, the turn rounded once. Each patch attends over every
    /// patch of its image. The MLP two products (`up`, `down`), `act` between.
    Slim { heads: usize, width: usize, act: Act, theta: f64 },
    /// MiniMax-M3.1's layer, the whole of it (transformers' `MiniMaxM3VLVisionEncoderLayer`): `Plain`'s (LayerNorms and products with biases, its roles)
    /// over the whole image, each query and key head turned by a rotary of three axes: f = head / 6 (whole) frequencies theta^(-j / f) an axis, the
    /// angles by the patch's frame, its row and its column one after another (from 0; a picture's frame is 0, which turns nothing), twice over
    /// (`rotate_half` of the head's first 6 f channels), the channels past them as they are; each angle's cos and sin rounded to bf16 (the class casts
    /// its tables to the rows' type), the turn in f32 rounded once.
    Triaxial { heads: usize, act: Act, theta: f64 },
}

/// How a tower's rotary takes the cos and sin of an angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Angles {
    /// Both in f32 (Inkling 2's: its tables stay f32 beside bf16 rows).
    Exact,
    /// The angle rounded to bf16, then its cos and sin (Step 5's: its release makes the angles' table in the rows' type).
    Rounded,
}

impl Angles {
    /// The cos and sin of `angle`, rounded as said.
    pub fn of(self, angle: f32) -> [f32; 2] {
        match self {
            Angles::Exact => [angle.cos(), angle.sin()],
            Angles::Rounded => {
                let round = |v: f32| f32::from_bits(((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) << 16);
                let a = round(angle);
                [round(a.cos()), round(a.sin())]
            }
        }
    }
}

/// The window (its number, in the windows' row order) of the patch at `row`, `col` of an image `gw` patches wide, for windows of `window` patches a
/// side laid from its top left (`TowerMixer::Windowed`).
pub fn window_of(row: usize, col: usize, gw: usize, window: usize) -> usize {
    (row / window) * gw.div_ceil(window) + col / window
}

/// A tower's last stage, into the text model's width.
#[derive(Clone, PartialEq)]
pub enum TowerOut {
    /// One row a block of patches (`Projector`).
    Mlp(Projector),
    /// Rows for several of the text model's layers, each set from the tower's rows after some layer (`Windows`).
    Windows(Windows),
    /// One row a block of patches, through an adapter and a projection (`Adapter`).
    Adapter(Adapter),
    /// One row a block of patches through a merger, a newline row after each row of blocks (`Merger`).
    Merger(Merger),
    /// One row a block of patches, the block's rows side by side, through an RMS norm and two products (`Shuffle`).
    Shuffle(Shuffle),
    /// One row a block of patches through a 2 x 2 convolution and a gated merger (`Downsample`).
    Downsample(Downsample),
    /// Rows for several of the text model's layers, a row a block of patches, of one of two sizes of block that a router picks (`Routes`).
    Routes(Routes),
    /// One row a block of 4 x 4 patches, through two convolutions of stride 2 and a product (`Convs`).
    Convs(Convs),
    /// One row a block of patches: each patch's row through an MLP of its own, then the block's rows side by side through a second (`Twofold`).
    Twofold(Twofold),
    /// One row a patch of the layers': its row beside the row the tower before them gave it (`PatchEmbed::Deep`), through one product (`Beside`).
    Beside(Beside),
}

/// Unlimited OCR's way into the text (vLLM's `DeepseekOCRForCausalLM`): the last layer's row of each patch (the class's row dropped, no norm) and after it the
/// row `PatchEmbed::Deep`'s first tower gave the layers for that patch, side by side, through one product with a bias (roles `proj_down`,
/// `proj_down_bias`) into the text's width `out`, rounded once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beside {
    pub out: usize,
}

/// MiniMax-M3.1's way into the text (transformers' `MiniMaxM3VLMultiModalProjector`): each patch's row, as the last layer leaves it, through two products
/// with a bias (roles `each_up`, `each_down` and their `_bias`), `hidden` neurons of `act` between, into the text's width `out`; then a block's rows side by
/// side as one row through two more (`proj_up`, `proj_down` and their `_bias`), as many neurons of `act` between, into the text's width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twofold {
    pub hidden: usize,
    pub act: Act,
    pub out: usize,
}

impl std::fmt::Debug for TowerOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TowerOut::Mlp(p) => p.fmt(f),
            TowerOut::Windows(w) => w.fmt(f),
            TowerOut::Adapter(a) => a.fmt(f),
            TowerOut::Merger(m) => m.fmt(f),
            TowerOut::Shuffle(m) => m.fmt(f),
            TowerOut::Downsample(m) => m.fmt(f),
            TowerOut::Routes(m) => m.fmt(f),
            TowerOut::Convs(m) => m.fmt(f),
            TowerOut::Twofold(m) => m.fmt(f),
            TowerOut::Beside(m) => m.fmt(f),
        }
    }
}

impl TowerOut {
    /// The width of its rows: the text model's.
    pub fn out(&self) -> usize {
        match self {
            TowerOut::Mlp(p) => p.out,
            TowerOut::Windows(w) => w.out,
            TowerOut::Adapter(a) => a.out,
            TowerOut::Merger(m) => m.out,
            TowerOut::Shuffle(m) => m.out,
            TowerOut::Downsample(m) => m.out,
            TowerOut::Routes(m) => m.out,
            TowerOut::Convs(m) => m.out,
            TowerOut::Twofold(m) => m.out,
            TowerOut::Beside(m) => m.out,
        }
    }

    /// The MLP projector, where it is one.
    pub fn mlp(&self) -> Option<&Projector> {
        match self {
            TowerOut::Mlp(p) => Some(p),
            _ => None,
        }
    }

    /// The window projectors, where it is those.
    pub fn windows(&self) -> Option<&Windows> {
        match self {
            TowerOut::Windows(w) => Some(w),
            _ => None,
        }
    }

    /// The adapter, where it is one.
    pub fn adapter(&self) -> Option<&Adapter> {
        match self {
            TowerOut::Adapter(a) => Some(a),
            _ => None,
        }
    }

    /// The merger, where it is one.
    pub fn merger(&self) -> Option<&Merger> {
        match self {
            TowerOut::Merger(m) => Some(m),
            _ => None,
        }
    }

    /// The pixel shuffle's projector, where it is one.
    pub fn shuffle(&self) -> Option<&Shuffle> {
        match self {
            TowerOut::Shuffle(m) => Some(m),
            _ => None,
        }
    }

    /// GLM-5.3's convolution and merger, where it is that.
    pub fn downsample(&self) -> Option<&Downsample> {
        match self {
            TowerOut::Downsample(m) => Some(m),
            _ => None,
        }
    }

    /// The two convolutions and their product, where it is those.
    pub fn convs(&self) -> Option<&Convs> {
        match self {
            TowerOut::Convs(m) => Some(m),
            _ => None,
        }
    }

    /// A patch's own MLP and a block's, where the way into the text is two of them.
    pub fn twofold(&self) -> Option<&Twofold> {
        match self {
            TowerOut::Twofold(m) => Some(m),
            _ => None,
        }
    }

    /// The connector of two routes, where it is one.
    pub fn routes(&self) -> Option<&Routes> {
        match self {
            TowerOut::Routes(m) => Some(m),
            _ => None,
        }
    }
}

/// Step 5's way into the text (the release's `vit_downsampler1`, `vit_downsampler2` and `vit_large_projector`; no norm before them and no activation
/// between): the patches' rows of a square as a picture of `hidden` channels, a convolution of 3 x 3 with a bias, stride 2 and a border of one row of
/// zeros on each side, into `mid` channels (roles `conv1`, `conv1_bias`); another into `wide` (`conv2`, `conv2_bias`); then each of its places, in row
/// order, through a product with no bias into the text model's width `out` (`proj_down`). A convolution is read as a product: an output row the weight's
/// [channels, 9] a filter over the nine rows about its place, channel c of the k-th at 9 c + k, a row past the border zero (`conv_taps`). Each
/// convolution's sums and its bias are rounded once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Convs {
    pub mid: usize,
    pub wide: usize,
    pub out: usize,
}

/// The rows a convolution of 3 x 3, stride 2 and a border of 1 (`Convs`) reads at each of its places over a picture of `gh` x `gw` rows: its places in row
/// order, ceil(gh / 2) x ceil(gw / 2) of them, nine (row, column)s each in the kernel's row order, None past the border.
pub fn conv_taps(gh: usize, gw: usize) -> Vec<[Option<(usize, usize)>; 9]> {
    conv_taps_by(gh, gw, 2)
}

/// `conv_taps` of a convolution of stride `by` (`DeepStem`'s neck: 1).
pub fn conv_taps_by(gh: usize, gw: usize, by: usize) -> Vec<[Option<(usize, usize)>; 9]> {
    let (oh, ow) = (gh.div_ceil(by), gw.div_ceil(by));
    (0..oh * ow)
        .map(|i| {
            std::array::from_fn(|k| {
                let at = |o: usize, d: usize, most: usize| (by * o + d).checked_sub(1).filter(|&x| x < most);
                Some((at(i / ow, k / 3, gh)?, at(i % ow, k % 3, gw)?))
            })
        })
        .collect()
}

/// Granite Docling's way into the text (transformers' `GraniteDoclingVisionModel`'s `post_layernorm`, `GraniteDoclingConnector` and
/// `GraniteDoclingDensityRouter`): a page read as tiles (`Tiles` with no grids), a tile's patches brought down in blocks of `block` a side (the coarse
/// route) or of `fine` (the fine one, four times the rows where it is half of `block`), the whole page by one route. The rows an image gives the text
/// are sets: the main one, in the place of its tokens' embeddings, and one a tap of `taps`, added to the residual at its tokens before a layer of the
/// text model.
///  - the main set: a LayerNorm with a bias of each patch's row after the last layer (roles `proj_norm`, `proj_norm_bias`, eps `norm_eps`: the tower's
///    last norm) and another of that (`route_in`, `route_in_bias`, eps `eps`); each block of patches as one row of its patches' rows side by side in
///    the block's row order; the route's product with no bias into `out` (`coarse.up`, or `fine.up`); the fixed sine and cosine row of the block's
///    place in its tile added (`sincos_rows`, in bf16); a LayerNorm (`route_mid`, `route_mid_bias`), the GELU (erf), a product with no bias
///    (`route_down`), a LayerNorm (`route_out`, `route_out_bias`): the text model's width. The set times `scale` (the text's embedding multiplier,
///    which the release's text model puts on every input's row), rounded, is what the text reads.
///  - tap k's: the patches' rows after the tap's layer, as that layer leaves them; each block of them side by side; the route's own LayerNorm of that
///    row (`coarse.{k}.norm`, `coarse.{k}.norm_bias`, or `fine.`), a product with a bias into `out` (`.up`, `.up_bias`), the GELU, and one of `out`
///    to `out` (`.down`, `.down_bias`).
///
/// The route is the caller's, or the router's (`router`) where the release has one, or the coarse one.
#[derive(Clone, Debug, PartialEq)]
pub struct Routes {
    pub norm_eps: f32,
    pub eps: f32,
    pub block: usize,
    pub fine: Option<usize>,
    pub router: Option<PageRouter>,
    pub scale: f32,
    pub out: usize,
    pub taps: Vec<RouteTap>,
}

/// One of `Routes`' taps: the tower's rows after `after` of its layers, its set's rows added before the text model's layer `layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteTap {
    pub after: usize,
    pub layer: usize,
}

/// The router of `Routes`: of a page's rows after the tower's last norm, each tile's patches weighed by the softmax over them of a product to one number
/// (roles `router.att`, `router.att_bias`) and summed, the tiles' mean, a LayerNorm (`router.norm`, `router.norm_bias`, `Routes::eps`), a product into
/// `hidden` (`router.up`, `router.up_bias`), the GELU and a product to one number (`router.down`, `router.down_bias`): the page takes the fine route
/// where its sigmoid is at least `threshold`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageRouter {
    pub hidden: usize,
    pub threshold: f64,
}

/// The fixed rows of the places of a grid of `side` x `side` blocks, `width` wide, in row order (`Routes`; transformers'
/// `GraniteDoclingPositionEmbedding`): the first half of a row of the place's column c and the second of its row, each half the sines and then the
/// cosines of c w^j over its quarter (w^j = 10000^(-j / quarter)), in f64, then f32.
pub fn sincos_rows(side: usize, width: usize) -> Vec<f32> {
    let quarter = width / 4;
    let omega: Vec<f64> = (0..quarter).map(|j| 1.0 / 10_000f64.powf(j as f64 / quarter as f64)).collect();
    let half = |at: usize| {
        let turn = |f: fn(f64) -> f64| omega.iter().map(move |w| f(at as f64 * w) as f32).collect::<Vec<f32>>();
        [turn(f64::sin), turn(f64::cos)].concat()
    };
    (0..side * side).flat_map(|i| [half(i % side), half(i / side)].concat()).collect()
}

/// GLM-5.3's way into the text (transformers' `Glm5NextVisionModel`'s `post_layernorm`, `downsample` and `merger`, `Glm5NextVisionPatchMerger`): an RMS
/// norm with a weight of each patch's row (role `proj_norm`, eps `rms_eps`); each block of patches (`Patches::merge` a side) as one row of its patches'
/// channels interleaved, channel c of its patch k at c merge^2 + k (the 2 x 2 convolution's input, its weight read as a product), through a product with
/// a bias into `out` (roles `proj_merge`, `proj_merge_bias`); a product with no bias, `out` to `out` (`proj_up`); a LayerNorm with a bias (roles
/// `proj_merged_norm`, `proj_merged_norm_bias`, eps `ln_eps`); the GELU (erf); the gate's and the up's products with no bias into `inter` (`proj_gate`,
/// `proj_mid`), the gate clamped above at `limit` and the up to within +-`limit`, bf16(silu(gate)) times up; a product with no bias into `out`
/// (`proj_down`): the text model's width. Each product's f32 sums and its bias rounded once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Downsample {
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub inter: usize,
    pub limit: f32,
    pub out: usize,
}

/// Nemotron 3.5's way into the text (the release's `vision_projector.vision_final_layernorm`, its pixel shuffle and `mlp1`; transformers'
/// `NemotronH_Omni_Reasoning_V3MultiModalProjector`): where `norm_eps` is said, a LayerNorm with a bias of each patch's row (roles `proj_norm`,
/// `proj_norm_bias`: the tower's final norm, which the release has where its text model has draft layers); each block of patches (`Patches::merge` a
/// side) as one row of its patches' rows side by side in the block's row order (the release's pixel shuffle, version 2: channel c of patch k at k hidden
/// + c); an RMS norm with a weight of that row (role `proj_merged_norm`, eps `rms_eps`: the square mean in f32, the row times the root and the weight in
/// f32, rounded once, as Nemotron-H's RMS norm); a product with no bias into `hidden` (role `proj_up`), `act`, a product with no bias into the text's
/// width `out` (role `proj_down`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shuffle {
    pub norm_eps: Option<f32>,
    pub rms_eps: f32,
    pub hidden: usize,
    pub act: Act,
    pub out: usize,
}

/// Hy4's way into the text (its tower's `perceive`, transformers' `HYV4VLVisionPatchMerger`): an RMS norm with a weight of each patch's row (role
/// `proj_norm`, eps `norm_eps`; the normed row rounded, then the weight's product rounded); each block of patches (`Patches::merge` a side) as one row of
/// its patches' channels interleaved, channel c of its patch k at c merge^2 + k (the 2 x 2 convolution's input, its weight read as a product); a product
/// with a bias into `hidden` (roles `proj_up`, `proj_up_bias`), `act`, a product with a bias into the text's width `out` (roles `proj_down`,
/// `proj_down_bias`: the 1 x 1 convolution); and after each row of blocks of the image the learned row of a line's end (role `newline`). An image of
/// rows x columns blocks is rows x (columns + 1) rows for the text, in that order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Merger {
    pub norm_eps: f32,
    pub hidden: usize,
    pub act: Act,
    pub out: usize,
}

/// Muse Glimmer's and Muse Spark's way into the text (the tower's `ln_post`, its pixel shuffle, the model's `vision_adapter` and `vision_projection`): a
/// LayerNorm with a bias of each patch's row (roles `proj_norm`, `proj_norm_bias`, eps `norm_eps`); each block of patches (`Patches::merge` a side) as one
/// row of the block's rows' channels interleaved, channel c of its patch k at c * merge^2 + k (the release's pixel shuffle); then three products with no
/// bias, `act` after each of the first two: into `hidden` (role `proj_up`), `hidden` again (`proj_mid`), and the text model's width `out` (`proj_down`).
/// The release norms these rows with no weight (its perception norm, at the text model's `rms_norm_eps`) as its embedding norms a token's row: the text
/// model's own norm of its embedding (`Embed::norm`) is that norm, and it reads an image's rows in their tokens' place before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adapter {
    pub norm_eps: f32,
    pub hidden: usize,
    pub act: Act,
    pub out: usize,
}

/// A LayerNorm with a bias of each patch's row (roles `proj_norm`, `proj_norm_bias`, eps `norm_eps`), each block of patches
/// (`Patches::merge` a side) as one row, then two products with `act` between (roles `proj_up`, `proj_down`, and their `_bias` where `bias`), of `hidden`
/// neurons, into `out`: the text model's width, a row a block. With `merged_norm`, the block's row through a LayerNorm with a bias of its own (roles
/// `proj_merged_norm`, `proj_merged_norm_bias`, that eps) before the first product (MiniCPM-V's tower's last norm and its merger's).
#[derive(Clone, Copy, PartialEq)]
pub struct Projector {
    pub norm_eps: f32,
    pub hidden: usize,
    pub act: Act,
    pub out: usize,
    pub bias: bool,
    pub merged_norm: Option<f32>,
    /// Mistral 3's projector (transformers' `Mistral3MultiModalProjector`): the row's norm an RMS norm with a weight alone (role `proj_norm`, the square
    /// mean in f32, the normed row rounded, then the weight's product rounded), and each block's rows as one row of their channels interleaved (channel c
    /// of its patch k at c merge^2 + k: torch's `unfold`) through a product with no bias into the tower's width (role `proj_merge`, the patch merger's
    /// `merging_layer`) before the first product.
    pub merging: bool,
    /// The tower's own last norm before the projector's: a LayerNorm with a bias of each patch's row (roles `post_norm`, `post_norm_bias`, this eps;
    /// Cosmos3-Edge's `post_layernorm`), its rows rounded. None: the projector's norm reads the last layer's rows.
    pub post_norm: Option<f32>,
    /// The tower's own last norm before the projector's, an RMS norm with a weight (role `post_norm`, this eps; dots3.note's `post_trunk_norm`), rounded
    /// as a layer's norm is. None: as `post_norm` says.
    pub post_rms: Option<f32>,
    /// No norm of the patches' rows at all (`norm_eps` is then not read, and there is no role `proj_norm`): the block's row is the last layer's rows side
    /// by side (Inkling 2's `Inkling2VisionMerger`); with `post_rms`, the last layer's rows through that norm, rounded once (Kimi-K3's).
    pub bare: bool,
    /// An RMS norm with a weight alone of the image's rows after the last product (role `out_norm`, this eps; rounded once: Kimi-K3's `post_norm`).
    pub out_rms: Option<f32>,
}

/// The derived form, with `merged_norm` said only where it is set: LFM3-VL's projector reads as it did before the field (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Projector");
        d.field("norm_eps", &self.norm_eps).field("hidden", &self.hidden).field("act", &self.act).field("out", &self.out).field("bias", &self.bias);
        if let Some(e) = self.merged_norm {
            d.field("merged_norm", &e);
        }
        if self.merging {
            d.field("merging", &true);
        }
        if let Some(e) = self.post_norm {
            d.field("post_norm", &e);
        }
        if let Some(e) = self.post_rms {
            d.field("post_rms", &e);
        }
        if self.bare {
            d.field("bare", &true);
        }
        if let Some(e) = self.out_rms {
            d.field("out_rms", &e);
        }
        d.finish()
    }
}

/// Window Q-Former projectors (Granite Vision's): one a tap (`taps`, each with tensors of its own, roles `p{k}.*` of projector k), all of one shape.
/// A projector reads a tile's rows after the tower's layer its tap says: a LayerNorm with a bias of each row (roles `norm`, `norm_bias`, eps
/// `norm_eps`); the tile's grid of rows cut into windows of `window` x `window`; each window's keys its rows plus a learned row a place in the window
/// (role `places`); its `queries` x `queries` queries a learned row each (role `query`) plus the window's rows brought down to that many (the tap's
/// `pick`). The queries go through a LayerNorm (roles `q_norm`, `q_norm_bias`, eps `eps`) and one layer of the BLIP-2 Q-Former, each part followed by
/// a product, its sum with the part's input and a LayerNorm (post-norm): attention among the window's queries (`heads` heads, roles `self_q`,
/// `self_k`, `self_v`, `self_o`, `self_norm`, each with a `_bias`), attention of the queries over the window's keys (`cross_*`), and two products
/// with `act` between, of `inter` neurons (`up`, `down`, `ffn_norm`); the scores scaled by head^-0.5. The queries, back in the tile's row order
/// (tile side / window x queries a side), through a product with a bias into `out` (roles `out`, `out_bias`).
///
/// The rows an image gives a set: the base tile's, then the grid of the other tiles' rows side by side as the tiles lie, the rows and columns that
/// were black padding cut off (as the image was fitted, to the nearest pair), each row of that grid ended by the model's newline row (the tower's
/// role `newline`). The splice: an image's tokens' embeddings are zero, and set k's rows are added to the residual at the image's tokens before the
/// text model's layer `taps[k].layer` (deepstack); the text's first layer's set is what the first layer reads at those tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Windows {
    pub norm_eps: f32,
    pub window: usize,
    pub queries: usize,
    pub heads: usize,
    pub inter: usize,
    pub act: Act,
    pub eps: f32,
    pub out: usize,
    pub taps: Vec<Tap>,
}

/// One window projector's place: it reads the tower's rows after `after` of its layers, brings a window's rows down to its queries by `pick`, and
/// its rows are added before the text model's layer `layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    pub after: usize,
    pub pick: Pick,
    pub layer: usize,
}

/// How a window's rows are brought down to its queries, each query a block of rows (window / queries a side).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pick {
    /// The block's mean (an area interpolation).
    Mean,
    /// One row of the block: 0 its top left, 1 its top right, 2 its bottom left, 3 its bottom right (blocks of 2 x 2).
    Corner(usize),
}

/// How a tower's rows enter the text: each image's one `image_token` of the prompt made as many as the image's rows (its blocks, in order), each row
/// written in the place of its token's embedding; `positions` the rows' positions in the text. With `marks`, the image's tokens are put between the
/// two marks (the tokenizer's tokens of these texts), as the release's processor puts them (Muse Spark's: its template writes an image as the image
/// token alone).
#[derive(Clone, Copy, PartialEq)]
pub struct Splice {
    pub image_token: u32,
    /// The text the chat's image part is written as before the template runs: the image token between its markers, as the release's template writes an
    /// image part.
    pub place: &'static str,
    pub positions: ImagePositions,
    pub marks: Option<[&'static str; 2]>,
    /// The rows go in after the text's norm of its embedding (`Embed::norm`), which they do not go through (Inkling 2's: transformers'
    /// `Inkling2NormedEmbedding` norms the tokens' rows before the image's are put in). They are then a set added before the text's first layer
    /// (`TowerDesc::set_layers`): an image's tokens' embeddings are zero, and a zero row's norm is zero.
    pub after_norm: bool,
}

/// The derived form, with `marks` and `after_norm` said only where they are set: the towers before the fields read as they did (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Splice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Splice");
        d.field("image_token", &self.image_token).field("place", &self.place).field("positions", &self.positions);
        if let Some(m) = &self.marks {
            d.field("marks", m);
        }
        if self.after_norm {
            d.field("after_norm", &true);
        }
        d.finish()
    }
}

/// The positions an image's rows take in the text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImagePositions {
    /// Each row its place in the sequence, as a text token's (LFM3-VL: its text model's rotary turns by one position).
    Sequence,
    /// MiniCPM-V 4.7's canvas M-RoPE (transformers' `MiniCPMV4_7Model.get_rope_index`; `vision::canvas_positions`): an image of slices (`Slices`) laid
    /// on one canvas of its slices' grid of tokens, the thumbnail stretched over it, each slice at its place, the marks at the corners they open or
    /// close; the text's rotary is M-RoPE (t, h, w).
    Canvas,
    /// Hy4's (transformers' `HYV4VLModel.get_rope_index`): the image's rows of blocks, each ended by its line's end (`Merger`), as a grid of rows x
    /// (columns + 1) tokens at M-RoPE positions (p, p + its row, p + its column) from the image's first position p, the text after it from p + the
    /// larger of rows and columns + 1 (the Qwen-VL processors' reading of that grid); the text's rotary is M-RoPE (t, h, w).
    Rows,
    /// Qwen2-VL's (transformers' `Qwen2VLModel.get_rope_index`, Cosmos3-Edge's): the image's rows x columns of blocks at M-RoPE positions (p, p + its row,
    /// p + its column) from the image's first position p, the text after it from p + the larger of the two; the text's rotary is M-RoPE (t, h, w).
    Grid,
    /// Pixtral's processor's (transformers' `PixtralProcessor`): each row of the image's blocks a run of the image token, ended by the splice's first mark
    /// (`[IMG_BREAK]`), the last row by its second (`[IMG_END]`); the rows written over the runs in order, each token at its place in the sequence (the
    /// text's own rotary), the marks the text's tokens.
    Lines,
    /// Unlimited OCR's second release's (vLLM's `page_coordinates`; `vision::walk`): each image a page of its prompt, right behind a token `marker` of the
    /// text's (`<PAGE>`), its rows their places within the page, and the page the other axis of the text's rotary (`Dash`, PAGES).
    Pages { marker: u32 },
}

impl TowerDesc {
    /// The widest head of the tower's attention layers (0 where it has none).
    pub fn head_dim(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match l.mixer {
                TowerMixer::Attention { heads, .. }
                | TowerMixer::Plain { heads, .. }
                | TowerMixer::WindowMerge { heads, .. }
                | TowerMixer::Windowed { heads, .. }
                | TowerMixer::Axial { heads, .. }
                | TowerMixer::Scaled { heads, .. }
                | TowerMixer::Clamped { heads, .. }
                | TowerMixer::Triaxial { heads, .. }
                | TowerMixer::Fused { heads, .. } => Some(self.hidden / heads),
                TowerMixer::Slim { heads, width, .. } => Some(width / heads),
                TowerMixer::GatedConv { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// How many times smaller a side the grid of patches is after layer `l` than at the patch stage: the windows of the window merges up to it.
    pub fn shrunk_after(&self, l: usize) -> usize {
        self.layers.iter().take(l + 1).map(|x| if let TowerMixer::WindowMerge { window, .. } = x.mixer { window } else { 1 }).product()
    }

    /// The sets of rows an image gives the text: one, or one a window projector, or the main one and one a tap of a connector of routes.
    pub fn sets(&self) -> usize {
        self.set_layers().map_or(1, |l| l.len())
    }

    /// The layers of the text model a tower's sets of rows are added before, a set each, in the sets' order: a window projector's (`Tap::layer`), or
    /// a connector of routes' main set before the first layer and each tap's before its own, or the one set of rows that go in after the embedding's
    /// norm before the first (`Splice::after_norm`); None where the image's rows are written over its tokens' embeddings.
    pub fn set_layers(&self) -> Option<Vec<usize>> {
        match &self.projector {
            TowerOut::Windows(w) => Some(w.taps.iter().map(|t| t.layer).collect()),
            TowerOut::Routes(r) => Some(std::iter::once(0).chain(r.taps.iter().map(|t| t.layer)).collect()),
            _ => self.splice.after_norm.then(|| vec![0]),
        }
    }

    /// The patches a side of a tile and the rows a side a tile gives each set (a tower of tiles with window projectors), else None.
    pub fn tile_rows(&self) -> Option<(usize, usize)> {
        let (t, w) = (self.tiles.as_ref()?, self.projector.windows()?);
        let side = t.side / self.patches.patch;
        Some((side, side / w.window * w.queries))
    }
}

/// An audio tower of causal convolutions over the waveform (Muse Spark's: transformers' `MuseSparkAudioModel`), no attention and no spectrogram. The waveform
/// is mono at `rate` samples a second, each sample a bf16 value, padded with zeros to a whole number of tokens. It goes through `stages` in order, each:
/// its patch stage (each `patch` consecutive rows of the stage before as one row, the waveform's samples the first stage's rows of one, a product with a
/// bias into `width` (roles `patch`, `patch_bias`), then an RMS norm with a weight (`patch_norm`)), then `depth` blocks, each x += down(act(up(rms(conv(x)))))
/// (block j's roles `b{j}.conv`, `b{j}.conv_bias`: each channel's own `kernel` taps over its own past, zeros before the waveform's start, with a bias;
/// `b{j}.norm`; `b{j}.up`, `b{j}.up_bias` of `inter` neurons, `act`, `b{j}.down`, `b{j}.down_bias`). Then an RMS norm with a weight (role `norm`), a product
/// with a bias into the text's width `out` (`proj`, `proj_bias`) and an RMS norm with a weight (`post_norm`): a row a token, a token every product of the
/// stages' patches samples. Every RMS norm takes `eps` and rounds once (the square mean in f32, the row times its weight). The release norms the rows
/// again with no weight, as its embedding norms a token's row: the text model's own norm of its embedding, which reads them in their tokens' place. In the
/// text a clip is `place` (the template's), made the first mark, as many `audio_token` as its tokens, the second mark (`marks`, the tokenizer's tokens of
/// these texts), at their places in the sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioDesc {
    pub stages: Vec<AudioStage>,
    pub eps: f32,
    pub act: Act,
    pub out: usize,
    pub rate: usize,
    pub audio_token: u32,
    pub place: &'static str,
    pub marks: [&'static str; 2],
}

/// A stage of an audio tower (`AudioDesc`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioStage {
    pub patch: usize,
    pub width: usize,
    pub depth: usize,
    pub kernel: usize,
    pub inter: usize,
}

impl AudioDesc {
    /// The waveform's samples a token: the product of the stages' patches.
    pub fn samples_per_token(&self) -> usize {
        self.stages.iter().map(|s| s.patch).product()
    }

    /// The tokens a clip of `samples` samples is: its samples over a token's, rounded up (the processor's).
    pub fn tokens(&self, samples: usize) -> usize {
        samples.div_ceil(self.samples_per_token().max(1))
    }
}

/// Which layer holds the router and routed experts that a layer's block of experts runs, among the layers as they run (`order`: each one's description block
/// and pass, `describe::Described::order`; `blocks`: the description's): for the layer at `at`, the first pass's layer of the block that owns them, a
/// bank's holder (`Moe::experts_block`) or its own block, every pass of a looped run alike (its weights are held once, by its first pass). A block of
/// experts an engine holds is a layer that owns its own (`Some(at)`); None for a layer that is no block of experts. The one rule every check of an
/// engine's experts, routers or traced choices against the description takes (src/logits.rs `experts_apart`, `held_on_choices`, `held_to_ref`,
/// `Routers`; the reference's `RefModel::experts_owner`): an engine traces a choice a layer that runs, and holds a block's experts once.
pub fn experts_owner(order: &[(usize, usize)], blocks: &[Block], at: usize) -> Option<usize> {
    let &(b, _) = order.get(at)?;
    let Body::Ffn(Ffn::Moe(m)) = &blocks.get(b)?.body else { return None };
    let owner = m.experts_block(b);
    order.iter().position(|&x| x == (owner, 0))
}

/// Looped depth (K4): a run of the description's blocks run more than once, pass after pass, over the same weights. The description names the run's
/// blocks once, and their tensors once (`describe::Described::looped`, beside the blocks it is of); what runs is the blocks before the run, the run
/// `passes` times, then the blocks after it (`order`). A pass's blocks are the first pass's in every weight, and in nothing a sequence holds: each pass of
/// an attention has keys and values of its own (a position's in the second pass are made of the residual the first left), and each pass of a mixer with
/// a state a state of its own (`PassCache::Own`). The run is whole layers of the model: `blocks.0..blocks.1`, every block of the description for a
/// model whose whole stack loops (Nanbeige's `num_loops`), a section of it for one that loops its middle (Dory's recurrent layers between its input
/// and output ones; Inkling 2 Mini's layers 6 to 18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Looped {
    /// The run: the description's blocks `blocks.0..blocks.1`.
    pub blocks: (usize, usize),
    /// How many times the run runs: 2 or more (a run that runs once is no loop, and a builder says none).
    pub passes: usize,
    /// What becomes of the residual between one pass and the next.
    pub between: Between,
    /// What each pass's attention holds of a sequence's past.
    pub cache: PassCache,
}

/// What is done to the residual a pass leaves before the next pass's first block reads it (`Looped::between`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Between {
    /// Nothing: the next pass's first block reads the residual as the last block's rule left it (Nanbeige's `skip_loop_final_norm`).
    AsIs,
    /// The model's final norm, in place: after each pass but the last, the residual is the final norm of itself (its kind, its eps, its weight: the
    /// one tensor), and the next pass's first block's own norm reads that. After the last pass the final norm is the model's, before the head, as in
    /// a model with no loop (Nanbeige's: its class norms the hidden state after every loop).
    FinalNorm,
    /// Before every pass, the first too: the final norm of the residual plus the final norm of the residual the run was entered with, which each
    /// pass starts again from (Dory's: `norm(h) + norm(h at the run's start)`). The CPU reference runs it (`RefLayer::enters`), and the executor in a
    /// model of the normalized residual (`Residual::Lerp`: `dynamic::ngpt`, the entry's norm kept in a slot of its own) and in one of the latent
    /// attention on plain residuals (`lower::latent_moe`, the same slot); the dense lowering of plain layers refuses it (`Looped::PLUS_ENTRY_NOT_RUN`).
    FinalNormPlusEntry,
    /// Every pass after the first starts again from where the run was entered, and reads the pass before through messages (Inkling 2 Mini's, a run of
    /// blocks on the normed depth mix, `DepthMixP::normed`, that starts where a group of layers does): the depth mix's state, its sources and its open
    /// group's partial sum, is put back as the run's first block found it, so a pass's blocks mix the groups closed before the run and that pass's own.
    /// Each block of a later pass then takes a message an input: the normed mix (the depth mix's function, a learned query a message) of the groups the
    /// pass before closed after its first (the first is the residual the run was entered with, every pass's alike) and of the residual it left. An
    /// attention's block takes three, its queries', keys' and values' (the model's roles `msg_queries` [2 blocks of the run's layers, hidden]: a layer's
    /// rows 2i and 2i + 1 its attention's queries' and its feed-forward's; `msg_kv_queries`, the same shape: its keys' and its values'), each into
    /// the input its mix made (the one mix where the block reads one, which then reads three inputs under its one norm; each of the three where it reads
    /// three), and a feed-forward's block one. An input h and its message m go through a gate of `rank`: g = down [n(h), n(m)], n the RMS norm with no
    /// weight at the model's epsilon, the pair rounded where the model's activations are and g too; the input becomes (1 - tanh(forget g)) h + tanh(gain
    /// g) m in fp32, which the block's norm then reads (roles `msg_down` [rank, 2 hidden], `msg_forget` and `msg_gain` [hidden, rank]; an attention's
    /// keys' and values' gates `msg_k_down`, `msg_k_forget`, `msg_k_gain` and `msg_v_down`, `msg_v_forget`, `msg_v_gain`). The first pass reads no message.
    Messages { rank: usize },
}

/// What a pass of a looped run holds of a sequence's past (`Looped::cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassCache {
    /// Keys and values of its own, a pass: pass p of a layer attends over what pass p of that layer wrote at the positions before; and a recurrent
    /// layer's state of its own, a pass, carried from token to token by that pass alone.
    Own,
    /// The last pass's alone: the earlier passes attend over the last pass's past and their own tokens and write nothing (Dory's
    /// `recurrent_kv_cache_mode` "last_loop"). Named so that a builder can say it; not run yet (`Looped::unbuilt`).
    Last,
}

impl Looped {
    /// The refusal of looped depth by a lowering that does not run it: the CPU reference computes it, and the executor runs it in a model of plain
    /// pre-norm layers of one attention and one MLP (`dynamic::lower::dense`), of the normalized residual (`dynamic::ngpt`), or of the latent attention
    /// on plain residuals with its indexer and experts (`dynamic::lower::latent_moe`).
    pub const NOT_RUN: &'static str = "looped depth (a run of layers run more than once over the same weights) outside a model of plain pre-norm layers of \
                                       one attention and one MLP, of the normalized residual or of the latent attention on plain residuals, which the \
                                       executor does not run yet";
    /// The refusal of a pass that starts from the final norm of the residual plus that of the run's entry (`Between::FinalNormPlusEntry`) by the dense
    /// lowering of plain layers: the CPU reference computes it, the executor runs it in a model of the normalized residual (`dynamic::ngpt`) and in one
    /// of the latent attention on plain residuals (`dynamic::lower::latent_moe`).
    pub const PLUS_ENTRY_NOT_RUN: &'static str = "looped depth whose every pass starts from the final norm of the residual plus the final norm of the run's \
                                                  entry, outside a model of the normalized residual or of the latent attention on plain residuals, which \
                                                  is not run yet";
    /// The refusal of passes that share the last pass's keys and values (`PassCache::Last`).
    pub const LAST_CACHE_NOT_RUN: &'static str =
        "looped depth whose earlier passes attend over the last pass's keys and values and write none of their own, which is not run yet";
    /// The refusal of a looped model whose layers are cut over GPUs (`split::Split`, a plan's stages): a pass would start on one GPU and end on another,
    /// and the run's later passes are listed after its first, so a stage of the model's layers is no stage of the layers that run. The whole model on one
    /// GPU runs it.
    pub const SPLIT_NOT_RUN: &'static str = "looped depth with the model's layers cut over GPUs (a pass that starts on one GPU and goes on on another), \
                                             which is not run yet: the whole model on one GPU runs it";
    /// The refusal of a looped model whose experts are in the expert cache (src/offload.rs, src/tiering.rs): a block of experts is read again by each
    /// pass in one step, which the cache's places and its guesses of a layer's next experts were not made for. Every expert on the GPU runs it.
    pub const CACHED_NOT_RUN: &'static str = "looped depth with its experts in the expert cache (a block's experts read again by each pass in one step), \
                                              which is not run yet: every expert on the GPU runs it";
    /// The refusal of a looped model with its last layers' matrices in the computer's memory (src/dense_ram.rs): a layer there is copied into one slot
    /// before it runs, and the same matrices run again in each pass as another layer of the run, which that slot was not made for. The whole model on
    /// the GPU runs it.
    pub const RAM_NOT_RUN: &'static str = "looped depth with its last layers' matrices in the computer's memory (the same matrices run again in each \
                                           pass as another layer), which is not run yet: the whole model on the GPU runs it";
    /// The refusal of a looped run whose first latent attention takes another's picks (a `shared` indexer): in a later pass the layer before it is the
    /// run's last, of the pass before, and which picks the release's code hands it there is not known. A shared indexer whose lender is in the run
    /// takes that pass's picks.
    pub const SHARED_FIRST_NOT_RUN: &'static str = "looped depth whose run starts at a latent attention that takes the picks of the layer before it (a \
                                                    shared indexer), which is not run yet";

    /// The refusal of passes that start again from the run's entry and read messages of the pass before (`Between::Messages`) by a lowering that does
    /// not run them: the CPU reference computes them, and the executor runs them in Inkling 2's layout (`dynamic::inkling2`).
    pub const MESSAGES_NOT_RUN: &'static str = "looped depth whose later passes start again from the run's entry and take gated messages from the pass \
                                                before, outside Inkling 2's layout, which the executor does not run yet";

    /// The loop over every block of a model of `blocks` blocks.
    pub fn whole(blocks: usize, passes: usize, between: Between) -> Looped {
        Looped { blocks: (0, blocks), passes, between, cache: PassCache::Own }
    }

    /// The form of the loop that neither the CPU reference nor the executor runs yet, as its refusal; None for the forms that run (a lowering may still
    /// refuse a form another runs: the dense lowering of plain layers, `Between::FinalNormPlusEntry`).
    pub fn unbuilt(&self) -> Option<&'static str> {
        match self.cache {
            PassCache::Last => Some(Self::LAST_CACHE_NOT_RUN),
            PassCache::Own => None,
        }
    }

    /// Whether the loop is one of a model of `blocks` blocks: a run of at least one block within them, run twice or more; else what is wrong, in words.
    pub fn held_by(&self, blocks: usize) -> crate::ffi::Result<()> {
        let (a, b) = self.blocks;
        if a >= b || b > blocks {
            return crate::ffi::err(format!("looped depth over blocks {a}..{b} of a model of {blocks}"));
        }
        if self.passes < 2 {
            return crate::ffi::err(format!("looped depth of {} passes, where a loop is two or more", self.passes));
        }
        Ok(())
    }

    /// The blocks in the order they run, each with its pass (0 outside the run): the blocks before the run, the run pass after pass, the blocks after.
    pub fn order(&self, blocks: usize) -> Vec<(usize, usize)> {
        let (a, b) = (self.blocks.0.min(blocks), self.blocks.1.min(blocks));
        let run = (0..self.passes.max(1)).flat_map(|p| (a..b).map(move |i| (i, p)));
        (0..a).map(|i| (i, 0)).chain(run).chain((b..blocks).map(|i| (i, 0))).collect()
    }

    /// How many blocks run of a model of `blocks` (`order`'s length).
    pub fn run(&self, blocks: usize) -> usize {
        blocks + (self.passes.max(1) - 1) * (self.blocks.1.min(blocks) - self.blocks.0.min(blocks))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelDesc {
    pub hidden: usize,
    pub vocab: usize,
    pub embed: Embed,
    pub blocks: Vec<Block>,
    pub final_norm: Norm,
    pub head: Head,
    pub mtp: Vec<MtpHead>,
    pub vision: Option<VisionDesc>,
    /// The default for kinds that do not set their own.
    pub rope: Option<Rope>,
}

impl ModelDesc {
    /// `f32_arithmetic`, with every attention's keys and values kept bf16 (`AttnRounding::Kept`): the description as the Metal backend runs it.
    pub fn f32_over_bf16_keys(&mut self) {
        self.f32_arithmetic();
        for b in self.blocks.iter_mut().chain(self.mtp.iter_mut().flat_map(|m| m.blocks.iter_mut())) {
            match &mut b.body {
                Body::Mixer(Mixer::Attention(a)) => a.rounding = AttnRounding::Kept,
                Body::Mixer(Mixer::Mla(a)) => a.kept = true,
                Body::Mixer(Mixer::Compressed(c)) => c.kept = true,
                _ => {}
            }
        }
    }

    /// Every rounding point a description names in f32: the attentions' (`AttnRounding::F32`), the residual streams', the norms' (the blocks', the final
    /// one, an attention's of its queries, keys, values and output, the latent attentions' q and key-value latents', a latent block of experts'), the
    /// head's (`Head::rounding`): the description as transformers runs it in float32, which the fixtures of `tests/runtime` were recorded in.
    pub fn f32_arithmetic(&mut self) {
        self.final_norm.rounding = Rounding::F32;
        for b in self.blocks.iter_mut().chain(self.mtp.iter_mut().flat_map(|m| m.blocks.iter_mut())) {
            b.norm_in.rounding = Rounding::F32;
            if let Some(n) = b.norm_out.as_mut() {
                n.rounding = Rounding::F32;
            }
            match &mut b.body {
                Body::Mixer(Mixer::Attention(a)) => {
                    a.rounding = AttnRounding::F32;
                    let gate = a.gate.as_mut().and_then(|g| g.norm.as_mut());
                    let own = [&mut a.q_norm, &mut a.k_norm, &mut a.v_norm, &mut a.o_norm];
                    own.into_iter().flatten().chain(gate).for_each(|n| n.rounding = Rounding::F32);
                    a.indexer.iter_mut().flat_map(Indexer::norms_mut).for_each(|n| n.rounding = Rounding::F32);
                }
                Body::Mixer(Mixer::Linear(l)) => l.rounding = LinearRounding::F32,
                Body::Mixer(Mixer::Mla(m)) => {
                    let own = [&mut m.q_norm, &mut m.kv_norm].into_iter().chain(m.k_rope_norm.as_mut());
                    own.chain(m.indexer.iter_mut().flat_map(Indexer::norms_mut)).for_each(|n| n.rounding = Rounding::F32);
                }
                // (a latent block's norms: Kimi-K3's on the weighed sum, Muse Spark's on the projected input and each expert's output)
                Body::Ffn(Ffn::Moe(Moe { latent: Some(l), .. })) => {
                    l.norm_in.iter_mut().chain(&mut l.expert_norm).chain(&mut l.norm_out).for_each(|n| n.rounding = Rounding::F32)
                }
                _ => {}
            }
            // (each expert's output's own norm, Ergo's)
            if let Body::Ffn(Ffn::Moe(Moe { out_norm: Some(n), .. })) = &mut b.body {
                n.rounding = Rounding::F32;
            }
            if let Residual::Streams(s) = &mut b.residual {
                s.rounding = Rounding::F32;
            }
        }
        for m in self.mtp.iter_mut() {
            (m.norm_embed.rounding, m.norm_hidden.rounding, m.final_norm.rounding) = (Rounding::F32, Rounding::F32, Rounding::F32);
        }
        self.head.rounding = Rounding::F32;
    }
}
