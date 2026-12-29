//! Checkpoint tensor names by naming convention (R3a, #136): where each convention keeps a model's parts, as data. The description builder (`describe`) names a
//! block's roles through these tables and spells no tensor name itself; `Described::check` holds a weight map to a checkpoint's safetensors index.
//!
//! A table lists a part's roles in order, each with its tensor under the layer's path: `{E}` is an expert (the role is then each expert's matrices, as
//! `Source::Experts`), and `a|b` matrices stacked by rows (`Source::Rows`, or each expert's rows). A builder keeps the roles its kind has (`roles`'s `keep`).
//! The conventions: Hugging Face's Llama-style names (`HF`, with Qwen's, Gemma's and the Kimi-linear and Muse parts beside them), DeepSeek's two (the V3-style
//! names transformers gives the latent attention and its experts, which GLM-5.3 and Kimi-K3 keep; the release's own of DeepSeek-V4), and Nemotron-H's
//! (`backbone.`).

use super::describe::Source;
use std::collections::BTreeSet;
use std::path::Path;

/// A part's roles: (role, tensor under the layer's path).
pub type Roles = &'static [(&'static str, &'static str)];

/// Where a convention keeps the model's own tensors. `{p}` is the text model's prefix.
pub struct Convention {
    pub name: &'static str,
    /// A layer's path, before its number.
    pub layers: &'static str,
    pub embed: &'static str,
    pub final_norm: &'static str,
    pub head: &'static str,
    /// The model's roles besides the embedding, the final norm and the head (under `{p}`).
    pub extra: Roles,
    /// Parts of a checkpoint that the language model does not run (vision and audio towers, their projectors, the draft layers): prefixes, or a
    /// suffix written after `*`.
    pub unread: &'static [&'static str],
}

impl Convention {
    /// Layer `l`'s path.
    pub fn layer(&self, prefix: &str, l: usize) -> String {
        format!("{}{l}", self.layers.replace("{p}", prefix))
    }
    pub fn embed(&self, prefix: &str) -> String {
        self.embed.replace("{p}", prefix)
    }
    pub fn final_norm(&self, prefix: &str) -> String {
        self.final_norm.replace("{p}", prefix)
    }
    pub fn head(&self, prefix: &str) -> String {
        self.head.replace("{p}", prefix)
    }
    pub fn extra(&self, prefix: &str) -> Vec<(String, Source)> {
        roles(self.extra, prefix.trim_end_matches('.'), 0, |_| true)
    }
    pub fn unread(&self) -> Vec<String> {
        self.unread.iter().map(|s| s.to_string()).collect()
    }
}

/// The parts of the Qwen3.5 layout the text model does not run: the vision tower, and what is under `mtp.` that no described draft head names.
const TOWERS: &[&str] = &["model.visual.", "mtp."];

/// ModernBERT's: its embedding under `embeddings.` with a norm of its own, its final norm `final_norm`; its heads (a classifier's, a masked token's), which
/// the embedding path reads (src/embed.rs `Spec::read`), not the description.
pub const MODERNBERT: Convention = Convention {
    name: "ModernBERT",
    layers: "{p}layers.",
    embed: "{p}embeddings.tok_embeddings.weight",
    final_norm: "{p}final_norm.weight",
    head: "",
    extra: &[("embed_norm", "embeddings.norm.weight")],
    unread: &["head.", "classifier.", "decoder."],
};

/// Hugging Face's Llama-style names (the plain dense decoders', and the base of Qwen3.5's, Gemma 4's, GLM's and Muse's).
pub const HF: Convention = Convention {
    name: "Hugging Face (Llama-style)",
    layers: "{p}layers.",
    embed: "{p}embed_tokens.weight",
    final_norm: "{p}norm.weight",
    head: "lm_head.weight",
    extra: &[],
    unread: TOWERS,
};

/// Gemma 4's: Hugging Face's, with its towers.
pub const GEMMA: Convention = Convention {
    name: "Gemma",
    unread: &["model.embed_audio.", "model.embed_vision.", "model.vision_embedder.", "model.vision_tower.", "model.audio_tower."],
    ..HF
};

/// EmbeddingGemma 2's (its wrapper's base model saved alone, `EmbeddingGemma2Model`): Hugging Face's under `language_model.`, with the vision and audio
/// towers and their embedders, which the text encoder does not run, and the projection after the final norm, which the embedding path reads
/// (src/embed.rs), not the description.
pub const EMBEDDING_GEMMA2: Convention = Convention {
    name: "EmbeddingGemma 2",
    unread: &["vision_tower.", "audio_tower.", "embed_vision.", "embed_audio.", "language_model.embedding_projection."],
    ..HF
};

/// Muse Spark's: Hugging Face's, with its audio and vision towers, the vision adapter and its projection, which the text model does not run (the
/// description reads the vision tower, its adapter and its projection where its config says the tower: `describe::muse_tower`).
pub const MUSE: Convention =
    Convention { name: "Muse Spark", unread: &["model.audio_tower.", "model.vision_tower.", "model.vision_adapter.", "model.vision_projection."], ..HF };

/// Muse Glimmer's: Hugging Face's under the wrapper's `model.language_model.`, with the vision tower, its adapter and its projection into the text model's
/// width, which the text model does not run (the description reads them where its config says the tower: `describe::muse_tower`, Muse Spark's).
pub const MUSE_GLIMMER: Convention =
    Convention { name: "Muse Glimmer", unread: &["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."], ..HF };

/// Apertus 1.5's (its wrapper `apertus1p5`): Hugging Face's, the text model under `model.language_model.`, with its VQ image tokenizer and its audio
/// tokenizer (the codes' encoders and decoders), which the text model does not run.
pub const APERTUS: Convention = Convention { name: "Apertus 1.5", unread: &["model.vision_tokenizer.", "model.audio_tokenizer."], ..HF };

/// MiniCPM-V's (its wrappers `minicpmv4_6`, `minicpmv4_7` and `minicpm_ocr`): Hugging Face's, the text model under `model.language_model.`, its head
/// `lm_head` beside it; the SigLIP vision tower (its window-attention merger inside it, `vit_merger`) and the merger into the text model's width, which
/// the text model does not run, and a draft layer its config counts (`mtp.`; the releases hold none, their drafters are repos of their own).
pub const MINICPM: Convention = Convention { name: "MiniCPM-V", unread: &["model.vision_tower.", "model.merger.", "mtp."], ..HF };

/// Alpamayo 2's (the driving policies `alpamayo2_edge` and `alpamayo2_super`): Hugging Face's, its vision-language model's text model under
/// `vlm.model.language_model.` and its head beside it at `vlm.lm_head`; the vision tower and its projector into the text model's width, and the action
/// expert (`expert.`: its own decoder layers, its action projections), which the text model does not run.
pub const ALPAMAYO: Convention =
    Convention { name: "Alpamayo 2", head: "vlm.lm_head.weight", unread: &["vlm.model.visual.", "vlm.model.projector.", "expert."], ..HF };

/// Granite Speech's (its wrapper `granite_speech`): Hugging Face's, the text model under `language_model.model.` and its head beside it at
/// `language_model.lm_head`, as the release saves them; the speech encoder (`encoder.`) and its query-transformer projector (`projector.`), which the text
/// model does not run, and the release's second file (`out_llm.safetensors`): a projection of the encoder's features onto the text vocabulary and its bias,
/// two tensors at the top of the names (`weight`, `bias`), the encoder's drafts of the text, which neither the text model nor the release's class reads.
pub const GRANITE_SPEECH: Convention =
    Convention { name: "Granite Speech", head: "language_model.lm_head.weight", unread: &["encoder.", "projector.", "weight", "bias"], ..HF };

/// Mistral 3's (its wrapper `mistral3`) as its retrieval releases have it (Nemotron 3.5 Rerank's and Embed's, whose text model reads both ways): Hugging
/// Face's, the text model under `model.language_model.` (under `language_model.` where the wrapper's base model is saved alone, `Mistral3Model`: Nemotron
/// 3.5 Embed's), its head the embedding; the Pixtral vision tower and its projector into the text model's width, under either, read as a tower where the
/// config describes one (`describe::pixtral_tower`), and the score head the release's own class keeps beside them (`language_model.score.`), which the
/// engine does not run: the reranker's scores are its sentence-transformers Dense module's (src/embed.rs), the same matrix.
pub const MISTRAL3_RETRIEVAL: Convention = Convention {
    name: "Mistral 3 (retrieval)",
    unread: &["model.vision_tower.", "model.multi_modal_projector.", "vision_tower.", "multi_modal_projector.", "language_model.score."],
    ..HF
};

/// Granite Docling's (its wrapper `granite_docling`): Hugging Face's, the text model under `model.text_model.`, its head `lm_head` (the embedding, as
/// released); the vision encoder with its connectors (`model.vision_model.`) and the router that picks a page's connector (`model.density_router.`), which
/// the text model does not run, and the multi-token-prediction layers (`mtp.`), which the release's class leaves unloaded for serving engines.
pub const GRANITE_DOCLING: Convention = Convention { name: "Granite Docling", unread: &["model.vision_model.", "model.density_router.", "mtp."], ..HF };

/// Granite Vision's (its wrapper `granite4_vision`): Hugging Face's, the text model under `model.language_model.`, its head `lm_head` (the embedding where
/// tied, as granite-vision-5.0-4b's is); the SigLIP vision tower (`model.vision_tower.`), the vector a row of image tiles ends with (`model.image_newline`)
/// and the window Q-Former projectors of the deepstack and spatial features (`model.layerwise_projectors.`, `model.spatial_projectors.`), which the text
/// model does not run: left unread where the config says no tower of the kind, else read as a tower of tiles (`describe::granite_vision_tower`, which
/// leaves the tower's pooling head and last norm alone).
pub const GRANITE_VISION: Convention = Convention {
    name: "Granite Vision",
    unread: &["model.vision_tower.", "model.image_newline", "model.layerwise_projectors.", "model.spatial_projectors."],
    ..HF
};

/// Unlimited OCR's (its wrapper `unlimited_ocr`): Hugging Face's, the text model under `model.` and its head `lm_head`; the SAM and CLIP vision encoders
/// (`model.sam_model.`, `model.vision_model.`), the projector into the text model's width (`model.projector.`) and the two vectors a row of an image's
/// features and a view end with (`model.image_newline`, `model.view_seperator`, as the release spells it), which the text model does not run.
pub const UNLIMITED_OCR: Convention = Convention {
    name: "Unlimited OCR",
    unread: &["model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator"],
    ..HF
};

/// Unlimited OCR's second release's (`unlimited-ocr`): the first's, and beside each layer's router (`self_attn.dash_router.`) the products and norms
/// of an earlier indexer (`self_attn.indexer.{q,k}_proj`, `{q,k}_norm`), which the family's readers drop where the router is there (SGLang's says they
/// are zeroed and would shadow the router's): no part of the model reads them.
pub const UNLIMITED_OCR_2: Convention = Convention {
    name: "Unlimited OCR (DASH)",
    unread: &[
        "model.sam_model.",
        "model.vision_model.",
        "model.projector.",
        "model.image_newline",
        "model.view_seperator",
        "*.self_attn.indexer.q_proj.weight",
        "*.self_attn.indexer.k_proj.weight",
        "*.self_attn.indexer.q_norm.weight",
        "*.self_attn.indexer.k_norm.weight",
    ],
    ..HF
};

/// Step5's (its wrapper `step5_vl`, or its text model alone): Hugging Face's, the text model under `model.` and its head `lm_head`; the vision encoder
/// (`vision_model.`) and its projector into the text model's width (`vit_large_projector.`), which the text model does not run, and a vector a full layer
/// (`self_attn.ssmax_s`) that the family's readers load and no arithmetic of theirs reads. Its draft layers follow the model's under the same names
/// (`model.layers.{layers + j}.`): left by the builder, by their numbers.
pub const STEP5: Convention = Convention { name: "Step5", unread: &["vision_model.", "vit_large_projector.", "*.self_attn.ssmax_s"], ..HF };

/// MiMo V2's: Hugging Face's, with its audio encoder, the speech codes' embeddings and the vision tower, which the text model does not run. Its draft
/// layers (`model.mtp.layers.`) are read as draft heads.
pub const MIMO: Convention = Convention { name: "MiMo V2", unread: &["audio_encoder.", "speech_embeddings.", "visual."], ..HF };

/// MiniMax M3's (its vision-language wrapper `minimax_m3_vl`): the text model under `language_model.model.`, its head beside it at `language_model.lm_head`;
/// the vision tower and its two projectors into the text model's width, which the text model does not run; and an expert matrix's `input_global_scale`,
/// the scale of a static 4-bit quantization of the matrix's input that the release's quantization does not use (its activations are quantized by their own
/// size, `activation_scheme` "dynamic") and that the weights' reconstruction does not read.
pub const MINIMAX: Convention = Convention {
    name: "MiniMax M3",
    layers: "language_model.model.layers.",
    embed: "language_model.model.embed_tokens.weight",
    final_norm: "language_model.model.norm.weight",
    head: "language_model.lm_head.weight",
    extra: &[],
    unread: &["vision_tower.", "multi_modal_projector.", "patch_merge_mlp.", "*.input_global_scale"],
};

/// LFM's: Hugging Face's, the norm after the last layer under the name `embedding_norm` (it norms no embedding: the head reads it), and no towers.
pub const LFM: Convention = Convention { name: "LFM", final_norm: "{p}embedding_norm.weight", unread: &[], ..HF };

/// LFM3-VL's (its wrapper `lfm3_vl`): LFM's, the text model under `model.language_model.`; the vision tower (`model.vision_tower.`) and its projector
/// (`model.multi_modal_projector.`), which the text model does not run.
pub const LFM_VL: Convention = Convention { name: "LFM (vision-language wrapper)", unread: &["model.vision_tower.", "model.multi_modal_projector."], ..LFM };

/// Ling's (the `bailing_hybrid` text model under `model.`, in its vision-language wrapper too): Hugging Face's, the embedding under the name
/// `word_embeddings`; the vision tower and its projector into the text model's width, which the text model does not run. Its draft layers follow the
/// model's under the same names (`model.layers.{L}.`) and are read as draft heads.
pub const LING: Convention = Convention { name: "Ling", embed: "{p}word_embeddings.weight", unread: &["model.visual.", "linear_proj."], ..HF };

/// LLaDA2's: Hugging Face's layout, the embedding under the name `word_embeddings`; no part of a checkpoint is left.
pub const LLADA2: Convention = Convention { name: "LLaDA2", embed: "{p}word_embeddings.weight", unread: &[], ..HF };

/// ERNIE 5.5's: Hugging Face's layout under `model.`, with the hyper-head's roles (`mhc_contract`: its matrix stored transposed) and the logits'
/// correction's two (`model.lm_head.multimax_*`, beside the head `lm_head.weight`). Its drafter is under `model.mtp.` and is read (`part::ERNIE_DRAFT`).
pub const ERNIE: Convention = Convention {
    name: "ERNIE",
    extra: &[
        ("out_hc_fn", "^mhc_contract.hc_head_fn"),
        ("out_hc_base", "mhc_contract.hc_head_base"),
        ("out_hc_scale", "mhc_contract.hc_head_scale"),
        ("logit_ranges", "lm_head.multimax_ranges"),
        ("logit_ts", "lm_head.multimax_ts"),
    ],
    unread: &[],
    ..HF
};

/// Hunyuan's: Hugging Face's layout under `model.`, with the hyper-head's roles (`model.hc_head`). Its drafter (`model.dfly_layers.`) and its vision
/// tower with the adapter into the text model's width (`vit.`) are parts the description leaves: the text model runs without either (a Hy4
/// release's tower is read where its config says one: `describe::hy4_tower`).
pub const HUNYUAN: Convention = Convention {
    name: "Hunyuan",
    extra: &[("out_hc_fn", "hc_head.hc_head_fn"), ("out_hc_base", "hc_head.hc_head_base"), ("out_hc_scale", "hc_head.hc_head_scale")],
    unread: &["vit.", "model.dfly_layers."],
    ..HF
};

/// Mistral's own names, as its consolidated checkpoints hold them (Mistral Large's release, whose config's `transformers_weights` points transformers at
/// that checkpoint): no prefix, the embedding `tok_embeddings`, the head `output`; the vision encoder, its norm, patch merger and adapter into the text
/// model's width, and the draft model (`mtp_dspark.`), which the text model does not run.
pub const MISTRAL: Convention = Convention {
    name: "Mistral (consolidated)",
    layers: "layers.",
    embed: "tok_embeddings.weight",
    final_norm: "norm.weight",
    head: "output.weight",
    extra: &[],
    unread: &["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.", "mtp_dspark."],
};

/// Ergo's, as its release holds them (the names its training framework exports for serving): no prefix, the embedding `tok_embeddings`, the final norm
/// `norm`, the head `output`. The release holds nothing the description does not read.
pub const ERGO: Convention =
    Convention { name: "Ergo", layers: "layers.", embed: "tok_embeddings.weight", final_norm: "norm.weight", head: "output.weight", extra: &[], unread: &[] };

/// Cosmos3-Edge's (its unified checkpoint, whose root index names shards in the folders `transformer/` and `vision_encoder/`): no prefix, the embedding,
/// the final norm and the head under Hugging Face's own names; a layer's attention under diffusers' names and its MLP of two products
/// (`part::COSMOS_ATTN`, `part::COSMOS_MLP`). Left unread: the SigLIP-2 vision encoder and its projector into the text model's width where the description
/// reads no tower (`describe::cosmos_tower` reads them, `part::COSMOS_TOWER`), and the diffusion
/// generator the text model's shards hold beside it: a layer's own norms and MLP (`*_moe_gen`), its attention's products and norms (`add_q_proj`,
/// `add_k_proj`, `add_v_proj`, `to_add_out`, `norm_added_q`, `norm_added_k`) and its norm of the text's keys for its own attention
/// (`k_norm_und_for_gen`, which the text model's attention does not run: `qk_norm_for_text` is false), and its projections in and out, time embedder and
/// action projections.
pub const COSMOS: Convention = Convention {
    name: "Cosmos3-Edge",
    layers: "layers.",
    embed: "embed_tokens.weight",
    final_norm: "norm.weight",
    head: "lm_head.weight",
    extra: &[],
    unread: &[
        "model.visual.",
        "model.projector.",
        "proj_in.",
        "proj_out.",
        "time_embedder.",
        "action_proj_in.",
        "action_proj_out.",
        "action_modality_embed",
        "*_moe_gen.weight",
        "*.mlp_moe_gen.up_proj.weight",
        "*.mlp_moe_gen.down_proj.weight",
        "*.self_attn.add_q_proj.weight",
        "*.self_attn.add_k_proj.weight",
        "*.self_attn.add_v_proj.weight",
        "*.self_attn.to_add_out.weight",
        "*.self_attn.norm_added_q.weight",
        "*.self_attn.norm_added_k.weight",
        "*.self_attn.k_norm_und_for_gen.weight",
    ],
};

/// Cosmos3-Nano's (its unified checkpoint, the layout of Cosmos3-Edge's): no prefix, a layer's attention under diffusers' names with its q and k norms
/// (`part::COSMOS_QK_ATTN`) and Hugging Face's gated MLP. Left unread: the vision encoder where the description reads none, whose tensors are at the top of
/// the names (`part::VISION_PARTS`), and the diffusion generator the text model's shards hold beside it: a layer's own
/// norms and MLP (`*_moe_gen`), its attention's products and norms, the final norm of its own, its projections in and out, its time embedder and its
/// sound and action projections.
pub const COSMOS_NANO: Convention = Convention {
    name: "Cosmos3-Nano",
    unread: &[
        "blocks.",
        "patch_embed.",
        "pos_embed.",
        "merger.",
        "deepstack_merger_list.",
        "proj_in.",
        "proj_out.",
        "time_embedder.",
        "audio_proj_in.",
        "audio_proj_out.",
        "audio_modality_embed",
        "action_proj_in.",
        "action_proj_out.",
        "action_modality_embed",
        "*_moe_gen.weight",
        "*.mlp_moe_gen.gate_proj.weight",
        "*.mlp_moe_gen.up_proj.weight",
        "*.mlp_moe_gen.down_proj.weight",
        "*.self_attn.add_q_proj.weight",
        "*.self_attn.add_k_proj.weight",
        "*.self_attn.add_v_proj.weight",
        "*.self_attn.to_add_out.weight",
        "*.self_attn.norm_added_q.weight",
        "*.self_attn.norm_added_k.weight",
    ],
    ..COSMOS
};

/// Kimi-K3's (the `kimi_linear` text model under `language_model.`), with the depth mix's output roles.
pub const KIMI: Convention = Convention {
    name: "Kimi linear",
    head: "language_model.lm_head.weight",
    extra: &[("out_mix_norm", "output_attn_res_norm.weight"), ("out_mix_proj", "output_attn_res_proj.weight")],
    unread: &["vision_tower.", "mm_projector."],
    ..HF
};

/// DeepSeek-V4 as released: no prefix, the weighted hyper-head's roles.
/// AliceAI: Hugging Face's names, the final depth mix's norm weight and projection under `attnres_final`; its draft layer (`mtp.`) is left by name.
pub const ALICE: Convention = Convention {
    name: "AliceAI",
    extra: &[("out_mix_norm", "attnres_final.res_norm_weight"), ("out_mix_proj", "attnres_final.res_proj.weight")],
    unread: &["mtp."],
    ..HF
};

pub const DEEPSEEK: Convention = Convention {
    name: "DeepSeek (release)",
    layers: "layers.",
    embed: "embed.weight",
    final_norm: "norm.weight",
    head: "head.weight",
    extra: &[("out_hc_fn", "hc_head_fn"), ("out_hc_base", "hc_head_base"), ("out_hc_scale", "hc_head_scale")],
    unread: &["mtp."],
};

/// DeepSeek-V4.1 as released (DeepSeek's names, as V4's): no hyper-head (lagged mHC collapses with the last block's weights); the draft layers, the
/// vision tower, its aligner and image markers, and the image tokens' choice bias of each router not read by the text model.
pub const DEEPSEEK_V41: Convention = Convention {
    name: "DeepSeek-V4.1 (release)",
    layers: "layers.",
    embed: "embed.weight",
    final_norm: "norm.weight",
    head: "head.weight",
    extra: &[],
    unread: &["mtp.", "vision.", "aligner.", "image_", "*.ffn.gate.bias_vl"],
};

/// DeepSeek-V4 as transformers saves it.
pub const DEEPSEEK_HF: Convention = Convention {
    name: "DeepSeek (transformers)",
    layers: "model.layers.",
    embed: "model.embed_tokens.weight",
    final_norm: "model.norm.weight",
    extra: &[("out_hc_fn", "model.hc_head.hc_fn"), ("out_hc_base", "model.hc_head.hc_base"), ("out_hc_scale", "model.hc_head.hc_scale")],
    ..DEEPSEEK
};

/// Qwen3.8-Flash-Next's (Ibis's model): Hugging Face's, with no final norm of its own (its final mixer's per-stream norm is the final
/// norm, the mixer's bottleneck the model's own roles).
pub const QWEN4X: Convention = Convention {
    name: "Qwen3.8-Flash-Next",
    final_norm: "{p}hyper_connection_mixer.hc_norm.weight",
    extra: &[("out_mix_down", "hyper_connection_mixer.input_mix_weight_down.weight"), ("out_mix_up", "hyper_connection_mixer.input_mix_weight_up.weight")],
    ..HF
};

/// Qwen4's (`qwen4_moe`): the preview's names, under the release's name.
pub const QWEN4: Convention = Convention { name: "Qwen4", ..QWEN4X };

/// Nemotron-H's (`backbone.`).
pub const NEMOTRON: Convention = Convention {
    name: "Nemotron-H",
    layers: "backbone.layers.",
    embed: "backbone.embeddings.weight",
    final_norm: "backbone.norm_f.weight",
    head: "lm_head.weight",
    extra: &[],
    unread: &["mtp."],
};

/// The Nemotron omni wrapper's (`nemotron_h_omni`: Nemotron 3.5 Super-VL): Nemotron-H's, the text model under `language_model.`; the RADIO vision tower
/// (`vision_model.`), the norm of its features (`vision_projector.`) and its projector (`mlp1.`), which the text model does not run, and the text
/// model's draft head (`language_model.mtp.`).
pub const NEMOTRON_OMNI: Convention = Convention {
    name: "Nemotron-H (omni wrapper)",
    layers: "language_model.backbone.layers.",
    embed: "language_model.backbone.embeddings.weight",
    final_norm: "language_model.backbone.norm_f.weight",
    head: "language_model.lm_head.weight",
    extra: &[],
    unread: &["language_model.mtp.", "vision_model.", "vision_projector.", "mlp1."],
};

/// Dory's (`backbone.`): Nemotron-H's layout, each of its layers one block (an attention's or an MLP's, `mixer.` the block's body), no final norm's
/// tensor (the final norm has no weight), the logits' scale a vocabulary entry beside the head (`lm_head.logit_scale`).
pub const DORY: Convention = Convention {
    name: "Dory",
    layers: "backbone.layers.",
    embed: "backbone.embeddings.weight",
    final_norm: "",
    head: "lm_head.weight",
    extra: &[("logit_scale", "lm_head.logit_scale")],
    unread: &[],
};

/// Inkling's (`inkling_mm_model`): the text model under `model.llm.`, its embedding normed by a weight of the model's (`embed_norm`), its head `unembed`;
/// the vision and audio towers and the draft layers (`model.mtp.`) not read.
pub const INKLING: Convention = Convention {
    name: "Inkling",
    layers: "model.llm.layers.",
    embed: "model.llm.embed.weight",
    final_norm: "model.llm.norm.weight",
    head: "model.llm.unembed.weight",
    extra: &[("embed_norm", "model.llm.embed_norm.weight")],
    unread: &["model.visual.", "model.audio.", "model.mtp."],
};

/// Inkling 2's (`inkling2`, `inkling2_loop`): Inkling's names (the text model under `model.llm.`, its embedding normed by a weight of the model's, its head
/// `unembed`), the final mix's query `attn_res.output_query` (the block attention residuals' queries are a layer's roles, under `model.llm.attn_res.`);
/// the draft layers (`layers.`, `markov_head.`, `fuse_weight`, `mask_embed`, `norm.weight`, at the top) not read; the vision tower (`model.visual.`) read
/// by its own tables (`part::INKLING2_TOWER`) where the config says one.
pub const INKLING2: Convention = Convention {
    name: "Inkling 2",
    layers: "model.llm.layers.",
    embed: "model.llm.embed.weight",
    final_norm: "model.llm.norm.weight",
    head: "model.llm.unembed.weight",
    extra: &[("embed_norm", "model.llm.embed_norm.weight"), ("out_mix_query", "model.llm.attn_res.output_query")],
    unread: &["model.visual.", "layers.", "markov_head.", "fuse_weight", "mask_embed", "norm.weight"],
};

/// The parts' tables.
pub mod part {
    use super::Roles;

    // ---- Hugging Face, Llama-style
    /// Attention: its input norm, the q/k/v/o products and their biases, the q and k norms.
    pub const ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
    ];
    /// The gated MLP after the attention's norm.
    pub const MLP: Roles =
        &[("norm_in", "post_attention_layernorm.weight"), ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight")];

    // ---- DFlash: a block draft model's own tensors, its layers' being Qwen3's (`ATTN`, `MLP`) with no prefix
    /// The context's product and its norm, and the final norm.
    pub const DFLASH: Roles = &[("main_proj", "fc.weight"), ("main_norm", "hidden_norm.weight"), ("final_norm", "norm.weight")];
    /// DFlash2's choice among pairs of candidates (`kinds::PairPick`).
    pub const DFLASH_PAIRS: Roles = &[
        ("pair_hidden", "candidate_selector.hidden_projection.weight"),
        ("pair_before", "candidate_selector.predecessor_codebook"),
        ("pair_after", "candidate_selector.successor_codebook"),
    ];
    /// A DSpark drafter's Markov head, the same choice without the row's state (`kinds::PairPick::state`).
    pub const DSPARK_MARKOV: Roles = &[("pair_before", "markov_head.markov_w1.weight"), ("pair_after", "markov_head.markov_w2.weight")];
    /// The logit a head that joins each row's softmax, of a drafter that has one (`attention_sink_bias`).
    pub const DFLASH_SINKS: Roles = &[("sinks", "self_attn.attention_sink_bias")];
    /// DFlash2's convolutions (`kinds::BlockConv`), a layer's attention's and its MLP's.
    pub const DFLASH_ATTN_CONV: Roles = &[("conv_base", "attention_conv.base_kernel"), ("conv_proj", "attention_conv.kernel_projection.weight")];
    pub const DFLASH_MLP_CONV: Roles = &[("conv_base", "mlp_conv.base_kernel"), ("conv_proj", "mlp_conv.kernel_projection.weight")];

    // ---- Cosmos3-Edge: a layer's attention under diffusers' names, its MLP of two products and no gate, with no prefix (`COSMOS`)
    /// Attention: its input norm and the q, k, v and output products (`to_q`, `to_k`, `to_v`, `to_out`).
    pub const COSMOS_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.to_q.weight"),
        ("k", "self_attn.to_k.weight"),
        ("v", "self_attn.to_v.weight"),
        ("o", "self_attn.to_out.weight"),
    ];
    /// Cosmos3-Nano's attention under the same names, with a bias each product where a config has them and its queries' and keys' norms a head
    /// (`norm_q`, `norm_k`: the text model's own, Qwen3's).
    pub const COSMOS_QK_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.to_q.weight"),
        ("q_bias", "self_attn.to_q.bias"),
        ("k", "self_attn.to_k.weight"),
        ("k_bias", "self_attn.to_k.bias"),
        ("v", "self_attn.to_v.weight"),
        ("v_bias", "self_attn.to_v.bias"),
        ("o", "self_attn.to_out.weight"),
        ("q_norm", "self_attn.norm_q.weight"),
        ("k_norm", "self_attn.norm_k.weight"),
    ];
    /// The MLP of two products after the attention's norm: `up` (transformers' `fc1`), the activation, `down` (`fc2`).
    pub const COSMOS_MLP: Roles = &[("norm_in", "post_attention_layernorm.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight")];

    /// An MLP of two products and no gate under transformers' names (Alpamayo 2 Edge's text model, Cosmos3-Edge's layout): `up` (`fc1`), the activation,
    /// `down` (`fc2`).
    pub const FC_MLP: Roles = &[("norm_in", "post_attention_layernorm.weight"), ("up", "mlp.fc1.weight"), ("down", "mlp.fc2.weight")];

    // ---- Granite Swash: Llama-style names, and a learned sink a head beside the attention's matrices
    pub const GRANITE_SINKS: Roles = &[("sinks", "self_attn.sinks")];
    /// Its mixture of experts (`granitemoe_swa`, GraniteMoeShared's block): the router and every expert's two matrices stacked a layer (`experts_gate_up`
    /// [experts, 2 inter, hidden], each expert's gate rows first; `experts_down` [experts, hidden, inter]).
    pub const GRANITE_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "block_sparse_moe.router.weight"),
        ("experts_gate_up", "block_sparse_moe.experts.gate_up_proj"),
        ("experts_down", "block_sparse_moe.experts.down_proj"),
    ];
    /// Its shared MLP: the gate's and the up's rows one matrix (`input_linear` [2 shared, hidden], the gate's first: read as two roles, each a range of its
    /// rows, `Source::RowsOf`), and the down product (`output_linear`).
    pub const GRANITE_SHARED: Roles = &[("shared_gate_up", "shared_mlp.input_linear.weight"), ("shared_down", "shared_mlp.output_linear.weight")];

    // ---- Flint: Qwen3-MoE's names, the attention's learned sink a head under the release's name
    pub const FLINT_SINKS: Roles = &[("sinks", "self_attn.softmax_offset")];

    // ---- Apertus: Llama-style parts under its own norms' names, the MLP of no gate and its xIELU's four numbers
    /// Attention with normed queries and keys after its norm `attention_layernorm`.
    pub const APERTUS_ATTN: Roles = &[
        ("norm_in", "attention_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
    ];
    /// The MLP up, xIELU, down after its norm `feedforward_layernorm`, the activation's numbers its module's parameters and buffers.
    pub const APERTUS_MLP: Roles = &[
        ("norm_in", "feedforward_layernorm.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("act_alpha_p", "mlp.act_fn.alpha_p"),
        ("act_alpha_n", "mlp.act_fn.alpha_n"),
        ("act_beta", "mlp.act_fn.beta"),
        ("act_eps", "mlp.act_fn.eps"),
    ];

    // ---- Kolibri-1: Qwen3-style attention and DeepSeek-V3's block of experts, each between two norms, under the release's names (transformers renames the
    // norms after each part `post_self_attn_layernorm` and `post_mlp_layernorm`, and the choice bias `mlp.gate.e_score_correction_bias`, as it loads them)
    /// Attention with normed queries and keys, its norm after it `post_attn_norm`.
    pub const KOLIBRI_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("norm_out", "post_attn_norm.weight"),
    ];
    /// Sigmoid-routed experts with the choice bias (`moe.router.expert_bias`, added to the logits) and a shared expert, its norm after it `post_ffn_norm`.
    pub const KOLIBRI_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "moe.router.expert_bias"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
        ("norm_out", "post_ffn_norm.weight"),
    ];

    // ---- Cohere2 MoE (Command A+): Hugging Face's names; a parallel block's feed-forward has no norm of its own (the dense ones: `MLP_BODY`)
    /// A block of experts on the attention's normed input: the router, each expert's three matrices, and the shared experts (`num_shared_experts` of them,
    /// one MLP of their widths together) under transformers' `shared_experts`.
    pub const COHERE_MOE: Roles = &[
        ("router", "mlp.gate.weight"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
    ];

    // ---- Beam: Qwen3-MoE's attention with an output gate's product and its bias a head, four norms a layer (before and after each part), DeepSeek-V3's
    // router with no shared expert
    /// Attention with normed queries and keys and the gate, its norm after it `post_attention_layernorm`.
    pub const BEAM_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("g_head_bias", "self_attn.gate_bias"),
        ("norm_out", "post_attention_layernorm.weight"),
    ];
    /// A dense layer's MLP between its two norms.
    pub const BEAM_MLP: Roles = &[
        ("norm_in", "pre_feedforward_layernorm.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("norm_out", "post_feedforward_layernorm.weight"),
    ];
    /// Sigmoid-routed experts with the choice bias, between the same two norms.
    pub const BEAM_MOE: Roles = &[
        ("norm_in", "pre_feedforward_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
        ("norm_out", "post_feedforward_layernorm.weight"),
    ];

    // ---- Dory: a layer of the checkpoint is a block, its body under `mixer.`; no norm has a weight
    /// An attention block: q, k, v and o, its gate's product (`g_proj`), the queries' scale a channel (`sqk`), the gate's (`s_gate`), the residual's rate
    /// (`attn_alpha`).
    pub const DORY_ATTN: Roles = &[
        ("q", "mixer.q_proj.weight"),
        ("k", "mixer.k_proj.weight"),
        ("v", "mixer.v_proj.weight"),
        ("o", "mixer.o_proj.weight"),
        ("g", "mixer.g_proj.weight"),
        ("q_chan", "mixer.sqk"),
        ("g_scale", "mixer.s_gate"),
        ("rate", "attn_alpha"),
    ];
    /// An MLP block: the gated MLP's three products, its gate's and up's scales a channel (`suv_gate`, `suv_up`), the residual's rate (`mlp_alpha`).
    pub const DORY_MLP: Roles = &[
        ("gate", "mixer.gate_proj.weight"),
        ("up", "mixer.up_proj.weight"),
        ("down", "mixer.down_proj.weight"),
        ("gate_scale", "mixer.suv_gate"),
        ("up_scale", "mixer.suv_up"),
        ("rate", "mlp_alpha"),
    ];

    // ---- Inkling: a layer's attention (`attn.`) after `attn_norm`, its output's convolution `attn_sconv`; the feed-forward after `mlp_norm`, its output's
    // convolution `mlp_sconv`; the gate and up of every MLP one matrix of their rows interleaved (`~`: `Source::Deinterleaved`)
    /// The attention block: its norm, the q, k, v, relative-state and o products (`wq_du`, ...), the q and k norms, the keys' and values' convolutions,
    /// the bank of biases by distance, the output's convolution.
    pub const INKLING_ATTN: Roles = &[
        ("norm_in", "attn_norm.weight"),
        ("q", "attn.wq_du.weight"),
        ("k", "attn.wk_dv.weight"),
        ("v", "attn.wv_dv.weight"),
        ("rel", "attn.wr_du.weight"),
        ("o", "attn.wo_ud.weight"),
        ("q_norm", "attn.q_norm.weight"),
        ("k_norm", "attn.k_norm.weight"),
        ("k_conv", "attn.k_sconv.weight"),
        ("v_conv", "attn.v_sconv.weight"),
        ("rel_table", "attn.rel_logits_proj.proj"),
        ("o_conv", "attn_sconv.weight"),
    ];
    /// A dense MLP block: its norm, the gate and up interleaved (`w13_dn`), down (`w2_md`), the output's learned scalar and its convolution.
    pub const INKLING_MLP: Roles = &[
        ("norm_in", "mlp_norm.weight"),
        ("gate_up", "~mlp.w13_dn.weight"),
        ("down", "mlp.w2_md.weight"),
        ("out_scale", "mlp.global_scale"),
        ("out_conv", "mlp_sconv.weight"),
    ];
    /// A block of experts: its norm, the router of the routed and the shared experts, its choice bias and learned scalar, the routed experts stacked (gate and
    /// up interleaved), the shared experts stacked so (the router's last experts, every token's: `Moe::sink`), the output's convolution.
    pub const INKLING_MOE: Roles = &[
        ("norm_in", "mlp_norm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.bias"),
        ("router_scale", "mlp.gate.global_scale"),
        ("experts_gate_up", "~mlp.experts.w13_weight"),
        ("experts_down", "mlp.experts.w2_weight"),
        ("sink_gate_up", "~mlp.shared_experts.shared_w13_weight"),
        ("sink_down", "mlp.shared_experts.shared_w2_weight"),
        ("out_conv", "mlp_sconv.weight"),
    ];

    // ---- Inkling 2 (`names::INKLING2`): Inkling's names, the clips' scales, the output gate, the sink's product; the full layers' three input norms and
    // their keys' and values' dynamic convolutions (`static_w`, `weight_proj`); the experts' gate and up interleaved (`~`), no shared experts. The block
    // attention residuals' queries are not under the layer (`model.llm.attn_res.`): the builder names them.
    /// A sliding layer's attention block: its norm, the q, k, v, relative-state, output gate, sink and o products, the clips' scales, the keys' and values'
    /// convolutions, the bank of biases by distance, the output's convolution.
    pub const INKLING2_ATTN: Roles = &[
        ("norm_in", "attn_norm.weight"),
        ("q", "attn.wq_du.weight"),
        ("k", "attn.wk_dv.weight"),
        ("v", "attn.wv_dv.weight"),
        ("rel", "attn.wr_du.weight"),
        ("g", "attn.gate_attn.weight"),
        ("sink_proj", "attn.attn_sink_proj.weight"),
        ("o", "attn.wo_ud.weight"),
        ("q_scale", "attn.q_l2_clip.scale"),
        ("rel_scale", "attn.rel_l2_clip.scale"),
        ("k_conv", "attn.k_sconv.weight"),
        ("v_conv", "attn.v_sconv.weight"),
        ("rel_table", "attn.rel_logits_proj.proj"),
        ("o_conv", "attn_sconv.weight"),
    ];
    /// A full layer's attention block: the three input norms (the queries' as the block's `norm_in`), the products and scales of a sliding layer's, the
    /// keys' and values' dynamic convolutions (their static taps and their taps' product).
    pub const INKLING2_FULL: Roles = &[
        ("norm_in", "q_input_norm.weight"),
        ("k_in_norm", "k_input_norm.weight"),
        ("v_in_norm", "v_input_norm.weight"),
        ("q", "attn.wq_du.weight"),
        ("k", "attn.wk_dv.weight"),
        ("v", "attn.wv_dv.weight"),
        ("rel", "attn.wr_du.weight"),
        ("g", "attn.gate_attn.weight"),
        ("sink_proj", "attn.attn_sink_proj.weight"),
        ("o", "attn.wo_ud.weight"),
        ("q_scale", "attn.q_l2_clip.scale"),
        ("rel_scale", "attn.rel_l2_clip.scale"),
        ("k_dconv", "attn.k_sconv.static_w"),
        ("k_dconv_proj", "attn.k_sconv.weight_proj"),
        ("v_dconv", "attn.v_sconv.static_w"),
        ("v_dconv_proj", "attn.v_sconv.weight_proj"),
        ("rel_table", "attn.rel_logits_proj.proj"),
        ("o_conv", "attn_sconv.weight"),
    ];
    /// A block of experts: its norm, the router with its choice bias, the routed experts stacked (gate and up interleaved), the output's convolution.
    pub const INKLING2_MOE: Roles = &[
        ("norm_in", "mlp_norm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.bias"),
        ("experts_gate_up", "~mlp.experts.w13_weight"),
        ("experts_down", "mlp.experts.w2_weight"),
        ("out_conv", "mlp_sconv.weight"),
    ];

    // ---- LongCat-Flash: Hugging Face's layout, a layer's two latent attentions, two MLPs and one block of experts each under an index of its own
    /// A latent attention under `self_attn.{0,1}`: DeepSeek-V3's names (its norm before it is the layer's `input_layernorm.{0,1}`).
    pub const LONGCAT_MLA: Roles = &[
        ("q_a", "q_a_proj.weight"),
        ("q_a_norm", "q_a_layernorm.weight"),
        ("q_b", "q_b_proj.weight"),
        ("kv_a", "kv_a_proj_with_mqa.weight"),
        ("kv_a_norm", "kv_a_layernorm.weight"),
        ("kv_b", "kv_b_proj.weight"),
        ("o", "o_proj.weight"),
    ];
    /// A dense MLP under `mlps.{0,1}` (its norm before it is the layer's `post_attention_layernorm.{0,1}`).
    /// Flash-Lite's n-gram embedding under `ngram_embeddings`: a table and a projection a table number (`{S}`), each role those stacked (`shards`).
    pub const LONGCAT_NGRAM: Roles = &[("ngram", "embedders.{S}.weight"), ("ngram_proj", "post_projs.{S}.weight")];
    pub const LONGCAT_MLP: Roles = &[("gate", "gate_proj.weight"), ("up", "up_proj.weight"), ("down", "down_proj.weight")];
    /// The block of experts: its router (`classifier`, the routed experts' rows then the identity ones') with the choice bias, the routed experts.
    pub const LONGCAT_MOE: Roles = &[
        ("router", "mlp.router.classifier.weight"),
        ("choice_bias", "mlp.router.e_score_correction_bias"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
    ];

    // ---- A.X-K2: DeepSeek-V3.2's names (`MLA`, `MLA_INDEXER`, `MOE`, `MLP_BODY`), a gated norm's RMS norm under `.norm` and its gate's two products beside
    // it (the release's `W_down` and `W_up`; transformers renames them `mlp.fc1` and `mlp.fc2`, and the queries' and gate's product `q_gate_proj`, as it
    // loads them)
    /// A layer's gated norm before its attention.
    pub const AXK2_NORM_IN: Roles = &[
        ("norm_in", "input_layernorm.norm.weight"),
        ("norm_in_gate_down", "input_layernorm.W_down.weight"),
        ("norm_in_gate_up", "input_layernorm.W_up.weight"),
    ];
    /// A layer's gated norm before its experts (a dense layer's is the plain norm, `NORM_POST`).
    pub const AXK2_NORM_POST: Roles = &[
        ("norm_in", "post_attention_layernorm.norm.weight"),
        ("norm_in_gate_down", "post_attention_layernorm.W_down.weight"),
        ("norm_in_gate_up", "post_attention_layernorm.W_up.weight"),
    ];

    // ---- MiMo V2: the query, key and value products one matrix, a sink a head where a layer sort has them, a tensor an expert's matrix
    /// Attention with its three products fused (`attention_projection_layout` "fused_qkv"): `qkv` is cut into the kind's `q`, `k` and `v` by the builder
    /// (`describe::mimo_v2`: the matrix holds them a shard at a time, not q then k then v).
    pub const MIMO_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("qkv", "self_attn.qkv_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("sinks", "self_attn.attention_sink_bias"),
    ];
    /// The same with a matrix a product (`attention_projection_layout` "split" or unsaid).
    pub const MIMO_ATTN_SPLIT: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("sinks", "self_attn.attention_sink_bias"),
    ];
    /// Sigmoid-routed experts with a choice bias and no shared expert.
    pub const MIMO_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
    ];
    /// A draft layer's MLP (under `model.mtp.layers.{j}`): the dense one, its norm under the draft layer's name.
    pub const MIMO_MTP_MLP: Roles =
        &[("norm_in", "pre_mlp_layernorm.weight"), ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight")];
    /// A draft head's own roles (`kinds::MtpInput::Joined`).
    pub const MIMO_MTP: Roles =
        &[("eh_proj", "eh_proj.weight"), ("norm_embed", "enorm.weight"), ("norm_hidden", "hnorm.weight"), ("final_norm", "final_layernorm.weight")];

    // ---- Unlimited OCR's second release: DASH's router beside the Llama-style attention
    /// The router's query and key products, their norms and the vector that weighs a block's keys.
    pub const DASH_ROUTER: Roles = &[
        ("index_q", "self_attn.dash_router.q_proj.weight"),
        ("index_k", "self_attn.dash_router.k_proj.weight"),
        ("index_q_norm", "self_attn.dash_router.q_norm.weight"),
        ("index_k_norm", "self_attn.dash_router.k_norm.weight"),
        ("index_cls", "self_attn.dash_router.head_cls"),
    ];

    // ---- Step5: Llama-style attention with q and k norms a head and a gate of a value a head; on a full layer the sparse indexer's products and norms
    // beside it; each layer's routed experts three stacks, the shared expert beside the layer's own parts
    /// Attention with q and k norms and the gate's product (`g` [heads, hidden]).
    pub const STEP5_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("g", "self_attn.g_proj.weight"),
    ];
    /// The indexer over closed regions (`IndexForm::Regions`): its queries, its one key, the key's gate, a weight an index head, the queries' norm and
    /// the key's LayerNorm with its bias.
    pub const STEP5_INDEXER: Roles = &[
        ("index_q", "self_attn.sparse_indexer_q.weight"),
        ("index_k", "self_attn.sparse_indexer_k.weight"),
        ("index_z", "self_attn.sparse_indexer_z.weight"),
        ("index_w", "self_attn.sparse_indexer_w.weight"),
        ("index_q_norm", "self_attn.sparse_indexer_q_norm.weight"),
        ("index_k_norm", "self_attn.sparse_indexer_k_norm.weight"),
        ("index_k_norm_bias", "self_attn.sparse_indexer_k_norm.bias"),
    ];
    /// Sigmoid-routed experts with a choice bias and one shared expert (the shared one before the routed ones, as `MOE`). The routed experts are three
    /// stacks a layer, each [experts, rows, cols] as stored: every expert's gate (`moe.gate_proj.weight`), up (`moe.up_proj.weight`) and down
    /// (`moe.down_proj.weight`); `experts_gate_up` is the first two, each expert's gate rows then its up rows (`Source::Rows` of two stacks).
    pub const STEP5_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "moe.gate.weight"),
        ("choice_bias", "moe.router_bias"),
        ("shared_gate", "share_expert.gate_proj.weight"),
        ("shared_up", "share_expert.up_proj.weight"),
        ("shared_down", "share_expert.down_proj.weight"),
        ("experts_gate_up", "moe.gate_proj.weight|moe.up_proj.weight"),
        ("experts_down", "moe.down_proj.weight"),
    ];

    // ---- MiniMax M3: Llama-style attention with the block indexer's products and norms beside it; Mixtral's names for the experts
    /// Attention with q and k norms a head and, on a sparse layer, the indexer's queries, its one key and their norms.
    pub const MINIMAX_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("index_q", "self_attn.index_q_proj.weight"),
        ("index_k", "self_attn.index_k_proj.weight"),
        ("index_q_norm", "self_attn.index_q_norm.weight"),
        ("index_k_norm", "self_attn.index_k_norm.weight"),
    ];
    /// Sigmoid-routed experts (`w1` the gate, `w3` the up, `w2` the down) with a choice bias beside the router and one shared expert.
    pub const MINIMAX_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "block_sparse_moe.gate.weight"),
        ("choice_bias", "block_sparse_moe.e_score_correction_bias"),
        ("experts_gate_up", "block_sparse_moe.experts.{E}.w1.weight|block_sparse_moe.experts.{E}.w3.weight"),
        ("experts_down", "block_sparse_moe.experts.{E}.w2.weight"),
        ("shared_gate", "block_sparse_moe.shared_experts.gate_proj.weight"),
        ("shared_up", "block_sparse_moe.shared_experts.up_proj.weight"),
        ("shared_down", "block_sparse_moe.shared_experts.down_proj.weight"),
    ];

    // ---- Muse Glimmer: Gemma's four norms around Llama-style parts, and the attention's output gate its own product
    /// Attention between its two norms, the gate's product (`g` [heads head_dim, hidden]) beside the queries'.
    pub const GLIMMER_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("norm_out", "post_attention_layernorm.weight"),
    ];

    // ---- Domyn Edge: Llama-style parts under its own names, a norm after each part as well as before it
    /// Attention between its two norms; the q norm has no weight.
    pub const DOMYN_ATTN: Roles = &[
        ("norm_in", "pre_attention_norm.weight"),
        ("q", "attention.q_proj.weight"),
        ("k", "attention.k_proj.weight"),
        ("v", "attention.v_proj.weight"),
        ("o", "attention.o_proj.weight"),
        ("k_norm", "attention.k_norm.weight"),
        ("norm_out", "post_attention_norm.weight"),
    ];
    /// The gated MLP between its two norms.
    pub const DOMYN_MLP: Roles = &[
        ("norm_in", "pre_feedforward_norm.weight"),
        ("gate", "feedforward.gate_proj.weight"),
        ("up", "feedforward.up_proj.weight"),
        ("down", "feedforward.down_proj.weight"),
        ("norm_out", "post_feedforward_norm.weight"),
    ];

    // ---- Ergo: its release's names (`ERGO`), each part between two norms and added by its residual gate
    /// Attention between its two norms, and its residual gate's parameter; its q, k and v are one stored matrix (`ERGO_QKV`), cut by its rows.
    pub const ERGO_ATTN: Roles = &[
        ("norm_in", "attention_norm.weight"),
        ("o", "attention.wo.weight"),
        ("q_norm", "attention.q_norm.weight"),
        ("k_norm", "attention.k_norm.weight"),
        ("norm_out", "post_attention_norm.weight"),
        ("res_gate", "post_attention_residual.scale"),
    ];
    /// The attention's q, k and v as one matrix [(heads + 2 kv_heads) head_dim, hidden]: the query heads' rows, then the key heads', then the value heads'.
    pub const ERGO_QKV: &str = "attention.wqkv.weight";
    /// The dense MLP of the first layers (up, relu(x)^2, down: no gate) between its two norms.
    pub const ERGO_MLP: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("up", "feed_forward.up.weight"),
        ("down", "feed_forward.down.weight"),
        ("norm_out", "post_ffn_norm.weight"),
        ("res_gate", "post_ffn_residual.scale"),
    ];
    /// The mixture of experts between its two norms: the router stored [hidden, experts] (turned); the routed experts stacked a layer, each matrix stored
    /// as [in, out] (`up_proj` [experts, hidden, inter], `down_proj` [experts, inter, hidden]: each expert's turned); each expert's output norm's weight a
    /// row of one tensor; the shared expert's two matrices stored [in, out] (turned) and its output norm's weight.
    pub const ERGO_MOE: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("router", "^feed_forward.gate_kernel"),
        ("choice_bias", "feed_forward.router_bias"),
        ("experts_up", "^feed_forward.up_proj"),
        ("experts_down", "^feed_forward.down_proj"),
        ("expert_out_norm", "feed_forward.expert_output_norm.scale"),
        ("shared_up", "^feed_forward.shared_up_proj"),
        ("shared_down", "^feed_forward.shared_down_proj"),
        ("shared_out_norm", "feed_forward.shared_expert_output_norm.scale"),
        ("norm_out", "post_ffn_norm.weight"),
        ("res_gate", "post_ffn_residual.scale"),
    ];
    /// `ERGO_MOE` of the MXFP8 and MXFP4 releases: their routed experts stacked as [experts, out, in] (not turned), FP8 or 4-bit codes two a byte, with
    /// a byte's scale a run of 32 of a row beside each (`X_scale`).
    pub const ERGO_MOE_FP8: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("router", "^feed_forward.gate_kernel"),
        ("choice_bias", "feed_forward.router_bias"),
        ("experts_up", "feed_forward.up_proj"),
        ("experts_down", "feed_forward.down_proj"),
        ("expert_out_norm", "feed_forward.expert_output_norm.scale"),
        ("shared_up", "^feed_forward.shared_up_proj"),
        ("shared_down", "^feed_forward.shared_down_proj"),
        ("shared_out_norm", "feed_forward.shared_expert_output_norm.scale"),
        ("norm_out", "post_ffn_norm.weight"),
        ("res_gate", "post_ffn_residual.scale"),
    ];

    // ---- Ricursive: Llama-style parts each between two norms, the queries and keys normed a head, an output gate of its own product and a value
    // residual's number a layer
    /// Attention between its two norms; `g` where the config gates the output, `v_res` where it has a value residual.
    pub const RICURSIVE_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("g", "self_attn.g_proj.weight"),
        ("v_res", "self_attn.value_res_lambda"),
        ("norm_out", "post_attention_layernorm.weight"),
    ];
    /// The gated MLP between its two norms.
    pub const RICURSIVE_MLP: Roles = &[
        ("norm_in", "pre_feedforward_layernorm.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("norm_out", "post_feedforward_layernorm.weight"),
    ];

    // ---- LFM: a layer's mixer (a gated short convolution or an attention) and its MLP, each between two norms where the config has the second
    /// The gated short convolution (`kinds::ShortConv`), its biases where the config has them.
    pub const LFM_CONV: Roles = &[
        ("norm_in", "operator_norm.weight"),
        ("in", "conv.in_proj.weight"),
        ("in_bias", "conv.in_proj.bias"),
        ("conv", "conv.conv.weight"),
        ("conv_bias", "conv.conv.bias"),
        ("o", "conv.out_proj.weight"),
        ("o_bias", "conv.out_proj.bias"),
        ("norm_out", "post_operator_norm.weight"),
    ];
    /// Attention with normed queries and keys and the gate of one value a head (`g` [heads, hidden]).
    pub const LFM_ATTN: Roles = &[
        ("norm_in", "operator_norm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("norm_out", "post_operator_norm.weight"),
    ];
    /// The gated MLP: `w1` the gate, `w3` the up projection, `w2` the down.
    pub const LFM_MLP: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("gate", "feed_forward.w1.weight"),
        ("up", "feed_forward.w3.weight"),
        ("down", "feed_forward.w2.weight"),
        ("norm_out", "post_ffn_norm.weight"),
    ];

    // ---- Qwen3.5 / 3.8
    /// Gated DeltaNet.
    pub const QWEN_LINEAR: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("qkv", "linear_attn.in_proj_qkv.weight"),
        ("gate", "linear_attn.in_proj_z.weight"),
        ("beta", "linear_attn.in_proj_b.weight"),
        ("decay", "linear_attn.in_proj_a.weight"),
        ("conv", "linear_attn.conv1d.weight"),
        ("a_log", "linear_attn.A_log"),
        ("dt_bias", "linear_attn.dt_bias"),
        ("norm", "linear_attn.norm.weight"),
        ("o", "linear_attn.out_proj.weight"),
    ];
    /// The softmax-routed experts with a gated shared expert.
    pub const QWEN_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
        ("shared_gate", "mlp.shared_expert.gate_proj.weight"),
        ("shared_up", "mlp.shared_expert.up_proj.weight"),
        ("shared_down", "mlp.shared_expert.down_proj.weight"),
        ("shared_router", "mlp.shared_expert_gate.weight"),
    ];

    /// The same with each layer's routed experts stacked in two tensors, as transformers holds them and Qwen3.8-2.4T-A95B is released: `experts_gate_up`
    /// [experts, 2 inter, in] (the gate's rows first), `experts_down` [experts, out, inter].
    pub const QWEN_MOE_STACKED: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("experts_gate_up", "mlp.experts.gate_up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
        ("shared_gate", "mlp.shared_expert.gate_proj.weight"),
        ("shared_up", "mlp.shared_expert.up_proj.weight"),
        ("shared_down", "mlp.shared_expert.down_proj.weight"),
        ("shared_router", "mlp.shared_expert_gate.weight"),
    ];

    // ---- Intern-S2-Mobius: the Qwen3.5 layout's layers, each with its own gated shared expert (`QWEN_MOE_STACKED`'s norm and `shared_*` roles), and
    // the routers and routed experts in banks beside the layers (`meta_mlp.{b}`), stacked
    /// A bank's router and experts, under the bank's path.
    pub const S2_BANK: Roles = &[("router", "gate.weight"), ("experts_gate_up", "experts.gate_up_proj"), ("experts_down", "experts.down_proj")];
    /// A layer's two scales a channel, where the config has them (`layer_scale`): the attention's output's and the feed-forward's.
    pub const S2_ATTN_SCALE: Roles = &[("norm_out", "attn_layer_scale")];
    pub const S2_FFN_SCALE: Roles = &[("norm_out", "ffn_layer_scale")];

    // ---- Qwen3.8-Flash-Next (Ibis): the gated residuals around each block, the indexer, the experts stacked, the n-gram embedding
    pub const QX_GR_ATTN: Roles = &[
        ("norm_in", "attn_hyper_connection.hc_norm.weight"),
        ("mix_down", "attn_hyper_connection.input_mix_weight_down.weight"),
        ("mix_up", "attn_hyper_connection.input_mix_weight_up.weight"),
        ("inject", "attn_hyper_connection.block_inject_weight.weight"),
    ];
    pub const QX_GR_MLP: Roles = &[
        ("norm_in", "mlp_hyper_connection.hc_norm.weight"),
        ("mix_down", "mlp_hyper_connection.input_mix_weight_down.weight"),
        ("mix_up", "mlp_hyper_connection.input_mix_weight_up.weight"),
        ("inject", "mlp_hyper_connection.block_inject_weight.weight"),
    ];
    pub const QX_INDEXER: Roles = &[
        ("index_qk", "self_attn.indexer.index_qk_proj.weight"),
        ("index_q_norm", "self_attn.indexer.q_layernorm.weight"),
        ("index_k_norm", "self_attn.indexer.k_layernorm.weight"),
    ];
    pub const QX_MOE: Roles = &[
        ("router", "mlp.gate.weight"),
        ("experts_gate_up", "mlp.experts.gate_up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
        ("shared_gate", "mlp.shared_expert.gate_proj.weight"),
        ("shared_up", "mlp.shared_expert.up_proj.weight"),
        ("shared_down", "mlp.shared_expert.down_proj.weight"),
        ("shared_router", "mlp.shared_expert_gate.weight"),
    ];
    /// The draft head's own roles (`kinds::MtpInput::Streams`) under `mtp`: its front's two norms and two products, its final mixer.
    pub const QX_MTP: Roles = &[
        ("norm_embed", "pre_fc_norm_embedding.weight"),
        ("norm_hidden", "pre_fc_norm_hidden.weight"),
        ("fc_embedding", "fc_embedding.weight"),
        ("fc_hidden", "fc_hidden.weight"),
        ("final_norm", "hyper_connection_mixer.hc_norm.weight"),
        ("out_mix_down", "hyper_connection_mixer.input_mix_weight_down.weight"),
        ("out_mix_up", "hyper_connection_mixer.input_mix_weight_up.weight"),
    ];
    /// A joined draft head's own roles (`kinds::MtpInput::Joined`) as the Qwen3.5 layout's releases name them under `mtp`, beside the head's layer
    /// (`mtp.layers.0.`, a full-attention layer of the model's names): the product of the two normed rows, the embedding's and the state's norms, the final norm.
    pub const QWEN_MTP: Roles = &[
        ("eh_proj", "fc.weight"),
        ("norm_embed", "pre_fc_norm_embedding.weight"),
        ("norm_hidden", "pre_fc_norm_hidden.weight"),
        ("final_norm", "norm.weight"),
    ];
    /// A draft head's own roles in a layer after the model's (`kinds::MtpInput::Joined`, DeepSeek-V3's layout that GLM-5.3 keeps: `model.layers.{L}.` from
    /// L = the model's layers): the next token's embedding's norm and the model's hidden state's, their joined product, the head's final norm.
    pub const MTP_LAYER: Roles =
        &[("eh_proj", "eh_proj.weight"), ("norm_embed", "enorm.weight"), ("norm_hidden", "hnorm.weight"), ("final_norm", "shared_head.norm.weight")];
    /// The n-gram embedding's block; its table's role `ngram` is the shards of `QX_NGRAM_SHARD` stacked (`shards`).
    pub const QX_NGRAM: Roles = &[
        ("norm_in", "ple.norm_query.weight"),
        ("key", "ple.key_proj.weight"),
        ("value", "ple.value_proj.weight"),
        ("norm_key", "ple.norm_key.weight"),
        ("norm_conv", "ple.norm_conv.weight"),
        ("conv", "ple.conv1d.weight"),
        ("ngram_mult", "ple.ple_embedding.layer_multipliers"),
        ("ngram_sizes", "ple.ple_embedding.ngram_heads_vocab_sizes"),
        ("ngram_offsets", "ple.ple_embedding.ngram_heads_offsets"),
    ];
    pub const QX_NGRAM_SHARD: &str = "ple.ple_embedding.ngram_embedding.shard_{S}.weight";

    // ---- the Qwen-VL vision tower (`kinds::VisionDesc`), under `model.visual`
    /// The tower's own roles: the patch product, the position table, the merger.
    pub const VISION: Roles = &[
        ("patch", "patch_embed.proj.weight"),
        ("patch_bias", "patch_embed.proj.bias"),
        ("pos", "pos_embed.weight"),
        ("merge_norm", "merger.norm.weight"),
        ("merge_norm_bias", "merger.norm.bias"),
        ("merge_up", "merger.linear_fc1.weight"),
        ("merge_up_bias", "merger.linear_fc1.bias"),
        ("merge_down", "merger.linear_fc2.weight"),
        ("merge_down_bias", "merger.linear_fc2.bias"),
    ];
    /// A block of the tower, under `model.visual.blocks.{l}`.
    pub const VISION_BLOCK: Roles = &[
        ("norm1", "norm1.weight"),
        ("norm1_bias", "norm1.bias"),
        ("qkv", "attn.qkv.weight"),
        ("qkv_bias", "attn.qkv.bias"),
        ("o", "attn.proj.weight"),
        ("o_bias", "attn.proj.bias"),
        ("norm2", "norm2.weight"),
        ("norm2_bias", "norm2.bias"),
        ("up", "mlp.linear_fc1.weight"),
        ("up_bias", "mlp.linear_fc1.bias"),
        ("down", "mlp.linear_fc2.weight"),
        ("down_bias", "mlp.linear_fc2.bias"),
    ];
    /// A deepstack merger of the tower (`kinds::VisionDesc::deep`), under `model.visual.deepstack_merger_list.{k}`: its roles are the tower's own, each
    /// named `deep{k}_` and this list's.
    pub const VISION_DEEP: Roles = &[
        ("norm", "norm.weight"),
        ("norm_bias", "norm.bias"),
        ("up", "linear_fc1.weight"),
        ("up_bias", "linear_fc1.bias"),
        ("down", "linear_fc2.weight"),
        ("down_bias", "linear_fc2.bias"),
    ];
    /// Where the tower's tensors are.
    pub const VISION_AT: &str = "model.visual";
    /// The Qwen-VL tower's parts where a checkpoint has them at the top of its names (Cosmos3-Nano's).
    pub const VISION_PARTS: [&str; 5] = ["blocks.", "patch_embed.", "pos_embed.", "merger.", "deepstack_merger_list."];
    /// Ling 3's projector (`linear_proj`, beside the tower: `kinds::VisionDesc::mid`): the merger's two products under its own names.
    pub const LING_PROJECTOR: Roles = &[("merge_up", "0.weight"), ("merge_up_bias", "0.bias"), ("merge_down", "2.weight"), ("merge_down_bias", "2.bias")];
    /// Where Ling 3's projector's tensors are.
    pub const LING_PROJECTOR_AT: &str = "linear_proj";

    // ---- LFM3-VL's vision tower (`kinds::TowerDesc`), under `model.vision_tower`, and its projector, under `model.multi_modal_projector`
    /// The tower's own roles: the patch product and its norm.
    pub const TOWER: Roles = &[("patch", "patchifier.weight"), ("embed_norm", "embedding_norm.weight")];
    /// The projector's.
    pub const TOWER_PROJECTOR: Roles = &[
        ("proj_norm", "layer_norm.weight"),
        ("proj_norm_bias", "layer_norm.bias"),
        ("proj_up", "linear_1.weight"),
        ("proj_up_bias", "linear_1.bias"),
        ("proj_down", "linear_2.weight"),
        ("proj_down_bias", "linear_2.bias"),
    ];
    /// A layer's norms and MLP, under `model.vision_tower.layers.{l}`.
    pub const TOWER_LAYER: Roles = &[
        ("norm_in", "operator_norm.weight"),
        ("norm_ffn", "ffn_norm.weight"),
        ("gate", "feed_forward.w1.weight"),
        ("up", "feed_forward.w3.weight"),
        ("down", "feed_forward.w2.weight"),
    ];
    /// An attention layer's mixer.
    pub const TOWER_ATTENTION: Roles = &[
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.out_proj.weight"),
        ("q_norm", "self_attn.q_layernorm.weight"),
        ("k_norm", "self_attn.k_layernorm.weight"),
    ];
    /// A convolution layer's mixer.
    pub const TOWER_CONV: Roles = &[("conv_in", "conv.in_proj.weight"), ("conv", "conv.spatial_conv.weight"), ("conv_out", "conv.out_proj.weight")];
    /// Where the tower's tensors are, and its projector's.
    pub const TOWER_AT: &str = "model.vision_tower";
    pub const TOWER_PROJECTOR_AT: &str = "model.multi_modal_projector";

    // ---- Granite Vision's SigLIP tower of tiles (`kinds::TowerDesc` with `Tiles`), under `model.vision_tower.vision_model`, and its window Q-Former
    // projectors (`kinds::Windows`), under `model.layerwise_projectors.{i}` and `model.spatial_projectors.{i}`
    /// The tower's own roles: the patch product, its bias and the learned rows of a tile's places.
    pub const TILE_TOWER: Roles =
        &[("patch", "embeddings.patch_embedding.weight"), ("patch_bias", "embeddings.patch_embedding.bias"), ("pos", "embeddings.position_embedding.weight")];
    /// A plain layer (`kinds::TowerMixer::Plain`), under `model.vision_tower.vision_model.encoder.layers.{l}`.
    pub const TILE_LAYER: Roles = &[
        ("norm_in", "layer_norm1.weight"),
        ("norm_in_bias", "layer_norm1.bias"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("norm_ffn", "layer_norm2.weight"),
        ("norm_ffn_bias", "layer_norm2.bias"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    // ---- Cosmos3-Edge's SigLIP 2 tower (`kinds::PatchEmbed::BiasSmooth`) and its projector, under `model` (Alpamayo 2 Edge's: `vlm.model`); its layers
    // as `TILE_LAYER` under `visual.encoder.layers.{l}`, or, in a conversion that names every attention and MLP of the checkpoint as diffusers does,
    // as `COSMOS_TOWER_LAYER`
    pub const COSMOS_TOWER_LAYER: Roles = &[
        ("norm_in", "layer_norm1.weight"),
        ("norm_in_bias", "layer_norm1.bias"),
        ("q", "self_attn.to_q.weight"),
        ("q_bias", "self_attn.to_q.bias"),
        ("k", "self_attn.to_k.weight"),
        ("k_bias", "self_attn.to_k.bias"),
        ("v", "self_attn.to_v.weight"),
        ("v_bias", "self_attn.to_v.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("norm_ffn", "layer_norm2.weight"),
        ("norm_ffn_bias", "layer_norm2.bias"),
        ("up", "mlp.up_proj.weight"),
        ("up_bias", "mlp.up_proj.bias"),
        ("down", "mlp.down_proj.weight"),
        ("down_bias", "mlp.down_proj.bias"),
    ];
    pub const COSMOS_TOWER: Roles = &[
        ("patch", "visual.embeddings.patch_embedding.weight"),
        ("patch_bias", "visual.embeddings.patch_embedding.bias"),
        ("pos", "visual.embeddings.position_embedding.weight"),
        ("post_norm", "visual.post_layernorm.weight"),
        ("post_norm_bias", "visual.post_layernorm.bias"),
        ("proj_norm", "projector.norm.weight"),
        ("proj_norm_bias", "projector.norm.bias"),
        ("proj_up", "projector.linear_fc1.weight"),
        ("proj_up_bias", "projector.linear_fc1.bias"),
        ("proj_down", "projector.linear_fc2.weight"),
        ("proj_down_bias", "projector.linear_fc2.bias"),
    ];
    // ---- Inkling 2's tower (`kinds::PatchEmbed::LinearEdgeTable`, `kinds::TowerMixer::Scaled`) and its projector, under `model.visual`; its layers
    // under `model.visual.backbone.layers.{l}`
    pub const INKLING2_TOWER: Roles = &[
        ("patch", "backbone.embeddings.patch_embedding.weight"),
        ("pos", "backbone.embeddings.position_embedding"),
        ("class", "backbone.embeddings.class_embedding"),
        ("class_pos", "backbone.embeddings.cls_position_embedding"),
        ("embed_norm", "backbone.ln_pre.weight"),
        ("embed_norm_bias", "backbone.ln_pre.bias"),
        ("proj_up", "proj_in.weight"),
        ("proj_up_bias", "proj_in.bias"),
        ("proj_down", "proj_out.weight"),
        ("proj_down_bias", "proj_out.bias"),
    ];
    pub const INKLING2_TOWER_LAYER: Roles = &[
        ("norm_in", "ln_1.weight"),
        ("norm_in_bias", "ln_1.bias"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("scale_in", "ls_1.gamma"),
        ("norm_ffn", "ln_2.weight"),
        ("norm_ffn_bias", "ln_2.bias"),
        ("up", "mlp.c_fc.weight"),
        ("up_bias", "mlp.c_fc.bias"),
        ("down", "mlp.c_proj.weight"),
        ("down_bias", "mlp.c_proj.bias"),
        ("scale_ffn", "ls_2.gamma"),
    ];
    // ---- Step 5's tower (`kinds::PatchEmbed::LinearEdgeTable` with no class row, `kinds::TowerMixer::Scaled`) under `vision_model`, its layers under
    // `vision_model.transformer.resblocks.{l}`; its two convolutions there and the product after them at the top (`kinds::Convs`)
    pub const STEP5_TOWER: Roles = &[
        ("patch", "vision_model.conv1.weight"),
        ("pos", "vision_model.positional_embedding"),
        ("embed_norm", "vision_model.ln_pre.weight"),
        ("embed_norm_bias", "vision_model.ln_pre.bias"),
        ("conv1", "vision_model.vit_downsampler1.weight"),
        ("conv1_bias", "vision_model.vit_downsampler1.bias"),
        ("conv2", "vision_model.vit_downsampler2.weight"),
        ("conv2_bias", "vision_model.vit_downsampler2.bias"),
        ("proj_down", "vit_large_projector.weight"),
        ("proj_down_bias", "vit_large_projector.bias"),
    ];
    pub const STEP5_TOWER_LAYER: Roles = &[
        ("norm_in", "ln_1.weight"),
        ("norm_in_bias", "ln_1.bias"),
        ("qkv", "attn.in_proj_weight"),
        ("qkv_bias", "attn.in_proj_bias"),
        ("o", "attn.out_proj.weight"),
        ("o_bias", "attn.out_proj.bias"),
        ("scale_in", "ls_1.gamma"),
        ("norm_ffn", "ln_2.weight"),
        ("norm_ffn_bias", "ln_2.bias"),
        ("up", "mlp.c_fc.weight"),
        ("up_bias", "mlp.c_fc.bias"),
        ("down", "mlp.c_proj.weight"),
        ("down_bias", "mlp.c_proj.bias"),
        ("scale_ffn", "ls_2.gamma"),
    ];
    // ---- Unlimited OCR's two towers in a row (`kinds::PatchEmbed::Deep`) and its projector (`kinds::Beside`), named from the top as the release spells them;
    // the first's layers under `model.sam_model.blocks.{i}`, the second's under `model.vision_model.transformer.layers.{l}`
    pub const UNLIMITED_TOWER: Roles = &[
        ("patch", "model.sam_model.patch_embed.proj.weight"),
        ("patch_bias", "model.sam_model.patch_embed.proj.bias"),
        ("pos", "model.sam_model.pos_embed"),
        ("neck", "model.sam_model.neck.0.weight"),
        ("neck_norm", "model.sam_model.neck.1.weight"),
        ("neck_norm_bias", "model.sam_model.neck.1.bias"),
        ("neck_mix", "model.sam_model.neck.2.weight"),
        ("neck_mix_norm", "model.sam_model.neck.3.weight"),
        ("neck_mix_norm_bias", "model.sam_model.neck.3.bias"),
        ("half", "model.sam_model.net_2.weight"),
        ("quarter", "model.sam_model.net_3.weight"),
        ("class", "model.vision_model.embeddings.class_embedding"),
        ("class_pos", "model.vision_model.embeddings.position_embedding.weight"),
        ("embed_norm", "model.vision_model.pre_layrnorm.weight"),
        ("embed_norm_bias", "model.vision_model.pre_layrnorm.bias"),
        ("proj_down", "model.projector.layers.weight"),
        ("proj_down_bias", "model.projector.layers.bias"),
        ("newline", "model.image_newline"),
        ("closing", "model.view_seperator"),
    ];
    pub const UNLIMITED_STEM_LAYER: Roles = &[
        ("norm_in", "norm1.weight"),
        ("norm_in_bias", "norm1.bias"),
        ("qkv", "attn.qkv.weight"),
        ("qkv_bias", "attn.qkv.bias"),
        ("o", "attn.proj.weight"),
        ("o_bias", "attn.proj.bias"),
        ("rel_h", "attn.rel_pos_h"),
        ("rel_w", "attn.rel_pos_w"),
        ("norm_ffn", "norm2.weight"),
        ("norm_ffn_bias", "norm2.bias"),
        ("up", "mlp.lin1.weight"),
        ("up_bias", "mlp.lin1.bias"),
        ("down", "mlp.lin2.weight"),
        ("down_bias", "mlp.lin2.bias"),
    ];
    pub const UNLIMITED_TOWER_LAYER: Roles = &[
        ("norm_in", "layer_norm1.weight"),
        ("norm_in_bias", "layer_norm1.bias"),
        ("qkv", "self_attn.qkv_proj.weight"),
        ("qkv_bias", "self_attn.qkv_proj.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("norm_ffn", "layer_norm2.weight"),
        ("norm_ffn_bias", "layer_norm2.bias"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    // ---- Kimi-K3's tower (`kinds::PatchEmbed::LinearEdgeTable` with no norm, `kinds::TowerMixer::Slim`) and its projector, named from the top; its
    // layers under `vision_tower.encoder.blocks.{l}`
    pub const KIMI_TOWER: Roles = &[
        ("patch", "vision_tower.patch_embed.proj.weight"),
        ("pos", "vision_tower.patch_embed.pos_emb.weight"),
        ("post_norm", "vision_tower.encoder.final_layernorm.weight"),
        ("proj_up", "mm_projector.proj.0.weight"),
        ("proj_down", "mm_projector.proj.2.weight"),
        ("out_norm", "mm_projector.post_norm.weight"),
    ];
    pub const KIMI_TOWER_LAYER: Roles = &[
        ("norm_in", "norm0.weight"),
        ("qkv", "wqkv.weight"),
        ("o", "wo.weight"),
        ("norm_ffn", "norm1.weight"),
        ("up", "mlp.fc0.weight"),
        ("down", "mlp.fc1.weight"),
    ];
    // ---- MiniMax-M3.1's tower (`kinds::PatchEmbed::LinearNorm`, `kinds::TowerMixer::Triaxial`) and its two MLPs (`kinds::Twofold`), named from the top;
    // its layers under `vision_tower.vision_model.encoder.layers.{l}`
    pub const MINIMAX_TOWER: Roles = &[
        ("patch", "vision_tower.vision_model.embeddings.patch_embedding.weight"),
        ("embed_norm", "vision_tower.vision_model.pre_layrnorm.weight"),
        ("embed_norm_bias", "vision_tower.vision_model.pre_layrnorm.bias"),
        ("each_up", "multi_modal_projector.linear_1.weight"),
        ("each_up_bias", "multi_modal_projector.linear_1.bias"),
        ("each_down", "multi_modal_projector.linear_2.weight"),
        ("each_down_bias", "multi_modal_projector.linear_2.bias"),
        ("proj_up", "patch_merge_mlp.linear_1.weight"),
        ("proj_up_bias", "patch_merge_mlp.linear_1.bias"),
        ("proj_down", "patch_merge_mlp.linear_2.weight"),
        ("proj_down_bias", "patch_merge_mlp.linear_2.bias"),
    ];
    pub const MINIMAX_TOWER_LAYER: Roles = &[
        ("norm_in", "layer_norm1.weight"),
        ("norm_in_bias", "layer_norm1.bias"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("norm_ffn", "layer_norm2.weight"),
        ("norm_ffn_bias", "layer_norm2.bias"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    /// A window Q-Former projector.
    pub const WINDOW: Roles = &[
        ("norm", "norm.weight"),
        ("norm_bias", "norm.bias"),
        ("places", "image_positions"),
        ("query", "query"),
        ("q_norm", "qformer.layernorm.weight"),
        ("q_norm_bias", "qformer.layernorm.bias"),
        ("self_q", "qformer.encoder.layer.0.attention.attention.query.weight"),
        ("self_q_bias", "qformer.encoder.layer.0.attention.attention.query.bias"),
        ("self_k", "qformer.encoder.layer.0.attention.attention.key.weight"),
        ("self_k_bias", "qformer.encoder.layer.0.attention.attention.key.bias"),
        ("self_v", "qformer.encoder.layer.0.attention.attention.value.weight"),
        ("self_v_bias", "qformer.encoder.layer.0.attention.attention.value.bias"),
        ("self_o", "qformer.encoder.layer.0.attention.output.dense.weight"),
        ("self_o_bias", "qformer.encoder.layer.0.attention.output.dense.bias"),
        ("self_norm", "qformer.encoder.layer.0.attention.output.LayerNorm.weight"),
        ("self_norm_bias", "qformer.encoder.layer.0.attention.output.LayerNorm.bias"),
        ("cross_q", "qformer.encoder.layer.0.crossattention.attention.query.weight"),
        ("cross_q_bias", "qformer.encoder.layer.0.crossattention.attention.query.bias"),
        ("cross_k", "qformer.encoder.layer.0.crossattention.attention.key.weight"),
        ("cross_k_bias", "qformer.encoder.layer.0.crossattention.attention.key.bias"),
        ("cross_v", "qformer.encoder.layer.0.crossattention.attention.value.weight"),
        ("cross_v_bias", "qformer.encoder.layer.0.crossattention.attention.value.bias"),
        ("cross_o", "qformer.encoder.layer.0.crossattention.output.dense.weight"),
        ("cross_o_bias", "qformer.encoder.layer.0.crossattention.output.dense.bias"),
        ("cross_norm", "qformer.encoder.layer.0.crossattention.output.LayerNorm.weight"),
        ("cross_norm_bias", "qformer.encoder.layer.0.crossattention.output.LayerNorm.bias"),
        ("up", "qformer.encoder.layer.0.intermediate_query.dense.weight"),
        ("up_bias", "qformer.encoder.layer.0.intermediate_query.dense.bias"),
        ("down", "qformer.encoder.layer.0.output_query.dense.weight"),
        ("down_bias", "qformer.encoder.layer.0.output_query.dense.bias"),
        ("ffn_norm", "qformer.encoder.layer.0.output_query.LayerNorm.weight"),
        ("ffn_norm_bias", "qformer.encoder.layer.0.output_query.LayerNorm.bias"),
        ("out", "out_linear.weight"),
        ("out_bias", "out_linear.bias"),
    ];
    /// Where the tower's tensors are, the row that ends a row of an image's tiles, and the two lists of projectors.
    pub const TILE_TOWER_AT: &str = "model.vision_tower.vision_model";
    pub const TILE_NEWLINE: &str = "model.image_newline";
    pub const WINDOW_MEAN_AT: &str = "model.layerwise_projectors";
    pub const WINDOW_CORNER_AT: &str = "model.spatial_projectors";

    // ---- Granite Docling's tower of a page's tiles (`kinds::Routes`), under `model.vision_model`: its patch stage and plain layers as `TILE_TOWER` and
    // `TILE_LAYER`; its last norm and its connector's, under `model.vision_model`; its router, under `model.density_router`
    pub const ROUTE_TOWER_AT: &str = "model.vision_model";
    pub const ROUTES: Roles = &[
        ("proj_norm", "post_layernorm.weight"),
        ("proj_norm_bias", "post_layernorm.bias"),
        ("route_in", "connector.ln_in.weight"),
        ("route_in_bias", "connector.ln_in.bias"),
        ("route_mid", "connector.ln_mid.weight"),
        ("route_mid_bias", "connector.ln_mid.bias"),
        ("route_down", "connector.mlp_fc2.weight"),
        ("route_out", "connector.ln_out.weight"),
        ("route_out_bias", "connector.ln_out.bias"),
    ];
    /// A route's product, and one of its taps' mergers, under `model.vision_model.connector.{route}` and its `.deepstack_mergers.{k}`.
    pub const ROUTE_PRODUCT: &str = "projection.weight";
    pub const ROUTE_TAP: Roles = &[
        ("norm", "layer_norm.weight"),
        ("norm_bias", "layer_norm.bias"),
        ("up", "linear_1.weight"),
        ("up_bias", "linear_1.bias"),
        ("down", "linear_2.weight"),
        ("down_bias", "linear_2.bias"),
    ];
    pub const ROUTER_AT: &str = "model.density_router";
    pub const ROUTER: Roles = &[
        ("att", "att.weight"),
        ("att_bias", "att.bias"),
        ("norm", "norm.weight"),
        ("norm_bias", "norm.bias"),
        ("up", "fc1.weight"),
        ("up_bias", "fc1.bias"),
        ("down", "fc2.weight"),
        ("down_bias", "fc2.bias"),
    ];

    // ---- MiniCPM-V 4.7's SigLIP tower of slices (`kinds::TowerDesc` with `Slices`), under `model.vision_tower` (its patch stage as `TILE_TOWER`, its
    // plain layers as `TILE_LAYER` under `encoder.layers.{l}`), its window merge (`kinds::TowerMixer::WindowMerge`) and its merger into the text's width
    /// The window merge, under `model.vision_tower.vit_merger`.
    pub const WINDOW_MERGE: Roles = &[
        ("norm_in", "layer_norm1.weight"),
        ("norm_in_bias", "layer_norm1.bias"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.out_proj.weight"),
        ("o_bias", "self_attn.out_proj.bias"),
        ("norm_ffn", "pre_norm.weight"),
        ("norm_ffn_bias", "pre_norm.bias"),
        ("up", "linear_1.weight"),
        ("up_bias", "linear_1.bias"),
        ("down", "linear_2.weight"),
        ("down_bias", "linear_2.bias"),
    ];
    /// The merger's (`kinds::Projector` with its merged row's norm), under `model.merger.mlp.0`; the tower's last norm (its `proj_norm`) is the
    /// tower's own `post_layernorm`.
    pub const SLICE_MERGER: Roles = &[
        ("proj_merged_norm", "pre_norm.weight"),
        ("proj_merged_norm_bias", "pre_norm.bias"),
        ("proj_up", "linear_1.weight"),
        ("proj_up_bias", "linear_1.bias"),
        ("proj_down", "linear_2.weight"),
        ("proj_down_bias", "linear_2.bias"),
    ];
    pub const SLICE_TOWER_NORM: Roles = &[("proj_norm", "post_layernorm.weight"), ("proj_norm_bias", "post_layernorm.bias")];
    /// Where the tower's tensors are, its window merge's and its merger's.
    pub const SLICE_TOWER_AT: &str = "model.vision_tower";
    pub const SLICE_WINDOW_AT: &str = "model.vision_tower.vit_merger";
    pub const SLICE_MERGER_AT: &str = "model.merger.mlp.0";

    // ---- Muse Spark's vision tower of windowed layers (`kinds::TowerDesc` with `kinds::PatchEmbed::LinearTable`, `kinds::TowerMixer::Windowed` and
    // `kinds::Adapter`; Muse Glimmer's class), under `model.vision_tower`, its adapter and projection beside it under `model.`
    /// The tower's own: the patch product, the learned table, the norm after the patch stage (`ln_pre`) and before the blocks are merged (`ln_post`).
    pub const MUSE_TOWER: Roles = &[
        ("patch", "patch_embedder.patch_embedding.weight"),
        ("pos", "patch_embedder.position_embedding_table.weight"),
        ("embed_norm", "ln_pre.weight"),
        ("embed_norm_bias", "ln_pre.bias"),
        ("proj_norm", "ln_post.weight"),
        ("proj_norm_bias", "ln_post.bias"),
    ];
    /// A windowed layer (`kinds::TowerMixer::Windowed`), under `model.vision_tower.layers.{l}`.
    pub const MUSE_TOWER_LAYER: Roles = &[
        ("norm_in", "norm1.weight"),
        ("norm_in_bias", "norm1.bias"),
        ("q", "attn.q_proj.weight"),
        ("q_bias", "attn.q_proj.bias"),
        ("k", "attn.k_proj.weight"),
        ("k_bias", "attn.k_proj.bias"),
        ("v", "attn.v_proj.weight"),
        ("v_bias", "attn.v_proj.bias"),
        ("o", "attn.proj.weight"),
        ("o_bias", "attn.proj.bias"),
        ("norm_ffn", "norm2.weight"),
        ("norm_ffn_bias", "norm2.bias"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    /// The adapter's two products and the projection into the text's width (`kinds::Adapter`), under `model`.
    pub const MUSE_ADAPTER: Roles =
        &[("proj_up", "vision_adapter.fc1.weight"), ("proj_mid", "vision_adapter.fc2.weight"), ("proj_down", "vision_projection.weight")];
    /// Where the tower's tensors are, and its adapter's.
    pub const MUSE_TOWER_AT: &str = "model.vision_tower";
    pub const MUSE_ADAPTER_AT: &str = "model";

    // ---- Hy4's vision tower (`kinds::TowerDesc`: `PatchEmbed::BiasTable`, `TowerMixer::Windowed` with no rotary, `kinds::Merger`), under `vit`: its own
    // tensors (the patch stage and the merger, `perceive`), and a layer's (under `vit.layers.{l}`)
    pub const HY_TOWER: Roles = &[
        ("patch", "embeddings.patch_embedding.weight"),
        ("patch_bias", "embeddings.patch_embedding.bias"),
        ("pos", "embeddings.position_embedding.weight"),
        ("proj_norm", "perceive.norm.weight"),
        ("proj_up", "perceive.proj.0.weight"),
        ("proj_up_bias", "perceive.proj.0.bias"),
        ("proj_down", "perceive.proj.2.weight"),
        ("proj_down_bias", "perceive.proj.2.bias"),
        ("newline", "perceive.image_newline"),
    ];
    pub const HY_TOWER_LAYER: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("norm_in_bias", "input_layernorm.bias"),
        ("q", "self_attn.q_proj.weight"),
        ("q_bias", "self_attn.q_proj.bias"),
        ("k", "self_attn.k_proj.weight"),
        ("k_bias", "self_attn.k_proj.bias"),
        ("v", "self_attn.v_proj.weight"),
        ("v_bias", "self_attn.v_proj.bias"),
        ("o", "self_attn.o_proj.weight"),
        ("o_bias", "self_attn.o_proj.bias"),
        ("norm_ffn", "post_attention_layernorm.weight"),
        ("norm_ffn_bias", "post_attention_layernorm.bias"),
        ("up", "mlp.dense_h_to_4h.weight"),
        ("up_bias", "mlp.dense_h_to_4h.bias"),
        ("down", "mlp.dense_4h_to_h.weight"),
        ("down_bias", "mlp.dense_4h_to_h.bias"),
    ];
    pub const HY_TOWER_AT: &str = "vit";

    // ---- Nemotron 3.5 Super-VL's RADIO tower (`kinds::PatchEmbed::LinearCropTable`), as the release names it: its patch stage under
    // `vision_model.radio_model.model.patch_generator`, a layer's under `vision_model.radio_model.model.blocks.{l}` (q, k and v one product, `qkv`), the
    // features' norm and the projector at the top (`vision_projector.`, `mlp1.`)
    pub const RADIO_TOWER: Roles = &[
        ("patch", "vision_model.radio_model.model.patch_generator.embedder.weight"),
        ("pos", "vision_model.radio_model.model.patch_generator.pos_embed"),
        ("prefix", "vision_model.radio_model.model.patch_generator.cls_token.token"),
        ("proj_norm", "vision_projector.vision_final_layernorm.weight"),
        ("proj_norm_bias", "vision_projector.vision_final_layernorm.bias"),
        ("proj_merged_norm", "mlp1.0.weight"),
        ("proj_up", "mlp1.1.weight"),
        ("proj_down", "mlp1.3.weight"),
    ];
    pub const RADIO_TOWER_LAYER: Roles = &[
        ("norm_in", "norm1.weight"),
        ("norm_in_bias", "norm1.bias"),
        ("qkv", "attn.qkv.weight"),
        ("qkv_bias", "attn.qkv.bias"),
        ("o", "attn.proj.weight"),
        ("o_bias", "attn.proj.bias"),
        ("norm_ffn", "norm2.weight"),
        ("norm_ffn_bias", "norm2.bias"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    pub const RADIO_TOWER_AT: &str = "vision_model.radio_model.model.blocks";
    /// The release's tensors of the tower that compute nothing for an image: the pixels' normalization (the processor's, made external by the class),
    /// the video's patch product, the summary's indices.
    pub const RADIO_UNREAD: &[&str] =
        &["vision_model.radio_model.input_conditioner.", "vision_model.radio_model.model.patch_generator.video_embedder.", "vision_model.summary_idxs"];

    // ---- GLM-5.3's vision tower (`kinds::TowerMixer::Clamped`, `kinds::TowerOut::Downsample`), under `model.visual`: its patch stage, the tower's last
    // norm, the 2 x 2 convolution and the merger at its top, a layer's under `model.visual.blocks.{l}` (q, k and v one product, `qkv`)
    pub const GLM_TOWER: Roles = &[
        ("patch", "patch_embed.proj.weight"),
        ("patch_bias", "patch_embed.proj.bias"),
        ("proj_norm", "post_layernorm.weight"),
        ("proj_merge", "downsample.weight"),
        ("proj_merge_bias", "downsample.bias"),
        ("proj_up", "merger.proj.weight"),
        ("proj_merged_norm", "merger.post_projection_norm.weight"),
        ("proj_merged_norm_bias", "merger.post_projection_norm.bias"),
        ("proj_gate", "merger.gate_proj.weight"),
        ("proj_mid", "merger.up_proj.weight"),
        ("proj_down", "merger.down_proj.weight"),
    ];
    pub const GLM_TOWER_LAYER: Roles = &[
        ("norm_in", "norm1.weight"),
        ("qkv", "attn.qkv.weight"),
        ("qkv_bias", "attn.qkv.bias"),
        ("q_norm", "attn.q_norm.weight"),
        ("k_norm", "attn.k_norm.weight"),
        ("o", "attn.proj.weight"),
        ("o_bias", "attn.proj.bias"),
        ("norm_ffn", "norm2.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("gate_bias", "mlp.gate_proj.bias"),
        ("up", "mlp.up_proj.weight"),
        ("up_bias", "mlp.up_proj.bias"),
        ("down", "mlp.down_proj.weight"),
        ("down_bias", "mlp.down_proj.bias"),
    ];
    pub const GLM_TOWER_AT: &str = "model.visual";

    // ---- dots3.note's tower (`kinds::TowerMixer::Fused`): its own under `vision_encoder`, a layer's under `vision_encoder.blocks.{l}`, an expert's under
    // that and `mlp.experts.{e}` (the expert's number after each role: `gate.0`)
    pub const DOTS_TOWER: Roles = &[
        ("patch", "patch_embed.proj.weight"),
        ("patch_bias", "patch_embed.proj.bias"),
        ("embed_norm", "patch_embed.norm.weight"),
        ("post_norm", "post_trunk_norm.weight"),
        ("proj_norm", "adapter.ln_q.weight"),
        ("proj_norm_bias", "adapter.ln_q.bias"),
        ("proj_up", "adapter.mlp.0.weight"),
        ("proj_up_bias", "adapter.mlp.0.bias"),
        ("proj_down", "adapter.mlp.2.weight"),
        ("proj_down_bias", "adapter.mlp.2.bias"),
    ];
    pub const DOTS_TOWER_LAYER: Roles = &[
        ("norm_in", "norm_1.weight"),
        ("qkv", "attn.qkv.weight"),
        ("q_norm", "attn.q_norm.weight"),
        ("k_norm", "attn.k_norm.weight"),
        ("o", "attn.proj.weight"),
        ("norm_ffn", "norm_2.weight"),
    ];
    pub const DOTS_TOWER_MLP: Roles = &[("gate", "fc1.weight"), ("up", "fc3.weight"), ("down", "fc2.weight")];
    pub const DOTS_TOWER_ROUTER: Roles = &[("router", "mlp.gate_weight"), ("router_bias", "mlp.router_bias")];
    pub const DOTS_TOWER_AT: &str = "vision_encoder";

    // ---- Mistral Large's Pixtral tower (`kinds::TowerMixer::Axial`), as Mistral's consolidated checkpoint names it: its own under `vision_encoder`, a
    // layer's under `vision_encoder.transformer.layers.{l}`, and the projector's at the top (transformers' `multi_modal_projector`)
    pub const PIXTRAL_NATIVE: Roles = &[("patch", "patch_conv.weight"), ("embed_norm", "ln_pre.weight")];
    pub const PIXTRAL_NATIVE_LAYER: Roles = &[
        ("norm_in", "attention_norm.weight"),
        ("q", "attention.wq.weight"),
        ("k", "attention.wk.weight"),
        ("v", "attention.wv.weight"),
        ("o", "attention.wo.weight"),
        ("norm_ffn", "ffn_norm.weight"),
        ("gate", "feed_forward.w1.weight"),
        ("up", "feed_forward.w3.weight"),
        ("down", "feed_forward.w2.weight"),
    ];
    pub const PIXTRAL_NATIVE_AT: &str = "vision_encoder";
    /// The same tower and projector by transformers' names (`Mistral3Model`'s: under `vision_tower` and `multi_modal_projector`, `model.` before them in
    /// a class with a head): the tower's own two tensors are `PIXTRAL_NATIVE`'s.
    pub const PIXTRAL_LAYER: Roles = &[
        ("norm_in", "attention_norm.weight"),
        ("q", "attention.q_proj.weight"),
        ("k", "attention.k_proj.weight"),
        ("v", "attention.v_proj.weight"),
        ("o", "attention.o_proj.weight"),
        ("norm_ffn", "ffn_norm.weight"),
        ("gate", "feed_forward.gate_proj.weight"),
        ("up", "feed_forward.up_proj.weight"),
        ("down", "feed_forward.down_proj.weight"),
    ];
    pub const PIXTRAL_AT: &str = "vision_tower";
    pub const MISTRAL3_PROJECTOR: Roles = &[
        ("proj_norm", "norm.weight"),
        ("proj_merge", "patch_merger.merging_layer.weight"),
        ("proj_up", "linear_1.weight"),
        ("proj_up_bias", "linear_1.bias"),
        ("proj_down", "linear_2.weight"),
        ("proj_down_bias", "linear_2.bias"),
    ];
    pub const MISTRAL3_PROJECTOR_AT: &str = "multi_modal_projector";
    pub const MISTRAL_PROJECTOR: Roles = &[
        ("proj_norm", "pre_mm_projector_norm.weight"),
        ("proj_merge", "patch_merger.merging_layer.weight"),
        ("proj_up", "vision_language_adapter.w_in.weight"),
        ("proj_up_bias", "vision_language_adapter.w_in.bias"),
        ("proj_down", "vision_language_adapter.w_out.weight"),
        ("proj_down_bias", "vision_language_adapter.w_out.bias"),
    ];

    // ---- Muse Spark's audio tower (`kinds::AudioDesc`), under `model.audio_tower`: its own, a stage's (under `layers.{k}`) and a stage's block's (under
    // `layers.{k}.conv_blocks.{j}`, its roles `b{j}.` before them)
    pub const MUSE_AUDIO: Roles = &[("norm", "norm.weight"), ("proj", "proj.weight"), ("proj_bias", "proj.bias"), ("post_norm", "post_proj_norm.weight")];
    pub const MUSE_AUDIO_STAGE: Roles =
        &[("patch", "patch_embedder.proj.weight"), ("patch_bias", "patch_embedder.proj.bias"), ("patch_norm", "patch_embedder.norm.weight")];
    pub const MUSE_AUDIO_BLOCK: Roles = &[
        ("conv", "conv.weight"),
        ("conv_bias", "conv.bias"),
        ("norm", "norm.weight"),
        ("up", "mlp.fc1.weight"),
        ("up_bias", "mlp.fc1.bias"),
        ("down", "mlp.fc2.weight"),
        ("down_bias", "mlp.fc2.bias"),
    ];
    pub const MUSE_AUDIO_AT: &str = "model.audio_tower";

    // ---- Gemma 4: sandwich norms and the layer's scalar
    pub const GEMMA_ATTN_OUT: Roles = &[("norm_out", "post_attention_layernorm.weight")];
    /// A layer's per-layer input branch (Gemma 4's E2B, E4B), and the model's tables of the inputs.
    pub const GEMMA_PER_LAYER: Roles = &[
        ("gate", "per_layer_input_gate.weight"),
        ("proj", "per_layer_projection.weight"),
        ("norm_out", "post_per_layer_input_norm.weight"),
        ("res_scale", "layer_scalar"),
    ];
    pub const GEMMA_PER_LAYER_IN: Roles =
        &[("ple_embed", "embed_tokens_per_layer.weight"), ("ple_proj", "per_layer_model_projection.weight"), ("ple_norm", "per_layer_projection_norm.weight")];
    /// EmbeddingGemma 2's per-layer branch (under `ple_block.`, the layer scalar the layer's) and its inputs (projection-only, under `ple.`).
    pub const EG2_PER_LAYER: Roles = &[
        ("gate", "ple_block.per_layer_input_gate.weight"),
        ("proj", "ple_block.per_layer_projection.weight"),
        ("norm_out", "ple_block.post_per_layer_input_norm.weight"),
        ("res_scale", "layer_scalar"),
    ];
    pub const EG2_PER_LAYER_IN: Roles = &[("ple_proj", "ple.per_layer_model_projection.weight"), ("ple_norm", "ple.per_layer_projection_norm.weight")];
    pub const GEMMA_MLP: Roles = &[
        ("norm_in", "pre_feedforward_layernorm.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("norm_out", "post_feedforward_layernorm.weight"),
        ("res_scale", "layer_scalar"),
    ];

    // ---- DeepSeek, V3-style (GLM-5.3, Kimi-K3's latent attention)
    /// The latent attention: q in a low rank (or one product), the key-value latent, Kimi's output gate, o.
    pub const MLA: Roles = &[
        ("q_a", "self_attn.q_a_proj.weight"),
        ("q_a_norm", "self_attn.q_a_layernorm.weight"),
        ("q_b", "self_attn.q_b_proj.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("kv_a", "self_attn.kv_a_proj_with_mqa.weight"),
        ("kv_a_norm", "self_attn.kv_a_layernorm.weight"),
        ("kv_b", "self_attn.kv_b_proj.weight"),
        ("g", "self_attn.g_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
    ];
    /// dots3.note's latent attention's norm of its shared key part before its rotary (`k_rope_only_layernorm`).
    pub const DOTS_K_ROPE_NORM: Roles = &[("k_rope_norm", "self_attn.k_rope_only_layernorm.weight")];
    /// The sparse attention's indexer (GLM-5.3), with the pooled keys' tensors of GLM-5.3-Flash's.
    pub const MLA_INDEXER: Roles = &[
        ("indexer_wq_b", "self_attn.indexer.wq_b.weight"),
        ("indexer_wk", "self_attn.indexer.wk.weight"),
        ("indexer_k_norm", "self_attn.indexer.k_norm.weight"),
        ("indexer_k_norm_bias", "self_attn.indexer.k_norm.bias"),
        ("indexer_weights", "self_attn.indexer.weights_proj.weight"),
        ("indexer_pool_ape", "self_attn.indexer.index_kpool_compress_ape"),
        ("indexer_pool_gate", "self_attn.indexer.index_kpool_compress_gate"),
    ];
    /// Sigmoid-routed experts with a choice bias and shared experts (the shared experts before the routed ones, as a lossy save packs them: src/pack.rs `walk`).
    pub const MOE: Roles = &[
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
    ];
    /// The mHC streams around a block (GLM-5.3-Flash, DeepSeek-V4).
    pub const HC_ATTN: Roles = &[("hc_fn", "hc_attn_fn"), ("hc_base", "hc_attn_base"), ("hc_scale", "hc_attn_scale")];
    pub const HC_FFN: Roles = &[("hc_fn", "hc_ffn_fn"), ("hc_base", "hc_ffn_base"), ("hc_scale", "hc_ffn_scale")];

    // ---- Kimi linear (Kimi-K3, GLM-5.3-Flash): Kimi delta attention, the depth mix, the latent experts
    /// Kimi delta attention: q, k, v, o, the forget gate's low rank, the output gate (full rank, or GLM's low rank), beta, the three convolutions, A_log,
    /// dt_bias and the gated norm (its matrices in the order a lossy save packs them: src/pack.rs `walk`).
    pub const KDA: Roles = &[
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("decay_a", "self_attn.f_a_proj.weight"),
        ("decay_b", "self_attn.f_b_proj.weight"),
        ("gate", "self_attn.g_proj.weight"),
        ("gate_a", "self_attn.g_a_proj.weight"),
        ("gate_b", "self_attn.g_b_proj.weight"),
        ("beta", "self_attn.b_proj.weight"),
        ("conv", "self_attn.q_conv1d.weight|self_attn.k_conv1d.weight|self_attn.v_conv1d.weight"),
        ("a_log", "self_attn.A_log"),
        ("dt_bias", "self_attn.dt_bias"),
        ("norm", "self_attn.o_norm.weight"),
    ];
    // ---- AliceAI: the Kimi delta attention under `linear_attn` (its forget gate and its output gate each two products of a head's rank, A_log saved as
    // `a_log_bias`), the depth mix's norm weight and projection beside each layer's two norms (the first layer's attention has none: it reads the
    // embedding), the Qwen3.5 layout's stacked experts with a choice bias
    pub const ALICE_KDA: Roles = &[
        ("q", "linear_attn.q_proj.weight"),
        ("k", "linear_attn.k_proj.weight"),
        ("v", "linear_attn.v_proj.weight"),
        ("o", "linear_attn.o_proj.weight"),
        ("decay_a", "linear_attn.f_a_proj.weight"),
        ("decay_b", "linear_attn.f_b_proj.weight"),
        ("gate_a", "linear_attn.g_a_proj.weight"),
        ("gate_b", "linear_attn.g_b_proj.weight"),
        ("beta", "linear_attn.b_proj.weight"),
        ("conv", "linear_attn.q_conv1d.weight|linear_attn.k_conv1d.weight|linear_attn.v_conv1d.weight"),
        ("a_log", "linear_attn.a_log_bias"),
        ("dt_bias", "linear_attn.dt_bias"),
        ("norm", "linear_attn.o_norm.weight"),
    ];
    /// The gated attention's products and its queries' and keys' norms (the layer's norm is `ALICE_ATTN_MIX`'s).
    pub const ALICE_ATTN: Roles = &[
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm", "self_attn.q_norm.weight"),
        ("k_norm", "self_attn.k_norm.weight"),
    ];
    pub const ALICE_ATTN_MIX: Roles = &[("norm_in", "input_layernorm.weight"), ("mix_norm", "attn_res_norm_weight"), ("mix_proj", "attn_res_proj.weight")];
    pub const ALICE_FFN_MIX: Roles =
        &[("norm_in", "post_attention_layernorm.weight"), ("mix_norm", "mlp_res_norm_weight"), ("mix_proj", "mlp_res_proj.weight")];
    pub const ALICE_MOE: Roles = &[
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("experts_gate_up", "mlp.experts.gate_up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
        ("shared_gate", "mlp.shared_expert.gate_proj.weight"),
        ("shared_up", "mlp.shared_expert.up_proj.weight"),
        ("shared_down", "mlp.shared_expert.down_proj.weight"),
        ("shared_router", "mlp.shared_expert_gate.weight"),
    ];

    pub const NORM_IN: Roles = &[("norm_in", "input_layernorm.weight")];
    pub const NORM_POST: Roles = &[("norm_in", "post_attention_layernorm.weight")];
    pub const KIMI_ATTN_MIX: Roles =
        &[("norm_in", "input_layernorm.weight"), ("mix_norm", "self_attention_res_norm.weight"), ("mix_proj", "self_attention_res_proj.weight")];
    pub const KIMI_FFN_MIX: Roles = &[("norm_in", "post_attention_layernorm.weight"), ("mix_norm", "mlp_res_norm.weight"), ("mix_proj", "mlp_res_proj.weight")];
    /// The gated MLP's products alone (its norm the layer's own: GLM's, Kimi's).
    pub const MLP_BODY: Roles = &[("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight")];
    pub const KIMI_MOE: Roles = &[
        ("router", "block_sparse_moe.gate.weight"),
        ("choice_bias", "block_sparse_moe.gate.e_score_correction_bias"),
        ("latent_down", "block_sparse_moe.routed_expert_down_proj.weight"),
        ("latent_up", "block_sparse_moe.routed_expert_up_proj.weight"),
        ("latent_norm_out", "block_sparse_moe.routed_expert_norm.weight"),
        ("experts_gate_up", "block_sparse_moe.experts.{E}.w1.weight|block_sparse_moe.experts.{E}.w3.weight"),
        ("experts_down", "block_sparse_moe.experts.{E}.w2.weight"),
        ("shared_gate", "block_sparse_moe.shared_experts.gate_proj.weight"),
        ("shared_up", "block_sparse_moe.shared_experts.up_proj.weight"),
        ("shared_down", "block_sparse_moe.shared_experts.down_proj.weight"),
    ];

    // ---- Ling: a layer's mixer under `attention` (the Kimi delta attention or the latent attention), the experts' choice bias `expert_bias`
    /// Kimi delta attention with every product at its full rank: q, k, v, o, the forget gate `f_proj`, the output gate `g_proj`, beta, the three
    /// convolutions, A_log, dt_bias and the gated norm.
    pub const LING_KDA: Roles = &[
        ("q", "attention.q_proj.weight"),
        ("k", "attention.k_proj.weight"),
        ("v", "attention.v_proj.weight"),
        ("o", "attention.o_proj.weight"),
        ("decay", "attention.f_proj.weight"),
        ("gate", "attention.g_proj.weight"),
        ("beta", "attention.b_proj.weight"),
        ("conv", "attention.q_conv1d.weight|attention.k_conv1d.weight|attention.v_conv1d.weight"),
        ("a_log", "attention.A_log"),
        ("dt_bias", "attention.dt_bias"),
        ("norm", "attention.o_norm.weight"),
    ];
    /// The latent attention: q as one product (or in a low rank), the key-value latent, the output gate (`g` [heads, hidden] where it is a value a
    /// head), and the output product under the name `dense`.
    pub const LING_MLA: Roles = &[
        ("q_a", "attention.q_a_proj.weight"),
        ("q_a_norm", "attention.q_a_layernorm.weight"),
        ("q_b", "attention.q_b_proj.weight"),
        ("q", "attention.q_proj.weight"),
        ("kv_a", "attention.kv_a_proj_with_mqa.weight"),
        ("kv_a_norm", "attention.kv_a_layernorm.weight"),
        ("kv_b", "attention.kv_b_proj.weight"),
        ("g", "attention.g_proj.weight"),
        ("o", "attention.dense.weight"),
    ];
    /// Sigmoid-routed experts with a choice bias and one shared MLP (the shared one before the routed ones, as `MOE`).
    pub const LING_MOE: Roles = &[
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.expert_bias"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
        ("experts_gate_up", "mlp.experts.{E}.gate_proj.weight|mlp.experts.{E}.up_proj.weight"),
        ("experts_down", "mlp.experts.{E}.down_proj.weight"),
    ];
    // ---- LLaDA2: q, k and v one stored matrix (`LLADA2_QKV`), cut by its rows; its experts under Ling's names (`LING_MOE`), a tensor an expert's matrix or
    // three stacks a layer
    pub const LLADA2_QKV: &str = "attention.query_key_value.weight";
    /// Attention: its input norm, the output product and the norms a head.
    pub const LLADA2_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("o", "attention.dense.weight"),
        ("q_norm", "attention.query_layernorm.weight"),
        ("k_norm", "attention.key_layernorm.weight"),
    ];
    /// The norm before the experts.
    pub const LLADA2_FFN_NORM: Roles = &[("norm_in", "post_attention_layernorm.weight")];
    /// `LING_MOE` with the routed experts stacked, each matrix [experts, rows, cols] as stored (`experts_gate_up`: the gates' stack, then the ups').
    pub const LLADA2_MOE_STACKED: Roles = &[
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.expert_bias"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
        ("experts_gate_up", "mlp.experts.gate_proj|mlp.experts.up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
    ];
    /// A draft head's own roles in a layer after the model's (`kinds::MtpInput::Joined`).
    pub const LING_MTP: Roles =
        &[("eh_proj", "eh_proj.weight"), ("norm_embed", "enorm.weight"), ("norm_hidden", "hnorm.weight"), ("final_norm", "final_layernorm.weight")];

    // ---- Mistral Large (Mistral's names): the latent attention with its queries' scale by position, the indexer on the layer's input, the experts
    /// The latent attention: the queries one product (`wq`), the key-value latent (absent on a layer that shares another's), the queries' scale by
    /// position (`ssmax_scaling.s`, `.b`, a value a head each), the output product.
    pub const MISTRAL_MLA: Roles = &[
        ("norm_in", "attention_norm.weight"),
        ("q", "attention.wq.weight"),
        ("kv_a", "attention.wkv_a_with_mqa.weight"),
        ("kv_a_norm", "attention.kv_a_norm.weight"),
        ("kv_b", "attention.wkv_b.weight"),
        ("o", "attention.wo.weight"),
        ("q_scale_s", "attention.ssmax_scaling.s"),
        ("q_scale_b", "attention.ssmax_scaling.b"),
    ];
    /// The indexer of a layer that has its own: the LayerNorm of the layer's input its queries read, their product and their scale by position, the keys'
    /// product and LayerNorm, the heads' weights.
    pub const MISTRAL_INDEXER: Roles = &[
        ("indexer_q_norm", "attention.indexer.q_input_norm.weight"),
        ("indexer_q_norm_bias", "attention.indexer.q_input_norm.bias"),
        ("indexer_wq_b", "attention.indexer.wq_b.weight"),
        ("indexer_scale_s", "attention.indexer.ssmax_scaling.s"),
        ("indexer_scale_b", "attention.indexer.ssmax_scaling.b"),
        ("indexer_wk", "attention.indexer.wk.weight"),
        ("indexer_k_norm", "attention.indexer.k_norm.weight"),
        ("indexer_k_norm_bias", "attention.indexer.k_norm.bias"),
        ("indexer_weights", "attention.indexer.weights_proj.weight"),
    ];
    /// The learned factors of the rotary's frequencies: one tensor of the model, read by every layer that rotates.
    pub const MISTRAL_ROPE_ALPHA: &str = "lerope.alpha";
    /// The gated MLP: `w1` the gate, `w3` the up projection, `w2` the down.
    pub const MISTRAL_MLP: Roles =
        &[("norm_in", "ffn_norm.weight"), ("gate", "feed_forward.w1.weight"), ("up", "feed_forward.w3.weight"), ("down", "feed_forward.w2.weight")];
    /// Softmax-routed experts with one shared MLP, a tensor an expert's matrix (the shared one before the routed ones, as `MOE`).
    pub const MISTRAL_MOE: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("router", "gate.weight"),
        ("shared_gate", "shared_experts.w1.weight"),
        ("shared_up", "shared_experts.w3.weight"),
        ("shared_down", "shared_experts.w2.weight"),
        ("experts_gate_up", "experts.{E}.w1.weight|experts.{E}.w3.weight"),
        ("experts_down", "experts.{E}.w2.weight"),
    ];

    // ---- Muse Spark: gated residuals, the gated attention output, the latent experts stacked
    pub const MUSE_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("res_gate", "post_attention_residual_gate.gate"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
    ];
    pub const MUSE_MOE: Roles = &[
        ("norm_in", "pre_feedforward_layernorm.weight"),
        ("norm_out", "post_feedforward_layernorm.weight"),
        ("res_gate", "post_feedforward_residual_gate.gate"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("latent_down", "mlp.pre_expert_proj.weight"),
        ("latent_norm_in", "mlp.pre_expert_norm.weight"),
        ("experts_gate_up", "mlp.experts.gate_up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
        ("expert_norm", "mlp.experts.post_expert_norm.weight"),
        ("latent_up", "mlp.post_expert_proj.weight"),
    ];

    // ---- DeepSeek-V4 (the release's names; transformers' differ in the key-value norm alone, `attn.norm`)
    pub const V4_ATTN: Roles = &[
        ("norm_in", "attn_norm.weight"),
        ("q_a", "attn.wq_a.weight"),
        ("q_b", "attn.wq_b.weight"),
        ("kv", "attn.wkv.weight"),
        ("o_a", "attn.wo_a.weight"),
        ("o_b", "attn.wo_b.weight"),
        ("q_a_norm", "attn.q_norm.weight"),
    ];
    pub const V4_KV_NORM: Roles = &[("kv_norm", "attn.kv_norm.weight")];
    pub const V4_KV_NORM_HF: Roles = &[("kv_norm", "attn.norm.weight")];
    pub const V4_SINKS: Roles = &[("sinks", "attn.attn_sink")];
    /// The compressor of a compressing layer, and the indexer's (its own compressor, its queries and weights) of an overlapping one.
    pub const V4_COMP: Roles = &[
        ("comp_kv", "attn.compressor.wkv.weight"),
        ("comp_gate", "attn.compressor.wgate.weight"),
        ("comp_ape", "attn.compressor.ape"),
        ("comp_norm", "attn.compressor.norm.weight"),
    ];
    pub const V4_INDEXER: Roles = &[
        ("idx_kv", "attn.indexer.compressor.wkv.weight"),
        ("idx_gate", "attn.indexer.compressor.wgate.weight"),
        ("idx_ape", "attn.indexer.compressor.ape"),
        ("idx_norm", "attn.indexer.compressor.norm.weight"),
        ("idx_q_b", "attn.indexer.wq_b.weight"),
        ("idx_weights", "attn.indexer.weights_proj.weight"),
    ];
    /// DeepSeek-V4.1's compressor (ratio 1: no gate; no window bias) and its indexer: the queries and weights on an index source, the key product and
    /// its norm on one that is a kv source too.
    pub const V41_COMP: Roles =
        &[("comp_kv", "attn.compressor.wkv.weight"), ("comp_gate", "attn.compressor.wgate.weight"), ("comp_norm", "attn.compressor.norm.weight")];
    pub const V41_INDEXER: Roles = &[
        ("idx_q_b", "attn.indexer.wq_b.weight"),
        ("idx_weights", "attn.indexer.weights_proj.weight"),
        ("idx_k", "attn.indexer.wk.weight"),
        ("idx_k_norm", "attn.indexer.k_norm.weight"),
    ];
    /// DeepSeek-V4.1's Engram: the n-gram tables, the key and value product (keys first), the gate's two weights (the streams' norm's, the keys').
    pub const ENGRAM: Roles = &[("ngram", "engram.embed.weight"), ("kv", "engram.wkv.weight"), ("norm_in", "engram.q_weight"), ("norm_key", "engram.k_weight")];
    pub const V4_MOE: Roles = &[
        ("norm_in", "ffn_norm.weight"),
        ("router", "ffn.gate.weight"),
        ("hash", "ffn.gate.tid2eid"),
        ("choice_bias", "ffn.gate.bias"),
        ("experts_gate_up", "ffn.experts.{E}.w1.weight|ffn.experts.{E}.w3.weight"),
        ("experts_down", "ffn.experts.{E}.w2.weight"),
        ("shared_gate", "ffn.shared_experts.w1.weight"),
        ("shared_up", "ffn.shared_experts.w3.weight"),
        ("shared_down", "ffn.shared_experts.w2.weight"),
    ];

    // ---- ERNIE 5.5: a layer's attention under `self_attn` (the compressed attention's products under names of its own, the latent attention's as
    // DeepSeek-V3's), its parts that are no product under `self_attn.core_attention`; the experts under `block_sparse_moe` as Kimi's. `^`: a matrix stored
    // transposed; `|`: tensors stacked, or scalars joined
    /// The compressed attention: the query latent and its norm, the queries, the one key-value product and its norm, the grouped low-rank output
    /// (`linear_o_group_proj`, a tensor with no `.weight`) and the output product, the output gate of the query latent, the heads' mix, the sinks.
    pub const ERNIE_COMP_ATTN: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q_a", "self_attn.linear_q_down_proj.weight"),
        ("q_a_norm", "self_attn.q_layernorm.weight"),
        ("q_b", "self_attn.linear_q_up_proj.weight"),
        ("kv", "self_attn.linear_kv_proj.weight"),
        ("kv_norm", "self_attn.kv_layernorm.weight"),
        ("o_a", "self_attn.linear_o_group_proj"),
        ("o_b", "self_attn.o_proj.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("mix_u", "self_attn.vha_postmix_U"),
        ("mix_v", "self_attn.vha_postmix_V"),
        ("sinks", "self_attn.core_attention.attn_sink"),
    ];
    /// A compressing layer's compressor.
    pub const ERNIE_COMP: Roles = &[
        ("comp_kv", "self_attn.core_attention.compressor.linear_wkv.weight"),
        ("comp_gate", "self_attn.core_attention.compressor.linear_wgate.weight"),
        ("comp_ape", "self_attn.core_attention.compressor.ape"),
        ("comp_norm", "self_attn.core_attention.compressor.norm.weight"),
    ];
    /// The latent attention: its products, the output gate of the query latent, the heads' mix, the sinks (`softmax_offset`), and its indexer's tensors.
    pub const ERNIE_MLA: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q_a", "self_attn.q_a_proj.weight"),
        ("q_a_norm", "self_attn.q_a_layernorm.weight"),
        ("q_b", "self_attn.q_b_proj.weight"),
        ("kv_a", "self_attn.kv_a_proj_with_mqa.weight"),
        ("kv_a_norm", "self_attn.kv_a_layernorm.weight"),
        ("kv_b", "self_attn.kv_b_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("mix_u", "self_attn.vha_postmix_U"),
        ("mix_v", "self_attn.vha_postmix_V"),
        ("sinks", "self_attn.core_attention.softmax_offset"),
        ("indexer_wq_b", "self_attn.core_attention.indexer.wq_b.weight"),
        ("indexer_wk", "self_attn.core_attention.indexer.wk.weight"),
        ("indexer_k_norm", "self_attn.core_attention.indexer.k_norm.weight"),
        ("indexer_k_norm_bias", "self_attn.core_attention.indexer.k_norm.bias"),
        ("indexer_weights", "self_attn.core_attention.indexer.weights_proj.weight"),
    ];
    /// The residual streams around a block: the mixing matrix stored transposed, its bias, and its three scales as scalars apart (the input's, the
    /// output's, the streams' mixing's, in `hc_scale`'s order).
    pub const ERNIE_HC_ATTN: Roles = &[
        ("hc_fn", "^self_attention_hyper_connection.mapping_proj.weight"),
        ("hc_base", "self_attention_hyper_connection.bias"),
        ("hc_scale", "self_attention_hyper_connection.alpha_pre|self_attention_hyper_connection.alpha_post|self_attention_hyper_connection.alpha_res"),
    ];
    pub const ERNIE_HC_FFN: Roles = &[
        ("hc_fn", "^mlp_hyper_connection.mapping_proj.weight"),
        ("hc_base", "mlp_hyper_connection.bias"),
        ("hc_scale", "mlp_hyper_connection.alpha_pre|mlp_hyper_connection.alpha_post|mlp_hyper_connection.alpha_res"),
    ];
    /// The experts in a latent: the two routers' rows stacked, the choice bias, the learned scale an expert, the latent's two projections and its norm,
    /// the experts (w1 the gate, w3 the up, w2 the down) and the shared expert named as they are.
    pub const ERNIE_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "block_sparse_moe.gate.weight|block_sparse_moe.gate.weight_1"),
        ("choice_bias", "block_sparse_moe.e_score_correction_bias"),
        ("expert_scale", "block_sparse_moe.gate.routed_scaling_factor_param"),
        ("latent_down", "block_sparse_moe.fc1_latent_proj.weight"),
        ("latent_up", "block_sparse_moe.fc2_latent_proj.weight"),
        ("latent_norm_out", "block_sparse_moe.latent_norm.weight"),
        ("shared_gate", "block_sparse_moe.shared_experts.w1.weight"),
        ("shared_up", "block_sparse_moe.shared_experts.w3.weight"),
        ("shared_down", "block_sparse_moe.shared_experts.w2.weight"),
        ("experts_gate_up", "block_sparse_moe.experts.{E}.w1.weight|block_sparse_moe.experts.{E}.w3.weight"),
        ("experts_down", "block_sparse_moe.experts.{E}.w2.weight"),
    ];
    /// The drafter's own roles under `model.mtp`: main_x's product and norm, the Markov head's two factors (the embedding stored transposed), the
    /// confidence head, the final norm and the drafter's hyper-head.
    pub const ERNIE_DRAFT: Roles = &[
        ("main_proj", "feature_projection.weight"),
        ("main_norm", "feature_norm.weight"),
        ("markov_embed", "^markov_head.markov_w1.weight"),
        ("markov_head", "markov_head.markov_w2.weight"),
        ("confidence", "confidence_head.projection.weight"),
        ("final_norm", "norm.weight"),
        ("out_hc_fn", "^mhc_contract.hc_head_fn"),
        ("out_hc_base", "mhc_contract.hc_head_base"),
        ("out_hc_scale", "mhc_contract.hc_head_scale"),
    ];

    // ---- Hunyuan: DeepSeek-V3's names for the latent attention, with its gate, sinks and the norm after it; the compressed indexer under
    // `self_attn.compressed_indexer`; the streams' weights under `hc_attn_layer.hc_pre` and `hc_mlp_layer.hc_pre`; the experts stacked a layer; the
    // n-gram memory under `engram_layer`
    /// The latent attention: its products, the output gate of the block's input, the sinks, and the norm of its output (`norm_out`, where the layer has it).
    pub const HY_MLA: Roles = &[
        ("norm_in", "input_layernorm.weight"),
        ("q_a", "self_attn.q_a_proj.weight"),
        ("q_a_norm", "self_attn.q_a_layernorm.weight"),
        ("q_b", "self_attn.q_b_proj.weight"),
        ("kv_a", "self_attn.kv_a_proj_with_mqa.weight"),
        ("kv_a_norm", "self_attn.kv_a_layernorm.weight"),
        ("kv_b", "self_attn.kv_b_proj.weight"),
        ("g", "self_attn.linear_gate.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("sinks", "self_attn.learnable_sink_param"),
        ("norm_out", "self_attn.post_proj_norm.weight"),
    ];
    /// The compressed indexer (`IndexForm::Grouped`): a token's key and its norm, a group's value and gate products of the key, its position term and
    /// its norm, the queries' product of the query latent, the heads' weights.
    pub const HY_INDEXER: Roles = &[
        ("indexer_wk", "self_attn.compressed_indexer.token_key_projection.weight"),
        ("indexer_k_norm", "self_attn.compressed_indexer.token_key_norm.weight"),
        ("indexer_pool_value", "self_attn.compressed_indexer.key_value_projection.weight"),
        ("indexer_pool_gate", "self_attn.compressed_indexer.key_gate_projection.weight"),
        ("indexer_pool_ape", "self_attn.compressed_indexer.intra_group_ape"),
        ("indexer_pool_norm", "self_attn.compressed_indexer.key_norm.weight"),
        ("indexer_wq_b", "self_attn.compressed_indexer.query_projection.weight"),
        ("indexer_weights", "self_attn.compressed_indexer.head_weight_projection.weight"),
    ];
    /// Hy4's first release's indexer (`IndexForm::Gated`, a key a token): the key's product and its LayerNorm, the queries' product of the query
    /// latent, the heads' weights.
    pub const HY_INDEXER_TOKEN: Roles = &[
        ("indexer_wk", "self_attn.indexer.wk.weight"),
        ("indexer_k_norm", "self_attn.indexer.k_norm.weight"),
        ("indexer_k_norm_bias", "self_attn.indexer.k_norm.bias"),
        ("indexer_wq_b", "self_attn.indexer.wq_b.weight"),
        ("indexer_weights", "self_attn.indexer.weights_proj.weight"),
    ];
    /// The streams that do not mix, around a block (`StreamsP::apart`).
    pub const HY_HC_ATTN: Roles =
        &[("hc_fn", "hc_attn_layer.hc_pre.hc_fn"), ("hc_base", "hc_attn_layer.hc_pre.hc_base"), ("hc_scale", "hc_attn_layer.hc_pre.hc_scale")];
    pub const HY_HC_FFN: Roles =
        &[("hc_fn", "hc_mlp_layer.hc_pre.hc_fn"), ("hc_base", "hc_mlp_layer.hc_pre.hc_base"), ("hc_scale", "hc_mlp_layer.hc_pre.hc_scale")];
    /// The dense MLP with the norm of its output.
    pub const HY_MLP: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("norm_out", "mlp.post_fc2_norm.weight"),
    ];
    /// The experts in a latent: the router and its choice bias, the latent's two projections, the shared expert on the full vector, a layer's routed
    /// experts stacked in two tensors (`experts_gate_up` [experts, 2 inter, latent], the gate's rows first; `experts_down` [experts, latent, inter]),
    /// and the norm of the sum.
    pub const HY_MOE: Roles = &[
        ("norm_in", "post_attention_layernorm.weight"),
        ("router", "mlp.gate.weight"),
        ("choice_bias", "mlp.gate.e_score_correction_bias"),
        ("latent_down", "mlp.routed_expert_down_proj.weight"),
        ("latent_up", "mlp.routed_expert_up_proj.weight"),
        ("shared_gate", "mlp.shared_experts.gate_proj.weight"),
        ("shared_up", "mlp.shared_experts.up_proj.weight"),
        ("shared_down", "mlp.shared_experts.down_proj.weight"),
        ("experts_gate_up", "mlp.experts.gate_up_proj"),
        ("experts_down", "mlp.experts.down_proj"),
        ("norm_out", "mlp.combine_output_norm.weight"),
    ];
    /// The n-gram memory (`NgramForm::EngramNormed`): its tables as one tensor, the compressed vocabulary, the value's weight. The roles that are a
    /// tensor a table or a stream are the patterns below, `{S}` the table's or the stream's number (`hy_memory`).
    pub const HY_MEMORY: Roles = &[
        ("ngram", "engram_layer.multi_head_embedding.embedding.weight"),
        ("ngram_map", "engram_layer.lookup_table"),
        ("value_gamma", "engram_layer.unified_pre_gamma"),
    ];
    /// (role, a tensor a table) and (role, a tensor a stream, the tensor after the streams'): the rows' norms; the streams' norm, the keys' norm and the
    /// streams' scales; the keys' products then the value's, and their biases.
    pub const HY_MEMORY_TABLES: Roles = &[("ngram_norm", "engram_layer.lookup_per_head_norms.{S}.weight")];
    pub const HY_MEMORY_STREAMS: &[(&str, &str, &str)] = &[
        ("norm_in", "engram_layer.norm_query.{S}.weight", ""),
        ("norm_key", "engram_layer.norm_key.{S}.weight", ""),
        ("stream_scale", "engram_layer.unified_per_hc_scales.{S}", ""),
        ("kv", "engram_layer.key_projs.{S}.weight", "engram_layer.value_proj.weight"),
        ("kv_bias", "engram_layer.key_projs.{S}.bias", "engram_layer.value_proj.bias"),
    ];

    // ---- Nemotron-H: a layer is one block, `norm` then the mixer
    pub const NH_MAMBA: Roles = &[
        ("norm_in", "norm.weight"),
        ("in", "mixer.in_proj.weight"),
        ("conv", "mixer.conv1d.weight"),
        ("conv_bias", "mixer.conv1d.bias"),
        ("a_log", "mixer.A_log"),
        ("d", "mixer.D"),
        ("dt_bias", "mixer.dt_bias"),
        ("norm", "mixer.norm.weight"),
        ("o", "mixer.out_proj.weight"),
    ];
    /// A joined draft head's own roles (`kinds::MtpInput::Joined`) as Nemotron-H's releases name them: the front's in the head's first block
    /// (`mtp.layers.0.`), the final norm in its last (`mtp.layers.1.` for an attention and a mixture of experts).
    pub const NH_MTP_FIRST: Roles = &[("eh_proj", "eh_proj.weight"), ("norm_embed", "enorm.weight"), ("norm_hidden", "hnorm.weight")];
    pub const NH_MTP_LAST: Roles = &[("final_norm", "final_layernorm.weight")];
    pub const NH_ATTN: Roles =
        &[("norm_in", "norm.weight"), ("q", "mixer.q_proj.weight"), ("k", "mixer.k_proj.weight"), ("v", "mixer.v_proj.weight"), ("o", "mixer.o_proj.weight")];
    pub const NH_MOE: Roles = &[
        ("norm_in", "norm.weight"),
        ("router", "mixer.gate.weight"),
        ("choice_bias", "mixer.gate.e_score_correction_bias"),
        ("latent_down", "mixer.fc1_latent_proj.weight"),
        ("latent_up", "mixer.fc2_latent_proj.weight"),
        ("shared_up", "mixer.shared_experts.up_proj.weight"),
        ("shared_down", "mixer.shared_experts.down_proj.weight"),
        ("experts_up", "mixer.experts.{E}.up_proj.weight"),
        ("experts_down", "mixer.experts.{E}.down_proj.weight"),
    ];
}

/// The roles of `table` that `keep` keeps, named under the path `at` (`experts` of them where a role is each expert's). A pattern says its source's
/// form: `{E}`, a tensor an expert; `a|b`, tensors stacked by rows (vectors joined); `^a`, a matrix stored transposed; else one tensor.
pub fn roles(table: Roles, at: &str, experts: usize, keep: impl Fn(&str) -> bool) -> Vec<(String, Source)> {
    let name = |m: &str| if at.is_empty() { m.to_string() } else { format!("{at}.{m}") };
    table
        .iter()
        .filter(|(r, _)| keep(r))
        .map(|&(r, pat)| {
            let src = if pat.contains("{E}") {
                Source::Experts((0..experts).map(|e| pat.split('|').map(|m| name(&m.replace("{E}", &e.to_string()))).collect()).collect())
            } else if pat.contains('|') {
                Source::Rows(pat.split('|').map(name).collect())
            } else if let Some(turned) = pat.strip_prefix('^') {
                Source::Transposed(name(turned))
            } else if let Some(halves) = pat.strip_prefix('~') {
                Source::Deinterleaved(name(halves))
            } else {
                Source::Tensor(name(pat))
            };
            (r.to_string(), src)
        })
        .collect()
}

/// One tensor saved in `n` shards along its rows (`{S}` in `pat` the shard's number), under the path `at`: the shards stacked.
pub fn shards(pat: &str, at: &str, n: usize) -> Source {
    Source::Rows((0..n).map(|s| format!("{at}.{}", pat.replace("{S}", &s.to_string()))).collect())
}

/// Hunyuan's n-gram memory's roles under the layer's path `at`, for `tables` tables and `streams` streams (`part::HY_MEMORY` and its two patterns): a
/// role that is a tensor a table or a stream is those joined in order, the value's after the streams' where the role has one.
pub fn hy_memory(at: &str, tables: usize, streams: usize) -> Vec<(String, Source)> {
    let mut r = roles(part::HY_MEMORY, at, 0, all);
    r.extend(part::HY_MEMORY_TABLES.iter().map(|&(role, pat)| (role.to_string(), shards(pat, at, tables))));
    for &(role, pat, last) in part::HY_MEMORY_STREAMS {
        let Source::Rows(mut v) = shards(pat, at, streams) else { unreachable!("shards are rows") };
        if !last.is_empty() {
            v.push(format!("{at}.{last}"));
        }
        r.push((role.to_string(), Source::Rows(v)));
    }
    r
}

/// Every role of `table`.
pub fn all(_: &str) -> bool {
    true
}

/// The tensor names a checkpoint directory holds: its safetensors index's weight map (`model.safetensors.index.json`, or a consolidated checkpoint's
/// `consolidated.safetensors.index.json`: `glyd_gpu::safetensors::index_of`), else its one file's header.
pub fn index_names(dir: &Path) -> crate::ffi::Result<BTreeSet<String>> {
    let io = |e: std::io::Error| crate::ffi::Error(format!("{}: {e}", dir.display()));
    if let Some(idx) = glyd_gpu::safetensors::index_of(dir) {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&idx).map_err(io)?).map_err(|e| crate::ffi::Error(format!("{}: {e}", idx.display())))?;
        let map = v.get("weight_map").and_then(|m| m.as_object()).ok_or_else(|| crate::ffi::Error(format!("{}: no weight_map", idx.display())))?;
        return Ok(map.keys().cloned().collect());
    }
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(io)?;
    Ok(ck.names().map(str::to_string).collect())
}
