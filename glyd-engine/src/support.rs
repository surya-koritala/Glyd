//! What this build of the engine runs (ROADMAP P16): one table of model families, the levels each runs at, where its
//! weights may go and the context it takes, read by `fit` (src/plan.rs) and by `run`/`serve` (src/cli.rs `tagged`) and
//! their refusals, so `fit` never plans a run that `run` refuses. The machine's side (vendor, compute capability, driver,
//! CPU architecture) is `machine`, on the same constants `machine::gpu_refusal` uses.

use crate::machine::{driver_min, driver_need, ARCHS};
use crate::plan::{Kind, Machine, Vendor, GEMMA_CHUNK, GEMMA_DRAFT_BYTES, LOSSY_CHUNK};
use crate::runtime::config::ModelConfig;
use crate::ui::Refusal;
use crate::weights::Layout;

/// A family of models the engine tells apart by its config.json.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// The plain dense kind (every pre-norm dense decoder the description builder's `llama` reading takes: `runtime::describe::LLAMA`), on the executor
    /// (src/dynamic/dense.rs), lossless or at the lossy levels. The variant keeps the name of the first release that ran on it.
    Qwen3,
    /// The Qwen3.5 layout (3.5, 3.6 and 3.8), dense (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration) or with experts (Qwen3_5MoeForCausalLM,
    /// Qwen3_5MoeForConditionalGeneration): penguin on the dynamic route (one GPU, or its layers cut over several; the experts in the expert cache where the
    /// GPUs do not hold them), the lossy levels on one GPU or, where one does not hold it, its layers cut into stages over the machine's GPUs by the same rule
    /// (src/plan.rs `sizing::lossy_stages`, each stage its layers' packs on its GPU: src/dynamic/qwen35.rs `stage`), both layouts packed and sized by their
    /// description (src/pack.rs `described`), the experts on the GPUs or, where they do not hold them, in the computer's memory with places of them a stage.
    /// Intern-S2-Mobius (`interns2_mobius_text`, the text model of `interns2_mobius`) is in this row by its description: the same layers, each with
    /// its own gated shared expert, and its routers and routed experts in banks beside the layers, each read by several of them. The layout's loader runs
    /// a bank held once (its later readers' blocks their shared experts alone: `dynamic::experts::Reader`, `dynamic::MoeOp::bank`), every expert of it
    /// on the GPU of its readers or, where the GPU does not hold them, in the expert cache as one layer of it (the holder's places and host tier, which
    /// every reader's call goes through): the planner counts each bank once, in its first reader's layer, on the GPU and in the cache alike, and keeps a
    /// bank and its readers in one stage (`plan::sizing::stage_starts`); at the lossy levels a save holds each bank's experts a pack an expert, each
    /// expert's rows cut from the bank's stacks (`pack::walk`, read back as `Described::as_saved` names them), on the GPU or in the expert cache.
    /// MiniCPM-V (`minicpmv4_6`, `minicpmv4_7`, `minicpm_ocr`: MiniCPM-V 4.6 and 4.7, MiniCPM-OCR) is in this row by its wrapper's model type, its text model
    /// alone: the Qwen3.5 layout, dense or with experts, under `model.language_model.`, read as that layout is. MiniCPM-V 4.7's and MiniCPM-OCR's vision
    /// towers and their mergers into the text model's width are read (`kinds::TowerDesc` with `kinds::Slices`: a thumbnail and slices, MiniCPM-OCR's
    /// in the "4x" mode with no window merge): they read images. MiniCPM-V 4.6's are left by name: it reads no images.
    Qwen35,
    NemotronH,
    /// Gemma 4 dense (12B, 31B); the 26B-A4B mixture of experts and the E models are refused.
    Gemma4,
    /// Kimi-K3 and K3.1 (`kimi_k3`, `kimi_k31`): the vision encoder and its projector are read (`describe::kimi_tower`): they read images.
    Kimi,
    Glm,
    /// GLM-5.3 (`glm_moe_dsa`: the latent attention on every layer, its indexer its own or shared, plain residuals; FP8 as released): penguin on the dynamic
    /// route (src/dynamic/glm.rs `load_plain`), on one GPU or its layers cut over several, a stage's experts on its GPU or, where the GPUs do not hold them,
    /// in the expert cache as released (FP8 experts each packed on its own: src/tiering.rs). A.X-K2 (`axk2`) is in this row: the same layers by its
    /// description, each norm before a part an RMS norm times a low-rank gate of its value, the queries and a gate a channel of the attention's output
    /// one product of the normed and the raw query latent, the indexer's rotary in halves, and the experts of the groups not kept at a rank of 0.
    /// dots3.note (`dots3_note`) is in this row: the latent attention of two sorts, over the whole context through the indexer or
    /// sliding over a window with latents of 1,024, each sort with its own rotary base, both latents scaled after their norms, the shared key part normed
    /// before its rotary and each head's output gated by a value of its own; a dense first layer, then sigmoid-routed experts beside a shared one; bf16 as
    /// released. Its vision encoder, whose later layers hold routed experts, and its adapter are read (`describe::dots3_tower`): it reads images. Its audio
    /// encoder and its draft layer are left by name.
    GlmDsa,
    /// Mistral Large (`mistral_large4_text`, the text model of `mistral_large4` or alone: the latent attention scaled by position with learned rotary
    /// frequencies and latents shared across layers, an indexer on the layer's input, softmax-routed experts beside a shared MLP; Mistral's consolidated
    /// names): penguin on the dynamic route by its description (the latent attention with plain residuals: src/dynamic/glm.rs `stage_plain`), on one GPU
    /// or its layers cut over several, a stage's experts on its GPU or in the expert cache as released. As released its products are FP8 with fp32 scales
    /// a block of 128 under Mistral's name (`X.qscale_weight`), which the loader reads by the description's scales (`formats::Stored::block_scales`): held
    /// as released, the indexer's query product as a small tensor's E4M3 values with its scales. Its vision encoder and its draft model (`mtp_dspark.`)
    /// are not read.
    MistralLarge,
    /// Ling 3 (`bailing_hybrid`, the text model of `bailing_moe_v3_vl` or alone: groups of layers of the Kimi delta attention closed by a latent attention
    /// gated a head, on plain residuals; experts chosen inside the best groups, with limits on the activated gate): penguin on the dynamic route by its
    /// description (src/dynamic/glm.rs `stage_plain`), on one GPU or its layers cut over several, a stage's experts on its GPU or in the expert cache as
    /// released. As released its products are FP8 with fp32 scales a block of 128 (`X.weight_scale_inv`), held as released. Its draft layer is left by
    /// name: the release runs without drafting (the draft head beside the delta attention is not run, `glm::DRAFT_BESIDE_DELTA_NOT_RUN`); its vision
    /// tower and its projector are not read. AliceAI (`alice_ai`) is in this row: groups of layers of the Kimi delta attention, its forget gate with
    /// no lower bound, closed by a gated full attention of heads of 256, every feed-forward sigmoid-routed experts beside a gated shared expert, each
    /// block's input the depth mix of the groups before it normed by one plus its weight; bf16 as released, its experts stacked a layer; its loader
    /// the description's own (src/dynamic/alice.rs `stage`), and its draft layer left by name. Inkling 2 (`inkling2`) is in this row too: an attention
    /// of relative logits, L2-clipped queries and keys, a sink a token and an output gate, its full layers' keys and values of inputs of their own through
    /// dynamic convolutions, then experts of the soft-capped SwiGLU, every block on the normed depth mix (its block attention residuals); its loader the
    /// description's own (src/dynamic/inkling2.rs `stage`), at penguin, the row's one level. As released its experts are FP8 (E4M3) in stacks of
    /// interleaved rows with a byte's power-of-two scale a run of 32 of a row, which the loader decodes to bf16 an expert at a time as it reads them, each
    /// weight the release's own value, then puts the halves back (`dynamic::experts::Stacked`). Its vision tower is read (`describe::inkling2_tower`): it
    /// reads images. Its draft layers are left by name; its Mini size (`inkling2_loop`) is the same layers with its middle ones looped (`kinds::Between::Messages`), run by the same loader from a bf16
    /// copy; as released its experts are stored by modelopt, which its description refuses (`describe::INKLING2_MODELOPT_NOT_READ`) and which `run` and
    /// `serve` decode into that copy first (src/quantized.rs).
    Ling,
    DeepSeekV4,
    /// DeepSeek-V4.1 (`deepseek_v41`: CSA2's compressed attention sharing its parts across layers, lagged mHC, Engram): penguin on the dynamic route, on one
    /// GPU or its layers cut over several (a stage begins where no layer after it reads a compressed part of a layer before: `plan::sizing::stage_starts`;
    /// lagged mHC's weights handed over with the streams), its experts on the GPUs or, where they do not hold them, in the expert cache as released (FP4
    /// experts, as DeepSeek-V4's: src/tiering.rs).
    DeepSeekV41,
    Muse,
    /// Qwen3.8-Flash-Next (the Qwen 4 preview, `qwen4_exp`): penguin on the dynamic route, every expert on the GPUs: one, or its layers cut over several
    /// (src/dynamic/qwen4x.rs `stage`, src/dynamic/split.rs); hummingbird on one GPU from a codes pack of its experts beside its weights (`DIR/pack`, the release's
    /// precise, best and fast packs' format: src/moe_cb.rs), every expert in the computer's memory and places of them on the GPU (`ExpertCache::Codes`).
    /// `qwenserve CKPT PACK --port` serves a pack from anywhere, on one GPU or `--gpus 0,1`.
    FlashNext,
    /// Qwen4 (`qwen4_moe`, its text model `qwen4_moe_text`): the preview's layers and tower under the release's class (`runtime::describe` `qwen4x`),
    /// the same loader (src/dynamic/qwen4x.rs). Penguin on the dynamic route, every expert on the GPUs (one, or its layers cut over several); the lossy
    /// levels on one GPU, from the release, the experts in the computer's memory at the level's block layout and places of them on the GPU where the
    /// GPU does not hold them (src/dynamic/split.rs `one_gpu`, `dynamic::qwen4x::stage_held`), the experts packed once into the cache at the first start
    /// at a level and read from there at every later one (src/store.rs `save_experts`: no save of the whole model is made, its n-gram table being read
    /// by rows from the release's files). Hummingbird on the dynamic route from its hummingbird directory (src/hb_pack.rs), which the first run at that
    /// level makes from the release (src/store.rs `hummingbird`: the corpus pass at a block level, then the pack; `Support::hummingbird_made_here`) or the
    /// two commands of a development build pack ahead (`calibrate-experts`, then `pack --layout hummingbird --usage`), its experts on the GPUs or in the
    /// expert cache of every family's hummingbird directory (src/hbg_store.rs, `dynamic::qwen4x::load_stage_hb`); no such directory is published.
    Qwen4,
    /// The families whose description is the whole of them: layers of one attention and one feed-forward (a gated MLP or a mixture of experts) that the dense
    /// lowering takes as described (`dynamic::lower::dense`), with no reader, loader or sizing of their own. Domyn Edge, Granite Swash and Mellum 2 are the
    /// first (`runtime::describe::LAYERS`); a family joins by its description builder and its model type in that list. One GPU, at every block level: sized
    /// from the description as every one-GPU row is (src/plan.rs `sizing::level_of`), loaded by the dense loader (`dynamic::dense::load_of`). LFM is one: a
    /// layer's mixer the gated short convolution in the attention's place on most layers, whose state a sequence (each conv layer's channels' last values,
    /// fp32) the description's lowering gives the plan and the scheduler; its convolution's biases, which no release has on, are refused by name. MiMo is
    /// one in its layout (queries and keys of 192 with values of 128 times a factor, the three products one matrix in shards, sliding layers with sinks,
    /// sigmoid-routed experts with a choice bias): as released its fused matrices are FP8 whose block scales start again at every shard and its experts
    /// packed 4-bit codes, two stored forms the dense loader dequantises to bf16 as it reads them, by the scales the description names
    /// (`weights::item_words_as`), and then packs at the plan's level; its draft layers are not read. MiniMax M3 is one, by its wrapper's model type
    /// (`minimax_m3_vl`, whose text model names none): as released its products are FP8 with a byte's power-of-two scale a run of 32, its routed experts
    /// NVFP4 and its routers fp32, which the dense loader dequantises to bf16 as it reads them (each router rounded to bf16, as the release's serving
    /// code holds it by default: `experts::router_bf16`); its vision tower and its projector are read (`describe::minimax_tower`): it reads images. Its draft model (a checkpoint
    /// of its own beside the release's) is not read.
    /// Muse Glimmer is one, by its wrapper's model type (`muse_glimmer`): Gemma's four norms times (1 + w), those after a part at an eps of their own, its
    /// embedding normed with no weight, its attention's output gated a channel by a product of its own; its vision tower and projection are Muse Spark's and are read. Flint is one:
    /// Qwen3-style attention with a sink a head, windowed with the rotary or over the whole context with none, and experts by sigmoid scores with no choice
    /// bias beside a shared expert added in full.
    /// Cosmos3-Edge is one, by its wrapper's model type (`cosmos3_edge`): an MLP of relu(x)^2 with no gate and M-RoPE, the plain rotary at a text token's
    /// one position and an image's tokens at three of the image's rows and columns; its checkpoint is in the shards its root index names in folders of the
    /// repo, which the reader follows and of which a download takes those holding a tensor the description reads. Its SigLIP-2 vision encoder and its
    /// projector are read (`kinds::TowerDesc`): it reads images. Its diffusion generator is left by name.
    /// Command A+ (Cohere2 MoE, `cohere2_moe`) is one: each layer a parallel block (attention and the feed-forward on one normed input, both added in one
    /// step), its rotary's pairs interleaved, on the sliding layers and the dense prefix, none on the other full ones; the experts weighed by the softmax
    /// of the chosen logits or by their sigmoids, a shared expert averaged with them or added.
    /// North (`cohere_compass`) is one, by its wrapper's model type: Cohere2's parallel blocks on LayerNorms with no bias, the rotary a layer type's own
    /// (M-RoPE, an image's tokens at three positions of the image's rows and columns) or none; its vision tower is the Qwen-VL tower kind with deepstack
    /// mergers, whose rows are added to the text's residual at the image's tokens after its first layers.
    /// SigLIP-2 vision encoder and its diffusion generator are left by name. Kolibri-1 is one: Qwen3-style attention windowed with the rotary or over the
    /// whole context with none, each part between two norms, and experts chosen by their logits plus a choice bias and weighed by their sigmoid scores,
    /// beside a shared expert added in full; as released its products and experts are FP8 with fp32 scales a block, dequantised to bf16 as they are read.
    /// Apertus 1.5 is one, by its wrapper's model type (`apertus1p5`), its text model alone: Llama-style attention with its queries and keys normed and an
    /// MLP of no gate whose activation is the xIELU, its four numbers each layer's own (`Op::Xielu`); its head holds the text's rows of the vocabulary alone
    /// (a token past them, an image's or an audio's code, is refused), and its image and audio tokenizers are not read.
    /// Ricursive is one (`ricursive`, Ripple): each part between two norms, heads of a width of their own, windowed layers with the rotary and layers over
    /// the whole context with no positions, an output gate of a value a channel, a gated MLP whose gate and up are held to a limit, and a value residual:
    /// each layer's values a product of the blend of its input and the scaled embedding (`Op::Blend`).
    /// Beam is one: sliding layers with the rotary and full layers with none, whose queries are scaled by their position; the attention's output gated
    /// a channel with a bias a head; each part between two norms and added by a residual of two factors of its depth; experts in groups with no shared
    /// expert, and a soft-capped head. Its routers, fp32 as released, are held as bf16.
    /// Nanbeige is one (`nanbeige`): Llama layers run more than once over the same weights (looped depth, `kinds::Looped`), each pass's attention with
    /// keys and values of its own and the residual through the final norm between passes; its weights are held once and its keys and values a pass.
    /// Nemotron-Labs Dory is one (`dory`), on a lowering of its own the dense lowering hands it (`dynamic::ngpt`): nGPT's layers, every norm a weightless
    /// L2 norm and each block's output moved into the residual at a learned rate a channel, its queries, its gate and its MLP's sums scaled a channel and
    /// its logits a vocabulary entry; its middle layers run twice, each pass from the entry's norm, keys and values a pass.
    /// Inkling is one, by its wrapper's model type (`inkling_mm_model`), its text model alone: relative-position logits in the attention's warp kernels in
    /// the place of a rotary, a log-scaled temperature on its full layers, short convolutions with their residual on the keys, values and outputs (four states
    /// a sequence, a layer), experts beside shared ones its router weighs among them (every token's, after the routed ones in the experts' stacks), its gate
    /// and up rows stored interleaved and put back as they are read. Every expert is on the GPU (the expert cache places no shared one), its keys and values
    /// in bf16 rings (the 12-bit pages' attention adds no bias); at the lossy levels a save holds each routed expert's rows cut from the stacks and put
    /// back from their halves, a pack an expert, its dense MLPs' gate and up so too, the experts every token takes kept stacked as released; its towers
    /// and draft layers are not read.
    /// Granite Swash with experts is one (`granitemoe_swa`): the dense layout's attention and multipliers, softmax-routed experts stacked a layer as
    /// stored, read an expert's rows at a time, beside a shared MLP whose gate's and up's rows are one stored matrix, read whole as the shared expert's
    /// first product. At the lossy levels a save holds its experts a pack an expert, each expert's rows cut from the stacks (`pack::walk`, read back as
    /// `Described::as_saved` names them).
    /// Alpamayo 2 is one, by its policy's model type (`alpamayo2_edge`, `alpamayo2_edge_robotics`, `alpamayo2_super`), the text model of its vision-language model alone: Edge's
    /// Cosmos3-Edge's (relu(x)^2 with no gate), Super's Qwen3-VL's (Qwen3's layers with their q and k norms), each M-RoPE the plain rotary at a text
    /// token's one position. Edge's vision tower is Cosmos3-Edge's, Super's Qwen3-VL's with its deepstack mergers: they read images. The action expert of each is
    /// left by name: they write no trajectory but as tokens.
    /// Granite, dense, is one (`granite`: Granite 4.2): Llama's layers with Granite's four multipliers (the embedding's, each part's output's, the scores'
    /// and a divisor of the logits); and by their wrappers' model types the text models of Granite Speech (`granite_speech`), Granite Docling
    /// (`granite_docling`) and Granite Vision (`granite4_vision`), that layout under their releases' names. The speech encoder, its projector and
    /// Docling's draft layers are left by name: Granite Speech reads no audio. Granite Docling's tower of a page's tiles, its connector's two routes and its
    /// router, and Granite Vision's tower of tiles and its window projectors are read (`kinds::TowerDesc`): they read images.
    /// Ergo is one (`ergo`): sliding and full attention of one stored q, k and v matrix (heads cut from its rows), each part between two norms and added by
    /// a gate a channel with no floor; a dense MLP of relu(x)^2 then relu(x)^2 experts, each one's output normed by its own weight, beside a shared expert
    /// normed so, which the lowering runs as its own operations. Its router, its shared expert and each expert's matrices are stored [in, out] and read
    /// turned; its embedding and norms, fp32 as released, are held as bf16 (the residual the executor holds rounds a row of the embedding alike). At the
    /// lossy levels a save holds its experts a pack an expert, each expert's matrix cut from the stacks and turned, their second matrices in the block
    /// layout (each expert's output normed by its own weight reads them so), its embedding rounded to bf16 once into its pack. Its MXFP8 release's experts,
    /// FP8 (E4M3) stacked a layer [experts, out, in] with a byte's power-of-two scale a run of 32 of a row, are decoded to bf16 an expert at a time as the
    /// loader and the packer read them, each weight the release's own value (`dynamic::experts::Stacked`, glyd-gpu's save); its MXFP4 release's, 4-bit
    /// codes (E2M1) two a byte stacked the same way with the same scales, are decoded so too. The release is 2.2 TB of bf16, which no one GPU holds.
    /// Unlimited OCR is one, by its wrapper's model type (`unlimited_ocr`), its text model alone: plain attention over a window that keeps the prompt (a
    /// token the model writes attends to the whole prompt and to its last positions: the attention over the whole context reading a mask a row, written
    /// from the row's position and its sequence's prompt length, which the scheduler tells the step), a dense MLP in the first layer and softmax-routed
    /// experts beside shared ones in the others. Such a model's passes run eager (no graph holds a prompt's length), its keys and values in bf16 rings,
    /// on one GPU with no draft model. Its two vision encoders, one after the other, and its projector are read (`describe::unlimited_ocr_tower`): it reads
    /// images, each as crops and an overview laid out as lines. Its second release (`unlimited-ocr`) runs the same way with DASH sparse attention in every layer: a router that reads, beside the last positions, the best blocks
    /// of the prompt's keys by the 1.5-entmax of their summaries' scores, each with a bias of its log prior (`dynamic::picked::IdxDash`, and the
    /// attention over the pick's masks and biases); its images are pages, each behind a marker of its own, by which its tokens turn and its router picks
    /// (`vision::walk`). Step5 (`step5_vl`, or its text model `step5` alone) runs with its full layers' sparse
    /// attention: their indexer over closed regions keeps, a key-value head, the best regions by their summaries' scores and the query's own
    /// (`dynamic::picked::IdxRegions`), and the attention reads the masks of them. The release's routed experts, stacks in FP8 with an fp32 scale a block of each expert's matrix, are held as
    /// released at penguin (`dynamic::experts::F8`), and a block level of them is refused in words
    /// (`dynamic::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY`). Its vision encoder and its projector are read (`describe::step5_tower`): it reads images. Its
    /// draft layers are left by name.
    Layers,
    /// ERNIE 5.5 (`ernie5_5_moe`: compressed and latent attention layers on four residual streams, a dense MLP then experts in a latent of their own
    /// projections with a learned scale an expert; bf16 as released): penguin on the dynamic route (src/dynamic/ernie.rs `stage`), on one GPU or its
    /// layers cut over several, every expert of a stage on its GPU: no form of the expert cache holds the latent block's bf16 experts yet, and the
    /// loader refuses a caching in words. Its DSpark drafter (`model.mtp.`, its targets read after their layers) is described and not loaded: the model
    /// runs without it, and drafting with it is refused by name (`dynamic::lower::draft_head`, `dynamic::head::tap`). The packer saves no level of it: its
    /// penguin is the release's own files, read as stored.
    Ernie,
    /// Hunyuan (Hy4 Flash, `hy_v4_flash`: the latent attention with a sink a head over its indexer of groups' picks or a window, on four residual streams
    /// that do not mix, a dense MLP then experts in a latent of their own projections, the n-gram memory before four of its layers; bf16 as released):
    /// penguin on the dynamic route (src/dynamic/hunyuan.rs `stage`), on one GPU or its layers cut over several, every expert of a stage on its GPU, the
    /// n-gram memory's tables on the host (`dynamic::tables`: the checkpoint's files mapped, their rows read as a pass asks). Its loader takes a caching
    /// of its experts, which no GPU has run: the row keeps none in the computer's memory. Its drafter (`dfly_*`, `model.dfly_layers.`) and its vision
    /// tower (`vit.`) are left by name. The packer saves no level of it: no save holds an n-gram memory (`pack::walk`).
    Hunyuan,
    /// LongCat-Flash (`LongcatFlashForCausalLM`, whose configs name no model type: each layer two latent attentions and two gated MLPs, then experts on
    /// the first MLP's normed input added last, among them experts that are the identity; bf16 as released, its routers fp32): penguin on the dynamic
    /// route by its description (the latent attention with plain residuals: src/dynamic/glm.rs `stage_plain`, a layer its five blocks), on one GPU or its
    /// layers cut over several, every expert of a stage on its GPU: the expert cache does not place an identity expert (`moe::MoeLayer::with_cache`). Its
    /// draft layer (`model.mtp.`) is left by name. Flash-Lite (`LongcatFlashNgramForCausalLM`) is this family too: the same layers after its hashed n-gram embedding averaged
    /// with the word embedding, the tables on the host and their rows gathered there a pass (`dynamic::tables`), on the first stage. Flash-Lite-Sparse is not:
    /// no reader computes its indexer.
    LongCat,
}

/// One family's row.
#[derive(Debug)]
pub struct Support {
    pub family: Family,
    pub name: &'static str,
    /// The levels `run` takes this family at, in every build.
    pub levels: &'static [&'static str],
    /// The hummingbird level comes as a pre-packed download or directory only (its experts' codes are made apart).
    pub hummingbird_packed_only: bool,
    /// The context `run` takes where none is asked: Some(n), n tokens (less where the model's own limit is lower);
    /// None: the most that fits, to `LOSSY_CTX`.
    pub default_ctx: Option<usize>,
    /// The most context this path runs, besides the model's own limit.
    pub max_ctx: Option<usize>,
    /// The levels at which the weights may be split over the GPUs of one machine.
    pub split_levels: &'static [&'static str],
    /// The levels at which a mixture of experts may keep its experts in the computer's memory.
    pub experts_in_ram_levels: &'static [&'static str],
    /// The family's own multi-token-prediction head drafts on the executor (src/dynamic/head.rs, Qwen3.8-Flash-Next's): a decode step makes more than one token. The
    /// planner counts that gain; the served paths do not draft with the head yet (its verify pass takes experts held whole on the GPU).
    pub drafts: bool,
    /// How the planner sizes the family's path and what its loader takes (src/plan.rs `sizing`).
    pub route: Route,
    /// How `glyd-engine pack` saves the family (src/pack.rs `plan`, made from the model's description), at the levels it runs (`levels`; another is refused:
    /// `pack_refusal`); None: it saves no level of it.
    pub saves: Option<Saves>,
    /// What the one-GPU route's lossy levels take of it besides its model's description: the rows sized on one GPU (`Sizing::OneGpu`) have one, no other.
    pub lossy: Option<Lossy>,
}

/// What the one-GPU route's lossy levels take of a row besides the model's description, from which src/plan.rs `sizing::level_of` reads the rest (its weights by
/// kind at the level, its sequences' rings and states, its experts, its longest context): every field a row's, no branch on a family there.
#[derive(Clone, Copy, Debug)]
pub struct Lossy {
    /// The engine its plans name (`LoadPlan::kind`). What loads a plan is the loader of the model's description's layer kinds (src/dynamic/split.rs
    /// `one_gpu`, src/cli.rs `open_lossy`), which is this engine's for every model of the row (`the_one_gpu_loader_is_chosen_by_the_descriptions_kinds`).
    pub kind: crate::plan::Kind,
    /// The prompt chunk its engine runs (`LoadPlan::chunk`; a drafted round's k + 1 rows fit in it), and the page its contexts are cut to, in tokens.
    pub chunk: usize,
    pub page: usize,
    /// The GPU bytes kept for a draft model of its own, loaded beside it where one is found or comes with the download (src/cli.rs `draft_dir`, src/levels.rs
    /// `draft_repo`); 0: it drafts with none.
    pub draft: u64,
    /// The layout its loader packs a matrix in at a level (the matrix by its save's key, `Pack35::key`), where it is not always the level's (None): src/nemotron.rs
    /// `pack_layout`, the Nemotron-H layout's loader holding its matrices besides the routed experts at six bits at wren.
    pub pack: Option<fn(Layout, &str) -> Layout>,
    /// Its config read as its family's reader reads it before a plan is made: the reader's words where the engine does not run the model (Ok where the
    /// description and its lowering are the whole reading: `described`).
    pub reads: fn(&ModelConfig, Option<&str>) -> crate::ffi::Result<()>,
    /// Whether its loader holds a model's experts lossless at penguin (the dense engine's, src/dynamic/dense.rs): every one on the GPU, or where the GPU does
    /// not hold them all, in the expert cache, each stack's tiered pack cut per expert, every one in the computer's memory and copied to a place as it is read
    /// (src/dynamic/experts.rs `held`); the planner then sizes them at that level. Elsewhere experts are held at the block levels on this route.
    pub lossless_experts: bool,
}

/// A config the description and its lowering read whole (they refuse in words what the engine does not run).
fn described(_: &ModelConfig, _: Option<&str>) -> crate::ffi::Result<()> {
    Ok(())
}

/// The Nemotron-H layout's reader (src/nemotron.rs `ConfigNemotronH::of`: a convolution without its bias, ...).
fn nemotron_reads(c: &ModelConfig, generation: Option<&str>) -> crate::ffi::Result<()> {
    crate::nemotron::ConfigNemotronH::of(c, "config.json", generation).map(drop)
}

/// Qwen4's reader, its loader's (src/qwen4x.rs `ConfigQx::of`: one n-gram embedding at most, the gate's activation, the rotary).
fn qwen4_reads(c: &ModelConfig, generation: Option<&str>) -> crate::ffi::Result<()> {
    crate::qwen4x::ConfigQx::of(c, "config.json", generation).map(drop)
}

/// Gemma 4's reader (src/gemma4.rs `ConfigG4::of`: the heads it runs, the kinds it does not yet).
fn gemma4_reads(c: &ModelConfig, generation: Option<&str>) -> crate::ffi::Result<()> {
    crate::gemma4::ConfigG4::of(c, generation, false).map(drop)
}

/// How `glyd-engine pack` saves a family at a lossy level (and at penguin where it says so): one plan for every family, made from the model's description
/// (src/pack.rs `plan`). The plain form: each layer's matrices packed in the order its weight map names them, every pack before every tensor kept, a
/// tensor the checkpoint holds as F32 cast to bf16 (but a router's choice bias, F32 in every save: src/pack.rs `kept_wide`), a layer's matrices the library does not pack kept beside their own block's tensors, every matrix in the
/// level's layout but the routed experts' second matrices where their activation is relu squared (the row layout, src/moe_rows.rs). Where a family's
/// published saves differ from that, its row says how: they are read back by those bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Saves {
    /// penguin too: a glyd-v7 directory of the lossless layout, which the executor reads as saved (else the lossy levels alone).
    pub penguin: bool,
    /// Each layer's packs then its tensors kept, layer by layer (glyd/gemma-4-*).
    pub by_layer: bool,
    /// A tensor the checkpoint holds as F32 saved as F32, not cast to bf16.
    pub f32_kept: bool,
    /// A layer's matrices the library does not pack kept after the tensors of all its blocks, not each after its own block's.
    pub parts_last: bool,
    /// The layout of every matrix but the routed experts' at wren and hummingbird (Nemotron 3: six-bit codes, its routed experts alone at the level's).
    pub rest_at_wren: Option<crate::weights::Layout>,
    /// The model's draft head of the joined form too, where the release holds one (`Described::joined_head`): its matrices packed as the model's are at the
    /// level, after the model's, and its small tensors after the model's. The loader reads it where a run drafts with it, and a save made before, which holds
    /// none, as a model without one.
    pub heads: bool,
    /// The lossless saves no level's plan covers too (src/pack.rs `plain_plan`: the tiered layout where penguin is not a glyd-v7 save, the 12-bit and the
    /// compact layouts), made from the description, where its loader reads them as its source (the dense loader's: `pack::tests::
    /// a_dense_loaders_save_loads_as_its_source`); else they are refused.
    pub plain: bool,
}

/// The plain form (`Saves`).
const SAVED: Saves = Saves { penguin: false, by_layer: false, f32_kept: false, parts_last: false, rest_at_wren: None, heads: false, plain: false };

/// What a family's loader takes, as the planner reads it: every branch of `plan::sizing` that differs between families reads a field here, so a
/// family of the same layer kinds is a row, not an edit there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub sizing: Sizing,
    /// The loader holds bf16 matrices in penguin's 12-bit layout where that fits and reads faster (else tiered alone).
    pub bf16_twelve: bool,
    pub across: Across,
    pub expert_cache: ExpertCache,
    pub ram_linears: RamLinears,
    /// Its loader of a model on one GPU keeps a dense model's last layers' matrices in the computer's memory, each copied to the GPU before it runs
    /// (src/dense_ram.rs: a caching of those layers alone, `HbCaching::dense_only`), at every level it loads on one GPU: the ladder's step for a dense
    /// model its GPU does not hold (`plan::sizing::dense_in_ram`).
    pub dense_in_ram: bool,
    /// Its penguin is planned and loaded as its lossy levels are, on the one-GPU route (`plan::sizing::lossy_plan_over`): on one GPU by its loader, and in
    /// stages over several (`lossy_stages`) at the levels its row cuts (`Support::split_levels`) where one GPU does not hold it; not the dynamic route's
    /// penguin (`size_local_dynamic`), which a row that cuts its penguin otherwise takes.
    pub penguin_one_gpu: bool,
}

/// Which sizing `plan::sizing::size` gives a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sizing {
    /// No path of `run` loads it yet: the planner's estimate stands.
    Estimate,
    /// The dense kind on the executor, on one GPU at every level (`dense_fit`).
    Dense,
    /// One GPU at the lossy levels (`lossy_plan`), and the dynamic route at a level its layers split at (`Support::split_levels`).
    OneGpu,
    /// The dynamic route at every level, over one GPU or several (`size_dynamic`).
    Dynamic,
}

/// Whether a family's layers run across the GPUs of one machine, each GPU a slice of every matrix (src/dynamic/tp.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Across {
    No,
    /// Where a development build asks for it (GLYD_TP=1).
    Asked,
    /// And where nothing is asked, on HBM GPUs that reach each other directly.
    Default,
}

/// The cache of experts a family's loader keeps on the GPUs where they do not hold every expert, by what sizes a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertCache {
    None,
    /// An expert as the loader packs it, in the layouts of these tags (glyd_gpu::pack's), each place the largest of its bytes in them (the layout its scales
    /// allow is the load's), from the Moe kind's shape in the model's description and the experts as it records them released (src/plan.rs `packed_experts`).
    Packed(&'static [u32]),
    /// An expert's bytes as released, each the same (`release_experts`: src/plan.rs).
    Release,
    /// A codes pack of the experts beside the release's weights at the hummingbird level (src/cb_pack.rs, src/moe_cb.rs): places of the pack's largest expert
    /// a layer, every expert the pack's bytes in the computer's memory, its files mapped (`codes_plan`).
    Codes,
}

/// The linears of a layer a loader can keep in the computer's memory (src/dense_ram.rs), copied to the GPU before the layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamLinears {
    None,
    /// Every matrix the executor's loader packs for a layer's own products (src/dynamic/mod.rs `Placing::ram` keeps each of them there): the attention's
    /// projections (a delta attention's or a latent one's: not a latent attention's kv_b nor its indexer's, small tensors it holds as saved), a dense MLP's
    /// three, and the experts' latent projections where they are the layer's products (a block of experts keeps its own matrices on the GPU).
    Products,
}

/// A family on one GPU with nothing kept off it: what the other rows differ from.
const ONE_GPU: Route = Route {
    sizing: Sizing::OneGpu,
    bf16_twelve: false,
    across: Across::No,
    expert_cache: ExpertCache::None,
    ram_linears: RamLinears::None,
    dense_in_ram: false,
    penguin_one_gpu: false,
};

/// The most context the lossy paths take where none is asked (one constant: the planner's, src/plan.rs).
pub use crate::plan::LOSSY_CTX;
/// The context the plain dense kind's path and the dynamic engine take where none is asked (src/plan.rs `sizing::CTX_WANT`, `sizing::size_dynamic`).
pub const DEFAULT_CTX: usize = 8192;

/// Lossless, or a block level of every weight.
const PENGUIN_LOSSY: &[&str] = &["penguin", "kestrel", "linnet", "wren"];
/// Every level: lossless, the block levels, and hummingbird.
const PENGUIN_LOSSY_HB: &[&str] = &["penguin", "kestrel", "linnet", "wren", "hummingbird"];
const NONE: &[&str] = &[];
const PENGUIN: &[&str] = &["penguin"];
/// Lossless, or the routed experts at hummingbird's bits (a directory `glyd-engine pack --layout hummingbird --usage` makes: src/hb_pack.rs).
const PENGUIN_HB: &[&str] = &["penguin", "hummingbird"];
const HB: &[&str] = &["hummingbird"];
/// A loader's own pack of an expert released in four-bit floats with their scales (MXFP4): the FP4 layout with its scales packed where they allow (FP4R),
/// else as released (src/dynamic/experts.rs `pack_into_host`).
const FP4_PACKS: &[u32] = &[glyd_gpu::pack::FP4R_TAG, glyd_gpu::pack::FP4_TAG];

pub static TABLE: [Support; 18] = [
    Support {
        family: Family::Qwen3,
        name: "plain dense",
        levels: PENGUIN_LOSSY,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: NONE,
        experts_in_ram_levels: NONE,
        drafts: false,
        // (its loader keeps the last layers' matrices in the computer's memory where the GPU does not hold the model: src/dynamic/dense.rs `load_cached`)
        route: Route { sizing: Sizing::Dense, dense_in_ram: true, ..ONE_GPU },
        saves: Some(Saves { penguin: true, plain: true, ..SAVED }),
        lossy: None,
    },
    Support {
        family: Family::Qwen35,
        name: "Qwen3.5",
        levels: PENGUIN_LOSSY,
        hummingbird_packed_only: false,
        default_ctx: None,
        max_ctx: None,
        // (its loader loads a stage of its layers at every level: src/dynamic/qwen35.rs `stage`)
        split_levels: PENGUIN_LOSSY,
        // (the layout with experts: at penguin, where its GPUs do not hold them)
        experts_in_ram_levels: PENGUIN,
        drafts: false,
        // (the dense layout's loader keeps its last layers' matrices in the computer's memory: src/dynamic/qwen35.rs `stage`)
        // (every layer across GPUs where a development build asks for it, GLYD_TP=1: its loader slices its matrices; held on small random models, each reply
        // the one-GPU reply, its logits not to the bit)
        route: Route { bf16_twelve: true, expert_cache: ExpertCache::Release, dense_in_ram: true, across: Across::Asked, ..ONE_GPU },
        saves: Some(Saves { heads: true, ..SAVED }),
        lossy: Some(Lossy { kind: Kind::Qwen35, chunk: LOSSY_CHUNK, page: 1, draft: 0, pack: None, reads: described, lossless_experts: false }),
    },
    Support {
        family: Family::NemotronH,
        name: "Nemotron-H",
        levels: &["penguin", "kestrel", "linnet", "wren", "hummingbird"],
        hummingbird_packed_only: true,
        default_ctx: None,
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: &["kestrel", "linnet", "wren", "hummingbird"],
        drafts: false,
        route: ONE_GPU,
        saves: Some(Saves { rest_at_wren: Some(crate::weights::Layout::Int6), heads: true, ..SAVED }),
        lossy: Some(Lossy {
            kind: Kind::NemotronH,
            chunk: LOSSY_CHUNK,
            page: 1,
            draft: 0,
            pack: Some(crate::nemotron::pack_layout),
            reads: nemotron_reads,
            lossless_experts: false,
        }),
    },
    Support {
        family: Family::Gemma4,
        name: "Gemma 4",
        levels: PENGUIN_LOSSY,
        hummingbird_packed_only: false,
        default_ctx: None,
        max_ctx: None,
        split_levels: NONE,
        experts_in_ram_levels: NONE,
        drafts: false,
        route: ONE_GPU,
        saves: Some(Saves { penguin: true, by_layer: true, ..SAVED }),
        lossy: Some(Lossy {
            kind: Kind::Gemma4,
            chunk: GEMMA_CHUNK,
            page: 16,
            draft: GEMMA_DRAFT_BYTES,
            pack: None,
            reads: gemma4_reads,
            lossless_experts: false,
        }),
    },
    Support {
        family: Family::Kimi,
        name: "Kimi-K3",
        levels: PENGUIN_HB,
        hummingbird_packed_only: true,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN_HB,
        experts_in_ram_levels: PENGUIN_HB,
        drafts: false,
        route: Route {
            sizing: Sizing::Dynamic,
            bf16_twelve: true,
            across: Across::Default,
            expert_cache: ExpertCache::Packed(FP4_PACKS),
            ram_linears: RamLinears::Products,
            dense_in_ram: false,
            penguin_one_gpu: false,
        },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::Glm,
        name: "GLM-5.3-Flash",
        levels: PENGUIN_HB,
        hummingbird_packed_only: true,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN_HB,
        experts_in_ram_levels: PENGUIN_HB,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, across: Across::Asked, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: Some(Saves { f32_kept: true, parts_last: true, ..SAVED }),
        lossy: None,
    },
    Support {
        family: Family::GlmDsa,
        name: "GLM-5.3",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: PENGUIN,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::MistralLarge,
        name: "Mistral Large",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: PENGUIN,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::Ling,
        name: "Ling",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: PENGUIN,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::DeepSeekV4,
        name: "DeepSeek-V4",
        levels: PENGUIN_HB,
        hummingbird_packed_only: true,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN_HB,
        experts_in_ram_levels: PENGUIN_HB,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, across: Across::Default, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::DeepSeekV41,
        name: "DeepSeek-V4.1",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: PENGUIN,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, expert_cache: ExpertCache::Release, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::Muse,
        name: "Muse Spark",
        levels: PENGUIN_HB,
        hummingbird_packed_only: true,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN_HB,
        experts_in_ram_levels: PENGUIN_HB,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, across: Across::Asked, expert_cache: ExpertCache::Release, ram_linears: RamLinears::Products, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::FlashNext,
        name: "Qwen3.8-Flash-Next",
        levels: PENGUIN_HB,
        hummingbird_packed_only: true,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        split_levels: PENGUIN,
        experts_in_ram_levels: HB,
        drafts: true,
        route: Route { sizing: Sizing::Dynamic, expert_cache: ExpertCache::Codes, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::Qwen4,
        name: "Qwen4",
        levels: PENGUIN_LOSSY_HB,
        // (its hummingbird directory made by the first run at that level: `hummingbird_made_here`)
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        // (penguin's layers cut over the GPUs as the dynamic route cuts them: src/dynamic/qwen4x.rs `stage`, every expert on the GPUs; a hummingbird
        // directory's on the same route, `load_stage_hb`)
        split_levels: PENGUIN_HB,
        // (a lossy level on one GPU that does not hold its experts: the one-GPU route's expert cache, src/dynamic/qwen4x.rs `stage_held`; a hummingbird
        // directory's experts in the dynamic route's, src/hbg_store.rs)
        experts_in_ram_levels: &["kestrel", "linnet", "wren", "hummingbird"],
        drafts: false,
        route: ONE_GPU,
        saves: None,
        lossy: Some(Lossy { kind: Kind::Qwen35, chunk: LOSSY_CHUNK, page: 1, draft: 0, pack: None, reads: qwen4_reads, lossless_experts: false }),
    },
    Support {
        family: Family::Layers,
        name: "described layers",
        // (hummingbird: a dense model's products at 2 and 3 bits, or a model with experts' routed experts, made by its first run at that level:
        // `hummingbird_dense`)
        levels: PENGUIN_LOSSY_HB,
        hummingbird_packed_only: false,
        default_ctx: None,
        max_ctx: None,
        // (a model's layers without experts in stages over several GPUs where one does not hold it, at every level but hummingbird: the dense lowering loads a
        // stage of its layers (src/dynamic/dense.rs `load_part`), and the stages give the one-GPU run's bits at each of these levels (`splitcheck CASE --level L
        // --users 4` of its cases); a model with experts where the stages hold every expert on the GPUs (`Support::stages_cache_experts`))
        split_levels: PENGUIN_LOSSY,
        // (the dense loader's expert cache, where its GPU does not hold every expert: lossless at penguin, at the level's layout below it, a hummingbird
        // directory's codes at hummingbird, those the computer's memory does not hold read from its expert files)
        experts_in_ram_levels: PENGUIN_LOSSY_HB,
        drafts: false,
        // (the dense loader's, which keeps a dense model's last layers' matrices in the computer's memory: src/dynamic/dense.rs `load_cached`)
        // (its penguin the one-GPU route's, as before its layers were cut: its plan on one GPU is the same)
        route: Route { dense_in_ram: true, penguin_one_gpu: true, ..ONE_GPU },
        saves: Some(Saves { plain: true, ..SAVED }),
        // (nothing of its own: the description and the dense lowering are the whole reading, the dense loader the engine)
        lossy: Some(Lossy { kind: Kind::Qwen3, chunk: LOSSY_CHUNK, page: 1, draft: 0, pack: None, reads: described, lossless_experts: true }),
    },
    Support {
        family: Family::Ernie,
        name: "ERNIE 5.5",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        // (its loader loads a stage of its layers: src/dynamic/ernie.rs `stage`, the streams handed over between stages)
        split_levels: PENGUIN,
        // (none: its loader refuses the expert cache in words)
        experts_in_ram_levels: NONE,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::Hunyuan,
        name: "Hunyuan",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        // (its loader loads a stage of its layers: src/dynamic/hunyuan.rs `stage`; every stage has the tokens' ids its n-gram memory reads)
        split_levels: PENGUIN,
        // (none: no GPU has run its loader's caching of its experts)
        experts_in_ram_levels: NONE,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
    Support {
        family: Family::LongCat,
        name: "LongCat-Flash",
        levels: PENGUIN,
        hummingbird_packed_only: false,
        default_ctx: Some(DEFAULT_CTX),
        max_ctx: None,
        // (its loader loads a stage of its layers: src/dynamic/glm.rs `stage_plain`, a layer its five blocks, the shortcut's normed input inside it)
        split_levels: PENGUIN,
        // (none: the expert cache does not place its identity experts)
        experts_in_ram_levels: NONE,
        drafts: false,
        route: Route { sizing: Sizing::Dynamic, ..ONE_GPU },
        saves: None,
        lossy: None,
    },
];

/// The row of `family`.
pub fn row(family: Family) -> &'static Support {
    TABLE.iter().find(|s| s.family == family).expect("every family has a row")
}

/// Whether a family's GGUF files load (#557), each family as README.md's table names it: the GGUF architectures the engine reads for it (each a row
/// of `gguf_arch::ROWS`) and those it refuses by name (`gguf_arch::REFUSED`, each refusal with its reason). A family with neither has no GGUF form the
/// engine maps: a file of it is refused as an architecture of no family. The guide shows the column (docs/guide/src/first-run.md, `gguf_table`).
#[derive(Clone, Copy, Debug)]
pub struct GgufForms {
    pub family: &'static str,
    pub reads: &'static [&'static str],
    pub refused: &'static [&'static str],
}

const fn gguf(family: &'static str, reads: &'static [&'static str], refused: &'static [&'static str]) -> GgufForms {
    GgufForms { family, reads, refused }
}

/// The GGUF column, in README.md's order.
pub static GGUF: [GgufForms; 40] = [
    gguf("Gemma", &["gemma4", "gemma-embedding2"], &[]),
    gguf("Qwen", &["qwen3", "qwen35", "qwen35moe", "qwen4exp"], &[]),
    gguf("Llama", &["llama"], &[]),
    gguf("Mistral", &["llama", "mistral-large4"], &[]),
    gguf("Nemotron", &["nemotron_h_moe", "mistral3"], &["nemotron_h"]),
    gguf("Kimi", &[], &["kimi-k3", "kimi-k31"]),
    gguf("GLM", &["glm-dsa", "glm5-next"], &[]),
    gguf("DeepSeek", &[], &["deepseek4", "deepseek41"]),
    gguf("Muse", &["muse-glimmer"], &["muse-spark"]),
    gguf("Domyn Edge", &["domynedge"], &[]),
    gguf("Granite", &["granite", "granite_swa"], &[]),
    gguf("Mellum", &["mellum"], &[]),
    gguf("Aion", &["aion"], &[]),
    gguf("LFM", &["lfm3"], &[]),
    gguf("MiMo", &[], &["mimo2"]),
    gguf("MiniMax", &["minimax-m3"], &[]),
    gguf("ERNIE", &["ernie5_5"], &[]),
    gguf("Hunyuan", &["hy_v4", "hyv4"], &["hy_v4_flash"]),
    gguf("Ling", &["bailingmoe3"], &[]),
    gguf("Flint", &["flint"], &[]),
    gguf("Cosmos", &[], &[]),
    gguf("Cohere", &["cohere2moe"], &[]),
    gguf("Bienenelfe", &["kolibri1", "bienenelfe1"], &[]),
    gguf("Beam", &["beam"], &[]),
    gguf("A.X", &["axk2"], &[]),
    gguf("AliceAI", &["alice_ai"], &["aliceai"]),
    gguf("Ricursive", &["ricursive"], &[]),
    gguf("Nanbeige", &["nanbeige"], &[]),
    gguf("Dory", &["dory"], &[]),
    gguf("LongCat", &[], &[]),
    gguf("Inkling", &["inkling2", "inkling2_loop"], &[]),
    gguf("dots", &[], &["dots3note"]),
    gguf("MiniCPM", &[], &["minicpm5_moe"]),
    gguf("Alpamayo", &[], &[]),
    gguf("Ergo", &["ergo"], &[]),
    gguf("Intern", &[], &[]),
    gguf("Unlimited OCR", &[], &[]),
    gguf("Step", &[], &[]),
    gguf("Apertus", &["apertus"], &[]),
    gguf("ModernBERT", &["modern-bert"], &[]),
];

impl GgufForms {
    /// The column's words for the family: the architectures read, those refused, or none mapped; a form read as the converter merged it
    /// (`gguf_arch::Row::merged`) said so.
    pub fn says(&self) -> String {
        let list = |a: &[&str]| a.iter().map(|x| format!("`{x}`")).collect::<Vec<_>>().join(", ");
        let merged = self.reads.iter().any(|a| crate::gguf_arch::row(a).is_ok_and(|r| !r.merged.is_empty()));
        let read = if merged { "read, as the converter's merged form (not the release's weights)" } else { "read" };
        match (self.reads, self.refused) {
            ([], []) => "no GGUF form mapped".to_string(),
            (r, []) => format!("{read}: {}", list(r)),
            ([], f) => format!("refused: {}", list(f)),
            (r, f) => format!("{read}: {}; refused: {}", list(r), list(f)),
        }
    }
}

/// The GGUF column as the guide's table: a family a line, what of its GGUF files loads.
pub fn gguf_table() -> String {
    let mut t = String::from("| Family | GGUF architectures |\n| :--- | :--- |\n");
    for g in &GGUF {
        t.push_str(&format!("| {} | {} |\n", g.family, g.says()));
    }
    t
}

/// Whether a family's MLX checkpoints load (#1090): the Hub's MLX conversions (mlx-lm's and mlx-vlm's, `quantized::mlx_layout` reads them under the
/// release's names), each family as README.md's table names it. A state is held by the files that show it: the recorded headers of its MLX releases
/// (tests/fixtures/headers, each decoded to what the family's description reads by `quantized`'s tests). The guide shows the column
/// (docs/guide/src/first-run.md, `mlx_table`).
#[derive(Clone, Copy, Debug)]
pub enum MlxState {
    /// Run on Apple hardware: the CPU backend's logits of the checkpoint against MLX's own of the same checkpoint (`quantized`'s
    /// `an_mlx_checkpoint_is_mlxs_logits`); the recorded headers of its releases.
    Runs(&'static [&'static str]),
    /// Run on a Mac's GPU from the checkpoint's own codes, no 16-bit copy made (`quantized::Native`): the Metal backend's logits against MLX's own of the
    /// same checkpoint, MLX's arithmetic in 32 bits (the same check, GLYD_MLX_METAL); the recorded headers of its releases, or of their like.
    Native(&'static [&'static str]),
    /// Both: its text models from their own codes, and on the CPU backend.
    RunsNative(&'static [&'static str]),
    /// The recorded headers of its MLX releases decode to what its description reads; not run.
    Decodes(&'static [&'static str]),
    /// Its MLX releases are refused, and why.
    Refused(&'static str),
    /// No MLX release of it checked.
    NotChecked,
}

#[derive(Clone, Copy, Debug)]
pub struct MlxForms {
    pub family: &'static str,
    pub state: MlxState,
}

const fn mlx(family: &'static str, state: MlxState) -> MlxForms {
    MlxForms { family, state }
}

/// The MLX column, in README.md's order.
pub static MLX: [MlxForms; 40] = {
    use MlxState::*;
    [
        mlx("Gemma", NotChecked),
        mlx("Qwen", NotChecked),
        mlx("Llama", NotChecked),
        mlx("Mistral", NotChecked),
        mlx("Nemotron", NotChecked),
        mlx("Kimi", NotChecked),
        mlx("GLM", Decodes(&["GLM-5.3-Flash-4bit"])),
        mlx("DeepSeek", NotChecked),
        mlx("Muse", NotChecked),
        mlx("Domyn Edge", NotChecked),
        mlx("Granite", Native(&["granite-4.2-3b-MLX-w4e8"])),
        mlx("Mellum", Native(&["Mellum2.1-12B-A2.5B-Thinking-6bit"])),
        mlx("Aion", NotChecked),
        mlx("LFM", Decodes(&["LFM3-1.7B-OptiQ-4bit"])),
        mlx("MiMo", NotChecked),
        mlx("MiniMax", NotChecked),
        mlx("ERNIE", NotChecked),
        mlx("Hunyuan", NotChecked),
        mlx("Ling", NotChecked),
        mlx("Flint", NotChecked),
        mlx("Cosmos", NotChecked),
        mlx("Cohere", NotChecked),
        mlx("Bienenelfe", NotChecked),
        mlx("Beam", NotChecked),
        mlx("A.X", NotChecked),
        mlx("AliceAI", NotChecked),
        mlx("Ricursive", NotChecked),
        mlx("Nanbeige", Native(&["Nanbeige4.3-3B-oQ8e"])),
        mlx("Dory", Refused("its MLX conversion joins the attention's four products and the MLP's two into one matrix each, which are not split back yet")),
        mlx("LongCat", NotChecked),
        mlx("Inkling", Refused("its MLX conversions store the stacked experts without biases, which is not MLX's affine mode")),
        mlx("dots", NotChecked),
        mlx("MiniCPM", RunsNative(&["MiniCPM5-2B-mlx-4Bit", "MiniCPM-V-4.7-1B-4bit", "MiniCPM-V-4.7-35B-A3B-4bit"])),
        mlx("Alpamayo", NotChecked),
        mlx("Ergo", NotChecked),
        mlx("Intern", NotChecked),
        mlx("Unlimited OCR", NotChecked),
        mlx("Step", NotChecked),
        mlx("Apertus", NotChecked),
        mlx("ModernBERT", NotChecked),
    ]
};

/// The guide's words for a family whose MLX checkpoints ran decoded, and as stored.
const MLX_RUN: &str = "loads; run on an Apple M4, its logits MLX's own within 1.5% of the largest";
const MLX_NATIVE: &str = "runs on a Mac's GPU as stored (an Apple M1 Max and an M4), its logits MLX's own in 32-bit arithmetic within 0.001% of the largest";

impl MlxForms {
    /// The column's words for the family.
    pub fn says(&self) -> String {
        match self.state {
            MlxState::Runs(_) => MLX_RUN.to_string(),
            MlxState::Native(_) => MLX_NATIVE.to_string(),
            MlxState::RunsNative(_) => format!("{MLX_NATIVE}; decoded to 16 bits on the CPU backend, within 1.5% (an Apple M4)"),
            MlxState::Decodes(_) => "its MLX releases decode to what its description reads (not run yet)".to_string(),
            MlxState::Refused(why) => format!("refused: {why}"),
            MlxState::NotChecked => "no MLX release checked".to_string(),
        }
    }
}

/// The MLX column as the guide's table: a family a line, what of its MLX checkpoints loads.
pub fn mlx_table() -> String {
    let mut t = String::from("| Family | MLX checkpoints |\n| :--- | :--- |\n");
    for m in &MLX {
        t.push_str(&format!("| {} | {} |\n", m.family, m.says()));
    }
    t
}

/// The row by the name the table gives it (`Support::name`: "Kimi-K3", "Gemma 4").
pub fn row_named(name: &str) -> Option<&'static Support> {
    TABLE.iter().find(|s| s.name == name)
}

/// The context `row`'s path takes where none is asked (the model's own limit where lower): the table's, else the lossy paths' most.
pub fn default_context(row: &Support, model_max: usize) -> usize {
    row.default_ctx.unwrap_or(LOSSY_CTX).min(model_max)
}

/// The refusal for a context asked for beyond what `row`'s path runs or the model has (`model_max`): the one `fit`, `run`, `serve` and `preflight` all give.
pub fn context_check(name: &str, row: &Support, model_max: usize, asked: Option<usize>) -> Result<(), Refusal> {
    let most = model_max.min(row.max_ctx.unwrap_or(usize::MAX));
    match asked {
        Some(c) if c > most => Err(Refusal::unsupported(
            format!("{name} takes at most {most} tokens of context here, and {c} were asked for"),
            format!("Ask for less: --context {most}"),
        )),
        _ => Ok(()),
    }
}

impl Support {
    /// Whether `run` takes this family at `level` (`model`: the name asked; every build runs a family's levels since v0.34.0, wren
    /// included, which a release build ran on quantization-aware checkpoints alone before).
    pub fn runs_at(&self, level: &str, _model: &str) -> bool {
        self.allows(level)
    }

    /// Whether `level` is one of this family's.
    pub fn allows(&self, level: &str) -> bool {
        self.levels.contains(&level)
    }

    /// The refusal `run` gives this family at `level` where it does not run it there (`check`'s words); `model`: the name asked, `name`: its short name.
    pub fn refusal(&self, model: &str, name: &str, level: &str) -> Option<Refusal> {
        if self.runs_at(level, model) {
            return None;
        }
        let now = self.levels_now(model);
        if now.is_empty() {
            return Some(Refusal::unsupported(
                format!("{name} ({}) does not run with glyd run yet", self.name),
                "Run it with Ibis: ibis/README.md (glyd run takes it with ROADMAP P8)",
            ));
        }
        let fix = match now[0] {
            "penguin" => format!("Run it lossless: glyd run {model}"),
            l => format!("Run it at the {l} level: glyd run {model}:{l}"),
        };
        let list = match now.as_slice() {
            [one] => format!("the {one} level"),
            [rest @ .., last] => format!("the {} and {last} levels", rest.join(", ")),
            [] => unreachable!(),
        };
        Some(Refusal::unsupported(format!("{name} ({}) runs at {list} in this engine, not {level}", self.name), fix))
    }

    /// The refusal of `glyd-engine pack` in `layout` where its level is not one this family runs (`refusal`, `run`'s words): a save no level of it reads. A
    /// layout's level is its name's (`levels::name_of`); the three-bit layout, which is no level, packs where the family runs a block level (its codes are
    /// the block levels' at three bits).
    pub fn pack_refusal(&self, layout: Layout, model: &str, name: &str) -> Option<Refusal> {
        if layout == Layout::Int3 && ["kestrel", "linnet", "wren"].iter().any(|l| self.allows(l)) {
            return None;
        }
        self.refusal(model, name, crate::levels::name_of(layout))
    }

    /// Whether its hummingbird level is the one-GPU route's (src/moe_hb.rs: its experts on a latent the kernels take, every other matrix six-bit, a pre-packed
    /// directory: src/hbpack.rs), not the dynamic route's (src/hb_pack.rs, src/moe_cb.rs): a row of the lossy levels whose hummingbird is not cut over
    /// GPUs as the dynamic route cuts it (Qwen4's is: `hummingbird_dynamic`).
    pub fn hummingbird_one_gpu(&self) -> bool {
        self.lossy.is_some() && self.allows("hummingbird") && !self.hummingbird_dynamic() && !self.hummingbird_dense()
    }

    /// Whether its hummingbird level is the dense loader's, made by the first run at that level from the release (src/store.rs `hummingbird`: the corpus pass
    /// at the first level that loads here, then the pack): a dense model's products at 2 and 3 bits a weight, the rest at kestrel (src/hb_dense.rs; the pass
    /// with its last layers' matrices in the computer's memory where the GPU does not hold it), and a model with experts' routed experts at 2 and 3 bits by
    /// their use, every other matrix lossless (src/hb_pack.rs; the pass with every expert on the GPU or in a level's expert cache; its experts on the GPU or
    /// in the expert cache of the directory, src/hbg_store.rs). A row of the lossy levels on one GPU whose loader keeps a dense model's last layers in the
    /// computer's memory (the dense loader's, `Route::dense_in_ram`) and whose hummingbird is not the dynamic route's.
    pub fn hummingbird_dense(&self) -> bool {
        self.lossy.is_some() && self.route.dense_in_ram && self.allows("hummingbird") && !self.hummingbird_dynamic()
    }

    /// Whether its layers are cut into stages over several GPUs at `level`, where one GPU does not hold the model: a level of its `split_levels`, a model with
    /// experts as one without. A row whose penguin stays the one-GPU route's (`Route::penguin_one_gpu`, the dense lowering's loader) cuts a model with experts
    /// only where the stages hold every expert on the GPUs (`stages_cache_experts`): its stages give the one-GPU run's bits (`splitcheck --users 4` of its
    /// cases at every level), and a stage of it beside an expert cache is not run.
    pub fn cuts_at(&self, level: &str) -> bool {
        self.split_levels.contains(&level)
    }

    /// Whether a model of its row cut into stages may keep its experts in the computer's memory beside them (each stage's places of them in an expert cache):
    /// not where its penguin stays the one-GPU route's (`Route::penguin_one_gpu`), whose loader keeps an expert cache on one GPU alone; there such a model is
    /// cut where the GPUs hold every expert, else it stays on one GPU with its experts in the computer's memory.
    pub fn stages_cache_experts(&self) -> bool {
        !self.route.penguin_one_gpu
    }

    /// Whether its penguin is the dynamic route's (`plan::sizing::size_local_dynamic`): a row sized on one GPU at its lossy levels that cuts its penguin over
    /// GPUs, unless its penguin stays the one-GPU route's (`Route::penguin_one_gpu`).
    pub fn penguin_dynamic(&self) -> bool {
        self.route.sizing == Sizing::OneGpu && self.split_levels.contains(&"penguin") && !self.route.penguin_one_gpu
    }

    /// Whether a row of the lossy levels on one GPU (`Sizing::OneGpu`) runs its hummingbird level on the dynamic route instead: a hummingbird directory of
    /// every family's format (src/hb_pack.rs), sized and loaded as penguin is (`plan::sizing::size`, `dynamic::split::loader`).
    pub fn hummingbird_dynamic(&self) -> bool {
        self.route.sizing == Sizing::OneGpu && self.allows("hummingbird") && self.split_levels.contains(&"hummingbird")
    }

    /// Whether `run`/`serve`/`prepare` of a release at the hummingbird level make its hummingbird directory themselves where none is here (src/store.rs
    /// `hummingbird`: the corpus pass on this machine's GPUs, every expert on them or a block level's expert cache of some places a layer, then the pack),
    /// and `fit` plans the level by that directory before it is made (`plan::sizing::hb_planned`): a row whose hummingbird level is the dynamic route's
    /// directory and whose block levels load on one GPU with their experts in an expert cache (Qwen4's: `hummingbird_dynamic`). The dynamic route's own
    /// rows (Kimi-K3, DeepSeek-V4, GLM-5.3-Flash, Muse Spark) are packed ahead by the two commands of a development build.
    pub fn hummingbird_made_here(&self) -> bool {
        self.hummingbird_dynamic()
    }

    /// The levels this build runs this family at, for `model`.
    pub fn levels_now(&self, model: &str) -> Vec<&'static str> {
        self.levels.iter().copied().filter(|l| self.runs_at(l, model)).collect()
    }
}

/// A config.json's text parsed once, or the refusal `run` gives where a key is of another type than the engine reads it as. `name`: the model's short name, for the words.
pub fn parsed(cfg_text: &str, name: &str) -> Result<ModelConfig, Refusal> {
    ModelConfig::parse(cfg_text).map_err(|e| Refusal::unsupported(format!("{name}: {}", e.msg), ""))
}

/// The family of a config.json, or the refusal `run` gives for it. `name`: the model's short name, for the words.
pub fn family(cfg_text: &str, name: &str) -> Result<Family, Refusal> {
    family_in(&parsed(cfg_text, name)?, name)
}

/// `family` of a config.json parsed once: the family by its names, `runtime::config`'s one rule.
pub fn family_in(c: &ModelConfig, name: &str) -> Result<Family, Refusal> {
    if c.family() == Some(Family::Gemma4) {
        // (the 26B-A4B mixture of experts and the E models are refused whatever the level)
        if let Err(e) = crate::gemma4::ConfigG4::of(c, None, false) {
            if e.msg.contains("not in this engine yet") {
                return Err(Refusal::unsupported(format!("{name}: {}", e.msg), "Run Gemma 4 12B or 31B: glyd run google/gemma-4-12B-it"));
            }
        }
    }
    let arch = c.arch.as_str();
    match c.family() {
        Some(f) => Ok(f),
        None if arch.is_empty() => Err(Refusal::unsupported(
            format!("{name}: its config.json does not say what kind of model it is"),
            "Run a model whose config.json names its architecture, as google/gemma-4-12B-it's does",
        )),
        None => {
            let described = crate::runtime::describe::describe_config(c);
            // (a model the description builder reads, of no family, whose layers hold a part no loader runs: that part, by its name)
            if let Some(part) = described.as_ref().ok().and_then(crate::dynamic::split::not_run) {
                return Err(Refusal::unsupported(format!("{name} is a {arch} model whose layers hold {part}"), crate::machine::ANOTHER_MODEL));
            }
            // (what is missing is said, not a list of what runs: the builder's own refusal where one knows the architecture and refuses it for a part it
            // names (LongCat-Flash-Lite-Sparse's indexer), else that no description of this architecture's layers is written)
            let why = match described {
                Err(e) if !no_builder(&e.msg) => e.msg.strip_prefix(&format!("{arch}: ")).map_or(e.msg.clone(), str::to_string),
                _ => "it has no description of it".to_string(),
            };
            Err(Refusal::unsupported(format!("{name} is a {arch} model, which this engine does not support yet: {why}"), crate::machine::ANOTHER_MODEL))
        }
    }
}

/// Whether a description's refusal is that no builder takes the config's model type (`describe::from_files`' words, and a config that names none).
fn no_builder(refusal: &str) -> bool {
    refusal.contains("has no description builder yet") || refusal.contains("names no model_type")
}

/// The row `run` uses for `cfg_text` at `level`, or its refusal. `model`: the name asked, without its level (`base` in
/// the fix); `name`: its short name.
pub fn check(cfg_text: &str, model: &str, name: &str, level: &str) -> Result<&'static Support, Refusal> {
    check_in(&parsed(cfg_text, name)?, model, name, level)
}

/// `check` of a config.json parsed once.
pub fn check_in(c: &ModelConfig, model: &str, name: &str, level: &str) -> Result<&'static Support, Refusal> {
    let s = row(family_in(c, name)?);
    s.refusal(model, name, level).map_or(Ok(s), Err)
}

/// The refusal `run` gives on `m`'s GPU with the most free memory (the one a run uses), or None where it runs there:
/// the same conditions as `machine::gpu_refusal`, and the vendors this build has no backend for. A machine with no GPU is
/// none: the CPU backend runs there (src/runtime/cpu.rs), and its plan says whether the model fits the computer's memory.
pub fn machine(m: &Machine) -> Option<Refusal> {
    let d = crate::plan::first_most(&m.devices, |d| (d.free, std::cmp::Reverse(d.name.len())))?;
    match d.vendor {
        // (a program with kernels for AMD's GPUs: what it does not run of them the load refuses, by the packages it has and the waves the runtime says)
        Vendor::Amd if crate::backend::makes(Vendor::Amd) => return None,
        Vendor::Amd => {
            return Some(Refusal::unsupported(
                format!("{}: AMD GPUs run in development builds only (GLYD_HIP=1)", d.name),
                "See ROADMAP V1 for AMD in releases; CONTRIBUTING.md builds it",
            ))
        }
        Vendor::Apple => return Some(Refusal::unsupported(format!("{}: Apple GPUs are not supported yet", d.name), "See ROADMAP V3 (Metal through MLX)")),
        Vendor::Nvidia => {}
    }
    if !crate::machine::new_enough(d.cc) {
        let (what, fix) = crate::machine::too_old(&d.name, d.cc);
        return Some(Refusal::unsupported(what, fix));
    }
    if !ARCHS.contains(&m.arch.as_str()) {
        return Some(Refusal::unsupported(
            format!("the engine has not run on a {} computer yet", m.arch),
            format!("It runs on {} computers", ARCHS.join(" and ")),
        ));
    }
    if d.driver < driver_min(d.cc) {
        return Some(Refusal::unsupported(
            format!("the driver supports CUDA {}.{}: the engine's kernels need {}", d.driver / 1000, d.driver % 1000 / 10, driver_need(d.cc)),
            format!("Update the NVIDIA driver to {} or newer (https://www.nvidia.com/drivers)", crate::machine::driver_series(driver_min(d.cc))),
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    /// The GGUF column (`GGUF`) says, for every family README.md's table lists and in its order, what of its GGUF files loads, and agrees with the
    /// reading's table: every architecture a row of `gguf_arch::ROWS` reads is read by a family here, every one `gguf_arch::REFUSED` refuses is refused
    /// by one, and nothing else is named. The guide shows the column as it is.
    #[test]
    fn the_gguf_column_says_for_every_family_what_loads() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
        let (_, after) = readme.split_once("| Family | Levels |").unwrap();
        let listed: Vec<&str> =
            after.lines().skip(2).take_while(|l| l.starts_with('|')).filter_map(|l| l.split('|').nth(1)).map(str::trim).filter(|n| !n.is_empty()).collect();
        assert_eq!(GGUF.iter().map(|g| g.family).collect::<Vec<_>>(), listed, "the GGUF column's families are README.md's, in its order");
        let rows: std::collections::BTreeSet<&str> = crate::gguf_arch::ROWS.iter().flat_map(|r| r.archs.iter().copied()).collect();
        let refused: std::collections::BTreeSet<&str> = crate::gguf_arch::REFUSED.iter().flat_map(|r| r.0.iter().copied()).collect();
        let reads: std::collections::BTreeSet<&str> = GGUF.iter().flat_map(|g| g.reads.iter().copied()).collect();
        let refuses: std::collections::BTreeSet<&str> = GGUF.iter().flat_map(|g| g.refused.iter().copied()).collect();
        assert_eq!(reads, rows, "the architectures read: the reading's rows");
        assert_eq!(refuses, refused, "the architectures refused by name: the reading's refusals");
        for g in &GGUF {
            for a in g.refused {
                let e = crate::gguf_arch::row(a).err().unwrap_or_else(|| panic!("{}: {a} is read", g.family));
                assert!(e.what.contains(&format!("GGUF architecture {a} (")), "{}: {a}: {}", g.family, e.what);
            }
        }
        let guide = std::fs::read_to_string(root.join("docs/guide/src/first-run.md")).unwrap();
        assert!(guide.contains(&gguf_table()), "docs/guide/src/first-run.md shows the GGUF column as it is:\n{}", gguf_table());
    }

    /// The MLX column (`MLX`) says, for every family README.md's table lists and in its order, what of its MLX checkpoints loads; every state but
    /// "not checked" names recorded headers that are there, and a family that runs or decodes names at least one. The guide shows the column as it is.
    #[test]
    fn the_mlx_column_says_for_every_family_what_loads() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        assert_eq!(MLX.iter().map(|m| m.family).collect::<Vec<_>>(), GGUF.iter().map(|g| g.family).collect::<Vec<_>>(), "README.md's families, in its order");
        for m in &MLX {
            if let MlxState::Runs(f) | MlxState::Native(f) | MlxState::RunsNative(f) | MlxState::Decodes(f) = m.state {
                assert!(!f.is_empty(), "{}: names no recorded header", m.family);
                for h in f {
                    assert!(root.join(format!("glyd-engine/tests/fixtures/headers/{h}.json")).exists(), "{}: no recorded header {h}", m.family);
                }
            }
        }
        let guide = std::fs::read_to_string(root.join("docs/guide/src/first-run.md")).unwrap();
        assert!(guide.contains(&mlx_table()), "docs/guide/src/first-run.md shows the MLX column as it is:\n{}", mlx_table());
    }

    use super::*;
    use glyd_gpu::json::{self, Value};

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    /// A plain dense decoder's config (the kind's: `model_type` is what the description builder reads, no release is meant by it).
    const DENSE: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}"#;

    #[test]
    fn every_family_is_told_apart() {
        assert_eq!(family(DENSE, "d").unwrap(), Family::Qwen3);
        assert_eq!(
            row(Family::Qwen3).name,
            crate::dynamic::dense::FAMILY,
            "one name for the dense kind: the table's row, the executor's description, a plan's family"
        );
        // (the dense kind by any model type the description builder's `llama` reading takes, under any architecture's name)
        assert_eq!(family(r#"{"architectures": ["AnyNameForCausalLM"], "model_type": "mistral"}"#, "d").unwrap(), Family::Qwen3);
        let q35: Value = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let first = q35.as_object().unwrap()[0].1.clone();
        assert_eq!(family(&json::to_compact(&first), "q").unwrap(), Family::Qwen35);
        assert_eq!(family(&fixture("nemotron_h_config.json"), "n").unwrap(), Family::NemotronH);
        assert_eq!(family(&fixture("gemma4_12b_config.json"), "g").unwrap(), Family::Gemma4);
        assert_eq!(family(&fixture("glm5_next_config.json"), "g").unwrap(), Family::Glm);
        assert_eq!(family(&fixture("qwen4x_config.json"), "x").unwrap(), Family::FlashNext);
        assert_eq!(family(r#"{"model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"]}"#, "d").unwrap(), Family::DeepSeekV4);
        // (MiniMax M3 by its wrapper's model type, its text model naming none: a family of described layers, every level of that row)
        let mm: Value = json::parse(&fixture("headers/MiniMax-M3.1-Flash.json")).unwrap();
        let text = mm.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "m").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "MiniMaxAI/MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash", l).is_ok()));
        // (Muse Glimmer by its wrapper's model type, its text model's beside a vision tower: the same)
        let mg: Value = json::parse(&fixture("headers/Muse-Glimmer-30B.json")).unwrap();
        let text = mg.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "m").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "meta-models/Muse-Glimmer-30B", "Muse-Glimmer-30B", l).is_ok()));
        // (Cosmos3-Edge by its wrapper's model type, its text model a type of its own: a family of described layers too)
        let cosmos: Value = json::parse(&fixture("headers/Cosmos3-Edge.json")).unwrap();
        let text = cosmos.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "c").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "nvidia/Cosmos3-Edge", "Cosmos3-Edge", l).is_ok()));
        // (Kolibri-1 by its model type, its products FP8 as released: a family of described layers too)
        let kolibri: Value = json::parse(&fixture("headers/Kolibri-1.json")).unwrap();
        let text = kolibri.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "k").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "Aleph-Alpha/Kolibri-1", "Kolibri-1", l).is_ok()));
        // (the Hub renamed the repository Bienenelfe-1 in December 2026, its config.json, files and header the same: the row is by model type, never by the
        // repository's name, so the old id and the new are the one row, and the Hub's redirect from the old id to the new one reaches the same files)
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "Aleph-Alpha/Bienenelfe-1", "Bienenelfe-1", l).is_ok()));
        // (Bienenelfe-Mini, published under the new name's model type and class: the same row)
        let mini: Value = json::parse(&fixture("headers/Bienenelfe-Mini.json")).unwrap();
        let text = mini.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "m").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "Aleph-Alpha/Bienenelfe-Mini", "Bienenelfe-Mini", l).is_ok()));
        // (Ripple by its model type, Ricursive's: a family of described layers too)
        let ripple: Value = json::parse(&fixture("headers/Ripple-65B-Preview.json")).unwrap();
        let text = ripple.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "r").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "ricursiveAI/Ripple-65B-Preview", "Ripple-65B-Preview", l).is_ok()));
        // (Beam by its model type: a family of described layers too)
        let beam: Value = json::parse(&fixture("headers/Beam-1.0-501B-A23B.json")).unwrap();
        let text = beam.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "b").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "reflection/Beam-1.0-501B-A23B", "Beam-1.0-501B-A23B", l).is_ok()));
        // (Nanbeige by its model type, its layers looped: a family of described layers too)
        let nanbeige: Value = json::parse(&fixture("headers/Nanbeige4.2-3B.json")).unwrap();
        let text = nanbeige.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "n").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "Nanbeige/Nanbeige4.2-3B", "Nanbeige4.2-3B", l).is_ok()));
        // (Dory by its model type, its layers the normalized ones, its middle looped: a family of described layers too)
        let dory: Value = json::parse(&fixture("headers/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json")).unwrap();
        let text = dory.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "d").unwrap(), Family::Layers);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", l).is_ok()));
        // (Granite Swash with experts by its model type: a family of described layers too; its lossy levels the planner's to refuse, by name)
        let g: Value = json::parse(&fixture("headers/granite-swash-3b-a600m.json")).unwrap();
        let text = g.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "g").unwrap(), Family::Layers);
        assert!(check(text, "ibm-granite/granite-swash-3b-a600m", "granite-swash-3b-a600m", "penguin").is_ok());
        // (Ergo by its model type, its three releases: a family of described layers too, at its row's levels whatever its experts are stored in)
        let mxfp4 = crate::runtime::describe_tests::ergo_mxfp4_header()["config"].as_str().unwrap().to_string();
        for f in ["headers/Ergo-bf16.json", "headers/Ergo-mxfp8.json", ""] {
            let recorded = (!f.is_empty()).then(|| json::parse(&fixture(f)).unwrap());
            let text = recorded.as_ref().map_or(mxfp4.as_str(), |e| e.get("config").and_then(Value::as_str).unwrap());
            assert_eq!(family(text, "e").unwrap(), Family::Layers, "{f}");
            assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "Amazon-FMR/Ergo-bf16", "Ergo-bf16", l).is_ok()), "{f}");
        }
        // (a kind with no description: what is missing is said, and no family is listed)
        let r = family(r#"{"architectures": ["OtherForCausalLM"], "model_type": "other"}"#, "other").unwrap_err();
        assert!(
            r.what == "other is a OtherForCausalLM model, which this engine does not support yet: it has no description of it" && r.code == crate::ui::CANNOT,
            "{r:?}"
        );
        assert!(!r.fix.contains("Qwen3 model") && !r.fix.contains("Qwen3-") && r.fix.contains("glyd supports MODEL") && !r.fix.contains("vLLM"), "{r:?}");
        let r = family("{}", "nameless").unwrap_err();
        assert!(r.what.contains("does not say what kind of model it is") && !r.fix.contains("Qwen3"), "{r:?}");
    }

    #[test]
    fn levels_follow_the_table() {
        // (the dense kind's one line: the row's levels, and a refusal's words, on a made-up name)
        let r = check(DENSE, "org/dense", "dense", "hummingbird").unwrap_err();
        assert_eq!(
            (r.what.as_str(), r.fix.as_str()),
            ("dense (plain dense) runs at the penguin, kestrel, linnet and wren levels in this engine, not hummingbird", "Run it lossless: glyd run org/dense")
        );
        assert!(check(DENSE, "org/dense", "dense", "penguin").is_ok() && check(DENSE, "org/dense", "dense", "linnet").is_ok());
        let n = fixture("nemotron_h_config.json");
        for l in ["penguin", "kestrel", "linnet", "hummingbird"] {
            assert!(check(&n, "nvidia/N", "N", l).is_ok(), "{l}");
        }
        assert!(check(&n, "nvidia/N", "N", "wren").is_ok(), "wren runs in every build");
        // (the Qwen3.5 layout: penguin and every lossy level; never hummingbird, which is for experts)
        let q35: Value = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let q38 = json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap());
        for l in ["penguin", "kestrel", "linnet", "wren"] {
            assert!(check(&q38, "Qwen/Qwen3.8-27B", "Qwen3.8-27B", l).is_ok(), "{l}");
        }
        assert!(check(&q38, "Qwen/Qwen3.8-27B", "Qwen3.8-27B", "hummingbird").is_err());
        assert_eq!(
            row(Family::Qwen35).split_levels,
            ["penguin", "kestrel", "linnet", "wren"],
            "its layers cut over the GPUs at penguin and at every lossy level, as the dynamic route cuts them"
        );
        // (Qwen3.8-Flash-Next: penguin on the dynamic route, its layers cut over the GPUs as the route cuts them; hummingbird from the codes pack beside its weights,
        // on one GPU)
        let x = fixture("qwen4x_config.json");
        for l in ["penguin", "hummingbird"] {
            assert!(check(&x, "Qwen/X", "X", l).is_ok(), "{l}");
        }
        let r = check(&x, "Qwen/X", "X", "kestrel").unwrap_err();
        assert_eq!(r.what, "X (Qwen3.8-Flash-Next) runs at the penguin and hummingbird levels in this engine, not kestrel", "{r:?}");
        let fx = row(Family::FlashNext);
        assert!(fx.split_levels == ["penguin"] && fx.route.sizing == Sizing::Dynamic && fx.route.expert_cache == ExpertCache::Codes);
        assert!(fx.experts_in_ram_levels == ["hummingbird"] && fx.hummingbird_packed_only);
        assert_eq!(crate::dynamic::split::family(&x), Some("Qwen3.8-Flash-Next"), "opened by the dynamic route from its release's directory");
        // (Qwen4, the release of the preview's layers: a row of its own, penguin on the dynamic route and the lossy levels on one GPU, its experts in the
        // computer's memory there where the GPU does not hold them; hummingbird on the dynamic route from a directory packed ahead (src/hb_pack.rs))
        let h: Value = json::parse(&fixture("headers/Qwen4-35B-A3B.json")).unwrap();
        let q4 = h.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(q4, "Qwen4-35B-A3B").unwrap(), Family::Qwen4);
        for l in ["penguin", "kestrel", "linnet", "wren", "hummingbird"] {
            assert!(check(q4, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", l).is_ok(), "{l}");
        }
        let q = row(Family::Qwen4);
        assert!(q.split_levels == ["penguin", "hummingbird"] && q.route.sizing == Sizing::OneGpu);
        assert!(q.experts_in_ram_levels == ["kestrel", "linnet", "wren", "hummingbird"] && !q.hummingbird_packed_only);
        assert!(q.hummingbird_dynamic() && !q.hummingbird_one_gpu() && !row(Family::NemotronH).hummingbird_dynamic());
        // (its hummingbird directory made by the first run at that level; the dynamic route's own rows packed ahead, Qwen3.8-Flash-Next's codes pack downloaded)
        assert!(q.hummingbird_made_here() && !row(Family::Kimi).hummingbird_made_here() && !row(Family::FlashNext).hummingbird_made_here());
        assert!(q.lossy.is_some_and(|l| l.kind == Kind::Qwen35 && !l.lossless_experts) && q.saves.is_none() && !q.drafts);
        assert_eq!(crate::dynamic::split::family(q4), Some("Qwen4"), "its penguin opened by the dynamic route from its release's directory");
        let g = fixture("gemma4_12b_config.json");
        assert!(check(&g, "google/gemma-4-12B-it", "gemma-4-12B-it", "wren").is_ok(), "a QAT checkpoint's wren runs in every build");
        assert!(check(&g, "google/gemma-4-12B-it", "gemma-4-12B-it", "hummingbird").is_err());
    }

    /// The Qwen3.5 layout with experts (`Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration`) is the Qwen3.5 family's, not a row of its own: the
    /// dynamic route opens it (its layers cut over the GPUs at penguin) by the loader of the gated delta rule, which reads its layers by its description; the
    /// tree's random case and the two releases of the fixtures alike, at every level of the row (its lossy levels sized by its description: src/plan.rs).
    #[test]
    fn the_qwen35_layout_with_experts_is_the_familys() {
        let q35: Value = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let cases = [
            ("the random case", fixture("qwen35moe_tiny_config.json")),
            ("Qwen3.5-35B-A3B", json::to_compact(q35.get("Qwen/Qwen3.5-35B-A3B").unwrap())),
            ("Qwen3.8-2.4T-A95B", json::to_compact(q35.get("Qwen/Qwen3.8-2.4T-A95B").unwrap())),
        ];
        for (what, text) in &cases {
            assert_eq!(family(text, "q").unwrap(), Family::Qwen35, "{what}");
            for level in PENGUIN_LOSSY {
                assert!(check(text, "Qwen/q", "q", level).is_ok(), "{what} {level}");
            }
            assert_eq!(crate::dynamic::split::family(text), Some("Qwen3.5"), "{what}: opened by the dynamic route from its release's directory");
            let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
            assert!(d.desc.blocks.iter().any(|b| matches!(b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(_)))), "{what}");
            assert!(crate::dynamic::split::loader(&d).is_ok(), "{what}");
        }
        // (Intern-S2-Mobius by its text model's type, in the same row: the layout with its routers and routed experts in banks several layers read,
        // which the description names once and the layout's loader runs, each bank held once: the row's levels are its)
        let s2: Value = json::parse(&fixture("headers/Intern-S2-Mobius.json")).unwrap();
        let text = s2.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "s").unwrap(), Family::Qwen35);
        assert!(PENGUIN_LOSSY.iter().all(|l| check(text, "internlm/Intern-S2-Mobius", "Intern-S2-Mobius", l).is_ok()));
        let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
        // (and a save of a level of the row holds each bank once, in its first reader's layer: the row's packs are its lowered description's)
        let (_, packs, _) = crate::dynamic::qwen35::saved(&ModelConfig::parse(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let banked = packs.iter().filter(|p| p.key.contains(".meta_mlp.")).count();
        assert_eq!(banked, 4 * 2560 * 2, "each bank's experts' two matrices, once");
    }

    /// GLM-5.3 (`glm_moe_dsa`) is a family of its own: penguin on the dynamic route, its layers cut over the GPUs there, opened by the loader of the latent
    /// attention with plain residuals (src/dynamic/glm.rs `stage_plain`).
    #[test]
    fn glm53_runs_on_the_dynamic_route() {
        let g = fixture("glm_moe_dsa_config.json");
        assert_eq!(family(&g, "g").unwrap(), Family::GlmDsa);
        assert!(check(&g, "zai-org/GLM-5.3", "GLM-5.3", "penguin").is_ok());
        let r = check(&g, "zai-org/GLM-5.3", "GLM-5.3", "kestrel").unwrap_err();
        assert_eq!(r.what, "GLM-5.3 (GLM-5.3) runs at the penguin level in this engine, not kestrel", "{r:?}");
        assert_eq!((row(Family::GlmDsa).split_levels, row(Family::GlmDsa).route.sizing), (PENGUIN, Sizing::Dynamic));
        assert_eq!(crate::dynamic::split::family(&g), Some("GLM-5.3"), "opened by the dynamic route from its release's directory");
        let d = crate::runtime::describe::describe(&serde_json::from_str(&g).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
        // (A.X-K2 by its model type, in the same row: DeepSeek-V3.2's layers with a gated norm and the queries and their gate in one product, which the
        // same loader's lowering runs)
        let a: Value = json::parse(&fixture("headers/A.X-K2.json")).unwrap();
        let text = a.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "a").unwrap(), Family::GlmDsa);
        assert!(check(text, "skt/A.X-K2", "A.X-K2", "penguin").is_ok() && check(text, "skt/A.X-K2", "A.X-K2", "kestrel").is_err());
        assert_eq!(crate::dynamic::split::family(text), Some("GLM-5.3"));
        let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
        // (dots3.note by its model type, in the same row: the latent attention of two sorts, indexed or sliding, which the same loader's lowering runs)
        let h: Value = json::parse(&fixture("headers/dots3-note-prev.json")).unwrap();
        let text = h.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(text, "d").unwrap(), Family::GlmDsa);
        assert!(check(text, "dots-studio/dots3-note-prev", "dots3-note-prev", "penguin").is_ok());
        assert!(check(text, "dots-studio/dots3-note-prev", "dots3-note-prev", "kestrel").is_err());
        assert_eq!(crate::dynamic::split::family(text), Some("GLM-5.3"));
        let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
    }

    /// Mistral Large (`mistral_large4`, its release's config, a wrapper over `mistral_large4_text`; and the text model's config alone) is a family of its own,
    /// not the plain dense kind its name's `mistral` is: penguin on the dynamic route, its layers cut over GPUs there, opened by the loader of the latent
    /// attention with plain residuals (src/dynamic/glm.rs `stage_plain`), its experts on the GPUs or in the expert cache as released.
    #[test]
    fn mistral_large_runs_on_the_dynamic_route() {
        let h: Value = json::parse(&fixture("headers/Mistral-Large-4-1T-A52B.json")).unwrap();
        let text = h.get("config").and_then(Value::as_str).unwrap();
        let alone: Value = json::parse(&fixture("mistral_tiny_manifest.json")).unwrap();
        for t in [text, alone.get("config").and_then(Value::as_str).unwrap()] {
            assert_eq!(family(t, "m").unwrap(), Family::MistralLarge);
            assert!(check(t, "mistralai/Mistral-Large-4-1T-A52B", "Mistral-Large-4-1T-A52B", "penguin").is_ok());
            assert_eq!(crate::dynamic::split::family(t), Some("Mistral Large"), "opened by the dynamic route from its release's directory");
            let d = crate::runtime::describe::describe(&serde_json::from_str(t).unwrap()).unwrap();
            assert!(crate::dynamic::split::loader(&d).is_ok());
        }
        let r = check(text, "mistralai/Mistral-Large-4-1T-A52B", "Mistral-Large-4-1T-A52B", "kestrel").unwrap_err();
        assert_eq!(r.what, "Mistral-Large-4-1T-A52B (Mistral Large) runs at the penguin level in this engine, not kestrel", "{r:?}");
        let r = row(Family::MistralLarge);
        assert_eq!(
            (r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing, r.drafts),
            (PENGUIN, PENGUIN, ExpertCache::Release, Sizing::Dynamic, false)
        );
    }

    /// Ling (`bailing_moe_v3_vl`, its release's config, a wrapper over `bailing_hybrid`; and the text model's config alone) is a family of its own: penguin
    /// on the dynamic route, its layers cut over GPUs there, opened by the loader of the latent attention with plain residuals (its delta attention layers
    /// on the same residual), its experts on the GPUs or in the expert cache as released; it drafts with nothing, its draft layer left by name.
    #[test]
    fn ling_runs_on_the_dynamic_route() {
        let h: Value = json::parse(&fixture("headers/Ling-3.2-air.json")).unwrap();
        let text = h.get("config").and_then(Value::as_str).unwrap();
        let alone: Value = json::parse(&fixture("ling_tiny_manifest.json")).unwrap();
        for t in [text, alone.get("config").and_then(Value::as_str).unwrap()] {
            assert_eq!(family(t, "l").unwrap(), Family::Ling);
            assert!(check(t, "inclusionAI/Ling-3.2-air", "Ling-3.2-air", "penguin").is_ok());
            assert_eq!(crate::dynamic::split::family(t), Some("Ling"), "opened by the dynamic route from its release's directory");
            let d = crate::runtime::describe::describe(&serde_json::from_str(t).unwrap()).unwrap();
            assert!(crate::dynamic::split::loader(&d).is_ok());
        }
        let r = check(text, "inclusionAI/Ling-3.2-air", "Ling-3.2-air", "wren").unwrap_err();
        assert_eq!(r.what, "Ling-3.2-air (Ling) runs at the penguin level in this engine, not wren", "{r:?}");
        // (AliceAI by its model type, in the same row: groups of delta attention layers closed by a gated full attention on the depth mix, which the
        // dynamic route opens by the loader of that layout)
        let a: Value = json::parse(&fixture("headers/AliceAI-Foundation-80B-A3B-Base.json")).unwrap();
        let text = a.get("config").and_then(Value::as_str).unwrap();
        let small: Value = json::parse(&fixture("alice_tiny_manifest.json")).unwrap();
        for t in [text, small.get("config").and_then(Value::as_str).unwrap()] {
            assert_eq!(family(t, "a").unwrap(), Family::Ling);
            assert!(check(t, "yandex/AliceAI-Foundation-80B-A3B-Base", "AliceAI-Foundation-80B-A3B-Base", "penguin").is_ok());
            assert!(check(t, "yandex/AliceAI-Foundation-80B-A3B-Base", "AliceAI-Foundation-80B-A3B-Base", "kestrel").is_err());
            assert_eq!(crate::dynamic::split::family(t), Some("Ling"));
            let d = crate::runtime::describe::describe(&serde_json::from_str(t).unwrap()).unwrap();
            assert!(crate::dynamic::split::loader(&d).is_ok());
        }
        let r = row(Family::Ling);
        assert_eq!(
            (r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing, r.drafts),
            (PENGUIN, PENGUIN, ExpertCache::Release, Sizing::Dynamic, false)
        );
    }

    /// DeepSeek-V4.1 (`deepseek_v41`, its release's config) is a family of its own: penguin on the dynamic route, its layers cut over GPUs, its experts there or
    /// in the expert cache as released, opened by the compressed attention's loader, its layers and end tokens by its description (a nested text config).
    #[test]
    fn deepseek_v41_runs_on_the_dynamic_route() {
        let v = fixture("deepseek_v41_config.json");
        assert_eq!(family(&v, "v").unwrap(), Family::DeepSeekV41);
        assert!(check(&v, "deepseek-ai/DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1017", "penguin").is_ok());
        let r = check(&v, "deepseek-ai/DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1017", "hummingbird").unwrap_err();
        assert_eq!(r.what, "DeepSeek-V4.1-Flash-1017 (DeepSeek-V4.1) runs at the penguin level in this engine, not hummingbird", "{r:?}");
        let r = row(Family::DeepSeekV41);
        assert_eq!((r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing), (PENGUIN, PENGUIN, ExpertCache::Release, Sizing::Dynamic));
        assert_eq!(crate::dynamic::split::family(&v), Some("DeepSeek-V4.1"), "opened by the dynamic route from its release's directory");
        let d = crate::runtime::describe::describe(&serde_json::from_str(&v).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
    }

    /// ERNIE 5.5 (`ernie5_5_moe`, its release's config with its DSpark drafter) is a family of its own: penguin on the dynamic route, its layers cut over
    /// GPUs, every expert on them (no expert cache: its loader refuses one in words), no level saved by the packer; opened by its own lowering's loader,
    /// the drafter described and not run.
    #[test]
    fn ernie_runs_on_the_dynamic_route() {
        let h: Value = json::parse(&fixture("headers/ERNIE-5.5-Flash-Preview-BF16.json")).unwrap();
        let v = h.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(v, "e").unwrap(), Family::Ernie);
        let (model, name) = ("baidu/ERNIE-5.5-Flash-Preview-BF16", "ERNIE-5.5-Flash-Preview-BF16");
        assert!(check(v, model, name, "penguin").is_ok());
        for level in ["kestrel", "linnet", "wren", "hummingbird"] {
            let r = check(v, model, name, level).unwrap_err();
            assert_eq!(r.what, format!("{name} (ERNIE 5.5) runs at the penguin level in this engine, not {level}"), "{r:?}");
        }
        let r = row(Family::Ernie);
        assert_eq!((r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing), (PENGUIN, NONE, ExpertCache::None, Sizing::Dynamic));
        assert!(r.saves.is_none() && r.lossy.is_none() && !r.drafts && r.route.across == Across::No);
        assert_eq!(crate::dynamic::split::family(v), Some("ERNIE 5.5"), "opened by the dynamic route from its release's directory");
        let d = crate::runtime::describe::describe(&serde_json::from_str(v).unwrap()).unwrap();
        assert!(d.desc.mtp.first().is_some_and(|h| h.dspark.as_ref().is_some_and(|x| x.after)));
        assert!(crate::dynamic::split::loader(&d).is_ok());
    }

    /// Hunyuan (Hy4 Flash, `hy_v4_flash`, its release's config) is a family of its own: penguin on the dynamic route, its layers cut over GPUs, every expert
    /// on them, its n-gram memory's tables on the host; opened by the loader of the latent attention on streams that do not mix, its drafter and vision
    /// tower left by name. No lossy level: a save of the packer holds no n-gram memory, so it saves none of it.
    #[test]
    fn hunyuan_runs_on_the_dynamic_route() {
        let h: Value = json::parse(&fixture("headers/Hy4-flash.json")).unwrap();
        let v = h.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(v, "h").unwrap(), Family::Hunyuan);
        let (model, name) = ("tencent/Hy4-flash", "Hy4-flash");
        assert!(check(v, model, name, "penguin").is_ok());
        for level in ["kestrel", "linnet", "wren", "hummingbird"] {
            let r = check(v, model, name, level).unwrap_err();
            assert_eq!(r.what, format!("{name} (Hunyuan) runs at the penguin level in this engine, not {level}"), "{r:?}");
        }
        let r = row(Family::Hunyuan);
        assert_eq!((r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing), (PENGUIN, NONE, ExpertCache::None, Sizing::Dynamic));
        assert!(r.saves.is_none() && r.lossy.is_none() && !r.drafts && r.route.across == Across::No);
        assert_eq!(crate::dynamic::split::family(v), Some("Hunyuan"), "opened by the dynamic route from its release's directory");
        let d = crate::runtime::describe::describe(&serde_json::from_str(v).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
        assert!(["vit.", "model.dfly_layers."].iter().all(|p| d.unread.iter().any(|u| u == p)) && d.desc.mtp.is_empty(), "{:?}", d.unread);
        assert_eq!(d.desc.blocks.iter().filter(|b| matches!(b.body, crate::runtime::kinds::Body::Ngram(_))).count(), 4);
        // (the packer's plan of a save refuses it: the n-gram memory's four blocks are each their layer's, before its mixer, and their kind is no save's)
        let e = crate::pack::walk(&d, 42, &|n| d.shapes.get(n).cloned(), false, &|_, _| false).map(|_| ()).unwrap_err().msg;
        assert!(e.ends_with("a kind no save of this packer holds") && e.contains("Ngram"), "{e}");
        assert!(d.desc.blocks.iter().filter(|b| matches!(b.body, crate::runtime::kinds::Body::Ngram(_))).all(|b| b.body.products().is_none()));
    }

    /// LongCat-Flash (`LongcatFlashForCausalLM`, its release's config, which names no model type) is a family of its own: penguin on the dynamic route, its
    /// layers cut over GPUs, every expert on them (no expert cache: it does not place an identity expert); opened by the loader of the latent attention on
    /// plain residuals, a layer its five blocks, its draft layer left by name. Its Lite releases' architectures are no family: their n-gram embedding has
    /// no description, which is what is said.
    #[test]
    fn longcat_runs_on_the_dynamic_route() {
        let h: Value = json::parse(&fixture("headers/LongCat-Flash-Chat.json")).unwrap();
        let v = h.get("config").and_then(Value::as_str).unwrap();
        assert_eq!(family(v, "l").unwrap(), Family::LongCat);
        let (model, name) = ("meituan-longcat/LongCat-Flash-Chat", "LongCat-Flash-Chat");
        assert!(check(v, model, name, "penguin").is_ok());
        for level in ["kestrel", "linnet", "wren", "hummingbird"] {
            let r = check(v, model, name, level).unwrap_err();
            assert_eq!(r.what, format!("{name} (LongCat-Flash) runs at the penguin level in this engine, not {level}"), "{r:?}");
        }
        let r = row(Family::LongCat);
        assert_eq!((r.split_levels, r.experts_in_ram_levels, r.route.expert_cache, r.route.sizing), (PENGUIN, NONE, ExpertCache::None, Sizing::Dynamic));
        assert!(r.saves.is_none() && r.lossy.is_none() && !r.drafts && r.route.across == Across::No);
        assert_eq!(crate::dynamic::split::family(v), Some("LongCat-Flash"), "opened by the dynamic route from its release's directory");
        let d = crate::runtime::describe::describe(&serde_json::from_str(v).unwrap()).unwrap();
        assert!(crate::dynamic::split::loader(&d).is_ok());
        assert_eq!((crate::dynamic::lower::latent_layer(&d).unwrap(), d.unread.clone()), ((5, Some(1)), vec!["model.mtp.".to_string()]));
        // (Flash-Lite-Sparse's architecture is no family: its description refuses its indexer, and `fit`, `run` and `serve` say that refusal, the
        // indexer and what is missing named, not the words of an architecture no builder takes)
        let sparse = v.replace("LongcatFlashForCausalLM", "LongcatCausalLM");
        let r = family(&sparse, "LongCat-Flash-Lite-Sparse").unwrap_err();
        let said = format!(
            "LongCat-Flash-Lite-Sparse is a LongcatCausalLM model, which this engine does not support yet: {}",
            crate::runtime::describe::LONGCAT_SPARSE_NOT_DESCRIBED
        );
        assert_eq!((r.what.as_str(), r.code), (said.as_str(), crate::ui::CANNOT));
        assert!(r.what.contains("`self_attn.0.indexer`") && r.what.contains("Missing: a layer kind for that choice of keys"), "{r:?}");
        assert_eq!(crate::cli::supported("LongCat-Flash-Lite-Sparse", &sparse).map(|_| ()).unwrap_err().what, said);
    }

    /// What the one-GPU route's lossy levels read of a row besides the description is the row's (`Lossy`): the rows sized on one GPU have it and no other row;
    /// Gemma 4's engine runs prompts in chunks of 512 tokens, cuts its contexts to pages of 16 and drafts with a draft model of 640 MiB; the Nemotron-H layout's
    /// loader packs some matrices in layouts of its own, the others' every matrix at the level; and only Nemotron-H's hummingbird level is the one-GPU route's.
    #[test]
    fn a_row_says_what_the_lossy_levels_take_beside_the_description() {
        for r in &TABLE {
            assert_eq!(r.lossy.is_some(), r.route.sizing == Sizing::OneGpu, "{}", r.name);
        }
        let l = |f: Family| row(f).lossy.unwrap();
        let (g, n, q) = (l(Family::Gemma4), l(Family::NemotronH), l(Family::Qwen35));
        assert_eq!((g.kind, g.chunk, g.page, g.draft), (Kind::Gemma4, 512, 16, 640 << 20));
        assert_eq!((n.kind, n.chunk, n.page, n.draft), (Kind::NemotronH, 2048, 1, 0));
        assert_eq!((q.kind, q.chunk, q.page, q.draft), (Kind::Qwen35, 2048, 1, 0));
        assert!(n.pack.is_some() && g.pack.is_none() && q.pack.is_none());
        let pack = n.pack.unwrap();
        assert_eq!(pack(Layout::Int4, "backbone.layers.1.mixer.in_proj"), Layout::Int6, "its matrices besides the routed experts six-bit at wren");
        assert_eq!(pack(Layout::Int4, "backbone.layers.1.mixer.experts.0.up_proj"), Layout::Int4);
        assert_eq!(TABLE.iter().filter(|r| r.hummingbird_one_gpu()).map(|r| r.family).collect::<Vec<_>>(), [Family::NemotronH]);
        // (a family's reader refuses in its words what the engine does not run: Nemotron-H's convolution without its bias)
        let nh = fixture("nemotron_h_config.json").replace("\"use_conv_bias\": true", "\"use_conv_bias\": false");
        assert!((n.reads)(&parsed(&nh, "n").unwrap(), None).unwrap_err().msg.contains("a convolution without its bias"));
        assert!((g.reads)(&parsed(&fixture("gemma4_12b_config.json"), "g").unwrap(), None).is_ok());
    }

    #[test]
    fn the_machine_side_matches_gpu_refusal() {
        let ok = Machine::preset("rtx4080s").unwrap();
        assert!(machine(&ok).is_none());
        for (name, word) in [("rx7900xtx", "AMD"), ("m4max-64g", "Apple")] {
            let r = machine(&Machine::preset(name).unwrap()).unwrap_or_else(|| panic!("{name}"));
            assert!(r.what.contains(word) || r.fix.contains(word), "{name}: {r:?}");
            assert_eq!(r.code, crate::ui::CANNOT);
        }
        // (a DGX Spark is an aarch64 computer, which the engine runs on as on an x86_64 one; an architecture it is not built for is refused)
        assert!(machine(&Machine::preset("dgx-spark").unwrap()).is_none());
        let mut other = Machine::preset("rtx4080s").unwrap();
        other.arch = "riscv64".into();
        let r = machine(&other).unwrap();
        assert!(r.what.contains("riscv64") && r.fix.contains("x86_64 and aarch64"), "{r:?}");
        // (a driver below this build's floor, read from the build: CUDA 12.7 where it carries CUDA 13's kernels alone, 12.1 where it carries CUDA 12's
        // too, which run from 12.2; the refusal names the driver's version and the floor's)
        let mut old = Machine::preset("rtx4080s").unwrap();
        let (cc, floor) = (old.devices[0].cc, crate::machine::driver_min(old.devices[0].cc));
        old.devices[0].driver = if floor > 12070 { 12070 } else { floor - 10 };
        let r = machine(&old).unwrap();
        let said = format!("CUDA {}.{}", old.devices[0].driver / 1000, old.devices[0].driver % 1000 / 10);
        assert!(r.what.contains(&said) && r.what.contains(&crate::machine::driver_need(cc)), "{r:?}");
        // (and a driver at the floor runs: CUDA 12.7 does where the build carries CUDA 12's kernels)
        old.devices[0].driver = floor;
        assert!(machine(&old).is_none());
        if crate::machine::KERNELS12 {
            old.devices[0].driver = 12070;
            assert!(machine(&old).is_none());
        }
    }
}
