# Adding a family from its files: kind recognisers

A model type no description builder takes is read from its own files before it is refused: its `config.json` and its safetensors' headers,
by structure, never by its type's name (`glyd-engine/src/runtime/generic/`). The reading is a composition of **kind recognisers**, one for
each layer kind the engine already has (`runtime/kinds.rs`) and one for the frame around the layers. A family is read from its files when
every tensor of its checkpoint is claimed by some kind's recogniser and every key of its config is read by some kind's recogniser. Such a
model runs in the row of the described layers, and says wherever it runs that it was recognised from its files and has not been checked
against a reference.

This page is how a new family is added now. The written builders (`runtime/describe.rs`) stay: each is a family's own reading, held to its
reference, and the check every recogniser is held to. What a family's files do not settle is not code either: it is the family's **options file**
(`glyd-engine/families/`, below), a few named choices with the line of the reference's code that settles each.

## The recognisers

Each recogniser is one file of `runtime/generic/` and one unit (`Recogniser` in `mod.rs`, listed in `RECOGNISERS`):

- **what it claims**: the tensors of its kind in a layer (or around the layers), by name and shape, held to the config's numbers;
- **the config keys it reads**: each sets one of the kind's options, or is held to what its tensors say. A key no recogniser lists refuses the
  model by its name: a key the reading does not know may change what is computed;
- **what it takes as given**: what no file can say and every reader of the kind takes alike. It is said with the model (`intake` lists it),
  never assumed in silence.

| Recogniser | Claims | Reads |
| --- | --- | --- |
| the frame (`frame.rs`) | `embed_tokens`, the final norm, `lm_head` (or none: tied) | `hidden_size`, `num_hidden_layers`, `vocab_size`, `tie_word_embeddings`; refuses draft layers, an encoder, a quantized form |
| the factors (`factors.rs`) | no tensor | `embedding_multiplier`, `residual_multiplier`, `attention_multiplier`, `logits_scaling` (Granite's multipliers): the embedding's, each part's output's, the scores' and the logits' factors |
| looped depth (`looped.rs`) | no tensor: each pass runs the layers' own | `num_loops` (the whole stack run that many times), `skip_loop_final_norm` (the final norm between passes, or after the last alone: must be said), `loop_loss_weights`, `loop_share_kv` (shared keys and values are refused) |
| the norms (`norms.rs`) | a norm before each part, or before and after it (a sandwich): RMS norms with a weight (LFM's `operator_norm`, `ffn_norm` and their `post_` norms too) | `rms_norm_eps` (or `norm_eps`), `use_sandwich_norm` |
| attention (`attention.rs`) | `q_proj` (with a gate's rows where it has one), `k_proj`, `v_proj`, `o_proj`, their biases, `q_norm` and `k_norm` a head, `sinks` | heads, key-value heads, `head_dim`, the rotary's keys, `layer_types` and `sliding_window`, `attn_output_gate` |
| the short convolution (`short_conv.rs`) | `conv.in_proj`, `conv.conv`, `conv.out_proj`, their biases | `conv_L_cache`, `conv_bias`, `layer_types` ("conv") |
| Gated DeltaNet (`gated_delta.rs`) | `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `conv1d`, `A_log`, `dt_bias`, `norm`, `out_proj` | `linear_*` heads, widths and taps, `full_attention_interval`, `output_gate_type`, `mamba_ssm_dtype` |
| MLP (`mlp.rs`) | `gate_proj` (where gated), `up_proj`, `down_proj`; or Meta's `w1`, `w3`, `w2` | `hidden_act`, `intermediate_size` |
| experts (`experts.rs`) | a router `gate`, the experts (one tensor each, or stacked), a shared expert and its gate | the experts' counts and width, the router's score and renormalization, which layers have them |

## How a new family is added

1. **Intake.** `glyd-engine intake ORG/NAME` reads the release's config and headers (no weights) and says on its `Verdict:` line whether a
   builder takes it, it is recognised generically, or it is refused. Recognised generically: nothing more is needed for it to run.
2. **Refused: read the list.** Every reason is in one list, and each line is one of three things:
   - `config key(s) ... not understood by the generic reading`, or `unrecognised: NAME SHAPE xCOUNT` (a group of tensors no recogniser
     claims): a part no recogniser has. If the engine has the layer kind (`runtime/kinds.rs`; a written builder uses it), the work is that
     kind's recogniser (step 3). If it has not, it is a new layer kind first (`docs/guide/src/adding-a-family.md`, section 2).
   - an option the files do not settle (`the config does not say`, `the readers' defaults differ`): no recogniser guesses one. Where the line
     ends `a family's options file settles it (OPTION, glyd-engine/families/)`, the work is one entry of the family's options file (below),
     read from the family's reference code; an option that is not in the table below is a new option of a kind's recogniser first.
   - a number a shape disagrees with: the files contradict each other.
3. **A kind's recogniser.** One file in `runtime/generic/`: its `RECOGNISER` (the kind, what it claims, its keys, what it takes), the
   function that finds the kind in a layer by its tensors' names and shapes and claims them, and the options its keys set, refusing in words
   an option no key settles. Add it to `RECOGNISERS` and place its part in the composition (`Reading::read` in `mod.rs`).
4. **The check.** `the_generic_reading_against_every_written_builder` (in `runtime/generic/mod.rs`) reads every fixture's files with the type's
   names taken out of its config and compares the description with the written builder's, part by part. A fixture's expectation is the
   `.generic` file beside it (`outcome:` and `why:`). A recogniser's pull request changes each fixture it gains from `refused:` to `equal` in
   the same change, and says the count before and after. A fixture counts only when the descriptions are equal; the comparison is never
   weakened to gain one.

```bash
glyd-engine intake ORG/NAME                                                    # the verdict, and every reason if refused
cargo test -p glyd-engine --lib runtime::generic -- --nocapture               # the comparison, with its count printed
```

## Options files: what the files do not settle

A family's files (its `config.json` and its tensors' names and shapes) do not settle everything its reference computes: whether a norm
multiplies by its weight or by one plus it, the rows of a gate inside the queries' product, a default the config leaves out. A family's own
code settles each, and so does its **options file**: one TOML file a family in `glyd-engine/families/` (built into the engine by
`build.rs`; adding a family is adding its file, and no list names them).

```toml
# Qwen3.5's vision-language wrapper (its text model is qwen3_5.toml's): the parts its text model does not run.

model_types = ["qwen3_5", "qwen3_5_moe"]

[unread]
is = ["model.visual."]
source = "transformers src/transformers/models/qwen3_5/modeling_qwen3_5.py:1661 (the text model alone leaves the vision tower, model.visual.*, unread)"
```

- **Keyed by model type.** `model_types` names the config's types the file is for: the text model's (`text_config.model_type`), or a
  wrapper's (the top `model_type`) where the wrapper holds parts of its own. A config takes the options of every file that names its text
  model's type or its own type; a type is named by one file, and an option said by two files that apply is an error. The model type is read
  for this alone: the structure is still read from the files.
- **Only what the files do not settle.** Each option is a closed choice one recogniser understands (the table below), with a `source`: the
  reference, the file and its lines where its code settles it (read, never copied). An option a config key does settle is that key's; where
  the key and the option disagree, the model is refused (`norm_topk_prob = false, and the family's options file says router_renorm = true`).
- **Needed and absent is a refusal, by name.** A recogniser that meets a choice no file and no options file settles refuses the model with
  the option to add. The norms' weight is the one option with a plain default (the RMS norm of Llama's classes), and the reading says it took it.
- **The reading says what it took.** Each option a model was read with is one line of what the reading took (`norm_weight = OnePlus: the
  family's options file (qwen3_5.toml)`).

A file is checked when the engine is built and tested (`runtime::generic::options`): it parses, names only the options below with
choices of their own, gives each a source with its lines, and names types no other file names.

| Option | Choices | What it settles |
| --- | --- | --- |
| `norm_weight` | `"plain"`, `"one_plus"` | every RMS norm (the layers', the final one, the q and k norms) times its weight, or one plus it |
| `attention_gate` | `"sigmoid_in_query"`, `"sigmoid_a_head"` | the output gate: in the queries' product (each head's query rows then its gate rows, the output times the gate's sigmoid; present where `attn_output_gate` says so), or a value a head of its own product `gate_proj` [heads, hidden], each head's output times its sigmoid |
| `activation` | an activation | the MLPs' and the experts' activation, where `hidden_act` is unsaid |
| `final_norm` | a name | the norm after the last layer, where the checkpoint names it otherwise than `norm` (LFM's `embedding_norm`) |
| `linear_gate` | an activation | a Gated DeltaNet's output gate after its per-head norm, where `output_gate_type` is unsaid |
| `linear_rounding` | `"stored"`, `"f32"` | where a linear attention rounds to the stored type inside (`kinds::LinearRounding`) |
| `router_renorm` | `true`, `false` | whether the chosen experts' weights are divided by their sum, where `norm_topk_prob` is unsaid |
| `rotary` | `{ partial = a share, turns = "first" \| "proportional" }` | the share of a head the rotary turns where `partial_rotary_factor` is unsaid; where a rotary of the default type turns a share below one, which channels turn (the first share of the head at exponents over it, or the whole head paired and the first share of its pairs turned at exponents over the whole head) |
| `draft_layers` | `"unread"`, `"joined"` | the draft layers the config counts, under `mtp.` or after the layers: left unread as the family's text model leaves them, or a draft head of one layer under `mtp.` read and any other left unread |
| `tied_head` | `"embedding"`, `"own"` | the head where the config ties it and the checkpoint holds `lm_head` too: the embedding (`lm_head` a copy, left unread), or its own matrix |
| `unread` | prefixes | a wrapper's parts the text model does not run (a vision tower, its merger), left unread |

The files today: `qwen3_5.toml` (Qwen3.5, 3.6, 3.8), `qwen3_5_vl.toml` (its wrapper's tower), `minicpm_v.toml` (MiniCPM-OCR's and
MiniCPM-V 4.6's tower), `granite_docling.toml` (Granite Docling's draft layers, tower and tied head), `lfm3.toml` (LFM3's final norm, gate,
activation and rotary).

## The score

The fixtures the comparison reads (165 expectation files: recorded headers, small models' manifests, configs, GGUF records):

| After | Equal | Refused | No files |
| --- | ---: | ---: | ---: |
| the first recognisers (attention, MLP, experts) | 8 | 147 | 10 |
| the factors (Granite's multipliers) | 17 | 138 | 10 |
| looped depth | 20 | 135 | 10 |
| Gated DeltaNet, the gate in the queries, options files (Qwen3.5 layout) | 30 | 125 | 10 |
| Granite Docling's options (draft layers under `num_mtp_layers`, the tied head's copy, the tower) | 35 | 120 | 10 |
| the short convolution, a gate a head, LFM's names, LFM3's options | 38 | 117 | 10 |

## What the files do not settle

The kinds below are the engine's, and their recognisers are left unwritten for now: in their fixtures, something the files do not settle
stops the reading, so a recogniser would gain fewer than three of them (none, for most). Each is what a person (or the family's own builder,
from its reference code) still has to say:

| Families | Kind | Not settled by the files |
| --- | --- | --- |
| Intern-S2-Mobius | Gated DeltaNet | (the norms' weight is `qwen3_5.toml`'s) routed experts in banks beside the layers and scaled outputs, kinds no recogniser reads yet |
| MiniCPM-V 4.7 | Gated DeltaNet | its vision tower, which its builder reads and no recogniser does |
| Nemotron 3, 3.5 | Mamba-2 | the attention layers use no positions, while the config says `rope_theta` and `partial_rotary_factor` |
| LFM3-VL | short convolutions | (its text model is `lfm3.toml`'s) its vision tower, which its builder reads and no recogniser does |
| GLM-5.3, GLM-MoE-DSA | latent attention with an indexer | the indexer's scoring and its rotary's pairing are its code's; its key norm is a LayerNorm with a bias; experts chosen in groups with a choice bias |
| AliceAI, Kimi K3, Ling 3 | Kimi's delta attention | a depth mix of the family's own keys; whether the chosen experts' weights are renormalized (`norm_topk_prob` unsaid) |
| DeepSeek V4, ERNIE 5.5 | compressed attention | ERNIE's activation (SiTU) and residual streams; DeepSeek V4's releases are FP8 and integer blocks, its builder's to read |
| Granite MoE (GraniteMoeShared) | experts | a router over the chosen logits, under its own names, with no `norm_topk_prob` |

Draft layers (`mtp_num_hidden_layers`, `num_nextn_predict_layers`, or a family's own `num_mtp_layers`, above 0) are left unread where the family's options file says so
(`draft_layers = "unread"`), and refused elsewhere. With `"joined"` a draft head of one layer that the checkpoint holds under `mtp.` is read as well: its front's product and
norms, and a layer read as the model's own are.
