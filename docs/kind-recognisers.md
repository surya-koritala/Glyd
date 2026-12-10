# Adding a family from its files: kind recognisers

A model type no description builder takes is read from its own files before it is refused: its `config.json` and its safetensors' headers,
by structure, never by its type's name (`glyd-engine/src/runtime/generic/`). The reading is a composition of **kind recognisers**, one for
each layer kind the engine already has (`runtime/kinds.rs`) and one for the frame around the layers. A family is read from its files when
every tensor of its checkpoint is claimed by some kind's recogniser and every key of its config is read by some kind's recogniser. Such a
model runs in the row of the described layers, and says wherever it runs that it was recognised from its files and has not been checked
against a reference.

This page is how a new family is added now. The written builders (`runtime/describe.rs`) stay: each is a family's own reading, held to its
reference, and the check every recogniser is held to.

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
| the norms (`norms.rs`) | a norm before each part, or before and after it (a sandwich): RMS norms with a weight | `rms_norm_eps` |
| attention (`attention.rs`) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, their biases, `q_norm` and `k_norm` a head, `sinks` | heads, key-value heads, `head_dim`, the rotary's keys, `layer_types` and `sliding_window` |
| MLP (`mlp.rs`) | `gate_proj` (where gated), `up_proj`, `down_proj` | `hidden_act`, `intermediate_size` |
| experts (`experts.rs`) | a router `gate`, the experts (one tensor each, or stacked), a shared expert and its gate | the experts' counts and width, the router's score and renormalization, which layers have them |

## How a new family is added

1. **Intake.** `glyd-engine intake ORG/NAME` reads the release's config and headers (no weights) and says on its `Verdict:` line whether a
   builder takes it, it is recognised generically, or it is refused. Recognised generically: nothing more is needed for it to run.
2. **Refused: read the list.** Every reason is in one list, and each line is one of three things:
   - `config key(s) ... not understood by the generic reading`, or `unrecognised: NAME SHAPE xCOUNT` (a group of tensors no recogniser
     claims): a part no recogniser has. If the engine has the layer kind (`runtime/kinds.rs`; a written builder uses it), the work is that
     kind's recogniser (step 3). If it has not, it is a new layer kind first (`docs/guide/src/adding-a-family.md`, section 2).
   - an option the files do not settle (`the config does not say`, `the readers' defaults differ`): no recogniser guesses one. This is
     what needs a person: the family's own builder, written from its reference code, as before.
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

## The score

The fixtures the comparison reads (165 expectation files: recorded headers, small models' manifests, configs, GGUF records):

| After | Equal | Refused | No files |
| --- | ---: | ---: | ---: |
| the first recognisers (attention, MLP, experts) | 8 | 147 | 10 |
| the factors (Granite's multipliers) | 17 | 138 | 10 |
| looped depth | 20 | 135 | 10 |

## What the files do not settle

The kinds below are the engine's, and their recognisers are left unwritten for now: in their fixtures, something the files do not settle
stops the reading, so a recogniser would gain fewer than three of them (none, for most). Each is what a person (or the family's own builder,
from its reference code) still has to say:

| Families | Kind | Not settled by the files |
| --- | --- | --- |
| Qwen3.5, 3.6, 3.8; MiniCPM-V 4.7, MiniCPM-OCR, Intern-S2-Mobius | Gated DeltaNet | every RMS norm multiplies by one plus its weight (zero-centred); no key or shape says so |
| Nemotron 3, 3.5 | Mamba-2 | the attention layers use no positions, while the config says `rope_theta` and `partial_rotary_factor` |
| LFM3 | short convolutions | the full layers' rotary, `rope_type` "default" with `partial_rotary_factor` 0.5, is three different functions in three readers; `hidden_act` is unsaid |
| GLM-5.3, GLM-MoE-DSA | latent attention with an indexer | the indexer's scoring and its rotary's pairing are its code's; its key norm is a LayerNorm with a bias; experts chosen in groups with a choice bias |
| AliceAI, Kimi K3, Ling 3 | Kimi's delta attention | a depth mix of the family's own keys; whether the chosen experts' weights are renormalized (`norm_topk_prob` unsaid) |
| DeepSeek V4, ERNIE 5.5 | compressed attention | ERNIE's activation (SiTU) and residual streams; DeepSeek V4's releases are FP8 and integer blocks, its builder's to read |
| Granite MoE (GraniteMoeShared) | experts | a router over the chosen logits, under its own names, with no `norm_topk_prob` |

Draft layers (`mtp_num_hidden_layers`, `num_nextn_predict_layers` or `num_mtp_layers` above 0) are refused in every family: the reading takes
none.
