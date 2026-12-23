# Adding a model family

Glyd does not have a file per model. A family is a *description builder*: a function that reads a release's `config.json` and says which
layer kinds its blocks are and which tensor of the checkpoint each part reads. One executor runs every description, so a family that is
described runs at every level, with several users, through the planner and the server, with no code of its own. This page is the routine
for adding one, and for meeting a new release of a family that is already here. More than twenty families were added by these steps.

It needs a development build of the engine (`cargo build -p glyd-engine`; the commands below are not in a release), run in its own
checkout: the commands write the tree's fixtures.

What to add is found each night by the check of new releases (`scripts/new_releases.sh`, the issue "New releases: what loads"). It takes
in every model the families' organisations put on the Hub in the last two days; it takes in again, at the Hub's commit, every recorded
release (below) whose files moved since its header was recorded, and says whether its `config.json` or its tensors changed and whether it
still describes; and it lists the model folders that transformers' newest release, and its main branch, add, each with whether a builder
takes a model type of that name. The recorded headers themselves are held to their descriptions on every merge (section 5).

## The routine

```bash
glyd-engine intake ORG/NAME                      # 1. what the release is, against what the engine has
#                                                  2. the builder and its names; plain kinds first
#                                                  3. the small model's case in src/logits.rs, its name in kindcheck's list
glyd-engine addfamily ORG/NAME [ORG/NAME ...]    # 4. the header, the description, the reference fixture recorded; what is half added
cargo test -p glyd-engine --lib                  # 5. the family's own tests, and the tests every family is held to
#                                                  6. the GPU job: kindcheck and the logits checks run the new case
```

## 1. Intake: what the release is, against what the engine has

```bash
glyd-engine intake ORG/NAME [--revision R]
```

It reads the repository's `config.json` and the headers of its safetensors files by ranges. Nothing of the weights is downloaded, so a model
of a terabyte is read in seconds. `MODEL` can also be a directory, or a recorded header (below). It prints one report:

- **what the model is**: its model type (and its text model's, in a wrapper), its architecture's name, how many tensors it has and their size;
- **where it describes**: the layer kinds of its blocks; how many of the checkpoint's tensors the description reads, by which names'
  convention, and each part it leaves by name with its count (a vision tower the engine does not run, an audio encoder, draft layers); the row of the support table
  (`src/support.rs`) that runs it and, at each level `glyd fit` tries, what `glyd fit` and `glyd run` say there, by the functions they use: it
  runs where a machine holds it (how much memory it takes, and on which machine, `glyd fit ORG/NAME --machine M` says), or it is refused in
  their words (a loader that does not lower it, a save the packer does not write); then every tensor of the checkpoint the description
  does not read and every tensor it reads that the checkpoint lacks, grouped by name with the layer and expert numbers masked
  (`model.layers.{L}.mlp.experts.{E}.up.weight`);
- **where a family's builder refuses it**: the refusal, and *every* config key the builder does not understand, not the first one;
- **where no builder takes its model type** (a new family): every key of the text model's config that says something of its shape, with its
  value, and every group of the checkpoint's tensors with its type and shape. This is what a builder is written from;
- **signs of the layer kinds it needs**: words in its config keys and tensor names (`n_routed_experts`, `kv_lora_rank`, `short_conv_kernel_size`),
  each with whether the engine has the kind. A sign is a word in a name. It says where to look in the release's own code; it is not a reading
  of that code.

It ends with status 0 where the model describes and its checkpoint is read whole, and 3 where it does not. For a release of a family that is
here, a clean report, every level of it `runs`, means there is nothing to do. A key that is not understood, or a tensor that is not read, is
the builder's work; a level refused is the work of the part its words name.

A model that describes but that no row runs says so: a family a description is the whole of joins by its model type in
`runtime::describe::LAYERS` (the "described layers" row, loaded by the dense loader).

## When no builder is needed: a model recognised from its files

A model type no builder takes is read from its files before it is refused (`glyd-engine/src/runtime/generic/`, a recogniser for each layer
kind the engine has: docs/kind-recognisers.md says how a family is added that way): its `config.json` and its safetensors' headers, by
structure, never by the type's name. The class it takes is the large regular one: a pre-norm decoder (a norm before
each part, or before and after it), every norm an RMS norm with a weight; an attention of `q_proj`, `k_proj`, `v_proj` and `o_proj` (their biases,
queries and keys normed a head, a sink a head where the checkpoint has them), heads and widths held to the products' rows, the rotary from
`rope_parameters` (one, or one a layer type) or `rope_theta` and `rope_scaling`, windows from `layer_types` and `sliding_window`; a gated MLP, an
MLP of no gate, or a router with experts (a tensor an expert's matrix, or the layer's experts stacked) and a shared expert with its gate.

Every tensor must be accounted for by a kind the engine has, every config key must be one the reading understands, and every option must be
settled by the config and the shapes. Otherwise the model is refused, with everything that kept it from being recognised in one list: the keys
not understood (a family's own multipliers, a looped depth, a soft-cap), the options not settled (an activation not named, the rotary's base, a
router's renormalization, which layers are windowed), the numbers a shape disagrees with, and each group of tensors no kind accounts for
(`unrecognised: model.layers.N.foo.weight [64, 128] x40`). What no file can say and every reader of the class takes alike is taken, and
`intake` lists it: the rotary's pairs (i, i + d/2), the RMS norm times its weight (not one plus it), scores scaled by 1 / sqrt(head width), no
factor on the embedding, the residuals or the logits.

`intake` says which it is on its `Verdict:` line: `recognised by its own builder`, `recognised generically`, or `refused`. A model recognised from
its files runs in the row of the described layers, and says so wherever it runs (`glyd fit`'s notes, `glyd run` and `glyd serve`, and
`/v1/glyd/info`'s `model.recognised_from_files` and `model.note`): recognised from its files; this family has no entry in Glyd and has not been
checked against a reference. No more than the release's weights is claimed of it, and it gets no row in the README: a family has a row when a
builder of its own, held to its reference, runs it.

The test `the_generic_reading_against_every_written_builder` (in `runtime/generic/mod.rs`) runs the reading on every fixture the tests hold, with
the type's names taken out of its config, and compares its description with the written builder's, part by part: each fixture's outcome (equal,
the part that differs and why, or the first reason it is refused) is the `.generic` file beside the fixture. Two cases of the logits checks, `dense-generic` and
`mellum-generic`, are written builders' cases with their type names taken out: the GPU job's kindcheck holds them to the CPU reference, and
their CPU reference is their builders' cases' to the bit.

## 2. The builder, plain kinds first

The builders are in `glyd-engine/src/runtime/describe.rs`; `describe_config_in` chooses one by the model type (a wrapper's first, then its
text model's). A builder:

- reads **every** key of the config through the getters of `Keys`. A key that nobody read and that could change what a step computes is
  refused by name: a release that adds a setting is stopped at its config, not found later as a wrong answer. Keys that cannot change the
  math (ids, dtypes, training settings) are listed once, in `INERT`. A wrapper names the keys of its own beside its
  text model's (`top_keys`: those its vision tower's description reads, and those it leaves);
- gives each key the **default the release's own code gives it** (its configuration class, or its modelling file), and refuses a value it
  does not support (`expect`) in words that say which key and which value;
- returns the blocks as layer kinds (`runtime/kinds.rs`: the mixers Attention, Mla, Compressed, Linear, Mamba2 and ShortConv, the
  feed-forwards Mlp and Moe, Ngram, PerLayer, and the residual forms), and for each block the checkpoint's tensors by role through a naming
  convention (`runtime/names.rs`: where the text model's tensors are, the head, and the parts the text model does not run, `unread`).

Write it from the release's own code and its paper, in Glyd's terms. Where the family is one of the reference engines' too, read how they do
it to check an understanding, not to copy it.

A release that wraps a layout the engine has needs a wrapper and its names, nothing else: Granite Speech's, Granite Docling's and Granite
Vision's text models are the dense Granite builder (`granite_dense`) under their releases' names, Alpamayo 2's is Cosmos3-Edge's or Qwen3's.
A vision tower is described the same way, as data (`runtime/kinds.rs` `TowerDesc`): Alpamayo 2 Edge's is Cosmos3-Edge's under another prefix.
A family whose layers are all kinds the engine has needs the builder and its names. A layer the engine has no kind for is a new kind: it is
added to `runtime/kinds.rs` as data, with its function in the CPU reference first (that is the definition every backend is held to); on the
GPU it starts in a plain form, built from the operations the executor has (the packed-matrix product, norms, activations, adds), so that the
family runs and is correct. A kernel of its own comes later, where a measurement says it pays.

## 3. The small model: a case of the logits checks

The engine's answer for a family is held to a second implementation: the CPU reference (`runtime/reference`), one plain function a kind in
32-bit floats. A family is proven on a small random model of its layout, once, and not model by model. A case in `src/logits.rs`:

- a manifest of the small model, `tests/fixtures/NAME_tiny_manifest.json`: the release's config cut down (four layers, a width of 512, a
  vocabulary of 4,096) with every option the released configs use turned on, and the tensors its description reads, in order;
- its random model, `NAME_random`, drawn from the manifest on a seed of its own (`NAME_SEED`);
- its entry in `cases`: the id, the family's words, the random model, its engine (`dense_engine` for a family of described layers) and its
  CPU reference (`described_cpu`).

`random_model` and `load_dyn` find a new case by the table: a random case needs no line there, and a family of described layers is loaded
by the dense loader.

## 4. `glyd-engine addfamily`: the mechanical parts

```bash
glyd-engine addfamily ORG/NAME [ORG/NAME ...] [--revision R] [--case CASE,...]
```

In order, it:

1. takes in each repository named (the intake report) and records its header where the tests read it, `tests/fixtures/headers/NAME.json`:
   the config, the files the Hub listed and the table of tensors in a compact form (a few hundred kilobytes for a model of half a million
   tensors). `glyd-engine intake ORG/NAME --record DIR` records one alone. A gated repository is recorded with `HF_TOKEN` set, and its record
   is kept out of the tree where its licence asks for that;
2. records the description of every fixture config that has none in `tests/fixtures/descriptions.json` (its blocks, its tensors, the digests
   of its kinds and weight map, the planner's shape and the family `run` takes it as). A record that differs from the one recorded is said
   and left: that is a change to a builder, recorded on purpose with `GLYD_BLESS_DESCRIPTIONS=1` and the test `fixture_descriptions_are_unchanged`;
3. records the reference fixture of every case with a CPU reference that has none, `tests/logits/CASE.json.gz`, from that reference on the
   case's own seed, at the layer kinds' bound (`--case` records the cases it names anew);
4. prints the lists a case's name goes in, then everything that is half added, each in a sentence that names the file and what to do. It
   ends with status 0 where nothing is, and 3 where something is.

The lists a case's name goes in:

- `src/logits.rs` `cases`: the case itself;
- `src/dynamic/kindcheck.rs` `CASES`: its id, so that the GPU job's kindcheck holds its layer kinds to the reference;
- `src/pack.rs` `a_dense_loaders_save_loads_as_its_source`: its id, where the dense loader runs it (that test names a model type of
  `LAYERS` with no case).

What it calls half added, and what the test `no_family_is_half_added` (in `src/addfamily.rs`) fails on, in the same sentences:

- a case with a CPU reference and no reference fixture, and a fixture in `tests/logits` of no case;
- a fixture config (a recorded header, a config of `tests/fixtures`, a tiny model of `tests/runtime`) with no recorded description, and a
  recorded description of no fixture;
- a case kindcheck does not run (`NOT_KINDCHECKED` names the one that is not, with why), and a kindcheck case that is no case;
- a case whose small model holds tensors its description does not read (`HOLDS_MORE` names the ones that hold a tower on purpose, with why);
- a family README.md lists of which no fixture config is one a row of `src/support.rs` runs.

## 5. The tests that come with a family

Beside `no_family_is_half_added`, these hold every family, with no line of the family's own:

- every recorded header describes, every tensor of its checkpoint is read or is a part the description names as left, and every tensor it
  reads is there (`every_recorded_release_describes_or_says_what_it_lacks`, which reads the folder);
- every fixture config's description is the one recorded (`fixture_descriptions_are_unchanged`);
- what intake says of every recorded header at each level is what `glyd fit` says (`intake_says_what_fit_says`);
- every case's reference is well conditioned: the CPU reference against itself with the roundings an engine makes is within a tenth of the
  bound (`every_case_held_to_a_reference_is_well_conditioned`), and the reference still makes its fixture, bit for bit
  (`every_reference_holds_its_fixture`, run by the gate);
- a save of each family the dense loader runs loads as its source, at every level its row runs (`a_dense_loaders_save_loads_as_its_source`).

A family's own tests, written from its recorded headers: its description (`runtime/describe_tests.rs`: the multipliers, the heads, the
rotary, every shape the checkpoint's, the parts left by name), its classes' defaults and refusals, its sizes and plans on the preset GPUs
(`plan.rs`: `glyd fit`'s level and context on each), and its lowering where it has something of its own (`dynamic/lower.rs`).

The guard tests stay as they are: `fixture_descriptions_are_unchanged`, `the_planner_and_the_command_line_name_no_family` (the planner and
the command line read a family from its description and its support row, never by name), `every_save_is_the_one_recorded` and
`deepseek_v4s_lowering_is_the_one_it_had`.

## 6. The GPU job

The GPU job runs `glyd-engine kindcheck` (every case's layer kinds, block by block, against the CPU reference) and
`glyd-engine logitscheck --fixtures glyd-engine/tests/logits` (every case's logits against its fixture). A new case passes when its
kindcheck lines are `ok` and its logits line is `PASS` within its bound. `glyd run ORG/NAME` on one card is the family's first run on a
release: the plan `glyd fit` prints is the one that loads.

## A family's GGUF files

A GGUF file is read through what every architecture shares (`glyd-engine/src/gguf_base.rs`), aligned to the family's own description:

- the config: llama.cpp's standard metadata keys (`{arch}.embedding_length`, `{arch}.attention.head_count`, `{arch}.expert_count`, ...)
  are written under the config keys releases commonly give them; a config key the family's description says it does not understand is
  taken out again, and the release's model type is the architecture's name where no row says another;
- the tensors: llama.cpp's standard names (`token_embd.weight`, `blk.N.attn_q.weight`, `blk.N.ffn_gate_exps.weight`, ...) each list the
  names releases give that tensor (`self_attn.q_proj.weight`, `attention.wq.weight`, ...); a stored tensor is the description's tensor at
  its layer that is the first of them the description has. A stored name no table has is the description's one tensor at its layer of the
  same shape that nothing else gave, where there is exactly one.

A family's row (`ROWS` in `glyd-engine/src/gguf_arch.rs`) holds only what its converter does otherwise: a config key the release names
differently, or that the file does not hold (`Get`: a value every release has, a list made of the file's per-layer keys), and a stored
tensor whose name no table has or whose values the converter changed (`Op`: rows turned for the rotary, a norm stored as 1 + w, a matrix
stored turned, a convolution's taps reversed, the experts' gate and up rows in two halves, a tensor joined from parts or split). A family
whose converter writes nothing but the standard keys and names needs no row. A file whose architecture has no row and does not align is
refused, naming the stored tensors nothing aligned, the description's tensors nothing gave, and the metadata keys nothing reads.

To add a family's GGUF:

1. `glyd-engine ggufmap ORG/REPO/FILE.gguf RELEASE` (or a file on disk) finds the row's exceptions: it aligns the file's tensors to the
   release's description as the reading does, compares each with the release's tensor by range reads of both files (nothing is
   downloaded): as stored, or as a norm stored as 1 + w, a decay stored as exp or -exp, rows turned for the rotary, a matrix stored turned
   or with its rows reversed, an expert's gate and up rows in two halves; and it finds the fewest config keys that make the file's
   config describe as the release's, each read from the file's own metadata where it holds the value. It prints the row's exceptions as
   the table's data and a verdict: the file reads with no row, reads with these exceptions, or has tensors that match nothing it knows
   (a tensor joined from parts, split or spread over layers, a change no `Op` undoes: written by hand, or refused with the reason). A block
   type the engine does not decode is said as such: its tensors are mapped by name and shape, their values not compared.
2. Paste the exceptions as the family's row (its family name and a comment for each); never a key or a name the base already gives.
   `glyd-engine intake FILE.gguf` then reads the file (a file of its header alone will do: the header's bytes, the rest of the file's
   length zeros) and says whether it is read, or what did not align.
3. Record the header (`glyd-engine intake FILE.gguf --record glyd-engine/tests/fixtures/gguf`), with its `.generic` file, and hold it to the
   release's recorded header (`a_recorded_gguf_is_its_release` in `gguf_arch.rs`); add a round trip of the family's small model
   (`round_trip`), and a line of the support table's GGUF column (`support::GGUF`).
4. Compare the file's tensors with the release's by range reads, the tokenizer made of the file with the release's on a few texts, and its
   chat template with the release's.

## Lessons

Each was learned by a failed GPU or CI run.

- A test that uses a development build's modules (`logits`, `kindcheck`, the random models) takes `#[cfg(feature = "dev")]`: the release
  build's tests run too.
- A flag read with `has()` alone is a switch, or the word after it is taken as its value: in the command table (`src/cmdtable.rs`) its value
  is `""`, or its line of `DEV_COMMAND_FLAGS` is `DevFlag::switch` (the test `every_flag_the_sources_read_is_known` says the line to add).
- A new field of a description prints only where it is set, so that the descriptions recorded before it are unchanged.
- A `#[repr(C)]` argument struct a kernel mirrors has a test of its size and offsets; a new field goes at its end, and zero in it means
  what the kernel did before.
- A kernel's argument names do not shadow its locals.
- An operation reads its own width, not the width of the slot it reads from.
- A layer's first run makes its inputs from the residual; kindcheck reads each row of a block at that block's own input width.
- Two parts of one layer do not share a scratch buffer (a gate and an indexer's head weights).
- `experts_apart` must know how the family holds its experts (its shared experts after the routed ones).
- A small model is well conditioned for its bound: where its logits are flat or a point, its head is drawn narrower or wider (the manifest's
  `head`).
- A random model holds only the tensors its description reads: a save holds only those, and the loader's save test fails on the rest.
- The CPU reference's math takes `reference::Libm` (the same bits on every computer), not the system's.
- A fixture is recorded from the case's real seed, on a model drawn anew (`logitsrecord` draws it again; `addfamily` calls it).
- Every case at once in one test is memory: `every_reference_holds_its_fixture` holds sixteen cases at a time.

## What a pull request for a family holds

1. the builder and its names;
2. the recorded header of each release of the last six months, and its recorded description;
3. the small model's manifest, its case and its reference fixture, and its id in kindcheck's list;
4. the family's own tests: its description, its sizes and plans;
5. a changelog entry (`changelog.d/`).

A row in README.md's table comes with the family when the engine runs it.
