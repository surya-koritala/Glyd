# The lossless level against the model in float32: whose fault the failed bound was, RTX 4080 SUPER (2026-12-06)

The record of 2026-12-06 on replies under load (`../rtx4080s-replies-under-load-2026-12-06`) left one thing open: `usercheck --ref` fails its
lossless bound on granite-4.2-3b at penguin (KL mean 3.3e-4 for 1.0e-4), and nobody had looked whether the bound or the engine is at fault.

**Answer. On Granite 4.2 3B the bound was at fault, not the engine. Against the release computed in float32 by transformers 5.18.0 on the same
token ids, Glyd at penguin is KL 4.3e-4 (128 rows of tokens made by a rule) and 8.7e-4 (256 rows of a text); transformers' own bf16 runs are
4.9e-4 to 5.6e-4 and 9.2e-4 to 9.8e-4. Glyd is as near float32 as the release's reference reader in bf16, a little nearer on both sets. The
bound (KL mean 1e-4, largest 2.5e-4) was set on random test models whose logits are about 0.5; a release's largest logits are 12 to 20, where
a bf16 is 1/16 or 1/8 from the next, and float32 logits written in bf16 and nothing else are already KL 8e-5 to 3.3e-4 from themselves in the
mean and 1.1e-3 at a row. No engine with bf16 logits can hold that bound on a release. The check now holds a release to 8 times that grid
floor in the mean and 100 times at its largest row; Granite 4.2 3B passes it (3.4 and 15 floors) and so does Aion 1.0 Instruct 2.3B (3.1 and
54). One plain bug of the check was found and fixed on the way: its prompts were drawn from the engine's padded vocabulary.**

**Not settled: LFM3-1.7B. It fails the old bound and the new one: 6.4 to 30 floors in the mean, about 200 at its worst row, one row of a
text KL 7e-2 from the reference. Every layer passes the layer check on that sequence; the term nearest its bound is the block's post-norm on
decode steps (1.98e-2 of 2e-2). The installed transformers does not read that release without the release's own code, which was not run, so
no bf16 reader stands beside it: whether a bf16 reader is as far from float32 on LFM3 is not known.**

What "lossless" may claim, with these numbers: *every weight is the release's, bit for bit (`glyd verify`); the arithmetic is bf16 where the
release's bf16 readers round, and the logits are bf16. That makes Glyd one more bf16 reader of the release, not the same bits as another: on
Granite 4.2 3B it is KL 8.7e-4 from float32 where transformers in bf16 is 9.2e-4 and 9.8e-4, it is 1.8e-3 from transformers in bf16 where
transformers' two attentions are 1.6e-3 from each other, and wherever float32's likeliest token leads by more than 0.1 Glyd's is the same token
(118 of 118 and 232 of 232 places; transformers in bf16 misses one such place in each set).* "Answers exactly as before" is not a claim the
numbers carry, and the guide no longer makes it.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Linux 7.0.0. 2026-12-06, 03:10 to
04:30 UTC. Every GPU run took the machine's GPU lock and waited for under 2,000 MiB of the card in use (305 MiB at every start: `runs.log`).
The machine was shared: another measurement held the lock between these runs and CPU jobs ran beside them (the one-minute load 0.1 to 17);
nothing here is a time. No GPU job of the repository's CI ran during these runs: the last one before them ended at 02:06 UTC, and none was
queued or in progress when the runs were started or when they ended.

Engines: Glyd main at 8cdb3a6b9, built on the machine in the GPU job's image (`scripts/build.sh`), with a measuring patch that changes no
arithmetic (`scripts/measure.patch`: `usercheck --ref` writes every row of the engine's and of the reference's logits, takes its sequences
from a file, and runs the reference with chosen rounding points in f32). transformers 5.18.0 and torch 2.13.0+cu130 as installed on the
machine. Nothing was installed or upgraded. Downloads, all deleted afterwards (`pull.log`): ibm-granite/granite-4.2-3b (7.3 GB, revision
4e9c275e), LiquidAI/LFM3-1.7B (3.5 GB, f382538c), microsoft/Aion-1.0-Instruct-2.3B (4.6 GB, c29e95f3), by Glyd's own downloader, no token.

## 1. What the check compares, and where its bound came from

`glyd-engine usercheck [CASE] --dir MODEL --ref --level penguin --users N --tokens T --prompt-tokens P` (glyd-engine/src/logits.rs `users_ref`):

- **The engine's side**: the model at the level on the GPU, N prompts (tokens made by a rule, `user_prompt`) asked of one scheduler at once, so
  their rows share passes; each continued T tokens with the reference's own tokens given in the place of the engine's. Every row of logits a
  token is chosen from is held, none sampled.
- **The reference's side**: the CPU reference of the layer kinds (`runtime::reference`) running the model's description on the same weights,
  held as stored (bf16 bits widened to f32). It is an f32 function, products summed in f64, that rounds to bf16 only where the description
  names a rounding point. For Granite the description names them in the attention alone (`AttnRounding::FlashTable`: each product's output,
  the turned queries and keys, the values, the probabilities, the output; bf16 cos and sin): with the attention's points in f32 the reference
  is the same rows as with every point in f32. The residual, the norms, the MLP and the head are f32 in it. The engine keeps every activation
  between operations in bf16 and writes its logits in bf16 (every logit of every engine row here is a bf16 value).
- **The measure**: KL(reference || engine) over the reference's 64 largest logits with the rest as one bin (`kl_of`), its mean and its largest
  over the rows, and the best token the same wherever the reference's lead clears 0.1.
- **The bound**: `KIND_BOUND` = `BESIDE_KL` (KL mean 1e-4, largest 2.5e-4) with the best token at 85% of the clear leads: the bound every
  fixture of a CPU reference holds at penguin in `tests/logits` (`tests::the_kinds_bound_is_every_described_fixtures`). Those fixtures are of
  random models, and their heads are drawn small on purpose (logits of an RMS about 0.5; Gemma 4's and the Qwen3.5 layout's random models were
  drawn again with smaller heads to bring their noise floors within a tenth of the bound). The largest grid floor of any of those fixtures is
  2.1e-6.
- **Where it ever passed**: on the random models. No file in the tree records a pass of `usercheck --ref` on a release at penguin; the GPU
  job does not run `--ref` at all, and the M2 gate's `logits-vs-ref` step, which does, has no recorded run. The earlier record's run was the
  first on a release, and it failed.

**Reproduced** (`rule.txt`): `usercheck dense --dir DIR --ref --level penguin --users 16 --tokens 8 --prompt-tokens 100` FAILS, KL mean 3.03e-4,
the worst row 1.31e-3, the best token 114 of 114 where the lead clears 0.1 (the earlier record: 3.31e-4 and 3.9e-3; a run's rows turn on which
rows shared its passes). With `GLYD_ENGINE_BATCH_PREFILL=0` on the same token ids: 3.30e-4 and 2.6e-3 (`rule-bp0.txt`).

## 2. The engine or the bound: Granite 4.2 3B against transformers on the same token ids

Two sets of rows. *Rule*: the check's own 16 sequences (prompts of 6 to 100 tokens made by its rule, 8 rows each; 128 rows; `seqs-rule.txt`).
*Text*: 800 tokens of a real text (the ids of the record of 2026-12-04's long prompt) as 16 sequences of 50, a prompt of 34 and 16 rows each
(256 rows; `seqs-text.txt`). transformers ran each sequence as one pass and its rows were taken at the same places (`scripts/tf.py`): float32 on
the CPU, bf16 on the GPU with the default attention and with `attn_implementation="eager"`.

KL(P || Q) over the whole vocabulary, mean over the rows (the largest row in brackets), from the full rows (`kl-granite-rule.tsv`,
`kl-granite-real.tsv`, which also give the check's own top-64 measure):

| P | Q | rule, 128 rows | text, 256 rows |
| :--- | :--- | ---: | ---: |
| transformers float32 | **Glyd at penguin** | **4.28e-4** (1.63e-3) | **8.73e-4** (5.59e-3) |
| transformers float32 | transformers bf16, default attention | 4.92e-4 (2.06e-3) | 9.21e-4 (6.16e-3) |
| transformers float32 | transformers bf16, eager attention | 5.61e-4 (3.46e-3) | 9.75e-4 (7.36e-3) |
| transformers float32 | itself, each logit rounded to bf16 (the grid floor) | 9.23e-5 (4.61e-4) | 3.49e-4 (1.12e-3) |
| transformers float32 | Glyd's CPU reference as described | 9.58e-5 (4.97e-4) | 1.46e-4 (8.03e-4) |
| transformers float32 | Glyd's CPU reference, every point f32 | 1.61e-11 (7.4e-11) | not run |
| transformers float32, CPU | transformers float32, GPU | 2.26e-11 | 7.98e-11 |
| transformers bf16, default | **Glyd at penguin** | 7.89e-4 (3.28e-3) | 1.77e-3 (1.17e-2) |
| transformers bf16, eager | **Glyd at penguin** | 9.10e-4 (5.79e-3) | 1.80e-3 (1.61e-2) |
| transformers bf16, default | transformers bf16, eager | 8.62e-4 (5.83e-3) | 1.61e-3 (1.34e-2) |
| Glyd's CPU reference as described | **Glyd at penguin** (the check, whole vocabulary) | 4.81e-4 (2.06e-3) | 9.48e-4 (5.06e-3) |

The likeliest token against float32's: Glyd the same at 127 of 128 and 250 of 256 rows, transformers bf16 at 124 and 127 of 128 and at 251 and
250 of 256. Where float32's lead is over 0.1 (118 and 232 rows) Glyd's best token is float32's at every one; each transformers bf16 run misses
one such row in one of the sets (leads of 0.10, 0.15 and 0.18).

What the table says:

- **The engine is as near float32 as transformers in bf16 is**, by a little on both sets. It is not "clearly farther", so there is no layer kind
  to hunt on this model.
- **Glyd is as far from transformers in bf16 as transformers' two attentions are from each other.** No two bf16 readers agree more closely
  than that; "the same as bf16" names no one function.
- **The description is the model.** Glyd's CPU reference with every rounding point in f32 is transformers in float32 to KL 1.6e-11: the same
  function, on a real release. So is the engine's distance from float32 measured by the reference (2.74e-4 in the check's measure) the same as
  by transformers (2.74e-4).
- **The grid alone is most of the old bound, or more.** Rounding float32's own logits to bf16 costs 8.2e-5 (rule) and 3.25e-4 (text) in the
  check's measure, and 4.6e-4 and 1.1e-3 at the worst row, against a bound of 1.0e-4 and 2.5e-4. The median largest logit is 11.9 on the rule's
  rows and 20.5 on the text's: a bf16 step of 1/16 and 1/8.
- **The reference models a fifth of bf16's noise.** As described it is 5.8e-5 and 1.18e-4 (the check's measure) from float32 where the engine
  and transformers in bf16 are 2.7e-4 to 3.7e-4 and 7.5e-4 to 8.3e-4: it rounds in the attention alone. The check therefore measures the
  engine's whole bf16 noise, not a fault.

**The rotary.** The engine multiplies in f32 with bf16 cos and sin and rounds the turned value once; transformers in bf16 rounds each product
and the sum. The CPU reference run both ways on the rule's rows (`kl-granite-reference.tsv`): as described (round once) and with the rotary in
bf16 arithmetic and bf16 scores (`AttnRounding::Eager`) it is 9.4e-5 from itself in the check's measure, about one grid floor; with f32 cos and
sin, 6.9e-5. The engine is 3.03e-4, 3.49e-4 and 3.14e-4 from the three, and 2.74e-4 from the f32 one. The rotary's arithmetic moves the logits
by a third of what the engine is from any of them, and the engine is no farther from float32 for it than transformers is: it is a difference
between bf16 readers of the size of their other differences, not an error.

**Layer by layer** (`kindcheck-granite-text.txt`: `kindcheck granite --dir DIR --sequence --tokens` on the text's first 804 tokens, 800 the prompt
and 4 steps): PASS, 201 of 201 bounded comparisons; attention 1.14e-2 of 2e-2, MLP 7.64e-3 of 1e-2, residual and norms 6.62e-3 of 2e-2, the head
3.5e-3 of 1e-2. The executor's residual against the reference's own run of the sequence, the largest difference over the reference's largest
magnitude, prompt rows and step rows: 6.1e-3 and 6.3e-3 after layer 0, 2.3e-2 and 1.0e-2 after layer 10, 2.3e-2 and 1.2e-2 after layer 20,
5.4e-2 and 1.1e-2 after the last. No layer adds a step; the difference builds a few parts in a thousand a layer and then holds.

## 3. A second and a third release

Neither is read by the installed transformers without the release's own code, which was not run. Their float32 truth here is Glyd's CPU
reference with every rounding point in f32, which section 2 shows to be transformers in float32 on Granite (and only there). The check's
measure; "floors" is a figure over the grid floor of the same rows (`kl-aion.tsv`, `kl-lfm.tsv`):

| Release | Rows | Old bound | Grid floor | Engine from the reference as described: mean (floors), largest (floors) | Engine from the f32 reference | Reference as described from the f32 one | Best token at clear leads |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| granite-4.2-3b | rule, 128 | FAIL | 8.8e-5 | 3.03e-4 (3.4), 1.31e-3 (15) | 2.74e-4 (3.3) | 5.8e-5 (0.7) | 114/114 |
| granite-4.2-3b | text, 256 | FAIL | 3.4e-4 | 8.08e-4 (2.4), 4.64e-3 (14) | 7.52e-4 (2.3, transformers) | 1.18e-4 (0.4) | 233/233 |
| Aion-1.0-Instruct-2.3B | rule, 128 | FAIL | 8.3e-5 | 2.77e-4 (3.3), 4.51e-3 (54) | 2.99e-4 (3.8) | 4.9e-5 (0.6) | 116/116 |
| Aion-1.0-Instruct-2.3B | text, 240 | FAIL | 1.3e-4 | 3.60e-4 (2.7), 2.11e-3 (16) | not run | not run | 217/217 |
| LFM3-1.7B | rule, 128 | FAIL | 4.0e-5 | **1.19e-3 (30), 8.83e-3 (220)** | 1.05e-3 (28) | 1.68e-4 (4.5) | 123/124 |
| LFM3-1.7B | text, 240 | FAIL | 3.2e-4 | **2.24e-3 (6.9), 6.93e-2 (214)** | 2.11e-3 (6.4) | 1.13e-4 (0.3) | 217/218 |

(The text for Aion and LFM3 is the same text read by each release's own tokenizer, 15 sequences of 50 tokens: `scripts/retok.py`.)

- **Aion 1.0 Instruct 2.3B** is Granite's picture: 2.7 to 3.8 floors in the mean. Its worst row on the rule's tokens is 54 floors.
- **LFM3-1.7B is not.** On the text most sequences are 4e-4 to 3e-3, and two are far: sequence 11, 1.4e-2 in the mean with rows of 2e-2 to
  7e-2 on its decode steps, and sequence 12, 3.9e-3 (`lfm-real.txt`). The reference's own bf16 points move those rows by 1e-4 to 7e-4. The
  layer check on sequence 11 (`kindcheck-lfm-seq11.txt`, a prompt of 34 and 16 steps) passes every one of its 98 bounded comparisons, the
  largest of them the residual's operations with the block's post-norm on the steps (1.98e-2, 1.46e-2, 1.39e-2 of a 2e-2 bound, layers 13, 11
  and 7), then a short convolution (1.23e-2 of 3e-2); the executor's residual is up to 0.15 of the reference's largest magnitude from the
  reference's own run on the steps (layer 14), where Granite's is 0.011. So each layer is inside its bound and the sum is ten times
  Granite's. Two readings fit: the release magnifies bf16's rounding where a block's output is small before its post-norm (any bf16 reader
  would then be as far), or the engine's steps lose more there than they need to. Nothing here tells them apart.

## 4. What was changed, and what was not

**Changed: the check's bound on a release** (glyd-engine/src/logits.rs `grid_floor`, `grid_bound`, `GRID_TIMES`). `usercheck --ref` at the
lossless level now prints the grid floor of the reference's rows (each row against itself with its logits rounded to bf16, in the check's own
measure) and holds the rows to the kind's bound or, where it is wider, to 8 times the floor in the mean and 100 times at the largest row. The
best token's rule is as it was.

- Why floors: the KL a rounding of the logits or of the activations costs grows with the square of the logits' size, and the grid floor is
  that size measured on the rows themselves. A fixed KL is right for one size of logits only.
- Why 8 and 100: transformers in bf16 against itself in float32 is 2.4 to 4.5 floors in the mean and 14 to 37 at its worst row (two
  attentions, two sets of rows); the engine 2.3 to 3.8 and 14 to 54 over two releases. 8 is about twice the worst reader's mean. The largest
  row is one row's chance: 100 is nearly three times the worst reader's, about twice the largest measured on a release that keeps the mean,
  and under what would widen any random model's bound (the fixtures' largest floor times 100 is 2.1e-4, inside 2.5e-4).
- What it still refuses: a faultless engine's bf16 logits pass; the same rows with every fourth logit half a logit up fail (the test); LFM3
  fails. A fault that moves the logits by less than about two bf16 steps is under it: on a release that is the layer check's to find, which
  compares each kind on the GPU's own inputs at 1e-2 to 3e-2 of its size.
- The random models are held as before: every fixture of a CPU reference keeps the kind's bound under the new rule
  (`tests::the_grid_bound_is_the_kinds_on_the_fixtures`), and `logitscheck`'s bound is untouched.
- With the change built on the machine (`scripts/held.sh`, `fixed.txt`; the reference's rows recorded first with no GPU, the card held for
  the engine's seconds only), 16 sequences of the rule's tokens, 8 rows each: granite-4.2-3b **PASS** (floor 8.8e-5; held to mean 7.0e-4 and
  largest 8.8e-3; measured 3.03e-4 and 1.31e-3, the same figures as the first run of section 1 to the digit). Aion-1.0-Instruct-2.3B **PASS**
  (floor 8.4e-5; held to 6.7e-4 and 8.4e-3; measured 2.60e-4 and 4.51e-3, the best token 118 of 118). LFM3-1.7B **FAIL** (floor 4.0e-5; held to
  3.2e-4 and 4.0e-3; measured 1.19e-3 and 8.83e-3, and one best token of 124 another at a clear lead).
- The engine's lib suite with the change, on the machine (CI's command, no GPU): 1,882 passed, 0 failed, 22 ignored.

**Fixed: the check's prompts on a vocabulary that is not a multiple of 64** (`ref_vocab`). The engine pads such a vocabulary's logits to the next
64 and masks the entries past it (Aion 1.0: 200,029 in 200,064). `usercheck --ref` drew its prompts' tokens from the engine's width, the
reference and `--ref --record` from the description's: the first try of the changed check on Aion was refused ("its 16 prompts are not this
run's 16"), and a prompt drawn from the padded width can hold an entry that is no token (35 in 200,061 a token; none fell in section 3's Aion
runs, whose prompts were drawn that way, so their rows stand). The prompts are now the description's vocabulary's on both sides (a test).

**Changed: the guide.** "Answers exactly as before" is gone from its first page; Choosing a level has "What lossless means" with the figures
above. glyd-engine/docs/logits-tests.md, the M2 gate's page and script say the bound.

**Not changed, and why:**

- **No arithmetic.** Nothing on Granite or Aion points at the engine. The rotary stays as it is.
- **The reference's rounding points.** The cleaner fix for the check is a reference that rounds everywhere the engine stores a bf16 (the
  residual after each add, the norms' outputs, the MLP's gate, up and product, the logits): the engine would then sit within its sums' order
  of the reference and the kind's bound could stay tight on a release. That changes the reference's arithmetic, on which every recorded CPU
  fixture and the reference's version (`REF_VERSION`) rest: at least 15 fixtures recorded again, the per-kind tolerances of `kindcheck`
  measured again, and each family's points argued from its readers. Not done here.
- **The logits in bf16.** They are the largest single part of the engine's distance from float32 (3.5e-4 of 8.7e-4 on the text) and the
  reason two candidates tie at 3% of steps (the earlier record). f32 logits out of the head (the head's sums are f32 already) would remove
  both, at four bytes a logit in place of two for each row and a change of every recorded engine fixture's bits. It would also make Glyd
  differ from the bf16 readers in the one place they all agree. An option for the owner, not a fault.

## Not proven

- One release against an independent reader (Granite 4.2 3B against transformers); Aion and LFM3 against Glyd's own f32 reference only, which is
  shown to be transformers in float32 on Granite and nowhere else. No vLLM or llama.cpp run here.
- LFM3-1.7B: open, as section 3 says. No bf16 reader of it was run; the two far sequences were not traced past the layer check.
- The factors 8 and 100 rest on one release's readers, two sets of rows of 128 and 256, and three releases' engines. A release whose logits
  sit just under a power of two has the smallest floor for its size; none such was looked for.
- 16 sequences at once, prompts up to 100 tokens. The M2 gate's form (64 users, 5 tokens, prompts of 32) was not run with the new bound. Long
  prompts were not run through the check (the layer check ran 800 tokens).
- Penguin only. No lossy level's threshold was looked at: they are fixed KLs too, set on other models.
- A model with experts: the check's path that takes the engine's choices holds the same new bound, and was not run on a release.
- Machine noise: rows turn on which rows shared a pass (the earlier record), so a run's KL moves from run to run (3.03e-4 here, 3.31e-4 there;
  the worst row 1.3e-3 to 3.9e-3, 15 to 44 floors).

## Files

- `kl-granite-rule.tsv`, `kl-granite-real.tsv`: every pair of the table in section 2, both measures, the rows whose best token is the same, the
  largest difference of a logit, whether each side is on the bf16 grid, the grid floor and the pair in floors. `kl-granite-reference.tsv`:
  the reference with its rounding points moved, and the engine with prompts one a pass. `kl-aion.tsv`, `kl-lfm.tsv`: section 3.
- `rule.txt` (the failure reproduced), `real.txt`, `rule-bp0.txt`, `aion-rule.txt`, `aion-real.txt`, `lfm-rule.txt`, `lfm-real.txt`: the
  check's output, old bound. `fixed.txt`: the changed check. `kindcheck-granite-text.txt`, `kindcheck-lfm-seq11.txt`: the layer checks.
  `tf.txt`: transformers' runs. `seqs-rule.txt`, `seqs-text.txt`, `seqs-text-aion.txt`, `seqs-text-lfm.txt`: the token ids, a line a sequence.
  `runs.log` (each GPU run's start and end, the card and the load), `pull.log`.
- `scripts/`: `build.sh`, `pull.sh`; `measure.patch`; `ref.sh` (a run of the check with its rows written), `kind.sh`, `tf.sh` and `tf.py`,
  `kl.py`, `rows.py`, `retok.py`, `tables.sh`; `held.sh` (the changed check, the card held for the engine's part only); `all.sh` (the runs in
  order).
