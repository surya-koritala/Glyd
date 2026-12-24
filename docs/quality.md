# The quality bar of the lossy levels

Kestrel, linnet, wren and hummingbird change the weights; penguin does not. Before a pack of a lossy level is published, one suite measures how far
its outputs are from the lossless level of the same model, and the level's bar decides: publish or refuse. The code is `glyd-engine/src/quality.rs`;
the bars are in `glyd-engine/src/levels.rs` (`Bar`).

## The suite

`glyd-engine quality MODEL[:LEVEL]` starts `glyd-engine serve` of the model and measures it; `--against URL` measures any OpenAI-compatible server
(llama.cpp, vLLM, SGLang, Ollama) the same way. Everything runs at temperature 0 with thinking off. The result is one JSON file, `glyd-quality/1`.

| Part | What | Size |
| :--- | :--- | :--- |
| Next-token KL | after fixed prefixes of four texts written for this suite (prose, a Python program, instructions, a dialogue), the top 20 log-probabilities of a one-token raw completion | 48 prefixes a text, 192 in all |
| Next-token KL in a chat | the same after 179 paragraphs of this documentation, each as the beginning of a chat's reply (below) | 179 |
| Reasoning | word problems of two or three steps (five kinds), made from a fixed seed; the answer is the reply's last number | 40 (`--n`) |
| Code | what a short Python program prints (six kinds: loops, list comprehensions, a Collatz count, string tests, nested functions, a digit sum), worked out by the suite, never run | 40 (`--n`) |
| Long context | four lockers' six-digit codes among 4K or 16K tokens of filler words (`--long 4k,16k,32k`), and the question of one, whose code sits at 10%, 35%, 65% or 90% of the text | 4 a length |

The tasks are made from a seed, not read from a dataset: no download, no license, and the same problems every run. They check that a level did not
break what the model could do; they are not a measurement of the model's ability. The server the suite starts gets a context that holds the longest
item (`--ctx` says otherwise).

```bash
glyd-engine quality Qwen/Qwen3.8-27B:penguin --out ref.json     # the lossless level: the reference
glyd-engine quality Qwen/Qwen3.8-27B:linnet --out linnet.json
glyd-engine quality --card ref.json linnet.json --out card.json  # exit 0: publish, 1: refuse (the reasons on stderr), 2: no verdict
```

### Raw text, or the reply of a chat

A release tuned for chat may not follow a text that stands outside its template. Rounding alone then moves its next token far, and a level's KL on such a
text says nothing of the level. So the suite measures a second set beside the four texts: the paragraphs in `glyd-engine/src/quality_paragraphs.txt`, each
read as the beginning of a reply. In front of each stand the token ids of one user message, "Write a page of plain text.", as the server's own template
renders it up to where the reply begins, with thinking off; the paragraph's ids follow, without special tokens. The paragraphs are cut after 100, 200, 400 or
800 characters in turn and have many different first words, where the four texts have four. The server must give token ids at `/tokenize` (this one and vLLM
do); for one that does not, and for a model without a chat template, the result says that the set is missing.

Which of the two sets a card is judged on goes by the **floor**: what the lossless level differs from itself when it is computed another way. Measure it a
second time on another GPU or with another engine, and give that result to the card:

```bash
glyd-engine quality --against http://127.0.0.1:8000 --engine vllm --out ref2.json   # the release's own weights, computed another way
glyd-engine quality --card ref.json linnet.json --floor ref2.json --out card.json
```

- A mean floor of at most 0.01 on the raw texts: the card is judged on them, as every card without a floor is.
- A higher one: the card is judged on the paragraphs as a chat's reply. It gives the KL, its floor and the share of best tokens there, and **no verdict**: the
  levels' bars below were taken from raw text, and none has been taken on a chat's reply yet. A task past its bar still refuses it. The command's exit is 2, and
  `ship` does not upload a lossy pack on such a card.
- A floor over 0.01 on both, or no chat's reply to judge: the card is refused, because no figure on it would speak of the level.

The choice is made by these figures and never by a model's name. The floor stands beside the KL wherever a card's figures are printed, or "floor not measured".
The two results must not be the same digit for digit: that is one way of computing, run twice.

## The card and the bar

`quality --card REF CAND` compares a candidate's result with the lossless level's: the mean KL over the set's prefixes (192 of the raw texts, 179 of the chat's reply; each the KL of the reference's
20 likeliest tokens and the rest as one bin, a lower bound of the full divergence), the share of prefixes whose best token is the reference's, each
text's figures, and each task's accuracy beside the reference's and how many answers were the same. The card (`glyd-quality-card/1`) says
**publish** where all of these are within the level's bar, else **refuse** with the reasons (on a chat's reply **none**, above). A reference that is not the lossless level is refused;
a text or task the candidate lacks is a refusal, not a pass.

| Level | Mean KL at most | Best token the same at least | A task's accuracy at most this much under the lossless level's |
| :--- | --: | --: | --: |
| kestrel (6.5 bits) | 0.02 | 94% | 5 points |
| linnet (5.5) | 0.05 | 91% | 7.5 points |
| wren (4.5) | 0.08 | 86% | 10 points |
| hummingbird (experts at 2-3) | 0.12 | 90% | 10 points |

The bars come from what the levels' layouts measured on released models with `research/lossy-2026/kld_study.py` and the MoE study, against bf16:
six-bit codes 0.0048 to 0.0147 (the Qwen3.5, 3.6 and 3.8 cards; top-1 96.9% on Qwen3.8-27B), five-bit 0.0139 to 0.0373 (top-1 94.3%), four-bit
without calibration 0.0534 (top-1 88.9%, `benchmarks/weights/kld-q56-2026-10-09`), hummingbird's hb40 recipe 0.0831 (top-1 94.0%,
`benchmarks/weights/moe-quality-2026-10-10/nemotron-hummingbird`). Each bar is about 1.4 times the largest KL and three to four points under the
lowest agreement. Those studies read WikiText-2 with 64 to 128 tokens a position; the suite reads its own texts with 20. The first cards the suite
writes are the check of the bars against its own figures, and a bar that does not hold is changed in `levels.rs` with the cards that show it.
The task bars (5 points under the lossless level at kestrel, 7.5 at linnet, 10 at wren and hummingbird) have no measurement behind them: they
are a choice, held until the first cards' task figures, and changed the same way.

## Publish or refuse

`glyd-engine ship MODEL LEVEL DIR` runs the suite in its `quality` step: on the model's lossless level (or `--quality-ref FILE`, a result taken on a
GPU that holds the lossless level) and on the pack, with the floor of `--quality-floor FILE` where one was measured, and writes the card into the pack as `quality.json`, so it is uploaded with it, and as a
"Quality" section of the pack's README. Its `upload` step refuses a lossy pack whose `quality.json` is missing, is of another level, or says refuse.
A penguin pack needs no card: its weights are the release's, bit for bit (`glyd verify`).

A hummingbird pack goes the same way. Its experts are coded from a corpus pass's counts, not by a layout of every matrix, so `ship`'s pack step
takes the counts: `glyd-engine calibrate-experts MODEL usage.json`, then `glyd-engine ship MODEL hummingbird DIR --usage usage.json`. Its quality
step and the upload's refusal are every lossy level's.

## On random models, in the GPU job

The bars above are for released models, measured with the suite. The GPU job holds every level's arithmetic on a small random model of each family
with `glyd-engine levelcheck` (`glyd-engine/src/logits.rs`): the model at penguin and at each lossy level its family runs, the same tokens, and the
KL of the level's logits from penguin's against a threshold of that family and level, twice the family's first measured run. Qwen3.5, Gemma 4 and
the state-space case are held at kestrel, linnet and wren; DeepSeek-V4, Muse Spark, Kimi-K3, GLM-5.3-Flash, Qwen4 and the described layers' families with experts (Flint, Mellum, Command A+, Bienenelfe, Beam, MiMo, MiniMax, and Granite Swash beside its block levels) at hummingbird, on a directory the check makes with the two
commands above (the corpus pass over made-up documents). A level that does not load fails the check. A random model's weights do not compress as a
trained model's do, so these thresholds say nothing of a release: they catch a level whose kernels or packer changed.

Every family that runs at hummingbird is held there. A family whose directory a random model could not make or load would be printed as open
with what stops it, and fail the check the day it runs without a threshold (GLM-5.3-Flash's until its experts loaded by the layer kind's block).

## In `fit`

`glyd fit MODEL` prints, under the plan, one line a level: penguin is lossless; a lossy level shows its card's figures and verdict (a local pack's
`quality.json`, the level's pre-packed repo in the Hub cache, or the card in `cards/NAME-LEVEL.json`), the earlier figures of a card made before the
suite (KL from bf16 on WikiText-2, GSM8K against bf16, marked as having no verdict), or "not measured". `fit --json` has the same under `quality`.

## Comparisons at equal bits

The suite measures any server, so another format of the same model is measured the same way and its card taken against Glyd's lossless level, held
to the bar of the level of about its bits (`--level` names the format, `--bar` the level):

```bash
llama-server -m model-Q4_K_M.gguf --port 8001 &                 # about 4.9 bits a weight; wren is 4.53
glyd-engine quality --against http://127.0.0.1:8001 --engine llama.cpp --bits 4.89 --out q4km.json
glyd-engine quality --card ref.json q4km.json --level Q4_K_M --bar wren --out card-q4km.json
glyd-engine quality --table card-*.json                          # the cards side by side, by bits, as Markdown
```

The pairs: penguin (about 10.8 bits, lossless) against FP8 (8, vLLM `--quantization fp8` or a released FP8 checkpoint) and Q8_0 (8.5); kestrel
(6.53) against Q6_K (6.56); linnet (5.53) against Q5_K_M (about 5.7); wren (4.53) against Q4_K_M (about 4.9), Q4_0 (4.5) and a 4-bit AWQ checkpoint (about 4.2
with group 128). The token texts of the log-probabilities are compared as the servers give them; llama.cpp's shape (`logprobs.content[0].top_logprobs`)
and the completions API's (`logprobs.top_logprobs[0]`) are both read. Published comparisons live under `benchmarks/quality/`, each with its
commands, versions and logs; none is published until it was measured.
