# Releases against reference engines, greedy, token by token: Cosmos3-Edge and its FP8 release, Alpamayo 2 Edge, Unlimited-OCR-2, Mellum 2.1 (#842, from #549)

Four lines of #842's comment "From #549", five releases: greedy tokens of a release at the lossless level against an engine that implements its family, on the
earlier records' eight prompts (`../../rtx4080s-real-models-vs-vllm-2026-12-03`, `../../rtx4080s-granite-swash-3b-2026-12-05`), the same token ids
fed to both, 64 new tokens, five log-probabilities a place, the reference's own spread as the tolerance where it has one.

**Result. Four of the five ran; one release is refused by Glyd. (1) Cosmos3-Edge at penguin is within vLLM's own spread: against vLLM in float32 the
likeliest token is the same at 303 of 306 places and the largest difference of a log-probability is 0.472 nat, under the 0.565 that vLLM's bf16 run
is from its own float32 run (mean 0.051 against 0.051). Both engines make the same token ids of all eight prompts. (2) Cosmos3-Edge-FP8 is ModelOpt's
FP8 with one scale a tensor and static activation scales. Glyd decodes FP8 with block scales to bf16 at load; this form it does not read: `fit` and
the start plan it as lossless penguin, then the load ends at the first FP8 matrix (issue #990). vLLM reads it as stored. (3) Alpamayo 2 Edge at penguin
against vLLM's Cosmos3-Edge reader on the release's vision-language model: 209 of 211 places, mean 0.014 nat, largest 0.120, over the reference's own
0.076 on two prompts (0.120 and 0.084; at those tokens Glyd is 0.062 and 0.078 from vLLM's bf16 run). No engine masks the trajectory tokens of Edge, and it shows: on five of the eight
prompts both engines write trajectory tokens and nothing else (320 of 329 made tokens, the same in both). (4) Unlimited-OCR-2: vLLM 0.35.0 now reads
the release but refuses every prompt without a page image. SGLang 1.0.0 serves text prompts. Glyd at penguin against it: 284 of 288 places, mean 0.051,
largest 0.62, every parting a near tie. (5) Mellum 2.1 runs at penguin on one L4 with every expert on the GPU. The two references, each with 10 GB of
its bf16 weights in the computer's memory, are further from each other (198 of 203 places, mean 0.250, largest 3.84) than Glyd is from vLLM (200 of
204, mean 0.201, largest 4.24); against SGLang Glyd is at 165 of 171, mean 0.221, largest 5.22. Nothing moves to #841 or #840.**

Machine: the L4 test machine (AWS g6.2xlarge, one NVIDIA L4 23,034 MiB, sm_89, driver 620.70.06, 8 vCPU, 30 GiB of RAM). Every server ran in a
container of its own under the machine's GPU queue (`gpu-run`), one turn a release: Glyd, then the reference in bf16 (its own ids of the prompts,
then Glyd's ids twice), then in float32. The card had 0 MiB in use before every start; other work's containers without the card ran beside some
starts. Date: 2026-12-10, 07:23 to 10:07 UTC; the servers ran 08:23 to 10:07 (`runs.log`: each start's GPU and host memory, containers, times).

- Glyd: main at 4d754dad (v0.39.0 and what merged after it), the pass's build in the GPU job's image for sm_89 (sha256 of `glyd-engine`
  f2303671...). `glyd-engine serve MODEL:penguin --users 1 --ctx 8192 --no-draft --yes`, in `nvidia/cuda:13.0.3-devel-ubuntu24.04`, the Hub
  cache offline.
- vLLM 0.35.0, its official image `vllm/vllm-openai:v0.35.0` (sha256:626d4b15...; torch 2.14.0+cu132, transformers 5.25.1):
  `vllm serve SNAPSHOT --dtype bfloat16|float32 --max-model-len 8192 --max-logprobs 20 --enforce-eager --gpu-memory-utilization 0.85`, with
  `--limit-mm-per-prompt '{"image":0,"video":0}'` for the three vision-language releases and `--cpu-offload-gb 10` for Mellum. Eager mode (no
  compile, no CUDA graphs) keeps each start short; the bf16 runs repeat to the last digit where the prompt is computed the same way (below).
- SGLang 1.0.0, its official image `lmsysorg/sglang:v1.0.0-runtime` (sha256:3770a68e...; transformers 5.19.0, torch 2.14.1+cu130), for the two
  releases where vLLM gave no usable reference or a second one was wanted: `python3 -m sglang.launch_server --model-path SNAPSHOT --dtype
  bfloat16|float32 --context-length 8192 --disable-decode-cuda-graph --disable-prefill-cuda-graph --mem-fraction-static 0.8` (`--cpu-offload-gb 10`
  for Mellum), asked through its own `/generate` route (`scripts/ask_sglang.sh`, written in `ask.sh`'s form).
- No `trust_remote_code` anywhere. The Unlimited OCR repository holds Python files and a wheel; they came down with the release and were not run
  (`scripts/pull.sh` now leaves them).
- Models, public, no token, the Hub's revisions (`pull.log`): `nvidia/Cosmos3-Edge` 6afc1256 (released 2026-07-01; 7.7 GB read: the text model and
  generator in `transformer/`, the vision encoder), `nvidia/Cosmos3-Edge-FP8` 9a55df14 (2026-09-14; 4.9 GB), `nvidia/Alpamayo2-Edge` b92b6aa3
  (2026-08-12; 5.3 GB), `baidu/Unlimited-OCR-2` cb16b920 (2026-10-26; 6.9 GB with its other files), `JetBrains/Mellum2.1-12B-A2.5B-Instruct`
  f9626ec6 (2026-11-13; 24.3 GB). All deleted after the runs, with the packs Glyd made, both images and the work directory.

## Method

- Prompts: `prompts.jsonl`, the earlier records' eight byte for byte (four completions of 5 to about 1,700 tokens, four chats: one turn, a system
  message, three turns, a document of about 1,700 tokens).
- The same ids to both engines: Glyd's server was asked for each prompt's ids without running it (`POST /tokenize`: a chat through the model's
  template with the reply's turn opened, a completion with the tokenizer's special tokens; `scripts/tok.sh`), and those ids were then sent to every
  engine as a completion whose prompt is the array (`scripts/mkids.sh`; `ids/*-glyd.tok.jsonl`). Each vLLM server was also asked for its own ids of
  the eight prompts (`ids/*-vllm.tok.jsonl`); the first table of each `compare-*.txt` but Unlimited-OCR-2's holds them against Glyd's
  (vLLM refused that release's `/tokenize`, below).
- `temperature: 0`, 64 new tokens, five log-probabilities a place; stops are each engine's default (the release's end token).
- Compared as the earlier records (`scripts/compare.sh`, `stats.sh`, `summary_pairs.sh`, unchanged): the made tokens place by place, and over the
  places both engines reached with the same tokens before them (up to and including the first place they part) the likeliest token and the
  differences of the log-probabilities of the tokens both list. In nats, absolute.
- Tolerance: the reference's bf16 run against its own float32 run, the largest difference; Glyd held to it against the float32 run. Glyd's runs came
  first in each turn (their ids are what is fed). The rule was fixed before any run; Cosmos3-Edge's figure was taken before Glyd's were looked at,
  the other releases' came out of the same report as Glyd's. A second pass of the same ids
  on the same bf16 server is also given: there each prompt is read from the server's prefix cache, so it is another path of the arithmetic.

## The figures

| A | B | Prompt ids the same | All 64 tokens the same | Likeliest the same / places | Mean | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cosmos3-Edge** (`compare-c3.txt`) | | | | | | | |
| vLLM float32 | vLLM bf16 | 8/8 | 4/8 | 290/294 | 0.0507 | 0.2637 | **0.5646** (the tolerance) |
| vLLM bf16 | vLLM bf16, second pass | 8/8 | 8/8 | 454/454 | 0 | 0 | 0 |
| vLLM float32 | Glyd penguin | 8/8 | 5/8 | 303/306 | 0.0513 | 0.2675 | **0.4720** |
| vLLM bf16 | Glyd penguin | 8/8 | 5/8 | 308/311 | 0.0548 | 0.3125 | 0.7183 |
| **Alpamayo 2 Edge** (`compare-alp.txt`) | | | | | | | |
| vLLM float32 | vLLM bf16 | 8/8 | 6/8 | 204/206 | 0.0130 | 0.0607 | **0.0757** (the tolerance) |
| vLLM bf16 | vLLM bf16, second pass | 8/8 | 8/8 | 329/329 | 0 | 0 | 0 |
| vLLM float32 | Glyd penguin | 8/8 | 6/8 | 209/211 | 0.0141 | 0.0600 | **0.1198** |
| vLLM bf16 | Glyd penguin | 8/8 | 6/8 | 210/212 | 0.0150 | 0.0618 | 0.0909 |
| **Unlimited-OCR-2** (`compare-ocr.txt`) | | | | | | | |
| SGLang bf16 | SGLang bf16, second pass | 8/8 | 7/8 | 450/451 | 0.0001 | 0 | 0.0647 |
| SGLang bf16 | Glyd penguin | 8/8 | 4/8 | 284/288 | 0.0515 | 0.2499 | 0.6234 |
| **Mellum 2.1** (`compare-mel.txt`) | | | | | | | |
| vLLM bf16 | vLLM bf16, second pass | 8/8 | 7/8 | 319/320 | 0.0446 | 0.6404 | 2.2388 |
| SGLang bf16 | SGLang bf16, second pass | 8/8 | 6/8 | 330/332 | 0.1344 | 0.8961 | 3.4362 |
| vLLM bf16 | SGLang bf16 | 8/8 | 3/8 | 198/203 | 0.2499 | 1.9687 | 3.8437 |
| vLLM bf16 | Glyd penguin | 8/8 | 4/8 | 200/204 | 0.2014 | 1.8081 | 4.2377 |
| SGLang bf16 | Glyd penguin | 8/8 | 2/8 | 165/171 | 0.2211 | 1.5410 | 5.2165 |

Where the likeliest token parts (the reference's margin between its two likeliest; Glyd's; nats):

| Release, reference | Prompt, place | Reference's margin | Glyd's margin |
| :--- | :--- | ---: | ---: |
| Cosmos3-Edge, vLLM float32 | chat-short 2; chat-system 60; chat-long 30 | 0.026; 0.016; 0.065 | 0.125; 0.25; 0 |
| Cosmos3-Edge, vLLM bf16 | c-short 4; chat-short 2; chat-system 40 | 0.3125; 0; 0 | 0.25; 0.125; 0.125 |
| Alpamayo 2 Edge, vLLM float32 | c-long 8; chat-long 0 | 0.0012; 0.0082 | 0; 0 |
| Unlimited-OCR-2, SGLang bf16 | c-short 2; c-code 9; c-long 4; chat-long 13 | 0; 0.125; 0.0625; 0.1875 | 0.125; 0; 0.1875; 0.0625 |
| Mellum 2.1, vLLM bf16 | c-short 21; c-list 27; c-long 18; chat-long 31 | 0.125; 0.75; 0.25; 0.375 | 0; 0; 0.125; 0.125 |
| Mellum 2.1, SGLang bf16 | c-short 3; c-list 27; c-long 22; chat-system 4; chat-turns 13; chat-long 28 | 0; 0.375; 0.125; 0.125; 0.125; 0 | 0.25; 0; 0.625; 0.1875; 0.3125; 1.125 |

- **Cosmos3-Edge.** Glyd is within the tolerance on all eight prompts, and nearer to vLLM's float32 run than vLLM's own bf16 run is at its largest.
  Every parting from float32 is at a margin of 0.016 to 0.065 nat there. On `c-short` Glyd and vLLM in float32 both make 13 tokens and stop; vLLM
  in bf16 parts from both at place 4 and runs to 64. vLLM in bf16 parts from its own float32 run at four places of the same kind.
- **Alpamayo 2 Edge.** No engine reads Alpamayo 2 Edge (vLLM reads Super only). The reference is vLLM's Cosmos3-Edge reader on the release's own
  vision-language model: its 670 tensors under Cosmos3-Edge's names, bit for bit, the action expert's 237 left out, `config.json` the release's
  `vlm_config` (`scripts/alpamayo_vlm.py`). Glyd is over the tolerance on two prompts: `chat-system` place 1 (0.120: token 1049 at -7.008 in
  float32, -6.950 in vLLM bf16, -6.888 in Glyd) and `chat-long` place 0 (0.084: token 133571 at -2.905, -2.899 and -2.821). The other six are under it,
  and the distributions are otherwise the same. Recorded as over; the tolerance is not moved. Both partings are among trajectory bins whose two
  likeliest are within 0.008 nat in float32 and equal in both bf16 runs.
- **The trajectory tokens.** The knowledge base says an engine masks Alpamayo 2's trajectory tokens' logits and Glyd does not. That engine is
  vLLM's reader of Super; Glyd masks Super's too since its description says so (`Head::masked`). Edge has no reader that masks, and Glyd does
  not. Here the reference does not mask either, so the comparison holds Glyd to the unmasked model, and it shows in what both write
  (`load.txt`, `scripts/traj.sh`): the four completions and the long chat are trajectory tokens from the first place to the 64th (`<i2487>` again
  and again on `c-short`), in Glyd, vLLM bf16 and vLLM float32 alike; the three short chats are text (2 to 4 tokens). A reader that masked them
  would write other replies to five of the eight prompts; that was not measured.
- **Unlimited-OCR-2.** vLLM 0.35.0 with transformers 5.25.1 now reads the release's config (vLLM 0.30.0 could not), loads it, and refuses every
  prompt and every `/tokenize` without an image: "Unlimited-OCR-2 requires <PAGE><image> for every page and at least one image." Its float32 start
  failed on the L4 (Triton out of shared memory, 131,072 of 101,376 bytes). SGLang serves text prompts. Its float32 start fails (its rmsnorm kernel
  takes no float32), so there is no float32 tolerance, and its own spread is one tie between its two passes. Every parting from Glyd is a near tie:
  SGLang's margins 0 to 0.19 nat. The two long prompts, 1,667 and 1,681 tokens, are past the local window of 128, so remote blocks are picked in
  both engines. The chats are Glyd's plain turns: the release has no chat template.
- **Mellum 2.1.** No float32 reference here: 48 GB. The references' spread is each one's two passes and the two against each other. The large
  differences are on tokens far below the chosen one. The chosen token's own log-probability differs from vLLM's by 0 to 0.063 on average per
  prompt. Glyd's largest, 4.24 against vLLM and 5.22 against SGLang, are at `chat-long` place 12, where the second token's log-probability is -4.39
  in vLLM, -6.63 in vLLM's second pass, -3.41 in SGLang and -8.63 in Glyd: that one place spans 3.2 nat among the references' own paths and Glyd is
  2.0 beyond the farthest. At `c-list` place 27 Glyd ties the two likeliest (386 and 6232, -1.170 each), where vLLM has 6232 ahead by 0.75 and
  SGLang by 0.375. Measured, not judged: this release's references disagree with each other by as much.
- **Cosmos3-Edge-FP8.** Its root `config.json` is the bf16 release's. The quantization (ModelOpt 0.44, FP8_FP8: 336 matrices F8_E4M3 with a
  scalar F32 `weight_scale` and a static `input_scale`) is said only in `hf_quant_config.json` and `transformer/config.json`. Glyd's `fit` plans
  "penguin (6.1 bits) ... lossless: every weight is the release's". The start says "read as stored ... about 10.8 bits per weight, lossless" and
  ends at `layers.0.self_attn.to_q.weight: F8_E4M3, and config.json gives no quantization_config.weight_block_size for its scales`
  (`load.txt`). The question asked, as stored or decoded: Glyd's loader decodes FP8 matrices with block scales (`X.weight_scale_inv`, the config's
  `weight_block_size`) to bf16 when it reads them; a scale a tensor it does not read. Issue #990 holds the reproduction. vLLM reads the release as
  stored (`CutlassFP8ScaledMMLinearKernel` on 112 products, activations quantized with the static scales; float32 refused for this method). Fed
  Cosmos3-Edge's ids (the same `tokenizer.json` and template), vLLM's FP8 run against vLLM on the bf16 release: 144 of 151 places, 1 of 8 replies
  the same, mean 0.283, largest 2.26. Its own second pass parts on the two long prompts (largest 2.22) (`compare-c3fp8.txt`). That is the
  reference's spread a reading of this file by Glyd would be held to.
- Tokens: Glyd and vLLM make the same ids of all eight prompts, chat templates included, on Cosmos3-Edge, its FP8 release, Alpamayo 2 Edge and
  Mellum 2.1.

## Glyd on the L4

`fit.txt`: penguin at 32,768 tokens for all five. Each start in `load.txt`: Cosmos3-Edge packed once in 38 s (3.2 GB), ready in 40 s, 2.5 GiB of
weights, 3,984 MiB of the card in use with the model loaded; Alpamayo 2 Edge packed in 36 s, ready in 39 s, 4,034 MiB; Unlimited-OCR-2 read as
stored, ready in 58 s, 4,916 MiB; Mellum 2.1 read as stored, 15.2 GiB of weights loaded at about 10.8 bits a weight, every expert on the GPU,
ready in 3 min 30 s, 16,536 MiB. The knowledge base says penguin of Mellum was refused on one GPU until pull request 836, which let the experts
the GPU does not hold go to the expert cache in the computer's memory; on this card none had to, so that path did not run here. The references with
10 GB offloaded: vLLM ready in 258 s (10.12 GB of parameters on the host, 15.4 GiB of the host's memory in use), SGLang in 245 s.

## What it does not say

- One start of each engine a release, and the second pass of each bf16 reference; Glyd was not started twice. The ready times are single samples,
  not a speed measurement.
- Only penguin; the lossy levels were not run. Only text prompts: Glyd refuses images for Unlimited OCR and the two Cosmos3-shaped releases'
  towers are left by name, so no image prompt went to either engine.
- Unlimited-OCR-2's reference is SGLang's text-only path alone, with no float32 run. Mellum's has no float32 run. Its references ran with part of
  their weights on the host, where Glyd held everything on the card, so the arithmetic of the two sides differs in where it ran as well as how.
- Alpamayo 2 Edge's reference is a reader of Cosmos3-Edge given the release's tensors; the action expert and the trajectory decoding did not run.
- Cosmos3-Edge-FP8 did not run in Glyd (#990).
- vLLM ran eager; its compiled path with CUDA graphs was not compared.

## Files

- `README.md`; `prompts.jsonl`; `compare-c3.txt`, `compare-c3fp8.txt`, `compare-alp.txt`, `compare-ocr.txt`, `compare-mel.txt` (each pair's totals and
  each prompt's line; the ids table first); `ids/` (the ids Glyd made and fed, and vLLM's own); `load.txt` (each start's lines, the references'
  backends, refusals and failures, the trajectory tokens); `runs.log`; `fit.txt`; `pull.log`.
- `scripts/`: `run.sh` (one release's turn of the GPU queue: Glyd, the reference in bf16 and in float32, or SGLang's), `all.sh`, `session.sh` (one
  server, the ids asked, the server stopped), `tok.sh`, `mkids.sh`, `ask.sh`, `ask_sglang.sh`, `compare.sh`, `stats.sh`, `summary_pairs.sh`,
  `report.sh`, `tokcmp.sh`, `traj.sh`, `alpamayo_vlm.py`, `pull.sh`, `fit.sh`.
- Not in the tree: each run's made tokens with their log-probabilities and raw replies (`RUN.gen.jsonl`, `RUN.raw.jsonl`), which go with the pull
  request.

Discarded: the first start of each kind that did not come up for a reason of the scripts', not of an engine: the queue's script took the work
directory's variable as its own (the Glyd start found no model); the Cosmos3 repos' root files missing (the download command took several
patterns as file names); vLLM's Cosmos3-Edge reader finding no weights until Alpamayo's renamed tensors were put in `transformer/`, where its
release pattern looks; SGLang refusing `--disable-cuda-graph` (renamed in 1.0). Each was run again as written above.
