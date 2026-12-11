# Greedy tokens against a reference implementation: Nanbeige, Dory, Domyn Edge and Granite Swash (#842, from #552 and #549; 2026-12-10)

The lines of #842 "Nanbeige and Dory: greedy tokens against a reference implementation" (from #552) and, of #549's list in the same issue, Domyn
Edge and Granite Swash 2B. Granite Swash's other release, granite-swash-3b-a600m, was compared with vLLM on 2026-12-05
(`../../rtx4080s-granite-swash-3b-2026-12-05`) and was not run again. The method is that record's: the same eight prompts (`prompts.jsonl`, the
earlier records' file byte for byte), greedy, 64 new tokens, five log-probabilities a place, every engine given the same token ids, the earlier
records' comparison scripts unchanged.

**Result. On each of the four releases, given the same token ids, Glyd at penguin and a reference engine that implements the family natively make
the same 64 tokens on 3 to 5 prompts of 8 and the same likeliest token at 98.4 to 99.4% of the places compared. Where the two part first it is a near
tie at every place but one: Glyd's two likeliest are equal or one or two steps of its bf16 logits apart, and the reference's margin is at most 0.33
nat.
Against the reference's own float32 run, Glyd is as close as the reference's bf16 run on Granite Swash (vLLM), as close as SGLang on Nanbeige
(llama.cpp in float32), and somewhat further than the reference's bf16 run on Dory (vLLM: mean 0.066 against 0.048 nat, 99th percentile 0.32
against 0.23) and on Domyn Edge (llama.cpp, which keeps its activations in float32: 0.048 against 0.012). The one place that is not a near tie is
in Nanbeige's long completion: in a repetition the model has fallen into, Glyd gives the repeated token 2.2 to 2.5 nats more than SGLang and both
llama.cpp runs, which agree with each other (place 62; 0.4 to 1.0 more at place 53). Opened as #991, cause not found. Nothing in the engine was
changed.**

Found on the way, of the references: vLLM 0.35.0 builds Domyn Edge's config only with the repository's own code, so llama.cpp was its reference;
SGLang 1.0.0 has no float32 path for Nanbeige and made other tokens on one prompt of eight from one start to the next; vLLM 0.35.0 runs Dory in
float32 on these cards only with its FlexAttention backend and stopped after a few requests each start, so Dory's float32 run has 7 of the 8
prompts. Of Glyd: two builds of the same commit on two sm_89 cards differ from each other on Dory as much as either differs from vLLM (5 of 8
prompts the same, mean 0.068), where vLLM on the two cards makes the same tokens (mean 0.013). Of the releases: Dory's readers' differing defaults
do not come into its release (it sets both); Domyn Edge's release repeats itself on short plain completions in both engines alike.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60 GiB of RAM, Ubuntu 26.04.1, kernel 7.0.0-44.
Dory's float32 runs and the runs beside them: one NVIDIA L4 (23,034 MiB, driver 620.70.06, sm_89 as the 4080 SUPER), AWS g6.2xlarge, Ubuntu 24.04.
Date: 2026-12-10, 07:27 to 09:39 UTC. Every GPU process went through the machine's GPU queue (`gpu-run`: the GPU lock, CI's GPU job first), one
engine on the card at a time; each session's log (`runs/`) has the containers and the card's memory at its start and end. CI's CPU jobs ran on the
4080 SUPER's machine meanwhile (one-minute load average 17 to 50), and a CI test binary held 250 to 410 MiB of its card at some starts.

Engines:

- Glyd: main at 4d754dad6 (v0.39.0 and what merged since), built on the machine in the GPU job's image (`scripts/build.sh`: `cargo build --release
  --locked -p glyd-engine`, `GLYD_ENGINE_ARCHS=89`, no LTO; sha256 of the binary 804e826b4ad6f489...). On the L4, the build of the same commit made
  there for this pass. `glyd-engine serve REPO:penguin --users 1 --ctx 4096 --no-draft`.
- vLLM 0.30.0 with torch 2.13.0 and transformers 5.18.0, as installed on the 4080 SUPER's machine (read only, in the GPU job's image), as the
  earlier records ran it: Granite Swash.
- vLLM 0.35.0, the official image `vllm/vllm-openai:v0.35.0-x86_64` (image 2bc6605febd2; the same release's `v0.35.0` on the L4): Dory.
- SGLang 1.0.0, the official image `lmsysorg/sglang:v1.0.0-runtime` (image 3770a68e2125): Nanbeige.
- llama.cpp build 13151 (f7c9e791e), the official image `ghcr.io/ggml-org/llama.cpp:full-cuda` (image 4a4b0472839d): its converter wrote GGUF files
  from the releases (`scripts/convert.sh`, `convert.log`), `llama-server` served them: Domyn Edge, and Nanbeige's second reference.

No reference ran a repository's own code: no `trust_remote_code`, and no Python file of any repository was fetched (`scripts/pull.sh` takes the
JSON, safetensors, template and tokenizer files only). Nothing was installed on either machine.

The downloads (`pull.log`, `pull-l4.log`; public, no token, into the work directory's own Hub cache): granite-swash-2b (revision af1e3227)
4,296,128,364 bytes in 29 s; Nanbeige4.2-3B (b82e54bd) 8,360,887,509 in 40 s; Dory1.0-4B-BF16 (ee517dd3) 7,967,785,275 in 43 s, and on the L4;
Domyn-Edge-Teacher-IF-delooped (cb1e7e19) 7,873,637,415. The releases, the GGUF files, the images pulled for this and the build were deleted when
the work was done.

## How

`scripts/pair.sh NAME REPO KIND MODEL "BF16 ARGS" "F32 ARGS"` for each release (`scripts/swash2.sh` for Granite Swash: the same steps), each
session `scripts/session.sh` in the queue:

1. Glyd at penguin on the eight prompts as text (`ask.sh`): four completions and four chats through the release's template as Glyd renders it (the
   templates' defaults; Nanbeige's, Dory's and Domyn Edge's think first). The token ids Glyd fed are kept.
2. Those ids written as eight completions (`prompts-NAME-ids.jsonl`, in this directory) and given to: the reference in bf16; Glyd again; the
   reference from a second start; the reference in float32 where it runs. vLLM and Glyd take them as `prompt` of `/v1/completions` (`ask.sh`),
   SGLang as `input_ids` of `/generate` (`ask_sglang.sh`), llama.cpp as `prompt` of `/completion` (`ask_llama_ids.sh`). Every reference reports the
   number of ids it was fed: equal to Glyd's on every prompt.
3. `compare.sh`, `stats.sh`, `summary_pairs.sh` over each pair: prompt ids the same; all 64 tokens the same; over the places both engines reached
   with the same tokens before them (up to and including the first differing place), the likeliest token the same, and the absolute differences of
   the log-probabilities of the tokens both list; at the first differing place, each engine's margin between its two likeliest.

The tolerance of each release is its reference's own spread: the reference's bf16 run against its float32 run. In the tables, differences are in
nats, absolute; the largest is often of a token deep in the tail (log-probability -13 against -12), where the 99th percentile is not.

## Granite Swash: ibm-granite/granite-swash-2b (released 2026-07-01)

GraniteSWAForCausalLM: 24 layers (every fourth full attention, the rest a window of 128), width 2,560, 20 heads over 4, Granite's four multipliers
all set (embedding 12, attention 1/128, residual 0.28, logits 10), tied embeddings, no chat template (Glyd writes a chat as plain `user:` and
`assistant:` turns, as the 3B record found). Reference: vLLM 0.30.0, whose `GraniteSWAForCausalLM` is its Granite model, `--dtype bfloat16|float32
--gpu-memory-utilization 0.85 --max-model-len 4096 --max-logprobs 20`; the float32 run fits this card (13.3 GB in use). `compare-swash2.txt`.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM bf16 | vLLM bf16, a second start | 8/8 | 8/8 | 448/448 | 0 | 0 | 0 | 0 |
| vLLM float32 | vLLM bf16 (the tolerance) | 8/8 | 5/8 | 383/386 | 0.0448 | 0.0330 | 0.1870 | 0.3166 |
| vLLM bf16 | Glyd penguin | 8/8 | 5/8 | 387/390 | 0.0445 | 0.0089 | 0.2497 | 0.4992 |
| vLLM float32 | Glyd penguin | 8/8 | **7/8** | 419/420 | 0.0452 | 0.0335 | 0.1908 | 0.3307 |
| Glyd, the text | Glyd, the ids | 8/8 | 8/8 | 448/448 | 0 | 0 | 0 | 0 |

- Against vLLM's float32 run Glyd is as close as vLLM's own bf16 run: mean 0.0452 against 0.0448, 99th percentile 0.191 against 0.187, largest
  0.331 against 0.317, and the float32 run's 64 tokens on 7 prompts where vLLM's bf16 run makes them on 5.
- Where Glyd and vLLM bf16 part first, both engines are at a tie or one step of the logits (0.125): `c-short` place 39 (vLLM's margin 0.125,
  Glyd's 0), `c-list` 62 (0 and 0), `c-long` 30 (0 and 0.125). Where Glyd and vLLM float32 part (`c-short` 35), float32's margin is 0.014, Glyd's 0.

## Dory: nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (released 2026-10-16)

72 blocks (attention and MLP alternate; every fourth attention full, the rest a window of 1,024), width 2,560, 16 heads of 256 over 4, the nGPT
residual and weightless L2 norms, 16 input blocks, 40 run twice, 16 output blocks, a KV cache a pass. Reference: vLLM 0.35.0's `DoryForCausalLM`
with its own `DoryConfig`, `--dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 4096 --max-logprobs 20`. transformers, the family's
other native reader, was not run.

- **The defaults the readers disagree on do not come into this release.** Its `config.json` sets `initializer_range` 0.0177 and
  `n_recurrent_loops` 2. vLLM 0.35.0's `DoryConfig`, whose own defaults are 0.02 and 1, read both from the file (`configs.txt`, `scripts/configs.sh`:
  0.0177, 2, `per_loop`, 16 / 40 / 16 blocks, window 1,024, no gate scale, so the hidden size's). Glyd requires both set and reads the same values.
- **The first attention's input.** vLLM gives the first block the embedding row as it is; Glyd, as transformers, its L2 norm. The release's
  embedding rows have norms 0.9996 to 1.0013 (all 131,072; those of the 862 tokens of the prompts 0.9997 to 1.0007; `dory-embed.txt`, read in
  float32 from the file), so the two inputs differ by at most 0.13% in scale, under one step of bf16: not a cause of what follows.
- **vLLM's float32 run.** It does not fit the 16 GB card (out of memory at load; `--cpu-offload-gb 8` moved none of Dory's layers). On the L4 its
  default attention (Triton) needs 116,992 bytes of shared memory a block in float32 with heads of 256, where sm_89 has 101,376. With
  `--attention-backend FLEX_ATTENTION` and `--max-model-len 2048` (4,096 leaves too little room for the cache) it runs, but each start stops after
  three or four requests (torch's recompile limit of 16 is passed): the four completions came from one start, three chats from a second
  (`scripts/l4_chats.sh`), and `chat-long` has no float32 run. `failures.txt` has each failure's lines. The bf16 run beside it on the L4 is vLLM's
  default backend, so the tolerance holds the change of backend too.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM bf16 | vLLM bf16, a second start | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |
| vLLM bf16 | vLLM bf16 on the L4 | 8/8 | 8/8 | 512/512 | 0.0133 | 0 | 0.1988 | 0.4176 |
| vLLM float32, L4 | vLLM bf16, L4 (the tolerance; 7 prompts) | 7/7 | 5/7 | 370/372 | 0.0477 | 0.0319 | 0.2321 | 0.8339 |
| vLLM bf16 | Glyd penguin | 8/8 | 4/8 | 339/343 | 0.0850 | 0.0604 | 0.3834 | 0.6848 |
| vLLM bf16, L4 | Glyd penguin, L4 | 8/8 | 3/8 | 299/304 | 0.0818 | 0.0542 | 0.4278 | 0.6223 |
| vLLM float32, L4 | Glyd penguin | 7/7 | 4/7 | 306/309 | 0.0658 | 0.0465 | 0.3220 | 0.9860 |
| vLLM float32, L4 | Glyd penguin, L4 | 7/7 | 5/7 | 346/348 | 0.0708 | 0.0469 | 0.3742 | 0.9235 |
| Glyd penguin | Glyd penguin, L4 | 8/8 | 5/8 | 443/446 | 0.0681 | 0.0397 | 0.3965 | 1.3121 |
| Glyd, the text | Glyd, the ids | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |

- Glyd is further from vLLM's float32 run than vLLM's bf16 run is (mean 0.066 and 0.071 against 0.048; 99th percentile 0.32 and 0.37 against
  0.23), and makes the float32 run's 64 tokens as often (4 and 5 of 7, vLLM bf16 5). The largest, 0.92 to 0.99, is at `c-code` place 51, where all
  runs give the made token -0.000 and the difference is of tokens at -12 to -14.
- Where Glyd and vLLM bf16 part first: `c-short` place 26 (vLLM's margin 0.017, Glyd's 0), `c-list` 23 (0.116, 0), `c-long` 3 (0.052, 0.0625),
  `chat-long` 31 (0.066, 0). Against float32: `c-list` 23 (0.113, 0), `c-long` 3 (0.105, 0.0625), `chat-short` 24 (0.025, 0). Near ties in both.
- **Glyd differs from itself across the two cards** as much as from vLLM: the 4080 SUPER's build and the L4's (the same commit, both sm_89) make
  the same 64 tokens on 5 of 8 prompts, mean 0.068, where vLLM's two runs make the same tokens on 8 of 8, mean 0.013. Each Glyd run repeats itself
  on its own card (the text and the ids runs are equal to the last digit). Why it depends on the card was not looked into.

## Domyn Edge: domyn/Domyn-Edge-Teacher-IF-delooped (released 2026-11-30)

DomynEdgeForCausalLM: 36 layers, sandwich norms, a weightless q norm and a weighted k norm, no rotary embedding on the full-attention layers (heads
of 256) and rope on the windowed ones (1,025 keys, heads of 64), width 2,560, 32 heads over 8, tied embeddings.

- **vLLM is not a reference for this release without the repository's code.** vLLM 0.35.0 has `DomynEdgeForCausalLM`, but the release's model
  type `domynedge` is in neither vLLM's config classes nor transformers': vLLM builds its config only with `trust_remote_code` (the repository's
  `configuration_domynedge.py`). Not used.
- **llama.cpp implements it natively** (its `domyn-edge` architecture). Its converter wrote the release as GGUF in bf16 and in float32: its code
  reads the config with `trust_remote_code=False`, where transformers lacks the model type the file `config.json`, and the tokenizer by its class
  name. `llama-server -m FILE -ngl 99 -c 4096 -np 1`; the float32 file with 24 of 36 layers on the card (`-ngl 24`), the rest on the CPU, once with
  llama.cpp's default f16 KV cache and once with a float32 one (`-ctk f32 -ctv f32 -fa off`).
- llama.cpp keeps its hidden states in float32 between operations, and its float32 file holds the same bf16 values as its bf16 file: its bf16 run
  differs from its float32 run only in the products' inputs. So its own spread measures less of bf16 than the spread of an engine that keeps its
  activations in bf16, as Glyd, vLLM and SGLang do. `compare-domyn.txt`, `perprompt-domyn.txt`.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp bf16 | llama.cpp bf16, a second start | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |
| llama.cpp float32 | llama.cpp bf16 (the tolerance) | 8/8 | 8/8 | 512/512 | 0.0124 | 0.0025 | 0.1805 | 0.2494 |
| llama.cpp float32, float32 cache | llama.cpp bf16 | 8/8 | 8/8 | 512/512 | 0.0114 | 0.0026 | 0.1545 | 0.2134 |
| llama.cpp bf16 | Glyd penguin | 8/8 | 5/8 | 365/368 | 0.0594 | 0.0307 | 0.4350 | 0.6599 |
| llama.cpp float32 | Glyd penguin | 8/8 | 5/8 | 365/368 | 0.0484 | 0.0304 | 0.2712 | 0.4619 |
| llama.cpp float32, float32 cache | Glyd penguin | 8/8 | 5/8 | 365/368 | 0.0501 | 0.0309 | 0.3016 | 0.5278 |
| Glyd, the text | Glyd, the ids | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |

- Glyd is further from llama.cpp's float32 run than llama.cpp's bf16 run is (mean 0.048 against 0.012, 99th percentile 0.27 against 0.18), and
  about as far as vLLM's bf16 run is from its float32 on Granite Swash and Dory above (0.045 and 0.048; 0.19 and 0.23). The difference is even over
  the prompts (a prompt's mean 0.021 to 0.094, the long ones no further than the short), so the long prompts' window (1,709 and 1,731 tokens, past
  1,025 keys) adds nothing visible.
- Where they part (the same three places against bf16 and float32): `c-short` place 5, `chat-system` 36, `chat-turns` 4. Glyd's two likeliest are
  equal at each (margin 0); llama.cpp float32's margins are 0.074, 0.161 and 0.079.
- **The release repeats itself on short plain completions, in both engines alike**: `c-short` makes " is is is is is mus mus mus ...", `c-list` "5, 5,
  5, ...", `c-code` its docstring again and again; llama.cpp makes the same text from the same ids. The chats (through the template) and the long
  completion read well. Not a fault of either engine.

## Nanbeige: Nanbeige/Nanbeige4.2-3B (released 2026-07-21)

22 Llama-style layers run twice (the final norm between the passes, a KV cache a pass), width 3,072, 48 heads over 8, rope theta 7e7, untied head.

- **References.** SGLang 1.0.0 implements it natively (`NanbeigeForCausalLM` with its own `NanbeigeConfig`: `num_loops` 2 and
  `skip_loop_final_norm` false read from the file, `configs.txt`): `--dtype bfloat16 --mem-fraction-static 0.8 --context-length 4096
  --disable-radix-cache`. vLLM serves it only through its transformers backend with the repository's code: not used. llama.cpp implements it natively
  too (its `nanbeige` architecture with `num_loops`); its converter read the tokenizer from `tokenizer.model`. llama.cpp as for Domyn Edge, the float32
  file with 15 of 22 layers on the card (`scripts/nanb_llama.sh`).
- **SGLang has no float32 run**: with `--dtype float32` (and `--attention-backend triton --cpu-offload-gb 8`) its RMS norm kernel stops the load
  ("failed to dispatch data type Float", `failures.txt`). The float32 reference of this release is llama.cpp's.
- **SGLang is not repeatable from start to start**: its second start made other tokens on `c-short` from place 39 (margin 0.25 in the first start, a
  tie in the second); the other seven prompts are equal to the last digit. llama.cpp's two starts are equal.

| A | B | Prompt ids the same | All tokens the same | Likeliest the same / places | Mean | Median | 99th percentile | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang bf16 | SGLang bf16, a second start | 8/8 | 7/8 | 487/488 | 0.0055 | 0 | 0.1804 | 0.3748 |
| llama.cpp bf16 | llama.cpp bf16, a second start | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |
| llama.cpp float32 | llama.cpp bf16 | 8/8 | 8/8 | 512/512 | 0.0162 | 0.0065 | 0.2262 | 0.5094 |
| llama.cpp float32, float32 cache | llama.cpp bf16 | 8/8 | 8/8 | 512/512 | 0.0161 | 0.0063 | 0.2166 | 0.5000 |
| SGLang bf16 | llama.cpp bf16 | 8/8 | 5/8 | 416/419 | 0.0764 | 0.0560 | 0.3074 | 0.8431 |
| llama.cpp float32, float32 cache | SGLang bf16 (the tolerance) | 8/8 | 5/8 | 416/419 | 0.0798 | 0.0606 | 0.3157 | 0.8615 |
| SGLang bf16 | Glyd penguin | 8/8 | 5/8 | 427/430 | 0.0809 | 0.0031 | 0.3750 | 0.7500 |
| llama.cpp bf16 | Glyd penguin | 8/8 | 5/8 | 491/494 | 0.0798 | 0.0525 | 0.3677 | 2.4836 |
| llama.cpp float32, float32 cache | Glyd penguin | 8/8 | 5/8 | 491/494 | 0.0811 | 0.0544 | 0.3793 | **2.4397** |
| Glyd, the text | Glyd, the ids | 8/8 | 8/8 | 512/512 | 0 | 0 | 0 | 0 |

- Glyd and SGLang are equally far from llama.cpp's float32 run: mean 0.081 and 0.080, 99th percentile 0.38 and 0.32, a prompt's mean 0.067 to
  0.123 and 0.070 to 0.403 (`perprompt-nanb.txt`). Glyd and SGLang agree with each other more closely than either with llama.cpp at most places
  (median 0.003, against 0.054 and 0.061). The tolerance here is SGLang's distance from llama.cpp's float32 run, not one engine's own spread:
  llama.cpp's own (0.016) measures little of bf16, as for Domyn Edge.
- Where Glyd and SGLang part first: `c-short` place 60 (SGLang's margin 0.25, Glyd's 0), `c-list` 47 (0, 0.25), `c-long` 0 (0.25, 0.5). At
  `c-long` place 0 SGLang is the one apart: Glyd and llama.cpp in float32 choose " random" (given the same ids as one prompt, Glyd -1.292,
  llama.cpp float32 -1.249), SGLang " hold" by 0.25.
- Where Glyd and llama.cpp float32 part first: `c-short` place 60 (llama.cpp's margin 0.32, Glyd's 0), `chat-system` 49 (0.15, 0), and `c-long`
  place 62, where Glyd's margin is 1.625: the one place of this pass that is not a near tie. Below.

### Nanbeige's long completion: a repetition, places 50 to 63 (#991)

The long completion falls into a repetition ("## On random models, in the GPU job" and an "s" line, again and again). At place 62 the text is the
third "## On random", and the next token decides whether the repetition goes on. Each engine was given the prompt and Glyd's own first K made
tokens as one prompt, one token asked (`scripts/force.sh`; `force-nanb.txt` has all eleven places), so all read the same ids at the same place:

| K | Glyd, as one prompt | Glyd, as made step by step | SGLang bf16 | llama.cpp bf16 | llama.cpp float32, float32 cache |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 0 | " random" -1.292, " level" -1.792 | the same | " hold" -1.269, " random" -1.519 | " random" -1.124, " level" -1.751 | " random" -1.249, " level" -1.653 |
| 53 | " GPU" -0.839, " **" -1.839 | " GPU" -0.380, " **" -2.505 | " GPU" -1.249, " **" -1.624 | " GPU" -1.347, " **" -1.644 | " GPU" -1.317, " **" -1.607 |
| 62 | " models" -0.330, " section" -1.830 | " models" -0.262, " section" -1.887 | " section" -0.740, "s" -1.240, " models" -2.740 | "s" -0.861, " section" -1.061 | " section" -0.923, "s" -1.061, " models" -2.511 |

- At places 26, 50, 51, 52, 56, 60, 61 and 63 Glyd is within about 0.2 of the three references. At 53 and 62 it gives the repeated token much more
  weight (2.2 to 2.5 nats at 62, " models"), in a prompt's pass as step by step, where the three references agree with each other within 0.25. The
  cause is Glyd's; it was not found. `chat-long`, a prompt of 1,819 tokens, makes the same 64 tokens as llama.cpp in float32: it is not a fault of
  long prompts as such.
- The layer check on the release's own tensors along these 1,871 ids (`scripts/kc.sh`: `kindcheck nanbeige --dir SNAPSHOT --sequence --ctx 2048
  --chunk 1872 --steps 4`, every layer on the GPU against the CPU float32 reference) did not finish in 34 minutes on the machine while CI's jobs ran,
  and was stopped (`kindcheck-nanb-clong62.txt`). Carried to #991 with the reproduction.
- Found on 2026-12-11 (#991, `../../nanbeige-repetition-2026-12-11`): no fault of the engine. Each of Glyd's layers, both passes, is as close to a
  float32 run of the release's layers as a bf16 run is, at every row of this prompt; at place 62 bf16's rounding alone moves " models" from -3.7
  to -0.01 nats, and at 53 " GPU" from -1.7 to -0.5.

## What it does not say

- One card each (the 16 GB card; the L4 for Dory's float32 runs and Glyd beside them), one or two starts of each engine, eight prompts, 64 tokens,
  greedy, one user, at most 1,883 positions (the longest prompt, 1,819 tokens, and 64). The lossy levels were not compared.
- Dory's float32 tolerance has 7 of the 8 prompts (`chat-long` none), and a change of vLLM's attention backend in it.
- The references' tokenizers and chat templates were not compared with Glyd's: every engine was given the ids Glyd fed. The 3B record found vLLM
  0.30.0 tokenizes Granite Swash's vocabulary otherwise than its `tokenizer.json`; not looked at again.
- Domyn Edge's and Nanbeige's llama.cpp references ran on GGUF files written by llama.cpp's converter from the releases, not on the safetensors.
- transformers, Dory's other native reader (the one whose first-layer norm Glyd follows), was not run; nor Dory's `last_loop` cache mode (refused by
  Glyd) nor a loop count other than the releases'.
- Why Glyd's Dory results depend on the card, and the cause of #991.
- No speeds: the seconds in the logs are single samples taken while CI's jobs ran on the machine.

## Files

- `prompts.jsonl` (the eight prompts); `prompts-swash2-ids.jsonl`, `prompts-dory-ids.jsonl`, `prompts-domyn-ids.jsonl`, `prompts-nanb-ids.jsonl`
  (the ids Glyd fed, given to every engine); `nanb-c-long-made.json` (Glyd's 64 made tokens of Nanbeige's `c-long`, from which `force.sh` builds its
  prompts).
- `compare-swash2.txt`, `compare-dory.txt`, `compare-domyn.txt`, `compare-nanb.txt` (every pair's totals, then prompt by prompt);
  `perprompt-dory.txt`, `perprompt-domyn.txt`, `perprompt-nanb.txt`; `force-nanb.txt`; `configs.txt`; `dory-embed.txt`; `failures.txt`;
  `kindcheck-nanb-clong62.txt`; `pull.log`, `pull-l4.log`, `convert.log`, `build.log`; `runs/` (each session's log: the command, the card before and
  after, the seconds to ready; `-try1`, `-try2` the float32 attempts that did not start).
- Not in the tree (`benchmarks/README.md`): each run's made tokens with their log-probabilities, raw replies, and the servers' logs.
- `scripts/`: `build.sh`, `pull.sh` (`pull_l4.sh` on the L4), `convert.sh`, `configs.sh`, `dory_embed.sh`; `session.sh` with `ask.sh`,
  `ask_sglang.sh`, `ask_llama_ids.sh`; `swash2.sh`, `pair.sh`, `nanb_llama.sh`, `l4.sh`, `l4_chats.sh`, `force.sh`, `kc.sh` (the runs, in order);
  `compare.sh`, `stats.sh`, `summary_pairs.sh` (the earlier records'), `perprompt.sh`, `perplace.sh`, `forcetable.sh`. `refs` is the name the
  sessions took in the queue.

Discarded: the first starts of the Granite Swash sessions (Glyd did not find the release: a download by revision writes no `refs/main`; `pull.sh`
writes it since).
