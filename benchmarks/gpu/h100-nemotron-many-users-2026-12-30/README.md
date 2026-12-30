# Nemotron on one H100: many users at once

How many tokens a second four engines write on the same card when 16, 32, 64 or 128 people ask at once. Measured on 30 December 2026.

| Users at once | Glyd | vLLM | SGLang | llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 16 | **2,220** | 1,902 | 1,515 | 571 |
| 32 | **2,778** | 2,548 | 2,366 | 670 |
| 64 | 3,297 | **3,397** | 2,474 | not measured |
| 128 | 3,449 | **4,409** | not measured | not measured |

Tokens a second, all replies together; higher is better. Each figure is **one** counted round. Two runs of the same engine can differ by up to about 10%.

**Glyd is not ahead everywhere.** At 64 users vLLM and Glyd are level (vLLM is 3% ahead), and at 128 users vLLM is clearly ahead.

vLLM and SGLang ran on two servers each, one started for 32 users and one for 128, and the table has the better of the two for each row. vLLM wrote 1,902 at 16 users and 2,494 at 32 on the server for 32, and 1,815 and 2,548 on the one for 128. SGLang wrote 1,515 and 2,366 on the server for 32, and 1,929 at 32 users on the one for 128; its 16-user round there (1,546) did not count, because too much was read from the disk during it.

On 26 December we had run the same vLLM version, model files and settings on the same kind of card: 1,899 to 1,949 at 16 users (three runs), 2,521 and 2,660 at 32 users. Against the best of all these runs Glyd is 14% ahead at 16 users and 4% ahead at 32.

Not measured in this run: llama.cpp at 64 users, SGLang at 128 users, llama.cpp at 128 users.

## The machine

- One NVIDIA H100 PCIe, 80 GB, power limit 350 W, driver 595.91.07, in a rented cloud server.
- One engine at a time, with nothing else running on the card.

## The engines

| Engine | Version | Model file | Draft settings |
| :--- | :--- | :--- | :--- |
| Glyd | our own build of the v0.46.0 commit (`d09e7b897`) | `glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren`, revision `fcb104c9` | DSpark, up to 7 guesses, only those it is sure of |
| vLLM | 0.35.0, image `vllm/vllm-openai:v0.35.0` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, revision `bee75962` | DSpark, 3 guesses |
| SGLang | 1.0.1, image `lmsysorg/sglang:v1.0.1` | the same file as vLLM | DSpark, block size 3 |
| llama.cpp | 1.2.0-dev, build 13709 (`4d2408eae`), image `ghcr.io/ggml-org/llama.cpp:server-cuda` | `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`, `UD-Q4_K_M`, revision `f2d3fe36` | none |

- The draft model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark`, revision `6d127b50`. It guesses the next tokens, and the main model checks every guess.
- **The 128-user figure for Glyd is from a different build.** Glyd 0.46.0 serves 64 users at most. That row used 0.46.0 plus a change, not released yet, that raises the limit to 128.
- **The model files are not the same.** All of them hold most weights in about 4 bits, each in its engine's own format. We did not compare the quality of the replies in this test.
- The folder Glyd served also held the model's own draft head, which is not in the file on the Hub. Glyd's log says it drafted with DSpark for every reply.
- For vLLM we tried its own draft head and DSpark and DFlash models at several settings on 26 December; DSpark with 3 guesses was the fastest. SGLang uses the DSpark settings from its own page for this model and card. llama.cpp was faster at 16 users without guesses than with them (577 against 555 tokens a second, 26 December).

## The commands

`MODEL`, `DRAFT` and `FILE` stand for the folders of the files above.

Glyd, for 16, 32 and 64 users (`--users 128` on the other build for 128):

```
glyd serve MODEL --ctx 2048 --users 64 --draft DRAFT --draft-tokens 7
```

vLLM, for 16 and 32 users (`--max-num-seqs 128` for 64 and 128):

```
VLLM_HUMMING_MOE_GEMM_TYPE=indexed python3 -m vllm.entrypoints.openai.api_server \
  --model MODEL --max-model-len 2048 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
  --speculative-config '{"method":"dspark","model":"DRAFT","num_speculative_tokens":3}' \
  --moe-backend humming --linear-backend humming --mamba-backend flashinfer \
  --async-scheduling --max-num-batched-tokens 16384
```

SGLang, for 16 and 32 users (128 in place of 32, twice, for 64):

```
python3 -m sglang.launch_server --model-path MODEL --context-length 2048 \
  --max-running-requests 32 --cuda-graph-max-bs-decode 32 --mem-fraction-static 0.88 \
  --mamba-ssm-dtype float16 --speculative-algorithm DSPARK \
  --speculative-draft-model-path DRAFT --speculative-dspark-block-size 3 \
  --speculative-draft-attention-backend trtllm_mha
```

llama.cpp:

```
llama-server -m FILE -c 65536 -np 32 -ngl 999 -fa on --cache-ram 0 --ctx-checkpoints 0 \
  -b 2048 -ub 2048 --backend-sampling
```

Host, port and the served name are left out.

## The prompts

- Each prompt is a passage of Glyd's own documentation or source code, about 3,500 characters, with a question or a task after it. With the model's chat template a prompt has 758 to 1,382 tokens, about 1,075 on average.
- There are 184 passages. Each is used six times, once as it is and five times behind a different first line such as "Text 406.", so there are 1,104 prompts. The first line keeps an engine from reusing what it read of the same passage before.
- Every reply is 256 tokens long. The temperature is 0.
- For one number of users, Glyd, vLLM and SGLang got the same prompts in the same order. llama.cpp got fewer, because it takes much longer.

| Users | Requests, Glyd, vLLM and SGLang | Requests, llama.cpp |
| ---: | ---: | ---: |
| 16 | 672 | 128 |
| 32 | 1,024 | 128 |
| 64 | 1,088 | |
| 128 | 1,024 | |

## How we count

- Each user sends the next prompt as soon as the last reply ends.
- Tokens a second is all tokens of all replies, divided by the time from the first request to the last token. Reading the prompts is part of that time.
- The number of tokens is what each server reports. No request failed, and every server read the number of prompt tokens that the model's template gives.
- Before a counted round, each server answered rounds that do not count, so that it was warm. A round counts only if the server's disk was quiet (at most 100 MB read) and the card was not slowed down by heat.
- Some prompts came back at another number of users. No engine gained from it: vLLM reported no reused prompt tokens, Glyd read every prompt in full, and SGLang's store was emptied before each round.

## The files

`glyd.jsonl`, `glyd-128-users.jsonl`, `vllm.jsonl`, `sglang.jsonl` and `llama.cpp.jsonl` hold one line for each counted round:

- `users`, `replies`, `failed`: users at once, replies counted, requests that failed.
- `tokens_s`: the figure in the table. `span_s`: how long the round took, in seconds.
- `own_p50`: tokens a second that one user sees, at the median.
- `first_p50`, `first_p95`: milliseconds to the first token, at the median and at 95%.
- `gap_p50`, `gap_p95`, `gap_most`: the longest pause inside a reply, in milliseconds.
- `made`: tokens a reply.
- `guesses`: rounds of guessing, guesses a round (`run`) and guesses kept a round (`kept`). SGLang's are not read.
- `card`: temperature (C), clock (MHz) and power (W) at the end. `mib`: memory in use on the card.
- `disk_mb`: MB read from the disk during the round. `at`: when it ended, UTC.
