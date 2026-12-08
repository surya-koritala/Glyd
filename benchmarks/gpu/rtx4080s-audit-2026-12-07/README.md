# End-to-end audit of main and v0.37.0 as a user runs them, RTX 4080 SUPER (2026-12-07)

What main says it does, run as a user would, with recent releases (after 2026-06-05), and the same flows with the released v0.37.0. Each line is a
command that was run; nothing here is taken from a pull request's own report.

| # | Item | main | v0.37.0 | Command (abridged) | Evidence |
| :-- | :--- | :---: | :---: | :--- | :--- |
| 1 | install, doctor | PASS | PASS | `curl -LsSf https://getglyd.com/install.sh \| sh` (`GLYD_NO_SERVICE=1`), `glyd doctor` | signatures checked; "Everything glyd run needs is here." |
| 1 | fit | PASS | PASS | `glyd fit ibm-granite/granite-4.2-3b` | penguin 4.6 GiB, 32,768 ctx, ~122 tok/s: the 16 GB page's lines |
| 1 | a thinking model answers `--prompt` | PASS | PASS | `glyd run ibm-granite/granite-4.2-3b --prompt "What is 17 times 23? ..."` | stdout `391`, the thinking on stderr; first run 1 min 4 s with download and pack |
| 1 | serve: chat, stream, forced tool call, `tool_choice: required`, JSON schema, Anthropic, Ollama | PASS | PASS | `glyd serve ibm-granite/granite-4.2-3b` + curl | tool calls `{"city": "Paris", "unit": "celsius", "days": 1}` (every required key); schema `{"name": "John", "age": 25}`; 72 SSE lines and `[DONE]` |
| 1 | unknown flag refused with a suggestion | PASS | PASS | `glyd run M --promt hi`, `glyd serve M --user 4`, `--exact-reply` | "Did you mean --prompt?" ... exit 1, nothing started |
| 2 | quantized GGUF by tag | PASS | PASS | `glyd run LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --prompt ...` | only the 1.1 GB file fetched; lossy said by fit, run, serve and `/v1/glyd/info` (`gguf_quantized`, `lossless: false`); 2.2 GiB planned |
| 2 | 16-bit GGUF | PASS | PASS | `glyd run LiquidAI/LFM3-1.7B-GGUF:BF16 --prompt ...` | "lossless: every weight is the release's"; answer `Paris` |
| 2 | AWQ/GPTQ safetensors | PASS | PASS | `glyd run openbmb/MiniCPM5-2B-GPTQ --prompt ...` | "AWQ INT4 (294 matrices) ... as lossy as the checkpoint"; info `checkpoint_quantized` |
| 2 | names shown for those three | FAIL | FAIL | `glyd fit ... --json`, `glyd serve ...` | fit: fixed in #862; serve: the cache folder (a home path) as the model id: #864 |
| 3 | images: OpenAI, Anthropic, Ollama | PASS | PASS | `glyd serve LiquidAI/LFM3-VL-2B` and `ibm-granite/granite-vision-5.0-4b` | "a red square, a blue circle, and a green triangle" through all three APIs |
| 4 | `--context 131072`, fact at the start | PASS | PASS | `glyd serve LiquidAI/LFM3-1.7B --context 131072 --users 4` | 108,699-token prompt: "Orsolya Brandt ... 4417"; 132,533 tokens refused in words (`context_length_exceeded`) |
| 5 | larger than the card (another program held 10.5 GiB: a 4 GiB card) | PASS | refused (not in v0.37.0) | `glyd fit/run/serve ibm-granite/granite-4.2-3b:penguin` | fit: 31 layers (3.1 GiB) in memory; serve without `--yes` refuses; `run --yes` answers "Jupiter" in 6.1 s; `serve --yes` answers |
| 6 | `--users 4`, 8 requests | PASS | PASS | `glyd serve M --users 4` | 8 of 8 HTTP 200 |
| 6 | `--exact-replies`, alone vs beside 6 others | PASS | PASS | greedy, sampled (seed 7), a kept conversation's second turn | tokens and log-probabilities the same in all three |
| 6 | `--exact-replies` refused on experts and on images | PASS | PASS | `glyd serve granite-swash-3b-a600m / LFM3-VL-2B / granite-vision --exact-replies` | exit 3, "not held for this model: it has experts / it reads images" |
| 6 | another program takes 6 GiB mid-stream | PASS | PASS | 4 streams of 1,500 tokens; another program takes 6 GiB for 25 s | 4 of 4 streams to `[DONE]`; 4 requests during it 200 (4.4 s); "GPU memory taken by another process: 6397 MiB" |
| 7 | service: Ollama CLI's pull and rm by curl | PASS | PASS | `glyd service --allow-pull --allow-unsigned-local`; `HEAD /`, `/api/pull` (`name`), `/api/show`, `/api/generate` `keep_alive 0`, `DELETE /api/delete` | fit line first, `success`; unload; store emptied |
| 7 | service: `GET /api/version` | FAIL | FAIL | `curl localhost:PORT/api/version` | 404; fixed in #862 |
| 7 | `glyd ps` while another program holds memory | FAIL | FAIL | another program takes 3 GiB, the model idle | no line while idle: #863 |
| 7 | `/api/create`, `/api/copy` on serve; `ls`, `show`, `rm` | PASS | PASS | signed with the account's secret | 403 unsigned; 200 signed; `glyd serve lfm-fr` answers "Le ciel est bleu." |
| 7 | `glyd rm` of GGUF and quantized repos | FAIL | FAIL | `glyd rm LiquidAI/LFM3-1.7B-GGUF` | decoded copies and packs left (19.7 GB): #867 |
| 8 | `glyd update` 0.36.2 to 0.37.0 and back, `--check` | PASS | PASS | `GLYD_UPDATE_DIR=... glyd update`, `glyd update 0.36.2` | sha256 and Sigstore checked each way |
| 8 | update notice | not audited | - | | no release newer than 0.37.0 (the day's stamp is written) |
| 9 | `doctor --report`: no home path, token or unnamed model | PASS | PASS | `HF_TOKEN=... GLYD_API_KEY=... glyd doctor --report LiquidAI/LFM3-1.7B` | 0 of each in 17 lines |
| 9 | a forced crash writes a record | not audited | - | output to `/dev/full`, a pack cut in half, 31 odd requests | no way found to make run or serve panic; `run > /dev/full` exits 0 saying nothing: #854 |
| 10 | Docker GPU image serves with a key; CPU image's doctor | PASS | - | `docker run --gpus all -p ... -e GLYD_API_KEY=... ghcr.io/surya-koritala/glyd:0.37.0 serve LiquidAI/LFM3-1.7B --host 0.0.0.0` | 401 without the key, 200 with it; cpu image: exit 127, named install.sh (fixed in #862) |
| 11 | Ibis `qwen3.8-flash-next:fast` | not audited | - | `glyd fit qwen3.8-flash-next:fast --machine rtx4080s` only | its packs (68 GB) are not on the PC |
| 12 | guide builds; live calculator = `fit --json` | PASS | PASS | `scripts/build_site.sh`; the live page, Qwen3.8-27B on rtx4080s | wren, 7,139 tokens, 1 user, ~10 tok/s (9-11), 12.6 GiB weights, 9 layers in memory: the page, main and v0.37.0 alike |
| 12 | the guide's commands | FAIL (4 places) | | install.md, 16gb.md, first-run.md | uninstall reinstalls; Docker sentence; thinking note; gemma4:31b refused; fixed in #862 |
| 13 | quantized GGUF + `--users 4` | PASS | PASS | 8 requests at once | 8 of 8 HTTP 200 |
| 13 | image + `--users 4` | PASS | PASS | 4 image and 4 text requests at once | 8 of 8 HTTP 200, right answers |
| 13 | layers in memory + `--context` past the default | run PASS, fit FAIL | refused | `:penguin --context 65536` on a 4 GiB card | run loads at 16,384 and answers; fit says "none fits", exit 3: #860 |
| 13 | `--exact-replies` + a kept conversation's second turn | PASS | PASS | | identical |
| 13 | AWQ + forced tool call | refused in words | refused | `glyd serve openbmb/MiniCPM5-2B-GPTQ` | "its chat template writes a key and its value with no marks between"; and its answer stays in `reasoning_content`: #865 |
| 13 | long context + 4 users | PASS | PASS | 4 prompts of 34,816 tokens at once | each found its own fact |
| 14 | main vs v0.37.0 | see below | | | |

Round 2 (merged during the audit; main at efed323df):

| PR | What | Result | Evidence |
| :-- | :--- | :---: | :--- |
| #828 | embeddings: `nvidia/Nemotron-3-Embed-1B-BF16` against sentence-transformers 5.4.1 | PASS | cosine 0.99975 to 0.999993 on 7 inputs of 1 to 2,854 tokens; batch, base64 and Ollama's `/api/embed` give the same vectors; chat to it and embeddings of a text model refused 400 in words (issue #175) |
| #836 | experts at penguin in the computer's memory, granite-swash-3b-a600m, another program holding 10 GiB | PASS | 26 of 48 experts a layer on the GPU, 3.5 GiB in memory; `serve` without `--yes` refuses; `run --yes` gives the same greedy reply as with the card free; v0.37.0 refuses |
| #844 | CI's real-model jobs | not audited | main's GPU run was still queued |
| #831, Qwen4, generic builder, CPU backend, LoRA, multi-GPU | | not merged | |

## Setup

- main at bff752ff4 (round 2: efed323df), built on the PC as release-gpu.yml builds `glyd` (`cargo build --release --locked -p glyd --features engine
  --bin glyd`, the release profile, fat LTO) in the CUDA 13.0.3 image, the kernels for sm_89 alone; run on the host with a new HOME and no other
  environment.
- v0.37.0 as users have it: `curl -LsSf https://getglyd.com/install.sh | sh` with HOME a new folder and `GLYD_NO_SERVICE=1`.
- One Hub cache for both (`HF_HOME`); each its own glyd cache. Every step that touched the card under the machine's lock, with no CI process on the
  card (CI's CPU test processes, about 250 MiB each, were there all day) and no CI bench measuring. CI's GPU queue never emptied that afternoon (6
  GPU jobs and 10 benches queued), so steps ran while a GPU job or bench was queued or building; one step (a 15 s request) overlapped a CI test
  process of 670 MiB on the card.
- "A smaller card" (items 5, 13, round 2) is the RTX 4080 SUPER with a small CUDA program holding 10.5, 10 or 9.8 GiB of it for the step.
- The L4 machine was asked for at the end; AWS had no g6.2xlarge or g6.4xlarge in us-east-1d.

## What failed, and what was done

1. **fit and serve name a GGUF repo's file or a quantized checkpoint by a cache folder.** `glyd fit LiquidAI/LFM3-1.7B-GGUF:Q4_K_M` began
   `/home/USER/.cache/glyd/gguf-plan/LiquidAI_LFM3-1.7B-GGUF_LFM3-1.7B-Q4_K_M-904875572fd1: Lfm3ForCausalLM ...` and `--json` had that as `model`;
   `glyd serve` of it, or of `openbmb/MiniCPM5-2B-GPTQ`, answers every request with `"model": "/home/USER/.cache/glyd/quantized/models--openbmb--
   MiniCPM5-2B-GPTQ/bf258ae18e83"`. Cause: `gguf::resolve_args` and `quantized::resolve_args` put the folder in the argument's place. fit fixed in
   #862 (the name given is noted and shown; a test fails before and passes after); serve's name also feeds Ollama's names, so it is #864.
2. **A null config key refused gemma-4-31B-it.** `fit`, `run` and `serve` of it, and the gemma4 short name's choice of size, refused it: "config key
   expert_intermediate_size is not understood by the description builder" (its config has the key, null). Fixed in #862: a null key sets nothing.
   With it, `glyd fit gemma4 --machine rtx4090` takes 31b at wren (~48 tok/s); on 16 GB it is still 12b.
3. **The guide's uninstall line installs instead.** `curl -LsSf https://getglyd.com/install.sh | sh -s -- --uninstall` runs v0.37.0's script, which
   has no option: it installed glyd again and wrote the service's unit (seen with HOME a new folder). The option is on main for the next release. install.md
   corrected in #862, with the steps by hand for v0.37.0; also its Docker sentence (the 0.37.0 images exist), 16gb.md's thinking note (v0.36.1's),
   first-run.md's RTX 4090 example (penguin ~54 tok/s, not ~41) and serve-api.md's `/v1/glyd/status` (only with `--page`).
4. **`glyd service` answered `GET /api/version` 404.** Ollama's clients ask it first. Fixed in #862 (the Ollama replay test asks it).
5. **The cpu image's `glyd doctor` said to run install.sh.** Fixed in #862 (`GLYD_IMAGE=cpu`, the answer names the engine's image).
6. **fit refuses a named context that run loads shorter.** `glyd fit ibm-granite/granite-4.2-8b:penguin --context 131072 --machine rtx4080s`:
   "Plan: none fits", exit 3, while its ladder says it loads at 65,536 tokens with 33 layers in memory, and `run --yes` with the same words loads.
   A design question (is a named context held?): #860.
7. **`glyd ps` misses memory taken while the model is idle**: the reading is made in the scheduler's rounds, and an idle server blocks on its
   queue: #863.
8. **MiniCPM5's answer stays in `reasoning_content`**, `</think>` and all, `content` empty, on main and v0.37.0: #865.
9. **`glyd rm` leaves the decoded copies and packs** of GGUF and quantized repos (19.7 GB here): #867. **`glyd ls`/`rm` miss weights in the Hub
   cache's shared blob store** a recent huggingface_hub writes: #866.
10. **Panics and silence on a full or closed standard output**: `glyd ls --all > /dev/full`, `glyd help serve > /dev/full`, `glyd fit ... >
    /dev/full` and `glyd --version | head -1` panic; `glyd run ... > /dev/full` exits 0 saying nothing: #854.
11. Smaller: new installs are pointed at gemma4:12b (released 2026-05-23, past six months; the cutoff constant does not move): #855; `glyd pack` is in
    the usage but no release install has glyd-gpu, and `glyd help compress` refuses: #856; every forced tool call prints llguidance's "can't
    backtrack" warning on serve's terminal: #857.

## main against v0.37.0 (item 14)

Nothing that works in v0.37.0 is broken on main. On main and not in v0.37.0: dense layers in the computer's memory for the plain dense and
described families (#830; v0.37.0 refuses Granite at penguin on a 4 GiB card), experts at penguin in memory (#836), embeddings (#828), crash
records (#834), the update notice (#826), `info_version` 17 and Ollama's error shape on the service (#826). v0.37.0 has faults 1, 2, 3, 4, 5 and 7 to 9
too; fault 6 needs #830's step, which v0.37.0 has for the Qwen3.5 layout alone.

## What was not audited

- The update notice: no release newer than the build.
- A crash record from a real crash: none could be made.
- Ibis's modes: no packs on the PC.
- The calculator built locally (no wasm32 target on the Mac); the live page, built by the Pages workflow, was used.
- A dense model larger than a real 16 GB card: a smaller card was made by holding memory; none of the recent dense releases between 12 and 20 GB
  was downloaded.
- install.sh at a tag (`raw.githubusercontent.com/.../v0.34.2/scripts/install.sh`), Windows, and the speeds (not tuned, not compared).
