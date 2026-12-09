# End-to-end audit of main and v0.38.2 as a user runs them, RTX 4080 SUPER (2026-12-09)

What landed since the last round (#868) and was never audited, run as a user would, with releases of the last six months (after 2026-06-09), and
the same flows with the released v0.38.2. Each line is a command that was run; nothing here is taken from a pull request's own report.

| # | Item | main | v0.38.2 | Command (abridged) | Evidence |
| :-- | :--- | :---: | :---: | :--- | :--- |
| 1 | LoRA: two adapters on one load, chosen by `model` | PASS | PASS | `glyd serve ibm-granite/granite-4.2-3b --lora ancient=bclownin/ancient-translator-granite-3b --lora phish=bengoldberg0/granite-4.2-3b-phishing-url-qlora` | both downloaded by Hub id; `/v1/models` lists them with `parent` and `root`; `/v1/glyd/info` `adapters` (rank 16 / 8, scale 2, 280 / 80 modules) |
| 1 | the adapter on the OpenAI, Anthropic, Ollama and Responses routes | PASS | PASS | the same request with `model` the base, `phish`, `ancient` | phishing URL, greedy: `A` -7.875 (base), -11.875 (`phish`), -5.267 (`ancient`); Caesar's first line: base "Gaul is divided into three parts ...", `ancient` "All Gaul is divided into three peoples ..." on all four routes; main and v0.38.2 the same tokens |
| 1 | the reply's `model` | as documented | as documented | | chat and completions name the adapter; Anthropic, Responses and Ollama name the base (documented for chat and completions only): #919 item 7 |
| 1 | a Modelfile's `ADAPTER`, `glyd serve VARIANT` | PASS | PASS | `FROM ibm-granite/granite-4.2-3b` / `ADAPTER bclownin/ancient-translator-granite-3b`; `glyd create latin-tr -f Modelfile`; `glyd serve latin-tr` | every request runs with it, whatever its `model` (Ollama's way) |
| 1 | the same variant through `glyd service` | FAIL | FAIL | `POST /api/chat` `model: latin-tr` | the variant's server did not start: `--lora latin-tr: bclownin/ancient-translator-granite-3b: offline (HF_HUB_OFFLINE)`, the adapter being in the Hub cache (its download had recorded no `refs/main`); fixed in #921, which on an L4 serves the variant through the service with the adapter ("All Gaul is divided into three peoples ...") |
| 2 | CPU backend on Linux, `--device cpu` | PASS | PASS | `glyd run ibm-granite/granite-4.2-3b --device cpu --prompt ...`; `glyd serve ... --device cpu` | "Paris"; 32 threads, ready in 11-15 s, 32-35 s in all, peak RSS 7.3 GB; serve: "Jupiter" in 4.8 s; nothing on the GPU during it |
| 2 | CPU backend with `--lora` | FAIL | FAIL | `glyd serve ... --device cpu --lora ancient=...` | started without the adapter, nothing said: `/v1/models` listed none and `model: ancient` ran the base; refused in words in #921 |
| 2 | CPU backend on a Mac (released tarball, a new HOME) | - | PASS | `curl -LsSf https://getglyd.com/install.sh \| sh`; `glyd run LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --prompt ...` | `engine: linked`, NEON; "The capital of France is Paris."; 50 s with the 1.1 GB download, peak RSS 4.3 GB; nothing built on the Mac |
| 3 | the Rust library's example | PASS | - | `cargo build --release -p glyd-engine --no-default-features --example library`; `library ibm-granite/granite-4.2-3b` | exit 0: a load stopped midway (GPU memory 0 before and after), a reply of 16 tokens, a stopped one (`Cancelled`, 4 tokens), tokens and text, closed (0 bytes) |
| 3 | the C library's example | PASS | - | `cargo build --release -p glyd-engine-c --no-default-features`; `cc -std=c99 -Wall -Wextra -I include generate.c -lglydengine` | no warnings; exit 0 with the same steps and the same 16 tokens as Rust's |
| 4 | queue bound | PASS | - | `serve ... --users 4 --max-queued-requests 2`, 8 requests at once | 4 ran, 2 waited, 2 refused at once 503 `The request queue is full.`; `glyd_requests_refused_total{reason="queue_full"} 2` |
| 4 | priorities | PASS | - | `--scheduling-policy priority`; 4 running (400 to 1,000 tokens), then priorities 5, 1, 3, 2 | first tokens in the order 1, 2, 3, 5 (3.32, 3.49, 3.66, 3.83 s); `priority` under `fcfs` refused 400 in words |
| 4 | a full queue by priority | PASS | - | `... --max-queued-requests 2`, waiting 5 and 6, then 1 arrives | 6 ended 503 `The request is aborted by a higher priority request.`; 1 ran |
| 4 | `--key-policy` | PASS | - | `{"sha256:<keyA>": {"weight": 2, "priority": [0, 10]}, "*": {"weight": 1, "priority": [5, 20]}}` | priorities outside a key's range refused 400 naming the range; metrics labelled `sha256:...`, `other`, `none`; 40 + 40 queued: keyA 0.775 of the first 40 done (weight 2); closed-loop clients with few waiting each: 0.504 (round robin when queues empty, the nature of the deficit round robin) |
| 4 | `--wait-cap` | PASS | - | a steady stream of priority 0 from 8 clients, one priority 10 | no cap: it waited 22.3 s (until the stream ended); `--wait-cap 3`: 3.23 s |
| 4 | `--max-queued-tokens`, `--first-token-target`, `--kv-free-floor`, `--admission-order lpm` | PASS | - | `--max-queued-tokens 3000`, prompts of about 1,250 tokens | the third waiting prompt refused 503 (`queued_tokens`); info shows each setting; Granite's cache is 4 slots (`glyd_kv_cache_pages 4`), so `--kv-free-floor 0.05` refuses every request that would wait, as documented for a model of slots |
| 5 | MiniCPM-V 4.7 1B: OpenAI, Anthropic, Ollama | PASS | PASS | `glyd serve openbmb/MiniCPM-V-4.7-1B`; a red square, a blue circle and a green triangle | "There is a red square, a blue circle, and a green triangle." (Ollama: "red rectangle": its images come after the text, and the OpenAI request with the text first says the same) |
| 5 | North Micro Vision: OpenAI, Anthropic, Ollama | PASS | refused (not in 0.38.2) | `glyd serve CohereLabs/North-Micro-Vision-Instruct` | main: "The picture contains a red square, a blue circle, and a green triangle." on all three; 0.38.2: OpenAI and Ollama 400 "this model reads text only", Anthropic answered "a blue square and a red triangle" (below) |
| 5 | an image to a text model on the Anthropic route | FAIL | FAIL | an image block to Granite 4.2 3B | the block was left out (as documented) and the model answered about a picture it never had; 0.38.2's North: "a blue square and a red triangle". Refused in words in #921, as the other three routes refuse |
| 5 | LFM3-VL-2B, Granite Vision 5.0 4B still work | PASS | PASS | the same picture | "a red square, a blue circle, and a green triangle" on the three APIs (LFM3-VL with thinking off; with it on, 120 tokens of thinking left no answer) |
| 6 | Qwen4: `fit` | PASS | PASS | `glyd fit Qwen/Qwen4-35B-A3B` | kestrel, 102 experts a layer on the GPU, 24.4 GiB in RAM, ~28 tok/s predicted: as #875's run; `:hummingbird` by Hub id: "none fits ... 63.4 GiB at penguin" (#919 item 6) |
| 6 | Qwen4 real run, hummingbird | not audited | not audited | | 113.7 GB download and a 57 GB directory: the PC had 58 to 114 GB free (another download of Qwen4 there); the tiny random Qwen4s on the Hub are refused in words (linear attention heads of 32; `qwen4` dense has no description) |
| 7 | Aion GGUF (Q4_K_M) | PASS | PASS | `glyd run / serve Xylolabs/Aion-1.0-Instruct-2.3B-GGUF:Q4_K_M` | "The capital of Japan is Tokyo."; "144"; served, listed and in info as given; lossy said |
| 7 | Dory GGUF (Q5_K_M), its control tokens | PASS | PASS | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF:Q5_K_M`; `POST /tokenize` `<\|im_start\|>user\nhi<\|im_end\|>` | `[10, 3263, 1010, 8101, 11]`: 10 and 11 (#901); "Tokyo"; "144" |
| 7 | Mellum GGUF chat (Q4_K_M, quantized) | PASS | - | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF:Q4_K_M` | kestrel chosen (9.2 GiB), "Tokyo", "144"; run's start lines name the cache folder (#919 item 1) |
| 7 | `serve` names the model as given (#889) | PASS | PASS | the three GGUFs and `openbmb/MiniCPM5-2B-GPTQ` | `/v1/models`, info's `model.id`, every reply's `model` as typed |
| 8 | the ten fixes of the last round | PASS | PASS | as listed below | |
| 8 | flags of another command | #893's PASS | #893's PASS | `run M --json`, `run M --machine X`, `ls --machine h100` | refused, exit 1, naming the commands that take them; `fit M --port 8000`, `run M --users 4`, `pull M --context 4096`, `ls --lora a=b` exit 0 saying nothing: #918 |
| 9 | the generic reader | PASS (run, fit); FAIL (supports) | the same | `alea-institute/alea-r4-3B-A0.7B-Base` (Qwen3MoeForCausalLM, no builder) | `run`: "The capital of France is Paris.", "recognised from its files ... not checked against a reference"; `fit` plans it; `supports` exit 3 "no description of it": fixed in #921 |
| 9 | the daily new-release check's last output | PASS | - | issue #891, run 48114360842 (2026-12-08 17:07 UTC) | 1 release in 2 days (inclusionAI/Ling-3.2-flash), refused for 10 config keys, each listed; no run on 2026-12-09: GitHub dropped the 04:47 timer, and the two later timers (#911) landed after their times |
| 10 | installer, a new HOME | - | PASS | `curl -LsSf https://getglyd.com/install.sh \| sh` (`GLYD_NO_SERVICE=1`) | sha256 and Sigstore checked; doctor: "Everything glyd run needs is here."; `Next: glyd run granite4.2:3b` |
| 10 | PyPI | - | PASS | `pip install glyd==0.38.2` (python:3.12-slim) | the compression program (6 MB); `run`/`doctor` exit 127 naming install.sh |
| 10 | Docker `latest` and `cpu` | - | PASS | `docker run [--gpus all] ghcr.io/surya-koritala/glyd:latest ...` | 0.38.2 `engine: linked` (2.35 GB); with the GPU: CUDA detected; without: "models run on the CPU backend here"; `cpu` (135 MB): exit 127 naming the engine's image (#919 item 5); on an L4: `docker run --gpus all ... glyd:latest run ibm-granite/granite-4.2-3b --prompt ...` answered "Paris", exit 0 (kestrel, as a server of this audit's held 16 GiB of the card then) |
| 10 | arm64 image | not audited | not audited | | the manifest lists linux/arm64; no arm64 emulation is registered on the PC |
| 10 | Homebrew on Linux | not audited | not audited | | no Homebrew on the PC |
| 10 | `glyd update` | - | PASS | `glyd update --check`; `glyd update 0.38.1`; `glyd update` | sha256 and Sigstore each way; 0.38.1's `run` (its stamp taken away): "glyd 0.38.2 is out (this is 0.38.1): glyd update moves to it." |
| 10 | uninstall | - | PASS | `curl -LsSf https://getglyd.com/install.sh \| sh -s -- --uninstall` | the three programs and `share/glyd/cli` removed; models, cache and config kept, said so |
| 11 | multi-GPU `fit --machine` | reads sensibly, one gap | - | Qwen4-35B-A3B, Qwen3.8-27B, Granite 4.2 30B on `2x3090`, `8xh100`, a 4x L4 file, a 2x RTX 4080 SUPER file | Qwen3.8-27B: penguin split over 2 or 4 GPUs, kestrel over 2 x 16 GB; Qwen4: penguin over 4 L4s, its lossy levels on one GPU with experts in RAM; one GPU where one holds a model; Granite 4.2 30B (plain dense) never uses a second GPU: 2x3090 penguin with 31 layers in RAM (~1 tok/s), linnet chosen; 2x RTX 4080 SUPER wren with 15 layers in RAM (~6 tok/s): the planner's choice for these families is left in #195. Nothing was run on two cards: there is one GPU here |
| 12 | `glyd ps` while another program holds memory, the model idle | PASS | PASS | `glyd service`; a CUDA program takes 1 GiB | `granite4.2:3b: GPU memory taken by another process: 1277 MiB since ...` (#863) |

The last round's fixes, re-checked (item 8), main and v0.38.2 alike:

| Fix | Command | Seen |
| :--- | :--- | :--- |
| served names (#889) | `serve` of three GGUFs and a GPTQ checkpoint | as given everywhere a client reads |
| fit plans a named context that loads shorter (#889) | `glyd fit ibm-granite/granite-4.2-8b:penguin --context 131072 --machine rtx4080s` | exit 0, 65,536 tokens, the last 33 layers in RAM |
| MiniCPM5's answer is content (#889) | `glyd serve openbmb/MiniCPM5-2B-GPTQ`, "capital of Italy" | `content` "Rome", the thinking apart |
| ps while idle (#885) | above | the line is there |
| rm takes out decoded copies (#885) | `glyd rm` of Aion, Dory, Mellum, MiniCPM5-GPTQ, LFM3 GGUF | each with its decoded copy and pack (Mellum 39.4 GiB); but not once the Hub files are gone: #917 |
| a full stdout (#887) | `ls --all`, `help serve`, `fit`, `--version`, `names` `> /dev/full`; `\| head -1` | exit 1 and one line each; 0 into `head` |
| the window moves with the date (#887) | install's last line, doctor's sample | Granite 4.2 3B |
| pack's words, `help compress` (#887) | `glyd pack`, `glyd help compress` | names glyd-gpu as not in a release and `glyd prepare`; the codec's usage |
| no llguidance warning (#887) | forced, `required` and `auto` tool calls on MiniCPM5 | `get_weather {"city": "Paris", "unit": "celsius"}` each; 0 warning lines |
| MiniCPM5 tool calls (#898) | the same, and Anthropic `tool_choice: any` | `tool_use get_weather {"city": "Rome"}` |

## Setup

- main at e10e1d48d, built on the PC as CI's GPU job builds it (`cargo build --release --locked -p glyd --features engine --bin glyd` in the CUDA
  13.0.3 image, kernels for sm_89 alone, no LTO), and the library and its examples there too; run on the host with a new HOME.
- v0.38.2 as users have it: `curl -LsSf https://getglyd.com/install.sh | sh` with HOME a new folder and `GLYD_NO_SERVICE=1`.
- One Hub cache for both (`HF_HOME`); each its own glyd cache. Every step that touched the card under the machine's lock. The L4 machine could not
  be started (no g6.2xlarge or g6.4xlarge capacity in us-east-1d), so the PC was used; CI's GPU jobs ran on the card between steps, and two short
  steps (a 0.38.1 run of a few seconds, and one run with `--users 4` given to `run`) overlapped a CI GPU job or ran outside the lock.
- "Another program" is a small CUDA program holding 1 GiB.
- The L4 machine came free late in the day: the service's variant with #921 and the Docker image's GPU run were checked there (the binaries built on
  the PC copied over, the L4 the same sm_89).
- On the Mac only the released tarball was installed, in a temporary HOME, and one 1.7B model run; nothing was built there.

## What failed, and what was done

1. **An image sent to a text model through the Anthropic Messages API was left out**, and the model answered about it: v0.38.2 serving North (which
   it reads as text) said "The picture contains a blue square and a red triangle." for a red square, a blue circle and a green triangle; Granite 4.2
   3B asked for the picture. The OpenAI, Responses and Ollama routes refuse it in words. Documented as left out, and CI's image check held that.
   #921 refuses it in words on the Messages API and its `count_tokens` (400, Anthropic's error shape), and changes the check and the reference.
2. **`glyd supports` refused a model the generic reader runs** (`alea-r4-3B-A0.7B-Base`: exit 3 "no description of it", while `run` answered and
   `fit` planned it): it read the config alone. #921 reads its files' tensors as `fit` does (exit 0; the headers by ranges, nothing downloaded).
3. **A variant with `ADAPTER ORG/NAME` did not start under `glyd service`**: the service starts a variant's server offline unless `--allow-pull`,
   and the adapter's lookup asked the Hub anyway, though the adapter was in the cache (and its download had recorded no `refs/main` to find it by).
   #921 finds it in the cache offline and records the name on download; on an L4 the service then serves the variant with its adapter.
4. **The CPU backend left `--lora` out**: `serve --device cpu --lora ancient=...` started saying nothing of the adapter, listed none, and ran the
   base for `model: ancient`. #921 refuses it in words (the backend runs no adapter yet).
5. Opened: #917 (`glyd rm` cannot take out decoded copies and packs once the Hub files are gone: 23 GB left in the second install here),
   #918 (flags of another command taken without a word), #919 (nine lines that say the wrong thing: cache folders in run's start
   lines and a home path in its level note, the CPU plan's "lossless" for a quantized GGUF, adapters in `glyd ls` at penguin, doctor's NVIDIA fix on a
   Mac, the `:cpu` image's `--gpus all`, Qwen4's hummingbird reason, the reply's `model` with an adapter on three routes, GPU 7 on 8xh100, install.sh's
   "compression program" on a Mac).

## main against v0.38.2

Nothing that works in v0.38.2 is broken on main. On main and not in v0.38.2: North reads images (#902), Qwen4 hummingbird directories (#899, not
run here). The four faults above are in both.

## What was not audited

- Qwen4 on the card (113.7 GB of download, 57 GB of hummingbird directory): too little disk free on the PC that day.
- Anything on two GPUs (one card here), the arm64 image (no emulation registered), Homebrew on Linux (not on the PC), Windows.
- The LoRA arithmetic against a reference engine: #850's run against vLLM stands; here only that each route selects the adapter and that its
  effect is the same token for token on main and v0.38.2.
- Speeds: not tuned, not compared.
