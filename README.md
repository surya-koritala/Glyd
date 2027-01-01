<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/glyd-mark-white.svg">
    <img src="docs/img/glyd-mark.svg" alt="Glyd" width="56">
  </picture>
</p>

<h1 align="center">Glyd</h1>

<p align="center"><strong>Fast, compressed inference for open LLMs, from a laptop GPU to multi-GPU servers.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/glyd/"><img alt="PyPI" src="https://img.shields.io/pypi/v/glyd?label=PyPI&color=orange"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-green.svg"></a>
  <a href="https://pypistats.org/packages/glyd"><img alt="Downloads" src="https://img.shields.io/pypi/dm/glyd?label=Downloads&color=blue"></a>
  <a href="https://huggingface.co/glyd"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/Models-Hugging_Face-yellow"></a>
  <a href="https://github.com/sponsors/surya-koritala"><img alt="Sponsor" src="https://img.shields.io/badge/Sponsor-GitHub_Sponsors-ea4aaa?logo=githubsponsors&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://surya-koritala.github.io/Glyd/guide/">Docs</a> ·
  <a href="https://huggingface.co/glyd">Models</a> ·
  <a href="ROADMAP.md">Roadmap</a> ·
  <a href="https://github.com/surya-koritala/Glyd/discussions">Discussions</a> ·
  <a href="https://github.com/surya-koritala/Glyd/releases">Releases</a> ·
  <a href="https://github.com/sponsors/surya-koritala">Sponsor</a>
</p>

<p align="center"><img src="docs/img/glyd-speed.svg" alt="Tokens a second on one H100 PCIe. One person, a file given back with an edit, Qwen 4 35B: Glyd 1,134, vLLM 890, SGLang 774, Strata 523, llama.cpp 306. Nemotron, 16 people at once: Glyd 2,220, vLLM 1,902, SGLang 1,515, llama.cpp 571. 32 people at once: Glyd 2,778, vLLM 2,548, SGLang 2,366, llama.cpp 670. A 12B Gemma takes 15.8 GiB in Glyd in place of 22.3, with every weight the same." width="880"></p>

<p align="center"><sub>One H100 PCIe, 30 December 2026. How we measured, with every command and the rows we do not lead: <a href="benchmarks/gpu/h100-qwen4-one-user-2026-12-30/README.md">one person, Qwen 4</a>, <a href="benchmarks/gpu/h100-nemotron-many-users-2026-12-30/README.md">many people, Nemotron</a>.</sub></p>

Glyd is an open-source inference engine for large language models, written in Rust with its own CUDA kernels. It
compresses a model's weights, losslessly or at a lossy level you choose, plans the model to the GPUs, RAM
and disk you have, and serves it with OpenAI-, Anthropic- and Ollama-compatible APIs.

## Get started

Linux (x86_64 or aarch64) with an NVIDIA GPU and its driver:

```bash
curl -LsSf https://getglyd.com/install.sh | sh
```

Windows x86_64 (preview), in PowerShell:

```powershell
irm https://getglyd.com/install.ps1 | iex
```

Then type `glyd`: it lists the models that suit your computer and downloads the one you choose. With a model's name:

```bash
glyd fit granite4.2:3b      # the plan for this machine: level, context, where each part lives
glyd run granite4.2:3b      # chat in the terminal and at http://localhost:8000
glyd serve granite4.2:3b    # the API for your tools; glyd connect says how to point them at it
```

`glyd run` loads the plan `glyd fit` prints. Pre-packed models download from [huggingface.co/glyd](https://huggingface.co/glyd);
any other model is packed on your machine once. `glyd update` moves an install made by the installer to the latest release, or back to one you name
(`glyd update --check` says what is newest and changes nothing). The [guide](https://surya-koritala.github.io/Glyd/guide/) covers installs, levels,
serving, tools and troubleshooting.

**Several models behind one address.** `glyd service` runs in the background and loads the model a request names. Models stay loaded side by side while they
fit in the GPU's memory; when a new one needs the room, the one used longest ago is unloaded. A model you use all the time can be pinned
([the service](docs/service.md)).

## Compression levels

| Level | Bits per weight | Lossless | What it is |
| :--- | :--- | :--- | :--- |
| **penguin** | about 10.8 | yes | the release's weights, bit for bit (an FP8 or FP4 release is kept as released) |
| **kestrel** | 6.5 | no | 6-bit codes and a scale for every 32 weights |
| **linnet** | 5.5 | no | 5-bit codes |
| **wren** | 4.5 | no | 4-bit codes; exact on a quantization-aware checkpoint (Gemma 4 QAT) |
| **hummingbird** | 2 to 3 on experts, or on a dense model's matrices | no | mixture-of-experts layers: the busiest experts at 3 bits, the rest at 2; a dense model's attention and MLP matrices at 3 or 2 bits by how much each loses, made by its first run at the level |

The planner picks the best level that fits: penguin where the model fits, else the highest lossy level that does. Ask for
one with a tag: `glyd run granite4.2:3b:wren`. A mixture of experts may hold what is neither an
expert nor a feed-forward at more bits than its level's (Nemotron and Qwen4 at wren: six); the load's line and `glyd fit` say so. The KV cache is bf16 pages; `GLYD_KV=lossless` asks a server for 12-bit lossless pages where the plan finds them no bigger.

## Supported hardware

| Vendor | System | GPUs | Status |
| :--- | :--- | :--- | :--- |
| NVIDIA | Linux&nbsp;x86_64 | Turing to Blackwell: RTX 20, 30, 40 and 50 series, RTX A-series and Ada, T4, A100, L4, L40S, H100, H200 | Supported |
| NVIDIA | Linux&nbsp;x86_64 | B200 | Built, not&nbsp;run |
| NVIDIA | Linux&nbsp;aarch64 | GH200, GB200, DGX Spark, Jetson Thor | Built, not&nbsp;measured |
| NVIDIA | Windows&nbsp;x86_64 | The same GPUs as Linux x86_64 | Preview: [run from install to uninstall](benchmarks/gates/alpha-2026-12-28/README.md) on Windows Server 2025, not&nbsp;yet on Windows 10 and 11 |
| AMD | Linux&nbsp;x86_64 | Radeon RX 6000, 7000 and 9000, the larger GPUs inside Ryzen AI processors, Instinct MI300 and later | Preview: tried on one small GPU inside a Ryzen so far |
| AMD | Windows&nbsp;x86_64 | Radeon RX 6000, 7000 and 9000 | Preview: built, not&nbsp;tried |
| Apple | macOS | M-series Macs | Preview: dense models and plain mixtures of experts on the Mac's GPU, at penguin, kestrel, linnet and wren; the others on the CPU&nbsp;backend (slow) |
| None (CPU&nbsp;only) | x86_64, arm64 | | CPU&nbsp;backend (slow) |

NVIDIA GPUs need driver R535 or newer (R570 for Blackwell). AMD GPUs need no ROCm: Glyd brings AMD's runtime on Linux, and on Windows AMD's graphics driver has it. Where no GPU is found, for a model the Mac's GPU does not run yet, or
with `--device cpu`, a model runs on the CPU backend: the engine's reference arithmetic, correct and slow, at the lossless level
and at kestrel, linnet and wren
([Install](docs/guide/src/install.md#no-gpu-the-cpu-backend)). `glyd doctor` checks a machine and says what to fix.

| Setup | What runs | Status |
| :--- | :--- | :--- |
| Several GPUs, one machine | Layers split or shared across the GPUs; mixture-of-experts experts in RAM and on NVMe | Supported |
| Several machines | One model across computers with `glyd cluster` ([Starlings](starlings/)) | Experimental |

## Supported model families

Glyd supports model families, not individual models: any size or fine-tune of these families that fits the machine is taken, from the Hub or from GGUF files (16-bit ones as released; quantized ones such as Q4_K_M and Q8_0 at about the file's own size on an NVIDIA GPU, as lossy as the file), and from AWQ, GPTQ, NVFP4, compressed-tensors (packed integers, FP8, MXFP8, NVFP4, MXFP4, INT8), MLX (affine) and bitsandbytes checkpoints decoded the same way.

| Family | Levels |
| :--- | :--- |
| <img src="docs/img/families/google.png" alt="" width="20" height="20" align="texttop"> Gemma | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/qwen.png" alt="" width="20" height="20" align="texttop"> Qwen | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/meta-llama.png" alt="" width="20" height="20" align="texttop"> Llama | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/mistralai.png" alt="" width="20" height="20" align="texttop"> Mistral | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/nvidia.png" alt="" width="20" height="20" align="texttop"> Nemotron | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/moonshotai.png" alt="" width="20" height="20" align="texttop"> Kimi | penguin, hummingbird |
| <img src="docs/img/families/zai-org.png" alt="" width="20" height="20" align="texttop"> GLM | penguin, hummingbird |
| <img src="docs/img/families/deepseek-ai.png" alt="" width="20" height="20" align="texttop"> DeepSeek | penguin, hummingbird |
| <img src="docs/img/families/meta-models.png" alt="" width="20" height="20" align="texttop"> Muse | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/domyn.png" alt="" width="20" height="20" align="texttop"> Domyn Edge | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/ibm-granite.png" alt="" width="20" height="20" align="texttop"> Granite | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/jetbrains.png" alt="" width="20" height="20" align="texttop"> Mellum | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/microsoft.png" alt="" width="20" height="20" align="texttop"> Aion | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/liquidai.png" alt="" width="20" height="20" align="texttop"> LFM | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/xiaomimimo.png" alt="" width="20" height="20" align="texttop"> MiMo | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/minimaxai.png" alt="" width="20" height="20" align="texttop"> MiniMax | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/baidu.png" alt="" width="20" height="20" align="texttop"> ERNIE | penguin |
| <img src="docs/img/families/tencent.png" alt="" width="20" height="20" align="texttop"> Hunyuan | penguin |
| <img src="docs/img/families/inclusionai.png" alt="" width="20" height="20" align="texttop"> Ling | penguin |
| <img src="docs/img/families/recursivesi.png" alt="" width="20" height="20" align="texttop"> Flint | penguin, kestrel, linnet, wren, hummingbird |
| <img src="docs/img/families/nvidia.png" alt="" width="20" height="20" align="texttop"> Cosmos | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/coherelabs.png" alt="" width="20" height="20" align="texttop"> Cohere | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/aleph-alpha.png" alt="" width="20" height="20" align="texttop"> Bienenelfe | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/reflection.png" alt="" width="20" height="20" align="texttop"> Beam | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/skt.png" alt="" width="20" height="20" align="texttop"> A.X | penguin |
| <img src="docs/img/families/yandex.png" alt="" width="20" height="20" align="texttop"> AliceAI | penguin |
| <img src="docs/img/families/ricursiveai.png" alt="" width="20" height="20" align="texttop"> Ricursive | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/nanbeige.png" alt="" width="20" height="20" align="texttop"> Nanbeige | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/nvidia.png" alt="" width="20" height="20" align="texttop"> Dory | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/meituan-longcat.png" alt="" width="20" height="20" align="texttop"> LongCat | penguin |
| <img src="docs/img/families/thinkingmachines.png" alt="" width="20" height="20" align="texttop"> Inkling | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/dots-studio.png" alt="" width="20" height="20" align="texttop"> dots | penguin |
| <img src="docs/img/families/openbmb.png" alt="" width="20" height="20" align="texttop"> MiniCPM | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/nvidia.png" alt="" width="20" height="20" align="texttop"> Alpamayo | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/amazon-fmr.png" alt="" width="20" height="20" align="texttop"> Ergo | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/internlm.png" alt="" width="20" height="20" align="texttop"> Intern | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/baidu.png" alt="" width="20" height="20" align="texttop"> Unlimited OCR | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/stepfun-ai.png" alt="" width="20" height="20" align="texttop"> Step | penguin |
| <img src="docs/img/families/swiss-ai.png" alt="" width="20" height="20" align="texttop"> Apertus | penguin, kestrel, linnet, wren |
| <img src="docs/img/families/answerdotai.png" alt="" width="20" height="20" align="texttop"> ModernBERT | penguin, kestrel, linnet, wren |

Eighteen of the families have had a release of theirs run whole on a GPU by us. The others, most of whose releases are larger than the GPUs Glyd is tested on,
are checked on small models built to their releases' layout: [which is which](docs/guide/src/introduction.md#which-families-have-been-run-whole).

The engine tells a family by a model's `config.json`, not by its name. The logos are their owners' trademarks and show who makes each family; none of them endorses Glyd or is affiliated with it.

**Planned families** ([roadmap](ROADMAP.md)): none is named at present. Glyd follows the families released in the last six months. A family joins the table when the
engine runs it.

## Serving and tools

| Area | What Glyd has |
| :--- | :--- |
| APIs | OpenAI (Chat Completions, Responses), Anthropic Messages, Ollama |
| Structured output | JSON schema, JSON mode and forced tool calls, constrained on the GPU |
| Tools | Open WebUI, Continue, Claude Code, Codex CLI, Cline, OpenCode, Qwen Code, Kilo Code, Goose, Pi, Hermes Agent, aider, the OpenAI, Anthropic and Ollama SDKs, LangChain (`glyd connect`; [what ran, and when](docs/guide/src/tools.md#what-works)); a coding agent on your model, Glyd Code (`glyd code`; based on OpenCode, not made by or affiliated with the OpenCode team) |
| Background service | loads a model on the first request, unloads it when idle (`glyd service`) |
| Operations | health and readiness, Prometheus metrics, OpenTelemetry traces, draining on shutdown |
| Security | listens on localhost by default, API keys, Host and Origin checks; signed releases |

## File compression

Glyd began as a lossless compressor for the files that fill object storage, and still ships it: `glyd compress FILE -o OUT`,
`glyd decompress`, a store that compresses across objects (`glyd-store`), and the `glyd` crate. It is separate from the
engine: [docs/codec/README.md](docs/codec/README.md).

## Development and contributing

Contributions are welcome, from bug fixes and docs to model support and kernels.

```bash
git clone https://github.com/surya-koritala/Glyd && cd Glyd
cargo build --release -p glyd --features engine   # glyd with the engine linked; its kernels need the CUDA toolkit (12.8 or newer)
cargo test -p glyd-engine                          # host-side tests, no GPU needed
```

1. Fork the repository and branch from `main`. For larger changes, open an issue or a
   [discussion](https://github.com/surya-koritala/Glyd/discussions) first.
2. Add tests with the change. Commits carry a DCO sign-off (`git commit -s`).
3. Open a pull request saying what changed and how you tested it.

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[good first issues](https://github.com/surya-koritala/Glyd/labels/good%20first%20issue). Design notes:
[docs/architecture.md](docs/architecture.md).

## Community

- **Questions and ideas:** [GitHub Discussions](https://github.com/surya-koritala/Glyd/discussions).
- **Plans:** the [roadmap](ROADMAP.md), with one GitHub milestone per release.
- **Security reports:** [SECURITY.md](SECURITY.md).
- **Governance and the name:** [GOVERNANCE.md](GOVERNANCE.md).
- **Support the work:** [GitHub Sponsors](https://github.com/sponsors/surya-koritala) funds the GPUs Glyd is measured and tested on.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Releases v0.29.0 to v0.32.1 were published under BUSL-1.1.
