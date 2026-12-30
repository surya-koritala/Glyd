# About this guide

## What Glyd does

Glyd compresses an LLM and runs it. It packs the weights losslessly and decodes them inside the GPU kernels (the KV cache
too, in 12-bit lossless pages, where `GLYD_KV=lossless` asks for them and the plan finds them no bigger than bf16 pages), so a model that does not fit your GPU in bf16 often fits with every weight the release's own ([what lossless means](levels.md#what-lossless-means)). When lossless is not enough there are
lossy levels, experts kept in RAM, and more GPUs. It is one program written in Rust, from the compressed file to the
tokens, with an OpenAI and Anthropic compatible server and a chat page.

## Features

- Lossless weights, bit for bit, decoded in the kernels; the KV cache in bf16 pages, or in 12-bit lossless pages where `GLYD_KV=lossless` asks for them (where the model's attention has heads of 128, 256 or 512 channels or is a latent attention, and no draft model runs beside it) and the plan finds that they reserve no more than bf16: `fit` and `run` say which.
- Four lossy levels (kestrel, linnet, wren, hummingbird) for when a model still does not fit.
- Mixture-of-experts models with their experts in RAM or on the SSD.
- One model across the GPUs of a machine, and across machines with Starlings (experimental).
- A server for the OpenAI and Anthropic APIs, with tools and constrained JSON, and a chat page.
- `fit`: the plan for your GPU before anything is downloaded.

## How it works

1. You name a model: `granite4.2:3b`, `ibm-granite/granite-4.2-3b`, or a path.
2. `fit` reads the model's config and plans a level, where the weights go and how much context fits.
3. On the first run Glyd downloads the model and packs it for your GPU (and, where its plan has the 12-bit KV pages, builds their tables once).
4. The kernels read the packed weights and decode them as they compute. Nothing is unpacked into memory first.
5. `run` gives a chat in the terminal and at `http://localhost:8000`. `serve` gives the same server for programs.

The design is in [docs/architecture.md](https://github.com/surya-koritala/Glyd/blob/main/docs/architecture.md).

## How to use it

[Install](install.md), then [first run](first-run.md): a few commands. [Choosing a level](levels.md) when the model does not
fit. [Serving](serve.md) and [connecting tools](tools.md) to use it from other programs.
[What runs on a 16 GB card](16gb.md) is the short way through all of it on one page, with what was measured there.

## What runs today

- NVIDIA Turing or newer (RTX 20 series and up, T4, A10, A100, L4, L40S, H100), Linux x86_64, driver 535 or newer (570 for Blackwell).
- The families are on the [Models](models.md) page, generated from the code.
- A 180B mixture of experts on one 12-16 GB GPU: [Ibis](ibis.md).
- Apple silicon: the text models of many families on the Mac's GPU, a preview ([Install](install.md#on-a-mac) names them).
- A machine with no GPU: every family on the CPU backend, correct and slow.

Windows is a preview: it has been run from install to uninstall on Windows Server 2025, and not yet on Windows 10 and 11. aarch64 is built but not yet measured. AMD is a preview: it was tried on one small GPU inside a Ryzen, and on no card yet.

## Which families have been run whole

Every family of the README's table is checked on a GPU with small models of random weights, built to the layout of its releases and compared with a CPU reference.
Whether a real release of it has also been loaded whole and answered on a GPU of ours differs:

| | Families |
| :--- | :--- |
| A release has run whole | Gemma, Qwen, Llama, Nemotron, Muse, Domyn Edge, Granite, Mellum, Aion, LFM, Flint, Cosmos, Cohere, Nanbeige, Dory, MiniCPM, Alpamayo, Unlimited OCR |
| Small models of the layout only | Mistral, Kimi, GLM, DeepSeek, MiMo, MiniMax, ERNIE, Hunyuan, Ling, Bienenelfe, Beam, A.X, AliceAI, Ricursive, LongCat, Inkling, dots, Ergo, Intern, Step, Apertus, ModernBERT |

A family of the second row can meet something in a real release that its small model does not have. If one does not load or answers badly,
[open an issue](https://github.com/surya-koritala/Glyd/issues) with what it printed. The runs owed are listed in
[#841](https://github.com/surya-koritala/Glyd/issues/841).

## Pages

1. [Install](install.md)
2. [First run](first-run.md)
3. [Choosing a level](levels.md)
4. [Serving and the APIs](serve.md)
5. [Connecting tools](tools.md)
6. [Several GPUs and Starlings](multi-gpu.md)
7. [Ibis](ibis.md)
8. [Troubleshooting](troubleshooting.md), by what `glyd doctor` prints
9. [API reference](api.md) and [the background service](service.md), generated from `docs/serve-api.md` and `docs/service.md`
10. [Models](models.md), generated from `glyd-engine/src/support.rs`
11. [The model catalog](catalog.md)
12. [Checking a machine](gate.md): the M1 gate, step by step

## The command is `glyd`

Since v0.33.0 `glyd` is one program with the engine linked in: `run`, `serve`, `pull`, `ls`, `rm`, `service`, `ps`, `stop`, `fit`,
`doctor`, `login`, `connect`, `supports`, `preflight` and the rest. `glyd-engine` is the engine's own program (or a link to `glyd`) and takes the same
model commands. File compression is the same program: `glyd FILE -o FILE.glyd`.

## Benchmarks

This guide has one table of measured figures, on [What runs on a 16 GB card](16gb.md), each row with its record. Every measurement, with
its machine, build and log, is in [benchmarks/](https://github.com/surya-koritala/Glyd/tree/main/benchmarks).

## Versions

This guide at `/guide/` follows main. Each release tag that has the guide also gets its own copy at `/guide/vX.Y.Z/`, built from that tag's text.

## Supporting Glyd

Glyd is open source under Apache-2.0. [GitHub Sponsors](https://github.com/sponsors/surya-koritala) pays for the GPUs it is measured and
tested on.

<iframe src="https://github.com/sponsors/surya-koritala/button" title="Sponsor surya-koritala" height="32" width="114" style="border: 0; border-radius: 6px;"></iframe>
