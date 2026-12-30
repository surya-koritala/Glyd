# Ibis: a big MoE on one GPU

Ibis runs Qwen3.8-Flash-Next, a 180B mixture of experts, on one 12-16 GB NVIDIA GPU with 32-64 GB of RAM, or with its layers
cut over two. It runs through `glyd` like any other model: `glyd run qwen3.8-flash-next` and `glyd serve qwen3.8-flash-next` download
its published packs of experts and load them at the hummingbird level. Its three modes are tags on the name, as a level is:
`qwen3.8-flash-next:precise` (the one a name with no tag takes), `:best` and `:fast`. `:penguin` is the release itself, every expert on
the GPUs (`glyd fit` says what that needs), and a pack of your own runs with `glyd run DIR:hummingbird --pack PACK`. The `ibis/` folder
holds a setup script, a chat page, tests and results; its scripts call `glyd`.

## What you need

- NVIDIA RTX 30, 40 or 50 series (or an Ampere workstation card), 12 GB or more, driver 580 or newer.
- 32 GB of RAM or more: 64 GB for the precise and best modes, 32 GB for fast.
- About 90 GB of free SSD (73 GB for fast, 97 for best).
- Linux x86_64 or Windows 10/11 x64.

## Install and run

```bash
git clone https://github.com/surya-koritala/Glyd && cd Glyd/ibis
./setup.sh
```

It checks the GPU, RAM and disk, installs Glyd, downloads the model (rerun it if it stops), asks the mode and the
context, and opens `http://127.0.0.1:8080`. Run `./setup.sh` again to start next time. With Glyd installed already, the same without
the script:

```bash
glyd pull qwen3.8-flash-next
glyd serve qwen3.8-flash-next --port 8080 --context 32768 --users 4 --page ibis/tools --no-think --temperature 0.5 --min-p 0.1
```

`--page DIR` serves the chat page in `DIR` (its `chat.html` and the files in its `web/`) in place of the built-in one; Ibis's page
renders tables, code and diagrams, runs the HTML the model writes in a sandboxed frame, and shows the GPU, CPU and RAM live. On
Windows, in PowerShell:

```powershell
git clone https://github.com/surya-koritala/Glyd; cd Glyd\ibis
powershell -ExecutionPolicy Bypass -File setup.ps1
```

## Modes

| Mode | Download | RAM | For |
| :--- | :--- | :--- | :--- |
| precise (default) | 82 GB | 64 GB | Code: long programs come out right more often. |
| best | 90 GB | 64 GB | The closest to the original. |
| fast | 68 GB | 32 GB | Quicker, and the mode for 32 GB of RAM. Weaker on long code. |

Switch with the tag, `glyd serve qwen3.8-flash-next:best` (or `:fast`); with the scripts, `tools/download.sh --best`, then `tools/serve.sh --best`. The speed and quality of each mode, with
the machine and logs, are in [ibis/README.md](https://github.com/surya-koritala/Glyd/blob/main/ibis/README.md) and
[ibis/results](https://github.com/surya-koritala/Glyd/tree/main/ibis/results). The CPU matters nearly as much as the GPU,
because the experts that miss the GPU's cache run on it.

## Using it

- Chat: `http://127.0.0.1:8080`. OpenAI API at `http://127.0.0.1:8080/v1` (any key, any model name), Anthropic API at `/v1/messages`.
- Context up to 262,144 tokens; the scripts' default is 32,768 (`--context 65536` for more; with the scripts, `GLYD_CTX=65536 tools/serve.sh`).
- 4 requests at once by default (`--users N`, 1 to 128, as many as the card's memory holds; with the scripts, `GLYD_USERS=N`).
- Two NVIDIA cards: `glyd serve` runs this model's packs on one card. `GLYD_GPUS=0,1 tools/serve.sh` cuts the layers over two, each card
  holding its layers and a cache of their experts, through the earlier server (`glyd-engine qwenserve --gpus 0,1`), which answers one
  request at a time. `GLYD_GPUS=1` runs on the second card alone.

The scripts' earlier variables (`GLYD_CTX`, `GLYD_USERS`, `GLYD_GPUS`, `GLYD_QWEN`) still work; each prints the `glyd` flag it is now.
The model's earlier programs inside `glyd-engine` (`qwenserve`, `qwenget`, `qwenbench`, `qwenmcp`) are superseded by `glyd serve`,
`glyd pull` and `glyd bench`; they stay until the two-card split and the MCP server have moved
([ibis/README.md](https://github.com/surya-koritala/Glyd/blob/main/ibis/README.md#the-earlier-programs)).

More: [ibis/README.md](https://github.com/surya-koritala/Glyd/blob/main/ibis/README.md),
[ibis/docs/CLIENTS.md](https://github.com/surya-koritala/Glyd/blob/main/ibis/docs/CLIENTS.md) for what is tested with tools.
