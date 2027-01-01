# Troubleshooting

Start with `glyd doctor`. It prints one line for each thing a run needs and ends with
"Everything glyd run needs is here." (exit 0) or "N thing(s) to fix." (exit 1). Fix the lines it names, in order.

In Glyd Code, *Health* says the same in plain words and mends what Glyd can mend: `/glyd`, *Health* in the terminal, *Settings*, *Glyd* on the page. Updates, *Start when I log
in* and the latest lines of Glyd's log are there too.

For a bug report, run `glyd doctor --json` (the bundle on the screen) or `glyd doctor --bundle` (the same in a file, `glyd-bundle-TIME.json`, or
`--bundle FILE`) and attach it. It holds the versions, every check with its fix, each GPU's memory and the terms a plan is made of (what the engine keeps
free, its work, the computer's memory kept for the system), each backend detected or rejected and why, the plan `run` would load for Granite 4.2 3B here, the
ports, the models in the caches, the `GLYD_*` and `HF_*` environment, the service's configuration and the end of its recent logs. Tokens, keys, credentials in
addresses and your home folder are taken out of it (`~`); `--no-logs` leaves the logs out. Read it before you post it.

For a public place, `glyd doctor --report` prints a shorter report instead: the lines about the computer (system, CPU, GPU, driver, memory, the
backends, the sample plan), the verdict, and the models you name after it (`glyd doctor --report ORG/NAME`). It has no folder, no token, no
environment, no logs and no model you did not name, and it is sent nowhere: you post it or not.

When `glyd run`, `glyd serve` or `glyd service` ends by a panic or by an engine error it cannot go on after, a short record of it is written in
glyd's state folder (`~/.local/state/glyd/crashes/`, or under `$XDG_STATE_HOME`): the version, the flags (a value only where it is a number or a time), the GPU and driver,
the panic's message and place, and the last lines of the engine's log where it has one. The last 5 are kept, nothing is sent, and `glyd doctor --report` ends with the
latest one (without the log). `GLYD_NO_CRASH_RECORD=1` turns it off.

## Exit codes

| Code | Meaning |
| :--- | :--- |
| 0 | Done. For `supports` and `preflight`: the engine runs it. |
| 1 | Something went wrong, or a wrong flag, or the Hub did not answer. The message says what and what to do. A flag that no command reads is refused before anything starts, with the nearest flag there is: `glyd run: --exact-reply is not a flag of this command, nor of any other, and nothing was started. Did you mean --exact-replies?` (a flag that another command takes is refused beginning the same way, and names the commands that take it) |
| 3 | The engine cannot run this model on this computer: the model's kind, the GPU, the driver, or not enough memory. The reason is on stderr. A program that started the engine can then run the model another way. |

## By doctor line

| `doctor` says | Cause | Fix |
| :--- | :--- | :--- |
| `GPU  none usable: no CUDA driver ...` | No NVIDIA driver loaded, or no GPU visible to the process. | Check `nvidia-smi`. Install the driver (580 or newer). In a container, give it the GPU (`--gpus all`). An empty `CUDA_VISIBLE_DEVICES` hides every GPU. |
| `cuInit: CUDA error 100` in a container that saw the GPU before (`nvidia-smi` in it: `Failed to initialize NVML: Unknown Error`) | systemd reloaded its units on the host, as a package upgrade does, and Docker's GPU access was lost with it. | Restart the container. To keep it from happening, name the device files too: `docker run --gpus all --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm ...` (one `--device /dev/nvidiaN` a GPU). |
| `older than the engine runs on (Turing or newer)` | Compute capability below 7.5: Volta, Pascal and before. | Nothing on this card. RTX 20 series and later, T4, A10, A100, L4, L40S and H100 run. |
| `driver  too old: the driver here runs CUDA 12.x ...` | The engine's kernels need the CUDA version the message names: a release carries CUDA 12's kernels beside CUDA 13's and runs on CUDA 12.2 (driver 535 or newer; 12.8, driver 570, for Blackwell), a build with CUDA 13's kernels alone needs CUDA 13.0 (driver 580 or newer). | Update the driver. On Ubuntu: `sudo apt install nvidia-driver-580` (or `sudo ubuntu-drivers install`) and reboot; elsewhere the installer at nvidia.com/drivers. |
| `GPU library  not found` | `GLYD_GPU_LIB` names a GPU library that does not load (the engine loads one only where the variable names it). | Unset `GLYD_GPU_LIB`: the engine runs its own kernels. |
| `cuBLAS  not found` | Not an error. Long prompts use the engine's own products, a little slower. | Optional: install the CUDA 13 cuBLAS where the loader finds it (a development build also takes `GLYD_CUBLAS`, a path; a release build ignores it). |
| `cache`, `models`: a low "free" figure | The packed copy and the downloads need disk: the download is the model's size on the Hub, and the packed copy is extra. | Free space, or move them: `GLYD_CACHE=/big/drive` for packed models, `HF_HOME=/big/drive` for downloads. |
| `Hub token  none` | Fine for public models. | For a gated model, accept its licence on the model's page, then `glyd login` (a token from huggingface.co/settings/tokens), or set `HF_TOKEN`. |
| `backend ...` | Each backend (CUDA, ROCm, Metal, CPU) is said detected or not, with its version, and accepted or rejected with the refusal `run` would give. | Only a rejected backend that is the one you need is a problem: its line has the fix. |
| `GPU budget`, `RAM` | The terms a plan is made of: free memory, what the engine keeps and its work, the computer's memory kept for the system. | A small "for the weights and the cache" means little room: close programs that use the GPU. |
| `sample plan  ... does not load here` | Granite 4.2 3B, a small model, has no level that loads on this GPU and memory. | Not an error: a bigger model will not either. `glyd fit MODEL` shows each level. |
| `port  ... is in use by ...` | A program holds the service's port (11434) or a server's first port (8000). | Stop it, or `glyd service --port N`; a server takes the next free port up to 8020. |
| `Hub  ...: <error>` | The Hub is not reachable: no network, a proxy, or IPv6 that fails. | Check the network. `GLYD_IPV4=1` forces IPv4. Behind a proxy: `HTTPS_PROXY`, and its certificate authority in `SSL_CERT_FILE` ([Proxies, company certificates and no network](corporate-networks.md)). `HF_ENDPOINT` names a mirror. A model already downloaded runs with `--offline`. |
| `proxy  ... does not hold a proxy's address` | `HTTPS_PROXY` (or the variable named) is set to something that is no proxy's address. | `HTTPS_PROXY=http://HOST:PORT`, or unset it. |
| `certificates  ... names ..., which cannot be read` | A variable names a certificate file that is missing or holds no certificate. | Name a PEM file in `SSL_CERT_FILE`, or unset the variable. |

## Refusals from `run` and `serve`

These are exit 3 unless noted. The message says what to do; the usual ones:

| Message starts | What it means | What to do |
| :--- | :--- | :--- |
| `X is a ...ForCausalLM model, which this engine does not support yet` | The model's kind is not one of the [Models](models.md) families. | Pick a model of a listed family; `glyd supports MODEL` says whether the engine runs one before anything is downloaded. |
| `GLM-5.3-Flash (GLM-5.3-Flash) runs at the penguin and hummingbird levels in this engine, not linnet` | The family does not run that level. | Use the level the message offers, or see [Models](models.md). |
| `it needs ... GiB of GPU memory` | The model does not fit at the level and context asked. | A lower level, a smaller `--context`, another GPU, or for a mixture of experts more of the computer's memory (`--host-memory`). `glyd fit MODEL` shows each level's size first. |
| `X has no chat template in its files` (not a refusal) | The model runs, but a chat reaches it as plain lines, and requests with tools are refused. Right for a model that only continues text; for a chat model a file is missing from its folder. | Fetch the release whole (`glyd pull ORG/NAME`), or `--chat-template FILE`. |
| `... runs on the CPU backend (no GPU was found)` (not a refusal) | No GPU here: the model runs on the CPU, slowly. | Expected on a machine without a GPU, and on a Mac for a model its GPU does not run yet, which `glyd fit MODEL` explains ([Install](install.md#no-gpu-the-cpu-backend)). A small model; `glyd fit MODEL` says whether it fits the memory. |
| `X does not fit this computer's memory: it needs ...` | The plan of the CPU backend, or of a Mac's GPU: weights, keys and values and the margin for the system are more than is free. | A smaller model, less `--context`, fewer `--users`, or `--host-margin GIB` to keep less for the system. |
| `X at the hummingbird level on the CPU: the CPU backend runs penguin, kestrel, linnet and wren` | Hummingbird's experts are read by the GPU's kernels alone. | Run another level on the CPU (`glyd run MODEL:wren --device cpu`), or hummingbird on an NVIDIA GPU. |
| `this build of Glyd has no kernels for AMD GPUs` | A release from before AMD's kernels were in it, or a build of your own without them. | `glyd update`; from source, `GLYD_HIP=1 cargo build --release -p glyd --features engine`. |
| `an AMD GPU that this user may not open (/dev/kfd)` | Linux gives the GPU's compute part to the groups `render` and `video`. | `sudo usermod -aG render,video "$USER"`, then sign out and in again. |
| `an AMD GPU, but AMD's runtime (HIP) is not here` | It could not be downloaded, or the program has not been started since the card was put in. | `glyd backend fetch`, which needs no administrator rights ([AMD's runtime](https://github.com/surya-koritala/Glyd/blob/main/docs/backends.md#amds-runtime)). |
| `an AMD GPU, but this program was not given it (/dev/kfd is not here)` | A container without the GPU. | `docker run --device /dev/kfd --device /dev/dri ...`. |
| `Apple GPUs are not supported yet` | A plan for a preset with an Apple GPU, or a machine file that mixes Apple GPUs with others (`--machine`). | On a Mac itself `glyd run` and `glyd serve` use the Metal backend; a machine file of Apple GPUs alone (a cluster of Macs, as `glyd cluster` writes it) is planned as one Metal stage a Mac. |
| `glyd service` says its port is in use, and names the program | Something else has the service's port. The service never moves to another port. | Stop that program, or `glyd service --port N`; `glyd ps`, `stop` and `run` read `--port N` or `GLYD_SERVICE_PORT=N`. |
| `port 8000 is in use by another program` (exit 1) | You gave `--port` and something else has it. | Another port, `--port 8001`. Without `--port` the server takes the next free port up to 8020. |
| `Gemma 4 ... not in this engine yet` | Gemma 4's 26B-A4B is refused. | Gemma 4 E2B, E4B, 12B or 31B. |
| `the Hugging Face Hub would not show X` (exit 1) | The name is wrong, or the model is gated or private. | Check the name (`ORG/NAME`). For a gated model, accept the licence and run `glyd login`. |
| `X is a gated model on the Hugging Face Hub` (exit 1) | The Hub gives its files only to an account that has accepted its terms, and your token is not one (or no token is set). | Open the model's page signed in to the Hub and accept its terms (some models' authors grant access by hand: the page says when), then `glyd login` with a read token of that account. |

## The server seems to use far more memory than its weights

A model with tables read by rows (Qwen 4's n-gram tables and its embedding: 42 GB for Qwen 4 35B-A3B) keeps them in the computer's memory where there is room for all of them, and the
start says so: "Its tables read by rows (39.1 GiB) are read into the computer's memory behind the start". `top` then shows them as the server's memory (RES, and
SHR beside it). They are file pages: `free` still counts them as `available`, and the system hands them to any program that asks for memory; the server then
reads its rows from the disk again. To keep more memory out of their reach, raise the margin: `glyd serve MODEL --host-margin 32` (GiB).
Where the GPU has room left once the context, the users and the guesses have theirs, the embedding is on the GPU and not among those tables: `glyd fit MODEL` says so,
with the bytes it takes there. Nothing is given up for it.

## The first minutes of a server on a cloud volume are slower

The same tables are read from the disk until they are in memory. A local drive brings them in within a minute; a cloud volume of 125 MB/s needs five to six minutes for
Qwen 4 35B-A3B. The server answers from the start, and says when it is at its full speed: "Its tables read by rows are in the computer's memory now".
Where the computer has no room for them, the start says that too, and every prompt waits for its rows: a faster disk or more memory helps, a faster GPU does not.

## Still stuck

Run `glyd doctor` and `glyd preflight MODEL` and put what they print in an
[issue](https://github.com/surya-koritala/Glyd/issues) with the model, the command and the GPU. For Ibis, choose "Ibis:
something went wrong".
