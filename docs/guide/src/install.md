# Install

## What each machine gets today

| Machine | What you get |
| :--- | :--- |
| Linux x86_64, NVIDIA Turing or newer (RTX 20 series, T4 and later), driver 535 or newer (570 for Blackwell; 580 for a build with CUDA 13 kernels alone) | The engine: `run`, `serve`, `fit`, `doctor`. |
| Linux x86_64, NVIDIA older than Turing (Volta, Pascal and before) | Refused: "older than the engine runs on". |
| Linux aarch64 (Grace, Jetson, DGX Spark) | The engine, planned as on x86_64 and built and unit-tested for aarch64 (CI, no GPU); it has not run a model on one yet. |
| macOS, Apple silicon | The engine: `run`, `serve`, `fit`, `doctor`. The text models of the families named below run on the Mac's GPU (Metal), at penguin, kestrel, linnet and wren; the others on the CPU backend, correct and slow. |
| Windows x86_64, NVIDIA Turing or newer, driver 535 or newer | The engine: `run`, `serve`, `fit`, `doctor`, from a zip with `glyd.exe` (the engine linked in) and `install.ps1` (below), which fetches the kernels of the machine's GPU (about 6 MB). Run from install to uninstall on an A10G under Windows Server 2022: [the record](https://github.com/surya-koritala/Glyd/blob/main/benchmarks/gates/windows-2026-12-23/README.md) has what passed and what failed. Under Windows' WDDM driver the plans keep 1 GiB more of the GPU free than on Linux. [Ibis](ibis.md) has PowerShell scripts for its own model. |
| AMD (Linux x86_64: Radeon RX 6000, 7000 and 9000, the larger GPUs inside Ryzen AI processors, Instinct MI300 and later) | A preview: the same line as above. It needs no ROCm. It was tried on one small GPU inside a Ryzen, and on no card yet; on Windows (Radeon alone) it is built and not tried. |
| No GPU (Linux x86_64 or aarch64) | The engine on the CPU backend, as on a Mac (below): the engine's bundle, `--engine=cpu` with the release script. |

The refusals are what `glyd run` prints (exit 3). `glyd doctor` says what the machine has.

## The release script

```bash
curl -LsSf https://getglyd.com/install.sh | sh
```

On Linux x86_64 with an NVIDIA GPU, the script installs `glyd` with the engine in one folder (its kernels are in the program: no GPU library)
(about 100 MB, no Python, no PyTorch), checks each download against the release's sha256, and ends with what `glyd doctor` finds, in short, and
the command to type next. Where the folder of the links (`~/.local/bin`) is not on your PATH, it adds one line to your shell's startup file (`~/.bashrc`, `~/.zshrc`, or a
file of its own for fish), says so, and takes that line out again with `--uninstall`; `GLYD_NO_PATH=1` leaves the file as it is. At a terminal it prints a few lines; a log
and `GLYD_VERBOSE=1` have every step. It
also sets up the background service as a user unit of your account (see [Serving](serve.md)); `GLYD_NO_SERVICE=1` in front of
`sh` leaves that out. Nothing it installs is Python, and no command of this guide starts Python.

On a Mac it installs the release's `glyd` for the Mac, with the engine linked in ([On a Mac](#on-a-mac)). On Linux with no NVIDIA GPU, or one older than Turing, it installs the file compression program, and with `--engine=cpu` the engine too,
which runs models there on the CPU backend. At a terminal it installs the engine there without being asked, and says so where the computer has an NVIDIA card
whose driver is not installed.

On Linux its first line says the GPU it found and what it installs for it, from `nvidia-smi`: the GPU's name, its driver and its compute capability.

```text
==> GPU: NVIDIA GeForce RTX 4080 SUPER, driver 580.95.05, compute capability 8.9: installing the compression program and Glyd's engine for this GPU.
```

`--engine=gpu`, `--engine=cpu` or `--engine=none` chooses instead (`curl -LsSf https://getglyd.com/install.sh | sh -s -- --engine=cpu`, or
`GLYD_ENGINE=cpu` in front of `sh`): `gpu` installs the engine for an NVIDIA GPU, with the background service and `glyd doctor`, even where no GPU
answers yet (a driver you install after; where none answers, the install says so and that `glyd run` uses the CPU backend until one does, and ends on
`glyd fit granite4.2:3b`, not on the `glyd run granite4.2:3b` of a machine with a GPU); `cpu` the engine for the CPU backend; `none` the compression program alone. `glyd doctor` names the
same GPU on its `GPU` line. (`GLYD_CPU_ENGINE=1`, from earlier releases, is `--engine=cpu` where no GPU answers.)

## On a Mac

`glyd run` and `glyd serve` run a model on the Mac's own GPU, through Metal, with nothing more to install, where the GPU has every kind of its layers: at the
lossless level (penguin) from the release's own weights, and at kestrel, linnet and wren, where the family has those levels, from the model's packs, which take
a half to a third of the memory (`glyd run MODEL:kestrel`; the first run packs the model, once).

The families whose text models run whole on it: Qwen, Llama, Mistral, Nemotron, Kimi, GLM, DeepSeek, Muse, Domyn Edge, Granite, Mellum, Aion, LFM, MiMo, MiniMax, ERNIE, Hunyuan, Ling, Flint, Cosmos, Cohere, Bienenelfe, Beam, A.X, AliceAI, Ricursive, Nanbeige, Dory, LongCat, dots, MiniCPM, Alpamayo, Ergo, Intern, Step, Apertus.
Gemma 4 12B and 31B run whole on it too; E2B and E4B do not run on a Mac's GPU yet.

Each kind of layer is held to the engine's reference arithmetic on small models, at each of the four levels. Of the releases themselves, ones of Granite,
Mellum, Nanbeige, MiniCPM and Cohere have been run on a Mac's GPU so far.
`glyd fit MODEL` says before a download what each level needs and which of the two runs the model, the GPU or the CPU backend, and why where it
is the CPU: a kind of layer the Metal backend does not have yet.
Images are read on the Mac's GPU too, at every level: the vision tower runs in the 16-bit weights of the release, each of its stages held to the same
reference on small models, and releases of MiniCPM and Cohere have answered about a picture there. An MLX checkpoint's images are
read as its release's where its vision tower is found whole ([first run](first-run.md)). Not read there yet: clips of audio, the images of
Granite Vision, and pages read by Unlimited OCR's second release. A model whose images the GPU does not read is served for text,
says why as it starts, and refuses an image in words; so does the CPU backend, which reads text alone. `--device cpu` asks for the CPU backend, `--device metal` refuses to fall back to it.

- The model and its keys and values are held in the memory the CPU and the GPU share, within the limit macOS gives the GPU; `glyd doctor` shows
  that limit and how to raise it.
- Several requests at once share a pass, a new prompt is read beside the replies being written, and a conversation's next turn goes on from what was
  already run.
- The dense layers' products and attention are made for speed at these four levels; a mixture of experts' products and an MLX checkpoint's are the plain
  ones still. It has been timed on an Apple M4 alone, so it is a preview.

## No GPU: the CPU backend

Where no GPU is found, and on a Mac for a model its GPU does not run yet, `glyd run` and `glyd serve` run the model on the CPU backend, and say so in their first
line; `--device cpu` asks for it on a machine with a GPU, `--device gpu` refuses to fall back. What it is and what it is not:

- It runs a model of every family the engine describes (the families of [Models](models.md); a family whose description it cannot run is
  refused in words) at the lossless level: the release's own weights, as stored. A lossy level (`:kestrel`, `:linnet`, `:wren`) runs too: the
  model is packed at the level as for a GPU (or the pack is taken from the cache or the Hub), and its packs are decoded to bf16 as it loads, so
  the replies are the level's. Its memory is not smaller than penguin's: the decoded weights are two bytes a parameter, and twice that while
  they load. `:hummingbird` is the GPU's. A quantized GGUF file or checkpoint runs, decoded as on a GPU.
- It is the engine's reference arithmetic of the layer kinds, the one every GPU kernel is checked against: correct (its logits are the reference's,
  bit for bit), and slow. Nothing on it is tuned yet: expect a few tokens a second for a model of 1B parameters, fewer for a larger one, and a
  prompt read at about the same rate (LFM3-1.7B on an Apple M1 Max: about 8 tokens a second written, 7 read). `glyd serve --users N`
  holds N conversations at once (4 by default), each its own keys and values; a step runs their tokens one after another, so each reply is
  what it would be alone, and the speed is shared.
- It needs the computer's memory for the weights (two bytes a parameter), the keys and values (in f32) and what is kept for the system
  (`--host-margin`). `glyd fit MODEL` (or `glyd fit MODEL --device cpu` beside a GPU) prints that plan before anything is downloaded; the
  context is 8,192 tokens unless `--context` asks for another. Images are not read on the CPU yet.
- `glyd doctor` says `GPU none found: models run on the CPU backend here` and `backend CPU built`.

The copy of the script at getglyd.com is the one the owner last put there at a release (`RELEASING.md`, step 5); a release's own script is at its tag, and installs that release:

```bash
curl -LsSf https://raw.githubusercontent.com/surya-koritala/Glyd/v0.34.2/scripts/install.sh | sh
```

The release has the engine bundles `glyd-engine-v0.34.2-linux-x86_64.tar.gz` and its `.sha256`
([releases](https://github.com/surya-koritala/Glyd/releases/tag/v0.34.2)).

From v0.42.0 the script takes the engine without its GPU kernels, `glyd-core-vX.Y.Z-PLATFORM.tar.gz`, and then fetches the one package of them this
computer's GPU takes ([Packages of GPU kernels](backends.md)). `glyd-engine-vX.Y.Z-PLATFORM.tar.gz` has all of them in the program, for a computer with no network or
one whose GPU changes: `GLYD_ENGINE_TARBALL=FILE` installs it.

## Windows

```powershell
irm https://getglyd.com/install.ps1 | iex
```

The script downloads the release's `glyd-core-vX.Y.Z-windows-x86_64.zip`, checks it against the `.sha256` beside it, puts `glyd.exe` in `%LOCALAPPDATA%\Glyd`,
fetches [the package of kernels](backends.md) this computer's GPU takes, adds that folder to your user PATH, and ends with what `glyd doctor` finds, in short, and the command to type next. Of a release up to 0.41.0 it
takes `glyd-engine-vX.Y.Z-windows-x86_64.zip`, which has every kernel in the program. No administrator rights. `$env:GLYD_RELEASE_URL` (a mirror or a folder), `$env:GLYD_VERSION`, `$env:GLYD_HOME` and `$env:GLYD_NO_PATH = '1'`
change where it reads from and writes to.
Type it in a PowerShell window, or keep it in a `.ps1` file: Windows Defender has stopped `powershell -Command "irm ... | iex"` started by another program, for its command line.

winget: a manifest of each release's zip is in the repository (`winget/manifests/g/Glyd/Glyd/`). Once the package is in winget's own
repository, `winget install Glyd.Glyd` installs the same zip; until then, the script above.

## Docker

```bash
docker run --gpus all -p 8000:8000 -e GLYD_API_KEY=KEY -v glyd-cache:/home/glyd/.cache ghcr.io/surya-koritala/glyd serve MODEL --host 0.0.0.0
```

`ghcr.io/surya-koritala/glyd` (tags `X.Y.Z` and `latest`) is `glyd` with the engine, for Linux x86_64 and aarch64, on NVIDIA's CUDA base image
with cuBLAS. The host needs the NVIDIA driver (535 or newer) and the NVIDIA Container Toolkit, which `--gpus all` uses; started without
`--gpus`, the same image runs models on the CPU backend (correct and slow). `ghcr.io/surya-koritala/glyd:cpu`
(`X.Y.Z-cpu`) is the compression program alone, on Debian: its `glyd run` and `glyd doctor` name the engine's image, with and without `--gpus all`. Both are made from the release's own files, not from source: the build checks the
Sigstore signature of the release's `SHA256SUMS` and `SHA256SUMS-engine` and each tarball's sha256 against them, as the release script does
(`docker/Dockerfile`).
The same image on CUDA 13's base, with cuBLAS 13, is `ghcr.io/surya-koritala/glyd:X.Y.Z-cuda13` (and `cuda13` for the newest release): for
nodes whose platform asks for CUDA 13's libraries in the image. Either image runs on a node whose driver is new enough for it; the default is
CUDA 12.9's, which older drivers run too.

- `glyd serve` listens on 127.0.0.1 unless told, which inside a container is the container's own: `--host 0.0.0.0` lets the published port reach it,
  and a server on an open address needs an API key (`GLYD_API_KEY`), or `--insecure-no-auth` where an open server is what you mean (then publish the
  port on this computer only: `-p 127.0.0.1:8000:8000`).
- Models and the packed copies are kept under `/home/glyd/.cache` in the container: the volume (`-v glyd-cache:/home/glyd/.cache`) keeps them
  between runs. `-e HF_TOKEN=...` for a gated model.
- `docker run --rm --gpus all ghcr.io/surya-koritala/glyd doctor` checks the machine as the container sees it; `--ulimit memlock=-1:-1` lifts the
  locked-memory limit doctor names.
- The images are pushed when a release is published, from v0.37.0 on (`0.37.0` and `0.37.0-cpu`).
- There is no image for AMD GPUs yet. The build and its image exist (`docker/Dockerfile`, target `rocm`), and are published once they have run on AMD's cards.

## Uninstalling

The scripts' uninstall comes with the release after v0.37.0. The scripts at getglyd.com are v0.37.0's until that release: they take no
`--uninstall` (nor `-Uninstall`), ignore it and install again, the background service too. With v0.37.0, take it out by hand:

```bash
glyd service uninstall
rm -f ~/.local/bin/glyd ~/.local/bin/glyd-engine ~/.local/bin/glyd-store && rm -rf ~/.local/share/glyd/cli
```

From the release after v0.37.0:

```bash
curl -LsSf https://getglyd.com/install.sh | sh -s -- --uninstall
```

Takes out what the release script put in: the background service, `~/.local/share/glyd/cli` and the links to it in `~/.local/bin`.
The models and the cache (`~/.cache/huggingface/hub`, `~/.cache/glyd`) and the config file (`~/.config/glyd`) stay, and it says where they
are; delete those folders to free the space. `GLYD_UNINSTALL=1` in front of `sh` does the same. A `glyd` from Homebrew, pip or uv is removed by
that tool (`brew uninstall glyd`, `pip uninstall glyd`, `uv tool uninstall glyd`).

On Windows, in PowerShell (also from the release after v0.37.0; with v0.37.0, delete `%LOCALAPPDATA%\Glyd` and take its entry out of your
user PATH):

```powershell
& ([scriptblock]::Create((irm https://getglyd.com/install.ps1))) -Uninstall
```

Takes out the background service (up to v0.43.0 it did not: run `glyd service uninstall` first), then `glyd.exe`, `glyd-engine.exe`, the engine's licence, its credits (`NOTICE-engine`) and its GPU libraries from the install folder (`%LOCALAPPDATA%\Glyd`, or `$env:GLYD_HOME`),
the folder's entry on your user PATH, and the folder itself where nothing else is left in it: it removes those files by name, never the folder as a whole.
The models and the cache (`%USERPROFILE%\.cache\huggingface\hub`, `%USERPROFILE%\.cache\glyd`) and the config file (`%APPDATA%\glyd`) stay, and it says where they
are. `$env:GLYD_UNINSTALL = '1'` before `irm https://getglyd.com/install.ps1 | iex` does the same. A `glyd.exe` that is still running is not removed: the script
says which file, and stopping glyd and running it again takes it out.

## Updating: `glyd update`

```bash
glyd update             # the latest release
glyd update 0.36.1      # a named release, to go back
glyd update --check     # what is installed, what is staged and what is newest; nothing is changed
glyd update --download  # download and check the latest release, and stop there; the next glyd update puts it in place
```

For a `glyd` that `install.sh` or `install.ps1` installed, `glyd update` downloads the same files the installer would for this computer (the
compression program's tarball; on Linux with the engine, the engine's bundle beside it; on Windows the zip), checks each against the release's
`SHA256SUMS` (`SHA256SUMS-engine` for the engine's), fetched over TLS, and checks its Sigstore signature with cosign as `install.sh` does: the cosign
on your PATH, else the release of cosign the installer pins, downloaded and checked against its sha256. The file must be signed by the release
workflow that built it, at the release's tag; `GLYD_SKIP_VERIFY=1` leaves the signature out (the sha256 is still checked). On Windows, with no cosign
on the PATH, the signature is not checked (as `install.ps1` does not check it) and `glyd update` says so.

The files are downloaded into a staging folder beside the install (`~/.local/share/glyd/.cli.update`, on Windows `%LOCALAPPDATA%\.Glyd.update`). A
download that is cut off (the network drops, the computer sleeps, Ctrl-C) leaves what it got, and the next `glyd update` asks for the rest alone. Each
file is checked there, and the new build is laid out in full and started once before anything of the install changes; a failed download or check
changes nothing. Then it is put in place in one step: each file renamed over the installed one, so that `glyd` runs at every moment (on Windows
`glyd.exe` is renamed aside and replaced, since a running program cannot be overwritten). A swap that is cut off is finished by the next `glyd update`.
The build it replaced is kept beside the install (`cli.previous`, `Glyd.previous`): `glyd update OLD` puts it back with no download.

The background service (`glyd service install`: launchd on macOS, a scheduled task of your own account on Windows (no administrator), the systemd user unit on Linux, or install.sh's unit) runs
the old build until it starts again: `glyd update` restarts it on the new build when it is answering no request. Where it is busy it waits for those
requests to end, ten minutes at the most; still busy then, it leaves the service on the old build and says the command that restarts it. A service that
is not running starts the new build when it next starts. Models, the cache and the config file are not touched. It moves to releases from 0.34.0 on; a
release older than the one that brought `glyd update` has no `glyd update` of its own, so going forward from it again is `install.sh`'s.

`glyd update --download` downloads and checks a release into the staging folder and stops there: `glyd update` then puts it in place with no download,
offline too, and `glyd update --check` and `glyd ps` say that it is staged. One `glyd update` at a time works in the staging folder.

A `glyd` that Homebrew, pip, uv or `cargo install` installed is not replaced: `glyd update` says the command that updates it (`brew upgrade glyd`,
`uv tool upgrade glyd`, `python3 -m pip install --upgrade glyd`, ...). Offline (`GLYD_OFFLINE=1` or `HF_HUB_OFFLINE=1`) it refuses, unless
`GLYD_RELEASE_URL=file:///DIR` (on Windows also `C:\DIR`) holds the named release's files. It goes through `HTTPS_PROXY` and trusts a company's certificate authority
(`SSL_CERT_FILE`) by the same rules as every other command ([Proxies, company certificates and no network](corporate-networks.md)).
`GLYD_UPDATE_DIR=FOLDER` updates the install in that folder in place of the one the running `glyd` is in.

`glyd run` and `glyd serve` also look for a newer release when they start, at most once a day, and say in one line on the standard error where one is
out. The look asks one thing, where the repository's `releases/latest` sends; it holds a start up for two seconds at the most, and nothing that goes
wrong with it is said. Where a newer release is out and this `glyd` is `install.sh`'s or `install.ps1`'s, it starts `glyd update --download` in the
background, which downloads and checks the release into the staging folder (and goes on where an earlier one was cut off) while you work, and changes
nothing of the install (`glyd 0.38.0 is out (this is 0.37.0): it is downloaded and checked in the background ..., and glyd update puts it in place in one
step.`); its words are in `update.log` in the cache folder. `GLYD_NO_UPDATE_DOWNLOAD=1` keeps the notice and stops the download. `GLYD_NO_UPDATE_CHECK=1`, or
`update_check = false` in `[global]` of [the config file](config.md), turns both off. The look is not made with `--offline`, `GLYD_OFFLINE` or
`HF_HUB_OFFLINE`, nor where `CI` is set. The day's stamp is the file `update.checked` in the cache folder (`GLYD_CACHE`).

## Behind a proxy, or with no network

The scripts work through a proxy (`HTTPS_PROXY`) and with a company's certificate authority (`CURL_CA_BUNDLE`), and install from a folder of downloaded files
on a computer with no network (`GLYD_RELEASE_URL`). [Proxies, company certificates and no network](corporate-networks.md) has the commands.

## Unsigned downloads

The Windows and macOS programs of a release are not code-signed or notarized: the certificates are the owner's to get ([#223](https://github.com/surya-koritala/Glyd/issues/223)).
Expect these warnings, which do not mean the file is bad:

- Windows SmartScreen, "Windows protected your PC", for `glyd.exe` or the installer: More info, then Run anyway.
- macOS Gatekeeper, "cannot be opened because the developer cannot be verified", for the `glyd` program of the tarball: `xattr -d com.apple.quarantine glyd`, or allow it in
  System Settings, Privacy & Security. (Homebrew's `glyd` is not quarantined.)

Check the file instead of trusting a warning: every release file is attested and signed by the workflow that built it, with no key of ours
(`gh attestation verify`, or `cosign` with the `.sigstore.json` beside the file). [Verifying a release](../../verify-releases.md) has the commands.

## PyPI

```bash
pip install glyd        # or: uv tool install glyd
```

From v0.36.0 the PyPI package `glyd` is the `glyd` program itself, as a binary wheel for Linux (x86_64, aarch64) and macOS (arm64):
the file compression commands, and no Python code. Glyd's engine is not in it (PyPI takes at most 100 MB a file): `glyd run` of
that program says so and how to get it, which is the release script above. Where the release script's `glyd-engine` is on the
PATH, the wheel's `glyd` passes the engine's commands to it.

## The vLLM path (removed)

The vLLM path, a Python tool that ran vLLM with a plugin of Glyd's for a lossless model the engine did not take, was removed in
v0.36.0; releases before it had it. From v0.36.0 `glyd run` and `glyd serve` are the engine's on every machine, and a model of a
family the engine does not run yet is refused with exit 3 (`glyd supports MODEL` says so before anything is downloaded). On a
computer that has an earlier release's Python tool, the release script says so and leaves the tool as it is: `uv tool uninstall glyd`
removes it.

## Build from source

Linux x86_64, git, the Rust toolchain (the repository pins 1.97.1 and rustup fetches it), and for the GPU kernels the CUDA
toolkit with `nvcc` (12.8 or newer).

```bash
git clone https://github.com/surya-koritala/Glyd && cd Glyd
cargo build --release -p glyd --features engine
bash gpu/build_lib.sh target/release
target/release/glyd doctor
```

Or let cargo build and install the one program, the engine linked in (`glyd-engine` is `glyd` under another name: make it a link if a tool asks for it):

```bash
cargo install --git https://github.com/surya-koritala/Glyd glyd --features engine --locked
ln -s glyd "$(dirname "$(command -v glyd)")/glyd-engine"    # optional
glyd --version                                       # says `engine: linked`
```

Without `--features engine` the install is the file compression program alone.

- `-p glyd --features engine` builds `glyd` with the engine linked in: `run`, `serve`, `pull`, `ls`, `fit`, `doctor` and the
  rest are its own commands. `cargo build --release -p glyd-engine` builds the engine's own program, `glyd-engine`: the same
  model commands (`pull`, `ls`, `rm` and the service too), no file compression.
- The build finds `nvcc` on the PATH, or at `$NVCC`. Without one it builds without CUDA kernels and warns. The kernels are
  built for Ampere, Ada and Hopper (`GLYD_ENGINE_ARCHS="80 86 89 90a"` is the default; a Turing card needs `75`); `GLYD_ENGINE_ARCHS="89"` builds for one
  architecture, which is quicker.
- The engine's GPU kernels are in its own program: it loads no GPU library. `gpu/build_lib.sh DIR` writes the GPU library,
  `libglyd_gpu_cuda13.so`, into `DIR`. Nothing you install needs it, and no Python package loads it: `pip install glyd` installs
  the `glyd` program as a binary wheel, with no Python code and no GPU library in it. The library is for a program that calls
  its C interface (`gpu/README-lib.md`) and for `glyd-engine foldcheck` (a development build's comparison of the engine's
  kernels with the library's), which `GLYD_GPU_LIB=/path/to/it` names to the engine.
- The engine needs the NVIDIA driver only. It does not link the CUDA runtime.

The rest of the guide writes `glyd`. With a source build, run it as `target/release/glyd`.
