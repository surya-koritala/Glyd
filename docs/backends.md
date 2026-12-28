# Packages of GPU kernels

Glyd's code for the GPU is machine code, and each generation of GPU has its own. It is built as packages: one for each generation,
for each version of CUDA its driver may be of.

| Package | GPUs |
|---|---|
| `cuda13-turing`, `cuda12-turing` | T4, RTX 20 series |
| `cuda13-ampere`, `cuda12-ampere` | A100, A10G, RTX 30 series |
| `cuda13-ada`, `cuda12-ada` | L4, L40S, RTX 40 series |
| `cuda13-hopper`, `cuda12-hopper` | H100, H200, GH200 |
| `cuda13-blackwell`, `cuda12-blackwell` | B200, B300, RTX 50 series, RTX PRO |
| `cuda13-newer`, `cuda12-newer` | a GPU newer than all of these: the driver compiles it at the first start |

The `cuda13` packages need a driver of the 580 series or newer, the `cuda12` ones an older driver (525 or newer; 570 for Blackwell).

AMD's GPUs have packages of their own. They are a preview: they were tried on one small GPU inside a desktop Ryzen (`rocm-rdna2`), and on
no card yet. On Windows there are the three for Radeon. From source, `GLYD_HIP=1` makes a program with them alone, `GLYD_HIP=also` one with
both vendors'.

| Package | GPUs |
|---|---|
| `rocm-rdna2` | RX 6000 series |
| `rocm-rdna3` | RX 7000 series, Strix Halo and the other GPUs inside Ryzen AI processors |
| `rocm-rdna4` | RX 9000 series |
| `rocm-cdna3` | MI300A, MI300X, MI325X |
| `rocm-cdna4` | MI350X, MI355X |

### AMD's runtime

They need AMD's HIP runtime, of ROCm 6.4 or newer. The driver itself is in Linux. Where the system has the runtime, as a package
(`hip-runtime-amd`) or in `/opt/rocm`, Glyd uses that one. Where it has none, Glyd brings it: the release has the runtime as a file
(`glyd-hip-runtime-vX.Y.Z-linux-x86_64.tar.gz`, 76 MB), which `install.sh`, the first `glyd run` or `glyd backend fetch` downloads
once, checks against the SHA-256 in the program, and unpacks into a folder `hip-...` beside the packages. Each start checks every file
in it against the program again before it is opened. No administrator rights are needed, and nothing is put into the system. The files are AMD's own, unchanged, with their licences beside them; the sources of the
parts under the LGPL are in the release too (`...-sources.tar.gz`). For a computer with no network, `glyd backend install FILE` takes the
file as it takes a package, or a folder with both. `glyd backend remove --old` deletes the runtimes that other versions of Glyd brought.

Your user has to be allowed to open the GPU. Most desktops do that for whoever is signed in. Elsewhere `glyd doctor` says what to
type: `sudo usermod -aG render,video "$USER"`, then sign out and in again.

A desktop Ryzen has a GPU of two compute units inside it, for a screen. The processor itself is faster, so Glyd leaves that one
alone, and does not share a model between it and a card. `GLYD_BACKEND=rocm-rdna2` uses it all the same.

The program is the same for both vendors. It finds which GPUs are here when it starts, and takes a package for those. On a computer
with an NVIDIA GPU and an AMD one it uses NVIDIA's; `GLYD_BACKEND=rocm-rdna3` uses AMD's.

There are two builds of Glyd. The **full** one has every package in the program: nothing is downloaded, and it is what the Docker
images and the library have. The **core** one has none, and is much smaller. `install.sh`, `install.ps1` and `glyd update` install
the core one and fetch the one package this computer's GPU takes. A Mac's GPU code (Metal) is always in the program.

A package is data: machine code the driver loads onto the GPU, with no program in it that runs on the computer itself.

## Which one is used

```
$ glyd backend list
```

`list` asks every package that is here what it is worth on this computer's GPUs, each in a process of its own. First each says what
it would run on; then the best for each GPU is loaded there and one of its kernels is run on numbers whose answer is known. A
package that crashes, hangs or counts wrong is named with what happened, and the next best is taken. `glyd doctor` says the same in
one line for each GPU.

A package scores 100 where it holds the GPU's own machine code, a little over 50 where it holds that of an earlier GPU of the same
generation, which runs there too, and 10 where the driver compiles it, with 5 more where its CUDA is as new as the driver. A package
that cannot run there scores 0, and the reason is said. The highest score is used.

What was found is kept in `backends.json` in the cache folder, so a start of a model asks nothing again until the driver, the GPU or
the packages change. The kernels inside a full build were tested with it before the release, so a start of a model takes the best
of them by its score alone.

`GLYD_BACKEND=NAME` uses the package named, and refuses with the reason where it does not run.

## Fetched, or installed from a file

```
$ glyd backend fetch
```

`fetch` downloads this GPU's package from the release of this same version. A start of a model does it by itself where the package
is not here. Move the disk to a computer with another GPU, and the first start there fetches that one's.

A computer with no network takes the package from a file. Download it from the release on another computer, copy it over, and:

```
$ glyd backend install glyd-backend-vX.Y.Z-linux-x86_64-cuda13-ada.tar.gz
```

X.Y.Z is the version of the glyd that takes it (`glyd --version`): the package comes from the same release.

A folder of such files works too. Packages are kept in `backends` in the cache folder, or in the folder `GLYD_BACKENDS` names. A
folder `backends` beside the program is looked in as well.

`glyd backend remove NAME` deletes one, and `glyd backend remove --old` those of other versions of Glyd.

## How a package is checked

The program holds the SHA-256 of each of its packages, written into it when both were built. A package is held to it when it is
installed and each time it is loaded, and one that differs in a single byte is refused. The program itself is signed in the release
([Check a release](verify-releases.md)), so its signature stands for its packages too, with or without a network. The packages are
in the release's `SHA256SUMS` and have its build provenance as well.

## When a model stops loading after an update

The background service keeps, for each model, the version of Glyd and the package it last loaded with. Where a model no longer loads,
for another reason than memory, the service starts it with the other package of the same version, if that is what loaded it last.

Where none of the new version's kernels run on the GPU at all, the service starts the model with the program that the last `glyd
update` replaced, which is kept for this. The service asks the packages themselves whether they run, so a model that the new version
refuses is never given to the older one: there the refusal is said, with the command that puts the older version back
(`glyd update VERSION`).

It says what it did in its log, and `glyd backend list` names the model and the reason. From then on the model starts that way at once.

The next version of Glyd tries its own kernels first again. `glyd backend retry` does so without waiting for it.
