# What each line of `glyd doctor` means

`glyd doctor` reads this computer and prints one line for each thing it found. This page has one section for each line it can
print: what the line shows, when it is a problem, and the fix. The sections are in the order `doctor` prints the lines.

A line has a label and what was found. Under a line that is not fine, a second line starts with `fix:` and says what to do.
The last line is the verdict:

- `Everything glyd run needs is here.` and exit code 0, or
- `N thing(s) to fix.` and exit code 1. N counts the lines that fail. A line that is only worth knowing (a note) shows its
  `fix:` but is not counted and does not change the exit code.

`glyd doctor --short` prints a few lines, as the installers do at their end: the GPU, the memory and the disk with what is free of
each, then in full only the lines that ask something of you (each line that fails, no GPU found, a disk nearly full, a sample model that
does not load), and the verdict, with the same exit code.
`glyd doctor --json` prints the same checks as JSON, each with the `id` in the brackets of the headings below, a `title` in plain
words, `asks` (whether you should look at it), `wrong` (what is not fine, in a sentence), `todo` (what you can do) and `mend` (what Glyd can do about it
itself, or null).
`glyd doctor --bundle` writes that JSON to a file for a bug report, and `glyd doctor --report` prints a short report that is
safe to share (the last section of this page). The guide's
[Troubleshooting](guide/src/troubleshooting.md) page lists the usual failures by the words of the line.

## An example

This is the output for a computer where everything is fine. It is made from the fixed facts the engine's own tests use
(Linux, an RTX 4080 SUPER with 16 GiB, 64 GiB of memory), not captured on a real machine, so the paths and the sizes are examples:

```
glyd engine 0.36.1
  system        linux, kernel 6.8.0-49-generic, x86_64
  CPU           AMD Ryzen 7 7800X3D 8-Core Processor, 16 threads
  GPU           NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9), 15.0 GiB free of 16.0 GiB; the driver runs CUDA 13.0
  driver        CUDA 13.0, the engine needs CUDA 13.0 (driver 580 or newer)
  kernels       cuda13-ada, worth 105 here, loaded and run; after it cuda12-ada 100, cuda13-ampere 61, cuda12-ampere 56, cuda13-newer 15, cuda12-newer 10
  layout        mma for dense models at penguin (the default here: Ada: mma, the smallest layout, is as fast as mma12 (measured)); --layout mma12 for the other
  GPU library   none: the engine runs its own kernels
  cuBLAS        found (/usr/lib/libcublas.so.13): long prompts run through it
  backend CUDA  detected (driver CUDA 13.0), accepted
  backend ROCm  not used: this program has kernels for AMD GPUs too, and the NVIDIA GPU here is used
  backend Metal not detected (the Apple GPU's backend: a Mac's)
  backend CPU   built: a model of a described family runs whole on the CPU, the release's weights as stored, correct and slow (the default where no GPU is found; --device cpu where there is one)
  GPU budget    15.0 GiB free of 16.0 GiB (1.0 GiB used by other programs and the driver); the engine keeps 0.8 GiB and its work takes 1.2 GiB (3.0 GiB on the dynamic route): 13.0 GiB for the weights and the cache
  RAM           56.0 GiB available of 64.0 GiB; 6.4 GiB kept for the system: 49.6 GiB for experts held in memory
  locked memory no limit (none: RLIMIT_MEMLOCK is unlimited): --load-mode lock locks the host tier
  sample plan   ibm-granite/granite-4.2-3b: penguin level, 32768 tokens of context: 4.6 GiB of weights on the GPU, 2.5 GiB of cache (keys and values in bf16), 1.2 GiB for the engine's work, 0.8 GiB kept free; 9.1 GiB of the NVIDIA GeForce RTX 4080 SUPER's 15.0 GiB free
  cache         /home/u/.cache/glyd (536.9 GB free)
  models        /home/u/.cache/huggingface/hub (536.9 GB free)
  cached        1 models, 25.8 GB in the Hub's cache, 0 models, 0 MB packed here
  cut off       no download was cut off and left
  Hub token     found
  Hub           https://huggingface.co reachable
  proxy         none: the Hub is asked directly (HTTPS_PROXY names one; NO_PROXY the hosts past it)
  certificates  built in (140), the system's store (150)
  service       not installed: glyd run and glyd code start what they need; glyd service install keeps one for other programs, from login on
  port          11434 is free for the service (glyd service)
  port          8000 is free for a server (glyd serve; the next free port up to 8020 where this is taken)
  update        this is glyd 0.36.1; glyd update --check looks for a newer one
Everything glyd run needs is here.
```

## system (`system`)

The operating system, the kernel's release (on Windows its version and build, as `10.0.26100`) and the processor's architecture.
What the system does not say is `unknown`. Never a problem by itself: it is here because a bug report needs it. An architecture the engine is not built for is said on the `machine` line.

## CPU (`cpu`)

The processor's name and the number of threads this process may run on. An Arm computer's Linux gives its cores as numbers: the
name is looked up from them, with how many of each where there are two kinds, and a core not known is said by its numbers. A
container's or a `taskset`'s limit lowers the number. What the system does not say is `unknown`. Never a problem.

## GPU (`gpu`)

The GPU the engine would use: its name, its compute capability, its free and total memory and the CUDA version its driver
runs. With several GPUs it is the one with the most free memory.

Where there is no GPU at all (no NVIDIA driver is loaded, or it shows no GPU: a machine without one) the line says
`none found:` and that models run on the CPU backend here: a note, not counted, since `glyd run` and `glyd serve` work there
(correct and slow; see `backend CPU`). On a Mac the line is a note too: it names the Apple GPU, says that
the models whose layers are all built for it run on it (the Metal backend) and the others on the CPU backend (`glyd fit MODEL` says which of the two runs a model); there is nothing to install. A problem (counted) when the line says `none usable:` and the reason: a driver that is
there and fails to read the GPU. Fix: check `nvidia-smi`; install a current NVIDIA driver; in a container give it the GPU
(`--gpus all`); an empty `CUDA_VISIBLE_DEVICES` hides every GPU.

## older than the engine runs on (`gpu-age`)

A line with no label, printed under `GPU` only when the GPU's compute capability is below 7.5 (older than Turing). A problem
(counted). There is no fix on that card: RTX 20 series and later, T4, A10, A100, L4, L40S and H100 run.

## driver (`driver`)

The CUDA version the driver runs and the one the engine's kernels need. A problem (counted) when the line starts with
`too old:`. Fix: update the NVIDIA driver to the version the line names (on Ubuntu `sudo ubuntu-drivers install`, then reboot).

## kernels (`kernels`)

The package of GPU kernels this GPU runs, what it is worth here, and the ones that would come after it ([Packages of GPU
kernels](backends.md)). Each package is asked in a process of its own, loaded on the GPU and one of its kernels run, so one that
crashes the driver takes nothing else with it: it is named here with what happened. With several GPUs there is a line for each.
A failure when none runs. Fix: `glyd backend fetch`; `glyd backend list` says what each package lacks here.

## WDDM (`wddm`)

Printed only on Windows, where the GPU runs under the Windows display driver model. It says what that changes: Windows can
move GPU memory to the computer's memory without an error, which makes a model slow instead of failing. A note, not counted.
The free memory the driver gives there is what Windows would let this program have, and does not leave out what other programs hold. Where they
hold 1 GiB or more, the line says how much. A model planned over it starts, and Windows moves an idle program's memory out of the way: on an A10G, one reply
ran at the same speed beside an idle server that held 17 GB as with the card to itself, and at under a third of it while that server worked too.
The `fix:` line names the driver setting that stops it.

## several GPUs (`gpus`)

A line with no label, printed only when the driver shows more than one GPU: how many there are, and that the one with the most
free memory is used. `CUDA_VISIBLE_DEVICES` names the ones to choose from. Never a problem.

## layout (`layout`)

The layout the lossy levels' weights take on this GPU by default (`mma` or `mma12`) and why, and the `--layout` value for the
other. Never a problem.

## GPU library (`gpu-library`)

The GPU library in use. The engine runs its own kernels and loads a library only where `GLYD_GPU_LIB` names one, so the usual
line is `none: the engine runs its own kernels`. A problem (counted) when the line says `not found:` on a computer with a GPU (with
none, a note: the CPU backend needs no GPU library). Fix: unset `GLYD_GPU_LIB`,
which names a library that does not load.

## cuBLAS (`cublas`)

Whether NVIDIA's cuBLAS was found. Long prompts run through it when it is there. When it is not, they use the engine's own
products, a little slower. A note, not counted. Optional fix: install the CUDA 13 cuBLAS where the loader finds it.

## backend CUDA (`backend-cuda`)

Whether an NVIDIA GPU was detected, its driver's CUDA version, and whether the engine accepts it. `rejected:` is followed by the
refusal `glyd run` would give, and the `fix:` line is that refusal's. A note here; the `GPU`, `driver` or `machine` line carries
the failure.

## backend ROCm (`backend-rocm`)

AMD GPUs, a preview. `not in this build` stands where the program has no kernels for them: on aarch64 and on a Mac, or in a build of your own
without `GLYD_HIP`. In the others the line says detected, and accepted (a preview) or rejected with the reason; or not detected, where AMD's HIP
runtime shows no GPU; or not used, where the program has both vendors' kernels and an NVIDIA GPU is here. A note, not counted.

On Linux the `GPU` line says why an AMD GPU that is here is not used. A problem (counted), with its fix, where Glyd has kernels for
the GPU and one step is missing: the user may not open it, AMD's runtime is not here ([AMD's runtime](backends.md#amds-runtime)), or
a container that asks for it by name (`GLYD_BACKEND`, `HIP_VISIBLE_DEVICES`) was not given it. A note, where another container was not
given it, where Glyd has no kernels for it, or where it is the two compute units inside a desktop Ryzen, which the processor is faster
than.

## backend Metal (`backend-metal`)

Apple GPUs, on which the engine runs the models whose layers are all built for them, at penguin, kestrel, linnet and wren. On a Mac the line says detected, with the GPU's name and its working-set limit (the
memory Metal recommends a program keep on the GPU, `recommendedMaxWorkingSetSize`; `sudo sysctl iogpu.wired_limit_mb=N` raises it
until the next restart), and what the backend runs; the GPU line names the GPU and its unified memory too. Elsewhere, not
detected. A note, not counted.

## backend CPU (`backend-cpu`)

The CPU backend: a model of a described family runs whole on the CPU, by the engine's reference arithmetic of the layer kinds, at
the lossless level (the release's weights as stored). It is correct (its logits are the reference's, bit for bit) and slow (a few
tokens a second for a model of 1B parameters, fewer for a larger one; nothing on it is tuned yet). `glyd run` and `glyd serve` take
it where no GPU is found, and with `--device cpu` where there is one. Always fine.

## machine (`machine`)

Printed only when the GPU and the driver are new enough and the engine still refuses this computer: an architecture it is not
built for, or a GPU of another maker in a build that does not run it. A problem (counted). The line is the refusal `glyd run`
gives, and the `fix:` line is its fix.

## GPU budget (`budget`)

The numbers a plan is made from: the GPU's free and total memory, what other programs and the driver use, what the engine
keeps free, what its work takes, and what is left for the weights and the cache. Never a problem by itself. When little is
left, close the programs that use the GPU; `nvidia-smi` lists them.

## RAM (`ram`)

The computer's memory: what is available, the total, what the plans keep for the system, and what is left for a mixture of
experts' experts held in memory. A container's memory limit lowers what is available. A note (not counted) when less than
2 GiB is left after the system's share. Fix: a smaller model or a lower level, more memory, or `--host-memory GIB`. Where the
system does not say (a system that is not Linux or Windows), the line says so.

## commit limit (`commit`)

Printed only on Windows: how much memory Windows can still promise to programs, and the most it can now (its commit limit: the RAM and the page file
together). What a model takes of a graphics card under WDDM counts there too, so a model that fits the card also needs that much here. The line says how the page
file is set. Before a model loads, glyd checks that the room is there and gives Windows time to make the page file larger; where the room does not come, the load is
refused with what is missing. A note (not counted) when the page file is set by hand, or there is none, and a model that fills the card would not fit. Fix: let
Windows set the page file's size, or give it a larger one, and restart Windows. Where Windows sets the size, the most it lets the file reach depends on the drive
and is not known here. `glyd fit` holds one model's plan against the same memory, and a model that is offered for a download is one that it has room for.

## shared memory (`shared-memory`)

Said where the GPU has no memory of its own and works in the computer's: NVIDIA's DGX Spark and Jetson, and AMD processors with a GPU
in them, such as Strix Halo. It names whose memory it is, how much a model may take now, and how to change the limit.

- **NVIDIA:** the GPU takes the computer's memory. The driver's own count of what is free leaves out the files the system keeps in
  memory, which it gives back when asked. Glyd counts what the system says is available, less the margin kept for it
  (`--host-margin GIB`).
- **AMD, a part set apart by the firmware:** that part is the GPU's alone, and the driver's count stands. The firmware's setup changes
  its size (UMA frame buffer size).
- **AMD, with a small part set apart:** Linux gives the GPU the computer's memory up to a limit, half of it unless told otherwise.
  Start Linux with `ttm.pages_limit=N` to raise it, in pages of 4 KiB (262144 are 1 GiB).

Such a memory is counted once: experts are never moved "to the computer's memory", which they are in already. A Mac says the same in
its Metal line.

## locked memory (`memlock`)

The system's limit of memory a process may lock in RAM (`RLIMIT_MEMLOCK`, `ulimit -l`; on macOS also
`sysctl vm.user_wire_limit`), which is what `--load-mode lock` may lock. A note (not counted) when the limit is below 1 GiB.
Fix: the `fix:` line gives the command, on Linux `ulimit -l unlimited` in the shell that starts glyd, or
`LimitMEMLOCK=infinity` in the service's systemd unit. A lock that does not take is a warning when the model loads, and the
model still loads.

## links (`topology`)

On Linux, the machine's links as a plan over several GPUs or machines goes by them: each GPU's PCIe link (its generation and lanes now), the
memory node it hangs off where the machine has more than one, and the network cards with their rates and whether each carries RDMA. Read from the
system's own listing, with no driver call. A note (not counted) when a GPU's link runs below what its slot and the card allow (`PCIe 3 x8 of
PCIe 4 x16`): weights load and spill over that link, so reseat the card or move it to a full-width slot; on a rented or virtual machine the link is its
host's. The line is left out where the
system lists none (a container without `/sys`, macOS, Windows); a card whose rate the driver does not say reads `rate not said`.

With two GPUs or more it also says how each two of them meet: `directly` where the driver lets each use the other's memory, else
`through the computer's memory`; by a link of their own (NVLink, xGMI), over a PCIe switch, over the computer's PCIe root or across its memory
nodes; and the rate of a copy between them. That rate is measured once, by the first `glyd fit`, `run` or `serve` on these GPUs, and kept in the
cache (`rates/pairs.json`); `glyd fit` prints it with a plan over several GPUs.

## sample plan (`plan`)

What this computer can run, shown on one small model: the plan `glyd run` would load for Granite 4.2 3B, whose `config.json` is in
the program, so no network is needed (with no GPU, the CPU backend's plan: its weights, its keys and values and what is kept
for the system in the computer's memory). A note (not counted) when the line says `does not load here:` and why. Fix:
`glyd fit MODEL` shows each level's size; a lower level, `--context 4096`, or another GPU.

## cache (`cache`)

The folder where the copies packed for this GPU are kept (`GLYD_CACHE`), and the disk space free there. A note (not counted)
when less than 10 GiB is free. Fix: free space, or `GLYD_CACHE=/big/drive`.

## models (`models`)

The folder the models are downloaded to, which is the Hugging Face cache (`HF_HOME`), and the disk space free there. A note
(not counted) when less than 10 GiB is free. Fix: free space, or `HF_HOME=/big/drive`.

## cached (`cached`)

How many models are in the Hugging Face cache and how many packed copies are in Glyd's cache, with the bytes each takes.
Never a problem. `glyd ls` lists them and `glyd rm` removes one.

## cut off (`unfinished`)

Downloads of models that were cut off, that nobody has written to for a day and that no program holds: what they take on the disk,
and the models. A note (not counted) where there are any. The Hub's folder is shared with other programs, and one of these may be
theirs. Fix: `glyd pull MODEL` goes on with one that Glyd began, from where it stopped; Glyd Code lists each with its size and
age and takes away those you choose.

## Hub token (`hub-token`)

Whether a Hugging Face token was found. The token itself is never printed. `none` is a note (not counted): public models need
no token. Fix for a gated model: accept the model's licence on its page, then `glyd login`, or set `HF_TOKEN`.

## Hub (`hub`)

Whether the Hugging Face Hub answers, at its address (`HF_ENDPOINT` names a mirror), or what switched the network off
(`--offline`, `GLYD_OFFLINE`, `HF_HUB_OFFLINE`). A problem (counted) when the line is the address and an error. Fix: check the
network; `GLYD_IPV4=1` forces IPv4; behind a proxy set `HTTPS_PROXY=http://HOST:PORT` and its certificate authority in
`SSL_CERT_FILE`; a model that is already downloaded runs with `--offline`.

## proxy (`proxy`)

The proxy the Hub is asked through and the variable that names it, without the user and password, or `none`. A problem
(counted) when a proxy variable holds something that is no proxy's address. Fix: `HTTPS_PROXY=http://HOST:PORT`, or unset it.

## certificates (`certificates`)

Where the certificate authorities come from, each with the number of certificates it gave. A problem (counted) when a file or
folder named for them cannot be read or holds no certificate. Fix: name a PEM file in `SSL_CERT_FILE` or a folder of them in
`SSL_CERT_DIR`, or unset the variable that names nothing.

## service (`service`)

The background service of your account: whether it runs, on which port, and whether it starts at login. A note (not counted) where it
is installed and does not run. Fix: `glyd service start`. Not installed is no problem: `glyd run` and `glyd code` start what they need.

## port, the service's (`service-port`)

Whether the port of `glyd service` (11434, or `GLYD_SERVICE_PORT`) is free, and the program that holds it where the system
says. A note (not counted) when a program that is not your own service has it. Fix: stop the program named, or `glyd service --port N`.

## port, a server's (`server-port`)

Whether port 8000, the first a `glyd serve` tries, is free. A note (not counted) when it is in use. Nothing to fix: a server
takes the next free port up to 8020, and `--port N` chooses one.

## update (`update`)

The version of this Glyd. A note (not counted) where a later release is downloaded already. Fix: `glyd update` puts it in place.
Nothing is asked of the network for this line: `glyd update --check` looks for a newer release.

## The report to share

`glyd doctor --report` prints a short report for a public place, such as a compatibility list. It is never made unless you ask
for it, and nothing is sent anywhere: it is printed, and you post it or not. It holds the version, the lines above about the
computer (system, CPU, GPU, driver, memory, the backends, the sample plan) and the verdict. It leaves out what the bundle has:
the folders, the names of the models in the caches, the environment, the service's configuration and its logs. So it holds no
prompt, no model you did not name, no path under your home folder and no token. Read it before you post it.

Where a crash record exists (the next section), the report ends with the latest one, before the verdict.

## The crash record

When `glyd run`, `glyd serve` or `glyd service` ends by a panic, or by an engine error nothing can go on after (the GPU's context
is lost), glyd writes a small text file about it in its state folder: `crashes/` beside the service's `logs/`, in
`$XDG_STATE_HOME/glyd`, else `~/.local/state/glyd` (on Windows too). It is for you: nothing is sent anywhere. The file is
`glyd-crash-UNIXTIME-PID.txt`, readable by your account alone, and the last 5 are kept.

It holds the version, the time, the command (`run`, `serve` or `service`), its flags, the GPU and the driver it read, how the
process ended (a panic's thread, its place in the source and its message), and the last 20 lines of the engine's own log where
it has one (the log of a model's worker of `glyd service`). `glyd doctor --report` includes the latest record, without the log's
lines.

It leaves out what a report leaves out: no path under your home folder, no token or key. And no prompt: of the flags it keeps
the names, and the values only where they are a number, a time or a layout or load mode (`--context 4096`, `--keep-alive 5m`);
any other value (`--prompt`, a file, a key, an address) is written as `<set>`. A panic's message is cut where it quotes text
(a slice that fails on a character's edge quotes the whole string it sliced), after its first line, and at 240 characters. A
message the program makes up from a word you gave it (a model's name in a request, for one) still holds that word: read the
file before you post it.

`GLYD_NO_CRASH_RECORD=1` turns it off. Delete the files at any time. A panic that the engine catches and turns into an error in
words (a `tokenizer.json` that does not parse) is not a crash and leaves no record.
