# Architecture

Glyd is an LLM inference engine in Rust. The goal is that you name a model and it decides everything else from the model,
the GPUs and the platform. This page keeps what exists apart from what is planned; the roadmap issue for each planned item
is named in brackets ([ROADMAP.md](../ROADMAP.md)).

## The contract

```
glyd run MODEL          # the goal: works on any supported machine, with no flags, or says in one line why not
```

What holds today:

- `glyd-engine fit MODEL` prints the plan (level, placement, context, predicted tokens/s) before any download.
  `glyd-engine run` and `serve` load by that plan: every loader takes the plan `fit` printed (P2a).
- `glyd-engine run` refuses with one line and a fix where it cannot run a model (`machine.rs`, `support.rs`).
- Every choice can be overridden: `MODEL:level`, `--context`, `--split`, `--devices`, `--users`.
- At run time the engine needs only the GPU driver, which it opens itself (`glyd-engine/src/ffi.rs`); building it needs
  nvcc, or hipcc for AMD. `install.sh` (from v0.33.0) installs the engine without Python, and no documented command starts Python there. `glyd run` and `glyd serve` are the engine's on every computer: the vLLM path (a Python tool) was removed in v0.36.0.

What is planned:

- An AMD package of kernels beside the CUDA ones ([backends.md](backends.md)); today an AMD build is a development build.
- Adapting at run time when other programs take GPU memory, instead of refusing at start. Today an out-of-memory load is
  refused with the numbers.
- Datacenter transports loaded when present. NCCL is, where `--collectives nccl` asks for it (`src/nccl.rs`); RCCL and NIXL are not yet.

## Adaptation

Model × hardware × platform → plan. The diagram is the design. `plan.rs` implements the decision order below; only the CUDA backend
(and HIP in development builds) exists behind it.

```
 probe                              describe                         decide                              run
 ─────                              ────────                         ──────                              ───
 OS, arch, CPU features (AVX2,      config.json / GGUF header:       backend   CUDA | ROCm | Metal | CPU   engine with
 AVX-512, AMX, NEON, SVE)           architecture, layer kinds,       format    lossless | lossy level      the plan;
 RAM, disks, free space             params / active params (MoE),    placement layers, experts, KV over:    re-plans on
 GPUs: vendor, arch, VRAM free,     release dtype (bf16, FP8, FP4,     VRAM → peer GPUs → host RAM →       memory pressure
   driver/runtime version,            GGUF quant), context, vision      NVMe → other machines
   P2P/NVLink, unified memory       cost profile: bytes per layer,   context, users, speculative decoding,
 other machines (cluster)             per token, per KV position     kernel variants per GPU
 measured rates (cached):                                            predicted tokens/s and quality (KL)
   memory, link, RAM, disk
```

Decision order (`glyd fit MODEL` prints every step; today `glyd-engine fit`):

1. **Backend**: the best available device vendor; CPU if none.
2. **Format**: the release's own format if it fits (bf16 → lossless pack; FP8/FP4 kept exactly); else the highest lossy
   level that fits at the minimum context (kestrel 6.5 → linnet 5.5 → wren 4.5 → hummingbird ~2-3 bits on experts).
3. **Placement**: dense layers on the fastest tier that holds them, split across GPUs when one is not enough; MoE experts
   ranked by use, hot experts on the GPU, the rest in RAM (computed on the CPU) or on NVMe; layer ranges on other
   machines only when local tiers cannot hold the model.
4. **Context and users**: the KV cache takes what is left, sized for the asked context, else the largest that fits.
5. **Speed**: the cost profile against measured rates gives tokens/s; if below a floor, the next level down is offered.

The flowchart is the target. Today `fit` prints a plan like it, and `run` and `serve` load by it, within the levels and placements `support.rs`'s table allows the family.

```mermaid
flowchart TD
  A["glyd run MODEL<br/>model bytes vs free memory"] --> Q1{"Fits VRAM bit for bit?"}
  Q1 -- yes --> L["Lossless (penguin)<br/>sign+mantissa byte, exponent coded<br/>≈10.75 bits, decoded in the kernel"]
  Q1 -- no --> Q2{"Fits at a lossy level?"}
  Q2 -- yes --> Y["kestrel 6.5 · linnet 5.5 · wren 4.5 bits<br/>KL printed before download"]
  Q2 -- no --> Q3{"MoE, RAM to spare?"}
  Q3 -- yes --> C["Expert tiers (hummingbird)<br/>hot experts in VRAM, rest in RAM/NVMe<br/>CPU computes misses"]
  Q3 -- no --> Q4{"More GPUs here?"}
  Q4 -- yes --> G["Split across GPUs<br/>(tensor/expert parallel: M4)"]
  Q4 -- no --> Q5{"Other machines joined?"}
  Q5 -- yes --> S["Starlings: layer ranges per machine<br/>mutual TLS, one round trip a step"]
  Q5 -- no --> R["Refuse with the numbers"]
```

The ladder is the order of preference; the planner scores level and placement together and takes the best predicted
speed above a floor.

The pieces exist today: `glyd-engine/src/plan.rs` (the planner behind `glyd-engine fit`), `costs.rs` (cost profile and
rates), `machine.rs` and `preflight` (probe), `offload.rs` (expert cache), `dynamic/split.rs` (layer split), `starlings/`
(other machines). `run` and `serve` load by the plan, and `fit`, `run` and the refusals read one
capability table (`support.rs`, P16), so `fit` plans no run that `run` refuses (P2a, P16). Machines whose GPU
shares the computer's memory (Apple, DGX Spark, Jetson, Strix Halo) count that memory once.

## Runtime layers

The target; today every family runs on the description executor through one scheduler, with batching and paged KV (M2).

```
APIs            OpenAI (chat, completions, responses, embeddings) · Anthropic · Ollama · MCP · C ABI · Rust crate
Serving         one scheduler: continuous batching, paged KV, prefix cache, chunked prefill, preemption,
                speculative decoding, constrained decoding, multi-LoRA, sampling
Models          model = description + weight map over a library of layer kinds
                (attention: MHA/GQA/MLA/sliding/linear/delta; Mamba; dense MLP; MoE; vision encoders)
Planner         costs × rates × topology → placement and level
Backends        CUDA · ROCm/HIP · Metal · CPU                Transports  P2P/NVLink · NCCL/RCCL · RDMA · TLS/TCP
Formats         glyd packs (lossless, lossy) · safetensors · GGUF · FP8/FP4/AWQ/GPTQ
```

Rules:

- A model is added as a description on the shared runtime, with a CPU f32 reference per layer kind and a logits test.
- A feature works for every model, or the server refuses it for that model with a one-line reason.
- A backend is added with the full model test suite passing on it.
- A speed change is merged with a `glyd bench` result; CI refuses regressions on the reference GPUs.

## Backends

The seam between vendors sits at the layer kind, not at alloc/launch: MLX and a CPU backend cannot implement CUDA's
memory-and-launch model, and candle, ggml and burn split the same way. Each backend implements the layer kinds it supports
and says which it does not; the scheduler drives a model step through a request-level engine interface. The sketch below
is superseded by the runtime design, [design/runtime.md](design/runtime.md) (R9), which names the traits (`ModelStep`, `Backend`,
`LayerImpl`) and the migration order:

```rust
pub trait Backend {
    fn devices(&self) -> Vec<DeviceInfo>;                          // vendor, arch, memory, links, unified or not
    fn supports(&self, kind: &LayerKind, format: Format) -> Support; // yes, no, or a slower path
    fn load(&self, weights: WeightView, placement: &Placement) -> Result<Loaded>;
    fn step(&self, model: &ModelStep, batch: &Batch) -> Result<Logits>; // graph-captured where the vendor allows
    fn collective(&self) -> Option<&dyn Collective>;               // all-reduce, all-gather, all-to-all
}
```

Within CUDA and HIP, one device layer (memory, streams, events, graphs, modules) sits under the kernels (R1a for CUDA in M2, R1b for HIP in M5b). Dispatch is
dynamic at the layer-kind boundary; nothing is generic over the backend engine-wide.

| Backend | Kernels | Libraries | State |
| :--- | :--- | :--- | :--- |
| CUDA | `glyd-engine/kernels/*.cu`, `gpu/glyd_gpu.cu` (mma.sync, cp.async; wgmma on H100/H200), built as packages, one a CUDA and a generation of GPU: in the program, or fetched for the GPU there is (`src/backend.rs`, [backends.md](backends.md)) | cuBLAS(Lt) when present; CUTLASS/FlashInfer (V8a, M2); NCCL where asked for (`--collectives nccl`) | sm_75-sm_120 (Turing's products in fp16: `gpu/turing.h`), driver ≥ 535 (570 for Blackwell; a build with CUDA 13's kernels alone: 580), Linux x86_64; the default only on measured GPUs (S10) |
| ROCm/HIP | the same sources through `gpu/hip.h` (tensor ops emulated today), built as packages, one a generation of GPU; CDNA's waves of 64 are two warps | RCCL where asked for (`--collectives nccl`); hipBLASLt, aiter, composable_kernel (V8b, M5b) | RDNA 3/4 and CDNA 3/4, made from source (`GLYD_HIP=1`, or `also` beside NVIDIA's); in no release: run in an emulator, on no card yet |
| Metal | Glyd's own Metal kernels (`glyd-engine/src/runtime/metal/*.metal`): the dense ops, Glyd's formats and MLX's affine one | none | Built for models of attention, latent attention, linear attention, Mamba-2, short convolution, MLP and mixture-of-experts blocks at penguin, kestrel, linnet and wren, and for MLX checkpoints as stored: several requests in one pass, a prompt cache in the unified memory, the next step launched over the one before it. The dense products and attention are made for speed (`products.metal`, `attention.metal`), the experts' and MLX's products and the other kinds (`kinds.metal`) are plain; the kinds it runs are listed in `takes.rs`, a model with another runs on the CPU backend; vision towers in f32 (`tower.rs`, `pictures.metal`), a part chosen by what the description says of it, never by a model's name; audio towers to do |
| CPU | AVX2, AVX-512, NEON (`cpu_*.rs`) | none | Experts beside a GPU; whole models with `--device cpu` (correct and slow) |

The engine opens the driver at run time (`glyd-engine/src/ffi.rs`), and the vendor is chosen then too, in one place
(`glyd-engine/src/vendor`: `cuda.rs` and `rocm.rs`, each a table of the same answers): by the GPUs that are here and the packages
of kernels the program knows. The device layer over the driver's table (`device.rs`) is one for both. The release carries the engine's kernels twice, built with CUDA 13 (compressed) and CUDA 12.9 (not compressed, so that a driver of
CUDA 12.2 reads them), and no GPU library (a CUDA build loads none); the driver's version and the GPU pick the kernels (`backend.rs`), and the release build adds the compute_89 PTX so
a GPU newer than the machine code still runs (P6). The core program of the release has none of them and fetches its GPU's.

## Build or reuse (split execution bottom)

Used today: `tokenizers`, `minijinja` (chat templates), `flate2`, `sha2`, `ureq`, `llguidance` (constrained decoding, R5a), `tokio` (the async front end); the Hub client, safetensors reader and
JSON parser are Glyd's own. NCCL is opened by Glyd's own declarations of its functions (`src/ffi.rs`), never
shipped. Planned (all Apache-2.0/MIT/BSD): `mlx-c` (V3a), NIXL (after 1.0), and kernel libraries where they beat Glyd's own (`V8a` in M2: FlashInfer, CUTLASS,
Marlin, cuBLASLt — including datacenter Blackwell `sm_100` standard dense/FP8/NVFP4 GEMMs; `V8b` in M5b: hipBLASLt, aiter
and composable_kernel). Built here: the kernels for Glyd's compressed formats (one CUDA/HIP source tree, Metal
kernels, Rust SIMD on CPU), 12-bit lossless KV attention, async MoE expert streaming, the KV block store and scheduler, the
SLO-aware planner, the GGUF reader (canonical quant kernels ported from ggml), and the API front ends.

The invariant across 8 GB cards to datacenter nodes is a **split execution bottom**: unify the binary, `ModelDesc`, scheduler,
memory/KV/expert-tier fabric and planner, while owning custom kernels only at the compression/offload boundary and delegating
compute-bound standard dense/FP8/NVFP4 ops to proven vendor libraries.

## Formats

| Format | Bits per weight | Lossless | Notes |
| :--- | ---: | :---: | :--- |
| penguin (`mma`, `mma12`) | ~10.75 / ~12.04 | yes | bf16 weights bit for bit; layout chosen per GPU |
| FP8 / FP4 / MXFP4 releases | as released | yes | kept as the release's codes; FP8 also in a ~7-bit lossless coding |
| kestrel / linnet / wren | 6.5 / 5.5 / 4.5 | no | Int6 / Int5 / Int4; wren keeps QAT 4-bit releases exactly |
| hummingbird | ~2-3.4 on experts | no | experts' bits by use; attention 4-6 bits |
| KV cache | 12 (bf16 16) | yes | per-model tables; the executor's pages are bf16, or 12-bit where `GLYD_KV=lossless` asks for them (where the model's attention has heads of 128, 256 or 512 channels or is a latent attention, and no draft model runs beside it) and they reserve no more than bf16 for the plan: the plan chooses and says which (`kv_format`), and the loader follows it. `kv12check` and `usercheck --kv12` hold the Qwen3.5 layout's too |

`glyd verify` checks a lossless pack tensor by tensor against the source's sha256.

## MoE experts across tiers

```mermaid
flowchart LR
  T["token state"] --> AT["attention (GPU)"] --> RT["router: k of N experts"]
  RT -- "hit (~70-76% on 16 GB)" --> SL["expert slots in VRAM"]
  RT -- miss --> CPU["CPU computes from RAM<br/>AVX2 / AVX-512 / NEON"]
  RAM[("RAM: every expert, 2-3 bits by use")] --> CPU
  RAM -. "promote: used twice in 16 calls" .-> SL
  NVMe[("NVMe pack")] --> RAM
  SL --> SUM["weighted sum → next layer"]
  CPU --> SUM
```

GPU and CPU work on the same layer at once (`glyd-engine/src/offload.rs`). A draft head (MTP) proposes the next token
and the same pass checks it.

## Multi-GPU and multi-machine

```mermaid
sequenceDiagram
  participant C as client
  participant A as machine A (layers 0-31)
  participant B as machine B (layers 32-63 + head)
  B->>A: join code + key fingerprint (once, approved on A)
  C->>A: /v1/chat/completions
  loop each step
    A->>B: residual stream, bf16 (~16 KiB/token for 9B)
    B->>A: next token
  end
  A-->>C: stream
```

- In one machine: layer split today (`--split`, `--devices`) for the Qwen3.5 layout at every level (the lossy levels in stages), Nemotron-H, GLM-5.3, DeepSeek-V4.1 and Qwen3.8-Flash-Next at penguin, and Kimi-K3, GLM-5.3-Flash, DeepSeek-V4 and Muse Spark at penguin and hummingbird, and not for the plain dense kind or Gemma 4 (`support.rs`, `split_levels`); tensor and expert parallel over P2P, NVLink or NCCL
  in M4 (RCCL in M5b).
- Across machines (`starlings/`): enrollment with fingerprints, mutual TLS over TCP, the engine's `rangeworker` per
  stage (`docs/range-worker.md`); RDMA transports for datacenters.
- One planner decides between them from measured link rates.

## Repository map

| Path | What |
| :--- | :--- |
| `glyd-engine/` | engine: `src/` (Rust), `kernels/` (CUDA/HIP), `docs/design/` |
| `gpu/` | GPU library (C API) and its development scripts |
| `glyd-gpu/` | packer and verifier |
| `src/`, `glyd-store/` | codec and store |
| `starlings/` | cluster: own Cargo workspace, `rust-toolchain.toml` |
| `ibis/` | MoE-on-one-GPU setup scripts, chat app, benchmarks |
| `bindings/` | Go binding |
| `benchmarks/`, `research/` | measured results and research records |
