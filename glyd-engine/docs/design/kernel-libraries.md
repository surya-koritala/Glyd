# V8a: NVIDIA kernel libraries where they are faster

Status: the decision table per operation (#255), with the numbers measured so far and, where nothing is measured, the test that decides it.
AMD's libraries (hipBLASLt, aiter, composable_kernel) are V8b (#447, M5b).

## The rule

Glyd's own kernels stay where they read Glyd's formats in place (the lossless and lossy packed layouts, the 12-bit KV pages, the lossless FP8
format): no library reads them, and a library behind them first needs the weights or pages decoded to bf16, which costs traffic the fused kernel
does not (decoded first: 1.51 + 2 + 2 = 5.51 bytes a weight for the 12-bit layout against bf16's 2 and the fused kernel's 1.51,
`benchmarks/gpu/prompt-speed-2026-10-06`). A library takes an operation where, on that GPU and at that size, it is measured faster than Glyd's
own on the same work, including any decode it needs. The choice is made once, per operation and GPU, in code: for the dense products `gpu_ops::dense_choice`; for the packed products it is the
route table (`glyd-engine/src/fold.rs`, folded from the GPU library by R17 and checked against it by `foldcheck`), under the executor's own rule
(`Dyn::decodes`: the rows measured on a GPU class with the unpacking waited for, and the table where none were).

## The table (NVIDIA)

| operation | Glyd's own | library | measured | decision |
| :--- | :--- | :--- | :--- | :--- |
| packed product, 1-64 tokens (every decode step) | the step product (`mma`, `mma12`, block layouts), Hopper's TMA + wgmma kernel for the 12-bit layout from 17 tokens | none reads the layouts; cuBLAS only on the decoded bf16 matrix | not measured on a recent release yet (an earlier record on a dense model of hidden size 4,096, an RTX 4080 SUPER: `rtx4080s-qwen3-8b-engine-2026-11-20`) | own, every GPU |
| packed product, prompt, 12-bit layout | the prompt kernel (ROUTE_BIG); Ampere/Ada's staged product to 64 tokens (128 on an A100) | cuBLAS on the matrix decoded first (ROUTE_DECODE), or decoded ahead beside the products before it (ROUTE_AHEAD) | A100: decoded from 769 tokens; L4: from 2,560, L40S from 4,096, GeForce Ada never (`unpacks_from`, 2026-12-23, against Glyd's own dense product); A10 from 640 (the route table's, measured with the matrix decoded ahead beside the products before it, which the executor does not do); Hopper: wgmma to 1,024, then decoded; the 12-bit layout's prompt kernel 2-4% over bf16 cuBLAS from 512 tokens on an RTX 5090 (`tiered-speed-2026-10-06`) | the rows measured as the executor runs both ways (`unpacks_from`), else the route table (`fold::route`) |
| packed product, prompt, tiered and lossy layouts | the prompt kernel | cuBLAS on the decoded matrix | L4: decoded from 2,048 tiered and 3,072 lossy, L40S from 4,096, GeForce Ada never (`unpacks_from`, 2026-12-23, against Glyd's own dense product); A10 from 512 (the route table's, as above); Hopper: decoded from 65 tokens (1.18-2.2x the 12-bit layout's time there, `hopper-tiered-2026-10-06`); A100, Ampere GeForce, Blackwell: no crossover in the table | the rows measured as the executor runs both ways (`unpacks_from`), else the route table; **and** the executor decodes these layouts for cuBLAS from 512 rows where neither has a crossover for them, for the families whose descriptions take the decoded way. The threshold of 512 rows is not measured on a recent dense release yet (fused against decoded for cuBLAS, `GLYD_ENGINE_DECODE_FROM`, below and above it) |
| 12-bit prompt, split SMs (opt-in) | the matrix decoded ahead on SMs set apart, cuBLAS on the rest | cuBLAS | the earlier record `option2-2026-09-29` (A100 SXM, GH200 and H100 SXM, dense models of three sizes: a pass 0.845-0.971x at 769-8,192 tokens); not measured on a recent release | the route SPLIT where the caller asks (the engine does not) |
| dense bf16 product (a decoded matrix; bf16 layers) | `gemm3`, `gemm_silu` (Kern::pick_tile) | cuBLAS (`ffi::Blas`, `gpu_ops::Gemm`); cuBLASLt not integrated | RTX 4080 SUPER, a 2,000-token pass of a dense model of hidden size 4,096: own 353 ms (93 TFLOPS, 89% of the card's fp32-accumulate peak) against vLLM's 357 ms on cuBLAS (the earlier record `rtx4080s-gemm-tiles-2026-11-20`). Not measured on a recent dense release on any GPU yet (Ada, Ampere and Hopper) | cuBLAS where the machine has it, but on Ada (compute capability 8.9) own; own on Ampere and Hopper where cuBLAS is absent (`gpu_ops::dense_choice`, which the executor asks; `GLYD_ENGINE_GEMM=blas` or `own` forces one in a development build). Ampere keeps cuBLAS until its A/B on a recent release says otherwise |
| prompt attention, heads of 64 and 128, bf16 or 12-bit pages | `attn_pf_t` (FlashAttention-2's loop, GQA packed; 12-bit pages unpacked to bf16 first) | FlashInfer prefill (Apache-2.0, header-only) | A100 before this kernel: a 4,009-token pass 115 ms in attention (41 TFLOPS); with it: not measured; FlashInfer: not measured | own until measured: FlashInfer's prefill instantiated for D 64/128 bf16 pages, compiled into the fatbin, timed against `attn_pf_t` on the same rows (heads of 64 and 128) |
| prompt attention, heads of 256 and 512 | the library's prefill (12-bit pages read in place) | FlashInfer prefill (its plan takes heads to 512) | not measured | own over 12-bit pages (no library reads them); over bf16 pages own until measured, as for 64 and 128 |
| decode attention, 12-bit pages | the library's `kv_decode` (pages decoded into the MMA operands, split plan, fixed merge order) | none reads the pages | RTX 4080 SUPER, gemma-4-12B at wren, one user: a decode step at 1,024 tokens 12.55 ms on 12-bit pages against 12.53 on bf16 pages, at 8,192 tokens 13.06 against 13.72 (PR #547, merged 2026-11-23; no record of the run is in `benchmarks/`) | own |
| decode attention, bf16 pages | `kv_decode_bf16` (the same kernel and plan) | FlashInfer batch decode, FlashAttention's paged decode | not measured | own until measured; bits are the 12-bit path's where the pages hold the same values, which a library would not keep |
| MLA (DeepSeek-V4, Kimi-K3, GLM) | the executor's MLA op | FlashMLA, CUTLASS MLA (Hopper and Blackwell builds), FlashInfer MLA | not measured | own on Ampere and Ada (no FlashMLA kernel there); Hopper and Blackwell: not measured |
| grouped experts, packed layouts | `mma_moe`, `mma12_moe` (the library), the expert store's placed product | CUTLASS grouped GEMM, Marlin MoE: neither reads the layouts | A100 and H100 records: `a100-moe-v028-2026-10-03`, `h100-moe-v028-2026-10-03` (own only) | own |
| FP8 (the lossless FP8 format) | `f8_linear`, `f8_moe` (mma.sync e4m3, SM89+) | CUTLASS FP8 blockwise (plain FP8 only), DeepGEMM (compiles at run time: unsuitable) | `fp8-linear-2026-10-05`, `fp8-kernels-2026-10-05` (own only) | own: the format is Glyd's |
| sampling (top-k candidates) | `ModelStep::top`, the top-k kernels | FlashInfer sampling | not measured | own |
| Blackwell (SM100, SM120) dense, FP8, NVFP4 products | mma.sync (no tcgen05); on SM120 the block-scaled FP4 MMA for a release's NVFP4 and MXFP4 matrices whose config asks for FP4 inputs, off by default, run on no such GPU yet (below) | CUTLASS's tcgen05 kernels, FlashInfer | not measured: no Blackwell GPU on the runner | not decided; M3 (V7a #254, F6 #181) |

## FP4 blocks as released (consumer Blackwell)

`kernels/fp4_blocks.cu` multiplies a release's NVFP4 and MXFP4 matrices, dense and a layer's experts, by the block-scaled FP4 `mma.sync` of SM120, with the
codes and scales of the release in place of the bf16 they decode to (`src/fp4_held.rs`). That instruction takes FP4 on both sides, so the input of each product
is rounded to the same form: another arithmetic than the 16-bit path's, and the one the release's config asks for. It is offered only there
(`fp4_held::asks`: compressed-tensors' `input_activations` in the weights' own form, ModelOpt's `NVFP4`); a release whose weights alone are quantized keeps
the 16-bit path.

- **On:** a development build with `120f` in place of `120` in `GLYD_ENGINE_ARCHS` (CUDA 12.9 or newer), run with `GLYD_ENGINE_FP4=blocks` on a GPU of compute capability
  12.0 or 12.1. Everywhere else the switch says why it is not taken, and the matrices decode as before. No release has it, and no other target's kernels change.
- **Held:** matrices with rows and columns in multiples of 64, at the lossless level, whole on one GPU; a layer's experts all or none. Embeddings, routers,
  stacks stored as one tensor, an expert cache's places and layers cut across GPUs keep the 16-bit path (the last is refused with the reason).
- **Not run yet:** no Blackwell GPU has run it. `glyd-engine foldcheck --only MXFP4` holds its products to the values' own, made on the host, on the first one that does.
- **Not there:** the data-centre parts (SM100, SM103), whose instruction is another one (`tcgen05.mma`, #192).

## Integrating a library

- **Loaded at run time** (cuBLAS today): the engine opens `libcublas.so.13` or `.12` from the machine (`GLYD_CUBLAS` to name one; `GLYD_ENGINE_BLAS=off`
  to refuse it) and never ships it, so it adds nothing to the bundle and needs no NOTICE entry. cuBLASLt would come the same way (`libcublasLt.so`),
  behind `gpu_ops::Gemm`.
- **Compiled in** (FlashInfer, CUTLASS: header-only, Apache-2.0 and BSD-3-Clause): instantiations for the shapes the table takes, built into the
  engine's fatbin by `build.rs`, with a NOTICE entry each. Budget: the release fatbin per CUDA version stays within the library's 24 MB
  (`one-kernel-build.md`, Limits); each instantiation's size and compile time are measured when it is added.
- **Not adopted**: FlashAttention 4 (its compiler is under an NVIDIA EULA and runs in Python), DeepGEMM (compiles at run time).

## What is left

- Not measured, by row: the dense products on a recent dense release (every GPU), the A100 tiered prompt crossover below 493 rows, FlashInfer prefill and decode
  (needs the compiled-in integration first), MLA on Hopper and Blackwell, sampling, Blackwell's products.
- The L4 rows of the table are the 2026-09-29 measurement; a rerun is due with the executor's paths (the old measurement ran the Python package).
