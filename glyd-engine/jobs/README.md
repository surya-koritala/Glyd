# glyd-engine/jobs/

Four scripts that ran the engine's checks, unattended, on one rented GPU. They are **records, not something to run today**:

- They were written for Lambda Cloud instances (the `gpu-base-24-04` image). That account is closed and Lambda is not used.
- They compare the engine with the vLLM path (a reference made with vLLM and Glyd's weights; `vllm bench serve` as the client and
  as two of the servers), which was removed in v0.36.0.

The engine's checks on a GPU are now the CI jobs of `.github/workflows/gpu-tests.yml`, on the self-hosted runner
(`docs/ci-runners.md`). The table says what each script was set up for; every value is from the script's own header.

| Script | GPU and provider it was set up for | Time limit (`MAX_MIN`) | What it runs | What it needs | Where the result goes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `engine_gpu_job.sh` | Any one GPU of a Lambda `gpu-base-24-04` instance (its driver runs CUDA 13); `GPU` names it | 38 minutes, about 33 in use | Installs nvcc and Rust, builds the engine, downloads and packs Qwen3-8B in both layouts with its KV tables, compares tokens and scores with a reference made on an L4, measures prefill and decode, and makes a first run of Qwen3-0.6B | This checkout at `$W/glyd` (`W`: `$HOME`); `GLYD_GPU_LIB`, the prebuilt library, or it builds one with `gpu/build_lib.sh` (about 5 minutes more); network. `SKIP_SETUP=1` skips the setup on a machine that has it all | `$W/results/engine-$GPU/`: `summary.txt`, `job.log`, one `.out` a step, `clocks.csv`; `DONE` at the end, `FAILED` with the reason |
| `engine_a100_job.sh` | An A100 SXM4 40 GB of Lambda's `gpu-base-24-04` | 38 minutes | `engine_gpu_job.sh` with `GPU=a100` | As `engine_gpu_job.sh` | `$W/results/engine-a100/` |
| `engine_h100_job.sh` | An H100 SXM 80 GB of Lambda's `gpu-base-24-04` | 38 minutes | `engine_gpu_job.sh` with `GPU=h100` | As `engine_gpu_job.sh` | `$W/results/engine-h100/` |
| `engine_conc_bench.sh MODE RESULT_DIR` | The GPU it is run on; no provider | None in the script | 1, 4 and 8 users at once with random prompts, for one server: `MODE` `engine` (`glyd-engine serve`), `kvglyd` or `bf16` (both vLLM) | `GLYD_GPU_LIB`, `B` (the engine's binary), `M` (its model directory), `T` (its KV tables), `VLLM` (a vLLM install, also the bench client) | `RESULT_DIR` |

The issue that asked for this page named a fifth script, `engine35_job.sh`. It was deleted and has no row.
