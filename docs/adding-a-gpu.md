# Measuring the engine on a GPU: the speed bar

From v0.36.0 the engine runs on every GPU it supports, and there is no list of GPUs to add a line to. Until then a list in
`glyd-engine/src/machine.rs` (`GPUS`) chose, on a computer with the vLLM path, between the engine and vLLM for a plain dense model at
penguin; the vLLM path was removed in v0.36.0, and the list with it.

`glyd-engine bench --bar` still says whether the engine is at least as fast as another server on a GPU, for a family: at every load it
would serve there, with less memory. The model measured must have been released within the last 6 months (the Hub's `createdAt`,
https://huggingface.co/api/models/ID), and the bar says so: `--released DATE` (or the result file's own), exit 2 for an older model,
`--stale-ok` for a family that has no newer one (it says so).

1. On the GPU, with nothing else using it, put the same loads on both servers, one after the other, with `glyd-engine bench` (docs/bench.md): it measures any OpenAI-compatible server over HTTP, so
   the two files differ in the server and in nothing else.

   ```bash
   glyd-engine bench MODEL --suite bar --runs 5 --out engine.json        # starts `glyd-engine serve` itself; MODEL: a recent model both servers hold on this GPU
   vllm serve MODEL --port 8001 &                                        # another server (here vLLM's own), then the same loads on it
   glyd-engine bench --against http://127.0.0.1:8001 --suite bar --runs 5 --out other.json
   ```

   (1, 4 and 8 requests at once with short, 2,000 and 4,000 token prompts, a warm-up round and five runs of each load, the peak GPU memory sampled while they run.)
2. Put the two files through the bar:

   ```bash
   glyd-engine bench --bar engine.json other.json --gpu-name "NVIDIA GeForce RTX 4080 SUPER" --cc 8.9 --family Qwen3 --released 2026-06-01
   ```

   It prints the table of the loads; at every one the engine's decode tokens/s (a user, and in all) and its time to first token must be at least the other
   server's (3%, the spread of two runs of one engine, is allowed), and its peak memory lower. A pass says so for the GPU and the family; a fail prints each
   load it failed by how much. Exit status 0 passes, 1 fails the bar, 2 a model older than 6 months.
3. Write the run up in `benchmarks/gpu/<gpu>-<date>/` (a README and the scripts; raw outputs are not kept in the tree: `scripts/check_tree.sh`).
