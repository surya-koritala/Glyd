# Benchmarks against other engines

Glyd is measured against llama.cpp, Ollama and LM Studio on the same GPU, per VRAM tier (8, 12, 16, 24 and 32 GB): the largest model each
engine runs at 20 tokens a second or more for one user, and the same model at about the same bits on each. One harness measures every engine
(`glyd bench`, with the same prompts and loads), and every result keeps its command lines, versions and server log.

- The method, the models of each tier and how to run it on your own GPU:
  [benchmarks/consumer](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/consumer).
- A release's results and its comparison page: `benchmarks/consumer/vX.Y.Z/` there. So far that is v0.35.0, on a 16 GB card.
- Quality at equal bits (Glyd's levels against GGUF, AWQ and FP8 of the same model, as KL from the lossless level and small task sets):
  [docs/quality.md](https://github.com/surya-koritala/Glyd/blob/main/docs/quality.md).

To measure your own GPU:

```bash
GGUF_DIR=~/gguf bash scripts/consumer_bench.sh results/
```

It runs the models of your GPU's tier on Glyd and on every other engine it finds, and writes `results/README.md`.

## How many requests a second a server carries

```bash
glyd bench MODEL --loads talk:200 --rate 1..32 --ttft-ms 500 --itl-ms 50 --out result.json
```

The requests come at a rate, as users do, and wait for no earlier reply. Each is held to the two targets: the time to its first token and the mean time between its tokens. `glyd bench` prints the
percentiles of both, the goodput (the requests a second that met the targets) and the highest rate at which 90% of the requests did (`--good-share`). `--burstiness 0.5` sends them in
bursts. `--against URL` measures any OpenAI-compatible server in the same way.

The loads are made from a seed, with nothing to download: `talk` (chats of ShareGPT-like lengths), `--suite long` (long prompts), `agent*8:4` (4 agents of 8 turns that begin with the same tools) and
`--suite batch`. [docs/bench.md](https://github.com/surya-koritala/Glyd/blob/main/docs/bench.md) says how each figure is taken.
