- Models run where there is no GPU: on a Mac, or a computer without an NVIDIA GPU, `glyd run` and `glyd serve` load the model on the new CPU backend,
  and `--device cpu` asks for it beside a GPU (`--device gpu` refuses to fall back). It is the engine's reference arithmetic of the layer kinds,
  run whole: correct (its logits are that reference's, bit for bit, on every logits case's small model) and slow, with nothing tuned yet. On an
  Apple M1 Max, LFM3-1.7B (its Q4_K_M GGUF, held as bf16) loaded in 3 s and wrote about 8 tokens a second. It runs the lossless level alone (the
  release's weights as stored; a quantized GGUF file or checkpoint decoded as on a GPU), one request at a time, and reads no images yet; a lossy
  level is refused on it. `glyd fit` plans it in the computer's memory (the weights, the keys and values in f32, the server's own and the margin
  kept for the system) before anything is downloaded, at 8,192 tokens of context unless `--context` asks for another, and `glyd doctor` says
  "GPU none found: models run on the CPU backend here" where it used to fail.
- The Mac's release tarball holds `glyd` with the engine linked, so `glyd run`, `serve`, `fit` and `doctor` work on an Apple silicon Mac from a
  release file (the PyPI wheel and Homebrew's `glyd` stay the compression program). The release script says so on a Mac, and on Linux with no
  NVIDIA GPU `GLYD_CPU_ENGINE=1` installs the engine too.
