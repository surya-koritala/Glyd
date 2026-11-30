- The vLLM path is gone: no Python tool, no vLLM plugin, no `glyd-gpu` package on PyPI, and `GLYD_WITH_VLLM` and `GLYD_ENGINE` are not read.
  `glyd run` and `glyd serve` are Glyd's engine on every machine; a model of a family it does not run yet is refused with exit 3, and
  `glyd supports MODEL` says so before anything is downloaded.
- `pip install glyd` installs the `glyd` program itself, a binary wheel for Linux x86_64 and aarch64 and macOS arm64 with no Python code (the
  Python `glyd` module, its `Store` binding and the `gpu` and `vllm` extras are gone). The engine is not in the wheel: on Linux with an NVIDIA GPU
  `curl -LsSf https://getglyd.com/install.sh | sh` installs it, and the wheel's `glyd run` says so.
- On a computer with an earlier release's Python tool, install.sh says so and leaves it: `uv tool uninstall glyd` removes it (where its link
  holds `~/.local/bin/glyd`, install.sh asks for that before it installs).
