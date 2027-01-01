# Coming from llama.cpp

`glyd run` is a chat, as `llama-cli` is, and `glyd serve` is a server, as `llama-server` is: OpenAI's API, a chat page at the same address, `/metrics`. It
listens on port 8000 where `llama-server` listens on 8080.

## The models you have

```bash
glyd run ./model.gguf                       # a GGUF file, read where it is
glyd run ORG/NAME-GGUF:Q4_K_M               # a Hub repo of GGUF files, as -hf takes it
glyd ls                                     # what is on this computer
```

- What `-hf` downloaded is found already: llama.cpp keeps it in the Hugging Face cache, which is Glyd's too. Files in the cache folder llama.cpp had before
  that (`~/.cache/llama.cpp`, on a Mac `~/Library/Caches/llama.cpp`, on Windows `%LOCALAPPDATA%\llama.cpp`), or in `$LLAMA_CACHE`, are listed by `glyd ls`
  with the path to type. `glyd run` and `glyd code` with no name offer them at their first start, before any download, and the background service has them in its list of models, each by its file's name.
- The file is only read, and has to stay where it is, with no second copy of it on the disk. Named with no level, it runs on an NVIDIA GPU as it is and takes about its own size
  of the GPU's memory. [Quantized GGUF files](first-run.md#quantized-gguf-files) says what is read, and `glyd rm ./model.gguf` takes out what Glyd keeps of it.
- [GGUF files](first-run.md#gguf-files) lists the families read from GGUF. A file of another one is refused with the reason.

## Commands

| llama.cpp | Glyd |
| :--- | :--- |
| `llama-cli -m model.gguf` | `glyd run ./model.gguf` |
| `llama-cli -m model.gguf -p "a question" -n 64` | `glyd run ./model.gguf -p "a question" --max-tokens 64` |
| `llama-server -m model.gguf` | `glyd serve ./model.gguf` |
| `llama-server` with `--models-dir` (several models) | `glyd service` |
| `llama-server --cache-list` | `glyd ls` |
| `llama-bench` | `glyd bench MODEL` |
| `llama-quantize`, `llama-imatrix`, `convert_hf_to_gguf.py` | none: Glyd runs the release's safetensors as they are, and a [level](levels.md) sets the size |

## Flags

| llama-server | Glyd |
| :--- | :--- |
| `-c N` | `glyd serve MODEL --context N` |
| `-np N` | `glyd serve MODEL --users N` |
| `--host`, `--port` | `glyd serve MODEL --host ADDRESS --port 8080` |
| `--api-key KEY` | `glyd serve MODEL --api-key KEY`, or `GLYD_API_KEY` |
| `-a NAME` | `glyd serve MODEL --served-model-name NAME` |
| `-t N` | `glyd serve MODEL --cpu-threads N` |
| `-dev`, `-ts` | `glyd serve MODEL --devices 0,1`, with `--split CUTS` for your own cut |
| `-ngl 0` | `glyd serve MODEL --device cpu` |
| `-cmoe`, `-ncmoe`, `-fit` | none needed: the plan places the experts, and `glyd fit MODEL` shows it |
| `-md FILE` | `glyd serve MODEL --draft DIR` |
| `--temp`, `--top-k`, `--top-p`, `--min-p` | `glyd serve MODEL --temp 0.7 --top-k 40 --top-p 0.9 --min-p 0.05` |
| `--samplers` | `glyd serve MODEL --samplers llama.cpp` for llama.cpp's order |
| `--chat-template-file FILE` | `glyd serve MODEL --chat-template FILE` |
| `--chat-template-kwargs JSON` | `glyd serve MODEL --chat-template-kwargs JSON` |
| `--reasoning-budget N` | `glyd serve MODEL --reasoning-budget N` |
| `--ssl-cert-file`, `--ssl-key-file` | `glyd serve MODEL --tls-cert FILE --tls-key FILE` |
| `--sleep-idle-seconds N` | `glyd serve MODEL --sleep-idle-seconds N` |
| `--offline` | `glyd serve MODEL --offline` |
| `--jinja`, `--metrics` | always on |
| `--embedding`, `--rerank` | none needed: an embedding model or a reranker is served as one |
| `--lora FILE.gguf` | `glyd serve MODEL --lora NAME=DIR`, for a PEFT adapter's folder; a GGUF adapter is not read |
| `--mmproj FILE` | none: a GGUF's vision part is not read. The model's own release on the Hub reads images where its family does |
| `-ctk`, `-ctv`, `-fa`, `-b`, `-ub` | none |
