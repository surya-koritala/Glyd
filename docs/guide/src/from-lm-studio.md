# Coming from LM Studio

Glyd is a command: `glyd run` opens a chat in the terminal and the same chat as a page in the browser, and `glyd serve` answers OpenAI's and Anthropic's APIs.

## The models you have

`glyd ls` lists the models in LM Studio's folder (`~/.lmstudio/models`) with the path to type for each, and says why for one it does not run:

```bash
glyd ls
glyd run ~/.lmstudio/models/PUBLISHER/MODEL/FILE.gguf
glyd run ~/.lmstudio/models/PUBLISHER/MODEL             # an MLX model is a folder
glyd run FILE.gguf                                      # or by its file's or folder's name alone
```

- The files are read where they are. Glyd never changes, moves or deletes them, and nothing is downloaded.
- `glyd run` and `glyd code` with no name offer them at their first start, before any download. The background service and Glyd Code have them in their lists of models: a GGUF file by its name
  (`FILE.gguf`), an MLX model as `PUBLISHER/MODEL`. A request names one so too.
- A quantized model has no second copy on the disk. A GGUF file named with no level runs on an NVIDIA GPU as it is and takes about its own size of the GPU's memory; an MLX model there is decoded
  as it is loaded and takes more than the file
  ([Quantized GGUF files](first-run.md#quantized-gguf-files)).
- A GGUF's vision part (`mmproj`) is not read, so such a model reads no images.
- If you moved LM Studio's models folder, name it once: `glyd config set model_folders /data/models`. `glyd ls` and `glyd run` look there too, and in any
  other folder of yours that you name so (several with commas between).

## Commands

| LM Studio | Glyd | |
| :--- | :--- | :--- |
| `lms chat MODEL` | `glyd run MODEL` | |
| `lms chat MODEL -p "a question"` | `glyd run MODEL -p "a question"` | |
| `lms get MODEL` | `glyd pull MODEL` | A name of Glyd's catalog (`glyd names`) or a Hub id |
| `lms ls` | `glyd ls` | |
| `lms ps` | `glyd ps` | |
| `lms load MODEL --estimate-only` | `glyd fit MODEL` | |
| `lms unload MODEL`, `lms unload --all` | `glyd stop MODEL`, `glyd stop --all` | |
| `lms server start` | `glyd serve MODEL`, or `glyd service` for several models | |
| `lms server status`, `lms server stop` | `glyd service status`, `glyd service stop` | |
| `lms import FILE` | none needed | A command takes the file's path |

## Settings

| LM Studio | Glyd |
| :--- | :--- |
| `--context-length N` | `glyd serve MODEL --context N` |
| `--ttl SECONDS` | `glyd service --keep-alive 10m` |
| `--identifier NAME` | `glyd serve MODEL --served-model-name NAME` |
| `--gpu off` | `glyd serve MODEL --device cpu` |
| `--gpu 0.5` | none: `glyd fit MODEL` shows what is placed where |
| `--port 1234` | `glyd serve MODEL --port 1234`; not given, 8000 (the service 11434) |
| `--bind ADDRESS` | `glyd serve MODEL --host ADDRESS` |
| `--cors` | `glyd serve MODEL --allowed-origins LIST` |

A program set to `http://localhost:1234/v1` goes on with `glyd serve MODEL --port 1234`. LM Studio's own REST API is not served. For editors and agents see
[Connecting tools](tools.md).
