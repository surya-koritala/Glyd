# Coming from Ollama

`glyd run MODEL` is a chat, and `glyd service` is the program in the background that loads a model when a request names it and unloads it when it is idle.
It answers Ollama's API and OpenAI's on Ollama's port, 11434, so only one of the two programs can have that port at a time.

## The models you have

`glyd ls` lists the models in Ollama's folder with what to type for each, and says why for one it does not run:

```bash
glyd ls                          # Ollama's models are listed under the ones Glyd downloaded
glyd fit ollama:MODEL            # the plan for this computer, with nothing loaded
glyd run ollama:MODEL            # MODEL as Ollama lists it, with its tag: ollama:NAME:TAG
```

- Ollama's file is read where it is. Glyd never changes, moves or deletes it, and nothing is downloaded.
- It has no second copy on the disk. Named with no level, it runs on an NVIDIA GPU as it is and takes about the file's size of the GPU's memory
  ([Quantized GGUF files](first-run.md#quantized-gguf-files) has the details). `glyd rm ollama:MODEL` takes out what Glyd keeps of it, and leaves Ollama's file.
- The chat template and the sampling defaults are the ones in the model's file. Ollama's own template, system prompt and parameters for it are not read.
- Gemma 4 E2B and E4B (`gemma4:latest` is E4B) run for text, on one NVIDIA GPU.
- Not run: a cloud model, a model Ollama keeps as one file a tensor or in several files, and one with an adapter in Ollama's form. Images
  are not read by a model from Ollama's folder; the model's own release on the Hub reads them where its family does.
- The folders looked in are `$OLLAMA_MODELS`, `~/.ollama/models`, and on Linux that of the service Ollama's installer sets up
  (`/usr/share/ollama/.ollama/models`), where your account may read it.
- GGUF files that you keep in a folder of your own are found too, once it is named: `glyd config set model_folders /data/models`. `glyd ls` lists them, and
  `glyd run FILE.gguf` runs one by its name.
- `glyd run` and `glyd code` with no name offer them at their first start, before anything is downloaded.
- The background service and Glyd Code have them in their lists of models as `ollama:NAME:TAG`, and a request names one so: `"model": "ollama:NAME:TAG"`. None of them removes one:
  that is Ollama's to do.

## Commands

| Ollama | Glyd | |
| :--- | :--- | :--- |
| `ollama run MODEL` | `glyd run MODEL` | |
| `ollama run MODEL "a question"` | `glyd run MODEL --prompt "a question"` | |
| `ollama pull MODEL` | `glyd pull MODEL` | A name of Glyd's catalog (`glyd names`) or a Hub id |
| `ollama list` | `glyd ls` | |
| `ollama ps` | `glyd ps` | |
| `ollama stop MODEL` | `glyd stop MODEL` | |
| `ollama rm MODEL` | `glyd rm MODEL` | |
| `ollama cp A B` | `glyd cp A B` | |
| `ollama show MODEL` | `glyd show MODEL` | |
| `ollama create NAME -f Modelfile` | `glyd create NAME -f Modelfile` | `FROM` is a model's name, not a file; `TEMPLATE` is Jinja, not Go |
| `ollama serve` | `glyd service` | `glyd service install` starts it at every login |
| `ollama push`, `signin`, `signout` | none | |

## Settings

| Ollama | Glyd |
| :--- | :--- |
| `OLLAMA_HOST` | `glyd service --host ADDRESS --port N`; an address that other computers reach needs `GLYD_API_KEY` |
| `OLLAMA_KEEP_ALIVE`, `--keepalive` | `glyd service --keep-alive 10m`; a request's `keep_alive` is read too |
| `OLLAMA_CONTEXT_LENGTH`, `num_ctx` | `glyd service --context N`; not given, what fits the GPU's memory |
| `OLLAMA_NUM_PARALLEL` | `glyd service --users N` |
| `OLLAMA_MAX_LOADED_MODELS` | `glyd service --max-loaded N` |
| `OLLAMA_MAX_QUEUE` | `glyd service --max-queue N` |
| `OLLAMA_ORIGINS` | `glyd service --allowed-origins LIST` |
| `--think=false` | `glyd run MODEL --no-think` |
| `OLLAMA_MODELS` | Read to find Ollama's models. Glyd's downloads go to the Hugging Face cache (`HF_HOME`) |
| `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, `num_gpu` | none: `glyd fit MODEL` shows what Glyd plans |

The service's settings can be kept in [the config file](config.md) (`glyd config set keep_alive 10m`, then
`glyd service restart` where `glyd service install` set it up).

A program that talks to Ollama goes on with the same address and the names `glyd ls` gives. An Ollama client that pulls or deletes models needs
`glyd service --allow-pull --allow-unsigned-local`; [the service's page](service.md) says what each allows. For editors and agents see
[Connecting tools](tools.md).
