# glyd serve: the HTTP API, glyd-serve/1

Notes for a program that starts `glyd serve` (or `glyd-engine serve`) on its own machine and sends it whole requests, as
Glyd-Compute's service adapter does. `glyd-serve/1` is what `GET /v1/glyd/info` says in `api`; a change that breaks a
client of this page gets a new number. The numbers below are from one run on an RTX 4080 SUPER with Qwen3.5-9B at the
linnet level: [benchmarks/gpu/rtx4080s-serve-probe-2026-10-19](../benchmarks/gpu/rtx4080s-serve-probe-2026-10-19/README.md).
The contract tests are in glyd-engine/src/server.rs and cli.rs (the `#[test]`s named below).

## Start, ready, stop

```
glyd serve Qwen/Qwen3.5-9B:linnet                         # the one program: the engine is linked into it
glyd-engine serve Qwen/Qwen3.5-9B:linnet --ctx 4096       # the engine under its own name: the same code
HF_HUB_OFFLINE=1 GLYD_API_KEY=... glyd-engine serve /path/to/models--glyd--Qwen3.5-9B-linnet/snapshots/073a2132... \
    --ctx 4096 --port 8238 --status-file /run/glyd.status  # offline: the directory alone is read
```

- `MODEL:level` takes penguin (lossless), kestrel, linnet, wren and hummingbird (the level of a mixture of experts: Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark, the Nemotron-H layout). A tag that names no level is refused (exit 1). A level the engine does not run
  for the model, or a model that does not fit, is refused with the reason (exit 3, on stderr and in the status file).
  The model and the level are the ones asked for, or the start does not go on without your word: where the level does not load as asked, the first lines say
  which steps would take it there and what each costs, and the start is refused (exit 3) unless `--yes` (or `GLYD_DEGRADE=yes`) takes them; a lower level, or a step that
  costs more than 30% of the speed, is such a step (`glyd run` at a terminal asks instead), and so is a dense model's last layers kept in the computer's memory because
  no level of it fits the GPU. Two steps are taken and said in those lines, with no word asked: a shorter
  context than the one asked for, and a mixture's experts, with the dense layers beside them, kept in the computer's memory where that costs no more than 30%.
- `glyd serve` is the engine's on every computer (and `glyd-engine serve`, the same program under that name). The vLLM path of the releases
  before v0.36.0 was removed in v0.36.0 ([the guide's install page](guide/src/install.md)).
- A Hub name with a level reads the base model's config.json (the cache, else the Hub) and loads glyd/NAME-LEVEL from the
  cache (else downloads it). Offline, give the snapshot directory: nothing else is read.
- The address is 127.0.0.1:8000, or the next free port up to 8020; `--port N` is that port or a refusal. `--host H`
  listens on H: an address that is not this computer's own (0.0.0.0, a LAN address) needs `GLYD_API_KEY` (or `--api-key`) or `--insecure-no-auth`, else it is a refusal before the model loads. `--allowed-origins URL,URL` lets those pages' scripts call the API (CORS answers for exactly those origins, never `*`; with none listed CORS is off), `--allowed-hosts NAME,NAME` adds names the Host may be. `--ollama-port N` also listens on N (Ollama's own is 11434), only
  where N is free (else it says so and goes on): for the programs that look for Ollama at its port; Ollama's API is at
  the server's own port too.
- The GPU is the one with the most free memory of those CUDA_VISIBLE_DEVICES shows. The context is `--ctx N` (`--context`);
  without it, what fits, up to 32,768 at a level (served to several users, what fits each of them, at least 4,096). `--users N`
  (4 if not given) is how many requests run at once: 1 to 128 for a model on one GPU, as many as the GPU's memory holds (the server says how many); a model
  over several GPUs (in stages, or every layer across them) as many as every GPU holds beside its part of the model; a model with an operation that takes
  one sequence runs one request at a time (the others wait in order). A model's own draft model (Gemma 4's) guesses for up to
  16 users at once, on an H100 or another whole Hopper GPU for up to 64: a server of more does not load it and says so at its start. A block draft model (DFlash, DFlash 2 and DSpark, `--draft DIR`), which guesses a whole
  block in one pass, guesses for every user of a server whose model one GPU holds whole, whatever layers the model has, and in the place of the model's own draft head.
- The keys and values are in bf16 pages, or in the lossless 12-bit pages where `--kv lossless` (`GLYD_KV=lossless`, or `kv = "lossless"` in the config file) asks for them (where the model's attention has heads of 128, 256 or 512 channels or is a latent attention, and no draft model runs beside it) and the plan finds that
  they reserve no more than bf16 pages for the context and users asked: both formats are lossless, so the plan never takes a lower level for the 12-bit pages. The plan chooses and the loader
  follows it. The start's `Plan:` line says which (`keys and values in bf16` / `in 12-bit pages`) and `fit --json` has it as `kv_format` (`bf16` or `12-bit`); `/v1/glyd/info`'s `precision.kv` says what was loaded.
- `--group-leader HOST:PORT` with `--group-size`, `--group-rank`, `--group-secret` and `--group-interface` (experimental, off by default, not run on two
  machines yet) puts every layer across the GPUs of several Linux machines, gathered with NCCL. The machine of rank 0 has the server; the others run its steps and
  answer no requests. When a machine of the group is lost, the requests end with an error and every process of the group ends, the leader's with status 4, as after a
  GPU error. A sleeping server keeps its weights on the GPUs. See the guide, Several GPUs.
- `--wide-experts` (experimental, off by default, in such a group only, not run on two GPUs or two machines yet) has each GPU hold some of a layer's experts whole
  in place of a slice of every one, `--expert-copies N` more of them on each GPU, placed by the counts in `--expert-counts FILE`, which the leader adds to at its end.
- `--with MODEL2` serves a second model from the same process, on the same GPU: MODEL on its port and MODEL2 on `--with-port N`, else the next
  free port after MODEL's. Each is a server of its own (its scheduler, its `/v1/glyd/info`, `/metrics` and requests); the first loads as it would alone and takes
  up to half of the memory left for its keys and values, then the second loads in what is left and takes the rest. Both are models the description executor serves (each loads as `serve` would load it alone, as MODEL:wren).
  The status file says ready when both serve; a model that fails to load, or whose server does not start, ends the start of both. A GPU error after
  which the GPU cannot be used ends the process, both models with it, as it ends a server of one.
- A model too big for one GPU (Kimi-K3, DeepSeek-V4, GLM-5.3-Flash, Muse Spark) uses all the GPUs shown. On datacenter
  GPUs (A100, H100, B200) that reach each other directly, Kimi-K3 and DeepSeek-V4 put every layer across all of them:
  each GPU holds a slice of every big matrix and the slices are gathered GPU to GPU, so every GPU works on every token.
  The start checks two gathers of known values and refuses (exit 3) where the GPUs' writes to each other arrive wrong.
  Elsewhere, or with `--split CUTS --devices GPUS`, the layers are split between the GPUs (one at work at a time). The
  numbers: [research/tp-8xa100-2026-10-22](../research/tp-8xa100-2026-10-22/README.md). The Qwen3.5 layout is cut over the GPUs at every level (the lossy levels in stages, one sequence at a time) and Nemotron-H at penguin.
  Qwen3.8-Flash-Next (penguin, `glyd run`, `serve` and `fit`) is cut over the GPUs too, the same way: one GPU where one holds it, its layers split where
  not (`--split CUTS --devices GPUS` chooses); Ibis's `qwenserve CKPT PACK --gpus 0,1` cuts the layers over those cards with each part's experts in a cache
  of its own (one request at a time across GPUs, as the release did). On one GPU its published packs are `glyd serve`'s own:
  `glyd serve qwen3.8-flash-next` (or `:best`, `:fast`: the modes are tags on the name) downloads the weights outside the experts and that
  mode's pack and serves them at the hummingbird level, as `qwenserve` did.
- `--page DIR` serves the chat page in `DIR` (its `chat.html`, and the files in its `web/` under `/web/`) in place of the page built in. Ibis's
  page is one: `--page ibis/tools`. Either page reads the live numbers at `GET /v1/glyd/status` (The chat page, below).
- The chat template is the model's own unless `--chat-template FILE` (`--chat-template-file`, llama.cpp's name, is the same) gives a Jinja file in its place, which
  also gives a model that ships none its template. The file is parsed and rendered once, for a conversation of one user message, before the model loads: one that
  does not parse or render is refused with the file and the line (exit 1). `--chat-template-kwargs JSON` (`--default-chat-template-kwargs`, vLLM's name) sets default
  template arguments, `--no-think` is the one argument `enable_thinking: false`, and `--reasoning-effort-map JSON` says what the template is given for each
  `reasoning_effort` (Requests, below: The chat template's arguments). `--reasoning-budget N` (llama.cpp's flag) is the most tokens a reply's thinking may be where
  the request names no budget: 0 is no thinking, -1 (the default) no bound (Requests, below: The thinking's budget).
- Every flag the command table gives `serve` (`glyd help serve`) is read in one order: the flag, then its environment variable (`GLYD_` and the flag's name in
  capitals, `_` for `-`: `GLYD_CONTEXT`, `GLYD_CHAT_TEMPLATE_KWARGS`), then the config file (the served model's section, then `[global]`), then the default.
  [docs/config.md](config.md) has the file, its keys and its place; `glyd config show serve MODEL` prints the merged settings with where each came from. The three
  ways give the same server: the same `/v1/glyd/info`, the same `system_fingerprint` (`flags_the_environment_and_the_file_give_the_same_info`). A key the file
  does not have, or a value of the wrong kind, stops the start (exit 1) with the file, the section and the key.
- The sampling of a request that names none is the model's `generation_config.json`'s, else 1 and no cut; `--temperature X` (`--temp`), `--top-p X`, `--top-k N`,
  `--min-p X`, `--repetition-penalty X`, `--presence-penalty X` and `--frequency-penalty X` set the server's own (`defaults` of `/v1/glyd/info` says them).
- `--access-log` writes a line for each request answered on the standard error (Operations, below).
- `--load-mode MODE` (`GLYD_LOAD_MODE`, `load_mode` in the config file; `glyd run`, `glyd fit` and `glyd service` take it too) says how the weights are read and
  held (Load modes, below): `auto` (the default), `mmap`, `lock`, `direct` or `stream`. llama.cpp's spellings are taken too, so its users' configs work: `mlock` and
  `mmap+mlock` as `lock`, `dio` as `direct`; its `none` (a plain read with no mapping) is refused in words, as is any other word (exit 1).
- The environment it reads: GLYD_API_KEY (or VLLM_API_KEY; `--api-key` works but `ps` shows it), HF_HUB_CACHE or HF_HOME
  for a Hub name, HF_HUB_OFFLINE=1. A directory needs nothing else: the engine loads no GPU library (its kernels are its own),
  so there is none to find (`GLYD_GPU_LIB=PATH` loads Glyd's library for the checks that compare with it).

States:

| state | how it shows |
| :--- | :--- |
| loading | the process runs; the port is not bound (connections are refused); the status file is touched as it goes |
| ready | the port is bound, `/health` is 200, `/v1/glyd/info` says `"state":"ready"`, the status file says `ready` (2.6 s after the start in the record) |
| failed before ready | exit 3 (1 for a wrong flag or level name), the reason on stderr and in the status file |
| failed after ready | `/v1/glyd/info` says `"state":"failed"` with `error: {at, message}`, the engine's first failure. It stays failed: start the process again |

Stop: SIGTERM drains (Operations, below; a second one ends the process at once, exit 143); SIGINT ends the process at once (exit 130), and a request in flight is cut. The GPU's memory is the
driver's again when the process is gone (the record: 2,223 MiB used before the start and after the stop).

### Load modes

Where a weight is kept decides how it is read (#577; llama.cpp's `--mlock` and `--no-mmap` are the same two choices):

| mode | the GPU's weights | the weights the computer's memory keeps (the host tier) |
|---|---|---|
| `mmap` | read through the page cache, which keeps their pages after the load until the system needs the room (a reload reads them from memory) | as the loader keeps them: pinned, or mapped |
| `lock` | as `mmap` | the mapped ones locked in RAM, so that the system never pages them out |
| `direct` | read past the page cache: O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows (a file system that takes no direct reads is read as any file and its pages dropped after) | as `mmap` |
| `auto` (default) | as `direct` where the plan keeps weights in the computer's memory (a mixture's experts, dense layers, tables read by rows), whose room the page cache would crowd; else as `mmap` | as `mmap` |
| `stream` | read by ranges from where the model is, as it loads: no file of weights is written here (below) | as `mmap`; a table read by rows and experts on the disk are refused, as there is no file to read them from |

- The host tier's experts and dense layers are pinned by the driver (page-locked) in every mode. What `lock` locks besides is the files mapped for the host's reads:
  the tables read by rows (the embedding's and the n-gram tables of a model that keeps them on the host) and the experts of a layer a codes pack leaves mapped.
  The pinned weights stay resident under memory pressure in every mode. The system does not count them in `VmLck` (they are the process's shared memory,
  `RssShmem`), and the lock limit does not bound them. Measured on an L4 with a 30B mixture at kestrel, 22.2 GiB of experts on the host: `ulimit -l` 64 KiB
  loaded and served as no limit does (benchmarks/gpu/l4-load-modes-nemotron-3.5-lightning-2026-12-09).
- `lock` reads the system's limit of locked memory first (RLIMIT_MEMLOCK, `ulimit -l`; on macOS also `sysctl vm.user_wire_limit`; on Linux none where the process has
  CAP_IPC_LOCK; on Windows the working set is raised for each lock). A range the limit does not hold, or that the system refuses, stays mapped, and the start says
  so with the limit and what to run to raise it (`ulimit -l unlimited` in the shell that starts glyd; the line `* - memlock unlimited` in /etc/security/limits.conf
  where the hard limit is lower; `--ulimit memlock=-1:-1` for a container; `LimitMEMLOCK=infinity` in a systemd unit): a lock that does not take is a warning, never a failure.
  `glyd doctor` says the limit (`memlock`).
- `direct` drops the pages of the model's files after the load where the system takes the advice (Linux), which takes those of a file mapped for its upload (a GGUF's)
  too; what is read from the files while the model is served (tables read by rows, a picture tower's weights) keeps its pages. On macOS and Windows a file mapped for its upload keeps its pages until the system needs the room.
- A table read by rows (an n-gram table) that is not locked is brought into the computer's memory by a thread behind the start, 64 MiB at a time, once the server
  answers: in every mode, where the memory that is free (a container's limit counted) holds all of the model's tables and the margin kept for the system
  (`--host-margin`). The start says that it is, or why it is not, and says when the tables are in. A row that is not there yet is read from the disk. They are pages
  of the system's page cache, mapped by the server: `top` counts them as the server's resident and shared memory, `free` as `buff/cache` and still as `available`, and the
  system gives them to any program that asks for memory. When half of the margin is used, the server goes back to reading rows from the disk, and brings the
  tables in again when the whole margin is free.
- `stream` is for a model that is not on this computer, where its disk is small or slow (a container, a machine rented for an hour). MODEL is a name of the Hub
  (`glyd serve ORG/NAME:kestrel --load-mode stream`), a directory of a bucket (`s3://BUCKET/DIR`, with the credentials and the region the AWS tools read:
  `AWS_ACCESS_KEY_ID` and its two companions, `~/.aws/credentials`, a container's or an instance's role; `AWS_ENDPOINT_URL` for another service that speaks
  S3) or a directory of a web server that answers ranges (`https://HOST/DIR`; what follows a `?` in it is sent with every file). Its small files (the config, the
  tokenizer) and the header of each weight file go to the cache (`streamed/`, some megabytes); each tensor is read into memory as the load asks for it, in
  pieces of up to 8 MiB on up to 32 connections (`GLYD_DOWNLOAD_THREADS` sets another number), and packed or uploaded from there. A model of the Hub whose
  level has a pre-packed repo is streamed from that. Every start reads the weights again. A model already on this computer is read from here, whatever the mode.
  A download is held to the SHA-256 the Hub lists for each file, and a range cannot be. A model that has a list of its pieces (`glyd.chunks.json`, below) is
  read by those pieces, and each is held to its SHA-256 before a byte of it is used: one that is another's is asked for once more, then the load stops and
  names it. A model without the list is held to its connection's certificate and to each range's length alone. Refused in words: a GGUF file, a quantized checkpoint that is decoded to a directory first, the hummingbird level where it is made
  here (a pre-packed one is streamed), and a plan that reads tables or experts from the disk as it runs. `/v1/glyd/info`'s `load.streamed` has the bytes and the
  requests read so far (null in every other mode).
- `glyd.chunks.json` is a pack's list of its pieces, which `glyd-engine pack` and `ship` write beside the weights:
  `{"format": "glyd-chunks/1", "files": {"model-00001-of-00002.safetensors": {"bytes": [...], "sha256": [...]}, ...}}`, each weight file's pieces in their order,
  their bytes and their SHA-256. The first piece is the file's header; a tensor of 8 MiB or more starts a piece of its own and is cut every 8 MiB, and smaller
  ones share a piece, so a tensor that two packs have alike gives the same pieces in both. A stream is held to it (above); `glyd verify` holds a pack's files to
  it; and a download of a pack that has one takes the pieces that the same owner's packs in the Hub's cache hold already (a model's other levels, a repo's
  earlier revision, where they have a list too) from them and only the rest from the network, says how much that was, and holds the file to the Hub's SHA-256
  as ever. Another owner's packs are not looked at: what a download leaves out tells the server what is here. It guards against a file cut, changed or
  damaged on its way, not against its publisher: it is no signature.
- `--share-weights` (`glyd serve`) gives the model's files to other computers that load the same model, so that ten new servers read them from one that runs and not
  from the Hub or a bucket ten times. `GET /v1/glyd/weights/FILE` answers ranges of the model's own files and of nothing else on the computer: what the GPU
  holds as the file has it (a pack's matrices) is read back from the GPU's memory, the rest (headers, small tensors, whatever this server holds elsewhere or
  packed itself) from the files. `GET /v1/glyd/weights` lists them, with `on_gpu_bytes` and the bytes given so far from the GPU and from files. Only a server
  on an NVIDIA GPU shares: one on the processor or a Mac's GPU refuses the flag at its start (one on the processor can read from a server that shares). A new server
  reads them two ways, both with `--load-mode stream`:
  - by a broker: `glyd broker` keeps which servers have which model and no weights. The servers say it with `--share-weights --weights-broker
    http://HOST:11435`, and say it again every 30 seconds (one that is silent for 90 is forgotten); where a server listens on every address, `--weights-address
    http://HOST:PORT` is how others reach it. `glyd serve ORG/NAME:kestrel --load-mode stream --weights-broker http://HOST:11435` then reads each piece from one
    of those servers in turn, and from the model's own place where none has it. This is for a model with a list of its pieces (`glyd.chunks.json`, below): the list
    comes from the model's own place, its SHA-256 is the model's name at the broker, and every piece is held to it. A server that gives a wrong byte is asked no
    more, one that fails three times neither, and the start's `Read` line says how much came from servers.
  - by the address of one server, with no broker: `glyd serve http://HOST:PORT/v1/glyd/weights --load-mode stream`. That server is then the model's own place, its
    word is taken for the files, and with it gone the load stops.

  All of them are given one key, `GLYD_WEIGHTS_KEY` in the environment, of 16 characters or more, made once by `openssl rand -hex 32`: a shorter one could be found by trying, and is
  refused at the start. The route takes that key and not the server's API key, and a server or a broker on an address that other computers reach is refused without it. The key itself
  is sent to nobody. Who asks proves it for that one request and that one address, and the server or the broker proves it back in its answer, with the SHA-256 of the answer's bytes: what
  comes is held to that before anything is made of it, and nothing is taken from one that does not prove the key. (The pieces of more than 1 MiB of a model that has a list of them are
  held to the list, which came so itself.) That is the same with and without TLS.

  A server gives its files to one that asks for it at an address of its own, and a broker answers so: the address its connection has, or those of `--weights-address`, with commas between
  them. Where others reach it through a mapped port, a load balancer or a name that stands for another address, say that address there; it is refused otherwise (421), in words that say
  the flag and its value. (The Helm chart says the Service's names. Several servers may stand behind one address.) Over plain `http` the weights can still be read on the way: use a
  private network, or TLS on the servers (`--tls-cert`). `glyd broker` has no TLS of its own: where it is to be reached so, it stands behind a front that ends it, with that
  front's address in the broker's `--weights-address`.

  Glyd before 0.50.0 sent the key itself. Update the broker and the servers first, and the computers that read last: a server and a broker of 0.50.0 serve an older reader and
  name it once in their log, and the version after 0.50.0 refuses it; a new reader sends nothing to an older server or broker, says that it is older, and reads the model from its own
  place. An older server that was given by its address is that place, and the load stops. The bytes go from the GPU through the two computers' memory
  and the network between them. Not with `--with` (two models).
- `--keep-weights MINUTES` (`glyd serve`, 1 to 1440) keeps the model's packed weights on the GPU when the server ends, so that one started again with the same
  model and level uses them where they are and reads only the rest. A small process of this program holds them, one a GPU and an account, started by the first
  server that asks; every server started with the flag attaches to it, two at once share one copy, and with no server for MINUTES it ends and the memory is
  free. The start says how much was there already. `glyd keeper` says what is kept and who uses it, `glyd keeper stop` lets it go.
  - What it keeps are the packed matrices and the stacks of packed experts, on every GPU of the plan. Small tensors, FP8 matrices as released, the hummingbird level,
    layers and experts in the computer's memory and a draft model are loaded as ever.
  - It holds one model at one level. Another model, another level, a changed file or another build of glyd starts it over, and while a server uses what it
    holds, one that asks for another model is refused. A model streamed from a web server or a bucket is kept only with a list of its pieces (`glyd.chunks.json`).
  - Linux and NVIDIA GPUs alone: the driver shares the memory between two processes of one account there. The keeper takes a few hundred megabytes of each GPU for its own
    context, which the plan counts. It lives as long as what it was started in: a container's ends with the container, and a systemd unit's with the unit
    unless that says `KillMode=process`. Do not end it by force while a server runs: the server's weights are its memory.
  - Sleep level 2 is refused with it (the weights are not the server's to give back). Not with `--with`.
- `glyd fit` says what each mode leaves: the bytes the driver pins, the bytes `lock` locks, and what stays in the page cache (`fit --json`'s `load`:
  `pinned_bytes`, `locked_bytes`, `lockable_bytes`, `page_cache_bytes`, `lock_limit_bytes`). Two numbers, and they do not overlap: `pinned_bytes` is the
  host tier's experts and dense layers, which the driver page-locks in every mode; `locked_bytes` is what the mode `lock` locks (`lockable_bytes`, the files
  mapped for the host's reads), and 0 under every other mode. `/v1/glyd/info` has the same two names and says what the load did (`load`, below).

## The key and the address checks

- With a key, every path under `/v1` (and `/tokenize`, `/detokenize` and `/apply-template`, the token endpoints under other servers' names, `/props`, `/v1/glyd/info`'s other names, and `/invocations`, `/load`, `/health_generate`, `/tokenizer_info`, `/chat_tokenize`, `/abort_request`, `/parse_function_call` and `/separate_reasoning`) needs `Authorization: Bearer KEY` (the scheme in any case), else
  `401` (`{"error": {"message": ..., "type": "authentication_error", "param": null, "code": "invalid_api_key"}}`, with `WWW-Authenticate: Bearer`). `/`, `/health`, `/ready`, `/version`, `/stats`, `/ping` and KServe's `/v2`, `/v2/health/live` and `/v2/health/ready` are open; `/metrics` needs the key. The key is compared as SHA-256 digests in constant time.
- On this computer's own address (the default, and a loopback `--host`): a Host that is not localhost, 127.0.0.1, [::1], a container's name for this computer (`host.docker.internal`, `gateway.docker.internal`, `kubernetes.docker.internal`, `host.containers.internal`, `host.lima.internal`, `host.minikube.internal`) or a name in `--allowed-hosts` is 421. On every address an Origin that is not the server's own (`http://` and the Host, `https://` and the Host where the server serves TLS; `https://` too where the server is open to the network, for a proxy that ends TLS) or one in `--allowed-origins` is 403 (a CORS preflight too). A program that sends no Origin (curl, the OpenAI libraries) is answered.
- Limits: a body of 16 MiB (413; `--max-body-bytes N` sets another), an embedding, rerank, score or classify request of 2,048 inputs and 300,000 of their tokens (413; `--max-client-batch-size N` and `--max-client-batch-tokens N`: OpenAI's embeddings API's bounds; TGI's server takes 4 prompts a request by default) and an answer of such a request of 128 MiB, estimated before it runs with every vector at its longest (413; `--max-client-answer-bytes N`), what it holds counted in its address's share of request bodies until it is written or its client is gone (429 past the share; a client that reads nothing holds it until the write time, 60 s, ends), a header block of 64 KiB or 256 headers (431), 50,000 open connections and 8,192 requests in flight (503; `--max-in-flight N` sets another), the request line and headers within 30 s and the body within 120 s (408), a write to a client that reads nothing 60 s. The operator's bounds of the queue and of concurrent requests are in Limits, below.

## TLS on the listener

```bash
glyd serve MODEL --host 0.0.0.0 --tls-cert server.pem --tls-key server-key.pem                                 # HTTPS
glyd serve MODEL --host 0.0.0.0 --tls-cert server.pem --tls-key server-key.pem --tls-client-ca clients-ca.pem    # and a client certificate required
```

- `--tls-cert FILE` (the server's certificate first, then its chain, PEM) and `--tls-key FILE` (its private key, PEM: PKCS#8, PKCS#1 or SEC1) serve HTTPS on the
  server's port, TLS 1.2 and 1.3 (rustls), HTTP/1.1. Every route is on that one listener, `/health`, `/ready` and `/metrics` with the API; the key and the checks of the
  Host and the Origin are as above. `--ollama-port` serves TLS too. A plain request to the port is not answered (its bytes are not a TLS handshake).
- `--tls-client-ca FILE` (the authorities, PEM) checks the clients' certificates, with `--tls-client-auth`: `required` (the default with an authority) refuses a
  client at the handshake unless it shows a certificate one of them signed; `optional` serves a client that shows none and checks one that is shown; `off` asks
  for none. A client refused is told by TLS's alert (`certificate required`, `unknown ca`); with `--access-log` the server says it on the standard error.
- What is checked at the start, and the server does not start where one fails, in words that name the file: both files read, a certificate and a key in them, the
  key the certificate's, the certificate valid now (`the certificate expired at 2026-01-02 00:00:00 UTC: renew it`, `not valid until ...`), an authority in the
  client CA file. The name in the certificate is the clients' to check.
- A renewed certificate is loaded without a restart: on SIGHUP (Unix), and when what the files hold changes (looked at every 2 seconds; a Kubernetes secret
  swapped by its link is seen). Connections that come after get the new one; open connections, and the replies they stream, keep the one they began with.
  Files that do not load (a certificate written and its key not yet, an expired one) leave the certificate in use, and the server says why on the standard error;
  they are tried again when they change. The client CA file is read again with them.
- Slow and stalled handshakes: a handshake has 10 s in all (the first byte too); then a request's head has 30 s in all and its body 120 s, each the whole and
  not each read, over TLS as in plain; a kept-alive connection waits 60 s for its next request. At most 32 handshakes are in flight from one address
  (`--tls-handshakes-per-address N`): a connection past it is let go before its handshake, while other addresses are served. Clients behind one NAT make
  their handshakes in a round trip each, far fewer than 32 at once; behind a proxy or load balancer that passes TLS through (every client one address),
  give it more, or 0 for no bound of an address's. At most 1,024 handshakes are in flight in all: at that bound the oldest in flight (a stalled one: an honest
  handshake takes a round trip or two) is let go for the newcomer, so many addresses that stall theirs cannot keep a new client out.
- The flags have environment forms (`GLYD_TLS_CERT`, ...) and config-file keys in `[global]` (`tls_cert`, ...; a path that is not absolute is from the file's
  own directory). The key file is a secret: keep it readable by the account that runs the server only.
- `glyd service` takes the same flags ([its page](service.md)); the model servers it starts listen on loopback without TLS.
- `glyd connect --tls-ca FILE` looks for the server over HTTPS, trusting the authorities in FILE alone and checking the certificate for the address asked
  (`--host`, 127.0.0.1 by default: the certificate must hold it); its lines then say `https://`, and `SSL_CERT_FILE` (curl: `--cacert`) names FILE. Without it a
  server with `--tls-cert` is not found (a plain request is not answered), and it says so.

## A Unix socket

```bash
glyd serve MODEL --uds ~/.glyd/glyd.sock                          # the API on a socket, on no port
curl --unix-socket ~/.glyd/glyd.sock http://localhost/v1/models   # a client speaks HTTP over it, with any host name that is localhost's
```

For programs on this computer that are the account's own (a gateway or a sidecar beside the server, a script): nothing else can reach it, and no port is taken.
`--uds PATH` (`GLYD_UDS`; Linux and macOS: on Windows it is refused in words) serves the socket in place of a port; `--host`, `--port` and `--ollama-port` are not
used (a line says so where one is given), and `--with` and TLS are refused, before the model loads.

- The socket is the owner's alone from the first moment it exists at its path, and the process's umask is never changed (a folder or a file another thread makes
  keeps the mode its umask gives). The socket is made inside a fresh folder of mode 0700 in its own folder, which only the account can enter; it is bound there, given
  mode 0600 and checked (a socket, the account's, 0600), and then given its name by a hard link, which takes a name that is not there and never replaces one that is; the
  private name and folder are taken away. A start that was killed in that moment can leave its private folder (`.g` and 8 hex digits, empty, mode 0700) beside the
  socket: a later start takes away such folders of the account's that are over a minute old and empty, or hold only their socket that nobody answers on
  (taken away first, as a stale socket at the path is), following no link and touching nothing else. A file
  system that takes no hard link to a socket is refused in words. Each connection's account is checked to be the
  server's (or root's) beside the mode.
- Its folder is resolved first (links followed, once) and the socket is made at the resolved path. That folder and every folder above it up to `/` must be the
  account's own or root's, and none may be writable by the group or others unless it has the sticky bit and is above the socket's own folder (as `/tmp`, where the
  entry below must be the account's or root's). The socket's own folder is the account's alone, sticky or not: a socket is made in a folder of one's own in `/tmp`
  (`mkdir -m 700 /tmp/glyd-$USER`), not in `/tmp`. Another account that owns or can write a folder of the chain could rename the folder, or put a socket of its own in the
  socket's place, and a client would send its API key there. The start is refused in words that name the folder and why, and say what to do (`mkdir -m 700 ~/.glyd`;
  `chmod go-w FOLDER`). The chain is looked at before anything is asked of what is in the folder, again right before the socket is made, and after, where it must be
  the same folder.
- What is at the path first is looked at without following a link. Nothing: the socket is made. A socket of the account's own that nobody answers on (what a server that was
  killed leaves) is replaced. A socket somebody answers on is a server that runs, and this one does not start. Anything else (a file, a link, a folder, another account's
  socket) is refused in words and left as it was: the server never removes it. The path may be at most as long as the system's socket address holds (107 bytes on Linux, 103
  on macOS).
- The socket is taken away when the server ends (its exit, SIGTERM's drain, Ctrl-C, the terminal closing), and only the node this server made (its device and inode, a
  socket). A server killed outright leaves it; the next start replaces it.
- The API is as on a port: the key (`GLYD_API_KEY`) guards `/v1`, `/api` and `/metrics`, the Host and Origin checks are those of this computer's own address, and the bounds
  of the process hold (connections, bodies, requests in flight, the queue, a platform route's bytes). Every connection of the socket is one client in the shares of one
  client: it holds at most `--max-connections-per-address` connections and `--max-body-bytes-per-address` bytes of bodies, as one address does, so a program that opens
  many cannot take every place from the port's clients.
- A request on the socket comes from no address, so the requests that manage the server (`POST /abort_request` with no id, the KV, self-benchmark and adapter routes,
  `/api/create` and `/api/copy`), which are taken from this computer's own address with the account's secret, are refused on it (403, in words), the secret or not.
  Use the server's port for them (`glyd stop` and the service do).
- A server on a socket has no port: Programs that find a server by its port (`glyd connect`, `glyd kv`, the service's models) do not find it. It is stopped by its signal (SIGTERM drains it
  as on a port, Ctrl-C ends it) and has no management routes; to manage it, serve on a port.

## Operations: metrics, readiness and drain

`GET /metrics` (guarded by the key where there is one: Prometheus takes `authorization: {credentials: ...}` in its scrape config; `--metrics-no-auth` answers it without the key, for a router that sends none, as llm-d's) answers, from the first request on, the
figures below. They are the operator's: some of them count what was found in the cache, whatever callers are told of it, so do not leave this route open to a server's users.

| metric | kind | what |
|---|---|---|
| `glyd_requests_total{api}` | counter | requests taken for `chat_completions`, `completions`, `messages`, `responses`, `ollama` |
| `glyd_requests_refused_total{code,reason}` | counter | requests refused before any work, by status and why: `key` (401), `origin` (403), `secret` (403: a management request without the account's secret), `host` (421), `timeout` (408), `body_size` (413), `header_size` (431), `malformed` (400), and the 503s by their limit: `draining`, `in_flight` (8,192 requests, or `--max-in-flight`), `connections` (the listener's bound: 50,000, or fewer where the open-file limit is lower), `address` (one address's share of the connections, `--max-connections-per-address`), `bodies` (the bodies' 1 GiB), `address_bodies` (one address's share of the bodies, `--max-body-bytes-per-address`), `threads` (no thread to answer on), `queue_full` (`--max-queued-requests`), `queued_tokens` (`--max-queued-tokens`, `--first-token-target`), `kv_floor` (`--kv-free-floor`); `concurrency` (429: `--max-concurrent-requests`); and the sequences an operator's bound ended, 503: `waiting_timeout`, `running_timeout` (a request of `n` choices counts each); and those GPU memory another program took ended, 503: `gpu_memory` (The scheduler) |
| `glyd_requests_in_flight` | gauge | requests taken and not yet answered to their end |
| `glyd_caller_lines_total{outcome}` | counter | `glyd service`'s signed `X-Glyd-Caller` lines this server was sent: `read` (the request counted as that caller's) or `not_read` (counted as its own address's) |
| `glyd_client_addresses` | gauge | client addresses that hold a connection now, each with its own share; through `glyd service` each caller is one |
| `glyd_prompt_tokens_total`, `glyd_prefix_cache_hit_tokens_total`, `glyd_generated_tokens_total` | counter | prompt tokens run or found in the prefix cache, those found, tokens written |
| `glyd_prefix_cache_window_lost_total`, `glyd_prefix_cache_window_lost_tokens_total` | counter | models with sliding-window layers: the sequences that found less of their start than the full-attention layers still held, because a sliding-window layer no longer had the window there, and the prompt tokens run again for it (0 on other models) |
| `glyd_sequences_finished_total{reason}` | counter | `stop`, `length`, `stopped` (the client left or cancelled), `error` |
| `glyd_time_to_first_token_seconds` | histogram | from the sequence reaching the scheduler to its first token (the queue and the prompt included) |
| `glyd_time_per_output_token_seconds` | histogram | between two tokens of one reply |
| `glyd_request_duration_seconds` | histogram | a sequence from the scheduler to its end |
| `glyd_queue_depth`, `glyd_sequences_running` | gauge | sequences waiting for room, sequences running |
| `glyd_queue_prompt_tokens` | gauge | prompt tokens still to run before their first tokens, of the sequences waiting and of those whose prompt is being read (a start the prefix cache holds is counted until it is found, as vLLM's admission counts it): what a router compares engines by |
| `glyd_queue_prefill_seconds` | gauge | an estimate of the time those tokens take: `glyd_queue_prompt_tokens` at the rate the server's prompt passes have run at (there once a prompt has run) |
| `glyd_queue_uncached_prompt_tokens` | gauge | `glyd_queue_prompt_tokens` less what the prefix cache holds of the waiting prompts, as the scheduler last looked (as each came, and with a cache-aware `--admission-order` as it last ranked them): the prompt work that waits, which a router and the planner read |
| `glyd_batch_tokens` | gauge | the tokens the running sequences hold in the KV cache now: their prompts and replies so far |
| `glyd_sequences_admitted_total{priority,key}`, `glyd_queue_depth_by_class{priority,key}` | counter, gauge | sequences let in to run, and those waiting, by their request's priority (`0` unless served by priority; the first 16 values seen, then `other`) and key (`--key-policy`'s label of its key, `other` for one it does not name, `none` for a request with no key) |
| `glyd_key_tokens_total{key}` | counter | with `--key-policy`: what each key's requests cost in the fairness among keys, their prompt tokens not found in the cache and their tokens made (The scheduler) |
| `glyd_sequences_preempted_total`, `glyd_sequences_swapped_total`, `glyd_sequences_swap_no_room_total` | counter | sequences sent back to wait for room (their tokens run again, or their cache swapped to the host), of them the swapped ones, and those whose swap would have been quicker than running their tokens again, but for which the computer's memory for swaps had no room (`/stats`' `preemptions`, `swapped` and `swap_no_room`) |
| `glyd_sequences_sent_back_total{reason}` | counter | the same sequences sent back by why: `room` (the KV cache ran out), `priority` (a request of a higher priority, `--priority-scheduling-preemption-threshold`), `memory` (another program took the GPU's memory, or the KV cache was made smaller for it), `taken_back` (12-bit pages a step could not store exactly); they add up to `glyd_sequences_preempted_total` (`/stats`' `sent_back`) |
| `glyd_request_queue_time_seconds`, `glyd_request_prefill_time_seconds`, `glyd_request_decode_time_seconds`, `glyd_request_inference_time_seconds` | histogram | a sequence's time by phase, as vLLM names them: waiting before it was first let in to run, from then to its first token, from its first token to its end, and from being let in to its end (observed as it ends) |
| `glyd_step_duration_seconds` | histogram | each scheduler step (one model pass of rows that decode and prompt chunks), from its launch to its results read; its `_count` is the steps |
| `glyd_iteration_tokens_total` | histogram | each step's tokens: its prompt tokens and its rows that decode (vLLM's name) |
| `glyd_step_prefill_tokens_total`, `glyd_step_decode_rows_total`, `glyd_step_decode_kv_tokens_total` | counter | over the steps: the prompt tokens run, the rows that decode (a token of a sequence each; a row and its drafts are one row), and the tokens in the KV cache those rows read (each row's sequence's length at its step) |
| `glyd_draft_rounds_total`, `glyd_draft_tokens_total`, `glyd_draft_tokens_kept_total` | counter | speculative decoding: the rows that decode with drafts, the tokens drafted, and those the model kept (`/stats`' `drafts`) |
| `glyd_kv_cache_bytes`, `glyd_kv_cache_planned_bytes`, `glyd_expert_cache_bytes`, `glyd_expert_cache_planned_bytes` | gauge | the KV cache's pools now and as planned (smaller while another program wants the GPU's memory), the expert cache's places on the GPU now and as loaded (where a model has them) |
| `glyd_sequences_most`, `glyd_capacity_sequences{tokens}` | gauge | the sequences the scheduler runs at once at most, and how many more sequences of `tokens` tokens fit now (Capacity, below) |
| `glyd_kv_cache_pages`, `glyd_kv_cache_pages_used`, `glyd_kv_cache_usage_ratio` | gauge | the KV cache's pages (for a model whose sequences are slots, its slots) |
| `glyd_cache_config_info{block_size,num_gpu_blocks}`, `glyd_kv_offload_config_info{cpu_kv_cache_size_tokens}` | gauge (1) | for a router's endpoint picker (the Gateway API inference extension's model-server protocol, llm-d): a KV block's tokens and the blocks the whole cache holds (a model whose sequences are slots: its slots' together), and the host tier's room in tokens, as labels, in the shape of vLLM's `vllm:cache_config_info` and `vllm:kv_offload_config_info`. With `glyd_queue_depth` (queued), `glyd_sequences_running` (running) and `glyd_kv_cache_usage_ratio` (0 to 1) they are the protocol's attributes |
| `glyd_kv_host_limit_bytes`, `glyd_kv_host_bytes`, `glyd_kv_host_blocks` | gauge | the host tier of KV pages: its bound, the bytes and blocks it holds (where it is on: The host tier of KV pages, below) |
| `glyd_kv_host_blocks_stored_total`, `glyd_kv_host_blocks_returned_total`, `glyd_kv_host_evictions_total` | counter | blocks kept on the host as they left the GPU, copied back for a prompt, and let go for room |
| `glyd_kv_host_stored_bytes_total`, `glyd_kv_host_blocks_unread_total` | counter | the bytes copied to the host tier, and the blocks it let go for room that no prompt had back |
| `glyd_responses_stored`, `glyd_responses_stored_bytes`, `glyd_responses_background` | gauge | the Responses API's store (where it keeps any: /v1/responses, below): the responses it keeps, the bytes it holds (theirs and those of the ones running in the background), and those running in the background |
| `glyd_responses_evicted_total{why}` | counter | stored responses let go by a bound: `idle` (`--responses-store-ttl`), `room` (`--responses-store`, `--responses-store-bytes`) |
| `glyd_gpu_memory_used_bytes{gpu}`, `glyd_gpu_memory_total_bytes{gpu}` | gauge | the computer's GPU memory by `nvidia-smi` (read at most every 5 s; left out where there is none) |
| `glyd_ready`, `glyd_draining`, `glyd_uptime_seconds`, `glyd_build_info{version,model}` | gauge | the server's own state |
| `glyd_step_seconds`, `glyd_watchdog_bound_seconds` | gauge | how long the scheduler's round in flight has run (0: none runs), and the step watchdog's bound past which the server ends (0: off) |
| `glyd_stage_step_seconds` | gauge | a model split across GPUs: how long each stage's step in flight has run (0: none runs), by `stage`, `device` and `layers`; watched against the same bound |
| `glyd_grammar_compiles_total{outcome}`, `glyd_grammar_cache_hits_total` | counter | grammars of replies compiled (`compiled`, `failed`), and those found in the cache and not compiled again (from the first grammar on) |

`glyd service` answers `/ready` and `/metrics` with its own state (`glyd_service_models_loaded`, requests, refusals, in flight); a model's tokens and latencies are on that model's own `glyd serve`.

The step watchdog: a round of the scheduler (a step of the model, or an embedding run between steps) that runs past `--watchdog-timeout SECS` means the
engine is stuck (a kernel that does not return, a GPU that hangs), which `/health` cannot see. The server then says so (`/ready` 503 `{"status":"stuck"}`,
`/health_generate` 503 with how long the step ran, `/v1/glyd/info` failed), writes the crash record (`glyd doctor --report` includes it), and exits 5 half a second
later, for its supervisor to start it again (`glyd service` starts the model again at its next request, as after a lost GPU, exit 4). That is all it does:
it sends nothing anywhere and touches no file but the crash record. The bound where none is given is 300 s (SGLang's), or twenty times the predicted time of
the longest pass one round may hold where that is longer: the context's tokens at the rate this model's prompts run here (the server's own passes once they
have read 2,048 tokens, else the plan's kept runs on this GPU, else an assumed 20 tokens a second), sized again as the rate is learnt; `--watchdog-timeout 0`
turns it off. No request a healthy server takes can make a round pass it: a scheduler's round reads at most a prompt chunk, an embedding request's inputs are
each a round of their own (and at most `--max-client-batch-size` of them, 2,048, and `--max-client-batch-tokens` tokens, 300,000, in one request), and
neither a chunk nor an input is longer than the context. The timer runs only around the scheduler's rounds, which begin after the load and the graphs its
start captures: neither is timed. A model split across GPUs in one process (`--split`) runs each stage on a thread of its own, and each stage's step is
timed there too, against the same bound: the watchdog fires on whichever stage's step passes it, its words and the crash record name that stage (`stage 2 of 4
(GPU 1, layers 12..24) has run its step 312 s and has not ended it`), and `/metrics` has each stage's step as `glyd_stage_step_seconds{stage,device,layers}`.
A stage's load is not timed. A model's ranges served by processes of their own under `glyd cluster` are watched by their stage's daemon: each engine call of a
request is bounded (75 s), and an engine silent past it is ended and started again. Not run yet: an hour of long prompts on a large node with no watchdog
exit, and a stage stuck on a machine with several GPUs (the stage timers are held by the tests on the made-up model).

Steps. Each step of the scheduler is one model pass: the rows that decode (a token of a sequence each) and the prompt chunks that run with them. Its
figures are what a fleet planner fits a model of a step's time to (Dynamo's planner reads the same of each step: its time, its prompt tokens and the
KV tokens its rows read), and they add up, over a run, to the requests' own: the steps' prompt tokens to the prompt tokens run (`glyd_prompt_tokens_total`
less what the cache held; a sequence sent back and run again from its tokens runs them again), their rows and the drafts kept to the tokens written less each
sequence's first (its prompt's pass writes it). They are atomics added to as a step lands, with no lock on the step. `/stats` has them as `step`: `count`, `ms` (their time
in all), `prefill_tokens`, `decode_rows`, `decode_kv_tokens`, and `last`, the last step's own (`ms`, `prefill_tokens`, `decode_rows`, `decode_kv_tokens`,
and the sequences `queued` and their `queued_uncached_tokens` as it ended); `sent_back` by why; and `drafts`: the `rounds` of speculative decoding (a row
that decodes with drafts), the `tokens` drafted and those `kept`.

Capacity. `GET /v1/glyd/status` (with the key) has `capacity`, how many more sequences fit now, as the scheduler's last round left it (said once the
server has set its scheduler to work, before any request):

```json
{"sequences_most": 8, "running": 3, "waiting": 0,
 "by_length": [{"tokens": 32768, "more_sequences": 1}, {"tokens": 8192, "more_sequences": 5}, {"tokens": 2048, "more_sequences": 5}],
 "kv_cache": {"bytes": 2147483648, "planned_bytes": 2147483648}, "expert_cache": null}
```

`by_length` is for the longest sequence one holds (`limits.context_tokens`, or less where the GPU's memory holds less for one), then 32,768, 8,192
and 2,048 tokens below it: the more sequences of that many tokens, prompt and reply, that the KV cache holds beside the running ones (the blocks free, kept
by name and held by no sequence, or held only by a finished sequence kept for a next turn, which gives them up when room is wanted; in every group of the
cache, a sliding window's group for its window and a chunk) and the scheduler's places allow (`--users` less those running). Waiting sequences take that
room first. A sliding window's count is a floor, never more than can run. `/metrics` says the
same as `glyd_capacity_sequences{tokens}`.

`capacity.profile` is what a step costs on this server and model, fitted from its own steps (Dynamo's planner fits a forward pass's time to its load the
same way), for a planner that sizes a fleet (`glyd fit --fleet --measured NAME=http://HOST:PORT` reads it) or a token-level front end (#260):

```json
"profile": {"decode_steps": 812, "decode_step_ms": {"base": 9.8, "per_row": 0.41, "per_1k_kv_tokens": 0.07},
            "prefill_steps": 64, "prefill_tokens_per_second": 5210.4,
            "decode": [{"rows": 1, "context": 32768, "step_ms": 12.5, "tokens_per_second": 80.0},
                       {"rows": 8, "context": 32768, "step_ms": 31.4, "tokens_per_second": 254.8}, ...]}
```

- A step that only decodes takes about `base + per_row × rows + per_1k_kv_tokens × (the KV tokens its rows read, in thousands)` ms: least squares over
  the steps that only decoded (`decode_steps`, each step's weight decaying by 1/4,096 a step, so it follows about the last 4,096). Where the rows have not
  varied (one user), their cost is in `base`; a term fitted below zero is taken as zero.
- `prefill_tokens_per_second`: the prompt tokens of the steps that ran some (`prefill_steps`) over those steps' time less what their decode rows took by
  the fit; null before 8 such steps.
- `decode`: a decode step's time and tokens a second for one row and for the most rows at once (`sequences_most`), at each length of `by_length`
  (every row that long): what the fit predicts, not a measurement of that load.
- Null before 8 steps that only decode. It is this server's own record: a server that has served nothing has none until the self-benchmark below runs.
- `POST /v1/glyd/capacity/benchmark` (`{}`, or `{"force": true}`) fills it before users' requests come: rounds of made-up sequences through the
  scheduler as any request's run (one sequence, then as many as it runs at once, each at a prompt of 256 tokens and of up to 4,096, at most half the
  context, each writing 32 tokens; each round 120 s at most), answered as `{"rounds": [{"rows", "prompt_tokens", "tokens", "ended", "seconds"}], "profile"}`.
  It is the account's own, as the KV files' routes are (this computer's own address, the account's secret in `X-Glyd-Auth`; else 403). Refused (409)
  while users' sequences run or wait, unless `force`, and while another runs. Its prompts are random tokens in a cache scope of their own: they find
  nothing in the cache and leave nothing a request finds. Not here yet: the token-level API's registration with capacity (#260).

SIGTERM drains: with `--drain-delay SECS` (0 by default; Dynamo's front end waits 5 s), `/ready` first answers `503 draining` for SECS while every request is still served, so that a load balancer that polls it stops sending before any request is refused (a Kubernetes chart's preStop wait does the same before the kubelet's SIGTERM). Then the server stops taking requests (every new one for an API is `503` with `Retry-After: 1`; `/health`, the model list and `/metrics` still answer), lets the requests in flight end, and exits 0 when the last has ended, or 1 when `--drain-timeout SECS` (default 30) passes with some still running (they end with the process). From the delay on, every answer says `Connection: close`, and when the drain begins the kept connections that wait for their next request are closed (as Go's `Server.Shutdown` closes idle ones): a client opens its next connection to a ready replica instead of meeting 503 on one it kept. A second SIGTERM exits at once (143). Ctrl-C is not a drain. `glyd service` drains the same way and then unloads its models. Not done yet: the experts' cache usage.

Traces: with `OTEL_EXPORTER_OTLP_ENDPOINT` (a base URL; `/v1/traces` is added) or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (the whole URL) set, every sequence sends a span `glyd.request` (attributes `gen_ai.request.model`, `glyd.prompt_tokens`, `glyd.generated_tokens`, `glyd.finish_reason`; status error where it ended in an error) with the children `glyd.queue` (waiting for room), `glyd.prefill` (the prompt, to the first token) and `glyd.decode` (first token to the end), as OTLP over HTTP with JSON, batched by a thread of their own (up to 100 spans or a second). `OTEL_EXPORTER_OTLP_HEADERS` (`k=v,k2=v2`) carries a collector's key, `OTEL_SERVICE_NAME` (default `glyd`) names the service, `OTEL_SDK_DISABLED=true` turns it off. Off with no endpoint: nothing is sent. A collector that is down is said on stderr at most every 30 s, the spans are dropped and counted (`glyd_trace_spans_dropped_total`, `glyd_trace_spans_exported_total`), and no request is slowed. Only `http/json` is sent (the protocol variable is read and said where it asks for another). A request that carries W3C's `traceparent` header (`00-TRACE-SPAN-FLAGS`, lower-case hexadecimal, the ids not all zeros) has its sequences' spans in that trace, its `glyd.request` span the child of the caller's span, so a gateway's trace goes on into the engine; a header that is not well formed is not taken, and the request is a trace of its own. Its `tracestate` (W3C's rules: up to 32 `key=value` members, 512 characters) is the spans' `traceState`; one that breaks the rules, or comes without a `traceparent`, is not passed on. `glyd.request` carries the request's id as `gen_ai.request.id` (vLLM's attribute): the id its answer's `X-Request-Id` and its access line say. `glyd service` passes `traceparent` and `tracestate` to the model's server as the client sent them. (A context shift's re-read sequence, Ollama's `shift`, is not under it.)

Every answer says its request's id in `X-Request-Id`: the client's own where its request sent one of 1 to 128 ASCII letters, digits and `-_.:` (another is not echoed: a line break or a quote could forge a header or a log line), else the server's number for the request (a reply's `id` is not it: see Requests by id). A request refused before it reached the routes (408, 413, 431, 503 for too many connections or bodies) carries one too. `glyd service` gives the model's server the same id (the client's, else its own `svc-` and 32 random hexadecimal digits, which no other caller can guess: the model's server names the reply after it), which that server echoes, and every answer of the service's own carries it.

`--access-log` (`GLYD_ACCESS_LOG=1`, `access_log = true` in the config file's `[global]`) writes a line on the standard error for each request, when its answer ends: `glyd: access 127.0.0.1 "POST /v1/chat/completions" 200 1.523s id=17 tokens=412/96` (the address it came from, the method and the path without the query, the status, `-` where the client went before the answer began, the time from the request read to its answer's end, the id, and the tokens: the prompt's and the generated, its sequences' together, `-` where it ran none). A request refused before it is read whole (408, 413, 431) has a line too, `-` for what of it was not read. No query, header or body is written: no prompt text, no reply text, no key.

`--enable-log-requests` and `--enable-log-outputs` (vLLM's flags; `enable_log_requests = true` ... in `[global]`) write the request's body (`glyd: request id=17 "POST /v1/chat/completions" body: "..."`, when it is read) and the answer's body (`glyd: output id=17 200 body: "..."`, when it ends; a stream's chunked coding taken off, its events as sent), each its first `--max-log-len N` characters (2,048), with what could break a line escaped. These lines hold the users' text: prompts, messages, files they paste, replies. They are off by default; turn them on only where the log is kept as such text must be. A body that came compressed is said by its coding and size alone. No header is written by any of them: an API key, an `Authorization`, a cookie never reach a log.

## Connections

The connections are tasks of an async front end (tokio; `glyd-engine/src/server/frontend.rs`), not threads: up to 50,000 are open at once (`MAX_OPEN`), or fewer where the process's open-file limit is lower, and a connection that waits for its request, for its reply or for a slow client to read costs a task. What the client sends is read within bounds (the head within 30 s of the first byte, in 64 KiB and 256 headers; the body within 120 s; an answer's write within 60 s), and a connection that sends nothing is answered 408 and closed by its time. A client that sends `Connection: keep-alive` and gets an answer with a `Content-Length` keeps the connection for its next request (60 s idle); an answer that streams (server-sent events, Ollama's lines) ends its connection, and a client that sends no word of it is answered and closed, as before. What a client sends while it is answered is held to 64 KiB (past it the connection is let go); the bodies of requests share 1 GiB; there are at most 50,000 open connections and 8,192 requests in flight, and the next is answered 503 with `Retry-After`.

Each client address has a share of what the server holds, so that one cannot take it from the rest (src/server/conns.rs):

| Bound | Default | Past it |
|---|---|---|
| connections open at once, every listener of the process together | the process's open-file limit less 256 it keeps for itself, at most 50,000. At the start the soft limit is raised to the hard one where the system lets it (on macOS to at most 10,240), and the start says the number and where it comes from (`glyd: connections: up to N at once (from the open-file limit, raised from 1024 to 524288), ...`) | the kept connection that has waited longest for its next request is told to give way, and the new one waits for its place, at most 1 s; the connection told keeps its place until it has closed (so the sockets open never pass the bound) and is closed by the listener 1 s after the word whatever it is doing; where none waits, or none closes in time, 503 `connections` |
| connections of one address (`--max-connections-per-address N`) | a quarter of the connections, at least 16 | 503 `address` at once, while other addresses are served |
| bytes of request bodies one address holds while they are read (`--max-body-bytes-per-address N`) | 256 MiB of the 1 GiB | 503 `address_bodies`, the rest of the budget left to other addresses |
| a kept connection's wait for its next request | 60 s | closed |
| one client address (`--ipv6-share-prefix BITS`) | an IPv4 address; an IPv6 /64 (one IPv6 client is normally given a whole /64); an IPv4 address mapped into IPv6 (`::ffff:a.b.c.d`) is its IPv4 address. The TLS handshakes' share counts addresses the same way | 56 or 48 counts a site as one client |

Through `glyd service`, each caller has its own share at the model's server, not one for all: the service sends each request on from this computer's own address with a line `X-Glyd-Caller: ADDRESS KEY TIME MAC`, the caller's address as the service saw it (an IPv6 one by its prefix, as above), the key it matched (a digest, `-` for none), and the MAC of this account's service secret over them, the model's port and the request's id. The model's server reads that line only from this computer's own address and only with a good MAC from the last minute whose key is the request's own; then the request's connection, its body's bytes, its media decoding, a platform request's bytes and a background response's places count in that caller's share, and the access line says that caller's address. Any other such line (from another address, without the secret, for another request or port, stale, or sent twice) is not read and the request counts as its own address's, as before: a program on this computer that reaches the model's server directly is one client, 127.0.0.1. The MAC's key is derived from the secret (an HMAC of a fixed label), not the secret itself. Both the service and the model's server refuse (400) a request whose request line or a header holds a CR, LF or NUL, or whose header line is folded onto the last; the model's server also refuses a head line that does not end in CRLF, so no header can be slipped past the service inside another's value. The service drops any `X-Glyd-Caller` line its own clients send before adding its own, and its own listener holds each address to its share of its connections first. The secret is never sent, and no log line or metric label holds the line.

What Glyd Code asks is in a cache scope of its own: its door sends each request on with a line `X-Glyd-Scope: SCOPE.TIME.MAC`, the scope made of this account's secret, and the MAC of that secret (under a
key of its own) over the scope, the server's port, the method, the path, the body's length and the time, good for a minute. The body goes on as it was sent. The service reads the line and signs again for
the model's port; such a line from anywhere else is dropped there, and one that proves nothing, or that came twice, makes a request as any other. A `cache_salt` in the body is a part of that scope.

Behind a proxy or load balancer that is every client's one address (a reverse proxy on the same computer is 127.0.0.1), give `--max-connections-per-address 0 --max-body-bytes-per-address 0`: no share, the proxy's own limits stand for its clients. A request to a route that needs the key, without it, is answered 401 before its body is read, and one with another Host or Origin is refused before its body too: neither holds any of the budget. A body comes with a `Content-Length` or in chunks (`Transfer-Encoding: chunked`, as Envoy and the inference gateways built on it send one); a request with a repeated or non-numeric `Content-Length`, with both, with another `Transfer-Encoding`, or whose chunks are not as RFC 9112 writes them is refused 400. A client that disconnects while its reply is being made ends the sequence: the engine does not go on generating for nobody. A client that reads slowly holds back the thread that writes its answer (a pipe of 64 chunks sits between them), not memory.

What a request holds in memory, and the whole-server bound. A request's body is counted as it arrives, in its address's share (`--max-body-bytes-per-address`,
256 MiB) and in the server's whole (1 GiB, whatever the number of addresses: the shares add up with the addresses, the whole does not). A JSON body is
bounded before any route parses it: at most 2,097,152 values (every number, string, key, array and object counts one; a prompt of token ids is a value a
token), else 413; nested at most 128 deep, else 400. Its parsed form is counted beside it at 128 bytes a value, where that is 1 MiB or more, in the same
share and the same whole, until the request is answered (503 `address_bodies` or `bodies` where either is full). What else a request holds beside its body
and is counted (an embedding's answer, a platform's request) is counted in the whole too. A text is tokenized whole only up to twice the context (at least
131,072 tokens, the bound of a request for its tokens) and four bytes a token of that: a longer one is refused (400), after a count in pieces of 64 KiB, or
unread where it is past the bytes, so that tokenizing never holds more than that bound's worth, whatever the text (it holds some hundreds of bytes a token).
A request that asks for its prompt or input to be truncated (`truncate_prompt_tokens`, `truncation_side`, an embedding's `truncate`) is served past that
bound: only the side it keeps is tokenized, from a slice of the text that holds the kept tokens and 256 more (cut before a space, grown up to the bound's
bytes), so the tokens kept are the ones the whole text's tokenization keeps, and a chat drops its oldest turns as before. A text whose slice of the bound's
bytes holds fewer tokens than are kept (long runs one token covers) is cut by bytes first: what that slice gives is kept. For such a text the count of
tokens dropped (`truncated.tokens`) is estimated from the slice, and the reply says so: `"tokens_estimated": true` in `truncated`. Both are what the bound
costs, and they stay: nothing of a text past the bound's bytes is tokenized, whatever a request asks. Measured on the CPU backend with a small random model, eight requests at once
on main before these bounds: five million tiny values took the process to 5.1 GiB, a 14 MB prompt text to 36.2 GiB, 400,000 message parts to 12.7 GiB; with them,
219 MiB, 595 MiB and 549 MiB (refused 413, 400 and 400). Long streams and streams the client left held nothing that stayed.

Memory freed after requests is given back to the system once the server is idle: on Linux with glibc the allocator keeps what a thread frees for that thread,
and Glyd tells it at start not to give the top of its heaps back (for the load's speed), so after large requests the process would look as large as at their
peak until requests used that memory again (11.4 GiB after the requests above, on main). A thread looks every 2 s and, where requests were served since and
none is being answered now (or 30 s have passed with requests throughout), asks the allocator to give the free pages of every arena back (`malloc_trim`): the
same requests then left 197 MiB. `MALLOC_ARENA_MAX=2` is not needed and does not do this (4.7 GiB stayed with it, and the requests ran slower). An operator
sees the resident size rise during large requests and fall within a few seconds of the server going idle; a few hundred MB above the size at start can stay
(memory the allocator cannot give back in whole pages). macOS's and Windows' allocators give memory back themselves.

Every API front end (OpenAI's completions, Anthropic's Messages, OpenAI's Responses, Ollama's) sends its sequences to the scheduler through `server::Remote`; `glyd-engine/src/engine_api.rs` names that as one request-level interface (`submit` a request, read its `Stream`, `cancel` it, `stats`), which no handler calls yet. The load test (`a_thousand_streaming_connections_all_end_without_an_error`) holds 1,000 streaming connections at once on a scheduler over a CPU fake model: all are answered 200 with their events and their `[DONE]`.

## Endpoints

| | key | |
| :--- | :--- | :--- |
| `GET /health` | no | `{"status":"ok"}`: the process is up (a load balancer's liveness probe). With `?challenge=C&port=P`, from this computer's own address, for the server's own port, and not passed on by `glyd service`: also `"proof"`, a MAC of the account's secret (under a key of the server's own, over the address the connection reached, the port and C) that `glyd kv` checks |
| `GET /ready` | no | `{"status":"ready"}` where the model is loaded and the server takes requests; 503 `{"status":"loading"}` while it loads (`qwenserve`, which listens while it loads; `serve` binds its port after the load), 503 `{"status":"draining"}` after SIGTERM, 503 `{"status":"stuck"}` once the step watchdog fired (readiness probe) |
| `GET /version` | no | `{"version", "commit", "api"}`: the build's version (vLLM's route and key), the commit it was built from (null where the build was given none) and the API's version |
| `GET /metrics` | with a key | Prometheus text (version 0.0.4): see Operations |
| `GET /v1/models`, `GET /v1/models/ID` | yes | the model: `id` is MODEL as typed (with its tag, or the directory's path), `max_model_len` the context; then each LoRA adapter served with it (`--lora`, see LoRA adapters), `id` its name, `parent` the model, `root` its directory, as vLLM lists its adapters; another id is 404 |
| `POST /v1/chat/completions` | yes | a chat, JSON or SSE |
| `POST /v1/completions` | yes | a plain completion, JSON or SSE; `suffix` makes it a fill in the middle (see below). The text is given to the model as it is, with the special tokens the model's own tokenizer files add and no chat template: a release's safetensors and its GGUF file can differ in the start token, because their publishers' files do. A release tuned for chat may not follow such a text; ask it through `/v1/chat/completions`, which writes its template |
| `POST /v1/responses` | yes | OpenAI's Responses API: JSON or SSE, or run in the background (`background: true`); its finished responses kept for `previous_response_id` (see below) |
| `GET`, `DELETE /v1/responses/ID` | yes | a kept response as it was answered (one in the background as it stands), or let go (`{"id", "object": "response", "deleted": true}`; one in the background is stopped); 404 where it is not kept for the request's key, with why where a bound let it go (see /v1/responses) |
| `GET /v1/responses/ID/input_items` | yes | its own input items, OpenAI's list (`limit`, `order`, `after`) |
| `POST /v1/responses/ID/cancel` | yes | stops one that runs in the background and answers it `cancelled`; 400 `Cannot cancel a synchronous response.` for one that does not run (vLLM's answer); any running request is cancelled at `/v1/glyd/requests/ID/cancel` too |
| `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`, `/api/pull`, `/api/delete` | yes | Ollama's API (see below); `/api/create` and `/api/copy` make a variant over the model served, with the account's secret (below); `/api/push` answers 501 |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | yes | the text of a file of speech, in its language or in English, by a model that reads audio (see Speech to text); a model that reads none refuses them, 400 in words |
| `POST /v1/embeddings`, `/v2/embed`, `/api/embed`, `/api/embeddings` | yes | an embedding model's vectors: OpenAI's, Cohere's (as vLLM serves it) and Ollama's forms (see Embeddings); a model that writes text refuses them, 400 in words |
| `POST /v1/rerank`, `/rerank`, `/v2/rerank`, `/reranking`, `/v1/reranking` | yes | a reranker's scores of documents against a query, highest first: Jina's and Cohere's form (`documents`) or TEI's (`texts`), as llama.cpp tells them apart (see Rerankers); an embedding model's are the cosines of its vectors |
| `POST /pooling`, `/encode` | yes | an embedding model's vectors under vLLM's pooling answer and SGLang's own (see Rerankers) |
| `POST /score`, `/v1/score`, `/classify`, `/v1/classify` | yes | vLLM's scores of text pairs, vLLM's and SGLang's scores of inputs by label, and SGLang's scores of a text model's label tokens (see Rerankers) |
| `POST /v1/messages`, `/v1/messages/count_tokens` | yes | Anthropic's Messages API, JSON or SSE (see below; not tracked by id) |
| `POST /v1/glyd/tokenize`, `/tokenize` | yes | a request's prompt counted and, where asked for, its token ids listed, nothing run (see Counting a prompt) |
| `POST /apply-template` | yes | a chat's rendered prompt with its ids: the same answer, for a body with `messages` |
| `POST /v1/glyd/detokenize`, `/detokenize` | yes | token ids as text |
| `GET /v1/glyd/info` | yes | what the server is and holds, and how it serves the model: the chat template, the defaults, what the model can do |
| `GET /info`, `/model_info`, `/get_model_info`, `/server_info`, `/get_server_info`, `/memory_status` | yes | `/v1/glyd/info` under the names TGI's, SGLang's and TensorRT-LLM's clients ask for: the same answer |
| `GET /props` | yes | the same properties in the shape llama.cpp's clients read (see /v1/glyd/info) |
| `GET /v1/glyd/requests/ID` | yes | how a request stands |
| `POST /v1/glyd/requests/ID/cancel` | yes | a request asked to end |
| `GET /v1/glyd/status` | yes | the chat pages' live numbers: what the engine is doing, the requests running and waiting, the tokens written a second, the GPU, CPU and RAM (see The chat page); and `capacity`, how many more sequences fit now (see Operations) |
| `POST /v1/glyd/kv/save`, `/v1/glyd/kv/restore` | yes | a conversation's KV blocks saved to a file and restored from one; the account's own (this computer's address and its secret in X-Glyd-Auth; see A conversation's KV blocks in a file) |
| `POST /v1/glyd/capacity/benchmark` | yes | a self-benchmark that fills the capacity profile (`capacity.profile` in `/v1/glyd/status`); the account's own (see Capacity) |
| `GET /v1/glyd/weights`, `/v1/glyd/weights/FILE` | the weights' own (`GLYD_WEIGHTS_KEY`) | the model's files for another computer that loads it, by ranges (`--share-weights`; 404 without it) |
| `GET /v1/glyd/engine`, `POST /v1/glyd/engine/generate` | yes | what `glyd render` asks an engine by, token ids both ways (`--engine-api`; 404 without it; see The API and the model in two processes) |
| `GET /v1/glyd/kv/events` | yes | the cache's blocks stored and removed by name, with their tokens (see below; 404 unless the operator turns them on) |
| `GET /stats` | no | the scheduler's counts, its steps' figures (`step`) and the sequences sent back by why (`sent_back`): see Operations |
| `GET /v2/health/live`, `/v2/health/ready` | no | KServe's v2 health: live is 200 while the process is up; ready is 200 where `/ready` is, and 400 while the model loads or the server drains (the protocol's false is a 4xx); the body is empty, as the protocol has it |
| `GET /v2` | no | KServe's server metadata: `{"name": "glyd", "version", "extensions": []}` (none of the protocol's extensions) |
| `GET`, `POST /ping` | no | SageMaker's health check (vLLM's, SGLang's and TGI's route): what `/health` answers |
| Vertex's prediction and health routes; `GET /v2/models/NAME`, `/v2/models/NAME/ready`, `POST /v2/models/NAME/infer` | yes | a managed platform's routes, on only where `--platform-routes` names it or (Vertex) its environment says it runs there: see Managed platforms |
| `POST /invocations` | yes | SageMaker's one route, by the body's keys as vLLM and SGLang read them: a body with `messages` is answered as `/v1/chat/completions` (streamed or not), one with `prompt` as `/v1/completions`, one with `input` as `/v1/embeddings`; one with none of them 400 |
| `GET /load` | yes | vLLM's count of the requests being answered: `{"server_load": N}`, what `glyd_requests_in_flight` says |
| `GET /health_generate` | yes | SGLang's check that runs the model: one token from a prompt of token 0, greedily. 200 `{"status":"ok"}` once it comes, or once the engine has stepped while it waited (a busy engine is alive); 503 where the engine has failed, or it did neither in 20 s, or a step in flight has run 20 s or more (said at once, with how long, against the step watchdog's bound), or the model is loading or the server drains. One probe runs at a time and its answer is kept 5 s: probes that come meanwhile are given it and add no work. Its sequence counts in the scheduler's figures as any does (one at most every 5 s), but the probe is not a request in flight (`glyd_requests_in_flight`, `--max-in-flight`): an autoscaler's in-flight signal reads 0 on an idle server that is probed, and a probe is never refused for the bound |
| `GET /tokenizer_info` | yes | vLLM's description of the tokenizer: the special tokens tokenizer_config.json sets (`bos_token`, `eos_token`, `pad_token`, `unk_token`), the context as `model_max_length`, the tokens added to the vocabulary by id (`added_tokens_decoder`: `content`, `special`) and the chat template's text (`chat_template`). It has no `tokenizer_class`: Glyd's tokenizer is no Python class |
| `POST /chat_tokenize` | yes | TGI's: a chat request's prompt as the template wrote it (`templated_text`) and its tokens (`tokenize_response`: each one's `id`, its `text` and the bytes of `templated_text` it stands for, `start` and `stop`; a prompt with images has each token's `text` empty and its range 0, as TGI's are where it has none) |
| `POST /parse_function_call` | yes | SGLang's: `text`, a reply as the model would write it, read for its tool calls as the server reads the model's replies (its tokens, its family's reader, its row of the table of parsers; Tool calls and thinking by family). `normal_text` is the text the calls leave, `calls` each call's `tool_index` (its tool's place in `tools`, -1 where the request lists none of its name), `name` and `parameters` (its arguments as JSON text). The model's own row reads it: a `tool_call_parser` named is not looked up |
| `POST /separate_reasoning` | yes | SGLang's: `text` split into its thinking and its answer by the model's own marks: `reasoning_text` and `text`; with `return_blocks: true` also `reasoning_blocks`, `text_blocks` and `blocks` (`type` `reasoning` or `text`). A text that closes its thinking before it opens one began inside it (a template that opens the thinking in the prompt). A `reasoning_parser` named is not looked up |
| `POST /v1/glyd/sleep`, `POST /v1/glyd/wake` | the account's secret, from this computer | the GPU memory given back while the server listens on, and taken again: see The server's sleep. vLLM's `/sleep`, `/wake_up` and `/release_kv_cache_memory` and SGLang's `/release_memory_occupation` and `/resume_memory_occupation` are the same |
| `GET /is_sleeping` | yes | vLLM's: `{"is_sleeping": true}` or `false` |
| `POST /v1/glyd/update_weights`, `POST /v1/glyd/pause`, `POST /v1/glyd/resume` | the account's secret, from this computer | other weights of the served model loaded in place of the served ones, and the pause: off (404) unless `--weights-dir` is given; see New weights while the server runs |
| `GET /is_paused` | yes | vLLM's: `{"is_paused": true}` or `false` |
| `POST /abort_request` | yes | SGLang's: `rid` (a request's id, or a list of them) asks those requests to end, as a cancel does; with no `rid`, or `abort_all: true`, every request. 200 `{"aborted": N}` (an id no request has is 0, as SGLang answers 200); see A request by its id |

A method an API path does not take is 405 (the health, readiness, metrics, stats and events paths answer 404 to it), a path there is not 404.

A route another server has and Glyd will not is 501, behind the key as the API is, with one sentence of why and what to use instead (`NOT_HERE` in
`glyd-engine/src/server.rs`; `glyd service` answers them the same, before it loads a model): raw pooling and generative scoring
(`/embeddings`, `/pooling`, `/encode`, `/generative_scoring`, `/v1/decisions`, `/v1/systemone`); speech and realtime (`/v1/audio/speech` and what else is under `/v1/audio/` but the two routes of Speech to text, `/v1/realtime`); images and videos (`/v1/images/...`, `/v1/videos`); LoRA adapters
given as tensors in a request (SGLang's `/load_lora_adapter_from_tensors`: an adapter is loaded by name from `--lora-dir`, see LoRA adapters), weight
updates by other ways than a directory on the server's disk (`/update_weights`, `/update_weights_from_tensor`, `/update_weights_from_distributed`, `/update_weights_from_ipc`, `/checkpoint/...`; `/update_weights_from_disk` is there with `--weights-dir`, see New weights while the server runs; for the memory, see The server's sleep: `/release_memory` and `/resume_memory` are not among its names); cache resets (`/reset_prefix_cache`, `/reset_mm_cache`,
`/reset_encoder_cache`, `/flush_cache`); sessions (`/open_session`, `/close_session`); pausing (`/pause_generation`, `/continue_generation`, `/pause`,
`/resume`), unless `--weights-dir` is given; profiling (`/start_profile`, `/stop_profile`); native generate routes (`/generate`, `/generate_stream`); Vertex AI (`/vertex`, `/vertex_generate`), unless its routes are on (Managed platforms, below);
Cohere (`/cohere/...`); batches (`/v1/messages/batches`, `/v1/batches`, `/v1/chat/completions/batch`); KServe's tensor routes (`/v2/models/...` unless its
routes are on, below; `/v2/repository/...`); and TensorRT-LLM's, vLLM's and SGLang's own (`/kv_cache_events`, `/kv_event_sources`, `/energy_metrics`, `/_internal/tokenize`,
`/scale_elastic_ep`, `/collective_rpc`, `/set_internal_state`, `/set_trace_level`, `/configure_logging`).

Every error is OpenAI's: `{"error": {"message", "type", "param", "code"}}` with the status a client keys on. `type` is `invalid_request_error` (400, 404, 405, 413),
`authentication_error` (401), `rate_limit_error` (429) or `server_error` (5xx); `code` is null except `invalid_api_key` (401) and
`context_length_exceeded` (a prompt, or a prompt and its length, past the context). The Host and Origin refusals (421 and 403) have a body of their own, `{"error": {"message", "type": "Forbidden", "code": 421}}`
with the status as a number in `code` (the last sample of Replies, below): no 403 is `permission_error`. `stream_options.include_usage` puts `"usage": null` in every chunk of a stream and the usage in a
last chunk with no choices, as OpenAI's does. Where the server found some of a prompt's tokens in its cache (a conversation's earlier turns, a prompt it has run before), the usage has
`prompt_tokens_details.cached_tokens`: they are among `prompt_tokens`, and were not run again. The Responses API has them as `input_tokens_details.cached_tokens`.

The cache is one for every caller of a server: a request finds what any request before it left (a conversation's earlier turns, a prompt it has run before), and by what it
finds, or by how soon its first token comes, a caller can tell whether a prompt that begins as its own was run before. Callers who are not to learn that of each other each send a
`cache_salt` (vLLM's field: any string that is not empty; a gateway before the callers sets it): a request with one finds only what requests with the same one left, and what it
leaves is found by them alone; requests with none are a scope of their own. The usage tells a request how many tokens it found only where the request has a `cache_salt`:
the others' usage has no cached tokens, though the cache serves them. A server whose callers are all one user can be told so (`GLYD_ENGINE_CACHED_USAGE=1` in its
environment, which `glyd service` passes to the models it starts) and then tells every request. The server's address does not decide this: one on this computer's own address
may answer callers from anywhere, behind a proxy. The same holds for the server's own count of the tokens found: `prefix_hit_tokens` and `prefix_hit_rate_percent` of `/stats` are
null, and `/metrics` has no `glyd_prefix_cache_hit_tokens_total`, unless the server was told its callers are one user. So too the count of the starts lost for a window
(`prefix_window_lost` and `prefix_window_lost_tokens`, and the two `glyd_prefix_cache_window_lost` metrics).

What a finished request leaves is kept until the server needs its place, the oldest going first. `cache_pin_seconds` (a number up to 3600) asks that what this request leaves
goes after the others' for that long; it is a preference among what is kept and never makes another request wait. The Anthropic endpoint sets it from `cache_control` (300, or
3600 with `ttl: "1h"`). A request that begins as an earlier one did has that start without running it, where the model allows: on the models whose keys and values are paged (Gemma 4 and Muse Spark)
the server finds the blocks of 16 tokens a prompt begins with by what they hold, whether the request that ran them is still running, is kept, has grown far past them or has ended,
for as long as their memory has not been needed for something else; the Qwen3.5 layout (its Gated DeltaNet layers beside paged attention) finds the start any earlier request ran by the
states it keeps at every chunk of a prompt, in a pool of fixed size made at load (512 MB by default, boundaries every chunk; a development build's `GLYD_ENGINE_STATE_SNAP_MB` and `GLYD_ENGINE_STATE_EVERY` set them), and so does Nemotron-H with its Mamba-2 states. The end of each question longer than a chunk is kept too, in up to half of the pool, however many boundaries come after it: a template leaves the reasoning of an answered question out of the next prompt, which so begins as the last one did up to the question's end, and an agent's work on it goes on from there and not from the first token.
On a model with sliding-window layers a start is found only where those layers still hold the window behind its end. So the blocks a sequence's window has moved past are the first
used again, before the last window of any conversation kept beside it; the windows a later request is likely to go on from (behind a prompt's end, behind the end of a start
that was found, and behind one that was lost and run again) are kept as a finished request's blocks are. The sliding-window layers' part of the cache holds a window and a
prompt chunk for each of `--users`: past that many conversations longer than it, the oldest windows go (to the host tier of KV pages, below, where it is on). `prefix_window_lost` of `/stats` counts the sequences that found less
than the full-attention layers held for a window lost, and `prefix_window_lost_tokens` the tokens run again for it.
A request that comes while another still runs the start waits for it rather than running the same tokens beside it. `GLYD_ENGINE_KEEP=0` empties a finished request's slot at once, so
nothing is kept for a conversation's next turn.

## The chat page

`GET /` is a chat page, in the look of Glyd Code's, light or dark as the computer is set: a box to type in with the model's name in it (the
catalog's, where it has one), a button for a new chat, and one menu for all else (whether the model thinks before it answers, the speed, the
computer's figures). It says that nothing typed leaves the computer only where it is read at the computer that has the model; opened from another
one, it names the one that has it. It draws a conversation with the
model served, its thinking folded away, and Markdown with tables, quotes and lists, as text and never as HTML. Its two typefaces come from the
same server (`/fonts/`), so it needs no network. A code block has Copy; a finished ` ```mermaid ` flowchart is drawn as a diagram (Diagram and
Code switch between them); a finished ` ```html ` or ` ```svg ` block has Preview, which runs it in a frame sandboxed to its scripts alone: no
same origin (it reaches neither the page, its storage nor the server), no network (`connect-src 'none'`, under the page's own policy of inline
scripts and styles), no forms. A script error in it is said under it, with Ask to fix. An answer has Copy under it, and with "Speed under each
answer" on also how long its first words took and its tokens a second. "The computer's figures, live" shows, once a second while it is on, the
tokens written a second, the GPU's load, memory, temperature and power
(through nvidia-smi), the CPU, the RAM and the disk's reads (through /proc, on Linux), each with its last two minutes, and the requests running
and waiting.

`glyd run` at a terminal has the same page and the same API beside its chat, from the one model that is loaded, until the chat is left: at this
computer's own address alone, on port 8000 (`--port N`) or the next free one, as its first line says. With `--prompt`, in a pipe or into a log it
has neither.

`GET /v1/glyd/status` (every server; the key guards it as it guards `/v1`) is what the page reads: `engine.state` (`loading`, `writing` while a
request runs, `idle`) with `engine.seconds` in it and `engine.made` (the tokens written since it began writing), `running`, `waiting`,
`live_tok_s`, `machine` (`gpu_load` in %, `vram_used` and `vram_total` in MiB, `gpu_temp`, `power` and `power_limit`, `cpu` in %, `ram_used`
and `ram_total` in GiB, `disk_read` in MB/s, and `gpu`, `pcie`, `cores`; a number the computer does not give, or has not been sampled yet on the first
read, is null, and every key is there), `history` (the last
120 of each, a second apart), `gpu_pressure` (as `memory.pressure` of `/v1/glyd/info`), `mode` (the level, or the mode of Ibis's packs), `ctx`
and `places` (the experts' places on the GPU, where a load made them). The numbers are sampled only while a page reads them: the first read
starts the sampling and it stops a minute after the last, so a server no page watches runs no nvidia-smi.

## Connecting tools

The default address is `http://127.0.0.1:8000` (`--port N` for another; if 8000 is busy and no port was asked for, the server takes the next free one up to 8020 and says which at its start).
`glyd connect` finds the servers that run here (8000 to 8020, then Ollama's 11434, or `--port N`) and lists the tools it knows, with those that are connected to one. `glyd connect TOOL` prints the lines that a tool needs, with the real port and model; it changes nothing, and never prints a key (it says `$GLYD_API_KEY`).

| tool | what it is given | `glyd connect` |
| :--- | :--- | :--- |
| OpenAI SDKs, LangChain `ChatOpenAI`, aider | `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`, `OPENAI_API_KEY` (any, or the server's key) | `openai` |
| Claude Code, Anthropic SDKs, LangChain `ChatAnthropic` | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`, `ANTHROPIC_API_KEY` | `anthropic` |
| `ollama` libraries, LangChain `ChatOllama`, programs with an Ollama setting | `OLLAMA_HOST=http://127.0.0.1:8000` (`--ollama-port 11434` for the programs that look at Ollama's own port) | `ollama` |
| Open WebUI (container) | its Ollama and OpenAI connections set to the server (below) | `open-webui` |
| Continue | `~/.continue/config.yaml`: a chat model through the OpenAI API, autocomplete through Ollama's | `continue` |
| OpenCode | a provider of its own in `opencode.json`, through the OpenAI API; `glyd code` opens it with nothing to set up | `opencode` |

A container on Linux reaches a server on this computer's own address only from the host's network: `docker run --network=host -e PORT=3000 -e OLLAMA_BASE_URL=http://127.0.0.1:8000 -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 ... ghcr.io/open-webui/open-webui:main`.
Docker Desktop (macOS, Windows) and Podman reach it as `host.docker.internal` and `host.containers.internal`; the Host check answers those two names (it still refuses every other name and every other site's Origin), and
the address stays this computer's own. A server on another interface (`--host 0.0.0.0`) needs a key (or `--insecure-no-auth`), answers any Host (or those of `--allowed-hosts`) and still refuses another page's Origin. On Linux, Docker's `host.docker.internal:host-gateway` reaches the Docker bridge, not 127.0.0.1: use `--host 172.17.0.1` (with a key) or `--network=host`. WSL reaches a server on Windows' 127.0.0.1 as `localhost` (mirrored networking or localhost forwarding); another name goes in `--allowed-hosts`.

The GPU job runs the clients against a random model made there (`glyd-engine logitsmodel qwen35 DIR --servable`: Qwen3.8's layout, a character-level tokenizer and Qwen3.8's chat template; `tests/clients/tiny_check.py`): the weights write random characters, so it checks what a client can rely on whatever they write (the shape of every reply, stream and count, and, where a grammar holds the reply, a JSON schema's document and a forced tool call's arguments being valid) through the OpenAI SDK (chat and Responses), the Anthropic SDK, the `ollama` library and LangChain, and through two agent frameworks that each take a forced call to its end (the call, the tool run with its arguments, the result sent back, the model's reply): the OpenAI Agents SDK (on chat completions and on Responses) and LlamaIndex's FunctionAgent (streamed and not), and LlamaIndex's streamed call read from chunks of 64 tokens (`stream_interval`), whose first chunk holds the call's start and its arguments. The tool each is given is the schema the check holds the call to, which it reads off the request the framework sent. Open WebUI and Continue against a real model are run in the testing phase.

A gateway and more frameworks run there too (`scripts/ci_serve_frameworks.sh`), each at its newest release: LiteLLM's proxy in front of the server (chat, streams, forced calls, a JSON schema, embeddings, and the same reply and token counts as without it), LangGraph (a graph with a tool, a thread that goes on from its checkpoint, one stopped before the tool and resumed, a stream) and PydanticAI (typed output through a tool, a JSON schema and a stream) in `tests/clients/frameworks_check.py`; CrewAI (three agents whose requests are in flight together, a fourth that reads their answers, a tool) in `crewai_check.py`; and the Vercel AI SDK from TypeScript (text, streams, a tool's result sent back, typed objects, embeddings; chat completions and Responses) in `ai_sdk_check.mts`. Each is also given a wrong key (401), a prompt too long (400), a full queue (503) and a key past its rate (429), and what it raises must have the server's words and status. The one exception is CrewAI's: an agent with `respect_context_window=False` ends the program with CrewAI's own words for a prompt too long (1.15.56).

It sends images too, to small random models that read them (`logitsmodel lfm3-vl DIR --servable`, `granite-vision`, `docling-vl`, `cosmos-vl`, `inkling2-vl`, `step5-vl`, `dots-vl`, `kimi-vl`, `minimax-vl`, `unlimited-vl`, `unlimited2-vl`, `minicpm-v`, `north`, `muse` and the others `scripts/ci_serve_images.sh` lists: each family's own chat template and a small vision tower of its kind; `scripts/ci_serve_images.sh`, `tests/clients/image_check.py`): an image's place in the prompt is as many tokens as its size and the model's settings make it, worked out by the check apart from the engine; the same request twice is the same reply; two images, an image in a later turn and a stream are answered; an Anthropic `image` block and Ollama's `images` reach the same prompt as the `image_url` part; with `--exact-replies` a request with an image, two images, an image in an earlier turn or text alone gets the same tokens and log-probabilities by itself, beside the others, arriving while they are answered and asked again; and a model that reads text alone refuses an image in words. The pictures are made by the check and sent as data: URLs. The `muse` model reads clips of audio too (a small audio tower of the release's kind): a clip's place is its tokens between its two marks, as many as the processor's arithmetic says (one at 16 kHz and one at 44.1 kHz in two channels resampled first); the same clip twice is the same reply and another clip of the same length another; two clips and an image in one message, an `audio_url` part, a stream and Ollama's `images` carrying a clip are answered; MP3, bytes that are no WAV file, a clip past 60 seconds and a system message's clip are refused in words; and a model that reads text alone refuses an `input_audio` part.

The clients are checked in `tests/clients/`: `run.sh URL [KEY]` runs the OpenAI, Anthropic, Ollama, LangChain and Open Responses checks (the HTTP tests of the Open Responses compliance suite, with every response and stream event checked against the specification's schema in `tests/clients/openresponses/`), each with the newest release of its library, against a running server; `openwebui_check.py`
checks an Open WebUI container. Claude Code and Open WebUI were run against Qwen3-8B on an RTX 4080 SUPER for v0.34.0 (the numbers are in the pull request).

## Managed platforms: SageMaker, Vertex AI, KServe

The routes these platforms call, beside the API. SageMaker's and KServe's health routes are on always (as before); Vertex's routes and KServe's model
routes are on only where `--platform-routes LIST` names the platform (`vertex`, `kserve`, `sagemaker`, between commas; `GLYD_PLATFORM_ROUTES`), or, for
Vertex, where its environment says the server runs there (`AIP_PREDICT_ROUTE` set): with neither, the route table is as it was. Each is guarded by the
server's key as the API is, where it has one. None of the three platforms has run it: the tests send each platform's requests as its documents and its
SDKs shape them (`glyd-engine/src/server/platforms.rs`), and no deploy (SageMaker, Vertex, a KServe InferenceService through the Helm chart) has been made.

- SageMaker (vLLM's, SGLang's and TGI's routes): `POST /invocations` with a chat (`messages`), a completion (`prompt`) or an embedding (`input`) body,
  answered as that route (streamed where it asks), and `GET`, `POST /ping` as `/health`. These stay on with no flag. SageMaker runs the image with the one word `serve`
  and sends to port 8080 (`SAGEMAKER_BIND_TO_PORT` where it sets one): see the port below, and [the SageMaker page](guide/src/sagemaker.md).
- Vertex AI (a custom container; TGI's and SGLang's shapes): `POST` at `AIP_PREDICT_ROUTE` (`/predict` where the flag alone turns it on; `/vertex` and
  `/vertex_generate` too) takes `{"instances": [...], "parameters": {...}}` and answers `{"predictions": [...]}` in order: an instance with `messages` is a
  chat and its prediction the `chat.completion` object; with `prompt`, or TGI's `inputs` with its `parameters` (`max_new_tokens` and the sampling ones),
  or a string, a completion and its prediction the `text_completion` object. The request's `parameters` go beside each instance's own fields (its own
  win); none is streamed. At most 64 instances (400 past it), run one after another; the first that fails is the answer, with its status and error.
  `GET` at `AIP_HEALTH_ROUTE` answers as `/ready` does (200, or 503 while the model loads or the server drains); where it is not set `/health` is the
  health route. Vertex's own defaults (`/v1/endpoints/ENDPOINT/deployedModels/MODEL:predict`
  and the same without `:predict`) are taken; a route that is one of the server's own, or not a path, is refused at the start.
- KServe v2 (the Open Inference Protocol, as Triton and KServe's runtimes serve it), for the model served (its name as `glyd serve` was given it,
  `%2F` for a `/`): `GET /v2/models/NAME` its metadata (`{"name", "versions": [], "platform": "glyd", "inputs": [text_input, BYTES], "outputs":
  [text_output, BYTES]}`), `GET /v2/models/NAME/ready` 200, or 400 while it loads or drains (the body empty, as the protocol has it), and `POST
  /v2/models/NAME/infer`: the strings of its `BYTES` input (`text_input`, or its one input of that type; at most 64) each a completion, its inputs of one
  value (`max_tokens`, `temperature`, `top_p`, `top_k`, `seed` or `random_seed`, `stop` or `stop_words`, the penalties: Triton's TensorRT-LLM backend's
  names) and its `parameters` that completion's fields; the answer is `{"model_name", "model_version", "id", "parameters", "outputs": [{"name":
  "text_output" (or the one output the request names), "datatype": "BYTES", "shape": [N], "data": [texts]}]}`. Each also with `/versions/V` before its
  last part. Another model's name is 404, an input it does not read 400, in KServe's error body (`{"error": "..."}`). `/v2/health/live`,
  `/v2/health/ready` and `/v2` are as above.
- The port and the model each platform gives the container's entry point (`glyd`, which each platform runs as `glyd serve ...`): where no `--port` is given, the port is
  the platform's: Vertex's `AIP_HTTP_PORT` (where its routes are on), SageMaker's `SAGEMAKER_BIND_TO_PORT` (wherever it is set: the platform alone sets it),
  KServe's `PORT` (the one Knative gives a container; where `kserve` is named); the first of them that is set. Where a platform is named in `--platform-routes` (or
  Vertex's environment says it runs there) and sets none, 8080, which all three send to. A variable that is no port, or a port that is taken, ends the start in words
  (the platform sends to that port alone: no other is tried), and `--port` goes over them. The model is the command line's; where `glyd serve` is run with none, the
  environment's `GLYD_MODEL` (SageMaker runs the image as `serve`, and nothing else: its model is a setting of the deployment). The address is not the platform's to
  say: a container is reached from outside by `--host 0.0.0.0` (`GLYD_HOST`), which needs a key or `--insecure-no-auth` (`GLYD_INSECURE_NO_AUTH=1`): SageMaker and
  Vertex authenticate their callers themselves and pass no key of the server's, so a deployment there is open on the platform's private network, and its port is
  published nowhere else; the same image run anywhere else with those settings is open on 0.0.0.0. KServe's ingress does not authenticate by default: give the
  server a key from a Secret (`GLYD_API_KEY`), and keep the open form for an ingress set to authenticate (the KServe page says what that takes). A page for each platform: [SageMaker](guide/src/sagemaker.md), [Vertex AI](guide/src/vertex.md), [KServe](guide/src/kserve.md).
- The bytes a prediction's or an inference's answers hold are counted as they are made: each token's text, its log-probabilities (with their `bytes`)
  and its ids, as the answer writes them, before they are held, and each instance's answer as it is written; a prompt's echo and its ids before it
  runs. One request's answers may hold `--platform-answer-bytes` (32 MiB where not given); one client's requests (its address, an IPv6 one by its /64)
  4 times that at once, all of them 16 times. Past its own budget the request stops within a token: its instance is cancelled as one whose client
  went (`cancelled`, `answer budget`), what was made is let go, and the answer is 400 naming the budget, nothing of it partial; past its client's share
  429, past all 503. A prediction is one object of every instance's answer, so its answers are held until the last has run, which the budget bounds; of
  a KServe text only its text is held.
- A prediction's `parameters` (and an inference's fields beside its texts) may be at most 64 KiB of JSON (413 past it), and are kept once: each instance's
  request is made of them as it is about to run and let go of once it has. What a platform request holds beside its body as it came (its parsed form,
  KServe's texts, the request of the instance that runs) is counted in its address's share of bodies with the body (`--max-body-bytes-per-address`):
  429 where the share has no room.
- Before any instance runs, each is read as its route's handler reads it (a number it would refuse, a float or a string where it takes an integer, a
  negative, is refused here too) and an estimate of what its answers may come to is made (its prompts times `n` times its most tokens, the
  log-probabilities listed, an echo): a request whose estimate passes the budget is refused at once (400). The estimate is a cheap early refusal, not the
  limit. An instance may ask for at most 4 choices, a request for at most 64 in all; `prompt_logprobs` (and `echo` with `logprobs`, which asks for
  them) is not answered on these routes (400): the count of a request's tokens does not see their cost.
- A prediction or an inference is a request for a reply as the API's are: the bounds of the queue and of concurrent requests
  (`--max-concurrent-requests`, `--max-queued-requests`, `--max-queued-tokens`, `--kv-free-floor`) hold it, it counts as one request in flight, and an
  embedding model refuses it. Its instances (or texts) run one after another, at most 64, and before each the bounds are read again (a request of many
  instances is held to them as that many requests one after another are) and the drain is looked at (503 once the server drains). Each instance runs
  as the request `vertex-RID-K` or `kserve-RID-K` (RID the request's `X-Request-Id`, or 128 random bits, never the server's count of requests, which a
  client could read and take first; K the instance's place), which
  `/v1/glyd/requests/cmpl-vertex-RID-K/cancel` (`chatcmpl-` for a chat) and the cancel of every request reach. A client that leaves stops it: the
  instance that runs is cancelled as any request whose client goes is, and no later one runs.

## /v1/responses

The request is read as the chat request it is the same as and run as any chat request is, so its refusals, its grammar and its tools are the chat path's. Read: `input` (a string, or a list
of `message`, `function_call`, `function_call_output` items; `reasoning` items are skipped; `input_text`, `output_text` and `input_image` parts; an audio part is refused, as vLLM's Responses route reads none), `instructions`, `tools` (`function`, alone or in a `namespace`, below),
`tool_choice`, `parallel_tool_calls`, `text.format` (`json_schema`, `json_object`, `text`), `max_output_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `reasoning.effort`, `thinking_token_budget`, `truncation` (`auto`: an input too long for the context loses its oldest turns, A prompt longer than the context, below), `stream`, `priority` (The scheduler, below), `store`, `previous_response_id`, `background`.
The functions of a `namespace` tool (Codex sends its own so) are told to the model by the namespace's name and theirs, joined with two underscores (`geo__get_weather`), and a call of one comes back with its own `name` and its `namespace`; the namespace's description is not told to the model.
`conversation`, `item_reference` and the tools that run at OpenAI's end (search, code, computer) are 400 with the reason, and so is a tool of type `mcp` where the operator has listed no tool server (Tools the server runs, below). The response has the thinking as a `reasoning` item (`content[].reasoning_text`), the answer as a `message`, each call as a
`function_call`; `status` is `incomplete` with `incomplete_details.reason` `max_output_tokens` where the length cut it. A stream is the events `response.created`, `response.in_progress`,
`response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `.done`, `response.reasoning_text.delta`, `.done`, `response.function_call_arguments.delta`, `.done`,
`response.output_item.done`, then `response.completed` (or `response.incomplete`, `response.failed`), each numbered by `sequence_number`.

The server keeps its finished responses where the operator turns its store on: `--responses-store N` (off where it is not given, as vLLM's and
SGLang's are: `VLLM_ENABLE_RESPONSES_API_STORE`, `--enable-response-store`; keeping users' conversations is the operator's choice). With it off, every
response says `store: false`, its id finds nothing, `previous_response_id` is 404 and `background` 400, each saying `--responses-store 0`. With it on, as
OpenAI's does where `store` is true, its default:

- A response that completed (or was cut at its length) is kept under its `id` (`resp_` and 32 hex digits: 128 random bits from the system's source) unless
  the request says `store: false`; the response says `store: true` where it is kept. A response that failed, or whose client went, is not.
- `previous_response_id: ID` goes on from a kept response: the turns it went on from, its input and its output come before the request's own input, and the
  whole is run as one chat request (its `instructions` are not carried: the new request's are its system message, as OpenAI has it; its `reasoning` items are
  not read, as any input's are not). What is reused of the earlier turns is what the KV prefix cache holds of them: their blocks (16 tokens each) are found
  as any prompt's are, in the request's `cache_salt` scope, so the earlier turns are not run again where the cache still holds them, and the usage's
  `input_tokens_details.cached_tokens` says how many were found (where the request has a `cache_salt`, or `GLYD_ENGINE_CACHED_USAGE` is set: Endpoints,
  above). One that is not kept is 404, `Previous response with id 'ID' not found.`; one that runs in the background,
  or ended cancelled or failed, is 400 (`cannot be continued: its status is ...`).
- `background: true` (vLLM's) answers at once with the response `queued` (`background: true`), and the request runs on with no client: `GET
  /v1/responses/ID` reads it as it stands (`queued`, `in_progress` from its first token, then `completed`, `incomplete`, `failed` with its `error`, or
  `cancelled`), and `POST /v1/responses/ID/cancel` stops it and answers it `cancelled` (vLLM's answer: the output made until then is not kept). It needs the
  response to be kept (`store: false`, or a server that keeps none, is 400), and is not streamed (`background` with `stream` is 400: read it by its id). At
  most 256 run at once (503 past it), 64 under one key the server verified (its `--api-key`, matched) and 16 from one client's address (429 past
  either): a key a client chose on a server with none is no key, its caller is its address; an IPv6 address is counted by its /64 and an IPv4-mapped
  one by its IPv4 form. Each holds a thread and a sequence until it ends, with no connection to bound it. Its bytes (its response object and its input items as it stands, the request it came in counted twice, the turns it goes on from, and its
  prompt's tokens: what its run holds once its client has its answer and the connection is let go; the request read and the chat request made of it are
  let go once the prompt is made) count toward
  `--responses-store-bytes` from its start: the finished responses used longest ago go for its room, and where the running ones' bytes alone would pass
  the bound it is 503 (and a finished response is not kept while they hold the room); its end, its cancel (by its id here, or of its request by
  `/v1/glyd/requests/ID/cancel`), its delete each give them back. A bound never lets go of one that runs. A response in the background is a request in
  flight until it ends (`--max-in-flight`; the bounds of the queue hold its sequence as any), and a drain takes no new one and waits for it.
- `GET /v1/responses/ID` answers the response object as it was answered; `GET /v1/responses/ID/input_items` its own input items (a string input as a
  user's `message` of one `input_text` part; each item with an `id`, `msg_...` where it came with none), not the turns it went on from, in OpenAI's list
  (`data`, `first_id`, `last_id`, `has_more`; `limit` 1 to 100, 20 where not given; `order` `desc`, the default, or `asc`; `after` an item's id);
  `DELETE /v1/responses/ID` lets it go (`{"id", "object": "response", "deleted": true}`; one in the background is stopped). `POST /v1/responses/ID/cancel`
  of one that does not run in the background is 400 `Cannot cancel a synchronous response.`, vLLM's answer; any running request, a Responses one too, is
  also cancelled at `/v1/glyd/requests/ID/cancel` (A request by its id, below). One that is not kept is 404, `Response with id 'ID' not found.`, and where
  a bound of the store let it go the answer says which: `It was let go after 30 minutes unused (--responses-store-ttl).` or `It was let go for the room of
  newer responses (--responses-store, --responses-store-bytes).` (as many ids are remembered so as the store keeps responses; one deleted, never kept, or
  another key's says nothing more).
- A response is found only by a request with the same bearer key as the one that made it (the digest of its `Authorization: Bearer` key; requests with none
  are a scope of their own), as a block of the KV cache is found only in its `cache_salt`'s scope: a server with a key takes that key alone, so its callers
  are one scope and the id is what finds it; a server with none answers any key, and each key finds its own. Another key's response is 404 to `GET`,
  `input_items`, `DELETE`, the cancel and `previous_response_id`, as one that is not kept, and nothing of it changes. `cache_salt` does not scope the store.
- `previous_response_id` goes on from at most 32 bytes of turns a token of the context (at least 64 KiB; 128 KiB at 4,096 tokens): a response whose
  turns are longer is refused as one to go on from (400, the bytes said) before they are read, so that no request holds megabytes of turns its prompt
  cannot take. The turns are the store's own text, shared, not copied, and the turns a response keeps are made by joining text, not by reading them again.
- Where the server cannot make the thread that reads a response's tokens, the request ends: 503, or for one in the background `failed`, its place given
  back.
- Bounded, in memory only (a restart forgets every one, and nothing of it is written to a disk): `--responses-store N` responses (0, none, where not set;
  keeps none, and every response says `store: false`), `--responses-store-bytes N` of their text (the response objects, their input items and their turns;
  256 MiB) and `--responses-store-ttl TIME` since one was last stored or read (30m; `never`: until the other bounds push it out), each a flag, its `GLYD_`
  variable and its config key (`glyd service` passes them to each model, and sends a request by id to the model `?model=NAME` names, else the one used
  last). The one used longest ago goes first when a new one needs the room; one larger than the bound of bytes is not kept. vLLM's store has no bound (it
  keeps every response until the process ends); mistral.rs keeps 128 sessions, the least recently used going first, for 30 idle minutes. `/v1/glyd/info`
  says the bounds in `limits`; `/metrics` says what is held (`glyd_responses_stored`, `glyd_responses_stored_bytes` of the finished and the running ones,
  `glyd_responses_background`) and what
  the bounds let go (`glyd_responses_evicted_total{why="idle"|"room"}`).
- The store is the process's own: with several replicas of a model behind a load balancer or gateway, a response is kept by the replica that answered it, so
  the gateway must send a conversation's requests (and each read, delete and cancel of its id) to the same replica, by the key or a session's affinity; a
  replica that did not answer it says 404.
- A conversation's turn is kept whole each time (its turns before it with it), so a long conversation's turns count its earlier turns again in the bytes;
  the turns it is no longer going on from are the first to go.

## /v1/messages

Anthropic's Messages API for the Anthropic SDKs and Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8238 ANTHROPIC_API_KEY=any`; with a server key, `x-api-key: KEY` or a bearer token). The request is read as the chat
request it is the same as and run as any chat request is. Read: `system` (a string or blocks), `messages` (`text`, `image`, `tool_use`, `tool_result` blocks; `thinking` blocks of an earlier turn are skipped; Anthropic's API has no block of audio, and a block of a type it does not define is skipped),
`tools` (custom tools; the ones Anthropic runs, `web_search` and the like, are left out), `tool_choice` (`auto`, `any`, `tool`, `none`, `disable_parallel_tool_use`), `thinking` (`enabled` or `adaptive` shows the model's thinking in
a `thinking` block with an empty signature, which this server cannot make; else it is off; `budget_tokens` of an `enabled` thinking is the most tokens it may be, as `thinking_token_budget`), `stop_sequences`, `max_tokens` (required), `temperature`, `top_p`, `top_k`, `stream`, `truncate_prompt_tokens` (not Anthropic's: a chat too long for the context loses its oldest turns, A prompt longer than the context, below); `cache_control` does not choose what is cached: a request finds what the
server holds of its prompt whatever it marks. A request with a marker has what it leaves held before other requests' for the marker's time (5 minutes, an hour with
`ttl: "1h"`) when the server needs a place; never so long that another request waits. The usage says how many tokens a request found (`cache_read_input_tokens`) and, for a request with a `cache_control` marker, how many more it left that a request with the same start would find (`cache_creation_input_tokens`: the cache keeps every prompt, at no price), with `input_tokens` the rest; in a stream, in `message_delta`. Both are told as the cached count is (below). The line Claude Code writes before its system prompt for its own provider (`x-anthropic-billing-header:` and a list of `cc_NAME=VALUE;`) is another in each session, in some releases in each request, so it is no part of the prompt here, nor in a chat completion a gateway made of such a request: with it, a new session would find nothing of the instructions and tools the server has read before. A line of any other form stays. `messages` may hold a message of the role `system`: an instruction from there on, after a user's turn (one of tool results too) and before an assistant's or at the end; anywhere else it is a 400 that names the message, and what holds from the start goes in `system`. Text is read there (a string or text blocks; `tool_addition` and `tool_removal` are refused by name), `clear_at: "next_user_message"` ends it with the next user's message, and an `output_config` in it is not read, as at the top. It stays where it was sent, so the prompt before it is found in the cache: as a system message where the model's chat template has a place for one there, else at the end of the user's turn after a blank line (after a tool's result, as a user's turn of its own). A stream is `message_start`, `ping`, each block's `content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta`, `signature_delta`, `input_json_delta`) and
`content_block_stop`, `message_delta` (the `stop_reason`: `end_turn`, `max_tokens`, `stop_sequence` with the string, `tool_use`; the usage) and `message_stop`, with a `ping` while a request waits for its turn. Errors are
`{"type": "error", "error": {"type", "message"}}` (`invalid_request_error`, `authentication_error`, `not_found_error`, `api_error`). `/v1/models` carries `type`, `display_name` (the catalog's name of the model, where it has one) and `created_at` beside OpenAI's fields.

## /api (Ollama)

For the programs that talk to Ollama (Open WebUI, Continue, LangChain, the `ollama` libraries). `POST /api/chat` and `/api/generate` stream JSON lines (`application/x-ndjson`; `stream` is on unless it is false) and end with
`done`, `done_reason`, the durations (nanoseconds) and `prompt_eval_count` and `eval_count`; with `tools` the reply comes whole (a call is sent at once, its arguments an object). Read: `messages` (with `images` in base64, where a model that reads audio takes a clip too, told apart by its bytes as Ollama tells it: a WAV file is a clip, Audio in a chat below; `tool_calls`,
and `tool` messages by `tool_name`), `prompt`, `system`, `suffix` (fill in the middle) and `raw`, `tools`, `format` (`"json"` or a JSON schema), `think` (a boolean or a level; the thinking comes in `thinking`),
`truncate` and `shift` (a chat too long for the context loses its oldest turns unless `truncate` is false; `shift` lets a reply go on past the context: A prompt longer than the context, below), and `options`: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `num_predict`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and the later samplers' (`repeat_last_n`, `typical_p`, `mirostat`, `mirostat_tau`, `mirostat_eta` and the rest: The samplers and their order, below), and `num_ctx`
(the others have no effect). `num_ctx` at most the server's context (`--context`) holds the request to it, as Ollama's runner would be held: a chat too long for it
loses its oldest turns to fit it with room for the reply (or is refused, with `truncate: false`, in words that name `num_ctx`), the reply ends where that context
does (or goes on past it with `shift`), and `num_predict` -1 runs to its end. The model is not loaded again for a request: a `num_ctx` past the server's context
has the server's, and the reply's last line says so with `"num_ctx": {"asked": N, "used": C}` (Ollama loads the model again with the larger context, up to the
model's own). 0, or none, is the server's context; below 4 is 4, as Ollama holds it.
`keep_alive` and `model` are read and ignored by `glyd serve`: it holds one model and every request is answered by it (`glyd service` honours `keep_alive` for each model it holds, and an empty prompt loads or unloads a model there: [the service's page](service.md)); `/api/tags` and `/api/ps` list it by its short name in the model manifest, as Ollama writes one (`qwen3:8b`; the names `glyd pull` takes), or as `REPO:latest` where the manifest has none, (a GGUF served as a checkpoint is named by its file and its quantization, `qwen3:8b-bf16`, `my-model:f16` or `my-model:q4_k_m`, and answers to the same names without the tag) and `/api/pull`, `/api/show` and `/api/delete` take those names and `/api/show` says its `capabilities`
(`completion`, `tools`, `thinking`, `vision`, `insert`: the list `/v1/glyd/info` has), its `context_length`, the server's defaults as `parameters` (`num_ctx`, `temperature`, `top_p`, `repeat_penalty`, and `top_k` and `min_p` where set, a line each) and the chat template's own text in `model_info` under `tokenizer.chat_template`, where a GGUF's metadata has it (`template` stays `{{ .Prompt }}`: the server has no Go template, a prompt is written by the model's own). `/api/pull` of that model says `success`, of another is 404 with what to run; `/api/delete` of the served model is refused.
Errors are `{"error": "..."}`. The key guards `/api` as it guards `/v1`. `glyd service` pulls a model with its progress and deletes one through `/api/pull` and `/api/delete`
(with the account's secret, and a pull where the operator turned pulls on; the pull's first line is what `glyd fit` says of the model on this computer), and
loads one and follows every change of state over `/v1/glyd/load` and `/v1/glyd/events`: [the service's page](service.md), Managing the models over HTTP. A
pull follows the Hugging Face Hub's own rules for a model's license and gate, as `glyd pull` does: a line of the pull says the model's license as the Hub
states it, `{"status": "License: NAME. Model card: URL", "glyd": {"license": {...}}}` (`no license stated on the Hub` where it states none), the size line's
`glyd` carries the same `license` and the Hub's `gated`, and a gated model the operator's token cannot reach is refused 403 with how to get access (accept its
terms on its page, then `glyd login` in the service's account). The service's `/api/tags` and `/v1/models` give each downloaded model's `license` as its
downloaded model card states it: `{"name", "id", "link", "card"}`, `name` null where the card states none, the whole null where no card of it is here. An
unmodified Ollama client (`OLLAMA_HOST=127.0.0.1:PORT ollama pull NAME`, `ollama rm NAME`), which cannot sign, pulls and deletes there when the service is started
with `--allow-unsigned-local`: Ollama's own routes alone, from this computer's own address alone (the service's page, An Ollama client). A pull whose client
leaves (Ctrl-C in `ollama pull`) stops there, as Ollama's does, and the next goes on from what it fetched. `tests/clients/ollama_manage_check.py` runs Ollama's
Python client through it: a pull left part way, the pull again with a progress bar, a chat, `ollama stop`'s unload, the delete. `HEAD /` answers 200 on
both servers (Ollama's clients ask it first), and on both a `/api/generate` whose prompt and suffix are empty strings, with `keep_alive` 0 (`ollama stop`,
`ollama rm`), unloads and runs nothing. A variant (a name over a model with a system prompt, sampling defaults and a
template: the service's page, Variants) is made with `glyd create` or `glyd cp`, or over HTTP with `POST /api/create` and `POST /api/copy`. Those two
write the model store, so `glyd serve` holds them as `glyd service` does: the request comes from this computer's own address and carries the account's secret
in `X-Glyd-Auth` (the service's page, Managing the models over HTTP), which the API key does not stand in for; without it the answer is 403. `glyd serve` keeps a variant
over the one model it runs (`from`, or `source`, names that model or a variant over it; another model's is 404 with what makes it) and goes on serving what it
was started with: `glyd serve NAME` or the service runs the variant. `glyd serve NAME` of a
variant serves its base with its settings, its defaults written into each request that does not set them, and `/api/show` says its Modelfile.

## Token ids in, token ids out

`POST /inference/v1/generate` is the engine tier's route of a router that renders prompts itself (vLLM's route of this name, which Dynamo's and
SMG's workers speak): the prompt comes as token ids and the answer goes back as token ids. Nothing is tokenized or templated here.

```json
{"request_id": "r1", "token_ids": [151644, 872, 198], "sampling_params": {"temperature": 0, "max_tokens": 64, "stop_token_ids": [151645]}}
```

The answer: `{"request_id", "model", "created", "output_mode", "choices": [{"index", "finish_reason", "stop_reason", "token_ids"}], "usage"}`,
with each choice's `text` beside its ids where the request says `"output_mode": "text"`. `sampling_params` takes the fields a completion takes under
the same names (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stop_token_ids`, `max_tokens`, `min_tokens`, the three penalties,
`logit_bias`, `ignore_eos`, `logprobs`, `n`, `truncate_prompt_tokens`, the detokenizing switches, and `structured_outputs`, the form the reply is held to:
`json`, `regex`, `choice`, `grammar` or `json_object`); another field there is refused by name. The
request's `model`, `cache_salt` and `priority` are a completion's. It runs as `/v1/completions` of those ids runs: the same bounds, scheduler and
cache, and the same refusals with their statuses.

With `"stream": true` the answer is a stream of events in the same shape, each with the ids of its own tokens (`{"request_id", "output_mode",
"choices": [{"index", "token_ids", "finish_reason", "stop_reason"}]}`; the first also `prompt_token_ids`; `stream_options` as a completion takes
it), then `data: [DONE]`.

Not served yet, each refused 400 in words: `"output_mode": "derender"`, multimodal `features`, and KV or encoder-cache transfer parameters.

The other half of that split is here too: `POST /v1/chat/completions/render`, `/v1/completions/render`, `/v1/messages/render` and
`/v1/responses/render` take an ordinary request of their API and answer with the generate request it lowers to (the prompt templated and tokenized, the
request's sampling under `sampling_params`, nothing run): a completion a list of them, one a prompt, the others one request. The ids are those the
request itself runs: tools are written into the prompt by the model's template, and a response that goes on from a stored one has its whole
conversation. This is what llm-d's router asks a server for before it chooses one by the prompts it holds. A request rendered here and sent to
`/inference/v1/generate` gives the ids the request itself gives.

A few things a request asks of its reply are not in token ids or sampling. A render names them in `not_carried`, and `/inference/v1/generate` refuses a
request that has any, so that nothing asked is lost without a word: `tool_choice` where it forces a call, `tools` whose calls are held to a strict schema,
a form of the reply or a bound on its thinking where the model thinks first, and images or clips (`messages.content`). Send such a request itself.

## The API and the model in two processes

New. `glyd render` serves this API with the model running in another process: the text on one side, the tokens on the other. It loads no model and needs no GPU,
so the work of a request that is no model's (the chat template, the tokenizer, the readers of tool calls and reasoning, the clients' connections) can have
machines of its own, and one address can stand before several GPUs.

```bash
GLYD_API_KEY=ENGINES-KEY glyd serve MODEL --engine-api --host 10.0.0.5
GLYD_ENGINE_KEY=ENGINES-KEY GLYD_API_KEY=CLIENTS-KEY glyd render --engine http://10.0.0.5:8000 --host 0.0.0.0 --port 8080
```

It is the server of `glyd serve`, with the same routes, fields and refusals; each request's sequences go to an engine as token ids with every setting of their
reply (sampling, a form it is held to, log-probabilities, a bound on its thinking), and come back a token at a time.

- **The engines**: `--engine URL[,URL...]`, each a `glyd serve MODEL --engine-api`. A sequence goes to the engine that runs the fewest of this server's; where that
  one is not reached, or takes no more, to the next. One whose engine is lost after its first token ends with an error that says to try again. It does not
  choose an engine by the prompts its cache holds.
- **One release, one model**: an engine says its version and a digest of its tokens (`GET /v1/glyd/engine`). One of another version or another model is refused by
  name: at the start the program ends, later the engine is left out until it is right. Upgrade a front and its engines together.
- **MODEL** is left out where the engine serves a model of the Hub by its name; else give the folder or the name. The tokenizer, the template and the settings
  are read from this computer or downloaded; the weights are not.
- **Keys**: the engines are asked with the key in `GLYD_ENGINE_KEY`, and a client's own key is not passed on. An engine's `--key-policy` therefore sees one key, the
  front's: give `glyd render` the clients' rules. A request's `cache_salt` goes with it, so what each client's requests leave in the cache stays its own; an
  engine keeps a front's scopes apart from those of its own clients. `--scheduling-policy priority` is given to both.
- **Limits**: a key's `requests_per_minute`, `tokens_per_minute` and `priority`, `--max-in-flight`, `--max-concurrent-requests` and `--max-body-bytes` hold at the front.
  Prompt tokens the engine says it found in its cache are not charged; it says so for a request with a `cache_salt`, or where it is started with
  `GLYD_ENGINE_CACHED_USAGE=1`, and otherwise the whole prompt is charged. A key's `weight` is refused here, and the bounds of the queue and of a reply's time (`--max-queued-requests`,
  `--waiting-timeout`, `--running-timeout`) are given to the engines.
- **The engine's side** is off without `--engine-api`, guarded by the server's key, and refused at the start on an address other computers reach with neither a key nor
  `--tls-client-auth required` (`--insecure-no-auth` does not change that). The engine checks every token id and every number it is sent as it does its own
  requests'. `glyd render` shows no certificate of its own yet, so use a key with it. Over `http://` to another computer the token ids and the key are not
  encrypted, which is said at the start: use `https://` or a private network.
- **Not yet**: images, audio, LoRA adapters and the managed platforms' routes, each refused in words.
- **Health**: `/ready` is 503 while no engine is reached, `/health` says that this program is up, and `/metrics` has `glyd_render_engine_up{engine="N"}`, 1 where the
  Nth address of `--engine` is reached and in use. A client that goes away ends its sequence in the engine.

## gRPC for routers

`--grpc-port N` (`GLYD_GRPC_PORT`) also serves gRPC on port N, for a router that speaks it to its engines. The services are those of engines the routers know
already, message for message, so a router takes a Glyd server as one of them:

| Service | Who asks it |
| :--- | :--- |
| `vllm.Inference`: `Generate`, `GenerateStream` | vLLM's gRPC clients; NVIDIA Dynamo's sidecar (`dynamo-vllm-sidecar --grpc-endpoint HOST:N`) |
| `vllm.Control`: `GetServerInfo`, `GetModelInfo`, `Abort`, `ListLoras`, `GetKvEventSources`, `IsPaused`, `IsSleeping` | the same |
| `vllm.grpc.engine.VllmEngine`: `Generate`, `Embed`, `Abort`, `HealthCheck`, `GetModelInfo`, `GetServerInfo`, `GetLoads`, `GetTokenizer`, `SubscribeKvEvents` | Shepherd Model Gateway (a worker at `grpc://HOST:N`) |
| `grpc.health.v1.Health`: `Check`, `Watch` | any probe: Kubernetes' `grpc` probe, `grpc_health_probe` |

A request here is the HTTP API's request of the same fields: it takes its place in the same queue under the same bounds, finds the same cache, is counted in the
same metrics and logged beside the others, and a value the HTTP API refuses is refused here in the same words, with gRPC's code for the status (400 is
`INVALID_ARGUMENT`, 401 `UNAUTHENTICATED`, 404 `NOT_FOUND`, 429 `RESOURCE_EXHAUSTED`, 503 `UNAVAILABLE`). A client that goes, resets its stream or passes
its own deadline (`grpc-timeout`) ends its request at the engine.

- The address, the key and the certificate are the server's own. `--host` is the listener's too, and an address that is not this computer's own needs the key as the HTTP port does: a
  client sends it as the metadata `authorization: Bearer KEY`. The health checks need none. A Dynamo sidecar sends no key: run it beside the server, on the
  loopback address. With `--tls-cert` the port speaks TLS (HTTP/2 by ALPN), and `--tls-client-ca` asks the client for its certificate. With `--uds` there
  is no port, and `--grpc-port` is refused.
- A prompt is text or token ids for `vllm.Inference`, token ids for `VllmEngine`. The reply has its tokens' ids, their log-probabilities, ranks and candidates, the prompt's, and
  what ended it, as the request's options ask; each message's lists are as long as its tokens. A stream that asks for the prompt's log-probabilities is
  sent once it is whole.
- `structured_output`, `thinking_token_budget`, `bad_words_token_ids`, `cache_salt`, `priority`, `lora_name` and the sampling fields are read. A form or a budget waits for,
  or counts, the thinking the prompt left open: the router says so (`engine_reasoning_gate`), else the prompt's own tokens do.
- Refused in words, never passed over: media in the prompt, KV and encoder-cache transfer parameters, `bypass_prefix_cache`, a watermark, a data-parallel rank other than 0, a compressed
  message (`UNIMPLEMENTED`).
- What changes the server stays the account's own, over HTTP with its secret: `LoadLora`, `UnloadLora`, `Sleep`, `WakeUp`, `PauseGeneration`, `ResumeGeneration` and `Shutdown` are answered
  `PERMISSION_DENIED`, the weight updates `UNIMPLEMENTED`.
- `GetServerInfo` says `glyd-VERSION`, never a version of vLLM's, and the schema it reads (`proto_version` 0.6.0).
- Routing by the cache: `GetKvEventSources` names the ZeroMQ sockets of `--kv-events-zmq` and `--kv-events-replay` (The cache's events, below), which Dynamo's
  router subscribes to; `SubscribeKvEvents` streams the same events over gRPC to SMG. Both need `GLYD_ENGINE_KV_EVENTS=1`. `SubscribeKvEvents` gives the tokens of the prompts the cache holds
  to whoever has the server's key.
- `GetTokenizer` sends the tokenizer's files of the served model (and its chat template and configs, never its weights), so SMG needs no copy of the model.

`deploy/routers_check.sh MODEL` runs two servers behind each router on one computer with a GPU and checks what comes through: a chat's text and prompt are those of
the HTTP API, whole and streamed; a schema is kept; a conversation's next request goes where its start is cached; a client that goes ends its request; with a server
stopped the other answers. It passes with Dynamo 1.6.0 (`--router-mode kv`, and `--migration-limit 1` for the last) and SMG 1.17.1 (`--policy cache_aware`).

## Embeddings

`glyd serve` of an embedding model answers `POST /v1/embeddings` (OpenAI's form) and Ollama's `POST /api/embed` and `POST /api/embeddings`. A release is an
embedding model where its files say how its token rows become one vector: sentence-transformers' layout (`modules.json` with a Pooling module, whose
folder's `config.json` gives the mode, and a Normalize module after it, as `1_Pooling/config.json` and `config_sentence_transformers.json` hold them), or a
`pooling` key in its `config.json`. The modes are sentence-transformers' (`cls`, `mean`, `max`, `mean_sqrt_len_tokens`, `weightedmean`, `lasttoken`); a
`default_prompt_name` puts its prompt before every input. A model whose config says `is_causal: false` reads every token of an input from every other, after
it too: such an input runs in one pass of at most the prompt chunk's tokens on a GPU, and up to the context where each layer is one attention over a cache of every position (EmbeddingGemma 2, and the plain dense kind with its keys and values in bf16): a longer input then runs layer by layer over its chunks, every chunk's keys of a layer written before any of its rows reads them (on the CPU backend, `--device cpu`, of up to the context's). An input may hold images where the release has a vision tower this engine runs (Nemotron 3.5 Embed's, Pixtral's inside Mistral 3's wrapper; on an NVIDIA GPU): an image is resized and normalized as the release's own processor does, at the release's own longest side unless `--image-pixels N` sets another bound (a vector is compared with others made at the release's size), its rows take the places of its tokens in the chat template's text, and an input that holds one runs in passes of its own. The inputs of the requests that wait share the GPU's passes, several to a pass (a sequence's place each, a prompt chunk's tokens in all), each input's vector the same bits as it gives alone (an embedding pass multiplies as exact replies do); the inputs that came while a pass ran share the next, and an input may be told to wait for others to fill a pass, at most `--embed-batch-wait` (0 ms by default: on an L4 a 2 ms wait took a lone request from 4.6 ms to 6.8 ms and eight clients at once from 16.7 ms to 15.4 ms), and the passes take turns with the replies of a model that writes text. The engine gives each token's final normed hidden state; the pooling, the
normalisation and a cut are made on the host in f32. sentence-transformers' Dense modules after the pooling are read too (each its folder's `config.json`
and `model.safetensors`: `in_features`, `out_features`, `bias`, `activation_function` Identity, Tanh (its default) or Sigmoid), run on the host in f32 with
f64 sums; the vector's width is the last one's outputs. Releases read: the plain dense kind (Llama, Mistral, Qwen layouts, and Ministral 3 alone or inside
Mistral 3's wrapper, where it reads both ways: its texts, and its images by the wrapper's Pixtral tower), and EmbeddingGemma 2 (an encoder by its type: every token read
from every other, its sliding layers' window on both sides of a token, its per-layer inputs, and its projection after the final norm made after the mean
pooling, before the Normalize module; its text alone). A Pooling module that says `include_prompt: false` leaves an input's first tokens out of the pooling, as many as sentence-transformers leaves out (its prompt's tokens alone, less a special token the tokenizer adds after a text, where it adds one: sentence-transformers' count); a prompt a chat template renders (`/v2/embed`'s `inputs`) is then refused in words. ModernBERT's class is read too (an encoder by its
type: every token read from every other, its sliding layers' window on both sides of a token, no position past the rotary's), stored in bf16, float16 or
32-bit floats (the last two rounded to bf16 as they are read); its text is tokenized whole up to the model's own length, whatever truncation its
tokenizer.json was saved with. Not read yet: several modes side by side, and encoders of the older BERT class (learned positions, a norm after each block).

- `/v1/embeddings`: `input` a string, a list of strings, a list of token ids or a list of such lists; or vLLM's chat form in its place, `messages`: one
  conversation of at most 64 messages, each a string or text and `image_url` parts (at most 64), rendered by the model's chat template into one input, so
  one vector (a prompt is its system message: `input_type` beside it is 400); `encoding_format` `float` (the default) or `base64`
  (each vector's little-endian f32 bytes); `dimensions` where the release says its vector may be cut (`matryoshka_dimensions` or `is_matryoshka` in
  config.json, as vLLM reads them; the first dimensions, normalised again), refused in vLLM's words otherwise; `add_special_tokens` (vLLM's, true unless
  set); `input_type`, the name of one of the release's prompts (`config_sentence_transformers.json`'s `prompts`, as vLLM's `/v2/embed` reads them), put
  before each text in place of the default (`passage` is taken for `document` where the release names no `passage`, as NVIDIA's embedding API calls it);
  a name the release does not give is 400 with the names it does. The answer is OpenAI's (`object` `list`, `data` with each `embedding` and its `index`,
  `model`, `usage` with `prompt_tokens` and `total_tokens`). An input past what the model takes is 400 with the count.
- `/v2/embed` (Cohere's form, as vLLM serves it): `texts` (a list of strings) or `inputs` (a list of `{"content": [{"type": "text", "text": ...}, ...]}`,
  at most 64 parts an input, rendered by the model's chat template as a user message, with a system message of the named prompt, then the tokenizer's
  special tokens where the template wrote none of its own); or `images` (a list of
  data: or http(s) URLs, each an input of the one image). An image part is `{"type": "image_url", "image_url": {"url": ...}}`, read as a chat's is (the
  same limits on its size, its count an input and where it may be fetched from: see Requests); a model that reads text alone refuses `images` and image
  parts, 400 in words. `input_type` names one
  of the release's prompts as above: with `texts`, the prompt is typed before each text and the tokenizer's special tokens added, as `/v1/embeddings` and
  the release's sentence-transformers recipe make it, so a text's vector is the same on both routes (vLLM renders the chat template there, which gives
  EmbeddingGemma 2's prompt and text without its `<bos>` and `<eos>`). `embedding_types`, at most four of `float` (the default),
  `base64`, `binary` and `ubinary` (one bit a dimension, 1 where the value is not negative, eight to a byte from the highest bit; `binary` each byte less
  128; the width a multiple of 8); `output_dimension` as `dimensions` above; `truncate` `END` (the default: the first tokens kept), `START` (the last kept)
  or `NONE` (400 past what the model takes, or past `max_tokens`); `max_tokens` the most tokens kept (a cut that would leave part of an image out is 400:
  a text is cut, an image is not). The answer is `{"id", "embeddings": {TYPE: [...]},
  "texts" (with `texts`), "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens", "image_tokens"}} (the tokens that are images' rows apart from the others), "response_type":
  "embeddings_by_type"}`. The inputs of a request are bounded as `/v1/embeddings`' are (413).
- `/api/embed`: `input` a string or a list; `truncate` (true unless set: an input past what the model takes is cut to it, else 400); `dimensions`. Every vector
  is normalised, as Ollama's are. The answer has `model`, `embeddings`, `total_duration`, `load_duration` and `prompt_eval_count`.
- `/api/embeddings` (Ollama's older route): `prompt`, one vector, the model's own, as `{"embedding": [...]}`.
- `/invocations` with `input` is `/v1/embeddings`. `/api/show` says the model's `capabilities` are `embedding`.

An embedding model writes no text: a chat, a completion, a Messages or Responses request and Ollama's chat and generate are 400 in words, in each API's
form. A model that writes text refuses the embedding routes the same way: its hidden states are not pooled for it. The start says the pooling, the
direction and the most tokens an input may have.

## Rerankers

A reranker is a release whose files say a score head: sentence-transformers' CrossEncoder (`config_sentence_transformers.json` says `model_type`
`CrossEncoder`) of a Transformer module, a Pooling module and Dense modules after it, the last giving one score a label (config.json's `id2label`). Its
scores are put through the release's `activation_fn` (torch's Identity, Sigmoid, Softmax or Tanh; where the release says none, a sigmoid for one label and a
softmax for more, as sentence-transformers and vLLM take them) unless a request asks for them raw. A query and a document are laid out as the release says:
where its Transformer module takes messages (`sentence_bert_config.json`'s `message` modality), a `query` message and a `document` message are rendered by
the release's chat template and tokenized with no special tokens added, as its transformers recipe does; the pair is one input, read in one pass where the
model reads both ways, pooled, and scored on the host in f32. Releases read: the layouts of Embeddings above, Ministral 3 inside Mistral 3's wrapper among
them (its vision tower and projector stay closed, as a pair is two texts here, and the class's own copy of the score head is left unread: the head is
the Dense module's). A
release with no `message` modality takes its tokenizer's two texts: the query and the document in the tokenizer's own template for a pair, special tokens
and all; cut (`truncate`), the longer of the two loses its last tokens first. A score head that is the checkpoint's own is read where the config's class is a
`*ForSequenceClassification` and no module says a pooling: ModernBERT's (`head.dense`, its activation, `head.norm` and `classifier`, after the pooling
`classifier_pooling` says), and any other's one matrix (`score.weight`) on the last token, as transformers scores it. Its activation is the one the
release's sentence-transformers files say, else config.json's `sentence_transformers.activation_fn`, else a sigmoid for one label and a softmax for more. Not
read yet: images in a query or a document.

- Reranking (`/v1/rerank`, `/rerank`, `/v2/rerank`, `/reranking`, `/v1/reranking`; the shape by the key that carries the documents, as llama.cpp's server
  reads it): Jina's and Cohere's (`query`, `documents`; a text is a string or `{"text": ...}`) answered `{"id", "object": "list", "model", "usage":
  {"prompt_tokens", "total_tokens"}, "results": [{"index", "document": {"text"}, "relevance_score"}]}`, the document left out where `return_documents` is
  false; TEI's (`query`, `texts`) answered with the list of `{"index", "score"}` alone, each with its `text` where `return_text` is true. The results are
  ordered by score, the highest first (equal scores in the documents' order); `top_n` keeps that many (0 or none: every document, as vLLM reads it; below
  0: 400). `use_activation: false` (vLLM's) or `raw_scores: true` (TEI's) gives the raw scores; `truncate: true` (TEI's) cuts a pair past what the model
  takes to it, which is 400 otherwise. SGLang's answer to `/v1/rerank` (a bare list of `score`, `document` and `index`) is not given: its clients read the
  Jina form.
- `/score` and `/v1/score` (vLLM's): the pairs of `text_1` and `text_2` (or `queries` with `documents` or `items`, or `data_1` with `data_2`), each a string
  or a list: one against each of the other, or as many on each side, each with its own. The answer is `{"id", "object": "list", "created", "model",
  "data": [{"index", "object": "score", "score"}], "usage"}` in the pairs' order; `use_activation` as above. SGLang's scoring of a generative model's
  label tokens (`label_token_ids`) is 400 with what to use instead (`logprob_token_ids` on `/v1/completions`).
- `/classify` and `/v1/classify` (vLLM's and SGLang's): each input's scores by label. `input` a string, a list of strings, token ids or lists of them (the
  tokenizer's special tokens added to a text unless `add_special_tokens` is false), or a chat's `messages` rendered by the template (none added unless
  asked: a reranker's `query` and `document` messages are its pair). The answer is `{"id", "object": "list", "created", "model", "data": [{"index",
  "label", "probs", "num_classes"}], "usage"}`, `label` the best one; `probs` are the activated scores unless `use_activation` is false.

A model that writes text answers `/v1/score` (and `/score`) as SGLang's does where the request names `label_token_ids`: for each of `items`, the
probabilities of those tokens as the next token after `query` and the item (`item_first: true`: the item, then the query), one pass a sequence
and no decode. `query` and each item are a text or a list of token ids (a text query takes the tokenizer's special tokens, a text item none);
`label_token_ids` is one list for every item or a list an item (1 to 256 tokens; at most 1,024 items). A row holds each label's probability in
the model's whole distribution; with `apply_softmax: true` it is the softmax of the labels' log-probabilities over `temperature` (which needs
`apply_softmax`), and `return_token_logprobs: true` gives the log-probabilities too. Answered `{"scores": [[...]], "token_logprobs", "model",
"usage", "object": "scoring"}`. Refused in words: SGLang's embedding overrides, pooled hidden states and its scoring at a token's every place.

Started with `--rerank-answer sglang`, the server answers a `documents` request as SGLang's `/v1/rerank` does: a bare list of `{"score",
"document", "index", "meta_info"}`, the document's text as a string where `return_documents` is not false, the highest first.

An embedding model's vectors are also at vLLM's `POST /pooling` (the embeddings route's request with `task` `embed` or none; answered
`{"id": "pool-...", "object": "list", "data": [{"index", "object": "pooling", "data": [...]}], "usage"}`; its tasks of a vector or a class a
token, plugins and the chat form are refused in words) and at SGLang's `POST /encode` (`text`, a string or a list of strings, or `input_ids`;
answered `{"embedding": [...], "meta_info": {"id", "prompt_tokens"}}` for one input and a list of those for several).

An embedding model answers the reranking and `/score` routes too, with the cosine of the two texts' vectors (vLLM's bi-encoder scoring; each text read
once), and refuses `/classify` (it has no labels). A reranker gives no vectors (the embedding routes are 400 in words) and writes no text; `/api/show` says
its `capabilities` are `rerank`. A model that writes text refuses the rest of these, 400 in words. The start says the layout, the pooling, the labels and the
activation, and the most tokens a pair may have.

## Tool calls and thinking by family

The server reads each family's tool calls and reasoning from the markup its chat template shows the model, and gives them as OpenAI's `tool_calls` and `reasoning_content` and Anthropic's `tool_use` and `thinking` blocks, whole
and streamed (a call's name when it is complete, its arguments as they are written; the thinking as it comes; a chunk's `tool_calls` has one entry for each call, its id and name
with whatever arguments the chunk carries, as OpenAI and vLLM stream them: LlamaIndex reads a chunk's first entry alone). One parser reads every family: a family's markup is a row of a table (`tools::Row`: the shape of
its calls with their marks, how a value is typed, the marks of its thinking), and the opening of a forced call and its grammar come from the same row. Kimi-K3, Gemma 4 and Muse have a reader
(`glyd-engine/src/reader.rs`) for the channels, messages or tags around their calls; it passes the calls on in their row's shape. [Adding a family's row](tool-call-rows.md) says how a new family is added.
A template that takes tools gets a row derived from it: the server renders the template with a call in the assistant's turn and without one, and reads the call's marks, its shape
and the marks of the thinking from the difference (`Chat::derive_row`). The derived row serves Qwen3, Qwen3.5 to Qwen4, Nemotron 3, LFM3-VL, MiniCPM-V, MiniCPM5, GLM-5.3 and
DeepSeek-V4 and V4.1; for each but MiniCPM5 it is, mark for mark, the row the table held before (a test holds them equal). A written row of the table serves a template where it says
more than the derivation (Ergo's thinking's close, Granite Vision's new line before a call kept as text) or where nothing can be derived (Muse's). A template that takes tools but
writes no call the server can read has no row, whatever marks it names: a request with tools is refused with a sentence that says why, and `/v1/glyd/info` says it in
`tool_calls.refused`.

| family | tool calls | reasoning | forced calls (`tool_choice`) |
| :--- | :--- | :--- | :--- |
| Qwen3, Qwen3-Coder | hermes `<tool_call>{json}</tool_call>` | `<think>` | grammar, or the prompt opens the call |
| Qwen3.5, Qwen3.6, Qwen3.8, Nemotron 3 | XML `<tool_call><function=NAME><parameter=KEY>`, typed by the tool's schema | `<think>` | grammar, or the prompt opens the call |
| GLM-5.3 | `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>` | `<think>` | grammar, or the prompt opens the call |
| DeepSeek-V4 | DSML `<｜DSML｜tool_calls>` blocks | `<think>` | grammar, or the prompt opens the call |
| Kimi-K3 | its tags (`xtml::Xtml`) | the think channel | grammar of its tags; the prompt opens the call |
| Gemma 4 | `<|tool_call>call:NAME{key:<|"|>text<|"|>,...}<tool_call|>` (its row of the turn markups, `tools::Turns::gemma`) | `<|channel>thought\n...<channel|>` | grammar of its call syntax; the prompt opens the call |
| Muse | ATEM `<atem:function_calls>` blocks in a message to the tool (`tools::Turns::muse`), typed by the schema | a message to `self` | grammar of the block; the prompt opens the message and the block |
| Inkling, Inkling 2 | a block `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>` under `<|message_model|>` (`tools::Turns::inkling`) | a `<|content_thinking|>` block | grammar of its blocks, derived from its template (the name before the block and again in its compact JSON); the prompt opens the block, or the call to its arguments |

A mark that is a special token of the model's tokenizer (a family whose tokenizer has `<tool_call>`, `<arg_key>` or `</think>` as one) is read by its id, as vLLM's
token-id terminals are: the mark is the token the model writes, not the same characters written as text (a reply that writes `<tool_call>` in its answer is that
answer, no call), and it is read whether or not the reply's text leaves out the special tokens, so a thinking whose closing mark is a special token is split from the
answer with `skip_special_tokens` on. Where such a token comes outside a call or a thinking, the client is sent its name, or nothing where the special tokens are
skipped; a stop string that names one stops at its token. The grammar of a call writes such a mark as its token and the calls' grammar starts at the opening
mark's token (Calls held to their schemas, below). `/v1/glyd/info` lists them in `tool_calls.by_id`. Gemma 4's, Muse's and Kimi-K3's readers read their markup as
text, as before.

Qwen3.8-27B and Qwen3.8-Flash-Next ship the same chat template. A family's test (`glyd-engine/src/families.rs`) renders a conversation with a call and a reasoning through its real chat template and reads both back, whole and in pieces of every size, and again token by token through the server's reader, reasoning split and tool parser with the deltas a client sees; the GPU job serves Gemma 4 at kestrel and runs the client checks against it. Where a call is forced by the prompt alone (the strict level `off`, or a
tokenizer that makes no grammar), the model's own arguments are not held to the tool's schema by a grammar.

### Calls held to their schemas: the strict level

A grammar made from the family's row holds a call's arguments to the tool's JSON schema: the function is one of the request's tools (several tools make one grammar
that is the choice among them), a text value is text up to its closing mark, any other value is JSON of the property's schema. The parameters are held as the JSON
grammar holds an object of the schema (`response_format`): in the order the schema lists them, each key its `required` names there and none twice; a value's own
object holds its `required` and `additionalProperties`. A call in a markup of parameters (XML, GLM's keys and values, DSML, ATEM, Kimi-K3's tags) has no key the
schema does not list (a required key it does not list is text); a JSON call takes other keys where the schema's `additionalProperties` lets it, as `response_format`
does. A forced call's grammar goes on from
the opening the prompt ends with. A call the model makes of its own accord is held from its opening mark: the reply's free text has no mask, the grammar starts at the
call's opening mark (whatever token writes it; a mark that is a special token, its token alone), and lets go of the reply at the call's closing mark, so the model may
write more text or call again (each call held anew); a mark inside the thinking starts nothing. A mark that is a special token of the model's is written by the grammar as
that token (llguidance's `<[ID]>`), and a text value that a special token ends is any text up to it. Muse's and Kimi-K3's calls are held this way, forced or not: the grammar lets go after the ATEM block or the tools'
tags, where the family ends its message with tokens of its own (Kimi-K3's grammar is of its tags as the model writes them, each call's `index` written as 1). Gemma 4's
calls are held this way too, in its own call syntax (below).

Gemma 4 writes a call as a function with its arguments in a syntax that is not JSON: `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3,more:{...},list:[...]}<tool_call|>`,
a text between its quote marks with nothing escaped, a key bare. The JSON grammar cannot hold that, so the server writes the tool's JSON schema in the syntax
(`glyd-engine/src/constrain/func.rs`), at every level the other families have: a forced call from the opening the prompt ends with (`call:`, or the function's name and
brace), a call the model makes itself from its `<|tool_call>` mark, the envelope alone at `function`. What is written:

- `type` (one or a list, and `nullable`), `enum` and `const` (any JSON value, written in the syntax);
- an object's `properties` and `required`: the keys in the order Gemma 4's template writes them (sorted without regard to case), each required one there, and no key
  the schema does not list; an object that lists none takes any keys, or with `additionalProperties` a schema for every value; `additionalProperties: false` none;
- an array's `items`, `prefixItems`, `minItems` and `maxItems`;
- a number's `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` and `multipleOf` (a number is written as JSON writes it);
- `anyOf`; `oneOf` whose alternatives are each a `type` of its own; `allOf` of one schema; `$ref` into the tool's own parameters (`#/$defs/...`), a schema that
  names itself too.

A keyword the syntax cannot hold is refused, never left out: a request whose call would be held to such a schema is answered 400 with the tool, the keyword and
where it is, since a call held to less than its schema would pass for one held to it. These are `pattern`, `minLength` above 0 and `maxLength` (a text is written as
it is between the quote marks), `uniqueItems`, `contains`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, the `dependent*` keywords, `not`,
`if`/`then`/`else`, `allOf` of several schemas, `oneOf` of alternatives that could meet, `additionalProperties` beside listed `properties` (a key outside the
listed ones could not be told from a listed one), a `$ref` out of the tool's parameters, a text or a key that holds the quote mark itself, a function's name with
white space or a brace, parameters that are not one object's schema, a schema nested more than 64 deep, and tools that make more than 4,096 rules. `format` is the
annotation JSON Schema says it is and holds nothing. A schema is read only where it is held: at `off`, or for a call held to its envelope alone, nothing is refused.
The other families hold a text parameter as text up to its closing mark, as before, whatever its `pattern`. Gemma 4's reader reads every call this grammar takes:
tests hold the two together by calls written at random and by random walks through the grammar (`constrain/func.rs`), on the test engine with Gemma 4's own chat
template and a test tokenizer that has its marks as special tokens. No Gemma 4 model has been run with it.

`--tool-strict LEVEL` (`tool_strict` in the config file, `GLYD_TOOL_STRICT`) says how strictly the server holds calls:

| level | a forced call (`tool_choice` required or a function) | a call the model makes of its own accord |
| :--- | :--- | :--- |
| `off` | opened by the prompt, not held | not held |
| `forced` (the default) | held | held where a tool of the request says `"strict": true` |
| `function` | held | held to its envelope: the call's markup and a function of the request, its arguments free (a tool that says `"strict": true` has its arguments held to its schema) |
| `all` | held | held, but where every tool of the request says `"strict": false` |

A request's own `strict` (OpenAI's field on a tool's `function`) is honoured within the level: at `forced` it asks for its calls to be held, at `function` it holds its
tool's arguments too, at `all` it frees them, and at `off` nothing is held. With the level `off` the server holds no call, so a forced call's arguments are the model's own.
At `function` an argument the schema has not, or a value of another type, goes through, and the reader reads it as it reads any (a value of a key the schema has not is
text); a function the request has not cannot be written. `/v1/glyd/info` says the level in `tool_calls.strict`.

vLLM's `--tool-strict-level` has three levels, `auto`, `function` and `parameter`, each a floor over a tool's own `strict`. Glyd's map to them so:

| vLLM | Glyd | where they differ |
| :--- | :--- | :--- |
| `auto` | `forced`, the nearest | vLLM's family grammars (its structural tags) hold a forced call's envelope, and its arguments only where the tool says `"strict": true`; Glyd's `forced` holds a forced call's arguments to the schema always |
| `function` | `function` | the same level: every call's envelope, a strict tool's arguments; Glyd's `function` holds a forced call's arguments to the schema as `forced` does, where vLLM's holds them only where the tool says strict |
| `parameter` | `all`, the nearest | vLLM holds every call's arguments to the schema even where a tool says `"strict": false`; Glyd's `all` frees the calls where every tool says so |
| (none) | `off` | vLLM turns its family grammars off in its environment (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`), not with a level |

`--tool-strict function` is vLLM's name and level. vLLM's `auto` and `parameter` are not read as `forced` and `all`: they would hold some calls otherwise than vLLM
does, so a server given them refuses to start and says why and which level is nearest.

## Tools the server runs

New, and off by default: the server runs a model's tool calls itself only where the config file lists tool servers ([the config file](config.md), `[mcp]`; [how to set
it up](guide/src/server-tools.md)). Without them every request is read and answered as the rest of this page says.

With them, a request to `/v1/chat/completions` or `/v1/responses` offers the model the allowed tools of the connected servers beside its own `tools`, each as
`SERVER__TOOL` (a tool of the request under the same name is the request's). Where the reply calls one, the server runs the call, puts the result after the
reply as a tool's message, and the model goes on in the same request, until a reply calls none of them. A reply that calls a tool of the client's own ends the
request with `tool_calls`, as always; calls of the server's tools in that same reply are not run. The tools are not offered to a request with `tool_choice: "none"`,
`n` above 1, a form for the reply (`response_format`, `structured_outputs`, a grammar), to a managed platform's routes, or to a model whose template takes no tools.
`tool_choice` holds for the first reply; those after it choose freely.

**Bounds.** Each request has `max_calls`, `max_seconds` and `max_bytes` (`[mcp]`), and each call its server's `timeout`. A call that fails or takes too long is told
to the model as an error, and the model goes on. A bound that is reached ends the request with what there is, `finish_reason` `length`, and a status that names it:

| status | what ended the calls |
| :--- | :--- |
| `completed` | nothing: the model answered |
| `max_tool_calls` | `max_calls`, or the request's own `max_tool_calls` (`/v1/responses`), which may ask for fewer |
| `max_tool_seconds` | `max_seconds` since the request began |
| `max_tool_bytes` | the results together are past `max_bytes`; the one that went past is not kept |
| `max_tokens` | the tokens the request allows are used: `max_tokens` counts all its replies together |
| `max_context` | the conversation with the results no longer fits the context |

**`/v1/chat/completions`.** The message has the text of all the replies, a blank line between them, and the usage counts every one, the prompt of each with it. Where calls were made the
answer has `server_tools`: `status`, `run` (how many were run) and `calls`, each with `id`, `server`, `name`, `arguments`, `status` (`completed`, `failed`, `not_run`) and `output`. A stream
has a chunk with `server_tool_call`, the same fields and an empty delta, as each call begins (`in_progress`) and ends, and `server_tools` without `calls` in the chunk that has the `finish_reason`.

**`/v1/responses`.** Each call is an output item `mcp_call` (`server_label`, `name`, `arguments`, `output` or `error`), streamed as `response.output_item.added`,
`response.mcp_call.in_progress`, `response.mcp_call_arguments.delta` and `.done`, `response.mcp_call.completed` or `.failed`, `response.output_item.done`. A bound makes the response
`incomplete` with the status above as `incomplete_details.reason` (`max_output_tokens` for the tokens). A tool `{"type": "mcp", "server_label": "NAME", "allowed_tools": [...]}` in the request
offers that server's tools alone, or those of them it names; it names a server the operator has listed, and one with `server_url`, `connector_id`, `headers`, `authorization` or an approval is 400.

**What a tool gives back** is text to the model: its text parts, and a name in brackets for a picture or another kind of part. A special token of the model's written in it is broken up
by a space, so it cannot end the message it is in. A tool server that ends is started or asked again after 5 seconds, then at longer waits; its tools are not offered meanwhile, and a call is never sent twice.

## Fill in the middle

`POST /v1/completions` with `"prompt"` (the text before the cursor, one string) and `"suffix"` (the text after) is written with the model's own tokens, `<|fim_prefix|>BEFORE<|fim_suffix|>AFTER<|fim_middle|>`
(or StarCoder's `<fim_...>`, DeepSeek-Coder's `<｜fim▁begin｜>`), and the reply is the text between. A model whose tokenizer has none of them refuses `suffix` with 400.

## /v1/glyd/info

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" http://127.0.0.1:8238/v1/glyd/info
```

From the record (served by its Hub name; the file list cut to two of sixteen):

```json
{"object":"glyd.info","api":"glyd-serve/1",
 "build":{"version":"0.32.1","commit":"86530a29ad1096f8f116aab2578b1a911c64217d","development":true},
 "model":{"id":"Qwen/Qwen3.5-9B:linnet","repo":"glyd/Qwen3.5-9B-linnet","revision":"073a2132abeaa41c119678b9687092871521eb4d",
          "source":{"repo":"Qwen/Qwen3.5-9B","revision":"c202236235762e1c871ad0ccb60c8ee5ba337b9a"},"made_by":"glyd 0.29.3",
          "files":[{"name":"glyd.json","bytes":92205,"sha256":"85b27d2d4a7d31f9c3493a3dbf5f00f00469e0c67b917e8f1374900d674cc671"},
                   {"name":"model-00001-of-00007.safetensors","bytes":1004449488,"sha256":"ea1b678c4787351b59de96915373a4a2aecc9eea49df70a64baf707b3e6f3830"}]},
 "level":{"requested":"linnet","effective":"linnet","lossless":false},
 "precision":{"weights":"linnet level: about 5.5 bits per weight, not lossless","activations":"bf16","sums":"fp32","kv":"bf16",
              "state":"fp32 (the delta rule's), bf16 (the convolution's)"},
 "device":{"ordinal":0,"name":"NVIDIA GeForce RTX 4080 SUPER","compute_capability":"8.9","cuda":"13.2","driver":"595.91.07"},
 "limits":{"context_tokens":4096,"concurrency":1,"max_choices":64,"max_body_bytes":16777216,"max_header_bytes":65536,
           "max_headers":256,"max_connections":null,"read_timeout_seconds":30},
 "fields":{"read":[...38],"no_effect":[...12],"refused":[...38]},
 "state":"ready","error":null,"requests":{"running":0,"cancelling":0},
 "memory":{"gpu":0,"measured_at":1792451421.629,"engine_bytes":6987473708,"weights_bytes":6200345608,"kv_bytes":134217728,
           "state_bytes":51511296,"scratch_bytes":601399076,"peak_bytes":6987473708,"peak_at":1792451421.367,
           "peak_since":1792451419.173,"device_total_bytes":16717119488,"device_free_bytes":7039418368,
           "not_counted":["the CUDA context and the kernels' code","cuBLAS's own workspace","the computer's memory"]}}
```

- `info_version` (not in the record above; an answer without it is version 1) is 21 and one more for each field added since (The fields and their versions, below,
  gives each field's). A field added after 21 has no number of its own: a client tells it by its key. Version 2 gave the answer the fields of Server properties, below, and
  `system_fingerprint`; version 3 adds the operator's defaults for the chat template (`defaults.chat_template_kwargs`, `defaults.reasoning_effort_map`), the default
  budget of a reply's thinking (`defaults.reasoning_budget`) and `operator` among the values of `chat_template.source`; version 4 the order of the samplers (`defaults.samplers`) and `gbnf` among the `reply_forms`;
  version 5 whose row reads the tool calls (`tool_calls.row`), why a request with tools is refused (`tool_calls.refused`) and the strict level (`tool_calls.strict`);
  version 6 whether log-probabilities name their tokens by id where a request does not say (`defaults.return_tokens_as_token_ids`), and `prompt_logprobs` leaves
  `refused`; version 7 how the weights were read and held (`load`, below); version 8 the marks found by their ids (`tool_calls.by_id`) and the cap on a place's
  log-probabilities (`defaults.max_logprobs`). It is one more for each field the answer gains; `api` stays `glyd-serve/1`, since a client of the fields before
  reads them as before.
- `load` (version 7): the load mode (`mode`: `auto`, `mmap`, `lock`, `direct`; Load modes, above) and what it chose (`uncached`: the GPU's weights read past the page
  cache; `lock`: the host tier's mapped weights locked), `locked_bytes` (what the load's locks hold in RAM now: what `lock` locked, never the pinned memory) and
  `lock_refused_bytes` (what a lock was not taken for: the limit, or the system's refusal), `pinned_bytes` (the pinned host memory the process holds now: the
  driver's, page-locked whatever the mode, and not counted in `locked_bytes`; `fit --json`'s `load` names the plan's two numbers the same),
  `host_weights_bytes` (the weights the plan keeps in the computer's memory: the experts and the layers the graphics card does not hold; 0 where it holds all),
  `lock_limit_bytes` (null where the system sets no limit) with `lock_limit` (what sets it, in words), and `warnings` (each lock that did not take, why, and how to
  raise the limit), and `parts` (added after the record: where the last load's time went, seconds by the name of each part, in the order the parts first
  ended; they add up to the time from the program's beginning, or from the wake's, to the end of the last one: `program`, `gpu` (the driver and the GPU found),
  `files` (found, downloaded or packed), `plan`, `kernels` (loaded by the driver), `read` (the weights, as the load waits for them), `copy` (to the GPU),
  `pin` and `host_rows` (the experts kept in the computer's memory: copied to pinned memory, and laid out for the processor beside it), `executor`, `first_reply` (a model's first
  start on a GPU times a reply), `tokenizer` and `server` (the cache's memory, up to where it listens); a part a load does not have is absent).
- `model.recognised_from_files` (version 18): true for a model no description builder takes whose files were recognised by their structure (a pre-norm
  decoder of the layer kinds the engine has, read from its config.json and its safetensors' headers); `model.note` then says so in words: recognised from its
  files, this family has no entry in Glyd and has not been checked against a reference. Its `level.lossless` is false at every level: its weights are the
  release's, and nothing more is claimed of what is computed with them. Both are false and null for every other model.
- `system_fingerprint` (not in the record above, added after it) is the one every reply carries (The fingerprint, below).
- `instance_id` (added after the record): a random UUID (version 4) made once a process, the same in every answer until the process ends (SGLang's server info
  has one): a client or a router that sees another knows the server started again rather than that it reconnected to the same one.
- `limits.max_output_tokens` (added after the record): the most a reply may be, the context but the one token a prompt is at least.
- `limits.max_connections` is the connections the process's listeners hold at once: 50,000, or fewer where the open-file limit is lower (Connections, below); the record's null is of a build that said it had none.
- `limits.max_body_bytes` is the body's bound, the operator's where `--max-body-bytes` sets it.
- The operator's bounds of the requests (version 10; Limits, below): `limits.max_in_flight` (8,192 unless `--max-in-flight` says), `max_concurrent_requests`,
  `max_queued_requests`, `max_queued_tokens`, `waiting_timeout_seconds` and `running_timeout_seconds`, each null where there is none (the default).
- `limits.scheduling_policy` (version 11; The scheduler, below): `fcfs` (the default) or `priority`, the order the requests are served in.
- The queue's further bounds and orders (version 20; Limits and The scheduler, below): `limits.first_token_target_seconds`, `kv_free_floor`,
  `wait_cap_seconds`, `priority_preemption_threshold` and `key_rules` (the number of keys `--key-policy` names), each null where it is not set;
  `admission_order` (`fcfs` unless `--admission-order` says) and `admission_aging_seconds` (10 unless `--admission-aging` says).
- The Responses API's store of finished responses (version 12; /v1/responses, above): `limits.stored_responses` (0, none kept, unless
  `--responses-store` says), `stored_response_bytes` (256 MiB unless `--responses-store-bytes` says) and `stored_response_idle_seconds` (1,800 unless
  `--responses-store-ttl` says; null: no time).
- `build.commit` is what the build was given in GLYD_SOURCE_COMMIT (a release's build, release.yml, gives the tag's); null where it was given none.
- `model.id` is the name the model is served by, the one every answer's `model` and `/v1/models` give: as it was given, a GGUF repo's file
  (`REPO-GGUF:Q4_K_M`) and a quantized checkpoint (`ORG/NAME-GPTQ`) too, never the folder of the cache read for them.
- `model.repo` and `revision` are read from the Hub cache's layout (`models--ORG--NAME/snapshots/REV`); null for another directory.
  `source` and `made_by` are glyd.json's: the model the level was made from, at its revision, and the Glyd that made it (a GGUF's or a
  quantized checkpoint's source is named as it was given).
  `gguf_quantized` (version 14) is null but for a model read from a quantized GGUF file: then it lists the file's quantized types
  (`Q4_K (133 tensors), Q6_K (17 tensors)`), `level.lossless` is false at every level and `precision.weights` says the weights are the
  file's, decoded and held as bf16: as lossy as the file, not the release's.
  `checkpoint_quantized` (version 16) is the same for a model read from a quantized safetensors checkpoint: its stored form and how many
  matrices it holds so (`AWQ INT4 (294 matrices)`, `MLX affine INT4 (groups of 64) (295 matrices)`), with `level.lossless` false and
  `precision.weights` saying the weights are the checkpoint's, decoded and held as bf16; or, of an MLX checkpoint on a Mac's GPU, held and multiplied
  as its files store them (its weight files are then in `files`).
  glyd.json holds each tensor's SHA-256 too. A file's `sha256` is the cache's blob name where the file is a link to one
  (the download checked it), else the file read at the start where it is 64 MiB or smaller, else null.
- `level.requested` is the tag, `--lossy` (kestrel), or a glyd/NAME-LEVEL name; null where nothing asked for one (a
  directory runs at its own level). `effective` is the level loaded.
- `precision`: `sums` is the products' accumulation. `kv` and `state` are null for a model across several GPUs, which does not say. `kv` is the format the keys and values were loaded in:
  `bf16`, or `12-bit` where the engine holds them in the lossless 12-bit pages (`GLYD_KV=lossless`, where the plan took them: the plan's `kv_format`). The `costs` profile below counts the keys and values in bf16, its formula, whichever pages are loaded.
- `fields`: `read` are the request fields this server reads (some values of some are refused, below), `no_effect` change
  nothing here, `refused` are refused when set to anything but null or the value that means "not asked" (false, 0, []). The record's lists had 38, 12 and 38
  names; this tree's have 79, 12 and 19 (`DONE`, `NO_EFFECT`, and `NOT_DONE` with `CONSTRAINED`, in `glyd-engine/src/server.rs`; `priority` among the
  refused where the server serves in arrival order), and 80, 12 and 18 where it serves by priority (`priority` among the read).
- Times are Unix seconds, to the millisecond.
- `memory.devices` (not in the record above, added after it): the engine's buffers by GPU, one entry a CUDA context the engine opened or held a buffer
  in (`gpu`, `engine_bytes`, `peak_bytes`, `peak_at`); `engine_bytes` and `peak_bytes` above are every GPU's together.
- `costs` (not in the record above, added after it): the model's cost profile at the level, as `glyd-engine costs DIR` prints it, with `allocated` (the
  engine's counters at load) beside the sizes from the files: what each layer holds by component, the bytes a decoded token reads, the KV and state
  bytes a token and a session. The fields are in [docs/cost-profile.md](cost-profile.md). Where the profile cannot be made (a family it does not
  describe), `costs` is `{"status": "unavailable", "error": "..."}`. A model on the dynamic route (Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark, Qwen3.8-Flash-Next, and the Qwen3.5
  layout and Nemotron-H at penguin) has no `costs` key: it is there for the models the one-GPU path of the levels loads (Gemma 4, the plain dense kind, the lossy levels of the Qwen3.5 layout and Nemotron-H).

### The fields and their versions

Each field of the answer to its second level (an object's own fields; and the fields of `memory.pressure`) and the `info_version` it came in: 1 is before
the answer said a version, and a field said `after 21` came after the last version raised by hand, each such field raising the version by one. A client that needs a field looks for its
key. The table is made from `INFO_FIELDS` (`glyd-engine/src/server/info_fields.rs`), and a field the answer gains has its line there.

<!-- made from INFO_FIELDS (glyd-engine/src/server/info_fields.rs); GLYD_WRITE_DOCS=1 and its test write it -->

| Field | `info_version` |
| :--- | :--- |
| `adapters` | 19 |
| `api` | 1 |
| `build.commit` | 1 |
| `build.development` | 1 |
| `build.version` | 1 |
| `capabilities` | 2 |
| `chat_template.bos_token` | 2 |
| `chat_template.enable_thinking` | after 21 |
| `chat_template.eos_token` | 2 |
| `chat_template.source` | 2 |
| `chat_template.system_role` | 2 |
| `chat_template.text` | 2 |
| `chat_template.thinking` | 2 |
| `chat_template.tools` | 2 |
| `costs` | 1 |
| `defaults.chat_template_kwargs` | 3 |
| `defaults.completions_max_tokens` | 2 |
| `defaults.exact_replies` | 13 |
| `defaults.frequency_penalty` | 2 |
| `defaults.max_logprobs` | 8 |
| `defaults.max_tokens` | 2 |
| `defaults.min_p` | 2 |
| `defaults.presence_penalty` | 2 |
| `defaults.reasoning_budget` | 3 |
| `defaults.reasoning_effort_map` | 3 |
| `defaults.repetition_penalty` | 2 |
| `defaults.return_tokens_as_token_ids` | 6 |
| `defaults.samplers` | 4 |
| `defaults.temperature` | 2 |
| `defaults.thinking` | 2 |
| `defaults.top_k` | 2 |
| `defaults.top_p` | 2 |
| `device.arch` | 19 |
| `device.compute_capability` | 1 |
| `device.cuda` | 1 |
| `device.driver` | 1 |
| `device.kind` | 19 |
| `device.name` | 1 |
| `device.ordinal` | 1 |
| `device.threads` | 19 |
| `error` | 1 |
| `fields.no_effect` | 1 |
| `fields.read` | 1 |
| `fields.refused` | 1 |
| `info_version` | 2 |
| `instance_id` | 9 |
| `kv_host.back_bytes_per_s` | after 21 |
| `kv_host.declined` | after 21 |
| `kv_host.limit_bytes` | after 21 |
| `kv_host.measured_again` | after 21 |
| `kv_host.out_bytes_per_s` | after 21 |
| `kv_host.state` | after 21 |
| `kv_host.why` | after 21 |
| `level.effective` | 1 |
| `level.lossless` | 1 |
| `level.requested` | 1 |
| `limits.admission_aging_seconds` | 20 |
| `limits.admission_order` | 20 |
| `limits.concurrency` | 1 |
| `limits.context_tokens` | 1 |
| `limits.first_token_target_seconds` | 20 |
| `limits.key_rules` | 20 |
| `limits.kv_free_floor` | 20 |
| `limits.max_body_bytes` | 1 |
| `limits.max_choices` | 1 |
| `limits.max_concurrent_requests` | 10 |
| `limits.max_connections` | 9 |
| `limits.max_header_bytes` | 1 |
| `limits.max_headers` | 1 |
| `limits.max_in_flight` | 10 |
| `limits.max_output_tokens` | 2 |
| `limits.max_queued_requests` | 10 |
| `limits.max_queued_tokens` | 10 |
| `limits.priority_preemption_threshold` | 20 |
| `limits.read_timeout_seconds` | 1 |
| `limits.running_timeout_seconds` | 10 |
| `limits.scheduling_policy` | 11 |
| `limits.stored_response_bytes` | 12 |
| `limits.stored_response_idle_seconds` | 12 |
| `limits.stored_responses` | 12 |
| `limits.wait_cap_seconds` | 20 |
| `limits.waiting_timeout_seconds` | 10 |
| `load.host_weights_bytes` | after 21 |
| `load.lock` | 7 |
| `load.lock_limit` | 7 |
| `load.lock_limit_bytes` | 7 |
| `load.lock_refused_bytes` | 7 |
| `load.locked_bytes` | 7 |
| `load.mode` | 7 |
| `load.parts` | after 21 |
| `load.pinned_bytes` | 7 |
| `load.streamed` | after 21 |
| `load.uncached` | 7 |
| `load.warnings` | 7 |
| `memory.device_free_bytes` | 1 |
| `memory.device_total_bytes` | 1 |
| `memory.devices` | 1 |
| `memory.engine_bytes` | 1 |
| `memory.gpu` | 1 |
| `memory.kv_bytes` | 1 |
| `memory.measured_at` | 1 |
| `memory.not_counted` | 1 |
| `memory.peak_at` | 1 |
| `memory.peak_bytes` | 1 |
| `memory.peak_since` | 1 |
| `memory.pressure` | 15 |
| `memory.pressure.base_bytes` | 15 |
| `memory.pressure.cache_bytes` | 21 |
| `memory.pressure.cache_given_back_bytes` | 21 |
| `memory.pressure.cache_planned_bytes` | 21 |
| `memory.pressure.cache_resizes` | 21 |
| `memory.pressure.cache_smaller_since` | 21 |
| `memory.pressure.ended` | 15 |
| `memory.pressure.expert_cache_bytes` | after 21 |
| `memory.pressure.expert_cache_planned_bytes` | after 21 |
| `memory.pressure.holding` | 15 |
| `memory.pressure.last_seen` | 15 |
| `memory.pressure.measured_at` | 15 |
| `memory.pressure.most_bytes` | 15 |
| `memory.pressure.sent_back` | 15 |
| `memory.pressure.short_at` | 15 |
| `memory.pressure.short_error` | 15 |
| `memory.pressure.short_steps` | 15 |
| `memory.pressure.since` | 15 |
| `memory.pressure.taken_bytes` | 15 |
| `memory.pressure.words` | 15 |
| `memory.scratch_bytes` | 1 |
| `memory.sleep` | after 21 |
| `memory.state_bytes` | 1 |
| `memory.weights_bytes` | 1 |
| `modalities.audio` | after 21 |
| `modalities.input` | 2 |
| `modalities.output` | 2 |
| `model.checkpoint_quantized` | 16 |
| `model.files` | 1 |
| `model.gguf_quantized` | 14 |
| `model.id` | 1 |
| `model.made_by` | 1 |
| `model.note` | 18 |
| `model.recognised_from_files` | 18 |
| `model.repo` | 1 |
| `model.revision` | 1 |
| `model.source` | 1 |
| `object` | 1 |
| `precision.activations` | 1 |
| `precision.kv` | 1 |
| `precision.state` | 1 |
| `precision.sums` | 1 |
| `precision.weights` | 1 |
| `reply_forms` | 2 |
| `requests.cancelling` | 1 |
| `requests.running` | 1 |
| `state` | 1 |
| `system_fingerprint` | 2 |
| `tool_calls.by_id` | 8 |
| `tool_calls.forced` | 2 |
| `tool_calls.list_marks` | 17 |
| `tool_calls.reader` | 2 |
| `tool_calls.refused` | 5 |
| `tool_calls.result_marks` | 17 |
| `tool_calls.row` | 5 |
| `tool_calls.strict` | 5 |
| `weights.can_update` | after 21 |
| `weights.failed` | after 21 |
| `weights.paused` | after 21 |
| `weights.updated_at` | after 21 |
| `weights.updates` | after 21 |
| `weights.updating` | after 21 |
| `weights.version` | after 21 |
<!-- end of the table of the fields -->

### Server properties

How the model is served, so that a client does not have to guess it (`info_version` 2, the operator's defaults 3, the samplers' order 4, the tool calls' row 5, the marks found by their ids 8; `the_server_says_its_template_its_defaults_and_what_it_can_do`):

```json
{"chat_template":{"text":"{%- if tools %}...","source":"model","bos_token":null,"eos_token":"<|im_end|>","tools":true,"thinking":true,"system_role":true},
 "capabilities":["completion","tools","thinking"],
 "modalities":{"input":["text"],"output":["text"]},
 "defaults":{"temperature":1,"top_p":1,"top_k":0,"min_p":0,"repetition_penalty":1,"presence_penalty":0,"frequency_penalty":0,"samplers":["top_n_sigma","top_k","temperature","typical_p","top_p","min_p","xtc"],
             "max_tokens":null,"completions_max_tokens":16,"thinking":null,"chat_template_kwargs":{},"reasoning_effort_map":{},"reasoning_budget":null},
 "tool_calls":{"reader":"derived","forced":"grammar","row":"derived","refused":null,"strict":"forced","by_id":[],
               "result_marks":{"open":"<tool_response>","close":"</tool_response>"},"list_marks":{"open":"<tools>","close":"</tools>"}},
 "reply_forms":["json_object","json_schema","regex","choice","grammar","gbnf"]}
```

- `chat_template`: the template's `text` as the server renders it (a client that renders a conversation with it, the special tokens given as `bos_token` and
  `eos_token`, gets the `prompt` that `/tokenize` answers for the same messages); `source` is `model` (the model's own files give it), `builtin` (Glyd's, for a
  release whose files give none) or `operator` (the file given at the start with `--chat-template`); `tools`, `thinking` and `system_role` say whether the template takes tools, has a thinking to turn on or show, and writes a system
  message (a conversation that begins with one renders, and its text is in the prompt). `enable_thinking` is what the template does where a request's
  `chat_template_kwargs` do not give it: `on`, `off`, or `model` (it writes neither, and the model decides); null where giving it changes nothing. The server's own
  default is `defaults.thinking`. `chat_template` is null where the model has no template: a chat is then lines of `role: text`.
- `capabilities`: `completion`, and `tools`, `thinking`, `vision` (the model reads images), `audio` (it reads clips of audio) and `insert` (it has fill-in-the-middle tokens) where so. The list is
  `/api/show`'s. A model with no tools or no thinking has no such entry, and `chat_template.tools` or `.thinking` is false
  (`a_model_with_no_tools_or_no_thinking_says_so`).
- `modalities`: what a request may carry (`text`, and `image` where the model reads images, `audio` where it reads clips) and what a reply is; `audio`
  says how a clip is read where the model reads them (null where it does not): `formats` (`wav`), the audio tower's `sample_rate` and
  `samples_per_token`, `max_seconds` and `max_bytes` a clip may be, and `per_prompt`, the most clips a prompt may carry (Audio in a chat, below).
- `defaults`: what a request that sets none gets: the sampling; `max_tokens` null (a chat runs to the context's end; a plain completion stops at
  `completions_max_tokens`); `thinking` null where the template's own default holds, else the operator's (`--no-think`, or `enable_thinking` among the default
  arguments); `chat_template_kwargs`, the operator's default template arguments as they were given, and `reasoning_effort_map`, the table from a
  `reasoning_effort` to an effort or to template arguments that requests are served with: the operator's, then the template's own for a template that refuses
  some efforts (both `{}` where there is none: Requests, The chat template's arguments); `reasoning_budget`, the most tokens a reply's thinking may be where the request names
  no budget (`--reasoning-budget`; null: no bound); `max_logprobs` (version 8), the most likeliest tokens a place's log-probabilities may list
  (`--max-logprobs`, 20 unless set); `exact_replies` (version 13), whether a request's reply is the same bits alone, beside other requests and going on from the
  cache (`--exact-replies`: Exact replies, below); true only where the engine holds it. The context is `limits.context_tokens`.
- `tool_calls.reader`: which reader takes the model's calls, by the markup its template writes (the table in Tool calls and thinking by family): `derived` (a row derived from the
  template: Qwen3, Qwen3.5 to Qwen4, Nemotron 3, GLM-5.3, DeepSeek-V4 and the others it reads), `hermes`, `ergo`, `xtml` (Kimi's tags), `gemma`, `atem` (Muse's), `inkling`
  (Inkling's blocks); null where the template has no tools or its calls are refused. `row` says whose row it is: `written` (the table's, where it says more than the derivation or
  none can be made) or `derived` (made from the template). `refused` is the sentence a request with
  tools is refused with, where the template takes tools and writes no call the server can read (`capabilities` then has no `tools`); else null. `strict` is the
  server's strict level (`off`, `forced`, `function`, `all`: Calls held to their schemas, above). `forced` says how a call that `tool_choice` asks for is
  held: `grammar` (the function is one of the request's and the arguments follow its schema) or `prompt` (the prompt opens the call and the model's own arguments
  are not held to the schema: every family at the strict level `off`, and Kimi-K3 and Gemma 4 where the tokenizer makes no grammar). `by_id` (`info_version` 8) lists the marks of the calls and the thinking that
  are special tokens of the model's tokenizer, which the reader, the sampler and the grammar find by their ids (Tool calls and thinking by family, above); `[]` where
  none is.
  `result_marks` and `list_marks` (`info_version` 17) are what the template writes around a tool's answer in a conversation and around a tool in the list of tools,
  found by rendering the template with and without one (`{"open": ..., "close": ...}`; a tool's name in a mark is `{name}`). Null where the template takes no
  tools or writes no such marks. Where an opening is one of a pair of one name (`<tool_response>`, `<tools>`, `<tool_result>`; not the marks of a turn, nor a fence)
  and the template writes it in no turn of the model's own, it ends a reply to a request with tools: a model that writes a tool's answer or the list of tools
  in its answer is writing what the client gives it, so the reply is what came before (its calls read, the finish reason theirs, no `stop` string matched).
  Its thinking may name the mark. Gemma 4's `<|tool_response>` is not one (the model writes it after its calls: an end of its turn, read as one), nor Kimi-K3's
  `<|sep|>` (in every tag it writes).
- `reply_forms`: the forms a reply can be held to (`response_format`'s `json_object` and `json_schema`, vLLM's `regex`, `choice` and `grammar`, and llama.cpp's
  `gbnf`, since `info_version` 4).

`GET /props` answers the same in the shape llama.cpp's clients read, behind the key:

```json
{"default_generation_settings":{"n_ctx":4096,"params":{"n_predict":-1,"temperature":1,"top_k":0,"top_p":1,"min_p":0,"repeat_penalty":1,"presence_penalty":0,"frequency_penalty":0,"samplers":["top_n_sigma","top_k","temperature","typical_p","top_p","min_p","xtc"]}},
 "total_slots":4,"model_alias":"Qwen/Qwen3.5-9B:linnet","model_path":"Qwen/Qwen3.5-9B:linnet","modalities":{"vision":false,"audio":false},
 "chat_template":"{%- if tools %}...",
 "chat_template_caps":{"supports_tools":true,"supports_tool_calls":true,"supports_system_role":true,"supports_string_content":true,"supports_typed_content":true},
 "bos_token":"","eos_token":"<|im_end|>","build_info":"glyd 0.35.1"}
```

`n_ctx` is the context, `total_slots` the requests at once, `model_alias` and `model_path` the model's id as `/v1/models` has it, `chat_template` empty where the model has none. Through `glyd service`, `GET /v1/glyd/info?model=NAME` and `GET /props?model=NAME` are the named
model's (it is loaded if it is not), and without a name a loaded model's. `POST /api/show` through the service is the answer of the model its body names, as
`model` or as `name` (the field Ollama's earlier clients send; `glyd serve` reads both too): each model's capabilities, defaults and template
are its own server's (`a_models_info_and_properties_are_read_by_its_name`). A model that is not loaded is not loaded for it: the answer is made from its files, with what its chat
template can do and the context it was made for, without the defaults (`parameters` is empty). A model that has no chat template is loaded to be asked, as before.

### Memory

- `engine_bytes`: every buffer the engine holds on the GPU now, counted where the engine allocates and frees device memory
  (the sizes it asks for, not the driver's rounding).
- `weights_bytes`, `kv_bytes`, `state_bytes`: what the model holds, made once at load and kept: the weights (the same
  number as the start's "GiB of weights" line), the keys and values for the whole context (bf16, or, where `precision.kv` is `12-bit`, the pages with their escape and raw pools and the buffers a pass unpacks them into; `--ctx` positions, used
  or not), the states a sequence carries (zeroed at each request). `scratch_bytes` is the rest of `engine_bytes`: the
  activations, the products' workspaces, the logits, the rotary tables. Null where the engine does not say (a model across several GPUs).
- `peak_bytes`, `peak_at`: the most `engine_bytes` has been since the process started, and when. Never reset.
  `peak_since` is when the load began.
- `device_total_bytes`, `device_free_bytes`: the driver's numbers now, for the whole GPU: every process's memory is in them.
- `not_counted`: in nvidia-smi's number for this process but not in `engine_bytes`. The record: 7,002 MiB in nvidia-smi
  against 6,663.8 MiB of buffers, 338 MiB of context, code and rounding.
  On the CPU backend and on a Mac's GPU, whose memory is the computer's own, the list names what the program holds besides the model
  (`what the program holds besides the model's weights, keys and values`, `the backend's compiled kernels`).
- Nothing is allocated for a request: it uses the KV and state made at load (what a finished request leaves there is kept for the
  conversation's next turn while there is room), and the rooms its draws, sums and queries take are made as the model is made ready to
  serve. The counters are the process's.
- `pressure` (`info_version` 15): GPU memory other programs took while the model is served, and what the scheduler did when a step found
  none (GPU memory another program takes, under The scheduler). `taken_bytes`: what other programs (and the driver's context) hold now beyond
  the least they held since serving began (`base_bytes`), read once a second (`measured_at`), with requests running or none; `since`: when that passed 256 MiB (null:
  it is under that now), `most_bytes` the most since then, `last_seen` the last reading that found it; `short_steps`, `short_at`,
  `short_error`: the steps that found no memory, the last one's time and the driver's words; `sent_back`, `ended`: the requests sent back to
  wait for it (by a step that found no memory, or for the cache made another size) and those it ended; `holding`: whether fewer requests run together for it now; `cache_bytes`, `cache_planned_bytes`,
  `cache_given_back_bytes`, `cache_resizes`, `cache_smaller_since` (`info_version` 21): the KV cache's GPU memory now, as the plan made it (0: an engine whose cache
  is not made another size), what it gave back, how many times it was made another size, and since when it holds less than the plan's (null: all of it);
  `expert_cache_bytes`, `expert_cache_planned_bytes` (after 21): the expert cache's places on the GPU now and as loaded, given back before the KV cache
  (0: a model with no such places); `words`: all of it as a line (null where
  nothing was ever taken), what `glyd ps` prints under its table, e.g. `GPU memory taken by another process: 6144 MiB since
  2026-12-06T21:04:10Z`. `/v1/glyd/status` has the same object as `gpu_pressure`, and `glyd ps --json` as each model's `gpu_pressure`.

## Requests

- A field a request sets that `fields.refused` lists is refused, 400, in words. So are: `response_format` of a type other than
  text, json_object and json_schema, `echo` of a chat, `best_of` over `n`, `n` over 64, prompts times `n` over 64, `n` over 1 at temperature 0,
  `stream_options` without `stream`, tools where the template has none.
- A reply can be held to a grammar, on every model the server runs: `response_format` (`json_object`, `json_schema`; the schema holds
  whether or not `strict` is set), vLLM's `structured_outputs` (`json`, `regex`, `choice`, `grammar`, `json_object`) and its
  `guided_json`, `guided_regex`, `guided_choice` and `guided_grammar` (a Lark grammar, or llguidance's grammar list as JSON, or GBNF where it is written
  as GBNF, its first rule `name ::=`, as vLLM's xgrammar takes it), llama.cpp's `grammar` (GBNF: A GBNF grammar, below), and a
  forced tool call (`tool_choice` naming a function, or `required`) in the call formats of Qwen, Nemotron, GLM and DeepSeek-V4 (hermes
  JSON, XML, GLM's `<arg_key>` and DSML): the function is one of the request's and the arguments follow its schema. Kimi's, Gemma's
  and Muse's calls are in their own markup: the prompt opens them and the calls' grammar holds them (Calls held to their schemas, above). The tokens the grammar does not allow are taken out of
  each step's row of logits (llguidance), so the reply is valid or ends with `finish_reason` `length`. A schema or grammar that cannot
  be compiled, and two forms at once, are 400 in words; the last 32 grammars asked for are kept compiled, a failed one with its reason, so the same one asked
  for again is not compiled again (`glyd_grammar_compiles_total`, `glyd_grammar_cache_hits_total` in `/metrics`). Where the model thinks first, the grammar
  waits for its thinking to close (A grammar after the thinking, below). A request with none is sampled as before. `guided_whitespace_pattern` is refused.
- vLLM's grammar options, read from a request's `structured_outputs` (vLLM reads them from its server's settings; true or false, else refused in words):
  `disable_any_whitespace` holds JSON (a schema, `json_object`) to no white space between its tokens; `disable_additional_properties` closes each object
  schema that lists its properties and says nothing of others (`additionalProperties: false`, the nested ones too); `enable_in_reasoning` holds the reply to
  its grammar from its first token, the thinking's too: the prompt is left as the template writes it (the thinking not closed), and a reply whose prompt ends
  inside the thinking is held there, as vLLM holds it (its thinking is then not followed: no budget, no count of it). They do nothing to a regular
  expression, a choice or a grammar of its own.
- Every model is served by the scheduler and takes `logprobs` and `min_tokens`: a model on one GPU to `--users` at once
  (`limits.concurrency`), a model over several GPUs to as many as every GPU holds; a model with an operation that takes one sequence, one request at a time (`concurrency: 1`). `--exact-replies` makes every reply the one the same request alone gets,
  bit for bit, whatever else runs, on one GPU or several, for every model it is not refused for (Exact replies, below). `GLYD_ENGINE_BATCH_PREFILL=0` runs every model the way that mode's one-a-pass way does: prompts run one a pass, a model with experts in the expert cache, across GPUs or at the hummingbird level, and Kimi-K3 and ERNIE 5.5 (their experts work in a latent space), decode one sequence a step (their
  replies are not held to the bit at several rows there), and a request sent back to wait (for room, or for the KV cache made smaller while another
  program wants the GPU's memory) runs again as it first ran, its prompt as a prompt and each token it wrote a step. There is one exception: a model whose expert cache has the host compute
  some misses in its own order (an Ibis codes pack; Kimi-K3's and DeepSeek-V4's release-format experts beside a GPU whose tensor
  cores do not add as an A10's, an L4's or a Blackwell's do, compute capability 8.6, 8.9 and 12.0, which a probe at load finds and the server says in
  a line). There, which pairs the host computes follows the copy link's timing. Such a reply holds within the kind's bound from one
  run to the next, not to the bit (docs/design/runtime.md, the expert cache's "Run to run").
- How many likeliest tokens a place's log-probabilities may list (`top_logprobs`, a plain completion's `logprobs`, `prompt_logprobs`): 20 unless the server
  was started with `--max-logprobs N` (vLLM's flag; `max_logprobs` in the config file, `GLYD_MAX_LOGPROBS`), which `/v1/glyd/info` says in
  `defaults.max_logprobs`. A request past it is refused in vLLM's words (`Requested sample logprobs of 30, which is greater than max allowed: 20`), as is
  `-1` (the whole vocabulary). Up to 64 at a place come from the GPU's largest logits; past 64 a step of such a request reads the model's whole row, and a
  prompt's log-probabilities the whole row of each of its tokens, which is slower. vLLM's `--max-logprobs -1` (no cap, so a request may ask for the whole
  vocabulary) is refused at the start: each token would carry a list of the vocabulary's size, megabytes of JSON a token, read from the whole row each step.
  A plain completion's `top_logprobs` object always has the token itself, as OpenAI's API and vLLM have it: with `logprobs: N` a place lists the N likeliest, and
  the token after them where it is not one of them, so N + 1 at the most (`logprobs: 0`: the token alone). Tokens of one text, as pieces of a character are, are
  one entry, the likeliest's.
- `logprob_token_ids: [ids]` (vLLM's field, with `logprobs`): each place's log-probabilities list the chosen token's, then each id asked for once, in place of
  the likeliest (a chat's `top_logprobs`, a plain completion's `top_logprobs` object), of the model's row as the others are: their logits are gathered where
  the GPU makes the row's candidates, else the row is read. Refused in vLLM's words: without `logprobs`, more than 256 ids, an id outside the vocabulary.
- `return_token_ids: true` (vLLM's field; chat and completions): the reply carries its tokens' ids and its prompt's, as vLLM places them. A chat: each
  choice's `token_ids` and the reply's `prompt_token_ids`; streamed, the role's chunk has `prompt_token_ids` and each chunk's choice the ids of its own tokens
  (a token whose text is held back, as at a stop string's start, has its chunk all the same, with an empty delta). A plain completion: `prompt_token_ids` and
  `token_ids` in each choice; streamed, `prompt_token_ids` in a choice's first chunk (its echo's where it echoes). The end-of-sequence or stop token that
  ended the reply is the last of its ids, as it is counted in `completion_tokens`; a stop string's end is not cut from the ids. Each choice also has, with its
  finish reason, `stop_reason` (vLLM's field): the stop string that ended it, or the id of the request's own stop token, else null; and with `logprobs`,
  `token_ranks`, each token's place among all the model could have written there, 1 the likeliest (past the 64 likeliest: 65, the least it can be, where the GPU gives those alone).
- `glyd_resume_token_ids: [ids]` (chat and completions; one prompt, `n` 1): the request goes on with a reply another server of the same model
  began. The ids are that reply's tokens so far, as its stream gave them (`return_token_ids`); the prompt is the request's own. They follow the
  prompt as the reply's first tokens: a stream does not send them again, and a reply that is not streamed is the whole reply, read from all its
  tokens. They count in `max_tokens` and in `completion_tokens`, and the reply's state is as after them: its thinking and tool calls read, its
  grammar and stop strings where they were, a draw of the seed's generator passed for each, so the next token is the one the first server was to
  write (greedy; sampled with the same `seed`, where the server runs with `--exact-replies`; a sampled request that names no seed goes on by draws of its own). Refused: with `continue_final_message`, `echo` or `prompt_logprobs`, an id past the vocabulary,
  as many ids as `max_tokens`, or no room left in the context. `glyd service` uses it to go on with a stream on another replica.
- The prompt's log-probabilities (`prompt_logprobs: N`, 0 to the cap above, as vLLM takes it): the reply carries, for the prompt's first token `null` and for each other
  token an object keyed by token id of that token and the N likeliest at its place, each with its `logprob`, its `rank` (1 the likeliest; a token past the 64
  likeliest of its place is ranked 65, the least its rank can be, where the GPU gives those alone) and its `decoded_token`: a plain completion's in each choice's `prompt_logprobs`, a chat's in the reply's
  own `prompt_logprobs`. A plain completion's `echo` with `logprobs` takes the same path: its `logprobs` list the prompt's tokens first, the first with `null`.
  Such a prompt is read whole, since a block found in the cache holds no logits, in its own prompt passes with the model's head on every row: the figures are those passes', the
  reply after them is the one the request has without the option, and the first choice reads the prompt for all of its choices. The passes hold that prompt
  alone, and shorter pieces of it while other requests' replies are written, so those go on between them: such a reply waits about as long for one as for a
  plain prompt's pass, and longer where more than 64 likeliest tokens a place are asked for. A piece of another size may give a figure other last bits: the
  same text scored on a quiet server and on a busy one may differ slightly, as a plain prompt's reply may. With `--exact-replies`, and for a model over
  several GPUs, the prompt is read a token a step instead, a decode step for each of its tokens, and the server's log says so once. A streamed request that
  asks for them is refused (400). Each token is named `token_id:N` where the request says `return_tokens_as_token_ids`, or where the server was started
  with `--return-tokens-as-token-ids` and the request does not say otherwise (`defaults.return_tokens_as_token_ids` in /v1/glyd/info): every token is then
  had back from its id, a piece of a character too.
- `continue_final_message: true` (vLLM's field; a chat's) leaves the conversation's last message open: the reply goes on with it, a prefill of the answer. The
  prompt is what transformers makes of it: the message's text (its last text part) marked, the conversation rendered with no generation prompt, and cut where
  the mark is, so the end of the turn the template writes after it is not there (a template that strips the text's end is cut at the text's own end). The
  reply is what comes after the message, not the message again. `add_generation_prompt` is false with it; both true is refused in vLLM's words. Refused too:
  a template that does not write the message's text (in transformers' words), a call `tool_choice` requires, and a grammar for the reply (it would begin
  where the message ends). A model with no template has the last line open. The Anthropic, Responses and Ollama APIs do not continue a last assistant message.
- A field this server does not know is answered without it, and said once on stderr.
- `priority` (vLLM's field; chat, completions and Responses, and on the Messages API and Ollama's `/api/chat` and `/api/generate` as the same top-level
  field): an integer, the lower served first, read where the server serves by priority (`--scheduling-policy priority`; The scheduler, below); else one
  other than 0 is refused, 400. With `--key-policy`, one outside the range the request's API key may use is refused, 400 (`priority 7 is outside the range
  this API key may use, -5 to 5`), and a request that names none runs at 0 brought into that range.
- A key's limits (`--key-policy`'s `requests_per_minute` and `tokens_per_minute`, for a key or for `*`, the rest): a request for a reply from a key
  past either is refused 429 with `Retry-After`, the seconds until the key's minute ends (`Rate limit reached for this API key: 60 requests per
  minute`), in the shape of the API asked, and counted as `key_rate` among the refusals. A minute begins at a key's first request. Tokens are the
  prompt tokens not found in the cache and the tokens made, counted as they are served: the request that takes a key past its tokens is served whole.
- `model` is not checked: one model is served, and the reply names it.
- The context holds the prompt and the reply. A prompt of the context's size or more is refused, unless the request asks for its oldest turns to be dropped
  (A prompt longer than the context, below; Ollama's API asks unless told not to); with `max_tokens` (or
  `max_completion_tokens`), a prompt plus that is refused where it is more than the context, not cut short. Without it, a
  chat may run to the context's end, a plain completion stops at 16 tokens (the legacy default). `fit_max_tokens: N` (the engine's own field) has a reply that
  asks for more than the context has room for made as long as there is room, where that is N tokens or more: its `finish_reason` is then `length` where the room
  ended it. With less room than N, or without the field, such a request is refused. The Messages and the Responses API make a reply as long as there is room in any
  case; with the field they refuse one that would have fewer than N tokens. N is a whole number of at least 1; another is refused.
- Sampling: temperature 0 is greedy; seed, top_p, top_k, min_p, the penalties, logit_bias, allowed_token_ids, stop,
  stop_token_ids, ignore_eos as vLLM takes them; llama.cpp's later samplers and their order (The samplers and their order, below).
- `draft` (the engine's own field, chat and completions): `false` turns speculative decoding off for the request, its tokens made a step each. A draft is
  kept only where it is the model's own token at that place, or the request's own draw there, so a reply is the same tokens drafted or not, a sampled one for
  the same `seed`, but for what several requests at once change in any reply's last bits (above), with drafts or without. What a draft head or a draft model
  guesses for a sampled reply is itself drawn, from its own row at the request's temperature, `top_k`, `top_p` and `min_p` and with the number of the seed
  that the request's draw of that token takes. For a sampled request that has no `seed`, neither its own nor from the server's defaults, more of these are kept
  where the step draws its rows' tokens on the GPU: each with the chance that the model's row, as the request cuts it, gives the token over the drafter's, and
  in the place of one that is not kept stands a token drawn from what the model's row has over the drafter's. Every token is then as likely as with no drafts,
  but no seed says which reply it is. On a model with no experts, or with
  all of them in one GPU's memory, a step of up to 16 rows, drafts among them, gives each the bits of its own. From 17 to 64 rows
  that all decode it is one other set of bits, the same at any of those counts (with no experts, where the engine's own few-row products suit the model's matrices: Ada GPUs of 58 processors and
  more). So a step of more than 16 rows, one that reads a prompt beside them, and on a model with experts in the expert cache, across GPUs or at the hummingbird level any step of several rows may part a reply
  where two tokens are nearly as likely, or a draw falls next to the edge between two. `--exact-replies` holds every reply to the reply alone and drafts
  nothing: prompt lookup is off, the model's own draft head is left out, and a model that has a draft model needs `--no-draft` beside it. A server whose model
  it is not held for does not start and says why (`exact replies (--exact-replies) are not held for this model: ...`; Exact replies, below, lists the reasons).
  `--no-draft` turns drafting off for every request. A server started with it, or a model with no draft head or draft model, reads the end of a prompt by other kernels than one that has either: the same rows, with sums
  that round elsewhere. So a reply of the one may part from the other's where two tokens are nearly as likely; `draft: false` on a server that has a draft head or a draft model changes no prompt.
  The drafts are a draft model's where there is one (Gemma 4's own, which reads the model's keys and values, guesses for every user at once as a draft head does, and has its room as one has), or those of the block draft model that
  `--draft DIR` names, which guesses for every user in the place of the model's own draft head and may be stored in any quantized form that Glyd reads a model in (rows of the embedding that it holds otherwise than the model are read from its own files, and the start says how many; beside a Llama, Mistral, Qwen2 or Qwen3 model without experts none is loaded yet, and the start says so); else those of the draft head the release ships (`mtp.*`: the Qwen3.5 layout, Nemotron 3 and Qwen4), which the
  server loads at every level where the whole model is on one GPU (at hummingbird not every family's, and then it says so). Where `--context` says how long a conversation is, that is held first and the
  head loaded where there is room beside it; where it does not, the head has its room before the context grows over the GPU, down to 16,384 tokens a user, and
  the plan says what the context would be without it. The head takes memory: on a GPU the model and its conversations fill, each conversation is shorter with
  it than without, and `--no-draft` leaves it out and gives the room back. It guesses for every user at once, and says how sure it is
  of each guess. A step runs the surest of them over all its users, as many as pay by the times of the steps. Beside it each request's own prompt and reply are
  looked up as below, and of the two guesses the one worth more tokens rides. On a model with experts they can make a step more than 16 rows (above) from 5 users on, where without a head that begins at 17: from there a reply may
  part from the one with no guesses where two tokens are nearly as likely, and `--exact-replies`, which leaves the head out, holds the words. Else the drafts are the tokens that followed the reply's last ones where they stood before, in the prompt or the reply (prompt lookup): a
  file written out again with a change is mostly drafts. They ride in the step beside the other requests' rows, for as many as decode, and only those that
  are likely enough to be kept to pay for their rows. A model with latent attention, and a request with a grammar or a penalty, is drafted while it runs alone
  (beside a draft head one with a grammar, an open tool call, a bias or a list of allowed tokens is drafted beside the others too, each guess's row under the grammar's mask);
  a request with `logprobs`, `min_tokens`, a thinking budget or an adapter is not drafted.
- `bad_words` (vLLM's field, chat and completions): a list of words the reply may not write. Each is made tokens as vLLM makes them (its start's white
  space taken off, as it begins a text, and after a space where that is another first token of as many tokens), and a word's last token is taken out of
  each step's row where the reply's tokens so far end with the rest of the word (a word of one token: always), on the host's row and on what a GPU puts on
  its row alike. vLLM's bounds, in its words: 128 words, 128 token sequences, 1,024 tokens in all; a word that makes no token is refused.
- `bad_words_token_ids` (chat and completions): such words given as their tokens, a list of lists of ids, beside `bad_words` or alone, under the same bounds.
- Thinking: Qwen3.5's template thinks unless `"chat_template_kwargs":{"enable_thinking":false}` or
  `"reasoning_effort":"none"`, or the server was started with `--no-think` and the request names neither. `"include_reasoning":false` leaves the thinking out of the reply (it is still made and counted).

### The samplers and their order

A step's token is drawn in two parts. First the row of logits is changed: `logit_bias`, `allowed_token_ids`, a grammar's mask, the end tokens held back by
`min_tokens`, then the penalties (`repetition_penalty` over the prompt and the reply, `presence_penalty` and `frequency_penalty` over the reply) and DRY. Then the
samplers of the draw's list run in an order, and the token is drawn from what they keep. The fields are llama.cpp's; Ollama's `options` of the same names reach
them (`repeat_last_n`, `typical_p`, `mirostat`, `mirostat_tau`, `mirostat_eta`, and the others below).

| Sampler | Fields (the value that is off) | What it keeps |
|---|---|---|
| `top_n_sigma` | `top_n_sigma` (-1; 0 or less is off) | the tokens whose logit is within that many standard deviations of the list's largest; the same at any temperature |
| `top_k` | `top_k` (0) | the k likeliest |
| `temperature` | `temperature` | not a cut: the probabilities the samplers after it read are at the temperature (before it, at 1); the draw is at the temperature where the order names it, else at 1 |
| `typical_p` | `typical_p` (1) | locally typical sampling: the tokens whose surprise is nearest the list's entropy, the fewest whose probabilities add to `typical_p` |
| `top_p` | `top_p` (1) | the fewest likeliest whose probabilities add to `top_p` |
| `min_p` | `min_p` (0) | the tokens at least `min_p` times as likely as the likeliest |
| `xtc` | `xtc_probability` (0), `xtc_threshold` (0.1; above 0.5 is off) | with that chance a step, every token of at least the threshold's probability but the least likely of them is taken out |
| `adaptive_p` | `adaptive_target` (-1; below 0 is off), `adaptive_decay` (0.9, at most 0.99) | not a cut: it chooses the token, after the others wherever the order names it (as llama.cpp runs it last). Each token is weighed again by how near its probability is to a target that moves (the logit `5 - 10 d^2 / (1 + d)`, `d` its distance in units of 0.3), so that the probabilities drawn average `adaptive_target` (the average decays by `adaptive_decay` a token). It runs only where the order names it |

- Dynamic temperature, `dynatemp_range` (0: off) and `dynatemp_exponent` (1), as llama.cpp's: where the order names `temperature`, the list is drawn at a
  temperature between `temperature - dynatemp_range` (0 at least) and `temperature + dynatemp_range`, by the list's entropy at 1 over the most a list of its
  length has (ln N), to the power of the exponent: a list the model is sure of is drawn colder, an even one hotter; a temperature of 0 keeps the likeliest token
  alone. At `temperature` 0 the reply is the largest logit whatever the range (llama.cpp draws between 0 and the range there).
- Mirostat, `mirostat` 1 or 2 (0: off), with `mirostat_tau` (5, the target surprise in bits) and `mirostat_eta` (0.1), takes the place of the list's samplers: the
  temperature, then Mirostat's cut, as llama.cpp runs it (version 1 a top-k from the list's Zipf exponent, estimated from the 100 likeliest; version 2 the tokens
  whose surprise is at most its running bound, which starts at twice the target).
- DRY, `dry_multiplier` (0: off), `dry_base` (1.75), `dry_allowed_length` (2), `dry_penalty_last_n` (-1: every token so far, the prompt's too; 0: off) and
  `dry_sequence_breakers` (`["\n", ":", "\"", "*"]`): a token that would go on a run of tokens that the text already has, followed by that token, loses
  `dry_multiplier * dry_base^(run - dry_allowed_length)` from its logit where the run is `dry_allowed_length` or longer. A run does not go across a token whose
  text holds one of the breakers, and is counted to 256 tokens at most.
- `repeat_last_n` (-1: every token, the default; 0: the penalties look at none): the repetition, presence and frequency penalties look back over the last that many
  tokens alone, the prompt's among them.
- `samplers` is the order: a list of names (`["top_k", "temperature", "min_p"]`), a string of them separated by commas or semicolons, a word of llama.cpp's
  letters (`"kpmt"`: `e` penalties, `d` DRY, `s` top_n_sigma, `k` top_k, `y` typical_p, `p` top_p, `m` min_p, `x` xtc, `t` temperature, `a` adaptive_p), or a
  preset's name: `glyd` (the default below) or `llama.cpp` (llama.cpp's default order, `edskypmxt`: `top_n_sigma, top_k, typical_p, top_p, min_p, xtc,
  temperature`, the cuts on the probabilities at 1 and the temperature last; a request that wants llama.cpp's draws sends it, with llama.cpp's defaults of
  `top_k` 40, `top_p` 0.95 and `min_p` 0.05, which Glyd does not set for it). A sampler it does not name does not run, whatever its field says; one named twice runs twice; `penalties` and `dry` may be named, as
  llama.cpp's lists name them, and act on the row first wherever they are. Another name is refused in words. A request that names no order has the server's,
  `--samplers LIST` (llama.cpp's `--sampling-seq` and `--sampler-seq` too; the config file's `samplers`, `GLYD_SAMPLERS`), else the default: `top_n_sigma, top_k, temperature, typical_p, top_p, min_p, xtc`.
  That is today's order for the samplers there were (top-k, the temperature, then top-p and min-p, which give one cut in either order there), so a request that
  names none of these fields draws the tokens it drew before, seed for seed. `/v1/glyd/info` says the server's order in `defaults.samplers`, `/props` in
  `params.samplers`.
- Temperature 0 is the largest logit of the changed row, whatever the order and the samplers of the list: DRY and the penalties move it, the rest do not.
- Where the logits are made on a GPU, a draw with today's samplers in today's order is made from the GPU's largest logits and their ranges, not the row. A draw that
  uses `top_n_sigma`, `typical_p`, `xtc`, `adaptive_p`, a dynamic temperature or Mirostat (they read the whole row), DRY (it reads the tokens so far), or another
  order reads the row on the host. The
  logarithms and powers these use are libm's, the same on every computer, and XTC's chance comes from a generator of its own, so a seed draws the same tokens
  everywhere.
- The tests: `each_sampler_keeps_what_its_definition_keeps`, `dry_and_a_bound_on_the_penalties_look_back`, `an_order_changes_what_runs_and_when`,
  `the_chain_in_the_default_order_draws_as_before`, `the_later_samplers_are_read_and_checked`, `llama_cpps_order_is_a_preset_and_its_letters`,
  `a_dynamic_temperature_follows_the_lists_entropy`, `adaptive_p_draws_near_its_target`.

### The chat template's arguments

A chat's prompt is the template's rendering of the messages with the arguments it is given. They come from three places, the later over the earlier, key by key:

1. the operator's defaults, set at the start: `--chat-template-kwargs '{"enable_thinking": false}'` (any JSON object; `--no-think` is that one argument);
2. what the operator's table gives the request's `reasoning_effort`: `--reasoning-effort-map '{"xhigh": "high", "low": {"enable_thinking": false}}'`. A string
   is the effort the template is told in the request's place (vLLM's map, for a template that knows fewer efforts than clients send); an object is template arguments
   given for that effort, and `reasoning_effort` itself is then not passed. The keys are the efforts a request may name (none, minimal, low, medium, high, xhigh,
   max); an effort the table does not list reaches the template as it is, or as the template's own table says (below);
3. the request's own `chat_template_kwargs`.

A template that takes some efforts and refuses others (Qwen4's takes `xhigh`, `high` and `low`, and its check raises on any other) has a table of its own, which
needs no flag: the server renders a user's message with thinking on and each effort once, as llama.cpp's server finds a template's levels, and gives each effort
the template refuses what is nearest. `none` and `minimal` are thinking off with no effort given (llama.cpp turns thinking off for `none` and leaves out an
effort the template does not take; Glyd's Responses already read `minimal` as `none`); any other is the nearest effort the template takes in the order none,
minimal, low, medium, high, xhigh, max, the higher of two as near, so a client asking for `medium` is given no less thinking than it asked for. For Qwen4:

| Request's effort | What the template is given | Its effort |
| :--- | :--- | :--- |
| `none`, `minimal` | `enable_thinking: false` | `off` |
| `low` | `reasoning_effort: "low"` | `low` |
| `medium` | `reasoning_effort: "high"` | `high` |
| `high` | `reasoning_effort: "high"` | `high` |
| `xhigh` | `reasoning_effort: "xhigh"` | `xhigh` |
| `max` | `reasoning_effort: "xhigh"` | `xhigh` |

`--reasoning-effort-map` goes over this table effort by effort (`'{"medium": "low"}'` sends `medium` to `low`; `none` and `minimal` stay thinking off). vLLM
and SGLang pass every effort to the template as it is (a template that refuses one answers 400 unless the operator gives vLLM a map); llama.cpp turns `none`
into thinking off and refuses the others the template does not take.

A chat that goes on with one request without thinking keeps the effort that stands in its first line where the template writes only that word differently (Qwen4's): the
prompt stays the chat's, so what the cache holds of it is found, and the thinking is closed at the reply. The same messages asked again, or a new chat, are given `off`.
A template that writes a whole sentence where it thinks and nothing where it does not (Qwen3.8's) is given what the request asks for, and that request reads its chat again.

`reasoning_effort` as a string (the request's, or the one the table names) also turns thinking on, or off for `none`, where neither the request's
`chat_template_kwargs` nor the table's arguments name `enable_thinking`: so a request that asks for an effort thinks on a server started with `--no-think`. The
Anthropic endpoint always names `enable_thinking` (from the request's `thinking`), so the default does not reach it.

```
glyd serve MODEL --chat-template-kwargs '{"enable_thinking": false, "lang": "fr"}' --reasoning-effort-map '{"xhigh": "high"}'
{"messages": [...]}                                                    the template gets enable_thinking false, lang "fr"
{"messages": [...], "chat_template_kwargs": {"lang": "de"}}            enable_thinking false, lang "de"
{"messages": [...], "reasoning_effort": "xhigh"}                       enable_thinking true, lang "fr", reasoning_effort "high"
```

`/v1/glyd/info` lists what the operator set (`defaults.chat_template_kwargs`), the table requests are served with (`defaults.reasoning_effort_map`: the
operator's entries, then the template's for the efforts the operator's do not name) and whose the template is (`chat_template.source`). The tests:
`the_operators_defaults_and_effort_table_reach_the_template`, `the_operators_template_and_defaults_are_said`, `qwen4s_template_is_given_the_nearest_effort_it_takes`.

### The thinking's budget

A request can bound its reply's thinking: `"thinking_token_budget": N` (vLLM's field; llama.cpp's `reasoning_budget_tokens` and `thinking_budget_tokens` are read as
the same), a whole number of tokens, or -1 for no bound. The Anthropic endpoint's `thinking.budget_tokens` sets the same budget. A request that names none has the
server's, `--reasoning-budget N` (none unless set). `/v1/glyd/info` says the server's in `defaults.reasoning_budget`.

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"What is 17 times 23?"}],"max_tokens":512,"thinking_token_budget":64}'
{"id":"chatcmpl-12",...,"choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"...(at most 64 tokens)","content":"391"},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":20,"completion_tokens":83,"total_tokens":103,"completion_tokens_details":{"reasoning_tokens":66}}}
```

(The numbers in this sample are an illustration of the shape, not from a record.)

- After N tokens of thinking the scheduler puts the family's closing mark in the reply in the place of the next samples, one token a step, and the model goes on
  from there to its answer: the thinking is never longer than the budget and the mark. A reply whose thinking ends by itself before that is as it would be with
  no budget. What the model had already written of the mark when the budget ran out is not written twice.
- `--reasoning-budget-message TEXT` (llama.cpp's flag) puts TEXT's tokens in before the closing mark where a budget ends the thinking ("Time to answer."): the
  model goes on from them as from its own words, and they count among the thinking's tokens (past the budget, as the mark does). The mark is then put whole.
  Where the thinking ends by itself nothing is put in. It is in the fingerprint where set.
- The closing mark by family: `</think>` (Qwen, Nemotron 3, GLM-5.3, DeepSeek-V4), `<|close|>think<|sep|>` (Kimi-K3's think channel), `<channel|>` (Gemma 4's
  thought channel), `<|eom|>` (Muse's message to itself). The marks are followed as token ids, so the budget holds where the mark begins and ends with a token of
  its own, as each of these does; a model with no reasoning marks, or with marks its tokenizer writes in ordinary pieces, takes the field and ignores it.
- A budget of 0 is no thinking: the template is given `enable_thinking: false` where the request's own `chat_template_kwargs` do not name it, and a thinking the
  prompt or the model opens all the same is closed at once.
- A plain completion's prompt is a text of any kind, so its thinking is not followed, unless the request says what its prompt left open, as a router that applied
  the chat template itself does: `"reasoning_ended": false` (the reply begins inside the thinking), `true` (it is the answer), or `"prompt"` (the prompt's own
  tokens say it: whether the last of the thinking's marks in them opens it). The budget and a grammar's wait then hold as in a chat.
- A reply begun by a forced tool call has its thinking closed in the prompt (above), so there is none to bound. A reply held to a grammar that waits for the
  thinking (A grammar after the thinking, below) has its grammar start at the forced close as at any other: the budget bounds the wait.
- A request with a budget has each token chosen once the one before it is known, since the mark may take a sample's place: its own row of the step waits for that,
  the other requests' rows do not, and a model with a draft model guesses nothing for it. A request with none runs as before, token for token.
- The usage of a chat on a model whose thinking the server follows has `completion_tokens_details.reasoning_tokens`: the reply's tokens of thinking, from the
  opening mark where the model wrote it to the closing mark, among `completion_tokens`. The Responses API has them as `output_tokens_details.reasoning_tokens`.
- The tests: `a_thinking_past_its_budget_is_closed_and_the_answer_follows` and `the_thinking_is_followed_token_by_token` (the scheduler),
  `a_budget_bounds_the_thinking_through_the_api` and `every_family_with_reasoning_is_held_to_its_budget` (the server, on a made-up model with a character-level
  tokenizer and each family's own chat template and marks). No family has been checked on a GPU with its real tokenizer yet.

### A grammar after the thinking

A reply held to a grammar of its own (`response_format`, `structured_outputs`, the `guided_*` fields) on a model that thinks first is let think: no mask is put on
its rows while it thinks, and the grammar holds from the token after the family's closing mark (`</think>`, Gemma 4's `<channel|>`), or, for a family whose answer
does not follow that mark at once, after what the family writes between the two: Kimi-K3's `<|close|>think<|sep|>` and then `<|open|>response<|sep|>`, Muse's
`<|eom|>` and then `<|start|>assistant to=user<|message|>`. The server puts those words after the mark itself, a token a step, whether the model would have written
them or not, since a reply held to a grammar is an answer to the user. The reply has the thinking in `reasoning_content` and an answer that the grammar holds.

- This is where the thinking is not turned off (`enable_thinking`, `reasoning_effort: "none"`, a budget of 0, `--no-think`) and the prompt opens it: the
  template's default (Kimi-K3's opens its think channel), or a request that turns thinking on where the template leaves it to the model: the prompt then opens it
  as the model would, with `<think>` (Qwen3's) or Gemma 4's `<|channel>thought`, as Gemma 4's own template does after a tool's answer. Muse has no switch in its
  template and thinks unless told not to: its prompt opens the message to itself (` to=self<|message|>`) unless thinking is turned off.
  Elsewhere the grammar starts at once, as before: thinking off, a family with no reasoning marks, a request that does not turn thinking on where the template
  leaves it off (Gemma 4's), and a model whose closing mark is not a token of its own. Muse's prompt then begins the message to the user (` to=user<|message|>`),
  which the grammar would not let the model begin; without it a Muse reply held to a grammar had no text.
- A forced tool call keeps its thinking closed in the prompt, as before.
- A thinking budget (The thinking's budget, above) bounds the wait: the closing mark the budget puts in the reply starts the grammar as the model's own does.
- The tests: `a_grammar_waits_for_the_thinking_to_close` and `a_grammar_waits_for_the_thinking_of_a_family_with_turns_of_its_own` (each family with reasoning, on a
  made-up model with a character-level tokenizer and the family's own chat template), `a_grammar_held_back_starts_after_the_mark_and_what_follows_it` (the sampler)
  and `a_grammar_that_fails_to_compile_is_refused_again_without_a_compile`. No family has been checked on a GPU with its real tokenizer yet.

### A GBNF grammar

`"grammar": "root ::= ..."` (llama.cpp's field, on the chat and completions endpoints) holds the reply to a grammar in GBNF, llama.cpp's text form: rules
`name ::= alternatives`, `root` the whole reply. The server reads it into a Lark grammar and compiles that with llguidance, as it compiles the other forms; the
grammar cache keeps it by its GBNF text.

- Read: strings (`"..."` with the escapes `\n`, `\t`, `\r`, `\xHH`, `\uHHHH`, `\UHHHHHHHH` and a backslash before a sign), character classes (`[a-z]`, `[^"\\]`),
  `.` for any character, rules by name (letters, digits, `-` and `_`), groups, `|`, `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, `{,n}` (at most 10,000), comments from
  `#` to the line's end. A rule goes on over lines inside a group and after `::=` or `|`; a line that begins no new rule (`name ::=`) is the rule's too. A rule
  written twice is the later, as llama.cpp reads it.
- Text is read a character at a time, as llama.cpp's engine reads it: each character of a string and each class is a lexeme of one character for llguidance, so no
  lexeme takes text that a shorter one could, where the grammar allows both.
- Refused, 400, with the line: a text that does not read (a string, class, group or repetition not closed, `::=` missing, an unknown escape, a repetition of
  nothing), a rule used and not written, and token references (`<...>`, `<[id]>`), which llguidance's grammars of text cannot hold here. A grammar with no `root`,
  or a rule that matches only the empty text, is refused in words.
- `guided_grammar` and `structured_outputs.grammar` are read as GBNF where their text is written as GBNF (its first rule `name ::=`), else as Lark or llguidance's
  list, as before.
- The tests: `gbnf_grammars_take_what_they_define` (a set written for them: JSON, a list, arithmetic, chess moves and the form's other parts, each taking the texts
  its GBNF defines and refusing others, through llguidance), `a_gbnf_that_does_not_read_is_refused_with_its_line`, `a_gbnf_grammar_holds_the_reply`. The reader is
  in the fuzz targets (`gbnf`, and `constraint`'s sixth form).

### A prompt longer than the context

A chat whose prompt does not fit is refused (400, `context_length_exceeded`) unless the request asks for its oldest turns to be dropped. What each API does by
default, and how a request asks:

| API | by default | a request asks with |
| :--- | :--- | :--- |
| Ollama's `/api/chat`, `/api/generate` | the oldest turns are dropped | `"truncate": false` refuses it instead; `"shift": true` lets the reply go on past the context's end (below) |
| OpenAI's chat and completions | refused | `truncate_prompt_tokens` (vLLM's field): -1, as much as fits the context, or a number of tokens; `truncation_side` for a plain prompt |
| Anthropic's `/v1/messages` | refused | `truncate_prompt_tokens`, as above |
| OpenAI's `/v1/responses` | refused | `"truncation": "auto"` (the Responses API's own field) |

- A chat loses whole turns, the oldest first, and the fewest that make it fit: a turn is a user's message with all that follows it up to the next user's (the
  assistant's answer, its tool calls and their results), so a turn is never cut inside, a tool call is never parted from its result, and what is kept begins with a
  user's message. The system messages the chat begins with are always kept, and so is its newest turn: where they alone do not fit, the request is refused.
- To fit the context, the prompt is held to the context less the reply's room: the length the request asks for (`max_tokens`; Ollama's `options.num_predict`), up
  to half the context, else a quarter of the context. `truncate_prompt_tokens: N` holds it to N tokens. A prompt and a `max_tokens` that the context has no room
  for after the cut are refused as before.
- A plain prompt (`/v1/completions`, Ollama's `raw` prompt) is cut by tokens: its start is dropped (`truncation_side: "left"`, the default) or its end (`"right"`).
  A fill in the middle (`suffix`) is not cut. A chat takes `"left"` alone.
- The reply says what was dropped, `"truncated": {"messages": M, "tokens": N}`: in the JSON reply and every chunk of a stream (OpenAI's), in the message
  (Anthropic's: the JSON reply and `message_start`), in the response object (the Responses API's), and in the last line (Ollama's). The usage counts the prompt as it
  ran: `prompt_tokens` (Ollama's `prompt_eval_count`) is the cut prompt's. A reply whose prompt was not cut has no such field. Where a text was past the
  bound of what is tokenized whole, `tokens` is counted from the slice of it that was tokenized, and `truncated` has `"tokens_estimated": true`.
- What the cache holds is reused after a cut as before: a block is found by its tokens and the tokens before it, so a cut prompt finds only the blocks it begins
  with whose tokens are unchanged (its system prompt, where nothing before it was dropped), never a block of what was dropped.

`"shift": true` (Ollama's field; off unless a request sets it) lets a reply go on past the context's end: when the context is full and the reply has not the length
it asked for (`num_predict`; with none, ten contexts at most), the oldest half of what the model has read after its system prompt is dropped, the reply so far
included where it reaches that far back, and the model reads the rest again and goes on writing. This changes what the model has read: the turns it no longer sees
are gone from its context, and it answers from what is left. The last line says the tokens dropped so, `"shifted_tokens"` in `truncated`, and `prompt_eval_count`
counts the tokens read again that the cache did not hold. A reply held to a grammar, or with images, is not shifted (it ends at the context's end, `length`), and a
thinking's budget (above) is counted again from a shift.

What a shift keeps and drops can be said as llama.cpp's request says it: `n_keep` (Ollama's `options.num_keep`; llama.cpp's name at the top of the request
goes over it) keeps the prompt's first N tokens in place of the system prompt, the BOS token beside them where the prompt begins with the template's, -1 the
whole prompt, at most the context less 4; `n_discard` drops N tokens a shift in place of half of what is not kept: at least two blocks' worth (32 tokens, what the context needs to
read the rest again and go on: Glyd reads it again where llama.cpp moves its cache), at most all of them but one. Below -1 and
below 0 they are refused in words. Ollama's own default `num_keep` of 4 is not taken where a request names none: the system prompt is kept, as before.

The tests: `a_chat_longer_than_the_context_loses_its_oldest_turns_where_it_asks`, `a_reply_shifted_past_the_context_goes_on`, `a_chat_is_cut_by_whole_turns`, `a_shift_keeps_and_drops_what_the_request_says`
(`glyd-engine/src/server/overflow.rs`).

### Audio in a chat

A model whose family has an audio tower the engine runs (Muse Spark's: its raw waveform at 24,000 samples a second, 1,920 samples a token) reads clips
of audio in a user's message; the server says so at its start (`audio: clips of up to 60 s ...`), in `capabilities` and in `modalities.audio`.

- OpenAI's part `{"type": "input_audio", "input_audio": {"data": BASE64, "format": "wav"}}` (the data may be a data: URL too), and vLLM's
  `{"type": "audio_url", "audio_url": {"url": URL}}` (a data: URL, or an http(s) URL fetched as an image's is, within the same hosts and time and
  25 MB). Ollama's `images` carry a clip the same way (a WAV file's base64). Anthropic's Messages API has no audio block. A system message carries none
  (`System message cannot contain audio.`).
- A clip is a WAV file: PCM of 8, 16, 24 or 32 bits or float of 32 or 64 bits, the extensible format too, any number of channels (averaged into one,
  as librosa's `to_mono`). `format` is not needed: the bytes say what they are. Any other file is refused in words (Speech to text, below, reads more kinds).
- A clip at another rate than the tower's is resampled in the engine's own code: band-limited interpolation by a windowed sinc (a Hann window over 6
  zero crossings, the cut-off at 0.99 of the lower rate's half), which is torchaudio's `resample` with its defaults, the resampler vLLM gives a clip.
  A rate whose ratio to 24,000 reduces to large numbers is refused (8,000, 11,025, 16,000, 22,050, 32,000, 44,100 and 48,000 all resample).
- Its tokens are its samples at 24,000 a second over 1,920, rounded up; the samples are padded with zeros to whole tokens and cast to bf16, as the
  release's feature extractor and model do. The template writes the part as `<|audio|>`, and the prompt has `<|soft_audio_start|>`, that many
  `<|audio|>` tokens and `<|soft_audio_end|>` there, as the release's processor puts them. The tower's rows are written over those tokens'
  embeddings at their places in the sequence when the prompt is read.
- Bounds: a clip of at most 60 seconds and 25 MB (vLLM's bound of an uploaded clip) and of at most 512 M multiplications of resampling, read from
  its header before it is decoded; at most 16 clips a prompt unless `--limit-mm-per-prompt '{"audio": N}'` says another (`At most N audio(s) may be
  provided in one prompt.`). Past them, 400 in words. Its decoding takes its share of the server's memory for media (`--media-memory`, Limits). The audio
  tower's room on the GPU for a clip of 60 seconds is kept beside the sequences' memory from the start.
- A model that reads no audio refuses an `input_audio` or `audio_url` part, 400 (`a message part of type "input_audio": this model reads text only`,
  or `... text and image_url parts` for a model that reads images).
- Not here: `/v1/realtime`, audio in a reply, video.

### Speech to text

`POST /v1/audio/transcriptions` writes down the speech of a file, and `POST /v1/audio/translations` writes it in English: OpenAI's routes, for a model that
reads audio (Audio in a chat, above). A model that reads none answers 400 and says what to serve.

```
curl http://127.0.0.1:8000/v1/audio/transcriptions -F file=@talk.mp3 -F model=MODEL -F language=en
{"text":"...","usage":{"type":"duration","seconds":42}}
```

- The request is a form (`multipart/form-data`), its file in the field `file`. WAV, FLAC, MP3, Ogg (Vorbis, or Opus of one or two channels), M4A and AAC
  are read, told by the file's bytes and not by its name; any other is refused in words. The file is sent, not fetched: there is no field for an address.
- The audio is cut into pieces of at most 30 seconds, each at the quietest tenth of a second of its last second. Each piece is a chat of one turn with the
  model served, its clip and one line that asks for its text, so its tokens are counted and its prompt read as a clip's in a chat are. The pieces run one
  after another, and the answer is their texts joined.
- `language` is a code of ISO 639-1 (or the language's name in English), told to the model; `prompt` is the text before the audio, or names and terms for
  their spelling, told to the model too. `temperature` is 0 where it is not given; `top_p` and `seed` are taken.
- `response_format`: `json` (as above; a translation has no `usage`), `text`, or `verbose_json`: `task`, `language` (what the request said, `null` where it
  said none), `duration`, `text`, and `segments`, one a piece with the times it was cut at and its text. The model gives no times of its own, so `srt`, `vtt`
  and `timestamp_granularities[]=word` are refused, and so are `diarized_json` and `include[]=logprobs`. A field that is not known is refused by its name.
- `stream=true` (a transcription in `json` or `text`): OpenAI's events, `transcript.text.delta` with each `delta`, then `transcript.text.done` with the whole
  `text` and the tokens as `usage`. A failure after the stream began is an event with an `error`.
- Bounds: a file of 25 MB and of 600 seconds (vLLM's bounds of an upload), at 8,000 to 192,000 samples a second and of 8 channels at most, each looked at
  before the audio is decoded where the file says it; the request's body is within `--max-body-bytes` like any other, 16 MiB unless it is set. The decoding
  takes its share of `--media-memory`. A piece's text is at most 1,024 tokens and 15 for each second of it.
- `glyd service` passes the request to the model that the form's `model` names.
- Every format above was read by a running server from one real speech, with a small random model behind it, so the routes, the lengths and the cuts are tried
  and the text is not: no release has written down speech through them on a GPU yet.

### Counting a prompt, its ids and its text

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/glyd/tokenize \
  -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"chat_template_kwargs":{"enable_thinking":false}}'
{"prompt_tokens":17,"max_model_len":4096}
```

The body is the request's (`messages`: a chat's; else `prompt`: a plain completion's), read by the same code as the
request: the tokenizer, the chat template with its arguments and tools, the special tokens and the thinking setting are the
reply's. It refuses what the request would be refused for, runs nothing, and its count is the reply's `usage.prompt_tokens`
(17 and 17 in the record). It does not wait for the replies that run: the answer is made on the request's own thread, not in
the scheduler's.

That answer, the count alone, is what a body gets that asks for no more: a client that reads those two keys and no others
reads it as before. With `"return_tokens": true` the answer has the ids and, for a chat, the text:

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/glyd/tokenize \
  -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"chat_template_kwargs":{"enable_thinking":false},"return_tokens":true}'
{"prompt_tokens":17,"count":17,"max_model_len":4096,"tokens":[248045,846,198,...],"token_strs":null,
 "prompt":"<|im_start|>user\nName three primary colors.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"}
```

(The ids and the text in this sample are an illustration of the shape, not from the record.)

| field | |
| :--- | :--- |
| `prompt_tokens`, `count` | how many tokens the prompt is (`count` is vLLM's name for it) |
| `max_model_len` | the context |
| `tokens` | the ids the engine runs for this request, in order. A plain completion with several prompts has a list for each, and the count is all of them |
| `token_strs` | with `"return_token_strs": true`, each token as the vocabulary names it; else null |
| `prompt` | a chat's only: the text its template made, a forced call's opening at its end where the request has one |

- `POST /tokenize` is the same endpoint under the name vLLM's and llama.cpp's clients ask for, and always answers with the
  ids. `"return_token_strs": true` and `"with_pieces": true` ask for the ids too.
- The ids are the ones a chat request with the same body runs: a router that holds the cache's events (below) computes a
  prompt's block names from `tokens` and finds the server that holds its start. The tests
  `the_ids_of_a_tokenize_are_the_ids_the_engine_runs` (each family's chat template on a made-up model: the usage, the events'
  tokens and the names against the events) and `detokenize_of_tokenize_is_the_text` hold this.
- A model that reads images has each image's place in `tokens` as long as its tokens, and one that reads audio each clip's between its two marks;
  `prompt` is the text before that.
- A prompt longer than the context is counted and listed, not refused: the request it stands for would be.
- llama.cpp's body is read too: `{"content": "text"}` is a plain prompt with no special tokens added unless `"add_special": true`,
  and `"with_pieces": true` gives `tokens` as `[{"id", "piece"}]`.
- `POST /apply-template` (llama.cpp's name) takes a body with `messages` and gives the same answer, the `prompt` in it.

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/glyd/detokenize \
  -d '{"tokens":[248045,846,198]}'
{"prompt":"<|im_start|>user\n","content":"<|im_start|>user\n"}
```

`POST /v1/glyd/detokenize` (and `/detokenize`) gives the text of `tokens`, a list of ids of the vocabulary, with the special
tokens in it unless `"skip_special_tokens": true`. The text is under `prompt` (vLLM's name) and `content` (llama.cpp's). A
body that is not JSON, has no list, or has an id the vocabulary does not hold is 400.

### Usage

`prompt_tokens`: the prompt's tokens as the template made it. `completion_tokens`: every token made, the thinking, the
answer and the end token where the reply ends by it. The thinking's share is `completion_tokens_details.reasoning_tokens`, for a
chat on a model whose thinking the server follows (The thinking's budget, above); a plain completion, and a model with no
reasoning marks, have no such key.

## Replies

A JSON chat (from the record; DIR is the directory served):

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
{"id":"chatcmpl-8","object":"chat.completion","created":1792451404,"model":"DIR","choices":[{"index":0,"message":{"role":"assistant",
 "content":"The three primary colors in traditional color theory ... (additive color mixing, such"},"logprobs":null,"finish_reason":"length"}],
 "usage":{"prompt_tokens":17,"completion_tokens":64,"total_tokens":81}}
```

With the thinking on, the message has `reasoning_content` and `reasoning` (the same text) beside `content`.

A streamed chat:

```
curl -sN -H "Authorization: Bearer $GLYD_API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8238/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"What is 17 times 23?"}],"max_tokens":1024,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
data: {"id":"chatcmpl-11","object":"chat.completion.chunk","created":1792451405,"model":"DIR","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}
data: {"id":"chatcmpl-11",...,"choices":[{"index":0,"delta":{"reasoning_content":"Thinking","reasoning":"Thinking"},"logprobs":null,"finish_reason":null}]}
...                                         (the thinking, then deltas with "content")
data: {"id":"chatcmpl-11",...,"choices":[{"index":0,"delta":{"content":"\n"},"logprobs":null,"finish_reason":null}]}
data: {"id":"chatcmpl-11",...,"choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}
data: {"id":"chatcmpl-11",...,"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":662,"total_tokens":682}}
data: [DONE]
```

- The first event of each choice carries the role and `"content":""`. A delta carries `reasoning_content` and `reasoning`
  (the same text), or `content`, or `tool_calls`.
- `finish_reason`: `stop` (the end token, a stop string or stop token), `length` (`max_tokens`, or the
  context full), `tool_calls`, `cancelled` (a cancel by id, a cancel of all, or the client gone: below).
- The usage event (`"choices":[]`) comes only with `stream_options.include_usage` (or, for every stream, where the operator says
  `--enable-force-include-usage`, vLLM's flag: every chunk then carries the usage so far too, as with `continuous_usage_stats`). Then `data: [DONE]`, and the chunked
  body ends. With `continuous_usage_stats: true` beside it (vLLM's field), every chunk carries the usage so far in
  place of `"usage": null`: `prompt_tokens`, the choice's `completion_tokens` up to that chunk (0 in the role's chunk) and `total_tokens`; without
  `include_usage` it does nothing, as in vLLM.
- While a request waits for its turn or its prompt is read for more than a second, the stream's headers go out and an SSE
  comment (`: waiting`) comes after each second the stream is silent, between its tokens too. `--sse-keep-alive-interval SECS` (vLLM's flag) sets the seconds
  of silence before a comment, and 0 sends none (the headers still go out after the first second); the Messages stream's `ping`s and Ollama's lines are as
  they were.
- `stream_interval: N` (vLLM's field, 1 or more; chat and completions) sends a delta every N tokens instead of every token: the first token's at once, then
  one for each N tokens, and what is left with the last chunk. The text is the same; a delta's thinking, answer and calls stay in their order (where a token
  would put them out of it, what is held goes first). Below 1 is refused (`stream_interval must be at least 1, got 0.`); a reply that is not streamed does
  not read it. The text and the usage (`stream_options.include_usage`) are the same at every interval. The Anthropic, Responses and Ollama streams send a delta
  every token. `--stream-interval N` (vLLM's flag) is the interval of every stream whose request names none, the four APIs' alike; a request's own goes over it.
- An error after the stream began: `data: {"error":{"message":"...","type":"server_error"}}`, then `data: [DONE]`.
- Every stream's head (the completions', the Messages', the Responses' and Ollama's lines) has `X-Accel-Buffering: no`, so that a proxy such as nginx passes
  each event on as it comes rather than holding it in its buffer (TGI's streams say the same), and two of TGI's timing headers that are known as a stream
  begins: `X-Prompt-Tokens` (the prompt's tokens) and `X-Validation-Time` (milliseconds from the request read to its prompt made and sent to the engine: its
  parsing, its chat template, its tokens).

### How far the prompt is read

A streamed request with `"return_progress": true` (llama.cpp's field) is told how far its prompt has been read, before its first words: after each chunk of the
prompt the scheduler runs, and at once where the cache holds some of it. A chat or completions stream has a chunk of no choices for it:

```
data: {"id":"chatcmpl-1",...,"choices":[],"prompt_progress":{"index":0,"total":154,"cache":0,"processed":32,"time_ms":2}}
data: {"id":"chatcmpl-1",...,"choices":[],"prompt_progress":{"index":0,"total":154,"cache":0,"processed":64,"time_ms":2}}
...
data: {"id":"chatcmpl-1",...,"choices":[],"prompt_progress":{"index":0,"total":154,"cache":0,"processed":154,"time_ms":3}}
```

- `total` is the prompt's tokens, `cache` those found in the cache (they count as done at once: the first event of a prompt the cache holds most of says them),
  `processed` those read so far, the cache's among them, rising to `total`; `time_ms` the milliseconds since the request came; `index` the choice (the first
  of each prompt says it; the others of `n` find its prompt in the cache).
- The Anthropic stream (`/v1/messages`, the same field) has an event of its own, `event: prompt_progress` with `{"type":"prompt_progress","prompt_progress":{...}}`,
  among its pings; Ollama's (`/api/chat`, `/api/generate`, the same field at the top of the request) a line with no words, `"done":false` and `prompt_progress`.
  The Responses API has none.
- A request that does not ask, or does not stream, gets none of them: its stream is what it was before, byte for byte. The `: waiting` comment stays, for both.
- The chat page asks for it and shows the share of a long prompt read in place of its dots.
- The library's stream (`engine_api::Stream`) has the same event (`sched::Ev::Progress`) where the request's `Reply::progress` asks for it.
- The tests: `a_long_prompt_says_how_far_it_is_read` (the scheduler, on its made-up model), `a_stream_says_how_far_its_prompt_is_read` (the three streams).

Errors before a reply:

```
400 {"error":{"message":"use_beam_search is not supported by this engine yet","type":"invalid_request_error","param":null,"code":null}}
400 {"error":{"message":"This prompt has 15 tokens and asks for up to 5000 more, 5015 in all: longer than the model's context of 4096 tokens: maximum context length (a longer one: --context N)","type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}
401 {"error":{"message":"Incorrect API key provided: the server's key is needed as `Authorization: Bearer <key>`.","type":"authentication_error","param":null,"code":"invalid_api_key"}}
404 {"error":{"message":"no request has this id (the last 64 that ended are kept)","type":"invalid_request_error","param":null,"code":null}}
421, 403: {"error":{"message":"...","type":"Forbidden","code":421}}     431: a header block past 64 KiB or 256 headers     503: past 50,000 open connections or 8,192 requests in flight
429 {"error":{"message":"Model is overloaded","type":"rate_limit_error","param":null,"code":null}}     (past --max-concurrent-requests; 503s past the queue's bounds: Limits)
503 {"error":{"message":"another program has taken the GPU memory this request needs: ...","type":"server_error","param":null,"code":null}}     (with Retry-After: 5: The scheduler)
```

## The fingerprint

Every chat, completion and Responses reply has `system_fingerprint`, and so has each chunk of a stream (the usage chunk
too; in a Responses stream, each event that carries the response object). It is OpenAI's field, written as vLLM writes its
own: `glyd-VERSION-HASH`, the build's version and eight hexadecimal digits of a SHA-256. `/v1/glyd/info` says the same
string. The recorded replies above are from before it was added.

`--fingerprint-mode` (vLLM's flag) says what it is: `full` (the default) and `hash` this fingerprint (vLLM's `full` adds its
parallelism degrees to `hash`; Glyd's has none to add), `custom` the string `--fingerprint-value TEXT` gives, `none` null (in
`/v1/glyd/info` too). A value without `custom`, or `custom` without a value, stops the start.

```
{"id":"chatcmpl-8","object":"chat.completion","created":1792451404,"model":"DIR","system_fingerprint":"glyd-0.35.1-5d0c2f9a","choices":[...],"usage":{...}}
```

The hash is over what serves and can change a reply:

- the build: its version, the commit it was built from, whether it is a development build, and which kernels it carries
  (NVIDIA's for a CUDA 12 driver or a newer one, or AMD's);
- the model: its repository, revision, source, the Glyd that made it and its files with their sizes and digests, as
  `/v1/glyd/info` has them in `model`; the level loaded and whether it is lossless; the precision (the keys' and values'
  format with it);
- the backend: the GPU's name, compute capability, CUDA version and driver;
- the settings: the context, the chat template's text (the operator's file's, where one is given) and the special tokens it
  names, the default sampling (temperature, top_k, top_p, min_p, the penalties, the least length, and the samplers' order where it is not the default), the operator's defaults for
  the chat template (thinking, the other default arguments, the table from a reasoning effort), the default budget of a
  reply's thinking, `GLYD_ENGINE_BATCH_PREFILL`, and `--exact-replies` where it is on (a server without it says the fingerprint it
  said before).

Nothing of one run is in it: no time, no port, not the name or tag the model was started under, not the GPU's ordinal. So a
server started again with the same build, model, GPU and settings says the same fingerprint, and a change of level, of
template or of a default says another (`the_fingerprint_is_the_builds_the_models_and_the_settings`). `--users` is not in
it. `glyd service` passes each model's replies through as they are, so a reply through the service carries its model's
fingerprint.

What it promises: two replies with the same fingerprint came from the same build, model and settings. By default it does not promise
that the same request and `seed` give the same bytes (a server started with `--exact-replies` does: Exact replies, below): a reply may depend in its last bits on what ran beside it (Requests,
above: `GLYD_ENGINE_BATCH_PREFILL=0`, and the models whose expert cache computes on the host). The same holds for a
request asked a second time of one server, which continues from the sequence the first left: its logits can differ in
their last bits from the first's. Where two tokens are level, a last bit picks the other, and the reply differs from
there on. Measured on one release at the lossless level, greedy: 16 requests at once, 5 to 7 replies of 16 were the
reply alone, and 16 of 16 with `GLYD_ENGINE_BATCH_PREFILL=0`, for about 4% of the tokens a second and a later first
token (`benchmarks/gpu/rtx4080s-replies-under-load-2026-12-06`). No request's reply depends on another's content. Without
exact replies the fingerprint tells a client when a difference between two replies can be the server's doing, and no more.

`GET /version` answers the build's version with no key, as `/health` does:

```
curl -s http://127.0.0.1:8238/version
{"version":"0.35.1","commit":null,"api":"glyd-serve/1"}
```

## LoRA adapters

`glyd serve MODEL --lora NAME=PATH_OR_REPO` serves a PEFT LoRA adapter beside the model: PATH a directory that holds `adapter_config.json` and
`adapter_model.safetensors` (as PEFT's `save_pretrained` writes them), or REPO its Hub id (`ORG/NAME`, its two files downloaded into the Hub cache as
the server starts). Give `--lora` once for each adapter; they are served together, on one load of the model. A request runs with an adapter where its
`model` is the adapter's NAME, as vLLM's `--lora-modules` adapters are selected; any other `model` runs on the model itself. `/v1/models` lists each
adapter after the model, with the model as its `parent` and its directory as `root`, and a reply's `model` is the adapter's name on every API (chat and
completions, Anthropic's Messages, the Responses API, Ollama's `/api/chat` and `/api/generate`).
A variant made with an Ollama Modelfile's `ADAPTER` line (`glyd create NAME -f Modelfile`, docs/service.md) is served by `glyd serve NAME` with its
adapter under the variant's name, and every request to that server runs with it, as Ollama runs a model made with `ADAPTER`; `glyd service` serves it
on a server of its own, where a request that names the variant runs with it.

How an adapter runs: the model's products are what they are without it, at any level (the lossless packs or a lossy level's), and after each product an
adapter adapts, the adapter's low-rank update is added to the product's output: `y + s B (A x)`, `s` its `lora_alpha / r` (`lora_alpha / sqrt(r)`
with `use_rslora`, and a module's own rank and alpha where `rank_pattern` or `alpha_pattern` names it), fp32 inside and rounded once into the bf16
output. The update is never folded into the weights, so the model's own replies are as they were, and requests of different adapters (and of none) run
in the same batch, each row of a pass with its own request's adapter. The prefix cache is the adapter's own: what one adapter's requests leave is
found by that adapter's requests alone (its scope is the request's `cache_salt` and its adapter). A module lands on the product the model's
description stacks it in (q, k and v in one product, gate and up in another) by its matrix's name: the adapter's
`base_model.model.NAME.lora_A.weight` adapts the checkpoint's `NAME.weight`.

What is refused as the server starts, in words: a PEFT method that is not plain LoRA (`use_dora`, `lora_bias`, a `bias` other than `none`,
`modules_to_save`, activated LoRA's `alora_invocation_tokens`, `layer_replication`, `fan_in_fan_out`, `target_parameters`, `trainable_token_indices`,
an `init_lora_weights` that changes the base model's weights: PiSSA, OLoRA, CorDA, LoftQ), an embedding's LoRA, a pickled `adapter_model.bin`, a
module the model's description has no product of, or computes in an operation that takes no adapter (a mixture's experts, a latent attention's own
products), an A or a B whose shape is not the module's at the adapter's rank, `--exact-replies` (exact replies are held by a check of the kernels
that has not been made for the adapters'), a model whose layers are cut over GPUs, and the CPU backend (`--device cpu`, or no GPU found), which runs no
adapter yet. A GGUF adapter (llama.cpp's form) is not read.

`/v1/glyd/info`'s `adapters` (`info_version` 19) lists each adapter: `name`, `source` (as given), `root` (the directory read), `rank`, `alpha`,
`rslora`, `scale`, `modules` (the products it adapts), `target_modules` (its config's), `bytes` (its A and B on the GPU, bf16) and `default` (true for
a variant's adapter that every request runs with) and `version` (1 for an adapter the server started with, one more for each load of its name while it
runs); empty where none is served.

Loaded and unloaded while the server runs: `glyd serve MODEL --lora-dir DIR` names the one directory adapters are loaded from, each by its name
(`DIR/NAME`, a PEFT adapter's directory); those in it as the server starts are served from the start. `POST /v1/load_lora_adapter` with
`{"lora_name": "NAME"}` reads `DIR/NAME` and serves it at once (a request whose `model` is NAME runs with it), and `POST /v1/unload_lora_adapter` with
`{"lora_name": "NAME"}` stops serving it (vLLM's routes and field names; SGLang's `/load_lora_adapter` and `/unload_lora_adapter` are the same). They
are the account's own, as the KV files' routes: from this computer's own address, with the account's secret in `X-Glyd-Auth`. A path is never taken from
the request (`lora_path` is refused): NAME is 1 to 64 letters, digits, `.`, `_` and `-`. The adapter's directory and its two files are opened by name, never
through a link, and without waiting; each file is checked on that handle to be a regular file within its limit and read through it, within 2 minutes (past
it: 504): a link, a pipe or a device in a file's place is refused (400). `adapter_config.json` is read up to 1 MiB and `adapter_model.safetensors` up to
8 GiB (past either: 413); at most 256 adapters are served at
once and 4,096 versions loaded in a server's life (past either: 409); one load or unload runs at a time (another: 429). Each load is a version of its
own: loading a NAME that is served is refused unless `"load_inplace": true`, which serves the new version to the requests that come after it, while the
requests that began with the old version end on it (it is let go once none waits or runs with it). An unload stops new requests at once (a request
that names the adapter is then refused with 404 and the adapter's name, not answered by the model itself), waits up to 30 s for the requests that run
with it, and is refused (409, the adapter served on) where they have not ended by then. The answers: `{"lora_name", "version", "replaced"}` and
`{"lora_name", "unloaded": true}`. The adapters' stacks on the GPU are made as the server starts, for the modules and ranks of the adapters it starts
with (so `--lora-dir` needs one adapter in DIR, or one `--lora`, at start): a version loaded later lands only on the modules those adapt, at a rank they
hold, and is refused in words otherwise. `--max-loras` and `--max-cpu-loras` with `--lora-dir` are taken as given, not cut to the adapters given at
start.

How many are on the GPU: every adapter given, unless `--max-loras N` says fewer (vLLM's flag). The GPU then has N slots for adapters, and the rows
of one pass run with at most N of them. An adapter is copied into a slot when a request that runs with it begins: an empty slot, else the slot of the
adapter used longest ago that no running request uses. A request whose adapter is in no slot while every slot's adapter is in use waits, and the
requests behind it whose adapters are in the slots already (or that name none) go first; it runs when one of those adapters is no longer used.
`--max-cpu-loras M` (vLLM's flag; never fewer than N) keeps M adapters in the computer's memory, ready for a slot, and only M: the others' weights
are let go as the server starts, once each is read and checked. One that is not kept is read again from its directory when a request asks for it, on a
thread of its own, while the requests running go on; the request waits until it is ready. Its files are read once, hashed, and held to what was served:
the same files, the same bytes, the same shapes; otherwise the request is refused (503) with the adapter's name, and the server's log says why. An
adapter stays in its slot `--lora-min-slot-ms` at least once copied there (500 ms where not set), so the slots change at most N times in that time
whatever the requests ask; with per-key fairness (`--key-policy`), a request that makes a copy into a slot is charged 2,048 prompt tokens for it.
`--max-loras` and `--max-cpu-loras` are every adapter given where they are not set.

What is not done yet: an adapter loaded while the server runs on modules or at a rank the adapters it started with do not have, GGUF adapters, the
adapters' memory in the plan (`glyd fit` does not count it), metrics of the adapters in use, and a check of exact replies with adapters. The update
is computed by kernels of its own after the product, a pass's rows of all its adapters at once; they are not tuned for speed.

## Exact replies

`glyd serve MODEL --exact-replies` makes a request's reply the same bits whatever the server is doing: its tokens and every log-probability
are the same whether the request runs alone, beside other requests, arrives while others decode, is asked a second time, is a
conversation's next turn, or is sent back to wait and run again (for room in the KV cache, for a request of a higher priority, or for the
KV cache made smaller while another program wants the GPU's memory). It is one mode for every model, on one GPU or several, taken one of
two ways by what the model is, and refused in words for the models neither way holds (below). It is off by default, and a server without it runs as
it did.

Where it is: on NVIDIA GPUs, and on a Mac's GPU (Metal: On a Mac's GPU, below). The CPU backend does not have the mode: nothing there checks that
a reply is the reply alone, so `serve` and `run` with it are refused before the model is loaded, with the backend's name and the setting to leave
out. Versions up to v0.43.0 started on both, said `Exact replies:` and answered `"exact_replies": true` in `/v1/glyd/info`, with nothing to hold it.

Who reads what: `serve` and `service` take the flag, the variable `GLYD_EXACT_REPLIES` (1, true, yes or on) and the config file's
`exact_replies = true`, in `[global]` or a model's section, a flag over the variable and the variable over the file, as every setting
of theirs. The service starts each model's server with it where its flag or variable says so, or the file does for that model. `run`
takes the flag alone, as it takes `--host-margin`: it reads neither the variable nor the file, and a chat it hands to a running service
is served as that service was started.

What is the same: a request with the same prompt tokens, the same sampling fields and the same `seed`, on the same build, model, level
and GPU model (two replies with the same `system_fingerprint`, which has the mode in it). A request drawn with no `seed` draws its own.
Another GPU model, another driver's kernels or another build may round differently: the fingerprint says when.

Why a mode is needed. By default a row's products are computed by the kernel that is fastest for the pass's row count, two kernels differ
in their sums' last bits, and where two tokens are near level a last bit picks the other: the reply then parts from the reply alone. The
mode holds every row to what it is, one of two ways. The server says which at its start (`Exact replies:` or `Exact replies, one a pass:`).

**Batched**, for the plain dense family (a decoder of dense attention over every key and gated MLPs, its matrices packed: every level but
hummingbird). Requests are still batched, a round is still one pass for the rows that decode and the prompts that come in, and a kept
prompt is still gone on from. A row is computed by what it is:

- a row that decodes takes the step product in launches of at most 16 rows (48 where the GPU's class has the engine's wider ones), whose bits are the row's own at any of those counts;
- a prompt's row takes the prompt kernel in tiles of 128 rows, each tile cut alike whatever runs beside it; the attention's prompt kernel whatever the chunk's
  length, where a short chunk took the decode kernel;
- both products cut a row's sum over the matrix's columns at the same places for every row, which the whole matrix's shape and the GPU's
  model give, never the number of the matrix's rows a GPU holds (by default the cut fills the GPU, and differs from row to row);
- the keys and values of a token are then one thing as a prompt's row and another as a decode step's. So the cache is gone on from where
  it holds prompts alone: a finished request's sequence is kept cut back to its prompt, blocks are found by name within prompts, and a
  conversation's next turn finds the turn before's prompt and reads that turn's reply again, as the same conversation sent whole does.

**One a pass**, for every other model, and for every model in stages over several GPUs: experts, recurrent layers, latent and compressed attention,
sliding windows, picked keys, matrices held as released in FP8, the hummingbird level. The server runs it as `GLYD_ENGINE_BATCH_PREFILL=0` runs any model: each prompt
in a pass of its own, in the chunks it has alone; the rows that decode in passes of at most 16, or 48 where the engine's few-row products
suit the model's matrices (the bits of so many rows are each row's own); a model with experts in passes of at most 16 where they are all in one
GPU's memory (more rows of such a model are not held to the bit), and one sequence a step where they are in the expert cache, across GPUs or at
the hummingbird level, and on Kimi-K3 and ERNIE 5.5, whose experts work in a latent space;
nothing kept, so a reply asked again and a next turn read their whole prompt again.

**On more than one GPU**, nothing is kept for a next turn. With its layers cut over the GPUs, a model runs a sequence a pass, so a reply is
the reply alone. With every matrix sliced across them, a step of several requests is one pass for all of them, as on one GPU, and a reply is
the reply alone where one GPU's is: with the mode, or with `GLYD_ENGINE_BATCH_PREFILL=0`. With the mode it is one GPU's reply too, bit for bit, on GPUs of one model that
read a prompt in chunks of one length and hold a context of one length: a row's sum is cut as the whole matrix's is, so a slice of the rows adds it in the order the
whole matrix does. Without the mode a slice is cut to fill its GPU, and its sums can differ from one GPU's in their last bits. A model
whose matrices are held as released in FP8 is refused where they are sliced across the GPUs (its layers cut over them, `--split`, run), as
the product of that format cuts its sums by the rows it is given. A cluster's machines (`glyd cluster`) do not take the flag.

**On a Mac's GPU** every token, a prompt's too, is computed by the kernels a reply's row takes, which add in one order however many rows they are
given, and its attention adds as its own position says. So requests are batched, prompts are read beside replies, and a next turn goes on from the
whole conversation that is kept, its reply too, with the same bits. Prompts are read slower, as their own kernels are not used. When the model
loads, the server reads a prompt of 150 tokens whole, in parts and beside another sequence, and refuses the mode in words if one bit differs. Longer
conversations, up to about 3,000 tokens, have been compared bit for bit on an M2; other chips and longer ones have not.

Both ways, a request sent back to wait and run again from its tokens reads its prompt as a prompt and each token it wrote a step, as it
first ran (by default the tokens it wrote are read in one prompt pass, whose kernels can round otherwise); one swapped to the computer's
memory and copied back goes on from its cache as it was.

At its start the server runs a few passes that compare a row's logits on the GPU it is on, and refuses the mode in words if one bit
differs, so a GPU whose kernels do not hold it is told and not served: batched, about a dozen (a prompt whole and in chunks, its last
token from the kept prompt, a row beside 1 and 16 others and beside a prompt's chunk); one a pass, a row beside 1 and 16 others.

What it costs. One a pass: prompts go one a pass. Requests that arrive together wait for each other's prompts, a next turn reads its whole
conversation again, and a model that runs one sequence a step (above) decodes one user a step, so it serves fewer tokens a second under load than without the mode;
a prompt's products run in tiles of 128 rows, as the batched way's do. Batched, measured on one release (Granite 4.2 3B at the lossless level, an RTX 4080 SUPER, 16 users;
medians of five):

| | default | `--exact-replies` |
| :--- | ---: | ---: |
| one user, 100-token prompt: first token, ms | 14.0 | 13.9 |
| one user: decode, tokens/s | 125.9 | 125.9 |
| one user, 6,000-token prompt: first token, s | 0.578 | 0.646 |
| 4 users: all users' tokens/s | 478.9 | 472.1 |
| 4 users: first token p50 / p95, ms | 39.7 / 46.5 | 49.9 / 59.6 |
| 16 users: all users' tokens/s | 1,560 | 1,528 |
| 16 users: first token p50 / p95, ms | 95 / 137 | 133 / 203 |
| 8 decoding while 8 prompts arrive: a decoding user's tokens/s in the 250 ms after | 80 | 68 |
| their longest wait for a token, ms | 42 | 60 |
| the arriving prompts' first token, median / last, ms | 44 / 76 | 66 / 113 |

Decoding costs nothing: a row that decodes takes the kernel it took. Prompts cost: a long prompt's first token comes 12% later (measured
2026-12-22, its products now cut alike in every row block and run many tiles a launch; the other rows are from 2026-12-06, before that, when
it came 28% later), and a first token under load came 39% (median) to 48% (95th percentile) later, for 2% of the tokens a second. A conversation's
next turn reads the last reply again as part of its prompt (a reply of 500 tokens: about 60 ms here), where the default goes on from it.

What it is refused for, at the start and in words (`exact replies (--exact-replies) are not held for this model: ...`), by neither way:

- a draft model (`--no-draft` serves it without): its rounds verify several tokens in one pass, and a request sent back would run again
  a step each (a draft head the release ships is left out instead, and the plan says so);
- a model whose expert cache has the computer compute some experts' products (an Ibis codes pack; Kimi-K3's and DeepSeek-V4's
  release-format experts beside a GPU whose tensor cores do not add as an A10's, an L4's or a Blackwell's do, compute capability 8.6, 8.9
  and 12.0, which a probe at load finds): the host sums a pair in another order than the GPU, and which pairs it takes turns on when copies land
  (docs/design/runtime.md, the expert cache's "Run to run");
- layers kept in the computer's memory;
- LoRA adapters (`--lora`): the adapters' kernels have not been held to the bit.

**Images and clips** are held too, on an NVIDIA GPU and on a Mac's (which reads no clips, in either mode). A tower reads one image or clip at a time,
whatever else the server is doing, cut by the image's own size; its rows are then rows of the prompt and take the way the model's layers take. A prompt is
gone on from only by a request with the same images in the same order. What is the same is as above: an image sent as other bytes, or read under another bound
of pixels, is another request.

**12-bit pages** (`GLYD_KV=lossless`) are held as bf16 ones are: every kernel makes a page's bf16 values again before it adds them, however the page is
stored. A step that finds no room for a page is discarded, and its request runs again as it first ran. A prompt's rows read the pages unpacked.

Without the mode, a request sent back to wait and run again from its tokens reads the tokens it wrote in one prompt pass, whose kernels can
round their sums otherwise than its decode steps did (those of the Qwen3.5 layout and of latent attention do); every token after it can
then differ in its last bits, and the reply part from the reply alone where two tokens are near level.

`glyd-engine roundcheck CASE --exact` (the batched way: every logit of a row at every row count, chunking and cache state) and `usercheck
CASE --exact` (either way: whole replies through the scheduler, greedy and drawn with a seed, at once, arriving rounds apart, asked again,
a next turn against the conversation sent whole, with the pools too small for all at once so that requests are sent back, run again and
swapped, and with the KV cache made a quarter of its size and whole again) hold it on every GPU job: a random plain dense model at each
level (batched), random models of the sliding-window, recurrent, expert, latent-attention, picked-key and FP8 kinds (one a pass), and
the refusals; and `--kv12` with either holds it over 12-bit pages. `scripts/ci_serve_images.sh` holds it for requests with images and clips, on a small
random model of each kind of tower. The start's check does not run a tower. `glyd-engine tpcheck DIR --exact` holds a model across GPUs to one GPU: every pass's logits and four replies at once, over
two places on the job's GPU, sliced and in stages, for random models of each kind whose matrices are sliced.
`benchmarks/gpu/rtx4080s-exact-replies-2026-12-06` has the batched way's measurement on a release. Not run: a GPU class other than an RTX
4080 SUPER's, an L4's and an L40S's; across GPUs, the two places of these checks were on one card, so neither separate cards nor GPUs of
different models together.

## Text diffusion models

A text diffusion model writes a block of tokens at a time: the block starts as masks, the model reads it whole, both ways, over several
passes, and each pass settles the tokens it is sure of. The engine has the block step for one family, LLaDA2, in 16-bit (penguin) on one
NVIDIA GPU, for `glyd run` and `glyd serve`. LLaDA2.2-mini has been run on one 48 GB GPU, alone and with four requests at once; its replies
were read and not compared with another engine's, so `glyd supports` does not list the family yet.

- **What the next pass is fed** is a rule. A release whose config names `delete_token_id` and `split_token_id` takes `indel`, which also
  changes tokens it has settled and lets the model take a position out or put one in; every other takes `confidence`, which settles the
  tokens above 0.95 and at least one a pass. `GLYD_DENOISE=confidence`, `edit` or `indel` names one; one that the model cannot take is
  refused at the start.
- **With a temperature** each masked position is drawn from its row (top_p, top_k and min_p as everywhere) and the rule is `confidence`.
  Positions drawn in the same pass do not know of each other, so a high temperature breaks sentences. A request that names no temperature
  gets 0, where the release's own files say no other.
- **Tools** are not served with LLaDA2.2: its template writes a call as the function's name and then its arguments as JSON, a form the server
  does not read yet, and a request with tools is refused with that reason.
- **`glyd fit`** gives the plan and its memory, and no speed: the planner's figures are of a token a pass.
- **Streaming** sends a block's tokens together, once the block is settled. An end token, a stop token, a stop string and `max_tokens` cut the
  reply inside a block, at the token they name.
- **The context** ends on a whole block: a reply stops, with the finish reason `length`, where its next block would pass the context.
- **Several requests** are served at once, each its own pass in turn. A prompt always runs from its first token: nothing is kept for a later
  request.

What a request asks for that turns on the tokens before each token is refused by name, with a 400: output held to a grammar or a tool call
held to its schema, log-probabilities, penalties, `logit_bias`, allowed lists and forbidden words, `min_tokens`, mirostat and adaptive-p, a
thinking budget, a LoRA adapter. Refused when the model loads: a draft model, `--exact-replies`, the levels below 16 bits, a model larger
than the GPU, several GPUs, and every backend but NVIDIA's.

## A request by its id: status and cancel

A reply's `id` is `chatcmpl-` (a chat) or `cmpl-` (a plain completion) and the request's `request_id`, or 32 hex digits, 128 random bits, where it gave
none. The other APIs' requests are found the same way: an Anthropic request by its message's `id` (`msg_` and 128 random bits, in `message_start` and the
reply), a Responses request by its response's `id` (`resp_` and 128 random bits, in `response.created` and the reply), and an Ollama request
(`/api/chat`, `/api/generate`, whose replies carry no id) by `ollama-` and the `request_id` it sends (not Ollama's field; one that sends none has 128
random bits of its own, not told).

A request is found by its id under the key it was made with alone: the SHA-256 of its bearer token (`Authorization: Bearer`, or `x-api-key`), the scope
stored responses have. Its status, its cancel and SGLang's `/abort_request` by its id answer that key; to any other key, and to a request that sends
none, the id is not there: 404, the answer of an id no request has (`/abort_request`: `{"aborted":0}`), so a caller can neither end another's request
nor learn that its id runs. This matters where keys tell callers apart: a server with no `--api-key` behind a proxy that gives each caller its own key
(`--key-policy`). A server with an `--api-key` has one caller as far as it can tell, every request the same scope; and requests that send no key are
one scope among themselves, as before. A request whose id is running under its key refuses a second one with it (400); two keys may name the same id. `POST /v1/glyd/requests/cancel` cancels every request that runs, as
each one's cancel does, and answers `{"cancelled":[...]}` with the status of each it asked; it is held as an abort of all is (below: this computer's own
address and `X-Glyd-Auth` for that path). A request refused before it ran is ended, `failed: ` and why.

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" http://127.0.0.1:8238/v1/glyd/requests/chatcmpl-rec-1
{"id":"chatcmpl-rec-1","state":"running","cancel":null,"began":1792451411.803,"ended":null,"how":null}
curl -s -X POST -H "Authorization: Bearer $GLYD_API_KEY" http://127.0.0.1:8238/v1/glyd/requests/chatcmpl-rec-1/cancel
{"id":"chatcmpl-rec-1","state":"cancelling","cancel":"asked","began":1792451411.803,"ended":null,"how":null}
... 0.016 s later:
{"id":"chatcmpl-rec-1","state":"ended","cancel":"asked","began":1792451411.803,"ended":1792451414.882,"how":"cancelled"}
```

| state | |
| :--- | :--- |
| `running` | the request runs, or waits for its turn |
| `cancelling` | asked to end (`cancel`: `asked` by the endpoint, or `client gone`), and the engine is not done with it yet |
| `ended` | the engine is done with every sequence of it: what they used is the next request's. `how`: `finished`, `cancelled`, or `failed: ...` |

- A cancel stops each sequence at its next token; one that waits for its turn is not run. The scheduler looks at what is asked to end at the start of each round, a prompt
  chunk or a decode step, so a cancel during a prompt is seen after the chunk in progress. The record's 0.633 s for a cancel 0.2 s into a 3,790-token prompt (0.016 s during a reply) is
  of the engine of that day, which read the whole prompt first; it has not been measured on this one.
- A client that closes its connection is cancelled the same way, seen at the next write or within a second: `ended` 0.031 s
  after curl was killed in the record.
- A cancelled request whose client still reads gets its end: finish_reason `cancelled` (Ollama's `done_reason` too; Anthropic's
  `stop_reason` stays `end_turn`, which has no other word for it), the usage, `[DONE]`. The status says `cancelled`.
- `ended` is said once every choice's thread has seen its sequence's end from the engine, before the reply's last bytes go
  out. Nothing is freed then: the KV and the state are made at load and the next request uses them (what a finished request leaves is kept for its conversation's next turn).
- The last 64 ended requests are kept; an id given again under the same key names the new request. Ids are matched as the path has them (no
  percent-decoding): give `request_id`s of letters, digits, `-` and `_`.
- SGLang's `POST /abort_request` asks by body: `{"rid": "chatcmpl-rec-1"}` (the reply's id, or the `request_id` it was given: `{"rid": "rec-1"}`, or a list of
  them) is a cancel of each of the caller's key, and answers `{"aborted": N}`, the requests it asked to end (0 where no running request of that key has
  the id: still 200, as SGLang's is).
- `{"abort_all": true}`, or a body with no `rid`, asks every running request to end. That is a request that manages the server, held as `glyd stop` holds one
  (docs/service.md, Managing models over HTTP): beside the key it comes from this computer's own address (`glyd serve` has no `--allow-remote-manage`), and it
  carries `X-Glyd-Auth: TS.MAC`, the HMAC-SHA256 of this account's secret over the server's port, the method, the path, the time and the body's SHA-256, good for a
  minute. A request without it, with one made for another port or body, or from another address is 403, and a server whose account has no secret yet
  (`glyd service` makes it) refuses every abort of all. The requests are every request tracked by id: the completions', Messages, Responses and Ollama's; an
  Ollama request's own `request_id` names it too (`{"rid": "o-1"}` for `ollama-o-1`).

## The cache's events

A router that sends a request to the server already holding its start reads what the cache holds by name: each step's blocks
stored (their names, the name of the block before them, their tokens) and removed. Off unless the server's operator sets
`GLYD_ENGINE_KV_EVENTS=1`: an event carries a prompt's tokens, and whoever reads the events reads every caller's prompts (with
no key on the server, whoever reaches its port). The blocks are the description executor's (the families it serves); 16 tokens
a block.

```
curl -s -H "Authorization: Bearer $GLYD_API_KEY" 'http://127.0.0.1:8238/v1/glyd/kv/events?after=41&wait=5'
{"next":43,"oldest":1,"gap":false,"batches":[{"seq":42,"ts":1795366128.125,"events":[
  {"type":"removed","blocks":["9f2c..."],"medium":"gpu"},
  {"type":"stored","blocks":["1a7e...","c03b..."],"parent":null,"tokens":[...32 ids...],"block_size":16,"medium":"gpu"}]}]}
```

- `after`: the newest batch already read (0: all kept); `wait`: seconds to wait for a batch where none is new yet (at most 10).
  Pass `next` as the next call's `after`.
- A block's name is 32 hexadecimal digits: the first 16 bytes of SHA-256 over the name of the block before it and its 16 token
  ids (the earlier block's 16 digest bytes as they came, then each id as 4 bytes, little-endian), the 16 bytes read as a little-endian 128-bit number and written
  as 32 digits, so the digits are the digest's bytes in reverse (`kv::block_hash`). A request's chain begins at its scope's root (`cache_salt`):
  the same hash over the text `glyd-kv-1` and the scope's key as 8 bytes, little-endian (`kv::block_root`; the key is 0 for no `cache_salt`, else the first 8 bytes of the salt's SHA-256 read little-endian, with the lowest bit set: `salt_of` in `src/server.rs`). `parent` null: the first stored block is its sequence's first.
- A block that holds an image's (or a clip's) tokens has more in its hash, after its ids, for each run of them: the text `shown`, the 32 bytes of the image's key (SHA-256 of its bytes and of how
  they are read), the run's number in its image as 4 bytes and where it begins, from the block's first token on, as 8 bytes (signed), little-endian (`kv::block_hash_at`). The blocks before a
  prompt's first image are named as a text's, so they are found by any prompt that begins with them; those from it on are found by a prompt with the same image in the same place. (A model that
  reads its images as pages has all of a prompt's images in its first block: there a token's place turns on the pages after it.)
- Batch 1 is `{"type":"cleared"}`: the cache holds nothing when the server starts. The last 1,024 batches are kept; `gap: true`
  says some after `after` are not. The first batch of that answer then has the number of the last one let go and says all that the cache held after it:
  `cleared`, then every block, each after the one before it in its sequence. So a reader that applies what it is given holds what the cache holds, from
  whichever batch it asks, and `after=0` is a dump of the whole cache.
- `medium` is the tier that holds the blocks now: `gpu`, or `cpu` for the host tier of KV pages (The host tier of KV pages, below): a block kept on the host as it
  leaves the GPU is `stored` on `cpu`, and one the host tier lets go for room is `removed` from `cpu`.
- The schema is part of `glyd-serve/1`: a change that breaks it is a new API version.

The same events over ZeroMQ, as vLLM publishes its own (`--kv-events-zmq tcp://*:5557`, with the events on): a PUB socket, each batch a message of
three frames, the topic, the batch's number as eight bytes (big-endian) and vLLM's `KVEventBatch` in MessagePack (`[ts, events, data_parallel_rank]`, the rank 0; `BlockStored` with
`block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, `lora_id`, `medium`, `lora_name`; `BlockRemoved`; `AllBlocksCleared`). A router or
indexer that reads vLLM's KV events (llm-d's, Dynamo's) subscribes to it as to a vLLM pod. The topic is `kv@POD@MODEL` (the pod's `POD_IP`, `POD_NAME` or
`HOSTNAME`, and the model's name) unless `--kv-events-topic` says another. A block's hash is the low 64 bits of its name; `medium` is `GPU` or `CPU`.
vLLM's `extra_keys` is not written, and `lora_id` and `lora_name` are always null: a block from a request's first image on, and every block of one with a `cache_salt` or an adapter, is told by its
hash alone, which only a request with the same ones has. A router that computes hashes from tokens alone finds nothing of those, and one that
matches by `token_ids` must not take them for a plain request's.
The socket has no authentication (ZeroMQ's NULL mechanism, as vLLM's): bind it to an address only the router reaches. At most 64 subscribers, 8 of one address; one
that does not read (1,000 messages or 64 MiB waiting), or that subscribes to no prefix of the topic within ten seconds, is dropped. Checked against libzmq 4.3.5
with a msgspec decoder of vLLM's shapes.

A subscriber that came late or missed batches asks for them again at vLLM's replay socket (`--kv-events-replay tcp://*:5558`, beside `--kv-events-zmq`): a
ROUTER socket that takes the number of a batch as eight bytes (big-endian) and sends every batch from it on, each as the PUB socket sends it, then a
message whose number is eight bytes of 0xFF and whose batch is empty. Where batches from that number on are no longer kept, the first one sent says all that
the cache held, as in the answer above, so a router that starts after the server learns the whole cache by asking for batch 0. It has no authentication
either, and whoever reaches it reads the tokens of every prompt the cache holds: bind it, as the other, to an address only the router reaches. At most 16 askers at a time, 8 of one address; one that asks nothing within thirty seconds, or does not read for sixty, is dropped. Checked against libzmq 4.3.5
(DEALER and REQ).

## The host tier of KV pages

A conversation that goes idle leaves its KV blocks in the GPU's cache until another request needs the room. With the host tier, a block that leaves the GPU so
is kept in the computer's memory by its name (the same name as in the events above), in the form the GPU held it (bf16 pages as their bytes, lossless 12-bit
pages as they are), and a request that begins with it has it copied back where the copy is priced under running its tokens again. The blocks come back bit
for bit: the conversation goes on with the tokens it would have had if they had never left (`a_conversation_whose_pages_left_the_gpu_comes_back_from_the_host`).
The usage counts the tokens of blocks copied back among those found in the cache (`prompt_tokens_details.cached_tokens`, `cache_read_input_tokens`), as it
counts those found on the GPU, and tells them by the same rule (a request with a `cache_salt`, or a server told its callers are one user with
`GLYD_ENGINE_CACHED_USAGE=1`: Endpoints, above; a request with neither is told no count, whatever it found).

- The price of a copy back is of this server's own measurements, none of them a constant of the hardware: the bytes the copy moves (the blocks the GPU lacks,
  and the blocks the copies would take the place of, which go to the host first) at the rates its copies to the host and back have gone at (measured on a
  block as the tier is turned on, then on every copy), against the tokens the copy saves at the rate the prompt passes have run at. A copy is taken where it
  is priced under four fifths of the recompute (`kv_host::pays`, `a_copy_back_priced_over_its_recompute_is_declined_and_costs_nothing`). One that is declined
  costs the request nothing: nothing is copied and the prompt runs as with the tier off. (A rule that priced the first copy of a start at the link's
  nominal 25 GB/s copied a 1,000-token prefix back in 0.40 s on an RTX 4080 SUPER where running it again took 0.29 s:
  benchmarks/gpu/rtx4080s-kv-host-tier-2026-12-02.)
- A poor reading of those rates does not last. At the start one far under what the GPU's bus carries (a thirty-second of it) is asked again a few times before it is used, since another program may
  hold the GPU or the bus just then. Later, where copies back were declined, the rates are measured again with a few blocks there and back, five seconds after the last time at the earliest and,
  while they turn out as they were, after twice as long each time, up to ten minutes; it is done between two steps where no prompt waits or is read, or at the latest after twice the wait
  (`a_poor_first_reading_of_the_copies_rates_mends_itself`). The start's lines say the rate copies back go at, and the log says once when they are priced out and when a new reading lets them in
  again, with the copies made and declined so far. `kv_host` of `/v1/glyd/info` has the rates (`out_bytes_per_s`, `back_bytes_per_s`), the copies declined for their price (`declined`) and how often
  the rates were measured again (`measured_again`), shown where cached usage is (`GLYD_ENGINE_CACHED_USAGE=1`: Endpoints, above) and null elsewhere.
- No request waits for the copy of a conversation nobody came back to. Most of what a busy server's cache lets go is asked for once, so its blocks are copied
  beside the steps, ahead of their going, for under a hundredth of the GPU's time; where that has not kept up (many long prompts at once), a block goes
  without a copy, its name is kept (16 bytes), and its conversation, if it comes back, runs those tokens again. The blocks of a conversation that came back
  before, or of a start that several share (a system prompt), are never lost so: a step that needs their place waits for the copy
  (`a_block_that_leaves_says_whether_its_conversation_came_back`). A sleep and a conversation saved to a file (below) copy what they are asked to.
- `--kv-host-memory GIB` (`GLYD_KV_HOST_MEMORY`, `kv_host_memory` in the config file; `glyd service` passes it to each model) bounds it: 8 GiB where it is not
  set, and never more than the computer has free after the experts' memory less what is kept for the system (`--host-margin`); 0 turns it off. The store never holds more than that.
- Eviction is by bytes: a block goes only where no block after it is held, so a system prompt several conversations share stays while any of them is held, and
  a chain goes from its end back (the tails of old answers first); the least recently used goes first, and of blocks of the same age a reply's before a prompt's.
  A server whose conversations take turns and hold more than the tier in all finds little of them there, and runs their tokens again: give it more.
- On a model with sliding-window layers whole conversations go: the one asked for longest ago first, wherever its last request found it (on the GPU or in the
  tier). Where conversations take turns, more of them than the tier has room for, those it holds stay and are found at every turn: one that comes back after
  longer than any of them was away gets a place only once in 32 requests, and nothing is copied for one without a place.
- A block is found only in its scope (`cache_salt`): its name hashes the scope's root. One that shows part of an image is found only under that image, and so is every block after it.
- `/stats` has `kv_host` where it was asked for: `{"state":"on","limit_bytes":...,"held_bytes":...,"blocks":...,"stored":...,"returned":...,"evicted":...,"refused":...,
  "declined":...,"stored_bytes":...,"unread":...,"owed":...,"waited":...,"uncopied":...,"out_bytes_per_s":...,"back_bytes_per_s":...,"measured_again":...,"images":...,"image_bytes":...}` (`declined`: copies back not made for their
  price; `stored_bytes`: the bytes copied to the host; `unread`: blocks let go for room that no prompt had back, the copies made for nothing; `owed`: blocks
  whose copy to the host is still to be made or on its way; `waited`: blocks a step waited for the copy of before it wrote them; `uncopied`: blocks that left
  without a copy; the rates the copies have gone at, 0 before any; `measured_again`: how often they were measured again because copies were declined; `images`: sequences sent back for room whose keys, values and states the same store holds now, and `image_bytes` the memory
  it holds for them, which counts against the same limit: the tier's blocks give theirs up for them; `returned`, `unread`, `declined`, `measured_again` and the rates are shown where cached
  usage is, and null elsewhere),
  or `{"state":"off","why":"..."}`; `/metrics` has `glyd_kv_host_limit_bytes`, `glyd_kv_host_bytes`, `glyd_kv_host_blocks` (gauges),
  `glyd_kv_host_blocks_stored_total`, `glyd_kv_host_stored_bytes_total`, `glyd_kv_host_blocks_returned_total`, `glyd_kv_host_evictions_total` and
  `glyd_kv_host_blocks_unread_total` (counters) where it is on.
- On the description executor (every family served today) a block leaves the GPU when its pools take a named block that no sequence holds for another
  request's tokens, or drop it for room in the 12-bit pools: it is copied to the host before the step that writes over it. The blocks the pools would give out
  next (the oldest that wait by name, then the ends of the conversations that give theirs up next: as many as an eighth of the tier holds) are kept copied
  ahead, at most a hundredth of the steps' time on this GPU spent on it, so that a prompt's room is there at once. The states of a recurrent model go as soon
  as they are kept, since the GPU keeps a few and writes one over at every prompt's end. The GPU gathers a step's blocks into memory of its own before the step's work, and one transfer brings them to the computer beside the steps: no
  step waits for the link. A block taken before it was copied is sent so before the step that writes it, where the transfers before have made way.
  What goes is every layer
  group's copy of the block that holds its name then, of sliding-window layers only the windows a later request is likely to go on from (those the cache keeps, too: behind a prompt's
  end, behind a conversation's last token, behind the end of a start that was found, and behind one that was lost and run again): a block that a window has only passed goes without a copy
  (`a_tier_holds_the_windows_conversations_go_on_from`), and a request that parts from an earlier one there runs its start again once, after which the GPU keeps that window. A copy has a ring in bf16 pages as its bytes (a ring of keys alone, a latent cache's or compressed entries', its
  keys), a ring in lossless 12-bit pages as the page is (its escape chunks and its raw slab with it), and, for a model with recurrent states (Gated DeltaNet,
  Mamba-2, Kimi delta attention, short convolutions, DeepSeek-V4's compressors), the states after the block's last token where the block ends a boundary whose
  states the engine keeps; a block that ends none goes without them, and a start is found on the host only to a block that has them, as on the GPU. A block's
  bytes on the host are read whole against the model before they are used (their layout, every length, the block's name and the engine's fingerprint: its
  description, its rings and its 12-bit tables); one that is not this model's is refused in words. A prompt whose start the host holds past what the GPU holds
  has those blocks copied back into blocks of its own, named as they were, and goes on from there (`a_conversations_blocks_that_left_the_pools_come_back_from_the_host`,
  `a_slot_steps_named_blocks_that_left_come_back_from_the_host`; on a GPU, `glyd-engine keepcheck CASE --kv-host` holds the replies to a run that never
  lost a block, token for token).
- The tier is off, and `/stats` says why (the start says it too where `--kv-host-memory` was set), for a model whose keys and values are not in the
  executor's pages (in stages over GPUs, every layer across them, or one sequence at a time), and where the engine finds no block by name (finished sequences
  not kept, `GLYD_ENGINE_KEEP=0` or `GLYD_ENGINE_BATCH_PREFILL=0`; a drafted model; a recurrent model with no pool of states at boundaries). Its blocks then leave the GPU as before.
- `glyd fit MODEL --kv-host-memory GIB` counts the tier in the computer's memory: what `serve` gives it after the plan's weights there, and the memory the
  plan holds in all (`fit --json`'s `kv_host`: `asked_bytes`, `bytes`, `host_bytes`, `ram_free_bytes`).
- A block copied back is the host's still: it is not copied out again when it leaves the GPU, unless the tier let it go for room meanwhile.
- Measured on an RTX 4080 SUPER with gemma-4-12B (benchmarks/gpu/rtx4080s-kv-host-tier-2026-12-02 as it first was, and
  benchmarks/gpu/rtx4080s-kv-host-tier-after-fix-2026-12-03 with the copies made as above).
- Still to come (#569): preemption by swap (#328) keeping its pages in the same store.

## A conversation's KV blocks in a file

llama.cpp saves a slot's cache to a file and restores it (`--slot-save-path`, `POST /slots/ID?action=save|restore`), and mlx-lm saves a prompt cache to a
file that later runs load. Here a conversation's blocks are saved by its tokens, in the form the host tier of KV pages holds them (above), and restored into
that tier, so that a request that begins with them after a restart has them copied back instead of run again.

- `glyd serve MODEL --kv-file-dir DIR` turns the routes on (off where it is not given: 404): the files are `DIR/NAME.glydkv`, and nothing else is read or
  written. A name is 1 to 64 letters, digits, `.`, `_` and `-`, beginning with a letter or a digit, and none of Windows' device names (`NUL`, `CON`,
  `COM1`, ...): no separator, no `..`, no leading dot, so no request names a path outside the directory. The host tier must be on (`--kv-host-memory`, on by default: 409 where it is off).
- The routes are the account's own, as the cancel of every request is: from this computer's own address, with the account's secret in `X-Glyd-Auth`
  (`service::control_auth`'s MAC of the request; docs/service.md), else 403; the server's key too where it has one.
- `POST /v1/glyd/kv/save {"name", "messages" | "prompt", "cache_salt"}`: the conversation's tokens are the request's prompt as the chat route (`messages`,
  its template, the next turn opened) or the completions route (`prompt`, text or token ids) would run it, within the context and with no image; the file
  holds the longest start of them the server holds by name in the request's `cache_salt`'s scope (whole blocks of 16 tokens: on the GPU, where each is
  copied to the host tier for it and stays on the GPU, or in the host tier), with those tokens' ids. Answer: `{"name", "tokens", "of_tokens", "blocks",
  "bytes", "form"}`; 404 where it holds none of them (run the conversation first).
- What a file holds is as private as the conversation: its token ids are its text (with the model's tokenizer), beside its keys and values. Keep the
  directory the account's alone. A restore trusts the file's author with the replies to every request that begins with its tokens in its scope: its
  SHA-256 is a check against damage, not a signature; restore only files this account wrote.
- From the command line: `glyd kv save NAME --prompt TEXT | --messages FILE [--cache-salt S]` and `glyd kv restore NAME`, to `glyd serve` on this
  computer (`--port`, 8000 by default), signed with the account's secret as `glyd stop` is. Before it sends anything else (the API key, the
  conversation), it asks `GET /health?challenge=C&port=P` and goes on only when the answer proves the account's secret for 127.0.0.1 and that port;
  a program on the port that does not (another account's server, a `glyd serve` older than this command, any other listener) is refused with
  nothing sent. `--messages FILE` or `-` keeps a private conversation out of the process list, where `--prompt TEXT` is seen by every account.
- `POST /v1/glyd/kv/restore {"name"}`: every block of the file is read against the engine (its layout, its name, the engine's fingerprint) before any
  enters the host tier, and a file with one this engine cannot read is refused whole (400) with nothing kept; then its blocks are put in the host tier
  under their names, the least recently used of the tier's going for their
  room. Answer: `{"name", "tokens", "blocks"}`. A request that begins with those tokens, in the same `cache_salt`'s scope, then has them copied back (the
  usage counts them as cached tokens by the usual rule: Endpoints, above). Refused: a file that is not there (404); a file of another model, revision or
  level, said by name (`the KV file NAME holds org/m (revision R) at level L; this server serves ...`, 409); blocks of another engine's form (its
  fingerprint: the model's description, its rings' groups and forms, its 12-bit tables, its states' sizes, and the draft head's description where the
  server guesses with the model's own, whose keys and values are in the blocks beside the model's: such a file goes to a server with the head, and one
  saved under `--no-draft` to one without; 409); a file that is damaged, cut short or not of this format (400).
- The file (version 1, every number little-endian): `GLYDKV\r\n`, the version, a JSON header (`model`, `revision`, `level`, `engine`, `form`: `bf16` or
  `lossless12`, `block_tokens`: 16, `scope`: the chain's root, not the salt, `saved_at`), the token ids, the blocks (each its name, its bytes as the host
  tier holds them: bf16 pages as their bytes, 12-bit pages as they are, and a recurrent model's states at its end where they are kept), and the SHA-256 of
  all before it. A file is written readable by the account alone and whole: a new file of a random name in the directory, synced, then renamed over the
  name (a link at the name is replaced, not followed); a file is read only where its name is a plain file (a link is refused), at most the host tier's
  bytes and its tokens. Its reader is a fuzz target (`fuzz/fuzz_targets/kv_file.rs`).
- Held by: `a_conversation_saved_and_restored_goes_on_as_one_never_stopped` (the scheduler: saved from the GPU, restored into a new scheduler's tier, the
  next turn the same tokens with its start copied back, not run), `a_saved_conversation_is_restored_by_a_new_server_and_goes_on_the_same` (the routes:
  a new server, the same reply, the refusals), and on a GPU a small random model saved, the server stopped and started again, restored, and the same
  request's reply token for token the first's, its start found.

## Prompts read by one process, answers written by another

New, and off unless a role is given. Two `glyd serve` of the same model on the same computer share its work: one reads the prompts, the other has the clients
and writes the answers, so that a long prompt is not read between the steps of the answers being written.

```
CUDA_VISIBLE_DEVICES=0 glyd serve MODEL --port 8001 --role prompts --handover 127.0.0.1:8100
CUDA_VISIBLE_DEVICES=1 glyd serve MODEL --port 8000 --role answers --handover 127.0.0.1:8100
```

- `--role` is `prompts`, `answers` or `both` (a server without it: it reads and writes). `--handover` is where the two meet: the reading side listens there, the
  writing side asks there. It is an address of this computer alone (`127.0.0.1` or `[::1]`, with a port); any other is refused at the start. Clients talk to the
  writing side as to any server. The reading side answers requests sent to its own port too, and reads their prompts itself.
- For each prompt the writing side first keeps room for its blocks in its host tier (The host tier of KV pages, above), then asks. The reading side runs the
  prompt and sends its blocks of 16 tokens as it reads them, in the form the host tier holds them: bf16 pages, or lossless 12-bit pages as they are, with a
  recurrent model's states at the end. When all are there, their checksum is right and each one is read against the engine's layout, they enter the
  writing side's host tier and are copied to its GPU. The writing side runs what is left of the prompt, its last token always, and draws the first token itself: sampling,
  seeds, grammars and tools are its own work, as on any server.
- The blocks are named in the request's `cache_salt`'s scope, which goes with the prompt: requests of that scope alone find them, on either side. What was
  handed over is not counted as cached tokens in the usage.
- Both must be the same: the build, the model, its revision, level and files, and the engine's form of its blocks (which a draft head and the 12-bit
  tables are part of: give both the same flags). What differs is said by name.
- The two prove to each other that they are this account's before a prompt is sent: each shows an HMAC made with the account's secret for that address.
- The writing side reads a prompt itself where the prompt has images, runs with a LoRA adapter or asks for its log-probabilities, where fewer than 256 of its
  tokens are left to read, and where more than 64 are being handed over. It does so too after any failure: the other server is not
  there or stops, is another model or build, sends nothing for 30 seconds or takes over 10 minutes, or there is no room for the blocks. The request goes on, the
  room is given back, and a server that was not there is asked again after 5 seconds.
- Refused at the start with a role: `--with`, `--exact-replies`, `--kv-host-memory 0`, an embedding model or a reranker. Where the engine does not copy its blocks to the
  host tier (`/stats`' `kv_host` says why), the start says so and no prompt is handed over.
- `/stats` has `handover`: `role`, the `prompts` handed over and their `tokens`, `alone` (the prompts the writing side read itself, by why: `images`, `adapter`,
  `prompt_logprobs`, `short`, `held`, `busy`, `no_room`, `peer`, `refused`, `engine`, `stopped`), `room_bytes` (what is kept for blocks on their way) and `last_failure`. Unless the server tells
  cached tokens, `prompts`, `tokens` and `room_bytes` are null, `alone` has `images`, `adapter`, `prompt_logprobs`, `short` and `busy`, and `last_failure` is one of these words
  (`handover` on the reading side).
- With `--key-policy`, the writing side charges a prompt to its request's key, whichever of the two read it: the tokens not found in the writing side's own cache. The reading side
  counts them to no key.
- One computer, one reading side for each writing side, over TCP.

## The scheduler

The engine's thread runs the sequences of up to `--users` requests at once, a round at a time: waiting sequences are let in while there are places and room,
a chunk of a prompt is run, and the sequences that decode take a step.

Prompts are read in the order they were let in, and a long one does not hold up the short ones behind it: while the oldest prompt has more to run than a pass
that prompts share holds (512 tokens), those with at most a quarter as much to run have up to half of each pass, the shortest first, and the oldest has the
rest. A follow-up of a few hundred tokens then has its first token after a pass or two, not after the whole of a 30,000-token prompt, and the long prompt goes
on in every pass. (Where the model's prompts share no pass they run one after another, as before; `--long-prefill-token-threshold` puts its own rule in the
place of this one.)

These settings change the rounds, each off where it is not set (each a flag, its `GLYD_` variable and its config key; `glyd service` passes them to each
model). A reply is the same with or without them; what they change is when its tokens come.

- `--max-num-active-seqs N` (vLLM's): at most N sequences run at once, fewer than `--users`, which sizes the step; the others wait their turn.
- `--long-prefill-token-threshold N` (vLLM's): a prompt runs at most N tokens in a step where another sequence is there (running or waiting), so a long
  prompt does not hold the others' steps back for a whole chunk; alone it runs the step's whole chunk. A later prompt of a pass then joins with N of its
  tokens, not only with its whole rest. A short prompt's first token so does not wait for a long prompt to end: it runs beside the long one's chunk.
  - `--long-prefill-token-threshold-adaptive` (vLLM's): the bound is at least an equal share of the step's prompt tokens among the sequences there, running
    and waiting (vLLM's adaptive floor), so long prompts read together move on together, each its share of every step (`--long-prefill-token-threshold 1`
    with it: the share alone).
  - `--max-long-partial-prefills N` (vLLM's): at most N prompts longer than the threshold are read in one step; a shorter one goes beside them, and the next
    long one waits for a later step.
- `--prefill-schedule-interval N` (vLLM's): while a sequence decodes, prompts run in one round of every N and the rounds between decode alone: a steadier
  time between tokens, a later first token for the new requests (a long prompt takes up to N times the rounds).
- `--batch-wait-timeout-ms N` (TensorRT-LLM's): requests that have not run are let in once as many wait as there are places free, or once the first of them has
  waited N milliseconds: requests that come close together start in one batch. A sequence sent back to wait is not held.

The order the waiting sequences are let in, and which running one gives its room back where the cache runs out, is `--scheduling-policy` (vLLM's flag, its
`GLYD_` variable and config key; `glyd service` passes it to each model; `/v1/glyd/info` says it as `limits.scheduling_policy`):

- `fcfs` (the default): as the requests came; the newest running sequence gives its room back first and waits at the head of the queue. A request's
  `priority` other than 0 is refused (400, `Got priority N but priority scheduling is not enabled ...`), as vLLM documents it: never ignored.
- `priority`: by each request's `priority` (vLLM's field, read on `/v1/chat/completions`, `/v1/completions` and `/v1/responses` as vLLM reads it: an
  integer from -2,147,483,648 to 2,147,483,647, 0 where it is not set; the lower number is served first, as vLLM's is, where SGLang and TensorRT-LLM serve the
  higher first), then as they came. The running sequence that gives its room back is the least preferred (the highest number, the newest among equals: vLLM's
  `max(running, key=(priority, arrival))`), and it waits in its place in that order. A waiting request never sends a running one back: a sequence that runs
  keeps its place until it ends or the cache runs out, as in vLLM. With `--max-queued-requests N`, a request that finds the queue full takes the place of the
  least preferred waiting sequence where it is strictly more preferred (that one ends, 503 `The request is aborted by a higher priority request.`), else it is
  refused 503 `The request queue is full.`, as SGLang does with priority scheduling; both are counted as `queue_full`.
  A less preferred request waits as long as more preferred ones keep coming, as in vLLM, unless the operator sets a wait cap (below).
  `--waiting-timeout SECS` (Limits, below) ends a sequence that waits too long, 503, in either order.
- The Messages API and Ollama's `/api/chat` and `/api/generate` take the same `priority` field (theirs have none; vLLM's Anthropic API has none either): a
  request that names none is served at 0. vLLM's `X-Vllm-Priority` header is not read.
- `--priority-scheduling-preemption-threshold N` (SGLang's flag, served by priority; none where not set): a request that finds every place taken (or no room)
  has the least preferred running request sent back for it where its priority is lower than that one's by more than N (SGLang's default is 10; Glyd's lower
  number is SGLang's higher). The one sent back is copied to the host where that costs less than running its tokens again, else runs them again; either way
  its stream pauses and goes on where it was, with no token missing or sent twice, and it counts in `glyd_sequences_preempted_total`. Without the flag a
  running request is sent back only where the cache runs out, as in vLLM.

### Wait cap, order and keys

Within a priority (all requests are one under `fcfs`) three further settings say who is let in next, each a flag, its `GLYD_` variable and its config key
(`glyd service` passes them to each model), each off where it is not set; a request sent back to wait (for room, or for another) is let in first, as it was.

- `--wait-cap SECS` (TensorRT-LLM's `waiting_queue_max_wait_s`): a request that has waited this long is let in next, before every one that has not, whatever its
  priority, its key or the order; those past the cap go in the order they came. Under a steady stream of more preferred requests a less preferred one is
  let in after the cap (the made-up model's test: a cap of 40 ms, let in at 40.5 ms), not when they stop.
- `--admission-order fcfs|lpm|shortest-prefill-first` (SGLang's `--schedule-policy` values; `fcfs` the default): over the first 64 waiting requests of the
  priority (SGLang's bounded window), `lpm` lets in first the one with the most prompt tokens the KV cache holds (a request that reuses a cached system
  prompt or conversation goes before a cold one), `shortest-prefill-first` the one with the fewest prompt tokens the cache does not hold (TensorRT-LLM's
  `shortest_uncached_first`); ties by arrival. `--admission-aging SECS` (10 where not set) bounds the wait the order adds: a request that has waited that long
  goes before the ones the order put ahead of it, in the order they came. A request that begins as a running prompt does still waits for it to share its
  start, whatever the order. `fcfs` stays the default: the other two have not been measured on a GPU under load.
- `--key-policy JSON`: rules of the API keys. A key is named by the first 16 (or more) hex digits of its SHA-256, so neither the file nor the command line
  holds it (`printf %s KEY | sha256sum`), and `*` is every other key and a request with none: `{"sha256:5e88...": {"weight": 2, "priority": [0, 10]}, "*":
  {"weight": 1, "priority": [5, 20]}}`. A request's key is its bearer token (`Authorization: Bearer KEY`, or `x-api-key`): a server with one `--api-key` has
  one key; one with none tells callers apart by the tokens they send, as a gateway in front of it sets them. Given, the turns within each priority are
  shared among the keys that wait by deficit round robin (Dynamo's router's): each key earns 512 tokens a round times its weight, and a request costs its
  prompt tokens the cache does not hold when it is let in and each token it makes as it is made. Two keys of equal weight, one sending three times as many
  requests, each had half the tokens let in while both waited (0.499 in the made-up model's test), a key of twice the weight two thirds (0.655). `priority`
  is held to the key's range (Requests, above). The metrics label each request by its key's rule (Operations, above).

### GPU memory another program takes

Another program (a game, a second engine) may take GPU memory while the model is served. What serving uses is made at load (the weights, the KV pages
and states, the workspaces, the rooms the draws take), so memory taken after that slows nothing and fails nothing: the steps go on, and
`memory.pressure` in `/v1/glyd/info` (and `glyd ps`) says how much is taken and since when. Where a step still asks the driver for memory and finds none
(`cuMemAlloc ... out of memory`), the server does not fail and no request is dropped:

- the step is given up, and every request that ran in it is sent back to wait, first in its place, and runs again from its tokens: its stream goes on
  where it was, with no gap and no repeat, as one sent back for room does;
- nothing is let in for 250 ms (doubled at each such step, up to 4 s), and half as many requests run together as did, until the steps have had their memory
  for 10 seconds: slower while the memory is taken, as many as before after;
- a request the memory has held back for 30 seconds since it was first sent back ends with 503 and `Retry-After: 5`, `another program has taken the GPU
  memory this request needs: it waited 30 seconds for the memory to be free; try again later` (counted in `glyd_requests_refused_total` as `gpu_memory`;
  a stream that has begun ends with that error as its last event). A request whose own work finds no memory (an image's tower) ends the same way, 503 with
  `Retry-After: 5`, and the others go on.

Where the other program leaves the GPU with less than 512 MiB free (it wants more), and where a step finds no memory, the server gives the KV cache's
memory back: every request that runs is sent back to wait as above, the cache's pools are made again at half their share of the plan's memory (at most
once every 5 seconds, down to a sixteenth of it, and never less than one request's whole context), and the requests run again from their tokens in the
smaller cache, slower and whole. The blocks the cache held for later prompts go with the old pools (they are not copied to the host tier). Once the
program has held no memory past 256 MiB for 10 seconds and no step went short, the cache is made at the plan's size again: at once where nothing
runs, else 30 seconds after it was last made smaller, the requests that run sent back for it as before. `memory.pressure` and `glyd ps` say what the
cache gave back (`the KV cache gave 3072 MiB of its 6144 MiB back to the GPU since ...`). This is the description executor's KV cache, the engine
of a model on one GPU; a model in stages over GPUs keeps its cache.

A mixture of experts whose experts are in the expert cache (every expert in the computer's memory, places for some of each layer's on the GPU) gives its
places back first, before the KV cache: half the number it was loaded with, then a quarter, and so on (at most once every 5 seconds, rounded up, never
fewer than the experts a token takes, as the planner gives a smaller GPU), between two steps and with no request sent back. The experts the places no
longer hold are copied in from the computer's memory as the router asks for them, as on a GPU with less memory, and the products over the places are the
same kernels, so every reply is the one it was to be: slower while the places are fewer, the same tokens. Only once the places are at their least is the
KV cache made smaller, as above (and where the GPU has no memory left even for a layer's fewer places, the KV cache gives its memory first). Once the
program has held no memory past 256 MiB for 10 seconds the places are as many as loaded again at once, the requests running on. `memory.pressure` says
what the places hold now and as loaded (`expert_cache_bytes`, `expert_cache_planned_bytes`), and `glyd ps` says it in words (`the expert cache holds
3105 MiB of its 6142 MiB on the GPU since ... (the other experts are copied in from the computer's memory as they are asked for)`, then `the expert cache
was made smaller (down to 540 MiB) and holds its 6142 MiB on the GPU again since ...`). These places are those of the Moe kind's block at a block level
(kestrel, linnet, wren: Qwen4 and the other families whose experts the kind's block holds) and at penguin (a tiered pack's places). Places kept as they
are, whatever another program wants: FP8 experts as released (GLM-5.3 and GLM-5.3-Flash in FP8), hummingbird directories and Ibis's codes packs,
Kimi-K3's and DeepSeek-V4's blocks, a layer whose calls are planned on the GPU, and every layer across GPUs. A request sent back for the KV cache runs
again from its tokens: by default the tokens it wrote are then read in one prompt pass, not as its decode steps read them, so its reply may part
from the reply alone at a near tie (Exact replies, below); with `--exact-replies` or `GLYD_ENGINE_BATCH_PREFILL=0` it reads each token it wrote a
step, and its reply is the reply alone. The places are not the cause: they send no request back.

The server's `state` stays `ready` throughout: a step without memory is not a failure of the engine (a lost GPU context still is).

### The server's sleep

A server nobody asks can give its GPU memory back and stay up: it listens on, and the next request finds the model there again. Two levels:

| level | leaves the GPU | stays | the wake |
| --- | --- | --- | --- |
| 1 | the KV cache | the weights | the cache is made again |
| 2 | the KV cache and the weights: the whole engine | nothing but what the driver keeps for a process (about 250 MiB) | the model is loaded again, from its files in the computer's memory where they are held |

At level 2 the model's compressed files are held in the computer's memory where it has room for them and 2 GiB more; otherwise the server says so, and
loads from the disk when it wakes. At both, the conversations' KV blocks go to the host tier of KV pages first (The host tier of KV pages, above) where it is on: a
conversation that comes back after the wake goes on from them, as many as the tier has room for. No reply depends on a sleep.

It sleeps:

- by itself, with `--sleep-idle-seconds N` (llama.cpp's flag; off unless it is given): once no request has run or waited for N seconds, at `--sleep-level` (2 unless
  it is given);
- when it is told to: `POST /v1/glyd/sleep` with `{"level": 1}` or `{"level": 2}` (2 where none is given), the level in the body or the query. `mode` is vLLM's: `wait` (the
  default: what runs ends first) or `abort` (it is cancelled). The answer comes once the server sleeps.

It wakes at `POST /v1/glyd/wake`, or by itself at the next request that needs the model. The requests that ask how the server stands (`/health`, `/ready`, `/metrics`,
`/v1/models`, `/props`, `/v1/glyd/info`, `/is_sleeping`) neither wake it nor count as use, and `/health` and `/ready` stay 200 while it sleeps. A request that finds the GPU's
memory taken by another program is answered 503 with `Retry-After`; the server sleeps on, and the next request tries again.

The other servers' names do the same: vLLM's `/sleep?level=1` and `/sleep?level=2` are both level 2 here (both free the weights; vLLM's
level 2 forgets them, and here they are the model's files), its `/release_kv_cache_memory` is level 1, `/wake_up` is the wake; level 0 and `mode=keep` are refused (400).
SGLang's `/release_memory_occupation` is level 2, or level 1 with `"tags": ["kv_cache"]`, and `/resume_memory_occupation` is the wake.

These requests change what the computer holds, so they are the account's own, as an adapter's load is: from this computer's address, with the account's secret in
`X-Glyd-Auth` ([how it is made](service.md); the path signed is the one sent, its query with it). A client of another server's adds that header. A server with `--lora-dir` or `--with` keeps its weights on the GPU and sleeps at level 1 only (level 2 is refused, 409); an engine
whose cache is not made another size (`cache_planned_bytes` 0 in `/v1/glyd/info`) does not sleep at level 1 (409).

`memory.sleep` in `/v1/glyd/info` says how it stands: `is_sleeping`, `level`, `seconds`, `gpu_bytes_given_back`, `host_bytes_held`, `sleeps`, `wakes`, `last_wake_seconds`,
`last_wake_failed` (why the last wake did not end awake) and `after_idle` (the flags). `/props` says `is_sleeping`, as llama.cpp's does; `/metrics` has `glyd_sleep_level`,
`glyd_sleeps_total`, `glyd_wakes_total` and `glyd_last_wake_seconds`. `glyd service` puts models to sleep by its own flag ([its page](service.md#models-that-sleep)): it ends
the model's server, so that nothing of it stays on the GPU.

### New weights while the server runs

New, and off unless it is asked for. For one who trains a model and serves it at the same time: `glyd serve MODEL --weights-dir DIR` lets the server load other weights
of the model it serves, from a directory under DIR, without being started again.

```
glyd serve ./checkpoints/step-0 --weights-dir ./checkpoints
POST /v1/glyd/update_weights {"path": "step-100", "weight_version": "step-100"}
```

| field | what it says |
| --- | --- |
| `path` | the directory of the new weights, by its name under DIR |
| `mode` | `wait` (the default: the requests that run end first) or `abort` (they are cancelled) |
| `weight_version` | a name for these weights, up to 128 letters, digits and `. _ - : + / @`; else the server's own count |
| `keep_paused` | `true`: the server is paused after the update, until a resume |
| `source` | `disk`, the only one |

What happens, in this order:

1. The directory is checked while the old weights answer. Its config.json, its tokenizer, and every tensor's name, type and shape must be the served model's. At the lossless level
   that is a checkpoint as it was trained (with `--weights-dir` the server reads the release itself at every start, and no packed copy is written); at kestrel, linnet and wren it is a directory
   packed at the same level (`glyd pack MODEL OUT --level LEVEL`). What does not match is refused (409) with the first difference, and nothing has changed.
2. New requests are refused, 503 with `Retry-After`, and those that run end or are cancelled.
3. The model is let go and loaded again from the new directory, as a start loads it. No KV block of the old weights is kept, on the GPU or in the host tier; a KV file saved with other weights
   is not restored (409).
4. The server answers again, and the update is answered 200 with what `weights` in `/v1/glyd/info` says.

If the load fails after the old weights were let go, the update is answered 500, and the server refuses every request for the model with the reason (503; `/ready` is 503 too) until an update succeeds. The
update takes the time of a load, and the server keeps the context it started with: new weights that leave no room for it do not load.

`POST /v1/glyd/pause` pauses the server alone (`mode` as above) and is answered once nothing runs; `POST /v1/glyd/resume` ends the pause. A paused server refuses requests for the model (503) and
`/ready` is 503 `{"status":"paused"}`; `/health`, `/v1/models` and `/v1/glyd/info` answer. An update of a paused server leaves it paused.

With `--weights-dir`, chat, completion and Responses replies carry `weight_version` beside `system_fingerprint` (each chunk of a stream too), and every answer the model makes, whichever API it came by,
the header `X-Glyd-Weight-Version`. A reply is made with one set of weights from its first token to its last. The version is `0` until the first update, and the fingerprint is another after each.
A server that slept at level 2 (The server's sleep, above) loads the weights it served again only where their files are the ones it read: where
they are not, it refuses requests with the reason until an update succeeds.
The tokenizer, the chat template and the default sampling stay those the server started with, and `model` in `/v1/glyd/info` describes the directory it started from.

These requests are the account's own, as a sleep is: from this computer's address, with the account's secret in `X-Glyd-Auth` ([how it is made](service.md)).
A server started with `--weights-dir` writes the secret where the account has none. A path is resolved with its links
followed, and the directory and every file in it must be under DIR. Write each set of weights to a folder of its own, and ask for the update once it is whole.

Where it is on, vLLM's `/pause` and `/resume` and SGLang's `/pause_generation`, `/continue_generation` and `/update_weights_from_disk` (`model_path`, `abort_all_requests`, `weight_version`, `keep_pause`) are the same;
their pauses cancel what runs unless `mode` is `wait`, and a mode that holds requests over the pause (`keep`, `in_place`, `retract`) is refused (400).

It is for a model whole on one NVIDIA GPU. A server is refused at its start with `--weights-dir` where it has LoRA adapters, a second model (`--with`), `--keep-weights`, `--share-weights` or `--load-mode stream`; where the
model runs on the processor or a Mac's GPU, or on several GPUs, or has layers or experts in the computer's memory; and for a GGUF file, a quantized checkpoint, the hummingbird level, a model whose experts' packs
are kept in the cache, an embedding model and a reranker.

### Requests at once and the prompt cache on a Mac (the Metal backend)

On the Apple GPU each step decodes a token of up to eight sequences in one pass: the products, the norms and the MLPs run over the sequences
together, and each sequence's attention reads its own keys and values. Without `--exact-replies` a sequence's numbers can differ in
their last bits from those it gets alone (Exact replies, above).

A finished conversation stays in its slot (`--users` slots), in the memory the GPU and the computer share, so nothing is copied to keep it: its
next turn goes on from the tokens it already ran, and a request that begins with the same system prompt as a kept or running one takes that
start without running it again (`usage.prompt_tokens_details.cached_tokens` counts them). When every slot is taken the cache gives up an old
answer first, and the last kept holder of a start that requests share (a system prompt) last; a request's `cache_control` holds its own
longer.

### A lost Apple GPU (the Metal backend)

On a Mac the Metal backend's prompt is cut into chunks sized when the model loads, from its parameters, its attention layers and the context, so
that one pass is expected to take at most about 10 seconds; each pass is waited for ten times its expected time, and at least 60 seconds. A model
and context whose one-token pass would take more than a minute are refused at load (`glyd fit` and `glyd run` say so, with a shorter context as
the fix). A pass that fails, or does not end within its deadline, means the GPU is not answering as it should, and the server treats it as a lost
GPU, as it treats a lost CUDA context: the requests of that step are answered with a server error that names the Apple GPU (Metal) and what
happened, the log says `glyd: the GPU cannot be used after this error; the server is stopping (...)` once, `/health_generate` and
`/v1/glyd/info` say the engine failed, a request that arrives meanwhile is answered 503 with the same words, and the process ends with exit 4
for its supervisor (`glyd service`) to start the model again.

## Limits

A body of 16 MiB (`--max-body-bytes N`, TGI's `--payload-limit`, sets another: vLLM's is 32 MiB, TGI's 2 MB); a header block of 64 KiB and 256 headers (431 past them, read no further); 50,000 open connections and 8,192 requests in flight (503
past them); the request's head is read within 30 s and its body within 120 s. No time limit on a reply unless the operator sets one (below): cancel it, or close the connection.

- The operator's bounds of the requests (each a flag, its `GLYD_` variable and its config key; a model's section may set them, and `glyd service` passes them to
  each model's server). A request for a reply (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, Ollama's `/api/chat` and
  `/api/generate`) past one is refused before any work, with `Retry-After: 1`, in the shape of its API (Anthropic's `rate_limit_error` or `overloaded_error`,
  Ollama's `{"error": ...}`), and counted in `glyd_requests_refused_total` by its reason; a count of tokens, a model list and the like are not held to them.
  - `--max-in-flight N`: the requests for the engine in flight at once, waiting or running, every API's (8,192 where not set): past it 503 (`in_flight`).
  - `--max-concurrent-requests N` (TGI's): the requests for a reply in flight at once, this one among them; past it 429 at once, `Model is overloaded`
    (`concurrency`). None where not set (TGI's own default is 128).
  - `--min-read-rate BYTES` and `--write-deadline-max SECS`: an answer of a stated length (an embedding, rerank, score or batch answer, a reply
    that is not streamed) is written whole by a deadline from its head: the time to read it at the least rate (64 KiB a second unless set), a
    write's own minute at least, and no more than the ceiling where one is set. A reader that takes the answer slower than that is cut and the
    answer's memory freed; one that reads at the least rate or faster, however slow its link, never is. `--min-read-rate 0` turns the deadline
    off. A streamed reply has no stated length and is held to each write's time alone.
  - `--max-queued-requests N` (SGLang's): the sequences waiting for their turn (`glyd_queue_depth`); a request that finds N waiting is 503, `The request queue
    is full.` (`queue_full`). None where not set. Served by priority (`--scheduling-policy priority`, The scheduler, above) a more preferred request takes the
    least preferred waiting one's place, as SGLang's does (that one ends 503 `The request is aborted by a higher priority request.`).
  - `--max-queued-tokens N` (vLLM's `--max-num-queued-tokens`, the same flag): the prompt tokens still to run before their first tokens
    (`glyd_queue_prompt_tokens`; vLLM counts a whole prompt until its first token, Glyd what is left of it); a request that finds N is 503, `The engine has
    reached its prefill token backlog limit. Please try again later or on a different instance.` (`queued_tokens`). None where not set.
  - `--first-token-target SECS` (decimals taken, 0.5): the same bound set from a time to a first token: the prompt tokens this model's prompts run in that
    time here. The rate is the one its plan's runs measured on this GPU (`glyd fit` and the first use keep it with the plan) until the server's own prompt
    passes have read 2,048 tokens, then theirs; with neither yet, no bound. With `--max-queued-tokens` too, the lower of the two holds (`queued_tokens`).
  - `--kv-free-floor X` (a share from 0 to 1): while requests wait and less than that share of the KV cache's pages is free (free, or cached and held by
    none; for a model whose sequences are slots, its slots), a new request for a reply is 503, `The KV cache is nearly full and requests are waiting for
    room. Please try again later or on a different instance.` (`kv_floor`). None where not set.
  - `--waiting-timeout SECS` and `--running-timeout SECS` (SGLang's `SGLANG_REQ_WAITING_TIMEOUT` and `SGLANG_REQ_RUNNING_TIMEOUT`): a sequence that has waited
    that long since it came and has not run, or has run that long since it was first let in (sent back to wait or not), is ended, and its request answered 503
    `Request waiting timeout reached.` or `Request running timeout reached.` where its reply has not begun, else with the stream's error event (a stream's head
    goes out after a second of waiting); counted as `waiting_timeout` or `running_timeout`. 0, the default, is none.
  - Each of the queue's bounds is held twice: at the door, before the prompt is made, as the scheduler's last round left its counts (a bound that is reached
    refuses at once and costs no tokenizing), and by the scheduler as it takes the request in, the prompt counted (a prompt that would pass the token bound
    is refused; one alone longer than it is let in where nothing else is counted, or it would never run). The scheduler's thread owns the queue, so it never
    holds more than its bounds, however the requests come; vLLM's and SGLang's counts may be passed by a few.
  - Every refusal of these bounds, and every sequence a bound ended, is 503 with `Retry-After: 1` (5 for GPU memory another program took), in the shape of
    its API, at once: a refused request does not wait.
  - `glyd service` holds a request that waits for a place among its loaded models (every one in use) to `--waiting-timeout SECS` where it is given (0: no
    bound), the same setting its models' servers hold their waiting requests to; 30 seconds where it is not. Its 503s carry `Retry-After: 1` too.

- A body may come compressed: `Content-Encoding: gzip` or `deflate` (SGLang's `x-body-compressed` header is read as the same). It is read as the body it
  inflates to, never past the body's bound once inflated (413 past it: a small body that inflates to much is refused, not held); another coding is 415, a body that does
  not inflate 400. Through `glyd service` a compressed body is passed on, but the service does not read it for the model's name or a variant's settings.
- A JSON request (chat, completions, Responses, Messages, the token endpoints) that gives a Content-Type gives JSON's (`application/json`, its parameters
  aside), as vLLM holds it; another is refused, 400, in vLLM's words (`Unsupported Media Type: Only 'application/json' is allowed`). One that gives none is
  read as JSON. Ollama's API takes any, as Ollama does.
- At most 64 stop strings and 128 stop tokens a request, each counted once (`Too many stop strings: 65. The max number is 64.`, vLLM's words; vLLM's own
  bound on stop strings is 4, which the stop words of a variant's or an Ollama client's requests can pass).
- A request for a prompt's tokens (`/tokenize`, `/v1/glyd/tokenize`, `/apply-template`) or for their text (`/detokenize`) takes at most twice the context,
  and at least 131,072 tokens (vLLM's `max_tokenize_tokens` where it is not set); more is refused in words. A prompt for a reply is held to the context.
- The images of a model that reads them (an `image_url` part, an Anthropic `image` block, Ollama's `images`): an http(s) URL is fetched within 30 s and 64
  MiB, the 30 s the whole fetch's (every redirect and the body, one deadline, not each hop's), at most 5 redirects followed one at a time, each hop's
  host checked; a request's URLs together, fetched one after another, within twice the time (60 s from its first); a client that disconnects stops its
  request's fetches at the next hop or piece of a body; a host on this computer or its network is never fetched, nor a file; a prompt carries at
  most 16. A clip's URL is fetched the same way.
  The operator sets them (each a flag, its `GLYD_` variable and its config key, as the table has them): `--allowed-media-domains a.org,b.org` (vLLM's:
  only these hosts, else `The URL must be from one of the allowed domains: [...]. Input URL domain: ...`), `--media-allow-private-urls` (llama.cpp's: hosts
  on this computer or its network too), `--limit-mm-per-prompt '{"image": 4, "audio": 2}'` (vLLM's: `At most 4 image(s) may be provided in one prompt.`;
  a modality other than these two is refused at the start), `--image-fetch-timeout SECS`, `--max-image-fetch-size BYTES` (a data: URL's image too). A model with no vision tower
  fetches none: an `image_url` part and Ollama's `images` are refused (400, `a message part of type "image_url": this model reads text only`), and an
  Anthropic `image` block too (400, `a content block of type "image": this model reads text only`).
- An image's sides may differ 200 times at most, whatever the model that reads it.
- A model that reads pages by two routes (Granite Docling's: a page is a grid of tiles and the whole page, each tile 64 tokens by the coarse route or 256
  by the fine one, for dense pages): the release's router picks the route of each page from the page itself, before the prompt's tokens are counted, so
  `/tokenize` and `usage` say the tokens of the route it took. A request sets it for its pages with vLLM's field, `"mm_processor_kwargs": {"fine_route":
  true}` (or `false`), and no router is asked. Any other key of `mm_processor_kwargs`, and `fine_route` asked of a model without the two routes, is
  refused 400 in words.
- Unlimited OCR's second release reads several images of a prompt as pages, each behind its `<PAGE>` marker: an image part writes the marker and the image's
  place. A message whose text has the places itself (`<PAGE><image>`, as many as its image parts) keeps them where they are.
  Neither release's `no_repeat_ngram_size` (the rule of its own readers that no run of so many tokens is written twice) has a setting here: where a page's text
  goes round in circles, `repetition_penalty` or a `max_tokens` is what a request can set.
- The clips of a model that reads audio: at most 60 seconds and 25 MB a clip, 16 a prompt unless `--limit-mm-per-prompt` says another (Audio in a chat, above).
- Decoding media. An image is at most 50 M pixels (a phone's 48 M; PIL warns past 89 M and refuses past twice that; llama.cpp's reader bounds each side
  at 16,777,216 and not the whole), a clip at most 60 s by the samples it has and at most 512 M multiplications of resampling (a minute at the usual
  rates takes at most 341 M). Both are read from the file's header before anything is decoded, and refused 400 in words past them. Each item then takes
  its share of one budget of the server's memory for decoding media, `--media-memory BYTES` (a quarter of the computer's memory, at most 4 GiB, vLLM's
  processor cache's default size), before it is decoded: what its header says its decoding holds at its peak (a PNG's scanlines inflated whole and its
  RGB rows; a JPEG's coefficients, planes and RGB rows; a clip's samples as floats, the resampler's table and its output), the resize's copies and the
  most patches the model's processor makes. A caller (the address it connects from, an IPv6 one by its /64; never its token, which a server with no key takes whatever it is, so a new one with each request would be a new share; behind a proxy every request is one caller) holds at most a quarter of the budget, and
  half of the decodes that run at once (half the computer's cores, 1 to 8). An item that with its request's others is past a caller's share is refused
  413 at once; one that finds no room within 10 s is refused 429 with `Retry-After: 1` (the OpenAI API's `rate_limit_error`). Once decoded, an item
  holds what it keeps (its patches, its samples) until its request has been answered, and a prompt made again to fit the context (its oldest turns
  dropped) reads each item once. A client that disconnects ends its request's media where they are: a fetch, a wait for room, a decode.

## Differences from Glyd-Compute's service adapter

What an adapter written for a vLLM-like server must do on purpose here (the adapter's own contract is
[starlings/docs/service-adapter.md](../starlings/docs/service-adapter.md)):

1. Loading: the port is bound only once the model is loaded. Before that a connection is refused; there is no 503 while
   loading. The status file (`--status-file`) says `ready`, or the reason of a refusal.
2. `/health` is open: it answers 200 with or without the key. The refusal without a key holds for every path under `/v1`.
3. `/props` is behind the key, and has the fields above and no others. `/v1/glyd/info` has the build, the context per request
   (`limits.context_tokens`), the requests it runs at once (`limits.concurrency`), the model, and the chat template with what it can do.
4. `/v1/models`'s id, and every reply's `model`, is MODEL as typed: the directory's path where a directory is served.
   There is no served-model-name flag, and a request's `model` is not checked.
5. The final usage needs `stream_options: {"include_usage": true}`.
6. A stream that waits sends `: waiting` comment lines.
7. Deltas carry the thinking twice, as `reasoning_content` and `reasoning`.
8. A cancelled stream ends with finish_reason `stop`, the usage and `[DONE]`; `/v1/glyd/requests/ID` says it was cancelled.
9. Cancel by id (`POST /v1/glyd/requests/ID/cancel`), then `ended` before the memory is reused, in place of stopping the
   process; stopping the process still frees everything.
10. The key's variable is GLYD_API_KEY (or VLLM_API_KEY). With the environment not inherited, give HF_HUB_OFFLINE=1 where
    the model is a directory; a CUDA build needs no GPU library, so no path to one.
11. Every engine refuses a `max_tokens` the context has no room
    for, rather than cutting it.

## Known limits

- A model across several GPUs gives no memory parts or KV and state
  precision (null); its `engine_bytes` and peak are counted.
- A Hub name needs the network only where the base model's config.json is not in the Hugging Face cache (and a level's pre-packed repo is not either); offline, serve the directory.
- A model over several GPUs serves several requests at once only where every user's keys and values fit beside each GPU's part; with its experts in the
  computer's memory, one request at a time.
- The thinking's share of `completion_tokens` is given for the OpenAI chat and Responses replies; the Anthropic and Ollama replies count it in their output tokens and do not give it apart.
