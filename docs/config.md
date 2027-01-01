<!-- Generated from the table of flags (src/cmdtable.rs) by `glyd config page`: edit the table, then run  cargo run -p glyd --bin glyd -- config page > docs/config.md -->

# The config file

`glyd serve` and `glyd service` read one TOML file: a `[global]` section, and a section for each model. Everything in it but the tool
servers (`[mcp]`, below) can also be given as a flag or as an environment variable, and the file is never needed: with none, the commands start as they always have.

```toml
[global]
host = "127.0.0.1"
keep_alive = "10m"
max_loaded = 2
context = 8192

[model."granite4.2:3b"]
level = "wren"                      # glyd serve granite4.2:3b, and a request for granite4.2:3b, mean granite4.2:3b:wren
context = 16384
users = 2
keep_alive = "1h"
pin = true
temperature = 0.7
top_p = 0.9
chat_template = "templates/granite.jinja"
chat_template_kwargs = { enable_thinking = false }

[model."granite4.2:3b".reasoning_effort_map]
xhigh = "high"
low = { enable_thinking = false }
```

## Where it is

`--config FILE` (or `GLYD_CONFIG=FILE`) names it. Without that, the file is `glyd/config.toml` in `$XDG_CONFIG_HOME`, else in `~/.config`; on Windows,
`%APPDATA%\glyd\config.toml`. A default file that is not there is no file; one named with `--config` that is not there is an error. `--config none` reads no
file. `glyd config path` prints the place.

## Which value holds

One order, for every setting: a flag, then the flag's environment variable, then the file (a model's section, then `[global]`), then the default.

- The environment variable of a flag is `GLYD_` and the flag's name in capitals with `_` for `-`: `--keep-alive` is `GLYD_KEEP_ALIVE`. A switch is on for `1`,
  `true`, `yes` or `on` and off for `0`, `false`, `no` or `off`.
- The key of a flag is its name with `_` for `-`: `--keep-alive` is `keep_alive`. A switch is `true` or `false`.
- A key the file does not have a meaning for stops the start, and the message names it, with its section. So does a value of the wrong kind.
- `glyd config show` prints the merged settings and where each came from: `glyd config show service`, `glyd config show serve MODEL`, with `--json` for a program.
  Flags after the words are read as the command's own, so `glyd config show serve MODEL --context 4096` shows what that command line would start with.

```
$ GLYD_USERS=2 glyd config show serve granite4.2:3b
config file: /home/me/.config/glyd/config.toml
glyd serve granite4.2:3b:wren
  context               16384                   file [model."granite4.2:3b"]
  users                 2                       environment GLYD_USERS
  host                  127.0.0.1               file [global]
  top-k                 the model's generation_config.json, else 0 default
  ...
```

## A model's section

`[model."NAME"]` is for the model a command or a request names NAME: a short name (`granite4.2:3b`), a Hub id (`ibm-granite/granite-4.2-3b`), or either with a level
(`granite4.2:3b:wren`), which is then for that level alone. A short name and the Hub id it stands for are the same model: either finds the section. Where two
sections fit, the one that names the level goes over the one that does not.

- `glyd serve MODEL` reads MODEL's section over `[global]`.
- `glyd service` reads `[global]` for itself, and starts each model's server with that model's section over `[global]`. A flag or an environment variable of the
  service goes over both, for every model: `glyd service --context 4096` serves every model with 4,096 tokens whatever the file says.
- `keep_alive` and `pin` in a model's section are the service's: how long that model stays loaded when idle (until a request's own `keep_alive` says
  another), and whether it is kept until `glyd stop` names it (`glyd service pin` and `unpin` change that while the service runs).

## The keys of `[global]`

Each is a flag of `glyd serve` or `glyd service` under its name with `_` for `-`, but those with none in the Flag column. A command reads the keys of the flags it takes and leaves the rest.

| Key | Flag | Environment | Holds | Where nothing sets it | What |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `access_log` | `--access-log` | `GLYD_ACCESS_LOG` | true or false | off | A line on the standard error for each request answered: where it came from, its method and path (no query, header or body), its status, its time and its id |
| `admission_aging` | `--admission-aging SECS` | `GLYD_ADMISSION_AGING` | an integer | 10 | With an --admission-order other than fcfs, a request that has waited this long goes before the ones the order put ahead of it |
| `admission_order` | `--admission-order ORDER` | `GLYD_ADMISSION_ORDER` | a string | fcfs | The order within a priority, over the first 64 waiting requests: fcfs, as they come; lpm, the most prompt tokens found in the KV cache first; shortest-prefill-first, the fewest prompt tokens not found there first (SGLang's policies) |
| `allow_pull` | `--allow-pull` | `GLYD_ALLOW_PULL` | true or false | off | The service fetches a model from the Hub when a request that carries the account's secret asks (POST /api/pull): a Hub model by name, never a path |
| `allow_remote_manage` | `--allow-remote-manage` | `GLYD_ALLOW_REMOTE_MANAGE` | true or false | off | The service takes a request that pulls, deletes, loads or unloads a model, or stops it, from an address that is not this computer's own (it still carries the account's secret) |
| `allow_unsigned_local` | `--allow-unsigned-local` | `GLYD_ALLOW_UNSIGNED_LOCAL` | true or false | off | The service takes Ollama's own requests that pull, delete, create or copy a model (an unmodified Ollama client's) from this computer's own address without the account's secret, as Ollama does; from another address they carry it still |
| `allowed_hosts` | `--allowed-hosts LIST` | `GLYD_ALLOWED_HOSTS` | a string, or a list | none | Names the Host header may be, beside this computer's own |
| `allowed_media_domains` | `--allowed-media-domains LIST` | `GLYD_ALLOWED_MEDIA_DOMAINS` | a string, or a list | none: any public host | The hosts an image URL in a request may name, each hop of its redirects too (vLLM's flag); a data: URL is any request's |
| `allowed_origins` | `--allowed-origins LIST` | `GLYD_ALLOWED_ORIGINS` | a string, or a list | none | The pages whose scripts may call the API (CORS answers for exactly these origins) |
| `batch_wait_timeout_ms` | `--batch-wait-timeout-ms N` | `GLYD_BATCH_WAIT_TIMEOUT_MS` | an integer | 0 (none) | New requests are let in to run once as many wait as there are places, or once the first has waited this many milliseconds (TensorRT-LLM's flag); 0: none |
| `busy_timeout` | `--busy-timeout SECS` | `GLYD_BUSY_TIMEOUT` | an integer | 0 (never) | A model busy with one request this long is ended, its requests' answers cut, and loaded again by the next request (LocalAI's watchdog); 0: never |
| `chat_template` | `--chat-template FILE` | `GLYD_CHAT_TEMPLATE` | a path (from the file's directory where not absolute) | the model's own template | A chat template file (Jinja) in place of the model's own, or for a model that has none |
| `chat_template_kwargs` | `--chat-template-kwargs JSON` | `GLYD_CHAT_TEMPLATE_KWARGS` | a table (or its JSON as a string) | none | Default arguments for the chat template, a JSON object ({"enable_thinking": false}); a request's chat_template_kwargs go over them key by key |
| `collectives` | `--collectives WHICH` | `GLYD_COLLECTIVES` | a string | own | For a model no one GPU holds: nccl puts every layer across the GPUs of this computer and gathers their slices with NVIDIA's NCCL (libnccl.so.2, found when asked for; glyd ships none); own leaves how the model is spread to the plan, and its gathers are glyd's own |
| `context` | `--context N` | `GLYD_CONTEXT` | an integer | what fits the GPU's memory | The context window in tokens |
| `devices` | `--devices LIST` | `GLYD_DEVICES` | a string, or a list | the GPU with the most free memory | The GPUs to use, as the driver numbers them (0,1) |
| `drain_delay` | `--drain-delay SECS` | `GLYD_DRAIN_DELAY` | an integer | 0 | On SIGTERM, /ready answers 503 for this long while requests are still served (a load balancer that polls it stops sending), then the drain begins |
| `drain_timeout` | `--drain-timeout SECS` | `GLYD_DRAIN_TIMEOUT` | an integer | 30 | How long a SIGTERM waits for the requests in flight |
| `embed_batch_wait` | `--embed-batch-wait MS` | `GLYD_EMBED_BATCH_WAIT` | a string | 0 | The longest an embedding, rerank or score input waits for others to fill one pass with it, 0 to 1000 milliseconds; 0: what waits runs at once |
| `enable_force_include_usage` | `--enable-force-include-usage` | `GLYD_ENABLE_FORCE_INCLUDE_USAGE` | true or false | off | Every streamed reply has the usage, in its last chunk and in each chunk, as if its request said stream_options with include_usage and continuous_usage_stats (vLLM's flag) |
| `enable_log_outputs` | `--enable-log-outputs` | `GLYD_ENABLE_LOG_OUTPUTS` | true or false | off | A line on the standard error with each answer's body (the users' text: replies, tool calls), its first --max-log-len characters (vLLM's flag) |
| `enable_log_requests` | `--enable-log-requests` | `GLYD_ENABLE_LOG_REQUESTS` | true or false | off | A line on the standard error with each request's body (the users' text: prompts, messages), its first --max-log-len characters; never a header (vLLM's flag) |
| `exact_replies` | `--exact-replies` | `GLYD_EXACT_REPLIES` | true or false | off | A request's reply is the same bits whether it runs alone, beside other requests or goes on from what the cache kept; slower prompts, and a model it is not held for is refused at the start (docs/serve-api.md) |
| `expert_copies` | `--expert-copies N` | `GLYD_EXPERT_COPIES` | an integer | 0 | Experimental, with --wide-experts: the copies of a layer's experts each GPU holds beside its share, the busiest experts' first; more memory on each GPU |
| `fingerprint_mode` | `--fingerprint-mode MODE` | `GLYD_FINGERPRINT_MODE` | a string | full | What a reply's system_fingerprint is (vLLM's flag): full or hash (the fingerprint of the build, the model and the settings), custom (--fingerprint-value), none (null) |
| `fingerprint_value` | `--fingerprint-value TEXT` | `GLYD_FINGERPRINT_VALUE` | a string | none | The system_fingerprint of every reply, with --fingerprint-mode custom (vLLM's flag) |
| `first_token_target` | `--first-token-target X` | `GLYD_FIRST_TOKEN_TARGET` | a number | none | A time to the first token in seconds: the prompt tokens waiting are bounded by what this model's prompts run in that time here (the rate its plan's runs measured on this GPU, then the server's own), with --max-queued-tokens the lower; past it 503 |
| `frequency_penalty` | `--frequency-penalty X` | `GLYD_FREQUENCY_PENALTY` | a number | 0 | The default frequency_penalty of a request that names none |
| `goal` | `--goal WORD` | `GLYD_GOAL` | a string | the highest level that loads | What the plan is for, where no level is named: latency (the level predicted fastest for one user), throughput (the fastest that holds every user in GPU memory) or max-context (the longest context) |
| `grpc_port` | `--grpc-port N` | `GLYD_GRPC_PORT` | an integer | none | Also serve gRPC on this port, for a router that speaks it to its engines: vLLM's services vllm.Inference and vllm.Control (NVIDIA Dynamo's sidecar), Shepherd Model Gateway's vllm.grpc.engine.VllmEngine, and grpc.health.v1.Health, under the server's own address, key and certificate |
| `handover` | `--handover ADDRESS` | `GLYD_HANDOVER` | a string | none | The address of this computer that a server with --role prompts listens on for the prompts it reads, and one with --role answers asks: 127.0.0.1:8100 |
| `host` | `--host ADDRESS` | `GLYD_HOST` | a string | 127.0.0.1 | The address to listen on (127.0.0.1 unless said; another address opens it to the network) |
| `host_margin` | `--host-margin GIB` | `GLYD_HOST_MARGIN` | a number | a quarter of the computer's memory up to 6 GiB, or a tenth of it where that is more, at most 16 GiB | The computer's memory a plan keeps free for the system and other programs when it holds weights there; more on a computer that runs other things |
| `host_memory` | `--host-memory GIB` | `GLYD_HOST_MEMORY` | a number | what the plan finds free | The computer's memory a mixture of experts may use for its experts |
| `image_fetch_timeout` | `--image-fetch-timeout SECS` | `GLYD_IMAGE_FETCH_TIMEOUT` | an integer | 30 | The most seconds an image or clip URL's fetch may take, its redirects and its body with it; a request's URLs together have twice it |
| `insecure_no_auth` | `--insecure-no-auth` | `GLYD_INSECURE_NO_AUTH` | true or false | off | Serve an address that is not this computer's own with no API key |
| `ipv6_share_prefix` | `--ipv6-share-prefix BITS` | `GLYD_IPV6_SHARE_PREFIX` | a string | 64 | The IPv6 prefix that is one client address for the shares of one address (connections, request bodies, TLS handshakes): one IPv6 client is normally given a whole /64; 56 or 48 counts a site as one; an IPv4 address mapped into IPv6 is its IPv4 address |
| `keep_alive` | `--keep-alive TIME` | `GLYD_KEEP_ALIVE` | a string (`"5m"`), or seconds | 5m | How long an idle model stays loaded: 90s, 5m, 2h, 0, never |
| `key_policy` | `--key-policy JSON` | `GLYD_KEY_POLICY` | a table (or its JSON as a string) | none | Rules of the API keys, each named by 16 or more hex digits of its SHA-256 (printf %s KEY \| sha256sum), * the rest: {"sha256:HEX": {"weight": 2, "priority": [0, 10], "requests_per_minute": 60, "tokens_per_minute": 100000}}; given, each priority's turns are shared among the keys by deficit round robin, and a key past its requests or tokens of a minute is answered 429 with Retry-After |
| `kv` | `--kv FORMAT` | `GLYD_KV` | a string | bf16 | How a server keeps its conversations' keys and values: bf16, or lossless (12 bits a value, the same values bit for bit), which is taken where the model's attention has a kind for it, no draft model runs beside it and it takes no more memory than bf16 for the context and the users; with it nothing is drafted (fit --json says kv_format, and kv_lossless why not) |
| `kv_events_replay` | `--kv-events-replay ENDPOINT` | `GLYD_KV_EVENTS_REPLAY` | a string | none | Send the cache's events again to a router that asks, on a ZeroMQ ROUTER socket (vLLM's replay socket): the batches from the number it gives on, after all that the cache held before the first of them still kept: tcp://*:5558. Beside --kv-events-zmq, and like it without authentication: whoever reaches it reads the tokens of every prompt in the cache |
| `kv_events_topic` | `--kv-events-topic TOPIC` | `GLYD_KV_EVENTS_TOPIC` | a string | kv@POD@MODEL: the pod's address or name (POD_IP, POD_NAME, HOSTNAME), and the model's name | The topic the cache's events are published under (--kv-events-zmq) |
| `kv_events_zmq` | `--kv-events-zmq ENDPOINT` | `GLYD_KV_EVENTS_ZMQ` | a string | none | Publish the cache's events (blocks stored and removed, with their tokens) on a ZeroMQ PUB socket in vLLM's KV event format, for a router that reads them (llm-d): tcp://*:5557. They must be on (GLYD_ENGINE_KV_EVENTS=1), and the socket has no authentication |
| `kv_file_dir` | `--kv-file-dir DIR` | `GLYD_KV_FILE_DIR` | a string | none | The directory a conversation's KV blocks are saved to and restored from (POST /v1/glyd/kv/save and /restore, the account's own); none: off |
| `kv_free_floor` | `--kv-free-floor X` | `GLYD_KV_FREE_FLOOR` | a number | none | A share of the KV cache, 0 to 1: while requests wait and less than it is free, a new request for a reply is answered 503 with Retry-After |
| `kv_host_memory` | `--kv-host-memory GIB` | `GLYD_KV_HOST_MEMORY` | a number | 8 GiB, within what the computer has free after the experts' memory | The computer's memory that keeps the KV blocks of finished conversations when they leave the GPU, copied back when a conversation comes back (0: off) |
| `limit_mm_per_prompt` | `--limit-mm-per-prompt JSON` | `GLYD_LIMIT_MM_PER_PROMPT` | a table (or its JSON as a string) | {"image": 16, "audio": 16} | The most images and clips of audio a prompt may carry, as vLLM's flag gives them: {"image": 4, "audio": 2} |
| `load_mode` | `--load-mode MODE` | `GLYD_LOAD_MODE` | a string | auto: the GPU's weights read past the page cache where the plan keeps weights in the computer's memory | How the weights are read and held: auto, mmap (through the page cache), lock (the weights kept in the computer's memory locked there) direct (the GPU's weights read past the page cache) or stream (run, serve and batch of a model that is not on this computer: its weights read as it loads from the Hub, from s3://BUCKET/DIR or from https://HOST/DIR, and never written to the disk). llama.cpp's spellings are taken too: mlock and mmap+mlock as lock, dio as direct |
| `long_prefill_token_threshold` | `--long-prefill-token-threshold N` | `GLYD_LONG_PREFILL_TOKEN_THRESHOLD` | an integer | 0 (none) | The most tokens of one prompt in a step where another sequence is there to wait on it, none where it is alone (vLLM's flag); 0: none |
| `long_prefill_token_threshold_adaptive` | `--long-prefill-token-threshold-adaptive` | `GLYD_LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE` | true or false | off | With --long-prefill-token-threshold, the bound is at least an equal share of the step's prompt tokens among the sequences there, so that long prompts read together move on together (vLLM's flag) |
| `max_body_bytes` | `--max-body-bytes N` | `GLYD_MAX_BODY_BYTES` | an integer | 16777216 (16 MiB) | The most bytes a request's body may be, as it comes and once inflated (TGI's --payload-limit): past it 413 |
| `max_body_bytes_per_address` | `--max-body-bytes-per-address N` | `GLYD_MAX_BODY_BYTES_PER_ADDRESS` | an integer | 268435456 (256 MiB) | The most bytes of request bodies one client address may hold at once while they are read (the server holds 1 GiB in all): past it 503; 0: no share, for a proxy that is every client's one address |
| `max_client_answer_bytes` | `--max-client-answer-bytes N` | `GLYD_MAX_CLIENT_ANSWER_BYTES` | an integer | 134217728 (128 MiB) | The most bytes one embedding, rerank, score or classify answer may come to, estimated before it runs (every vector at its longest as JSON): past it 413; what an answer holds counts in its address's share of request bodies (--max-body-bytes-per-address) until it is written |
| `max_client_batch_size` | `--max-client-batch-size N` | `GLYD_MAX_CLIENT_BATCH_SIZE` | an integer | 2048 (OpenAI's embeddings API's) | The most inputs one embedding, rerank, score or classify request may ask for (TGI's flag): past it 413 |
| `max_client_batch_tokens` | `--max-client-batch-tokens N` | `GLYD_MAX_CLIENT_BATCH_TOKENS` | an integer | 300000 (OpenAI's embeddings API's) | The most tokens of one embedding, rerank, score or classify request's inputs together: past it 413 |
| `max_concurrent_requests` | `--max-concurrent-requests N` | `GLYD_MAX_CONCURRENT_REQUESTS` | an integer | none (TGI's is 128) | The most requests for a reply in flight at once (TGI's flag): the next is answered 429 at once, `Model is overloaded`, and never waits |
| `max_connections_per_address` | `--max-connections-per-address N` | `GLYD_MAX_CONNECTIONS_PER_ADDRESS` | an integer | a quarter of the connections, at least 16 | The most connections one client address may hold open at once: past it 503 while other addresses are served; 0: no share, for a proxy or load balancer that is every client's one address |
| `max_image_fetch_size` | `--max-image-fetch-size N` | `GLYD_MAX_IMAGE_FETCH_SIZE` | an integer | 67108864 (64 MiB) | The most bytes an image may be, fetched or in a data: URL (TGI's flag) |
| `max_in_flight` | `--max-in-flight N` | `GLYD_MAX_IN_FLIGHT` | an integer | 8192 | The most requests for the engine in flight at once, waiting or running (each holds a thread while its reply is made): the next is answered 503 with Retry-After |
| `max_loaded` | `--max-loaded N` | `GLYD_MAX_LOADED` | an integer | 16 where the GPU's memory can be read, else 2 | How many models the service holds at once |
| `max_log_len` | `--max-log-len N` | `GLYD_MAX_LOG_LEN` | an integer | 2048 | The most characters of a body --enable-log-requests and --enable-log-outputs say (vLLM's flag) |
| `max_logprobs` | `--max-logprobs N` | `GLYD_MAX_LOGPROBS` | an integer | 20 | The most likeliest tokens a request's log-probabilities may list at a place (top_logprobs, a completion's logprobs, prompt_logprobs; vLLM's flag): past 64 a step reads the model's whole row; -1, the whole vocabulary, is not served |
| `max_long_partial_prefills` | `--max-long-partial-prefills N` | `GLYD_MAX_LONG_PARTIAL_PREFILLS` | an integer | none | The most prompts longer than --long-prefill-token-threshold read in one step: a shorter one goes beside them, the next long one waits (vLLM's flag) |
| `max_num_active_seqs` | `--max-num-active-seqs N` | `GLYD_MAX_NUM_ACTIVE_SEQS` | an integer | --users | The most sequences let in to run at once, below --users, which sizes the step (vLLM's flag): the others wait their turn |
| `max_queue` | `--max-queue N` | `GLYD_MAX_QUEUE` | an integer | none (Ollama's is 512) | The most requests that wait for their model, to be loaded or for room (Ollama's OLLAMA_MAX_QUEUE): the next is answered 503 at once |
| `max_queued_requests` | `--max-queued-requests N` | `GLYD_MAX_QUEUED_REQUESTS` | an integer | none | The most sequences waiting for their turn (SGLang's flag): a request for a reply that finds that many waiting is answered 503, `The request queue is full.` |
| `max_queued_tokens` | `--max-queued-tokens N` | `GLYD_MAX_QUEUED_TOKENS` | an integer | none | The most prompt tokens waiting to run before their first tokens (vLLM's flag, a bound of the time to a first token): a request for a reply that finds that many is answered 503 |
| `media_allow_private_urls` | `--media-allow-private-urls` | `GLYD_MEDIA_ALLOW_PRIVATE_URLS` | true or false | off: only public addresses are fetched | Fetch image URLs whose host is this computer or its network (llama.cpp's flag): any client of the API then reaches them through the server |
| `media_memory` | `--media-memory N` | `GLYD_MEDIA_MEMORY` | an integer | a quarter of the computer's memory, at most 4294967296 (4 GiB) | The most bytes decoding a request's images and clips of audio may hold at once, all requests together (each item takes what its header says its decoding holds before it is decoded; a caller, by the address it connects from, a quarter of it): an item past a caller's share 413, one that finds no room in 10 s 429 |
| `metrics_no_auth` | `--metrics-no-auth` | `GLYD_METRICS_NO_AUTH` | true or false | off | Answer /metrics without the API key, for a router or a scraper that sends none (llm-d reads the metrics so); the key guards the rest as before. The metrics hold counts, times and the model's name, no text of a request |
| `min_p` | `--min-p X` | `GLYD_MIN_P` | a number | 0 | The default min_p of a request that names none |
| `min_read_rate` | `--min-read-rate BYTES` | `GLYD_MIN_READ_RATE` | a string | 65536 (64 KiB a second) | The slowest reader an answer of a stated length is written whole for, in bytes a second: an answer is cut once it has been held for its length at this rate (and a minute at least); 0: no deadline for the whole of an answer |
| `models_memory_margin` | `--models-memory-margin N` | `GLYD_MODELS_MEMORY_MARGIN` | an integer | 768 | The MiB of the GPU's memory a load leaves free beside its model: idle models are unloaded until a model's footprint fits with it (llama.cpp's flag) |
| `no_draft` | `--no-draft` | `GLYD_NO_DRAFT` | true or false | off: a model drafts where it can | No speculative decoding: no draft model, no draft head of the model's own, no prompt lookup |
| `no_models_autoload` | `--no-models-autoload` | `GLYD_NO_MODELS_AUTOLOAD` | true or false | off: a request loads its model | A request does not load its model: one for a model that is not loaded is refused 400, unless its ?autoload=true says to (llama.cpp's flag); POST /v1/glyd/load loads |
| `no_think` | `--no-think` | `GLYD_NO_THINK` | true or false | the template's own default | Thinking off unless a request turns it on (the default argument enable_thinking false) |
| `offline` | `--offline` | `GLYD_OFFLINE` | true or false | off | Ask nothing of the network: a model that is on this computer runs, one that is not is refused with what to copy where, and glyd update puts in place only a release that is staged (HF_HUB_OFFLINE=1 says the same) |
| `ollama_port` | `--ollama-port N` | `GLYD_OLLAMA_PORT` | an integer | none | Also listen on this port, where it is free (Ollama's own is 11434) |
| `platform_answer_bytes` | `--platform-answer-bytes N` | `GLYD_PLATFORM_ANSWER_BYTES` | an integer | 33554432 (32 MiB) | The most bytes one request on a managed platform's route (a Vertex prediction, a KServe inference) may hold of its answers, counted as they are made: past it 400, and a client's requests hold at most 4 times it, all of them 16 times |
| `platform_routes` | `--platform-routes LIST` | `GLYD_PLATFORM_ROUTES` | a string, or a list | none | A managed platform's routes beside the API, between commas: vertex (its prediction and health routes: on too where AIP_PREDICT_ROUTE is set), kserve (KServe v2's model metadata, readiness and inference); sagemaker's are always on. A platform named gives the port the server listens on where --port is not given: vertex AIP_HTTP_PORT, kserve PORT, SAGEMAKER_BIND_TO_PORT wherever it is set, else 8080 |
| `port` | `--port N` | `GLYD_PORT` | an integer | 8000 for glyd serve and glyd render, 11434 for glyd service, 11435 for glyd broker | The port (a port in use is an error, not a move, where it is the service's) |
| `prefill_schedule_interval` | `--prefill-schedule-interval N` | `GLYD_PREFILL_SCHEDULE_INTERVAL` | an integer | 1 (every round) | Prompts run in one round of every N while a sequence decodes, the rounds between decode alone (vLLM's flag): a steadier time between tokens, a later first token |
| `presence_penalty` | `--presence-penalty X` | `GLYD_PRESENCE_PENALTY` | a number | 0 | The default presence_penalty of a request that names none |
| `priority_scheduling_preemption_threshold` | `--priority-scheduling-preemption-threshold N` | `GLYD_PRIORITY_SCHEDULING_PREEMPTION_THRESHOLD` | an integer | none (only for room) | With --scheduling-policy priority, a request that finds no place has the least preferred running one sent back for it (to go on later, its stream whole) where its priority is lower by more than N (SGLang's flag) |
| `reasoning_budget` | `--reasoning-budget N` | `GLYD_REASONING_BUDGET` | an integer | -1 (no bound) | The most tokens a reply's thinking may be where the request names no budget: 0 for no thinking, -1 for no bound |
| `reasoning_budget_message` | `--reasoning-budget-message TEXT` | `GLYD_REASONING_BUDGET_MESSAGE` | a string | none | A text put in before the mark that closes the thinking where a budget ends it (llama.cpp's flag): the model reads it as its own words, as "Let me answer now." |
| `reasoning_effort_map` | `--reasoning-effort-map JSON` | `GLYD_REASONING_EFFORT_MAP` | a table (or its JSON as a string) | none | What the template is given for a request's reasoning_effort, a JSON object: an effort in its place ({"xhigh": "high"}) or template arguments ({"low": {"enable_thinking": false}}) |
| `repetition_penalty` | `--repetition-penalty X` | `GLYD_REPETITION_PENALTY` | a number | the model's generation_config.json, else 1 | The default repetition_penalty of a request that names none |
| `reply_room` | `--reply-room N` | `GLYD_REPLY_ROOM` | an integer | a quarter of the context, at most 32000 (an eighth under 32768) | The most tokens of one answer in Glyd Code, its thinking counted in; at most a quarter of the context |
| `rerank_answer` | `--rerank-answer FORM` | `GLYD_RERANK_ANSWER` | a string | jina | How a reranker answers a request with documents: jina (Jina's, Cohere's and vLLM's object) or sglang (SGLang's bare list of score, document, index and meta_info) |
| `responses_store` | `--responses-store N` | `GLYD_RESPONSES_STORE` | an integer | 0 (none kept) | The most finished responses the Responses API keeps in memory for previous_response_id and GET /v1/responses/ID, the one used longest ago going first; 0: none (keeping users' conversations is the operator's choice) |
| `responses_store_bytes` | `--responses-store-bytes N` | `GLYD_RESPONSES_STORE_BYTES` | an integer | 268435456 (256 MiB) | The most bytes of text the kept responses hold, the one used longest ago going first |
| `responses_store_ttl` | `--responses-store-ttl TIME` | `GLYD_RESPONSES_STORE_TTL` | a string (`"5m"`), or seconds | 30m | How long a kept response stays once it is not used: 90s, 30m, 2h, never |
| `return_tokens_as_token_ids` | `--return-tokens-as-token-ids` | `GLYD_RETURN_TOKENS_AS_TOKEN_IDS` | true or false | off | Every log-probability answer names its tokens token_id:N where a request does not say (vLLM's flag): a token that is a piece of a character is had back from its id |
| `role` | `--role ROLE` | `GLYD_ROLE` | a string | both | What this server does of a model served by two processes on this computer: prompts (it reads them for the other), answers (it has the clients, and writes) or both. New; --handover says where the two meet |
| `running_timeout` | `--running-timeout SECS` | `GLYD_RUNNING_TIMEOUT` | an integer | 0 (none) | A sequence that has run this long since it was first let in is ended 503, `Request running timeout reached.` (SGLang's SGLANG_REQ_RUNNING_TIMEOUT); 0: none |
| `samplers` | `--samplers LIST` | `GLYD_SAMPLERS` | a string, or a list | top_n_sigma,top_k,temperature,typical_p,top_p,min_p,xtc (the preset glyd) | The order the samplers run in for a request that names none: top_n_sigma, top_k, temperature, typical_p, top_p, min_p, xtc, adaptive_p (a sampler left out does not run), llama.cpp's letters (edskypmxta), or a preset: glyd (the default) or llama.cpp (llama.cpp's default order, the temperature last) |
| `scheduling_policy` | `--scheduling-policy POLICY` | `GLYD_SCHEDULING_POLICY` | a string | fcfs | The order the requests are served in (vLLM's flag): fcfs, as they come; priority, by each request's `priority` (the lower number first), then as they come, the least preferred running request giving its room back first |
| `served_model_name` | `--served-model-name NAME[,NAME...]` | `GLYD_SERVED_MODEL_NAME` | a string | the model as given | The name the model is served by, in place of the one it was given: in every answer, the model list and /v1/glyd/info; names after the first are listed as other names of it |
| `sleep_idle_seconds` | `--sleep-idle-seconds SECS` | `GLYD_SLEEP_IDLE_SECONDS` | an integer | -1 (never) | Give the GPU memory back once this long has passed with no request, and take it again at the next (llama.cpp's flag); the status routes do not count; -1: never |
| `sleep_level` | `--sleep-level N` | `GLYD_SLEEP_LEVEL` | an integer | 2; 1 with --lora-dir or --with | How deep the server sleeps by itself: 1, its KV cache leaves the GPU; 2, its weights with it, their files held in the computer's memory |
| `sleep_memory` | `--sleep-memory GIB` | `GLYD_SLEEP_MEMORY` | a number | 0 | The computer's memory that holds the weight files of models unloaded for being idle, so that the next request for one loads it from memory and not the disk (the longest asleep gives way); 0: none |
| `sse_keep_alive_interval` | `--sse-keep-alive-interval SECS` | `GLYD_SSE_KEEP_ALIVE_INTERVAL` | an integer | 1 | The seconds of a chat or completions stream's silence after which an SSE comment (: waiting) goes out, while it waits, its prompt is read or between tokens (vLLM's flag); 0: none |
| `stop_timeout` | `--stop-timeout SECS` | `GLYD_STOP_TIMEOUT` | an integer | 0 | How long an unloaded model's program is given to end on its own (it drains) before it is killed (llama.cpp's router's); 0: killed at once |
| `stream_interval` | `--stream-interval N` | `GLYD_STREAM_INTERVAL` | an integer | 1 | The tokens a streamed reply's delta carries where its request names no stream_interval (vLLM's flag): the first token's at once, then one delta for each N |
| `temperature` | `--temperature X` | `GLYD_TEMPERATURE` | a number | the model's generation_config.json, else 1 | The default sampling temperature of a request that names none |
| `tls_cert` | `--tls-cert FILE` | `GLYD_TLS_CERT` | a path (from the file's directory where not absolute) | none: plain HTTP | Serve HTTPS with this certificate (PEM, the server's first, then its chain): read again on SIGHUP and when the file changes, for the connections that come after |
| `tls_client_auth` | `--tls-client-auth MODE` | `GLYD_TLS_CLIENT_AUTH` | a string | required with --tls-client-ca, else off | The clients' certificates: off, optional (checked where one is shown) or required (a client without one the authority signed is refused at the handshake) |
| `tls_client_ca` | `--tls-client-ca FILE` | `GLYD_TLS_CLIENT_CA` | a path (from the file's directory where not absolute) | none | The authority (PEM) the clients' certificates are checked against |
| `tls_handshakes_per_address` | `--tls-handshakes-per-address N` | `GLYD_TLS_HANDSHAKES_PER_ADDRESS` | an integer | 32 | The most TLS handshakes in flight at once from one address (1,024 in all; at that bound the oldest gives way to a newcomer); 0: no bound of an address's, for a proxy that passes TLS through and is every client's address |
| `tls_key` | `--tls-key FILE` | `GLYD_TLS_KEY` | a path (from the file's directory where not absolute) | none | The private key (PEM) of --tls-cert's certificate |
| `tool_strict` | `--tool-strict LEVEL` | `GLYD_TOOL_STRICT` | a string | forced | How strictly a grammar holds tool calls to their tools' schemas: off, forced (the calls tool_choice forces; others where a tool says strict), function (forced calls so, and every other call's markup and function, its arguments free but a strict tool's) or all (every call, but where every tool says strict false) |
| `top_k` | `--top-k N` | `GLYD_TOP_K` | an integer | the model's generation_config.json, else 0 | The default top_k of a request that names none (0: no cut) |
| `top_p` | `--top-p X` | `GLYD_TOP_P` | a number | the model's generation_config.json, else 1 | The default top_p of a request that names none |
| `users` | `--users N` | `GLYD_USERS` | an integer | 4 | How many users the server holds at once |
| `wait_cap` | `--wait-cap SECS` | `GLYD_WAIT_CAP` | an integer | none | A request that has waited this long is let in next, before every request that has not, whatever its priority, its key or the order (TensorRT-LLM's waiting_queue_max_wait_s) |
| `waiting_timeout` | `--waiting-timeout SECS` | `GLYD_WAITING_TIMEOUT` | an integer | 0 (none) | A sequence that has waited this long for its turn and not run is ended 503, `Request waiting timeout reached.` (SGLang's SGLANG_REQ_WAITING_TIMEOUT); 0: none |
| `watchdog_timeout` | `--watchdog-timeout SECS` | `GLYD_WATCHDOG_TIMEOUT` | an integer | 300, or 20 times the plan's predicted step where that is longer | A step of the scheduler that runs this long ends the server: /ready says stuck, the crash record is written and it exits 5, for its supervisor to start it again (SGLang's flag); 0: off |
| `weights_dir` | `--weights-dir DIR` | `GLYD_WEIGHTS_DIR` | a string | none | The folder new weights of the served model are loaded from while the server runs, each set in a folder of its own (POST /v1/glyd/update_weights, /v1/glyd/pause and /resume, the account's own); none: off |
| `wide_experts` | `--wide-experts` | `GLYD_WIDE_EXPERTS` | true or false | off | Experimental, with a group of machines (--group-leader; fit: with --collectives nccl): each GPU holds some of a layer's experts whole, in place of a slice of every expert; the penguin level |
| `write_deadline_max` | `--write-deadline-max SECS` | `GLYD_WRITE_DEADLINE_MAX` | an integer | 0 | The most seconds the whole of an answer of a stated length may take to write, whatever its length (see --min-read-rate); 0: no ceiling |
| `yes` | `--yes` | `GLYD_YES` | true or false | off | Take the steps a level that does not load as asked needs, without asking; for glyd tune, write the best it finds |
| `default_model` | none | none | a string | none | The model of a request to the service that names none, and the one its chat page (/chat) opens with |
| `model_folders` | none | none | a string, or a list | none | Folders of your own with models in them (GGUF files, or folders of safetensors), beside the folders of Ollama, LM Studio and llama.cpp: glyd ls lists what is in them, and glyd run and glyd serve take a model there by its file's or folder's name. Nothing in them is changed |
| `update_check` | none | none | true or false | true | False stops glyd run and glyd serve from looking for a newer release when they start (at most once a day, one line where one is out; GLYD_NO_UPDATE_CHECK=1 stops it too, and it is never made offline or where CI is set) |

## The keys of a model's section

`[model."NAME"]` takes these, each over `[global]`'s for that model; the others are the server's own and stay in `[global]`.

| Key | Holds | What |
| :--- | :--- | :--- |
| `level` | a string | The level the model is served at where its name gives none: penguin, kestrel, linnet, wren or hummingbird |
| `pin` | true or false | The service keeps the model once it is loaded: it is not unloaded when idle, nor to make room for another (glyd stop still unloads it) |
| `replicas` | an integer | The service runs this many servers of the model, one a GPU, and gives each request to the one with the fewest in flight (1 to 16); each is loaded when the ones loaded are busy. devices in the section, that many GPUs or a multiple of it, says which GPUs each has |
| `load_on_startup` | true or false | The service loads the model when it starts, not at the first request that names it (llama.cpp's preset key); with pin it stays |
| `admission_aging` | an integer | With an --admission-order other than fcfs, a request that has waited this long goes before the ones the order put ahead of it |
| `admission_order` | a string | The order within a priority, over the first 64 waiting requests: fcfs, as they come; lpm, the most prompt tokens found in the KV cache first; shortest-prefill-first, the fewest prompt tokens not found there first (SGLang's policies) |
| `allowed_media_domains` | a string, or a list | The hosts an image URL in a request may name, each hop of its redirects too (vLLM's flag); a data: URL is any request's |
| `batch_wait_timeout_ms` | an integer | New requests are let in to run once as many wait as there are places, or once the first has waited this many milliseconds (TensorRT-LLM's flag); 0: none |
| `chat_template` | a path (from the file's directory where not absolute) | A chat template file (Jinja) in place of the model's own, or for a model that has none |
| `chat_template_kwargs` | a table (or its JSON as a string) | Default arguments for the chat template, a JSON object ({"enable_thinking": false}); a request's chat_template_kwargs go over them key by key |
| `context` | an integer | The context window in tokens |
| `devices` | a string, or a list | The GPUs to use, as the driver numbers them (0,1) |
| `embed_batch_wait` | a string | The longest an embedding, rerank or score input waits for others to fill one pass with it, 0 to 1000 milliseconds; 0: what waits runs at once |
| `enable_force_include_usage` | true or false | Every streamed reply has the usage, in its last chunk and in each chunk, as if its request said stream_options with include_usage and continuous_usage_stats (vLLM's flag) |
| `exact_replies` | true or false | A request's reply is the same bits whether it runs alone, beside other requests or goes on from what the cache kept; slower prompts, and a model it is not held for is refused at the start (docs/serve-api.md) |
| `expert_copies` | an integer | Experimental, with --wide-experts: the copies of a layer's experts each GPU holds beside its share, the busiest experts' first; more memory on each GPU |
| `fingerprint_mode` | a string | What a reply's system_fingerprint is (vLLM's flag): full or hash (the fingerprint of the build, the model and the settings), custom (--fingerprint-value), none (null) |
| `fingerprint_value` | a string | The system_fingerprint of every reply, with --fingerprint-mode custom (vLLM's flag) |
| `first_token_target` | a number | A time to the first token in seconds: the prompt tokens waiting are bounded by what this model's prompts run in that time here (the rate its plan's runs measured on this GPU, then the server's own), with --max-queued-tokens the lower; past it 503 |
| `frequency_penalty` | a number | The default frequency_penalty of a request that names none |
| `goal` | a string | What the plan is for, where no level is named: latency (the level predicted fastest for one user), throughput (the fastest that holds every user in GPU memory) or max-context (the longest context) |
| `handover` | a string | The address of this computer that a server with --role prompts listens on for the prompts it reads, and one with --role answers asks: 127.0.0.1:8100 |
| `image_fetch_timeout` | an integer | The most seconds an image or clip URL's fetch may take, its redirects and its body with it; a request's URLs together have twice it |
| `keep_alive` | a string (`"5m"`), or seconds | How long an idle model stays loaded: 90s, 5m, 2h, 0, never |
| `key_policy` | a table (or its JSON as a string) | Rules of the API keys, each named by 16 or more hex digits of its SHA-256 (printf %s KEY \| sha256sum), * the rest: {"sha256:HEX": {"weight": 2, "priority": [0, 10], "requests_per_minute": 60, "tokens_per_minute": 100000}}; given, each priority's turns are shared among the keys by deficit round robin, and a key past its requests or tokens of a minute is answered 429 with Retry-After |
| `kv` | a string | How a server keeps its conversations' keys and values: bf16, or lossless (12 bits a value, the same values bit for bit), which is taken where the model's attention has a kind for it, no draft model runs beside it and it takes no more memory than bf16 for the context and the users; with it nothing is drafted (fit --json says kv_format, and kv_lossless why not) |
| `kv_events_replay` | a string | Send the cache's events again to a router that asks, on a ZeroMQ ROUTER socket (vLLM's replay socket): the batches from the number it gives on, after all that the cache held before the first of them still kept: tcp://*:5558. Beside --kv-events-zmq, and like it without authentication: whoever reaches it reads the tokens of every prompt in the cache |
| `kv_events_topic` | a string | The topic the cache's events are published under (--kv-events-zmq) |
| `kv_events_zmq` | a string | Publish the cache's events (blocks stored and removed, with their tokens) on a ZeroMQ PUB socket in vLLM's KV event format, for a router that reads them (llm-d): tcp://*:5557. They must be on (GLYD_ENGINE_KV_EVENTS=1), and the socket has no authentication |
| `kv_file_dir` | a string | The directory a conversation's KV blocks are saved to and restored from (POST /v1/glyd/kv/save and /restore, the account's own); none: off |
| `kv_free_floor` | a number | A share of the KV cache, 0 to 1: while requests wait and less than it is free, a new request for a reply is answered 503 with Retry-After |
| `kv_host_memory` | a number | The computer's memory that keeps the KV blocks of finished conversations when they leave the GPU, copied back when a conversation comes back (0: off) |
| `limit_mm_per_prompt` | a table (or its JSON as a string) | The most images and clips of audio a prompt may carry, as vLLM's flag gives them: {"image": 4, "audio": 2} |
| `load_mode` | a string | How the weights are read and held: auto, mmap (through the page cache), lock (the weights kept in the computer's memory locked there) direct (the GPU's weights read past the page cache) or stream (run, serve and batch of a model that is not on this computer: its weights read as it loads from the Hub, from s3://BUCKET/DIR or from https://HOST/DIR, and never written to the disk). llama.cpp's spellings are taken too: mlock and mmap+mlock as lock, dio as direct |
| `long_prefill_token_threshold` | an integer | The most tokens of one prompt in a step where another sequence is there to wait on it, none where it is alone (vLLM's flag); 0: none |
| `long_prefill_token_threshold_adaptive` | true or false | With --long-prefill-token-threshold, the bound is at least an equal share of the step's prompt tokens among the sequences there, so that long prompts read together move on together (vLLM's flag) |
| `max_body_bytes` | an integer | The most bytes a request's body may be, as it comes and once inflated (TGI's --payload-limit): past it 413 |
| `max_client_answer_bytes` | an integer | The most bytes one embedding, rerank, score or classify answer may come to, estimated before it runs (every vector at its longest as JSON): past it 413; what an answer holds counts in its address's share of request bodies (--max-body-bytes-per-address) until it is written |
| `max_client_batch_size` | an integer | The most inputs one embedding, rerank, score or classify request may ask for (TGI's flag): past it 413 |
| `max_client_batch_tokens` | an integer | The most tokens of one embedding, rerank, score or classify request's inputs together: past it 413 |
| `max_concurrent_requests` | an integer | The most requests for a reply in flight at once (TGI's flag): the next is answered 429 at once, `Model is overloaded`, and never waits |
| `max_image_fetch_size` | an integer | The most bytes an image may be, fetched or in a data: URL (TGI's flag) |
| `max_in_flight` | an integer | The most requests for the engine in flight at once, waiting or running (each holds a thread while its reply is made): the next is answered 503 with Retry-After |
| `max_logprobs` | an integer | The most likeliest tokens a request's log-probabilities may list at a place (top_logprobs, a completion's logprobs, prompt_logprobs; vLLM's flag): past 64 a step reads the model's whole row; -1, the whole vocabulary, is not served |
| `max_long_partial_prefills` | an integer | The most prompts longer than --long-prefill-token-threshold read in one step: a shorter one goes beside them, the next long one waits (vLLM's flag) |
| `max_num_active_seqs` | an integer | The most sequences let in to run at once, below --users, which sizes the step (vLLM's flag): the others wait their turn |
| `max_queued_requests` | an integer | The most sequences waiting for their turn (SGLang's flag): a request for a reply that finds that many waiting is answered 503, `The request queue is full.` |
| `max_queued_tokens` | an integer | The most prompt tokens waiting to run before their first tokens (vLLM's flag, a bound of the time to a first token): a request for a reply that finds that many is answered 503 |
| `media_allow_private_urls` | true or false | Fetch image URLs whose host is this computer or its network (llama.cpp's flag): any client of the API then reaches them through the server |
| `media_memory` | an integer | The most bytes decoding a request's images and clips of audio may hold at once, all requests together (each item takes what its header says its decoding holds before it is decoded; a caller, by the address it connects from, a quarter of it): an item past a caller's share 413, one that finds no room in 10 s 429 |
| `min_p` | a number | The default min_p of a request that names none |
| `no_draft` | true or false | No speculative decoding: no draft model, no draft head of the model's own, no prompt lookup |
| `no_think` | true or false | Thinking off unless a request turns it on (the default argument enable_thinking false) |
| `platform_answer_bytes` | an integer | The most bytes one request on a managed platform's route (a Vertex prediction, a KServe inference) may hold of its answers, counted as they are made: past it 400, and a client's requests hold at most 4 times it, all of them 16 times |
| `platform_routes` | a string, or a list | A managed platform's routes beside the API, between commas: vertex (its prediction and health routes: on too where AIP_PREDICT_ROUTE is set), kserve (KServe v2's model metadata, readiness and inference); sagemaker's are always on. A platform named gives the port the server listens on where --port is not given: vertex AIP_HTTP_PORT, kserve PORT, SAGEMAKER_BIND_TO_PORT wherever it is set, else 8080 |
| `prefill_schedule_interval` | an integer | Prompts run in one round of every N while a sequence decodes, the rounds between decode alone (vLLM's flag): a steadier time between tokens, a later first token |
| `presence_penalty` | a number | The default presence_penalty of a request that names none |
| `priority_scheduling_preemption_threshold` | an integer | With --scheduling-policy priority, a request that finds no place has the least preferred running one sent back for it (to go on later, its stream whole) where its priority is lower by more than N (SGLang's flag) |
| `reasoning_budget` | an integer | The most tokens a reply's thinking may be where the request names no budget: 0 for no thinking, -1 for no bound |
| `reasoning_budget_message` | a string | A text put in before the mark that closes the thinking where a budget ends it (llama.cpp's flag): the model reads it as its own words, as "Let me answer now." |
| `reasoning_effort_map` | a table (or its JSON as a string) | What the template is given for a request's reasoning_effort, a JSON object: an effort in its place ({"xhigh": "high"}) or template arguments ({"low": {"enable_thinking": false}}) |
| `repetition_penalty` | a number | The default repetition_penalty of a request that names none |
| `reply_room` | an integer | The most tokens of one answer in Glyd Code, its thinking counted in; at most a quarter of the context |
| `rerank_answer` | a string | How a reranker answers a request with documents: jina (Jina's, Cohere's and vLLM's object) or sglang (SGLang's bare list of score, document, index and meta_info) |
| `responses_store` | an integer | The most finished responses the Responses API keeps in memory for previous_response_id and GET /v1/responses/ID, the one used longest ago going first; 0: none (keeping users' conversations is the operator's choice) |
| `responses_store_bytes` | an integer | The most bytes of text the kept responses hold, the one used longest ago going first |
| `responses_store_ttl` | a string (`"5m"`), or seconds | How long a kept response stays once it is not used: 90s, 30m, 2h, never |
| `return_tokens_as_token_ids` | true or false | Every log-probability answer names its tokens token_id:N where a request does not say (vLLM's flag): a token that is a piece of a character is had back from its id |
| `role` | a string | What this server does of a model served by two processes on this computer: prompts (it reads them for the other), answers (it has the clients, and writes) or both. New; --handover says where the two meet |
| `running_timeout` | an integer | A sequence that has run this long since it was first let in is ended 503, `Request running timeout reached.` (SGLang's SGLANG_REQ_RUNNING_TIMEOUT); 0: none |
| `samplers` | a string, or a list | The order the samplers run in for a request that names none: top_n_sigma, top_k, temperature, typical_p, top_p, min_p, xtc, adaptive_p (a sampler left out does not run), llama.cpp's letters (edskypmxta), or a preset: glyd (the default) or llama.cpp (llama.cpp's default order, the temperature last) |
| `scheduling_policy` | a string | The order the requests are served in (vLLM's flag): fcfs, as they come; priority, by each request's `priority` (the lower number first), then as they come, the least preferred running request giving its room back first |
| `served_model_name` | a string | The name the model is served by, in place of the one it was given: in every answer, the model list and /v1/glyd/info; names after the first are listed as other names of it |
| `sleep_idle_seconds` | an integer | Give the GPU memory back once this long has passed with no request, and take it again at the next (llama.cpp's flag); the status routes do not count; -1: never |
| `sleep_level` | an integer | How deep the server sleeps by itself: 1, its KV cache leaves the GPU; 2, its weights with it, their files held in the computer's memory |
| `sse_keep_alive_interval` | an integer | The seconds of a chat or completions stream's silence after which an SSE comment (: waiting) goes out, while it waits, its prompt is read or between tokens (vLLM's flag); 0: none |
| `stream_interval` | an integer | The tokens a streamed reply's delta carries where its request names no stream_interval (vLLM's flag): the first token's at once, then one delta for each N |
| `temperature` | a number | The default sampling temperature of a request that names none |
| `tool_strict` | a string | How strictly a grammar holds tool calls to their tools' schemas: off, forced (the calls tool_choice forces; others where a tool says strict), function (forced calls so, and every other call's markup and function, its arguments free but a strict tool's) or all (every call, but where every tool says strict false) |
| `top_k` | an integer | The default top_k of a request that names none (0: no cut) |
| `top_p` | a number | The default top_p of a request that names none |
| `users` | an integer | How many users the server holds at once |
| `wait_cap` | an integer | A request that has waited this long is let in next, before every request that has not, whatever its priority, its key or the order (TensorRT-LLM's waiting_queue_max_wait_s) |
| `waiting_timeout` | an integer | A sequence that has waited this long for its turn and not run is ended 503, `Request waiting timeout reached.` (SGLang's SGLANG_REQ_WAITING_TIMEOUT); 0: none |
| `watchdog_timeout` | an integer | A step of the scheduler that runs this long ends the server: /ready says stuck, the crash record is written and it exits 5, for its supervisor to start it again (SGLang's flag); 0: off |
| `weights_dir` | a string | The folder new weights of the served model are loaded from while the server runs, each set in a folder of its own (POST /v1/glyd/update_weights, /v1/glyd/pause and /resume, the account's own); none: off |
| `wide_experts` | true or false | Experimental, with a group of machines (--group-leader; fit: with --collectives nccl): each GPU holds some of a layer's experts whole, in place of a slice of every expert; the penguin level |

## Tool servers: `[mcp]`

New, and off unless this section is there. It lists tool servers (the Model Context Protocol) whose tools the server offers the model and runs itself:
[Tools the server runs](guide/src/server-tools.md) says how. The keys are the file's alone, with no flag and no variable.

```toml
[mcp]
max_calls = 8

[mcp.servers.files]                 # its tools are told to the model as files__NAME
command = "mcp-files"
args = ["--read-only", "/srv/docs"]
tools = ["search", "read"]

[mcp.servers.tickets]
url = "https://tickets.example.com/mcp"
token_env = "TICKETS_TOKEN"
tools = ["find"]
```

| Key | Holds | Where nothing sets it | What |
| :--- | :--- | :--- | :--- |
| `max_calls` | an integer | 16 | The most calls run for one request, 1 to 1000 |
| `max_seconds` | an integer | 300 | The seconds from a request's start in which its calls are run, 1 to 86400 |
| `max_bytes` | an integer | 262144 | The most bytes of results one request's calls may bring, 1024 to 67108864 |
| `servers.NAME.command` | a string | none | The program to start, which speaks the protocol on its standard input and output. A name is looked for in PATH; no shell reads it |
| `servers.NAME.args` | a list of strings | none | The program's arguments, each as it is |
| `servers.NAME.env` | a table of strings | none | Variables the program is given beside the few it always has (PATH, HOME, the language, the folder for temporary files) |
| `servers.NAME.pass_env` | a list of strings | none | Names of variables of Glyd's own environment that the program is given too; none that begins with GLYD_ |
| `servers.NAME.cwd` | a string | Glyd's | The directory the program is started in |
| `servers.NAME.url` | a string | none | In place of a command: the address of a server that speaks the protocol over HTTP. A redirect is not followed |
| `servers.NAME.headers` | a table of strings | none | Headers sent to that address with each message |
| `servers.NAME.token_env` | a string | none | The variable of Glyd's environment that holds the token sent to that address (`Authorization: Bearer`) |
| `servers.NAME.tools` | a list of strings | no tool | The names of the tools the model may call; `["*"]` is every tool the server has |
| `servers.NAME.timeout` | an integer | 30 | The seconds one call may take, 1 to 3600 |

## Flags that the file does not set

These are a command line's or the environment's alone.

| Flag | Environment | What |
| :--- | :--- | :--- |
| `--api-key KEY` | `GLYD_API_KEY` | The API key that guards /v1 (give it as GLYD_API_KEY in the environment: a flag shows in ps) |
| `--config FILE` | `GLYD_CONFIG` | The config file to read in place of the default one (docs/config.md); none reads no file |
| `--device WHERE` | `GLYD_DEVICE` | Where the model runs: gpu, cpu (the CPU backend: the release's weights as stored, correct and slow), or metal (a Mac's GPU, for the models its backend runs); not given, a GPU where one is found (on a Mac, its GPU for a model the Metal backend runs), else the CPU |
| `--engine-api` | `GLYD_ENGINE_API` | Answer glyd render: the token-level routes it sends its requests to, GET /v1/glyd/engine and POST /v1/glyd/engine/generate, guarded by the server's key; an address other computers reach needs that key or --tls-client-auth required, whatever else is given |
| `--expert-counts FILE` | `GLYD_EXPERT_COUNTS` | Experimental, with --wide-experts: the file of how often each expert is chosen: the experts and their copies are placed by it at the start, and the leader adds this run's counts to it at its end (it is made where it is not there; not given, every expert counts alike) |
| `--group-interface NAME` | `GLYD_GROUP_INTERFACE` | With --group-leader, the network interface NCCL sends the GPUs' slices over, not encrypted: one on a private network |
| `--group-leader HOST:PORT` | `GLYD_GROUP_LEADER` | Experimental: every layer across the GPUs of several machines (Linux, NCCL), each running this command; the address of the one that leads and has the server |
| `--group-rank N` | `GLYD_GROUP_RANK` | With --group-leader, which of the machines this one is: 0 leads |
| `--group-secret FILE` | `GLYD_GROUP_SECRET` | With --group-leader, the file every machine of the group holds the same copy of (32 characters or more, this account's alone to read): the keys of the machines' encrypted channel are made of it |
| `--group-size N` | `GLYD_GROUP_SIZE` | With --group-leader, how many machines the group has: 2 to 16 |
| `--keep-weights MINUTES` | `GLYD_KEEP_WEIGHTS` | Keep the model's packed weights on the GPU when this server ends, for the next one: a small process holds them (glyd keeper shows it), a server started again with the same model uses them where they are, and with no server for MINUTES they go (Linux, NVIDIA) |
| `--lora NAME=PATH` | `GLYD_LORA` | A LoRA adapter served beside the model: a PEFT adapter's directory or its Hub id (for glyd service and glyd code a path is written as one, as in ./NAME); a request whose model is NAME runs with it (once for each adapter) |
| `--lora-dir DIR` | `GLYD_LORA_DIR` | The directory LoRA adapters are loaded from while the server runs, each by its name (POST /v1/load_lora_adapter with lora_name, the account's own; DIR/NAME a PEFT adapter's directory); those in it as the server starts are served from the start |
| `--lora-min-slot-ms MS` | `GLYD_LORA_MIN_SLOT_MS` | With --max-loras below the adapters given, the least time an adapter stays in its GPU slot once copied there, so that the slots change at most --max-loras times in that time whatever the requests ask (500 where it is not set) |
| `--max-cpu-loras N` | `GLYD_MAX_CPU_LORAS` | The LoRA adapters kept in the computer's memory, ready for the GPU's slots (vLLM's flag): one used longest ago is let go past it and read again from its directory when a request asks for it; never fewer than --max-loras (every adapter given where it is not set) |
| `--max-loras N` | `GLYD_MAX_LORAS` | The LoRA adapters on the GPU at once (vLLM's flag): the rows of one step run with at most this many, and a request whose adapter would pass them waits while others run (every adapter given where it is not set) |
| `--share-weights` | `GLYD_SHARE_WEIGHTS` | Give this model's files to other computers that load it, at /v1/glyd/weights: the packed weights out of the GPU's memory, the rest from the files. They read them with --load-mode stream, by this server's address or from a broker (--weights-broker). The route takes a key of its own, GLYD_WEIGHTS_KEY in the environment, and not the server's API key; an address that other computers reach needs one |
| `--status-file FILE` | `GLYD_STATUS_FILE` | A file the start writes its state to: ready, or the reason of a refusal |
| `--uds PATH` | `GLYD_UDS` | Listen on a Unix socket at PATH, for this account's programs, in place of a port (vLLM's flag): the socket is the owner's alone (mode 0600, from the moment it exists), an old one nobody answers on is replaced, anything else at the path is left and refused, and it is taken away when the server ends; the API, its key and its bounds are as over a port, but a request that manages the server is not taken on it (it comes from no address); --host, --port and --ollama-port are not used, and TLS, --with and Windows are refused |
| `--weights-address URL` | `GLYD_WEIGHTS_ADDRESS` | This server's address as other computers reach it, or several with commas between them, http://HOST:PORT: with --share-weights, and glyd broker, it answers one that asks for it there or at the address its connection has, and no other; a server tells the first to the broker of --weights-broker (from --host and --port where they say it) |
| `--weights-broker URL` | `GLYD_WEIGHTS_BROKER` | The glyd broker at URL (http://HOST:11435): with --share-weights it is told that this server has the model, and with --load-mode stream it is asked who has it, and the weights are read from those servers first |

## The schema

[docs/config.schema.json](config.schema.json) is the file's JSON schema (`glyd config schema` prints it), made from the same table as this page. It is marked
unstable: keys may still change before 1.0, which freezes it.

## Shell completion

`glyd completion bash | zsh | fish | powershell` prints a completion script made from the same table: the commands, each command's flags, and the words some
commands take.

```
source <(glyd completion bash)                                  # bash, in ~/.bashrc
glyd completion zsh > ~/.zfunc/_glyd                             # zsh: a directory of $fpath, before compinit
glyd completion fish > ~/.config/fish/completions/glyd.fish     # fish
glyd completion powershell | Out-String | Invoke-Expression     # PowerShell, in $PROFILE
```

## See also

[The API reference](serve-api.md) for what each setting does to a request, [the background service](service.md) for the service's own flags.
