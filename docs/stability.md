<!-- Generated from the program's own definitions by `cargo xtask surface`: edit those (xtask/src/surface.rs says where each part is read, and holds the markings). -->

# What you can rely on

Glyd's releases are numbered 0.x. This page lists what a program, a script or a config file may build on, and how long it stays:

- **stable**: a patch release does not change it. A minor release does not take it away or change what it takes until two minor releases have called it
  deprecated.
- **new**: added a short while ago. It may still change in a minor release, whose notes say so.
- **experimental**: it may change or go in any release.
- **deprecated**: stable, and on its way out. The help and this page say since which release, and what to use.

[CONTRIBUTING.md](../CONTRIBUTING.md#what-a-release-may-change) has the whole rule. Every change is checked against the last release's list.

What is not listed may change in any release: the commands and flags of development builds, other variables, the words of messages, and the programs
`glyd-store`, `glyd-gpu` and `starlings`. A platform that the [README](../README.md) calls a preview stays one whatever is marked here.

## Commands

`glyd help COMMAND` says what each does.

| Command | Marking |
| :--- | :--- |
| `glyd run` | stable |
| `glyd serve` | stable |
| `glyd pull` | stable |
| `glyd ls` | stable |
| `glyd rm` | stable |
| `glyd create` | stable |
| `glyd cp` | stable |
| `glyd show` | stable |
| `glyd ps` | stable |
| `glyd stop` | stable |
| `glyd kv` | stable |
| `glyd service` | stable |
| `glyd config` | stable |
| `glyd completion` | stable |
| `glyd fit` | stable |
| `glyd doctor` | stable |
| `glyd backend` | stable |
| `glyd broker` | stable |
| `glyd keeper` | stable |
| `glyd names` | stable |
| `glyd update` | stable |
| `glyd tray` | stable |
| `glyd login` | stable |
| `glyd supports` | stable |
| `glyd preflight` | stable |
| `glyd prepare` | stable |
| `glyd costs` | stable |
| `glyd rates` | stable |
| `glyd bench` | stable |
| `glyd batch` | stable |
| `glyd connect` | stable |
| `glyd code` | stable |
| `glyd verify` | stable |
| `glyd pack` | stable |
| `glyd cluster` | experimental |

Exit codes, all stable: `0` done; `1` an error; `3` not supported (glyd supports MODEL: the engine does not run it).

## Flags, config keys and variables

A flag's key in the [config file](config.md) and its variable are stable as the flag is. `model` in the Key column: a model's section takes the key too.

| Flag | Commands | Key | Variable | Marking |
| :--- | :--- | :--- | :--- | :--- |
| `--access-log` | serve | `access_log` | `GLYD_ACCESS_LOG` | stable |
| `--admission-aging SECS` | serve, service | `admission_aging` (model) | `GLYD_ADMISSION_AGING` | stable |
| `--admission-order ORDER` | serve, service | `admission_order` (model) | `GLYD_ADMISSION_ORDER` | stable |
| `--all` | ls, stop, backend |  |  | stable |
| `--allow-pull` | service | `allow_pull` | `GLYD_ALLOW_PULL` | stable |
| `--allow-remote-manage` | service | `allow_remote_manage` | `GLYD_ALLOW_REMOTE_MANAGE` | stable |
| `--allow-unsigned-local` | service | `allow_unsigned_local` | `GLYD_ALLOW_UNSIGNED_LOCAL` | stable |
| `--allowed-hosts LIST` | serve, service | `allowed_hosts` | `GLYD_ALLOWED_HOSTS` | stable |
| `--allowed-media-domains LIST` | serve, service | `allowed_media_domains` (model) | `GLYD_ALLOWED_MEDIA_DOMAINS` | stable |
| `--allowed-origins LIST` | serve, service | `allowed_origins` | `GLYD_ALLOWED_ORIGINS` | stable |
| `--api-key KEY` | serve |  | `GLYD_API_KEY` | stable |
| `--batch-wait-timeout-ms N` | serve, service | `batch_wait_timeout_ms` (model) | `GLYD_BATCH_WAIT_TIMEOUT_MS` | stable |
| `--busy-timeout SECS` | service | `busy_timeout` | `GLYD_BUSY_TIMEOUT` | stable |
| `--chat-template FILE`, `--chat-template-file FILE` | run, serve, batch, service | `chat_template` (model) | `GLYD_CHAT_TEMPLATE` | stable |
| `--chat-template-kwargs JSON`, `--default-chat-template-kwargs JSON` | serve, batch, service | `chat_template_kwargs` (model) | `GLYD_CHAT_TEMPLATE_KWARGS` | stable |
| `--cluster SPEC` | fit |  |  | experimental |
| `--collectives WHICH` | run, serve, batch, fit | `collectives` | `GLYD_COLLECTIVES` | stable |
| `--config FILE` | serve, ps, stop, service, config |  | `GLYD_CONFIG` | stable |
| `--context N`, `--ctx N` | run, serve, batch, service, fit, preflight, prepare, costs, bench, code | `context` (model) | `GLYD_CONTEXT` | stable |
| `--device WHERE` | run, serve, batch, fit, preflight, prepare |  | `GLYD_DEVICE` | stable |
| `--devices LIST` | run, serve, batch, fit, preflight, prepare, pack | `devices` (model) | `GLYD_DEVICES` | stable |
| `--drain-delay SECS` | serve, service | `drain_delay` | `GLYD_DRAIN_DELAY` | stable |
| `--drain-timeout SECS` | serve, service | `drain_timeout` | `GLYD_DRAIN_TIMEOUT` | stable |
| `--embed-batch-wait MS` | serve, service | `embed_batch_wait` (model) | `GLYD_EMBED_BATCH_WAIT` | stable |
| `--enable-force-include-usage` | serve, service | `enable_force_include_usage` (model) | `GLYD_ENABLE_FORCE_INCLUDE_USAGE` | stable |
| `--enable-log-outputs` | serve | `enable_log_outputs` | `GLYD_ENABLE_LOG_OUTPUTS` | stable |
| `--enable-log-requests` | serve | `enable_log_requests` | `GLYD_ENABLE_LOG_REQUESTS` | stable |
| `--exact-replies` | run, serve, batch, service, fit, prepare | `exact_replies` (model) | `GLYD_EXACT_REPLIES` | stable |
| `--fingerprint-mode MODE` | serve, service | `fingerprint_mode` (model) | `GLYD_FINGERPRINT_MODE` | stable |
| `--fingerprint-value TEXT` | serve, service | `fingerprint_value` (model) | `GLYD_FINGERPRINT_VALUE` | stable |
| `--first-token-target X` | serve, service | `first_token_target` (model) | `GLYD_FIRST_TOKEN_TARGET` | stable |
| `--frequency-penalty X` | run, serve, batch, service | `frequency_penalty` (model) | `GLYD_FREQUENCY_PENALTY` | stable |
| `--goal WORD` | run, serve, fit | `goal` (model) | `GLYD_GOAL` | stable |
| `--grpc-port N` | serve | `grpc_port` | `GLYD_GRPC_PORT` | stable |
| `--host ADDRESS` | serve, service, connect, broker | `host` | `GLYD_HOST` | stable |
| `--host-margin GIB` | run, serve, batch, service, fit, preflight, prepare | `host_margin` | `GLYD_HOST_MARGIN` | stable |
| `--host-memory GIB` | run, serve, batch, fit, preflight, prepare, bench | `host_memory` | `GLYD_HOST_MEMORY` | stable |
| `--image-fetch-timeout SECS` | serve, service | `image_fetch_timeout` (model) | `GLYD_IMAGE_FETCH_TIMEOUT` | stable |
| `--insecure-no-auth` | serve, service | `insecure_no_auth` | `GLYD_INSECURE_NO_AUTH` | stable |
| `--ipv6-share-prefix BITS` | serve, service | `ipv6_share_prefix` | `GLYD_IPV6_SHARE_PREFIX` | stable |
| `--json` | ls, ps, service, config, fit, doctor, backend, names, supports, preflight, bench |  |  | stable |
| `--keep-alive TIME` | service | `keep_alive` (model) | `GLYD_KEEP_ALIVE` | stable |
| `--keep-weights MINUTES` | serve |  | `GLYD_KEEP_WEIGHTS` | stable |
| `--key-policy JSON` | serve, service | `key_policy` (model) | `GLYD_KEY_POLICY` | stable |
| `--kv-events-replay ENDPOINT` | serve | `kv_events_replay` (model) | `GLYD_KV_EVENTS_REPLAY` | stable |
| `--kv-events-topic TOPIC` | serve | `kv_events_topic` (model) | `GLYD_KV_EVENTS_TOPIC` | stable |
| `--kv-events-zmq ENDPOINT` | serve | `kv_events_zmq` (model) | `GLYD_KV_EVENTS_ZMQ` | stable |
| `--kv-file-dir DIR` | serve | `kv_file_dir` (model) | `GLYD_KV_FILE_DIR` | stable |
| `--kv-free-floor X` | serve, service | `kv_free_floor` (model) | `GLYD_KV_FREE_FLOOR` | stable |
| `--kv-host-memory GIB` | serve, batch, service, fit | `kv_host_memory` (model) | `GLYD_KV_HOST_MEMORY` | stable |
| `--license` | ls |  |  | stable |
| `--limit-mm-per-prompt JSON` | serve, service | `limit_mm_per_prompt` (model) | `GLYD_LIMIT_MM_PER_PROMPT` | stable |
| `--load-mode MODE` | run, serve, batch, service, fit | `load_mode` (model) | `GLYD_LOAD_MODE` | stable |
| `--long-prefill-token-threshold N` | serve, service | `long_prefill_token_threshold` (model) | `GLYD_LONG_PREFILL_TOKEN_THRESHOLD` | stable |
| `--long-prefill-token-threshold-adaptive` | serve, service | `long_prefill_token_threshold_adaptive` (model) | `GLYD_LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE` | stable |
| `--lora NAME=PATH` | serve, batch |  | `GLYD_LORA` | stable |
| `--lora-dir DIR` | serve |  | `GLYD_LORA_DIR` | stable |
| `--lora-min-slot-ms MS` | serve, batch |  | `GLYD_LORA_MIN_SLOT_MS` | stable |
| `--machine NAME|FILE` | fit, doctor, bench |  |  | stable |
| `--max-body-bytes N`, `--payload-limit N` | serve, service | `max_body_bytes` (model) | `GLYD_MAX_BODY_BYTES` | stable |
| `--max-body-bytes-per-address N` | serve | `max_body_bytes_per_address` | `GLYD_MAX_BODY_BYTES_PER_ADDRESS` | stable |
| `--max-client-answer-bytes N` | serve, service | `max_client_answer_bytes` (model) | `GLYD_MAX_CLIENT_ANSWER_BYTES` | stable |
| `--max-client-batch-size N` | serve, service | `max_client_batch_size` (model) | `GLYD_MAX_CLIENT_BATCH_SIZE` | stable |
| `--max-client-batch-tokens N` | serve, service | `max_client_batch_tokens` (model) | `GLYD_MAX_CLIENT_BATCH_TOKENS` | stable |
| `--max-concurrent-requests N` | serve, service | `max_concurrent_requests` (model) | `GLYD_MAX_CONCURRENT_REQUESTS` | stable |
| `--max-connections-per-address N` | serve, service | `max_connections_per_address` | `GLYD_MAX_CONNECTIONS_PER_ADDRESS` | stable |
| `--max-cpu-loras N` | serve, batch |  | `GLYD_MAX_CPU_LORAS` | stable |
| `--max-image-fetch-size N` | serve, service | `max_image_fetch_size` (model) | `GLYD_MAX_IMAGE_FETCH_SIZE` | stable |
| `--max-in-flight N` | serve, service | `max_in_flight` (model) | `GLYD_MAX_IN_FLIGHT` | stable |
| `--max-loaded N` | service | `max_loaded` | `GLYD_MAX_LOADED` | stable |
| `--max-log-len N` | serve | `max_log_len` | `GLYD_MAX_LOG_LEN` | stable |
| `--max-logprobs N` | serve, batch, service | `max_logprobs` (model) | `GLYD_MAX_LOGPROBS` | stable |
| `--max-long-partial-prefills N` | serve, service | `max_long_partial_prefills` (model) | `GLYD_MAX_LONG_PARTIAL_PREFILLS` | stable |
| `--max-loras N` | serve, batch |  | `GLYD_MAX_LORAS` | stable |
| `--max-num-active-seqs N` | serve, service | `max_num_active_seqs` (model) | `GLYD_MAX_NUM_ACTIVE_SEQS` | stable |
| `--max-queue N` | service | `max_queue` | `GLYD_MAX_QUEUE` | stable |
| `--max-queued-requests N` | serve, service | `max_queued_requests` (model) | `GLYD_MAX_QUEUED_REQUESTS` | stable |
| `--max-queued-tokens N`, `--max-num-queued-tokens N` | serve, service | `max_queued_tokens` (model) | `GLYD_MAX_QUEUED_TOKENS` | stable |
| `--media-allow-private-urls` | serve, service | `media_allow_private_urls` (model) | `GLYD_MEDIA_ALLOW_PRIVATE_URLS` | stable |
| `--media-memory N` | serve, service | `media_memory` (model) | `GLYD_MEDIA_MEMORY` | stable |
| `--metrics-no-auth` | serve | `metrics_no_auth` | `GLYD_METRICS_NO_AUTH` | stable |
| `--min-p X` | run, serve, batch, service | `min_p` (model) | `GLYD_MIN_P` | stable |
| `--min-read-rate BYTES` | serve | `min_read_rate` | `GLYD_MIN_READ_RATE` | stable |
| `--models-memory-margin N` | service | `models_memory_margin` | `GLYD_MODELS_MEMORY_MARGIN` | stable |
| `--no-models-autoload` | service | `no_models_autoload` | `GLYD_NO_MODELS_AUTOLOAD` | stable |
| `--no-think` | run, serve, batch, service | `no_think` (model) | `GLYD_NO_THINK` | stable |
| `--offline` | run, serve, batch, pull, rm, service, fit, doctor, names, update, supports, preflight, prepare, costs, verify | `offline` | `GLYD_OFFLINE` | stable |
| `--ollama-port N` | serve | `ollama_port` | `GLYD_OLLAMA_PORT` | stable |
| `--platform-answer-bytes N` | serve | `platform_answer_bytes` (model) | `GLYD_PLATFORM_ANSWER_BYTES` | stable |
| `--platform-routes LIST` | serve | `platform_routes` (model) | `GLYD_PLATFORM_ROUTES` | stable |
| `--port N` | run, serve, ps, stop, kv, service, bench, connect, broker | `port` | `GLYD_PORT` | stable |
| `--prefill-schedule-interval N` | serve, service | `prefill_schedule_interval` (model) | `GLYD_PREFILL_SCHEDULE_INTERVAL` | stable |
| `--presence-penalty X` | run, serve, batch, service | `presence_penalty` (model) | `GLYD_PRESENCE_PENALTY` | stable |
| `--priority-scheduling-preemption-threshold N` | serve, service | `priority_scheduling_preemption_threshold` (model) | `GLYD_PRIORITY_SCHEDULING_PREEMPTION_THRESHOLD` | stable |
| `--reasoning-budget N` | run, serve, batch, service | `reasoning_budget` (model) | `GLYD_REASONING_BUDGET` | stable |
| `--reasoning-budget-message TEXT` | serve, service | `reasoning_budget_message` (model) | `GLYD_REASONING_BUDGET_MESSAGE` | stable |
| `--reasoning-effort-map JSON` | serve, service | `reasoning_effort_map` (model) | `GLYD_REASONING_EFFORT_MAP` | stable |
| `--repetition-penalty X` | run, serve, batch, service | `repetition_penalty` (model) | `GLYD_REPETITION_PENALTY` | stable |
| `--rerank-answer FORM` | serve | `rerank_answer` (model) | `GLYD_RERANK_ANSWER` | stable |
| `--responses-store N` | serve, service | `responses_store` (model) | `GLYD_RESPONSES_STORE` | stable |
| `--responses-store-bytes N` | serve, service | `responses_store_bytes` (model) | `GLYD_RESPONSES_STORE_BYTES` | stable |
| `--responses-store-ttl TIME` | serve, service | `responses_store_ttl` (model) | `GLYD_RESPONSES_STORE_TTL` | stable |
| `--return-tokens-as-token-ids` | serve, service | `return_tokens_as_token_ids` (model) | `GLYD_RETURN_TOKENS_AS_TOKEN_IDS` | stable |
| `--running-timeout SECS` | serve, service | `running_timeout` (model) | `GLYD_RUNNING_TIMEOUT` | stable |
| `--samplers LIST`, `--sampling-seq LIST`, `--sampler-seq LIST` | run, serve, batch, service | `samplers` (model) | `GLYD_SAMPLERS` | stable |
| `--scheduling-policy POLICY` | serve, service | `scheduling_policy` (model) | `GLYD_SCHEDULING_POLICY` | stable |
| `--served-model-name NAME[,NAME...]` | serve | `served_model_name` (model) | `GLYD_SERVED_MODEL_NAME` | stable |
| `--share-weights` | serve |  | `GLYD_SHARE_WEIGHTS` | stable |
| `--sleep-idle-seconds SECS` | serve | `sleep_idle_seconds` (model) | `GLYD_SLEEP_IDLE_SECONDS` | stable |
| `--sleep-level N` | serve | `sleep_level` (model) | `GLYD_SLEEP_LEVEL` | stable |
| `--sleep-memory GIB` | service | `sleep_memory` | `GLYD_SLEEP_MEMORY` | stable |
| `--sse-keep-alive-interval SECS` | serve, service | `sse_keep_alive_interval` (model) | `GLYD_SSE_KEEP_ALIVE_INTERVAL` | stable |
| `--status-file FILE` | run, serve |  | `GLYD_STATUS_FILE` | stable |
| `--stop-timeout SECS` | service | `stop_timeout` | `GLYD_STOP_TIMEOUT` | stable |
| `--stream-interval N` | serve, service | `stream_interval` (model) | `GLYD_STREAM_INTERVAL` | stable |
| `--temperature X`, `--temp X` | run, serve, batch, service | `temperature` (model) | `GLYD_TEMPERATURE` | stable |
| `--tls-cert FILE` | serve, service | `tls_cert` | `GLYD_TLS_CERT` | stable |
| `--tls-client-auth MODE` | serve, service | `tls_client_auth` | `GLYD_TLS_CLIENT_AUTH` | stable |
| `--tls-client-ca FILE` | serve, service | `tls_client_ca` | `GLYD_TLS_CLIENT_CA` | stable |
| `--tls-handshakes-per-address N` | serve, service | `tls_handshakes_per_address` | `GLYD_TLS_HANDSHAKES_PER_ADDRESS` | stable |
| `--tls-key FILE` | serve, service | `tls_key` | `GLYD_TLS_KEY` | stable |
| `--tool-strict LEVEL` | serve, batch, service | `tool_strict` (model) | `GLYD_TOOL_STRICT` | stable |
| `--top-k N` | run, serve, batch, service | `top_k` (model) | `GLYD_TOP_K` | stable |
| `--top-p X` | run, serve, batch, service | `top_p` (model) | `GLYD_TOP_P` | stable |
| `--uds PATH` | serve |  | `GLYD_UDS` | stable |
| `--users N` | serve, batch, service, fit, bench | `users` (model) | `GLYD_USERS` | stable |
| `--wait-cap SECS` | serve, service | `wait_cap` (model) | `GLYD_WAIT_CAP` | stable |
| `--waiting-timeout SECS` | serve, service | `waiting_timeout` (model) | `GLYD_WAITING_TIMEOUT` | stable |
| `--watchdog-timeout SECS` | serve, service | `watchdog_timeout` (model) | `GLYD_WATCHDOG_TIMEOUT` | stable |
| `--weights-address URL` | serve |  | `GLYD_WEIGHTS_ADDRESS` | stable |
| `--weights-broker URL` | run, serve, batch |  | `GLYD_WEIGHTS_BROKER` | stable |
| `--write-deadline-max SECS` | serve | `write_deadline_max` | `GLYD_WRITE_DEADLINE_MAX` | stable |
| `--yes` | run, serve, batch, prepare | `yes` | `GLYD_YES` | stable |
| `--chat` | run | | | stable |
| `--cpu-threads N` | run | | | stable |
| `--draft DIR` | run | | | stable |
| `--draft-tokens N` | run | | | stable |
| `--expert-cache GIB` | run | | | stable |
| `--hf-token TOKEN` | run | | | stable |
| `--image FILE` | run | | | stable |
| `--image-pixels N` | run | | | stable |
| `--lossy` | run | | | stable |
| `--max-tokens N` | run | | | stable |
| `--no-draft` | run | | | stable |
| `--no-open` | run | | | stable |
| `--pack MODE|DIR` | run | | | stable |
| `--prompt TEXT` | run | | | stable |
| `--split CUTS` | run | | | stable |
| `--cpu-threads N` | serve | | | stable |
| `--draft DIR` | serve | | | stable |
| `--draft-tokens N` | serve | | | stable |
| `--expert-cache GIB` | serve | | | stable |
| `--hf-token TOKEN` | serve | | | stable |
| `--image-pixels N` | serve | | | stable |
| `--lossy` | serve | | | stable |
| `--no-draft` | serve | | | stable |
| `--pack MODE|DIR` | serve | | | stable |
| `--page DIR` | serve | | | stable |
| `--split CUTS` | serve | | | stable |
| `--with MODEL` | serve | | | stable |
| `--with-port N` | serve | | | stable |
| `--hf-token TOKEN` | pull | | | stable |
| `--pack MODE|DIR` | pull | | | stable |
| `--file MODELFILE` | create | | | stable |
| `--cache-salt S` | kv | | | stable |
| `--messages FILE` | kv | | | stable |
| `--prompt TEXT` | kv | | | stable |
| `--hf-token TOKEN` | service | | | stable |
| `--draft DIR` | fit | | | stable |
| `--expert-cache GIB` | fit | | | stable |
| `--hf-token TOKEN` | fit | | | stable |
| `--lossy` | fit | | | stable |
| `--no-draft` | fit | | | stable |
| `--pack MODE|DIR` | fit | | | stable |
| `--split CUTS` | fit | | | stable |
| `--bundle [FILE]` | doctor | | | stable |
| `--no-logs` | doctor | | | stable |
| `--report` | doctor | | | stable |
| `--short` | doctor | | | stable |
| `--old` | backend | | | stable |
| `--check` | update | | | stable |
| `--download` | update | | | stable |
| `--glyd-code` | update | | | stable |
| `--print` | tray | | | stable |
| `--hf-token TOKEN` | supports | | | stable |
| `--lossy` | supports | | | stable |
| `--chunk N` | preflight | | | stable |
| `--costs` | preflight | | | stable |
| `--draft DIR` | preflight | | | stable |
| `--expert-cache GIB` | preflight | | | stable |
| `--gpu-experts X` | preflight | | | stable |
| `--hf-token TOKEN` | preflight | | | stable |
| `--hit X` | preflight | | | stable |
| `--load` | preflight | | | stable |
| `--lossy` | preflight | | | stable |
| `--new N` | preflight | | | stable |
| `--no-draft` | preflight | | | stable |
| `--no-gpu` | preflight | | | stable |
| `--pack MODE|DIR` | preflight | | | stable |
| `--placement NAME` | preflight | | | stable |
| `--predict` | preflight | | | stable |
| `--prompt N` | preflight | | | stable |
| `--ram-experts X` | preflight | | | stable |
| `--rates FILE` | preflight | | | stable |
| `--split CUTS` | preflight | | | stable |
| `--draft DIR` | prepare | | | stable |
| `--expert-cache GIB` | prepare | | | stable |
| `--hf-token TOKEN` | prepare | | | stable |
| `--lossy` | prepare | | | stable |
| `--no-draft` | prepare | | | stable |
| `--pack MODE|DIR` | prepare | | | stable |
| `--split CUTS` | prepare | | | stable |
| `--chunk N` | costs | | | stable |
| `--gpu-experts X` | costs | | | stable |
| `--hf-token TOKEN` | costs | | | stable |
| `--hit X` | costs | | | stable |
| `--load` | costs | | | stable |
| `--new N` | costs | | | stable |
| `--no-gpu` | costs | | | stable |
| `--placement NAME` | costs | | | stable |
| `--predict` | costs | | | stable |
| `--prompt N` | costs | | | stable |
| `--ram-experts X` | costs | | | stable |
| `--rates FILE` | costs | | | stable |
| `--dir DIR` | rates | | | stable |
| `--mib N` | rates | | | stable |
| `--no-gpu` | rates | | | stable |
| `--reps N` | rates | | | stable |
| `--against URL` | bench | | | stable |
| `--bandwidth-gbs X` | bench | | | stable |
| `--bar` | bench | | | stable |
| `--bits B` | bench | | | stable |
| `--burstiness X` | bench | | | stable |
| `--cc M.m` | bench | | | stable |
| `--compare` | bench | | | stable |
| `--draft DIR` | bench | | | stable |
| `--draft-compare` | bench | | | stable |
| `--engine NAME` | bench | | | stable |
| `--eval SUITE` | bench | | | stable |
| `--expert-cache GIB` | bench | | | stable |
| `--family NAME` | bench | | | stable |
| `--floor X` | bench | | | stable |
| `--good-share X` | bench | | | stable |
| `--gpu-name NAME` | bench | | | stable |
| `--history DIR` | bench | | | stable |
| `--itl-ms X` | bench | | | stable |
| `--kl-max X` | bench | | | stable |
| `--label TEXT` | bench | | | stable |
| `--loads LIST` | bench | | | stable |
| `--max-tokens N` | bench | | | stable |
| `--model NAME` | bench | | | stable |
| `--no-draft` | bench | | | stable |
| `--noise X` | bench | | | stable |
| `--out FILE` | bench | | | stable |
| `--params B` | bench | | | stable |
| `--quality` | bench | | | stable |
| `--quality-ref FILE` | bench | | | stable |
| `--quiet` | bench | | | stable |
| `--rate LIST` | bench | | | stable |
| `--released DATE` | bench | | | stable |
| `--report DIR` | bench | | | stable |
| `--requests N` | bench | | | stable |
| `--runs N` | bench | | | stable |
| `--seed N` | bench | | | stable |
| `--source REPO` | bench | | | stable |
| `--stale-ok` | bench | | | stable |
| `--suite NAME` | bench | | | stable |
| `--synthetic X` | bench | | | stable |
| `--title TEXT` | bench | | | stable |
| `--ttft-ms X` | bench | | | stable |
| `--warmup N` | bench | | | stable |
| `--weights-gib GIB` | bench | | | stable |
| `--z X` | bench | | | stable |
| `--against URL` | batch | | | stable |
| `--api-key-env NAME` | batch | | | stable |
| `--by-prefix` | batch | | | stable |
| `--cpu-threads N` | batch | | | stable |
| `--draft DIR` | batch | | | stable |
| `--draft-tokens N` | batch | | | stable |
| `--errors FILE` | batch | | | stable |
| `--expert-cache GIB` | batch | | | stable |
| `--hf-token TOKEN` | batch | | | stable |
| `--image-pixels N` | batch | | | stable |
| `--in-flight N` | batch | | | stable |
| `--lossy` | batch | | | stable |
| `--no-draft` | batch | | | stable |
| `--pack MODE|DIR` | batch | | | stable |
| `--send-key-over-http` | batch | | | stable |
| `--split CUTS` | batch | | | stable |
| `--tls-ca FILE` | connect | | | stable |
| `--write` | connect | | | stable |
| `--dir FOLDER` | code | | | stable |
| `--remove` | code | | | stable |
| `--web` | code | | | stable |
| `--calibrate` | pack | | | stable |
| `--level LEVEL` | pack | | | stable |
| `--texts FILE` | pack | | | stable |
| `--threads N` | pack | | | stable |

Keys of the config file that are no flag:

| Key | Section | Marking |
| :--- | :--- | :--- |
| `default_model` | global | stable |
| `update_check` | global | stable |
| `level` | model | stable |
| `pin` | model | stable |
| `replicas` | model | stable |
| `load_on_startup` | model | stable |

Variables that are no flag's:

| Variable | Marking |
| :--- | :--- |
| `GLYD_CACHE` | stable |
| `GLYD_BACKEND` | stable |
| `GLYD_BACKENDS` | stable |
| `HF_TOKEN` | stable |
| `GLYD_SERVICE_PORT` | stable |
| `GLYD_NO_UPDATE_CHECK` | stable |
| `GLYD_NO_UPDATE_DOWNLOAD` | stable |
| `GLYD_NO_CRASH_RECORD` | stable |

Options of the file codec (`glyd [OPTIONS] FILE`):

| Option | Marking |
| :--- | :--- |
| `-c`, `--compress` | stable |
| `-1`, `--fast` | stable |
| `-t`, `--turbo` | stable |
| `-9`, `--max` | stable |
| `-L`, `--long` | stable |
| `-D`, `--dense` | stable |
| `-19`, `--ultra` | stable |
| `-C`, `--cold` | stable |
| `-r`, `--records` | stable |
| `-B`, `--base` | stable |
| `-S`, `--shape` | stable |
| `--shape-train` | stable |
| `-P`, `--pack` | stable |
| `-U`, `--unpack` | stable |
| `-d`, `--decompress` | stable |
| `--content` | stable |
| `-m`, `--multi-core` | stable |
| `-s`, `--single-core` | stable |
| `-o`, `--output` | stable |
| `-b`, `--bench` | stable |
| `-v`, `--version` | stable |
| `-h`, `--help` | stable |

## HTTP routes

[The API reference](serve-api.md) has what each takes and answers. Within one contract, the `api` that `/version` says, a field may be added to an answer and none is taken away.
The gRPC services of `--grpc-port` are other projects' own, with their versions.

`glyd serve`:

| Route | Marking |
| :--- | :--- |
| `GET, HEAD /` | stable |
| `POST /abort_request` | stable |
| `POST /api/chat` | stable |
| `POST /api/copy` | stable |
| `POST /api/create` | stable |
| `DELETE /api/delete` | stable |
| `POST /api/embed` | stable |
| `POST /api/embeddings` | stable |
| `POST /api/generate` | stable |
| `GET, HEAD /api/ps` | stable |
| `POST /api/pull` | stable |
| `POST /api/show` | stable |
| `GET, HEAD /api/tags` | stable |
| `GET, HEAD /api/version` | stable |
| `POST /apply-template` | stable |
| `POST /chat_tokenize` | stable |
| `POST /classify` | stable |
| `POST /detokenize` | stable |
| `POST /encode` | stable |
| `GET /get_model_info` | stable |
| `GET /get_server_info` | stable |
| `GET /health` | stable |
| `GET /health_generate` | stable |
| `GET, HEAD /index.html` | stable |
| `POST /inference/v1/generate` | stable |
| `GET /info` | stable |
| `POST /invocations` | stable |
| `GET /is_sleeping` | stable |
| `GET /load` | stable |
| `POST /load_lora_adapter` | stable |
| `GET /memory_status` | stable |
| `GET /metrics` | stable |
| `GET /model_info` | stable |
| `POST /parse_function_call` | stable |
| `GET, POST /ping` | stable |
| `POST /pooling` | stable |
| `GET /props` | stable |
| `GET, HEAD /ready` | stable |
| `POST /release_kv_cache_memory` | stable |
| `POST /release_memory_occupation` | stable |
| `POST /rerank` | stable |
| `POST /reranking` | stable |
| `POST /resume_memory_occupation` | stable |
| `POST /score` | stable |
| `POST /separate_reasoning` | stable |
| `GET /server_info` | stable |
| `POST /sleep` | stable |
| `GET /stats` | stable |
| `POST /tokenize` | stable |
| `GET /tokenizer_info` | stable |
| `POST /unload_lora_adapter` | stable |
| `POST /v1/chat/completions` | stable |
| `POST /v1/chat/completions/render` | stable |
| `POST /v1/classify` | stable |
| `GET /v1/cluster` | experimental |
| `POST /v1/completions` | stable |
| `POST /v1/completions/render` | stable |
| `POST /v1/embeddings` | stable |
| `POST /v1/glyd/capacity/benchmark` | stable |
| `POST /v1/glyd/detokenize` | stable |
| `GET /v1/glyd/info` | stable |
| `GET /v1/glyd/kv/events` | stable |
| `POST /v1/glyd/kv/restore` | stable |
| `POST /v1/glyd/kv/save` | stable |
| `GET /v1/glyd/requests/ID` | stable |
| `POST /v1/glyd/requests/ID/cancel` | stable |
| `POST /v1/glyd/requests/cancel` | stable |
| `POST /v1/glyd/sleep` | stable |
| `GET /v1/glyd/status` | stable |
| `POST /v1/glyd/tokenize` | stable |
| `POST /v1/glyd/wake` | stable |
| `GET /v1/glyd/weights` | stable |
| `GET /v1/glyd/weights/FILE` | stable |
| `GET /v1/health` | stable |
| `POST /v1/load_lora_adapter` | stable |
| `POST /v1/messages` | stable |
| `POST /v1/messages/count_tokens` | stable |
| `POST /v1/messages/render` | stable |
| `GET /v1/models` | stable |
| `GET /v1/models/ID` | stable |
| `POST /v1/rerank` | stable |
| `POST /v1/reranking` | stable |
| `POST /v1/responses` | stable |
| `DELETE, GET /v1/responses/ID` | stable |
| `POST /v1/responses/ID/cancel` | stable |
| `GET /v1/responses/ID/input_items` | stable |
| `POST /v1/responses/render` | stable |
| `POST /v1/score` | stable |
| `POST /v1/unload_lora_adapter` | stable |
| `GET /v2` | stable |
| `POST /v2/embed` | stable |
| `GET /v2/health/live` | stable |
| `GET /v2/health/ready` | stable |
| `GET /v2/models/NAME` | stable |
| `POST /v2/models/NAME/infer` | stable |
| `GET /v2/models/NAME/ready` | stable |
| `POST /v2/rerank` | stable |
| `GET, HEAD /version` | stable |
| `POST /vertex` | stable |
| `POST /vertex_generate` | stable |
| `POST /wake_up` | stable |

`glyd service`, which passes a model's requests on to its server:

| Route | Marking |
| :--- | :--- |
| `GET, HEAD /` | stable |
| `POST /abort_request` | stable |
| `POST /api/copy` | stable |
| `POST /api/create` | stable |
| `DELETE /api/delete` | stable |
| `GET, HEAD /api/ps` | stable |
| `POST /api/pull` | stable |
| `GET, HEAD /api/tags` | stable |
| `GET, HEAD /api/version` | stable |
| `GET, HEAD /chat` | stable |
| `GET /health` | stable |
| `GET /load` | stable |
| `GET /metrics` | stable |
| `GET, POST /ping` | stable |
| `GET, HEAD /ready` | stable |
| `POST /v1/glyd/delete` | stable |
| `GET /v1/glyd/events` | stable |
| `POST /v1/glyd/load` | stable |
| `POST /v1/glyd/pin` | stable |
| `POST /v1/glyd/pull` | stable |
| `GET /v1/glyd/service` | stable |
| `POST /v1/glyd/shutdown` | stable |
| `POST /v1/glyd/sleep` | stable |
| `POST /v1/glyd/unload` | stable |
| `POST /v1/glyd/wake` | stable |
| `GET /v1/models` | stable |
| `GET /v2` | stable |
| `GET /v2/health/live` | stable |
| `GET /v2/health/ready` | stable |
| `GET /version` | stable |

The routes of a managed platform (`/vertex`, `/v2/models/...`) are there where `--platform-routes` turns them on.

## The C interface

[`include/glyd.h`](../include/glyd.h):

| Name | Marking |
| :--- | :--- |
| `GLYD_LEVEL_COLD` | stable |
| `GLYD_LEVEL_DEFAULT` | stable |
| `GLYD_LEVEL_FAST` | stable |
| `GLYD_LEVEL_MAX` | stable |
| `GLYD_LEVEL_MAX_LONG` | stable |
| `GLYD_LEVEL_TURBO` | stable |
| `GLYD_LEVEL_ULTRA` | stable |
| `GlydStore` | stable |
| `glyd_compress` | stable |
| `glyd_compress2` | stable |
| `glyd_compress_fast` | stable |
| `glyd_compress_max` | stable |
| `glyd_compress_max_parallel` | stable |
| `glyd_compress_parallel` | stable |
| `glyd_compress_turbo` | stable |
| `glyd_compress_ultra` | stable |
| `glyd_compress_ultra_parallel` | stable |
| `glyd_compress_with_base` | stable |
| `glyd_decompress` | stable |
| `glyd_decompress2` | stable |
| `glyd_decompress_parallel` | stable |
| `glyd_decompress_with_base` | stable |
| `glyd_decompressed_len` | stable |
| `glyd_free` | stable |
| `glyd_max_compressed_len` | stable |
| `glyd_pack` | stable |
| `glyd_pack_len` | stable |
| `glyd_store_close` | stable |
| `glyd_store_compact` | stable |
| `glyd_store_count` | stable |
| `glyd_store_delete` | stable |
| `glyd_store_flush` | stable |
| `glyd_store_get` | stable |
| `glyd_store_id_of` | stable |
| `glyd_store_open` | stable |
| `glyd_store_put` | stable |
| `glyd_store_rebase` | stable |
| `glyd_store_set_level` | stable |
| `glyd_store_stats` | stable |
| `glyd_store_verify` | stable |
| `glyd_unpack_object` | stable |
| `glyd_version` | stable |

[`include/glyd_engine.h`](../include/glyd_engine.h):

| Name | Marking |
| :--- | :--- |
| `GLYD_ENGINE_ABI_VERSION` | stable |
| `GLYD_ENGINE_CANCELLED` | stable |
| `GLYD_ENGINE_ERROR` | stable |
| `GLYD_ENGINE_EVENT_PROMPT` | stable |
| `GLYD_ENGINE_EVENT_TOKEN` | stable |
| `GLYD_ENGINE_FINISH_CANCELLED` | stable |
| `GLYD_ENGINE_FINISH_LENGTH` | stable |
| `GLYD_ENGINE_FINISH_STOP` | stable |
| `GLYD_ENGINE_INVALID_ARGUMENT` | stable |
| `GLYD_ENGINE_OK` | stable |
| `GLYD_ENGINE_PANIC` | stable |
| `GLYD_ENGINE_STAGES` | stable |
| `GLYD_ENGINE_STAGE_FILES` | stable |
| `GLYD_ENGINE_STAGE_READY` | stable |
| `GLYD_ENGINE_STAGE_WEIGHTS` | stable |
| `GLYD_ENGINE_TOO_SMALL` | stable |
| `glyd_engine_abi_version` | stable |
| `glyd_engine_chat` | stable |
| `glyd_engine_close` | stable |
| `glyd_engine_context` | stable |
| `glyd_engine_detokenize` | stable |
| `glyd_engine_event` | stable |
| `glyd_engine_event_callback` | stable |
| `glyd_engine_generate` | stable |
| `glyd_engine_generate_options` | stable |
| `glyd_engine_generate_options_default` | stable |
| `glyd_engine_generation` | stable |
| `glyd_engine_gpu_bytes` | stable |
| `glyd_engine_last_error` | stable |
| `glyd_engine_load_callback` | stable |
| `glyd_engine_load_progress` | stable |
| `glyd_engine_message` | stable |
| `glyd_engine_model` | stable |
| `glyd_engine_open` | stable |
| `glyd_engine_open_options` | stable |
| `glyd_engine_open_options_default` | stable |
| `glyd_engine_tokenize` | stable |
| `glyd_engine_version` | stable |

## The Rust interface

The module `glyd_engine::library` ([the page](library.md)), and what the root of the crate `glyd` has. The other public modules of both crates are the program's own.

| Name | Marking |
| :--- | :--- |
| `glyd::BaseIndex` | stable |
| `glyd::BaseIndex::new` | stable |
| `glyd::Dict` | stable |
| `glyd::GlydReader` | stable |
| `glyd::GlydWriter` | stable |
| `glyd::ShapeDict` | stable |
| `glyd::base_id` | stable |
| `glyd::compress` | stable |
| `glyd::compress_block_into` | stable |
| `glyd::compress_into` | stable |
| `glyd::compress_into_cold` | stable |
| `glyd::compress_into_fast` | stable |
| `glyd::compress_into_max` | stable |
| `glyd::compress_into_max_dense` | stable |
| `glyd::compress_into_max_long` | stable |
| `glyd::compress_into_turbo` | stable |
| `glyd::compress_into_ultra` | stable |
| `glyd::compress_max_stream` | stable |
| `glyd::compress_max_to` | stable |
| `glyd::compress_pack` | stable |
| `glyd::compress_parallel` | stable |
| `glyd::compress_parallel_into` | stable |
| `glyd::compress_parallel_into_cold` | stable |
| `glyd::compress_parallel_into_fast` | stable |
| `glyd::compress_parallel_into_max` | stable |
| `glyd::compress_parallel_into_max_long` | stable |
| `glyd::compress_parallel_into_turbo` | stable |
| `glyd::compress_parallel_into_ultra` | stable |
| `glyd::compress_records_into_cold` | stable |
| `glyd::compress_records_into_max` | stable |
| `glyd::compress_records_into_max_dense` | stable |
| `glyd::compress_records_into_max_long` | stable |
| `glyd::compress_records_into_ultra` | stable |
| `glyd::compress_records_with` | stable |
| `glyd::compress_stream` | stable |
| `glyd::compress_with_base` | stable |
| `glyd::compress_with_base_anchored` | stable |
| `glyd::compress_with_base_index` | stable |
| `glyd::compress_with_base_plain` | stable |
| `glyd::compress_with_dict` | stable |
| `glyd::compress_with_dict_ultra` | stable |
| `glyd::compute_checksum` | stable |
| `glyd::decompress` | stable |
| `glyd::decompress_content` | stable |
| `glyd::decompress_content_with_base` | stable |
| `glyd::decompress_into` | stable |
| `glyd::decompress_into_raw` | stable |
| `glyd::decompress_pack` | stable |
| `glyd::decompress_pack_object` | stable |
| `glyd::decompress_parallel` | stable |
| `glyd::decompress_parallel_into` | stable |
| `glyd::decompress_parallel_into_raw` | stable |
| `glyd::decompress_stream` | stable |
| `glyd::decompress_stream_with_base` | stable |
| `glyd::decompress_with_base` | stable |
| `glyd::decompress_with_dict` | stable |
| `glyd::decompress_with_dict_into` | stable |
| `glyd::decompressed_len` | stable |
| `glyd::dict_id` | stable |
| `glyd::is_pack` | stable |
| `glyd::needs_base` | stable |
| `glyd::pack_len` | stable |
| `glyd::set_threads` | stable |
| `glyd_engine::library::ABI_VERSION` | stable |
| `glyd_engine::library::ChatMessage` | stable |
| `glyd_engine::library::ChatMessage.content` | stable |
| `glyd_engine::library::ChatMessage.role` | stable |
| `glyd_engine::library::Error` | stable |
| `glyd_engine::library::Error.kind` | stable |
| `glyd_engine::library::Error.message` | stable |
| `glyd_engine::library::ErrorKind` | stable |
| `glyd_engine::library::ErrorKind::Cancelled` | stable |
| `glyd_engine::library::ErrorKind::Failed` | stable |
| `glyd_engine::library::ErrorKind::InvalidArgument` | stable |
| `glyd_engine::library::Event` | stable |
| `glyd_engine::library::Event::Prompt` | stable |
| `glyd_engine::library::Event::Token` | stable |
| `glyd_engine::library::Finish` | stable |
| `glyd_engine::library::Finish::Cancelled` | stable |
| `glyd_engine::library::Finish::Length` | stable |
| `glyd_engine::library::Finish::Stop` | stable |
| `glyd_engine::library::GenerateOptions` | stable |
| `glyd_engine::library::GenerateOptions.max_tokens` | stable |
| `glyd_engine::library::GenerateOptions.min_p` | stable |
| `glyd_engine::library::GenerateOptions.seed` | stable |
| `glyd_engine::library::GenerateOptions.temperature` | stable |
| `glyd_engine::library::GenerateOptions.thinking` | stable |
| `glyd_engine::library::GenerateOptions.top_k` | stable |
| `glyd_engine::library::GenerateOptions.top_p` | stable |
| `glyd_engine::library::Generation` | stable |
| `glyd_engine::library::Generation.completion_tokens` | stable |
| `glyd_engine::library::Generation.finish` | stable |
| `glyd_engine::library::Generation.prompt_tokens` | stable |
| `glyd_engine::library::LoadProgress` | stable |
| `glyd_engine::library::LoadProgress.bytes_done` | stable |
| `glyd_engine::library::LoadProgress.bytes_total` | stable |
| `glyd_engine::library::LoadProgress.stage` | stable |
| `glyd_engine::library::LoadStage` | stable |
| `glyd_engine::library::LoadStage::COUNT` | stable |
| `glyd_engine::library::LoadStage::Files` | stable |
| `glyd_engine::library::LoadStage::Ready` | stable |
| `glyd_engine::library::LoadStage::Weights` | stable |
| `glyd_engine::library::LoadStage::index` | stable |
| `glyd_engine::library::LoadStage::name` | stable |
| `glyd_engine::library::Model` | stable |
| `glyd_engine::library::Model::context` | stable |
| `glyd_engine::library::Model::detokenize` | stable |
| `glyd_engine::library::Model::generate` | stable |
| `glyd_engine::library::Model::open` | stable |
| `glyd_engine::library::Model::tokenize` | stable |
| `glyd_engine::library::OpenOptions` | stable |
| `glyd_engine::library::OpenOptions.context` | stable |
| `glyd_engine::library::OpenOptions.device` | stable |
| `glyd_engine::library::OpenOptions.level` | stable |
| `glyd_engine::library::Prompt` | stable |
| `glyd_engine::library::Prompt::Chat` | stable |
| `glyd_engine::library::Prompt::Text` | stable |
| `glyd_engine::library::Prompt::Tokens` | stable |
| `glyd_engine::library::gpu_bytes` | stable |
| `glyd_engine::library::version` | stable |

## Formats

- **Files** (`glyd FILE`): every release decodes what every earlier one wrote ([the formats](codec/spec.md)).
- **Packs** (a model saved at a level): `glyd-v1` to `glyd-v7` are read, and CI holds the tensors of one of each to the SHA-256 recorded with it
  (`tests/data/packs`). The engine runs a model from `glyd-v7`, `glyd-hbg/1` and `glyd-x/1`. It does not run a folder in `glyd-v1` to `glyd-v6`: pack the
  model again from its release. The copies in Glyd's own cache are made again by themselves.
- **KV files** (`glyd kv save`): `GLYDKV`, a version, a header and a SHA-256 ([the layout](serve-api.md#a-conversations-kv-blocks-in-a-file)). One version so far.
- An older release need not read what a newer one writes.

| Read by this release | Marking |
| :--- | :--- |
| KV: `GLYDKV version 1` | stable |
| file: `GLYDBASE` | stable |
| file: `GLYDCOLD` | stable |
| file: `GLYDDEF2` | stable |
| file: `GLYDDEF3` | stable |
| file: `GLYDDEFL` | stable |
| file: `GLYDDICT` | stable |
| file: `GLYDGZIP` | stable |
| file: `GLYDJPEG` | stable |
| file: `GLYDPACK` | stable |
| file: `GLYDREC1` | stable |
| file: `GLYDRECS` | stable |
| file: `GLYDSHP1` | stable |
| file: `v6` | stable |
| file: `v7` | stable |
| file: `v8` | stable |
| file: `v9` | stable |
| pack: `glyd-hbg/1` | stable |
| pack: `glyd-v1` | stable |
| pack: `glyd-v2` | stable |
| pack: `glyd-v3` | stable |
| pack: `glyd-v4` | stable |
| pack: `glyd-v5` | stable |
| pack: `glyd-v6` | stable |
| pack: `glyd-v7` | stable |
| pack: `glyd-x/1` | stable |
