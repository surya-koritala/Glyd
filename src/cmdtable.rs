//! The commands of `glyd` that are about models, and the flags they share, as one table: `glyd --help`'s command list, `glyd help COMMAND`, the man page (`glyd man`,
//! docs/glyd.1) and the refusal of a flag a command does not take are all made from it. The engine (glyd-engine/src/entry.rs) includes this file by its path, so the program
//! that has the engine linked and the one that has not say the same. It has no dependencies.

/// Where the config file (docs/config.md) may set a flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Not in the file: the command line and the environment alone.
    None,
    /// In the file's `[global]` section.
    Global,
    /// In `[global]`, and in a model's own section, which goes over it for that model.
    Model,
}

/// A flag that more than one command takes, with what it means everywhere it is taken.
pub struct Flag {
    pub name: &'static str,
    /// The value it takes, empty for a switch.
    pub value: &'static str,
    pub text: &'static str,
    /// The other names the same flag is taken by (`--ctx` for `--context`).
    pub also: &'static [&'static str],
    /// Whether the config file may set it, and where.
    pub scope: Scope,
    /// What holds where nothing sets it, in words (for `glyd config show` and the file's page).
    pub default: &'static str,
    /// A flag of development builds and of scripts: taken, and listed apart in the help and the man page (no completion offers it).
    pub dev: bool,
}

impl Flag {
    const fn new(name: &'static str, value: &'static str, text: &'static str) -> Flag {
        Flag { name, value, text, also: &[], scope: Scope::None, default: "", dev: false }
    }

    /// A flag of development builds and scripts (`dev`).
    const fn dev(self) -> Flag {
        Flag { dev: true, ..self }
    }

    /// Whether the flag is `name`, under its name or another it is taken by.
    pub fn is(&self, name: &str) -> bool {
        self.name == name || self.also.contains(&name)
    }

    const fn also(self, also: &'static [&'static str]) -> Flag {
        Flag { also, ..self }
    }

    /// In the file's `[global]` section; `default`: what holds where nothing sets it.
    const fn global(self, default: &'static str) -> Flag {
        Flag { scope: Scope::Global, default, ..self }
    }

    /// In `[global]` and in a model's section.
    const fn model(self, default: &'static str) -> Flag {
        Flag { scope: Scope::Model, default, ..self }
    }

    /// The flag's environment variable, by the one rule: `GLYD_` and the name in capitals, `_` for `-` (`--keep-alive`: `GLYD_KEEP_ALIVE`).
    pub fn env(&self) -> String {
        format!("GLYD_{}", self.name.to_ascii_uppercase().replace('-', "_"))
    }

    /// The flag's key in the config file, by the one rule: the name with `_` for `-` (`--keep-alive`: `keep_alive`).
    pub fn key(&self) -> String {
        self.name.replace('-', "_")
    }

    /// What kind of value it takes, from the word that stands for its value.
    pub fn kind(&self) -> Kind {
        match self.value {
            "" => Kind::Switch,
            "N" | "SECS" => Kind::Integer,
            "X" | "GIB" => Kind::Number,
            "JSON" => Kind::Object,
            "LIST" => Kind::List,
            "TIME" => Kind::Time,
            "FILE" => Kind::File,
            _ => Kind::Text,
        }
    }
}

/// The kinds of value a flag takes (`Flag::kind`): what the config file's key may hold, and how the schema says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// No value: true or false in the file.
    Switch,
    Integer,
    Number,
    /// A JSON object: a table in the file (or its JSON text as a string).
    Object,
    /// Items between commas: a string, or a list of strings or integers in the file.
    List,
    /// A time (`90s`, `5m`, `never`): a string, or a number of seconds in the file.
    Time,
    /// A file's path: in the file, one that is not absolute is from the config file's own directory.
    File,
    Text,
}

/// A key of a model's section of the config file that is no flag: what it holds, and what it says.
pub struct ModelKey {
    pub name: &'static str,
    pub kind: Kind,
    pub text: &'static str,
}

/// The keys of a model's section besides the flags whose scope is `Scope::Model`.
pub const MODEL_KEYS: &[ModelKey] = &[
    ModelKey {
        name: "level",
        kind: Kind::Text,
        text: "the level the model is served at where its name gives none: penguin, kestrel, linnet, wren or hummingbird",
    },
    ModelKey {
        name: "pin",
        kind: Kind::Switch,
        text: "the service keeps the model once it is loaded: it is not unloaded when idle, nor to make room for another (glyd stop still unloads it)",
    },
    ModelKey {
        name: "load_on_startup",
        kind: Kind::Switch,
        text: "the service loads the model when it starts, not at the first request that names it (llama.cpp's preset key); with pin it stays",
    },
];

/// The keys of `[global]` besides the flags whose scope allows one: no flag takes them, and what reads each says so in its own words.
pub const GLOBAL_KEYS: &[ModelKey] = &[ModelKey {
    name: "update_check",
    kind: Kind::Switch,
    text: "false stops glyd run and glyd serve from looking for a newer release when they start (at most once a day, one line where one is out; GLYD_NO_UPDATE_CHECK=1 stops it too, and it is never made offline or where CI is set)",
}];

/// One command.
pub struct Cmd {
    pub name: &'static str,
    /// The words after the name, as a synopsis (`MODEL[:LEVEL]`).
    pub args: &'static str,
    pub summary: &'static str,
    /// What it says that the summary does not.
    pub detail: &'static str,
    /// The shared flags it takes (names in `FLAGS`).
    pub flags: &'static [&'static str],
    /// Its own flags, which `FLAGS` does not have (the config file and the environment set none of them), each said as this command reads it. A flag that is
    /// neither here nor in `flags` is refused (`refuse_flag`).
    pub own: &'static [Flag],
}

impl Cmd {
    /// Every flag the command takes: the shared ones it names, then its own.
    pub fn all_flags(&self) -> impl Iterator<Item = &'static Flag> {
        let (shared, own) = (self.flags, self.own);
        shared.iter().filter_map(|n| flag(n)).chain(own.iter())
    }

    /// Whether the command takes the flag `name` (under any of the flag's names).
    pub fn takes(&self, name: &str) -> bool {
        self.all_flags().any(|f| f.is(name))
    }
}

pub const FLAGS: &[Flag] = &[
    Flag::new("context", "N", "the context window in tokens").also(&["ctx"]).model("what fits the GPU's memory"),
    Flag::new("users", "N", "how many users the server holds at once").model("4"),
    Flag::new("devices", "LIST", "the GPUs to use, as the driver numbers them (0,1)").global("the GPU with the most free memory"),
    Flag::new(
        "device",
        "WHERE",
        "where the model runs: gpu, or cpu (the CPU backend: the release's weights as stored, correct and slow); not given, a GPU where one is found, else the CPU",
    ),
    Flag::new("machine", "NAME|FILE", "plan for another computer: a preset (rtx4080s, h100, ...) or a JSON file, not the one this runs on"),
    Flag::new("json", "", "the answer as JSON on the standard output, for a program to read"),
    Flag::new("port", "N", "the port (a port in use is an error, not a move, where it is the service's)").global("8000 for glyd serve, 11434 for glyd service"),
    Flag::new("host", "ADDRESS", "the address to listen on (127.0.0.1 unless said; another address opens it to the network)").global("127.0.0.1"),
    Flag::new("all", "", "everything, not only what is downloaded or loaded"),
    Flag::new("license", "", "each model's license as its Hugging Face model card states it"),
    Flag::new("keep-alive", "TIME", "how long an idle model stays loaded: 90s, 5m, 2h, 0, never").model("5m"),
    Flag::new("max-loaded", "N", "how many models the service holds at once").global("16 where the GPU's memory can be read, else 2"),
    Flag::new(
        "models-memory-margin",
        "N",
        "the MiB of the GPU's memory a load leaves free beside its model: idle models are unloaded until a model's footprint fits with it (llama.cpp's flag)",
    )
    .global("768"),
    Flag::new(
        "stop-timeout",
        "SECS",
        "how long an unloaded model's program is given to end on its own (it drains) before it is killed (llama.cpp's router's); 0: killed at once",
    )
    .global("0"),
    Flag::new(
        "no-models-autoload",
        "",
        "a request does not load its model: one for a model that is not loaded is refused 400, unless its ?autoload=true says to (llama.cpp's flag); POST /v1/glyd/load loads",
    )
    .global("off: a request loads its model"),
    Flag::new(
        "max-queue",
        "N",
        "the most requests that wait for their model, to be loaded or for room (Ollama's OLLAMA_MAX_QUEUE): the next is answered 503 at once",
    )
    .global("none (Ollama's is 512)"),
    Flag::new(
        "busy-timeout",
        "SECS",
        "a model busy with one request this long is ended, its requests' answers cut, and loaded again by the next request (LocalAI's watchdog); 0: never",
    )
    .global("0 (never)"),
    Flag::new("config", "FILE", "the config file to read in place of the default one (docs/config.md); none reads no file"),
    Flag::new("chat-template", "FILE", "a chat template file (Jinja) in place of the model's own, or for a model that has none")
        .also(&["chat-template-file"])
        .model("the model's own template"),
    Flag::new(
        "chat-template-kwargs",
        "JSON",
        "default arguments for the chat template, a JSON object ({\"enable_thinking\": false}); a request's chat_template_kwargs go over them key by key",
    )
    .also(&["default-chat-template-kwargs"])
    .model("none"),
    Flag::new(
        "reasoning-effort-map",
        "JSON",
        "what the template is given for a request's reasoning_effort, a JSON object: an effort in its place ({\"xhigh\": \"high\"}) or template arguments ({\"low\": {\"enable_thinking\": false}})",
    )
    .model("none"),
    Flag::new("no-think", "", "thinking off unless a request turns it on (the default argument enable_thinking false)").model("the template's own default"),
    Flag::new("reasoning-budget", "N", "the most tokens a reply's thinking may be where the request names no budget: 0 for no thinking, -1 for no bound").model("-1 (no bound)"),
    Flag::new(
        "reasoning-budget-message",
        "TEXT",
        "a text put in before the mark that closes the thinking where a budget ends it (llama.cpp's flag): the model reads it as its own words, as \"Let me answer now.\"",
    )
    .model("none"),
    Flag::new(
        "tool-strict",
        "LEVEL",
        "how strictly a grammar holds tool calls to their tools' schemas: off, forced (the calls tool_choice forces; others where a tool says strict), function (forced calls so, and every other call's markup and function, its arguments free but a strict tool's) or all (every call, but where every tool says strict false)",
    )
    .model("forced"),
    Flag::new("temperature", "X", "the default sampling temperature of a request that names none").also(&["temp"]).model("the model's generation_config.json, else 1"),
    Flag::new("top-p", "X", "the default top_p of a request that names none").model("the model's generation_config.json, else 1"),
    Flag::new("top-k", "N", "the default top_k of a request that names none (0: no cut)").model("the model's generation_config.json, else 0"),
    Flag::new("min-p", "X", "the default min_p of a request that names none").model("0"),
    Flag::new("repetition-penalty", "X", "the default repetition_penalty of a request that names none").model("the model's generation_config.json, else 1"),
    Flag::new("presence-penalty", "X", "the default presence_penalty of a request that names none").model("0"),
    Flag::new("frequency-penalty", "X", "the default frequency_penalty of a request that names none").model("0"),
    Flag::new(
        "samplers",
        "LIST",
        "the order the samplers run in for a request that names none: top_n_sigma, top_k, temperature, typical_p, top_p, min_p, xtc, adaptive_p (a sampler left out does not run), llama.cpp's letters (edskypmxta), or a preset: glyd (the default) or llama.cpp (llama.cpp's default order, the temperature last)",
    )
    .also(&["sampling-seq", "sampler-seq"])
    .model("top_n_sigma,top_k,temperature,typical_p,top_p,min_p,xtc (the preset glyd)"),
    Flag::new(
        "max-logprobs",
        "N",
        "the most likeliest tokens a request's log-probabilities may list at a place (top_logprobs, a completion's logprobs, prompt_logprobs; vLLM's flag): past 64 a step reads the model's whole row; -1, the whole vocabulary, is not served",
    )
    .model("20"),
    Flag::new(
        "return-tokens-as-token-ids",
        "",
        "every log-probability answer names its tokens token_id:N where a request does not say (vLLM's flag): a token that is a piece of a character is had back from its id",
    )
    .model("off"),
    Flag::new(
        "stream-interval",
        "N",
        "the tokens a streamed reply's delta carries where its request names no stream_interval (vLLM's flag): the first token's at once, then one delta for each N",
    )
    .model("1"),
    Flag::new(
        "enable-force-include-usage",
        "",
        "every streamed reply has the usage, in its last chunk and in each chunk, as if its request said stream_options with include_usage and continuous_usage_stats (vLLM's flag)",
    )
    .model("off"),
    Flag::new(
        "sse-keep-alive-interval",
        "SECS",
        "the seconds of a chat or completions stream's silence after which an SSE comment (: waiting) goes out, while it waits, its prompt is read or between tokens (vLLM's flag); 0: none",
    )
    .model("1"),
    Flag::new(
        "fingerprint-mode",
        "MODE",
        "what a reply's system_fingerprint is (vLLM's flag): full or hash (the fingerprint of the build, the model and the settings), custom (--fingerprint-value), none (null)",
    )
    .model("full"),
    Flag::new("fingerprint-value", "TEXT", "the system_fingerprint of every reply, with --fingerprint-mode custom (vLLM's flag)").model("none"),
    Flag::new(
        "allowed-media-domains",
        "LIST",
        "the hosts an image URL in a request may name, each hop of its redirects too (vLLM's flag); a data: URL is any request's",
    )
    .model("none: any public host"),
    Flag::new(
        "media-allow-private-urls",
        "",
        "fetch image URLs whose host is this computer or its network (llama.cpp's flag): any client of the API then reaches them through the server",
    )
    .model("off: only public addresses are fetched"),
    Flag::new("limit-mm-per-prompt", "JSON", "the most images a prompt may carry, as vLLM's flag gives it: {\"image\": 4}").model("{\"image\": 16}"),
    Flag::new("image-fetch-timeout", "SECS", "the most seconds an image URL's fetch may take, its redirects with it").model("30"),
    Flag::new("max-image-fetch-size", "N", "the most bytes an image may be, fetched or in a data: URL (TGI's flag)").model("67108864 (64 MiB)"),
    Flag::new(
        "max-in-flight",
        "N",
        "the most requests for the engine in flight at once, waiting or running (each holds a thread while its reply is made): the next is answered 503 with Retry-After",
    )
    .model("8192"),
    Flag::new(
        "max-concurrent-requests",
        "N",
        "the most requests for a reply in flight at once (TGI's flag): the next is answered 429 at once, `Model is overloaded`, and never waits",
    )
    .model("none (TGI's is 128)"),
    Flag::new(
        "max-queued-requests",
        "N",
        "the most sequences waiting for their turn (SGLang's flag): a request for a reply that finds that many waiting is answered 503, `The request queue is full.`",
    )
    .model("none"),
    Flag::new(
        "max-queued-tokens",
        "N",
        "the most prompt tokens waiting to run before their first tokens (vLLM's flag, a bound of the time to a first token): a request for a reply that finds that many is answered 503",
    )
    .also(&["max-num-queued-tokens"])
    .model("none"),
    Flag::new(
        "waiting-timeout",
        "SECS",
        "a sequence that has waited this long for its turn and not run is ended 503, `Request waiting timeout reached.` (SGLang's SGLANG_REQ_WAITING_TIMEOUT); 0: none",
    )
    .model("0 (none)"),
    Flag::new(
        "running-timeout",
        "SECS",
        "a sequence that has run this long since it was first let in is ended 503, `Request running timeout reached.` (SGLang's SGLANG_REQ_RUNNING_TIMEOUT); 0: none",
    )
    .model("0 (none)"),
    Flag::new(
        "max-num-active-seqs",
        "N",
        "the most sequences let in to run at once, below --users, which sizes the step (vLLM's flag): the others wait their turn",
    )
    .model("--users"),
    Flag::new(
        "long-prefill-token-threshold",
        "N",
        "the most tokens of one prompt in a step where another sequence is there to wait on it, none where it is alone (vLLM's flag); 0: none",
    )
    .model("0 (none)"),
    Flag::new(
        "prefill-schedule-interval",
        "N",
        "prompts run in one round of every N while a sequence decodes, the rounds between decode alone (vLLM's flag): a steadier time between tokens, a later first token",
    )
    .model("1 (every round)"),
    Flag::new(
        "batch-wait-timeout-ms",
        "N",
        "new requests are let in to run once as many wait as there are places, or once the first has waited this many milliseconds (TensorRT-LLM's flag); 0: none",
    )
    .model("0 (none)"),
    Flag::new(
        "scheduling-policy",
        "POLICY",
        "the order the requests are served in (vLLM's flag): fcfs, as they come; priority, by each request's `priority` (the lower number first), then as they come, the least preferred running request giving its room back first",
    )
    .model("fcfs"),
    Flag::new(
        "first-token-target",
        "X",
        "a time to the first token in seconds: the prompt tokens waiting are bounded by what this model's prompts run in that time here (the rate its plan's runs measured on this GPU, then the server's own), with --max-queued-tokens the lower; past it 503",
    )
    .model("none"),
    Flag::new(
        "kv-free-floor",
        "X",
        "a share of the KV cache, 0 to 1: while requests wait and less than it is free, a new request for a reply is answered 503 with Retry-After",
    )
    .model("none"),
    Flag::new(
        "wait-cap",
        "SECS",
        "a request that has waited this long is let in next, before every request that has not, whatever its priority, its key or the order (TensorRT-LLM's waiting_queue_max_wait_s)",
    )
    .model("none"),
    Flag::new(
        "priority-scheduling-preemption-threshold",
        "N",
        "with --scheduling-policy priority, a request that finds no place has the least preferred running one sent back for it (to go on later, its stream whole) where its priority is lower by more than N (SGLang's flag)",
    )
    .model("none (only for room)"),
    Flag::new(
        "admission-order",
        "ORDER",
        "the order within a priority, over the first 64 waiting requests: fcfs, as they come; lpm, the most prompt tokens found in the KV cache first; shortest-prefill-first, the fewest prompt tokens not found there first (SGLang's policies)",
    )
    .model("fcfs"),
    Flag::new(
        "admission-aging",
        "SECS",
        "with an --admission-order other than fcfs, a request that has waited this long goes before the ones the order put ahead of it",
    )
    .model("10"),
    Flag::new(
        "key-policy",
        "JSON",
        "rules of the API keys, each named by 16 or more hex digits of its SHA-256 (printf %s KEY | sha256sum), * the rest: {\"sha256:HEX\": {\"weight\": 2, \"priority\": [0, 10]}}; given, each priority's turns are shared among the keys by deficit round robin",
    )
    .model("none"),
    Flag::new(
        "long-prefill-token-threshold-adaptive",
        "",
        "with --long-prefill-token-threshold, the bound is at least an equal share of the step's prompt tokens among the sequences there, so that long prompts read together move on together (vLLM's flag)",
    )
    .model("off"),
    Flag::new(
        "max-long-partial-prefills",
        "N",
        "the most prompts longer than --long-prefill-token-threshold read in one step: a shorter one goes beside them, the next long one waits (vLLM's flag)",
    )
    .model("none"),
    Flag::new(
        "responses-store",
        "N",
        "the most finished responses the Responses API keeps in memory for previous_response_id and GET /v1/responses/ID, the one used longest ago going first; 0: none",
    )
    .model("1024"),
    Flag::new("responses-store-bytes", "N", "the most bytes of text the kept responses hold, the one used longest ago going first").model("268435456 (256 MiB)"),
    Flag::new("responses-store-ttl", "TIME", "how long a kept response stays once it is not used: 90s, 30m, 2h, never").model("30m"),
    Flag::new("max-body-bytes", "N", "the most bytes a request's body may be, as it comes and once inflated (TGI's --payload-limit): past it 413")
        .also(&["payload-limit"])
        .model("16777216 (16 MiB)"),
    Flag::new("allowed-origins", "LIST", "the pages whose scripts may call the API (CORS answers for exactly these origins)").global("none"),
    Flag::new("allowed-hosts", "LIST", "names the Host header may be, beside this computer's own").global("none"),
    Flag::new("insecure-no-auth", "", "serve an address that is not this computer's own with no API key").global("off"),
    Flag::new(
        "allow-pull",
        "",
        "the service fetches a model from the Hub when a request that carries the account's secret asks (POST /api/pull): a Hub model by name, never a path",
    )
    .global("off"),
    Flag::new(
        "allow-remote-manage",
        "",
        "the service takes a request that pulls, deletes, loads or unloads a model, or stops it, from an address that is not this computer's own (it still carries the account's secret)",
    )
    .global("off"),
    Flag::new(
        "allow-unsigned-local",
        "",
        "the service takes Ollama's own requests that pull, delete, create or copy a model (an unmodified Ollama client's) from this computer's own address without the account's secret, as Ollama does; from another address they carry it still",
    )
    .global("off"),
    Flag::new("api-key", "KEY", "the API key that guards /v1 (give it as GLYD_API_KEY in the environment: a flag shows in ps)"),
    Flag::new("ollama-port", "N", "also listen on this port, where it is free (Ollama's own is 11434)").global("none"),
    Flag::new("drain-timeout", "SECS", "how long a SIGTERM waits for the requests in flight").global("30"),
    Flag::new(
        "access-log",
        "",
        "a line on the standard error for each request answered: where it came from, its method and path (no query, header or body), its status, its time and its id",
    )
    .global("off"),
    Flag::new("status-file", "FILE", "a file the start writes its state to: ready, or the reason of a refusal"),
    Flag::new("host-memory", "GIB", "the computer's memory a mixture of experts may use for its experts").global("what the plan finds free"),
    Flag::new(
        "host-margin",
        "GIB",
        "the computer's memory a plan keeps free for the system and other programs when it holds weights there; more on a computer that runs other things",
    )
    .global("6 GiB, or a tenth of the computer's memory where that is more, at most 16 GiB"),
    Flag::new(
        "exact-replies",
        "",
        "a request's reply is the same bits whether it runs alone, beside other requests or goes on from what the cache kept; slower prompts, and a model it is not held for is refused at the start (docs/serve-api.md)",
    )
    .model("off"),
    Flag::new(
        "lora",
        "NAME=PATH",
        "a LoRA adapter served beside the model: a PEFT adapter's directory or its Hub id; a request whose model is NAME runs with it (once for each adapter)",
    ),
    Flag::new(
        "load-mode",
        "MODE",
        "how the weights are read and held: auto, mmap (through the page cache), lock (the weights kept in the computer's memory locked there) or direct (the GPU's weights read past the page cache). llama.cpp's spellings are taken too: mlock and mmap+mlock as lock, dio as direct",
    )
    .model("auto: the GPU's weights read past the page cache where the plan keeps weights in the computer's memory"),
    Flag::new(
        "kv-host-memory",
        "GIB",
        "the computer's memory that keeps the KV blocks of finished conversations when they leave the GPU, copied back when a conversation comes back (0: off)",
    )
    .model("8 GiB, within what the computer has free after the experts' memory"),
    Flag::new("yes", "", "take the steps a level that does not load as asked needs, without asking").global("off"),
    Flag::new(
        "offline",
        "",
        "ask nothing of the network: a model that is on this computer runs, one that is not is refused with what to copy where (HF_HUB_OFFLINE=1 says the same)",
    )
    .global("off"),
];

// The flags that are a few commands' own (`Cmd::own`), said once here.
const LOSSY: Flag = Flag::new("lossy", "", "the kestrel level, as MODEL:kestrel names it");
const PACK: Flag =
    Flag::new("pack", "MODE|DIR", "the hummingbird level's pack of codes: a mode of the model's published packs (fast, best, precise) or a pack's directory");
const SPLIT: Flag =
    Flag::new("split", "CUTS", "the layers a model is cut at to run over several GPUs, --devices naming the GPU of each part (docs/guide/src/multi-gpu.md)");
const DRAFT: Flag = Flag::new("draft", "DIR", "a draft model's directory for speculative decoding, in place of the one found beside the model");
const DRAFT_TOKENS: Flag = Flag::new("draft-tokens", "N", "the tokens the draft model proposes a round (8)");
const NO_DRAFT: Flag = Flag::new("no-draft", "", "no speculative decoding where the model has a draft model");
const EXPERT_CACHE: Flag =
    Flag::new("expert-cache", "GIB", "the GPU's memory given to the cache of a mixture of experts' experts that the computer's memory holds");
const CPU_THREADS: Flag = Flag::new("cpu-threads", "N", "the threads that compute the experts the computer's memory holds (its cores less two)");
const IMAGE_PIXELS: Flag = Flag::new("image-pixels", "N", "the most pixels an image is resized to, for a model that reads images");
const HF_TOKEN: Flag = Flag::new(
    "hf-token",
    "TOKEN",
    "a Hugging Face token for this command (HF_TOKEN in the environment, or glyd login, keeps it out of ps and the shell's history)",
);
const OFFLOAD_MODE: Flag = Flag::new("offload-mode", "MODE", "how a miss of the expert cache is served: copy, cpu, split or auto").dev();
const OFFLOAD_WINDOW: Flag = Flag::new("offload-window", "N", "the calls within which a second miss of an expert is worth a place in the cache (16)").dev();
const OFFLOAD_PROMOTE: Flag = Flag::new("offload-promote", "N", "the places a call starts copying in behind it at most (4)").dev();
const CPU_PIN: Flag = Flag::new("cpu-pin", "", "each thread of --cpu-threads on a core of its own").dev();
const DEVICE_PLAN: Flag = Flag::new("device-plan", "", "the expert cache's plan made on the GPU").dev();
const NO_GPU: Flag = Flag::new("no-gpu", "", "the GPU is not asked anything: from the files alone, where the GPU is busy or absent");
// (`costs`, and `preflight --costs`: the workload the profile is made for, and the prediction's inputs)
const COST_PROMPT: Flag = Flag::new("prompt", "N", "the prompt's tokens of the workload (1,024)");
const COST_NEW: Flag = Flag::new("new", "N", "the tokens of the reply (256)");
const COST_CHUNK: Flag = Flag::new("chunk", "N", "the prompt's tokens read in one step (2,048)");
const COST_LOAD: Flag = Flag::new("load", "", "the model loaded from its directory: the engine's own allocation beside the profile");
const COST_PREDICT: Flag =
    Flag::new("predict", "", "the decode speed predicted from this computer's tiers (as glyd rates measures them: briefly here, where --rates names no file)");
const COST_RATES: Flag = Flag::new("rates", "FILE", "the tiers to predict with, as glyd rates writes them");
const COST_PLACEMENT: Flag =
    Flag::new("placement", "NAME", "where the prediction puts the weights (docs/cost-profile.md): vram, experts_ram_cpu, experts_ssd_cpu, ...");
const COST_GPU_EXPERTS: Flag = Flag::new("gpu-experts", "X", "the share of the experts the GPU's cache has places for (1)");
const COST_HIT: Flag = Flag::new("hit", "X", "the share of a token's expert reads the cache has (that of --gpu-experts)");
const COST_RAM_EXPERTS: Flag = Flag::new("ram-experts", "X", "the share of the experts the computer's memory holds, the rest on the disk (1)");

pub const CMDS: &[Cmd] = &[
    Cmd {
        name: "run",
        args: "MODEL[:LEVEL]",
        summary: "chat with a model in the terminal and at one URL",
        detail: "MODEL is a short name (granite4.2, qwen3.8:27b), a Hub id (ORG/NAME), a directory or a GGUF file. LEVEL is penguin (lossless), kestrel, linnet, wren or hummingbird; with none, the first that loads on this computer, \
                 said in a line where it is a lossy one. \
                 --prompt TEXT answers once and exits: within 2,048 tokens (--max-tokens N), of which the thinking of a model that thinks takes at most half \
                 (--reasoning-budget N: that many, -1 no bound; --no-think: none). Where the service is running the chat goes through it.",
        flags: &["context", "device", "devices", "port", "host", "load-mode", "host-margin", "host-memory", "exact-replies", "offline", "no-think", "reasoning-budget", "chat-template", "temperature", "top-p", "top-k", "min-p", "repetition-penalty", "presence-penalty", "frequency-penalty", "samplers", "yes", "status-file"],
        own: &[
            Flag::new("prompt", "TEXT", "answer TEXT once and exit (-p TEXT is the same); with none, a prompt piped in is answered once"),
            Flag::new("max-tokens", "N", "the most tokens of that answer (2,048, and never more than the context has left after the prompt)"),
            Flag::new("image", "FILE", "an image read with the prompt, before its text, by a model that reads images (once for each image)"),
            Flag::new("chat", "", "a chat where the standard input is not a terminal: its lines are the turns, not one prompt"),
            LOSSY,
            PACK,
            SPLIT,
            DRAFT,
            DRAFT_TOKENS,
            NO_DRAFT,
            EXPERT_CACHE,
            CPU_THREADS,
            IMAGE_PIXELS,
            HF_TOKEN,
            OFFLOAD_MODE,
            OFFLOAD_WINDOW,
            OFFLOAD_PROMOTE,
            CPU_PIN,
            DEVICE_PLAN,
        ],
    },
    Cmd {
        name: "serve",
        args: "MODEL[:LEVEL]",
        summary: "the OpenAI-compatible API and the chat page",
        detail: "Also the Anthropic and Ollama request shapes (docs/serve-api.md). GLYD_API_KEY, in the environment, guards /v1. Every flag under Flags below has an environment variable \
                 (GLYD_ and its name) and the config file sets most of them (docs/config.md): a flag goes over the environment, the environment over the file.",
        flags: &[
            "context",
            "users",
            "device",
            "devices",
            "port",
            "host",
            "config",
            "chat-template",
            "chat-template-kwargs",
            "reasoning-effort-map",
            "no-think",
            "reasoning-budget",
            "reasoning-budget-message",
            "tool-strict",
            "temperature",
            "top-p",
            "top-k",
            "min-p",
            "repetition-penalty",
            "presence-penalty",
            "frequency-penalty",
            "samplers",
            "max-logprobs",
            "return-tokens-as-token-ids",
            "stream-interval",
            "enable-force-include-usage",
            "sse-keep-alive-interval",
            "fingerprint-mode",
            "fingerprint-value",
            "allowed-media-domains",
            "media-allow-private-urls",
            "limit-mm-per-prompt",
            "image-fetch-timeout",
            "max-image-fetch-size",
            "max-in-flight",
            "max-concurrent-requests",
            "max-queued-requests",
            "max-queued-tokens",
            "waiting-timeout",
            "running-timeout",
            "max-body-bytes",
            "max-num-active-seqs",
            "long-prefill-token-threshold",
            "prefill-schedule-interval",
            "batch-wait-timeout-ms",
            "scheduling-policy",
            "first-token-target",
            "kv-free-floor",
            "wait-cap",
            "priority-scheduling-preemption-threshold",
            "admission-order",
            "admission-aging",
            "key-policy",
            "long-prefill-token-threshold-adaptive",
            "max-long-partial-prefills",
            "responses-store",
            "responses-store-bytes",
            "responses-store-ttl",
            "allowed-origins",
            "allowed-hosts",
            "insecure-no-auth",
            "api-key",
            "ollama-port",
            "drain-timeout",
            "access-log",
            "status-file",
            "host-memory",
            "host-margin",
            "exact-replies",
            "lora",
            "load-mode",
            "kv-host-memory",
            "yes",
            "offline",
        ],
        own: &[
            Flag::new("with", "MODEL", "a second model served beside the first in this process, on --with-port (else the first free port after the first model's)"),
            Flag::new("with-port", "N", "the port of --with's model"),
            Flag::new("page", "DIR", "the chat page in DIR (its chat.html and the files in its web/) in place of the built-in one"),
            LOSSY,
            PACK,
            SPLIT,
            DRAFT,
            DRAFT_TOKENS,
            NO_DRAFT,
            EXPERT_CACHE,
            CPU_THREADS,
            IMAGE_PIXELS,
            HF_TOKEN,
            OFFLOAD_MODE,
            OFFLOAD_WINDOW,
            OFFLOAD_PROMOTE,
            CPU_PIN,
            DEVICE_PLAN,
        ],
    },
    Cmd {
        name: "pull",
        args: "MODEL[:LEVEL]",
        summary: "download a model by name or Hub id",
        detail: "The level's pre-packed repo where there is one, else the release's own weights, which the first run packs. Downloads resume and run in parallel. The model's \
                 license is said in one line, as the Hub states it (or that it states none), with the model card's link; its LICENSE, use policy and NOTICE files are \
                 downloaded with it and kept beside what glyd makes of it. A model your token may download is one glyd runs; a gated one it cannot reach is refused, \
                 saying to accept its terms on its page and run glyd login. Behind a proxy or a company's certificate authority, and for a computer with no network: \
                 docs/guide/src/corporate-networks.md.",
        flags: &["offline"],
        own: &[PACK, HF_TOKEN],
    },
    Cmd {
        name: "ls",
        args: "",
        summary: "the models downloaded, with their level and size on disk",
        detail: "A model's 16-bit copies decoded from its GGUF files or quantized weights are listed under it, with their size, and LoRA adapters apart, with \
                 their base model. A repo of quantized GGUF files or a quantized checkpoint is said lossy in place of a level (gguf q4_k_m,q8_0, lossy; GPTQ \
                 INT4, lossy): its weights are the files', not the release's. The packed copies made for this GPU are totalled below, and what was made for \
                 models that are not downloaded (their Hub files gone) is listed by the name glyd rm takes. --license adds each model's license as its \
                 downloaded model card states it (- where no card of it is here: glyd pull fetches it); --json gives it always.",
        flags: &["json", "all", "license"],
        own: &[],
    },
    Cmd {
        name: "rm",
        args: "MODEL[:LEVEL]",
        summary: "take a model out of the cache, and what was made from it",
        detail: "A name with no level takes every level of the model, and what glyd made from it: the copies decoded from its GGUF files or quantized weights, \
                 its packed copies, saved experts and hummingbird directory (each with the release's license files kept in it), whether or not its files are \
                 still in the Hub's cache. REPO:Q4_K_M takes one of a \
                 GGUF repo's files and its copies. A file the Hub cache's shared blob store holds goes where no other repo links to it. glyd rm FILE.gguf takes \
                 out the copies decoded from that file (the file stays), and a name glyd ls lists under what was made for models that are not downloaded \
                 (gguf/STEM-KEY) that copy. No other model's files are touched.",
        flags: &["offline"],
        own: &[],
    },
    Cmd {
        name: "create",
        args: "NAME -f MODELFILE",
        summary: "make a variant: a base model with a system prompt, sampling defaults, a template, a context, a LoRA adapter",
        detail: "MODELFILE is Ollama's: FROM, PARAMETER, SYSTEM, MESSAGE, a Jinja TEMPLATE, LICENSE and ADAPTER (a PEFT LoRA adapter's directory or Hub id; a Go template, \
                 a GGUF adapter and a parameter Glyd has no field for are refused, named). A variant holds no weights; glyd serve NAME serves its base with its settings \
                 (its adapter under its name), and the service serves two variants of one base on one load. glyd rm NAME takes it out.",
        flags: &[],
        own: &[Flag::new("file", "MODELFILE", "the Modelfile (-f MODELFILE is the same)")],
    },
    Cmd { name: "cp", args: "SOURCE DEST", summary: "copy a variant, or give a model a second name, as a variant", detail: "", flags: &[],
        own: &[] },
    Cmd {
        name: "show",
        args: "NAME",
        summary: "a variant's Modelfile, or what a model's name stands for",
        detail: "",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "ps",
        args: "",
        summary: "what the background service holds, and when each model unloads",
        detail: "",
        flags: &["json", "port", "config"],
        own: &[],
    },
    Cmd { name: "stop", args: "MODEL | --all", summary: "unload a model from the service now", detail: "The service stays. glyd service stop ends the service itself.", flags: &["all", "port", "config"],
        own: &[] },
    Cmd {
        name: "service",
        args: "[install | uninstall | status | stop | pin MODEL | unpin MODEL]",
        summary: "the background service: models load on request and unload when idle",
        detail: "With no word it runs in the foreground; install makes it a user unit started at login (systemd, launchd; on Windows a scheduled task of the user's, at logon). docs/service.md. \
                 The config file (docs/config.md) sets these flags and has a section for each model. pin MODEL keeps a model loaded once it is loaded, and unpin MODEL lets it go \
                 again, while the service runs. A request's keep_alive (Ollama's field) sets how long its model stays loaded. Over HTTP a request that carries the account's \
                 secret pulls (with --allow-pull), deletes, loads and unloads a model, and GET /v1/glyd/events follows every change; with --allow-unsigned-local an \
                 Ollama client on this computer (ollama pull, ollama rm) needs no secret.",
        flags: &[
            "port",
            "host",
            "keep-alive",
            "max-loaded",
            "models-memory-margin",
            "stop-timeout",
            "no-models-autoload",
            "max-queue",
            "busy-timeout",
            "context",
            "users",
            "load-mode",
            "host-margin",
            "exact-replies",
            "kv-host-memory",
            "config",
            "chat-template",
            "chat-template-kwargs",
            "reasoning-effort-map",
            "no-think",
            "reasoning-budget",
            "reasoning-budget-message",
            "tool-strict",
            "temperature",
            "top-p",
            "top-k",
            "min-p",
            "repetition-penalty",
            "presence-penalty",
            "frequency-penalty",
            "samplers",
            "max-logprobs",
            "return-tokens-as-token-ids",
            "stream-interval",
            "enable-force-include-usage",
            "sse-keep-alive-interval",
            "fingerprint-mode",
            "fingerprint-value",
            "allowed-media-domains",
            "media-allow-private-urls",
            "limit-mm-per-prompt",
            "image-fetch-timeout",
            "max-image-fetch-size",
            "max-in-flight",
            "max-concurrent-requests",
            "max-queued-requests",
            "max-queued-tokens",
            "waiting-timeout",
            "running-timeout",
            "max-body-bytes",
            "max-num-active-seqs",
            "long-prefill-token-threshold",
            "prefill-schedule-interval",
            "batch-wait-timeout-ms",
            "scheduling-policy",
            "first-token-target",
            "kv-free-floor",
            "wait-cap",
            "priority-scheduling-preemption-threshold",
            "admission-order",
            "admission-aging",
            "key-policy",
            "long-prefill-token-threshold-adaptive",
            "max-long-partial-prefills",
            "responses-store",
            "responses-store-bytes",
            "responses-store-ttl",
            "allowed-origins",
            "allowed-hosts",
            "insecure-no-auth",
            "allow-pull",
            "allow-remote-manage",
            "allow-unsigned-local",
            "drain-timeout",
            "offline",
            "json",
        ],
        own: &[HF_TOKEN, Flag::new("background", "", "no console window of its own (the scheduled task of Windows starts it so)").dev()],
    },
    Cmd {
        name: "config",
        args: "show | path | schema | page",
        summary: "the settings glyd serve and glyd service would start with, and where each comes from",
        detail: "show prints the merged settings: for each, its value and whether a flag, the environment, the config file or the default gives it (flags after the words are read as the \
                 command's own). path prints where the config file is looked for, schema the file's JSON schema (docs/config.schema.json), page its page (docs/config.md).",
        flags: &["config", "json"],
        own: &[],
    },
    Cmd {
        name: "completion",
        args: "bash | zsh | fish | powershell",
        summary: "a shell's completion script for glyd, made from the table of commands and flags",
        detail: "bash: source <(glyd completion bash). zsh: glyd completion zsh > a file named _glyd in a directory of $fpath. fish: glyd completion fish > \
                 ~/.config/fish/completions/glyd.fish. PowerShell: glyd completion powershell | Out-String | Invoke-Expression.",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "fit",
        args: "MODEL[:LEVEL]",
        summary: "what a run would do on this computer, before anything is downloaded",
        detail: "The level, where the weights go, the context and the predicted tokens a second. --machine plans for another computer.",
        flags: &["context", "users", "device", "devices", "machine", "load-mode", "host-margin", "host-memory", "kv-host-memory", "json", "offline"],
        own: &[LOSSY, PACK, SPLIT, DRAFT, NO_DRAFT, EXPERT_CACHE, HF_TOKEN],
    },
    Cmd {
        name: "doctor",
        args: "[--bundle [FILE]] [--no-logs] [--report [MODEL ...]]",
        summary: "what this computer has for running models, each check with the line that fixes it",
        detail: "--bundle writes the same as one file to attach to an issue. --report prints a short report to share in public: the computer's lines, the models named and the latest crash record (glyd run, serve or service ended by a panic or an engine error: written in the state folder, the last 5 kept, GLYD_NO_CRASH_RECORD=1 turns it off), with no folder, token, prompt or other model's name; it is sent nowhere.",
        flags: &["machine", "json", "offline"],
        own: &[
            Flag::new("bundle", "[FILE]", "the same as one file to attach to an issue (glyd-doctor-DATE.json where no FILE is named)"),
            Flag::new("report", "", "a short report to share in public: the computer's lines, the MODELs named after it and the latest crash record"),
            Flag::new("no-logs", "", "the bundle without the service's logs"),
        ],
    },
    Cmd {
        name: "names",
        args: "[update]",
        summary: "the model names (granite4.2, qwen3.8:27b, ...) and their Hub repos; update fetches the latest release's",
        detail: "A name that is not known is looked up once a day in the latest release's manifest (GLYD_NO_REFRESH=1 stops that); the fetched file is checked against the sha256 the release lists.",
        flags: &["json", "offline"],
        own: &[],
    },
    Cmd {
        name: "update",
        args: "[VERSION] [--check | --download]",
        summary: "move this glyd to the latest release, or to the one named (to go back)",
        detail: "For a glyd that install.sh or install.ps1 installed: the release's files for this system downloaded into a staging folder beside the install (a \
                 download that is cut off goes on from where it stopped), each checked there against the release's SHA256SUMS and its Sigstore signature (cosign, \
                 as install.sh checks it), and put in place in one step; the build it replaces is kept (going back to it downloads nothing), and the background \
                 service is restarted on the new build when it answers no request. Models and the config file are not touched. A glyd that Homebrew, pip, uv or cargo \
                 installed is not replaced: the command that updates it is said. --check says what is installed, what is staged and what is newest, and changes \
                 nothing; --download downloads and checks the release and stops there (glyd update then puts it in place with no download, offline too). Offline \
                 (GLYD_OFFLINE, HF_HUB_OFFLINE) it is refused, unless a release is staged or GLYD_RELEASE_URL=file:///DIR holds the named release's files. glyd run \
                 and glyd serve look for a newer release when they start, at most once a day, say in one line where one is out, and start glyd update --download in \
                 the background (GLYD_NO_UPDATE_DOWNLOAD=1 stops the download alone); GLYD_NO_UPDATE_CHECK=1 or update_check = false in the config file stops both, \
                 and the look is never made offline, where CI is set, or for more than two seconds. glyd ps says when a release is staged.",
        flags: &["offline"],
        own: &[
            Flag::new("check", "", "say what is installed, what is staged and what is newest, and change nothing"),
            Flag::new("download", "", "download and check the release into the staging folder, and change nothing of the install"),
        ],
    },
    Cmd { name: "login", args: "", summary: "save a Hugging Face token (for a gated model)", detail: "The token is kept in the Hub client's own file.", flags: &[],
        own: &[] },
    Cmd {
        name: "supports",
        args: "MODEL",
        summary: "whether the engine runs a model, from its config alone",
        detail: "Exit 0 it does, 3 it does not.",
        flags: &["json", "offline"],
        own: &[LOSSY, HF_TOKEN],
    },
    Cmd {
        name: "preflight",
        args: "[MODEL[:LEVEL]]",
        summary: "whether the engine will certainly run a model on this computer, before a download",
        detail: "Exit 0 it will, 3 it will not (and why), 1 that could not be told.",
        flags: &["context", "device", "devices", "host-margin", "host-memory", "json", "offline"],
        own: &[
            Flag::new("costs", "", "the model's cost profile as JSON, as glyd costs prints it, with its flags"),
            LOSSY,
            PACK,
            SPLIT,
            DRAFT,
            NO_DRAFT,
            EXPERT_CACHE,
            HF_TOKEN,
            COST_PROMPT,
            COST_NEW,
            COST_CHUNK,
            COST_LOAD,
            COST_PREDICT,
            COST_RATES,
            COST_PLACEMENT,
            COST_GPU_EXPERTS,
            COST_HIT,
            COST_RAM_EXPERTS,
            NO_GPU,
        ],
    },
    Cmd { name: "prepare", args: "MODEL[:LEVEL]", summary: "download a model and pack it for this GPU", detail: "Any model the engine runs, at the level glyd run would load it at (the one given, else the one that fits this computer).", flags: &["context", "device", "devices", "host-margin", "host-memory", "exact-replies", "yes", "offline"],
        own: &[LOSSY, PACK, SPLIT, DRAFT, NO_DRAFT, EXPERT_CACHE, HF_TOKEN] },
    Cmd { name: "costs", args: "MODEL[:LEVEL] [--predict]", summary: "a model's cost profile and predicted decode speed", detail: "docs/cost-profile.md.", flags: &["context", "offline"],
        own: &[
            COST_PROMPT,
            COST_NEW,
            COST_CHUNK,
            COST_LOAD,
            COST_PREDICT,
            COST_RATES,
            COST_PLACEMENT,
            COST_GPU_EXPERTS,
            COST_HIT,
            COST_RAM_EXPERTS,
            NO_GPU,
            HF_TOKEN,
        ] },
    Cmd { name: "rates", args: "[--dir DIR]", summary: "this computer's memory tiers, measured", detail: "The GPU's memory, the link to it, the main memory and the disk under DIR.", flags: &[],
        own: &[
            Flag::new("dir", "DIR", "a directory whose disk is measured too, and with a packed model in it the engine's own product"),
            Flag::new("mib", "N", "the MiB of the buffer each tier is read over (512)"),
            Flag::new("reps", "N", "the passes over it (10)"),
            NO_GPU,
        ] },
    Cmd {
        name: "bench",
        args: "MODEL[:LEVEL] [--suite gate|bar|full]",
        summary: "the benchmark harness: fixed prompts at fixed concurrencies, the speed as JSON",
        detail: "docs/bench.md. --compare BASE CAND is the regression gate; --bar is the speed bar of a GPU.",
        flags: &["context", "users", "machine", "port", "host-memory", "json"],
        own: &[
            Flag::new("suite", "NAME", "the loads: gate (the default), bar, full, occupancy, ... (docs/bench.md)"),
            Flag::new("loads", "LIST", "the loads by hand: KIND:USERS, as short:1,4k:8"),
            Flag::new("runs", "N", "the rounds of each load (5)"),
            Flag::new("warmup", "N", "the rounds run first and not counted (1)"),
            Flag::new("max-tokens", "N", "the tokens of each reply (128)"),
            Flag::new("against", "URL", "measure a server that is running, in place of one the bench starts"),
            Flag::new("model", "NAME", "the model's name in the requests to --against's server"),
            Flag::new("engine", "NAME", "the engine --against's server is, for the record (glyd for the server the bench starts)"),
            Flag::new("label", "TEXT", "a label kept in the result"),
            Flag::new("source", "REPO", "the model the weights came from, for the record"),
            Flag::new("bits", "B", "the bits a weight of the level, for the record"),
            Flag::new("params", "B", "the model's parameters, in billions, for the record"),
            Flag::new("weights-gib", "GIB", "the weights' size where the server does not say it"),
            Flag::new("bandwidth-gbs", "X", "the GPU's memory bandwidth where the bench's table has no figure for it"),
            Flag::new("quiet", "", "no line for each round"),
            Flag::new("eval", "SUITE", "a quality suite run with the loads (gsm8k, gsm8k:N)"),
            Flag::new("quality", "", "the next-token distribution after 48 prefixes of one text, kept in the result"),
            Flag::new("quality-ref", "FILE", "a result whose distribution the KL is taken against"),
            Flag::new("out", "FILE", "where the result is written (else the standard output)"),
            Flag::new("compare", "", "BASE CAND: the regression gate, CAND's results against BASE's"),
            Flag::new("synthetic", "X", "with --compare, CAND's speeds scaled by X first: the gate's own check"),
            Flag::new("history", "DIR", "with --compare, earlier results on the same GPU and model, for the spread from one session to another"),
            Flag::new("z", "X", "with --compare, the deviations of the spread that are noise (3)"),
            Flag::new("floor", "X", "with --compare, the least share of a change that is not noise (0.003)"),
            Flag::new("kl-max", "X", "with --compare and --quality, the largest mean KL that passes (0.005)"),
            Flag::new("bar", "", "A B: the speed bar of a GPU, from two results"),
            Flag::new("noise", "X", "with --bar, the share of a speed that is noise (0.03)"),
            Flag::new("gpu-name", "NAME", "with --bar, the GPU's name where the result does not say it"),
            Flag::new("cc", "M.m", "with --bar, the GPU's compute capability where the result does not say it"),
            Flag::new("family", "NAME", "with --bar, the model's family where the result does not say it"),
            Flag::new("released", "DATE", "with --bar, the model's release date where the result does not say it"),
            Flag::new("stale-ok", "", "with --bar, results of a model released more than 6 months ago are taken"),
            Flag::new("report", "DIR", "the results in DIR as one table"),
            Flag::new("title", "TEXT", "the title of --report's table"),
            NO_DRAFT,
            EXPERT_CACHE,
        ],
    },
    Cmd {
        name: "connect",
        args: "[TOOL]",
        summary: "what to give a program so that it talks to the server on this computer",
        detail: "Lines to paste for the OpenAI SDKs, Claude Code, Ollama's clients, Open WebUI, Continue and curl; nothing is changed.",
        flags: &["host", "port"],
        own: &[],
    },
    Cmd {
        name: "verify",
        args: "MODEL | PATH",
        summary: "check a model's packed weights bit for bit",
        detail: "A model name is the engine's; a file or directory of packed weights is glyd-gpu's.",
        flags: &["offline"],
        own: &[],
    },
    Cmd {
        name: "pack",
        args: "MODEL OUT",
        summary: "a model's weights for Glyd's GPU layouts, packed on the CPU (glyd-gpu's)",
        detail: "The glyd-gpu program's command, which the release's install does not include: cargo install --git https://github.com/surya-koritala/Glyd glyd-gpu. glyd itself packs a model for this computer's GPU (glyd prepare MODEL, or its first glyd run).",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "cluster",
        args: "",
        summary: "one model across computers (not yet: ROADMAP.md, M4)",
        detail: "Today that is the starlings program.",
        flags: &[],
        own: &[],
    },
];

/// Exit statuses, one table for the help and the man page.
pub const EXIT: &[(&str, &str)] = &[("0", "done"), ("1", "an error"), ("3", "not supported (glyd supports MODEL: the engine does not run it)")];

pub fn cmd(name: &str) -> Option<&'static Cmd> {
    CMDS.iter().find(|c| c.name == name)
}

pub fn flag(name: &str) -> Option<&'static Flag> {
    FLAGS.iter().find(|f| f.name == name)
}

fn flag_usage(f: &Flag) -> String {
    if f.value.is_empty() {
        format!("--{}", f.name)
    } else {
        format!("--{} {}", f.name, f.value)
    }
}

/// The command lines of `glyd --help`: one for each command, its summary beside it.
pub fn overview() -> String {
    let left: Vec<String> = CMDS.iter().map(|c| format!("glyd {} {}", c.name, c.args).trim_end().to_string()).collect();
    let w = left.iter().map(String::len).max().unwrap_or(0);
    let mut s = String::new();
    for (l, c) in left.iter().zip(CMDS) {
        s.push_str(&format!("       {l:<w$}  {}\n", c.summary));
    }
    s
}

/// `glyd help COMMAND`: the command's synopsis, what it does and the flags it takes, each said as everywhere else: the shared ones, then its own, then those of
/// development builds and scripts.
pub fn help(name: &str) -> Option<String> {
    let c = cmd(name)?;
    let mut s = format!("Usage: glyd {} {}\n\n{}.\n", c.name, c.args, capital(c.summary));
    if !c.detail.is_empty() {
        s.push_str(&format!("\n{}\n", c.detail));
    }
    // (a column as wide as the command's longest flag needs: no flag runs into its words)
    let w = c.all_flags().map(|f| flag_usage(f).len() + 2).max().unwrap_or(0).max(24);
    let shared: Vec<&Flag> = c.flags.iter().filter_map(|n| flag(n)).collect();
    let own: Vec<&Flag> = c.own.iter().filter(|f| !f.dev).collect();
    let dev: Vec<&Flag> = c.own.iter().filter(|f| f.dev).collect();
    for (title, list) in
        [("Flags", &shared), (if shared.is_empty() { "Flags" } else { "Its own flags" }, &own), ("Flags of development builds and scripts", &dev)]
    {
        if !list.is_empty() {
            s.push_str(&format!("\n{title}:\n"));
            for f in list.iter() {
                s.push_str(&format!("    {:<w$}{}\n", flag_usage(f), f.text));
            }
        }
    }
    s.push_str(&format!("\nExit status: {}\n", EXIT.iter().map(|(c, t)| format!("{c} {t}")).collect::<Vec<_>>().join(", ")));
    Some(s)
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str())
}

/// The first flag of `given` that `command` does not take (`Cmd::takes`: the table's shared flags it names and its own), refused in words that name the
/// commands that take it, as `prog` says it (`glyd run: --users is not a flag of this command ...`). A flag that no command of the table takes is a development
/// command's. A command that is not in the table is not asked.
pub fn refuse_flag(prog: &str, command: &str, given: &[&str]) -> Option<String> {
    let c = cmd(command)?;
    let f = *given.iter().find(|f| !f.is_empty() && !c.takes(f))?;
    let takes: Vec<&Cmd> = CMDS.iter().filter(|o| o.takes(f)).collect();
    // (what the flag does: the shared row's words, else those of the first command that takes it)
    let what = FLAGS.iter().find(|x| x.is(f)).or_else(|| takes.first().and_then(|o| o.all_flags().find(|x| x.is(f)))).map(|x| x.text);
    Some(match (what, takes.is_empty()) {
        (Some(what), false) => format!(
            "{prog} {command}: --{f} is not a flag of this command ({what}). Those that take it: {}. {prog} help {command} lists this command's flags",
            takes.iter().map(|o| o.name).collect::<Vec<_>>().join(", ")
        ),
        _ => format!(
            "{prog} {command}: --{f} is not a flag of this command, nor of any other that {prog} --help lists (a development command's). {prog} help {command} lists this command's flags"
        ),
    })
}

/// The words a command takes after its name that are not a model or a file (`glyd service install`), for the completion scripts.
pub const WORDS: &[(&str, &[&str])] = &[
    ("service", &["install", "uninstall", "status", "stop", "pin", "unpin"]),
    ("config", &["show", "path", "schema", "page"]),
    ("completion", SHELLS),
    ("names", &["update"]),
];

/// The shells `glyd completion` writes a script for.
pub const SHELLS: &[&str] = &["bash", "zsh", "fish", "powershell"];

fn words_of(command: &str) -> &'static [&'static str] {
    WORDS.iter().find(|(c, _)| *c == command).map_or(&[], |(_, w)| *w)
}

/// The first words `glyd` completes: the table's commands, then `help` and `man`.
fn first_words() -> Vec<(&'static str, &'static str)> {
    CMDS.iter().map(|c| (c.name, c.summary)).chain([("help", "what a command does and the flags it takes"), ("man", "the manual page")]).collect()
}

/// `glyd completion SHELL`: the shell's completion script for glyd, made from the table (the commands with their summaries, each command's flags, the words some take
/// after their name); a file's name is completed where nothing else is. None for a shell that is not one of `SHELLS`.
pub fn completion(shell: &str) -> Option<String> {
    let flags = |c: &Cmd| -> Vec<&'static Flag> { c.all_flags().filter(|f| !f.dev).collect() };
    let note = "generated by `glyd completion SHELL` from the table of commands and flags (src/cmdtable.rs): do not edit";
    let mut s = String::new();
    match shell {
        "bash" => {
            s.push_str(&format!("# bash completion for glyd: {note}\n# install: source <(glyd completion bash), or save it as a file in ~/.local/share/bash-completion/completions/glyd\n"));
            s.push_str("_glyd() {\n    local cur cmd flags words\n    COMPREPLY=()\n    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n    cmd=\"${COMP_WORDS[1]}\"\n");
            s.push_str(&format!(
                "    if [ \"$COMP_CWORD\" -eq 1 ]; then\n        COMPREPLY=($(compgen -W \"{}\" -- \"$cur\"))\n        return 0\n    fi\n",
                first_words().iter().map(|w| w.0).collect::<Vec<_>>().join(" ")
            ));
            s.push_str("    flags=\"\"\n    words=\"\"\n    case \"$cmd\" in\n");
            for c in CMDS {
                let f: Vec<String> = flags(c).iter().map(|f| format!("--{}", f.name)).collect();
                s.push_str(&format!("        {}) flags=\"{}\"; words=\"{}\" ;;\n", c.name, f.join(" "), words_of(c.name).join(" ")));
            }
            s.push_str(&format!("        help) words=\"{}\" ;;\n    esac\n", CMDS.iter().map(|c| c.name).collect::<Vec<_>>().join(" ")));
            s.push_str("    case \"$cur\" in\n        -*) COMPREPLY=($(compgen -W \"$flags\" -- \"$cur\")) ;;\n        *) COMPREPLY=($(compgen -W \"$words\" -- \"$cur\")) ;;\n    esac\n    return 0\n}\n");
            // (a file's name where the function gives nothing: a model's directory, a GGUF file, a template)
            s.push_str("complete -o default -F _glyd glyd\n");
        }
        "zsh" => {
            // (inside a single-quoted `_arguments` spec: the quote, and the characters the spec reads)
            let q = |t: &str| t.replace('\'', "'\\''").replace('[', "\\[").replace(']', "\\]").replace(':', "\\:");
            s.push_str(&format!("#compdef glyd\n# zsh completion for glyd: {note}\n# install: save it as a file named _glyd in a directory of $fpath (or: source <(glyd completion zsh), after compinit)\n"));
            s.push_str("_glyd() {\n    local -a commands\n    commands=(\n");
            for (name, summary) in first_words() {
                s.push_str(&format!("        '{name}:{}'\n", summary.replace('\'', "'\\''")));
            }
            s.push_str("    )\n    if (( CURRENT == 2 )); then\n        _describe -t commands 'glyd command' commands\n        return\n    fi\n    case \"$words[2]\" in\n");
            for c in CMDS {
                s.push_str(&format!("        {})\n            _arguments -s", c.name));
                for f in flags(c) {
                    let value =
                        if f.value.is_empty() { String::new() } else { format!(":{}:{}", q(f.value), if f.kind() == Kind::File { "_files" } else { "" }) };
                    s.push_str(&format!(" \\\n                '--{}[{}]{value}'", f.name, q(f.text)));
                }
                let w = words_of(c.name);
                let rest = if w.is_empty() { "'*:file:_files'".to_string() } else { format!("'*:word:({})'", w.join(" ")) };
                s.push_str(&format!(" \\\n                {rest}\n            ;;\n"));
            }
            s.push_str(&format!(
                "        help)\n            _arguments '*:command:({})'\n            ;;\n",
                CMDS.iter().map(|c| c.name).collect::<Vec<_>>().join(" ")
            ));
            s.push_str("        *)\n            _files\n            ;;\n    esac\n}\n");
            s.push_str("if [ \"$funcstack[1]\" = \"_glyd\" ]; then\n    _glyd \"$@\"\nelse\n    compdef _glyd glyd\nfi\n");
        }
        "fish" => {
            let q = |t: &str| t.replace('\\', "\\\\").replace('\'', "\\'");
            s.push_str(&format!("# fish completion for glyd: {note}\n# install: glyd completion fish > ~/.config/fish/completions/glyd.fish\n"));
            for (name, summary) in first_words() {
                s.push_str(&format!("complete -c glyd -n '__fish_use_subcommand' -a {name} -d '{}'\n", q(summary)));
            }
            for c in CMDS {
                for f in flags(c) {
                    let takes = if f.value.is_empty() {
                        ""
                    } else if f.kind() == Kind::File {
                        " -r -F"
                    } else {
                        " -x"
                    };
                    s.push_str(&format!("complete -c glyd -n '__fish_seen_subcommand_from {}' -l {}{takes} -d '{}'\n", c.name, f.name, q(f.text)));
                }
                let w = words_of(c.name);
                if !w.is_empty() {
                    s.push_str(&format!("complete -c glyd -n '__fish_seen_subcommand_from {}' -x -a '{}'\n", c.name, w.join(" ")));
                }
            }
            s.push_str(&format!(
                "complete -c glyd -n '__fish_seen_subcommand_from help' -x -a '{}'\n",
                CMDS.iter().map(|c| c.name).collect::<Vec<_>>().join(" ")
            ));
        }
        "powershell" => {
            let list = |w: Vec<String>| w.iter().map(|x| format!("'{x}'")).collect::<Vec<_>>().join(", ");
            s.push_str(&format!(
                "# PowerShell completion for glyd: {note}\n# install: glyd completion powershell | Out-String | Invoke-Expression (in $PROFILE to keep it)\n"
            ));
            s.push_str("Register-ArgumentCompleter -Native -CommandName glyd -ScriptBlock {\n    param($wordToComplete, $commandAst, $cursorPosition)\n");
            s.push_str(&format!("    $commands = @({})\n    $flags = @{{\n", list(first_words().iter().map(|w| w.0.to_string()).collect())));
            for c in CMDS {
                let all: Vec<String> = flags(c).iter().map(|f| format!("--{}", f.name)).chain(words_of(c.name).iter().map(|w| w.to_string())).collect();
                s.push_str(&format!("        '{}' = @({})\n", c.name, list(all)));
            }
            s.push_str(&format!("        'help' = @({})\n    }}\n", list(CMDS.iter().map(|c| c.name.to_string()).collect())));
            s.push_str("    $elements = @($commandAst.CommandElements | ForEach-Object { $_.ToString() })\n");
            s.push_str("    $typed = $elements.Count\n    if ($wordToComplete -ne '') { $typed = $typed - 1 }\n");
            s.push_str("    if ($typed -le 1) { $candidates = $commands } elseif ($flags.ContainsKey($elements[1])) { $candidates = $flags[$elements[1]] } else { $candidates = @() }\n");
            s.push_str("    $candidates | Where-Object { $_ -like \"$wordToComplete*\" } | ForEach-Object {\n        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)\n    }\n}\n");
        }
        _ => return None,
    }
    Some(s)
}

/// A string as JSON writes it.
fn json_str(t: &str) -> String {
    let mut o = String::from("\"");
    for c in t.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The flags the config file may set: all of them (`[global]`), or those a model's section may too.
pub fn file_flags(model: bool) -> impl Iterator<Item = &'static Flag> {
    FLAGS.iter().filter(move |f| if model { f.scope == Scope::Model } else { f.scope != Scope::None })
}

/// What the schema says a key of `kind` may hold.
fn schema_type(kind: Kind) -> &'static str {
    match kind {
        Kind::Switch => "\"type\": \"boolean\"",
        Kind::Integer => "\"type\": \"integer\"",
        Kind::Number => "\"type\": \"number\"",
        Kind::Object => "\"type\": [\"object\", \"string\"]",
        Kind::List => "\"type\": [\"string\", \"array\"], \"items\": {\"type\": [\"string\", \"integer\"]}",
        Kind::Time => "\"type\": [\"string\", \"integer\"]",
        Kind::File | Kind::Text => "\"type\": \"string\"",
    }
}

/// What a key of `kind` holds, in words (the file's page).
fn kind_words(kind: Kind) -> &'static str {
    match kind {
        Kind::Switch => "true or false",
        Kind::Integer => "an integer",
        Kind::Number => "a number",
        Kind::Object => "a table (or its JSON as a string)",
        Kind::List => "a string, or a list",
        Kind::Time => "a string (`\"5m\"`), or seconds",
        Kind::File => "a path (from the file's directory where not absolute)",
        Kind::Text => "a string",
    }
}

/// `glyd config schema`: the JSON schema of the config file (docs/config.schema.json is this text, and a test holds them equal), made from the table: the keys of
/// `[global]` are the flags the file may set, a model's section has those of the model's scope and `MODEL_KEYS`. Marked unstable until 1.0 freezes it.
pub fn config_schema() -> String {
    let props = |model: bool, pad: &str| -> String {
        let mut rows: Vec<String> = file_flags(model)
            .map(|f| {
                let d = format!("{} (--{}, {}; default: {})", capital(f.text), f.name, f.env(), f.default);
                format!("{pad}{}: {{{}, \"description\": {}}}", json_str(&f.key()), schema_type(f.kind()), json_str(&d))
            })
            .collect();
        let keys = if model { MODEL_KEYS } else { GLOBAL_KEYS };
        rows.extend(keys.iter().map(|k| format!("{pad}{}: {{{}, \"description\": {}}}", json_str(k.name), schema_type(k.kind), json_str(&capital(k.text)))));
        rows.join(",\n")
    };
    let mut s = String::from("{\n  \"$schema\": \"https://json-schema.org/draft/2020-12/schema\",\n");
    s.push_str("  \"title\": \"The config file of glyd serve and glyd service\",\n");
    s.push_str("  \"description\": \"UNSTABLE: keys may still change before 1.0, which freezes this schema (issue 209). Generated from the table of flags (src/cmdtable.rs) by glyd config schema: do not edit.\",\n");
    s.push_str("  \"x-glyd-stability\": \"unstable\",\n  \"type\": \"object\",\n  \"additionalProperties\": false,\n  \"properties\": {\n");
    s.push_str("    \"global\": {\n      \"type\": \"object\",\n      \"description\": \"What every model is served with, and the server's own settings: each key is a flag of glyd serve or glyd service.\",\n");
    s.push_str("      \"additionalProperties\": false,\n      \"properties\": {\n");
    s.push_str(&props(false, "        "));
    s.push_str("\n      }\n    },\n    \"model\": {\n      \"type\": \"object\",\n      \"description\": \"A section for each model, by the name it is asked for (a short name, a Hub id; with :LEVEL for one level of it): its keys go over [global]'s for that model.\",\n");
    s.push_str("      \"additionalProperties\": {\"$ref\": \"#/$defs/model\"}\n    }\n  },\n  \"$defs\": {\n    \"model\": {\n      \"type\": \"object\",\n      \"additionalProperties\": false,\n      \"properties\": {\n");
    s.push_str(&props(true, "        "));
    s.push_str("\n      }\n    }\n  }\n}\n");
    s
}

/// `glyd config page`: the config file's page (docs/config.md is this text, and a test holds them equal): the rules in words, and the tables of keys, flags and
/// environment variables from the table of flags.
pub fn config_page() -> String {
    let mut s = String::from("<!-- Generated from the table of flags (src/cmdtable.rs) by `glyd config page`: edit the table, then run  cargo run -p glyd --bin glyd -- config page > docs/config.md -->\n\n");
    s.push_str(CONFIG_INTRO);
    s.push_str("\n## The keys of `[global]`\n\nEach is a flag of `glyd serve` or `glyd service` under its name with `_` for `-`, but those with none in the Flag column. A command reads the keys of the flags it takes and leaves the rest.\n\n");
    s.push_str("| Key | Flag | Environment | Holds | Where nothing sets it | What |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n");
    let cell = |t: &str| t.replace('|', "\\|");
    for f in file_flags(false) {
        s.push_str(&format!(
            "| `{}` | `{}` | `{}` | {} | {} | {} |\n",
            f.key(),
            flag_usage(f),
            f.env(),
            kind_words(f.kind()),
            cell(f.default),
            cell(&capital(f.text))
        ));
    }
    for k in GLOBAL_KEYS {
        s.push_str(&format!("| `{}` | none | none | {} | true | {} |\n", k.name, kind_words(k.kind), cell(&capital(k.text))));
    }
    s.push_str("\n## The keys of a model's section\n\n`[model.\"NAME\"]` takes these, each over `[global]`'s for that model; the others are the server's own and stay in `[global]`.\n\n");
    s.push_str("| Key | Holds | What |\n| :--- | :--- | :--- |\n");
    for k in MODEL_KEYS {
        s.push_str(&format!("| `{}` | {} | {} |\n", k.name, kind_words(k.kind), cell(&capital(k.text))));
    }
    for f in file_flags(true) {
        s.push_str(&format!("| `{}` | {} | {} |\n", f.key(), kind_words(f.kind()), cell(&capital(f.text))));
    }
    s.push_str("\n## Flags that the file does not set\n\nThese are a command line's or the environment's alone.\n\n| Flag | Environment | What |\n| :--- | :--- | :--- |\n");
    let taken = |f: &Flag| ["serve", "service"].iter().any(|c| cmd(c).is_some_and(|c| c.flags.contains(&f.name)));
    for f in FLAGS.iter().filter(|f| f.scope == Scope::None && taken(f) && f.name != "json") {
        s.push_str(&format!("| `{}` | `{}` | {} |\n", flag_usage(f), f.env(), cell(&capital(f.text))));
    }
    s.push_str(CONFIG_OUTRO);
    s
}

const CONFIG_INTRO: &str = r#"# The config file

`glyd serve` and `glyd service` read one TOML file: a `[global]` section, and a section for each model. Everything in it can also be given as a flag or as an
environment variable, and the file is never needed: with none, the commands start as they always have.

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
"#;

const CONFIG_OUTRO: &str = r#"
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
"#;

fn roff(s: &str) -> String {
    s.replace('\\', "\\\\").replace('-', "\\-")
}

/// The man page, glyd(1), in roff (`glyd man`; docs/glyd.1 is this text, and a test holds them equal).
pub fn man() -> String {
    let mut s = String::new();
    s.push_str(".TH GLYD 1 \"\" \"Glyd\" \"User Commands\"\n.SH NAME\nglyd \\- LLM weights and KV cache compressed without loss, the engine that runs them, and file compression\n");
    s.push_str(".SH SYNOPSIS\n.B glyd\n.I COMMAND\n[ARGS]\n.br\n.B glyd\n[OPTIONS] [INPUT] [\\-o OUTPUT]\n");
    s.push_str(".SH DESCRIPTION\nWith a command, glyd runs, serves and manages language models on Glyd's own engine. With a file and no command it compresses or decompresses the file (glyd \\-\\-help lists the options).\n");
    s.push_str(".SH COMMANDS\n");
    for c in CMDS {
        s.push_str(&format!(
            ".TP\n.B glyd {}\n{}\n.br\n{}\n",
            roff(&format!("{} {}", c.name, c.args).trim_end()),
            roff(&capital(c.summary)) + ".",
            roff(c.detail)
        ));
        if !c.flags.is_empty() {
            let list: Vec<String> = c.flags.iter().filter_map(|n| flag(n)).map(flag_usage).collect();
            s.push_str(&format!(".br\nFlags: {}\n", roff(&list.join(", "))));
        }
        // (its own flags, each with what it does there: the section of shared flags below has the others)
        for f in c.own.iter().filter(|f| !f.dev) {
            s.push_str(&format!(".br\n{}: {}\n", roff(&flag_usage(f)), roff(f.text)));
        }
        let dev: Vec<String> = c.own.iter().filter(|f| f.dev).map(flag_usage).collect();
        if !dev.is_empty() {
            s.push_str(&format!(".br\nFlags of development builds and scripts: {}\n", roff(&dev.join(", "))));
        }
    }
    s.push_str(".SH SHARED FLAGS\nThe same flag means the same wherever a command takes it.\n");
    for f in FLAGS {
        s.push_str(&format!(".TP\n.B {}\n{}\n", roff(&flag_usage(f)), roff(f.text)));
    }
    s.push_str(".SH EXIT STATUS\n");
    for (c, t) in EXIT {
        s.push_str(&format!(".TP\n.B {c}\n{}\n", roff(t)));
    }
    s.push_str(".SH ENVIRONMENT\n.TP\n.B GLYD_API_KEY\nThe API key that guards /v1 of glyd serve and the service.\n.TP\n.B GLYD_CACHE\nWhere packed models are kept.\n.TP\n.B HF_TOKEN\nA Hugging Face token.\n.TP\n.B GLYD_SERVICE_PORT\nThe service's port, for glyd ps, stop and run.\n");
    s.push_str(".TP\n.B GLYD_NO_UPDATE_CHECK\n1 stops glyd run and glyd serve from looking for a newer release when they start (update_check = false in the config file does too).\n");
    s.push_str(".TP\n.B GLYD_NO_UPDATE_DOWNLOAD\n1 stops glyd run and glyd serve from downloading a newer release in the background when they find one (the notice is still said; glyd update downloads it).\n");
    s.push_str(".TP\n.B GLYD_NO_CRASH_RECORD\n1 stops glyd run, serve and service from writing a record of a crash (a panic, or an engine error nothing can go on after) in the state folder. A record is sent nowhere; glyd doctor \\-\\-report includes the latest.\n");
    s.push_str(".TP\n.B GLYD_FLAG_NAME\nEvery flag of glyd serve and glyd service: GLYD_ and the flag's name in capitals, _ for \\- (GLYD_KEEP_ALIVE is \\-\\-keep\\-alive). A flag goes over it, and it goes over the config file.\n");
    s.push_str(".SH FILES\n.TP\n.B glyd/config.toml\nThe config file of glyd serve and glyd service, in $XDG_CONFIG_HOME, else ~/.config (on Windows, %APPDATA%); \\-\\-config FILE names another. docs/config.md.\n");
    s.push_str(".SH SEE ALSO\nhttps://github.com/surya-koritala/Glyd\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_flag_a_command_names_is_in_the_table_and_no_command_is_twice() {
        for c in CMDS {
            for f in c.flags {
                assert!(flag(f).is_some(), "{}: --{f} is not in FLAGS", c.name);
            }
            // (a command's own flag is no shared one under another row, and no command takes a name twice)
            for f in c.own {
                assert!(!FLAGS.iter().any(|x| x.is(f.name) || f.also.iter().any(|a| x.is(a))), "{}: --{} is a shared flag: name it in flags", c.name, f.name);
            }
            let names: Vec<&str> = c.all_flags().flat_map(|f| std::iter::once(f.name).chain(f.also.iter().copied())).collect();
            for n in &names {
                assert_eq!(names.iter().filter(|x| *x == n).count(), 1, "{}: --{n} twice", c.name);
            }
            assert_eq!(CMDS.iter().filter(|o| o.name == c.name).count(), 1, "{}", c.name);
            assert!(!c.summary.is_empty() && !c.summary.ends_with('.'), "{}", c.name);
        }
        for f in FLAGS {
            assert_eq!(FLAGS.iter().filter(|o| o.name == f.name).count(), 1, "{}", f.name);
        }
    }

    /// A flag of another command is refused, naming the commands that take it (`fit --port`, `run --users`, `pull --context` and `ls --lora` were taken and did
    /// nothing), and the program's name is said once.
    #[test]
    fn a_command_refuses_the_flags_of_other_commands_and_names_those_that_take_them() {
        let e = refuse_flag("glyd", "run", &["json"]).unwrap();
        assert!(e.starts_with("glyd run: --json is not a flag of this command ("), "{e}");
        for takes in ["ls", "ps", "service", "fit", "doctor", "names", "supports", "preflight", "bench"] {
            assert!(e.contains(takes), "{takes}: {e}");
        }
        assert!(refuse_flag("glyd", "ps", &["machine"]).unwrap().contains("Those that take it: fit, doctor, bench."));
        for (command, f, takes) in [
            ("fit", "port", "run, serve, ps, stop, service, bench, connect"),
            ("run", "users", "serve, service, fit, bench"),
            ("pull", "context", "run, serve, service, fit, preflight, prepare, costs, bench"),
            ("ls", "lora", "serve"),
            ("serve", "prompt", "run, preflight, costs"),
        ] {
            let e = refuse_flag("glyd", command, &[f]).unwrap_or_default();
            assert!(e.starts_with(&format!("glyd {command}: --{f} is not a flag of this command (")), "{e}");
            assert!(e.contains(&format!("Those that take it: {takes}. glyd help {command} lists")), "{command} --{f}: {e}");
        }
        // (a flag no command of the table takes: a development command's)
        assert!(refuse_flag("glyd-engine", "serve", &["steps"])
            .unwrap()
            .starts_with("glyd-engine serve: --steps is not a flag of this command, nor of any other"));
        // (a flag under its other name, and the flags a command takes)
        assert_eq!(refuse_flag("glyd", "run", &["ctx", "temp", "prompt", "max-tokens", "image", "no-think"]), None);
        assert_eq!(refuse_flag("glyd", "fit", &["json", "machine", "context", "users"]), None);
        assert_eq!(refuse_flag("glyd", "bench", &["json", "machine"]), None);
        assert_eq!(refuse_flag("glyd", "microbench", &["json"]), None, "a command that is not in the table is not asked");
        assert_eq!(refuse_flag("glyd", "ls", &[""]), None, "a lone -- is no flag");
    }

    #[test]
    fn help_and_the_overview_say_what_the_table_says() {
        let h = help("fit").unwrap();
        assert!(
            h.starts_with("Usage: glyd fit MODEL[:LEVEL]\n")
                && h.contains("--machine NAME|FILE")
                && h.contains("--json")
                && h.contains("Exit status: 0 done, 1 an error, 3 not supported"),
            "{h}"
        );
        assert!(help("nothing").is_none());
        // (a long flag still has a space before what it means, and the variable every flag of serve has is in the same table)
        let s = help("serve").unwrap();
        let w = cmd("serve").unwrap().all_flags().map(|f| flag_usage(f).len() + 2).max().unwrap();
        let col = |usage: &str, text: &str| format!("    {usage:<w$}{text}");
        assert!(
            s.contains(&col("--return-tokens-as-token-ids", "every log-probability"))
                && s.contains(&col("--long-prefill-token-threshold N", "the most tokens"))
                && s.contains(&col("--chat-template-kwargs JSON", "default arguments"))
                && s.contains("--reasoning-budget N")
                && s.contains("    --context N  "),
            "{s}"
        );
        let o = overview();
        assert_eq!(o.lines().count(), CMDS.len());
        assert!(o.contains("glyd run MODEL[:LEVEL]") && o.contains("chat with a model in the terminal"), "{o}");
    }

    #[test]
    fn the_man_page_in_docs_is_the_tables() {
        // docs/glyd.1 is `glyd man`: regenerate it with  cargo run -p glyd --bin glyd -- man > docs/glyd.1
        assert_eq!(include_str!("../docs/glyd.1"), man(), "docs/glyd.1 is not what the table says: regenerate it with glyd man > docs/glyd.1");
    }

    #[test]
    fn the_config_schema_and_page_in_docs_are_the_tables() {
        // regenerate them with  cargo run -p glyd --bin glyd -- config schema > docs/config.schema.json  and  ... config page > docs/config.md
        assert_eq!(
            include_str!("../docs/config.schema.json"),
            config_schema(),
            "docs/config.schema.json is not what the table says: glyd config schema > docs/config.schema.json"
        );
        assert_eq!(include_str!("../docs/config.md"), config_page(), "docs/config.md is not what the table says: glyd config page > docs/config.md");
    }

    /// Every flag has one environment variable and one key, by the one rule, and no two flags share a name, another name, a variable or a key; the flags `serve`
    /// and `service` take are all in the table; the schema and the page have every key the file may set, and the schema says it is not frozen.
    #[test]
    fn every_flag_has_an_environment_variable_and_a_key_by_one_rule() {
        let mut names: Vec<&str> = Vec::new();
        for f in FLAGS {
            assert_eq!((f.env(), f.key()), (format!("GLYD_{}", f.name.to_uppercase().replace('-', "_")), f.name.replace('-', "_")));
            assert!(f.env().bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'), "{}", f.env());
            assert_eq!(f.scope == Scope::None, f.default.is_empty(), "--{}: a flag the file may set says what holds where nothing sets it", f.name);
            for n in std::iter::once(f.name).chain(f.also.iter().copied()) {
                assert!(!names.contains(&n), "--{n} is two flags");
                names.push(n);
            }
        }
        assert_eq!((flag("keep-alive").unwrap().env().as_str(), flag("keep-alive").unwrap().key().as_str()), ("GLYD_KEEP_ALIVE", "keep_alive"));
        assert_eq!(
            (flag("context").unwrap().kind(), flag("no-think").unwrap().kind(), flag("chat-template-kwargs").unwrap().kind()),
            (Kind::Integer, Kind::Switch, Kind::Object)
        );
        let (schema, page) = (config_schema(), config_page());
        assert!(schema.contains("\"x-glyd-stability\": \"unstable\"") && schema.contains("UNSTABLE"), "the schema is marked unstable until 1.0 freezes it");
        for f in file_flags(false) {
            assert!(
                schema.contains(&format!("\"{}\": {{", f.key())) && page.contains(&format!("| `{}` | `--{}", f.key(), f.name)) && page.contains(&f.env()),
                "{}",
                f.name
            );
        }
        for k in MODEL_KEYS {
            assert!(schema.contains(&format!("\"{}\": {{", k.name)) && page.contains(&format!("| `{}` |", k.name)), "{}", k.name);
        }
        // (what a model's section may set is what a model's server takes or the service holds it by)
        let model: Vec<&str> = file_flags(true).map(|f| f.name).collect();
        assert!(
            model.contains(&"context")
                && model.contains(&"keep-alive")
                && model.contains(&"chat-template")
                && !model.contains(&"port")
                && !model.contains(&"host"),
            "{model:?}"
        );
    }

    /// A shell with `script` (the words after its name), where the shell is on this computer: its standard output, or None where it is not (the check is then
    /// not made here).
    fn shell(name: &str, args: &[&str]) -> Option<String> {
        let out = std::process::Command::new(name).args(args).output().ok()?;
        assert!(out.status.success(), "{name} {args:?}: {}\n{}", String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout));
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// The completion scripts are made for the four shells from the table, and the bash and zsh ones install: bash sources its script, registers the function for
    /// `glyd` and completes a command, a command's flags and a command's words with it; zsh parses its script, finds it for `glyd` as a file named `_glyd` in a
    /// directory of `fpath`, and registers it when the script is sourced.
    #[test]
    fn the_completion_scripts_install_in_bash_and_zsh() {
        for sh in SHELLS {
            let s = completion(sh).unwrap();
            for c in CMDS {
                assert!(s.contains(c.name), "{sh}: {}", c.name);
            }
            assert!(s.contains("chat-template-kwargs") && s.contains("keep-alive") && s.contains("uninstall"), "{sh}");
        }
        assert!(completion("tcsh").is_none());
        // (the shells themselves run where they are the system's: on Windows `bash` may be the launcher of a subsystem with nothing installed)
        if cfg!(windows) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("glyd-completion-{}-{}", std::process::id(), module_path!().replace("::", "-")));
        std::fs::create_dir_all(&dir).unwrap();
        let (bash, zsh) = (dir.join("glyd.bash"), dir.join("_glyd"));
        std::fs::write(&bash, completion("bash").unwrap()).unwrap();
        std::fs::write(&zsh, completion("zsh").unwrap()).unwrap();
        let script = format!(
            "source '{}' || exit 1; complete -p glyd || exit 1; \
             COMP_WORDS=(glyd se); COMP_CWORD=1; _glyd; echo \"1 ${{COMPREPLY[*]}}\"; \
             COMP_WORDS=(glyd serve --chat); COMP_CWORD=2; _glyd; echo \"2 ${{COMPREPLY[*]}}\"; \
             COMP_WORDS=(glyd service ''); COMP_CWORD=2; _glyd; echo \"3 ${{COMPREPLY[*]}}\"; \
             COMP_WORDS=(glyd completion z); COMP_CWORD=2; _glyd; echo \"4 ${{COMPREPLY[*]}}\"",
            bash.display()
        );
        match shell("bash", &["--norc", "--noprofile", "-c", &script]) {
            Some(out) => {
                assert!(out.contains("-F _glyd") && out.contains("glyd"), "{out}");
                for line in ["1 serve service", "2 --chat-template --chat-template-kwargs", "3 install uninstall status stop pin unpin", "4 zsh"] {
                    assert!(out.lines().any(|l| l == line), "{line:?} is not in:\n{out}");
                }
            }
            None => eprintln!("no bash here: its completion script is not installed by this test"),
        }
        let d = dir.display();
        let installed = format!("fpath=('{d}' $fpath); autoload -Uz compinit && compinit -u -D; print -r -- \"fpath ${{_comps[glyd]}}\"");
        let sourced =
            format!("autoload -Uz compinit && compinit -u -D; source '{}'; print -r -- \"sourced ${{_comps[glyd]}} ${{+functions[_glyd]}}\"", zsh.display());
        match shell("zsh", &["-n", &zsh.to_string_lossy()]) {
            Some(_) => {
                assert_eq!(shell("zsh", &["-f", "-c", &installed]).unwrap().trim(), "fpath _glyd");
                assert_eq!(shell("zsh", &["-f", "-c", &sourced]).unwrap().trim(), "sourced _glyd 1");
            }
            None => eprintln!("no zsh here: its completion script is not installed by this test"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_man_page_has_every_command_and_every_flag() {
        let m = man();
        assert!(m.starts_with(".TH GLYD 1"), "{m}");
        for c in CMDS {
            assert!(m.contains(&format!(".B glyd {}", roff(&format!("{} {}", c.name, c.args).trim_end()))), "{}", c.name);
        }
        for f in FLAGS.iter().chain(CMDS.iter().flat_map(|c| c.own)) {
            assert!(m.contains(&roff(&flag_usage(f))), "{}", f.name);
        }
        assert!(m.contains(".SH EXIT STATUS"));
    }
}
