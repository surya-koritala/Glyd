//! The commands of `glyd` that are about models, and every flag, as one table: `glyd --help`'s command list, `glyd help COMMAND`, the man page (`glyd man`,
//! docs/glyd.1), the config file's schema and page, the refusal of a flag a command does not take, and the parser's reading of each flag (glyd-engine/src/args.rs:
//! a switch or a flag with a value, and the flags nothing reads) are all made from it. Each flag is said once: a flag of several commands in `FLAGS`, with the
//! commands that take it (`Flag::on`); a command's own in its `own`; a flag of the engine's development commands in `DEV_COMMAND_FLAGS`. Each list is in the
//! order of the names, so that two changes that each add a flag add different lines. The engine (glyd-engine/src/entry.rs) includes this file by its path, so
//! the program that has the engine linked and the one that has not say the same. It has no dependencies.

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
    /// The commands that take it (a flag of `FLAGS`): naming a command here is all it takes for the command to take the flag.
    pub on: &'static [&'static str],
}

impl Flag {
    const fn new(name: &'static str, value: &'static str, text: &'static str) -> Flag {
        Flag { name, value, text, also: &[], scope: Scope::None, default: "", dev: false, on: &[] }
    }

    /// Taken by these commands (`FLAGS`).
    const fn on(self, on: &'static [&'static str]) -> Flag {
        Flag { on, ..self }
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
        name: "replicas",
        kind: Kind::Integer,
        text: "the service runs this many servers of the model, one a GPU, and gives each request to the one with the fewest in flight (1 to 16); each is loaded when the ones loaded are busy. devices in the section, that many GPUs or a multiple of it, says which GPUs each has",
    },
    ModelKey {
        name: "load_on_startup",
        kind: Kind::Switch,
        text: "the service loads the model when it starts, not at the first request that names it (llama.cpp's preset key); with pin it stays",
    },
];

/// The keys of `[global]` besides the flags whose scope allows one: no flag takes them, and what reads each says so in its own words.
pub const GLOBAL_KEYS: &[ModelKey] = &[
    ModelKey {
        name: "default_model",
        kind: Kind::Text,
        text: "the model of a request to the service that names none, and the one its chat page (/chat) opens with",
    },
    ModelKey {
        name: "model_folders",
        kind: Kind::List,
        text: "folders of your own with models in them (GGUF files, or folders of safetensors), beside the folders of Ollama, LM Studio and llama.cpp: glyd ls lists what is in them, and glyd run and glyd serve take a model there by its file's or folder's name. Nothing in them is changed",
    },
    ModelKey {
        name: "update_check",
        kind: Kind::Switch,
        text: "false stops glyd run and glyd serve from looking for a newer release when they start (at most once a day, one line where one is out; GLYD_NO_UPDATE_CHECK=1 stops it too, and it is never made offline or where CI is set)",
    },
];

/// One command.
pub struct Cmd {
    pub name: &'static str,
    /// The words after the name, as a synopsis (`MODEL[:LEVEL]`).
    pub args: &'static str,
    pub summary: &'static str,
    /// What it says that the summary does not.
    pub detail: &'static str,
    /// Retired: empty. A shared flag names the commands that take it (`Flag::on`), so that adding one is one line of `FLAGS`. A name here (a branch's of
    /// before) is still taken, and fails the table's test with what to write in its place.
    pub flags: &'static [&'static str],
    /// Its own flags, which `FLAGS` does not have (the config file and the environment set none of them), each said as this command reads it, in the order of
    /// their names. A flag that is neither here nor in `FLAGS` for this command is refused (`refuse_flag`).
    pub own: &'static [Flag],
}

impl Cmd {
    /// The shared flags the command takes, in `FLAGS`' order: those whose `on` names it.
    pub fn shared(&self) -> impl Iterator<Item = &'static Flag> {
        let (name, retired) = (self.name, self.flags);
        FLAGS.iter().filter(move |f| f.on.contains(&name)).chain(retired.iter().filter_map(|n| flag(n)))
    }

    /// Every flag the command takes: the shared ones, then its own.
    pub fn all_flags(&self) -> impl Iterator<Item = &'static Flag> {
        let own = self.own;
        self.shared().chain(own.iter())
    }

    /// Whether the command takes the flag `name` (under any of the flag's names).
    pub fn takes(&self, name: &str) -> bool {
        self.all_flags().any(|f| f.is(name))
    }
}

/// The flags more than one command takes, or that the config file or the environment sets: each with what it means wherever it is taken and the commands that
/// take it, in the order of the names.
pub const FLAGS: &[Flag] = &[
    Flag::new("access-log", "", "a line on the standard error for each request answered: where it came from, its method and path (no query, header or body), its status, its time and its id").global("off").on(&["serve", "service", "render"]),
    Flag::new("admission-aging", "SECS", "with an --admission-order other than fcfs, a request that has waited this long goes before the ones the order put ahead of it").model("10").on(&["serve", "service"]),
    Flag::new("admission-order", "ORDER", "the order within a priority, over the first 64 waiting requests: fcfs, as they come; lpm, the most prompt tokens found in the KV cache first; shortest-prefill-first, the fewest prompt tokens not found there first (SGLang's policies)").model("fcfs").on(&["serve", "service"]),
    Flag::new("all", "", "everything: not only what is downloaded or loaded, or this GPU's alone").on(&["ls", "stop", "backend"]),
    Flag::new("allow-pull", "", "the service fetches a model from the Hub when a request that carries the account's secret asks (POST /api/pull): a Hub model by name, never a path").global("off").on(&["service"]),
    Flag::new("allow-remote-manage", "", "the service takes a request that pulls, deletes, loads or unloads a model, or stops it, from an address that is not this computer's own (it still carries the account's secret)").global("off").on(&["service"]),
    Flag::new("allow-unsigned-local", "", "the service takes Ollama's own requests that pull, delete, create or copy a model (an unmodified Ollama client's) from this computer's own address without the account's secret, as Ollama does; from another address they carry it still").global("off").on(&["service"]),
    Flag::new("allowed-hosts", "LIST", "names the Host header may be, beside this computer's own").global("none").on(&["serve", "render", "service"]),
    Flag::new("allowed-media-domains", "LIST", "the hosts an image URL in a request may name, each hop of its redirects too (vLLM's flag); a data: URL is any request's").model("none: any public host").on(&["serve", "service"]),
    Flag::new("allowed-origins", "LIST", "the pages whose scripts may call the API (CORS answers for exactly these origins)").global("none").on(&["serve", "render", "service"]),
    Flag::new("api-key", "KEY", "the API key that guards /v1 (give it as GLYD_API_KEY in the environment: a flag shows in ps)").on(&["serve", "render"]),
    Flag::new("batch-wait-timeout-ms", "N", "new requests are let in to run once as many wait as there are places, or once the first has waited this many milliseconds (TensorRT-LLM's flag); 0: none").model("0 (none)").on(&["serve", "service"]),
    Flag::new("busy-timeout", "SECS", "a model busy with one request this long is ended, its requests' answers cut, and loaded again by the next request (LocalAI's watchdog); 0: never").global("0 (never)").on(&["service"]),
    Flag::new("chat-template", "FILE", "a chat template file (Jinja) in place of the model's own, or for a model that has none").also(&["chat-template-file"]).model("the model's own template").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("chat-template-kwargs", "JSON", "default arguments for the chat template, a JSON object ({\"enable_thinking\": false}); a request's chat_template_kwargs go over them key by key").also(&["default-chat-template-kwargs"]).model("none").on(&["serve", "render", "batch", "service"]),
    Flag::new("cluster", "SPEC", "plan for the machines of a glyd cluster before they are joined: each machine's free GPU memory in GiB, with its free computer memory after a colon where known (16,16,24 or 16:32,24:64); each machine's layers and bytes are printed").on(&["fit"]),
    Flag::new("collectives", "WHICH", "for a model no one GPU holds: nccl puts every layer across the GPUs of this computer and gathers their slices with NVIDIA's NCCL (libnccl.so.2, found when asked for; glyd ships none); own leaves how the model is spread to the plan, and its gathers are glyd's own").global("own").on(&["run", "serve", "service", "batch", "fit"]),
    Flag::new("config", "FILE", "the config file to read in place of the default one (docs/config.md); none reads no file").on(&["serve", "ps", "stop", "service", "config", "mcp", "tune"]),
    Flag::new("context", "N", "the context window in tokens").also(&["ctx"]).model("what fits the GPU's memory").on(&["run", "serve", "batch", "service", "fit", "preflight", "prepare", "costs", "bench", "code", "tune"]),
    Flag::new("device", "WHERE", "where the model runs: gpu, cpu (the CPU backend: the release's weights as stored, correct and slow), or metal (a Mac's GPU, for the models its backend runs); not given, a GPU where one is found (on a Mac, its GPU for a model the Metal backend runs), else the CPU").on(&["run", "serve", "batch", "fit", "preflight", "prepare"]),
    Flag::new("devices", "LIST", "the GPUs to use, as the driver numbers them (0,1)").model("the GPU with the most free memory").on(&["run", "serve", "batch", "fit", "preflight", "prepare", "pack", "tune"]),
    Flag::new("drain-delay", "SECS", "on SIGTERM, /ready answers 503 for this long while requests are still served (a load balancer that polls it stops sending), then the drain begins").global("0").on(&["serve", "render", "service"]),
    Flag::new("drain-timeout", "SECS", "how long a SIGTERM waits for the requests in flight").global("30").on(&["serve", "render", "service"]),
    Flag::new("embed-batch-wait", "MS", "the longest an embedding, rerank or score input waits for others to fill one pass with it, 0 to 1000 milliseconds; 0: what waits runs at once").model("0").on(&["serve", "service"]),
    Flag::new("enable-force-include-usage", "", "every streamed reply has the usage, in its last chunk and in each chunk, as if its request said stream_options with include_usage and continuous_usage_stats (vLLM's flag)").model("off").on(&["serve", "render", "service"]),
    Flag::new("enable-log-outputs", "", "a line on the standard error with each answer's body (the users' text: replies, tool calls), its first --max-log-len characters (vLLM's flag)").global("off").on(&["serve", "service", "render"]),
    Flag::new("enable-log-requests", "", "a line on the standard error with each request's body (the users' text: prompts, messages), its first --max-log-len characters; never a header (vLLM's flag)").global("off").on(&["serve", "service", "render"]),
    Flag::new("engine-api", "", "answer glyd render: the token-level routes it sends its requests to, GET /v1/glyd/engine and POST /v1/glyd/engine/generate, guarded by the server's key; an address other computers reach needs that key or --tls-client-auth required, whatever else is given").on(&["serve"]),
    Flag::new("exact-replies", "", "a request's reply is the same bits whether it runs alone, beside other requests or goes on from what the cache kept; slower prompts, and a model it is not held for is refused at the start (docs/serve-api.md)").model("off").on(&["run", "serve", "batch", "service", "fit", "prepare"]),
    Flag::new("expert-copies", "N", "experimental, with --wide-experts: the copies of a layer's experts each GPU holds beside its share, the busiest experts' first; more memory on each GPU").model("0").on(&["serve", "fit"]),
    Flag::new("expert-counts", "FILE", "experimental, with --wide-experts: the file of how often each expert is chosen: the experts and their copies are placed by it at the start, and the leader adds this run's counts to it at its end (it is made where it is not there; not given, every expert counts alike)").on(&["serve"]),
    Flag::new("fingerprint-mode", "MODE", "what a reply's system_fingerprint is (vLLM's flag): full or hash (the fingerprint of the build, the model and the settings), custom (--fingerprint-value), none (null)").model("full").on(&["serve", "render", "service"]),
    Flag::new("fingerprint-value", "TEXT", "the system_fingerprint of every reply, with --fingerprint-mode custom (vLLM's flag)").model("none").on(&["serve", "render", "service"]),
    Flag::new("first-token-target", "X", "a time to the first token in seconds: the prompt tokens waiting are bounded by what this model's prompts run in that time here (the rate its plan's runs measured on this GPU, then the server's own), with --max-queued-tokens the lower; past it 503").model("none").on(&["serve", "service"]),
    Flag::new("frequency-penalty", "X", "the default frequency_penalty of a request that names none").model("0").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("goal", "WORD", "what the plan is for, where no level is named: latency (the level predicted fastest for one user), throughput (the fastest that holds every user in GPU memory) or max-context (the longest context)").model("the highest level that loads").on(&["run", "serve", "fit"]),
    Flag::new("group-interface", "NAME", "with --group-leader, the network interface NCCL sends the GPUs' slices over, not encrypted: one on a private network").on(&["serve"]),
    Flag::new("group-leader", "HOST:PORT", "experimental: every layer across the GPUs of several machines (Linux, NCCL), each running this command; the address of the one that leads and has the server").on(&["serve"]),
    Flag::new("group-rank", "N", "with --group-leader, which of the machines this one is: 0 leads").on(&["serve"]),
    Flag::new("group-secret", "FILE", "with --group-leader, the file every machine of the group holds the same copy of (32 characters or more, this account's alone to read): the keys of the machines' encrypted channel are made of it").on(&["serve"]),
    Flag::new("group-size", "N", "with --group-leader, how many machines the group has: 2 to 16").on(&["serve"]),
    Flag::new("grpc-port", "N", "also serve gRPC on this port, for a router that speaks it to its engines: vLLM's services vllm.Inference and vllm.Control (NVIDIA Dynamo's sidecar), Shepherd Model Gateway's vllm.grpc.engine.VllmEngine, and grpc.health.v1.Health, under the server's own address, key and certificate").global("none").on(&["serve"]),
    Flag::new("handover", "ADDRESS", "the address of this computer that a server with --role prompts listens on for the prompts it reads, and one with --role answers asks: 127.0.0.1:8100").model("none").on(&["serve"]),
    Flag::new("host", "ADDRESS", "the address to listen on (127.0.0.1 unless said; another address opens it to the network)").global("127.0.0.1").on(&["serve", "service", "connect", "broker", "render"]),
    Flag::new("host-margin", "GIB", "the computer's memory a plan keeps free for the system and other programs when it holds weights there; more on a computer that runs other things").global("a quarter of the computer's memory up to 6 GiB, or a tenth of it where that is more, at most 16 GiB").on(&["run", "serve", "batch", "service", "fit", "preflight", "prepare"]),
    Flag::new("host-memory", "GIB", "the computer's memory a mixture of experts may use for its experts").global("what the plan finds free").on(&["run", "serve", "service", "batch", "fit", "preflight", "prepare", "bench", "tune"]),
    Flag::new("image-fetch-timeout", "SECS", "the most seconds an image or clip URL's fetch may take, its redirects and its body with it; a request's URLs together have twice it").model("30").on(&["serve", "service"]),
    Flag::new("insecure-no-auth", "", "serve an address that is not this computer's own with no API key").global("off").on(&["serve", "render", "service"]),
    Flag::new("ipv6-share-prefix", "BITS", "the IPv6 prefix that is one client address for the shares of one address (connections, request bodies, TLS handshakes): one IPv6 client is normally given a whole /64; 56 or 48 counts a site as one; an IPv4 address mapped into IPv6 is its IPv4 address").global("64").on(&["serve", "render", "service"]),
    Flag::new("json", "", "the answer as JSON on the standard output, for a program to read").on(&["ls", "ps", "service", "config", "fit", "doctor", "backend", "names", "supports", "preflight", "bench", "tune", "update", "connect"]),
    Flag::new("keep-alive", "TIME", "how long an idle model stays loaded: 90s, 5m, 2h, 0, never").model("5m").on(&["service"]),
    Flag::new("keep-weights", "MINUTES", "keep the model's packed weights on the GPU when this server ends, for the next one: a small process holds them (glyd keeper shows it), a server started again with the same model uses them where they are, and with no server for MINUTES they go (Linux, NVIDIA)").on(&["serve"]),
    Flag::new("key-policy", "JSON", "rules of the API keys, each named by 16 or more hex digits of its SHA-256 (printf %s KEY | sha256sum), * the rest: {\"sha256:HEX\": {\"weight\": 2, \"priority\": [0, 10], \"requests_per_minute\": 60, \"tokens_per_minute\": 100000}}; given, each priority's turns are shared among the keys by deficit round robin, and a key past its requests or tokens of a minute is answered 429 with Retry-After").model("none").on(&["serve", "render", "service"]),
    Flag::new("kv", "FORMAT", "how a server keeps its conversations' keys and values: bf16, or lossless (12 bits a value, the same values bit for bit), which is taken where the model's attention has a kind for it, no draft model runs beside it and it takes no more memory than bf16 for the context and the users; with it nothing is drafted (fit --json says kv_format, and kv_lossless why not)")
        .model("bf16")
        .on(&["serve", "service", "fit"]),
    Flag::new("kv-events-replay", "ENDPOINT", "send the cache's events again to a router that asks, on a ZeroMQ ROUTER socket (vLLM's replay socket): the batches from the number it gives on, after all that the cache held before the first of them still kept: tcp://*:5558. Beside --kv-events-zmq, and like it without authentication: whoever reaches it reads the tokens of every prompt in the cache")
        .model("none")
        .on(&["serve"]),
    Flag::new("kv-events-topic", "TOPIC", "the topic the cache's events are published under (--kv-events-zmq)").model("kv@POD@MODEL: the pod's address or name (POD_IP, POD_NAME, HOSTNAME), and the model's name").on(&["serve"]),
    Flag::new("kv-events-zmq", "ENDPOINT", "publish the cache's events (blocks stored and removed, with their tokens) on a ZeroMQ PUB socket in vLLM's KV event format, for a router that reads them (llm-d): tcp://*:5557. They must be on (GLYD_ENGINE_KV_EVENTS=1), and the socket has no authentication").model("none").on(&["serve"]),
    Flag::new("kv-file-dir", "DIR", "the directory a conversation's KV blocks are saved to and restored from (POST /v1/glyd/kv/save and /restore, the account's own); none: off").model("none").on(&["serve"]),
    Flag::new("kv-free-floor", "X", "a share of the KV cache, 0 to 1: while requests wait and less than it is free, a new request for a reply is answered 503 with Retry-After").model("none").on(&["serve", "service"]),
    Flag::new("kv-host-memory", "GIB", "the computer's memory that keeps the KV blocks of finished conversations when they leave the GPU, copied back when a conversation comes back (0: off)").model("8 GiB, within what the computer has free after the experts' memory").on(&["serve", "batch", "service", "fit"]),
    Flag::new("license", "", "each model's license as its Hugging Face model card states it").on(&["ls"]),
    Flag::new("limit-mm-per-prompt", "JSON", "the most images and clips of audio a prompt may carry, as vLLM's flag gives them: {\"image\": 4, \"audio\": 2}")
        .model("{\"image\": 16, \"audio\": 16}")
        .on(&["serve", "service"]),
    Flag::new("load-mode", "MODE", "how the weights are read and held: auto, mmap (through the page cache), lock (the weights kept in the computer's memory locked there) direct (the GPU's weights read past the page cache) or stream (run, serve and batch of a model that is not on this computer: its weights read as it loads from the Hub, from s3://BUCKET/DIR or from https://HOST/DIR, and never written to the disk). llama.cpp's spellings are taken too: mlock and mmap+mlock as lock, dio as direct").model("auto: the GPU's weights read past the page cache where the plan keeps weights in the computer's memory").on(&["run", "serve", "batch", "service", "fit"]),
    Flag::new("long-prefill-token-threshold", "N", "the most tokens of one prompt in a step where another sequence is there to wait on it, none where it is alone (vLLM's flag); 0: none").model("0 (none)").on(&["serve", "service"]),
    Flag::new("long-prefill-token-threshold-adaptive", "", "with --long-prefill-token-threshold, the bound is at least an equal share of the step's prompt tokens among the sequences there, so that long prompts read together move on together (vLLM's flag)").model("off").on(&["serve", "service"]),
    Flag::new("lora", "NAME=PATH", "a LoRA adapter served beside the model: a PEFT adapter's directory or its Hub id (for glyd service and glyd code a path is written as one, as in ./NAME); a request whose model is NAME runs with it (once for each adapter)").on(&["serve", "batch"]),
    Flag::new("lora-dir", "DIR", "the directory LoRA adapters are loaded from while the server runs, each by its name (POST /v1/load_lora_adapter with lora_name, the account's own; DIR/NAME a PEFT adapter's directory); those in it as the server starts are served from the start").on(&["serve"]),
    Flag::new("lora-min-slot-ms", "MS", "with --max-loras below the adapters given, the least time an adapter stays in its GPU slot once copied there, so that the slots change at most --max-loras times in that time whatever the requests ask (500 where it is not set)").on(&["serve", "batch"]),
    Flag::new("machine", "NAME|FILE", "plan for another computer: a preset (rtx4080s, h100, ...) or a JSON file, not the one this runs on").on(&["fit", "doctor", "bench"]),
    Flag::new("max-body-bytes", "N", "the most bytes a request's body may be, as it comes and once inflated (TGI's --payload-limit): past it 413").also(&["payload-limit"]).model("16777216 (16 MiB)").on(&["serve", "render", "service"]),
    Flag::new("max-body-bytes-per-address", "N", "the most bytes of request bodies one client address may hold at once while they are read (the server holds 1 GiB in all): past it 503; 0: no share, for a proxy that is every client's one address").global("268435456 (256 MiB)").on(&["serve", "service", "render"]),
    Flag::new("max-client-answer-bytes", "N", "the most bytes one embedding, rerank, score or classify answer may come to, estimated before it runs (every vector at its longest as JSON): past it 413; what an answer holds counts in its address's share of request bodies (--max-body-bytes-per-address) until it is written").model("134217728 (128 MiB)").on(&["serve", "service"]),
    Flag::new("max-client-batch-size", "N", "the most inputs one embedding, rerank, score or classify request may ask for (TGI's flag): past it 413").model("2048 (OpenAI's embeddings API's)").on(&["serve", "service"]),
    Flag::new("max-client-batch-tokens", "N", "the most tokens of one embedding, rerank, score or classify request's inputs together: past it 413").model("300000 (OpenAI's embeddings API's)").on(&["serve", "service"]),
    Flag::new("max-concurrent-requests", "N", "the most requests for a reply in flight at once (TGI's flag): the next is answered 429 at once, `Model is overloaded`, and never waits").model("none (TGI's is 128)").on(&["serve", "render", "service"]),
    Flag::new("max-connections-per-address", "N", "the most connections one client address may hold open at once: past it 503 while other addresses are served; 0: no share, for a proxy or load balancer that is every client's one address").global("a quarter of the connections, at least 16").on(&["serve", "render", "service"]),
    Flag::new("max-cpu-loras", "N", "the LoRA adapters kept in the computer's memory, ready for the GPU's slots (vLLM's flag): one used longest ago is let go past it and read again from its directory when a request asks for it; never fewer than --max-loras (every adapter given where it is not set)").on(&["serve", "batch"]),
    Flag::new("max-image-fetch-size", "N", "the most bytes an image may be, fetched or in a data: URL (TGI's flag)").model("67108864 (64 MiB)").on(&["serve", "service"]),
    Flag::new("max-in-flight", "N", "the most requests for the engine in flight at once, waiting or running (each holds a thread while its reply is made): the next is answered 503 with Retry-After").model("8192").on(&["serve", "render", "service"]),
    Flag::new("max-loaded", "N", "how many models the service holds at once").global("16 where the GPU's memory can be read, else 2").on(&["service"]),
    Flag::new("max-log-len", "N", "the most characters of a body --enable-log-requests and --enable-log-outputs say (vLLM's flag)").global("2048").on(&["serve", "service", "render"]),
    Flag::new("max-logprobs", "N", "the most likeliest tokens a request's log-probabilities may list at a place (top_logprobs, a completion's logprobs, prompt_logprobs; vLLM's flag): past 64 a step reads the model's whole row; -1, the whole vocabulary, is not served").model("20").on(&["serve", "render", "batch", "service"]),
    Flag::new("max-long-partial-prefills", "N", "the most prompts longer than --long-prefill-token-threshold read in one step: a shorter one goes beside them, the next long one waits (vLLM's flag)").model("none").on(&["serve", "service"]),
    Flag::new("max-loras", "N", "the LoRA adapters on the GPU at once (vLLM's flag): the rows of one step run with at most this many, and a request whose adapter would pass them waits while others run (every adapter given where it is not set)").on(&["serve", "batch"]),
    Flag::new("max-num-active-seqs", "N", "the most sequences let in to run at once, below --users, which sizes the step (vLLM's flag): the others wait their turn").model("--users").on(&["serve", "service"]),
    Flag::new("max-queue", "N", "the most requests that wait for their model, to be loaded or for room (Ollama's OLLAMA_MAX_QUEUE): the next is answered 503 at once").global("none (Ollama's is 512)").on(&["service"]),
    Flag::new("max-queued-requests", "N", "the most sequences waiting for their turn (SGLang's flag): a request for a reply that finds that many waiting is answered 503, `The request queue is full.`").model("none").on(&["serve", "service"]),
    Flag::new("max-queued-tokens", "N", "the most prompt tokens waiting to run before their first tokens (vLLM's flag, a bound of the time to a first token): a request for a reply that finds that many is answered 503").also(&["max-num-queued-tokens"]).model("none").on(&["serve", "service"]),
    Flag::new("media-allow-private-urls", "", "fetch image URLs whose host is this computer or its network (llama.cpp's flag): any client of the API then reaches them through the server").model("off: only public addresses are fetched").on(&["serve", "service"]),
    Flag::new("media-memory", "N", "the most bytes decoding a request's images and clips of audio may hold at once, all requests together (each item takes what its header says its decoding holds before it is decoded; a caller, by the address it connects from, a quarter of it): an item past a caller's share 413, one that finds no room in 10 s 429").model("a quarter of the computer's memory, at most 4294967296 (4 GiB)").on(&["serve", "service"]),
    Flag::new("metrics-no-auth", "", "answer /metrics without the API key, for a router or a scraper that sends none (llm-d reads the metrics so); the key guards the rest as before. The metrics hold counts, times and the model's name, no text of a request").global("off").on(&["serve", "service", "render"]),
    Flag::new("min-p", "X", "the default min_p of a request that names none").model("0").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("min-read-rate", "BYTES", "the slowest reader an answer of a stated length is written whole for, in bytes a second: an answer is cut once it has been held for its length at this rate (and a minute at least); 0: no deadline for the whole of an answer").global("65536 (64 KiB a second)").on(&["serve", "service", "render"]),
    Flag::new("models-memory-margin", "N", "the MiB of the GPU's memory a load leaves free beside its model: idle models are unloaded until a model's footprint fits with it (llama.cpp's flag)").global("768").on(&["service"]),
    Flag::new("no-draft", "", "no speculative decoding: no draft model, no draft head of the model's own, no prompt lookup").model("off: a model drafts where it can").on(&["run", "serve", "batch", "service", "fit", "preflight", "prepare", "bench", "tune"]),
    Flag::new("no-models-autoload", "", "a request does not load its model: one for a model that is not loaded is refused 400, unless its ?autoload=true says to (llama.cpp's flag); POST /v1/glyd/load loads").global("off: a request loads its model").on(&["service"]),
    Flag::new("no-think", "", "thinking off unless a request turns it on (the default argument enable_thinking false)").model("the template's own default").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("offline", "", "ask nothing of the network: a model that is on this computer runs, one that is not is refused with what to copy where, and glyd update puts in place only a release that is staged (HF_HUB_OFFLINE=1 says the same)").global("off").on(&["run", "serve", "render", "batch", "pull", "rm", "service", "fit", "doctor", "names", "update", "supports", "preflight", "prepare", "costs", "verify", "tune"]),
    Flag::new("ollama-port", "N", "also listen on this port, where it is free (Ollama's own is 11434)").global("none").on(&["serve", "service"]),
    Flag::new("platform-answer-bytes", "N", "the most bytes one request on a managed platform's route (a Vertex prediction, a KServe inference) may hold of its answers, counted as they are made: past it 400, and a client's requests hold at most 4 times it, all of them 16 times").model("33554432 (32 MiB)").on(&["serve"]),
    Flag::new("platform-routes", "LIST", "a managed platform's routes beside the API, between commas: vertex (its prediction and health routes: on too where AIP_PREDICT_ROUTE is set), kserve (KServe v2's model metadata, readiness and inference); sagemaker's are always on. A platform named gives the port the server listens on where --port is not given: vertex AIP_HTTP_PORT, kserve PORT, SAGEMAKER_BIND_TO_PORT wherever it is set, else 8080").model("none").on(&["serve"]),
    Flag::new("port", "N", "the port (a port in use is an error, not a move, where it is the service's)").global("8000 for glyd serve and glyd render, 11434 for glyd service, 11435 for glyd broker").on(&["run", "serve", "render", "ps", "stop", "kv", "service", "bench", "connect", "broker", "mcp"]),
    Flag::new("prefill-schedule-interval", "N", "prompts run in one round of every N while a sequence decodes, the rounds between decode alone (vLLM's flag): a steadier time between tokens, a later first token").model("1 (every round)").on(&["serve", "service"]),
    Flag::new("presence-penalty", "X", "the default presence_penalty of a request that names none").model("0").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("priority-scheduling-preemption-threshold", "N", "with --scheduling-policy priority, a request that finds no place has the least preferred running one sent back for it (to go on later, its stream whole) where its priority is lower by more than N (SGLang's flag)").model("none (only for room)").on(&["serve", "service"]),
    Flag::new("reasoning-budget", "N", "the most tokens a reply's thinking may be where the request names no budget: 0 for no thinking, -1 for no bound").model("-1 (no bound)").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("reasoning-budget-message", "TEXT", "a text put in before the mark that closes the thinking where a budget ends it (llama.cpp's flag): the model reads it as its own words, as \"Let me answer now.\"").model("none").on(&["serve", "render", "service"]),
    Flag::new("reasoning-effort-map", "JSON", "what the template is given for a request's reasoning_effort, a JSON object: an effort in its place ({\"xhigh\": \"high\"}) or template arguments ({\"low\": {\"enable_thinking\": false}})").model("none").on(&["serve", "render", "service"]),
    Flag::new("repetition-penalty", "X", "the default repetition_penalty of a request that names none").model("the model's generation_config.json, else 1").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("reply-room", "N", "the most tokens of one answer in Glyd Code, its thinking counted in; at most a quarter of the context").model("a quarter of the context, at most 32000 (an eighth under 32768)").on(&["code"]),
    Flag::new("rerank-answer", "FORM", "how a reranker answers a request with documents: jina (Jina's, Cohere's and vLLM's object) or sglang (SGLang's bare list of score, document, index and meta_info)").model("jina").on(&["serve"]),
    Flag::new("responses-store", "N", "the most finished responses the Responses API keeps in memory for previous_response_id and GET /v1/responses/ID, the one used longest ago going first; 0: none (keeping users' conversations is the operator's choice)").model("0 (none kept)").on(&["serve", "service", "render"]),
    Flag::new("responses-store-bytes", "N", "the most bytes of text the kept responses hold, the one used longest ago going first").model("268435456 (256 MiB)").on(&["serve", "service", "render"]),
    Flag::new("responses-store-ttl", "TIME", "how long a kept response stays once it is not used: 90s, 30m, 2h, never").model("30m").on(&["serve", "service", "render"]),
    Flag::new("return-tokens-as-token-ids", "", "every log-probability answer names its tokens token_id:N where a request does not say (vLLM's flag): a token that is a piece of a character is had back from its id").model("off").on(&["serve", "service", "render"]),
    Flag::new("role", "ROLE", "what this server does of a model served by two processes on this computer: prompts (it reads them for the other), answers (it has the clients, and writes) or both. New; --handover says where the two meet").model("both").on(&["serve"]),
    Flag::new("running-timeout", "SECS", "a sequence that has run this long since it was first let in is ended 503, `Request running timeout reached.` (SGLang's SGLANG_REQ_RUNNING_TIMEOUT); 0: none").model("0 (none)").on(&["serve", "service"]),
    Flag::new("samplers", "LIST", "the order the samplers run in for a request that names none: top_n_sigma, top_k, temperature, typical_p, top_p, min_p, xtc, adaptive_p (a sampler left out does not run), llama.cpp's letters (edskypmxta), or a preset: glyd (the default) or llama.cpp (llama.cpp's default order, the temperature last)").also(&["sampling-seq", "sampler-seq"]).model("top_n_sigma,top_k,temperature,typical_p,top_p,min_p,xtc (the preset glyd)").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("scheduling-policy", "POLICY", "the order the requests are served in (vLLM's flag): fcfs, as they come; priority, by each request's `priority` (the lower number first), then as they come, the least preferred running request giving its room back first").model("fcfs").on(&["serve", "render", "service"]),
    Flag::new("served-model-name", "NAME[,NAME...]", "the name the model is served by, in place of the one it was given: in every answer, the model list and /v1/glyd/info; names after the first are listed as other names of it").model("the model as given").on(&["serve", "render"]),
    Flag::new("share-weights", "", "give this model's files to other computers that load it, at /v1/glyd/weights: the packed weights out of the GPU's memory, the rest from the files. They read them with --load-mode stream, by this server's address or from a broker (--weights-broker). The route takes a key of its own, GLYD_WEIGHTS_KEY in the environment, and not the server's API key; an address that other computers reach needs one").on(&["serve"]),
    Flag::new("sleep-idle-seconds", "SECS", "give the GPU memory back once this long has passed with no request, and take it again at the next (llama.cpp's flag); the status routes do not count; -1: never").model("-1 (never)").on(&["serve"]),
    Flag::new("sleep-level", "N", "how deep the server sleeps by itself: 1, its KV cache leaves the GPU; 2, its weights with it, their files held in the computer's memory").model("2; 1 with --lora-dir or --with").on(&["serve"]),
    Flag::new("sleep-memory", "GIB", "the computer's memory that holds the weight files of models unloaded for being idle, so that the next request for one loads it from memory and not the disk (the longest asleep gives way); 0: none").global("0").on(&["service"]),
    Flag::new("sse-keep-alive-interval", "SECS", "the seconds of a chat or completions stream's silence after which an SSE comment (: waiting) goes out, while it waits, its prompt is read or between tokens (vLLM's flag); 0: none").model("1").on(&["serve", "render", "service"]),
    Flag::new("status-file", "FILE", "a file the start writes its state to: ready, or the reason of a refusal").on(&["run", "serve"]),
    Flag::new("stop-timeout", "SECS", "how long an unloaded model's program is given to end on its own (it drains) before it is killed (llama.cpp's router's); 0: killed at once").global("0").on(&["service"]),
    Flag::new("stream-interval", "N", "the tokens a streamed reply's delta carries where its request names no stream_interval (vLLM's flag): the first token's at once, then one delta for each N").model("1").on(&["serve", "render", "service"]),
    Flag::new("temperature", "X", "the default sampling temperature of a request that names none").also(&["temp"]).model("the model's generation_config.json, else 1").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("tls-cert", "FILE", "serve HTTPS with this certificate (PEM, the server's first, then its chain): read again on SIGHUP and when the file changes, for the connections that come after").global("none: plain HTTP").on(&["serve", "render", "service"]),
    Flag::new("tls-client-auth", "MODE", "the clients' certificates: off, optional (checked where one is shown) or required (a client without one the authority signed is refused at the handshake)").global("required with --tls-client-ca, else off").on(&["serve", "render", "service"]),
    Flag::new("tls-client-ca", "FILE", "the authority (PEM) the clients' certificates are checked against").global("none").on(&["serve", "render", "service"]),
    Flag::new("tls-handshakes-per-address", "N", "the most TLS handshakes in flight at once from one address (1,024 in all; at that bound the oldest gives way to a newcomer); 0: no bound of an address's, for a proxy that passes TLS through and is every client's address").global("32").on(&["serve", "render", "service"]),
    Flag::new("tls-key", "FILE", "the private key (PEM) of --tls-cert's certificate").global("none").on(&["serve", "render", "service"]),
    Flag::new("tool-strict", "LEVEL", "how strictly a grammar holds tool calls to their tools' schemas: off, forced (the calls tool_choice forces; others where a tool says strict), function (forced calls so, and every other call's markup and function, its arguments free but a strict tool's) or all (every call, but where every tool says strict false)").model("forced").on(&["serve", "render", "batch", "service"]),
    Flag::new("top-k", "N", "the default top_k of a request that names none (0: no cut)").model("the model's generation_config.json, else 0").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("top-p", "X", "the default top_p of a request that names none").model("the model's generation_config.json, else 1").on(&["run", "serve", "render", "batch", "service"]),
    Flag::new("uds", "PATH", "listen on a Unix socket at PATH, for this account's programs, in place of a port (vLLM's flag): the socket is the owner's alone (mode 0600, from the moment it exists), an old one nobody answers on is replaced, anything else at the path is left and refused, and it is taken away when the server ends; the API, its key and its bounds are as over a port, but a request that manages the server is not taken on it (it comes from no address); --host, --port and --ollama-port are not used, and TLS, --with and Windows are refused").on(&["serve"]),
    Flag::new("users", "N", "how many users the server holds at once").model("4").on(&["serve", "batch", "service", "fit", "bench", "tune"]),
    Flag::new("wait-cap", "SECS", "a request that has waited this long is let in next, before every request that has not, whatever its priority, its key or the order (TensorRT-LLM's waiting_queue_max_wait_s)").model("none").on(&["serve", "service"]),
    Flag::new("waiting-timeout", "SECS", "a sequence that has waited this long for its turn and not run is ended 503, `Request waiting timeout reached.` (SGLang's SGLANG_REQ_WAITING_TIMEOUT); 0: none").model("0 (none)").on(&["serve", "service"]),
    Flag::new("watchdog-timeout", "SECS", "a step of the scheduler that runs this long ends the server: /ready says stuck, the crash record is written and it exits 5, for its supervisor to start it again (SGLang's flag); 0: off").model("300, or 20 times the plan's predicted step where that is longer").on(&["serve", "service"]),
    Flag::new("weights-address", "URL", "this server's address as other computers reach it, or several with commas between them, http://HOST:PORT: with --share-weights, and glyd broker, it answers one that asks for it there or at the address its connection has, and no other; a server tells the first to the broker of --weights-broker (from --host and --port where they say it)").on(&["serve", "broker"]),
    Flag::new("weights-broker", "URL", "the glyd broker at URL (http://HOST:11435): with --share-weights it is told that this server has the model, and with --load-mode stream it is asked who has it, and the weights are read from those servers first").on(&["run", "serve", "batch"]),
    Flag::new("weights-dir", "DIR", "the folder new weights of the served model are loaded from while the server runs, each set in a folder of its own (POST /v1/glyd/update_weights, /v1/glyd/pause and /resume, the account's own); none: off").model("none").on(&["serve"]),
    Flag::new("wide-experts", "", "experimental, with a group of machines (--group-leader; fit: with --collectives nccl): each GPU holds some of a layer's experts whole, in place of a slice of every expert; the penguin level").model("off").on(&["serve", "fit"]),
    Flag::new("write-deadline-max", "SECS", "the most seconds the whole of an answer of a stated length may take to write, whatever its length (see --min-read-rate); 0: no ceiling").global("0").on(&["serve", "service", "render"]),
    Flag::new("yes", "", "take the steps a level that does not load as asked needs, without asking; for glyd tune, write the best it finds").global("off").on(&["run", "serve", "service", "batch", "prepare", "tune"]),
];

// The flags that are a few commands' own (`Cmd::own`), said once here.
const LOSSY: Flag = Flag::new("lossy", "", "the kestrel level, as MODEL:kestrel names it");
const PACK: Flag =
    Flag::new("pack", "MODE|DIR", "the hummingbird level's pack of codes: a mode of the model's published packs (fast, best, precise) or a pack's directory");
const SPLIT: Flag =
    Flag::new("split", "CUTS", "the layers a model is cut at to run over several GPUs, --devices naming the GPU of each part (docs/guide/src/multi-gpu.md)");
const DRAFT: Flag = Flag::new(
    "draft",
    "DIR",
    "a draft model's directory for speculative decoding: a smaller model with the served model's tokenizer, of any family glyd runs, in place of the one found beside the model",
);
const DRAFT_TOKENS: Flag = Flag::new("draft-tokens", "N", "the tokens the draft model proposes a round (8)");
const EXPERT_CACHE: Flag =
    Flag::new("expert-cache", "GIB", "the GPU's memory given to the cache of a mixture of experts' experts that the computer's memory holds");
const CPU_THREADS: Flag = Flag::new(
    "cpu-threads",
    "N",
    "the threads that compute the experts the computer's memory holds (its cores less two); on the CPU backend, the threads of every product (its cores)",
);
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
        args: "[MODEL[:LEVEL]]",
        summary: "chat with a model in the terminal and at one URL",
        detail: "MODEL is a short name (granite4.2, qwen3.8:27b), a Hub id (ORG/NAME), a directory, a GGUF file or a model of Ollama's (ollama:NAME). LEVEL is penguin (lossless), kestrel, linnet, wren or hummingbird; with none, the first that loads on this computer, \
                 said in a line where it is a lossy one. \
                 With no MODEL it opens the one of the last time, or one of those on this computer; where none runs here it offers one, with its size and how long the \
                 download takes, and downloads it only after a yes. At a terminal the same model has a page in the browser too, for this computer alone: http://localhost:8000, \
                 or the next free port. --prompt TEXT answers once and exits: within 2,048 tokens (--max-tokens N), of which the thinking of a model that thinks takes at most half \
                 (--reasoning-budget N: that many, -1 no bound; --no-think: none). Where the service is running the chat goes through it.",
        flags: &[],
        own: &[
            Flag::new("chat", "", "a chat where the standard input is not a terminal: its lines are the turns, not one prompt"),
            CPU_PIN,
            CPU_THREADS,
            DEVICE_PLAN,
            DRAFT,
            DRAFT_TOKENS,
            EXPERT_CACHE,
            HF_TOKEN,
            Flag::new("image", "FILE", "an image read with the prompt, before its text, by a model that reads images (once for each image)"),
            IMAGE_PIXELS,
            LOSSY,
            Flag::new("max-tokens", "N", "the most tokens of that answer (2,048, and never more than the context has left after the prompt)"),
            Flag::new("no-open", "", "with no MODEL: the page is not opened in the browser; its address is said"),
            OFFLOAD_MODE,
            OFFLOAD_PROMOTE,
            OFFLOAD_WINDOW,
            PACK,
            Flag::new("prompt", "TEXT", "answer TEXT once and exit (-p TEXT is the same); with none, a prompt piped in is answered once"),
            SPLIT,
        ],
    },
    Cmd {
        name: "serve",
        args: "MODEL[:LEVEL]",
        summary: "the OpenAI-compatible API and the chat page",
        detail: "Also the Anthropic and Ollama request shapes (docs/serve-api.md). GLYD_API_KEY, in the environment, guards /v1. GLYD_MODEL names the model where none is given on the command line \
                 (a managed platform runs the container with `serve` alone: docs/serve-api.md, Managed platforms). Every flag under Flags below has an environment variable \
                 (GLYD_ and its name) and the config file sets most of them (docs/config.md): a flag goes over the environment, the environment over the file.",
        flags: &[],
        own: &[
            CPU_PIN,
            CPU_THREADS,
            DEVICE_PLAN,
            DRAFT,
            DRAFT_TOKENS,
            EXPERT_CACHE,
            HF_TOKEN,
            IMAGE_PIXELS,
            LOSSY,
            OFFLOAD_MODE,
            OFFLOAD_PROMOTE,
            OFFLOAD_WINDOW,
            PACK,
            Flag::new("page", "DIR", "the chat page in DIR (its chat.html and the files in its web/) in place of the built-in one"),
            SPLIT,
            Flag::new("with", "MODEL", "a second model served beside the first in this process, on --with-port (else the first free port after the first model's)"),
            Flag::new("with-port", "N", "the port of --with's model"),
        ],
    },
    Cmd {
        name: "pull",
        args: "MODEL[:LEVEL | :QUANT]",
        summary: "download a model by name or Hub id",
        detail: "The level's pre-packed repo where there is one, else the release's own weights, which the first run packs. A repo of GGUF files (ORG/NAME-GGUF:Q4_K_M, \
                 or with no quantization named the file glyd run takes) and a quantized checkpoint (AWQ, GPTQ, bitsandbytes, MLX, compressed-tensors, ModelOpt NVFP4) \
                 are downloaded and decoded into the 16-bit copy glyd run reads, as its first run would, said as lossy as the file. Downloads resume and run in parallel. The model's \
                 license is said in one line, as the Hub states it (or that it states none), with the model card's link; its LICENSE, use policy and NOTICE files are \
                 downloaded with it and kept beside what glyd makes of it. A model your token may download is one glyd runs; a gated one it cannot reach is refused, \
                 saying to accept its terms on its page and run glyd login. Behind a proxy or a company's certificate authority, and for a computer with no network: \
                 docs/guide/src/corporate-networks.md.",
        flags: &[],
        own: &[
            HF_TOKEN,
            PACK,
        ],
    },
    Cmd {
        name: "ls",
        args: "",
        summary: "the models downloaded, with their level and size on disk",
        detail: "A model's 16-bit copies decoded from its GGUF files or quantized weights are listed under it, with their size, and LoRA adapters apart, with \
                 their base model. A repo of quantized GGUF files or a quantized checkpoint is said lossy in place of a level (gguf q4_k_m,q8_0, lossy; GPTQ \
                 INT4, lossy): its weights are the files', not the release's. The packed copies made for this GPU are totalled below, and what was made for \
                 models that are not downloaded (their Hub files gone) is listed by the name glyd rm takes. Models that Ollama, LM Studio \
                 and llama.cpp keep on this computer come last, read where they are and never changed: each with what to type for it (ollama:NAME, or a path), or the \
                 reason glyd does not run it. --license adds each model's license as its \
                 downloaded model card states it (- where no card of it is here: glyd pull fetches it); --json gives it always.",
        flags: &[],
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
        flags: &[],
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
        own: &[
            Flag::new("file", "MODELFILE", "the Modelfile (-f MODELFILE is the same)"),
        ],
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
        flags: &[],
        own: &[],
    },
    Cmd { name: "stop", args: "MODEL | --all", summary: "unload a model from the service now", detail: "The service stays. glyd service stop ends the service itself.", flags: &[],
        own: &[] },
    Cmd {
        name: "kv",
        args: "save NAME | restore NAME",
        summary: "save a conversation's KV blocks to a file of glyd serve's --kv-file-dir, or restore them",
        detail: "save NAME asks glyd serve on this computer (--port, 8000 by default) to write the longest start of a conversation it holds to NAME.glydkv in its \
                 --kv-file-dir: the conversation is --prompt TEXT or --messages FILE (a JSON array of chat messages, or a chat request; - is the standard input), \
                 with --cache-salt where its requests had one. restore NAME puts the file's blocks back in the server's host tier, so a request that begins with \
                 them, after a restart too, has them copied back instead of run again. A file of another model, revision or level is refused. The request carries \
                 this account's secret, as glyd stop's.",
        flags: &[],
        own: &[
            Flag::new("cache-salt", "S", "the cache_salt the conversation's requests had: its blocks are named in that scope"),
            Flag::new("messages", "FILE", "the conversation as a JSON array of chat messages, or a chat request (- reads it from the standard input)"),
            Flag::new("prompt", "TEXT", "the conversation as a completions prompt"),
        ],
    },
    Cmd {
        name: "service",
        args: "[install | uninstall | status | start | stop | restart | login on | login off | pin MODEL | unpin MODEL | sleep MODEL | wake MODEL]",
        summary: "the background service: models load on request and unload when idle",
        detail: "With no word it runs in the foreground; install makes it a user unit started at login (systemd, launchd; on Windows a scheduled task of the user's, at logon). start and restart start it as it was installed, and login off keeps it from starting at login (login on lets it, login alone says which). docs/service.md. \
                 The config file (docs/config.md) sets these flags and has a section for each model. pin MODEL keeps a model loaded once it is loaded, and unpin MODEL lets it go \
                 again, while the service runs; with --sleep-memory, sleep MODEL puts a loaded model to sleep now and wake MODEL loads it again. A request's keep_alive (Ollama's field) sets how long its model stays loaded. Over HTTP a request that carries the account's \
                 secret pulls (with --allow-pull), deletes, loads and unloads a model, and GET /v1/glyd/events follows every change; with --allow-unsigned-local an \
                 Ollama client on this computer (ollama pull, ollama rm) needs no secret.",
        flags: &[],
        own: &[
            Flag::new("background", "", "no console window of its own (the scheduled task of Windows starts it so)").dev(),
            HF_TOKEN,
        ],
    },
    Cmd {
        name: "config",
        args: "show | set KEY VALUE [--model NAME] | unset KEY [--model NAME] | keep | path | schema | page",
        summary: "the settings glyd serve and glyd service would start with, and where each comes from",
        detail: "show prints the merged settings: for each, its value and whether a flag, the environment, the config file or the default gives it (flags after the words are read as the \
                 command's own). set writes one key of the file's [global] section, or of a model's own with --model NAME, and unset takes one out, the rest of the file as it was. keep shows a change of the file that another program made and asks, at a terminal, whether to keep it. path prints where the config file is looked for, schema the file's JSON schema (docs/config.schema.json), page its page (docs/config.md).",
        flags: &[],
        own: &[Flag::new("model", "NAME", "with set and unset: the key of this model's own section, which goes over [global]'s for it")],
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
        detail: "The level, where the weights go, the context and the predicted tokens a second. --machine plans for another computer. \
                 --fleet answers how many replicas a workload needs, and on which of the GPU types of --offer (the names --machine takes): the requests a second, the tokens of a request \
                 and the targets in, the replicas, the GPUs and level of each and its users out. Each figure is said to be measured (--measured) or predicted; no fleet is answered from a \
                 prediction outside what the planner's own runs cover (exit 3).",
        flags: &[],
        own: &[
            DRAFT,
            EXPERT_CACHE,
            Flag::new("fleet", "", "the replicas and the GPUs a workload needs, in place of one computer's plan: with --rate, --prompt-tokens, --output-tokens, --offer and a target"),
            Flag::new("headroom", "X", "of --fleet: the share of what a replica carries that is kept free (0.3)"),
            HF_TOKEN,
            Flag::new("itl-ms", "X", "of --fleet: the target for the mean time between a reply's tokens, in milliseconds"),
            LOSSY,
            Flag::new("measured", "LIST", "of --fleet: NAME=WHERE for GPU types of --offer that were measured, WHERE a glyd bench result file or http://HOST:PORT of a running glyd server (its key in GLYD_API_KEY)"),
            Flag::new("offer", "LIST", "of --fleet: the GPU types to choose from, NAME or NAME=PRICE, the names as --machine has them and the price yours, of one GPU an hour"),
            Flag::new("output-tokens", "N", "of --fleet: the tokens a reply has"),
            PACK,
            Flag::new("prompt-tokens", "N", "of --fleet: the tokens a request's prompt has"),
            Flag::new("rate", "X", "of --fleet: the requests that come a second"),
            Flag::new("shared-prefix", "X", "of --fleet: the share of a prompt's tokens that requests have in common and a replica's cache holds, 0 to 1 (0)"),
            SPLIT,
            Flag::new("ttft-ms", "X", "of --fleet: the target for the time to a first token, in milliseconds"),
            Flag::new("write-values", "FILE", "of --fleet: write the answer to FILE as values of the Helm chart, with the bounds and targets of its autoscaling"),
        ],
    },
    Cmd {
        name: "doctor",
        args: "[--short] [--bundle [FILE]] [--no-logs] [--report [MODEL ...]]",
        summary: "what this computer has for running models, each check with the line that fixes it",
        detail: "--bundle writes the same as one file to attach to an issue. --report prints a short report to share in public: the computer's lines, the models named and the latest crash record (glyd run, serve or service ended by a panic or an engine error: written in the state folder, the last 5 kept, GLYD_NO_CRASH_RECORD=1 turns it off), with no folder, token, prompt or other model's name; it is sent nowhere.",
        flags: &[],
        own: &[
            Flag::new("bundle", "[FILE]", "the same as one file to attach to an issue (glyd-doctor-DATE.json where no FILE is named)"),
            Flag::new("no-logs", "", "the bundle without the service's logs"),
            Flag::new("report", "", "a short report to share in public: the computer's lines, the MODELs named after it and the latest crash record"),
            Flag::new("short", "", "a few lines: the GPU, the memory and the disk, and in full only what there is to fix"),
        ],
    },
    Cmd {
        name: "backend",
        args: "[list | fetch [NAME ...] | install FILE | remove NAME | export DIR | retry]",
        summary: "the packages of GPU kernels: what each is worth on this GPU, one fetched, installed from a file or removed",
        detail: "Glyd's GPU code comes as packages, one for each kind of GPU and each CUDA its driver may be of. list asks every package here what it is worth on \
                 this computer's GPUs, each in a process of its own (one that crashes takes nothing else with it), and marks the one used. fetch downloads this \
                 GPU's from the release, or the ones named, or --all; install FILE takes one from a file, for a computer with no network; both hold it to the \
                 SHA-256 this program was built with. remove NAME deletes a fetched one, remove --old those of other versions. export DIR writes this program's \
                 packages as the release's files. A model that stops loading after an update goes on with what loaded it before, and list says so; retry lets it \
                 try the newer one again.",
        flags: &[],
        own: &[
            Flag::new("old", "", "the packages of other versions of Glyd (remove)"),
        ],
    },
    Cmd {
        name: "broker",
        args: "",
        summary: "which servers hold which model, for machines that load it from them",
        detail: "A small server that keeps the addresses of the servers that share their model's files (glyd serve --share-weights --weights-broker URL), and nothing \
                 of the files. A machine that starts the same model with --load-mode stream --weights-broker URL asks it who has the model, and reads the weights \
                 out of those servers' GPU memory, each piece held to the SHA-256 in the model's own list of its pieces (glyd.chunks.json). All of them are given \
                 one key in GLYD_WEIGHTS_KEY, which an address that other computers reach needs; each proves it, and none sends it. Where others reach the broker \
                 through a mapped port or a load balancer, --weights-address says so. It needs no GPU, and keeps what it knows in its memory: after a \
                 restart the servers tell it again within a minute.",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "render",
        args: "[MODEL] --engine URL[,URL...]",
        summary: "serve the API of glyd serve with the model running in other processes: the text here, the tokens there",
        detail: "New. A server with the routes of glyd serve (OpenAI's, Anthropic's, the Responses API) that loads no model and needs no GPU: it holds the tokenizer, the \
                 chat template and the readers of tool calls and reasoning, and sends each request's token ids to an engine, a glyd serve MODEL --engine-api of the same \
                 release and the same model; another is refused by name. With several engines each request goes to the one that runs the fewest of this server's. \
                 MODEL (a folder, or a name on the Hub) is left out where the engine says which it serves; the small files alone are downloaded. The engines' key \
                 is given as GLYD_ENGINE_KEY; a client's own key is not passed on. Images, audio and LoRA adapters are refused here. The config file and the flags' \
                 variables are not read. docs/serve-api.md says the rest.",
        flags: &[],
        own: &[
            Flag::new("engine", "URL[,URL...]", "the engines, each by its scheme, host and port (http://10.0.0.5:8000): glyd serve started with --engine-api"),
        ],
    },
    Cmd {
        name: "keeper",
        args: "[stop]",
        summary: "the weights kept on the GPUs between servers (glyd serve --keep-weights MINUTES); stop lets them go",
        detail: "A server started with --keep-weights leaves its packed weights with a small process, one a GPU, that holds them until no server has used them for \
                 that many minutes. This says what each holds and who uses it; glyd keeper stop ends those that no server uses, and their GPU memory is free.",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "names",
        args: "[update]",
        summary: "the model names (granite4.2, qwen3.8:27b, ...) and their Hub repos; update fetches the latest release's",
        detail: "A name that is not known is looked up once a day in the latest release's manifest (GLYD_NO_REFRESH=1 stops that); the fetched file is checked against the sha256 the release lists.",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "update",
        args: "[VERSION] [--check [--json] | --download | --glyd-code]",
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
                 and the look is never made offline, where CI is set, or for more than two seconds. glyd ps says when a release is staged. --glyd-code moves nothing \
                 of the install: it downloads Glyd Code, the coding agent that glyd code opens, of this glyd's own version, checked as the other files are.",
        flags: &[],
        own: &[
            Flag::new("check", "", "say what is installed, what is staged and what is newest, and change nothing"),
            Flag::new("download", "", "download and check the release into the staging folder, and change nothing of the install"),
            Flag::new("glyd-code", "", "download Glyd Code, the coding agent glyd code opens, of this version"),
        ],
    },
    Cmd {
        name: "tray",
        args: "",
        summary: "Glyd's icon in the menu bar or the system tray: the service, its models and its settings",
        detail: "The program glyd-tray beside this one, started and left to itself: whether the service runs and what is loaded, the chat page, a model loaded, \
                 unloaded, kept loaded, downloaded or deleted, how long an idle model stays, the default model, and what starts at login. One icon for each account. On \
                 Linux it needs a desktop that shows StatusNotifierItem icons (KDE, XFCE, Cinnamon, GNOME with its AppIndicator extension, which Ubuntu has on). \
                 docs/tray.md.",
        flags: &[],
        own: &[Flag::new("print", "", "look at the service once, print the icon's menu as text and end")],
    },
    Cmd { name: "login", args: "", summary: "save a Hugging Face token (for a gated model)", detail: "The token is kept in the Hub client's own file.", flags: &[],
        own: &[] },
    Cmd {
        name: "supports",
        args: "MODEL",
        summary: "whether the engine runs a model, from its config alone",
        detail: "Exit 0 it does, 3 it does not.",
        flags: &[],
        own: &[
            HF_TOKEN,
            LOSSY,
        ],
    },
    Cmd {
        name: "preflight",
        args: "[MODEL[:LEVEL]]",
        summary: "whether the engine will certainly run a model on this computer, before a download",
        detail: "Exit 0 it will, 3 it will not (and why), 1 that could not be told.",
        flags: &[],
        own: &[
            COST_CHUNK,
            Flag::new("costs", "", "the model's cost profile as JSON, as glyd costs prints it, with its flags"),
            DRAFT,
            EXPERT_CACHE,
            COST_GPU_EXPERTS,
            HF_TOKEN,
            COST_HIT,
            COST_LOAD,
            LOSSY,
            COST_NEW,
            NO_GPU,
            PACK,
            COST_PLACEMENT,
            COST_PREDICT,
            COST_PROMPT,
            COST_RAM_EXPERTS,
            COST_RATES,
            SPLIT,
        ],
    },
    Cmd { name: "prepare", args: "MODEL[:LEVEL]", summary: "download a model and pack it for this GPU", detail: "Any model the engine runs, at the level glyd run would load it at (the one given, else the one that fits this computer).", flags: &[],
        own: &[
            DRAFT,
            EXPERT_CACHE,
            HF_TOKEN,
            LOSSY,
            PACK,
            SPLIT,
        ] },
    Cmd { name: "costs", args: "MODEL[:LEVEL] [--predict]", summary: "a model's cost profile and predicted decode speed", detail: "docs/cost-profile.md.", flags: &[],
        own: &[
            COST_CHUNK,
            COST_GPU_EXPERTS,
            HF_TOKEN,
            COST_HIT,
            COST_LOAD,
            COST_NEW,
            NO_GPU,
            COST_PLACEMENT,
            COST_PREDICT,
            COST_PROMPT,
            COST_RAM_EXPERTS,
            COST_RATES,
        ] },
    Cmd { name: "rates", args: "[--dir DIR]", summary: "this computer's memory tiers, measured", detail: "The GPU's memory, the link to it, the main memory and the disk under DIR.", flags: &[],
        own: &[
            Flag::new("dir", "DIR", "a directory whose disk is measured too, and with a packed model in it the engine's own product"),
            Flag::new("mib", "N", "the MiB of the buffer each tier is read over (512)"),
            NO_GPU,
            Flag::new("reps", "N", "the passes over it (10)"),
        ] },
    Cmd {
        name: "bench",
        args: "MODEL[:LEVEL] [--suite gate|bar|full]",
        summary: "the benchmark harness: fixed prompts at fixed concurrencies, the speed as JSON",
        detail: "docs/bench.md. --compare BASE CAND is the regression gate; --bar is the speed bar of a GPU. --ttft-ms and --itl-ms count the requests a second that met those targets \
                 (goodput); --rate sends the requests at a rate, waiting for no reply, and of several rates finds the highest at which enough of them met the targets.",
        flags: &[],
        own: &[
            Flag::new("against", "URL", "measure a server that is running, in place of one the bench starts"),
            Flag::new("api-key-env", "NAME", "the environment variable that holds the key --against's server takes: none is sent unless named (OPENAI_API_KEY is read for https://api.openai.com alone)"),
            Flag::new("bandwidth-gbs", "X", "the GPU's memory bandwidth where the bench's table has no figure for it"),
            Flag::new("bar", "", "A B: the speed bar of a GPU, from two results"),
            Flag::new("bits", "B", "the bits a weight of the level, for the record"),
            Flag::new("burstiness", "X", "with --rate, how the requests come: 1, at random (a Poisson process); less, in bursts; more, evenly; inf, all one gap apart (1)"),
            Flag::new("cc", "M.m", "with --bar, the GPU's compute capability where the result does not say it"),
            Flag::new("compare", "", "BASE CAND: the regression gate, CAND's results against BASE's"),
            DRAFT,
            Flag::new("draft-compare", "", "each load measured with speculative decoding and with --no-draft, and the speedup"),
            Flag::new("engine", "NAME", "the engine --against's server is, for the record (glyd for the server the bench starts)"),
            Flag::new("eval", "SUITE", "questions asked after the loads: gsm8k (or gsm8k:N), tools (whether the model calls the tools it is given), or both with a comma between"),
            EXPERT_CACHE,
            Flag::new("family", "NAME", "with --bar, the model's family where the result does not say it"),
            Flag::new("floor", "X", "with --compare, the least share of a change that is not noise (0.003)"),
            Flag::new("good-share", "X", "with a target, the share of the requests that must meet it for a rate to pass (0.9)"),
            Flag::new("gpu-name", "NAME", "with --bar, the GPU's name where the result does not say it"),
            Flag::new("history", "DIR", "with --compare, earlier results on the same GPU and model, for the spread from one session to another"),
            Flag::new("itl-ms", "X", "the target for the mean time between a reply's tokens, in milliseconds: the result says how many requests met it (goodput)"),
            Flag::new("kl-max", "X", "with --compare and --quality, the largest mean KL that passes (0.005)"),
            Flag::new("label", "TEXT", "a label kept in the result"),
            Flag::new("loads", "LIST", "the loads by hand: KIND:USERS, as short:1,4k:8, or KIND+RATErps:REQUESTS, as talk+4rps:200"),
            Flag::new("max-tokens", "N", "the tokens of each reply (128)"),
            Flag::new("model", "NAME", "the model's name in the requests to --against's server"),
            Flag::new("noise", "X", "with --bar, the share of a speed that is noise (0.03)"),
            Flag::new("out", "FILE", "where the result is written (else the standard output)"),
            Flag::new("own-glyd", "", "with --against http://127.0.0.1:PORT: the key is sent to a program that has proved on that connection to be this account's own Glyd"),
            Flag::new("params", "B", "the model's parameters, in billions, for the record"),
            Flag::new("quality", "", "the next-token distribution after 48 prefixes of one text, kept in the result"),
            Flag::new("quality-ref", "FILE", "a result whose distribution the KL is taken against"),
            Flag::new("quiet", "", "no line for each round"),
            Flag::new("rate", "LIST", "the requests sent at this many a second, waiting for no reply: 4; 1,2,4, each; or 1..32, a search for the highest that passes"),
            Flag::new("released", "DATE", "with --bar, the model's release date where the result does not say it"),
            Flag::new("report", "DIR", "the results in DIR as one table"),
            Flag::new("requests", "N", "with --rate, the requests of each load at each rate (100, or what --loads says)"),
            Flag::new("runs", "N", "the rounds of each load (5; 1 with --rate)"),
            Flag::new("seed", "N", "what the prompts, their lengths and the times they come at are made from (1000)"),
            Flag::new("send-key-over-http", "", "send --against's key over plain http to a server that is not on this computer, where anyone on the way can read it"),
            Flag::new("source", "REPO", "the model the weights came from, for the record"),
            Flag::new("stale-ok", "", "with --bar, results of a model released more than 6 months ago are taken"),
            Flag::new("suite", "NAME", "the loads: gate (the default), bar, full, occupancy, ... (docs/bench.md)"),
            Flag::new("synthetic", "X", "with --compare, CAND's speeds scaled by X first: the gate's own check"),
            Flag::new("title", "TEXT", "the title of --report's table"),
            Flag::new("ttft-ms", "X", "the target for the time to a first token, in milliseconds: the result says how many requests met it (goodput)"),
            Flag::new("warmup", "N", "the rounds run first and not counted (1)"),
            Flag::new("weights-gib", "GIB", "the weights' size where the server does not say it"),
            Flag::new("z", "X", "with --compare, the deviations of the spread that are noise (3)"),
        ],
    },
    Cmd {
        name: "tune",
        args: "MODEL[:LEVEL]",
        summary: "the settings that are fastest for a model here, found by trying them",
        detail: "Serves the model with drafting and without, at the chat lengths that suit this computer, times each twice in turns, and offers the fastest that keeps the quality, the chat \
                 length and the places you have. It asks before it writes anything, and writes the model's own section of the config file. Another level is never offered. glyd fit \
                 reckons; this measures, so it takes the graphics card for a few minutes: the background service's idle models make way and are loaded again.",
        flags: &[],
        own: &[
            Flag::new("for", "WHAT", "what is timed: chat, one person's replies; code, a coding agent's long prompts and edits; many, --users N people at once (chat)"),
            Flag::new("minutes", "N", "about how long it may take (4); the last setups are left out where the time is short"),
            Flag::new("undo", "", "put the model's section of the config file back as it was before"),
        ],
    },
    Cmd {
        name: "batch",
        args: "MODEL[:LEVEL] IN OUT",
        summary: "run a file of requests in OpenAI's batch format and write their answers to a file",
        detail: "IN holds one JSON object a line: custom_id (each line its own), method POST, url (/v1/chat/completions, /v1/completions, /v1/responses, \
                 /v1/embeddings, /v1/rerank or /v1/score) and body, the request as the API takes it. MODEL is loaded as glyd serve loads it (its flags, \
                 GLYD_ variables and config file), on a port of 127.0.0.1 under a key only the run has, and each line goes to that server's own handler: \
                 its answer is the API's for the same request, and its scheduler runs as many lines at once as its plan holds (--users N asks for more). \
                 OUT gets a line for each request answered (custom_id, response with status_code, request_id and body), in the order the answers come; a \
                 request answered with an error, or not sent (a url it does not take, stream true), is a line of the errors file (--errors FILE, else \
                 OUT's name with .errors.jsonl), and the run goes on. A run that was stopped (Ctrl-C, a kill, a server gone) and is started again with the \
                 same files sends only the lines neither file answers, so no custom_id is written twice. A line on the standard error says how far it is. \
                 Exit status 0: every line answered; 2: every line has a line, some in the errors file; 1: the run did not finish. --against URL sends the \
                 file to a server that is running, any OpenAI-compatible one, in place of loading MODEL: glyd batch --against URL IN OUT. A key goes to \
                 it only from the variable --api-key-env names (OPENAI_API_KEY is read for https://api.openai.com alone), over https or to this \
                 computer; over plain http to another computer only with --send-key-over-http.",
        flags: &[],
        own: &[
            Flag::new("against", "URL", "send the file to a server that is running (http://HOST:PORT), in place of a model loaded here"),
            Flag::new("api-key-env", "NAME", "the environment variable that holds the key --against's server takes: none is sent unless named (OPENAI_API_KEY is read for https://api.openai.com alone)"),
            Flag::new(
                "by-prefix",
                "",
                "send the lines in the order of their prompts' text, so that lines that begin alike run together and reuse what the cache keeps",
            ),
            CPU_THREADS,
            DRAFT,
            DRAFT_TOKENS,
            Flag::new("errors", "FILE", "where the lines that failed are written (OUT's name with .errors.jsonl in place of .jsonl)"),
            EXPERT_CACHE,
            HF_TOKEN,
            IMAGE_PIXELS,
            Flag::new("in-flight", "N", "the requests sent at once (twice what the server runs at once, as it says; 16 where it does not)"),
            LOSSY,
            PACK,
            Flag::new("send-key-over-http", "", "send --against's key over plain http to a server that is not on this computer, where anyone on the way can read it"),
            SPLIT,
        ],
    },
    Cmd {
        name: "connect",
        args: "[TOOL]",
        summary: "the programs that can use the models of this computer, and what each needs for it",
        detail: "Alone it lists the tools it knows: which are on this computer, and which of them are connected to a Glyd server that runs. With a TOOL it prints the lines to paste, for the OpenAI SDKs, Claude Code, Ollama's clients, Open WebUI, Continue, coding agents (OpenCode, Codex, Qwen Code, Kilo Code, Cline, \
                 Goose, Pi, Hermes Agent, aider) and curl; nothing is changed. With --write they go into the tool's own file: what changes is shown, your other \
                 settings and the default model you chose stay, the file as it was is kept beside it, and no key is written. With --check the server is asked what the tool will ask it. A server with \
                 --tls-cert is found over HTTPS with --tls-ca FILE, the authority that signed its certificate (it is checked for the address asked); the lines \
                 then say https and name the file to trust.",
        flags: &[],
        own: &[
            Flag::new("check", "", "ask whether TOOL will work (the tools of --write): the server, the key, the tool's file, the context, and one tool call; a line for each, with what mends it"),
            Flag::new("disconnect", "", "take Glyd out of TOOL's settings file again: the file is given back as it was before --write, and where you have changed it since, only Glyd's lines go"),
            Flag::new("tls-ca", "FILE", "the authority (PEM) that signed the server's certificate: the server is looked for over HTTPS"),
            Flag::new("write", "", "put the lines into TOOL's own settings file (codex, opencode, kilo, pi, qwen-code, goose, continue, hermes)"),
        ],
    },
    Cmd {
        name: "mcp",
        args: "",
        summary: "the models of this computer as tools for a coding agent or a desktop app",
        detail: "A tool server of the Model Context Protocol, which the agent starts itself and speaks with on its standard input and output; no port is opened. In Claude Code: \
                 claude mcp add glyd -- glyd mcp. Its tools list the models that are here and that run, ask one, embed texts and plan a model. They reach this account's glyd \
                 serve and background service (--port), download nothing, and unless a flag allows it read no file and neither start nor stop a model. A server with an API \
                 key needs GLYD_API_KEY in the environment the agent gives glyd mcp.",
        flags: &[],
        own: &[
            Flag::new("allow-start", "", "the tools may load a model through the background service, and unload one"),
            Flag::new("images", "FOLDER", "the tools may send a PNG or JPEG of this folder, and of those in it, to a model that reads images"),
        ],
    },
    Cmd {
        name: "code",
        args: "[MODEL] [-- WORDS] | --remove",
        summary: "a coding agent in this folder, on a model that runs on this computer",
        detail: "The agent is Glyd Code: Glyd's own build of OpenCode (https://opencode.ai, MIT), a project of its own that neither makes it nor stands behind it. It is \
                 downloaded once, on a yes, and checked as Glyd's other files are; it asks nothing of the network by itself, and keeps its settings and conversations \
                 in folders of its own. An OpenCode that is installed here is opened where Glyd Code is not wanted (say no) or where nobody is there to ask, with the \
                 model given to it and none of its files changed. A server or the background service that runs here already is used, once it has proved that it is \
                 this account's; else MODEL is served for as long as the agent is open. MODEL is a name; a folder or a file is written as a path, as in ./NAME. With \
                 none it opens on the model it worked on last, else on one of this computer's, or asks whether to download one. Glyd Code lists every model of \
                 this computer that calls tools, and choosing one loads it. WORDS go to the agent as they are (--auto, --prompt TEXT, run TASK), but for those that would replace the model, the server or the \
                 folder; -- --session ID goes on with a conversation, and the line to do so is printed when it ends.",
        flags: &[],
        own: &[
            Flag::new("dir", "FOLDER", "the folder to work in (this one)"),
            Flag::new("remove", "", "take Glyd Code's program away again; its settings and conversations stay"),
            Flag::new("web", "", "the page in the browser of an OpenCode that is installed here, in place of the screen in this terminal"),
        ],
    },
    Cmd {
        name: "verify",
        args: "MODEL | PATH",
        summary: "check a model's packed weights bit for bit",
        detail: "Every packed tensor is decoded and held to the SHA-256 the pack says; first, where the pack has a list of its pieces (glyd.chunks.json), every byte of \
                 its weight files is held to that. A model name is the engine's; a file or directory of packed weights is glyd-gpu's.",
        flags: &[],
        own: &[],
    },
    Cmd {
        name: "pack",
        args: "MODEL OUT --level LEVEL",
        summary: "a model saved in the folder OUT at a lossy level, by --calibrate with codes chosen for the model's own inputs",
        detail: "OUT is a folder that glyd run, serve and verify take as MODEL. With --calibrate the model first reads some texts on the GPU, and each matrix's \
                 codes are chosen so that its products of what it was given change least; the pack has the size of a plain one. The \
                 embedding, the output layer, a draft head, the experts of a model that narrows their input (Nemotron 3 Super) and any expert \
                 that no token of the texts chose keep the nearest codes, and the command says which. Without --level the command is the glyd-gpu \
                 program's, which the release's install does not include (cargo install --git \
                 https://github.com/surya-koritala/Glyd glyd-gpu). glyd run packs a model for this computer's GPU by itself.",
        flags: &[],
        own: &[
            Flag::new("calibrate", "", "choose the codes by what the model's matrices are given as it reads some texts (on the GPU; off unless asked for)"),
            Flag::new("level", "LEVEL", "the level of the save: kestrel (six bits a weight), linnet (five) or wren (four)"),
            Flag::new(
                "parts",
                "TABLE",
                "the level of each kind of part, KIND=LEVEL by commas: mlp=wren,rest=kestrel (the kinds: shared, mlp, attention, recurrent, embedding, head and rest, which is needed; the routed experts are at --level)",
            ),
            Flag::new("texts", "FILE", "the texts of --calibrate: a JSON list of lists of the model's token ids, in place of the ones glyd has"),
            Flag::new("threads", "N", "the processor's threads that pack (16)"),
        ],
    },
    Cmd {
        name: "cluster",
        args: "COMMAND",
        summary: "one model across computers: up, join, status, trace, bench, ls, leave and the rest of the cluster tool (glyd cluster --help)",
        detail: "A machine joins only after the operator's yes on the first one; machines then speak TLS 1.3, each checking the other's certificate. glyd cluster up --model M --machines 2 on the first machine, glyd cluster join on the second: it finds the first on the local network (announced only while it waits, on TCP 9743; --no-announce to not), both screens show the same check words, and a yes on both lets it in (join --at ADDRESS where nothing is found, or the codes carried by hand). It uses its own copy of the model (--model M names one) or takes the first machine's files; glyd cluster status shows the machines, the layers each holds and what they do now, glyd cluster trace where the time of the last requests went, glyd cluster bench measures the cluster as glyd bench measures a server, glyd cluster ls lists the members, glyd cluster leave leaves. These were the starlings program's commands (same words, same state directory).",
        flags: &[],
        own: &[],
    },
];

/// Exit statuses, one table for the help and the man page.
pub const EXIT: &[(&str, &str)] = &[("0", "done"), ("1", "an error"), ("3", "not supported (glyd supports MODEL: the engine does not run it)")];

/// A flag of the engine's development commands (glyd-engine's checks and benches, which `CMDS` does not have): how they read it, a value or a switch, and
/// the commands among them that read it the other way.
pub struct DevFlag {
    pub name: &'static str,
    /// `--NAME VALUE` (true), or `--NAME` alone, the next word not its value (false).
    pub value: bool,
    /// The development commands that read it the other way (`packcheck --engine` is a switch where `bench --engine NAME` names an engine).
    pub but: &'static [&'static str],
}

impl DevFlag {
    const fn value(name: &'static str) -> DevFlag {
        DevFlag { name, value: true, but: &[] }
    }

    const fn switch(name: &'static str) -> DevFlag {
        DevFlag { name, value: false, but: &[] }
    }

    const fn but(self, but: &'static [&'static str]) -> DevFlag {
        DevFlag { but, ..self }
    }
}

/// Every flag the engine's development commands read that the table's commands do not, each once, in the order of the names; and a flag of the table that a
/// development command reads otherwise than the table's commands do (`report`: `tiercheck --report` is a switch). glyd-engine's test
/// `every_flag_the_sources_read_is_known` holds it to the flags the sources read, and says the line to add for one that is not here.
pub const DEV_COMMAND_FLAGS: &[DevFlag] = &[
    DevFlag::value("a"),
    DevFlag::value("across"),
    DevFlag::value("after"),
    DevFlag::value("b"),
    DevFlag::switch("bar").but(&["quality"]),
    DevFlag::value("before"),
    DevFlag::switch("best"),
    DevFlag::value("bf16-pct"),
    DevFlag::value("block"),
    DevFlag::value("blocks"),
    DevFlag::value("bound"),
    DevFlag::value("boundary"),
    DevFlag::value("box"),
    DevFlag::value("buf"),
    DevFlag::value("busy"),
    DevFlag::switch("by-layers"),
    DevFlag::switch("calibrate").but(&["ceiling"]),
    DevFlag::switch("calibrated"),
    DevFlag::switch("card"),
    DevFlag::value("case"),
    DevFlag::switch("cb2"),
    DevFlag::switch("chain"),
    DevFlag::value("check"),
    DevFlag::value("choice"),
    DevFlag::value("chunks"),
    DevFlag::value("codes"),
    DevFlag::value("cold"),
    DevFlag::value("cols"),
    DevFlag::value("conns"),
    DevFlag::switch("copy"),
    DevFlag::value("copytest"),
    DevFlag::switch("cpu-backend"),
    DevFlag::value("cpu-dump"),
    DevFlag::switch("cpu-ref"),
    DevFlag::value("cut"),
    DevFlag::switch("cut-back"),
    DevFlag::value("cuts").but(&["skinnybench"]),
    DevFlag::value("date"),
    DevFlag::switch("decode"),
    DevFlag::switch("decoded"),
    DevFlag::value("dense"),
    DevFlag::value("depth"),
    DevFlag::value("dims"),
    DevFlag::value("dirs"),
    DevFlag::switch("draft-head"),
    DevFlag::switch("draft-model"),
    DevFlag::switch("drafter"),
    DevFlag::value("draws"),
    DevFlag::value("dump"),
    DevFlag::value("eff"),
    DevFlag::switch("encode"),
    DevFlag::value("engine").but(&["packcheck"]),
    DevFlag::value("engines"),
    DevFlag::switch("errors"),
    DevFlag::value("evals"),
    DevFlag::value("evals-script"),
    DevFlag::value("every-token"),
    DevFlag::switch("exact"),
    DevFlag::value("exchange-us"),
    DevFlag::switch("expect-apart"),
    DevFlag::value("expert"),
    DevFlag::value("experts"),
    DevFlag::value("factor"),
    DevFlag::value("fills"),
    DevFlag::value("fixed-us"),
    DevFlag::value("fixtures"),
    DevFlag::value("floor").but(&["storecheck", "usercheck"]),
    DevFlag::value("fmt"),
    DevFlag::value("fmts"),
    DevFlag::switch("fp8").but(&["ceiling"]),
    DevFlag::switch("fp8-coded"),
    DevFlag::value("from"),
    DevFlag::value("gain"),
    DevFlag::value("gap-us"),
    DevFlag::value("gathers"),
    DevFlag::switch("gguf"),
    DevFlag::value("gib"),
    DevFlag::value("given"),
    DevFlag::switch("glm"),
    DevFlag::value("glyd"),
    DevFlag::switch("gpu"),
    DevFlag::value("gpus"),
    DevFlag::switch("hb"),
    DevFlag::value("head-rows"),
    DevFlag::value("heads"),
    DevFlag::switch("held"),
    DevFlag::switch("help"),
    DevFlag::value("hi"),
    DevFlag::value("home"),
    DevFlag::value("host-bytes"),
    DevFlag::switch("huge"),
    DevFlag::value("ids"),
    DevFlag::switch("ignore-eos"),
    DevFlag::switch("inputs"),
    DevFlag::switch("join"),
    DevFlag::value("k"),
    DevFlag::value("kernel"),
    DevFlag::switch("kernels"),
    DevFlag::value("kl"),
    DevFlag::switch("kv-host"),
    DevFlag::switch("kv12"),
    DevFlag::switch("last"),
    DevFlag::value("latent"),
    DevFlag::value("layer"),
    DevFlag::value("layers"),
    DevFlag::value("layers-every"),
    DevFlag::value("layout"),
    DevFlag::value("least"),
    DevFlag::value("lengths"),
    DevFlag::value("lens"),
    DevFlag::value("levels"),
    DevFlag::switch("list-cases"),
    DevFlag::switch("load").but(&["stackcheck"]),
    DevFlag::value("logprobs"),
    DevFlag::value("long"),
    DevFlag::switch("lookup"),
    DevFlag::value("lora").but(&["kindcheck"]),
    DevFlag::switch("lost"),
    DevFlag::value("m"),
    DevFlag::value("max"),
    DevFlag::value("maximum"),
    DevFlag::value("mb"),
    DevFlag::value("minimum"),
    DevFlag::value("mirostat"),
    DevFlag::value("misses"),
    DevFlag::switch("mla"),
    DevFlag::value("mlx"),
    DevFlag::value("mode"),
    DevFlag::value("models"),
    DevFlag::value("modes"),
    DevFlag::value("moe"),
    DevFlag::value("n"),
    DevFlag::value("name"),
    DevFlag::switch("no-check"),
    DevFlag::switch("no-graph"),
    DevFlag::switch("no-mla"),
    DevFlag::switch("no-side"),
    DevFlag::switch("no-speed"),
    DevFlag::switch("no-stream"),
    DevFlag::switch("no-weights"),
    DevFlag::value("none"),
    DevFlag::value("note"),
    DevFlag::value("of"),
    DevFlag::switch("one"),
    DevFlag::value("only"),
    DevFlag::value("ops"),
    DevFlag::switch("p2p"),
    DevFlag::value("pair-ms"),
    DevFlag::value("pairs"),
    DevFlag::value("passes"),
    DevFlag::switch("patches"),
    DevFlag::switch("peaked"),
    DevFlag::switch("pin"),
    DevFlag::value("pixels"),
    DevFlag::value("places"),
    DevFlag::switch("plain"),
    DevFlag::value("plan").but(&["storebench"]),
    DevFlag::value("plant"),
    DevFlag::switch("poor-rate"),
    DevFlag::value("pos"),
    DevFlag::value("positions"),
    DevFlag::switch("precise"),
    DevFlag::switch("predict-only"),
    DevFlag::value("prefill"),
    DevFlag::value("prefix"),
    DevFlag::value("prefixes"),
    DevFlag::value("probe"),
    DevFlag::switch("prof"),
    DevFlag::value("prompts"),
    DevFlag::switch("prompts-first"),
    DevFlag::switch("public"),
    DevFlag::switch("puzzle"),
    DevFlag::value("quality-floor"),
    DevFlag::switch("random-tokens"),
    DevFlag::switch("rate"),
    DevFlag::value("read"),
    DevFlag::value("reads"),
    DevFlag::switch("real"),
    DevFlag::switch("record").but(&["ggufmap", "intake", "usercheck"]),
    DevFlag::value("records"),
    DevFlag::switch("ref"),
    DevFlag::value("ref-dir"),
    DevFlag::value("ref-from"),
    DevFlag::switch("refuse"),
    DevFlag::value("refused"),
    DevFlag::switch("remade"),
    DevFlag::value("repo"),
    DevFlag::value("report").but(&["tiercheck"]),
    DevFlag::value("resident"),
    DevFlag::value("rest"),
    DevFlag::value("reuse"),
    DevFlag::value("revision"),
    DevFlag::switch("rgb"),
    DevFlag::value("rounding"),
    DevFlag::value("rounds"),
    DevFlag::value("rows"),
    DevFlag::switch("same"),
    DevFlag::switch("samples"),
    DevFlag::value("scan"),
    DevFlag::switch("score").but(&["dsv4gen"]),
    DevFlag::value("scratch"),
    DevFlag::switch("sequence").but(&["floortrace"]),
    DevFlag::switch("servable"),
    DevFlag::value("serve-mode"),
    DevFlag::value("sessions"),
    DevFlag::value("shapes"),
    DevFlag::value("share"),
    DevFlag::switch("shared-tile"),
    DevFlag::value("side"),
    DevFlag::switch("sidecar"),
    DevFlag::switch("sim"),
    DevFlag::value("skew"),
    DevFlag::value("slots"),
    DevFlag::value("snap"),
    DevFlag::switch("speed"),
    DevFlag::switch("stacked"),
    DevFlag::value("stagger"),
    DevFlag::value("stats"),
    DevFlag::value("steps"),
    DevFlag::value("synthetic").but(&["calibrate-experts"]),
    DevFlag::value("t0-moe-us"),
    DevFlag::value("t0-us"),
    DevFlag::switch("table"),
    DevFlag::switch("tables"),
    DevFlag::value("tasks"),
    DevFlag::switch("ties"),
    DevFlag::value("tiles"),
    DevFlag::switch("time"),
    DevFlag::value("times"),
    DevFlag::value("together"),
    DevFlag::value("tokens"),
    DevFlag::value("top"),
    DevFlag::value("tp"),
    DevFlag::value("tries"),
    DevFlag::value("truth"),
    DevFlag::value("units"),
    DevFlag::value("url"),
    DevFlag::value("usage"),
    DevFlag::value("value"),
    DevFlag::switch("values"),
    DevFlag::switch("verbose"),
    DevFlag::switch("version"),
    DevFlag::value("vocab"),
    DevFlag::value("wait"),
    DevFlag::value("warm"),
    DevFlag::value("ways"),
    DevFlag::switch("whole"),
    DevFlag::switch("whole-rows"),
    DevFlag::value("widths"),
    DevFlag::value("worker-exe"),
    DevFlag::switch("workers"),
    DevFlag::value("worst"),
];

/// The line of `DEV_COMMAND_FLAGS` for `name`, where it has one.
pub fn dev_flag(name: &str) -> Option<&'static DevFlag> {
    DEV_COMMAND_FLAGS.iter().find(|f| f.name == name)
}

/// Whether `--name` takes the next word as its value where `command` (the first word; None where there is none) reads it: as the table says for a command
/// that takes it; else as its line of `DEV_COMMAND_FLAGS` says (the other way for a command it names); else a value, but a switch where every command that
/// takes it reads it as one.
pub fn takes_value(command: Option<&str>, name: &str) -> bool {
    if let Some(f) = command.and_then(cmd).and_then(|c| c.all_flags().find(|f| f.is(name))) {
        return !f.value.is_empty();
    }
    if let Some(d) = dev_flag(name) {
        return d.value != command.is_some_and(|c| d.but.contains(&c));
    }
    let mut taken = FLAGS.iter().chain(CMDS.iter().flat_map(|c| c.own)).filter(|f| f.is(name)).peekable();
    taken.peek().is_none() || taken.any(|f| !f.value.is_empty())
}

/// Every name a flag is taken by: the table's flags (with their other names) and the development commands'.
pub fn every_name() -> impl Iterator<Item = &'static str> {
    let table = FLAGS.iter().chain(CMDS.iter().flat_map(|c| c.own)).flat_map(|f| std::iter::once(f.name).chain(f.also.iter().copied()));
    table.chain(DEV_COMMAND_FLAGS.iter().map(|d| d.name))
}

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

/// `text` cut into lines of at most `width` characters, between words.
fn lines_of(text: &str, width: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(l) if l.chars().count() + 1 + word.chars().count() <= width => {
                l.push(' ');
                l.push_str(word);
            }
            _ => lines.push(word.to_string()),
        }
    }
    lines
}

/// The command lines of `glyd --help` and `glyd help --all`: each command with its summary beside it, within 80 columns.
pub fn overview() -> String {
    let mut s = String::new();
    for c in CMDS {
        let usage = lines_of(&format!("glyd {} {}", c.name, c.args), 74).join("\n      ");
        let summary = lines_of(c.summary, 44).join(&format!("\n{:36}", ""));
        // (a command line longer than its column has the summary under it)
        let gap = if usage.len() <= 32 { " ".repeat(34 - usage.len()) } else { format!("\n{:36}", "") };
        s.push_str(&format!("  {usage}{gap}{summary}\n"));
    }
    s
}

/// What `glyd` alone and `glyd help` say (`first_screen`): the commands a new user needs, by what they are for, each in a few words (the table's summaries are the
/// whole list's and the manual page's).
#[allow(clippy::type_complexity)]
const FIRST: &[(&str, &[(&str, &str, &str)])] = &[
    (
        "Run a model",
        &[
            ("run", "", "chat with a model, in this terminal and in a browser"),
            ("serve", "MODEL", "the OpenAI-compatible API and the chat page"),
            ("code", "[MODEL]", "a coding agent in this folder, on a local model"),
            ("connect", "[TOOL]", "what to give a program so that it uses that server"),
        ],
    ),
    (
        "The models on this computer",
        &[
            ("pull", "MODEL", "download a model"),
            ("ls", "", "the models downloaded (--all: the ones to choose from)"),
            ("rm", "MODEL", "remove a model, and what was made from it"),
        ],
    ),
    (
        "This computer",
        &[
            ("fit", "MODEL", "what a run would do here, before any download"),
            ("doctor", "", "what is here for running models, and how to fix it"),
            ("service", "", "the background service: models load on request"),
            ("update", "", "move glyd to the latest release"),
        ],
    ),
];

/// The first screen, within 80 columns: `FIRST`'s commands and how to see the rest. `engine`: an engine is here (linked, or a program of its own); where there is
/// none, this program compresses files, and says so and how to get the engine.
pub fn first_screen(engine: bool) -> String {
    let row = |usage: &str, text: &str| format!("  {:<24}{text}\n", usage.trim_end());
    let mut s = String::new();
    if engine {
        s.push_str("Glyd: LLM weights compressed without loss, and the engine that runs them\n");
        for (title, commands) in FIRST {
            s.push_str(&format!("\n{title}\n"));
            s.extend(commands.iter().map(|(name, args, text)| row(&format!("glyd {name} {args}"), text)));
        }
        s.push_str("\nMODEL is a short name (granite4.2:3b) or a Hugging Face repo (ORG/NAME).\n\n");
    } else {
        s.push_str(
            "Glyd: compression for files. This program has no engine to run models with:\n`glyd run MODEL` says how to get one here.\n\nFiles\n  \
             glyd compress FILE -o FILE.glyd\n  glyd decompress FILE.glyd -o FILE\n\n",
        );
        s.push_str(&row("glyd help compress", "the levels, and every option"));
    }
    s.push_str(&row("glyd help COMMAND", "more of one command, and its flags"));
    s.push_str(&row("glyd help --all", if engine { "every command, and the options for files" } else { "every command" }));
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
    let shared: Vec<&Flag> = c.shared().collect();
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
    if (command, f) == ("run", "host") {
        return Some(format!(
            "{prog} run: --host is not a flag of this command, whose page is for this computer alone. {prog} serve MODEL --host ADDRESS gives other computers the page and \
             the API. {prog} help run lists this command's flags"
        ));
    }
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
    ("service", &["install", "uninstall", "status", "start", "stop", "restart", "login", "pin", "unpin", "sleep", "wake"]),
    ("config", &["show", "set", "unset", "path", "schema", "page"]),
    ("completion", SHELLS),
    ("names", &["update"]),
    ("kv", &["save", "restore"]),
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
pub fn json_str(t: &str) -> String {
    let mut o = String::from("\"");
    for c in t.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if c.is_control() => o.push_str(&format!("\\u{:04x}", c as u32)),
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
    s.push_str("      \"additionalProperties\": {\"$ref\": \"#/$defs/model\"}\n    },\n");
    let rows = |keys: &[McpKey], pad: &str| -> String {
        keys.iter()
            .map(|k| format!("{pad}{}: {{{}, \"description\": {}}}", json_str(k.name), k.holds.1, json_str(&capital(k.text))))
            .collect::<Vec<_>>()
            .join(",\n")
    };
    s.push_str("    \"mcp\": {\n      \"type\": \"object\",\n      \"description\": \"Tool servers (Model Context Protocol) whose tools the server offers the model and runs itself. Without this section there are none.\",\n");
    s.push_str("      \"additionalProperties\": false,\n      \"properties\": {\n");
    s.push_str(&rows(MCP_KEYS, "        "));
    s.push_str(",\n        \"servers\": {\n          \"type\": \"object\",\n          \"description\": \"A section for each tool server, by the name its tools are told under: [mcp.servers.NAME].\",\n          \"additionalProperties\": {\n            \"type\": \"object\",\n            \"additionalProperties\": false,\n            \"properties\": {\n");
    s.push_str(&rows(MCP_SERVER_KEYS, "              "));
    s.push_str("\n            }\n          }\n        }\n      }\n    }\n  },\n  \"$defs\": {\n    \"model\": {\n      \"type\": \"object\",\n      \"additionalProperties\": false,\n      \"properties\": {\n");
    s.push_str(&props(true, "        "));
    s.push_str("\n      }\n    }\n  }\n}\n");
    s
}

/// A key of `[mcp]` or of one of its servers' sections, which are no flags (glyd-engine/src/mcp.rs reads them): what it holds, in the page's words and in the
/// schema's, and what holds where it is not given.
struct McpKey {
    name: &'static str,
    holds: (&'static str, &'static str),
    default: &'static str,
    text: &'static str,
}

const fn mcp(name: &'static str, holds: (&'static str, &'static str), default: &'static str, text: &'static str) -> McpKey {
    McpKey { name, holds, default, text }
}

const TEXT: (&str, &str) = ("a string", "\"type\": \"string\"");
const TEXTS: (&str, &str) = ("a list of strings", "\"type\": \"array\", \"items\": {\"type\": \"string\"}");
const TABLE: (&str, &str) = ("a table of strings", "\"type\": \"object\", \"additionalProperties\": {\"type\": \"string\"}");
const WHOLE: (&str, &str) = ("an integer", "\"type\": \"integer\"");

const MCP_KEYS: &[McpKey] = &[
    mcp("max_calls", WHOLE, "16", "the most calls run for one request, 1 to 1000"),
    mcp("max_seconds", WHOLE, "300", "the seconds from a request's start in which its calls are run, 1 to 86400"),
    mcp("max_bytes", WHOLE, "262144", "the most bytes of results one request's calls may bring, 1024 to 67108864"),
];

const MCP_SERVER_KEYS: &[McpKey] = &[
    mcp(
        "command",
        TEXT,
        "none",
        "the program to start, which speaks the protocol on its standard input and output. A name is looked for in PATH; no shell reads it",
    ),
    mcp("args", TEXTS, "none", "the program's arguments, each as it is"),
    mcp("env", TABLE, "none", "variables the program is given beside the few it always has (PATH, HOME, the language, the folder for temporary files)"),
    mcp("pass_env", TEXTS, "none", "names of variables of Glyd's own environment that the program is given too; none that begins with GLYD_"),
    mcp("cwd", TEXT, "Glyd's", "the directory the program is started in"),
    mcp("url", TEXT, "none", "in place of a command: the address of a server that speaks the protocol over HTTP. A redirect is not followed"),
    mcp("headers", TABLE, "none", "headers sent to that address with each message"),
    mcp("token_env", TEXT, "none", "the variable of Glyd's environment that holds the token sent to that address (`Authorization: Bearer`)"),
    mcp("tools", TEXTS, "no tool", "the names of the tools the model may call; `[\"*\"]` is every tool the server has"),
    mcp("timeout", WHOLE, "30", "the seconds one call may take, 1 to 3600"),
];

const MCP_INTRO: &str = r#"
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

"#;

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
        let unset = if k.kind == Kind::Switch { "true" } else { "none" };
        s.push_str(&format!("| `{}` | none | none | {} | {unset} | {} |\n", k.name, kind_words(k.kind), cell(&capital(k.text))));
    }
    s.push_str("\n## The keys of a model's section\n\n`[model.\"NAME\"]` takes these, each over `[global]`'s for that model; the others are the server's own and stay in `[global]`.\n\n");
    s.push_str("| Key | Holds | What |\n| :--- | :--- | :--- |\n");
    for k in MODEL_KEYS {
        s.push_str(&format!("| `{}` | {} | {} |\n", k.name, kind_words(k.kind), cell(&capital(k.text))));
    }
    for f in file_flags(true) {
        s.push_str(&format!("| `{}` | {} | {} |\n", f.key(), kind_words(f.kind()), cell(&capital(f.text))));
    }
    s.push_str(MCP_INTRO);
    s.push_str("| Key | Holds | Where nothing sets it | What |\n| :--- | :--- | :--- | :--- |\n");
    for (at, keys) in [("", MCP_KEYS), ("servers.NAME.", MCP_SERVER_KEYS)] {
        for k in keys {
            s.push_str(&format!("| `{at}{}` | {} | {} | {} |\n", k.name, k.holds.0, cell(k.default), cell(&capital(k.text))));
        }
    }
    s.push_str("\n## Flags that the file does not set\n\nThese are a command line's or the environment's alone.\n\n| Flag | Environment | What |\n| :--- | :--- | :--- |\n");
    let taken = |f: &Flag| ["serve", "service"].iter().any(|c| f.on.contains(c));
    for f in FLAGS.iter().filter(|f| f.scope == Scope::None && taken(f) && f.name != "json") {
        s.push_str(&format!("| `{}` | `{}` | {} |\n", flag_usage(f), f.env(), cell(&capital(f.text))));
    }
    s.push_str(CONFIG_OUTRO);
    s
}

const CONFIG_INTRO: &str = r#"# The config file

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
        // (each on a line of its own: a flag added touches one line)
        let shared: Vec<String> = c.shared().map(flag_usage).collect();
        if !shared.is_empty() {
            s.push_str(".br\nFlags:\n");
            for f in shared {
                s.push_str(&format!(".br\n{}\n", roff(&f)));
            }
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
    s.push_str(".SH ENVIRONMENT\n.TP\n.B GLYD_API_KEY\nThe API key that guards /v1 of glyd serve and the service.\n.TP\n.B GLYD_ENGINE_KEY\nThe key glyd render asks its engines with.\n.TP\n.B GLYD_CACHE\nWhere packed models are kept.\n.TP\n.B GLYD_BACKEND\nThe package of GPU kernels to use (glyd backend list names them), not the one that scores highest.\n.TP\n.B GLYD_BACKENDS\nWhere fetched packages of GPU kernels are kept, in place of backends in the cache folder.\n.TP\n.B HF_TOKEN\nA Hugging Face token.\n.TP\n.B GLYD_SERVICE_PORT\nThe service's port, for glyd ps, stop and run.\n");
    s.push_str(".TP\n.B GLYD_NO_UPDATE_CHECK\n1 stops glyd run and glyd serve from looking for a newer release when they start (update_check = false in the config file does too).\n");
    s.push_str(".TP\n.B GLYD_NO_UPDATE_DOWNLOAD\n1 stops glyd run and glyd serve from downloading a newer release in the background when they find one (the notice is still said; glyd update downloads it).\n");
    s.push_str(".TP\n.B GLYD_NO_CRASH_RECORD\n1 stops glyd run, serve and service from writing a record of a crash (a panic, or an engine error nothing can go on after) in the state folder. A record is sent nowhere; glyd doctor \\-\\-report includes the latest.\n");
    s.push_str(".TP\n.B GLYD_FLAG_NAME\nEvery flag of glyd serve and glyd service: GLYD_ and the flag's name in capitals, _ for \\- (GLYD_KEEP_ALIVE is \\-\\-keep\\-alive). A flag goes over it, and it goes over the config file.\n");
    s.push_str(".SH FILES\n.TP\n.B glyd/config.toml\nThe config file of glyd serve and glyd service, in $XDG_CONFIG_HOME, else ~/.config (on Windows, %APPDATA%); \\-\\-config FILE names another. docs/config.md.\n");
    s.push_str(".SH SEE ALSO\nhttps://github.com/surya-koritala/Glyd\n");
    s
}

/// The variable that a shell of Glyd Code's agent has in its environment: the key of the agent's way to the model (glyd-engine/src/code.rs).
pub const AGENTS_SHELL: &str = "GLYD_CODE_KEY";

/// Why the command `what` (`glyd service stop`) is not run where the environment has `key` for `AGENTS_SHELL`: what runs in the background and which release this is
/// is the person's to change. None: it is no shell of the agent's.
pub fn for_the_person(what: &str, key: Option<std::ffi::OsString>) -> Option<String> {
    key.filter(|k| !k.is_empty()).map(|_| {
        format!("{what}: this is a shell of Glyd Code's agent, and this is for the person to do: in Glyd Code under /settings, Glyd, Health, or in a terminal of their own")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_flag_a_command_names_is_in_the_table_and_no_command_is_twice() {
        for f in FLAGS {
            assert!(!f.on.is_empty(), "--{}: no command takes it (.on)", f.name);
            for c in f.on {
                assert!(cmd(c).is_some(), "--{}: .on names {c}, which is no command of the table", f.name);
            }
        }
        for c in CMDS {
            // (a command's own flag is no shared one under another row, and no command takes a name twice)
            for f in c.own {
                assert!(
                    !FLAGS.iter().any(|x| x.is(f.name) || f.also.iter().any(|a| x.is(a))),
                    "{}: --{} is a shared flag: name the command in its .on",
                    c.name,
                    f.name
                );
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

    /// Each list of flags is in the order of the names (`FLAGS`, each command's own, `DEV_COMMAND_FLAGS`), each name once, so that two changes that each add a
    /// flag add different lines; a line of `DEV_COMMAND_FLAGS` names development commands, not the table's, and a flag of the table it reads otherwise.
    #[test]
    fn every_list_of_flags_is_in_the_order_of_the_names() {
        let ordered = |what: &str, names: Vec<&str>| {
            for w in names.windows(2) {
                assert!(w[0] < w[1], "{what}: --{} before --{}: each list of flags is in the order of the names, each once", w[0], w[1]);
            }
        };
        ordered("FLAGS", FLAGS.iter().map(|f| f.name).collect());
        for c in CMDS {
            ordered(&format!("{}'s own", c.name), c.own.iter().map(|f| f.name).collect());
        }
        ordered("DEV_COMMAND_FLAGS", DEV_COMMAND_FLAGS.iter().map(|d| d.name).collect());
        for d in DEV_COMMAND_FLAGS {
            for c in d.but {
                assert!(cmd(c).is_none(), "--{}: .but names {c}, a command of the table, which reads the flag as its entry says", d.name);
            }
        }
    }

    /// `Cmd::flags` is retired: a shared flag names its commands (`Flag::on`). A name there, a branch's of before, fails here with what to write in its place.
    #[test]
    fn no_command_lists_its_shared_flags_by_hand() {
        let old: Vec<String> = CMDS
            .iter()
            .flat_map(|c| {
                c.flags.iter().map(move |n| {
                    format!("{}'s flags names --{n}: take it out of the list and add \"{}\" to .on(&[...]) on --{n}'s entry in FLAGS", c.name, c.name)
                })
            })
            .collect();
        assert!(old.is_empty(), "{}", old.join("\n"));
    }

    /// The installers (scripts/install.sh, scripts/install.ps1) look for these words in `glyd help run` before they open a chat with no model named: a version that
    /// does not have them needs a name.
    #[test]
    fn the_help_of_run_has_the_words_that_the_installers_look_for() {
        assert!(help("run").unwrap().contains("With no MODEL"));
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
            ("fit", "port", "run, serve, ps, stop, kv, service, broker, render, bench, connect, mcp"),
            ("run", "users", "serve, service, fit, bench, tune, batch"),
            ("pull", "context", "run, serve, service, fit, preflight, prepare, costs, bench, tune, batch, code"),
            ("ls", "lora", "serve, batch"),
            ("serve", "prompt", "run, kv, preflight, costs"),
        ] {
            let e = refuse_flag("glyd", command, &[f]).unwrap_or_default();
            assert!(e.starts_with(&format!("glyd {command}: --{f} is not a flag of this command (")), "{e}");
            assert!(e.contains(&format!("Those that take it: {takes}. glyd help {command} lists")), "{command} --{f}: {e}");
        }
        // (the page of a chat is for this computer; the command that opens one to others is named)
        let e = refuse_flag("glyd", "run", &["host"]).unwrap();
        assert!(e.starts_with("glyd run: --host is not a flag of this command") && e.contains("glyd serve MODEL --host ADDRESS"), "{e}");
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
        // (each command with all of its words, however its lines are cut, and no line past 80 columns)
        let o = overview();
        let words = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
        let all = words(&o);
        for c in CMDS {
            assert!(all.contains(&words(&format!("glyd {} {} {}", c.name, c.args, c.summary))), "{}: {o}", c.name);
        }
        assert_eq!(o.lines().filter(|l| l.starts_with("  glyd ")).count(), CMDS.len(), "{o}");
        assert!(o.lines().all(|l| l.chars().count() <= 80), "{o}");
    }

    /// `glyd` alone: about ten commands, each one of the table's with an argument the table gives it, within 80 columns and a terminal's 24 lines, and how to see
    /// the rest. With no engine here it is about files, and names no command that would only say that the engine is missing but the one that says how to get it.
    #[test]
    fn the_first_screen_is_short_and_names_commands_of_the_table() {
        let s = first_screen(true);
        let named: Vec<(&str, &str, &str)> = FIRST.iter().flat_map(|g| g.1.iter().copied()).collect();
        assert!(named.len() <= 12, "{}", named.len());
        for (name, args, text) in named {
            let c = cmd(name).unwrap_or_else(|| panic!("{name} is no command of the table"));
            assert!(c.args.contains(args) && s.contains(&format!("  glyd {name}")) && s.contains(text), "{name} {args}: {s}");
        }
        for s in [&s, &first_screen(false)] {
            assert!(s.lines().all(|l| l.chars().count() <= 80 && l.trim_end() == l) && s.lines().count() <= 24, "{s}");
            assert!(s.contains("glyd help --all") && s.contains("glyd help COMMAND"), "{s}");
        }
        let files = first_screen(false);
        assert!(files.contains("glyd compress FILE -o FILE.glyd") && files.contains("`glyd run MODEL` says how to get one"), "{files}");
        assert!(!files.contains("glyd serve") && !files.contains("glyd doctor"), "{files}");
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
        for k in MCP_KEYS.iter().chain(MCP_SERVER_KEYS) {
            assert!(schema.contains(&format!("\"{}\": {{", k.name)) && page.contains(&format!("{}` |", k.name)), "{}", k.name);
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
                for line in [
                    "1 serve service",
                    "2 --chat-template --chat-template-kwargs",
                    "3 install uninstall status start stop restart login pin unpin sleep wake",
                    "4 zsh",
                ] {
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
