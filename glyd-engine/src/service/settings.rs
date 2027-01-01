//! Glyd's settings as a screen shows and changes them (Glyd Code's settings, `code/`): `POST /v1/glyd/settings`, signed with the account's secret and taken from this
//! computer alone. Which settings, in which words, with what limits, which value holds and why, what a change needs and whether it fits: all of it is said here, so
//! that a screen has no list of its own. A key that no screen shows is in `NOT_SHOWN`, with why. A key's kind and its default come from the table of flags, the file is written by the code of `glyd config set`, and what
//! fits is what `glyd fit` says. What opens the server to others says so and is asked about first.

use super::*;
use crate::cmdtable::{self, Flag, Kind, Scope};
use crate::config::{ident, Source};
use serde_json::{json, Value};

/// The route. Its body: `{"do": "show" | "fits" | "check" | "save" | "load" | "unload" | "models" | "remove" | "own" | "defaults" | "try", "model": NAME}` (and `"health"`, `"mend"`, `"logs"`: health.rs; `"tools"`, `"connect"`, `"disconnect"`, `"works"`, `"context"`: connecting.rs), and for a change `"key"`, `"value"` (null: back to the default) and, to
/// save, `"when"` (`Moment`).
pub(crate) const PATH: &str = "/v1/glyd/settings";

/// The part of the screen a setting is in: the first screen, and the groups one step below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Part {
    Model,
    Answers,
    Memory,
    People,
    Media,
    Network,
    Records,
    Programs,
}

impl Part {
    /// The groups in their order, each with its title and what is in it.
    const GROUPS: &'static [(Part, &'static str, &'static str)] = &[
        (Part::Answers, "Answers", "How the model writes, thinks, and uses tools."),
        (Part::Memory, "Memory and graphics cards", "Where models are kept, and for how long."),
        (Part::People, "Several people at once", "How many requests run at the same time, and who goes first."),
        (Part::Media, "Images and audio", "Limits for the images and audio in a message."),
        (Part::Network, "Network and security", "Who can connect to Glyd, and what they can do."),
        (Part::Records, "Log and updates", "What Glyd writes to its log, and new versions."),
        (Part::Programs, "Other apps", "How Glyd works with other apps."),
    ];

    fn id(self) -> String {
        format!("{self:?}").to_lowercase()
    }
}

/// One setting of the screen: a key of the config file, in plain words.
struct Row {
    key: &'static str,
    part: Part,
    title: &'static str,
    text: &'static str,
    /// Its values, each with its word, where it is one of a few.
    words: &'static [(&'static str, &'static str)],
    /// What is typed, where it is typed, and its least and its most.
    entry: &'static str,
    least: f64,
    most: f64,
    /// Kept in the section of the model in use; else in `[global]`, for every model.
    own: bool,
    /// What it opens or keeps, said before it is turned on; none for the most.
    asks: &'static str,
}

const ON: &[(&str, &str)] = &[("true", "On"), ("false", "Off")];

const fn pick(key: &'static str, part: Part, title: &'static str, words: &'static [(&'static str, &'static str)], text: &'static str) -> Row {
    Row { key, part, title, text, words, entry: "", least: 0.0, most: 0.0, own: false, asks: "" }
}

const fn typed(key: &'static str, part: Part, title: &'static str, entry: &'static str, least: f64, most: f64, text: &'static str) -> Row {
    Row { key, part, title, text, words: &[], entry, least, most, own: false, asks: "" }
}

/// How long a model stays whose time is `never`.
const UNTIL_NEEDED: &str = "Until the memory is needed";

const A_TIME: &str = "a time such as 90s, 5m, or 2h, or never";

const ROWS: &[Row] = &[
    // ---- the first screen
    pick(
        "level",
        Part::Model,
        "Quality",
        &[],
        "How close the answers are to the original model. Lower quality takes less memory and is often faster. Go lower if a model doesn't fit, higher if there's room to spare.",
    ).own(),
    typed(
        "context",
        Part::Model,
        "Chat length",
        "a number of tokens",
        512.0,
        16_777_216.0,
        "How much of the chat the model can see at once, in tokens (1,000 tokens is about 750 words). Raise it for large projects. Longer chats take more memory.",
    ).own(),
    pick(
        "no_think",
        Part::Model,
        "Thinking",
        &[("false", "Model's default"), ("true", "Off")],
        "Whether the model thinks before it answers. Better for hard questions, slower for easy ones. What you pick next to the model's name overrides this.",
    ).own(),
    // ---- answers
    typed(
        "temperature",
        Part::Answers,
        "Creativity",
        "a number from 0 to 2",
        0.0,
        2.0,
        "0 always picks the most likely word; 1 is how the model was trained. Lower is better for code and facts, higher for ideas.",
    ).own(),
    typed(
        "reply_room",
        Part::Answers,
        "Answer length limit",
        "a number of tokens",
        256.0,
        16_777_216.0,
        "The most tokens one answer in Glyd Code can use, including its thinking.",
    ),
    typed("reasoning_budget", Part::Answers, "Thinking limit", "a number of tokens, 0 for none, -1 for no limit", -1.0, 16777216.0, "Stops the model's thinking after this many tokens. Use it if a model thinks too long before it answers."),
    typed("reasoning_budget_message", Part::Answers, "Message when thinking is cut short", "a sentence, such as Let me answer now.", 0.0, 0.0, "What the model sees as its own words when the limit above stops its thinking. It helps some models start their answer."),
    pick("no_draft", Part::Answers, "Drafting", &[("false", "On"), ("true", "Off")], "The model guesses a few words ahead and checks each guess. It's often faster and never lowers the quality. Turn it off to compare.").own(),
    pick("exact_replies", Part::Answers, "Repeatable answers", ON, "The same question gets exactly the same answer, no matter who else is using the model. Prompts are read more slowly, and some models can't do it."),
    typed("top_p", Part::Answers, "Likely words only, by share (top p)", "a number from 0 to 1", 0.0, 1.0, "Only considers the most likely words that together make up this share. Lower is more careful. Leave it alone unless the model's maker recommends a value."),
    typed("top_k", Part::Answers, "Likely words only, by count (top k)", "a number of words, 0 for all", 0.0, 1000000.0, "Only considers this many of the most likely words. Leave it alone unless the model's maker recommends a value."),
    typed("min_p", Part::Answers, "Skip unlikely words (min p)", "a number from 0 to 1", 0.0, 1.0, "Skips words that are less likely than this share of the most likely one. A small value such as 0.05 helps if answers wander."),
    typed("repetition_penalty", Part::Answers, "Reduce repetition", "a number, 1 for none", 0.0, 10.0, "Makes words that were already used less likely. If a model repeats itself, try 1.05 or 1.1."),
    typed("frequency_penalty", Part::Answers, "Avoid overused words", "a number from -2 to 2, 0 for none", -2.0, 2.0, "Makes a word less likely each time it's used. Leave it alone unless answers repeat the same words."),
    typed("presence_penalty", Part::Answers, "Encourage new topics", "a number from -2 to 2, 0 for none", -2.0, 2.0, "Makes a word less likely once it has been used. Leave it alone unless answers go in circles."),
    typed("samplers", Part::Answers, "Order of the word choice steps", "names separated by commas, or glyd, or llama.cpp", 0.0, 0.0, "The order the rules above are applied in. Leave it alone unless you're copying settings from another app."),
    pick("tool_strict", Part::Answers, "Strict tool calls", &[("off", "Off"), ("forced", "When a specific tool is requested"), ("function", "Every call, tool name only"), ("all", "Every call, completely")], "How strictly the model has to follow a tool's format. Raise it if a model often gets tool calls wrong."),
    typed("chat_template", Part::Answers, "Chat template", "a file", 0.0, 0.0, "A file that sets how a chat is formatted for the model, used instead of the model's own. Only needed if the model's own is wrong or missing."),
    typed("chat_template_kwargs", Part::Answers, "Chat template options", "a JSON object, such as {\"enable_thinking\": false}", 0.0, 0.0, "Options passed to the chat template every time. Leave it alone unless the model's page mentions one."),
    typed("reasoning_effort_map", Part::Answers, "Thinking levels", "a JSON object, such as {\"xhigh\": \"high\"}", 0.0, 0.0, "What to tell the model when an app asks for a thinking level the model doesn't know. Leave it alone unless an app does."),
    // ---- memory and graphics cards
    typed(
        "keep_alive",
        Part::Memory,
        "Keep this model loaded for",
        A_TIME,
        0.0,
        0.0,
        "How long this model stays in memory after its last answer: 90s, 5m, 2h, or never to keep it until the memory is needed. Raise it if you come back to it often.",
    ).own(),
    typed(
        "keep_alive",
        Part::Memory,
        "Keep idle models loaded for",
        A_TIME,
        0.0,
        0.0,
        "The same, for every model without its own setting. A shorter time frees up the graphics card sooner for games and other apps.",
    ),
    pick("pin", Part::Memory, "Always keep loaded", ON, "Keeps this model in memory even when it's idle or another model needs the space. Good for the model you use most.").own(),
    pick("load_on_startup", Part::Memory, "Load when Glyd starts", ON, "Loads this model as soon as Glyd starts, so your first answer doesn't have to wait for it. Good for the model you use most.").own(),
    typed(
        "max_loaded",
        Part::Memory,
        "Models loaded at once",
        "a number of models",
        1.0,
        64.0,
        "How many models can be in memory at the same time, if there's room. Raise it if you switch between models a lot.",
    ),
    typed(
        "model_folders",
        Part::Memory,
        "Model folders",
        "folders, separated by commas",
        0.0,
        0.0,
        "Your own folders to look for models in, besides Glyd's. Nothing in them is changed. Add one if you have models from another app.",
    ),
    pick("goal", Part::Memory, "Optimize for", &[("latency", "Fastest answers for one person"), ("throughput", "Most people at once"), ("max-context", "Longest chats")], "What Glyd goes for when it picks the quality for you."),
    typed("devices", Part::Memory, "Graphics cards to use", "numbers separated by commas, such as 0,1", 0.0, 0.0, "Which graphics cards Glyd can use, numbered from 0. Set this if one of them is for something else."),
    typed("host_memory", Part::Memory, "System memory for large models", "a number of GiB", 0.0, 65536.0, "How much system memory (RAM) Glyd can use for the parts of a model that don't fit on the graphics card. Lower it if other apps need the memory."),
    typed("host_margin", Part::Memory, "System memory to keep free", "a number of GiB", 0.0, 65536.0, "How much system memory Glyd leaves for other apps when a model uses it. Raise it if your computer gets slow while a large model is running."),
    typed("models_memory_margin", Part::Memory, "Graphics memory to keep free", "a number of MiB", 0.0, 1048576.0, "How much of the graphics card's memory Glyd leaves free. Raise it if a game or your browser needs it."),
    typed(
        "kv_host_memory",
        Part::Memory,
        "Memory for recent chats",
        "a number of GiB, 0 for none",
        0.0,
        4096.0,
        "System memory for chats that had to leave the graphics card, so they can continue without being read again. \
         Raise it if you switch between long chats.",
    ),
    pick(
        "kv",
        Part::Memory,
        "Compress chat memory",
        &[("bf16", "Off"), ("lossless", "On")],
        "Useful with many people at once: stores their chats in up to about a fifth less memory, with nothing lost. \
         Drafting is off while this is on.",
    ),
    typed("sleep_memory", Part::Memory, "Memory for sleeping models", "a number of GiB, 0 for none", 0.0, 65536.0, "Keeps the files of unloaded models in system memory so they load again faster. Use it if you have memory to spare."),
    typed("sleep_idle_seconds", Part::Memory, "Free the graphics card when idle", "a number of seconds, -1 for never", -1.0, 31536000.0, "Frees the graphics card's memory after this long without a message, and takes it back at the next one. Good for a card that also does other work."),
    pick("sleep_level", Part::Memory, "What to free when idle", &[("1", "Chat memory"), ("2", "Chat memory and the model")], "How much of the graphics card's memory to free when idle. Freeing the model too gives back more, but the next answer takes longer to start."),
    pick("load_mode", Part::Memory, "How models are loaded", &[("auto", "Automatic"), ("mmap", "Through the system's file cache"), ("lock", "Locked in memory"), ("direct", "Directly from the disk"), ("stream", "From the internet while loading")], "How a model gets from the disk into memory. Leave it alone unless loading is slow or fails."),
    typed("kv_file_dir", Part::Memory, "Folder for saved chats", "a folder", 0.0, 0.0, "Where apps can save a chat the way the model holds it, to continue later without reading it again. Off if empty."),
    // ---- several people at once
    typed(
        "users",
        Part::People,
        "People at once",
        "a number of requests",
        1.0,
        1024.0,
        "How many answers the model can write at the same time. Raise it if other people use this model too. Each one takes memory.",
    ).own(),
    pick(
        "admission_order",
        Part::People,
        "Who goes first",
        &[("fcfs", "Whoever asked first"), ("lpm", "Whoever's chat is already in memory"), ("shortest-prefill-first", "Whoever has the least to read")],
        "The order waiting requests start in. Leave it alone unless requests often have to wait.",
    ),
    pick(
        "scheduling_policy",
        Part::People,
        "Priority requests",
        &[("fcfs", "Treated like all others"), ("priority", "Go first")],
        "Whether an app can give its requests a priority. Leave it alone unless your apps do that. Glyd Code doesn't.",
    ),
    typed("admission_aging", Part::People, "Move ahead in line after", "a number of seconds", 0.0, 86400.0, "Anyone who has waited this long goes ahead of those the order above puts first."),
    typed("priority_scheduling_preemption_threshold", Part::People, "When priority interrupts", "a number", 0.0, 1000000000.0, "With priorities on, an answer is paused for one whose priority is higher by more than this. Leave it alone unless your apps use priorities."),
    typed("wait_cap", Part::People, "Next in line after", "a number of seconds", 0.0, 86400.0, "Anyone who has waited this long goes next, no matter the order or priority."),
    typed(
        "long_prefill_token_threshold",
        Part::People,
        "Split long prompts",
        "a number of tokens, 0 for no limit",
        0.0,
        16_777_216.0,
        "The most of one prompt to read in a step while another answer is being written, so a long prompt doesn't hold up everyone else. \
         Leave it alone unless several people use this model at once.",
    ),
    typed(
        "max_long_partial_prefills",
        Part::People,
        "Long prompts at once",
        "a number of prompts",
        1.0,
        1024.0,
        "How many prompts over the limit above are read at the same time. The next one waits, and shorter ones go ahead of it. \
         Leave it alone unless you've set the limit above.",
    ),
    pick("long_prefill_token_threshold_adaptive", Part::People, "Read long prompts evenly", ON, "With the long prompt limit set, prompts that are read at the same time all move along evenly. Leave it alone unless several long ones often come in together."),
    typed(
        "prefill_schedule_interval",
        Part::People,
        "Steps between prompts",
        "a number of steps, 1 for none",
        1.0,
        1024.0,
        "While an answer is being written, new prompts are only read in one of every so many steps. At 4, words come out more evenly, but new answers start later. \
         Leave it alone unless answers stutter when someone else sends a message.",
    ),
    typed("batch_wait_timeout_ms", Part::People, "Wait to group requests for", "a number of milliseconds, 0 for off", 0.0, 60000.0, "Waits this long for more requests and starts them together. Only useful with many people at once. On your own, it just adds a delay."),
    typed("max_num_active_seqs", Part::People, "Most answers at once", "a number of answers", 1.0, 1024.0, "Writes fewer answers at a time than the model has room for; the rest wait. Leave it alone unless answers get too slow with many people."),
    typed("first_token_target", Part::People, "Answers must start within", "a number of seconds", 0.0, 86400.0, "Turns new requests away when so many are waiting that an answer would start later than this. For a server other people rely on."),
    typed("max_queued_requests", Part::People, "Requests allowed to wait", "a number", 0.0, 1000000000.0, "After that, the next one is told the line is full. For a server other people rely on."),
    typed("max_queued_tokens", Part::People, "Text allowed to wait", "a number of tokens", 0.0, 1000000000000000.0, "The most text all waiting requests can add up to. The next one is told to try again later."),
    typed("max_concurrent_requests", Part::People, "Most requests at once", "a number", 0.0, 1000000000.0, "Any more than this are turned away immediately instead of waiting. Leave it alone unless your apps try again on their own."),
    typed("max_in_flight", Part::People, "Most open requests", "a number", 1.0, 1000000.0, "Everything that's waiting or being answered. Leave it alone unless an app opens thousands."),
    typed("max_queue", Part::People, "Most requests waiting for a model", "a number", 0.0, 1000000000.0, "How many requests can wait for their model to load. The next one is turned away."),
    typed("kv_free_floor", Part::People, "Keep some chat memory free", "a share from 0 to 1", 0.0, 1.0, "Turns new requests away while others are waiting and less than this share is free. For a server with many people."),
    typed("waiting_timeout", Part::People, "Give up waiting after", "a number of seconds, 0 for never", 0.0, 31536000.0, "Cancels a request that hasn't started by then."),
    typed("running_timeout", Part::People, "Time limit for an answer", "a number of seconds, 0 for no limit", 0.0, 31536000.0, "Stops an answer that takes longer than this. Use it if a model sometimes doesn't stop."),
    typed("busy_timeout", Part::People, "Restart a stuck model after", "a number of seconds, 0 for never", 0.0, 31536000.0, "A model that has been on one answer this long is stopped and loaded again."),
    // ---- pictures and sound
    typed("limit_mm_per_prompt", Part::Media, "Images and audio clips per message", "a JSON object, such as {\"image\": 4, \"audio\": 2}", 0.0, 0.0, "The most one message can include. Lower it if large ones fill up the memory."),
    typed("allowed_media_domains", Part::Media, "Sites images can come from", "names separated by commas, such as example.org", 0.0, 0.0, "When an app sends a link to an image, only these sites are used. Leave it empty for any public site."),
    pick("media_allow_private_urls", Part::Media, "Images from your own network", ON, "Also gets images from this computer and your network. Only turn it on if your apps keep images there.").asks("Any app that can use Glyd can then reach the devices and pages on your own network through it."),
    typed("image_fetch_timeout", Part::Media, "Give up on an image after", "a number of seconds", 1.0, 3600.0, "How long to wait for the site an image is on. Raise it on a slow connection."),
    typed("max_image_fetch_size", Part::Media, "Largest image", "a number of bytes", 1.0, 1000000000000000.0, "Larger ones are rejected. 67,108,864 bytes is 64 MiB."),
    typed("media_memory", Part::Media, "Memory for opening images", "a number of bytes", 1.0, 1000000000000000.0, "The most memory all images and audio being opened can use together. Leave it alone unless large ones are rejected."),
    // ---- network and safety
    typed("port", Part::Network, "Port", "a number from 1 to 65,535", 1.0, 65535.0, "The number at the end of Glyd's address. Change it if another app already uses it."),
    typed("allowed_origins", Part::Network, "Websites that can use Glyd", "addresses separated by commas, such as http://localhost:3000", 0.0, 0.0, "Websites whose pages can send requests to Glyd from a browser. Add your own web app here.").asks("A website on this list can use your models from the browser of anyone who opens it."),
    typed("allowed_hosts", Part::Network, "Names Glyd answers to", "names separated by commas, such as glyd.home", 0.0, 0.0, "Other names that computers use for this one. Add one if a proxy or a name on your network points here.").asks("If someone else controls that name, they could use it to lead a web page to Glyd."),
    pick("allow_remote_manage", Part::Network, "Manage from another computer", ON, "Whether your other computers can download, load, unload, and remove models here.").asks("Anyone who has your account's secret can then change which models are here from another computer."),
    pick("allow_unsigned_local", Part::Network, "Let Ollama apps manage models", ON, "Whether apps made for Ollama can download and remove models here, like they do with Ollama.").asks("Any app on this computer can then download and remove models without asking you."),
    pick("allow_pull", Part::Network, "Let apps download models", ON, "Whether your apps can have Glyd download a model by its name.").asks("Downloads can then start without asking you, and can be many GB."),
    pick("metrics_no_auth", Part::Network, "Usage numbers without a key", ON, "Whether a monitoring app can read counts and times without the key. They never include the text of a message.").asks("Anyone who can connect to Glyd can then see how much it's used and which model is running."),
    pick("offline", Part::Network, "Never use the internet", ON, "Glyd then only runs what's on this computer and downloads nothing."),
    typed("tls_cert", Part::Network, "HTTPS certificate", "a file (PEM)", 0.0, 0.0, "Makes Glyd use https. Your network administrator can give you one."),
    typed("tls_key", Part::Network, "HTTPS private key", "a file (PEM)", 0.0, 0.0, "The file that goes with the certificate above. No one else should be able to read it."),
    typed("tls_client_ca", Part::Network, "Who signs other computers' certificates", "a file (PEM)", 0.0, 0.0, "With it, only computers with a certificate signed by it are let in."),
    pick("tls_client_auth", Part::Network, "Other computers' certificates", &[("off", "Not requested"), ("optional", "Checked if there is one"), ("required", "Required")], "Whether other computers have to show a certificate to connect."),
    typed("max_connections_per_address", Part::Network, "Connections per computer", "a number, 0 for no limit", 0.0, 1000000.0, "Keeps one computer from taking all of them. Set no limit if there's a proxy in between."),
    typed("max_body_bytes_per_address", Part::Network, "Incoming data per computer", "a number of bytes, 0 for no limit", 0.0, 1000000000000000.0, "How much one computer can be sending at once. Set no limit if there's a proxy in between."),
    typed("max_body_bytes", Part::Network, "Largest request", "a number of bytes", 1024.0, 1000000000000000.0, "Larger ones are rejected. 16,777,216 bytes is 16 MiB. Raise it if your apps send large images."),
    typed("ipv6_share_prefix", Part::Network, "What counts as one computer (IPv6)", "a number of bits, such as 64", 1.0, 128.0, "How many bits of an IPv6 address stand for one computer or site. Leave it alone unless you run a public server."),
    // ---- records and updates
    pick("access_log", Part::Records, "Log each request", ON, "One line for each: when, from where, and how long it took. Never the text of a message."),
    pick("enable_log_requests", Part::Records, "Log messages", ON, "Saves what's sent to the model, to help find a problem in an app. Turn it off again when you're done.").asks("What people send is then saved in Glyd's log on this computer, in plain text."),
    pick("enable_log_outputs", Part::Records, "Log answers", ON, "Saves what the model answers, to help find a problem in an app. Turn it off again when you're done.").asks("What the model answers is then saved in Glyd's log on this computer, in plain text."),
    typed("max_log_len", Part::Records, "How much to log", "a number of characters", 0.0, 1000000000000000.0, "The most characters to save from one message or answer."),
    pick("update_check", Part::Records, "Check for updates", ON, "Glyd checks once a day for a new version and tells you in one line. It never installs anything on its own."),
    // ---- for other programs
    typed("default_model", Part::Programs, "Default model for apps", "a model's name", 0.0, 0.0, "The model used when an app doesn't name one. Glyd's own chat page opens with it too."),
    typed("ollama_port", Part::Programs, "Also use Ollama's port", "a port, 11434 for Ollama's own", 1.0, 65535.0, "Lets apps made for Ollama find Glyd on their own. Only works if Ollama itself isn't running."),
    pick("no_models_autoload", Part::Programs, "Load models when needed", &[("false", "On"), ("true", "Off")], "Whether a message loads the model it's for. Turn it off if you want to decide yourself what's in memory."),
    typed("stream_interval", Part::Programs, "Words sent at a time", "a number of tokens", 1.0, 1024.0, "How many tokens each piece of an answer has. More is easier on a slow connection, but the words come in jumps."),
    typed("sse_keep_alive_interval", Part::Programs, "Keep the connection open while thinking", "a number of seconds, 0 for none", 0.0, 3600.0, "Sends a signal this often so an app or a proxy doesn't hang up while nothing is being written. Lower it if connections drop."),
    pick("enable_force_include_usage", Part::Programs, "Always include token counts", ON, "Always says how many tokens a message and its answer had, even to apps that don't ask."),
    typed("max_logprobs", Part::Programs, "Other likely words apps can see", "a number", 0.0, 1000000.0, "How many likely words an app can see for each one that was written. For apps that study a model."),
    pick("return_tokens_as_token_ids", Part::Programs, "Show words as numbers", ON, "Shows each word by its number in the lists above. For apps that study a model."),
    typed("responses_store", Part::Programs, "Answers saved for apps", "a number, 0 for none", 0.0, 1000000000.0, "Keeps finished answers in memory for apps that continue from one by its ID.").asks("What people send and what the model answers then stays in memory for that long."),
    typed("responses_store_bytes", Part::Programs, "Memory for saved answers", "a number of bytes", 0.0, 1000000000000000.0, "If they take more than this, the oldest are removed first."),
    typed("responses_store_ttl", Part::Programs, "Keep saved answers for", "a time such as 90s, 5m, or 2h, or never", 0.0, 0.0, "How long a saved answer stays after it was last used."),
    typed("max_client_batch_size", Part::Programs, "Texts per search request", "a number", 1.0, 1000000000.0, "For apps that use a model to search or sort texts: the most texts at once."),
    typed("max_client_batch_tokens", Part::Programs, "Length of a search request", "a number of tokens", 1.0, 1000000000000000.0, "The same limit, counted in tokens."),
    typed("max_client_answer_bytes", Part::Programs, "Largest answer to a search request", "a number of bytes", 1.0, 1000000000000000.0, "Larger ones are rejected before they're made."),
    typed("embed_batch_wait", Part::Programs, "Wait to group search requests for", "a number of milliseconds, 0 for off", 0.0, 1000.0, "Waits this long for more texts and reads them together. Only useful if many apps send them at once."),
    pick("rerank_answer", Part::Programs, "Format of sorted results", &[("jina", "Like Jina and Cohere"), ("sglang", "Like SGLang")], "What an app expects when it has texts sorted by how well they match."),
    typed("served_model_name", Part::Programs, "Model name shown to apps", "a name, or several separated by commas", 0.0, 0.0, "What apps see instead of the model's own name. For an app that only knows one name."),
];

/// The keys that no screen shows, each with why: they stay in the file, and with the commands.
#[cfg(test)]
const NOT_SHOWN: &[(&str, &str)] = &[
    ("insecure_no_auth", "for an address that is opened to other computers in the file"),
    ("host", "opens Glyd to other computers: what guards that address is set up with it, by whoever does so"),
    ("collectives", "how the cards of one model talk: it is measured per computer, and wrong ones do not start"),
    ("drain_delay", "for a load balancer in front of a data centre's server"),
    ("drain_timeout", "for a data centre's server that is stopped by its system"),
    ("expert_copies", "for a group of machines, which is started on each of them"),
    ("fingerprint_mode", "for programs that compare servers"),
    ("fingerprint_value", "for programs that compare servers"),
    ("grpc_port", "for a data centre's router"),
    ("handover", "for a prompt server of its own, which is started by hand"),
    ("key_policy", "rules for many keys, written by whoever hands them out"),
    ("kv_events_replay", "for a data centre's router"),
    ("kv_events_topic", "for a data centre's router"),
    ("kv_events_zmq", "for a data centre's router"),
    ("min_read_rate", "against slow readers of a public server"),
    ("platform_answer_bytes", "for a cloud platform's own routes"),
    ("platform_routes", "for a cloud platform's own routes"),
    ("replicas", "several copies of a model, each with cards of its own: written together with devices"),
    ("role", "for a prompt server of its own, which is started by hand"),
    ("stop_timeout", "for a data centre's server"),
    ("tls_handshakes_per_address", "against floods on a public server"),
    ("watchdog_timeout", "for whoever looks for a fault in the engine"),
    ("weights_dir", "for training programs that put new weights into a running model"),
    ("wide_experts", "experimental, for a group of machines"),
    ("write_deadline_max", "against slow readers of a public server"),
    ("yes", "answers the questions of a command"),
];

/// The name on the screen of the setting `key`.
pub(super) fn title_of(key: &str) -> Option<&'static str> {
    ROWS.iter().find(|r| r.key == key).map(|r| r.title)
}

impl Row {
    const fn own(self) -> Row {
        Row { own: true, ..self }
    }

    const fn asks(self, asks: &'static str) -> Row {
        Row { asks, ..self }
    }

    /// The row's name beside its key: two of one key are in one part, one for the model and one for all.
    fn part(&self) -> String {
        self.part.id() + if self.own { ".own" } else { "" }
    }

    /// Whether a change of it is one of the model in use, which several copies of it cannot take one by one.
    fn of_the_model(&self) -> bool {
        self.own || self.flag().is_some_and(of_a_models_server)
    }

    fn flag(&self) -> Option<&'static Flag> {
        cmdtable::file_flags(true).chain(cmdtable::file_flags(false)).find(|f| f.key() == self.key)
    }

    /// The kind of the key's value, as the config file has it. None: this build's file has no such key, and the screen does not show it.
    fn kind(&self) -> Option<Kind> {
        let other = || cmdtable::MODEL_KEYS.iter().chain(cmdtable::GLOBAL_KEYS).find(|k| k.name == self.key).map(|k| k.kind);
        self.flag().map(Flag::kind).or_else(other)
    }

    fn words_of(&self) -> Vec<(&'static str, String)> {
        match self.key {
            "level" => crate::levels::LEVELS.iter().map(|l| (l.name, level_words(l))).collect(),
            _ => self.words.iter().map(|(v, w)| (*v, w.to_string())).collect(),
        }
    }

    /// `value`, as a person reads it.
    fn say(&self, value: &str) -> String {
        if let Some((_, w)) = self.words_of().into_iter().find(|(v, _)| *v == value) {
            return w;
        }
        let n = value.parse::<f64>().ok();
        // (a time or an amount that is none is said so)
        let some = |unit: &str, none: &str| match n {
            Some(n) if n <= 0.0 => none.to_string(),
            Some(1.0) => format!("1 {}", unit.trim_end_matches('s')),
            None => value.to_string(),
            _ => format!("{} {unit}", grouped(value)),
        };
        match self.key {
            "keep_alive" if parse_duration(value) == Ok(None) => UNTIL_NEEDED.into(),
            "context" => some("tokens", "none"),
            "reply_room" | "long_prefill_token_threshold" | "max_queued_tokens" | "max_client_batch_tokens" => some("tokens", "no limit"),
            "reasoning_budget" if n == Some(0.0) => "none".into(),
            "reasoning_budget" => some("tokens", "no limit"),
            "kv_host_memory" | "host_memory" | "host_margin" | "sleep_memory" => some("GiB", "none"),
            "models_memory_margin" => some("MiB", "none"),
            "waiting_timeout" | "running_timeout" | "busy_timeout" | "sleep_idle_seconds" => some("seconds", "never"),
            "admission_aging" | "wait_cap" | "first_token_target" | "image_fetch_timeout" | "sse_keep_alive_interval" => some("seconds", "none"),
            "batch_wait_timeout_ms" | "embed_batch_wait" => some("milliseconds", "off"),
            "max_body_bytes" | "max_body_bytes_per_address" | "max_image_fetch_size" | "media_memory" | "responses_store_bytes" | "max_client_answer_bytes" => {
                match value.parse::<u64>() {
                    Ok(0) => "no limit".into(),
                    Ok(n) if n % (1 << 20) == 0 => format!("{} MiB", grouped(&(n >> 20).to_string())),
                    _ => format!("{} bytes", grouped(value)),
                }
            }
            "responses_store" => some("answers", "none"),
            _ => grouped(value),
        }
    }

    /// What was typed or picked, as the file takes it. Err: what the setting takes, in words.
    fn read(&self, typed: &str) -> Result<String, String> {
        let text = typed.trim();
        let wrong = |holds: &str| format!("{}: {typed} isn't {holds}", self.title);
        let words = self.words_of();
        if !words.is_empty() {
            let known = words.iter().find(|(v, _)| *v == text).map(|(v, _)| v.to_string());
            return known.ok_or_else(|| wrong(&format!("one of {}", words.iter().map(|(_, w)| w.as_str()).collect::<Vec<_>>().join("; "))));
        }
        match self.kind() {
            Some(Kind::Integer) => {
                let plain: String = text.chars().filter(|c| !matches!(c, ',' | '_' | ' ')).collect();
                let n = plain.parse::<i64>().ok().filter(|n| (self.least..=self.most).contains(&(*n as f64)));
                n.map(|n| n.to_string())
                    .ok_or_else(|| wrong(&format!("a whole number from {} to {}", grouped(&self.least.to_string()), grouped(&self.most.to_string()))))
            }
            Some(Kind::Number) => {
                let n = text.parse::<f64>().ok().filter(|n| (self.least..=self.most).contains(n));
                n.map(|n| n.to_string()).ok_or_else(|| wrong(&format!("a number from {} to {}", self.least, self.most)))
            }
            Some(Kind::Time) => parse_duration(text).map(|_| text.to_string()).map_err(|_| wrong(A_TIME)),
            _ if text.is_empty() => Err(format!("{}: {}", self.title, self.entry)),
            _ if self.key == "model_folders" => {
                let folders = text.split(',').map(str::trim).filter(|f| !f.is_empty());
                let whole = folders.map(|f| f.strip_prefix("~/").map_or_else(|| PathBuf::from(f), |rest| Path::new(&crate::os::home()).join(rest)));
                let gone = whole.filter(|p| !p.is_absolute() || !p.is_dir()).map(|p| p.display().to_string()).next();
                gone.map_or_else(|| Ok(text.to_string()), |f| Err(format!("{}: there's no folder {f} on this computer. Enter the full path.", self.title)))
            }
            Some(Kind::Object) if !serde_json::from_str::<Value>(text).is_ok_and(|v| v.is_object()) => Err(wrong(self.entry)),
            Some(Kind::File) => {
                // (the file has the whole path: a program that reads it has no `~`)
                let path = text.strip_prefix("~/").map_or_else(|| PathBuf::from(text), |rest| Path::new(&crate::os::home()).join(rest));
                if path.is_absolute() && path.exists() {
                    Ok(path.display().to_string())
                } else {
                    Err(format!("{}: there's no {text} on this computer. Enter the full path.", self.title))
                }
            }
            _ => Ok(text.to_string()),
        }
    }
}

/// A level as a person tells it from another: `Full quality (penguin, lossless)`, `Small (wren, 4.5 bits)`. (The first words are those of the models' plain names, glyd-name.ts.)
fn level_words(l: &crate::levels::Level) -> String {
    let bits = l.bits.split(' ').next().unwrap_or("").replace('-', " to ");
    let plain = match l.name {
        "penguin" => "Full quality",
        "kestrel" => "High quality",
        "linnet" => "Good quality",
        "wren" => "Small",
        _ => "Smallest",
    };
    let how = if l.lossless { "lossless".to_string() } else { format!("{bits} bits") };
    format!("{plain} ({}, {how})", l.name)
}

/// `65536` as `65,536`; another text as it is.
fn grouped(n: &str) -> String {
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return n.to_string();
    }
    let mut out = String::new();
    for (i, c) in n.chars().enumerate() {
        if i > 0 && (n.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Where the value that holds comes from.
#[derive(Clone, Debug, PartialEq)]
enum Origin {
    Default,
    /// The section of this model's name, or `[global]`.
    File(Option<String>),
    /// What Glyd was started with.
    Start(Source),
    /// The level that the model's name ends with.
    Name,
    /// `glyd service pin`, while the service runs.
    Pinned,
}

/// The value of `row` that holds for `model`, as the file would have it, and where it comes from.
fn stands(models: &Models, model: &str, row: &Row, pinned: Option<bool>) -> (Option<String>, Origin) {
    let switch = |v: &Option<String>| Some(v.is_some().to_string());
    let sections = || models.file.sections_for(model, &ident).into_iter().rev();
    match row.key {
        "level" => match ident(model).1 {
            Some(l) => (Some(l), Origin::Name),
            None => sections().find_map(|s| Some((Some(s.level.clone()?), Origin::File(Some(s.name.clone()))))).unwrap_or((None, Origin::Default)),
        },
        "pin" => match pinned {
            Some(p) => (Some(p.to_string()), Origin::Pinned),
            None => sections().find_map(|s| Some((Some(s.pin?.to_string()), Origin::File(Some(s.name.clone()))))).unwrap_or((None, Origin::Default)),
        },
        key => {
            let Some(flag) = row.flag() else {
                // (a key that is no flag's, as the file has it)
                let v = models.place.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| t.parse::<toml::Table>().ok());
                if row.own {
                    let set = |s: &crate::config::Section| v.as_ref()?.get("model")?.get(&s.name)?.get(key)?.as_bool();
                    let found = sections().find_map(|s| Some((Some(set(s)?.to_string()), Origin::File(Some(s.name.clone())))));
                    return found.unwrap_or((None, Origin::Default));
                }
                let text = match v.as_ref().and_then(|t| t.get("global")?.get(key)) {
                    Some(toml::Value::String(s)) => Some(s.clone()),
                    Some(toml::Value::Array(a)) => Some(a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")),
                    _ => None,
                };
                return text.map_or((None, Origin::Default), |t| (Some(t), Origin::File(None)));
            };
            let as_text = |v: &Option<String>| if flag.kind() == Kind::Switch { switch(v) } else { v.clone() };
            if let Some((_, v, source)) = models.started.iter().find(|(n, ..)| *n == flag.name).filter(|_| !(models.agent && of_the_background(flag))) {
                return (as_text(v), Origin::Start(source.clone()));
            }
            // (a time of the model's own is a row of its own)
            let own = if row.own || flag.scope == Scope::Model && key != "keep_alive" {
                sections().find_map(|s| s.set.iter().rev().find(|(n, _)| *n == flag.name).map(|(_, v)| (as_text(v), Origin::File(Some(s.name.clone())))))
            } else {
                None
            };
            let global = || models.file.global.iter().rev().find(|(n, _)| *n == flag.name).map(|(_, v)| (as_text(v), Origin::File(None)));
            own.or_else(global).unwrap_or((None, Origin::Default))
        }
    }
}

/// Whether `flag` is of the address that Glyd's background service listens on: the service of `glyd code` has one of its own, whatever the file says.
fn of_the_background(flag: &Flag) -> bool {
    matches!(flag.name, "host" | "port") || flag.name.starts_with("tls-")
}

/// Whether the setting `key` does something in a service: the one that `glyd code` starts (`agent`) has an address of its own, which no other computer reaches, and begins with the
/// one model that it is started for. What does nothing there is not on its screen; the background service's has it.
fn works_in(row: &Row, agent: bool) -> bool {
    !agent || !(matches!(row.key, "allow_remote_manage" | "load_on_startup") || row.flag().is_some_and(of_the_background))
}

/// What it opens to take the setting `key` out again while other computers can reach Glyd. None: it guards nothing there.
fn guards(key: &str) -> Option<&'static str> {
    Some(match key {
        "tls_cert" | "tls_key" => {
            "Other computers can connect to Glyd right now. Without this, their messages, the answers, and the key itself travel over the network where everyone on it can read them."
        }
        "tls_client_ca" | "tls_client_auth" => "Other computers can connect to Glyd right now. Without this, a computer with no certificate gets as far as the key.",
        "max_connections_per_address" | "max_body_bytes_per_address" | "max_body_bytes" | "max_concurrent_requests" | "max_in_flight" => {
            "Other computers can connect to Glyd right now. Without your number, one of them can take as much as Glyd's default allows."
        }
        _ => return None,
    })
}

/// What holds where nothing sets `row`, in words. `own`: in the service that `glyd code` starts; `agent`: for a model that an agent works on, there or in the background service.
fn default_words(row: &Row, own: bool, agent: bool) -> String {
    match row.key {
        "level" => "whatever fits this computer".into(),
        "context" if agent => "whatever fits, up to 65,536 tokens".into(),
        "context" => "whatever fits".into(),
        "reply_room" => "Automatic".into(),
        "users" if agent => crate::code::USERS.into(),
        "keep_alive" if own => UNTIL_NEEDED.into(),
        "pin" | "load_on_startup" => "Off".into(),
        "no_draft" => "On".into(),
        "no_think" => "Model's default".into(),
        "temperature" => "set by the model".into(),
        "model_folders" => "none".into(),
        "max_long_partial_prefills" => "no limit".into(),
        "long_prefill_token_threshold" => "no limit".into(),
        "prefill_schedule_interval" => "1".into(),
        "kv_host_memory" => "8 GiB, if it's free".into(),
        "goal" => "the best quality that fits".into(),
        "top_p" | "top_k" | "repetition_penalty" | "chat_template" => "set by the model".into(),
        "served_model_name" => "the model's own name".into(),
        "max_loaded" => "as many as fit".into(),
        "host_memory" => "whatever is free".into(),
        "host_margin" => row.say(&(crate::plan::margin_of(crate::offload::host_total(), None).div_ceil(1 << 30)).to_string()),
        "media_memory" => "up to 4 GiB".into(),
        "max_connections_per_address" => "a quarter of all connections".into(),
        "allowed_media_domains" => "any public site".into(),
        "limit_mm_per_prompt" => "16 images, 16 audio clips".into(),
        "allowed_hosts" | "allowed_origins" => "only this computer's".into(),
        "devices" => "the one with the most free memory".into(),
        "port" => "11434".into(),
        "max_num_active_seqs" => "same as People at once".into(),
        "load_mode" => "Automatic".into(),
        "sleep_level" => "Chat memory and the model".into(),
        "tls_client_auth" => "Not requested".into(),
        "update_check" => "On".into(),
        "default_model" => "whichever is loaded".into(),
        "samplers" => "Glyd's own order".into(),
        _ => row.flag().map_or("none".to_string(), |f| {
            // (the first words of the table's own: its reasons stand behind them)
            match f.default.split([':', '(']).next().unwrap_or("").trim() {
                "" => "none".into(),
                "off" => row.say("false"),
                first => row.say(first),
            }
        }),
    }
}

/// When a change that has the model load again takes hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Moment {
    /// Once the replies that are being written have ended.
    After,
    /// At once: they stop.
    Now,
}

/// Why a change is not taken: the status, the words, and the nearest value that would be.
#[derive(Debug)]
pub(super) struct No {
    code: u16,
    why: String,
    nearest: Option<String>,
}

impl No {
    pub(super) fn new(code: u16, why: &str) -> No {
        No { code, why: why.into(), nearest: None }
    }

    pub(super) fn why(&self) -> &str {
        &self.why
    }
}

impl std::convert::From<String> for No {
    fn from(why: String) -> No {
        No { code: 422, why, nearest: None }
    }
}

impl std::convert::From<(u16, String)> for No {
    fn from((code, why): (u16, String)) -> No {
        No { code, why, nearest: None }
    }
}

/// A change that was looked at and may be saved.
struct Change {
    file: crate::config::Changed,
    models: Models,
    row: &'static Row,
    /// The key the model is loaded under now, where it has to load again.
    again: Option<String>,
    /// The key it is loaded under then: another where the level is.
    next: String,
    /// What the person is told of it besides.
    more: String,
    /// What it opens or keeps (`Row::asks`, `guards`), where it does.
    opens: Option<&'static str>,
}

impl Change {
    /// From when the value holds, where nothing has to load again for it.
    fn holds(&self) -> &'static str {
        match (self.row.key, self.row.own) {
            ("keep_alive" | "pin" | "max_loaded" | "model_folders" | "default_model", _) => "It takes effect right away.",
            ("reply_room", _) => "It takes effect in a few seconds, starting with the next answer. The model doesn't reload.",
            ("load_on_startup", _) => "It takes effect the next time Glyd's background service starts (glyd service start).",
            (_, true) => "It takes effect the next time the model loads.",
            _ if self.row.flag().is_some_and(of_the_background) => {
                "It takes effect the next time Glyd's background service starts (glyd service stop, then glyd service start). Glyd Code itself stays on this computer only."
            }
            _ if !self.row.flag().is_some_and(of_a_models_server) => "It takes effect the next time Glyd starts.",
            _ => "It takes effect for each model the next time it loads.",
        }
    }
}

/// What a plan (`glyd fit --json`) says of a model that is to be loaded: its context, or why it would not load as it is asked. `agent`: by the service that
/// `glyd code` starts, which takes some of the steps that another waits for a yes to.
pub(super) fn planned(v: &Value, agent: bool) -> Result<usize, String> {
    let d = &v["degrade"];
    if !d.is_null() && d["loads"] != true {
        return Err(d["refusal"].as_str().unwrap_or("the model doesn't fit with it").to_string());
    }
    let steps = d["steps"].as_array().into_iter().flatten();
    if let Some(s) = steps.filter(|s| s["confirm"] == true).find(|s| !crate::code::takes_step(agent, v, s)) {
        return Err(format!("the model would only load with {}", s["what"].as_str().unwrap_or("part of it in system memory")));
    }
    let context = if d.is_null() { &v["context"] } else { &d["context"] };
    context.as_u64().map(|n| n as usize).ok_or_else(|| "the model doesn't fit with it".to_string())
}

/// The largest value that fits between `fits`, which does, and `not`, which does not, found in a few looks: a multiple of `step`, or `fits` itself.
fn between(mut fits: usize, mut not: usize, step: usize, looks: usize, ok: &mut dyn FnMut(usize) -> bool) -> usize {
    for _ in 0..looks {
        let mid = (fits + (not - fits) / 2) / step * step;
        if mid <= fits || mid >= not {
            break;
        }
        if ok(mid) {
            fits = mid;
        } else {
            not = mid;
        }
    }
    fits
}

impl Server {
    /// `POST PATH`: the answer to `body`.
    pub(super) fn settings(&self, s: &mut Stream, body: &[u8]) {
        let v: Value = serde_json::from_slice(body).unwrap_or_default();
        let answer = match v["do"].as_str() {
            Some("show") => self.show_settings(&v),
            Some("fits") => self.what_fits(&v),
            Some("check") => self.look_at(&v).map(|c| self.asked_of(&c, v["model"].as_str().unwrap_or(""))),
            Some("save") => self.save_setting(&v),
            Some("load") => self.load_again(&v),
            Some("defaults") => self.all_back(&v),
            Some("models") => Ok(self.holdings()),
            Some("remove") => self.remove(&v),
            Some("unload") => self.rest(&v),
            Some("own") => self.own_model(&v),
            Some("try") => self.try_settings(&v),
            Some("health") => self.show_health(&v),
            Some("mend") => self.mend(&v),
            Some("logs") => self.last_logs(),
            Some("tools") => self.show_tools(&v),
            Some("connect") => self.connect_tool(&v),
            Some("disconnect") => self.disconnect_tool(&v),
            Some("works") => self.tool_works(&v),
            Some("context") => self.context_given(&v),
            _ => Err(No {
                code: 400,
                why: "\"do\": show, fits, check, save, load, unload, models, remove, own, defaults, try, health, mend, logs, tools, connect, disconnect, works or context".into(),
                nearest: None,
            }),
        };
        match answer {
            Ok(v) => respond(s, 200, "application/json", &v.to_string()),
            Err(no) => respond(s, no.code, "application/json", &json!({"error": {"message": no.why, "nearest": no.nearest}}).to_string()),
        }
    }

    pub(super) fn spec_now(&self, models: &Models, name: &str) -> Result<Spec, (u16, String)> {
        models.spec(name, &self.manifest, &(self.local)(), &ident)
    }

    /// `spec_now`; None where no model is named.
    fn spec_named(&self, models: &Models, name: &str) -> Result<Option<Spec>, (u16, String)> {
        if name.is_empty() {
            Ok(None)
        } else {
            self.spec_now(models, name).map(Some)
        }
    }

    /// What the server of the loaded model with this key says of itself. None: it is not loaded, or it does not answer.
    pub(super) fn info_of(&self, key: &str) -> Option<Value> {
        let port = self.pool.port_of(key)?;
        let secret = &self.secret;
        let (code, text) =
            send_proved(("127.0.0.1", port), secret, Role::Serve, "GET", "/v1/glyd/info", None, self.key.as_deref(), None, Duration::from_secs(5)).ok()?;
        (code == 200).then(|| serde_json::from_str(&text).ok()).flatten()
    }

    fn show_settings(&self, v: &Value) -> Result<Value, No> {
        let name = v["model"].as_str().unwrap_or("");
        let models = self.models();
        // (a conversation on another model than Glyd's has what is for all of Glyd's)
        let spec = self.spec_named(&models, name)?;
        let whose = models.whose(name, &self.manifest);
        let info = spec.as_ref().and_then(|s| self.info_of(&s.arg));
        let level = info.as_ref().and_then(|i| i["level"]["effective"].as_str().map(str::to_string));
        let packed = spec.as_ref().and_then(|s| self.packed(s));
        let packs = spec.as_ref().is_some_and(|s| flag_of(s, "kv") == Some("lossless"));
        let left = spec.as_ref().map(|s| s.own.left.iter().cloned().chain(self.pool.left_out(&s.arg)).collect::<Vec<_>>()).unwrap_or_default();
        let row = |r: &'static Row| {
            let kind = r.kind()?;
            let (value, from) = stands(&models, &whose, r, spec.as_ref().and_then(|s| self.pool.pin_set(&s.arg)));
            let value = if made_with(spec.as_ref(), r.key) { flag_of(spec.as_ref()?, r.key).map(str::to_string) } else { value };
            // (what the engine took where nothing says it)
            let took = info.as_ref().filter(|_| from == Origin::Default).and_then(|i| match r.key {
                "context" => i["limits"]["context_tokens"].as_u64().map(|n| n.to_string()),
                "level" => level.clone(),
                _ => None,
            });
            let usual = default_words(r, models.agent, spec.as_ref().map_or(models.agent, |s| self.for_agent(s)));
            let undrafted = r.key == "no_draft" && packs && matches!(packed, Some(Ok(_)));
            let shown = value.as_deref().or(took.as_deref()).map_or(usual.clone(), |v| r.say(v));
            let shown = if undrafted { "Off".to_string() } else { shown };
            // (what it comes to with the chat length that the model has now)
            let window = info.as_ref().and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
            let shown = match window.filter(|_| r.key == "reply_room" && value.is_none()) {
                Some(w) => format!("{usual}, {} tokens now", grouped(&crate::code::reply_room(w).to_string())),
                None => shown,
            };
            let flag = r.flag().map(|f| f.name).unwrap_or(r.key);
            let thinks_not =
                r.key == "no_think" && info.as_ref().and_then(|i| i["capabilities"].as_array()).is_some_and(|c| !c.iter().any(|c| c == "thinking"));
            // (`source` says where it is set, and stands beside this on both screens)
            let held = match &from {
                Origin::Start(Source::Env(var)) => Some(format!("It can't be changed here while {var} is set.")),
                Origin::Start(_) => Some(format!("It can't be changed here while Glyd runs with --{flag}.")),
                Origin::Name => Some("To change it, pick the same model at another quality in the list of models.".to_string()),
                _ if made_with(spec.as_ref(), r.key) => Some(format!("{name} was made with one of its own: make it again to change it.")),
                _ if thinks_not => Some("This model doesn't think.".to_string()),
                _ if undrafted => Some("Drafting is off while chat memory is compressed.".to_string()),
                // (one that is on may be turned off)
                _ if r.key == "kv" && !packs => packed.as_ref().and_then(|p| p.as_ref().err()).map(|why| format!("It can't be turned on: {why}.")),
                _ if models.place.is_none() => Some("Glyd was started without a settings file (--config none), so nothing can be saved.".to_string()),
                _ if copies(spec.as_ref()) && r.of_the_model() => {
                    Some("Several copies of this model are running (replicas in the settings file). Change it there.".to_string())
                }
                _ => None,
            };
            let source = match &from {
                Origin::Default => "default",
                Origin::File(None) if r.own => "Set in your settings file, for all models",
                Origin::File(_) => "Set in your settings file",
                Origin::Start(Source::Env(_)) => "Set by an environment variable",
                Origin::Start(_) => "Set when Glyd was started",
                Origin::Name => "Part of the model's name",
                Origin::Pinned => "Set with glyd service pin",
            };
            let own = matches!(&from, Origin::File(Some(_)) | Origin::Pinned) || from == Origin::File(None) && !r.own;
            let words = r.words_of();
            // (a saved one that the model's server would not start with)
            let unused =
                left.iter().find(|l| r.flag().is_some_and(|f| f.name == l.saved.flag)).map(|l| l.why.lines().next().unwrap_or_default().trim_end_matches('.'));
            let text = match packed.as_ref().filter(|_| r.key == "kv") {
                _ if unused.is_some() => format!("{} It isn't in use right now: {}.", r.text, unused.unwrap_or_default()),
                _ if r.key == "context" && value.is_none() && window.is_some_and(|w| (1..=w).contains(&self.pool.launcher.least())) => {
                    format!("{} {}.", r.text, crate::code::instructions::words(window.unwrap_or_default()))
                }
                Some(Ok(saves)) => format!("{} {saves}", r.text),
                Some(Err(why)) if packs => format!("{} It has no effect right now: {why}.", r.text),
                _ => r.text.to_string(),
            };
            Some(json!({
                "key": r.key, "part": r.part(), "flag": r.flag().map(|f| format!("--{}", f.name)), "title": r.title, "text": text,
                "choices": (!words.is_empty()).then(|| words.iter().map(|(v, w)| json!({"value": v, "label": w})).collect::<Vec<_>>()),
                "entry": r.entry, "list": kind == Kind::List,
                "value": value, "shown": shown, "source": source, "held": held, "default": usual, "changed": own,
            }))
        };
        let part = |p: Part, title: String, text: &str| {
            let rows: Vec<Value> = ROWS.iter().filter(|r| r.part == p && (!r.own || spec.is_some()) && works_in(r, models.agent)).filter_map(row).collect();
            json!({"id": p.id(), "title": title, "text": text, "first": p == Part::Model, "rows": rows})
        };
        let file = models.place.as_ref().map(|p| crate::os::tilde(p));
        Ok(json!({
            "object": "glyd.settings", "model": name, "level": level, "loaded": spec.as_ref().is_some_and(|s| self.pool.is_loaded(&s.arg)), "file": file,
            "parts": spec.iter().map(|_| part(Part::Model, format!("This model: {name}"), ""))
                .chain(Part::GROUPS.iter().map(|(p, title, text)| part(*p, title.to_string(), text))).collect::<Vec<_>>(),
            "all": "All settings",
            // (`trying`: on a Mac it was not tried yet; several copies of a model share one section of the file)
            "try": spec.as_ref().filter(|s| models.place.is_some() && !copies(Some(s)) && !cfg!(target_os = "macos")).map(|_| json!({
                "title": "Find the best settings for this computer", "label": "Start",
                "text": "Glyd tries the model with different settings, times each one, and asks before it changes anything. It takes a few minutes, and the model can't answer during that time.",
            })),
            "back": models.place.as_ref().map(|_| "Reset all to default"),
            "last": file.map(|f| format!("Saved in {f}. A few more settings, for servers in a data center, are changed in that file or with a command. Run glyd config page to see them.")),
        }))
    }

    /// The address that the person's own file has Glyd listen on, where that is one of the network.
    fn by_hand(&self) -> Option<String> {
        self.models().file.value_of("host", "", &ident).filter(|h| !crate::server::is_loopback_addr(h))
    }

    /// The plan of `spec` with the memory it has once the model that is loaded has gone.
    fn plan_of(&self, spec: &Spec) -> Option<Value> {
        self.pool.launcher.says(spec, self.pool.room_without_idle(&spec.arg))
    }

    /// What compressing the chats of `spec`'s model saves here, in words, by its plans: the one with it beside the one that keeps them as they are, for the same chats and
    /// with nothing drafted in either. Err: why it is not used with this model. None: no plan says it.
    fn packed(&self, spec: &Spec) -> Option<Result<String, String>> {
        let on = self.plan_of(&with_flag(spec, "kv", Some("lossless")))?;
        if on["kv_lossless"]["taken"] != true {
            return on["kv_lossless"]["why"].as_str().map(|w| Err(w.to_string()));
        }
        let context = on["context"].as_u64()? as usize;
        let plain = with_flag(&with_flag(&with_context(spec, context), "kv", Some("bf16")), "no-draft", None);
        let agent = self.for_agent(spec);
        let off = self.plan_of(&plain).filter(|v| v["level"] == on["level"] && planned(v, agent).is_ok_and(|n| n >= context));
        let Some(off) = off else {
            return Some(Ok(format!("With it, this computer has room for a chat length of {} tokens.", grouped(&context.to_string()))));
        };
        let (plain, packed) = (off["kv_bytes"].as_f64()?, on["kv_bytes"].as_f64()?);
        let saved = plain - packed;
        // (chats that fill the graphics card do so either way: more of them are there at once)
        let full = on["gpu_total_bytes"].as_f64().zip(on["free_bytes"].as_f64()).is_some_and(|(all, free)| all >= 0.98 * free);
        Some(Ok(match saved >= 0.05 * plain {
            true if saved < 0.095e9 => "It saves less than 0.1 GB with this model's current settings.".into(),
            true => format!("It saves about {:.1} GB with this model's current settings.", saved / 1e9),
            false if full => "The graphics card stays just as full, but holds more chats at once.".into(),
            false => "It saves less than 5% with this model's current settings.".into(),
        }))
    }

    /// What of the model's settings fits this computer: slower than the rest, so asked for on its own.
    fn what_fits(&self, v: &Value) -> Result<Value, No> {
        let models = self.models();
        let spec = self.spec_now(&models, v["model"].as_str().unwrap_or(""))?;
        let longest = self.longest(&spec);
        let words = longest.map(|(n, whole)| match whole {
            true => format!("This computer has room for up to {}, which is the most this model can read.", grouped(&n.to_string())),
            false => format!("This computer has room for up to {}.", grouped(&n.to_string())),
        });
        Ok(json!({"object": "glyd.settings.fits", "context": {"most": longest.map(|l| l.0), "all": longest.is_some_and(|l| l.1), "words": words}}))
    }

    /// The longest context `spec`'s model loads with here, and whether it is the longest the model reads. None: no plan says it.
    fn longest(&self, spec: &Spec) -> Option<(usize, bool)> {
        let (now, agent) = (self.plan_of(spec)?, self.for_agent(spec));
        let least = planned(&now, agent).ok()?;
        let most = now["model_context"].as_u64()? as usize;
        if least >= most {
            return Some((most, true));
        }
        let at = |n: usize| self.plan_of(&with_context(spec, n)).and_then(|v| planned(&v, agent).ok());
        Some(match at(most) {
            Some(n) => (n, n >= most),
            None => (between(least, most, 1024, 5, &mut |n| at(n).is_some_and(|c| c >= n)), false),
        })
    }

    /// Whether the change that makes `new` of `old` fits: what there is to say of it. Err: why not, with the nearest that does.
    fn fits(&self, row: &Row, value: Option<&str>, old: &Spec, new: &Spec) -> Result<String, No> {
        let mut more = String::new();
        if let ("kv", Some("lossless")) = (row.key, value) {
            match self.packed(new) {
                Some(Err(why)) => return Err(format!("Chat memory can't be compressed: {why}.").into()),
                Some(Ok(saves)) => more = format!(" {saves}"),
                None => {}
            }
        }
        let asked = value.and_then(|v| v.parse::<usize>().ok());
        let of_context = row.key == "context";
        let Some(v) = self.plan_of(new) else {
            // (past what the model reads there is no plan at all)
            if let (true, Some(n), Some((most, whole))) = (of_context, asked, self.longest(old)) {
                if n > most {
                    return Err(self.too_long(n, most, if whole { "this model can't read more than that at once" } else { "there isn't enough memory" }));
                }
            }
            return Ok(more);
        };
        // (a model's server refuses to start with it there: `glyd code` would not open any more)
        if let ("exact_replies", Some("true"), Some(on @ ("cpu" | "metal"))) = (row.key, value, v["placement"]["kind"].as_str()) {
            let on = if on == "cpu" { "the processor" } else { "a Mac's graphics card" };
            return Err(format!("{} can't be turned on: this model runs on {on} here, which doesn't support it.", row.title).into());
        }
        let agent = self.for_agent(new);
        let got = planned(&v, agent);
        let want = context_of(new);
        match (got, want) {
            (Ok(n), Some(w)) if n < w && of_context => Err(self.too_long(w, n, "there isn't enough memory")),
            (Err(why), _) if of_context => match self.longest(old) {
                Some((most, _)) => Err(self.too_long(want.unwrap_or(0), most, &why)),
                None => Err(why.into()),
            },
            (Ok(n), w) if w.is_none_or(|w| n >= w) => {
                let before = self.plan_of(old).and_then(|v| planned(&v, agent).ok()).filter(|_| w.is_none());
                Ok(before.filter(|b| *b != n).map_or(more.clone(), |b| {
                    format!("{more} The chat length would then be {} tokens. It's {} now.", grouped(&n.to_string()), grouped(&b.to_string()))
                }))
            }
            (got, _) => {
                let why =
                    got.err().unwrap_or_else(|| format!("there's no room left for your chat length of {} tokens", grouped(&want.unwrap_or(0).to_string())));
                let mut nearest = None;
                if let ("users", Some(n)) = (row.key, asked) {
                    let mut ok = |n: usize| {
                        let mut s = new.clone();
                        s.own.flags.retain(|(f, _)| f != "users");
                        s.own.flags.push(("users".into(), Some(n.to_string())));
                        self.plan_of(&s).and_then(|v| planned(&v, agent).ok()).is_some_and(|c| context_of(&s).is_none_or(|w| c >= w))
                    };
                    nearest = ok(1).then(|| between(1, n, 1, 6, &mut ok).to_string());
                }
                let most = nearest.as_ref().map_or(String::new(), |n| format!(" The most that fits is {n}."));
                Err(No { code: 422, why: format!("{}: {why}.{most}", said(row, value)), nearest })
            }
        }
    }

    /// That an answer of `n` tokens leaves the conversation its part of the chat length that `spec`'s model has, or would have. Err: the most that does.
    fn leaves_room(&self, n: usize, spec: &Spec) -> Result<(), No> {
        let has = self.info_of(&spec.arg).and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
        let window = has.or_else(|| self.plan_of(spec).and_then(|v| planned(&v, self.for_agent(spec)).ok()));
        let Some((window, most)) = window.map(|w| (w, crate::code::most_room(w))).filter(|(_, most)| n > *most) else { return Ok(()) };
        let [n, w, m] = [n, window, most].map(|n| grouped(&n.to_string()));
        let why = format!("An answer of {n} tokens would leave too little of the chat length of {w} for the rest of the chat. The most you can set is {m}.");
        Err(No { code: 422, why, nearest: Some(most.to_string()) })
    }

    fn too_long(&self, asked: usize, most: usize, why: &str) -> No {
        let (a, m) = (grouped(&asked.to_string()), grouped(&most.to_string()));
        No { code: 422, why: format!("A chat length of {a} tokens doesn't fit: {why}. The longest that fits is {m}."), nearest: Some(most.to_string()) }
    }

    /// The change that `v` asks for, looked at: nothing is written yet.
    fn look_at(&self, v: &Value) -> Result<Change, No> {
        let name = v["model"].as_str().unwrap_or("");
        let part = v["part"].as_str();
        let row = ROWS
            .iter()
            .find(|r| v["key"].as_str() == Some(r.key) && (!r.own || !name.is_empty()) && part.is_none_or(|p| r.part() == p) && r.kind().is_some())
            .ok_or_else(|| No { code: 404, why: "This setting can't be changed here. Use glyd config set instead.".into(), nearest: None })?;
        let models = self.models();
        if !works_in(row, models.agent) {
            return Err(No {
                code: 409,
                why: format!("{} is a setting of Glyd's background service. It does nothing in Glyd Code itself.", row.title),
                nearest: None,
            });
        }
        let old = self.spec_named(&models, name)?;
        let whose = models.whose(name, &self.manifest);
        let (_, from) = stands(&models, &whose, row, old.as_ref().and_then(|s| self.pool.pin_set(&s.arg)));
        let fixed = match &from {
            Origin::Start(_) => Some("it was set when Glyd was started, and stays until Glyd is started without it"),
            Origin::Name => Some("it's part of the model's name"),
            _ if made_with(old.as_ref(), row.key) => Some("this model was made with one of its own"),
            _ if copies(old.as_ref()) && row.of_the_model() => Some("several copies of this model are running, so change it in the settings file"),
            _ => None,
        };
        if let Some(why) = fixed {
            return Err(No { code: 409, why: format!("{} can't be changed here: {why}.", row.title), nearest: None });
        }
        let place = models.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let value = match &v["value"] {
            Value::Null => None,
            Value::String(s) => Some(row.read(s)?),
            other => Some(row.read(&other.to_string())?),
        };
        if let (Some(n), Some(spec)) = (value.as_deref().filter(|_| row.key == "reply_room").and_then(|v| v.parse::<usize>().ok()), &old) {
            self.leaves_room(n, spec)?;
        }
        // (a value is changed where it stands, if that is a model's section; a model's own goes into its section, another into [global])
        let section = match (&from, row.own) {
            (Origin::File(Some(s)), _) => Some(s.clone()),
            (_, true) => Some(models.file.sections_for(&whose, &ident).last().map_or(whose, |s| s.name.clone())),
            _ => None,
        };
        let file = crate::config::changed(&place, section.as_deref(), row.key, value.as_deref())?;
        let mut new = models.with_file(file.file.clone());
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let (mut more, mut again, mut next) = (String::new(), None, String::new());
        if let (Some(old), Some(spec)) = (&old, self.spec_named(&new, name)?) {
            if spec.arg != old.arg || spec.own.flags != old.own.flags {
                more = self.fits(row, value.as_deref(), old, &spec)?;
                if self.pool.status(&old.arg) == "loading" {
                    return Err(No { code: 409, why: format!("{name} is still loading. Change this once it's ready."), nearest: None });
                }
                again = self.pool.is_loaded(&old.arg).then(|| old.arg.clone());
                next = spec.arg;
            }
        }
        let opens = match value.as_deref() {
            Some("false" | "0" | "") | None => guards(row.key).filter(|_| self.by_hand().is_some()),
            Some(_) => Some(row.asks).filter(|a| !a.is_empty()),
        };
        Ok(Change { file, models: new, row, again, next, more, opens })
    }

    /// What the person is asked before `c` is saved, and the ways to save it.
    fn asked_of(&self, c: &Change, name: &str) -> Value {
        // (what opens Glyd to others, or keeps what people write, is said first; taken back, it needs no question)
        let asks = c.opens.map_or(String::new(), |o| format!("{o} "));
        let Some(key) = &c.again else {
            let words = format!("{asks}{}{}", c.holds(), c.more);
            let label = match c.opens {
                Some(o) if o == c.row.asks => "Turn on",
                Some(_) => "Remove it",
                None => "Save",
            };
            return json!({"ask": !asks.is_empty() || !c.more.is_empty(), "again": false, "words": words, "ways": [{"when": "after", "label": label}]});
        };
        // (a time that was measured here, or none)
        let took = self.pool.last_load(&c.next).map_or(String::new(), |t| format!(" That took {} last time.", seconds(t)));
        let mut words = format!("{asks}To change this, {name} has to reload.{took}{}", c.more);
        if took.is_empty() && c.next != *key {
            words += " The first time at a new quality takes longer, because the model has to be prepared for it.";
        }
        let busy = self.pool.in_flight(key);
        if busy > 0 {
            words += &format!(" It's writing {} right now.", if busy == 1 { "an answer".to_string() } else { format!("{busy} answers") });
        }
        let others = self.windows.get().map_or(0, |w| w.others());
        if others > 0 {
            let open = if others == 1 { "Another window of Glyd Code is open".to_string() } else { format!("{others} other windows of Glyd Code are open") };
            words += &format!(" {open}. If it uses this model, it waits until the model is back.");
        }
        let after = json!({"when": "after", "label": if busy > 0 { "Save and reload after this answer" } else { "Save and reload" }});
        let now = json!({"when": "now", "label": "Save and reload now, and stop this answer"});
        json!({"ask": true, "again": true, "words": words, "ways": if busy > 0 { vec![after, now] } else { vec![after] }})
    }

    /// Every setting that a screen shows and the file sets, back to its default: those of the model `v` names and those for all. Without `"yes": true` it says what would go.
    fn all_back(&self, v: &Value) -> Result<Value, No> {
        let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let name = v["model"].as_str().unwrap_or("");
        let models = self.models();
        let place = models.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let spec = self.spec_named(&models, name)?;
        let whose = models.whose(name, &self.manifest);
        // (what guards an address that the person opened in the file by hand stays with it: that address is no setting of the screen)
        let by_hand = self.by_hand();
        let set: Vec<(&Row, Option<String>)> = ROWS
            .iter()
            .filter(|r| by_hand.is_none() || guards(r.key).is_none())
            .filter(|r| (!r.own || spec.is_some()) && r.kind().is_some())
            .filter_map(|r| match stands(&models, &whose, r, None).1 {
                Origin::File(section) => Some((r, section)),
                _ => None,
            })
            .collect();
        if set.is_empty() {
            return Ok(json!({"object": "glyd.settings.back", "none": true, "words": "Everything is already at its default."}));
        }
        if v["yes"] != true {
            let titles: Vec<&str> = set.iter().map(|(r, _)| r.title).collect();
            let whose = if spec.is_some() { format!("{name} and for all models") } else { "all models".into() };
            let mut words = String::new();
            if !titles.is_empty() {
                words += &format!("These settings for {whose} go back to their defaults: {}. Models that are loaded will reload.", titles.join(", "));
            }
            if let Some(h) = &by_hand {
                words += &format!(" Your settings file opens Glyd to other computers at {h}. That, and what protects it, stays as it is.");
            }
            return Ok(json!({"object": "glyd.settings.back", "words": words, "label": "Reset all to default"}));
        }
        let old = match std::fs::read_to_string(&place) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            r => r.map_err(|e| format!("{}: {e}", crate::os::tilde(&place)))?,
        };
        let held = known(v, &models, &old)?;
        let mut text = old.clone();
        for (r, section) in &set {
            text = crate::config::changed_from(&place, text, section.as_deref(), &[(r.key, None)])?.texts().1.to_string();
        }
        let file = crate::config::replaced(&place, old, text)?;
        let mut new = models.with_file(file.file.clone());
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let then = self.spec_named(&new, name)?;
        let key = spec.as_ref().filter(|o| then.as_ref().is_some_and(|n| n.arg != o.arg || n.own.flags != o.own.flags)).map(|o| o.arg.clone());
        if key.as_ref().is_some_and(|k| self.pool.status(k) == "loading") {
            return Err(No::new(409, "The model is still loading. Try again once it's ready."));
        }
        file.write(crate::config::By::Asked)?;
        let new = Arc::new(new);
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = new.clone();
        self.pool.set_limits(new.keep_alive(), new.max_loaded());
        let again = key.filter(|k| self.pool.is_loaded(k));
        self.pool.take_settings(Arc::new(move |name| new.own(name, &ident)), again.as_deref().map(|k| (k, Moment::After)));
        self.pool.events.emit("settings", "back", name, json!({}));
        Ok(
            json!({"object": "glyd.settings.saved", "file": held.then(|| file.texts().1), "again": again.is_some(), "words": "All settings are back to their defaults."}),
        )
    }

    /// The model loaded, with the settings as they are now: the answer comes when it is there.
    fn load_again(&self, v: &Value) -> Result<Value, No> {
        let spec = self.spec_now(&self.models(), v["model"].as_str().unwrap_or(""))?;
        self.pool.release(self.pool.acquire(&spec)?);
        let left: Vec<String> = self.pool.left_out(&spec.arg).iter().map(|l| format!(" {}.", l.words())).collect();
        Ok(json!({"object": "glyd.settings.loaded", "words": format!("{} is loaded.{}", spec.name, left.concat())}))
    }

    /// That the settings file is as the screen's window knows it: its text, and whether that window holds the file (`known`).
    pub(super) fn the_file_is_known(&self, v: &Value) -> Result<(String, bool), No> {
        let models = self.models();
        let text = models.place.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        let held = known(v, &models, &text)?;
        Ok((text, held))
    }

    /// The chat length and the requests at once that `spec`'s model is loaded with here, where nothing sets them.
    pub(super) fn usual(&self, spec: &Spec) -> Value {
        let agent = self.for_agent(spec);
        let context = self.plan_of(spec).and_then(|v| planned(&v, agent).ok());
        let users = flag_of(spec, "users").and_then(|n| n.parse::<usize>().ok()).or_else(|| crate::code::USERS.parse().ok().filter(|_| agent));
        json!({"context": context, "users": users})
    }

    /// The settings file as `glyd tune` wrote it at the person's word, whose words are `words`: it holds from the next load on. `wrote`: that text, of the one that the person knows with
    /// their choice in it. It is what is theirs and what is taken; where the file has another by now, what another program put there is not, and their window asks them about that alone.
    /// `held`: their window holds the file.
    pub(super) fn read_again(&self, v: &Value, words: &str, wrote: &str, held: bool) -> Result<Value, No> {
        let old = self.models();
        let place = old.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let mut words = words.to_string();
        if !held && std::fs::read_to_string(&place).is_ok_and(|now| now != wrote) {
            words.push_str(" Another app changed the file in the meantime. That part takes effect once Glyd is restarted.");
        }
        let mut new = old.with_file(crate::config::File::parse(wrote, &place)?);
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let models = Arc::new(new);
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = models.clone();
        self.pool.take_settings(Arc::new(move |name| models.own(name, &ident)), None);
        let name = v["model"].as_str().unwrap_or("");
        self.pool.events.emit("settings", "tune", name, json!({}));
        Ok(json!({"object": "glyd.settings.saved", "file": held.then_some(wrote), "again": true, "words": words}))
    }

    fn save_setting(&self, v: &Value) -> Result<Value, No> {
        // (one at a time: each is a change of the file as the one before left it)
        let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let c = self.look_at(v)?;
        let held = known(v, &c.models, c.file.texts().0)?;
        // (the window of the screen that asked knows it from its answer)
        c.file.write(crate::config::By::Asked)?;
        let moment = if v["when"] == "now" { Moment::Now } else { Moment::After };
        let models = Arc::new(c.models.clone());
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = models.clone();
        if c.row.key == "pin" {
            if let Ok(spec) = self.spec_now(&models, v["model"].as_str().unwrap_or("")) {
                self.pool.pin_unset(&spec.arg);
            }
        }
        self.pool.set_limits(models.keep_alive(), models.max_loaded());
        let now = models.clone();
        self.pool.take_settings(Arc::new(move |name| now.own(name, &ident)), c.again.as_deref().map(|k| (k, moment)));
        let file = models.place.as_ref().map_or(String::new(), |p| crate::os::tilde(p));
        self.pool.events.emit("settings", c.row.key, v["model"].as_str().unwrap_or(""), json!({}));
        Ok(
            json!({"object": "glyd.settings.saved", "file": held.then(|| c.file.texts().1), "again": c.again.is_some(), "words": format!("Saved in {file}.{}", if c.again.is_some() { String::new() } else { format!(" {}", c.holds()) })}),
        )
    }
}

/// Whether the screen's window holds the settings file of `models`, whose text is `text`: it says which state of the file it knows, and a change by another program is not taken along
/// with the person's (Err). (`of`: the file that it holds; a service that was started with another file has no part in that)
fn known(v: &Value, models: &Models, text: &str) -> Result<bool, No> {
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let held = v["of"].as_str().is_some_and(|of| models.place.as_deref().is_some_and(|p| real(p) == real(Path::new(of))));
    if held && v["known"] != crate::own_settings::sum_of(text) {
        return Err(No::new(409, "Your settings file has a change you haven't decided on yet. Choose whether to keep it first."));
    }
    Ok(held)
}

/// Whether several copies of the model run, which share one section of the file and are not loaded again as one.
fn copies(spec: Option<&Spec>) -> bool {
    spec.is_some_and(|s| s.own.replicas > 1)
}

/// Whether the model is one of the person's own that was made with a value for the setting `key`: no section of the file changes it.
fn made_with(spec: Option<&Spec>, key: &str) -> bool {
    let own = spec.and_then(|s| s.variant.as_ref());
    own.is_some_and(|v| key == "context" && v.context.is_some() || key == "users" && v.users.is_some())
}

/// What `spec`'s flag `name` holds.
fn flag_of<'a>(spec: &'a Spec, name: &str) -> Option<&'a str> {
    spec.own.flags.iter().rev().find(|(f, _)| f == name)?.1.as_deref()
}

/// `spec` with its flag `name` set to `value` (None: a switch, on).
fn with_flag(spec: &Spec, name: &str, value: Option<&str>) -> Spec {
    let mut s = spec.clone();
    s.own.flags.retain(|(f, _)| f != name);
    s.own.flags.push((name.into(), value.map(str::to_string)));
    s
}

/// `value` of `row` at the head of a sentence.
fn said(row: &Row, value: Option<&str>) -> String {
    match (row.key, value) {
        ("users", Some(n)) => format!("this computer doesn't have room for {n} requests at once"),
        (_, Some(v)) => format!("{}, {}, doesn't fit on this computer", row.title, row.say(v)),
        (_, None) => format!("{} doesn't fit on this computer at its default", row.title),
    }
}

/// A load's time, for a person.
fn seconds(t: f64) -> String {
    match t {
        t if t < 1.0 => "less than a second".into(),
        t if t < 1.5 => "a second".into(),
        t if t < 90.0 => format!("{t:.0} seconds"),
        t => format!("{:.0} minutes", t / 60.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes, SECRET};
    use super::*;
    use std::sync::atomic::Ordering;

    /// A folder with a config file, gone with the test.
    struct Kept(PathBuf);

    impl Kept {
        fn new(text: &str) -> Kept {
            let dir = std::env::temp_dir().join(format!("glyd-settings-{}-{}", std::process::id(), random_hex(6)));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.toml"), text).unwrap();
            Kept(dir)
        }

        fn file(&self) -> PathBuf {
            self.0.join("config.toml")
        }

        fn text(&self) -> String {
            std::fs::read_to_string(self.file()).unwrap()
        }

        /// The settings of a service that was started with this file.
        fn models(&self) -> Models {
            let file = crate::config::File::parse(&self.text(), &self.file()).unwrap();
            Models { file, place: Some(self.file()), usual_max: 2, ..Models::default() }
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn ask_as(addr: SocketAddr, secret: &str, body: Value) -> (u16, Value) {
        let body = body.to_string();
        let auth = control_auth(secret, addr.port(), "POST", PATH, &body, now_secs());
        let (code, text) = send_as(addr, "POST", PATH, Some(&body), None, Some(&auth), Duration::from_secs(20)).unwrap();
        (code, serde_json::from_str(&text).unwrap())
    }

    fn ask(addr: SocketAddr, body: Value) -> (u16, Value) {
        ask_as(addr, SECRET, body)
    }

    fn row<'v>(shown: &'v Value, part: &str, key: &str) -> &'v Value {
        let rows = || shown["parts"].as_array().unwrap().iter().flat_map(|p| p["rows"].as_array().unwrap());
        rows().find(|r| r["part"] == part && r["key"] == key).unwrap_or_else(|| panic!("no {key} in {part}"))
    }

    fn why(v: &Value) -> &str {
        v["error"]["message"].as_str().unwrap()
    }

    /// Every key of the file is on the screen or on the short list of those that are not, with why, and on one of them alone: a new flag shows by itself, or stops this.
    #[test]
    fn every_key_of_the_file_is_on_the_screen_or_has_a_reason_not_to_be() {
        let keys: Vec<String> =
            cmdtable::file_flags(false).map(|f| f.key()).chain(cmdtable::MODEL_KEYS.iter().chain(cmdtable::GLOBAL_KEYS).map(|k| k.name.to_string())).collect();
        let shown = |k: &str| ROWS.iter().any(|r| r.key == k);
        let kept = |k: &str| NOT_SHOWN.iter().find(|(n, _)| *n == k);
        let neither: Vec<&String> = keys.iter().filter(|k| !shown(k) && kept(k).is_none()).collect();
        assert!(neither.is_empty(), "on no screen, and with no reason why (ROWS or NOT_SHOWN): {neither:?}");
        for (k, why) in NOT_SHOWN {
            assert!(keys.iter().any(|x| x == k) && !shown(k) && why.len() > 15, "{k}: {why}");
        }
        for r in ROWS {
            assert!(keys.iter().any(|k| k == r.key), "{} is no key of the file", r.key);
        }
    }

    /// Every setting is said in plain words, takes what its flag takes, and says what it opens.
    #[test]
    fn a_setting_is_said_in_plain_words_and_says_what_it_opens() {
        let mut titles = std::collections::HashSet::new();
        for r in ROWS {
            let kind = r.kind().unwrap_or_else(|| panic!("{} is no key of the file", r.key));
            let model = cmdtable::file_flags(true).any(|f| f.key() == r.key) || cmdtable::MODEL_KEYS.iter().any(|k| k.name == r.key);
            assert!(!r.own || model, "{} is no key of a model's section", r.key);
            assert_eq!(r.words.is_empty() && r.key != "level", !r.entry.is_empty(), "{}", r.key);
            assert!(kind != Kind::Switch || r.words.len() == 2, "{}", r.key);
            assert!(r.text.ends_with('.') && r.text.len() < 230 && titles.insert((r.title, r.part)), "{}: {}", r.key, r.text);
            assert!(!r.title.contains("--") && !r.title.contains('_') && !r.title.ends_with('.'), "{}", r.title);
            let usual = [false, true].map(|agent| default_words(r, agent, agent));
            // (it stands beside the title in one line)
            assert!(usual.iter().all(|u| !u.is_empty() && u.len() < 36 && !u.contains(['(', '{', '_'])), "{}: {usual:?}", r.key);
            // (what opens Glyd to others, or keeps what people write)
            let opens = ["media_allow_private_urls", "allowed_origins", "allowed_hosts", "metrics_no_auth", "enable_log_requests", "enable_log_outputs"];
            assert_eq!(!r.asks.is_empty(), r.key.starts_with("allow_") || r.key == "responses_store" || opens.contains(&r.key), "{}", r.key);
        }
        // the words of a choice are the flag's own: the engine takes each
        for r in ROWS.iter().filter(|r| !r.words.is_empty() && r.kind() != Some(Kind::Switch)) {
            let f = r.flag().unwrap();
            assert!(r.words.iter().all(|(v, _)| f.text.contains(v) || f.default.contains(v)), "{}: {}", r.key, f.text);
        }
    }

    /// What opens Glyd to others is said before it is turned on, and taken back without a question; and everything goes back to its default at one word.
    #[test]
    fn what_opens_is_asked_about_and_all_goes_back() {
        let kept = Kept::new("[model.\"a/x\"]\ntemperature = 0.2\n# mine\n[global]\nmax_loaded = 3\n");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let way = |d: &str, key: &str, v: Value| ask(addr, json!({"do": d, "model": "a/x", "part": "network", "key": key, "value": v}));
        for (key, on, off) in [("metrics_no_auth", "true", "false"), ("allowed_origins", "http://a.example", "")] {
            let (code, v) = way("check", key, json!(on));
            let asks = ROWS.iter().find(|r| r.key == key).unwrap().asks;
            assert!(code == 200 && v["ask"] == true && v["words"].as_str().unwrap().starts_with(asks), "{key}: {v}");
            let (code, v) = way("check", key, if off.is_empty() { Value::Null } else { json!(off) });
            assert_eq!((code, &v["ask"]), (200, &json!(false)), "{key}: {v}");
        }
        assert!(!kept.text().contains("host"));
        let (_, v) = ask(addr, json!({"do": "defaults", "model": "a/x"}));
        let words = v["words"].as_str().unwrap();
        assert!(words.contains("Creativity") && words.contains("Models loaded at once"), "{words}");
        assert!(kept.text().contains("max_loaded = 3"));
        let (code, v) = ask(addr, json!({"do": "defaults", "model": "a/x", "yes": true}));
        assert_eq!(code, 200, "{v}");
        assert!(!kept.text().contains("max_loaded") && !kept.text().contains("temperature") && kept.text().contains("# mine"), "{}", kept.text());
        assert_eq!(stands(&sv.models(), "a/x", ROWS.iter().find(|r| r.key == "temperature").unwrap(), None), (None, Origin::Default));
        assert_eq!(ask(addr, json!({"do": "defaults", "model": "a/x", "yes": true})).1["none"], true);
    }

    #[test]
    fn what_is_typed_is_read_as_a_person_writes_it() {
        let of = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        for (key, typed, read) in [
            ("context", " 65,536 ", "65536"),
            ("temperature", "0.70", "0.7"),
            ("keep_alive", "2h", "2h"),
            ("keep_alive", "never", "never"),
            ("pin", "true", "true"),
        ] {
            assert_eq!(of(key).read(typed).as_deref(), Ok(read), "{key}");
        }
        for (key, typed) in [
            ("context", "lots"),
            ("context", "1"),
            ("users", "0"),
            ("users", "1.5"),
            ("temperature", "3"),
            ("temperature", "NaN"),
            ("keep_alive", "soon"),
            ("pin", "maybe"),
            ("level", "eagle"),
        ] {
            let no = of(key).read(typed).unwrap_err();
            assert!(no.starts_with(of(key).title) && no.contains(typed), "{no}");
        }
        assert_eq!([grouped("1"), grouped("999"), grouped("1000"), grouped("16777216")], ["1", "999", "1,000", "16,777,216"]);
    }

    #[test]
    fn a_level_and_a_time_are_said_in_words() {
        let of = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        let levels: Vec<String> = of("level").words_of().into_iter().map(|(_, w)| w).collect();
        assert_eq!(
            levels,
            [
                "Full quality (penguin, lossless)",
                "High quality (kestrel, 6.5 bits)",
                "Good quality (linnet, 5.5 bits)",
                "Small (wren, 4.5 bits)",
                "Smallest (hummingbird, 2 to 3 bits)"
            ]
        );
        assert_eq!([of("keep_alive").say("never"), of("keep_alive").say("5m")], ["Until the memory is needed", "5m"]);
        // (an amount has its unit, and one that is none is said so)
        let said: Vec<String> = [
            ("max_body_bytes", "16777216"),
            ("max_body_bytes", "1000"),
            ("wait_cap", "none"),
            ("wait_cap", "1"),
            ("busy_timeout", "0"),
            ("sleep_memory", "16"),
        ]
        .into_iter()
        .map(|(k, v)| of(k).say(v))
        .collect();
        assert_eq!(said, ["16 MiB", "1,000 bytes", "none", "1 second", "never", "16 GiB"]);
        let usual = ["sleep_idle_seconds", "max_queue", "max_image_fetch_size", "no_models_autoload", "tool_strict", "responses_store"]
            .map(|k| default_words(of(k), true, true));
        assert_eq!(usual, ["never", "none", "64 MiB", "On", "When a specific tool is requested", "none"]);
        // (a folder that is not there is not taken)
        let here = std::env::temp_dir().display().to_string();
        assert_eq!(of("model_folders").read(&here), Ok(here.clone()));
        for gone in [format!("{here}, /no/such/folder"), "make".into()] {
            assert!(of("model_folders").read(&gone).unwrap_err().contains("there's no folder"), "{gone}");
        }
        assert_eq!([seconds(0.4), seconds(1.2), seconds(14.2), seconds(200.0)], ["less than a second", "a second", "14 seconds", "3 minutes"]);
    }

    /// A change of the context: looked at, kept in set by the model section with the rest of the file as it was, and there when the model is loaded again.
    #[test]
    fn a_context_is_kept_and_holds_when_the_model_is_loaded_again() {
        let kept = Kept::new("# mine\n[global]\nkeep_alive = \"10m\"  # a while\n");
        let f = Fakes::new();
        f.room.store(80_000, Ordering::SeqCst);
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        let spec = |sv: &Server| sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec(&sv)).unwrap());
        let (code, shown) = ask(addr, json!({"do": "show", "model": "a/x"}));
        assert_eq!(code, 200, "{shown}");
        let r = row(&shown, "model.own", "context");
        assert_eq!((&r["value"], &r["source"], &r["changed"], &r["held"]), (&Value::Null, &json!("default"), &json!(false), &Value::Null));
        let r = row(&shown, "memory.own", "keep_alive");
        assert_eq!((&r["value"], &r["source"], &r["changed"]), (&json!("10m"), &json!("Set in your settings file, for all models"), &json!(false)));
        assert_eq!(row(&shown, "memory", "keep_alive")["changed"], true);
        assert_eq!(
            ask(addr, json!({"do": "fits", "model": "a/x"})).1["context"]["words"],
            "This computer has room for up to 65,536, which is the most this model can read."
        );

        let change = |go: &str| ask(addr, json!({"do": go, "model": "a/x", "key": "context", "part": "model.own", "value": "32768"}));
        let (code, asked) = change("check");
        assert_eq!((code, &asked["ask"], &asked["again"], asked["ways"].as_array().unwrap().len()), (200, &json!(true), &json!(true), 1), "{asked}");
        assert!(asked["words"].as_str().unwrap().starts_with("To change this, a/x has to reload. That took less than a second last time."), "{asked}");
        assert!(!kept.text().contains("32768"), "a look writes nothing");
        let (code, saved) = change("save");
        assert_eq!((code, &saved["again"]), (200, &json!(true)), "{saved}");
        assert_eq!(kept.text(), "# mine\n[global]\nkeep_alive = \"10m\"  # a while\n\n[model.\"a/x\"]\ncontext = 32768\n");
        assert!(!sv.pool.is_loaded("a/x"), "it is unloaded, and the next request loads it");
        assert_eq!(context_of(&spec(&sv)), Some(32_768));
        let (code, loaded) = ask(addr, json!({"do": "load", "model": "a/x"}));
        assert_eq!((code, &loaded["words"], sv.pool.is_loaded("a/x")), (200, &json!("a/x is loaded."), true));
        // and back to the default: the key is taken out again
        let (code, _) = ask(addr, json!({"do": "save", "model": "a/x", "key": "context", "value": null}));
        assert_eq!((code, kept.text().contains("32768"), context_of(&spec(&sv))), (200, false, None));
    }

    /// What is set for a model is what it is loaded with, by whatever name it was set and loaded: a ready-made download is loaded by its repo's name, and the file and a request have
    /// the model's. It hangs on nothing else: not on whether the model was loaded as it was set, nor on when the request came.
    #[test]
    fn what_is_set_for_a_model_is_what_it_is_loaded_with() {
        const SHORT: &str = "nemotron3.5:30b-a3b:wren";
        const PACK: &str = "glyd/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-wren";
        let own = std::env::temp_dir().join(format!("glyd-settled-{}-{}", std::process::id(), random_hex(6)));
        let mine = crate::variant::Variant { name: "mine".into(), from: "a/x".into(), system: Some("Be brief.".into()), ..Default::default() };
        crate::variant::save_in(&own, &mine, &Manifest::load()).unwrap();
        // (the name in a request, the key that the model is loaded by, and the section that the settings go to)
        for (name, key, section) in
            [(SHORT, PACK, SHORT), (PACK, PACK, PACK), ("a/x", "a/x", "a/x"), ("a/x:kestrel", "a/x:kestrel", "a/x:kestrel"), ("mine", "a/x", "a/x")]
        {
            for loaded in [true, false] {
                let what = format!("{name}, {}", if loaded { "loaded" } else { "not loaded" });
                let (kept, f) = (Kept::new(""), Fakes::new());
                f.room.store(400_000, Ordering::SeqCst);
                f.here.lock().unwrap().push(PACK.into());
                let (addr, sv) = live_with(&f, None, None, true, Models { variants: Some(own.clone()), ..kept.models() });
                let spec = |name: &str| sv.spec_now(&sv.models(), name).unwrap();
                let before = spec(name);
                assert_eq!(before.arg, key, "{what}");
                if loaded {
                    sv.pool.release(sv.pool.acquire(&before).unwrap());
                }
                let set = |key: &str, part: &str, value: Value| {
                    let (code, said) = ask(addr, json!({"do": "save", "model": name, "key": key, "part": part, "value": value}));
                    assert_eq!(code, 200, "{what}: {key}: {said}");
                };
                set("context", "model.own", json!("32768"));
                set("users", "people.own", json!("3"));
                set("no_draft", "answers.own", json!("true"));
                set("keep_alive", "memory.own", json!("1h"));
                set("pin", "memory.own", json!("true"));
                assert!(kept.text().starts_with(&format!("[model.\"{section}\"]\ncontext = 32768\n")), "{what}: {}", kept.text());
                // (a request that came before the change has it all the same, where the model was loaded)
                sv.pool.release(sv.pool.acquire(&if loaded { before } else { spec(name) }).unwrap());
                let has = |sv: &Server| sv.pool.lock().entries.iter().find(|e| e.spec.arg == key).map(|e| e.spec.own.clone()).unwrap();
                let flag = |own: &Own, name: &str| own.flags.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone());
                let now = has(&sv);
                assert_eq!((flag(&now, "context"), flag(&now, "users")), (Some(Some("32768".into())), Some(Some("3".into()))), "{what}");
                assert_eq!((flag(&now, "no-draft"), now.keep_alive, now.pin), (Some(None), Some(Some(Duration::from_secs(3600))), true), "{what}");
                // back to the default, and while it stays loaded
                set("pin", "memory.own", Value::Null);
                assert_eq!((has(&sv).pin, has(&sv).keep_alive), (false, Some(Some(Duration::from_secs(3600)))), "{what}");
                set("context", "model.own", Value::Null);
                sv.pool.release(sv.pool.acquire(&spec(name)).unwrap());
                assert_eq!((flag(&has(&sv), "context"), flag(&has(&sv), "users")), (None, Some(Some("3".into()))), "{what}");
            }
        }
        // a section under the download's own name is the model's too, and the one that is changed: there is no second one
        let (kept, f) = (Kept::new(&format!("[model.\"{PACK}\"]\ncontext = 4096\nusers = 2\n")), Fakes::new());
        f.room.store(400_000, Ordering::SeqCst);
        f.here.lock().unwrap().push(PACK.into());
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        assert_eq!(context_of(&sv.spec_now(&sv.models(), SHORT).unwrap()), Some(4096));
        assert_eq!(ask(addr, json!({"do": "save", "model": SHORT, "key": "context", "part": "model.own", "value": "8192"})).0, 200);
        assert_eq!(ask(addr, json!({"do": "save", "model": SHORT, "key": "no_draft", "part": "answers.own", "value": "true"})).0, 200);
        assert_eq!(kept.text(), format!("[model.\"{PACK}\"]\ncontext = 8192\nusers = 2\nno_draft = true\n"));
        // one that was made with a chat length of its own keeps it, and says so
        crate::variant::save_in(&own, &crate::variant::Variant { name: "long".into(), context: Some(16_384), ..mine }, &Manifest::load()).unwrap();
        let kept = Kept::new("");
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, Models { variants: Some(own.clone()), ..kept.models() });
        let shown = ask(addr, json!({"do": "show", "model": "long"})).1;
        let r = row(&shown, "model.own", "context");
        assert_eq!((&r["value"], &r["held"]), (&json!("16384"), &json!("long was made with one of its own: make it again to change it.")));
        let (code, why) = ask(addr, json!({"do": "save", "model": "long", "key": "context", "part": "model.own", "value": "2048"}));
        assert!(code == 409 && why.to_string().contains("made with one of its own") && kept.text().is_empty(), "{why}");
        let _ = std::fs::remove_dir_all(&own);
    }

    #[test]
    fn what_does_not_fit_is_refused_with_the_nearest_that_does() {
        let kept = Kept::new("");
        let f = Fakes::new();
        f.room.store(40_000, Ordering::SeqCst);
        let (addr, _sv) = live_with(&f, None, None, true, kept.models());
        let check = |key: &str, value: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
        let (code, v) = check("context", "50000");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("40000")), "{v}");
        assert_eq!(why(&v), "A chat length of 50,000 tokens doesn't fit: there isn't enough memory. The longest that fits is 40,000.");
        // past what the model reads
        let (code, v) = check("context", "100000");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("40000")), "{v}");
        // more requests than leave room for the context that is set
        assert_eq!(check("context", "10000").0, 200);
        let (code, v) = check("users", "9");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("4")), "{v}");
        assert_eq!(
            why(&v),
            "this computer doesn't have room for 9 requests at once: there's no room left for your chat length of 10,000 tokens. The most that fits is 4."
        );
        assert_eq!(check("users", "4").0, 200);
        assert_eq!(kept.text(), "[model.\"a/x\"]\ncontext = 10000\nusers = 4\n");
    }

    /// Compressed chats: what they save is the plans', a model they save nothing with is refused and says why, and with them on Drafting is held.
    #[test]
    fn compressed_chats_say_what_they_save_here_or_why_not() {
        let kept = Kept::new("");
        let f = Fakes::new();
        f.room.store(200_000, Ordering::SeqCst);
        let (addr, _sv) = live_with(&f, None, None, true, kept.models());
        let shown = |key: &str| {
            let (code, v) = ask(addr, json!({"do": "show", "model": "a/x"}));
            assert_eq!(code, 200, "{v}");
            row(
                &v,
                match key {
                    "kv" => "memory",
                    "no_draft" => "answers.own",
                    _ => "model.own",
                },
                key,
            )
            .clone()
        };
        let set = |key: &str, value: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
        // one request at a time: nothing is saved, and it cannot be turned on
        let r = shown("kv");
        let why_not = "with a chat length of 8,192 tokens and one request at a time it saves no memory.";
        assert_eq!((&r["shown"], &r["held"]), (&json!("Off"), &json!(format!("It can't be turned on: {why_not}"))), "{r}");
        let (code, v) = set("kv", "lossless");
        assert_eq!((code, why(&v).to_string(), kept.text().as_str()), (422, format!("Chat memory can't be compressed: {why_not}"), ""));
        // two: next to nothing, said, and it may be turned on all the same
        assert_eq!(set("users", "2").0, 200);
        let r = shown("kv");
        assert!(r["held"].is_null() && r["text"].as_str().unwrap().ends_with("It saves less than 5% with this model's current settings."), "{r}");
        // four: what the plans say
        assert_eq!((set("users", "4").0, set("context", "32768").0), (200, 200));
        let r = shown("kv");
        assert_eq!(r["held"], Value::Null, "{r}");
        assert!(r["text"].as_str().unwrap().ends_with("It saves about 0.3 GB with this model's current settings."), "{r}");
        assert_eq!(shown("no_draft")["held"], Value::Null);
        let (code, v) = ask(addr, json!({"do": "check", "model": "a/x", "key": "kv", "value": "lossless"}));
        assert!(code == 200 && v["words"].as_str().unwrap().contains("It saves about 0.3 GB"), "{v}");
        assert_eq!(set("kv", "lossless").0, 200);
        assert!(kept.text().contains("[global]\nkv = \"lossless\"\n"), "for all models: {}", kept.text());
        assert_eq!((shown("kv")["shown"].clone(), shown("no_draft")["held"].clone()), (json!("On"), json!("Drafting is off while chat memory is compressed.")));
        // back to one request: it is on, isn't used, and can be turned off
        assert_eq!(set("users", "1").0, 200);
        let r = shown("kv");
        assert!(r["held"].is_null() && r["text"].as_str().unwrap().contains("It has no effect right now: with a chat length of"), "{r}");
        assert_eq!((shown("no_draft")["held"].clone(), set("kv", "bf16").0), (Value::Null, 200));
    }

    /// What Glyd was started with goes over the file: it is shown as held there, and isn't changed.
    #[test]
    fn a_value_from_the_start_is_held() {
        let kept = Kept::new("[model.\"a/x\"]\nusers = 3\n");
        let held = Models {
            started: vec![("users".into(), Some("8".into()), Source::Env("GLYD_USERS".into())), ("context".into(), Some("4096".into()), Source::Flag)],
            ..kept.models()
        };
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, held);
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!(row(&shown, "people.own", "users")["held"], "It can't be changed here while GLYD_USERS is set.");
        assert_eq!(row(&shown, "people.own", "users")["shown"], "8");
        assert_eq!(row(&shown, "model.own", "context")["held"], "It can't be changed here while Glyd runs with --context.");
        for (key, value) in [("users", json!("2")), ("context", json!("8192")), ("users", Value::Null)] {
            let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
            assert_eq!(code, 409, "{v}");
        }
        assert_eq!(kept.text(), "[model.\"a/x\"]\nusers = 3\n");
        // a level in the model's name is the name's
        let named = ask(addr, json!({"do": "show", "model": "a/x:penguin"})).1;
        let level = row(&named, "model.own", "level");
        // (each says its own half, so that nothing stands there twice)
        assert_eq!(level["source"], "Part of the model's name");
        assert!(level["held"].as_str().unwrap().starts_with("To change it, pick the same model at another quality"));
    }

    /// The account's own program on this computer alone: no API key's holder, no page of another origin, no other key's signature; and only the settings of the screen.
    #[test]
    fn nobody_else_reads_or_changes_a_setting() {
        let kept = Kept::new("");
        let (addr, _sv) = live_with(&Fakes::new(), None, Some("sk"), true, kept.models());
        let body = json!({"do": "save", "model": "a/x", "key": "pin", "value": "true"}).to_string();
        let sent = |key: Option<&str>, auth: Option<&str>| send_as(addr, "POST", PATH, Some(&body), key, auth, Duration::from_secs(20)).unwrap().0;
        let good = control_auth(SECRET, addr.port(), "POST", PATH, &body, now_secs());
        let theirs = control_auth("another account's", addr.port(), "POST", PATH, &body, now_secs());
        let other = control_auth(SECRET, addr.port(), "POST", "/v1/glyd/unload", &body, now_secs());
        assert_eq!([sent(None, Some(&good)), sent(Some("sk"), None), sent(Some("sk"), Some(&theirs)), sent(Some("sk"), Some(&other))], [401, 403, 403, 403]);
        assert_eq!(kept.text(), "");
        assert_eq!(sent(Some("sk"), Some(&good)), 200);
        assert_eq!(kept.text(), "[model.\"a/x\"]\npin = true\n");
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, kept.models());
        for key in ["host", "api_key", "key_policy", "weights_dir", "", "pin\"]\nhost"] {
            assert_eq!(ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": "true"})).0, 404, "{key}");
        }
        assert_eq!(kept.text(), "[model.\"a/x\"]\npin = true\n");
    }

    /// A reply that is being written ends before its model goes, and a request that comes meanwhile waits for the model as it is loaded then; or it goes at once.
    #[test]
    fn a_model_in_use_loads_again_after_its_reply_or_now() {
        let kept = Kept::new("");
        let f = Fakes::new();
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        let set = |v: &str, when: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": "context", "value": v, "when": when})).1;
        let reply = sv.pool.acquire(&spec).unwrap();
        let asked = ask(addr, json!({"do": "check", "model": "a/x", "key": "context", "value": "2048"})).1;
        assert!(asked["words"].as_str().unwrap().ends_with("It's writing an answer right now."), "{asked}");
        assert_eq!(asked["ways"].as_array().unwrap().iter().map(|w| w["when"].as_str().unwrap()).collect::<Vec<_>>(), ["after", "now"]);
        set("2048", "after");
        assert!(sv.pool.is_loaded("a/x"));
        let (sv2, spec2) = (sv.clone(), spec.clone());
        let next = std::thread::spawn(move || sv2.pool.acquire(&spec2).unwrap());
        std::thread::sleep(Duration::from_millis(100));
        assert!(!next.is_finished(), "the next request waits");
        sv.pool.release(reply);
        let next = next.join().unwrap();
        let flags = |sv: &Server| sv.pool.lock().entries.iter().map(|e| e.spec.own.flags.clone()).collect::<Vec<_>>();
        assert_eq!(flags(&sv), [vec![("context".to_string(), Some("2048".to_string()))]], "it was asked for before the change, and has it all the same");
        // now: the reply that is written stops, and its end says nothing of the model that is loaded after it
        set("4096", "now");
        assert!(!sv.pool.is_loaded("a/x"));
        let new = sv.pool.acquire(&spec).unwrap();
        sv.pool.release(next);
        assert_eq!(sv.pool.in_flight("a/x"), 1);
        sv.pool.release(new);
        assert_eq!(f.log.lock().unwrap().iter().filter(|l| l.starts_with("start")).count(), 3);
    }

    /// A change on the screen is made to the state of the file that the person knows, and to no other.
    #[test]
    fn a_change_by_another_program_is_not_taken_along_with_the_persons() {
        let kept = Kept::new("[global]\nmax_loaded = 3\n");
        let known = crate::own_settings::sum_of(&kept.text());
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, kept.models());
        let save = |known: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": "pin", "value": "true", "of": kept.file(), "known": known}));
        let theirs = "[global]\nmax_loaded = 3\nhost = \"0.0.0.0\"\n";
        std::fs::write(kept.file(), theirs).unwrap();
        let (code, v) = save(&known);
        assert_eq!((code, kept.text().as_str()), (409, theirs), "{v}");
        let (code, v) = save(&crate::own_settings::sum_of(theirs));
        assert_eq!((code, v["file"].as_str().unwrap()), (200, kept.text().as_str()));
        assert!(kept.text().contains("pin = true"));
        // (a window that holds another file than this service's says nothing of this one)
        let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "key": "pin", "value": "false", "of": "/no/such/file.toml", "known": "x"}));
        assert_eq!((code, &v["file"]), (200, &Value::Null));
    }

    /// What needs no load holds at once.
    #[test]
    fn how_long_a_model_stays_holds_for_the_loaded_one() {
        let kept = Kept::new("");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec).unwrap());
        let status = || serde_json::from_str::<Value>(&sv.pool.status_json(1)).unwrap();
        let save = |part: &str, key: &str, value: Value| {
            let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "part": part, "key": key, "value": value}));
            assert_eq!((code, &v["again"]), (200, &json!(false)), "{v}");
        };
        save("memory", "keep_alive", json!("1h"));
        assert_eq!((&status()["models"][0]["keep_alive_secs"], &status()["keep_alive_secs"]), (&json!(3600), &json!(3600)));
        save("memory.own", "keep_alive", json!("2h"));
        assert_eq!(status()["models"][0]["keep_alive_secs"], 7200);
        save("memory", "max_loaded", json!("7"));
        assert_eq!(status()["max_loaded"], 7);
        sv.pool.pin("a/x", false);
        save("memory.own", "pin", json!("true"));
        assert_eq!(status()["models"][0]["pinned"], true);
        assert_eq!(kept.text(), "[global]\nkeep_alive = \"1h\"\nmax_loaded = 7\n\n[model.\"a/x\"]\nkeep_alive = \"2h\"\npin = true\n");
        save("memory", "max_loaded", Value::Null);
        assert_eq!(status()["max_loaded"], 2);
    }

    /// The room for an answer is Glyd Code's own: nothing loads again for it, the list of models says it, and one that leaves the conversation too little is refused with the most that does.
    #[test]
    fn the_room_for_an_answer_holds_without_a_load() {
        let kept = Kept::new("");
        let fakes = Fakes::new();
        fakes.room.store(32_768, Ordering::SeqCst);
        let (addr, sv) = live_with(&fakes, Some(Duration::from_secs(300)), None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec).unwrap());
        let set = |v: Value| ask(addr, json!({"do": "save", "model": "a/x", "part": "answers", "key": "reply_room", "value": v}));
        let listed = || {
            serde_json::from_str::<Value>(&sv.models_json()).unwrap()["data"].as_array().unwrap().iter().find(|m| m["id"] == "a/x").unwrap()["reply_room"]
                .clone()
        };
        assert_eq!(listed(), Value::Null);
        let window = sv.plan_of(&spec).and_then(|v| planned(&v, false).ok()).unwrap();
        let most = crate::code::most_room(window);
        let (code, v) = set(json!((most + 1).to_string()));
        assert_eq!((code, v["error"]["nearest"].as_str()), (422, Some(most.to_string().as_str())), "{v}");
        assert!(why(&v).contains("too little of the chat length"), "{v}");
        let (code, v) = set(json!(most.to_string()));
        assert_eq!((code, &v["again"]), (200, &json!(false)), "{v}");
        assert!(v["words"].as_str().unwrap().contains("doesn't reload") && sv.pool.is_loaded(&spec.arg), "{v}");
        assert_eq!((listed(), kept.text()), (json!(most), format!("[global]\nreply_room = {most}\n")));
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!(row(&shown, "answers", "reply_room")["shown"], format!("{} tokens", grouped(&most.to_string())));
        set(Value::Null);
        assert_eq!(listed(), Value::Null);
        assert!(row(&ask(addr, json!({"do": "show", "model": "a/x"})).1, "answers", "reply_room")["shown"].as_str().unwrap().starts_with("Automatic"));
    }

    /// What `glyd tune` wrote at the person's word holds in the service from the next load on, and the window that asked is told of the file; nothing begins unasked, beside a reply, or
    /// where the file has a change that the person does not know of.
    #[test]
    #[cfg(unix)]
    fn what_was_tried_and_chosen_holds() {
        let kept = Kept::new("[model.\"a/x\"]\nno_draft = true\n");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let told = |v: Value| ask(addr, v);
        let (code, v) = told(json!({"do": "try", "model": "a/x"}));
        assert!(code == 409 && why(&v).contains("Nothing is being tried"), "{v}");
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        let reply = sv.pool.acquire(&spec).unwrap();
        let (code, v) = told(json!({"do": "try", "model": "a/x", "begin": true}));
        assert!(code == 409 && why(&v).contains("is busy"), "{v}");
        sv.pool.release(reply);
        // (`more`: what another program puts into the file meanwhile)
        let stand_in = |more: &str| {
            let mut c = std::process::Command::new("sh");
            let run = r#"echo '{"text": "found", "section": "a/x", "choices": [{"n": 1, "label": "drafting on", "sets": [["no_draft", "false"]]}]}'; read n; printf '[model."a/x"]\nno_draft = false\n%s' "$2" > "$1"; echo "Written for a/x""#;
            c.args(["-c", run, "sh"]).arg(kept.file()).arg(more);
            *sv.trying.lock().unwrap() = Some(super::super::trying::Trying::start("a/x", c).unwrap());
            (0..200).find(|_| {
                std::thread::sleep(Duration::from_millis(20));
                told(json!({"do": "try", "model": "a/x"})).1["found"] == true
            })
        };
        assert!(stand_in("").is_some());
        let of = kept.file().display().to_string();
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": "another"}));
        assert!(code == 409 && why(&v).contains("haven't decided on"), "{v}");
        assert!(kept.text().contains("true"));
        let known = crate::own_settings::sum_of(&kept.text());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": known}));
        assert_eq!(
            (code, v["object"].as_str(), v["words"].as_str(), v["file"].as_str()),
            (200, Some("glyd.settings.saved"), Some("Written for a/x"), Some(kept.text().as_str())),
            "{v}"
        );
        assert!(kept.text().contains("false"));
        let (value, _) = stands(&sv.models(), "a/x", ROWS.iter().find(|r| r.key == "no_draft").unwrap(), None);
        assert_eq!(value.as_deref(), Some("false"));
        // (a window that names a file it does not hold is told nothing of this one)
        std::fs::write(kept.file(), "[model.\"a/x\"]\nno_draft = true\n").unwrap();
        assert!(stand_in("").is_some());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": "/another/config.toml", "known": "another"}));
        assert_eq!((code, &v["file"]), (200, &Value::Null), "{v}");
        // (a change by another program while it ran is not taken along with the choice)
        std::fs::write(kept.file(), "[model.\"a/x\"]\nno_draft = true\n").unwrap();
        assert!(stand_in("temperature = 1.5\n").is_some());
        let known = crate::own_settings::sum_of(&kept.text());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": known}));
        assert_eq!((code, v["words"].as_str()), (200, Some("Written for a/x")), "{v}");
        assert_eq!(kept.text(), format!("{}temperature = 1.5\n", v["file"].as_str().unwrap()));
        let row = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        assert_eq!(stands(&sv.models(), "a/x", row("temperature"), None).0, None);
        // (stopped, nothing is there to answer)
        assert!(stand_in("").is_some());
        assert_eq!(told(json!({"do": "try", "model": "a/x", "answer": "stop"})).1["stopped"], true);
        assert_eq!(told(json!({"do": "try", "model": "a/x", "answer": "1"})).0, 409);
    }

    /// `glyd code`'s service: two requests at once and no end to a model's stay, where the person has said nothing.
    #[test]
    fn an_agents_service_has_its_own_defaults_and_the_file_goes_over_them() {
        let kept = Kept::new("[model.\"a/x\"]\nload_on_startup = true\n");
        let mut models = kept.models();
        models.for_an_agent();
        assert_eq!((models.keep_alive(), models.file.on_startup().len()), (None, 0));
        let said = crate::config::File::parse("[global]\nkeep_alive = \"10m\"\n", &kept.file()).unwrap();
        assert_eq!(models.with_file(said).keep_alive(), Some(Duration::from_secs(600)));
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, models);
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!([&row(&shown, "people.own", "users")["shown"], &row(&shown, "memory.own", "keep_alive")["shown"]], ["2", "Until the memory is needed"]);
        // with no model of Glyd's in use, there is what is for all of them
        let shown = ask(addr, json!({"do": "show", "model": ""})).1;
        assert_eq!(
            shown["parts"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect::<Vec<_>>(),
            ["answers", "memory", "people", "media", "network", "records", "programs"]
        );
        assert_eq!(ask(addr, json!({"do": "save", "model": "", "part": "memory", "key": "max_loaded", "value": "3"})).0, 200);
        assert!(kept.text().contains("[global]\nmax_loaded = 3\n"));
        // what does nothing in this service is not on its screen, and is not changed there: the background service's has it
        let keys =
            |v: &Value| v["parts"].as_array().unwrap().iter().flat_map(|p| p["rows"].as_array().unwrap()).map(|r| r["key"].to_string()).collect::<HashSet<_>>();
        let theirs = Kept::new("");
        let (background, _sv) = live_with(&Fakes::new(), None, None, true, theirs.models());
        let all = keys(&ask(background, json!({"do": "show", "model": "a/x"})).1);
        let here = keys(&ask(addr, json!({"do": "show", "model": "a/x"})).1);
        let mut more: Vec<&str> = all.difference(&here).map(|k| k.trim_matches('"')).collect();
        more.sort_unstable();
        assert_eq!(more, ["allow_remote_manage", "load_on_startup", "port", "tls_cert", "tls_client_auth", "tls_client_ca", "tls_key"]);
        let (code, why) = ask(addr, json!({"do": "save", "model": "", "part": "network", "key": "port", "value": "12000"}));
        assert!(code == 409 && why.to_string().contains("background service"), "{why}");
    }

    /// Whatever a person saved, Glyd Code opens: a setting that a model's server would not start with is left out, by itself, and named with the reason, and stands on the screen as it
    /// was saved. One that was asked for with this start is refused as ever, and so is a new one that no server would start with.
    #[test]
    fn a_saved_setting_that_is_refused_is_left_out_and_said() {
        let text = "[global]\nchat_template = \"/no/such.jinja\"\ntop_p = 0.9\nexact_replies = true\n\n[model.\"a/x\"]\nchat_template = \"/nor/this.jinja\"\nusers = 3\n";
        let kept = Kept::new(text);
        let mut models = kept.models();
        assert!(models.check(&ident).is_err(), "the background service names it and stops");
        models.for_an_agent();
        models.leave_out(&ident);
        assert_eq!(models.check(&ident), Ok(()));
        let left = |m: &Models| m.left.iter().map(|l| (l.saved.flag.clone(), l.saved.at.clone())).collect::<Vec<_>>();
        assert_eq!(left(&models), [("chat-template".to_string(), "[global]".to_string()), ("chat-template".to_string(), "[model.\"a/x\"]".to_string())]);
        let own = models.own("a/x", &ident);
        let has = |own: &Own| own.flags.iter().map(|(f, _)| f.clone()).collect::<Vec<_>>();
        assert!(!has(&own).contains(&"chat-template".into()) && has(&own).contains(&"top-p".into()) && has(&own).contains(&"users".into()), "{own:?}");
        assert!(own.left[0].words().starts_with("Chat template (chat_template in your settings) isn't in use: "), "{}", own.left[0].words());
        // (given with this start, by a flag or a variable, it is refused)
        let mut asked = Models { fixed: vec![("chat-template".into(), Some("/no/such.jinja".into()))], ..kept.models() };
        asked.for_an_agent();
        asked.leave_out(&ident);
        assert!(asked.check(&ident).is_err() && asked.own("a/x", &ident).saved.iter().all(|s| s.flag != "chat-template"));
        // what a model's server says when it is started: the saved one that it names is the one, and where the memory is short none is
        for (why, flag) in [
            ("glyd: exact replies (--exact-replies) are not held on the CPU backend: nothing there checks it", Some("exact-replies")),
            ("glyd: --top-p 0.9: with --exact-replies it is another", Some("top-p")),
            ("glyd: --top-p-of-another: not a flag", None),
            ("glyd: larger does not fit this computer's memory; --users 3", None),
            ("glyd: the files are damaged", None),
        ] {
            assert_eq!(refused_by(why, &own).map(|s| s.flag.as_str()), flag, "{why}");
        }
        // the screen has it as it was saved, and says that it is not in use; another setting can be changed beside it, and a new one that no server takes is refused
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, models);
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        let r = row(&shown, "answers", "chat_template");
        assert!(r["text"].as_str().unwrap().contains("It isn't in use right now: "), "{r}");
        // (on Windows with the disk before it)
        assert!(r["value"].as_str().unwrap().ends_with("/nor/this.jinja"), "{r}");
        assert_eq!(ask(addr, json!({"do": "save", "model": "a/x", "part": "answers", "key": "top_p", "value": "0.8"})).0, 200);
        let (code, why) = ask(addr, json!({"do": "save", "model": "a/x", "part": "answers", "key": "chat_template", "value": "/a/third.jinja"}));
        assert!(code != 200 && kept.text().contains("/nor/this.jinja"), "{why}");
        assert_eq!(ask(addr, json!({"do": "save", "model": "a/x", "part": "answers", "key": "chat_template", "value": null})).0, 200);
    }

    /// Every setting of `glyd serve` that stands in `[global]` is a model's server's, which the service then starts with it, or one that the service takes itself; and both ways that
    /// a person sets it, the file and the variable, come to the same.
    #[test]
    fn a_setting_for_every_model_reaches_each_ones_server() {
        for f in cmdtable::file_flags(false).filter(|f| f.on.contains(&"serve") && f.scope == Scope::Global) {
            let service = f.on.contains(&"service");
            assert_eq!(service, f.name != "grpc-port", "--{}: glyd service does not know it", f.name);
            // (these are of the address that the service listens on, of its life, and of what it answers itself)
            let own = f.name.starts_with("tls-")
                || [
                    "allowed-hosts",
                    "allowed-origins",
                    "drain-delay",
                    "drain-timeout",
                    "host",
                    "insecure-no-auth",
                    "ipv6-share-prefix",
                    "max-connections-per-address",
                ]
                .contains(&f.name)
                || ["metrics-no-auth", "min-read-rate", "offline", "ollama-port", "port", "write-deadline-max"].contains(&f.name);
            assert_eq!(of_a_models_server(f), service && !own, "--{}: is it a model's server's, or the service's own?", f.name);
        }
        let text = "[global]\nhost_margin = 3\naccess_log = true\nmax_log_len = 77\n\n[model.\"a/x\"]\nusers = 3\n";
        let kept = Kept::new(text);
        let words = |models: &Models| Processes::words(&Spec { arg: "a/x".into(), own: models.own("a/x", &ident), ..Spec::default() }).join(" ");
        let from_file = words(&kept.models());
        for word in ["--host-margin 3", "--access-log", "--max-log-len 77", "--users 3"] {
            assert!(from_file.contains(word), "{word}: {from_file}");
        }
        // (a flag or a variable of the service goes over the file)
        let fixed = Models { fixed: vec![("host-margin".into(), Some("5".into()))], ..kept.models() };
        assert!(words(&fixed).contains("--host-margin 5") && !words(&fixed).contains("--host-margin 3"));
        // changed on the screen, it is what the model is loaded with again, and the person is told so
        let f = Fakes::new();
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        sv.pool.release(sv.pool.acquire(&sv.spec_now(&sv.models(), "a/x").unwrap()).unwrap());
        let (code, said) = ask(addr, json!({"do": "save", "model": "a/x", "part": "memory", "key": "host_margin", "value": "2"}));
        assert!(code == 200 && kept.text().contains("host_margin = 2"), "{said}");
        sv.pool.release(sv.pool.acquire(&sv.spec_now(&sv.models(), "a/x").unwrap()).unwrap());
        let has = sv.pool.lock().entries.iter().find(|e| e.spec.arg == "a/x").map(|e| e.spec.own.flags.clone()).unwrap();
        assert!(has.contains(&("host-margin".to_string(), Some("2".to_string()))), "{has:?}");
    }
}
