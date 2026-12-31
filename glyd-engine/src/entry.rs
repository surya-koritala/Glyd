//! The engine's command line as a library call: the `glyd-engine` program (src/main.rs) and `glyd` (the one program, with the engine linked: the `engine` feature
//! of the root crate) both run it, so `glyd run MODEL` and `glyd-engine run MODEL` are the same code.

use crate::args::Args;
use crate::ffi::{err, Result};

pub const USAGE: &str = "usage: glyd-engine run MODEL[:LEVEL] [--prompt TEXT] [--host-memory GIB] | serve MODEL [--port N] [--host-memory GIB] | batch MODEL IN OUT [--errors FILE] | connect [TOOL] | code [MODEL] [--dir FOLDER] [--web] [--context N] [-- WORDS] | doctor [--json | --bundle [FILE] | --report [MODEL ...]] [--no-logs] | login | supports MODEL | preflight [MODEL[:LEVEL]] | fetch MODEL | prepare MODEL | verify MODEL | costs MODEL[:LEVEL] [--predict] | rates [--dir DIR] | fit MODEL[:LEVEL] [--machine NAME|FILE] | rangeworker --model MODEL[:LEVEL] --layers A..B | --version\n  LEVEL: penguin (lossless; with no level named, the first that loads on this computer), kestrel (about 6.5 bits per weight; --lossy is the same), linnet (about 5.5), wren (about 4.5) or hummingbird (a mixture of experts' routed experts at about 3)";

/// The commands of the engine that `glyd` takes as its own where the engine is linked (the same words as `glyd-engine`'s): what a model is run, served, fetched, packed-for-this-GPU, checked or costed with.
pub const COMMANDS: &[&str] = &[
    "run",
    "serve",
    "connect",
    "mcp",
    "code",
    "doctor",
    "login",
    "supports",
    "preflight",
    "fetch",
    "pull",
    "ls",
    "rm",
    "create",
    "cp",
    "show",
    "service",
    "ps",
    "stop",
    "bench",
    "tune",
    "batch",
    "names",
    "verify",
    "prepare",
    "pack",
    "costs",
    "rates",
    "fit",
    "rangeworker",
    "broker",
    "render",
    "keeper",
    "weightkeeper",
    "backend",
    "backendprobe",
    "config",
    "completion",
];

/// glibc's allocator told to keep freed buffers up to 32 MB (its largest such setting) in the heap and not hand freed memory back: a load's threads (one a GPU,
/// each with its packers) free buffers of a few MB to tens of MB by the thousand, and every unmapping stops every CPU the process runs on to flush its TLB (the
/// 8-GPU Kimi-K3 load spent about half its time there). Called before any thread starts.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn keep_buffers() {
    extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }
    const M_TRIM_THRESHOLD: i32 = -1;
    const M_MMAP_THRESHOLD: i32 = -3;
    // SAFETY: mallopt only sets the allocator's parameters; it is called before any thread starts.
    unsafe {
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, i32::MAX);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn keep_buffers() {}

/// A development build's commands (src/devcmd.rs, which only the `glyd-engine` program has): the ones the library does not know by name.
pub type Dev<'a> = Option<&'a dyn Fn(&str, &Args) -> Result<()>>;

/// The program as `prog` ("glyd-engine" or "glyd"): `args` are the words after its name; an error is said as `prog: ...` and exits 1.
pub fn main(prog: &str, args: Vec<String>, dev: Dev) -> ! {
    // (the program's beginning, which its uptime and its start's parts count from: src/start.rs)
    let _ = crate::ops::start();
    // (this program can be started again to ask a package of kernels in a process of its own; a library's host program cannot: src/backend.rs)
    crate::backend::HOSTED.store(true, std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    crate::os::win::read_escape_codes();
    keep_buffers();
    crate::vendor::tell_runtimes();
    if let Err(e) = run(prog, Args::from(args), dev) {
        // (a refusal that names the program and the command already, as a flag's, is said as it is: `glyd run: --x is not a flag of this command`)
        if e.msg.starts_with(&format!("{prog} ")) {
            eprintln!("{e}");
        } else {
            eprintln!("{prog}: {e}");
        }
        std::process::exit(1);
    }
    std::process::exit(0);
}

/// `glyd serve` given no model, where the environment names one (`GLYD_MODEL`): the model it serves. A platform starts the container's program with the one word `serve`
/// (SageMaker runs `IMAGE serve`), and the model it serves is a setting of the deployment, an environment variable, as the platform's settings are. A model on the
/// command line is the command line's.
pub(crate) fn model_from_env(a: &mut Args, env: &dyn Fn(&str) -> Option<String>) {
    if a.pos.len() == 1 && a.pos[0] == "serve" {
        if let Some(m) = env("GLYD_MODEL").map(|m| m.trim().to_string()).filter(|m| !m.is_empty()) {
            a.pos.push(m);
        }
    }
}

pub fn run(prog: &str, mut a: Args, dev: Dev) -> Result<()> {
    model_from_env(&mut a, &|k| std::env::var(k).ok());
    // (the flags as given: what a variant, the environment, the config file and a model's name add below are the command's own)
    // (and without the words `glyd code` hands on to OpenCode, which are no flags of its own)
    let hands_on = !a.handed_on().is_empty();
    let given: Vec<String> = a.flags.iter().map(|(k, _)| k.clone()).filter(|k| !(hands_on && k.is_empty())).collect();
    // a flag that nothing reads (a slip of the hand, or a flag of a later release) is refused before anything is read or started: `serve MODEL --exact-reply` once
    // served as if the flag were not there. `qwenserve` refuses its own, with what took the place of each flag of its old engine (src/dynamic/qwen4x.rs)
    if let Some(c) = a.pos.first().filter(|c| *c != "qwenserve") {
        if let Some(u) = a.unknown() {
            return err(u.refusal(prog, c));
        }
    }
    // the service has each model by its name: it runs in the account's own folder, whatever folder it was started in (src/own_folder.rs)
    if a.pos.first().is_some_and(|c| c == "service") && crate::config::read_by(&a) {
        match crate::own_folder::go_as_service(&mut a.flags) {
            Ok(line) => line.iter().for_each(|l| eprintln!("{prog}: {l}")),
            Err(e) => {
                eprintln!("{prog}: {e}");
                std::process::exit(1);
            }
        }
    }
    // a panic or an engine error that ends `run`, `serve` or `service` is written down in the state folder, for `glyd doctor --report` (src/crash.rs; off with GLYD_NO_CRASH_RECORD=1)
    crate::crash::install(&a);
    // (a server that `glyd code` started ends when that does: from the first, while its model is still looked for)
    if a.pos.first().is_some_and(|c| c == "serve") {
        crate::code::end_with_starter();
    }
    // and output that cannot be written (a full disk, a file that refuses writes) is said in a line and ends the command with status 1, not a panic or a record
    crate::crash::on_lost_output(prog);
    // a variant (src/variant.rs): `glyd serve NAME` serves its base with its settings, and `glyd rm NAME` takes it out of the store, before a name is looked up
    // among the models
    match (a.pos.first().map(String::as_str), a.pos.get(1)) {
        (Some("serve"), Some(_)) if !a.has("help") => {
            if let Some((b, v)) = crate::variant::serve_args(&a, &crate::variant::dir(), &crate::models::Manifest::load()) {
                eprintln!("{prog}: {} is a variant over {}", v.name, v.from);
                crate::variant::set_served(v);
                a = b;
            }
        }
        (Some("rm"), Some(n)) if crate::variant::remove_in(&crate::variant::dir(), n, &crate::models::Manifest::load()) => {
            println!("Removed the variant {n} (its base model stays)");
            return Ok(());
        }
        _ => {}
    }
    // `serve` and the service read their settings in one order: a flag, then its environment variable, then the config file, then the default (src/config.rs). From
    // here on the arguments carry what the environment and the file set, as flags
    if crate::config::read_by(&a) {
        match crate::config::resolve(&a) {
            Ok(merged) => a = merged,
            Err(e) => {
                eprintln!("{prog}: {e}");
                std::process::exit(1);
            }
        }
    }
    // `--offline` (GLYD_OFFLINE, HF_HUB_OFFLINE): nothing is asked of the network by any command (src/net.rs). Said before a model's name is read, so that a GGUF
    // repo or a quantized checkpoint (read below) is looked for in the Hub's cache alone: `fit MODEL --offline` listed the Hub for a GGUF repo
    if a.has("offline") {
        crate::net::set_offline();
    }
    // a GPU of AMD's that lacks nothing but AMD's runtime: brought before the first question to a driver, which settles whose GPUs this process runs on (src/amd.rs)
    if matches!(a.pos.first().map(String::as_str), Some("run" | "serve")) && !a.has("help") && !a.has("version") && a.flag("device").is_none_or(|d| d == "gpu")
    {
        if let Err(e) = crate::amd::bring(&|line| eprintln!("{prog}: {line}")) {
            eprintln!("{prog}: {}", e.msg);
        }
    }
    // (a plan of one model asks the Hub for the same listing again and again, from its name on: src/hub.rs)
    if a.pos.first().is_some_and(|c| c == "fit") {
        crate::hub::keep_listings();
    }
    // `glyd run` with no model named: the one of the last time, one of those here, or one that the person says yes to (src/code/which.rs), its flags looked at first
    let mut opening = crate::cli::Opening::default();
    if a.pos == ["run"] && !a.has("help") && !a.has("version") {
        let given: Vec<&str> = given.iter().map(String::as_str).collect();
        if let Some(why) = refusal_of(prog, "run", &given) {
            eprintln!("{why}");
            std::process::exit(1);
        }
        if let Err(code) = crate::code::for_a_chat(&mut a) {
            std::process::exit(code);
        }
        opening.by_itself = true;
        if crate::cli::has_a_page(&a) {
            crate::ui::be_brief();
        }
    }
    opening.keep = a.pos.get(1).filter(|_| a.pos[0] == "run").map(|m| crate::code::kept_word(m));
    // a model that is on this computer already, by its file's or folder's name (src/others.rs)
    if let Some(code) = crate::others::resolve_args(&mut a) {
        std::process::exit(code);
    }
    // a model given by its short name (qwen3.5:27b) is its Hub repo from here on (src/models.rs)
    if let Err(e) = crate::models::resolve_args(&mut a) {
        eprintln!("{prog}: {e}");
        std::process::exit(1);
    }
    // a flag that the command does not take (--json on glyd run, --port on glyd fit) is refused, with the commands that take it: after the model's name is read, so
    // that `run MODEL --machine` says which size it took before it refuses, and before a GGUF or a quantized checkpoint is fetched and decoded. `config show COMMAND`
    // reads the flags after its words as COMMAND's own; --help and --version are every command's
    if let Some(c) = a.pos.first().map(String::as_str) {
        let shown = (c == "config" && a.pos.get(1).is_some_and(|w| w == "show")).then(|| a.pos.get(2).and_then(|w| crate::cmdtable::cmd(w))).flatten();
        let given: Vec<&str> = given.iter().map(String::as_str).filter(|f| !matches!(*f, "help" | "version") && !shown.is_some_and(|s| s.takes(f))).collect();
        if let Some(why) = refusal_of(prog, c, &given) {
            eprintln!("{why}");
            std::process::exit(1);
        }
    }
    // a plan that is made at a look at what runs here: of a release, all that the planner asks of the Hub is given to it (src/hub/look.rs)
    let _given = match crate::hub::look::plan_of_a_look(&a) {
        Ok(given) => given,
        Err(e) => {
            eprintln!("{prog}: the model cannot be read from the Hugging Face Hub ({e})");
            std::process::exit(1);
        }
    };
    // a model that is not on this computer, with `--load-mode stream`: read from where it is through a directory of its small files and headers (src/stream.rs)
    if let Some(code) = crate::stream::resolve_args(&mut a) {
        std::process::exit(code);
    }
    // a model given as a GGUF file (or a Hub repo of GGUF files) is read as a Hugging Face directory (src/gguf.rs), whose weights stay in the file (src/gguf_served.rs)
    crate::gguf_served::find_from_now();
    if let Some(code) = crate::gguf::resolve_args(&mut a) {
        std::process::exit(code);
    }
    // a model given as a quantized safetensors checkpoint (AWQ, GPTQ, ModelOpt NVFP4, compressed-tensors' packed integers) is read as a 16-bit Hugging
    // Face directory, its matrices decoded (src/quantized.rs)
    if let Some(code) = crate::quantized::resolve_args(&mut a) {
        std::process::exit(code);
    }
    // a Hugging Face token given as a flag is the Hub client's before the environment's and the saved login's (glyd run and glyd serve move it to HF_TOKEN before they start this program)
    if let Some(t) = a.flag("hf-token").filter(|t| !t.is_empty()) {
        crate::hub::set_token(t);
        eprintln!("{prog}: the Hugging Face token is on this program's command line, which ps shows: next time set HF_TOKEN=TOKEN in the environment, or run glyd login.");
    }
    let cmd = a.pos.first().map(String::as_str);
    if a.has("version") || matches!(cmd, Some("version" | "-V" | "-v")) {
        println!("glyd-engine {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if a.has("help") || matches!(cmd, Some("help" | "-h")) {
        // the command's own page from the table (src/cmdtable.rs), then every option the engine has
        let page = cmd.filter(|c| *c != "help").or(a.pos.get(1).map(String::as_str)).and_then(crate::cmdtable::help);
        if let Some(h) = page {
            println!("{h}\nEvery option of the engine:");
        }
        println!("{USAGE}");
        return Ok(());
    }
    // a newer release, said in a line where there is one (at most once a day, never offline or in CI: src/update_check.rs)
    if matches!(cmd, Some("run" | "serve")) {
        crate::update_check::notice(&a);
    }
    match cmd {
        // where the service is running, the chat goes through it (src/service.rs); else a process of its own as before
        Some("run") => std::process::exit(crate::service::attach(&a, &opening).unwrap_or_else(|| crate::cli::run(&a, &opening))),
        Some("serve") => std::process::exit(crate::cli::serve(&a)),
        // which servers hold which pack, for machines that load it from them (src/broker.rs)
        Some("broker") => std::process::exit(crate::broker::cmd(&a)),
        // the server of `serve` with its engines in other processes (src/server/render.rs)
        Some("render") => std::process::exit(crate::cli::render(&a)),
        // the weights kept between servers, and the process that keeps them (`serve --keep-weights` starts it)
        Some("keeper") => std::process::exit(crate::kept::cmd(&a)),
        Some("weightkeeper") => std::process::exit(crate::kept::run(&a)),
        // the packages of GPU kernels: which are here and what each is worth, one fetched, installed from a file or removed; and one of them asked, in its own process
        Some("backend") => std::process::exit(crate::backend::cmd(&a)),
        Some("backendprobe") => std::process::exit(crate::backend::probe_cmd(&a)),
        Some("doctor") => std::process::exit(crate::cli::doctor(&a)),
        // what to give a program (Open WebUI, Continue, Claude Code, an SDK) so that it talks to the server that runs here
        Some("connect") => std::process::exit(crate::connect::connect(&a)),
        // the models of this computer as tools of a coding agent or a desktop app, on the standard input and output (src/mcp/serve.rs)
        Some("mcp") => std::process::exit(crate::mcp::serve::cmd(&a)),
        // OpenCode, a coding agent of its own project, opened on the model that runs here (src/code.rs)
        Some("code") => std::process::exit(crate::code::code(&a)),
        Some("login") => std::process::exit(crate::cli::login(&a)),
        Some("supports") => std::process::exit(crate::cli::supports(&a)),
        Some("preflight") => std::process::exit(crate::cli::preflight(&a)),
        Some("fetch") => std::process::exit(crate::cli::fetch(&a)),
        // the models in the cache: downloaded by name (a level's pre-packed repo where there is one), listed with their level and size, removed (src/models.rs)
        Some("pull") => std::process::exit(crate::models::pull(&a)),
        Some("ls" | "list") => std::process::exit(crate::models::ls(&a)),
        Some("rm") => std::process::exit(crate::models::rm(&a)),
        // a variant: a base model with a system prompt, sampling defaults and a template, made from a Modelfile, copied, shown (src/variant.rs)
        Some("create") => std::process::exit(crate::variant::create_cmd(&a)),
        Some("cp") => std::process::exit(crate::variant::cp_cmd(&a)),
        Some("show") => std::process::exit(crate::variant::show_cmd(&a)),
        Some("names") => std::process::exit(crate::models::names_cmd(&a)),
        // the background service: models loaded on request and unloaded when idle; what it holds; a model unloaded (src/service.rs)
        Some("service") => std::process::exit(crate::service::run(&a)),
        Some("ps") => std::process::exit(crate::service::ps(&a)),
        // the merged settings of `serve` and the service with where each comes from, the config file's place, schema and page (src/config.rs)
        Some("config") => std::process::exit(crate::config::cmd(&a)),
        // a shell's completion script, from the table of commands and flags (src/cmdtable.rs)
        Some("completion") => match a.pos.get(1).and_then(|s| crate::cmdtable::completion(s)) {
            Some(script) => {
                print!("{script}");
                return Ok(());
            }
            None => return err(format!("completion: one of {}", crate::cmdtable::SHELLS.join(", "))),
        },
        Some("stop") => std::process::exit(crate::service::stop(&a)),
        // a conversation's KV blocks saved by glyd serve to a file of its --kv-file-dir, or restored from one (docs/serve-api.md)
        Some("kv") => std::process::exit(crate::service::kv(&a)),
        Some("verify") => std::process::exit(crate::cli::verify(&a)),
        // one benchmark harness over HTTP, its regression gate and the speed bar (docs/bench.md)
        Some("bench") => std::process::exit(crate::bench::cmd(&a)),
        // the settings that are best for a model here, found by trying them
        Some("tune") => std::process::exit(crate::tune::cmd(&a)),
        // a file of requests in OpenAI's batch format through a model loaded here (or a server's), its answers to a file by custom_id (src/batch.rs)
        Some("batch") => std::process::exit(crate::batch::cmd(&a)),
        // the quality suite of a server, a lossy pack's card against the lossless level, the cards side by side (src/quality.rs, docs/quality.md)
        Some("quality") => std::process::exit(crate::quality::cmd(&a)),
        Some("prepare") => std::process::exit(crate::cli::prepare_cmd(&a)),
        // a model saved at a lossy level, its codes by the model's own inputs where asked (src/calibrate.rs); a development build's `pack` takes a layout instead
        Some("pack") if a.has("level") => std::process::exit(crate::cli::pack_cmd(&a)),
        // the cost profile of a model at a level, and this machine's memory tiers (docs/cost-profile.md)
        Some("costs") => crate::costs::costs_cmd(&a),
        Some("rates") => crate::costs::tiers_cmd(&a),
        // what a run of MODEL would do on this machine (or a described one), before anything is downloaded
        Some("fit") => std::process::exit(crate::plan::fit_cmd(&a)),
        // a range of a model's layers as a process: glyd-range/1 on the standard input and output (docs/range-worker.md)
        Some("rangeworker") => crate::dynamic::range::worker(&a),
        // Qwen3.8-Flash-Next with its packs of codebook experts: the HTTP server (the chat page, the OpenAI and Anthropic APIs) on the description executor
        Some("qwenbench") => crate::qwen_tools::bench(&a),
        Some("qwenmcp") => crate::qwen_tools::mcp(&a),
        Some("qwenget") => crate::dynamic::qwen4x::get(a.need(1, "REPO")?, std::path::Path::new(a.need(2, "DIR")?), &a),
        Some("qwenserve") if a.has("port") || a.has("host") => {
            crate::dynamic::qwen4x::http(std::path::Path::new(a.need(1, "CKPT")?), std::path::Path::new(a.need(2, "PACK")?), &a)
        }
        // (the JSON-lines protocol on the standard input was the family's own engine's; only development scripts spoke it: tools/oneshot, tools/runpod/jobs,
        // research/qwen-kld)
        Some("qwenserve") => err(
            "qwenserve serves over HTTP: qwenserve CKPT PACK --port PORT, then POST /v1/completions (a prompt of token ids, max_tokens, logprobs) in place of a \
             JSON line on the standard input, a protocol of the model's own engine, which is gone",
        ),
        // (a development command: an engine no plan sized takes the GPU's free memory, and says so here: src/dynamic/rows.rs `free_sized`)
        Some(c) if dev.is_some() => {
            crate::dynamic::size_by_free_memory();
            (dev.unwrap())(c, &a)
        }
        _ => err(USAGE),
    }
}

/// The refusal of a flag the command `c` does not take (`cmdtable::refuse_flag`), where the engine holds the command to the table: not a `pack` with no
/// `--level`, which the front door sends to glyd-gpu. The engine's own `pack` without one is its development command, which takes `--layout` and `--usage`
/// (`glyd-engine pack MODEL DIR --layout hummingbird --usage usage.json`, which the hummingbird level's refusal names and the GPU job runs).
fn refusal_of(prog: &str, c: &str, given: &[&str]) -> Option<String> {
    (c != "pack" || given.contains(&"level")).then(|| crate::cmdtable::refuse_flag(prog, c, given)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `glyd serve` with no model serves the one `GLYD_MODEL` names: a platform runs the container with `serve` alone (SageMaker: `IMAGE serve`). A model on the command
    /// line is the command line's, another command is not given one, and with no variable it is as it was.
    #[test]
    fn serve_alone_serves_the_model_the_environment_names() {
        let env = |k: &str| (k == "GLYD_MODEL").then(|| " org/m:linnet ".to_string());
        let words = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()));
        let mut a = words(&["serve", "--host", "0.0.0.0"]);
        model_from_env(&mut a, &env);
        assert_eq!(a.pos, ["serve", "org/m:linnet"], "the model is the variable's, trimmed");
        let mut a = words(&["serve", "other/model"]);
        model_from_env(&mut a, &env);
        assert_eq!(a.pos, ["serve", "other/model"], "a model on the command line is the command line's");
        let mut a = words(&["run"]);
        model_from_env(&mut a, &env);
        assert_eq!(a.pos, ["run"], "only serve reads it");
        for none in [None, Some(""), Some("  ")] {
            let mut a = words(&["serve"]);
            model_from_env(&mut a, &|_| none.map(str::to_string));
            assert_eq!(a.pos, ["serve"], "no model, as it was: {none:?}");
        }
    }

    /// `glyd-engine pack MODEL DIR --layout hummingbird --usage FILE` is the engine's own development command, not glyd-gpu's `pack` of the table: its flags
    /// are not refused by the table's row (the GPU job's hummingbird pack was refused so); a command of the table is still held to its row.
    #[test]
    fn the_engines_own_pack_takes_its_flags() {
        assert_eq!(refusal_of("glyd-engine", "pack", &["layout", "usage"]), None);
        assert_eq!(refusal_of("glyd", "pack", &["level", "calibrate", "parts", "texts", "threads", "devices"]), None);
        assert!(refusal_of("glyd", "pack", &["level", "layout"]).is_some_and(|e| e.contains("--layout is not a flag of this command")));
        assert!(refusal_of("glyd-engine", "fit", &["port"]).is_some_and(|e| e.contains("--port is not a flag of this command")));
    }

    /// Every command refuses a flag that nothing reads, in words and before it does anything, with the nearest flag where one is near: `serve MODEL --no-such-flag`
    /// served, and `--exact-reply` served with no exact replies and said nothing.
    #[test]
    fn every_command_refuses_a_flag_that_nothing_reads() {
        let words = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()));
        // (the commands of the table, the engine's own by name, and development commands, which a release build does not have: the refusal comes before the command is looked up)
        let dev = ["generate", "pack", "kindcheck", "logitscheck", "usercheck", "packcheck", "calibrate-experts", "quality"];
        let all: std::collections::BTreeSet<&str> = COMMANDS.iter().copied().chain(crate::cmdtable::CMDS.iter().map(|c| c.name)).chain(dev).collect();
        assert!(["run", "serve", "service", "fit", "prepare"].iter().all(|c| all.contains(c)));
        for c in all {
            let e = run("glyd", words(&[c, "org/model", "--no-such-flag"]), None).unwrap_err().msg;
            assert!(e.starts_with(&format!("glyd {c}: --no-such-flag is not a flag of this command, nor of any other, and nothing was started.")), "{c}: {e}");
            let e = run("glyd", words(&[c, "org/model", "--exact-reply", "--context", "4096"]), None).unwrap_err().msg;
            assert!(e.contains("--exact-reply is not a flag") && e.contains("Did you mean --exact-replies?"), "{c}: {e}");
            // (said where to read the flags: the command's own page where the table has one)
            let page = if crate::cmdtable::cmd(c).is_some() {
                format!("glyd help {c} lists this command's flags")
            } else {
                "glyd --help lists the commands".to_string()
            };
            assert!(e.ends_with(&page), "{c}: {e}");
        }
        // (as `--flag=value` too, and before a word)
        assert!(run("glyd", words(&["serve", "--contxt=4096", "org/model"]), None).unwrap_err().msg.contains("Did you mean --context?"));
    }
}
