use std::env;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// the repository's one set of network rules (a copy of glyd-net/src/net.rs), which `glyd update` asks through
#[cfg(feature = "update")]
#[allow(dead_code)]
#[path = "glyd/net.rs"]
mod net;
#[path = "glyd/update.rs"]
mod update;

/// The file codec's options and examples: the end of the usage, and `glyd help compress` (or `decompress`).
const CODEC_OPTIONS: &str = r#"File compression options (the codec; `glyd compress` is -c, `glyd decompress` is -d):
    -c, --compress         Compress input (default if output is .glyd)
    -1, --fast             Fast level: LZ4-class compression speed, ratio ~2.10
    -t, --turbo            Turbo level: fastest decode, ~6% less ratio
    -9, --max              Max level: entropy coded, ratio above zstd -3
    -L, --long             With --max: repeats up to 128 MB back found in a pass before the parse
                           (as zstd --long); fewer bytes on events and logs, slower to write
    -D, --dense            With --max: 128 MB units parsed on all cores, one core's bytes at any
                           core count (5-9% fewer on files of a few hundred MB); reads scale
                           only with the units. For objects written once and read rarely
    -19, --ultra           Ultra level: optimal parse, ratio above zstd -16; slow to compress
    -C, --cold             Cold level: context mixing, the smallest output, 1-2 MB/s per core
                           each way; for what is stored for years and read rarely
    -r, --records          Record mode: logs and table dumps as typed columns before the level
    -B, --base <FILE>      Base mode: compress a new version against this old one (--max, or
                           --ultra); decoding needs the same file
    -S, --shape <FILE>     Shape dictionary: compress or decompress a small object (an event, a
                           small log or CSV) with a dictionary trained on a sample of such data
        --shape-train      Train a shape dictionary on the input (a few MB) and write it to -o
    -P, --pack             Pack the input files (many small objects) into one stream with an
                           index, record mode where it pays; any one object is read back alone
    -U, --unpack <DIR>     Write a pack's objects into DIR as 000000, 000001, ...
    -d, --decompress       Decompress input (default if input is .glyd)
        --content          With -d: the content of a gzip or zlib object stored opened (what
                           gunzip gives), without re-creating the stream
    -m, --multi-core       Use multi-core parallel engine (default)
    -s, --single-core      Force single-core sequential engine
    -o, --output <FILE>    Specify destination output file (defaults to stdout if piped)
    -b, --bench            Benchmark compression and decompression throughput
    -v, --version          Print version and CPU SIMD hardware capabilities
    -h, --help             Print this help message

Examples:
    glyd compress input.tar -o input.tar.glyd
    glyd decompress input.tar.glyd -o input.tar
    glyd input.tar -o input.tar.glyd          (the same as compress: -c is the default for an output that ends in .glyd)
    glyd --base dump-monday.sql dump-tuesday.sql -o tuesday.glyd
    glyd -d --base dump-monday.sql tuesday.glyd -o dump-tuesday.sql
    glyd --pack events/*.json -o events.glyd
    glyd --unpack out/ events.glyd
    glyd --shape-train sample.log -o events.shape
    glyd --shape events.shape event.log -o event.glyd
    glyd -d --shape events.shape event.glyd -o event.log
    cat large.json | glyd -c > large.json.glyd
    cat large.json.glyd | glyd -d > large.json
    glyd -b dataset.bin
"#;

/// Every command and every option of the file codec: `glyd --help` and `glyd help --all`.
fn usage() -> String {
    format!(
        r#"Glyd: LLM weights and KV cache compressed without loss, the engine that runs them, and compression for files
Usage: glyd COMMAND [ARGS]   (glyd help COMMAND says more of one; glyd man prints the manual page)
{commands}
  glyd compress|decompress FILE [-o OUT]
                                    compress or decompress a file: Glyd's file
                                    codec (docs/codec/README.md; the options
                                    below; `glyd [OPTIONS] FILE` is the same)

The store, which compresses across objects, is the glyd-store command.
The engine is in this program where it was built with it (glyd --version says so), else the glyd-engine command beside it or on PATH.
A file named run is ./run
Exit status: 0 done, 1 an error, 3 not supported (glyd supports MODEL: the engine does not run it)

{options}"#,
        commands = glyd::cmdtable::overview(),
        options = CODEC_OPTIONS
    )
}

fn print_usage() {
    eprintln!("{}", usage());
}

/// What `glyd` alone opens for a person at a terminal: a chat with the model of the last time, or with the one that this computer runs best, downloaded after one yes. The one place that
/// says it.
fn opens() -> &'static [&'static str] {
    &["run"]
}

/// Whether a person is there to read and to answer: the three standard streams are a terminal's.
fn at_a_terminal() -> bool {
    use std::io::IsTerminal;
    io::stdin().is_terminal() && io::stdout().is_terminal() && io::stderr().is_terminal()
}

/// What `glyd` alone where no person is at a terminal, and `glyd help`, say: the few commands to start with (`cmdtable::first_screen`), by whether an engine is here to run a model.
fn first_screen() -> String {
    glyd::cmdtable::first_screen(LINKED || find_engine().is_some())
}

/// `glyd help compress` and `glyd help decompress`: the codec's usage and its options, on the standard output as every command's help is.
fn codec_help(word: &str) -> String {
    format!(
        "Usage: glyd {word} FILE [-o OUT]   (glyd -{} FILE is the same; `glyd [OPTIONS] FILE` takes the options below)\n\n{CODEC_OPTIONS}",
        if word == "compress" { "c" } else { "d" }
    )
}

fn print_version() {
    println!("glyd {}", env!("CARGO_PKG_VERSION"));
    if LINKED {
        println!("engine: linked (glyd run, serve, pull, fit and doctor are this program's own)");
    }
    // The kernels are AVX2 (x86-64) and NEON (aarch64); everything else runs scalar.
    #[cfg(target_arch = "x86_64")]
    println!("SIMD: {}", if is_x86_feature_detected!("avx2") { "AVX2" } else { "scalar" });
    #[cfg(target_arch = "aarch64")]
    println!("SIMD: NEON");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    println!("SIMD: scalar");
}

/// `glyd pack` and `glyd verify`: the glyd-gpu command's (the GPU weights' packer and checker, a program of its own
/// under their license), found beside this one, else on PATH; its exit status this one's.
fn gpu_command(args: &[String]) -> ! {
    let beside = env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("glyd-gpu"))).filter(|p| p.exists());
    let exe = beside.unwrap_or_else(|| "glyd-gpu".into());
    match std::process::Command::new(&exe).args(args).status() {
        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("{}", no_gpu_tool(&args[0], &exe.display().to_string(), &e.to_string()));
            std::process::exit(1);
        }
    }
}

/// What `glyd pack` (or `glyd verify FILE`) says where the glyd-gpu program is neither beside this one nor on PATH: the release's install (install.sh, install.ps1)
/// does not lay it beside glyd, so how to get it, and that the engine packs a model for this computer's GPU by itself.
fn no_gpu_tool(cmd: &str, exe: &str, why: &str) -> String {
    format!(
        "glyd {cmd}: this command is the glyd-gpu program's ({exe}: {why}), which the release's install does not include. A model is packed for this computer's GPU \
         by glyd itself (glyd prepare MODEL, or its first glyd run). glyd-gpu, which packs on the CPU into a folder of its own: cargo install --git \
         https://github.com/surya-koritala/Glyd glyd-gpu (with a Rust toolchain)"
    )
}

/// What `glyd CMD` says where the engine is not here (this program was built without it, as the PyPI package's glyd is, and there is no glyd-engine
/// beside it or on PATH): how to get it on this computer's system, or that the engine does not run on it.
/// A Mac's is the release's own glyd (install.sh), which has the engine linked and runs models on the CPU backend.
fn no_engine(cmd: &str) -> String {
    no_engine_in(cmd, env::var("GLYD_IMAGE").ok().as_deref())
}

/// `no_engine`, given the image this program runs in (`GLYD_IMAGE`, which docker/Dockerfile's cpu image sets to `cpu`): in that image the way to
/// the engine is the engine's image, not the release script.
fn no_engine_in(cmd: &str, image: Option<&str>) -> String {
    let why = if cfg!(target_os = "linux") && image == Some("cpu") {
        "Glyd's engine is not installed here: this is the image of the compression program alone (ghcr.io/surya-koritala/glyd:cpu). The engine is in the image ghcr.io/surya-koritala/glyd, which runs models on the CPU backend without a GPU (correct and slow): docker run --rm ghcr.io/surya-koritala/glyd doctor; and on an NVIDIA GPU given to it: docker run --rm --gpus all ghcr.io/surya-koritala/glyd doctor"
    } else if cfg!(target_os = "linux") {
        "Glyd's engine is not installed here: this glyd has the compression commands alone (as the PyPI package's has), and there is no glyd-engine beside it or on PATH. On Linux with an NVIDIA GPU: curl -LsSf https://getglyd.com/install.sh | sh (with none, the CPU backend: sh -s -- --engine=cpu)"
    } else if cfg!(windows) {
        "Glyd's engine is not installed here: this glyd has the compression commands alone, and there is no glyd-engine beside it or on PATH. On Windows with an NVIDIA GPU, in PowerShell: irm https://getglyd.com/install.ps1 | iex"
    } else if cfg!(target_os = "macos") {
        "Glyd's engine is not installed here: this glyd has the compression commands alone (as the PyPI package's and Homebrew's have), and there is no glyd-engine beside it or on PATH. On a Mac (Apple silicon) the release's own glyd has it and runs dense models on the Mac's GPU, the others on the CPU backend: curl -LsSf https://getglyd.com/install.sh | sh"
    } else {
        "Glyd's engine runs on Linux, Windows and macOS (Apple silicon), and this computer is none of them; this program compresses files here (glyd --help)"
    };
    format!("glyd {cmd}: {why} (a file named {cmd} is compressed as ./{cmd})")
}

/// Glyd's engine as a program of its own, the glyd-engine command (under the GPU code's license): beside this program, else on PATH.
fn find_engine() -> Option<PathBuf> {
    let beside = env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("glyd-engine"))).filter(|p| p.is_file());
    beside.or_else(|| {
        env::var_os("PATH").and_then(|p| env::split_paths(&p).filter(|d| !d.as_os_str().is_empty()).map(|d| d.join("glyd-engine")).find(|e| e.is_file()))
    })
}

/// The engine's commands about a model that are not the local chat's: this program passes them to the engine where there is one; a file of one of these
/// names (./fetch) is still compressed where the engine is not installed.
fn is_model_command(cmd: &str) -> bool {
    matches!(cmd, "fetch" | "preflight" | "prepare" | "supports" | "costs" | "rates")
}

/// The engine's other commands: they are the engine's wherever one is here (linked, beside this program or on PATH).
/// `pull`, `ls` and `rm` are the models in the cache (glyd-engine/src/models.rs), `create`, `cp` and `show` its variants (glyd-engine/src/variant.rs); a file of
/// one of these names (./fit) is still compressed where there is no engine.
fn is_engine_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "fit"
            | "pull"
            | "ls"
            | "rm"
            | "create"
            | "cp"
            | "show"
            | "service"
            | "ps"
            | "stop"
            | "connect"
            | "mcp"
            | "code"
            | "bench"
            | "tune"
            | "batch"
            | "names"
            | "rangeworker"
            | "broker"
            | "render"
            | "keeper"
            | "weightkeeper"
            | "backend"
            | "backendprobe"
            | "config"
    )
}

/// Whether the engine is linked into this program (the `engine` feature: the release tarballs' glyd).
const LINKED: bool = cfg!(feature = "engine");

/// What the routing of a command goes by, read from this computer once (and given by hand in the tests).
struct Facts {
    /// The glyd-gpu command is beside this program.
    gpu_tool_beside: bool,
    /// An engine program found (beside this program, on PATH): not the linked one.
    external: Option<PathBuf>,
    /// The command's word is a file here (`./fit`), which the compression program takes where there is no engine.
    is_file: bool,
    /// The command names a level (`--level wren`): `pack` is then the engine's.
    level: bool,
}

impl Facts {
    fn read(cmd: &str, after: &[String]) -> Facts {
        let level = after.iter().any(|a| a == "--level" || a.starts_with("--level="));
        Facts { gpu_tool_beside: gpu_tool_beside(), external: find_engine(), is_file: Path::new(cmd).exists(), level }
    }

    /// The engine that runs a command: the linked one, else a program found.
    fn engine(&self) -> Option<Route> {
        if LINKED {
            Some(Route::Engine)
        } else {
            self.external.clone().map(Route::EngineProgram)
        }
    }
}

/// Where a command goes.
#[derive(Clone, Debug, PartialEq)]
enum Route {
    /// A file to compress or decompress (or this program's own flags).
    Codec,
    /// The glyd-gpu command.
    GpuTool,
    /// The engine linked into this program.
    Engine,
    /// An engine program of its own: beside this program, or on PATH.
    EngineProgram(PathBuf),
    /// An engine command and no engine here.
    NoEngine,
    /// `glyd cluster`, which is a stub until C3 (ROADMAP M4).
    Cluster,
}

/// Where `glyd CMD ...` goes (`cmd`: the first word after the program's name). `run`, `serve`, `doctor` and `login` are the engine's on every computer (linked, else a
/// program found), and its refusals are the last word; with no engine the answer says how to get it.
fn route(cmd: &str, f: &Facts) -> Route {
    let engine = f.engine();
    if let (true, Some(e)) = (cmd == "verify" && !f.gpu_tool_beside, &engine) {
        return e.clone(); // (no glyd-gpu beside this program, as install.sh lays it out: `glyd verify MODEL` is the engine's)
    }
    if cmd == "pack" && f.level {
        return engine.unwrap_or(Route::NoEngine); // (a save at a level, `glyd pack MODEL OUT --level wren`, is the engine's; without one it is glyd-gpu's)
    }
    if matches!(cmd, "pack" | "verify") {
        return Route::GpuTool; // (a file named pack or verify: ./pack)
    }
    if matches!(cmd, "run" | "serve" | "doctor" | "login") {
        return engine.unwrap_or(Route::NoEngine); // (a file named run: ./run)
    }
    if let (true, Some(e)) = (is_model_command(cmd), &engine) {
        return e.clone();
    }
    if cmd == "cluster" && !f.is_file {
        return Route::Cluster;
    }
    if is_engine_command(cmd) {
        return engine.unwrap_or(if f.is_file { Route::Codec } else { Route::NoEngine });
    }
    Route::Codec
}

/// Whether the glyd-gpu command (the packer and file checker) is beside this program, as the full install has it.
fn gpu_tool_beside() -> bool {
    env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("glyd-gpu"))).is_some_and(|p| p.exists())
}

/// A flag that carries a secret (`--api-key KEY`, `--api-key=KEY`) taken out of `args` with its value, for the engine's environment: a secret on a command line is in `ps` and in a log. None where the flag is not
/// there or has no value after it (`--hf-token` alone means the saved login: it stays). Words after a lone `--` are not looked at, nor are the values of the engine's other flags.
fn take_secret(args: &mut Vec<String>, names: &[&str]) -> Option<String> {
    const WITH_VALUE: [&str; 13] = [
        "--prompt",
        "-p",
        "--context",
        "--ctx",
        "--port",
        "--host",
        "--temp",
        "--layout",
        "--users",
        "--tables",
        "--allowed-origins",
        "--allowed-hosts",
        "--drain-timeout",
    ];
    let (mut found, mut i) = (None, 0);
    while i < args.len() {
        if args[i] == "--" {
            break;
        }
        let (name, eq) = match args[i].split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (args[i].clone(), None),
        };
        if names.contains(&name.as_str()) {
            if let Some(v) = eq {
                found = Some(v);
                args.remove(i);
                continue;
            }
            if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                found = Some(args[i + 1].clone());
                args.drain(i..=i + 1);
                continue;
            }
        } else if WITH_VALUE.contains(&name.as_str()) && eq.is_none() {
            i += 1; // (the flag's value is not a flag of ours, whatever it looks like)
        }
        i += 1;
    }
    found
}

/// The cluster's API on each of its machines: the engine's own server in front of the cluster, which runs the tokens.
#[cfg(feature = "engine")]
mod cluster_api {
    use glyd_engine::server::afar::{self, Afar, Ask, Fault, Finish, Made, Times, Why};
    use starlings_cli::api::front::{tokens, Front, Given, Run};
    use std::sync::Arc;

    struct Cluster(Arc<Front>);

    fn fault(f: tokens::Fault) -> Fault {
        let why = match f.why {
            tokens::Why::Denied => Why::Denied,
            tokens::Why::Forbidden => Why::Forbidden,
            tokens::Why::Invalid => Why::Invalid,
            tokens::Why::NoModel => Why::NoModel,
            tokens::Why::Busy => Why::Busy,
            tokens::Why::NotReady => Why::NotReady,
            tokens::Why::Failed => Why::Failed,
            tokens::Why::Unreachable => Why::Unreachable,
            tokens::Why::Lost => Why::Lost,
            tokens::Why::Stopped => Why::Stopped,
            tokens::Why::Differs => Why::Differs,
        };
        let said = Fault::new(why, f.words);
        match f.after {
            Some(seconds) => said.after(seconds),
            None => said,
        }
    }

    impl Afar for Cluster {
        fn admits(&self, token: &str) -> Result<(), Fault> {
            self.0.admits(token).map_err(fault)
        }
        fn ready(&self) -> Result<(), Fault> {
            self.0.ready().map_err(fault)
        }
        fn record(&self, path: &str, token: &str) -> Result<Option<Vec<u8>>, Fault> {
            let Some(traces) = path.strip_prefix(tokens::TRACES_PATH) else {
                return self.0.view_for_a_client().map(Some).map_err(fault);
            };
            let record = self.0.traces(token, traces.strip_prefix('/')).map_err(fault)?;
            Ok((record != b"null").then_some(record))
        }
        fn run(&self, ask: &Ask, each: &mut dyn FnMut(u32) -> bool) -> Result<Finish, Fault> {
            let run = Run {
                id: ask.id,
                prompt: ask.prompt,
                made: ask.made,
                most: ask.most,
                ends: ask.ends,
                temperature: ask.temperature,
                top_p: ask.top_p,
                top_k: ask.top_k,
                min_p: ask.min_p,
                seed: ask.seed,
                scope: ask.scope,
                kept: ask.kept,
            };
            let ended = self.0.run(ask.token, &run, ask.gone, each).map_err(fault)?;
            Ok(match ended {
                tokens::Ended::Stop => Finish::Stop,
                tokens::Ended::Length => Finish::Length,
                tokens::Ended::Gone => Finish::Stopped,
            })
        }
    }

    pub fn open(given: Given) -> Result<Box<dyn std::any::Any + Send>, String> {
        let made = Made {
            dir: given.dir,
            names: given.names,
            window: given.context as usize,
            responses: given.responses as usize,
            listen: given.listen,
            times: Times::default(),
        };
        let opened = afar::open(made, Arc::new(Cluster(given.front))).map_err(|e| e.to_string())?;
        Ok(Box::new(opened))
    }
}

/// `glyd cluster WORDS`: the cluster tool's commands (starlings-cli's), this program the engine of its stages where the engine is linked in.
#[cfg(feature = "cluster")]
fn cluster(words: &[String]) -> ! {
    use std::process::ExitCode;
    #[cfg(feature = "engine")]
    starlings_cli::api::front::set_opener(cluster_api::open);
    let code = starlings_cli::app::run(
        starlings_cli::app::Host::glyd(cfg!(feature = "engine"), env!("CARGO_PKG_VERSION")),
        words.iter().map(std::ffi::OsString::from).collect(),
    );
    std::process::exit(if code == ExitCode::SUCCESS {
        0
    } else if code == ExitCode::from(2) {
        2
    } else {
        1
    })
}

/// `glyd cluster` in a build without it (the codec's alone).
#[cfg(not(feature = "cluster"))]
fn cluster(_: &[String]) -> ! {
    eprintln!(
        "glyd cluster: this build of glyd has no cluster commands (the release's has them: install.sh). A file named cluster is compressed as ./cluster."
    );
    std::process::exit(3);
}

/// Runs a route's command: `args` are the words after this program's name. Never returns for a route but Codec.
fn go(route: Route, args: &[String]) -> ! {
    let cmd = args[0].as_str();
    match route {
        Route::Codec => unreachable!("the compression program's own"),
        Route::GpuTool => gpu_command(args),
        Route::Cluster => cluster(&args[1..]),
        Route::NoEngine => {
            eprintln!("{}", no_engine(cmd));
            std::process::exit(127);
        }
        Route::Engine | Route::EngineProgram(_) => {
            // an API key or a token given as a flag goes to the engine in its environment, not on its command line (where `ps` and a log show it)
            let mut run_args = args.to_vec();
            let mut secrets = Vec::new();
            for (names, var, what) in
                [(&["--api-key", "--api_key"][..], "GLYD_API_KEY", "API key"), (&["--hf-token", "--hf_token"][..], "HF_TOKEN", "Hugging Face token")]
            {
                if let Some(v) = take_secret(&mut run_args, names) {
                    secrets.push((var, v));
                    eprintln!("glyd {cmd}: the {what} goes to the engine in {var}, not on its command line (next time set {var} yourself: a shell's history keeps what you type).");
                }
            }
            match route {
                Route::EngineProgram(engine) => {
                    let mut c = std::process::Command::new(&engine);
                    c.envs(secrets).args(&run_args);
                    #[cfg(unix)]
                    let e = std::os::unix::process::CommandExt::exec(&mut c);
                    #[cfg(not(unix))]
                    let e = match c.status() {
                        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
                        Err(e) => e,
                    };
                    eprintln!("glyd {}: could not start {}: {e}", args[0], engine.display());
                    std::process::exit(126);
                }
                _ => {
                    for (var, v) in secrets {
                        env::set_var(var, v); // (this program has started no thread yet)
                    }
                    run_linked_engine(run_args)
                }
            }
        }
    }
}

/// The linked engine's command line, as `glyd-engine` has it: `args` are the words after the program's name.
#[cfg(feature = "engine")]
fn run_linked_engine(args: Vec<String>) -> ! {
    glyd_engine::entry::main("glyd", args, None)
}

#[cfg(not(feature = "engine"))]
fn run_linked_engine(_: Vec<String>) -> ! {
    unreachable!("a route to the linked engine is made only where it is linked")
}

/// The reason in the standard library's words where `print!` could not write (`failed printing to stdout: No space left on device (os error 28)`): the part after
/// the stream's name. None for any other panic. (The engine's own is glyd-engine/src/crash.rs `output_failure`, for its commands.)
fn output_failure(message: &str) -> Option<&str> {
    message.strip_prefix("failed printing to stdout: ").or_else(|| message.strip_prefix("failed printing to stderr: "))
}

/// A `print!` of this program's own (the help, the manual page, a completion script) that cannot write (a full disk, a file that refuses writes) is one line on the
/// standard error and status 1, not a panic; a closed pipe's reader has gone, and nothing is said.
fn on_lost_output() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = info.payload();
        let message = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied());
        if let Some(why) = message.and_then(output_failure) {
            if !(why.contains("Broken pipe") || why.ends_with("(os error 32)") || why.ends_with("(os error 232)") || why.ends_with("(os error 109)")) {
                let _ = writeln!(io::stderr(), "glyd: the output could not be written: {why}");
            }
            std::process::exit(1);
        }
        before(info)
    }));
}

/// `glyd tray [--print]`: the icon's program started and left to itself, where it is beside this one; what it said and its status where it ended at once (no
/// tray on this desktop, an icon that is shown already). `--print` runs it here: the menu as text.
fn tray(words: &[String]) -> i32 {
    use std::process::{Command, Stdio};
    if let Some(w) = words.iter().find(|w| *w != "--print") {
        eprintln!("glyd tray: {w} is not a word of this command (glyd help tray)");
        return 2;
    }
    let name = if cfg!(windows) { "glyd-tray.exe" } else { "glyd-tray" };
    let exe = env::current_exe().and_then(|e| e.canonicalize()).ok().and_then(|e| Some(e.parent()?.join(name))).filter(|p| p.is_file());
    let Some(exe) = exe else {
        eprintln!("glyd tray: {name} is not beside this glyd: the releases for macOS, for Windows and for Linux with the engine have it (docs/tray.md)");
        return 1;
    };
    let failed = |e: std::io::Error| {
        eprintln!("glyd tray: {}: {e}", exe.display());
        1
    };
    if !words.is_empty() {
        return Command::new(&exe).args(words).status().map_or_else(failed, |s| s.code().unwrap_or(1));
    }
    let mut c = Command::new(&exe);
    c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    // (a group of its own: a Ctrl-C in this terminal is not its)
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut c, 0);
    // (Windows: nor does it keep the output of this command open for whoever reads it to its end)
    #[cfg(all(windows, feature = "engine"))]
    let started = glyd_engine::os::win::without_inherited_std(|| c.spawn());
    #[cfg(not(all(windows, feature = "engine")))]
    let started = c.spawn();
    let mut child = match started {
        Ok(c) => c,
        Err(e) => return failed(e),
    };
    for _ in 0..15 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        if let Ok(Some(s)) = child.try_wait() {
            let mut said = String::new();
            if let Some(mut e) = child.stderr.take() {
                let _ = std::io::Read::read_to_string(&mut e, &mut said);
            }
            if s.success() {
                println!("The icon is shown already");
            } else {
                eprint!("{said}");
            }
            return s.code().unwrap_or(1);
        }
    }
    println!("Glyd's icon is in the {} (its menu's Settings show it at every login)", if cfg!(target_os = "macos") { "menu bar" } else { "system tray" });
    0
}

/// The program: `run`, and what it could not do said in words on standard error with status 1 (it was Rust's own print of the error,
/// `Error: Os { code: 2, kind: NotFound, ... }`: `glyd version` said that). A first word that is no file and no command is named as that.
fn main() {
    if let Err(e) = run() {
        let first = env::args().nth(1).filter(|a| !a.starts_with('-'));
        match first.filter(|a| e.kind() == io::ErrorKind::NotFound && !Path::new(a).exists()) {
            Some(a) => eprintln!("glyd: {a}: no such file, and not a command of glyd (glyd --help lists the commands; glyd --version says the version)"),
            None => eprintln!("glyd: {e}"),
        }
        std::process::exit(1);
    }
}

fn run() -> io::Result<()> {
    on_lost_output();
    let mut args: Vec<String> = env::args().collect();
    // `glyd compress` and `glyd decompress` are the file codec's commands by name (`-c` and `-d`); a file of those names (./compress) is still taken as a file
    if args.len() > 1 && matches!(args[1].as_str(), "compress" | "decompress") && !Path::new(&args[1]).exists() {
        args[1] = if args[1] == "compress" { "-c" } else { "-d" }.to_string();
    }
    // `glyd-engine`, a link to this program (or a copy of it) where the engine is linked: the engine's own command line, as the program of that name had it
    #[cfg(feature = "engine")]
    if env::args_os().next().is_some_and(|a| Path::new(&a).file_stem().is_some_and(|s| s == "glyd-engine")) {
        glyd_engine::entry::main("glyd-engine", args[1..].to_vec(), None);
    }
    // (a person at a terminal is led to a chat, `opens`; anything else that starts `glyd` alone has the list of commands, as `glyd help` prints it)
    if args.len() == 1 && at_a_terminal() && (LINKED || find_engine().is_some()) {
        args.extend(opens().iter().map(|w| w.to_string()));
    }
    if args.len() == 1 {
        // (on standard error: `glyd` in a pipe, its flags forgotten, writes no help into the file)
        eprint!("{}", first_screen());
        return Ok(());
    }
    // `glyd man` is the manual page and `glyd help [COMMAND | --all]` the help, both made from the command table (src/cmdtable.rs); a file named man or help is ./man
    if matches!(args[1].as_str(), "man" | "help") && !Path::new(&args[1]).exists() {
        if args[1] == "man" {
            print!("{}", glyd::cmdtable::man());
            return Ok(());
        }
        match args.get(2).map(String::as_str) {
            None => print!("{}", first_screen()),
            Some("--all") => print!("{}", usage()),
            // (the codec's words are no command of the table: their help is its options)
            Some(c @ ("compress" | "decompress")) => print!("{}", codec_help(c)),
            Some(c) => match glyd::cmdtable::help(c) {
                Some(h) => print!("{h}"),
                None => {
                    eprintln!("glyd help: {c} is not a command of glyd (glyd help --all lists them)");
                    std::process::exit(1);
                }
            },
        }
        return Ok(());
    }
    // `glyd completion SHELL` is a shell's completion script, and `glyd config schema` and `glyd config page` the config file's schema and page, all three made
    // from the same table with no engine; a file named completion or config is ./completion
    if args[1] == "completion" && !Path::new(&args[1]).exists() {
        match args.get(2).and_then(|s| glyd::cmdtable::completion(s)) {
            Some(script) => print!("{script}"),
            None => {
                eprintln!("glyd completion: one of {}", glyd::cmdtable::SHELLS.join(", "));
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    // `glyd update [VERSION] [--check]`: this program moves itself to another release, as install.sh would install it (src/bin/glyd/update.rs); a file named
    // update is ./update
    if args[1] == "update" && !Path::new(&args[1]).exists() {
        if args[2..].iter().any(|a| a == "-h" || a == "--help") {
            print!("{}", glyd::cmdtable::help("update").unwrap_or_default());
            return Ok(());
        }
        std::process::exit(update::main(&args[2..]));
    }
    // `glyd tray`: Glyd's icon in the menu bar or the system tray, the program glyd-tray beside this one (docs/tray.md); a file named tray is ./tray
    if args[1] == "tray" && !Path::new(&args[1]).exists() {
        if args[2..].iter().any(|a| a == "-h" || a == "--help") {
            print!("{}", glyd::cmdtable::help("tray").unwrap_or_default());
            return Ok(());
        }
        std::process::exit(tray(&args[2..]));
    }
    if args[1] == "config" && !Path::new(&args[1]).exists() && matches!(args.get(2).map(String::as_str), Some("schema" | "page")) {
        print!("{}", if args[2] == "schema" { glyd::cmdtable::config_schema() } else { glyd::cmdtable::config_page() });
        return Ok(());
    }
    match route(&args[1], &Facts::read(&args[1], &args[2..])) {
        Route::Codec => {}
        other => go(other, &args[1..]),
    }

    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut mode_compress = None;
    let mut content = false;
    let mut multi_core = true;
    let mut benchmark_mode = false;
    let mut fast = false;
    let mut turbo = false;
    let mut max = false;
    let mut long = false;
    let mut dense = false;
    let mut ultra = false;
    let mut cold = false;
    let mut records = false;
    let mut base_path: Option<String> = None;
    let mut shape_path: Option<String> = None;
    let mut shape_train = false;
    let mut pack = false;
    let mut unpack_dir: Option<String> = None;
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-v" | "--version" => {
                print_version();
                return Ok(());
            }
            "-c" | "--compress" => mode_compress = Some(true),
            "-1" | "--fast" => fast = true,
            "-t" | "--turbo" => turbo = true,
            "-9" | "--max" => max = true,
            "-L" | "--long" => long = true,
            "-D" | "--dense" => dense = true,
            "-19" | "--ultra" => ultra = true,
            "-C" | "--cold" => cold = true,
            "-r" | "--records" => records = true,
            "-B" | "--base" => {
                if i + 1 < args.len() {
                    base_path = Some(args[i + 1].clone());
                    i += 1;
                } else {
                    eprintln!("Error: --base requires a file");
                    std::process::exit(1);
                }
            }
            "-S" | "--shape" => {
                if i + 1 < args.len() {
                    shape_path = Some(args[i + 1].clone());
                    i += 1;
                } else {
                    eprintln!("Error: --shape requires a file");
                    std::process::exit(1);
                }
            }
            "--shape-train" => shape_train = true,
            "-P" | "--pack" => pack = true,
            "-U" | "--unpack" => {
                if i + 1 < args.len() {
                    unpack_dir = Some(args[i + 1].clone());
                    i += 1;
                } else {
                    eprintln!("Error: --unpack requires a directory");
                    std::process::exit(1);
                }
            }
            "-d" | "--decompress" => mode_compress = Some(false),
            "--content" => {
                mode_compress = Some(false);
                content = true;
            }
            "-m" | "--multi-core" => multi_core = true,
            "-s" | "--single-core" => {
                // One thread everywhere: record units, container entries
                // and the decoders' units run on the calling thread too.
                multi_core = false;
                glyd::set_threads(1);
            }
            "-b" | "--bench" => benchmark_mode = true,
            "-o" | "--output" => {
                if i + 1 < args.len() {
                    output_path = Some(args[i + 1].clone());
                    i += 1;
                } else {
                    eprintln!("Error: -o requires an output filename");
                    std::process::exit(1);
                }
            }
            other => {
                if !other.starts_with('-') && input_path.is_none() {
                    input_path = Some(other.to_string());
                    inputs.push(other.to_string());
                } else if !other.starts_with('-') && pack {
                    inputs.push(other.to_string());
                } else {
                    eprintln!("Unknown option: {}", other);
                    print_usage();
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    // Benchmark mode
    if benchmark_mode {
        let path = match input_path {
            Some(ref p) => p,
            None => {
                eprintln!("Error: Benchmark requires an input file");
                std::process::exit(1);
            }
        };
        run_benchmark(path);
        return Ok(());
    }

    if pack {
        let files: Vec<Vec<u8>> = inputs.iter().map(std::fs::read).collect::<io::Result<_>>()?;
        let refs: Vec<&[u8]> = files.iter().map(|v| v.as_slice()).collect();
        let level: fn(&[u8], &mut Vec<u8>) = if cold {
            glyd::compress_into_cold
        } else if ultra {
            glyd::compress_into_ultra
        } else {
            glyd::compress_into_max
        };
        let mut out = Vec::new();
        glyd::compress_pack(&refs, &mut out, level);
        return write_out(&output_path, &out);
    }
    if let Some(dir) = unpack_dir {
        let data = match input_path {
            Some(ref p) => std::fs::read(p)?,
            None => {
                eprintln!("Error: --unpack needs the pack file");
                std::process::exit(1);
            }
        };
        let objects = match glyd::decompress_pack(&data) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("Decompression failed: {}", e);
                std::process::exit(1);
            }
        };
        std::fs::create_dir_all(&dir)?;
        for (i, o) in objects.iter().enumerate() {
            std::fs::write(Path::new(&dir).join(format!("{:06}", i)), o)?;
        }
        return Ok(());
    }

    // Read input data
    // A file is mapped, not copied: the read then costs page faults
    // spread over the compressing threads instead of a pass before.
    let mut mapped;
    let owned;
    let input_data: &[u8] = match input_path {
        Some(ref p) if p != "-" => {
            mapped = glyd::mmap::Mapping::read_only(Path::new(p))?;
            mapped.will_need();
            mapped.populate();
            mapped.bytes()
        }
        _ => {
            let mut data = Vec::new();
            io::stdin().read_to_end(&mut data)?;
            owned = data;
            &owned
        }
    };

    // Determine compress vs decompress
    let should_compress = mode_compress.unwrap_or_else(|| if let Some(ref p) = input_path { !p.ends_with(".glyd") } else { true });

    let base = match base_path {
        Some(ref p) => Some(std::fs::read(p)?),
        None => None,
    };
    if shape_train {
        let dict = match glyd::ShapeDict::train(&input_data) {
            Some(d) => d,
            None => {
                eprintln!("Error: the input is not record-shaped (delimited lines, JSON lines or a log)");
                std::process::exit(1);
            }
        };
        return write_out(&output_path, &dict.to_bytes());
    }
    if let Some(ref p) = shape_path {
        let dict = match glyd::ShapeDict::from_bytes(&std::fs::read(p)?) {
            Some(d) => d,
            None => {
                eprintln!("Error: {} is not a shape dictionary", p);
                std::process::exit(1);
            }
        };
        let out = if should_compress {
            let mut out = Vec::new();
            dict.compress(&input_data, &mut out);
            out
        } else {
            match dict.decompress(&input_data) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Decompression failed: {}", e);
                    std::process::exit(1);
                }
            }
        };
        return write_out(&output_path, &out);
    }
    let output_data = if should_compress {
        let mut out = Vec::with_capacity(input_data.len() / 2 + 1024);
        if let Some(ref base) = base {
            glyd::compress_with_base(base, &input_data, &mut out, ultra);
            match output_path {
                Some(ref p) if p != "-" => std::fs::write(p, &out)?,
                _ => {
                    io::stdout().write_all(&out)?;
                    io::stdout().flush()?;
                }
            }
            return Ok(());
        }
        let mc = multi_core && input_data.len() > glyd::format::MAX_BLOCK_SIZE;
        let level: fn(&[u8], &mut Vec<u8>) = match (mc, fast, turbo, max) {
            (true, _, _, _) if cold => glyd::compress_parallel_into_cold,
            (false, _, _, _) if cold => glyd::compress_into_cold,
            (true, _, _, _) if ultra => glyd::compress_parallel_into_ultra,
            (false, _, _, _) if ultra => glyd::compress_into_ultra,
            (true, _, _, true) if long => glyd::compress_parallel_into_max_long,
            (false, _, _, true) if long => glyd::compress_into_max_long,
            (true, _, _, true) => glyd::compress_parallel_into_max,
            (false, _, _, true) => glyd::compress_into_max,
            (true, true, _, _) => glyd::compress_parallel_into_fast,
            (true, _, true, _) => glyd::compress_parallel_into_turbo,
            (true, _, _, _) => glyd::compress_parallel_into,
            (false, true, _, _) => glyd::compress_into_fast,
            (false, _, true, _) => glyd::compress_into_turbo,
            (false, _, _, _) => glyd::compress_into,
        };
        let stream_level: Option<(fn(&[u8], &mut Vec<u8>), usize)> = match (mc, records, cold, ultra, max, fast, turbo) {
            (true, false, false, false, true, _, _) => {
                Some((if long { glyd::compress_into_max_long } else { glyd::compress_into_max }, glyd::format::PARALLEL_UNIT_MAX))
            }
            (true, false, false, true, _, _, _) => Some((glyd::compress_into_ultra, glyd::format::PARALLEL_UNIT_ULTRA)),
            _ => None,
        };
        // A deflate container is opened by the level itself (which keeps
        // it closed when that is smaller), not streamed.
        let stream_level = if glyd::deflate::is_container(input_data) { None } else { stream_level };
        if let Some((unit_level, smallest)) = stream_level {
            // Units written as they finish: the output never sits whole
            // in memory, and the write overlaps the compressing.
            let mut sink: Box<dyn Write + Send> = match output_path {
                Some(ref p) if p != "-" => Box::new(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(p)?)),
                _ => Box::new(io::stdout()),
            };
            if max && !ultra && dense {
                glyd::compress_max_stream(input_data, |part| sink.write_all(part))?;
            } else {
                glyd::compress_stream(input_data, unit_level, smallest, |unit| sink.write_all(unit))?;
            }
            sink.flush()?;
            return Ok(());
        }
        if !mc && max && !ultra && !cold && !records && !dense && base.is_none() {
            // One core: the blocks are written by a second thread as
            // they are made (zstd's CLI has an I/O thread beside its one
            // worker too), so the write is not a pass after the parse.
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(8);
            let mut sink: Box<dyn Write + Send> = match output_path {
                Some(ref p) if p != "-" => Box::new(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(p)?)),
                _ => Box::new(io::stdout()),
            };
            let writer = std::thread::spawn(move || -> io::Result<()> {
                for chunk in rx {
                    sink.write_all(&chunk)?;
                }
                sink.flush()
            });
            glyd::compress_max_to(input_data, long, |chunk| {
                let _ = tx.send(chunk);
            });
            drop(tx);
            return writer.join().expect("writer thread");
        }
        if records && cold {
            glyd::compress_records_into_cold(&input_data, &mut out);
        } else if max && !ultra && (records || glyd::deflate::is_container(input_data)) {
            // An opened container's content takes record mode where
            // that pays (a gzipped log is a log).
            if dense {
                glyd::compress_records_into_max_dense(&input_data, &mut out)
            } else if long {
                glyd::compress_records_into_max_long(&input_data, &mut out)
            } else {
                glyd::compress_records_into_max(&input_data, &mut out)
            }
        } else if ultra && !cold && glyd::deflate::is_container(input_data) {
            glyd::compress_records_into_ultra(&input_data, &mut out);
        } else if records {
            // Record mode parallelises over its own units; the level
            // inside a unit is the sequential one.
            let unit_level: fn(&[u8], &mut Vec<u8>) = match (fast, turbo, max, ultra) {
                (_, _, _, true) => glyd::compress_into_ultra,
                (_, _, true, _) if long => glyd::compress_into_max_long,
                (_, _, true, _) => glyd::compress_into_max,
                (true, _, _, _) => glyd::compress_into_fast,
                (_, true, _, _) => glyd::compress_into_turbo,
                _ => glyd::compress_into,
            };
            glyd::compress_records_with(&input_data, &mut out, unit_level);
        } else {
            level(&input_data, &mut out);
        }
        out
    } else {
        // Decoded a batch of units at a time into one reused buffer and
        // written as it goes: the memory is a batch, not the file.
        let mut out: Box<dyn Write + Send> = match output_path {
            Some(ref p) if p != "-" => Box::new(std::fs::File::create(p)?),
            _ => Box::new(io::stdout()),
        };
        let result = if content {
            let r = match base {
                Some(ref base) => glyd::decompress_content_with_base(base, &input_data),
                None => glyd::decompress_content(&input_data),
            };
            match r {
                Ok(data) => out.write_all(&data),
                Err(e) => Err(io::Error::new(io::ErrorKind::InvalidData, e)),
            }
        } else if glyd::needs_base(&input_data) {
            match base {
                Some(ref base) => glyd::decompress_stream_with_base(base, &input_data, |batch| out.write_all(batch)),
                None => Err(io::Error::new(io::ErrorKind::InvalidData, "this file was compressed against a base: pass it with --base")),
            }
        } else if input_data.len() > glyd::format::MAX_BLOCK_SIZE {
            // One core or all: the streaming path either way (units into
            // a reused buffer, written as they are decoded); a whole
            // output buffer faulted in page by page was most of a read.
            if !multi_core {
                glyd::set_threads(1);
            }
            glyd::decompress_stream(&input_data, |batch| out.write_all(batch))
        } else {
            match glyd::decompress(&input_data) {
                Ok(data) => out.write_all(&data),
                Err(e) => Err(io::Error::new(io::ErrorKind::InvalidData, e)),
            }
        };
        if let Err(e) = result {
            if e.kind() == io::ErrorKind::InvalidData {
                eprintln!("Decompression failed: {}", e);
                std::process::exit(1);
            }
            return Err(e);
        }
        out.flush()?;
        return Ok(());
    };

    // Determine output destination
    match output_path {
        Some(ref p) if p != "-" => {
            std::fs::write(p, &output_data)?;
        }
        _ => {
            io::stdout().write_all(&output_data)?;
            io::stdout().flush()?;
        }
    }

    Ok(())
}

fn write_out(output_path: &Option<String>, data: &[u8]) -> io::Result<()> {
    match output_path {
        Some(p) if p != "-" => std::fs::write(p, data),
        _ => {
            io::stdout().write_all(data)?;
            io::stdout().flush()
        }
    }
}

fn run_benchmark(path_str: &str) {
    let path = Path::new(path_str);
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Failed to read {}: {}", path_str, e);
            return;
        }
    };

    let len = data.len();
    println!("Benchmarking: {} ({:.2} MB)", path_str, len as f64 / (1024.0 * 1024.0));

    // Sequential compression
    let start = Instant::now();
    let comp_seq = glyd::compress(&data);
    let seq_comp_sec = start.elapsed().as_secs_f64();
    let seq_comp_gb = (len as f64 / (1024.0 * 1024.0 * 1024.0)) / seq_comp_sec;

    // Parallel compression
    let start = Instant::now();
    let comp_par = glyd::compress_parallel(&data);
    let par_comp_sec = start.elapsed().as_secs_f64();
    let par_comp_gb = (len as f64 / (1024.0 * 1024.0 * 1024.0)) / par_comp_sec;

    let ratio = len as f64 / comp_seq.len() as f64;
    println!("  Compression ratio: {:.2}x ({:.2} MB -> {:.2} MB)", ratio, len as f64 / (1024.0 * 1024.0), comp_seq.len() as f64 / (1024.0 * 1024.0));
    println!("  1-Core Compression:   {:>7.2} GB/s", seq_comp_gb);
    println!("  Multi-Core Compress:  {:>7.2} GB/s", par_comp_gb);

    // Decompression benchmark
    let iters = (300 * 1024 * 1024 / len).max(5);
    let mut dst = vec![0u8; len + 128];

    let start = Instant::now();
    for _ in 0..iters {
        glyd::decompress_into_raw(&comp_seq, &mut dst).unwrap();
    }
    let raw_1c_gb = (len as f64 * iters as f64 / (1024.0 * 1024.0 * 1024.0)) / start.elapsed().as_secs_f64();

    let start = Instant::now();
    for _ in 0..iters {
        glyd::decompress_into(&comp_seq, &mut dst).unwrap();
    }
    let ver_1c_gb = (len as f64 * iters as f64 / (1024.0 * 1024.0 * 1024.0)) / start.elapsed().as_secs_f64();

    let start = Instant::now();
    for _ in 0..iters {
        glyd::decompress_parallel_into_raw(&comp_par, &mut dst).unwrap();
    }
    let raw_par_gb = (len as f64 * iters as f64 / (1024.0 * 1024.0 * 1024.0)) / start.elapsed().as_secs_f64();

    let start = Instant::now();
    for _ in 0..iters {
        glyd::decompress_parallel_into(&comp_par, &mut dst).unwrap();
    }
    let ver_par_gb = (len as f64 * iters as f64 / (1024.0 * 1024.0 * 1024.0)) / start.elapsed().as_secs_f64();

    println!("  1-Core Decompress (Raw):  {:>7.2} GB/s", raw_1c_gb);
    println!("  1-Core Decompress (Ver):  {:>7.2} GB/s", ver_1c_gb);
    println!("  Multi-Core Decomp (Raw):  {:>7.2} GB/s", raw_par_gb);
    println!("  Multi-Core Decomp (Ver):  {:>7.2} GB/s", ver_par_gb);
}

#[cfg(test)]
mod tests {
    use super::{is_engine_command, no_engine, no_engine_in, route, Facts, Route};
    use std::path::PathBuf;

    /// A computer with nothing installed, which a test adds to.
    fn bare() -> Facts {
        Facts { gpu_tool_beside: false, external: None, is_file: false, level: false }
    }

    fn engine_program() -> Option<PathBuf> {
        Some(PathBuf::from("/opt/glyd/glyd-engine"))
    }

    #[test]
    fn files_and_compression_options_are_the_codecs() {
        let f = bare();
        for cmd in ["input.tar", "-d", "--help", "-b", "events.json"] {
            assert_eq!(route(cmd, &f), Route::Codec, "{cmd}");
        }
    }

    #[test]
    fn pack_and_verify_are_the_gpu_tools_unless_this_is_a_rust_only_install() {
        let mut f = bare();
        assert_eq!(route("pack", &f), Route::GpuTool);
        assert_eq!(route("verify", &f), if super::LINKED { Route::Engine } else { Route::GpuTool }); // (no engine, no glyd-gpu: the packer's answer says what is missing)
        f.gpu_tool_beside = true;
        f.external = engine_program();
        assert_eq!(route("verify", &f), Route::GpuTool); // (glyd-gpu beside: the packer's checker)
        f.gpu_tool_beside = false;
        assert_eq!(route("verify", &f), Route::EngineProgram(PathBuf::from("/opt/glyd/glyd-engine")).or_linked());
        // (as install.sh lays it out: `verify MODEL` is the engine's)
        // `pack` at a level is the engine's, whatever else is installed
        for beside in [false, true] {
            (f.gpu_tool_beside, f.level) = (beside, true);
            assert_eq!(route("pack", &f), Route::EngineProgram(PathBuf::from("/opt/glyd/glyd-engine")).or_linked());
            f.level = false;
            assert_eq!(route("pack", &f), Route::GpuTool);
        }
        assert_eq!(route("pack", &Facts { level: true, ..bare() }), Route::NoEngine.or_linked());
    }

    /// `glyd pack` where glyd-gpu is not here (the release's install has no glyd-gpu) says so, how to get it, and that glyd packs a model for this GPU itself; before,
    /// it said that glyd-gpu ships beside glyd, which no release install does.
    #[test]
    fn pack_without_glyd_gpu_says_what_is_true_of_a_release_install() {
        let said = super::no_gpu_tool("pack", "glyd-gpu", "No such file or directory (os error 2)");
        assert!(said.starts_with("glyd pack: this command is the glyd-gpu program's (glyd-gpu: No such file or directory (os error 2))"), "{said}");
        assert!(said.contains("the release's install does not include") && said.contains("glyd prepare MODEL"), "{said}");
        assert!(said.contains("cargo install --git https://github.com/surya-koritala/Glyd glyd-gpu") && !said.contains("ships beside"), "{said}");
    }

    impl Route {
        /// The route to the linked engine where there is one, else this one.
        fn or_linked(self) -> Route {
            if super::LINKED {
                Route::Engine
            } else {
                self
            }
        }
    }

    /// `run` and `serve` are the engine's on every computer: there is no other runner, whatever else is installed.
    #[test]
    fn the_engine_runs_the_model_commands() {
        let mut f = bare();
        // no engine anywhere: the answer says how to get it
        assert_eq!(route("run", &f), Route::NoEngine.or_linked());
        f.external = engine_program();
        let want = Route::EngineProgram(PathBuf::from("/opt/glyd/glyd-engine")).or_linked();
        for cmd in ["run", "serve", "doctor", "login", "fetch", "preflight", "supports", "costs"] {
            assert_eq!(route(cmd, &f), want, "{cmd}");
        }
    }

    /// Where the engine is not here, the answer says how to get it on this system, and names no other runner.
    #[test]
    fn with_no_engine_the_answer_says_how_to_get_it() {
        let said = no_engine("run");
        assert!(said.starts_with("glyd run: ") && said.ends_with("(a file named run is compressed as ./run)"), "{said}");
        if cfg!(target_os = "linux") {
            assert!(said.contains("not installed here") && said.contains("https://getglyd.com/install.sh"), "{said}");
        } else if cfg!(windows) {
            assert!(said.contains("not installed here") && said.contains("https://getglyd.com/install.ps1"), "{said}");
        } else if cfg!(target_os = "macos") {
            assert!(said.contains("not installed here") && said.contains("CPU backend") && said.contains("https://getglyd.com/install.sh"), "{said}");
        }
        assert!(!said.contains("vLLM") && !said.contains("Python") && !said.contains("pip"), "{said}");
    }

    /// In the compression program's image (docker/Dockerfile sets GLYD_IMAGE=cpu) the answer names the engine's image, not the release script.
    #[test]
    fn in_the_cpu_image_the_answer_names_the_engine_image() {
        let said = no_engine_in("doctor", Some("cpu"));
        assert!(said.starts_with("glyd doctor: "), "{said}");
        if cfg!(target_os = "linux") {
            assert!(said.contains("not installed here") && said.contains("docker run --rm --gpus all ghcr.io/surya-koritala/glyd doctor"), "{said}");
            // (the engine's image runs models without a GPU too, on the CPU backend: what someone who pulled the cpu image likely wanted)
            assert!(said.contains("CPU backend without a GPU") && said.contains("docker run --rm ghcr.io/surya-koritala/glyd doctor"), "{said}");
            assert!(!said.contains("install.sh"), "{said}");
        }
        assert_eq!(no_engine_in("run", None), no_engine_in("run", Some("other")));
    }

    #[test]
    fn cluster_is_a_stub_that_says_where_it_is_going_unless_it_is_a_file() {
        let mut f = bare();
        assert_eq!(route("cluster", &f), Route::Cluster);
        f.is_file = true;
        assert_eq!(route("cluster", &f), Route::Codec);
    }

    /// Every command the engine's own list has (glyd-engine/src/entry.rs) goes to the engine where there is one: one left out here would be taken for a file's name
    /// by the compression program, which answers with its own help.
    #[test]
    fn every_command_of_the_engine_is_passed_to_it() {
        let Ok(entry) = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("glyd-engine/src/entry.rs")) else { return };
        let list = &entry[entry.find("COMMANDS: &[&str] = &[").expect("entry.rs has COMMANDS")..];
        let list = &list[..list.find("];").unwrap()];
        let words: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
        assert!(words.len() > 25 && words.contains(&"run"), "{words:?}");
        // (`completion` is this program's own: it completes the compression commands too; `pack` is the engine's at a level, else glyd-gpu's)
        for cmd in words.into_iter().filter(|c| *c != "completion") {
            let mut f = Facts { level: cmd == "pack", ..bare() };
            f.external = engine_program();
            assert_eq!(route(cmd, &f), Route::EngineProgram(PathBuf::from("/opt/glyd/glyd-engine")).or_linked(), "{cmd}");
        }
    }

    #[test]
    fn fit_pull_and_rangeworker_are_the_engines() {
        for cmd in ["fit", "pull", "ls", "rm", "service", "ps", "stop", "connect", "mcp", "code", "bench", "tune", "batch", "names", "rangeworker"] {
            assert!(is_engine_command(cmd));
            let mut f = bare();
            f.external = engine_program();
            assert_eq!(route(cmd, &f), Route::EngineProgram(PathBuf::from("/opt/glyd/glyd-engine")).or_linked(), "{cmd}");
            // with no engine: a file of that name is compressed, else the answer says the engine is not here
            let mut f = bare();
            assert_eq!(route(cmd, &f), Route::NoEngine.or_linked(), "{cmd}");
            f.is_file = true;
            assert_eq!(route(cmd, &f), Route::Codec.or_linked(), "{cmd}");
        }
    }
}
