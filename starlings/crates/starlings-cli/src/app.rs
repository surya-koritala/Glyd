//! The cluster tool's commands: the `starlings` program's, and `glyd cluster`'s (the same commands under the `glyd` program, its engine linked in).
use std::{
    env,
    ffi::OsString,
    path::PathBuf,
    process::{Command, ExitCode},
    sync::OnceLock,
};

/// The program these commands run in: how its own child processes are started again and where its engine is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Host {
    /// How an operator types the commands: `starlings`, or `glyd cluster`.
    pub name: &'static str,
    /// The words before a command when this program starts itself again (a daemon, an admin call): none for `starlings`, `cluster` for `glyd`.
    pub prefix: &'static [&'static str],
    /// This program is the engine too (`glyd rangeworker`), so a stage's default engine is this program; else `glyd-engine` beside it.
    pub engine_is_self: bool,
    /// This program's release, which its invitations and join requests name (#591).
    pub release: &'static str,
}

impl Host {
    /// The `starlings` program.
    pub const STARLINGS: Host = Host {
        name: "starlings",
        prefix: &[],
        engine_is_self: false,
        release: env!("CARGO_PKG_VERSION"),
    };
    /// `glyd cluster`, in a `glyd` with or without its engine linked in.
    pub const fn glyd(engine_is_self: bool, release: &'static str) -> Host {
        Host {
            name: "glyd cluster",
            prefix: &["cluster"],
            engine_is_self,
            release,
        }
    }
}

static HOST: OnceLock<Host> = OnceLock::new();

/// This program's release (`Host::release`), which its invitations and join requests name
/// (#591). A test build takes STARLINGS_TEST_RELEASE instead where it is set, to stand for another
/// release.
pub(crate) fn release() -> &'static str {
    #[cfg(feature = "test-backend")]
    {
        static TEST: OnceLock<Option<String>> = OnceLock::new();
        if let Some(release) = TEST.get_or_init(|| std::env::var("STARLINGS_TEST_RELEASE").ok()) {
            return release;
        }
    }
    host().release
}

/// The program these commands run in (`starlings` where `run` was not called, as in a test of a module).
pub(crate) fn host() -> Host {
    HOST.get().copied().unwrap_or(Host::STARLINGS)
}

/// A command on the cluster's models or keys as it is typed here.
pub(crate) fn typed(words: &str) -> String {
    match host().prefix.is_empty() {
        true => format!("{} cluster {words}", host().name),
        false => format!("{} {words}", host().name),
    }
}

/// This program started again with the host's prefix: the words of a command follow.
pub(crate) fn this_program() -> Result<Command, String> {
    let mut command = Command::new(env::current_exe().map_err(|e| e.to_string())?);
    command.args(host().prefix);
    Ok(command)
}

/// The default engine of a stage: this program where it is the engine, else `glyd-engine` beside it.
pub(crate) fn default_engine() -> Option<PathBuf> {
    let me = env::current_exe().ok()?;
    if host().engine_is_self {
        return Some(me);
    }
    me.parent()
        .map(|d| d.join("glyd-engine"))
        .filter(|p| p.exists())
}

/// `glyd cluster WORDS` as the commands below read them. The Starlings program's top-level commands (`up`, `daemon`, `probe`, `plan`, ...) are
/// the same words after `glyd cluster`; its `cluster` subcommands are too (`glyd cluster init` is `starlings cluster init`). Where the two
/// meet: `join` with `--model` or `--from-first` is the two-machine `starlings join`, else it is `cluster join INVITATION`; `ls` is `cluster nodes`; words that
/// already begin with `cluster` (this program calling itself) are left as they are.
pub fn glyd_words(args: &[OsString]) -> Vec<OsString> {
    const TOP: [&str; 12] = [
        "up",
        "status",
        "trace",
        "bench",
        "daemon",
        "doctor",
        "probe",
        "plan",
        "scoreboard",
        "benchmark",
        "model",
        "service",
    ];
    // (`--state-dir DIR` may come first, as Starlings reads it anywhere; the first other word is the command)
    let mut at = 0;
    while at < args.len() {
        let word = args[at].to_string_lossy();
        if word == "--state-dir" {
            at += 2;
        } else if word.starts_with("--state-dir=") {
            at += 1;
        } else {
            break;
        }
    }
    let mut out = args.to_vec();
    let Some(command) = args.get(at).map(|a| a.to_string_lossy().into_owned()) else {
        return out;
    };
    // (`join`, alone or with its options, finds the first machine; `join FILE` takes an invitation)
    let finds = args
        .get(at + 1)
        .is_none_or(|a| a.to_string_lossy().starts_with("--"));
    // (`cluster ...` is already the Starlings shape: this program's own calls of itself, `glyd cluster cluster status`)
    let top = TOP.contains(&command.as_str())
        || command == "cluster"
        || (command == "join" && finds)
        || matches!(command.as_str(), "--help" | "-h" | "--version" | "-V");
    if command == "ls" {
        out[at] = "nodes".into();
    }
    if !top {
        out.insert(at, "cluster".into());
    }
    out
}

/// Runs one command line of the cluster tool (the words after the program's name, and after `cluster` for `glyd`) in `host`.
pub fn run(host: Host, args: Vec<OsString>) -> ExitCode {
    let _ = HOST.set(host);
    let args = if host.prefix.is_empty() {
        args
    } else {
        glyd_words(&args)
    };
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if env::var_os("STARLINGS_TEST_INIT_EXIT_PHASE").is_some()
        && args
            .windows(2)
            .any(|pair| pair[0] == "cluster" && pair[1] == "init")
    {
        eprintln!("INIT_START_PHASE=entry");
    }
    match args.as_slice() {
        [] => help(),
        [arg] if arg == "--help" || arg == "-h" => help(),
        [arg] if arg == "--version" || arg == "-V" => {
            println!("{} {}", host.name, env!("CARGO_PKG_VERSION"));
        }
        [arg] if arg == "doctor" => {
            println!(
                "protocol={} os={} arch={} inference=unavailable",
                starlings_protocol::PROTOCOL_VERSION,
                env::consts::OS,
                env::consts::ARCH,
            );
        }
        [command, action, path] if command == "plan" && action == "inspect-glyd-costs" => {
            return print_report(crate::glyd_costs::inspect_file(std::path::Path::new(path)));
        }
        [command, action, path] if command == "plan" && action == "calibrate" => {
            return print_report(crate::calibration::report_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, path, flag]
            if command == "plan" && action == "calibrate" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::calibration::report_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [command, action, path] if command == "plan" && action == "modes" => {
            return print_report(crate::planning::modes_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, path, flag]
            if command == "plan" && action == "modes" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::planning::modes_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [command, action, path] if command == "plan" && action == "preview" => {
            return print_report(crate::planning::preview_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, path, flag]
            if command == "plan" && action == "preview" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::planning::preview_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [command, action, matrix, plan, output]
            if command == "scoreboard" && action == "collect" =>
        {
            return print_report(crate::collector::collect_file(
                std::path::Path::new(matrix),
                std::path::Path::new(plan),
                std::path::Path::new(output),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, matrix, plan, output, flag]
            if command == "scoreboard" && action == "collect" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::collector::collect_file(
                std::path::Path::new(matrix),
                std::path::Path::new(plan),
                std::path::Path::new(output),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [command, action, path] if command == "scoreboard" && action == "report" => {
            return print_report(crate::scoreboard::report_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, path, flag]
            if command == "scoreboard" && action == "report" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::scoreboard::report_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [command, action, path] if command == "benchmark" && action == "inspect" => {
            return print_report(crate::benchmark::inspect_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Reject,
            ));
        }
        #[cfg(feature = "test-backend")]
        [command, action, path, flag]
            if command == "benchmark" && action == "inspect" && flag == "--allow-fixtures" =>
        {
            return print_report(crate::benchmark::inspect_file(
                std::path::Path::new(path),
                starlings_protocol::FixtureMode::Simulation,
            ));
        }
        [arg, directory] if arg == "probe" => {
            let snapshot = starlings_adapters::resources::HostSnapshot::collect(
                std::path::Path::new(directory),
            );
            return print_probe(snapshot);
        }
        [arg, directory, flag, library, approved] if arg == "probe" && flag == "--nvidia" => {
            let approved = approved.to_str().and_then(|s| s.to_owned().try_into().ok());
            let Some(approved) = approved else {
                eprintln!("NVIDIA_LIBRARY_DIGEST_REQUIRED");
                return ExitCode::from(2);
            };
            match starlings_adapters::resources::HostSnapshot::collect_nvidia(
                std::path::Path::new(directory),
                std::path::Path::new(library),
                &approved,
            ) {
                Ok(snapshot) => return print_probe(snapshot),
                Err(error) => {
                    eprintln!("{error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        #[cfg(feature = "test-backend")]
        [arg, ..] if arg == "rangeworker" => starlings_adapters::partial::fixture::run(),
        #[cfg(feature = "test-backend")]
        [arg, ..] if arg == "fit" => starlings_adapters::partial::fixture::fit(),
        #[cfg(feature = "test-backend")]
        [arg, ..] if arg == "backend" => starlings_adapters::partial::fixture::backend(),
        #[cfg(feature = "test-backend")]
        [arg, ..] if arg == "fixture-service" => {
            starlings_adapters::service::fixture::run();
        }
        #[cfg(feature = "test-backend")]
        [arg] if arg == "fake-smoke" => {
            if let Err(error) = crate::simulation::run() {
                eprintln!("simulation failed: {error}");
                return ExitCode::FAILURE;
            }
            println!("simulation only: fake backend lifecycle simulation passed");
        }
        #[cfg(feature = "test-backend")]
        [arg] if arg == "simulate" => {
            if let Err(error) = crate::simulation::run() {
                eprintln!("simulation failed: {error}");
                return ExitCode::FAILURE;
            }
        }
        #[cfg(feature = "test-backend")]
        [arg, node, capacity] if arg == "fake-worker" => {
            let parsed = node
                .to_str()
                .and_then(|v| v.parse::<u64>().ok())
                .zip(capacity.to_str().and_then(|v| v.parse::<u64>().ok()));
            let Some((node, capacity)) = parsed else {
                return ExitCode::from(2);
            };
            if starlings_adapters::fake::worker_loop(node, capacity).is_err() {
                eprintln!("simulation worker rejected input");
                return ExitCode::FAILURE;
            }
        }
        _ => {
            if let Err(error) = crate::cluster::run(&args) {
                eprintln!("{error}");
                return if error == crate::cluster::USAGE {
                    ExitCode::from(2)
                } else {
                    ExitCode::FAILURE
                };
            }
        }
    }
    ExitCode::SUCCESS
}
fn print_probe(snapshot: starlings_adapters::resources::HostSnapshot) -> ExitCode {
    use std::io::Write;
    let result = serde_json::to_writer_pretty(std::io::stdout().lock(), &snapshot.report());
    if result.is_err() || writeln!(std::io::stdout()).is_err() {
        eprintln!("OUTPUT_UNAVAILABLE");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn print_report<T: serde::Serialize>(result: Result<T, &'static str>) -> ExitCode {
    use std::io::Write;
    let result = result.and_then(|report| {
        let mut out = std::io::stdout().lock();
        serde_json::to_writer_pretty(&mut out, &report).map_err(|_| "OUTPUT_UNAVAILABLE")?;
        writeln!(out).map_err(|_| "OUTPUT_UNAVAILABLE")
    });
    if let Err(error) = result {
        let _ = writeln!(std::io::stderr(), "{error}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

pub(crate) fn help() {
    // (the lines name the program as the operator types it: `glyd cluster up` under glyd)
    macro_rules! println {
        () => {
            std::println!()
        };
        ($($t:tt)*) => {
            std::println!("{}", format!($($t)*).replace("starlings ", &format!("{} ", host().name)))
        };
    }
    println!("Run a model across two GPUs (docs/beta.md):");
    println!("  starlings up --model glyd/Qwen3.8-27B-linnet              one machine");
    println!("  starlings up --model glyd/Qwen3.8-27B-linnet --machines 2  first of two machines");
    println!(
        "  starlings join                                            second machine: it finds the first, and both show the same words"
    );
    println!(
        "  starlings join --at 192.168.1.10                          or: the first machine's address, where it is not found"
    );
    println!(
        "  starlings join --model glyd/Qwen3.8-27B-linnet            or: with this copy of the model (none: its own, or the first machine's files)"
    );
    println!(
        "  starlings status                                          on any of them: the machines, what each holds and does (--json)"
    );
    println!(
        "  starlings leave                                           on a machine that joined: it leaves the cluster"
    );
    println!(
        "  starlings trace [ID | last]                               where the time of the last requests went (--json, --chrome FILE; --key-file FILE on a machine that joined)"
    );
    println!(
        "  starlings bench [--suite S --runs N --out FILE]           its speed; --compare A B puts two results side by side"
    );
    println!(
        "  (options: --cluster NAME --no-announce --ctx N --sessions 1-16 --drafts N --host IP --engine FILE --gpu-lib FILE --yes)"
    );
    println!();
    println!("Usage: starlings [--help | --version | doctor | probe CACHE_DIRECTORY]");
    println!("NVIDIA diagnostics: probe CACHE_DIRECTORY --nvidia ABSOLUTE_NVML_LIBRARY SHA256");
    println!(
        "Offline evidence: scoreboard report MATRIX_JSON (no backend execution or qualification)"
    );
    println!(
        "Bounded client measurements: scoreboard collect MATRIX_JSON PLAN_JSON NEW_MATRIX_JSON"
    );
    println!("Offline record check: benchmark inspect RUN_JSON (no workload or qualification)");
    println!(
        "Private link snapshot: cluster links-record NODE NEW_PRIVATE_JSONL (no probe activation)"
    );
    println!(
        "Cluster plan: cluster publish-plan PRIVATE_FILE | pipeline PRIVATE_CONFIG --approve DIGEST (coordinator; the plan of the pipeline it serves) | await-plan REVISION_HELD (a joined worker, before its daemon runs)"
    );
    println!(
        "Several models: cluster stage PRIVATE_CONFIG --approve DIGEST | stage-end MODEL_DIGEST | stages (a worker's running daemon; one stage of each model) | pipeline PRIVATE_CONFIG --approve DIGEST --beside | pipeline-end MODEL_DIGEST | pipelines (the coordinator's)"
    );
    println!(
        "Models that come and go (the machine that coordinates): run MODEL[:LEVEL] [--ctx N] [--sessions N] [--drafts N] [--on 2,3] [--fetch] | stop MODEL|ID | resume MODEL|ID | ps [--json] | key MODEL|ID (a key for that model alone) | widen-key [--yes]"
    );
    println!(
        "A model's files on each machine (the machine that coordinates): fetch MODEL [--on 2,3] | cancel MODEL | delete MODEL [--on 2,3] [--yes]"
    );
    println!("Advisory placement: plan preview INPUT_JSON (no reservations or execution)");
    println!(
        "Offline prediction errors: plan calibrate INPUT_JSON (no collection or qualification)"
    );
    println!("Advisory tier costs: plan modes INPUT_JSON (no reservations or execution)");
    println!(
        "Provider cost receipt: plan inspect-glyd-costs PROFILE_JSON (no admission or qualification)"
    );
    println!(
        "Directed links: cluster probe-digest PRIVATE_FILE | probe-listen PRIVATE_FILE --approve SHA256 | probe PRIVATE_FILE --approve SHA256 | links NODE"
    );
    println!(
        "Trusted local daemon and peer registry. Generation requires explicitly approved local qualification."
    );
    println!("[--state-dir ABSOLUTE_PATH] daemon [--mdns LOCAL_IPV4] | cluster COMMAND");
    println!(
        "Web UI (coordinator): daemon ... --ui 127.0.0.1:PORT [--ui-client CLIENT_NODE]; open the printed UI_READY address"
    );
    println!(
        "Worker warm-up: daemon --service PRIVATE_CONFIG --approve CONFIG_DIGEST (no inference qualification)"
    );
    println!("Service state: cluster service (readiness, retained pin and process-group cleanup)");
    println!("Token activation snapshot: cluster token-status PRIVATE_TOKEN (no secret output)");
    println!(
        "A token that is still good, for longer: cluster renew-token PRIVATE_TOKEN SECONDS (1 to 3600 from now)"
    );
    println!(
        "Inactive descriptor export: service template NEW_PRIVATE_DIRECTORY (no install or start)"
    );
    println!(
        "Redacted local bundle: cluster diagnostics (three existing read-only queries; JSON on stdout)"
    );
    println!(
        "Qualified recovery: cluster recover-service LEASE CONFIG_DIGEST | model service-state | model recover-service LEASE CONFIG_DIGEST (offline); never forces unknown cleanup or starts a backend"
    );
    println!(
        "Qualified CPU routing: daemon --execute PRIVATE_CONFIG --approve DIGEST (worker) | daemon --route PRIVATE_CONFIG --approve DIGEST (coordinator)"
    );
    println!(
        "Two-stage pipeline: daemon --stage PRIVATE_CONFIG --approve DIGEST (worker) | daemon --pipeline PRIVATE_CONFIG --approve DIGEST (coordinator); model stage-digest | pipeline-digest PRIVATE_CONFIG; model files-digest MODEL_DIR"
    );
    println!(
        "Live route activation: cluster route PRIVATE_CONFIG --approve DIGEST; one route per coordinator process"
    );
    println!(
        "Local policy: cluster permissions NODE PRIVATE_SCOPES | permissions-status NODE | token CLIENT_NODE PRIVATE_SCOPES SECONDS PRIVATE_OUTPUT | revoke-token PRIVATE_TOKEN"
    );
    println!(
        "Route preparation: model execution-digest PRIVATE_CONFIG | route-digest PRIVATE_CONFIG; never grants approval or starts a backend"
    );
    println!(
        "Service preparation: model paths DIGEST | service-digest PRIVATE_CONFIG (never starts a backend)"
    );
    println!(
        "Model: model seal DRAFT SOURCE_DIR | inspect FILE | register FILE | approve DIGEST [--redistribute] | revoke DIGEST | show DIGEST | check DIGEST"
    );
    println!(
        "Artifacts: model resolve REPOSITORY REVISION | fetch DIGEST | import DIGEST SOURCE_DIR | ready DIGEST | quota BYTES | storage | cost DIGEST FIRST_LAYER END_EXCLUSIVE | pin DIGEST LEASE | unpin LEASE | gc"
    );
    println!("Resource diagnostics: cluster resources NODE (coordinator only)");
    println!(
        "Cluster: init [--listen IP:PORT ...] | invite worker|client FILE [--via IP:PORT] | invite-status FILE | prepare FILE | approve NODE FINGERPRINT | join FILE [--via IP:PORT] | routes IP:PORT ... [--source IP:0] [--at IP] | listen IP:PORT | discover --interface LOCAL_IPV4 | status | nodes | topology | drain | stop | leave | revoke NODE"
    );
    #[cfg(feature = "test-backend")]
    println!("Development only: fake-smoke | simulate (simulation, no model execution)");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(line: &str) -> Vec<String> {
        glyd_words(
            &line
                .split_whitespace()
                .map(OsString::from)
                .collect::<Vec<_>>(),
        )
        .into_iter()
        .map(|w| w.into_string().unwrap())
        .collect()
    }

    #[test]
    fn glyd_cluster_words_are_the_starlings_programs() {
        // the Starlings program's own commands keep their words
        for line in [
            "up --model glyd/M --machines 2",
            "join --model glyd/M",
            "join --from-first --yes",
            "join",
            "join --cluster den --at 192.168.1.10",
            "--state-dir /s join",
            "daemon --mdns 10.0.0.2",
            "probe /tmp/cache",
            "trace last --chrome /tmp/t.json",
            "trace --key-file /tmp/key",
            "bench --suite gate",
            "plan preview in.json",
            "model files-digest /m",
            "--help",
            "--version",
            "cluster status",
        ] {
            assert_eq!(words(line).join(" "), line);
        }
        // its `cluster` subcommands are `glyd cluster SUBCOMMAND`
        assert_eq!(
            words("init --listen 10.0.0.1:9741").join(" "),
            "cluster init --listen 10.0.0.1:9741"
        );
        assert_eq!(
            words("join /p/invite.json").join(" "),
            "cluster join /p/invite.json"
        );
        assert_eq!(words("approve N F").join(" "), "cluster approve N F");
        assert_eq!(words("leave").join(" "), "cluster leave");
        assert_eq!(words("ls").join(" "), "cluster nodes");
        // a state directory first is passed over to find the command
        assert_eq!(
            words("--state-dir /s ls").join(" "),
            "--state-dir /s cluster nodes"
        );
        assert_eq!(
            words("--state-dir=/s up --model M").join(" "),
            "--state-dir=/s up --model M"
        );
        assert!(words("").is_empty());
    }

    #[test]
    fn the_hosts_start_this_program_with_their_prefix() {
        assert_eq!(Host::STARLINGS.prefix, &[] as &[&str]);
        assert_eq!(Host::glyd(true, "0.41.0").prefix, &["cluster"]);
        assert!(
            Host::glyd(true, "0.41.0").engine_is_self
                && !Host::glyd(false, "0.41.0").engine_is_self
        );
    }
}
