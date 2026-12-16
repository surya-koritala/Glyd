//! The `starlings` program: the cluster tool's commands (`glyd cluster` is the same commands in the `glyd` program).
fn main() -> std::process::ExitCode {
    starlings_cli::app::run(
        starlings_cli::app::Host::STARLINGS,
        std::env::args_os().skip(1).collect(),
    )
}
