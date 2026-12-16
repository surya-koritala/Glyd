//! The `starlings` program: the cluster tool's commands (`glyd cluster` is the same commands in the `glyd` program).
fn main() -> std::process::ExitCode {
    starlings_cli::app::run(
        starlings_cli::app::Host::STARLINGS,
        std::env::args_os().skip(1).collect(),
    )
}

/// A temporary directory that only its owner can write, whatever the umask: a state directory's checks refuse a group-writable parent, and
/// `tempfile::tempdir()` makes one under an umask of 002 (a desktop Linux user's default).
#[cfg(test)]
fn private_tempdir() -> std::io::Result<tempfile::TempDir> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    builder.tempdir()
}
