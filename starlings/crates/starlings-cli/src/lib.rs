//! Application integration shared by the daemon and bounded acceptance harnesses.
pub mod api;
pub mod app;
pub mod benchmark;
pub mod calibration;
pub mod collector;
pub mod contribution;
pub mod diagnostics;
pub mod glyd_costs;
pub mod inference;
pub mod link_record;
pub mod model_files;
mod model_take;
pub mod pipeline;
pub mod planning;
pub mod routes;
pub mod scoreboard;

pub mod ui;

// The commands' own modules (the `starlings` program's before they were this library's, so that `glyd cluster` runs them too).
mod asks;
mod bench;
mod brings;
mod cluster;
mod cluster_plan;
mod console;
mod daemon;
mod discovery;
mod disk;
mod fetches;
mod guests;
mod keeper;
mod links;
mod models;
mod nearby;
mod service;
mod service_template;
#[cfg(feature = "test-backend")]
mod simulation;
mod stage;
mod surroundings;
mod task_routing;
mod trace;
mod up;

/// Strict local administrative response shared by the CLI and acceptance harness.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminReply {
    pub ok: bool,
    pub code: String,
    pub message: String,
}
impl AdminReply {
    pub fn ok(code: &str, message: String) -> Self {
        Self {
            ok: true,
            code: code.into(),
            message,
        }
    }
    pub fn error(error: String) -> Self {
        Self {
            ok: false,
            code: "REFUSED".into(),
            message: error,
        }
    }
}

/// A temporary directory that only its owner can write, whatever the umask: a state directory's checks refuse a group-writable parent, and
/// `tempfile::tempdir()` makes one under an umask of 002 (a desktop Linux user's default).
#[cfg(test)]
pub(crate) fn private_tempdir() -> std::io::Result<tempfile::TempDir> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    builder.tempdir()
}
