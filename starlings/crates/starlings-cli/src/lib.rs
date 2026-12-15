//! Application integration shared by the daemon and bounded acceptance harnesses.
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
pub mod pipeline;
pub mod planning;
pub mod routes;
pub mod scoreboard;
pub mod split;
pub mod ui;

// The commands' own modules (the `starlings` program's before they were this library's, so that `glyd cluster` runs them too).
mod cluster;
mod daemon;
mod discovery;
mod links;
mod models;
mod service;
mod service_template;
#[cfg(feature = "test-backend")]
mod simulation;
mod stage;
mod task_routing;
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
