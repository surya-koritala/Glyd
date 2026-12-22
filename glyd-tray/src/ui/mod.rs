//! The icon on each system: `run` shows it and returns when it is quit, or says why it cannot be shown.

#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod system;
#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod system;
#[cfg(windows)]
#[path = "windows.rs"]
mod system;

#[cfg(all(debug_assertions, target_os = "macos"))]
pub use system::check::run as check;
pub use system::run;
