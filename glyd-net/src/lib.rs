//! The one HTTP client of this repository's programs (src/net.rs: the proxy the environment names, the certificate authorities a connection trusts, the offline
//! switch), and behind the `testing` feature a corporate network in miniature for the tests of the crates that ask through it (src/testing.rs).
//!
//! The store's S3 client and Starlings depend on this crate. The engine, which the dependency policy (deny.toml) leaves out with everything only it brings,
//! takes src/net.rs by its path instead (glyd-engine/src/net.rs), as it takes the table of commands: the same code, and no edge from the engine to this crate
//! that would take this crate, and the crates that depend on it, out of the policy's sight too.

#![forbid(unsafe_code)]

mod net;
pub use net::*;

#[cfg(feature = "testing")]
pub mod testing;
