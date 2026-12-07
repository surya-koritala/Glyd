//! Glyd's engine as a C library: `libglydengine` (.so, .dylib; glydengine.dll; and the static libglydengine.a), its interface include/glyd_engine.h.
//! The functions are the engine's (glyd-engine/src/embed/c.rs, over its Rust API `glyd_engine::embed`), taken here by their path: the engine's own
//! tests build the same file and call it as a C program does, and hold the header to it. docs/embedding.md says how to build and link it.

pub use glyd_engine::embed::*;

#[path = "../../glyd-engine/src/embed/c.rs"]
pub mod c;
