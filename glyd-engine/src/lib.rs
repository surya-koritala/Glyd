//! glyd-engine: Glyd's own inference engine. The families of `support.rs` as descriptions of layer kinds run by one executor (`dynamic/`) through one scheduler
//! (`sched.rs`), on NVIDIA GPUs from Glyd-packed weights or the release's own, with a chat and the OpenAI, Anthropic and Ollama APIs. See REFERENCE.md.

// The library built for WebAssembly is the guide's fit calculator (src/calculator.rs): no server listens there and no library, file or network is reached,
// so what only those reach is unused in that build.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports, unused_variables, unused_mut))]

/// A tuning variable of a development build (the `dev` feature, on by default): its value from the process's environment. A release build
/// (`--no-default-features`) reads none: this is `None` there, and its binary does not name the variable.
#[macro_export]
macro_rules! tune {
    ($name:literal) => {
        if cfg!(feature = "dev") {
            ::std::env::var($name).ok()
        } else {
            None
        }
    };
}

/// A marker on the engine's stream for the timeline of a traced step (src/trace.rs), in a development build; nothing in a release build.
#[macro_export]
macro_rules! tmark {
    ($s:expr, $label:literal) => {
        #[cfg(feature = "dev")]
        $crate::trace::mark($s, $label);
    };
}

pub mod amd;
pub mod args;
pub mod backend;
pub mod batch;
pub mod bench;
pub mod broker;
/// The client of an S3 bucket, the store's file (glyd-store/src/bucket.rs): a model streamed from a bucket is read with it (src/stream.rs).
#[path = "../../glyd-store/src/bucket.rs"]
pub mod bucket;
/// The user guide's fit calculator: `fit` of a release given by its files, the library built for WebAssembly (docs/guide/src/fit-calculator.md).
pub mod calculator;
pub mod calib;
pub mod calibrate;
pub mod cb2_prefill;
pub mod cb_pack;
#[cfg(feature = "dev")]
pub mod cb_random;
#[cfg(feature = "dev")]
pub mod ceiling;
pub mod chat;
pub mod choice;
pub mod choose;
/// The list of a pack's pieces and their hashes: a stream is held to it, and a download takes from this computer's packs what they hold already.
pub mod chunks;
pub mod cli;
/// The commands and their flags as one table, the file of the root crate (src/cmdtable.rs): the help, the man page and the flags a command refuses are made from it.
#[path = "../../src/cmdtable.rs"]
pub mod cmdtable;
pub mod code;
pub mod config;
pub mod conn;
pub mod connect;
pub mod constrain;
pub mod conv;
pub mod costs;
#[cfg(feature = "dev")]
pub mod cpu_bench;
pub mod cpu_cb;
pub mod cpu_experts;
pub mod cpu_fp4;
pub mod cpu_hb;
pub mod cpu_hbg;
mod cpu_simd;
pub mod crash;
pub mod deepseek_v4;
pub mod denoise;
pub mod dense_hopper;
pub mod dense_ram;
#[cfg(test)]
mod deploy;
pub mod dev;
pub mod devplan;
/// A type for each of the engine's kernels, with its arguments' types (R15; made by build.rs from kernels/*.cu: build/kernel_types.rs).
#[allow(dead_code)]
pub(crate) mod kt {
    include!(concat!(env!("OUT_DIR"), "/kernel_types.rs"));
}
// (`addfamily`: its records are read by every build's tests, `fixture_descriptions_are_unchanged`; the command and its checks are a development build's)
#[cfg(any(test, feature = "dev"))]
pub mod addfamily;
pub mod ahead;
pub mod aside;
pub mod device;
pub mod disk;
pub mod doctor;
pub mod draft;
#[cfg(feature = "dev")]
pub mod dsv4_ref;
pub mod dynamic;
#[cfg(feature = "dev")]
pub(crate) mod early;
pub mod embed;
pub mod engine_api;
pub mod entry;
pub mod experts_core;
pub mod experts_hopper;
pub mod experts_tile;
pub mod f8;
#[cfg(test)]
mod families;
pub mod ffi;
pub mod fold;
pub mod formats;
mod fp4_held;
pub mod gemma4;
pub mod gguf;
pub mod gguf_arch;
pub mod gguf_base;
mod gguf_held;
mod gguf_iq_grids;
pub mod gguf_pre;
pub mod gguf_quant;
pub(crate) mod gguf_served;
pub mod gguf_tok;
pub mod ggufmap;
pub mod glm;
pub mod gpu_ops;
pub mod hb_codec;
pub mod hb_dense;
pub mod hb_pack;
#[cfg(feature = "dev")]
pub mod hb_study;
pub mod hb_usage;
pub mod hbd_mat;
pub mod hbg_store;
#[cfg(feature = "dev")]
pub mod hbpack;
#[cfg(feature = "dev")]
pub mod headbench;
pub mod held;
#[cfg(feature = "dev")]
pub mod heldcheck;
pub mod hub;
#[cfg(feature = "dev")]
pub mod intake;
mod jsonc;
#[cfg(feature = "dev")]
pub mod kcheck;
#[cfg(feature = "dev")]
pub mod kcheck35;
#[cfg(feature = "dev")]
pub mod kcheck_block;
pub mod kcheck_hb;
#[cfg(feature = "dev")]
pub mod kcheck_hopper;
#[cfg(feature = "dev")]
pub mod kcheck_moe;
#[cfg(feature = "dev")]
pub mod kcheck_nh;
#[cfg(feature = "dev")]
pub mod kcheck_prep;
#[cfg(feature = "dev")]
pub mod kcheck_rows;
pub mod kept;
pub mod kern;
pub mod kern35;
pub mod kern_glm;
pub mod kern_nh;
pub mod kimi;
#[cfg(feature = "dev")]
pub mod kimi_ref;
pub mod kv;
pub mod kv_events;
pub mod kv_host;
#[cfg(not(target_arch = "wasm32"))]
pub mod kv_zmq;
pub mod kvcal;
#[cfg(feature = "dev")]
pub mod kvshapes;
pub mod launches;
pub mod levels;
/// The engine as a library (#249): open a model, generate with callbacks, tokenize; the C library's functions are over it.
pub mod library;
/// A model's license as the Hub states it, and the release's license files beside what Glyd makes of it (#243).
pub mod license;
/// A file of speech read as a waveform and cut into pieces, for the transcription routes (src/server/speech.rs).
pub mod listen;
pub mod load_mode;
pub mod load_watch;
#[cfg(feature = "dev")]
pub mod logits;
pub mod lora;
#[cfg(feature = "dev")]
pub mod loracheck;
pub mod machine;
pub mod mapped;
pub mod mcp;
pub mod mix_parts;
pub mod models;
pub mod moe;
pub mod moe_cb;
pub mod moe_hb;
pub mod moe_hbg;
#[cfg(feature = "dev")]
pub mod moe_ref;
pub mod moe_rows;
pub mod monitor;
pub mod muse;
#[cfg(feature = "dev")]
pub mod muse_ref;
/// NCCL (RCCL), where `--collectives nccl` has GPUs that share every layer gather with it.
pub mod nccl;
pub mod nemotron;
pub mod net;
pub mod offload;
pub mod ops;
#[cfg(feature = "dev")]
pub mod stepsizes;
// (the served model's checks of the GPU job: several users at once, the operational endpoints and the drain, the listeners)
pub mod audio;
#[cfg(feature = "dev")]
pub mod opscheck;
pub mod os;
pub mod otel;
pub mod others;
mod own_folder;
pub(crate) mod own_settings;
pub mod pack;
#[cfg(feature = "dev")]
pub mod packcheck;
pub mod parts;
pub mod pixels;
pub mod plan;
pub mod plancheck;
#[cfg(feature = "dev")]
pub mod promptbench;
pub(crate) mod proofs;
/// The quality bar of the lossy levels: the suite, the cards, publish or refuse (R14, docs/quality.md).
pub mod quality;
pub mod quantized;
pub mod qwen35;
#[cfg(feature = "dev")]
pub mod qwen35_ref;
/// Qwen4's chat encoding: a conversation's segments, each tokenized on its own.
pub mod qwen4_chat;
pub mod qwen4x;
pub mod qwen_tools;
#[cfg(feature = "dev")]
pub mod qx_trellis;
pub mod reader;
pub(crate) mod records;
#[cfg(feature = "dev")]
pub mod report;
/// Room for a model on Windows before it loads.
pub mod room;
pub mod runtime;
pub mod sampler;
pub mod sched;
pub mod server;
pub mod service;
/// A GPU that has no memory of its own (DGX Spark, Jetson, Strix Halo): what of the computer's it may take.
pub mod shared;
#[cfg(feature = "dev")]
pub mod ship;
pub mod sizes;
pub mod skinny;
#[cfg(feature = "dev")]
pub mod stacked;
#[cfg(all(test, unix))]
mod stand_in;
pub mod start;
pub mod status;
pub mod store;
/// A model's weights read from the Hub, a bucket or a web server as it loads, with no copy on this computer's disk (`--load-mode stream`).
pub mod stream;
pub mod support;
#[cfg(feature = "dev")]
pub mod swapcheck;
pub mod term;
pub mod tiering;
pub mod tok;
pub mod tools;
/// The machine's links for the planner of several GPUs and machines: each GPU's PCIe link and memory node, the network cards (src/topology.rs).
pub mod topology;
pub mod tower;
#[cfg(feature = "dev")]
pub mod tower_check;
pub mod trace;
pub mod tune;
pub mod ui;
pub mod unfinished;
pub mod update_check;
pub mod variant;
pub mod vendor;
pub mod vision;
#[cfg(feature = "dev")]
pub mod vision_check;
pub mod weights;
pub(crate) mod weights_key;
pub mod wire;
pub mod xtml;
