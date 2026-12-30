//! The repository's own tasks: `cargo xtask NAME ...`.
//!
//!     cargo xtask bump-version 0.26.0       # set, or --check, the version in every file that carries it (bump_version.rs)
//!     cargo xtask bump-formula 0.26.0       # Formula/glyd.rb at a published release (bump_formula.rs)
//!     cargo xtask changelog-insert CHANGELOG.md NOTES.md   # a release's notes under `## Unreleased` (changelog_insert.rs)
//!     cargo xtask ci-plan-check FIT.json LOADED.json       # the GPU job: the plan is what loaded (ci_plan_check.rs)
//!     cargo xtask ci-doctor-check BUNDLE.json              # the GPU job: `glyd doctor --bundle`'s file (ci_doctor_check.rs)
//!     cargo xtask ci-restore-mtimes MANIFEST.json          # a kept target directory: a checkout's files get their old times (ci_restore_mtimes.rs)
//!     cargo xtask site-release RELEASE.json v0.26.0        # the site's data/release.json names the release (site_release.rs)
//!     cargo xtask wheel --bin target/release/glyd --version 0.36.0 --platform TAG --out DIR   # the PyPI package: the glyd program as a binary wheel (wheel.rs)
//!     cargo xtask wheel-check WHEEL --version 0.36.0 [--install PREFIX]   # the wheel holds the program and its metadata and nothing else, PyPI takes it, the program runs where its tag says (wheel_check.rs)
//!     cargo xtask pack-listing PACKED_DIR OUT_DIR          # the sha256 of every tensor and file of a pack (cpu_pack.rs; the CPU pack action's listing)
//!     cargo xtask pack-check GLYD_JSON MODEL REVISION LEVEL   # a pod's pack is of this model, revision and level (cpu_pack.rs)
//!     cargo xtask peak COMMAND [ARGS...]                   # a command run, and its peak resident memory and its time said (cpu_pack.rs)
//!     cargo xtask gate-docs                                # every step of the milestone gates is on its guide page (gate_docs.rs)
//!     cargo xtask gen-models [OUT.md]                      # the guide's models page from the engine's table (gen_models.rs)
//!     cargo xtask gen-fit-models OUT.json                  # the releases the guide's fit calculator offers (gen_fit_models.rs)
//!     cargo xtask gen-reference [OUT_DIR]                  # the guide's API, service and config pages from docs/ (gen_reference.rs)
//!     cargo xtask route-tables SWEEP... --record DIR | --render TABLES.json   # the library's route tables from a sweep (route_tables.rs)
//!     cargo xtask surface [--check]                      # what a user can rely on: docs/stability.md, and the check against the last release (surface.rs)
//!     cargo xtask kernel-regs PTXAS_OUTPUT KERNELS_DIR     # a kernel past 64 registers a thread names its block size (kernel_regs.rs)
//!     cargo xtask fuzz-seed [TARGET...]                    # fuzz/corpus's seeds (fuzz_seed.rs)
//!     cargo xtask starlings-candidate DIR                  # a private native Starlings candidate checked, not run (starlings_candidate.rs)
//!     cargo xtask corrupt IN OUT SEED                      # one mutation of a file, the round trip's corruption checks (corrupt.rs)
//!     cargo xtask csv-jsonl IN.csv OUT.jsonl NAME,...      # CSV rows as JSON lines, the telemetry sets' twins (csv_jsonl.rs)
//!     cargo xtask day0 add NIGHT.tsv RECORD.tsv --checked DAY | day0 page RECORD.tsv OUT.md   # the day-0 record and its guide table (day0.rs)
//!
//! A task prints what it did, or says what is wrong on stderr and exits 1 (2: the command line was not understood).

mod binfmt;
mod bump_formula;
mod bump_version;
mod changelog_insert;
mod ci_doctor_check;
mod ci_plan_check;
mod ci_restore_mtimes;
// (the table of commands and flags, by its path: it has no dependencies)
#[allow(dead_code, clippy::needless_borrow)]
#[path = "../../src/cmdtable.rs"]
mod cmdtable;
mod corrupt;
mod cpu_pack;
mod csv_jsonl;
mod day0;
mod fuzz_seed;
mod gate_docs;
mod gen_fit_models;
mod gen_models;
mod gen_reference;
mod gzip;
mod json;
mod kernel_regs;
mod py;
#[cfg(test)]
mod record;
mod route_tables;
mod sha256;
mod site_release;
mod starlings_candidate;
mod surface;
mod wheel;
mod wheel_check;

use std::path::{Path, PathBuf};

/// A task's failure: the exit code, and the message for stderr.
#[derive(Debug)]
pub struct Exit {
    pub code: i32,
    pub msg: String,
}

pub type Res<T> = Result<T, Exit>;

pub fn fail(msg: impl Into<String>) -> Exit {
    Exit { code: 1, msg: msg.into() }
}

/// The command line was not understood (exit 2).
pub fn usage(msg: impl Into<String>) -> Exit {
    Exit { code: 2, msg: msg.into() }
}

/// The repository: this crate's parent folder.
fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask/ is in the repository").to_path_buf()
}

const TASKS: &str = "tasks:
  bump-version [VERSION] [--check] [--date YYYY-MM-DD] [--root DIR] | --files | --py VERSION
  bump-formula VERSION
  changelog-insert CHANGELOG NOTES
  ci-plan-check FIT.json LOADED.json
  ci-doctor-check BUNDLE.json
  ci-restore-mtimes MANIFEST.json
  site-release RELEASE.json TAG
  wheel --bin PATH --version V --platform TAG --out DIR [--license FILE] [--notice FILE]
  wheel-check WHEEL --version V [--install PREFIX]
  pack-listing PACKED_DIR OUT_DIR
  pack-check GLYD_JSON MODEL REVISION LEVEL
  peak COMMAND [ARGS...]
  gate-docs
  gen-models [OUT.md]
  gen-fit-models OUT.json
  gen-reference [OUT_DIR]
  route-tables SWEEP.json|LAYOUTS_DIR [...] --record DIR [--header H] | --render TABLES.json [--header H]
  surface [--check]
  kernel-regs PTXAS_OUTPUT KERNELS_DIR
  fuzz-seed [TARGET...]
  starlings-candidate DIR
  corrupt IN OUT SEED
  csv-jsonl IN.csv OUT.jsonl NAME,NAME,...
  day0 add NIGHT.tsv RECORD.tsv --checked YYYY-MM-DD | day0 page RECORD.tsv|- OUT.md";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = String::new();
    let done = match args.first().map(String::as_str) {
        Some("bump-version") => bump_version::main(&repo(), &args[1..], &mut out),
        Some("bump-formula") => bump_formula::main(&repo(), &args[1..], &mut out),
        Some("changelog-insert") => changelog_insert::main(&args[1..]),
        Some("ci-plan-check") => ci_plan_check::main(&args[1..], &mut out),
        Some("ci-doctor-check") => ci_doctor_check::main(&args[1..], &mut out),
        Some("ci-restore-mtimes") => ci_restore_mtimes::main(&args[1..], &mut out),
        Some("site-release") => site_release::main(&args[1..]),
        Some("wheel") => wheel::main(&repo(), &args[1..], &mut out),
        Some("wheel-check") => wheel_check::main(&args[1..], &mut out),
        Some("pack-listing") => cpu_pack::listing_main(&args[1..], &mut out),
        Some("pack-check") => cpu_pack::check_main(&args[1..], &mut out),
        Some("peak") => cpu_pack::peak_main(&args[1..], &mut out),
        Some("gate-docs") => gate_docs::main(&repo(), &args[1..], &mut out),
        Some("gen-models") => gen_models::main(&repo(), &args[1..], &mut out),
        Some("gen-fit-models") => gen_fit_models::main(&repo(), &args[1..], &mut out),
        Some("gen-reference") => gen_reference::main(&repo(), &args[1..], &mut out),
        Some("route-tables") => route_tables::main(&repo(), &args[1..], &mut out),
        Some("surface") => surface::main(&repo(), &args[1..], &mut out),
        Some("kernel-regs") => kernel_regs::main(&args[1..], &mut out),
        Some("fuzz-seed") => fuzz_seed::main(&repo(), &args[1..], &mut out),
        Some("starlings-candidate") => starlings_candidate::main(&args[1..], &mut out),
        Some("corrupt") => corrupt::main(&args[1..]),
        Some("csv-jsonl") => csv_jsonl::main(&args[1..], &mut out),
        Some("day0") => day0::main(&args[1..], &mut out),
        Some("-h" | "--help") | None => {
            println!("usage: cargo xtask TASK ...\n{TASKS}");
            return;
        }
        Some(t) => Err(usage(format!("xtask: no task {t}\n{TASKS}"))),
    };
    print!("{out}");
    if let Err(e) = done {
        if !e.msg.is_empty() {
            eprintln!("{}", e.msg);
        }
        std::process::exit(e.code);
    }
}
