#!/bin/sh
# The user guide's fit calculator: the engine's planner built for WebAssembly (glyd-engine/src/calculator.rs), as OUT_DIR/glyd_fit.wasm, and the
# releases it offers (cargo xtask gen-fit-models) as OUT_DIR/models.json. scripts/build_site.sh runs it into the guide's fit/ folder.
#   scripts/build_fitcalc.sh OUT_DIR        (needs cargo and the target: rustup target add wasm32-unknown-unknown)
# Without the target installed it says so and builds no planner; the page then keeps its plain message. The build is a release's: no `dev`
# feature, and the cfg `kernels12` of the released program, whose builds carry CUDA 12's kernels too (release-gpu.yml), so the page refuses
# no driver the program runs on. (.cargo/config.toml gives the target's other cfg: getrandom's, for crates the planner never reaches.)
# GLYD_FITCALC=none builds nothing: scripts/build_pages.sh's guides of releases, whose planners would each be built again on every build of the site.
set -eu
[ $# -eq 1 ] || { echo "usage: scripts/build_fitcalc.sh OUT_DIR" >&2; exit 2; }
cd "$(dirname "$0")/.."
if [ "${GLYD_FITCALC:-}" = none ]; then
  echo "build_fitcalc: GLYD_FITCALC=none: the calculator is not built" >&2
  exit 0
fi
out=$(mkdir -p "$1" && cd "$1" && pwd)
cargo xtask gen-fit-models "$out/models.json"
target=wasm32-unknown-unknown
if [ ! -d "$(rustc --print sysroot)/lib/rustlib/$target" ]; then
  echo "build_fitcalc: the $target target is not installed (rustup target add $target): the page keeps its plain message" >&2
  exit 0
fi
cargo rustc --package glyd-engine --lib --crate-type cdylib --target "$target" --profile fitcalc --no-default-features -- --cfg kernels12
cp "${CARGO_TARGET_DIR:-target}/$target/fitcalc/glyd_engine.wasm" "$out/glyd_fit.wasm"
echo "$out/glyd_fit.wasm: $(wc -c < "$out/glyd_fit.wasm") bytes"
