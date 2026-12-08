#!/bin/bash
# Rebuilds glyd with the change in $W/src, then runs the new test with the change and without its one line (expected to fail), in the CI image.
set -uo pipefail
W=${W:?the work directory on the machine}
docker run --rm --name q4-build --memory=24g --memory-swap=24g -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/target -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential pkg-config curl git ca-certificates > /dev/null
    export PATH=/w/cargo/bin:$PATH
    cd /w/src
    cargo build --release --locked -p glyd --features engine --bin glyd -j 10 2>&1 | tail -5
    echo BUILD-GLYD-RC=${PIPESTATUS[0]}
    cargo test --release --locked -p glyd-engine --lib -j 10 -- a_served_lossy_levels_pools_hold_a_compressed_rings_context qwen4_on_the_presets --skip the_plans_are_the_recorded_ones 2>&1 | tail -15
    echo TEST-WITH-RC=${PIPESTATUS[0]}
    cp glyd-engine/src/plan.rs /tmp/plan.rs
    sed -i "s|groups\[(x.window == 0) as usize\] += ((1 + x.values as usize) \* x.nk \* x.d \* 2) as u64;|groups[(x.window == 0) as usize] += bf16;|" glyd-engine/src/plan.rs
    grep -c "groups\[(x.window == 0) as usize\] += bf16;" glyd-engine/src/plan.rs
    cargo test --release --locked -p glyd-engine --lib -j 10 -- a_served_lossy_levels_pools_hold_a_compressed_rings_context --skip the_plans_are_the_recorded_ones 2>&1 | tail -15
    echo TEST-WITHOUT-RC=${PIPESTATUS[0]}
    cp /tmp/plan.rs glyd-engine/src/plan.rs
    chown -R 1000:1000 /w/target /w/cargo 2>/dev/null || true
  ' > $W/rebuild.log 2>&1
echo done >> $W/rebuild.log
