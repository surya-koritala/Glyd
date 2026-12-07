#!/bin/bash
# Builds the engine and glyd-gpu from $W/src in the GPU job image (own target and cargo home; the CI cache is read only, for the toolchain's first copy).
set -uo pipefail
W=${W:?the work directory on the machine}
docker run --rm --name cimodels-build --memory=20g --memory-swap=20g -v glyd-ci-cache:/cache:ro -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/target -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    set -e
    apt-get update -qq > /dev/null && apt-get install -y -qq --no-install-recommends build-essential pkg-config curl git ca-certificates jq > /dev/null
    [ -d /w/rustup ] || cp -a /cache/rustup /w/rustup
    [ -d /w/cargo ] || { mkdir -p /w/cargo && cp -a /cache/cargo/bin /w/cargo/bin && { cp -a /cache/cargo/registry /w/cargo/registry 2>/dev/null || true; }; }
    export PATH=/w/cargo/bin:$PATH
    cd /w/src
    cargo build --release --locked --offline -p glyd-engine -j 10 2>&1 | tail -40
    echo ENGINE-RC=${PIPESTATUS[0]}
    cargo build --release --locked --offline -p glyd-gpu --bin glyd-gpu -j 10 2>&1 | tail -10
    echo GPU-RC=${PIPESTATUS[0]}
    ls /w/target/gpu-*/ 2>/dev/null | head -3
    chown -R 1000:1000 /w/target/release/glyd-engine /w/target/release/glyd-gpu 2>/dev/null || true
  ' > $W/build.log 2>&1
echo done >> $W/build.log
