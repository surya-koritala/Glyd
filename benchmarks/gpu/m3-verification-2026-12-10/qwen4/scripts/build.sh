#!/bin/bash
# Builds glyd-engine and glyd from $W/src (main at dda6bf322) in CI's GPU image, kernels for sm_89, into this directory's own target seeded from the CI
# cache (the cache volume mounted read only; own cargo home and rustup).
set -uo pipefail
W=${W:?the work directory on the machine}
docker run --rm --name rec-build --memory=20g --memory-swap=20g -v glyd-ci-cache:/cache:ro -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/target -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    set -e
    apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential pkg-config curl git ca-certificates > /dev/null
    [ -d /w/rustup ] || cp -a /cache/rustup /w/rustup
    [ -d /w/cargo ] || { mkdir -p /w/cargo && cp -a /cache/cargo/bin /w/cargo/bin && { cp -a /cache/cargo/registry /w/cargo/registry 2>/dev/null || true; }; }
    [ -d /w/target ] || cp -a /cache/target-sm89 /w/target
    export PATH=/w/cargo/bin:$PATH
    cd /w/src && cargo build --release --locked -p glyd-engine -j 8 2>&1 | tail -20
    echo BUILD-RC=${PIPESTATUS[0]}
    cd /w/src && cargo build --release --locked -p glyd --features engine --bin glyd -j 8 2>&1 | tail -10
    echo BUILD-GLYD-RC=${PIPESTATUS[0]}
    chown -R 1000:1000 /w/target /w/cargo /w/rustup 2>/dev/null || true
  ' > $W/build.log 2>&1
echo "done $(date -u +%FT%TZ)" >> $W/build.log
