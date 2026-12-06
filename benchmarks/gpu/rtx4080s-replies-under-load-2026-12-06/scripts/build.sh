#!/bin/bash
# Builds the engine from $W/src in the GPU job's image (own target and cargo home; the CI cache is read only, for the toolchain's first copy) and keeps the binary as $W/bin/NAME. usage: build.sh NAME
set -uo pipefail
W=${W:?the work directory on the machine}; NAME=${1:?a name for the binary}
docker run --rm --name underload-build --memory=20g --memory-swap=20g -v glyd-ci-cache:/cache:ro -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/target -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    set -e
    [ -d /w/rustup ] || cp -a /cache/rustup /w/rustup
    [ -d /w/cargo ] || { mkdir -p /w/cargo && cp -a /cache/cargo/bin /w/cargo/bin && { cp -a /cache/cargo/registry /w/cargo/registry 2>/dev/null || true; }; }
    export PATH=/w/cargo/bin:$PATH
    cd /w/src && cargo build --release --locked --offline -p glyd-engine -j 10 2>&1 | tail -40
    echo BUILD-RC=${PIPESTATUS[0]}
    mkdir -p /w/bin && cp /w/target/release/glyd-engine /w/bin/'$NAME' && chown -R 1000:1000 /w/bin
  ' > $W/build-$NAME.log 2>&1
echo done >> $W/build-$NAME.log
