#!/bin/bash
# Builds the engine from $W/$SRC (default src) into $W/$TARGET (default target) in the GPU job's image (own target and cargo home; the CI cache is read
# only, for the toolchain's first copy). The log: $W/build-$TARGET.log.
set -uo pipefail
W=${W:?the work directory on the machine}
docker run --rm --name speedtab-build --memory=20g --memory-swap=20g -v glyd-ci-cache:/cache:ro -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/${TARGET:-target} -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    set -e
    [ -d /w/rustup ] || cp -a /cache/rustup /w/rustup
    [ -d /w/cargo ] || { mkdir -p /w/cargo && cp -a /cache/cargo/bin /w/cargo/bin && { cp -a /cache/cargo/registry /w/cargo/registry 2>/dev/null || true; }; }
    export PATH=/w/cargo/bin:$PATH
    cd /w/'${SRC:-src}' && cargo build --release --locked --offline -p glyd-engine -j 10 2>&1 | tail -40
    echo BUILD-RC=${PIPESTATUS[0]}
    chown -R 1000:1000 /w/'${TARGET:-target}'/release/glyd-engine 2>/dev/null || true
  ' > $W/build-${TARGET:-target}.log 2>&1
echo done >> $W/build-${TARGET:-target}.log
