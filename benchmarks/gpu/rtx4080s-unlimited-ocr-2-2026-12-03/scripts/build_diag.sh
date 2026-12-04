#!/bin/bash
# The diagnostic build: the measured source with diag.patch applied, its own target directory.
set -uo pipefail
W=${W:-$HOME/glyd-scratch/ocr2rec}
[ -d $W/src-diag ] || cp -a $W/src $W/src-diag
[ -d $W/target-diag ] || cp -a $W/target $W/target-diag
cd $W/src-diag && git apply --unsafe-paths --directory=$W/src-diag $W/diag.patch 2> $W/diag-apply.log || patch -p1 -N < $W/diag.patch >> $W/diag-apply.log 2>&1
touch $W/src-diag/glyd-engine/src/dynamic/kindcheck.rs $W/src-diag/glyd-engine/src/dynamic/picked.rs $W/src-diag/glyd-engine/src/runtime/reference/attention.rs
docker run --rm --name ocr2rec-build --memory=20g --memory-swap=20g -v $W:/w \
  -e RUSTUP_HOME=/w/rustup -e CARGO_HOME=/w/cargo -e CARGO_TARGET_DIR=/w/target-diag -e GLYD_ENGINE_ARCHS=89 -e NVCC=/usr/local/cuda/bin/nvcc \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 -e GLYD_ENGINE_NVCC_THREADS=0 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    export PATH=/w/cargo/bin:$PATH
    cd /w/src-diag && cargo build --release --locked --offline -p glyd-engine -j 10 2>&1 | tail -30
    echo BUILD-RC=${PIPESTATUS[0]}
  ' > $W/build-diag.log 2>&1
echo done >> $W/build-diag.log
