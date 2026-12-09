#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# build the engine as the GPU job does (kernels for sm_89), into this directory's own target; toolchain from CI's cache volume
docker run --rm --cpus 16 -v glyd-ci-cache:/cache -v $W:/w -w /w/Glyd \
  -e CARGO_HOME=/cache/cargo -e RUSTUP_HOME=/cache/rustup -e CARGO_TARGET_DIR=/w/target -e GLYD_ENGINE_ARCHS=89 \
  -e NVCC=/usr/local/cuda/bin/nvcc -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c "export PATH=/cache/cargo/bin:\$PATH; (command -v cc >/dev/null || (apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential pkg-config git ca-certificates >/dev/null)); bash scripts/ci_gpu_build.sh; chown -R $(id -u):$(id -g) /w/target"
