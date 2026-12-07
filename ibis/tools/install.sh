#!/usr/bin/env bash
# Install Glyd for Ibis: the glyd program (Glyd's engine linked into it), by Glyd's own installer (../../scripts/install.sh, the one at
# https://getglyd.com/install.sh). Linux x86-64 or aarch64, an NVIDIA GPU (Ampere or newer) with driver 580+. No sudo; everything is under your home
# directory (~/.local/share/glyd, links in ~/.local/bin).
#
#   tools/install.sh [VERSION]     prebuilt: a Glyd release (default: the installer's own), each file checked against the release's sha256 and signature.
#                                  The installer's variables apply (GLYD_RELEASE_URL, GLYD_ENGINE_TARBALL, GLYD_SKIP_VERIFY: see its first lines).
#   tools/install.sh --source      build it here from this checkout: Rust (rustup) and the CUDA toolkit (nvcc 12.8+), about 10 minutes; glyd goes to
#                                  $GLYD_QWEN/bin (default ~/.glyd-qwen-3.8-flash/bin), where these scripts look first
#
# Glyd's installer also sets up Glyd's background service (127.0.0.1:11434). Ibis serves on its own port (tools/serve.sh), so this leaves the service
# out unless GLYD_NO_SERVICE=0 is set.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)          # ibis/
ROOT=$(cd "$HERE/.." && pwd)                    # the Glyd checkout it lives in
VER=${1:-}
command -v nvidia-smi > /dev/null || { echo "no nvidia-smi: an NVIDIA driver is needed" >&2; exit 1; }

if [ "$VER" = --source ]; then
  H=${GLYD_QWEN:-$HOME/.glyd-qwen-3.8-flash}; mkdir -p "$H/bin"
  command -v cargo > /dev/null || { echo "--source needs Rust: https://rustup.rs" >&2; exit 1; }
  nvcc=${NVCC:-$(command -v nvcc || true)}
  [ -n "$nvcc" ] || [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ] || { echo "--source needs the CUDA toolkit (nvcc 12.8 or newer; set CUDA_HOME)" >&2; exit 1; }
  # (the machine code for this computer's GPUs, plus Ampere's PTX for any other)
  caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u | tr '\n' ' ')
  [ "$caps" = "${caps/90 /}" ] || caps="${caps/90 /90a }"
  echo "building glyd for sm: $caps(from $ROOT)"
  GLYD_ENGINE_ARCHS="$caps" cargo build --release --locked --manifest-path "$ROOT/Cargo.toml" -p glyd --features engine --bin glyd
  install -m 755 "$ROOT/target/release/glyd" "$H/bin/glyd"
  ln -sf glyd "$H/bin/glyd-engine"
  "$H/bin/glyd" --version
  echo "installed in $H/bin. Next: tools/download.sh, then tools/serve.sh"
  exit 0
fi
[ -z "$VER" ] || export GLYD_VERSION=${VER#v}
export GLYD_NO_SERVICE=${GLYD_NO_SERVICE:-1}; [ "$GLYD_NO_SERVICE" != 0 ] || unset GLYD_NO_SERVICE
sh "$ROOT/scripts/install.sh"
echo "installed. Next: tools/download.sh, then tools/serve.sh"
