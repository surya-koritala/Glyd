#!/bin/bash
# What `glyd-engine fit` plans on this machine (its GPU and memory probed) for the long-context runs, before anything is served: one locked run.
# usage: fits.sh   (QW: the work directory; E: the engine). Writes out/fits.txt.
set -uo pipefail
QW=${QW:-$PWD}
E=${E:?the engine, built from main as the GPU job builds it}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
[ -n "${LOCKED:-}" ] || exec env LOCKED=1 ~/bin/gpu-run long-context -- bash "$0"
docker run --rm --gpus all --network host --user "$(id -u):$(id -g)" -v "$QW:$QW" -v "$(dirname "$E"):$(dirname "$E"):ro" -e HF_HOME="$QW/hf" -e HOME="$QW/home" \
  -e TMPDIR="$QW/tmp" -e E="$E" nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
fit() { echo "=== ${ENVS:-} fit $*"; env ${ENVS:-} $E fit "$@" 2>&1; echo "rc=$?"; }
G=ibm-granite/granite-4.2-3b; M=openbmb/MiniCPM5-2B
fit $G --context 131072
fit $G --context 131072 --users 2
ENVS=GLYD_KV=lossless fit $G --context 131072
ENVS=GLYD_KV=lossless fit $G --context 131072 --users 2
fit $G --context 150000
fit $M --context 131072
ENVS=GLYD_KV=lossless fit $M --context 131072
ENVS="GLYD_KV=lossless GLYD_KV12_ALWAYS=1" fit $M --context 131072
fit $M --context 131072 --users 2
ENVS=GLYD_KV=lossless fit $M --context 131072 --users 2
fit ibm-granite/granite-swash-2b --context 65536
fit ibm-granite/granite-swash-3b-a600m --context 65536
fit RecursiveSI/flint --context 65536
' > "$QW/out/fits.txt" 2>&1
tail -n 3 "$QW/out/fits.txt"
