#!/bin/bash
# The same suite against llama.cpp serving the release's own GGUF file of a quantization at about a level's bits (docs/quality.md, "Comparisons at
# equal bits"): llama-server from llama.cpp's official image on the GPU, `glyd-engine quality --against` measuring it, and its card against Glyd's
# penguin held to the level's bar. One locked run a file.
# usage: llamacpp.sh FILE BITS BAR   (FILE of ibm-granite/granite-4.2-3b-GGUF, e.g. granite-4.2-3b-Q4_K_M.gguf; BITS its bits a weight; BAR the level)
#   QW: the work directory (out/ with Glyd's q-granite-4.2-3b-penguin.json; gguf/ for the file); E: the engine
set -uo pipefail
QW=${QW:-$PWD}
E=${E:?the engine, built from main as the GPU job builds it}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
LCPP=ghcr.io/ggml-org/llama.cpp:full-cuda
file=${1:?FILE}; bits=${2:?BITS}; bar=${3:?BAR}; fmt=$(basename "$file" .gguf | sed 's/.*-//')
mkdir -p "$QW/gguf"
if [ ! -f "$QW/gguf/$file" ]; then
  t0=$(date +%s)
  curl -sfL -o "$QW/gguf/$file" "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/main/$file" || exit 1
  echo "$(date -u +%FT%TZ) download $file: $(($(date +%s) - t0)) s" | tee -a "$QW/out/times.txt"
fi
[ -n "${LOCKED:-}" ] || exec env LOCKED=1 ~/bin/gpu-run quality -- bash "$0" "$@"
PORT=18843
t0=$(date +%s)
# (eight slots of 18,432 tokens each, as the suite's own server has: llama-server divides -c among its slots)
docker run -d --name quality-lcpp --gpus all --network host -v "$QW/gguf:/m:ro" --entrypoint /app/llama-server $LCPP \
  -m "/m/$file" -ngl 999 -c 147456 -np 8 --jinja --host 127.0.0.1 --port $PORT > /dev/null
for i in $(seq 300); do curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 2; done
docker run --rm --network host --user "$(id -u):$(id -g)" -v "$QW:$QW" -v "$(dirname "$E"):$(dirname "$E"):ro" -e HOME="$QW/home" -e TMPDIR="$QW/tmp" $IMG \
  $E quality --against "http://127.0.0.1:$PORT" --engine llama.cpp --bits "$bits" --out "$QW/out/q-llamacpp-$fmt.json" 2> "$QW/out/q-llamacpp-$fmt.err"
rc=$?
docker rm -f quality-lcpp > /dev/null
echo "$(date -u +%FT%TZ) quality llama.cpp $file rc=$rc: $(($(date +%s) - t0)) s" | tee -a "$QW/out/times.txt"
tail -n 4 "$QW/out/q-llamacpp-$fmt.err"
docker run --rm --user "$(id -u):$(id -g)" -v "$QW:$QW" -v "$(dirname "$E"):$(dirname "$E"):ro" $IMG $E quality --card "$QW/out/q-granite-4.2-3b-penguin.json" \
  "$QW/out/q-llamacpp-$fmt.json" --level "$fmt" --bar "$bar" --out "$QW/out/card-llamacpp-$fmt.json" 2>&1 | grep -v "^$\|^==\|CUDA\|NVIDIA\|license\|Container\|WARNING\|Use the\|docs.nvidia" | tee "$QW/out/card-llamacpp-$fmt.txt"
