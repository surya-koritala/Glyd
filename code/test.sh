#!/bin/bash
# test.sh PROGRAM [SECONDS]: offline.ts in a container without a network (Linux, with Docker)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
program=$(realpath "$1")
bun=$(realpath "$(command -v "${BUN_PROGRAM:-bun}")")
out=${GLYD_CODE_OUT:-$(mktemp -d)}
mkdir -p "$out"
echo "nameserver 127.0.0.1" > "$out/resolv.conf"
docker run --rm --network none --memory 4g --memory-swap 4g -v "$out/resolv.conf:/etc/resolv.conf:ro" -v "$program:/program:ro" -v "$bun:/bun:ro" -v "$here:/code:ro" \
  -v "$out:/tmp/out" ubuntu:24.04 /bun /code/offline.ts /program "${2:-40}"
