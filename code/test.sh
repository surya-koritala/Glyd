#!/bin/bash
# test.sh PROGRAM [SECONDS]: offline.ts, on Linux in a container without a network (with Docker), on a Mac and on Windows on the computer itself (calls.ts;
# Windows' firewall and its log want an administrator, and keep the two rules it adds: for a build machine, not for your own)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bun=${BUN_PROGRAM:-bun}
out=${GLYD_CODE_OUT:-$(mktemp -d)}
mkdir -p "$out"
if [ "$(uname)" != Linux ]; then
  GLYD_CODE_OUT=$out exec "$bun" "$here/offline.ts" "$1" "${2:-40}"
fi
program=$(realpath "$1")
bun=$(realpath "$(command -v "$bun")")
echo "nameserver 127.0.0.1" > "$out/resolv.conf"
# (the device, the right to set a route and the setting: packets.ts takes every call out, so that it is seen)
docker run --rm --network none --device /dev/net/tun --cap-add NET_ADMIN --sysctl net.ipv6.conf.default.disable_ipv6=0 --sysctl net.ipv6.conf.all.disable_ipv6=0 --memory 4g --memory-swap 4g \
  -v "$out/resolv.conf:/etc/resolv.conf:ro" -v "$program:/program:ro" -v "$bun:/bun:ro" -v "$here:/code:ro" \
  -v "$out:/tmp/out" ubuntu:24.04 /bun /code/offline.ts /program "${2:-40}"
