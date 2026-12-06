#!/usr/bin/env bash
# How fast it is on this computer: a short chat, then prompts of about 4K, 16K and 32K tokens, against the running server (tools/serve.sh), with
# glyd bench. About 5 minutes; writes bench-report.json (glyd-bench/1: docs/bench.md), then prints one block to paste into an issue.
#   tools/bench.sh [URL]   (default http://127.0.0.1:8080)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"; need_glyd
URL=${1:-http://127.0.0.1:8080}
"$GLYD_BIN" bench "$MODEL" --against "$URL" --loads short:1,4k:1,16k:1,32k:1 --runs 3 --max-tokens 256 --out bench-report.json | tee bench-report.txt
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader 2> /dev/null | head -1 || echo "?"; }
MODE=$(curl -fsS "$URL/v1/glyd/status" 2> /dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("mode", "?"))' 2> /dev/null || echo "?")
echo
echo "---- paste from here ----"
echo '```'
echo "GPU:     $(q name,memory.total)"
echo "Driver:  $(q driver_version)"
echo "PCIe:    now gen $(q pcie.link.gen.current) x$(q pcie.link.width.current), max gen $(q pcie.link.gen.max) x$(q pcie.link.width.max)"
echo "CPU:     $(lscpu 2> /dev/null | sed -n 's/^Model name: *//p' | head -1)"
echo "RAM:     $(free -g | awk '/^Mem:/ {print $2}') GiB"
echo "OS:      $(. /etc/os-release 2> /dev/null && echo "$PRETTY_NAME"), kernel $(uname -r)"
echo "Mode:    $MODE"
echo "Glyd:    $("$GLYD_BIN" --version 2> /dev/null | head -1 || echo "?"), sha256 $(sha256sum "$GLYD_BIN" 2> /dev/null | cut -c1-12)"
echo "Repo:    $(git -C "$HERE" rev-parse --short HEAD 2> /dev/null || echo "?")"
cat bench-report.txt
echo '```'
echo "---- to here ----"
