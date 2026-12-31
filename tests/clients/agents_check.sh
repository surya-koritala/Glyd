#!/bin/bash
# Coding agents against one running server, all with the same task: a small project of eight files whose test stops at the first of seven faults, each behind the last, and at
# a function that is not written yet (agent_project.py). The agent runs the test, finds out why it fails, mends the source and goes on until it passes. Each agent is its newest
# release, in a container, a home folder and a copy of the project of its own, set up as a person sets it up: with the file `glyd connect TOOL --write` makes, else with the lines
# that `glyd connect TOOL` prints. Where the test still fails when the agent stops, it is told to go on, in the same session, at most twice; where it passes, the session is taken
# up once more with a question. An agent passes where the test passes afterwards, run by this script; the test is as it was; and the agent ran it itself.
#
#   tests/clients/agents_check.sh http://127.0.0.1:8000 --glyd PATH [--only NAME,NAME] [--out DIR] [--tools DIR] [--network NAME]
#
# Needs docker (the image node:24-trixie) on Linux. --glyd: the program whose `connect` sets the tools up. --tools keeps what is installed for the next run; --network is the
# containers' (the host's, so that they reach a server of this computer). The server: one with no key, with room for an agent, and its cache's finds told:
#   GLYD_ENGINE_CACHED_USAGE=1 glyd serve MODEL --context 65536
# Each agent prints PASS or FAIL and adds a line to OUT/results.jsonl: its version, the model, the requests it made, each prompt's tokens and how many of them the server found in
# its cache; one that did not start has a line too. The guide's table is made from these lines: put the file in a folder of benchmarks/gpu/ with its README.md, then `cargo xtask tool-tables`.
# The exit status is the number of failures. The work is the model's: run it against one that calls tools.
set -u
URL=${1:?usage: agents_check.sh URL --glyd PATH [--only NAMES] [--out DIR] [--tools DIR] [--network NAME]}
URL=${URL%/}
shift
GLYD="" OUT="" ONLY="" TOOLS="" NET=host
while [ $# -gt 0 ]; do
  case $1 in
    --glyd) GLYD=$(realpath "$2"); shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --tools) TOOLS=$2; shift 2 ;;
    --network) NET=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -x "$GLYD" ] || { echo "--glyd PATH: the glyd program" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
mkdir -p "${OUT:=$W/out}" "${TOOLS:=$W/tools}"
OUT=$(realpath "$OUT") TOOLS=$(realpath "$TOOLS")
MODEL=$(curl -s "$URL/v1/models" | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])') || { echo "no server answers at $URL" >&2; exit 2; }
bad=0
for name in opencode cline openhands goose codex aider claude continue hermes qwen-code kilo pi; do
  [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
  mkdir -p "$W/$name" "$TOOLS/$name"
  docker run --rm --init --network "$NET" --memory 8g --user "$(id -u):$(id -g)" -v "$W/$name:/w" -v "$TOOLS/$name:/tool" -v "$HERE:/check:ro" -v "$GLYD:/glyd:ro" \
    -v "$HERE/agent_site.py:/etc/python3.13/sitecustomize.py:ro" -e HOME=/w/home -e DO_NOT_TRACK=1 -e GLYD_NO_UPDATE_CHECK=1 node:24-trixie \
    bash /check/agent_task.sh "$URL" "$name" < /dev/null > "$OUT/$name.log" 2>&1
  result=$(tail -n 1 "$OUT/$name.log" | grep '^{"tool"')
  # (an agent that did not come as far as its line, or could not be installed, has one that says so)
  [ -n "$result" ] || result=$(python3 -I -c 'import datetime, json, sys
name, model, glyd, why = sys.argv[1:]
day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
print(json.dumps({"tool": name, "task": "long", "version": "not known", "glyd": glyd, "model": model, "date": day, "passed": False, "note": why.strip()[-300:]}))' \
    "$name" "$MODEL" "$("$GLYD" --version | head -n 1)" "$(tail -n 3 "$OUT/$name.log")")
  echo "$result" >> "$OUT/results.jsonl"
  if [[ "$result" == *'"passed": true'* ]]; then
    echo "PASS $result"
  else
    echo "FAIL $name: $(tail -n 3 "$OUT/$name.log" | cut -c1-1200)"
    bad=$((bad + 1))
  fi
done
echo "== $bad failed (records in $OUT)"
exit $bad
