#!/bin/bash
# glyd batch on a small random model (the GPU job's, made by `logitsmodel qwen35 DIR --servable`):
#   1. a file of requests in, its answers out: chat completions, completions and Responses in OUT, each custom_id once; a line the
#      server refuses (400), a route the runner does not take and a streamed line in the errors file; exit status 2 for them;
#   2. a run stopped part way by SIGTERM (it drains, says so and ends with status 1), started again and killed part way (SIGKILL), and
#      started again to the end: each says what an earlier run answered and sends the rest, and OUT then has every custom_id once, none
#      twice and none left out; exit status 0;
#   3. the file of 1. sent with --against to `serve` of the same model: at temperature 0, one request at a time both ways, the same
#      answers as the model loaded by glyd batch itself (each body less its ids and times), and the same lines failed.
#
#   scripts/ci_batch.sh ENGINE MODEL_DIR [PORT]
set -u
E=$1
M=$2
PORT=${3:-8353}
tmp=$(mktemp -d)
fail() {
  echo "ci_batch: $*"
  exit 1
}

python3 -I - "$tmp" << 'PY'
import json, os, sys
d = sys.argv[1]
def write(name, n, extra):
    with open(os.path.join(d, name), "w") as f:
        for i in range(n):
            k = i % 3
            if k == 0:
                url, body = "/v1/chat/completions", {"model": "tiny", "messages": [{"role": "user", "content": f"Line {i}: say a word."}], "max_tokens": 12, "temperature": 0}
            elif k == 1:
                url, body = "/v1/completions", {"model": "tiny", "prompt": f"Line {i}: the", "max_tokens": 12, "temperature": 0}
            else:
                url, body = "/v1/responses", {"model": "tiny", "input": f"Line {i}: one more", "max_output_tokens": 12, "temperature": 0}
            f.write(json.dumps({"custom_id": f"{name}-{i}", "method": "POST", "url": url, "body": body}) + "\n")
        for line in extra:
            f.write(json.dumps(line) + "\n")
write("small", 30, [
    {"custom_id": "bad-param", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [{"role": "user", "content": "x"}], "temperature": -5}},
    {"custom_id": "no-route", "method": "POST", "url": "/v1/images/generations", "body": {"prompt": "x"}},
    {"custom_id": "streamed", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [{"role": "user", "content": "x"}], "stream": True}},
])
write("big", 1500, [])
PY

# every custom_id of IN once in OUT and ERRORS together; OUT's lines 200 and ERRORS' the ones named
check() {
  python3 -I - "$@" << 'PY'
import json, sys
inp, out, err, want_err = sys.argv[1], sys.argv[2], sys.argv[3], set(filter(None, sys.argv[4].split(",")))
ids = [json.loads(l)["custom_id"] for l in open(inp) if l.strip()]
def read(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except FileNotFoundError:
        return []
good, bad = read(out), read(err)
got = [x["custom_id"] for x in good + bad]
assert len(got) == len(set(got)), f"a custom_id written twice: {[i for i in set(got) if got.count(i) > 1][:5]}"
assert set(got) == set(ids), f"left out: {sorted(set(ids) - set(got))[:5]}, not asked: {sorted(set(got) - set(ids))[:5]}"
assert all(x["response"]["status_code"] == 200 and x["error"] is None for x in good), "a line of OUT is not a 200"
assert {x["custom_id"] for x in bad} == want_err, f"failed: {sorted(x['custom_id'] for x in bad)}"
print(f"ci_batch: {out}: {len(good)} answered, {len(bad)} failed, each of {len(ids)} custom_ids once")
PY
}

# 1. a file in, its answers out
"$E" batch "$M" "$tmp/small" "$tmp/a.jsonl" --ctx 4096 --users 1 --in-flight 1 2> "$tmp/a.log"
code=$?
[ "$code" = 2 ] || { cat "$tmp/a.log"; fail "1: exit status $code, where two lines fail (2)"; }
check "$tmp/small" "$tmp/a.jsonl" "$tmp/a.errors.jsonl" bad-param,no-route,streamed || fail "1: the answers"

# 2. a run stopped part way by SIGTERM (it drains: status 1), then one killed part way (SIGKILL), then one to the end
lines() { [ -f "$tmp/b.jsonl" ] && wc -l < "$tmp/b.jsonl" || echo 0; }
stop_at() { # SIGNAL LINES LOG: a run of big, stopped once OUT has LINES lines; its exit status
  "$E" batch "$M" "$tmp/big" "$tmp/b.jsonl" --ctx 4096 --users 4 2> "$tmp/$3" &
  local run=$!
  for _ in $(seq 1 3000); do
    [ "$(lines)" -ge "$2" ] && break
    kill -0 "$run" 2> /dev/null || break
    sleep 0.1
  done
  kill -"$1" "$run" 2> /dev/null
  wait "$run" 2> /dev/null
}
stop_at TERM 40 b1.log
code=$?
first=$(lines)
[ "$code" = 1 ] && [ "$first" -ge 1 ] && [ "$first" -lt 1500 ] || { cat "$tmp/b1.log"; fail "2: SIGTERM: exit status $code with $first of 1500 lines (1, part way)"; }
grep -q "stopped by SIGTERM" "$tmp/b1.log" || { cat "$tmp/b1.log"; fail "2: SIGTERM: the run did not say it stopped"; }
stop_at KILL $((first + 40)) b2.log
second=$(lines)
[ "$second" -gt "$first" ] && [ "$second" -lt 1500 ] || { cat "$tmp/b2.log"; fail "2: SIGKILL: $second of 1500 lines (more than $first, part way)"; }
grep -q "were answered by an earlier run" "$tmp/b2.log" || { cat "$tmp/b2.log"; fail "2: the second run did not go on from the first"; }
echo "ci_batch: stopped by SIGTERM with $first of 1500 lines written, killed with $second"
"$E" batch "$M" "$tmp/big" "$tmp/b.jsonl" --ctx 4096 --users 4 2> "$tmp/b3.log"
code=$?
[ "$code" = 0 ] || { cat "$tmp/b3.log"; head -5 "$tmp/b.errors.jsonl" | cut -c1-600; fail "2: the last run's exit status $code"; }
grep -q "were answered by an earlier run" "$tmp/b3.log" || { cat "$tmp/b3.log"; fail "2: the last run did not go on from the others"; }
check "$tmp/big" "$tmp/b.jsonl" "$tmp/b.errors.jsonl" "" || fail "2: the answers after two stops"

# 3. the same file against serve of the same model
"$E" serve "$M" --port "$PORT" --ctx 4096 --users 1 > "$tmp/serve.log" 2>&1 &
server=$!
for _ in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  kill -0 "$server" 2> /dev/null || { cat "$tmp/serve.log"; fail "3: serve did not start"; }
  sleep 1
done
"$E" batch --against "http://127.0.0.1:$PORT" "$tmp/small" "$tmp/c.jsonl" --in-flight 1 2> "$tmp/c.log"
code=$?
kill "$server" 2> /dev/null
wait "$server" 2> /dev/null
[ "$code" = 2 ] || { cat "$tmp/c.log"; fail "3: exit status $code against serve"; }
check "$tmp/small" "$tmp/c.jsonl" "$tmp/c.errors.jsonl" bad-param,no-route,streamed || fail "3: the answers against serve"
python3 -I - "$tmp/a.jsonl" "$tmp/c.jsonl" << 'PY' || fail "3: the answers differ from the API's"
import json, sys
def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if not (k == "id" or k.endswith("_id") or k.startswith("created") or k.startswith("completed") or k == "system_fingerprint")}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v
a, c = ({json.loads(l)["custom_id"]: strip(json.loads(l)["response"]["body"]) for l in open(p)} for p in sys.argv[1:3])
diff = [k for k in a if a[k] != c.get(k)]
for k in diff[:3]:
    print(k, json.dumps(a[k])[:400], json.dumps(c.get(k))[:400], sep="\n  ")
assert not diff, f"{len(diff)} of {len(a)} answers differ"
print(f"ci_batch: the {len(a)} answers equal the API's (temperature 0, one at a time)")
PY
rm -rf "$tmp"
echo "ci_batch: passed"
