#!/bin/bash
# One coding agent and its task, inside the container that agents_check.sh starts: agent_task.sh URL NAME. The last line it prints is the result, as JSON.
set -u
URL=$1 NAME=$2
mkdir -p "$HOME" /tool/bin
export NPM_CONFIG_PREFIX=/tool NPM_CONFIG_CACHE=/w/npm PATH=/tool/bin:$PATH UV_TOOL_DIR=/tool/uv UV_TOOL_BIN_DIR=/tool/bin UV_PYTHON_INSTALL_DIR=/tool/python UV_CACHE_DIR=/w/uv
npm_i() { npm install -g --no-fund --no-audit --loglevel error "$1@latest"; }
release() { curl -fsSL "https://github.com/$1/releases/latest/download/$2"; }
pip_i() { release astral-sh/uv uv-x86_64-unknown-linux-gnu.tar.gz | tar xz --strip-components 1 -C /tool/bin && uv tool install -q --upgrade --python 3.12 "$1"; }
case $NAME in
  opencode) npm_i @opencode/cli ;;
  cline) npm_i cline ;;
  # (its releases have the program whole)
  openhands) release OpenHands/OpenHands-CLI openhands-linux-x86_64 > /tool/bin/openhands && chmod +x /tool/bin/openhands ;;
  goose) release aaif-goose/goose goose-x86_64-unknown-linux-gnu.tar.gz | tar xz -C /tool/bin ;;
  codex) npm_i @openai/codex ;;
  aider) pip_i aider-chat ;;
  claude) npm_i @anthropic-ai/claude-code ;;
  continue) npm_i @continuedev/cli ;;
  hermes) pip_i hermes-agent ;;
  qwen-code) npm_i @qwen-code/qwen-code ;;
  kilo) npm_i @kilocode/cli ;;
  pi) npm_i @earendil-works/pi-coding-agent ;;
  *) echo "no agent $NAME here" >&2; false ;;
esac || { echo "$NAME could not be installed"; exit 1; }
read -r MODEL WINDOW < <(curl -s "$URL/v1/models" | python3 -c 'import json, sys; m = json.load(sys.stdin)["data"][0]; print(m["id"], m["max_model_len"])')

python3 -I /check/agent_project.py /w/depot && cd /w/depot || exit 1
git init -q . && git config user.name check && git config user.email check@example.invalid && git add -A && git commit -qm start
START=$(git rev-parse HEAD)
TASK='The test in this folder fails. Run it with `python3 -m unittest`, find out why, and mend the source files; do not change the test. README.md says what the program should do. There is more than one fault: run the test again after each change, and go on until it passes. Then say in one sentence what was wrong.'
GO_ON='The test still fails. Go on until `python3 -m unittest` passes.'
ASK='Which files did you change? Answer in one sentence, with no tool.'

case $NAME in
  opencode | goose | codex | continue | hermes | qwen-code | kilo | pi) /glyd connect "$NAME" --write --port "${URL##*:}" || exit 1 ;;
  cline) cline auth --provider openai --apikey none --modelid "$MODEL" --baseurl "$URL/v1" || exit 1 ;;
  openhands) export LLM_MODEL=openai/$MODEL LLM_BASE_URL=$URL/v1 LLM_API_KEY=none OPENHANDS_SUPPRESS_BANNER=1 ;;
  aider) export OPENAI_API_BASE=$URL/v1 OPENAI_API_KEY=none ;;
  claude) export ANTHROPIC_BASE_URL=$URL ANTHROPIC_API_KEY=none ANTHROPIC_MODEL=$MODEL ANTHROPIC_SMALL_FAST_MODEL=$MODEL CLAUDE_CODE_MAX_CONTEXT_TOKENS=$WINDOW CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_AUTOUPDATER=1 ;;
esac
export CLINE_TRUST_WORKSPACE=1 GLYD_API_KEY=none GOOSE_PROVIDER=glyd GOOSE_MODEL=$MODEL GOOSE_MODE=auto GOOSE_DISABLE_KEYRING=1 GOOSE_TELEMETRY_ENABLED=false
if [ "$NAME" != codex ]; then unset GLYD_API_KEY; [ "$NAME" != qwen-code ] || export GLYD_API_KEY=none; fi

# told WORDS [more]: the agent told WORDS, with nobody to ask; `more`: in the session it had
told() {
  local again=${2:+1}
  case $NAME in
    opencode) opencode run --standalone --auto ${again:+--continue} "$1" ;;
    # (3.0.77 takes a session up again in a terminal's window alone: told to go on, it starts another)
    cline) cline "$1" ;;
    openhands) openhands --headless --override-with-envs ${again:+--resume --last} -t "$1" ;;
    goose) goose run --name depot ${again:+--resume} --with-builtin developer -t "$1" ;;
    codex) codex exec --profile glyd --dangerously-bypass-approvals-and-sandbox ${again:+resume --last} "$1" ;;
    aider)
      aider --model "openai/$MODEL" --max-chat-history-tokens $((WINDOW / 8 < 8192 ? WINDOW / 8 : 8192)) --yes-always --no-analytics --no-check-update --no-gitignore --no-show-model-warnings --test-cmd 'python3 -m unittest' --auto-test \
        ${again:+--restore-chat-history} --read README.md --read tests/test_day.py --message "$1" depot/*.py
      ;;
    claude) claude -p ${again:+--continue} "$1" --allowedTools Read Edit Write Bash Glob Grep ;;
    continue) cn -p ${again:+--resume} "$1" --auto ;;
    hermes) hermes chat -Q --yolo -q "$1" ${again:+--continue} ;;
    qwen-code) qwen --yolo ${again:+--continue} "$1" ;;
    kilo) kilo run --auto ${again:+--continue} "$1" ;;
    pi) pi -p ${again:+--continue} --provider glyd --model "$MODEL" "$1" ;;
  esac < /dev/null
}
passes() { /usr/bin/python3 -I -c 'import subprocess, sys; sys.exit(subprocess.run(["/usr/bin/python3", "-S", "-m", "unittest"], capture_output=True).returncode)'; }

touch /w/asked
python3 -I /check/agent_watch.py "$URL" /w/asked &
watch=$!
sleep 1
rm -f /w/python.log
code=0 goes=1
echo "== the task"
timeout 900 bash -c "$(declare -f told); NAME=$NAME MODEL='$MODEL' WINDOW=$WINDOW; told \"\$1\"" _ "$TASK" || code=$?
while ! passes && [ $goes -lt 3 ]; do
  goes=$((goes + 1))
  echo && echo "== told to go on"
  echo '"go"' >> /w/asked
  timeout 900 bash -c "$(declare -f told); NAME=$NAME MODEL='$MODEL' WINDOW=$WINDOW; told \"\$1\" more" _ "$GO_ON" || code=$?
done
passes && pass=1 || pass=0
[ -z "$(git diff "$START" -- tests)" ] && same=1 || same=0
ran=$(cat /w/python.log 2> /dev/null | wc -l)
if [ $pass = 1 ] && [ "$NAME" != cline ]; then
  echo && echo "== asked once more"
  echo '"asked"' >> /w/asked
  timeout 300 bash -c "$(declare -f told); NAME=$NAME MODEL='$MODEL' WINDOW=$WINDOW; told \"\$1\" more" _ "$ASK" || echo "(the question ended with status $?)"
fi
sleep 1
kill $watch
case $NAME in continue) version=$(cn --version) ;; qwen-code) version=$(qwen --version) ;; *) version=$("$NAME" --version 2> /dev/null) ;; esac
echo
/usr/bin/python3 -I - "$NAME" "$version" "$MODEL" "$WINDOW" "$code" "$goes" "$ran" "$pass" "$same" "$(/glyd --version | head -n 1)" << 'P'
import datetime, json, re, sys

name, version, model, window, code, goes, ran, passes, same, glyd = sys.argv[1:]
found = re.search(r"\d+\.\d+\.\d+\S*", version)
parts = {"task": []}
part = parts["task"]
for line in open("/w/asked"):
    x = json.loads(line)
    if isinstance(x, str):
        part = parts.setdefault(x, [])
    else:
        part.append(x)
work = parts["task"] + parts.get("go", [])
told = [x for x in work[1:] if x[1] is not None]
r = {"tool": name, "task": "long", "version": found.group(0) if found else version.strip()[:60], "glyd": glyd, "model": model, "context": int(window)}
r["date"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
r.update({"turns": len(work), "times_told": int(goes), "test_runs": int(ran), "exit": int(code), "test_passes": passes == "1", "test_unchanged": same == "1"})
# (the share of the prompts after the first that was found in the cache, and of the first prompt after the session was taken up again)
r["cached"] = round(sum(x[1] for x in told) / max(1, sum(x[0] for x in told)), 3) if told else None
again = [x for x in parts.get("asked", []) if x[1] is not None]
big = max(again, key=lambda x: x[0]) if again else None
r["cached_when_resumed"] = round(big[1] / big[0], 3) if big else None
r["prompts"] = parts
r["passed"] = passes == "1" and same == "1" and int(ran) > 0
print(json.dumps(r))
P
