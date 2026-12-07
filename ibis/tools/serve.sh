#!/usr/bin/env bash
# The chat page and the API (OpenAI and Anthropic) on http://127.0.0.1:PORT (default 8080): glyd serve qwen3.8-flash-next:MODE, with this folder's chat page.
#   tools/serve.sh [--fast | --best] [PORT]   precise mode by default; --fast or --best serves those experts (downloaded on the first start)
#   GLYD_CTX=65536 tools/serve.sh         the context in tokens (default 32768, up to 262144): glyd's --context
#   GLYD_USERS=2 tools/serve.sh           requests answered at once (default 4, 1 to 64: as many as the card holds): glyd's --users
#   GLYD_GPUS=1 tools/serve.sh            the second card alone (default: the one with the most free memory): CUDA_VISIBLE_DEVICES
#   GLYD_GPUS=0,1 tools/serve.sh          cut the layers over two cards: the earlier server (glyd-engine qwenserve), which glyd serve does not replace for this yet
# It loads by its plan, printed first (Plan: ...): a context or users the card does not hold are refused in words, with what fits.
# Thinking is off unless a request asks for it, and a request that names no temperature gets 0.5 with min-p 0.1 (the model's own 1.0 ended long answers early).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"; need_modes
MODE=precise; case "${1:-}" in --fast) MODE=fast; shift;; --best) MODE=best; shift;; esac
PORT=${1:-8080}
CTX=${GLYD_CTX:-32768}; USERS=${GLYD_USERS:-4}
[ -z "${GLYD_CTX:-}" ] || alias_note "GLYD_CTX=$GLYD_CTX is --context $GLYD_CTX"
[ -z "${GLYD_USERS:-}" ] || alias_note "GLYD_USERS=$GLYD_USERS is --users $GLYD_USERS"
case "${GLYD_GPUS:-}" in
  '') ;;
  *,*)
    # (two cards: the earlier server, from the folders the earlier download made; see ../README.md, "Two cards")
    alias_note "GLYD_GPUS=$GLYD_GPUS is glyd-engine qwenserve --gpus $GLYD_GPUS (glyd serve does not cut this model over two cards yet)"
    ENGINE=$(dirname "$GLYD_BIN")/glyd-engine; DIR=${GLYD_HF:-${GLYD_QWEN:-$HOME/.glyd-qwen-3.8-flash}/hf}
    case $MODE in fast) PACK=$DIR/fast; F=;; best) PACK=$DIR/best; F="--no-side --layout i6 --hi i6";; *) PACK=$DIR/precise; F="--precise --layout i6 --hi i6";; esac
    [ "$MODE" != fast ] && [ -e "$PACK-v2" ] && PACK=$PACK-v2
    [ -x "$ENGINE" ] && [ -e "$PACK" ] || { echo "two cards need glyd-engine beside glyd ($ENGINE) and the model's folders in $DIR (glyd-engine qwenget glyd/Qwen3.8-Flash-Next-hummingbird $DIR)" >&2; exit 1; }
    # shellcheck disable=SC2086
    exec "$ENGINE" qwenserve "$DIR/model" "$PACK" $F --ctx "$CTX" --port "$PORT" --page "$HERE" --users "$USERS" --gpus "$GLYD_GPUS";;
  *) alias_note "GLYD_GPUS=$GLYD_GPUS is CUDA_VISIBLE_DEVICES=$GLYD_GPUS"; export CUDA_VISIBLE_DEVICES=$GLYD_GPUS;;
esac
exec "$GLYD_BIN" serve "$MODEL:$MODE" --port "$PORT" --context "$CTX" --users "$USERS" --page "$HERE" --no-think --temperature 0.5 --min-p 0.1
