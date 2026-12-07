#!/usr/bin/env bash
# The model from Hugging Face (no account needed), glyd/Qwen3.8-Flash-Next-hummingbird: glyd pull qwen3.8-flash-next:MODE. It fetches model/ (Qwen's
# tokenizer and configs, and the weights outside the experts, 37 GB) and the experts for one mode: precise-v2/ (45 GB, the default), with --fast fast/
# (31 GB), with --best best-v2/ (53 GB). The files go to the Hugging Face cache (~/.cache/huggingface, or $HF_HUB_CACHE), which other tools share, and
# glyd finds them there by the model's name. It resumes if it stops; what is there already is not downloaded again.
#   tools/download.sh [--fast | --best]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/env.sh"; need_modes
MODE=precise; case "${1:-}" in --fast) MODE=fast; shift;; --best) MODE=best; shift;; esac
[ -z "${1:-}" ] || alias_note "the folder $1 is not used: the model is kept in the Hugging Face cache, where glyd finds it by its name"
exec "$GLYD_BIN" pull "$MODEL:$MODE"
