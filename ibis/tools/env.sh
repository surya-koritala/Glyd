# shellcheck shell=bash
# Sourced by the scripts here: finds the glyd program and reads the variables these scripts took before they called glyd, each one said with what it is now.
#   GLYD_BIN=PATH     the glyd program to use (default: glyd on the PATH, then ~/.local/bin/glyd, where Glyd's installer puts it)
# Earlier variables, still read:
#   GLYD_QWEN=DIR     was the folder of Ibis's own engine; now GLYD_BIN=DIR/bin/glyd where that file is there (tools/install.sh --source puts it there)
#   GLYD_CTX=N        is --context N
#   GLYD_USERS=N      is --users N
#   GLYD_GPUS=N       one card: is CUDA_VISIBLE_DEVICES=N. Two cards (0,1): the layers cut over them, which glyd serve does not do for this model yet;
#                     tools/serve.sh starts the earlier server (glyd-engine qwenserve) for that
#   GLYD_HF=DIR       was the folder of links to the model; glyd finds the model in the Hugging Face cache by its name, so it is not read
alias_note() { echo "  $1" >&2; }
if [ -z "${GLYD_BIN:-}" ]; then
  if [ -n "${GLYD_QWEN:-}" ] && [ -x "$GLYD_QWEN/bin/glyd" ]; then
    GLYD_BIN=$GLYD_QWEN/bin/glyd; alias_note "GLYD_QWEN=$GLYD_QWEN is GLYD_BIN=$GLYD_BIN"
  elif command -v glyd > /dev/null 2>&1; then GLYD_BIN=$(command -v glyd)
  elif [ -x "${XDG_BIN_HOME:-$HOME/.local/bin}/glyd" ]; then GLYD_BIN=${XDG_BIN_HOME:-$HOME/.local/bin}/glyd
  else GLYD_BIN=
  fi
fi
[ -z "${GLYD_HF:-}" ] || alias_note "GLYD_HF=$GLYD_HF is not read: glyd finds the model in the Hugging Face cache (HF_HUB_CACHE) by its name"
need_glyd() {
  [ -n "$GLYD_BIN" ] && [ -x "$GLYD_BIN" ] || { echo "glyd is not installed: run tools/install.sh (or set GLYD_BIN to the glyd program)" >&2; exit 1; }
}
# Whether this glyd runs the model by its name with its modes (a release after 0.36.2): an earlier one says the mode is no level.
knows_modes() {
  local out; out=$("$GLYD_BIN" supports "$MODEL:fast" 2>&1 || true)
  case $out in *"is not a level"* | *"no such model name"*) return 1;; esac
}
need_modes() {
  need_glyd
  knows_modes || { echo "$("$GLYD_BIN" --version 2> /dev/null | head -1) does not run $MODEL by its name yet: install a later Glyd (tools/install.sh), or build this checkout (tools/install.sh --source)" >&2; exit 1; }
}
# The model's name for glyd, with the mode as its tag: precise (the default), best or fast.
MODEL=qwen3.8-flash-next
