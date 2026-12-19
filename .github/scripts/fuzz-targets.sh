#!/usr/bin/env bash
# The fuzz targets a pull request needs: reads the paths it changes (a line each, on stdin) and prints the targets that read what those files hold, separated by spaces.
# Prints `all` for a change to the fuzz crate, its seeds or the JSON reader every target starts from, and nothing for a path no target reads (ci.yml's `changes` then
# starts no fuzzing; where it does start it, the job `Fuzz targets build` runs all of them when this prints nothing).
# A new target is named in a row below (ci.yml's `Fuzz targets build` fails when one is in none).
#   fuzz-targets.sh              the targets of the paths on stdin
#   fuzz-targets.sh --selftest   a few sets of paths and the targets they must give
set -euo pipefail

targets_of() {
  case "$1" in
    fuzz/fuzz_targets/*.rs) t="${1#fuzz/fuzz_targets/}"; echo "${t%.rs}" ;;
    fuzz/* | xtask/src/fuzz_seed.rs | glyd-gpu/src/json.rs) echo all ;;
    glyd-gpu/src/safetensors.rs) echo "safetensors_header checkpoint_index pack_dir" ;;
    src/safetensors.rs) echo "safetensors_header" ;;
    glyd-engine/src/gguf.rs) echo "gguf" ;;
    glyd-engine/src/server/kvfile.rs | glyd-engine/src/server/kvwire.rs) echo "kv_file" ;;
    glyd-engine/src/server.rs | glyd-engine/src/server/*) echo "http_head chat_request" ;;
    glyd-engine/src/chat.rs) echo "chat_template strftime" ;;
    glyd-engine/src/constrain.rs) echo "constraint gbnf tokenizer chat_request" ;;
    glyd-engine/src/tok.rs) echo "tokenizer" ;;
    glyd-engine/src/tools.rs) echo "tool_calls chat_request" ;;
    glyd-engine/src/audio.rs) echo "wav" ;;
    glyd-engine/src/vision.rs) echo "image_grid" ;;
    glyd-engine/src/weights.rs) echo "config pack_dir" ;;
    glyd-engine/src/plan.rs) echo "config machine" ;;
    glyd-engine/src/glm.rs | glyd-engine/src/kimi.rs | glyd-engine/src/nemotron.rs | glyd-engine/src/qwen35.rs | glyd-engine/src/qwen4x.rs | glyd-engine/src/deepseek_v4.rs) echo "config" ;;
    glyd-engine/src/muse.rs | glyd-engine/src/gemma4.rs) echo "config tool_calls" ;;
    *) ;;
  esac
}

# the union of the targets of the paths on stdin, a word each in the order they are first met; `all` when any path wants all
of_paths() {
  local seen=" " f t
  while IFS= read -r f; do
    for t in $(targets_of "$f"); do
      if [ "$t" = all ]; then echo all; return; fi
      case "$seen" in *" $t "*) ;; *) seen="$seen$t " ;; esac
    done
  done
  seen="${seen# }"
  echo "${seen% }"
}

if [ "${1:-}" = "--selftest" ]; then
  bad=0
  check() { got=$(printf '%s\n' "${@:2}" | of_paths); [ "$got" = "$1" ] || { echo "expected '$1', got '$got' for: ${*:2}"; bad=1; }; }
  check "tokenizer" glyd-engine/src/tok.rs
  check "config machine" glyd-engine/src/plan.rs README.md
  check "config machine pack_dir" glyd-engine/src/plan.rs glyd-engine/src/weights.rs
  check "http_head chat_request" glyd-engine/src/server/mod.rs glyd-engine/src/server.rs
  check "gguf" glyd-engine/src/gguf.rs
  check "wav" glyd-engine/src/audio.rs
  check "kv_file" glyd-engine/src/server/kvfile.rs
  check "kv_file" glyd-engine/src/server/kvwire.rs
  check "image_grid" glyd-engine/src/vision.rs
  check "strftime" fuzz/fuzz_targets/strftime.rs
  check "all" glyd-engine/src/plan.rs fuzz/Cargo.toml
  check "all" glyd-gpu/src/json.rs
  check "" docs/guide/src/16gb.md glyd-engine/src/somewhere_else.rs
  exit "$bad"
fi

of_paths
