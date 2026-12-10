#!/bin/bash
# The prompts as token ids: each prompt of a tok.sh output given as a completion whose prompt is that array, so both engines are fed the same ids.
# usage: mkids.sh RUN.tok.jsonl > prompts-ids.jsonl
set -euo pipefail
jq -c 'select(.ids != null) | {id, kind:"completion", prompt:.ids}' "$1"
