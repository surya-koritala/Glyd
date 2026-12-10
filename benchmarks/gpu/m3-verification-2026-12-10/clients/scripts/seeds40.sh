#!/bin/bash
# The forced-call checks of tests/clients/tiny_check.py at seeds 1 to 40, against the GPU job's random model made and served as the job does
# (`logitsmodel qwen35 DIR --servable`: Qwen3.8's layout, a character-level tokenizer, its chat template; `serve DIR --ctx 4096`, penguin).
# Four seeds at a time against the one server; one line a seed: each forced check's PASS or FAIL. Each check validates the call against the
# tool's whole schema, `required` included.
set -uo pipefail
V=${V:?the work directory}
export V
[ -d "$V/tiny-qwen" ] || docker run --rm -v "$V:$V" nvidia/cuda:13.0.3-devel-ubuntu24.04 "$V/bin/glyd-engine" logitsmodel qwen35 "$V/tiny-qwen" --servable > /dev/null
MODEL=$V/tiny-qwen ARGS="--ctx 4096" TAG=tiny bash "$V/w/session.sh" 'seq 1 40 | xargs -P 4 -n 1 bash "$V/w/one_seed.sh" | sort -k2 -n'
