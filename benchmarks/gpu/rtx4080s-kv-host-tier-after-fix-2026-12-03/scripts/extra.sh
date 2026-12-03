#!/bin/bash
# After the 20 starts: the same prompts with the tier off and on (one seed for both, the server's scheduler trace on for the tier's prices), a start of each
# length with GLYD_ENGINE_CACHED_USAGE=1 (the usage's cached tokens), and the six keepcheck --kv-host runs of the GPU job.
set -uo pipefail
W=$HOME/glyd-scratch/kvcost
for len in 1024 4096; do
  OUTFILE=same-prompts.jsonl $W/kv_run.sh same-off-$len 0 --length $len --repeats 3 --others 4 --other-tokens 4400 --seed 5000
  EXTRA_ENV="-e GLYD_ENGINE_TRACE_SCHED=1" OUTFILE=same-prompts.jsonl $W/kv_run.sh same-on-$len 8 --length $len --repeats 3 --others 4 --other-tokens 4400 --seed 5000
  EXTRA_ENV="-e GLYD_ENGINE_CACHED_USAGE=1" OUTFILE=cached-usage.jsonl $W/kv_run.sh cached-on-$len 8 --length $len --repeats 3 --others 4 --other-tokens 4400 --seed 7000
done
grep -hE "^(length|client|the server|no lock)" $W/out/run-same-*.log $W/out/run-cached-*.log | cut -c1-200
$W/keep.sh glyd-engine-main final
