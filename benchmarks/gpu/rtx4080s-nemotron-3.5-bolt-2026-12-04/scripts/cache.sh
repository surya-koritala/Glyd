#!/bin/bash
# The expert cache's counters of /stats snapshots, summed over the layers of experts, a line a snapshot: calls, experts read, of them found in a place on
# the GPU (hits), copied in from the computer's memory (copies), computed on the CPU (host), the GiB copied, the milliseconds copying, waiting and
# planning, and the scheduler's steps and milliseconds decoding and in prompts.
# usage: cache.sh STATS.json...
set -euo pipefail
echo -e "snapshot\tlayers\tcalls\treads\thits\thit_share\tcopies\thost\thost_pairs\tskipped\tcopied_gib\tcopy_ms\twait_ms\tplan_ms\tsteps\tdecode_ms\tprefill_ms\tprompt_tokens"
for f in "$@"; do
  jq -r --arg f "$(basename $f .json)" 'def s(k): [.experts[][k]] | add;
    [$f, (.experts|length), s("calls"), s("reads"), s("hits"), (if s("reads") > 0 then (s("hits") / s("reads") * 1000 | round / 1000) else "-" end), s("copies"), s("host"), s("host_pairs"), s("skipped"),
     (s("copy_bytes") / 1073741824 * 10 | round / 10), (s("copy_ms") | round), (s("wait_ms") | round), (s("plan_ms") | round), .steps, .decode_ms, .prefill_ms, .prompt_tokens] | @tsv' "$f"
done
