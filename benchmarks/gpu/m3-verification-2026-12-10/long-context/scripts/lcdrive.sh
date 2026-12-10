#!/bin/bash
# The long-context runs in turn, each one server start and its requests, each its own locked run (lc.sh).
# usage: lcdrive.sh [RUN ...]   (default: all of them, in this order). QW: the work directory, with scripts/needle.py (the needle test of
# benchmarks/gpu/rtx4080s-long-context-2026-12-07) and scripts/kvneedle.py.
set -uo pipefail
QW=${QW:-$PWD}; export QW
S=$QW/scripts
G=ibm-granite/granite-4.2-3b
M=openbmb/MiniCPM5-2B
# (the needle test: a fact at 2% and at 50% of a prompt of about 100,000 tokens, at 2% of one of about 127,000, and a prompt longer than the context.
# needle.py sizes the prompt from a first count and lands about 3% over what it is asked for on these tokenizers: 127,000 asked made 131,037 tokens,
# which with room for the reply is past 131,072 and was refused: a-granite, a-minicpm and b-minicpm ran with 127,000 in the line below, and the
# -longest runs ask for 122,000.)
needles='o=$QW/out/$RUN-needle.jsonl
  for d in 0.02 0.5; do python3 -I $QW/scripts/needle.py --url $URL --tokens 100000 --depth $d --max-tokens 600 | tee -a $o; done
  python3 -I $QW/scripts/needle.py --url $URL --tokens 122000 --depth 0.02 --max-tokens 600 | tee -a $o
  python3 -I $QW/scripts/needle.py --url $URL --tokens 140000 --depth 0.02 | tee -a $o'
# (two users at once, each its own prompt of about 100,000 tokens and its own fact: both sequences in the pages together)
pair='o=$QW/out/$RUN-pair.jsonl
  python3 -I $QW/scripts/needle.py --url $URL --tokens 100000 --depth 0.1 --seed 11 --max-tokens 600 >> $o &
  python3 -I $QW/scripts/needle.py --url $URL --tokens 100000 --depth 0.9 --seed 12 --max-tokens 600 >> $o
  wait; cat $o'
# (the longest alone: for the runs that asked for 127,000 first)
longest='python3 -I $QW/scripts/needle.py --url $URL --tokens 122000 --depth 0.02 --max-tokens 600 | tee -a $QW/out/$RUN-needle.jsonl'
host='python3 -I $QW/scripts/kvneedle.py --url $URL --needle $QW/scripts/needle.py --tokens 100000 --max-tokens 400 | tee $QW/out/$RUN-kv.jsonl'
one() {
  local run=$1; shift
  RUN=$run CLIENT="$CLIENT" SENV="${SENV:-}" bash "$S/lc.sh" "$run" "$@"
}
for run in ${@:-a-granite a-minicpm b-minicpm c-granite-on c-granite-off a-granite-longest a-minicpm-longest b-minicpm-longest}; do
  export RUN=$run
  case $run in
    # (a) past 40,960 tokens: Granite 4.2 3B (a family of described layers on the plain dense kind's lowering) and MiniCPM5-2B (the plain dense row)
    a-granite) CLIENT=$needles one $run $G --context 131072 --users 1 ;;
    a-minicpm) CLIENT=$needles one $run $M --context 131072 --users 1 ;;
    a-granite-longest) CLIENT=$longest one $run $G --context 131072 --users 1 ;;
    a-minicpm-longest) CLIENT=$longest one $run $M --context 131072 --users 1 ;;
    b-minicpm-longest) SENV=GLYD_KV=lossless CLIENT=$longest one $run $M --context 131072 --users 2 ;;
    # (b) the 12-bit pages, asked for: two users, where the plan takes them
    b-minicpm) SENV=GLYD_KV=lossless CLIENT="$needles
      $pair" one $run $M --context 131072 --users 2 ;;
    # (c) the host tier on (12 GiB) and off: one user, so that a second conversation of 100,000 tokens takes the first one's pages
    c-granite-on) CLIENT=$host one $run $G --context 131072 --users 1 --kv-host-memory 12 ;;
    c-granite-off) CLIENT=$host one $run $G --context 131072 --users 1 --kv-host-memory 0 ;;
  esac
done
echo LCDRIVE-DONE
