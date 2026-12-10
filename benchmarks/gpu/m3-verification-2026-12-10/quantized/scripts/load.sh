#!/bin/bash
# What each start said about the release (from the servers' logs in $W/out): Glyd's lines on the checkpoint, its decoding and its plan; the
# reference's kernels a layer (vLLM's "Backends selected" table and its warnings on FP4 and on activations), SGLang's load line, and for a
# start that did not come up, the error it ended with. Each start's times and memory are in its run-*.log.
# The work directory's own path is cut from the lines (paths are given from it: hub/models--ORG--NAME/snapshots/REV); run it where the
# servers ran, with W the path they were given (or LOGW: the path the servers were given, where the logs are read elsewhere).
# usage: load.sh > load.txt
set -uo pipefail
W=${W:?the work directory}; D=$W/out
L=${LOGW:-$W}
clean() { sed -e "s#$L/##g" "$1"; }
for f in $(ls $D/serve-*.log | sort); do
  t=$(basename $f .log); t=${t#serve-}
  echo "== $t ($(grep -E 'seconds from|did not come up' $D/run-$t.log 2> /dev/null | sed 's/seconds from the start of the container to the first answer of \/v1\/models/ready after (s)/' | tr '\n' ' '))"
  case $t in
    *-glyd) clean $f | grep -E '^glyd: |about .* GiB on the GPU|^Ready in' | cut -c1-330 ;;
    *-vllm-*) grep -E 'Backends selected|  linear  |  attn  |does not have native support|activations as unquantized|Upcasting|Using scheme: .* for .*layers\.0\.self_attn\.(q|qkv)_proj' <(clean $f) | sed -E 's/^\([A-Za-z]+ pid=[0-9]+\) //; s/ \[[^]]*\.py:[0-9]+\]//' | cut -c1-260 ;;
    *-sgl-*) clean $f | grep -E 'Load weight end|bitsandbytes  |not fully optimized' | cut -c1-260 ;;
  esac
  { [ ! -e $D/run-$t.log ] || grep -q 'did not come up' $D/run-$t.log; } && grep -E '^[A-Za-z_.]*(Error|Exception|OutOfResources)|Value error|must be|assert out_dtype|trust_remote_code=True' <(clean $f) | grep -v 'Engine core initialization failed' | tail -n 3 | cut -c1-330
  echo
done
