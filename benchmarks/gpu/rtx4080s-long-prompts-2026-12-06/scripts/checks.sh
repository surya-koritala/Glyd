#!/bin/bash
# The GPU job's checks that this change touches, with a binary of bin/ on the tree it was built from, under the machine's GPU lock.
# usage: checks.sh BIN SRC NAME [GROUP...]    groups: attn kind logits users host exact (default: all)
# Writes $W/out/checks-NAME.log: each command, its last lines and its exit status; "FAILED" at the end where one did not exit 0.
set -uo pipefail
W=${W:?the work directory on the machine}
B=$1; SRC=$2; NAME=$3; shift 3
GROUPS_ASKED="${*:-attn kind logits users host exact}"
(
  flock -w 3600 9 || { echo "no lock in an hour"; exit 1; }
  docker run --rm --name long-prompts-checks --gpus all --memory=40g --memory-swap=40g -v glyd-ci-cache:/cache:ro -v $W:/w -e HOME=/w/home -e GROUPS_ASKED="$GROUPS_ASKED" \
    -w /w/$SRC nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
      E=/w/bin/'$B'
      bad=0
      run() { echo "\$ $*"; env "$@" > /tmp/one.log 2>&1; rc=$?; tail -n 6 /tmp/one.log | cut -c1-400; echo "exit $rc"; [ $rc = 0 ] || bad=1; }
      for g in $GROUPS_ASKED; do
        case $g in
          attn) run "$E" attncheck ;;
          kind) run "$E" kindcheck ;;
          logits) run "$E" logitscheck --fixtures glyd-engine/tests/logits ;;
          users) for c in gemma4 qwen35 qwen35-wide dense muse kimi glm glm-dsa glm-dsa-f8; do run "$E" usercheck "$c" --users 4 --level penguin; done ;;
          host) for c in gemma4 qwen35 dense kimi; do run GLYD_ENGINE_PAGES=24 "$E" keepcheck "$c" --kv-host; done
                for c in gemma4 qwen35; do run GLYD_ENGINE_PAGES=24 "$E" keepcheck "$c" --kv-host --kv12; done ;;
          exact) run "$E" roundcheck dense --exact --users 64 --chunk 512 --ctx 2048
                 run "$E" usercheck dense --exact --users 4
                 run "$E" usercheck dense --exact --users 20 --tokens 12
                 run GLYD_ENGINE_PAGES=24 "$E" usercheck dense --exact --users 8
                 for l in kestrel linnet wren; do
                   run "$E" roundcheck dense --exact --users 64 --chunk 512 --ctx 2048 --level "$l"
                   run "$E" usercheck dense --exact --users 4 --level "$l"
                 done
                 for c in muse qwen35 gemma4 kimi glm; do run "$E" usercheck "$c" --exact --refuse; done ;;
        esac
      done
      [ $bad = 0 ] && echo "ALL PASSED" || echo "FAILED"
    ' 2>&1 | grep -v "^$\|NVIDIA\|license\|^==\|CUDA Version\|Container image\|By pulling\|copy of this"
) 9> ${GPU_LOCK:?the lock file} > $W/out/checks-$NAME.log 2>&1
tail -n 1 $W/out/checks-$NAME.log
