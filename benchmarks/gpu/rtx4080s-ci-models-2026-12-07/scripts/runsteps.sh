#!/bin/bash
# In the container: every step of DIR (extract.py's output) in order, as Actions runs a `run:` step (bash -e, or -eo pipefail where the job says shell: bash), in the checkout's directory; stops at the first failure.
DIR=$1
cd /w/src
export PATH=/w/cargo/bin:$PATH
for n in $(ls $DIR/*.sh | sort); do
  b=${n%.sh}
  echo "##[group]$(cat $b.name)"
  if [ "$(cat $b.shell)" = pipefail ]; then bash --noprofile --norc -eo pipefail $n; else bash -e $n; fi
  rc=$?
  echo "##[endgroup] exit $rc"
  [ $rc = 0 ] || { echo "STEP FAILED: $(cat $b.name)"; exit $rc; }
  # (what a step appended to $GITHUB_ENV is in the next step's environment)
  [ -f "$GITHUB_ENV" ] && while IFS= read -r l; do [ -n "$l" ] && export "$l"; done < "$GITHUB_ENV"
done
echo ALL-STEPS-OK
