#!/bin/bash
# Deletes what Glyd wrote for the repos given (the decoded copy of a quantized checkpoint and the packs made of it at load), from inside a
# container since the files are root's, and says the disk after. Used between runs to keep the machine's disk free.
# usage: clean.sh REPO...
set -uo pipefail
W=${W:?the work directory}
for r in "$@"; do
  n=models--${r/\//--}
  docker run --rm -v $W:$W alpine sh -c "rm -rf $W/home/.cache/glyd/quantized/$n $W/home/.cache/glyd/engine/$n--* $W/home/.cache/glyd/engine/${r/\//--}-*"
done
df -h $W | tail -1
