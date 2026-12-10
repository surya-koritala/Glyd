#!/bin/bash
# Every start's log (run-*.log: its times, the card's and the computer's memory, the containers beside it, the client's results), one after
# another, the work directory's own path cut from the lines.
# usage: runlog.sh > runs.log
set -uo pipefail
W=${W:?the work directory}
for f in $(ls $W/out/run-*.log | grep -v driver | sort); do
  echo "### $(basename $f .log)"
  grep -vE '^(Loading weights|Fetching)|it/s]' $f | sed -e "s#$W/##g" | cut -c1-300
done
