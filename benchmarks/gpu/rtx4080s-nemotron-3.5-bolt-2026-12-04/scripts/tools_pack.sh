#!/bin/bash
# The Nemotron developer tools of the GPU job on a pack of the release (the directory `prepare` wrote): nhtoy through the expert cache, nhtoy with
# every expert on the GPU, nhoffload. toy.txt is "4 12 4" and ids.txt the numbers 1 to 12, as the GPU job writes them for its random models.
# usage: tools_pack.sh LEVEL PACK_DIR_IN_CONTAINER
set -uo pipefail
W=${W:?the work directory of this record on the machine}
mkdir -p $W/io && echo "4 12 4" > $W/io/toy.txt && seq 1 12 > $W/io/ids.txt
LIMIT=1500 bash $W/s/run.sh nhtoy-$1-cache nhtoy $2 /w/io --expert-cache auto
LIMIT=900 bash $W/s/run.sh nhtoy-$1 nhtoy $2 /w/io
LIMIT=1500 bash $W/s/run.sh nhoffload-$1 nhoffload $2 /w/io --slots 3,8,14
echo done > $W/out/tools-$1.done
