#!/bin/bash
# On the release's own files (the snapshot as downloaded): the layer check of the family at the settings the Unlimited-OCR-2 record ran it with, and
# nhtoy through the expert cache (toy.txt "4 12 4": the 4-bit level, packed in memory as it loads).
set -uo pipefail
W=${W:?the work directory of this record on the machine}
SNAP=/hub/models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/snapshots/e09a4cedb1787db1760375ee5539f222cae0c672
MEM=24g LIMIT=900 bash $W/s/run.sh kindcheck-release kindcheck nemotron-puzzle --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
MEM=50g LIMIT=1500 bash $W/s/run.sh nhtoy-release-cache nhtoy $SNAP /w/io --expert-cache auto
echo done > $W/out/tools-release.done
