#!/bin/bash
# A second Hub cache ($W/hub2) of the release whose config.json has one key more, `llm_config.num_hidden_layers` (88, the length of the release's
# own `block_configs`); every other file is a link to the downloaded one. The packer of this commit stops on the release's config without the key.
set -euo pipefail
W=${W:?the work directory of this record on the machine}
R=models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16
REV=e09a4cedb1787db1760375ee5539f222cae0c672
mkdir -p $W/hub2/$R/snapshots/$REV $W/hub2/$R/refs
cp $W/hub/$R/refs/* $W/hub2/$R/refs/
for f in $W/hub/$R/snapshots/$REV/*; do ln -s /hub/$R/blobs/$(basename $(readlink $f)) $W/hub2/$R/snapshots/$REV/$(basename $f); done
rm $W/hub2/$R/snapshots/$REV/config.json
jq '.llm_config.num_hidden_layers = (.llm_config.block_configs | length)' $W/hub/$R/snapshots/$REV/config.json > $W/hub2/$R/snapshots/$REV/config.json
diff <(jq -S . $W/hub/$R/snapshots/$REV/config.json) <(jq -S . $W/hub2/$R/snapshots/$REV/config.json) || true
