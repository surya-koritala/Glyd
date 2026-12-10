#!/bin/bash
# glyd-engine fit of each model on this machine's card (the Hub read for the files' headers; nothing downloaded), in the GPU job's image under the GPU queue.
# usage: fit.sh MODEL... > fit.txt
W=${W:-/data/glyd-scratch/refcmp}
for m in "$@"; do
  echo "== fit $m"
  $HOME/bin/gpu-run refcmp -- docker run --rm --gpus all --network host -v /data/glyd-scratch:/data/glyd-scratch -e HOME=$W/home -e HF_HUB_CACHE=$W/hub \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 /data/glyd-scratch/v842/bin/glyd-engine fit "$m" 2>&1 | grep -v '^$' | tail -n 25
done
