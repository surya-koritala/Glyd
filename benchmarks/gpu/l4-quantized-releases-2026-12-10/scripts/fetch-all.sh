#!/bin/bash
# The bf16 releases the quantized ones are compared with, fetched by Glyd's own downloader outside the GPU lock (no card touched).
# usage: fetch-all.sh REPO...
W=${W:?the work directory}
for r in "$@"; do
  docker run --rm --name qg-fetch -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine fetch $r 2>&1 | tail -2
done
echo fetch-all-done
