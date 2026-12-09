#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# run the built engine in CI's image, as this user, the Hub cache in this directory; GPU given where GPU=1
g=""; [ "${GPU:-0}" = 1 ] && g="--gpus all"
lib=$(ls $W/target/gpu-*/libglyd_gpu_cuda*.so 2>/dev/null | grep -v tmp | head -1)
exec docker run --rm $g --memory=46g --memory-swap=46g --network host --user $(id -u):$(id -g) -v $W:/w -w /w \
  -e HOME=/w/home -e HF_HOME=/w/hf -e GLYD_GPU_LIB=/w/${lib#$W/} ${EXTRA_ENV} \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine "$@"
