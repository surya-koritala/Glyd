#!/bin/bash
# What each reference reads of the release's config (no GPU; each reference's own config class, no code of the repository):
# Dory: vLLM 0.35.0's config of the release (initializer_range and n_recurrent_loops, where the readers' defaults differ); Nanbeige: SGLang's.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
D=/w/$(ls -d hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/*)
NB=/w/$(ls -d hub/models--Nanbeige--Nanbeige4.2-3B/snapshots/*)
docker run --rm --name refs-conf -v $W:/w -e HF_HUB_OFFLINE=1 -e HOME=/w/refhome --entrypoint python3 ${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0-x86_64} -c '
import sys, vllm
from vllm.transformers_utils.config import get_config
c = get_config(sys.argv[1], trust_remote_code=False)
print("vLLM", vllm.__version__, type(c).__module__ + "." + type(c).__name__)
for k in ("initializer_range", "n_recurrent_loops", "ngpt_alpha_init", "recurrent_kv_cache_mode", "n_input_layers", "n_recurrent_layers", "n_output_layers", "sliding_window", "attention_output_gate_logit_scale_init"):
    print(" ", k, getattr(c, k))
' $D 2>&1 | grep -v -i warn
docker run --rm --name refs-conf -v $W:/w -e HF_HUB_OFFLINE=1 -e HOME=/w/refhome ${SGLANG_IMAGE:-lmsysorg/sglang:v1.0.0-runtime} python3 -c '
import sys, sglang
from sglang.srt.configs.nanbeige import NanbeigeConfig
c = NanbeigeConfig.from_pretrained(sys.argv[1])
print("SGLang", sglang.__version__, type(c).__module__ + "." + type(c).__name__)
for k in ("num_loops", "num_hidden_layers", "skip_loop_final_norm", "rope_theta", "rms_norm_eps", "tie_word_embeddings"):
    print(" ", k, getattr(c, k, None))
' $NB 2>&1 | grep -v -i warn
