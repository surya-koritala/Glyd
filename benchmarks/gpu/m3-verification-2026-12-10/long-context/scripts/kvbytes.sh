#!/bin/bash
# The KV bytes of MiniCPM5-2B's plan at 131,072 tokens for one and two users, bf16 and 12-bit pages: `fit --json` on the L4 preset (no GPU touched).
# GLYD_KV12_ALWAYS=1, a development build's switch, takes the 12-bit plan wherever one fits, where the plan would keep bf16.
# usage: kvbytes.sh > kvbytes.txt   (E: the engine; HF_HOME and HOME as the runs had them)
set -uo pipefail
E=${E:?the engine}
for u in 1 2; do
  for envs in "GLYD_KV=bf16" "GLYD_KV=lossless" "GLYD_KV=lossless GLYD_KV12_ALWAYS=1"; do
    env $envs $E fit openbmb/MiniCPM5-2B --context 131072 --users $u --machine l4 --json 2> /dev/null | python3 -I -c "
import json, sys
d = json.load(sys.stdin); p = d.get('plan') or d
print('users $u, $envs:', 'kv_format', p['kv_format'], 'kv_bytes', p['kv_bytes'], 'context', p['context'])"
  done
done
