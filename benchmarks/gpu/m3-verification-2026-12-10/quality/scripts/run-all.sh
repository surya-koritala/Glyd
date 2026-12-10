#!/bin/bash
# Every step of this record's quality runs (each GPU step its own locked run; the second penguin ran between kestrel and linnet). QW: the work directory; E: the engine.
set -uo pipefail
S=$(dirname "$0")
bash "$S/quality.sh" pull
bash "$S/quality.sh" prepare penguin
bash "$S/quality.sh" measure penguin
for lv in kestrel linnet wren; do
  bash "$S/quality.sh" prepare $lv
  bash "$S/quality.sh" measure $lv
done
# (the suite's own floor: penguin measured again)
bash "$S/quality.sh" measure penguin again
bash "$S/quality.sh" cards
# (llama.cpp on the release's own GGUF files: about wren's bits, about kestrel's, and bf16, the two engines at the same weights)
bash "$S/llamacpp.sh" granite-4.2-3b-Q4_K_M.gguf 4.90 wren
bash "$S/llamacpp.sh" granite-4.2-3b-Q6_K.gguf 6.57 kestrel
bash "$S/llamacpp.sh" granite-4.2-3b-bf16.gguf 16 kestrel
python3 -I "$S/summarize.py" "$QW/out" "$QW/record"
