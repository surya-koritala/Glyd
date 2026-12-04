#!/bin/bash
# The record's runs in order: `fit`, then each level started twice (penguin is the model's name with no level).
set -uo pipefail
W=${W:-$HOME/glyd-scratch/ocr2rec}
M=baidu/Unlimited-OCR-2
bash $W/fit.sh $M $M:kestrel $M:linnet $M:wren > $W/out/fit.txt 2>&1
bash $W/session.sh penguin-1 $M
bash $W/session.sh penguin-2 $M
for lv in kestrel linnet wren; do
  bash $W/session.sh $lv-1 $M:$lv
  bash $W/session.sh $lv-2 $M:$lv
done
echo all-done > $W/out/all.done
