#!/bin/bash
# The record's KL tables from the rows the runs wrote (kl.py). usage: tables.sh   (in the work directory)
set -uo pipefail
cd ${W:?the work directory on the machine}
PY="${PYTHON:-python3} -I scripts/kl.py"
O=out; R=record; mkdir -p $R
g() { local T=$1 D=$O/$2; $PY $T tf32@$D:eng@$D tf32@$D:tfbf@$D tf32@$D:tfbfe@$D tf32@$D:ref@$D "tf32@$D:bf16(tf32@$D)" tf32@$D:tf32g@$D tfbf@$D:eng@$D tfbfe@$D:eng@$D tfbf@$D:tfbfe@$D ref@$D:eng@$D "ref@$D:bf16(ref@$D)" tfbf@$D:ref@$D tfbfe@$D:ref@$D; }
{ echo "# granite-4.2-3b, the check's own sequences (16 prompts of 6 to 100 tokens by its rule, 8 rows each): eng the engine at penguin, ref the CPU reference as described, tf32 transformers float32 on the CPU (tf32g on the GPU), tfbf transformers bf16 on the GPU with its default attention, tfbfe with its eager one"; g 8 rule; } > $R/kl-granite-rule.tsv 2>&1
{ echo "# granite-4.2-3b, 16 sequences of 50 tokens of a text (a prompt of 34, 16 rows each): names as in kl-granite-rule.tsv"; g 16 real; } > $R/kl-granite-real.tsv 2>&1
D=$O/rule
{ echo "# granite-4.2-3b, the rule's sequences: the CPU reference with some of its rounding points moved (rule-all: every point f32; rule-attn: the attention f32; rule-flash: f32 cos and sin; rule-eager: the rotary in bf16 arithmetic and bf16 scores), and the engine with prompts one a pass (rule-bp0)"
  $PY 8 tf32@$D:ref@$O/rule-all tf32@$D:ref@$O/rule-attn tf32@$D:ref@$O/rule-flash tf32@$D:ref@$O/rule-eager ref@$D:ref@$O/rule-flash ref@$D:ref@$O/rule-eager ref@$D:eng@$D ref@$O/rule-flash:eng@$D ref@$O/rule-eager:eng@$D ref@$O/rule-all:eng@$D tfbf@$D:ref@$O/rule-eager tfbfe@$D:ref@$O/rule-eager eng@$D:eng@$O/rule-all eng@$D:eng@$O/rule-bp0 ref@$D:eng@$O/rule-bp0 tf32@$D:eng@$O/rule-bp0; } > $R/kl-granite-reference.tsv 2>&1
for m in lfm aion; do
  { echo "# $m: eng the engine at penguin, ref the CPU reference as described, NAME-all's ref the CPU reference with every rounding point f32; the rule's sequences (8 rows each), then 15 sequences of 50 tokens of the text (16 rows each)"
    D=$O/$m-rule; $PY 8 ref@$D-all:eng@$D ref@$D-all:ref@$D ref@$D:eng@$D "ref@$D-all:bf16(ref@$D-all)"
    D=$O/$m-real; [ -f $D-all/ref-14.f32 ] && $PY 16 ref@$D-all:eng@$D ref@$D-all:ref@$D "ref@$D-all:bf16(ref@$D-all)"; $PY 16 ref@$D:eng@$D; } > $R/kl-$m.tsv 2>&1
done
[ -f $O/real-all/ref-15.f32 ] && { echo "# granite-4.2-3b, the text's sequences: the CPU reference with every rounding point f32"; D=$O/real; $PY 16 tf32@$D:ref@$O/real-all ref@$O/real-all:ref@$D ref@$O/real-all:eng@$D; } >> $R/kl-granite-reference.tsv 2>&1
wc -c $R/*.tsv
