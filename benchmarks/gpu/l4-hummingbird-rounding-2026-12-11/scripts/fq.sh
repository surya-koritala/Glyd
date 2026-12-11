#!/bin/bash
# fq.sh MODEL R NAME [hbstudy fake flags...]: a copy of MODEL whose experts are what a rounding makes of them (glyd-engine hbstudy fake), served at
# penguin and measured (q.sh), then deleted; its cards against R/wren.json and R/penguin.json added to R/cards.txt
set -u
B=$WORK/bin/glyd-engine; S=$(dirname $0)
M=$1; R=$2; N=$3; shift 3
D=$FAST/fq-$N
rm -rf $D
t0=$(date +%s)
$B hbstudy fake $M $R/usage.json $D --threads 8 "$@" > $R/fake-$N.txt 2>&1 || { tail -5 $R/fake-$N.txt; exit 1; }
echo "made in $(( $(date +%s) - t0 )) s" >> $R/fake-$N.txt
$S/q.sh $D $N $R ${QN:-10}
rm -rf $D
for ref in wren penguin; do [ -f $R/$ref.json ] && $S/card.sh $R/$ref.json $R/$N.json | tee -a $R/cards.txt; done
