#!/bin/bash
# the release checks on this machine: $1 = wren-card | make | hb-card | serve LOG
set -u
cd $WORK
export HF_HOME=$WORK/hf GLYD_CACHE=$WORK/cache
M=ibm-granite/granite-4.2-30b
case $1 in
  wren-card) ./bin/glyd-engine quality $M:wren --tasks reasoning,code --n 10 --long 0 --out wren.json ;;
  hb-card) ./bin/glyd-engine quality $M:hummingbird --tasks reasoning,code --n 10 --long 0 --out hb.json ;;
  card) ./bin/glyd-engine quality --card wren.json hb.json --level hummingbird --out card.json ;;
  fit) ./bin/glyd-engine fit $M:hummingbird ;;
esac
