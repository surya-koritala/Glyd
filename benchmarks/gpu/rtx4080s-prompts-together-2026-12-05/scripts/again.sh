#!/bin/bash
# The one-user sessions of Granite Swash 3B twice more with each binary (its decode figure differed by 0.3% between the two in the first sessions).
W=${W:?the work directory on the machine}; export CLEAN=1
for k in 2 3; do for b in base new; do BIN=$b bash $W/scripts/session.sh swash-penguin-$b-again$k-u1 glyd ibm-granite/granite-swash-3b-a600m:penguin 1 bench $W/prompts/swash.json --users 1 --ctx 8192 --no-draft; done; done
echo "again done" >> $W/out/steps.log
