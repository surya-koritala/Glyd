#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# the small models checks of the Qwen4 hummingbird work, on the card, under the lock
cd $W
E() { GPU=1 ./eng.sh "$@"; }
mkdir -p t && rm -rf t/*
echo "== levelcheck at hummingbird"; E levelcheck qwen4 glm kimi muse deepseek-v4 --level hummingbird --fixtures /w/Glyd/glyd-engine/tests/logits --scratch /w/t/lc
echo "== logitscheck qwen4 qwen4x"; E logitscheck qwen4 qwen4x --fixtures /w/Glyd/glyd-engine/tests/logits --scratch /w/t/lk
echo "== the small Qwen4, its corpus pass resident at wren, then with 2 places a layer"; E logitsmodel qwen4 /w/t/q4
E calibrate-experts /w/t/q4 /w/t/u-res.json --synthetic --tokens 2048 --context 256 --level wren
E calibrate-experts /w/t/q4 /w/t/u-cache.json --synthetic --tokens 2048 --context 256 --level wren --places 2
cmp t/u-res.json t/u-cache.json && echo "SAME COUNTS resident and cached" || echo "COUNTS DIFFER"
echo "== pack and tiercheck"; E calibrate-experts /w/t/q4 /w/t/u.json --synthetic --tokens 2048 --context 256
E pack /w/t/q4 /w/t/q4hb --layout hummingbird --usage /w/t/u.json --threads 8
E tiercheck /w/t/q4hb --places 15 --tokens 6
E tiercheck /w/t/q4hb --places 2 --report
echo "== done"
