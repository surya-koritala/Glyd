# `glyd serve` at LEVELS (default: kestrel wren), one user of 8,192 tokens, and ask.py's requests at each. In the CI image, offline, the release in /w/hf.
export HF_HUB_CACHE=/w/hf HOME=/w/home HF_HUB_OFFLINE=1
M=Qwen/Qwen4-35B-A3B
R=/w/real; mkdir -p $R
P=8123
echo "== start $(date)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; free -g | head -2
for L in ${LEVELS:-kestrel wren}; do
  echo "== serve $M:$L"
  T0=$(date +%s)
  $G serve $M:$L --offline --yes --port $P ${SARGS:---users 1 --context 8192} > $R/serve-$L${TAG:-}.log 2>&1 &
  pid=$!
  up=0
  for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:$P/v1/models > /dev/null 2>&1 && { up=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  echo "up=$up after $(( $(date +%s) - T0 )) s"; tail -12 $R/serve-$L${TAG:-}.log
  nvidia-smi --query-gpu=memory.used --format=csv,noheader; free -g | head -2
  if [ $up = 1 ]; then
    curl -s http://127.0.0.1:$P/v1/glyd/info > $R/info-$L${TAG:-}.json
    python3 -I /w/scripts/ask.py $P $R $L
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
  fi
  grep -iE "error|panic|refus" $R/serve-$L${TAG:-}.log | head -5
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  sleep 5
done
echo "== end $(date)"
