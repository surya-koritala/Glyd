# fit, then `glyd run` with no level named and at wren: one answer each, thinking off. In the CI image, offline, the release in /w/hf.
export HF_HUB_CACHE=/w/hf HOME=/w/home HF_HUB_OFFLINE=1
M=Qwen/Qwen4-35B-A3B
R=/w/real; mkdir -p $R
echo "== start $(date)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; free -g | head -2
echo "== fit"; $G fit $M --offline > $R/fit.txt 2>&1; echo "rc=$?"; head -30 $R/fit.txt
for L in "" ":wren"; do
  n=run${L#:}; n=${n:-run}
  echo "== run $M$L"
  T0=$(date +%s.%N)
  $G run "$M$L" --offline --yes --no-think --prompt "What is the capital of France? Answer in one word." > $R/$n.txt 2> $R/$n.err
  rc=$?; T1=$(date +%s.%N)
  echo "rc=$rc in $(python3 -c "print(round($T1-$T0,1))") s"; echo "-- stdout:"; cat $R/$n.txt; echo "-- stderr (tail):"; tail -15 $R/$n.err
done
echo "== end $(date)"
