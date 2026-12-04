#!/bin/bash
# Samples the machine while the container NAME lives, a line every 5 seconds: the host's available memory and free swap (MiB), the container's first
# process (resident, of which anonymous and file-backed, and its high-water mark, MiB), the GPU's memory in use, the load, the other containers.
# It is also the guard: if the host's available memory falls under GUARD_AVAIL MiB (3,000), or GUARD_SWAP MiB (1,500) more of the swap is in use than at
# the start, it stops NAME.
# usage: watch.sh NAME OUT
set -uo pipefail
NAME=$1; OUT=$2
kb() { awk -v k="$1" '$1 == k { printf "%d", $2 / 1024 }' "$2" 2> /dev/null; }
swap0=$(kb SwapFree: /proc/meminfo)
echo -e "utc\thost_avail\tswap_free\trss\tanon\tfile\thwm\tgpu_mib\tload1\tothers" > "$OUT"
for _ in $(seq 1 8640); do
  pid=$(docker inspect -f '{{.State.Pid}}' "$NAME" 2> /dev/null) || break
  [ "${pid:-0}" -gt 0 ] || break
  av=$(kb MemAvailable: /proc/meminfo); sw=$(kb SwapFree: /proc/meminfo); st=/proc/$pid/status
  echo -e "$(date -u +%T)\t$av\t$sw\t$(kb VmRSS: $st)\t$(kb RssAnon: $st)\t$(kb RssFile: $st)\t$(kb VmHWM: $st)\t$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)\t$(cut -d' ' -f1 /proc/loadavg)\t$(docker ps --format '{{.Names}}' | grep -v "^$NAME\$" | tr '\n' ' ')" >> "$OUT"
  if [ "$av" -lt ${GUARD_AVAIL:-3000} ] || [ $((swap0 - sw)) -gt ${GUARD_SWAP:-1500} ]; then
    echo "guard: available $av MiB, swap free $sw MiB (was $swap0): stopping $NAME" >> "$OUT"
    docker stop -t 5 "$NAME" > /dev/null
    break
  fi
  sleep 5
done
