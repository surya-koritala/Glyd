#!/bin/bash
# In a container of the CI image: MODEL served in a load mode; what the plan keeps in the computer's memory, what is locked and pinned; with PRESSURE=1 the
# container's memory filled (a file in /dev/shm, 64 MiB at a time, to within 64 MiB of its limit: no swap, so the kernel can only give up file pages), then the
# server's memory and a reply read again. usage: lock_inner.sh MODEL MODE PRESSURE
MODEL=$1; MODE=$2; PRESSURE=$3
E=/cache/target-sm89/release/glyd-engine
echo "locked memory limit (ulimit -l, KiB): $(ulimit -l); container memory limit: $(cat /sys/fs/cgroup/memory.max)"
$E serve $MODEL --port 18577 --load-mode $MODE --ctx 4096 --users 1 --yes > /tmp/serve.log 2>&1 &
for _ in $(seq 1 600); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:18577/v1/models 2> /dev/null | grep -q 200 && break; kill -0 $! 2> /dev/null || break; sleep 1; done
grep -v '^$' /tmp/serve.log | grep -i -E "load mode|warning|lock|served at|memory|experts|plan" | head -n 20
PID=$(pgrep -f "glyd-engine serve" | head -n 1)
if [ -z "$PID" ]; then echo "the server is not running"; tail -n 30 /tmp/serve.log; exit 0; fi
mem() { grep -E "VmLck|VmPin|VmRSS|RssAnon|RssFile|RssShmem" /proc/$PID/status | tr -s ' \t' ' ' | tr '\n' ' '; echo; awk '/^Locked:/ {l += $2} END {print "smaps Locked total: " l + 0 " kB"}' /proc/$PID/smaps; }
reply() { curl -s http://127.0.0.1:18577/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three rivers of Europe.\"}],\"temperature\":0,\"max_tokens\":48}" | python3 -c 'import json,sys; v=json.load(sys.stdin); print(repr(v["choices"][0]["message"]["content"][:90]), v.get("usage"))'; }
curl -s http://127.0.0.1:18577/v1/glyd/info | python3 -c 'import json,sys; v=json.load(sys.stdin); print("info load:", json.dumps(v.get("load")))'
mem
t=$(date +%s.%N); reply; echo "reply in $(echo "$(date +%s.%N) - $t" | bc) s"
if [ "$PRESSURE" = 1 ]; then
  max=$(cat /sys/fs/cgroup/memory.max)
  for i in $(seq 1 2000); do
    cur=$(cat /sys/fs/cgroup/memory.current)
    [ $((max - cur)) -lt $((64 << 20)) ] && [ "$(awk '/^file / {f = $2} /^shmem / {s = $2} END {print (f - s < 64 * 1048576) ? 1 : 0}' /sys/fs/cgroup/memory.stat)" = 1 ] && break
    dd if=/dev/zero of=/dev/shm/fill bs=1M count=64 oflag=append conv=notrunc 2> /dev/null || { echo "the fill stopped at step $i"; break; }
  done
  echo "filled: $(du -m /dev/shm/fill | cut -f1) MiB in /dev/shm; memory.current $(cat /sys/fs/cgroup/memory.current) of $max; $(grep -E '^(anon|file|shmem|unevictable) ' /sys/fs/cgroup/memory.stat | tr '\n' ' ')"
  if kill -0 $PID 2> /dev/null; then mem; t=$(date +%s.%N); reply; echo "reply in $(echo "$(date +%s.%N) - $t" | bc) s"; else echo "the server was ended during the pressure"; fi
  grep -E "oom_kill" /sys/fs/cgroup/memory.events
  rm -f /dev/shm/fill
fi
kill -TERM $PID 2> /dev/null; wait 2> /dev/null
echo "the server's exit: done"
