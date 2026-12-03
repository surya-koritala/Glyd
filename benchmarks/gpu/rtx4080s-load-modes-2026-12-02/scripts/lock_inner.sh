#!/bin/bash
# In a container of the CI image: the random model of /w/tinyq served in a load mode; what is locked; with PRESSURE=1, the model's file read into the page cache,
# then the container's memory filled (a file in /dev/shm, 16 MiB at a time, to within 24 MiB of the container's limit: the container has no swap, so the kernel can
# only give up file pages) and the file's pages counted again. usage: lock_inner.sh MODE PRESSURE
MODE=$1; PRESSURE=$2
F=/w/tinyq/model.safetensors
# (the file out of the page cache first, so that the pages this container reads are counted to it and are the ones its limit presses on)
/w/pagecache --drop $F
echo "locked memory limit (ulimit -l, KiB): $(ulimit -l); container memory limit: $(cat /sys/fs/cgroup/memory.max)"
HOME=/w/home /w/glyd-engine-main serve /w/tinyq --port 8379 --load-mode $MODE > /tmp/serve.log 2>&1 &
for _ in $(seq 1 60); do grep -q "is served at" /tmp/serve.log && break; kill -0 $! 2> /dev/null || break; sleep 1; done
grep -v '^$' /tmp/serve.log | grep -i -E "load mode|warning|lock|served at|glyd:"
PID=$(pgrep -x glyd-engine-mai)
if [ -z "$PID" ]; then echo "the server is not running"; exit 0; fi
grep -E "VmLck|VmRSS" /proc/$PID/status | tr '\n' ' '; echo
echo "the file's mappings, locked: $(grep -A22 "$F" /proc/$PID/smaps | awk '/^Locked:/ {s += $2} END {print s + 0}') kB"
if [ "$PRESSURE" = 1 ]; then
  /w/pagecache --warm $F; echo "before the pressure: $(/w/pagecache $F | tail -1)"
  max=$(cat /sys/fs/cgroup/memory.max)
  for i in $(seq 1 200); do
    cur=$(cat /sys/fs/cgroup/memory.current)
    [ $((max - cur)) -lt $((24 << 20)) ] && [ "$(awk '/^file / {f = $2} /^shmem / {s = $2} END {print (f - s < 8 * 1048576) ? 1 : 0}' /sys/fs/cgroup/memory.stat)" = 1 ] && break
    dd if=/dev/zero of=/dev/shm/fill bs=1M count=16 oflag=append conv=notrunc 2> /dev/null || { echo "the fill stopped at step $i"; break; }
  done
  echo "filled: $(du -m /dev/shm/fill | cut -f1) MiB in /dev/shm; memory.current $(cat /sys/fs/cgroup/memory.current) of $max; $(grep -E '^(anon|file|shmem|unevictable) ' /sys/fs/cgroup/memory.stat | tr '\n' ' ')"
  echo "after the pressure:  $(/w/pagecache $F | tail -1)"
  if kill -0 $PID 2> /dev/null; then grep -E "VmLck|VmRSS" /proc/$PID/status | tr '\n' ' '; echo; echo "the file's mappings, locked: $(grep -A22 "$F" /proc/$PID/smaps | awk '/^Locked:/ {s += $2} END {print s + 0}') kB, resident: $(grep -A22 "$F" /proc/$PID/smaps | awk '/^Rss:/ {s += $2} END {print s + 0}') kB"; else echo "the server was ended during the pressure"; fi
  grep -E "oom_kill" /sys/fs/cgroup/memory.events
  rm -f /dev/shm/fill
fi
kill -TERM $PID 2> /dev/null; wait 2> /dev/null
echo "the server's exit: done"
