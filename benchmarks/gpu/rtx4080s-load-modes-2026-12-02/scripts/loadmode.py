#!/usr/bin/env python3
"""Load modes (#577): one load of a served model in a mode, from a cold or a warm page cache, and what it leaves.

usage: loadmode.py CONTAINER OUT.jsonl MODE cold|warm TAG [serve args...]

CONTAINER is an idle container of the CI image with the GPU, the model cache at /cache and the work directory at /w. This script
(on the host, standard library only) drops or reads the model's weight files (/w/pagecache), starts `glyd-engine serve` in the
container, times the start to the first answer of /v1/models, reads /v1/glyd/info's `load`, the server's /proc/PID/status, the
container's memory.stat and the files' pages in the page cache, times two replies of 128 tokens, and stops the server.
"""
import http.client
import json
import os
import subprocess
import sys
import time

CONTAINER, OUT, MODE, STATE, TAG = sys.argv[1:6]
EXTRA = sys.argv[6:]
PORT = 8378
ENGINE = "/w/glyd-engine-main"
MODEL = "google/gemma-4-12B-it:kestrel"
FILES = "/cache/hf/hub/models--glyd--gemma-4-12B-kestrel/snapshots/*/*.safetensors"


def sh(cmd, check=True):
    r = subprocess.run(["docker", "exec", CONTAINER, "sh", "-c", cmd], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}: {r.stderr[:400]}")
    return r.stdout


def get(path, timeout=2):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def cache_total():
    line = [l for l in sh(f"/w/pagecache {FILES}").splitlines() if l.startswith("total:")][0]
    return int(line.split()[1]), int(line.split()[3])


def meminfo():
    keep = ("MemFree", "MemAvailable", "Cached", "Mlocked", "Unevictable")
    return {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.split(":")[0] in keep}


def reply_time():
    """A streamed reply of 128 tokens: (seconds to its first text, seconds between its first and last text, its tokens)."""
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}], "max_tokens": 128,
                       "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    first = last = None
    usage = None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        j = json.loads(line[5:])
        usage = j.get("usage") or usage
        for ch in j.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or ""):
                last = time.perf_counter()
                first = first or last
    c.close()
    return first - t0, last - first, usage["completion_tokens"]


sh(f"/w/pagecache --{'drop' if STATE == 'cold' else 'warm'} {FILES}")
before = {"files": cache_total(), "meminfo": meminfo()}
args = " ".join(EXTRA)
t0 = time.perf_counter()
subprocess.run(["docker", "exec", "-d", CONTAINER, "sh", "-c",
                f"HOME=/w/home HF_HOME=/cache/hf HF_HUB_OFFLINE=1 {ENGINE} serve {MODEL} --port {PORT} --no-draft --load-mode {MODE} {args} > /w/out/lm-{TAG}.log 2>&1"], check=True)
ready = None
while time.perf_counter() - t0 < 300:
    try:
        if get("/v1/models", 1)[0] == 200:
            ready = time.perf_counter() - t0
            break
    except OSError:
        pass
    time.sleep(0.02)
rec = {"tag": TAG, "mode": MODE, "page_cache_before_load": STATE, "serve_args": EXTRA, "load_s": ready, "before": before, "load_average": os.getloadavg()[0]}
if ready is not None:
    pid = sh("pgrep -x glyd-engine-mai || pgrep -x glyd-engine-main").split()[0]
    status = {l.split(":")[0]: l.split(":")[1].strip() for l in sh(f"cat /proc/{pid}/status").splitlines()
              if l.split(":")[0] in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin", "VmHWM")}
    cg = {l.split()[0]: int(l.split()[1]) for l in sh("cat /sys/fs/cgroup/memory.stat").splitlines()
          if l.split()[0] in ("anon", "file", "file_mapped", "shmem", "unevictable", "active_file", "inactive_file")}
    rec.update({"info_load": json.loads(get("/v1/glyd/info", 10)[1]).get("load"), "proc_status": status, "container_memory_stat": cg,
                "after": {"files": cache_total(), "meminfo": meminfo()}, "limits": sh(f"grep -i 'locked memory' /proc/{pid}/limits").strip()})
    rec["replies"] = [dict(zip(("first_token_s", "decode_s", "tokens"), reply_time())) for _ in range(2)]
    rec["ms_per_token"] = [round(1e3 * r["decode_s"] / (r["tokens"] - 1), 3) for r in rec["replies"]]
    sh(f"kill -TERM {pid}")
    for _ in range(100):
        if not sh("pgrep -x glyd-engine-mai || pgrep -x glyd-engine-main || true", check=False).strip():
            break
        time.sleep(0.2)
    rec["after_stop"] = {"files": cache_total()}
rec["log_tail"] = sh(f"grep -v '^$' /w/out/lm-{TAG}.log | grep -i -E 'load mode|warning|lock|ready in' || true", check=False).strip().splitlines()
open(OUT, "a").write(json.dumps(rec) + "\n")
gib = lambda b: f"{b / 2**30:.2f} GiB"
print(f"{TAG}: mode {MODE}, page cache {STATE} ({gib(before['files'][1])} of {gib(before['files'][0])} held before): ready in "
      f"{ready if ready is None else round(ready, 2)} s; " + ("" if ready is None else
      f"{gib(rec['after']['files'][1])} of the files in the page cache after the load; RSS {rec['proc_status'].get('VmRSS')}, locked {rec['proc_status'].get('VmLck')}; "
      f"{rec['ms_per_token']} ms a token; load: {json.dumps(rec['info_load'])}"), flush=True)
