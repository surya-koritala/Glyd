#!/usr/bin/env python3
"""How long a server takes to its first token, and where that time goes: from files out of the page cache (cold), from files in it (warm), and from its own
sleep with the weights off the GPU (wake), which loads again from the files held in memory.

usage: start_times.py --engine PATH --model MODEL [--weights DIR,DIR] [--checkpoint] [--rounds 3] [--port 8397] [--out FILE.jsonl] [-- SERVE ARGUMENTS]

--weights: the directories of the weight files that a start reads: the model's own, or the packs made of it in Glyd's cache. Without it (a model streamed from
another computer: --model http://HOST:PORT/v1/glyd/weights ... -- --load-mode stream) a round is one start and one wake.

Needs no root and nothing beside Python: a file's pages are dropped with posix_fadvise, which an ordinary user may ask for clean pages that no program has
mapped; what stayed is counted with mincore and printed ("cached"). A start before the first round makes the packs, the plan and the timed first reply that
every later start finds, and is not counted. Each round: a cold start, a request; a warm start, a request; asleep after 2 idle seconds; a request that wakes it.

The parts are the engine's own (/v1/glyd/info, load.parts); "launch" is what lies between them and the first answer, "token" the first request after it.
Beside them: the GPU memory and the computer's memory that the loaded process holds, which is what a snapshot of it would write and read.
--checkpoint: at the end, on Linux with an NVIDIA driver of 570 or later, the loaded server's GPU state is taken into its own memory by the driver
(cuCheckpointProcessLock and the calls after it, on a process this script started) and put back, each step timed, and a request must give the text it gave
before. It needs as much free memory as the server holds on the GPU. It is the GPU's half of a snapshot: the process's half (CRIU) needs capabilities an
ordinary user does not have, and is not tried.
"""
import argparse, ctypes, glob, http.client, json, mmap, os, re, signal, statistics, subprocess, sys, tempfile, time

ap = argparse.ArgumentParser()
for name, default in (("engine", None), ("model", None), ("rounds", 3), ("port", 8397), ("out", None), ("weights", None)):
    ap.add_argument("--" + name, default=default, type=type(default) if isinstance(default, int) else str)
ap.add_argument("--checkpoint", action="store_true")
argv = sys.argv[1:]
extra = argv[argv.index("--") + 1 :] if "--" in argv else []
A = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype = ctypes.c_void_p
LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]


def cached(path):
    """The bytes of the file that are in the page cache (mincore)."""
    size = os.path.getsize(path)
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    fd = os.open(path, os.O_RDONLY)
    at = LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    os.close(fd)
    vec = (ctypes.c_ubyte * pages)()
    if LIBC.mincore(ctypes.c_void_p(at), ctypes.c_size_t(size), vec) != 0:
        raise OSError(ctypes.get_errno(), "mincore")
    LIBC.munmap(ctypes.c_void_p(at), ctypes.c_size_t(size))
    return sum(x & 1 for x in bytes(vec)) * mmap.PAGESIZE


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def warm(path):
    with open(path, "rb", buffering=0) as f:
        while f.read(1 << 24):
            pass


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=30)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def first_token():
    """A streamed reply of 8 tokens: the seconds to its first event with text, and its text."""
    body = {"model": served, "messages": [{"role": "user", "content": "Name three rivers."}], "max_tokens": 8, "temperature": 0, "stream": True}
    c = http.client.HTTPConnection("127.0.0.1", A.port, timeout=900)
    t = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r, first, text = c.getresponse(), None, ""
    if r.status != 200:
        raise RuntimeError(f"{r.status}: {r.read()[:400]}")
    for line in r:
        if line.startswith(b"data: {"):
            for ch in json.loads(line[6:]).get("choices", []):
                d = ch.get("delta", {})
                s = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if s:
                    first = first or time.perf_counter() - t
                    text += s
    c.close()
    return first, text


def start(*more):
    log = open(os.path.join(work, "serve.log"), "ab")
    t = time.perf_counter()
    p = subprocess.Popen([A.engine, "serve", A.model, "--port", str(A.port), *(more or ("--sleep-idle-seconds", "2")), *extra], stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    while True:
        if p.poll() is not None or time.perf_counter() - t > 1800:
            p.kill()
            sys.exit(f"the server did not start:\n{open(log.name, errors='replace').read()[-3000:]}")
        try:
            if get("/v1/models")[0] == 200:
                return p, time.perf_counter() - t
        except OSError:
            time.sleep(0.005)


def stop(p):
    p.send_signal(signal.SIGTERM)
    p.wait(120)


def info():
    return json.loads(get("/v1/glyd/info")[1])


def held(p):
    s = open(f"/proc/{p.pid}/status").read()
    kib = lambda k: int(re.search(k + r":\s+(\d+)", s)[1]) << 10
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    gpu = sum(int(l.split(",")[1]) << 20 for l in q.splitlines() if l.split(",")[0].strip() == str(p.pid) and l.split(",")[1].strip().isdigit())
    return {"gpu_bytes": gpu, "anon_bytes": kib("RssAnon"), "shmem_bytes": kib("RssShmem"), "pinned_bytes": info()["load"]["pinned_bytes"]}


def row(how, listening, token, text, load, **more):
    parts = load["parts"]
    r = {"how": how, "total_s": round((listening or 0) + token, 3), "listening_s": listening and round(listening, 3), "token_s": round(token, 3), "parts": parts, "text": text, **more}
    if A.out:
        open(A.out, "a").write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)
    return r


def checkpoint(p, text):
    """The driver's checkpoint of the loaded server and its restore: the seconds of each step, or the step that was refused."""
    cuda = ctypes.CDLL("libcuda.so.1")
    pid, out = ctypes.c_int(p.pid), {"held": held(p)}
    free = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) << 10
    if free < out["held"]["gpu_bytes"] + (4 << 30):
        return {**out, "refused": "the computer's free memory does not hold the GPU's"}
    calls = [("init", cuda.cuInit, (ctypes.c_uint(0),))]
    calls += [(n, getattr(cuda, "cuCheckpointProcess" + n.title()), (pid, None)) for n in ("lock", "checkpoint", "restore", "unlock")]
    for name, call, args in calls:
        t = time.perf_counter()
        code = call(*args)
        out[name + "_s"] = round(time.perf_counter() - t, 3)
        if code != 0:
            return {**out, "refused": f"{name}: CUDA error {code}"}
        if name == "checkpoint":
            out["taken"] = {k: int(re.search(k + r":\s+(\d+)", open(f"/proc/{p.pid}/status").read())[1]) << 10 for k in ("RssAnon", "RssShmem")}
    out["token_s"], after = first_token()
    return {**out, "same_text": after == text}


work = tempfile.mkdtemp(prefix="start-times-")
p, first = start()
served = json.loads(get("/v1/models")[1])["data"][0]["id"]
# the weight files: those the loaded server's directory has (its packs, where it made or downloaded some)
maps = A.weights.split(",") if A.weights else []
FILES = sorted({os.path.realpath(f) for m in maps for f in glob.glob(os.path.join(m, "**", "*.safetensors"), recursive=True)})
if A.weights and not FILES:
    stop(p)
    sys.exit(f"no weight files (*.safetensors) under {A.weights}")
size = sum(map(os.path.getsize, FILES))
t, text = first_token()
row("made ready", first, t, text, info()["load"], held=held(p), files_bytes=size, version=info()["build"], device=info()["device"])
stop(p)
rows = []
for _ in range(A.rounds):
    for how, ready in (("cold", drop), ("warm", warm)) if FILES else (("start", None),):
        for f in FILES:
            ready(f)
        before = sum(map(cached, FILES))
        p, listening = start()
        load = info()["load"]
        t, text = first_token()
        rows.append(row(how, listening, t, text, load, cached=round(before / max(size, 1), 3), load_average=os.getloadavg()[0]))
        if how == "cold":  # (the last start of a round is the one that sleeps)
            stop(p)
    for _ in range(600):
        time.sleep(0.1)
        s = info()["memory"]["sleep"]
        if s["is_sleeping"]:
            break
    t, text = first_token()
    i = info()
    rows.append(row("wake", None, t, text, i["load"], level=s["level"], held_bytes=s["host_bytes_held"], woke_s=i["memory"]["sleep"]["last_wake_seconds"], load_average=os.getloadavg()[0]))
    stop(p)
if A.checkpoint:
    p, _ = start("--sleep-idle-seconds", "3600")
    _, text = first_token()
    c = checkpoint(p, text)
    print(json.dumps({"how": "checkpoint", **c}), flush=True)
    if A.out:
        open(A.out, "a").write(json.dumps({"how": "checkpoint", **c}) + "\n")
    if "refused" in c:
        p.kill()
    else:
        stop(p)

med = lambda v: statistics.median(v) if v else 0.0
names = list(dict.fromkeys(k for r in rows for k in r["parts"]))
print(f"\n{A.model}: {size / 2**30:.2f} GiB of files; seconds, the median of {A.rounds}\n")
by = {h: [r for r in rows if r["how"] == h] for h in (("cold", "warm") if FILES else ("start",)) + ("wake",)}
print("| part | " + " | ".join(by) + " |\n| :--- |" + " ---: |" * len(by))
for n in names:
    print(f"| {n} | " + " | ".join(f"{med([r['parts'].get(n, 0) for r in by[h]]):.2f}" for h in by) + " |")
launch = lambda r: (r["listening_s"] if r["listening_s"] else r["woke_s"]) - sum(r["parts"].values())
print("| launch | " + " | ".join(f"{med([launch(r) for r in by[h]]):.2f}" for h in by) + " |")
print("| token | " + " | ".join(f"{med([r['token_s'] - (r.get('woke_s') or 0) for r in by[h]]):.2f}" for h in by) + " |")
print("| **to the first token** | " + " | ".join(f"**{med([r['total_s'] for r in by[h]]):.2f}**" for h in by) + " |")
print("one text in every start:", len({r["text"] for r in rows}) == 1)
