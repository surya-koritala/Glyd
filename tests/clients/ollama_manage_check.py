#!/usr/bin/env python3
"""The `ollama` Python library managing a model through a running `glyd service` (#563), as Ollama's own clients do: a pull left part way (it stops, as
Ollama's does), the pull again with its progress drawn as a bar (it goes on from what the first fetched), a chat, the model unloaded as `ollama stop`
unloads it (`keep_alive` 0) with the GPU's memory given back, and the model deleted. The service runs on this computer with `--allow-pull` and
`--allow-unsigned-local` (an unmodified Ollama client does not sign its requests).

    pip install ollama requests
    python3 tests/clients/ollama_manage_check.py http://127.0.0.1:11434 granite4.2:3b [--gpu]

Every check prints PASS or FAIL, and the figures it read; the exit status is the number of failures. With --gpu, nvidia-smi's memory in use is read before the
load, while the model is loaded and after the unload.
"""
import argparse
import json
import socket
import subprocess
import sys
import threading
import time
import traceback

import ollama
import requests

failures = []


def check(fn):
    try:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}", flush=True)
        traceback.print_exc()
    return fn


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def gpu_holders():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    return " ".join(out.split()) or "none"


def bar(done, total, width=40):
    n = int(width * done / total) if total else 0
    return f"[{'#' * n}{'.' * (width - n)}] {100 * done / max(total, 1):5.1f}% {done / 1e9:6.2f} of {total / 1e9:.2f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("--gpu", action="store_true", help="read the GPU's memory in use with nvidia-smi")
    ap.add_argument("--leave-at", type=float, default=0.3, help="the share of the largest file at which the first pull is left")
    a = ap.parse_args()
    base, model = a.base.rstrip("/"), a.model
    c = ollama.Client(host=base)
    events = []

    def follow():
        with requests.get(base + "/v1/glyd/events", stream=True, timeout=(10, None)) as r:
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b"data: "):
                    events.append(json.loads(line[6:]))

    threading.Thread(target=follow, daemon=True).start()
    time.sleep(1)
    left, used = {}, {}
    if a.gpu:
        used["before"] = gpu_used_mib()
        print(f"  GPU {used['before']} MiB in use before anything ({gpu_holders()})")

    @check
    def a_pull_left_part_way_stops():
        # (Ollama's wire form on a socket of its own, read line by line, and the connection closed once the largest file is part way in: what the end of an
        # `ollama pull` stopped with Ctrl-C does; a library's response closed while it still holds the socket leaves the connection open)
        host, port = base.split("://", 1)[1].rsplit(":", 1)
        sock = socket.create_connection((host, int(port)), timeout=600)
        body = json.dumps({"model": model}).encode()
        sock.sendall(f"POST /api/pull HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        buf, head = b"", None
        while not left:
            got = sock.recv(65536)
            assert got, "the service closed the pull"
            buf += got
            if head is None:
                if b"\r\n\r\n" not in buf:
                    continue
                head, buf = buf.split(b"\r\n\r\n", 1)
                assert head.split(b" ")[1] == b"200", head
            *lines, buf = buf.split(b"\n")
            for line in filter(None, lines):
                p = json.loads(line)
                assert "error" not in p, p
                if p.get("total", 0) > 1 << 30 and p.get("completed", 0) >= a.leave_at * p["total"]:
                    left.update(file=p["status"], completed=p["completed"], total=p["total"])
                    break
        sock.shutdown(socket.SHUT_RDWR)
        sock.close()
        assert left, "no file of more than 1 GiB in the pull"
        t = time.time()
        while time.time() - t < 30 and not any(e["event"] == "pull_cancelled" for e in events):
            time.sleep(0.2)
        assert any(e["event"] == "pull_cancelled" for e in events), [e["event"] for e in events]
        print(f"  left at {left['completed'] / 1e9:.2f} of {left['total'] / 1e9:.2f} GB of {left['file']}; pull_cancelled after {time.time() - t:.1f} s")

    pulled = {}

    @check
    def pull_with_a_progress_bar():
        t, statuses, first = time.time(), [], None
        for p in c.pull(model, stream=True):
            if not statuses or statuses[-1] != p.status:
                statuses.append(p.status)
            if p.total:
                if p.status == left.get("file") and p.completed and first is None:
                    first = p.completed
                sys.stderr.write("\r" + bar(p.completed or 0, p.total) + f" {p.status[:40]:40}")
                sys.stderr.flush()
        sys.stderr.write("\n")
        pulled["secs"] = time.time() - t
        assert statuses[0].startswith("glyd fit: "), statuses[0]
        assert "pulling manifest" in statuses and statuses[-1] == "success", statuses
        assert c.show(model).details is not None
        # (the file left part way went on from the ranges the first pull finished: its first count is most of what that pull had, where a fresh start counts
        # up from 0 by what a fifth of a second brings; the ranges in flight when it was left, up to one a connection, are fetched again)
        if left:
            assert first is not None and first >= left["completed"] * 0.5, (first, left)
            print(f"  the file left part way began at {first / 1e9:.2f} GB")
        print(f"  {len(statuses)} statuses, first: {statuses[0]!r}; {pulled['secs']:.1f} s")

    @check
    def chat():
        r = c.chat(model=model, messages=[{"role": "user", "content": "Reply with the single word: pong"}], think=False, options={"temperature": 0, "num_predict": 64})
        text = r.message.content
        assert text.strip(), r
        names = [m.model for m in c.ps().models]
        assert names, "nothing loaded after a chat"
        if a.gpu:
            used["loaded"] = gpu_used_mib()
        print(f"  reply {text.strip()[:60]!r}; loaded {names}" + (f"; GPU {used['before']} MiB before, {used['loaded']} MiB loaded" if a.gpu else ""))

    @check
    def unloaded_as_ollama_stop_does():
        # (`ollama stop NAME`: a generate with no prompt and keep_alive 0)
        c.generate(model=model, prompt="", keep_alive=0)
        t = time.time()
        while time.time() - t < 60 and c.ps().models:
            time.sleep(0.5)
        assert not c.ps().models, [m.model for m in c.ps().models]
        if a.gpu:
            time.sleep(2)
            used["after"] = gpu_used_mib()
            print(f"  GPU {used['loaded']} MiB loaded, {used['after']} MiB after the unload ({used['before']} before anything; held by: {gpu_holders()})")
            assert used["after"] <= used["before"] + 64, used

    @check
    def deleted():
        c.delete(model)
        try:
            c.show(model)
            raise AssertionError("shown after the delete")
        except ollama.ResponseError as e:
            assert e.status_code == 404, e

    @check
    def every_change_was_an_event():
        t = time.time()
        while time.time() - t < 10 and not any(e["event"] == "deleted" for e in events):
            time.sleep(0.2)
        seen = [e["event"] for e in events]
        for want in ["pull_cancelled", "pulling", "pulled", "loading", "ready", "unloaded", "deleted"]:
            assert want in seen, (want, seen)
        print(f"  events: {[e for i, e in enumerate(seen) if i == 0 or seen[i - 1] != e]}")

    print(f"== {len(failures)} failed")
    return len(failures)


if __name__ == "__main__":
    sys.exit(main())
