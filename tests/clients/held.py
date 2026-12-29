"""What the framework checks share (frameworks_check.py, crewai_check.py): the schema their calls and documents are held to, the running of a check, a server that is too busy, and what an error must say.
It needs `httpx` alone, which every client here brings."""
import hashlib
import json
import threading
import time
import traceback

import httpx

# (the values are bounded, as in tiny_check.py: a model that writes random characters ends a free string once in a long while)
CITIES = ("Paris", "Rome", "Oslo")
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
# a call or a document is as long as the weights make it, so the budget is far past what one takes (tiny_check.py)
TOKENS = 1500
SEED = 17
LONG = "word " * 5000
# the key the busy server lets make one request a minute (`policy`)
LIMITED = "one-a-minute"

# what the server says, as a user must read it in whatever the client raises: (status, words)
WRONG_KEY = (401, "Incorrect API key provided")
TOO_LONG = (400, "maximum context length")
QUEUE_FULL = (503, "The request queue is full")
RATE_LIMIT = (429, "Rate limit reached for this API key")

failures = []


def policy():
    """The busy server's `--key-policy`: LIMITED may make one request a minute, every other key any number."""
    return json.dumps({"sha256:" + hashlib.sha256(LIMITED.encode()).hexdigest(): {"requests_per_minute": 1}})


def check(fn):
    t = time.time()
    try:
        fn()
        print(f"PASS {fn.__name__} ({time.time() - t:.1f} s)", flush=True)
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}", flush=True)
        traceback.print_exc()
    return fn


def chain(e):
    """An exception and those it was raised from."""
    seen = []
    while e is not None and e not in seen:
        seen.append(e)
        e = e.__cause__ or e.__context__
    return seen


def refused(fn, what):
    """`fn` raises, and what it raises tells its user the server's words and, somewhere in its chain, the server's status."""
    status, words = what
    try:
        got = fn()
    except Exception as e:
        assert words in str(e), f"the error does not say {words!r}: {type(e).__name__}: {e}"
        codes = [getattr(x, "status_code", None) for x in chain(e)]
        assert status in codes, f"the error does not have the status {status}: {[type(x).__name__ for x in chain(e)]} {codes}"
        print(f"     {status}: {type(e).__name__}: {str(e)[:160]}")
        return e
    raise AssertionError(f"answered: {got!r}")


class Busy:
    """A server of `--users 1 --max-queued-requests 1` that is full while this is held: one reply runs, one waits, and the next request is refused. The reply that runs is made long enough
    to be still running at the end (`ignore_eos`), and that it was is checked, so that a refusal is never one of an idle server missed."""

    def __init__(self, base):
        self.base = base
        self.open = []

    def _body(self):
        return {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 30000, "ignore_eos": True, "stream": True}

    def __enter__(self):
        self.client = httpx.Client(timeout=300)
        self.first = self.client.stream("POST", self.base + "/v1/chat/completions", json=self._body())
        r = self.first.__enter__()
        assert r.status_code == 200, r.read()
        self.lines = r.iter_lines()
        next(self.lines)
        self.waiting = httpx.Client(timeout=300)
        self.thread = threading.Thread(target=self._wait, daemon=True)
        self.thread.start()
        for _ in range(200):
            if self.depth() >= 1:
                return self
            time.sleep(0.05)
        raise AssertionError("the second request does not wait")

    def _wait(self):
        try:
            self.waiting.post(self.base + "/v1/chat/completions", json=self._body())
        except (httpx.HTTPError, RuntimeError):
            pass  # (closed below, as it waits)

    def depth(self):
        for line in httpx.get(self.base + "/metrics").text.splitlines():
            if line.startswith("glyd_queue_depth"):
                return float(line.split()[-1])
        raise AssertionError("no glyd_queue_depth in /metrics")

    def __exit__(self, kind, *_):
        still = self.depth()
        self.waiting.close()
        self.first.__exit__(None, None, None)
        self.client.close()
        self.thread.join(10)
        # (the server lets go of both before the next check)
        for _ in range(200):
            if self.depth() == 0:
                break
            time.sleep(0.05)
        if kind is None:
            assert still >= 1, "the server was not busy to the end: the reply that held it had ended"


def spend(base):
    """LIMITED's request of this minute is made, with enough of the minute left that the next one of the key is refused."""
    for _ in range(3):
        r = httpx.post(base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}, headers={"Authorization": f"Bearer {LIMITED}"}, timeout=300)
        if r.status_code == 200:
            return
        assert r.status_code == 429, r.text
        left = int(r.headers["retry-after"])
        if left > 20:
            return
        time.sleep(left + 1)
    raise AssertionError("the key's minute does not end")


def done():
    print(f"{len(failures)} failed" if failures else "all passed", flush=True)
    raise SystemExit(len(failures))
