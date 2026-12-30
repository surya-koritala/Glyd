#!/usr/bin/env python3
"""The API of every machine of a cluster (`glyd cluster up` and `join`), checked against the reply worked out here. It needs Python alone, and no GPU: the stages are the
development stand-in (starlings-cli built with `test-backend`), whose next token is a digest of every token before it (`fixture-letters` in the model's directory, FIRST and
COUNT), so a token dropped, doubled or out of its place changes all that follow. tests/clients/cluster_up.py starts such a cluster on one computer and runs this.

    python3 tests/clients/cluster_check.py --key-file FILE --letters FIRST COUNT URL [URL ...] [--only NAME]

With `--glyd GLYD --states DIR ... --pages URL ...` what each machine says of the cluster is checked too: `glyd cluster status`, `trace` and `bench`, `GET /v1/cluster` and
what the page is drawn of.
With `--lost` the last machine has just ended, and only what is said of that is checked.

With `--real URL0` in place of `--letters` the stages are the engine's own: a reply is held to what `glyd serve` at URL0 answers for the same model (greedy), and past the
first run, where a prompt read in one go rounds otherwise than a token at a time, each token to the most likely one there after the same tokens.

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import urlsplit

p = argparse.ArgumentParser()
p.add_argument("urls", nargs="+")
p.add_argument("--key-file", required=True)
p.add_argument("--letters", nargs=2, type=int)
p.add_argument("--real")
p.add_argument("--long", type=int, default=2500, help="the tokens of a reply made in several runs")
p.add_argument("--only", action="append", default=[])
p.add_argument("--glyd")
p.add_argument("--states", nargs="+", default=[])
p.add_argument("--pages", nargs="+", default=[])
p.add_argument("--lost", action="store_true")
args = p.parse_args()
with open(args.key_file) as f:
    TOKEN = f.read().strip()
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
failures = []


def check(fn, lost=False):
    if lost != args.lost or args.only and not any(o in fn.__name__ for o in args.only):
        return fn
    began = time.time()
    try:
        fn()
        print(f"PASS {fn.__name__} ({time.time() - began:.1f} s)", flush=True)
    except Exception as e:
        failures.append(fn.__name__)
        where = traceback.extract_tb(e.__traceback__)[-1]
        print(f"FAIL {fn.__name__}: line {where.lineno}: {str(e)[:900]}", flush=True)
    return fn


def open_request(url, path, body=None, token=TOKEN, timeout=120, method=None, headers=None):
    at = urlsplit(url)
    c = http.client.HTTPConnection(at.hostname, at.port, timeout=timeout)
    head = {"Content-Type": "application/json", **(headers or {})}
    if token:
        head["Authorization"] = f"Bearer {token}"
    c.request(method or ("GET" if body is None else "POST"), path, None if body is None else json.dumps(body), head)
    return c, c.getresponse()


def ask(url, path, body=None, **how):
    """(status, headers, text) of one request."""
    c, r = open_request(url, path, body, **how)
    text = r.read().decode()
    c.close()
    return r.status, r.headers, text


def ok(url, path, body=None, **how):
    status, _, text = ask(url, path, body, **how)
    assert status == 200, f"{path}: {status}: {text}"
    return json.loads(text)


def data(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]


def digest(tokens):
    d = 0x811C9DC5
    for t in tokens:
        for b in t.to_bytes(4, "little"):
            d = ((d ^ b) * 0x01000193) & 0xFFFFFFFF
    return d


def letters(url):
    """The text of each id the stand-in draws."""
    first, count = args.letters
    return {i: ok(url, "/v1/glyd/detokenize", {"tokens": [i]})["prompt"] for i in range(first, first + count)}


TEXT = {}


def told(prompt, n):
    """The first `n` tokens of the reply to the ids `prompt`, as text."""
    if not TEXT:
        TEXT.update(letters(args.urls[0]))
        assert all(len(t) == 1 for t in TEXT.values()), TEXT
    first, count = args.letters
    d, out = digest(prompt), []
    for _ in range(n):
        t = first + d % count
        out.append(TEXT[t])
        for b in t.to_bytes(4, "little"):
            d = ((d ^ b) * 0x01000193) & 0xFFFFFFFF
    return "".join(out)


def ids(messages, thinking):
    body = {"messages": messages, "add_generation_prompt": True, "return_tokens": True, "chat_template_kwargs": {"enable_thinking": thinking}}
    return ok(args.urls[0], "/v1/glyd/tokenize", body)["tokens"]


def right(words, n, thinking=False):
    """The reply to `words` in a chat: worked out, or what one computer answers."""
    messages = [{"role": "user", "content": words}]
    if args.letters:
        return told(ids(messages, thinking), n)
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": thinking}}
    m = ok(args.real, "/v1/chat/completions", body, token=None)["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + (m.get("content") or "")


# Each API's request for `n` tokens after `words`, no thinking, and how its reply is read: (text, tokens it counts, how it ended).
def chat(words, n, stream):
    b = {"messages": [{"role": "user", "content": words}], "max_tokens": n, "temperature": 0, "stream": stream, **NOTHINK}
    return "/v1/chat/completions", {**b, "stream_options": {"include_usage": True}} if stream else b


def read_chat(text, stream):
    if not stream:
        v = json.loads(text)
        c = v["choices"][0]
        return c["message"]["content"], v["usage"]["completion_tokens"], c["finish_reason"]
    assert text.rstrip().endswith("data: [DONE]"), text[-300:]
    chunks = data(text)
    choices = [c for v in chunks for c in v["choices"]]
    ends = [c["finish_reason"] for c in choices if c.get("finish_reason")]
    return "".join(c["delta"].get("content") or "" for c in choices), chunks[-1]["usage"]["completion_tokens"], ",".join(ends)


def responses(words, n, stream):
    return "/v1/responses", {"input": words, "max_output_tokens": n, "temperature": 0, "stream": stream, "reasoning": {"effort": "none"}}


def read_responses(text, stream):
    if stream:
        events = data(text)
        said = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        numbers = [e["sequence_number"] for e in events]
        assert numbers == list(range(len(numbers))), numbers[:20]
        v = events[-1]["response"]
    else:
        v = json.loads(text)
        said = "".join(c["text"] for o in v["output"] if o["type"] == "message" for c in o["content"])
    ended = {"max_output_tokens": "length"}.get((v.get("incomplete_details") or {}).get("reason"), v["status"])
    return said, v["usage"]["output_tokens"], ended


def messages(words, n, stream):
    return "/v1/messages", {"messages": [{"role": "user", "content": words}], "max_tokens": n, "temperature": 0, "stream": stream, "thinking": {"type": "disabled"}}


def read_messages(text, stream):
    if not stream:
        v = json.loads(text)
        said, used, ended = "".join(b.get("text", "") for b in v["content"]), v["usage"]["output_tokens"], v["stop_reason"]
    else:
        events = data(text)
        assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop", events[-1]
        said = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
        last = [e for e in events if e["type"] == "message_delta"][-1]
        used, ended = last["usage"]["output_tokens"], last["delta"]["stop_reason"]
    return said, used, {"max_tokens": "length"}.get(ended, ended)


def ollama_chat(words, n, stream):
    return "/api/chat", {"messages": [{"role": "user", "content": words}], "think": False, "stream": stream, "options": {"num_predict": n, "temperature": 0}}


def ollama_generate(words, n, stream):
    return "/api/generate", {"prompt": words, "think": False, "stream": stream, "options": {"num_predict": n, "temperature": 0}}


def read_ollama(text, _stream):
    lines = [json.loads(line) for line in text.splitlines() if line]
    said = "".join((v.get("message") or {}).get("content", "") + v.get("response", "") for v in lines)
    return said, lines[-1]["eval_count"], lines[-1]["done_reason"]


APIS = [(chat, read_chat), (responses, read_responses), (messages, read_messages), (ollama_chat, read_ollama), (ollama_generate, read_ollama)]


def replies(url, api, words, n, stream, token=TOKEN):
    make, read = api
    path, body = make(words, n, stream)
    status, _, text = ask(url, path, body, token=token)
    assert status == 200, f"{path}: {status}: {text}"
    return read(text, stream)


def same(got, want, what):
    if got == want:
        return
    at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    raise AssertionError(f"{what}: {len(got)} letters where {len(want)} are right; they part at letter {at}: {got[max(0, at - 10):at + 20]!r} for {want[max(0, at - 10):at + 20]!r}")


def whole(url, api, words, n, stream):
    """The reply of `n` tokens is the right one, its count and its end with it. (A random model may end sooner by itself: it then ends there on one computer too.)"""
    said, used, ended = replies(url, api, words, n, stream)
    want = (right(words, n), n, "length") if args.letters else replies(args.real, api, words, n, stream, token=None)
    what = f"{url} {api[0].__name__} {'streamed' if stream else 'whole'}"
    same(said, want[0], what)
    assert (used, ended) == want[1:], f"{what}: {used} tokens, {ended}, where {want[1:]} is right"


@check
def every_machine_lists_the_model_and_is_ready():
    names = set()
    for url in args.urls:
        listed = [m["id"] for m in ok(url, "/v1/models")["data"]]
        assert len(listed) == 1 and "/" in listed[0], listed
        names.add(tuple(listed))
        assert ok(url, "/ready", token=None)["status"] == "ready"
        assert ask(url, "/health", token=None)[0] == 200
        tags = [m["name"] for m in ok(url, "/api/tags")["models"]]
        assert tags, tags
        ok(url, "/api/show", {"model": tags[0]})
        assert ok(url, "/api/version")["version"]
    assert len(names) == 1, names


@check
def every_api_says_the_right_reply_on_every_machine():
    for i, url in enumerate(args.urls):
        for api in APIS:
            for stream in (False, True):
                whole(url, api, f"Tell machine {i} of the sea", 60, stream)


@check
def a_completion_is_of_its_own_prompt():
    words = "Once upon a time"
    for url in args.urls:
        v = ok(url, "/v1/completions", {"prompt": words, "max_tokens": 40, "temperature": 0, "return_token_ids": True})
        c = v["choices"][0]
        if args.letters:
            same(c["text"], told(c["prompt_token_ids"], 40), url)
        else:
            same(c["text"], ok(args.real, "/v1/completions", {"prompt": words, "max_tokens": 40, "temperature": 0}, token=None)["choices"][0]["text"], url)
        assert v["usage"]["completion_tokens"] == len(c["token_ids"]) and (len(c["token_ids"]) == 40 or args.real), v["usage"]


@check
def the_thinking_is_told_apart():
    for url in args.urls:
        body = {"messages": [{"role": "user", "content": "Think of it"}], "max_tokens": 50, "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}}
        m = ok(url, "/v1/chat/completions", body)["choices"][0]["message"]
        assert m["reasoning_content"] and not m.get("content"), m
        same(m["reasoning_content"], right("Think of it", 50, True).strip(), url)


def a_reply_of_several_runs_has_every_token_once():
    for url in args.urls:
        for api in APIS[:3]:
            for stream in (False, True):
                whole(url, api, "A long tale", args.long, stream)


def a_stop_string_is_found_where_two_runs_meet():
    want = right("A long tale", args.long)
    # (a run of the coordinator's makes 1,024 tokens at most: letters 1020 to 1028 are of two)
    stop = want[1020:1028]
    until = want.index(stop)
    for url in args.urls:
        for stream in (False, True):
            path, body = chat("A long tale", args.long, stream)
            status, _, text = ask(url, path, {**body, "stop": [stop]})
            assert status == 200, text
            said, _, ended = read_chat(text, stream)
            same(said, want[:until], f"{url} streamed: {stream}")
            assert ended == "stop", ended


def every_token_of_a_long_reply_is_one_computers_too():
    """Each token of a reply of several runs is the most likely one at `glyd serve` after the tokens before it, or as likely but for the rounding."""
    for url in args.urls:
        body = {"prompt": "A long tale", "max_tokens": args.long, "temperature": 0, "ignore_eos": True, "return_token_ids": True}
        made = ok(url, "/v1/completions", body)
        assert made["usage"]["completion_tokens"] == args.long, made["usage"]
        made = made["choices"][0]
        prompt, own = made["prompt_token_ids"], made["token_ids"]
        assert len(own) == args.long, len(own)
        read = {"prompt": prompt + own, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1}
        seen = ok(args.real, "/v1/completions", read, token=None)["choices"][0]["prompt_logprobs"][len(prompt) :]
        less = [max(p["logprob"] for p in at.values()) - at[str(t)]["logprob"] for t, at in zip(own, seen, strict=True)]
        off = [(i, round(x, 3)) for i, x in enumerate(less) if x > 0.05]
        assert not off, f"{url}: {len(off)} tokens of {args.long} are not the likely ones there; the first (place, by how much): {off[:4]}"


if args.letters:
    check(a_reply_of_several_runs_has_every_token_once)
    check(a_stop_string_is_found_where_two_runs_meet)
else:
    check(every_token_of_a_long_reply_is_one_computers_too)


@check
def many_at_once_have_each_their_own_reply():
    faults, threads = [], []

    def one(k):
        try:
            said, used, _ = replies(args.urls[k % len(args.urls)], APIS[0], f"Client {k}", 80, True)
            assert used == 80 or args.real, used
            same(said, wants[k], f"client {k}")
        except Exception as e:
            faults.append(f"client {k}: {e}")

    wants = [right(f"Client {k}", 80) for k in range(24)]
    for k in range(24):
        threads.append(threading.Thread(target=one, args=(k,)))
        threads[-1].start()
    for t in threads:
        t.join()
    assert not faults, f"{len(faults)} of 24: {faults[0]}"


@check
def short_requests_that_follow_one_another_are_all_answered():
    """Every run makes connections of its own between the machines, and a port counts those of a second: a request past that count waits or is taken, and never fails. (One
    that is lost and asked for again is answered too: cluster_up.py looks for those in the machines' logs.)"""
    want = right("Short", 1)
    for url in args.urls:
        for k in range(120):
            try:
                said, _, _ = replies(url, APIS[0], "Short", 1, False)
            except AssertionError as e:
                raise AssertionError(f"{url}, short request {k + 1} of 120: {e}") from None
            same(said, want, f"{url}, short request {k + 1} of 120")


@check
def a_client_that_leaves_makes_room():
    for url in args.urls:
        for _ in range(3):
            path, body = chat("A long tale", args.long, True)
            c, r = open_request(url, path, body)
            r.read(400)
            c.sock.shutdown(socket.SHUT_RDWR) if c.sock else None
            r.close()
            c.close()
        began = time.time()
        said, _, _ = replies(url, APIS[0], "After them", 20, False)
        same(said, right("After them", 20), url)
        assert time.time() - began < 20, f"the next reply took {time.time() - began:.0f} s"


@check
def a_token_is_asked_for_everywhere():
    for url in args.urls:
        for api in APIS:
            path, body = api[0]("Hello", 5, False)
            for wrong in (None, "0" * 64, "x"):
                status, head, text = ask(url, path, body, token=wrong)
                assert status == 401 and "Bearer" in head.get("WWW-Authenticate", ""), f"{path}: {status} {text}"
        assert ask(url, "/v1/models", token=None)[0] == 401
        status, _, text = ask(url, "/v1/models", headers={"Origin": "https://example.com"})
        assert status == 403, f"{status} {text}"


@check
def what_a_cluster_does_not_do_is_said():
    path, body = chat("Hello", 20, False)
    tool = {"type": "function", "function": {"name": "look", "parameters": {"type": "object", "properties": {"at": {"type": "string"}}}}}
    for more in (
        {"response_format": {"type": "json_object"}},
        {"tools": [tool], "tool_choice": "required"},
        {"logprobs": True},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"repetition_penalty": 1.2},
        {"logit_bias": {"5": 2}},
    ):
        status, _, text = ask(args.urls[-1], path, {**body, **more})
        assert status == 400 and "not supported by a cluster yet" in text, f"{more}: {status} {text}"
    assert ask(args.urls[-1], path, {**body, "tools": [tool]})[0] == 200
    status, _, text = ask(args.urls[-1], "/v1/embeddings", {"input": "Hello"})
    assert status >= 400, text
    status, _, text = ask(args.urls[-1], path, {**body, "messages": [{"role": "user", "content": "x" * 9000}]})
    assert status == 400 and "context" in text, f"{status} {text}"


@check
def the_prompt_is_counted_before_it_is_run():
    for url in args.urls:
        counted = ok(url, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "Count me"}]})["input_tokens"]
        v = ok(url, "/v1/messages", {"messages": [{"role": "user", "content": "Count me"}], "max_tokens": 1})
        assert v["usage"]["input_tokens"] == counted, (v["usage"], counted)


def status(state, *more):
    """What `glyd cluster status` says on the machine that keeps `state`."""
    r = subprocess.run([args.glyd, "cluster", "--state-dir", state, "status", *more], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    return r.stdout


def paged(page, secret=None):
    """The record a machine's page is drawn of: (status, record)."""
    url, _, key = page.partition("/#k=")
    code, _, text = ask(url, "/ui/v1/state", token=None, headers={"X-Starlings-UI": secret or key})
    return code, json.loads(text) if code == 200 else text


def views():
    """The cluster as every machine says it, each way there is to ask; the coordinator's own port too, where `cluster_up.py` says which ports the cluster has."""
    base = os.environ.get("STARLINGS_TEST_PORT_BASE")
    for url in [*args.urls, *([f"http://127.0.0.1:{int(base) + 8}"] if base else [])]:
        yield f"GET /v1/cluster at {url}", ok(url, "/v1/cluster")
    for state in args.states:
        yield f"status in {state}", json.loads(status(state, "--json"))
    for page in args.pages:
        code, state = paged(page)
        assert code == 200 and not state.get("fault"), (code, state)
        yield f"the page at {page.partition('#')[0]}", state["view"]


def steady(view):
    """What does not change from one second to the next."""
    machines = [(m["nodes"], m["facts"]["name"], m["facts"]["release"], m["state"]) for m in view["machines"]]
    return view["cluster"], view["release"], machines, [{k: v for k, v in m.items() if k not in ("running", "waiting")} for m in view["models"]]


@check
def every_machine_shows_the_same_cluster():
    seen = {}
    for who, view in views():
        seen[who] = steady(view)
        assert len(view["machines"]) == len(args.urls), (who, view["machines"])
        # (a key shows no machine's address: the machines' own ways do)
        told = ["address" in n for m in view["machines"] for n in m["facts"].get("networks", [])]
        assert told and set(told) == {not who.startswith("GET ")}, (who, view["machines"])
        for k, m in enumerate(sorted(view["machines"], key=lambda m: m["facts"]["name"])):
            f = m["facts"]
            assert m["state"] == "alive" and f["name"] == f"machine{k + 1}" and m["heard_ms"] < 12_000, (who, m)
            assert 0 < f["memory"]["free"] <= f["memory"]["total"] and f["disk"]["free"] > 0 and f["release"] == view["release"], (who, f)
            assert [(g["name"], g["memory"]["total"], g["load"], g["heat"], g["watts"]) for g in f["gpus"]] == [("NVIDIA L4", 24576 << 20, 30 + k, 41, 23)], (who, f["gpus"])
        (model,) = view["models"]
        assert model["phase"] == {"state": "ready"} and model["sessions"] >= 1 and model["context"] >= 1024, (who, model)
        at = 0
        for part in model["parts"]:
            assert part["layers"][0] == at < part["layers"][1] and part["bytes"] > 0 and part["ready"], (who, model)
            assert part["node"] in view["machines"][part["machine"]]["nodes"], (who, part)
            at = part["layers"][1]
        assert at == model["layers"], (who, model)
        assert len({p["machine"] for p in model["parts"]}) == len(args.urls), (who, model)
        listed = ok(args.urls[0], "/v1/models")["data"][0]["id"]
        assert listed.startswith(model["model"]), (listed, model["model"])
    first = next(iter(seen.values()))
    for who, view in seen.items():
        assert view == first, f"{who}: {view} is not {first}"
    for state in args.states:
        said = status(state)
        assert "ready" in said and all(f"machine{k + 1}" in said for k in range(len(args.urls))) and "NVIDIA L4" in said, said


@check
def a_request_is_seen_while_it_runs():
    """The coordinator makes its record anew each second, and a reply here can be shorter than that: one follows another until every way there is to ask has shown it."""
    path, body = chat("Count for a while", args.long, True)
    done, codes = threading.Event(), []

    def client():
        while not done.is_set():
            codes.append(ask(args.urls[-1], path, body)[0])

    runs = threading.Thread(target=client)
    runs.start()
    try:
        end, shown, ways = time.time() + 60, set(), {who for who, _ in views()}
        while shown != ways and time.time() < end:
            shown |= {who for who, view in views() if view["models"][0]["running"] == 1}
    finally:
        done.set()
        runs.join()
    assert set(codes) == {200}, codes
    assert shown == ways, f"never shown by {sorted(ways - shown)}, of {len(codes)} replies"
    end = time.time() + 60
    while (left := ok(args.urls[0], "/v1/cluster")["models"][0]["running"]) and time.time() < end:
        time.sleep(0.5)
    assert left == 0, left


@check
def the_cluster_is_shown_to_who_holds_a_key():
    for url in args.urls:
        for wrong in (None, "0" * 64, "x"):
            code, head, text = ask(url, "/v1/cluster", token=wrong)
            assert code == 401 and "Bearer" in head.get("WWW-Authenticate", "") and "machine1" not in text, f"{code} {text}"
        code, _, text = ask(url, "/v1/cluster", headers={"Origin": "https://example.com"})
        assert code == 403, f"{code} {text}"
    for page in args.pages:
        for wrong in ("x", "0" * 64):
            code, text = paged(page, wrong)
            assert code in (401, 403) and "machine1" not in text, (code, text)
        code, _, text = ask(page.partition("/#k=")[0], "/ui/v1/state", token=None, headers={"X-Starlings-UI": page.partition("/#k=")[2], "Host": "example.com"})
        assert code in (400, 401, 403, 421) and "machine1" not in text, (code, text)


def cluster(state, *words, url=None, code=0, **env):
    """What `glyd cluster WORDS` says on the machine that keeps `state`, whose API is at `url`."""
    env = {**os.environ, **({"STARLINGS_TEST_FRONT_PORT": url.rpartition(":")[2]} if url else {}), **env}
    r = subprocess.run([args.glyd, "cluster", "--state-dir", state, *words], capture_output=True, text=True, timeout=300, check=False, env=env)
    assert r.returncode == code, (words, r.returncode, r.stdout, r.stderr)
    return r.stdout if code == 0 else r.stderr


def counted(steps):
    """The entries of a stage's steps: (steps, from, waited, queued, engine, sent), times in ms."""
    digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    numbers = [sum(digits.index(c) << (6 * k) for k, c in enumerate(steps[i : i + 4])) for i in range(0, len(steps), 4)]
    return [(e[0], *(n / 100 for n in e[1:])) for e in (numbers[i : i + 6] for i in range(0, len(numbers), 6))]


@check
def a_request_s_time_is_told_where_it_may_be():
    """A long reply asked at each machine: one trace, the same to the operator of the machine that coordinates and to the key's holder on any, with every token, step and machine,
    and no word of what was said; a machine that joined shows none without the key."""
    own = [() if k == 0 else ("--key-file", args.key_file) for k in range(len(args.states))]
    word = "quokka"
    for at, url in enumerate(args.urls):
        path, body = chat(f"Count for the {word} of machine {at}", args.long, False)
        reply = ok(url, path, body)
        name, usage = reply["id"], reply["usage"]
        seen = {f"GET at {u}": ok(u, f"/v1/cluster/traces/{name}") for u in args.urls}
        seen.update({f"trace in {state}": json.loads(cluster(state, "trace", name, "--json", *key)) for state, key in zip(args.states, own)})
        trace = next(iter(seen.values()))
        for who, other in seen.items():
            assert other == trace, f"{who}: {other} is not {trace}"
        assert (trace["id"], trace["prompt_tokens"], trace["tokens"], trace["end"]) == (name, usage["prompt_tokens"], usage["completion_tokens"], "length"), trace
        text = json.dumps(trace)
        assert word not in text and "Count" not in text and reply["choices"][0]["message"]["content"][:20] not in text, trace
        made = 0
        for run in trace["runs"]:
            assert run["before"] == made and 0 < run["tokens"] <= 1024 and not run["lost"], run
            made += run["tokens"]
            begun = run["from_ms"] + run["waited_ms"]
            end = begun + run["setup_ms"] + run["ran_ms"]
            assert sorted(s["machine"] for s in run["stages"]) == [f"machine{k + 1}" for k in range(len(args.urls))], run
            layer = 0
            for stage in run["stages"]:
                assert stage["layers"][0] == layer < stage["layers"][1], run
                layer = stage["layers"][1]
                steps = counted(stage["steps"])
                assert sum(s[0] for s in steps) == stage["prompt_steps"] + run["tokens"] - 1 and stage["prompt_steps"] > 0, stage
                ends = [s[1] + sum(s[2:]) for s in steps]
                assert all(a <= b[1] + 0.1 for a, b in zip(ends, steps[1:])), f"two steps at once: {steps}"
                assert begun <= stage["from_ms"] + stage["off_ms"] and stage["from_ms"] - stage["off_ms"] + ends[-1] <= end + 1, (stage, end)
        assert made == trace["tokens"] and len(trace["runs"]) >= args.long // 1024, trace
        for state, page, keyed in zip(args.states, args.pages, own):
            first = cluster(state, "trace", "last", *keyed).splitlines()[0]
            assert first.startswith(name + ": "), first
            listed = cluster(state, "trace", *keyed)
            assert name in listed.splitlines()[1] and ", in " in listed.splitlines()[1], listed
            where, _, key = page.partition("/#k=")
            if keyed:
                for words in ((), ("last",), (name,)):
                    refused = cluster(state, "trace", *words, code=1)
                    assert "the machine that coordinates" in refused and "--key-file" in refused and name not in refused, refused
                for path in ("/ui/v1/traces", f"/ui/v1/traces/{name}"):
                    code, _, text = ask(where, path, token=None, headers={"X-Starlings-UI": key})
                    assert code == 403 and "the machine that coordinates" in text and name not in text, (code, text)
                continue
            assert "without it" in cluster(state, "trace", "--key-file", args.key_file, code=1)
            shown = ok(where, f"/ui/v1/traces/{name}", token=None, headers={"X-Starlings-UI": key})
            assert [s["steps"] for s in shown["runs"][0]["stages"]] == [sum(e[0] for e in counted(s["steps"])) for s in trace["runs"][0]["stages"]], shown
            assert all(part["engine"] > 0 for run in shown["runs"] for s in run["stages"] for part in s["spent"]), shown
            assert ok(where, "/ui/v1/traces", token=None, headers={"X-Starlings-UI": key})[0]["id"] == name
            code, _, text = ask(where, "/ui/v1/traces", token=None)
            assert code == 401 and name not in text, (code, text)
            code, _, text = ask(where, "/ui/v1/traces", token=None, headers={"X-Starlings-UI": key, "Host": "example.com"})
            assert code != 200 and name not in text, (code, text)
        for path in ("/v1/cluster/traces", f"/v1/cluster/traces/{name}"):
            for wrong in (None, "0" * 64):
                code, _, text = ask(url, path, token=wrong)
                assert code == 401 and name not in text, (code, text)
        assert ask(url, "/v1/cluster/traces/chatcmpl-none")[0] == 404
    wrong = os.path.join(args.states[-1], "wrong-key")
    with open(wrong, "w") as f:
        f.write("0" * 64)
    assert "not a token of this cluster" in cluster(args.states[-1], "trace", "--key-file", wrong, code=1)
    for state, keyed in zip(args.states, own):
        assert "no request" in cluster(state, "trace", "chatcmpl-none", *keyed, code=1)
        file = os.path.join(state, "trace.json")
        cluster(state, "trace", name[:24], "--chrome", file, *keyed)
        assert os.stat(file).st_mode & 0o77 == 0, oct(os.stat(file).st_mode)
        with open(file) as f:
            drawn = json.load(f)["traceEvents"]
        rows = [e["args"]["name"] for e in drawn if e["ph"] == "M"]
        assert len(rows) == 1 + len(args.urls) and all(any(f"machine{k + 1} " in r for r in rows) for k in range(len(args.urls))), rows
        assert "File exists" in cluster(state, "trace", name, "--chrome", file, *keyed, code=1)
        os.remove(file)


@check
def a_bench_says_what_it_was_measured_on():
    """The bench of the program itself on each machine, two results side by side, and no key and no address in one."""
    files = []
    for k, (url, state) in enumerate(zip(args.urls, args.states)):
        files.append(os.path.join(state, f"bench-{k}.json"))
        own = () if k == 0 else ("--key-file", args.key_file)
        if own:
            assert "--key-file" in cluster(state, "bench", "--loads", "short:1", url=url, code=1)
        cluster(state, "bench", "--loads", "short:1,short:2", "--runs", "2", "--max-tokens", "24", "--eval", "tools", "--out", files[k], *own, url=url)
        with open(files[k]) as f:
            text = f.read()
        assert TOKEN not in text, "the key is in the result"
        result = json.loads(text)
        machines = [m["name"] for m in result["cluster"]["machines"]]
        assert sorted(machines) == [f"machine{n + 1}" for n in range(len(args.urls))], machines
        assert [p["machine"] for p in result["cluster"]["models"][0]["parts"]] and not any(m.get("nodes") for m in result["cluster"]["machines"]), result["cluster"]
        assert [(c["conc"], c["errors"]) for c in result["cells"]] == [(1, 0), (2, 0)], result["cells"]
        assert all(len(c["cluster"]["machines"]) == len(args.urls) for c in result["cells"]), result["cells"]
        assert all(c["decode_tps_per_user"]["median"] > 0 for c in result["cells"]), result["cells"]
        # (letters without a sense call no tool; but every request with tools and with earlier calls is one the cluster answers, in each of the three forms)
        asked = result["quality"]["tools"]
        assert asked["problems"] == 36 and not asked["failed"], (asked["problems"], asked["failed"])
        assert len(asked["wrong"]) == 36 - asked["correct"] and all(w["why"] for w in asked["wrong"]), asked
    said = cluster(args.states[0], "bench", "--compare", files[0], files[-1])
    assert "short x1" in said and "short x2" in said and "machine1" in said and "right answers" in said, said
    assert "--eval" in cluster(args.states[0], "bench", "--quality", code=1)
    with open(files[0]) as f:
        other = json.load(f)
    other["cluster"]["models"][0]["model"] = "another/model"
    with open(files[0] + ".other", "w") as f:
        json.dump(other, f)
    assert "not of the same model" in cluster(args.states[0], "bench", "--compare", files[0], files[0] + ".other", code=1)


@check
def other_programs_are_told_how_to_ask():
    """`glyd connect` finds the cluster at each machine as it finds any server of this account, and says its address and model, never its key."""
    for url in args.urls:
        port = url.rpartition(":")[2]
        for tool, line in (("anthropic", f"ANTHROPIC_BASE_URL={url}\n"), ("openai", f"OPENAI_BASE_URL={url}/v1")):
            r = subprocess.run([args.glyd, "connect", tool, "--port", port], capture_output=True, text=True, timeout=60, check=False, env={**os.environ, "GLYD_API_KEY": TOKEN})
            said = r.stdout + r.stderr
            assert r.returncode == 0 and line in r.stdout and f"the server at {url} serves " in r.stderr and TOKEN not in said, said


def a_lost_machine_is_told():
    """The last machine ended: the others say which, and that the model does not run."""
    gone, end, view = f"machine{len(args.urls)}", time.time() + 60, {}
    while time.time() < end:
        view = ok(args.urls[0], "/v1/cluster")
        lost = [m for m in view["machines"] if m["facts"]["name"] == gone and m["state"] == "silent"]
        if lost and view["models"] and view["models"][0]["phase"]["state"] == "lost":
            break
        time.sleep(0.5)
    else:
        raise AssertionError(view)
    names = [view["machines"][at]["facts"]["name"] for at in view["models"][0]["phase"]["machines"]]
    assert names == [gone], view["models"][0]["phase"]
    said = status(args.states[0])
    assert f"{gone} does not answer" in said and "silent for" in said, said


check(a_lost_machine_is_told, lost=True)

print(f"{len(failures)} failed: {', '.join(failures)}" if failures else "0 failed")
sys.exit(len(failures))
