#!/usr/bin/env python3
"""Open WebUI (its container, set up as `glyd connect open-webui` says) against `glyd serve`: its model list has the Glyd model through the Ollama connection and the OpenAI one, and a chat through each answers.

    python3 tests/clients/openwebui_check.py http://127.0.0.1:3000 [--tools]

With --tools, a tool of Open WebUI's own (its Tools workspace: a Python function that returns a code word made for the run) is given to a chat through each
connection, as a user turns a tool on for a chat: Open WebUI sends the tool to the model (its native function calling, the default), and the model's call of it must
come back through the connection. Open WebUI runs the tool and asks for the reply in a chat of its own page (a browser's session); to a caller of its API it hands
the call, as this check sees it. Whether the model calls the tool is the model's doing: run it against a model that calls tools.

Open WebUI's first account is its admin: this makes one (a throwaway), so run it on a fresh container.
Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import json
import random
import sys
import time
import traceback

import requests

failures = []
TOOL_ID = "glyd_code_word"
TOOL_SOURCE = '''"""
title: Code word
"""


class Tools:
    def code_word(self) -> str:
        """
        Get the code word of the day.
        """
        return "{word}"
'''


def check(fn):
    try:
        fn()
        print(f"PASS {fn.__name__}")
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()
    return fn


def streamed_text(r):
    """The content of a streamed chat completion, as Open WebUI streams it (OpenAI's chunks), and the names of the tools whose calls went by."""
    text, calls = [], []
    raw = []
    for line in r.iter_lines():
        raw.append(line)
        if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            text.append(delta.get("content") or "")
            calls += [(c.get("function") or {}).get("name") for c in delta.get("tool_calls") or []]
    streamed_text.raw = raw
    return "".join(text), calls


def main():
    base = sys.argv[1].rstrip("/")
    tools = "--tools" in sys.argv[2:]
    for _ in range(240):
        try:
            if requests.get(base + "/health", timeout=3).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        print("FAIL open_webui_did_not_start")
        sys.exit(1)
    s = requests.Session()
    r = s.post(base + "/api/v1/auths/signup", json={"name": "glyd", "email": "glyd@example.com", "password": "glyd-test-password"}, timeout=60)
    assert r.status_code == 200, r.text
    s.headers["Authorization"] = "Bearer " + r.json()["token"]
    models = {}
    # (both connections list the server's one model under the same name, and Open WebUI shows a name once: the OpenAI connection's models are given a prefix,
    # as its connection settings allow, so that each connection's model is listed and can be chosen)
    cfg = s.get(base + "/openai/config", timeout=60).json()
    cfg["OPENAI_API_CONFIGS"] = {"0": {**(cfg.get("OPENAI_API_CONFIGS") or {}).get("0", {}), "prefix_id": "openai"}}
    r = s.post(base + "/openai/config/update", json=cfg, timeout=60)
    assert r.status_code == 200, r.text

    @check
    def the_model_list_has_the_glyd_model_from_both_connections():
        for _ in range(30):
            models.update({m["id"]: m for m in s.get(base + "/api/models", timeout=60).json()["data"]})
            owners = {m.get("owned_by") for m in models.values()}
            if {"ollama", "openai"} <= owners:
                break
            time.sleep(2)
        assert {"ollama", "openai"} <= {m.get("owned_by") for m in models.values()}, json.dumps(list(models.values()))[:2000]

    for owner in ("ollama", "openai"):
        def chat_through(owner=owner):
            ms = [m for m in models.values() if m.get("owned_by") == owner]
            assert ms, owner
            r = s.post(base + "/api/chat/completions", json={"model": ms[0]["id"], "stream": False, "messages": [{"role": "user", "content": "Reply with the single word: pong"}], "max_tokens": 300,
                                                          **({"chat_template_kwargs": {"enable_thinking": False}} if owner == "openai" else {})}, timeout=300)
            assert r.status_code == 200, r.text
            m = r.json()["choices"][0]["message"]["content"]
            assert m and m.strip(), r.text

        chat_through.__name__ = f"chat_through_{owner}"
        check(chat_through)

    @check
    def a_streamed_chat():
        ms = [m for m in models.values() if m.get("owned_by") == "ollama"]
        r = s.post(base + "/api/chat/completions", json={"model": ms[0]["id"], "stream": True, "messages": [{"role": "user", "content": "Count: one two three"}], "max_tokens": 300}, stream=True, timeout=300)
        assert r.status_code == 200, r.text
        events = [l for l in r.iter_lines() if l.startswith(b"data:")]
        assert len(events) > 2 and events[-1].strip() == b"data: [DONE]", events[-3:]

    if tools:
        word = f"glyd-{random.randrange(10**8):08d}"
        r = s.post(base + "/api/v1/tools/create", json={"id": TOOL_ID, "name": "Code word", "content": TOOL_SOURCE.format(word=word), "meta": {"description": "The code word of the day"}}, timeout=60)
        assert r.status_code == 200, r.text
        for owner in ("ollama", "openai"):
            def a_tool_call_through(owner=owner):
                ms = [m for m in models.values() if m.get("owned_by") == owner]
                assert ms, owner
                # (native tools run on Open WebUI's streaming path only)
                r = s.post(base + "/api/chat/completions", json={"model": ms[0]["id"], "stream": True, "tool_ids": [TOOL_ID], "max_tokens": 2000,
                                                              "messages": [{"role": "user", "content": "What is the code word of the day? Call the code_word tool to get it, then say it."}]},
                           stream=True, timeout=600)
                assert r.status_code == 200, r.text
                text, calls = streamed_text(r)
                print(f"  {owner}: calls {calls}; reply {text[-300:]!r}")
                assert "code_word" in calls or word in text, ("no call of the tool came back", streamed_text.raw[-12:])

            a_tool_call_through.__name__ = f"a_tool_call_through_{owner}"
            check(a_tool_call_through)

    print(f"{len(failures)} failed" if failures else "all passed")
    sys.exit(len(failures))


main()
