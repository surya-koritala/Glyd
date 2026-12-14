#!/usr/bin/env python3
"""The HTTP tests of the Open Responses compliance suite (openresponses/openresponses, bin/compliance-test.ts: basic-response, system-prompt, tool-calling, multi-turn, streaming-response, and image-input where the
model reads images), run in Python against a running `glyd serve`: each response, and each event of a stream, is checked against the specification's OpenAPI schema (tests/clients/openresponses/openapi.json, release 2026-04-24).
Beside them, a stored response read back by its id (`GET /v1/responses/ID`), one gone on from (`previous_response_id`), one run in the background
(`background: true`) and read by its id until it ends, and one cancelled as it runs, are checked against the same schema; another key finds none of them.
The suite's WebSocket and compaction tests are not run.

    pip install requests jsonschema
    python3 tests/clients/openresponses_check.py http://127.0.0.1:8238 [--key KEY] [--images]

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import json
import os
import sys
import time
import traceback

import requests
from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "openresponses", "openapi.json")))
failures = []
NOTHINK = {"reasoning": {"effort": "none"}}


DEFS = json.loads(json.dumps(SPEC["components"]["schemas"]).replace("#/components/schemas/", "#/$defs/"))


def validator(name):
    return Draft202012Validator({"$ref": f"#/$defs/{name}", "$defs": DEFS})


def errors(v, doc):
    out = []
    for e in sorted(v.iter_errors(doc), key=lambda e: list(e.path)):
        out.append("/".join(str(p) for p in e.path) + ": " + e.message[:200])
    return out[:12]


def check(fn):
    try:
        fn()
        print(f"PASS {fn.__name__}")
    except Exception:
        failures.append(fn.__name__)
        print(f"FAIL {fn.__name__}")
        traceback.print_exc()
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--key", default="none")
    ap.add_argument("--images", action="store_true")
    a = ap.parse_args()
    url = a.base.rstrip("/") + "/v1/responses"
    h = {"Authorization": f"Bearer {a.key}"}
    resource = validator("ResponseResource")
    stream_events = {}
    for k, s in SPEC["components"]["schemas"].items():
        t = s.get("properties", {}).get("type", {}).get("enum") or ([s["properties"]["type"]["const"]] if "const" in s.get("properties", {}).get("type", {}) else None)
        if k.endswith("StreamingEvent") and t:
            stream_events[t[0]] = validator(k)

    def post(body):
        r = requests.post(url, json={"model": "m", **body}, headers=h, timeout=300)
        assert r.status_code == 200, r.text
        return r.json()

    def whole(name, body, output_type=None):
        def run():
            d = post({**NOTHINK, "max_output_tokens": 300, **body})
            e = errors(resource, d)
            assert not e, e
            assert d["output"], d
            if output_type:
                assert any(i["type"] == output_type for i in d["output"]), [i["type"] for i in d["output"]]
            else:
                assert d["status"] == "completed", d["status"]

        run.__name__ = name
        check(run)

    msg = lambda role, content: {"type": "message", "role": role, "content": content}
    whole("basic_response", {"input": [msg("user", "Say hello in exactly 3 words.")]})
    whole("system_prompt", {"input": [msg("system", "You are a pirate. Always respond in pirate speak."), msg("user", "Say hello.")]})
    whole("multi_turn", {"input": [msg("user", "My name is Alice."), msg("assistant", "Hello Alice! Nice to meet you. How can I help you today?"), msg("user", "What is my name?")]})
    whole("tool_calling", {"input": [msg("user", "What's the weather like in San Francisco?")], "tool_choice": "required", "tools": [{
        "type": "function", "name": "get_weather", "description": "Get the current weather for a location",
        "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"}}, "required": ["location"]}}]}, "function_call")
    if a.images:
        whole("image_input", {"input": [msg("user", [{"type": "input_text", "text": "What do you see in this image? Answer in one sentence."}, {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}])]})

    @check
    def stored_response():
        # (not the suite's: a response is kept where `store` is not false, and read back by its id it is the same object, which holds to the schema too)
        d = post({**NOTHINK, "max_output_tokens": 300, "input": [msg("user", "Say hello in exactly 3 words.")]})
        assert d["store"] is True, d["store"]
        r = requests.get(f"{url}/{d['id']}", headers=h, timeout=60)
        assert r.status_code == 200, r.text
        e = errors(resource, r.json())
        assert not e, e
        assert r.json() == d

    def get(path, key=None):
        return requests.get(f"{url}/{path}", headers={"Authorization": f"Bearer {key or a.key}"}, timeout=60)

    @check
    def continued_response():
        # (not the suite's: previous_response_id goes on from a kept response; the second turn's prompt holds the first's, its input items are its own)
        first = post({**NOTHINK, "max_output_tokens": 64, "input": [msg("user", "Remember the word banana. Reply OK.")]})
        second = post({**NOTHINK, "max_output_tokens": 64, "previous_response_id": first["id"], "input": [msg("user", "Which word?")]})
        for d in (first, second):
            e = errors(resource, d)
            assert not e, e
        assert second["previous_response_id"] == first["id"] and second["usage"]["input_tokens"] > first["usage"]["input_tokens"], second["usage"]
        items = get(f"{second['id']}/input_items").json()
        said = [i["content"] if isinstance(i["content"], str) else i["content"][0]["text"] for i in items["data"]]
        assert items["object"] == "list" and said == ["Which word?"], items

    @check
    def another_key_finds_nothing():
        # (not the suite's: a response is found by the key that made it alone; a server with a key of its own refuses another key first, 401)
        d = post({**NOTHINK, "max_output_tokens": 16, "input": [msg("user", "Say hello.")]})
        other = a.key + "-other"
        for r in (get(d["id"], other), get(f"{d['id']}/input_items", other),
                  requests.post(f"{url}/{d['id']}/cancel", headers={"Authorization": f"Bearer {other}"}, timeout=60),
                  requests.delete(f"{url}/{d['id']}", headers={"Authorization": f"Bearer {other}"}, timeout=60),
                  requests.post(url, json={"model": "m", "previous_response_id": d["id"], "input": "Again."}, headers={"Authorization": f"Bearer {other}"}, timeout=60)):
            assert r.status_code in (401, 404), (r.status_code, r.text)
        r = get(d["id"])
        assert r.status_code == 200 and r.json() == d, r.text

    @check
    def background_response_and_cancel():
        # (not the suite's: `background: true` is answered queued and read by its id until it ends; a long one is cancelled; every object holds to the schema)
        d = post({**NOTHINK, "max_output_tokens": 16, "background": True, "input": [msg("user", "Say hello.")]})
        assert d["status"] == "queued" and d["background"] is True, d
        for _ in range(600):
            d = get(d["id"]).json()
            if d["status"] not in ("queued", "in_progress"):
                break
            time.sleep(0.1)
        e = errors(resource, d)
        assert not e and d["status"] in ("completed", "incomplete") and d["output"], (e, d["status"])
        long = post({**NOTHINK, "max_output_tokens": 3000, "background": True, "input": [msg("user", "Count from 1 to 10000, one number a line.")]})
        r = requests.post(f"{url}/{long['id']}/cancel", headers=h, timeout=60)
        assert r.status_code == 200 and r.json()["status"] == "cancelled", r.text
        e = errors(resource, r.json())
        assert not e, e
        assert get(long["id"]).json()["status"] == "cancelled"
        r = requests.post(f"{url}/{long['id']}/cancel", headers=h, timeout=60)
        assert r.status_code == 400, r.text

    @check
    def streaming_response():
        r = requests.post(url, json={"model": "m", **NOTHINK, "max_output_tokens": 300, "stream": True, "input": [msg("user", "Count from 1 to 5.")]}, headers=h, stream=True, timeout=300)
        assert r.status_code == 200, r.text
        evs, bad = [], []
        for line in r.iter_lines():
            if line.startswith(b"data: "):
                e = json.loads(line[6:])
                evs.append(e)
                v = stream_events.get(e["type"])
                if v is None:
                    bad.append(f"{e['type']}: an event the specification does not have")
                else:
                    bad += [f"{e['type']} {x}" for x in errors(v, e)]
        assert evs and evs[0]["type"] == "response.created" and evs[-1]["type"] == "response.completed", [e["type"] for e in evs][:5]
        assert [e["sequence_number"] for e in evs] == list(range(len(evs)))
        assert not bad, bad[:12]

    print(f"{len(failures)} failed" if failures else "all passed")
    sys.exit(len(failures))


main()
