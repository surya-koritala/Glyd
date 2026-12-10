#!/usr/bin/env python3
"""A forced tool call streamed, as LlamaIndex's FunctionAgent makes it (tiny_check.py's tool, temperature 1, its seed, thinking off), then the result sent back
and the next turn streamed with the tools: every tool-call delta printed as it came, and each call's arguments as a client joins them by index.

    python3 probe_stream.py URL
"""
import json
import sys

from openai import OpenAI

base = sys.argv[1].rstrip("/")
c = OpenAI(base_url=base + "/v1", api_key="none", timeout=600)
tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}, "days": {"type": "integer", "minimum": 1, "maximum": 9}},
    "required": ["city", "days"]}}}
msgs = [{"role": "user", "content": "What is the weather in Paris?"}]
for stage in range(3):
    forced = {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}} if stage == 0 else {}
    s = c.chat.completions.create(model="m", messages=msgs, tools=[tool], stream=True, temperature=1.0, seed=17, max_tokens=1500,
                                  extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **forced)
    calls, content = {}, ""
    for chunk in s:
        for d in chunk.choices:
            content += d.delta.content or ""
            for t in d.delta.tool_calls or []:
                f = t.function
                print(f"  delta index={t.index} id={t.id} name={f.name if f else None} arguments={f.arguments if f else None!r}")
                e = calls.setdefault(t.index, {"id": t.id, "name": "", "args": ""})
                e["name"] += (f.name or "") if f else ""
                e["args"] += (f.arguments or "") if f else ""
    print(f"stage {stage}: content {content[:200]!r}; calls {json.dumps(calls)}")
    for i, e in calls.items():
        try:
            json.loads(e["args"])
            print(f"  call {i}: its arguments are JSON")
        except ValueError as x:
            print(f"  call {i}: its arguments are NOT JSON: {x}")
    if not calls:
        break
    msgs.append({"role": "assistant", "content": content or None,
                 "tool_calls": [{"id": e["id"], "type": "function", "function": {"name": e["name"], "arguments": e["args"]}} for e in calls.values()]})
    msgs += [{"role": "tool", "tool_call_id": e["id"], "content": "18 C"} for e in calls.values()]
