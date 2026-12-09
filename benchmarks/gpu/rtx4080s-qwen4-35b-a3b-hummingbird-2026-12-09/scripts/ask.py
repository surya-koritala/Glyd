# Requests to the server on PORT: a capital question, a one-sentence chat reply and a tool call (thinking off, greedy); each reply saved as TAG-NAME.json.
import json
import sys
import time
import urllib.request

port, tag = sys.argv[1], sys.argv[2]


def ask(name, body):
    t = time.time()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    r = json.load(urllib.request.urlopen(req, timeout=600))
    with open(f"{tag}-{name}.json", "w") as f:
        json.dump({"request": body, "reply": r}, f, indent=1)
    c = r["choices"][0]
    m = c["message"]
    print(f"{name}: {time.time() - t:.2f} s, finish {c.get('finish_reason')}, usage {r.get('usage')}")
    print(f"  content {m.get('content')!r}")
    if m.get("tool_calls"):
        print(f"  tool_calls {json.dumps(m['tool_calls'])}")


off = {"enable_thinking": False}
ask("capital", {"messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "max_tokens": 16, "temperature": 0, "chat_template_kwargs": off})
ask("chat", {"messages": [{"role": "user", "content": "In one sentence, what is a mixture-of-experts model?"}], "max_tokens": 120, "temperature": 0, "chat_template_kwargs": off})
tool = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
ask(
    "tool",
    {"messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}], "tools": [tool], "max_tokens": 200, "temperature": 0, "chat_template_kwargs": off},
)
