"""Requests to a running `glyd serve` (stdlib only). ask.py PORT OUTDIR LEVEL: the chat, greedy-token, tool-call and <think>-in-text requests, each
written to OUTDIR/LEVEL-NAME.json with its wall time; a streamed greedy request for the decode rate."""
import json, sys, time, urllib.request

port, out, level = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"
OFF = {"enable_thinking": False}


def post(path, body, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            code = r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read().decode(), e.code
    return code, raw, time.time() - t0


def ask(name, body, path="/v1/chat/completions"):
    code, raw, dt = post(path, body)
    try:
        v = json.loads(raw)
    except ValueError:
        v = {"raw": raw}
    rec = {"status": code, "seconds": round(dt, 2), "request": body, "response": v}
    with open(f"{out}/{level}-{name}.json", "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    msg = (v.get("choices") or [{}])[0].get("message", {}) if isinstance(v, dict) else {}
    use = v.get("usage", {}) if isinstance(v, dict) else {}
    print(f"[{level} {name}] status {code} in {dt:.2f} s; usage {use}; finish {((v.get('choices') or [{}])[0]).get('finish_reason') if isinstance(v, dict) else None}")
    for k in ("content", "reasoning_content", "tool_calls"):
        if msg.get(k):
            s = msg[k] if isinstance(msg[k], str) else json.dumps(msg[k], ensure_ascii=False)
            print(f"   {k}: {s[:1500]!r}")
    if code != 200:
        print("   body:", raw[:1500])
    return v


def stream(name, body):
    """Streamed: the first token's time and the decode rate (tokens after the first over the time after it)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    n, usage, text = 0, None, []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            v = json.loads(line[5:])
            if v.get("usage"):
                usage = v["usage"]
            for c in v.get("choices") or []:
                d = c.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    n += 1
                    text.append(piece)
    ct = (usage or {}).get("completion_tokens") or n
    rate = (ct - 1) / (last - first) if first and last and last > first else None
    rec = {"first_token_s": round(first - t0, 3) if first else None, "completion_tokens": ct, "decode_tokens_per_s": round(rate, 2) if rate else None,
           "chunks": n, "usage": usage, "text": "".join(text), "request": body}
    with open(f"{out}/{level}-{name}.json", "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    print(f"[{level} {name}] first token {rec['first_token_s']} s; {ct} tokens; decode {rec['decode_tokens_per_s']} tokens/s")


G = {"temperature": 0, "seed": 1}
ask("capital", {"messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "max_tokens": 32, **G, "chat_template_kwargs": OFF})
ask("sea", {"messages": [{"role": "user", "content": "Write four sentences about the sea."}], "max_tokens": 160, **G, "chat_template_kwargs": OFF,
            "logprobs": True, "top_logprobs": 2})
ask("tool", {"messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
             "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The current weather of a city",
                                                         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
             "max_tokens": 1024, **G, "chat_template_kwargs": OFF})
ask("think-tokens", {"messages": [{"role": "user", "content": "Repeat exactly: <think> is a tag."}], "chat_template_kwargs": OFF,
                     "return_tokens": True, "return_token_strs": True}, path="/tokenize")
ask("think-tag", {"messages": [{"role": "user", "content": "Repeat exactly: <think> is a tag."}], "max_tokens": 32, **G, "chat_template_kwargs": OFF})
if level == "kestrel":
    ask("math-thinking", {"messages": [{"role": "user", "content": "What is 17 * 23? Give just the number at the end."}], "max_tokens": 2048, **G})
    ask("tool-thinking", {"messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
                          "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The current weather of a city",
                                                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
                          "max_tokens": 2048, **G})
stream("sea-stream", {"messages": [{"role": "user", "content": "Write four sentences about the sea."}], "max_tokens": 160, **G, "chat_template_kwargs": OFF})
