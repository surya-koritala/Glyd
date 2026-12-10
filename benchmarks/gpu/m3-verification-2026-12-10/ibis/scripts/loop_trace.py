"""loop_trace.py URL OUT TAG [TEMPERATURE]: tests/test_agents.py's long tool loop (the same system and user messages, the same next_number tool, 600 tokens
a turn, at most 20 turns), each turn recorded: the tool calls' arguments against the chain's own numbers, the reply's text and reasoning, its finish,
its usage (the prompt's tokens and those found in the cache) and its time. TEMPERATURE: none (the server's default, as the test) or a number.
OUT/TAG.json; a line a turn on the standard output. Standard library only."""
import json, sys, time, urllib.error, urllib.request

url, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
temp = None if len(sys.argv) < 5 or sys.argv[4] == "none" else float(sys.argv[4])
STEP = {"type": "function", "function": {"name": "next_number", "description": "Returns the next number in a secret sequence after the given one.",
                                         "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}
msgs = [{"role": "system", "content": "You are an agent. Use the tools; never guess a tool's result."},
        {"role": "user", "content": "Start from 1. Call next_number with 1, then call it again with what it returned, and so on: 12 calls in all, one at a time. Then tell me the last number it returned."}]


def chat(messages):
    body = {"messages": messages, "max_tokens": 600, "tools": [STEP]}
    if temp is not None:
        body["temperature"] = temp
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r), time.time() - t0
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode()[:500]}, time.time() - t0


turns, calls, want = [], 0, 1
for turn in range(20):
    r, dt = chat(msgs)
    if "choices" not in r:
        turns.append({"turn": turn, "error": r})
        print(f"[{tag} {turn}] error {r}")
        break
    m = r["choices"][0]["message"]
    c = m.get("tool_calls") or []
    use = r.get("usage", {})
    rec = {"turn": turn, "seconds": round(dt, 2), "finish": r["choices"][0].get("finish_reason"), "content": m.get("content"),
           "reasoning": m.get("reasoning_content"), "prompt_tokens": use.get("prompt_tokens"), "completion_tokens": use.get("completion_tokens"),
           "cached_tokens": (use.get("prompt_tokens_details") or {}).get("cached_tokens"), "calls": []}
    if c:
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": c})
    for x in c:
        try:
            got = json.loads(x["function"]["arguments"]).get("n")
        except (ValueError, KeyError, AttributeError):
            got = None
        calls += 1
        rec["calls"].append({"call": calls, "n": got, "the chain's n": want, "right": got == want})
        result = int(got) * 2 + 1 if isinstance(got, (int, float)) else "error: n must be an integer"
        msgs.append({"role": "tool", "tool_call_id": x["id"], "content": str(result)})
        want = result if isinstance(result, int) else want
    turns.append(rec)
    print(f"[{tag} {turn}] {dt:.1f} s, {rec['finish']}, prompt {rec['prompt_tokens']} (cached {rec['cached_tokens']}), "
          f"calls {[(k['n'], k['right']) for k in rec['calls']]}, content {str(rec['content'])[:160]!r}")
    if not c:
        break
final = (turns[-1].get("content") or "") if turns else ""
summary = {"tag": tag, "temperature": temp, "calls": calls, "turns": len(turns), "every_call_right": all(k["right"] for t in turns for k in t.get("calls", [])),
           "twelve": calls == 12, "final": final, "last_number": want, "final_holds_it": str(want) in final}
print(json.dumps(summary))
json.dump({"summary": summary, "turns": turns}, open(f"{out}/{tag}.json", "w"), indent=1, ensure_ascii=False)
