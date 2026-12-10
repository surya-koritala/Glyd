#!/usr/bin/env python3
"""The host tier of KV pages past 40,960 tokens, against a running `glyd-engine serve` of one user, with the needle test's prompts (needle.py of
benchmarks/gpu/rtx4080s-long-context-2026-12-07, loaded from --needle):

  1. conversation A: a ledger of about --tokens tokens, its fact planted at 2%, and the question;
  2. conversation B: another ledger as long (another seed, its own fact at 50%), which takes A's pages on the GPU;
  3. A's second turn: A, its reply, and the question again in other words. Its prompt begins with A's, whose pages come back from the host
     where the tier holds them, and are computed again where it does not.

Temperature 0, streamed. Prints one JSON line a request (the prompt's tokens, whether the reply holds the planted number, the time to the first
token and the whole time, the reply) and one with /stats' kv_host before and after A's second turn.

    kvneedle.py --url URL --needle PATH/needle.py [--tokens 100000] [--max-tokens 400]
"""
import argparse
import importlib.util
import json
import random
import time
import urllib.request


def load(path):
    spec = importlib.util.spec_from_file_location("needle", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--needle", required=True)
    p.add_argument("--tokens", type=int, default=100_000)
    p.add_argument("--max-tokens", type=int, default=400)
    a = p.parse_args()
    n = load(a.needle)
    url = a.url.rstrip("/")

    def code(seed):
        return str(random.Random(seed * 31 + 5).randint(1_000_000, 9_999_999))

    def chat(name, messages, planted):
        body = {"messages": messages, "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.time()
        first, text, usage = None, "", None
        with n.post(url + "/v1/chat/completions", body, 3600) as f:
            for line in f:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                usage = j.get("usage") or usage
                for c in j.get("choices", []):
                    d = c.get("delta", {})
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece and first is None:
                        first = time.time() - t0
                    text += piece
        out = {"request": name, "prompt_tokens": (usage or {}).get("prompt_tokens"), "planted": planted,
               "found": planted in text.replace(",", "").replace(" ", ""), "first_token_s": first and round(first, 2),
               "total_s": round(time.time() - t0, 2), "usage": usage, "reply": text}
        print(json.dumps(out), flush=True)
        return text

    def kv_host():
        with urllib.request.urlopen(url + "/stats", timeout=60) as f:
            return json.loads(f.read()).get("kv_host")

    # (the filler's tokens a sentence from a first count, then the size asked for: needle.py's way)
    per = n.count(url, n.build(400, 0.02, code(7), 7)) / 401
    lines = max(1, int(a.tokens / per) - 1)
    first_a = n.build(lines, 0.02, code(7), 7)
    reply_a = chat("A, turn 1", first_a, code(7))
    chat("B", n.build(lines, 0.5, code(8), 8), code(8))
    before = kv_host()
    again = first_a + [{"role": "assistant", "content": reply_a},
                       {"role": "user", "content": "Say the access number of the Larkspur archive once more, the number alone."}]
    chat("A, turn 2", again, code(7))
    print(json.dumps({"kv_host_before_turn_2": before, "kv_host_after_turn_2": kv_host()}), flush=True)


if __name__ == "__main__":
    main()
