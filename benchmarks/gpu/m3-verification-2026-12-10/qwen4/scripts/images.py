"""images.py PORT OUTDIR SRC: pictures with known answers, made here, sent to a running `glyd serve` through the OpenAI route (image_url, a base64 data URL)
and the Anthropic route (an image block), greedy, thinking off; each request and reply in OUTDIR/img-NAME-API.json, and the card's memory (the server's
process) after each. SRC: the repository's clone (the shapes are tests/clients/image_check.py's `png`). Standard library only."""
import base64, json, subprocess, sys, time, urllib.error, urllib.request

port, out, src = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, f"{src}/tests/clients")
from image_check import png as shapes  # noqa: E402  (a red disc, a blue square and a green triangle on a pale ground, a grey ramp along its foot)

base = f"http://127.0.0.1:{port}"
GLYPHS = {  # 5 x 7
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    " ": ["....."] * 7,
}


def raw_png(w, h, px):
    import struct, zlib
    rows = b"".join(b"\x00" + bytes(c for x in range(w) for c in px(x, y)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def words(text, cell=12, pad=40):
    """`text` in black 5 x 7 letters of `cell` pixels a dot on white."""
    w, h = len(text) * 6 * cell - cell + 2 * pad, 7 * cell + 2 * pad

    def px(x, y):
        c, r = (x - pad) // cell, (y - pad) // cell
        if 0 <= r < 7 and 0 <= c < len(text) * 6 and c % 6 < 5 and GLYPHS[text[c // 6]][r][c % 6] == "#":
            return (0, 0, 0)
        return (255, 255, 255)
    return raw_png(w, h, px), (w, h)


def circles(x, y):
    return (0, 0, 0) if any((x - cx) ** 2 + (y - cy) ** 2 < 28 ** 2 for cx, cy in [(64, 80), (192, 70), (128, 190)]) else (255, 255, 255)


word_png, word_size = words("MANGO 42")
SHAPES_Q = "What shapes are in this picture, and what colour is each? Answer in one short sentence."
PICTURES = [  # name, PNG, size, question, the words a right answer holds
    ("shapes", shapes(320, 230), (320, 230), SHAPES_Q, ["red", "circle|disc|disk", "blue", "square", "green", "triangle"]),
    ("word", word_png, word_size, "What is written in this picture? Answer with the text only.", ["MANGO", "42"]),
    ("circles", raw_png(256, 256, circles), (256, 256), "How many circles are in this picture? Answer with a number.", ["3|three"]),
    ("shapes-large", shapes(1024, 1024), (1024, 1024), SHAPES_Q, ["red", "circle|disc|disk", "blue", "square", "green", "triangle"]),
]


def card():
    q = lambda what: subprocess.run(["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return {"used_mib": q("gpu=memory.used"), "processes": q("compute-apps=pid,name,used_memory").replace("\n", "; ")}


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-api-key": "x"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            code, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read().decode()
    try:
        v = json.loads(raw)
    except ValueError:
        v = {"raw": raw}
    return code, v, time.time() - t0


def holds(text, want):
    t = text.lower()
    return all(any(a.lower() in t for a in w.split("|")) for w in want)


results = []
print("before any image:", json.dumps(card()))
for name, data, size, q, want in PICTURES:
    b64 = base64.b64encode(data).decode()
    reqs = {
        "openai": ("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                                                                                    {"type": "text", "text": q}]}],
                                           "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}),
        "anthropic": ("/v1/messages", {"model": "x", "max_tokens": 64, "temperature": 0,
                                       "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                                                                                 {"type": "text", "text": q}]}]}),
    }
    for api, (path, body) in reqs.items():
        code, v, dt = post(path, body)
        if api == "openai":
            text = ((v.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            use = v.get("usage", {})
            tokens = (use.get("prompt_tokens"), use.get("completion_tokens"))
            stop = (v.get("choices") or [{}])[0].get("finish_reason")
        else:
            text = "".join(b.get("text", "") for b in v.get("content", []) if isinstance(b, dict))
            use = v.get("usage", {})
            tokens = (use.get("input_tokens"), use.get("output_tokens"))
            stop = v.get("stop_reason")
        mem = card()
        ok = code == 200 and holds(text, want)
        rec = {"picture": name, "size": size, "png_bytes": len(data), "api": api, "status": code, "seconds": round(dt, 2), "prompt_and_reply_tokens": tokens,
               "stop": stop, "reply": text, "right": ok, "card_after": mem}
        results.append(rec)
        with open(f"{out}/img-{name}-{api}.json", "w") as f:
            body_logged = json.loads(json.dumps(body).replace(b64, f"<{len(data)} bytes of PNG, base64>"))
            json.dump({**rec, "request": body_logged, "response": v}, f, indent=1, ensure_ascii=False)
        print(f"[{name} {size[0]}x{size[1]} {api}] {'RIGHT' if ok else 'WRONG'} status {code} in {dt:.2f} s; tokens {tokens}; {stop}; {text!r}; card {mem['used_mib']} MiB ({mem['processes']})")
print(f"{sum(r['right'] for r in results)} of {len(results)} right")
