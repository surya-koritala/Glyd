#!/usr/bin/env python3
"""The record's tables as Markdown, from results.tsv (summarize.py). usage: table.py results.tsv

The first table has the medians; the second, for each figure, the spread of its runs as a share of the median ((largest - smallest) / median).
"""
import re, sys

rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
R = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}

ORDER = [
    ("Granite 4.2 3B", [
        ("Glyd penguin (lossless)", "granite-glyd-penguin"), ("vLLM bf16", "granite-vllm-bf16"), ("llama.cpp bf16 GGUF", "granite-llama-bf16"),
        ("Glyd kestrel (6.5 bits, lossy)", "granite-glyd-kestrel"), ("llama.cpp Q6_K GGUF (6.6 bits, lossy)", "granite-llama-q6k")]),
    ("LFM3-1.7B", [
        ("Glyd penguin (lossless)", "lfm-glyd-penguin"), ("llama.cpp BF16 GGUF", "lfm-llama-bf16"),
        ("Glyd kestrel (lossy)", "lfm-glyd-kestrel"), ("llama.cpp Q6_K GGUF (lossy)", "lfm-llama-q6k")]),
    ("Granite Swash 3B", [
        ("Glyd penguin (lossless)", "swash-glyd-penguin"), ("vLLM bf16", "swash-vllm-bf16"), ("Glyd kestrel (lossy)", "swash-glyd-kestrel")]),
    ("Mellum 2.1 12B Instruct", [
        ("Glyd kestrel (lossy)", "mellum-glyd-kestrel"), ("llama.cpp Q6_K GGUF (lossy)", "mellum-llama-q6k")]),
]


def parts(v):
    m = re.match(r"([0-9.e+-]+) \(([0-9.e+-]+) to ([0-9.e+-]+)\)", v)
    return tuple(float(x) for x in m.groups()) if m else None


def med(v, scale=1.0, f="%.1f"):
    p = parts(v)
    if p:
        return f % (p[0] * scale)
    try:
        return f % (float(v) * scale)
    except ValueError:
        return "not run"


def spread(v):
    p = parts(v)
    return "%.1f%%" % (100 * (p[2] - p[1]) / p[0]) if p and p[0] else "-"


def loads(v):
    xs = [float(x) for x in re.match(r"([0-9. -]+)", v).group(1).split() if x != "-"]
    return ("%.1f" % sorted(xs)[len(xs) // 2], "%.1f to %.1f" % (min(xs), max(xs))) if xs else ("not run", "-")


print("| Model | Engine and weights | 1 user, 100-token prompt: first token, ms | decode, tokens/s | 1 user, 6,000-token prompt: first token, s | prompt, tokens/s | decode, tokens/s "
      "| 4 users: all users' decode, tokens/s | first token p50 / p95, ms | 16 users: all users' decode, tokens/s | first token p50 / p95, ms | Load, s | Card in use, 1 / 4 / 16 users, MiB |")
print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for model, cfgs in ORDER:
    for name, tag in cfgs:
        r = R[tag]
        x16, note = r, ""
        if r["x16_total_tps"] == "-" and tag + "-ctx4096" in R:  # 16 users at 8,192 tokens each did not fit: the run at 4,096 each
            x16, note = R[tag + "-ctx4096"], " (4,096 tokens a user)"
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s / %s | %s | %s / %s / %s |" % (
            model, name, med(r["short_ttft_s"], 1000), med(r["short_decode_tps"]), med(r["long_ttft_s"], 1, "%.3f"), med(r["long_prompt_tps"], 1, "%.0f"),
            med(r["long_decode_tps"]), med(r["x4_total_tps"], 1, "%.0f"), med(r["x4_ttft_p50_s"], 1000), med(r["x4_ttft_p95_s"], 1000),
            med(x16["x16_total_tps"], 1, "%.0f") + note, med(x16["x16_ttft_p50_s"], 1000), med(x16["x16_ttft_p95_s"], 1000), loads(r["load_s_warm_starts"])[0],
            r["mib_u1"], r["mib_u4"], x16["mib_u16"] + note))
        model = ""
print()
print("| Model | Engine and weights | 100-token prompt: first token | decode | 6,000-token prompt: first token | decode | 4 users: decode in all | 16 users: decode in all | Load, s, the three starts |")
print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
for model, cfgs in ORDER:
    for name, tag in cfgs:
        r = R[tag]
        x16 = R[tag + "-ctx4096"] if r["x16_total_tps"] == "-" and tag + "-ctx4096" in R else r
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (model, name, spread(r["short_ttft_s"]), spread(r["short_decode_tps"]), spread(r["long_ttft_s"]),
              spread(r["long_decode_tps"]), spread(r["x4_total_tps"]), spread(x16["x16_total_tps"]), loads(r["load_s_warm_starts"])[1]))
        model = ""
