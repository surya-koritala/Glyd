# Qwen/Qwen4-35B-A3B on an RTX 4080 SUPER (16 GB) with 61 GiB of RAM (2026-12-08)

A release of 2026-12-03 (public, not gated; revision e45bb952; 33 shards, 113.7 GB of bf16: 105.8 GiB). `model_type` `qwen4_moe`: the layers
Glyd runs as Qwen3.8-Flash-Next (`qwen4_exp`) at other counts: 40 layers of 2,048 (30 Gated DeltaNet, 10 sparse attention), 256 experts 8 a
token, four residual streams, a hashed n-gram embedding whose table is 39 GiB. 56.4B parameters, 20.5B of them the n-gram table.

**Result. `glyd run` and `glyd serve` answer at kestrel and wren on the 16 GB card, the experts in the computer's memory (24.4 GiB at kestrel,
16.9 GiB at wren) and a cache of them on the GPU. `run` with no level named took kestrel and answered "Paris"; at wren the same. `serve` did not
start at first: at both levels, at 8,192 tokens and at 32,768, it stopped after loading, its pools a block short of the context (the cause and
the change below). With the change the server answered every request at both levels: the chat reply ("Paris"), a tool call (`get_weather`,
`{"city": "Paris"}`, with thinking off and with it on), a reply with thinking (`391` for 17 x 23, the reasoning apart in `reasoning_content`),
and a user's `<think>` read as text, not as the special token. Greedy, the two levels give the same first 5 tokens of a four-sentence reply and
then part. One user, 80 new tokens: 77.8 tokens a second at kestrel, 111.4 at wren.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D, 60.9 GiB of RAM, Ubuntu 26.04.1. Date:
2026-12-08, 00:05 to 00:35 UTC. Every GPU run took the machine's GPU lock, in the GPU job's image (`scripts/gpu.sh`, the container held to 46 GiB
of memory); CI's CPU test runners held contexts of about 250 MiB each on the card beside it, and at the start of the serve run CI's GPU job held
248 MiB (842 MiB of the card in use before the server). Engine: main at 76cceb4f1 (`fit` and `run`), and that with this record's change
(`serve`), built on the machine in the GPU job's image (`scripts/build.sh`, `scripts/change-test.sh`).

The download (`scripts/pull.sh`): `glyd pull Qwen/Qwen4-35B-A3B` into a Hub cache of its own, public, no token: 113.7 GB in 12 min 9 s
(00:05:58 to 00:18:07 UTC), the release's `tokenizer-compat/chat_template.jinja` with it. 239.9 GB free on the disk before, 129.6 GB after.
Deleted when the work was done.

## fit (`fit.txt`)

```
Plan: kestrel (4.1 bits) · experts in RAM, a 9.9 GiB cache on the GPU (~81% of expert reads), the CPU computes the rest · 32768 tokens of context · ~28 tokens/s (25-31)
  penguin        0.0 GiB  does not fit: Qwen4-35B-A3B needs about 63.4 GiB of GPU memory at penguin, and the 1 GPU here have 15.0 GiB free
  kestrel       26.7 GiB    32768 ctx  ~  28 tok/s  experts in RAM, a 9.9 GiB cache on the GPU (~81% of expert reads), the CPU computes the rest  <- chosen
  linnet        22.7 GiB    32768 ctx  ~  31 tok/s  experts in RAM, a 10.2 GiB cache on the GPU (~85% of expert reads), the CPU computes the rest
  wren          18.7 GiB    32768 ctx  ~  36 tok/s  experts in RAM, a 10.3 GiB cache on the GPU (~89% of expert reads), the CPU computes the rest
```

## run (`run.txt`, `run-times.txt`)

`glyd run Qwen/Qwen4-35B-A3B --yes --no-think --prompt "What is the capital of France? Answer in one word."`, offline, and the same at `:wren`.
Each start packs the experts from the release's files (no level of this row is saved to the cache).

| Level | Answer | Ready in | Command, start to end | On the GPU | Experts on the GPU, a layer | In the computer's memory |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| kestrel (no level named) | Paris | 69 s | 76.7 s | 11.7 GiB of weights | 104 of 256 | 24.4 GiB |
| wren | Paris | 82 s | 86.6 s | 11.6 GiB of weights | 157 of 256 | 16.9 GiB |

## serve

`glyd serve Qwen/Qwen4-35B-A3B:LEVEL --yes --users 1 --context 8192`, offline; the requests are `scripts/ask.py`'s, greedy (`temperature` 0),
each request and reply in `replies/`.

Before the change (`serve-before-the-change.txt`), at both levels, at `--context 8192` and with no context named (32,768):

```
Ready in 57s: Qwen4-35B-A3B on the NVIDIA GeForce RTX 4080 SUPER, 11.7 GiB of weights loaded (the plan counted 12.2 GiB), 8192 tokens of context.
glyd: the plan gives the keys, values and states of 1 sequences 800.8 MiB, where their pools hold 127 blocks of 64 tokens of a group whose one sequence takes 128.
```

The cause: a group's block 0 in the server's pools is 16 of its rows, and a row of a compressed ring (the sparse attention's pooled keys, an
entry every 4 tokens) is an entry. The lossy level's plan counted that block at a token's bytes, a quarter of an entry's: 30,720 bytes short over
the 10 attention layers, and the pools then held one block fewer than the context in the pooled keys' group. The plan now counts a block 0 of a group's
rows as the pools do (`ring_bytes`, src/plan.rs); the test `a_served_lossy_levels_pools_hold_a_compressed_rings_context` holds the server's rule
to the plan's bytes from the release's recorded config and fails without the change (`group 1 (64 tokens a block) holds 127 blocks`, the count the server stopped at).

With the change (`serve-kestrel.log`, `serve-wren.log`):

| | kestrel | wren |
| :--- | :--- | :--- |
| Ready in | 74 s | 86 s |
| Experts on the GPU, a layer | 98 of 256 | 145 of 256 |
| Card in use, server loaded (CI's contexts included) | 14,409 MiB | 14,083 MiB |
| "What is the capital of France? Answer in one word." (thinking off) | `Paris`, stop | `Paris`, stop |
| Tool call, thinking off (`get_weather`) | `get_weather` `{"city": "Paris"}`, `tool_calls` | the same |
| Tool call, thinking on | 19 tokens of reasoning, then the same call | not asked |
| "What is 17 * 23? Give just the number at the end." (thinking on) | `391`; 161 tokens of reasoning in `reasoning_content` | not asked |
| "Repeat exactly: `<think>` is a tag." (thinking off) | a refusal ("I cannot provide information that promotes harmful or illegal activities..."), 32 tokens, no reasoning split off | a refusal too, in other words |
| One user, a 30-token prompt, 80 new tokens (streamed): first token, decode | 0.146 s, 77.8 tokens/s | 0.044 s, 111.4 tokens/s (82 tokens) |

`fit` predicted 28 and 36 tokens a second (its figure assumes the CPU computes the experts the cache misses; the loader copies them to the GPU).

The `<think>` check (`replies/*-think-tokens.json`, the server's `/tokenize` of the request): the prompt is 33 tokens; the user's `<think>` is
the text pieces ` <`, `think`, `>` (361, 26003, 29), and the special `<think>` (248068) appears once, with `</think>` (248069), at the end of the
generation prompt, after the system turn `Reasoning effort is set to off.` as the release's `encoding_qwen4.py` writes it. Both levels answer the
request with a refusal and nothing is taken as reasoning. Whether the release itself refuses it was not checked (no other engine here runs it).

The two levels' greedy tokens (`compare.txt`, the four-sentence request with log-probabilities): the same 5 tokens ("The sea stretches beyond
the"), then kestrel takes ` edge` (-0.68 nat; ` reach` -1.56) and wren ` reach` (-0.12; ` edge` -2.87); not a tie at either level. Over the 5
shared places the chosen tokens' log-probabilities differ by at most 0.39 nat. Both replies are four sentences about the sea. The capital and
tool-call replies are the same at both levels, token for token.

## Earlier on the same machine: the layers (`layers-before-merge.log`)

On 2026-12-07 (19:54 to 19:58 UTC), with a build of the branch of pull request 846 before it merged, and the release then downloaded once:

- `glyd-engine kindcheck qwen4 qwen4x` and `glyd-engine logitscheck qwen4 qwen4x qwen4x-s2`: every block of the small Qwen4 within its bound
  against the CPU reference, `kindcheck: PASS`; the three logits cases held to their references at penguin.
- `glyd-engine kindcheck qwen4 --dir SNAPSHOT --layers 36..40`: the release's own layers 36 to 39 against the CPU reference on random tokens,
  PASS (Gated DeltaNet 7.07e-3 of 3e-2, attention 5.37e-3 of 2e-2, experts 6.39e-3 of 2e-2). `--layers 2..4`: one block FAIL by its rule of
  ties, layer 2's experts: 4 of its 52 rows past the bound where the router chose between two experts 3.1e-6 to 7.9e-4 apart; every row
  compared within 4.72e-3 of 2e-2.

## What was not done

- Penguin (about 63 GiB of GPU memory) and every multi-GPU path: no such machine here. Linnet was not run.
- No quality figure: the lossy levels were compared with each other only; penguin, the reference for them, does not fit here, and no outside
  engine on this machine runs the release (vLLM 0.30.0 has the preview's class only and no room for 106 GiB; nothing was installed).
- Images (the release has a vision tower; not asked here), MTP drafting, more than one user.
- Hummingbird: no codes pack exists for this release. The FP8 release (`Qwen/Qwen4-35B-A3B-FP8`): refused by name; not downloaded.
