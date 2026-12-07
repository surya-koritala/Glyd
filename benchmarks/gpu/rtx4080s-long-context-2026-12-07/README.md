# A 131,072-token context on a 16 GB card: a needle test, RTX 4080 SUPER, LFM3-1.7B (2026-12-06)

What #181 asks to see: a recent small model served at a context past 40,960 tokens on one 16 GB card, a fact planted early in a
prompt of about 100,000 tokens found again, and the planner's memory for it held against what the card showed.

**Result. LFM3-1.7B at penguin (lossless) served 131,072 tokens of context on the card and found the planted number in prompts of
102,789 and 127,534 tokens. The plan for one user was 4.9 GiB on the card (5.7 GiB with what it keeps free) and the card showed
4,537 MiB; for four users 9.5 GiB (10.3) and 9,225 MiB. Nothing was tuned: the times below are what was seen once.**

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), 60 GiB of RAM, Ubuntu 26.04. Engine: main 5ff697b06 with
this change, built on the machine in the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`, kernels for sm_89, no LTO).
Model: `LiquidAI/LFM3-1.7B` (released 2026-10-23; its own limit is 262,144 tokens; 24 layers, of which six attend to every token and
six to a window of 256), no draft model.

    glyd-engine serve LiquidAI/LFM3-1.7B --context 131072 [--users 1]
    python3 needle.py --url http://127.0.0.1:PORT --tokens N --depth D

## The needle test

`needle.py` (here; standard library only) writes a ledger of made-up entries, one sentence each, plants one line in it
("the access number of the Larkspur archive is 2810238") at a depth of the prompt, and asks for the number at the end, at
temperature 0, as one chat request. The prompt's tokens are the server's count; the time to the first token is from the request's
start to the first streamed piece, the whole prompt read in between. The model thinks before it answers; the reply's last line is
the number.

| users | prompt tokens | depth of the fact | found | first token | whole reply |
|---|---|---|---|---|---|
| 4 (default) | 102,789 | 2% | yes | 9.47 s | 10.35 s |
| 4 (default) | 102,789 | 50% | yes | 9.50 s | 9.96 s |
| 1 | 127,534 | 2% | yes | 13.27 s | 13.77 s |
| 1 | 144,217 | 2% | refused (400) | | 0.13 s |

The last row is a prompt longer than the context, refused in words: "This prompt has 144217 tokens, longer than the model's
context of 131072 tokens". Replies: `needle-4-users.jsonl`, `needle-1-user.jsonl`.

`glyd run` took the same 102,789-token prompt from a file (`needle.py --write prompt.txt`, then
`glyd-engine run LiquidAI/LFM3-1.7B --context 131072 < prompt.txt`) and printed `2810238`.

## Memory

The card's memory in use (`nvidia-smi`, read every 2 s through the requests) less what was in use before the server started
(563 MiB, other programs'), against the plan the server printed:

| users | plan: weights | plan: keys and values (bf16) | plan: work | plan on the card | seen on the card |
|---|---|---|---|---|---|
| 1 | 2.2 GiB | 1.5 GiB | 1.2 GiB | 4.9 GiB | 4,537 MiB |
| 4 | 2.2 GiB | 6.1 GiB | 1.2 GiB | 9.5 GiB | 9,225 MiB |

The figure did not move while a prompt was read: the pools are taken at the start. `glyd fit` says the same plans before
anything is loaded, and what does not fit or is past the model's limit (`fit.txt`): 262,144 tokens for one user is 7.2 GiB of the
card's 14.8 free and for four users 14.8 GiB; 300,000 is refused, "LFM3-1.7B takes at most 262144 tokens of context here".

## What this does not show

- The 12-bit lossless pages at this length: with `GLYD_KV=lossless` the plan for one user at 131,072 tokens kept bf16, and
  the same needle passed in bf16.
- A model of the plain dense family (the row this change takes the 40,960 limit from) on a GPU: no release of the last six
  months of that family was at hand; its plan past 40,960 is held by unit tests, and its pages and kernels are the ones this
  model ran on.
- Sink attention and the host tier for keys and values at this length, a set of harder long-context tasks, and speed: one
  run each, no comparison.
