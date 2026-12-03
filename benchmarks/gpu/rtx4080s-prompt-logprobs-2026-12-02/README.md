# A prompt's log-probabilities against the CPU reference, RTX 4080 SUPER (2026-12-02)

#576's first criterion: "the prompt's log-probabilities match the CPU f32 reference on a reduced-width model within the documented tolerance". No check ran
`prompt_logprobs` on a GPU before this one (the scheduler's tests run it on a made-up step). `glyd-engine promptlpcheck CASE` (logits.rs) is that check, and is a step of
the GPU job from this commit (random Gemma 4, the Qwen3.5 layout and the plain dense kind).

**Result: on the three random models, every one of a 48-token prompt's 47 log-probabilities is read from a row within the kind's bound of the CPU reference's row (KL at
most 2.9e-5 where the bound is 2.5e-4, the best token the reference's at every place with a clear lead), is that row's own to 1.3e-8, and is the same to the bit on a
second run of the text.**

Machine: the project's GPU machine, one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), Ubuntu 26.04.1; the GPU job's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`), kernels for sm_89. Engine: main a83b52344 with this commit's check (the check adds no engine code). Models: the logits cases'
random ones (`gemma4`, `qwen35`, `dense`: a fixed seed, the family's layer kinds and head, a vocabulary of 4,096), at the lossless level. A real release was not used: a
CPU f32 reference of a 12B model's 47 rows is not a run this machine makes in a check, and the criterion names a reduced-width model. Run once, 2026-12-02 23:26 local,
under the GPU lock, no other container running (`lp_run.sh gemma4 qwen35 dense`; `promptlpcheck.txt` is its whole output).

## What the check does

One request through the scheduler (`Params::prompt_logprobs`, the path `prompt_logprobs: 5` takes on the server: the prompt's first token is its prompt pass and every
later one a step, its log-probability and the 5 likeliest read from the GPU's candidates and sum), the scheduler recording the row each is read from. Then:

1. one `Lp` for each token after the first, of that token, with 5 likeliest;
2. each within 1e-5 of the log-probabilities of the engine's own whole row (the bound `samplecheck` holds the GPU's log-probabilities to the host's by);
3. the 47 rows against the case's CPU f32 reference of the layer kinds fed the same tokens the same way, by `logits::compare_rows` within `KIND_BOUND` (KL mean 1e-4,
   max 2.5e-4, the best token the reference's at 85% of the places where its lead is past 0.1: docs/logits-tests.md), the bound `logitscheck` holds a row to;
4. the same request again, its prompt then in the cache: the same log-probabilities to the bit (the prompt is read whole again), so the text's sum is the same.

| case | 2: from the engine's row, at most | 3: KL mean | KL max | best token | the token's log-probability from the reference's own: at most, mean | 4: sum, both runs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4` | 1.34e-8 | 1.320e-6 | 2.658e-6 | 46 of 46 | 1.565e-2, 4.511e-3 | -393.288450 |
| `qwen35` | 9.68e-9 | 8.836e-6 | 2.878e-5 | 32 of 32 | 5.214e-2, 1.241e-2 | -408.416786 |
| `dense` | 1.32e-8 | 5.593e-6 | 1.296e-5 | 35 of 35 | 1.512e-2, 5.916e-3 | -416.515377 |

## What it does not say

- The bound is on the rows (KL), as the logits checks' is. The difference of a single token's log-probability from the reference's is printed, not bounded: 0.016 to
  0.052 nats at most on these models, whose engines hold bf16 where the reference is f32. Nothing in docs/ documents a tolerance for one token's log-probability.
- The HTTP shape (`wire.rs`) and `echo` are not run here; the clients' checks and the server's tests hold those. The other two criteria of #576 (the sum on a second
  run: part 4 here on random models; tokens shown as ids) are not what this record measures on a real model.
- Three families of the many the executor serves; a family with routers was left out (its rows are held on its own choices, which this check does not carry).
