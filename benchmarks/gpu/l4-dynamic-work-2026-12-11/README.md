# The dynamic route's engine work: planned against what the executor takes, L4 (2026-12-11)

`../l4-minicpm-v-tower-room-2026-12-11` found MiniCPM-V-4.7-1B at penguin on an L4 planned with 3,591,487,488 bytes of the engine's work besides
the vision tower's room, where the engine's scratch at rest was 451,931,420 bytes (#1081). This record says what that figure was made of, measures
the work at rest and at a request's peak, and gives the figure the plan takes now.

**Result. The figure was not a measurement: 3 GiB less the reserve (768 MiB) plus a twentieth of the GPU's free memory, what the route kept free
beside the pools it made of the rest before the planner drove it. The executor's work is the buffers it makes when it is built, and it takes no
more at a request: 451,931,420 bytes at rest, after one prompt of 26,889 tokens and after four such prompts at once (the plan's users and
context); an image adds the tower's buffers, which the plan holds apart. It grows with the users and their context: 496,246,044 bytes for 4 users
of 262,144 tokens, 774,772,204 for 16. The most the same executor held of any model is 1,423,060,216 bytes. The route's work is now 1.5 GiB and,
for each user, 16 MiB and 64 bytes a token of its context (`plan::dynamic_work_for`), the reserve being the margin as for the plan's other parts:
1,686,110,208 bytes for 4 users of 32,768 tokens, 1.91 GB more room on an L4, 1.55 GB on a 16 GB card, 1.96 GB on a 24 GB one. A plan of 16 users
of 262,144 tokens that filled the L4 with keys and values under a smaller figure loaded, read sixteen prompts of 50,589 tokens at once and the
largest picture, and peaked at 20,536 of the card's 23,034 MiB.**

## What the 3,591,487,488 bytes were

`plan::dynamic_work_of(free)` was `3 GiB - 768 MiB + free / 20`. On the L4 (23,511,367,680 bytes free): 2,415,919,104 + 1,175,568,384. Its comment
called it "the activations, the scratch, the graphs and the KV cache of its context together, which this route has not split apart yet". The
keys, values and states have been planned apart since (`rows::SeqRoom`, the bytes the pools take), and the tower's room since #1032. No part of
the figure was measured.

## Machine and run

One NVIDIA L4 (23,034 MiB; 23,511,367,680 bytes free to the engine's probe, its CUDA context already made), 8 vCPUs, 30 GiB of RAM; the engine
built for sm_89 in CI's image, of main at 2b5ea0a97 with #1076's planner change (#1084, which leaves this model's plan for 4 users as it was) for
the measurement, and with this change's first figure for the plans that fill the GPU (`out/bind4.txt`, `out/bind16.txt`). The release
`openbmb/MiniCPM-V-4.7-1B` at revision ad9bf379 (2026-10-06), penguin. Under the machine's GPU lock, no other process on the card
(`out/measure.txt`, its first line). `scripts/work.sh`: `fit --users 4`, then `serve` with the plan's users and context, `/v1/glyd/info`'s
`memory` at rest, after one prompt of about the context (`scripts/longask.py`), after four at once, after an ordinary picture (1024 x 768) and after
the largest the engine takes (35,826 x 1, the tower's bound); nvidia-smi read every 200 ms (`out/smi.txt`).

## The plan beside what the GPU held

The plan (`out/fit.json`): 4 users of 32,768 tokens, prompts in chunks of 256; weights 1,486,952,530 bytes, keys, values and states 2,080,505,856,
the engine's work 4,673,719,808 (3,591,487,488 and the tower's room, 1,082,232,320), the reserve 805,306,368: 9,046,484,562 of 23,511,367,680.

| | engine's bytes | weights | keys and values | states | the executor's work (`scratch_bytes`) | `peak_bytes` | nvidia-smi |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| at rest | 3,502,748,963 | 1,361,070,087 | 1,611,595,776 | 78,151,680 | 451,931,420 | 3,502,748,963 | 3,704 MiB |
| after a prompt of 26,889 tokens | the same | | | | 451,931,420 | 3,502,748,963 | 3,704 MiB |
| after 4 prompts of 26,889 tokens at once | the same | | | | 451,931,420 | 3,502,748,963 | 3,704 MiB |
| after a 1024 x 768 picture (315 image tokens) | the same | | | | 451,931,420 | 3,926,194,371 | 3,704 MiB |
| after a 35,826 x 1 picture (1,280 image tokens, the bound) | the same | | | | 451,931,420 | 4,583,932,867 | 3,704 MiB (4,740 at its peak) |

- The executor's work is made at its build and is the same at rest and at the text requests' peak: `peak_bytes` did not move with four prompts of
  the planned context at once. An image takes the tower's buffers while the tower reads it (423,445,408 bytes for the picture, 1,081,183,904 at the
  bound, as `../l4-minicpm-v-tower-room-2026-12-11` measured) and gives them back.
- What the engine does not count (the CUDA context, the kernels' code, cuBLAS's own workspace): 364 MiB (nvidia-smi's 3,704 MiB less the engine's
  3,502,748,963 bytes). The probe that plans already finds less free than the card's total (641,531,904 bytes, its own context made), so these are
  not the plan's work; they are the reserve's ("the driver's buffers").
- Every answer read its prompt (`out/measure.txt`): the picture's "A red circle and a blue square sit on a light green background above a green
  horizontal bar."

## Other models (the same executor, earlier records)

The executor's `scratch_bytes` at rest, the same after their requests where `peak_bytes` was read: 170,986,164 (alea-r4-3B-A0.7B,
`../recognised-from-files-2026-12-07`), 230,419,012 to 349,657,668 (seven quantized releases of 2B to 4B, `../m3-verification-2026-12-10/quantized`),
1,203,441,904 (Qwen4-35B-A3B at kestrel, linnet and wren, RTX 4080 SUPER), 1,342,789,896 and 1,409,085,736 (Qwen4-35B-A3B at wren for 3 and 4 users
on this L4, #1076's runs), 1,423,060,216 (Qwen3.8-Flash-Next at hummingbird, RTX 4080 SUPER, `../m3-verification-2026-12-10/ibis`), the most.

## A plan that fills the GPU

`out/bind16.txt` (`scripts/work2.sh`, the same machine): `fit ... --users 16 --context 262144` and `serve` with that plan, built with this
change's first figure (1.5 GiB whatever the users; the figure of the rule now is larger, 2,147,483,648 bytes for 16 users of 262,144, so the
plan it makes holds 1.44 GB less of keys and values than this one): 1,486,952,530 bytes of weights, 18,526,263,726 of keys, values and states,
2,692,845,056 of work with the tower's room, 23,511,367,680 in all, the GPU's free memory exactly. Ready in 3 s. At rest: the executor's work
774,772,204 bytes, keys and values 17,588,355,072, states 312,606,720, 3,265,462,272 bytes of the GPU free. Sixteen prompts of 50,589 tokens at
once: the ten answers the kept copy shows finished (the line was cut there), the server took the next request, and `peak_bytes` did not move; the
picture at the bound: the tower's 1,081,183,904 bytes over rest. nvidia-smi's most: 20,536 MiB. The old figure planned this case with
16,545,388,974 bytes of keys and values (`out/bind4.txt`, its fits). The same run for 4 users of 262,144 tokens: work 496,246,044, peak 15,532 MiB.

## The plan this gives

`plan::dynamic_work_for(users, ctx)` = 1,610,612,736 + users x (16,777,216 + 64 x ctx) bytes, on each GPU of the dynamic route; the reserve stays
the margin. MiniCPM-V-4.7-1B on the L4's preset for 4 users of 32,768 tokens: work 2,768,342,528 with the tower's room (was 4,679,267,430).

The recorded plans (`the_plans_are_the_recorded_ones`, re-recorded): 224 of their cases moved, every one the dynamic route's.
- On the 16 GB card (rtx4080s): Qwen3.5-9B at penguin loads, where it was refused ("needs about 13.1 GiB of GPU memory at penguin, and the GPU
  here has 15.2 GiB free"), alone, for 4 users and at 8,192 and 131,072 tokens asked; GLM-5.3-Flash at penguin asked for 131,072 tokens holds
  65,536 (was 32,768), and for 4 users at 8,192 holds the 4 (was 1); Intern-S2-Mobius at penguin keeps 457 of its experts a layer on the GPU
  (was 368; 289 for 4 users, was 204).
- On the 24 GB cards (rtx4090, l4): no case's context moved (each was the context asked or 32,768 already); Intern-S2-Mobius keeps 919
  experts a layer on the RTX 4090 (was 807).
- On larger machines: Qwen3.8-27B at penguin on two RTX 3090s holds 32,768 tokens (was 16,384), 65,536 where 131,072 are asked (16,384); on an
  RTX A6000 131,072 (65,536).
- Every other moved case: the work figure smaller, more experts on the GPU where the expert cache holds them.

## Not shown

- An executor on a GPU of more than 24 GB, or a model of more than 35B parameters on it. The base is the most measured on any model; the users'
  shares are MiniCPM-V-4.7-1B's alone (a model of more attention heads takes more a token of each user's context). None of the large mixtures the
  route runs over several GPUs (Kimi-K3, DeepSeek-V4, GLM-5.3) has run with this figure.
- The plan this change makes for 16 users of 262,144 tokens, loaded (the one that ran held 1.44 GB more of keys and values, so less room).
- The parts of the executor's work by name: the engine counts it as one figure.

## Files

`out/fit.json`, `out/fit.txt` (the plan on this machine before the change), `out/measure.txt` (the run), `out/serve.log`, `out/smi.txt`;
`out/bind16.txt` (the plan that fills the GPU), `out/bind4.txt` (4 users of 262,144, and the fits by both figures); `scripts/work.sh`, `scripts/work2.sh`, `scripts/longask.py` (`ask.py` and the pictures are `../l4-minicpm-v-tower-room-2026-12-11/scripts`').
