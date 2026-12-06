# Reading a long prompt: where the time went, and two of its three parts taken out, RTX 4080 SUPER (2026-12-06)

Follow-up to the speed table of 2026-12-05 (`rtx4080s-speed-table-2026-12-05`, its first gap: long prompts, worst on models with experts).
Before is main at f9b23caca; after is the same tree with this change's two commits; both built on the machine with the same command and flags.
The client and the method are the speed table's, with 2,000-token prompts added. Every figure is the median of five runs on a machine nothing
else was using. Lower is better for seconds and milliseconds, higher for tokens a second.
The table is of the change as first pushed; a fix made the same day (the section after it) left its figures where they are.

| Model and level | | 6,000-token prompt: first token, s | prompt, tokens/s | 2,000-token prompt: first token, ms | prompt, tokens/s | 100-token prompt: first token, ms | decode, tokens/s | decode after the 6,000-token prompt, tokens/s | 16 users: all users' decode, tokens/s | first token p50, ms | p95, ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite Swash 3B, penguin | before | 0.413 | 14532 | 81.9 | 24405 | 13.1 | 349.3 | 328.1 | 2486 | 58.3 | 81.9 |
|  | after | 0.202 | 29715 | 66.5 | 30053 | 13.4 | 351.9 | 332.4 | 2471 | 59.7 | 82.3 |
| | change | -51% | +104% | -19% | +23% | level (the runs spread 7%) | +0.7% | +1.3% | level (the rounds spread 4%) | level (see below) | level |
| Granite Swash 3B, kestrel | before | 0.380 | 15775 | 70.5 | 28369 | 11.3 | 461.6 | 425.6 | 3625 | 50.4 | 70.1 |
|  | after | 0.170 | 35307 | 55.0 | 36390 | 11.4 | 466.6 | 431.9 | 3627 | 50.3 | 70.7 |
| | change | -55% | +124% | -22% | +28% | level | +1.1% | +1.5% | level | level | level |
| Mellum 2.1 12B, kestrel | before | 0.647 | 9279 | 184.4 | 10845 | 25.4 | 265.9 | 247.7 | 1379 | 136.3 | 193.0 |
|  | after | 0.581 | 10336 | 184.5 | 10843 | 25.4 | 265.7 | 250.0 | 1358 | 136.1 | 193.4 |
| | change | -10% | +11% | level | level | level | level | +0.9% | level (the rounds spread 7%) | level | level |
| Granite 4.2 3B, penguin | before | 0.569 | 10545 | 167.7 | 11927 | 13.9 | 125.8 | 112.2 | 1561 | 95.1 | 136.6 |
|  | after | 0.569 | 10545 | 167.9 | 11915 | 14.0 | 125.8 | 112.2 | 1562 | 103.0 | 143.5 |
| | change | level | level | level | level | level | level | level | level | level (see below) | level (see below) |

Against the speed table's other engines, on the 6,000-token prompt (their figures are that record's, not measured again):

| Model and level | Glyd before | Glyd after | The other |
| :--- | ---: | ---: | :--- |
| Granite Swash 3B, penguin | 0.413 s, 14,532 tokens/s | 0.202 s, 29,715 | vLLM bf16: 0.115 s, 52,124. 3.6 times later before, 1.75 times after |
| Mellum 2.1 12B, kestrel | 0.647 s, 9,279 | 0.581 s, 10,336 | llama.cpp Q6_K: 0.590 s, 10,164. 10% later before, 1.5% sooner after |
| Granite 4.2 3B, penguin | 0.569 s, 10,545 | 0.569 s, 10,545 | vLLM bf16: 0.503 s, 11,930. Not changed |

The first token at 16 users is level, and the table's own session does not show it for Granite: the sixteen first tokens come a pass apart, and
where the median falls turns on how many of the prompts the first pass caught (one: 14, 54, 95, 136 ms; two: 22, 62, 103, 143 ms), which differs
from round to round with either build. Two more sessions of each build (`requests/*-run2-*`, `*-run3-*`): Granite's median 95.1 and 95.2 ms
before, 95.2 and 94.9 after; its 95th percentile 143.5 and 136.5 before, 142.9 and 143.2 after (so 136.5 to 143.5 with one build). Swash's
median 59.4 and 58.5 before, 58.5 and 58.8 after; its 95th percentile 82.0 and 82.3 before, 82.1 and 82.3 after.

## What the change first cost Gemma 4 12B, and the fix (the same day)

The bench job of the pull request (CI's own model, `google/gemma-4-12B-it:wren`, which has sliding-window layers) flagged a 4,000-token prompt 1.1%
slower with a band of 1.0%. Measured on a quiet machine with that job's command (`bench MODEL --suite gate --runs 5 --no-draft`, CI's cached copy
of the model read only; `scripts/gemma.sh`), main and the change in sessions one after the other in alternating order, eight sessions each; a
session's figure is its median of five, and the figure here the median of the eight sessions with the smallest and the largest (`gemma.tsv`):

| Gemma 4 12B, wren, one user | | 4,000-token prompt (3,753): prompt, tokens/s | first token, s | 1,000-token prompt (935): prompt, tokens/s | first token, s | decode after the 4,000-token prompt, tokens/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| The change as first pushed | main | 3431.7 (3421.0 to 3444.1) | 1.0936 | 3574.6 (3563.0 to 3593.4) | 0.2618 | 85.66 |
| | the change | 3404.0 (3399.9 to 3416.2) | 1.1025 | 3580.9 (3573.9 to 3590.8) | 0.2611 | 85.65 |
| | | -0.8%: real (the two ranges do not meet) | +8.9 ms | level | level | level |
| The change with the fix | main | 3433.1 (3421.1 to 3447.5) | 1.0932 | 3580.9 (3571.9 to 3595.2) | 0.2613 | 85.66 |
| | the change | 3431.4 (3419.4 to 3443.6) | 1.0937 | 3580.8 (3571.2 to 3591.8) | 0.2612 | 85.67 |
| | | level (-0.05%) | level | level | level | level |

So it was real, 0.8% and not the bench job's 1.1%, and on the 4,000-token prompt alone. The cause: the copies made beside a pass took up to 16
blocks at a time, and the pass is looked at only between two copies. Gemma's block is 5.5 MB (Swash's 0.46 MB): one copy of 16 was 34 ms
(4.7 ms out of the GPU's memory, 30 ms into the blocks' vectors), where main copied a block in 2.7 ms and looked after each. A pass that ended
sooner than its kind had been taking (Gemma's passes of 512 tokens are 125 to 155 ms by their place in the prompt) had its copy run on past its
end with the GPU idle: four copies, 134 ms, beside a pass of 125.5 ms in the session read (a timed build's lines, not in the tree). The passes
themselves were the same (155.3 and 155.7 ms, 125.5 and 125.6, 141.6 and 141.9): the copies beside a pass do not slow it. None of Gemma's
blocks was waited for before a pass, so the change's gain on Swash (the blocks a pass waits for) was never Gemma's to have. The fix: a copy
beside a step takes the blocks expected to take 4 ms together at most, one where a block alone takes longer (`SPARE_SECS`, `spare_fit`): Gemma's
blocks go one at a time as on main, Swash's fifteen at a time.

The first table above is of the change as first pushed. The same sessions run again with the fix (`results-fix.tsv`, `requests-fix/`,
`runs-fix.txt`; 2026-12-06, 09:59 to 10:09 UTC; before every one the card with no other process and 0% of the threads busy), 6,000-token
prompt's first token before and after: Swash at penguin 0.414 and 0.202 s (29,727 prompt tokens a second), at kestrel 0.380 and 0.170 s, Mellum
at kestrel 0.649 and 0.581 s, Granite 4.2 0.569 and 0.569 s; the 2,000-token prompt's 81.9 and 66.5 ms, 70.2 and 55.0, 184.6 and 184.6, 167.8 and
167.8; decode and 16 users level on all four (Granite's median first token at 16 users 95.4 and 102.6 ms, its 95th percentile 143.5 and 143.4:
the first pass's catch again, as above). The GPU checks were run again with the fix (`checks-fix.txt`).

## What it is in words

- **Better:** a 6,000-token prompt's first token comes in half the time on Granite Swash 3B at both levels (0.41 to 0.20 s lossless, 0.38 to
  0.17 s at kestrel) and 10% sooner on Mellum 2.1 12B; a 2,000-token prompt's a fifth sooner on Swash. Decoding after a long prompt is 1 to
  1.5% faster on the models whose sliding-window layers give blocks to the host as a reply is written (fewer, larger copies).
- **The same:** short prompts, decoding, 16 users at once, and everything on the dense model. Replies: the host tier's bytes are the same and
  an attention without sinks is the same bits; no stored reference or pin moved (below).
- **Still behind:** Swash reads a long prompt 1.75 times slower than vLLM's bf16. What is left is the experts' two products (the design note
  below), which this change does not touch. The dense model's 12% behind vLLM is not touched either (its passes are the products of the MLP
  and attention: the speed table's profile).

## Where the time went (Granite Swash 3B, penguin, a 6,000-token prompt: 0.413 s)

The prompt is three passes (2,048, 2,048 and 1,904 tokens). `where.txt` has the lines the figures are read from.

| | ms of the 413 | What it was |
| ---: | ---: | :--- |
| 1 | about 125 | The experts' two products, 42 ms a 2,000-token pass (the first, gate and up with the activation, 24.8 ms; the second, down with the weighted sum, 17.6 ms; 28 layers). Not changed here |
| 2 | about 114 | The attention of the layers that read the whole context: about 14, 40 and 60 ms in the three passes. Swash's attention has a sink a query head, and an attention with sinks ran its prompt rows on the warp kernel (a dot product a key a lane), not on the tensor cores |
| 3 | 106 to 113 | Not on the GPU, and not in the model's pass: 37 to 57 ms before the second pass and again before the third, the GPU idle. The host tier of KV pages copying 119 to 127 blocks to the computer's memory before the pass that writes them, 56 copies of 8 KiB a block (6,900 a pass) |
| 4 | about 21 | The shared expert's products, 7.0 ms a pass |
| 5 | about 16 | Attention's own products (q, k, v and o), 5.2 ms a pass |
| 6 | about 16 | The sliding-window layers' attention, 5.2 ms a pass (on the warp kernel too) |
| 7 | about 7 | The router, the choice and the plan of the pairs by expert, 2.3 ms a pass |
| 8 | about 6 | Norms, 2.0 ms a pass |
| 9 | about 3 | The host queueing the three passes (0.2 ms where a pass replays its pieces' graphs, 1.2 ms where it runs eager), the embedding's lookup 0.5 ms a pass, the scheduler 0.2 ms |

What the speed table's profile called "35 ms a pass not on the GPU" is row 3: all of it is the host tier's copies. Nothing of it is tokenizing
(the client sends token ids), routing or sorting rows by expert on the host (the choice and the plan are kernels: 2.3 ms a pass on the GPU, row
7), launching small kernels (a pass is queued in 0.2 to 1.2 ms), or the scheduler (0.2 ms a pass).

Why a prompt's own blocks go to the host. A sliding-window layer keeps the window and a pass behind the newest token; the blocks a pass wrote
before that go back to the layers' pool, named, and the next pass of the same prompt takes them. With the host tier on (the default), a named
block that is taken is copied to the host first, so that a later prompt that begins the same way finds it. Those copies were made after the
pass before had ended (they are of what it wrote) and before the next was queued. A dense model's blocks are not taken so (Granite 4.2: no
change); Mellum has sliding layers (66 ms of its 647).

The beliefs of the speed table's record, checked in the code: a dense product of more than 64 rows does unpack its matrix to bf16 and multiply
dense, at every level (`Dyn::lin_whole`, `decoded_way`; the profile's "a matrix decoded to bf16" stage is it), which is why a lossy level
reads a prompt no faster. The experts' two products are one grouped kernel over the packed stacks at every row count
(`MoeLayer::experts_products`; the library's `mma_moe_run`: "every call takes the step products"): a block a unit of 64 rows of a hit
expert, which decodes that unit's weights once for each 64 pairs of the expert. The pairs are sorted by expert on the GPU and each product is
one launch a layer, as vLLM's fused experts are (pairs sorted by expert into blocks of up to 64 rows, an expert a block, one grouped product
for gate and up and one for down); what differs is that vLLM's weights are bf16 and Glyd's are decoded in the kernel, once every 64 pairs.

## The change

Two commits. Neither changes a product or a level.

1. **The host tier copies a pass's blocks together, and beside the passes** (glyd-engine/src/dynamic/kvhost.rs).
   - The blocks of one copy are read together: each ring's blocks that are next to one another in its pool in one copy (a pass's 128 blocks
     were one run a ring: 56 copies where there were 6,900), into 64 MiB of page-locked memory on a stream of the tier's own, made at the
     first copy of several blocks. One block alone is read as it was.
   - A pass that waits for its blocks waits for the copy from the GPU alone; each block gets its vector in the computer's memory after the
     pass is queued, beside its work.
   - Blocks that no running step writes are copied without waiting for the step before; a copy beside a step skips a block that step writes.
   - The copies' measured rate no longer counts the wait for a step (it prices a copy back against running the tokens again: a faster rate
     takes a copy back a little sooner).
   - Measured: the wait between two passes 37 to 57 ms before; 21 to 24 ms with the runs alone (2.2 GB a second: the computer's memory, not the
     link: a vector of fresh pages a block); about 3 ms with the vectors made beside the pass.
2. **A prompt's attention with sinks runs on the tensor cores** (glyd-engine/kernels/attn.cu, src/dynamic/attn.rs). The prompt kernel adds the
   sink's share to each row's sum at its end, as the warp kernel and the decode's merge do. Heads of 64 and 128; heads of 256 and 512 (the GPU
   library's kernel), relative logits, masks, heads of 192 and narrower values stay on the warp kernel, and a decode row is as it was.

What each gave on Swash at penguin (the first commit alone built and run in a session of its own, `requests/swash-penguin-hostonly-u1.tsv`):
the 6,000-token prompt's first token 0.413 s before, 0.316 s with the first commit (97 ms less), 0.202 s with both (114 ms less again); the
2,000-token prompt's, one pass, 81.9 ms, 82.0 ms and 66.5 ms.

## What moved in the stored references

Nothing was recorded again.

- `logitscheck --fixtures`: 81 comparisons, 77 held to a reference, 4 pinned, 0 not held, with either build. Run with both
  builds and compared line by line, two of the 91 comparisons' figures differ, in the third digit and far inside their bounds (KL mean 1.0e-4,
  max 2.5e-4), both of families whose attention has sinks: `granite-moe` KL mean 1.42e-6 before and 1.41e-6 after, max 1.48e-5 and 1.45e-5;
  `flint` KL mean 8.62e-6 and 8.52e-6. `granite-swa` prints the same figures (KL mean 2.31e-8).
- An attention without sinks is the same bits: the kernel's sum is not touched where there is no sink (the dense model's pin,
  `dense.sm89-geforce-80sm`, holds; `usercheck dense --exact` and `roundcheck dense --exact` hold at every level).
- The host tier's bytes: `keepcheck --kv-host` on four families and with 12-bit pages on two (a conversation's blocks leave for others', come
  back, and its next turn is token for token the turn of a slot that never lost a block), and a unit test that holds several blocks read
  together to each read alone.
- `--exact-replies` is refused for models with sliding windows or experts, as before; where it holds (the plain dense family) its CI step's
  commands all pass (`checks.txt`).

## What is left: the experts' products, and the kernel they need (not built here)

After the change a 2,000-token pass of Swash is 66 ms, 42 of them the experts' two products; of Mellum at kestrel 184 ms, 131 of them.

**The kernel.** A tiled product for a prompt's pairs that adds each row's terms in the step products' order: the tiled kernel the library
already holds (`mma_gemm_big_kernel` with `MOE`: 128 pairs of an expert by two row blocks a block, a weight decoded once for the 128, producer
warps that decode and consumer warps that multiply) with its sums cut and combined as `mma_moe_kernel`'s are. It was the prompts' kernel until
2026-11-25 (commit e90508ae0), when every call was given the step products so that a pair's sum is the same whatever shares its call (a row
alone, a prompt's thousands, a GPU's slice, an expert cache's wave): the tiled kernel adds a row's terms in another order, and that commit's
message names the price ("prompts of many tokens lose the tiled GEMM's one decode of a weight for 128 pairs"), not measured then.

**What the order is** (kernels in gpu/glyd_gpu_kernels.h): `mma_moe_body` splits K among its 8 warps (4 ranges with the gate, even warps the
gate's rows and odd the up's), each range summed from zero by `mma.sync` m16n8k16 in step order; `warp_sums` adds warp w + 4's sum to warp w's,
and the four are added left to right: ((c0 + c4) + (c1 + c5)) + (c2 + c6) + (c3 + c7), with the gate (c0 + c2) + (c1 + c3) for each half; then
the bias and the activation (`silu`, the IEEE division, where the tiled kernel's epilogue has `silu_fast`), or the pair's weight into the fp32
workspace and `moe_sum_kernel`. The tiled kernel runs one accumulator through all of K. To give the same bits its consumers need: the stages
cut where a range ends (a stage is 4 steps and a range is ceil(K / 16 / 8) steps: 10 at K = 1,280, so a stage of 2 at each range's end); the
ranges taken in the order c0, c4, c1, c5, ... by producers and consumers alike; and two more sets of a consumer thread's 128 sums (the first
range of a pair, and the running total), which are 131 KB a block where GeForce Ada gives a block 99 KB of shared memory with the stages'
buffers in it, so they go in a workspace on the GPU, a slot a block in flight; and the same activation and weighted sum as the step kernel.
Both operands and the `mma.sync` are the step kernel's already (X's 16 rows by 16 columns as A, the decoded weights as B), so a range's sum is
the same instruction on the same values.

**The gain, and the arithmetic behind it.** Measured with the tiled kernel as it is (the other order; `where.txt` section 5): a 2,000-token
pass 24 ms shorter on Swash at penguin (82.1 to 58.3 ms) and 39 ms shorter on Mellum at kestrel (184 to 145 ms). Why: 2,000 tokens of 4 choices
over 48 experts are 167 pairs an expert on average; the step kernel decodes a unit once for each 64 pairs (3 times and more where the pairs
are uneven), the tiled one once for 128 (twice). Keeping the order adds a store and a load of a thread's sums at each of 8 range ends against
80 steps of 32 products, so a few percent of the product. Expected with it: Swash's pass 66 to about 43 ms and its 6,000-token prompt 0.202
to about 0.13 s (about 46,000 tokens a second against vLLM's 52,124: 12% behind where it is now 43% behind); Mellum's 6,000-token prompt 0.581
to about 0.47 s. It pays from about 64 pairs an expert: 16 prompts of 100 tokens in passes of 512 are 43 pairs an expert on Swash, so the
first tokens at 16 users would not move.

**What it would move.** Nothing, if it holds the order: that is its point, and its check is the bits of the step products at every layout
(the tiered and 12-bit lossless layouts, the integer and FP4 block layouts), at pair counts around a tile's edges, with uneven experts, with
the gate and with the weighted sum, on each GPU class's kernel set. If it is taken without the order instead (the kernel as it is), every
reference of a family with experts whose prompt is long enough to take it would have to be shown inside its bound again, and the checks that
hold a wave of the expert cache, a GPU's slice or a row alone to the whole layer's bits would fail as they did before that commit.

**Smaller, after it:** the shared expert (7 ms a pass on Swash) takes the packed product at every row count where the model's other dense
matrices take the decoded one past 64 rows; the attention of the full layers is now about 5 ms a pass at a short context and grows with it.

## What is not proven

- One machine, one day, one build each. Granite Swash 3B and Mellum 2.1 12B are the two releases with experts that were measured; the dense
  model shows only that it did not move.
- The first copy of several blocks in a server's life makes the 64 MiB of page-locked memory; what that costs the request it falls in was not
  measured (it falls in the warm-up here).
- A pass's blocks were one run a ring here (a fresh server, one conversation after another). A pool that has given out and taken back blocks
  for hours gives runs of fewer blocks, and so more copies; no such server was measured. The worst case is a copy a block and a ring, as before.
- The host tier's copies were measured with one user. With 16 users the figures did not move; what blocks leave there was not looked at.
- The attention with sinks on the tensor cores: attncheck (two cases against an fp64 attention with the sink in its sum), kindcheck and the
  stored references. Heads of 128 with sinks are held by the Flint case's stored reference (a small random model), not by a release;
  Swash's heads are 64.
- Another GPU class (the kernels were built for sm_89 alone), AMD's build of the kernels, more than one GPU.
- The design note's gain is the tiled kernel's as it is, less a guess of a few percent for keeping the order; the kernel is not written.

## Checks

On the GPU with the after build (`checks.txt`: each command, its last lines, its exit status; all 0): `attncheck`, `kindcheck`,
`logitscheck --fixtures glyd-engine/tests/logits`, `usercheck CASE --users 4 --level penguin` for the nine cases of the GPU job,
`keepcheck CASE --kv-host` (four cases; two more with `--kv12`), and the commands of the GPU job's exact-replies step. On the Mac:
`cargo fmt --all --check`, both `cargo clippy` configurations, `scripts/check_tree.sh`, the lib suite.

## Method

The speed table's (its README has the machine, the image, the client's rules and the caveats): one RTX 4080 SUPER, every server in
`nvidia/cuda:13.0.3-devel-ubuntu24.04` under the machine's GPU lock, `glyd-engine serve REPO:LEVEL --port 8393 --users N --ctx 8192 --no-draft`,
N 1 or 16 (each a new server), the same releases at the same revisions. What differs:

- The client has 2,000-token prompts (`scripts/load.py`, `scripts/mkprompts.py`: six more prompts of 2,000 ids, each a different stretch of the
  text after the others'). One user: a warm-up of one prompt of each length, then five of 100, five of 6,000 and five of 2,000 tokens. The
  prompts are of the tree at 0a759ea40 (the speed table's were of 811d1485e), so a figure here is not that record's to the digit.
- Before and after of a configuration ran one after the other (`scripts/runall.sh`), each session waiting until no CI job of the repository
  used the GPU, nothing else held the card and under 6% of the threads were busy: before all 16 sessions the card had no other process and at
  most 1% of the threads were busy (`runs.txt`). Sessions: 2026-12-06, 07:57 to 08:05 UTC; the repeats of the 16-user sessions 08:06 to
  08:10.
- Four users, the load time and the memory were not measured again.
- Builds: `scripts/build.sh` (the speed table's command and flags). sha256 of the binaries: before b3105f24ce3a4062..., after c30a6c5101a64ddb....

## Downloads and disk

The three releases by `glyd-engine pull` into the record's own directory (37.7 GB), deleted with the builds when the record was done. Free on
the disk: 262 GB before, 208 GB at the least seen, 263 GB after; for the Gemma question and the sessions run again the three releases were fetched
again and deleted again (264 GB before, 210 GB at the least seen, 264 GB after), and nothing was fetched for Gemma 4. CI's caches were not touched (the library CI built was read from its cache for
`where.txt` section 5). No CI job used the GPU during a session of the table.

## Files

- `results.tsv`: the table's figures with each one's smallest and largest (`scripts/summarize.py`; `scripts/table.py` makes the first table).
- `requests/`: a line a request, one file a session (`-base-`: before, `-new-`: after; `-run2-`, `-run3-`: the repeats at 16 users;
  `-hostonly-`: the first commit alone).
- `runs.txt`: each session's command, the card, the load and the other processes on the card before and after.
- `where.txt`: the lines the ranking is read from, and the tiled kernel's measurement.
- `checks.txt`: the GPU checks.
- `gemma.tsv`: the Gemma 4 12B sessions (`g`: the change as first pushed, `h`: with the fix; a line a session and prompt length).
- `results-fix.tsv`, `requests-fix/`, `runs-fix.txt`, `checks-fix.txt`: the table's sessions and the GPU checks again, with the fix.
- `scripts/`: `build.sh`, `pull.sh`, `mkprompts.py`, `session.sh`, `load.py`, `runall.sh`, `summarize.py`, `table.py`, `checks.sh`, `gemma.sh`.
