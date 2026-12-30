# A range of layers as a worker: glyd-range/1

What it is for: one model run across several processes or machines, a contiguous range of its layers in each, when one
GPU cannot hold it or the work is spread over several computers. Starlings (our distributed inference) starts the workers
and carries the tensors between them; any program that speaks the frames below can. Each worker holds only its layers'
weights, keys and values; together they give the whole model's tokens and logits, bit for bit.

`glyd-engine rangeworker` (src/dynamic/range.rs) is the process, in the release build. It loads its layers with the stage
loader that `serve --split` cuts a model over GPUs with (`split::ranged`: the dynamic route's loaders and the dense
lowering's, every expert of the stage on its GPU), so every model description that `serve --split` cuts runs as workers;
another is refused at start, in the loader's words, before a weight is read. The proof is `glyd-engine rangecheck`, a
development build's. The numbers are from one run on an
RTX 4080 SUPER with Qwen3.5-9B: [benchmarks/gpu/rtx4080s-range-2026-10-20](../benchmarks/gpu/rtx4080s-range-2026-10-20/README.md).
`glyd-range/1` is what `describe` says in `protocol`; a change that breaks a client of this page gets a new number.

## What a stage is

A stage runs layers `a..b` of the model on one GPU and holds only their weights. The first stage (`a == 0`) holds the
embedding and embeds the tokens; the last (`b == layers`) holds the final norm and the LM head, and picks the greedy
token. A middle stage holds neither. Each stage owns the keys and values of its full-attention layers (bf16, for the
whole context, made at load) and the states of its linear-attention layers (zeroed at a new sequence). Nothing is shared
between stages but the boundary tensors of each chunk.

The whole model on one GPU is the stage `0..layers`: the same code, the same kernels, the same launch order. That is why
the stages reproduce it bit for bit: a cut adds two copies (GPU to host, host to GPU) of tensors the whole model keeps on
the GPU between two layers, and nothing else.

## The boundary

What a stage hands the next is what the whole-model path has live between layer `l` and layer `l + 1`: the engine's
slots that a later operation reads (`Dyn::boundary`), each bf16 `[rows, width]`, the residual X first. `describe` lists
them (`boundary.tensors`: name, slot, shape) before anything is loaded, from the model's description lowered from its
config; `prepare` checks that the loaded stage hands over exactly those. Random models of the layouts, as `describe` says:

| layout (random case) | tensors after the residual | bytes a row |
| :--- | :--- | :--- |
| Qwen3.5 (qwen35), plain dense (dense) | mlp_out | 4 x hidden |
| described layers (granite), with experts (granite-moe) | h, mlp_out, o | 8 x hidden |
| described layers with experts (mellum, cohere2-moe, minimax) | mlp_out | 4 x hidden |
| Kimi-K3 (kimi), AliceAI, Inkling 2 | blk (the completed blocks, 2 or 3 x hidden) | 6 or 8 x hidden |
| GLM-5.3-Flash (glm), DeepSeek-V4, Hunyuan | h, o, s (the four residual streams) | 14 x hidden |

A stage after the first whose layers read the chunk's token ids (an n-gram memory's rows, a hash-routed block of experts:
Hunyuan's and Qwen3.8-Flash-Next's layouts) says `boundary.tokens: true`; its `run_chunk` then carries `tokens` (exactly
its `rows`, each in the vocabulary) beside `rows` and the body. Any other later stage refuses `tokens`.

Qwen3.5's, in full: a pair, not one tensor:

| order | name | slot | what | shape | dtype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | residual | X | the residual stream before layer `l`'s MLP output is added | [rows, hidden] | bf16 |
| 2 | mlp_out | D | layer `l`'s MLP down product | [rows, hidden] | bf16 |

Layer `l + 1` begins with `NormAdd`: `x = bf16(x + d)`, `h = bf16(rmsnorm(x) (1 + w))`; the final norm after the last
layer does the same add before its norm. Nothing else a layer wrote is read later (H, O and the attention's slots are
written before they are read in the next layer). So the stage hands over X and D as they are, in bf16, and the next
stage's first operation is the whole model's: the sum is rounded once, in the same kernel, at the same point. One fused
tensor would also be exact (the add is the next layer's first step, rounded to bf16 before anything reads it), but it would
be an extra launch on the sender for nothing; the engine carries the pair.

Byte layout of a chunk's boundary (`rows` tokens): the residual, row-major, `rows x hidden` u16 little-endian (the bf16
bits), then mlp_out the same; `2 x rows x hidden x 2` bytes in all. Qwen3.5-9B (hidden 4,096): 16,384 bytes a token; a
1,024-token chunk is 16 MiB. The last stage takes the pair in and gives the token and its logit back, and the logits of
the last row as a body where asked (`logits` true: `vocab` u16 bf16 words, 496,640 bytes for Qwen3.5-9B; `logits` `"f32"`:
the floats as the head left them, twice the bytes). With `head_rows` k it runs the
head on the last k rows of the chunk (a draft's check): a greedy token a row, and the k rows' logits as the body
(`k x vocab` values, row after row) where asked. A stage that is not the last gives no logits.

Positions: explicit. A chunk carries `position_start`; row `i` is position `position_start + i`. Each stage holds the
rotary tables and applies the rotary embedding to its own full-attention layers' queries and keys; nothing about
positions crosses the boundary but that number. A chunk must continue the session (`position_start` is the tokens the
session holds); a chunk at an earlier position is refused (a repeat of an executed step is answered from the kept reply
instead, below).

State ownership and reset: the KV of a stage's full-attention layers lives in the stage (bf16, `context_tokens` positions,
written by position); the convolution state (bf16) and the delta-rule state (fp32) of its linear-attention layers live in
the stage. `begin_session` zeroes the states and sets the position to 0; the KV is overwritten as positions are used.
One session at a time per stage by default; `--sessions N` gives each of up to 16 sessions its own KV and states (below). The first stage also holds the embedding
(packed), the last the final norm and the LM head.

In the engine the same thing in one process is `Dyn::stage_rows(tokens, at, io, head)` (the first stage embeds `tokens`,
a later one reads `io`; a stage that is not the last writes `io`; the last runs the head on the last `head` rows, at most
what `Dyn::set_head_rows` made room for, 1 by default; `Dyn::head_out` reads them),
`Dyn::boundary()` says the slots and widths, and `split::Split` chains stages on threads (one GPU each, or the same GPU
twice, as `rangecheck` does). `Dyn::layer_costs()` gives each layer's bytes.

The other families' stages (Gemma 4, Nemotron, GLM, Muse, DeepSeek-V4 in `Split`) hand over the slots `X, H, D, O, S`
where the model has them, as before this change; their boundary is not reduced to the live pair here.

## The process and its protocol

```
glyd-engine rangeworker --model MODEL[:level] --layers A..B [--ctx N] [--chunk N] [--head-rows N] [--sessions N] [--device D] [--layout L] [--fp8-coded] [--places N --host-bytes B] [--cpu-threads N] [--no-graph] [--boundary slots|residual]
```

MODEL is a directory (a glyd/NAME-LEVEL snapshot, a lossless glyd-v4 save, or a bf16 checkpoint packed at load) or a Hub
id in the cache; `ORG/NAME:level` takes glyd/NAME-level from the cache. `--head-rows N` (1 to 64 and the chunk; 1 by
default): the most rows the last stage's head runs on in one chunk; each row more costs the last stage `vocab x 2 + 8`
bytes and the LM head's workspace for that many rows where it needs more (Qwen3.5-9B linnet, `--head-rows 8`: 3,476,536
bytes more scratch, the workspace unchanged). `--sessions N` (1 to 16; 1 by default): the sessions open at once, each with
its own KV and states, made at `prepare` ([several sessions a stage](#several-sessions-a-stage---sessions-n)). `--layout L` packs a checkpoint
at load in that layout (`i6` kestrel, `i5` linnet, `i4` wren, `mma` or `mma12` penguin; a saved directory keeps its own);
`--fp8-coded` holds an FP8 release's matrices coded (the same values in about 7 bits of 8) where a plan says only that fits, as `serve` does. `--places N
--host-bytes B` keeps a mixture's experts in this computer's memory, as `serve` does where the GPUs do not hold them: N of a layer's have a place on the
GPU at once, and B is what every expert of the stage's layers takes in memory (the plan's `spread.places` and `spread.host_per_stage` of the stage; describe's
`stage` then says both). It is refused before a weight is read where the computer has less memory free than they take with the worker's own. The worker loads nothing until `prepare`. Its
standard input and output carry frames; its standard error is its own lines (the load's, errors'). `--no-graph` is a
development build's.

`glyd-engine rangeworker --rate [--device D]` takes no model: it prints one line of JSON, what this GPU reads its memory at (`reads_gbs`; measured on the
GPU's first use on this computer and kept, null where it cannot be), and ends. Each machine of a cluster says it with its GPU's memory, and the plan gives
a faster machine more of the layers.

A frame: `[u32 head bytes][u32 body bytes][head][body]`, the lengths little-endian, the head UTF-8 JSON, the body raw bytes
(the boundary tensors or the logits, never JSON numbers). A head is 1 byte to 1 MiB; a body at most `limits.max_body_bytes`
(describe: the chunk's boundary or `--head-rows` rows of logits, whichever is more, at most 64 MiB). A length past its limit is refused
before anything is allocated, and the worker ends (the stream is not trusted past it). Every request has `op` and `id`
(1 to 128 of letters, digits, `_`, `.`, `-`); every reply carries the `id`, `ok`, and the fields below or `error`.

| op | request | reply |
| :--- | :--- | :--- |
| `describe` | | `protocol`, `build`, `incarnation`, `pid`, `model` (dir, family, layers, hidden, vocab, level, weights: the level, the layout asked or `own`, and `fp8` `coded` or `gpu`, which every stage of one cluster must share), `stage` (layers, first, last, embedding, final_norm, lm_head, sampling), `boundary` (dtype, byte_layout, bytes_per_row, tensors, tokens, in, out, positions), `state` (kv, recurrent, reset, from, marks: whether the model has recurrent states, mark, verify), `limits` (context_tokens, chunk_tokens, max_head_bytes, max_body_bytes, sessions: `--sessions`, 1 by default, step_rows: the most rows of one `run_step`, 16, kept_replies, kept_reply_bytes, head_rows: the last stage's `--head-rows`, 0 on the others, verify_rows: 8), `ops`, `device` |
| `inspect` | | `available` false before `prepare`; after it: `layers` [{layer, kind, weights_bytes, kv_bytes_per_token, state_bytes}], `embedding_bytes`, `lm_head_bytes`, `small_tensors_bytes`, `kv_bytes_per_token`, `state_bytes`, `boundary_bytes_per_token`, and the allocation (below) |
| `prepare` | | loads the stage: `instance` (a handle), `load_s`, `describe`, `weights_bytes`, `kv_bytes`, `state_bytes`, `scratch_bytes`, `engine_bytes`, `peak_bytes`, `device` {name, compute_capability, free_bytes, total_bytes}. A second `prepare` is refused until `unload` |
| `commit` | `instance` | `committed`, `ready`. Nothing runs before it |
| `begin_session` | `instance`, `from` {`session`, `keep`} (optional: [an open session goes on as a new one](#a-session-that-goes-on-from-another-begin_sessions-from)) | `session` (a handle), `context_tokens`, `kv_bytes`, `state_bytes` (the session's own), `tokens` 0. The states zeroed. While fewer than `limits.sessions` are open. With `from`: `tokens` is how many it holds |
| `run_chunk` | `session`, `phase` (prefill, decode), `position_start`, `head` (true: the last stage runs the head on the last row), the first stage: `tokens` [ids]; a later stage: `rows` and the body (the boundary of the stage before); the last stage: `logits` true for the body in bf16, `"f32"` for it in floats (`body` {dtype} says which), `head_rows` k (1 by default: the head on the last k rows, at most the chunk and `--head-rows`), `sampling` {temperature, top_p, top_k, min_p, seed, step} (below; with head_rows 1); any stage: `verify` true (a verify chunk: phase decode, 1 to `verify_rows` rows), `keep_previous` K (below: drafted tokens), `mark` true (phase prefill: [the states copied aside](#a-session-that-goes-on-from-another-begin_sessions-from)) | `rows`, `position_end`; a stage that is not the last: the body (the boundary) and `body` {what, rows, bytes}; the last, with `head`: `token`, `logit` (the last row's: the greedy token, or the drawn one and its logit), `tokens` [the greedy token of each of the k rows] where `head_rows` was given, and the logits' body where asked (`body` {what, dtype, rows k, width, bytes}) |
| `run_step` | `rows` [{`session`, `position_start`, `token` where the stage reads the ids (the first; a later one whose layers do), `sampling` on the last stage where the token is to be drawn}]: a decode step of 1 to `step_rows` sessions, a token each, each session once; a later stage's body is the rows' boundary, one row after another (each its tensors in the declared order) | `rows` [{`ok`, `position_end`, and on the last stage `token` and `logit`; or `ok` false, `error` and `cancelled` (whether the session takes no more chunks; false: it is as it was)}], in the request's order; `passes` (how many the rows took); a stage that is not the last: the body (the boundary rows of the entries that ran, in order) and `body` {what, rows, bytes} ([below](#a-step-of-several-sessions-run_step)) |
| `status` | `session` (optional) | `state` (empty, idle, running, cancelling, cancelled), `incarnation`, `instance`, `session`, `session_cancelled`, `tokens` (the named session's, else the earliest begun open one's), `running` {id, op, ms, session} or null, `sessions` [{session, tokens, cancelled}] (every open one, in the order begun), `draws` {from_gpu, read_row} (the sampled tokens this process drew from what its GPU made of the row, and by reading the whole row: none is to be of the second). Answered by the control thread at once, whatever runs |
| `cancel` | `session` | the status (that session's). The session takes no more chunks; a chunk under way runs to its end, its output is withdrawn (its reply is an error), the state has it. Another session is not touched. `end_session` closes it |
| `end_session` | `session` | `ended`, `tokens`, `cancelled`. Waits its turn behind a chunk under way |
| `unload` | `instance` | `unloaded`, `retained_bytes` (the engine's buffers left: 0). Refused while a session is open |
| `exit` | | `bye`; the process ends. The end of the input ends it too, after what is queued |
| `tokenize` | `text`, `chat` (false: the text as glyd serve takes a plain prompt, the tokenizer's special tokens added; true: a chat of one user message through the model's chat template with its generation prompt, as serve renders it); or `messages` [{role: system, user or assistant, content}] (1 to 256 turns, the last a user's): a chat through the template with its generation prompt, as serve renders the same messages (with no template, serve's lines of `role: text` and `assistant:`); `thinking` (a template's `enable_thinking`; the template's default where not given) | `ids`. Answered by the control thread; the first `tokenize` or `detokenize` loads the tokenizer and the template from the model directory (no weights, no `prepare` needed) |
| `detokenize` | `ids`, `skip_special` (true by default, as serve) | `text`: the whole text of the ids. A caller that streams sends the running ids and takes what is new; control thread |

The allocation fields are the engine's own counters (the bytes it asked the driver for, as `/v1/glyd/info` counts them):
`weights_bytes`, `kv_bytes`, `state_bytes`, `scratch_bytes` (the activations for a chunk, the products' workspaces, the
logits, the rotary tables), `engine_bytes` their sum, `peak_bytes` the most so far. The CUDA context and the kernels' code
are not in them: about 300 MiB a process in nvidia-smi (the record: a linnet worker at 3,694 MiB against 3,398 MiB of buffers).
The record's numbers for Qwen3.5-9B: a stage of 16 layers holds 6.03 GB (penguin), 3.10 GB (linnet), 3.66 GB (kestrel) of
weights, 21,233,664 bytes of KV for 1,296 positions, 25,755,648 bytes of states and 416,096,036 bytes of scratch (a 1,024-token
chunk's); the boundary is 16,384 bytes a token.

Threads: a control thread reads the frames and answers `describe`, `status`, `cancel`, `tokenize` and `detokenize` itself; an executor thread owns
the engine and runs the rest in the order they came, one at a time. Replies can interleave: a `status` sent during a
`run_chunk` is answered before the chunk's reply. Each reply is written whole.

Handles and incarnations: `prepare` and `begin_session` give opaque handles, `i-<incarnation>-<n>` and `s-<incarnation>-<n>`,
the incarnation a number of this process start (`describe` says it). A handle of another incarnation is refused and the
refusal says so: a restart invalidates every handle, nothing revives one. A handle is not a pointer, a pid or an address.

Sampling: `sampling` on the last stage's `run_chunk` draws the last row's token with glyd serve's sampler (sampler.rs): the
model's generation_config.json values where a field is not given (serve's defaults), temperature 0 to 2 (above 0 and below
0.01 is 0.01; 0 is greedy), top_p above 0 to 1, top_k (0: all), min_p 0 to 1, `seed` (0 to 2^64 - 1, required) and `step`
(required: the tokens of the answer before this one, 0 for the token after the prompt, at most the context). Serve's
generator starts from the seed and draws once a sampled token; the worker starts it from the seed and moves it on `step`
draws, so the request alone says the token: the same seed, step and logits give serve's token, and a repeat of the request
gives the same. No penalties (repetition, presence, frequency) and no logit_bias: they need the tokens so far; a request
with one is refused, and a model's default repetition_penalty is not applied. Ask for the logits and apply them on your
side if needed. The token is drawn on the worker's GPU as one GPU's scheduler draws it (`sched::draw_row`): from the row's
candidates and, where the cut or the point lies past them, the weights and tokens of ranges of the row, every sum exact in any
order; the row is not read on the host for it (its body only where `logits` is true, and the drawn token's `logit` is the
model's logit of it, whether or not the body comes). `status`'s `draws` counts them.

Repeated requests: the worker keeps the last 256 requests by id with their replies (their bodies up to 64 MiB in all; the
oldest bodies are let go first). The same id with the same request comes back from the kept reply and is never run
again: a `run_chunk` sent twice (a lost reply) runs once, the state moves once. The same id with a different request is
refused ("differs from this one"). A repeat whose reply was let go is refused and says so. A new request at a position the
session has passed is refused ("position_start"). Nothing is retried by the worker; an ambiguous loss is the caller's to
repeat by id, which is safe.

## Drafted tokens: verify chunks and keep_previous

Several drafted tokens per hop: a decode chunk of rows `[t0, d1 .. dk]` (t0 the last confirmed token, d the drafts,
k at most 7) through every stage, then the next chunk keeps the rows that were right and drops the rest.

- `verify: true` on `run_chunk` (phase `decode`, 1 to `limits.verify_rows` rows, 8): a verify chunk. Each row runs as a
  decode step at its position would (the delta rule one row after another, the decode step's attention, products of at
  most 8 rows, which take the one-row kernel), so row `i`'s boundary, token and logits are the plain step's at
  `position_start + i`, bit for bit. Before the pass the stage copies its linear-attention states aside and keeps each
  such layer's inputs for the pass (b, a and the convolution's input rows).
- `keep_previous: K` on the next `run_chunk` (any phase): before it runs, the stage keeps the first K rows of the verify
  chunk (1 to its rows) and drops the rest: the linear-attention states go back to before the verify chunk and the
  convolution and delta rule run again over the K kept rows' inputs; the keys and values past them are written over by
  the next rows before any row reads them. The chunk's `position_start` must be the verify chunk's + K. One request
  does both; a refused request changes nothing.
- Every stage gets the same `verify`, `keep_previous` and `position_start`: first, middle and last alike.
- Refused: `keep_previous` 0 or past the verify chunk's rows, `keep_previous` when the session's last chunk was not a
  verify chunk, `verify` on a prefill chunk or on more than `verify_rows` rows, a `position_start` other than the
  verify chunk's + K. A chunk with no `keep_previous` after a verify chunk keeps all its rows. A verify chunk of 1 row
  is a plain step (no copy); `keep_previous: 1` after it is allowed.

Greedy, the way Starlings uses it: the last stage runs `head_rows: k + 1` and gives each row's greedy token g_i in
`tokens`. a = the longest prefix with g_i == d_(i+1); the new tokens are d1 .. da and g_a. The next chunk is
`[g_a, new drafts]` with `position_start` = start + a + 1 and `keep_previous: a + 1`. Sampling on the last stage stays
head_rows 1 (refused with more rows); draw on the caller's side from the logits' body for anything else.

Cost on the RTX 4080 SUPER, Qwen3.5-9B linnet ([the record](../benchmarks/gpu/rtx4080s-range-rewind-2026-10-22/README.md)).
The whole model in one process (24 linear-attention layers, 64-token prompt): a one-row step 9.28 ms; a verify pass of 8
rows 10.26 ms, of it the states' copy 0.17 ms (51,511,296 bytes); a rewind keeping 1 to 7 of the 8 rows 0.40 to 0.59 ms
(0.03 ms more a kept row; keeping all 8 does nothing). Two worker processes on the one GPU: a plain step 9.89 ms a token;
verify chunks of 8 rows with 0 to 7 drafts kept in turn (4.3 tokens a chunk) 12.80 ms a chunk, 3.02 ms a token. The
first verify chunk allocates the room: a copy of the stage's states, 8 rows of each linear-attention layer's inputs and
the decode attention's parts for 8 rows (a 16-layer stage of Qwen3.5-9B: 25,755,648 + 2,371,584 + 2,113,536 bytes).

In the engine: `Dyn::verify_rows(tokens, at, io, head)` (`stage_rows` as a verify pass), `Dyn::rewind(keep)`,
`Dyn::verified()` (the last chunk's start and rows where it was one), `Dyn::keep_states()` (the copy alone).

## Several sessions a stage: --sessions N

For a pipeline of several requests: stage 0 runs some requests' rows while stage 1 runs the others'. `--sessions N` (at most
16) makes room at `prepare` for N sessions. Each has its own keys and values (the whole context's) and its own
linear-attention states; the activations, the workspaces, the head's outputs and a verify pass's attention parts are the
stage's, shared: one pass at a time on a stage, the requests run in the order they came. A prompt's chunk and a verify chunk
are one session's pass (`run_chunk`); the next token of several sessions is one pass for them all (`run_step`, below). In the
engine: `Dyn::stage_seqs(n, head_rows)`. Where the model's rows may share a pass the sessions' keys and values are the
scheduler's pages, each session's whole context reserved for it; elsewhere each session is a sequence of its own
(`Dyn::add_seqs(k)`, `Dyn::select(i)`: the sequence's buffers, position, verify state and graph swapped in, nothing copied).

- `describe`: `limits.sessions` is N. With `--sessions 1` (the default) describe is what it was, byte for byte.
- `prepare`: `kv_bytes`, `state_bytes` and `engine_bytes` count every session's. `begin_session`'s `kv_bytes` and
  `state_bytes` are the session's own, the copy at its mark with them. `inspect`'s per-layer `kv_bytes_per_token` and `state_bytes`, and its
  `state_bytes`, are one session's without that copy; its allocation fields are `prepare`'s.
- `begin_session` gives a new handle while fewer than N are open; past that it is refused ("this worker takes N at a
  time"). An ended session's room is the next one's.
- `run_chunk`, `end_session` and `cancel` name their session; the chunk runs on that session's buffers only.
  `position_start`, `verify` and `keep_previous` are each session's own: a verify chunk of A, then chunks of B, then A's
  `keep_previous` is right.
- `cancel` marks the named session only. The others go on as if nothing happened: their chunks run, their state is
  not touched, before and after the cancelled one's `end_session`. A chunk of the cancelled session under way runs to
  its end and its reply is an error, as before.
- `end_session` ends that session; the others go on. `unload` is refused while any is open.
- `status` takes an optional `session`. Its `session`, `session_cancelled` and `tokens` are that session's, or the
  earliest begun open session's where none is named (with one session: that one, as before). `state` is `running` while
  any request runs on the stage (any session's), `cancelling` while a request of this session runs after its cancel,
  `cancelled` where this session is cancelled, else `idle` (`empty` before `prepare`). `running` carries `session` (the
  session the request names, or null, as for a `run_step`). `sessions` lists every open session, {session, tokens, cancelled}, in the order
  begun. A `status` naming a session that is not open is refused, as `cancel` is.
- One change for one session too: `session_cancelled` is true and `state` `cancelled` as soon as a cancel is asked. Before,
  a cancel with no chunk under way left `session_cancelled` false and `state` `idle` until the next request ran.

### A session that goes on from another: begin_session's from

`from` {`session`, `keep`}: that open session ends and a new one goes on in its place, on its room, after its first
`keep` tokens (1 to the tokens it holds). Nothing is copied or computed: their keys and values are where they were, and
the next chunk's `position_start` is the reply's `tokens`. That is `keep`, or a place before it the model can go back
to, or 0 where there is none (the session then begins as any other): keys and values are kept by position, so an
attention model goes back to any place, and one with sliding windows to any place whose windows all its layers still
hold, which is about a chunk before the session's end; recurrent states are what they are after the last token, so a
model with them goes on at the session's end, at its mark, or among the rows of a verify chunk that was its last. The
old handle is not valid any more, and the new session is not cancelled and has no draft on the way. A `from` that is
refused (a session that is not open, one that was cancelled, a `keep` of 0 or past what it holds) leaves the session as
it was. The tokens themselves are the caller's to remember: the worker does not hold them, and the caller says how many
are the same.

The mark is where a session's recurrent states were copied aside: a `run_chunk` of a prompt with `mark` true copies them once
it has run, so its end is a place `from` goes back to from any after it. A session has one copy, the last chunk's that asked
for one, and keeps it as it goes on under a new handle after the mark; one that goes on before it has none. A stage whose
layers have no states copies nothing and goes back to any place: the caller marks every stage of one model alike
(`describe`'s `state.marks`, the same on each) and asks all for the same `keep`. The room is taken at `prepare`, a second
time every session's states, and is part of `state_bytes`.

### A step of several sessions: run_step

One pass takes the next row of each session named, whatever their positions; every row is bit for bit the one that session's
own `run_chunk` of it gives (the token, the logit, the boundary handed on), so which sessions share a step changes no answer.
Models whose rows do not share a pass to the bit take the same request in a pass a row (`passes` says how many). Every entry
is checked by itself before anything runs (its session open and not cancelled, its position the session's next, its token in
the vocabulary, its boundary's numbers finite, its `sampling` readable): one that fails is refused alone, with `cancelled`
false, and leaves its session as it was, and the others run. A session cancelled while the step runs gets no output of it. A
pass that fails ends every session that had a row in it (`cancelled` true): its rows may have run. A step takes no `verify`,
no `keep_previous` (a session that drops rows of a verify chunk goes on with `run_chunk`), no `head_rows` and no `logits`.
The whole request is refused where it has no rows, more than `step_rows`, a session twice, or a body of another size.

`rangecheck MODEL --steps N` checks it (below).

Cost of a session on the RTX 4080 SUPER, Qwen3.5-9B linnet ([the record](../benchmarks/gpu/rtx4080s-range-sessions-2026-10-22/README.md)).
A session more on a stage of 16 layers: its keys and values (16,384 bytes a token: 134,217,728 at ctx 8,192) and its
states (25,755,648 bytes); prepare's `engine_bytes` 3,677,122,908 with `--sessions 1`, 3,837,096,284 with 2; the
device's free bytes 5.7 MB lower still (the graph, the driver's rounding). Its room and graph are made at `prepare` in
about 12 ms. A pass costs the same: the whole model's one-row step 9.34 ms alone and 9.34 ms with two sequences in turn;
two worker processes on the one GPU, a plain step 9.92 ms with one session, 9.87 ms with two in turn (one client sending
the passes one after another: nothing overlaps here). For Qwen3.8-27B (64 layers: 16 full-attention, 48
linear-attention) a session is 64 KiB a token and 147 MiB of states for the whole model; on a stage of half the layers
32 KiB a token and 73.5 MiB (330 MiB at ctx 8,192; not run here).

## rangecheck

```
glyd-engine rangecheck MODEL[:level] [--prompt 1024] [--new 256] [--cut L | --cuts A,B] [--ctx N] [--chunk N] [--device D] [--no-graph] [--workers [--worker-exe PATH] [--sessions 2]]
glyd-engine rangecheck MODEL[:level] --steps N [--plant swapped|another|window|early|late] [--prompt 1024] [--new 256] [--cut L | --cuts A,B] [--ctx N] [--chunk N] [--device D]
```

A development build's command (it loads the model three times and is a proof, not a tool). `--worker-exe`: the workers
from another build of the program (a release build's) against this build's whole model. CI has no GPU: there
`glyd-engine/tests/rangeworker.rs` starts the worker as the build ships it, with no GPU and no weights, and checks
`describe`, `tokenize`, `detokenize`, `inspect` before `prepare`, a refused handle and `exit`.

One process, one GPU: the whole model loaded, a prompt of N random tokens (`report::random_prompt`, the bench's) and
`--new` greedy tokens, every step's logits and token kept; the whole model freed; the stages loaded
(`Split`, each stage's weights once, cut before each of `--cuts`, or in the middle), the same run, every step's logits and
token compared bit for bit; with `--workers`, the whole model once more (the scheduler's sampled replies made between the two), and the stages again as `glyd-engine rangeworker` processes chained through the
protocol, compared the same way, then the protocol's rules: a repeated request id, a conflicting repeat, a stale position,
another incarnation's handle, an unknown op, `status` during a chunk, `cancel` during a chunk; then `tokenize` and
`detokenize` (a text there and back, and as a chat; the text is one the model's tokenizer gives back as it was given, so a
random model made with `logitsmodel CASE DIR --servable` is one the check can use), three kinds of seeded sampled runs of up
to 16 tokens each (a temperature with top-p and top-k, a flat top-p past the GPU's candidates, a top-k of 200 with top-p and
min-p) from fresh sessions, with the rows' body asked for and without it: the same tokens and `logit`s both ways, the same as
serve's sampler drawing token after token over the same logits, and one GPU's scheduler's reply to the same request (the
whole model's `sched::Sched`, its tokens and the row each was drawn from) token for token, every row and every reply's `logit`
bit for bit; the last sampled request sent again (the kept reply, not a new draw); the last worker's `draws`: every sampled
token from the GPU's view of the row, none by reading it; a repetition penalty refused with the session as it was; and the head on 8 rows (the prompt, then the first 8 greedy tokens as one chunk with
`head_rows` 8: every row's token and logits equal to the whole model's on the same chunk, bit for bit; the last worker runs
with `--head-rows 8`); drafting (the prompt, then verify chunks of 8 rows whose 7 drafts are the plain run's next a
tokens and then wrong ones, a = 0 to 7 in turn, each next chunk with `keep_previous: a + 1`: every kept row's token and
logits equal to the plain run's, bit for bit) and its refusals; with `--sessions 2` (the workers started with it) two
sessions on every worker, a pass of each in turn (a prompt chunk, a step or a verify chunk): A on the prompt, B on another
(the prompt backwards, a quarter shorter); a third session refused; both plain to half the tokens, then A cancelled (its
status cancelled, B's idle, A's next chunk refused), B 4 steps alone, A ended, a session C on A's room from position 0 in
turn with B to the end; then A drafted with B plain, then both drafted; then both sampled (A's first kind, B's third on its own prompt), each against one GPU's scheduler's reply to its request, and the draws counted again. Every session's tokens and logits against its own
prompt's whole-model run, bit for bit. Then `end_session`, `unload`, `exit`. Before the stages, the whole model times a
step, a verify pass of 8 rows, its states' copy and a rewind to each keep; with `--sessions 2` also a second sequence's
bytes and graph capture, and a step of each in turn against a step alone. Prints "all checks passed", or the first
difference and exits 1.
Each run's SHA-256 of (tokens, logits) is printed. On a random model: `glyd-engine logitsmodel qwen35 DIR --servable` (the
tokenizer and chat template `--workers` needs; `qwen35-wide` is the other dense shape), then `glyd-engine rangecheck DIR:linnet
--workers [--sessions 2]` (the verify chunks are checked at linnet only).

With `--steps N` it checks the steps of N sessions instead, on worker processes that hold N: N prompts of different lengths,
each answered by itself first (`run_chunk` alone), then all at once: every session past its prompt one row of a step, the
prompts' chunks between the steps, sessions that join late or sit steps out, one drawn by a request's sampler, one cancelled
on its way. What every stage hands on for every row, and every token with its logit, must be what the session's own passes
gave, to the bit. In the same run one session's passes are run twice (the control), and workers with a planted mistake (two
sessions' caches swapped in a step) must differ; `--plant swapped` puts the mistake in the workers that are checked, and the check
then fails.

On an NVIDIA GPU also a prompt of 24 and one of 64 tokens, each one chunk (where `--chunk` has room for it): their answers must
be the whole model's, to the bit. `run_chunk` with the phase `prefill` takes a prompt's kernels. At the levels of block words
(kestrel, linnet, wren) 17 to 64 rows that decode can have a kernel of their own, so there, and not at penguin, a chunk run as
decoding rows fails this check: run it with `DIR:linnet` too.

Then each conversation's next turn, all at once: every other one goes on at its session's end (`begin_session`'s
`from`), the others from inside their answer, one from early in its prompt and one that goes back twice, the second time
after a few new tokens, each with new tokens and an answer of 8. On an NVIDIA GPU the tokens the session held, and every
token with its logit, must be the whole model's that went on in the same way in one process, to the bit (a model that
cannot go back to a place says so on every stage, and the whole model too); one next turn is run twice there (the
control). `--plant another` lets a conversation go on in another's place, and `--plant window` from a place whose
sliding window is given up: the check then fails. Workers with the first mistake must also differ in every run, and
workers with the second in every run of a model whose window does not reach back to the early place.

Last, on an NVIDIA GPU, a prompt that parts from the one before a few tokens past its mark, a session each and all at once: the
place each goes on after (the mark, where the model has recurrent states), the answers to both prompts and their logits must be
the whole model's that read the same tokens in the same pieces, to the bit, and one is run twice there (the control). `--plant
early` and `--plant late` copy the states a chunk before the mark or a chunk after it, and the check then fails; on a model with
recurrent states, workers with either mistake must also differ in every prompt of every run.

## Macs and NVIDIA GPUs in one pipeline: `--boundary residual`

A stage on the Apple GPU hands on one tensor (below) and a stage on an NVIDIA GPU the slots above. `--boundary residual` makes
an NVIDIA GPU's stage speak the Mac's form: it hands on the residual alone (`residual` [rows, hidden], bf16), with its last
layer's output added to it, and takes that from the stage before. `slots`, the default, is the form above; a stage on the
Apple GPU takes `residual` only, which is what it does without the flag. `glyd cluster` gives it to every stage where the
machines are Macs and NVIDIA ones, and the plan's JSON says it (`"boundary": "residual"`).

- It is for two shapes of layer. In one, each layer ends by adding to the residual and the next begins with its norm
  (Granite's layout): the residual is already the one bf16 tensor a later layer reads, so a cut between NVIDIA GPUs changes no
  bit. In the other, a layer hands on the residual and one output that the next layer adds as it norms the two (plain dense,
  Qwen3.5's layout and mixtures of experts of that shape): one GPU norms that sum before it is rounded, and here it is
  rounded to bf16 at each cut, so the last bits can differ. Any other model is refused at start with the tensors it hands on.
- With a Mac in the pipeline no model is bit for bit one NVIDIA GPU's answer: the Apple GPU's own arithmetic differs in the
  last bits. The same cut on the same machines gives the same bits each time.
- `rangecheck MODEL --workers --boundary residual` checks it on one GPU: the stages are given the whole model's tokens one by
  one, their logits must be within 5e-2 of its largest at every step, their own token must be its token or one it has no
  further below than that step's rounding (a tie; it prints how many), and a second session must give the first's to the bit. `--worker-exe A,B` names a program for each stage, such as
  one that starts the worker on another machine.

## On a Mac: the Apple GPU

On macOS the worker runs its stage on the Apple GPU with the Metal backend (the one `glyd run` and `glyd serve` use there);
nothing on the command line changes. What differs from a stage on an NVIDIA GPU:

- The models it takes are the ones the Metal backend runs whole (dense attention and SwiGLU MLP blocks, and blocks of
  experts, a release's own or a save's packs); another is refused at start, before a weight is read, in the backend's words.
- The weights: a release's own tensors (bf16 as stored: the lossless level as `glyd run` holds it on Metal), or a save's
  packs at its level (a glyd-v7 directory: penguin, kestrel, linnet, wren). A release with a lossy level asked as it loads
  (`MODEL:kestrel` of a release) is refused: save it at that level first (`glyd-engine pack MODEL OUT --layout i6`).
- The boundary is one tensor, `residual` [rows, hidden] in bf16, the residual stream with every add made (the Metal
  backend adds each block's output as it goes, so there is no deferred MLP output to hand on). `describe` says so, the
  same on every stage. The whole model on Metal keeps the residual in f32, so a model cut into stages is not bit for bit
  the whole one: the cut rounds it to bf16 once a stage. Measured on Granite 4.2 3B on an Apple M4: the stages give the
  whole model's greedy tokens, their logits within 2e-3 of the largest of the whole model's. Against the CPU reference cut
  the same way (its residual rounded to bf16 where a stage begins), the random models' logits agree within 5e-6 of the
  largest but where a value lies within the two sides' last-bit difference of half a bf16 step and rounds the other way
  (2.2e-4 seen once).
- Keys and values are bf16 (the backend's), every session's made at `prepare`; chunks of at most 512 tokens (`--chunk`).
  A pass of the stage's layers is sized under the GPU's deadline at the context's end; a chunk longer than that runs as
  several passes (the last of at least the head's rows), with the same boundary and logits as one pass. The head on at
  most 8 rows (`--head-rows`).
- Sampling: a chunk's `sampling` is drawn as on an NVIDIA GPU, by glyd serve's sampler on the last row, from the row's
  f32 logits read on the host (the token a GPU's view of the row gives, seed for seed). Up to 16 sessions a
  stage (`--sessions N`), each its own keys and values; a `run_step` takes the rows in one pass, each with the bits
  of its own.
- Not on Metal yet, refused in words before a chunk runs: `verify` chunks and `keep_previous`. `describe` says
  `verify_rows` 0.
- A release given with penguin's layout (`--layout mma` or `mma12`, as `glyd cluster` names penguin) runs as stored: the
  lossless level is the release's own tensors on the Apple GPU.
- A pass that fails or does not end by its deadline is a lost GPU: the worker answers that chunk with the error and
  ends with status 75, so the pipeline sees a lost worker (and starts it again) rather than a stage that refuses every
  later chunk. On every system a later stage's boundary that holds an infinity or a NaN is refused before the pass, and a
  head whose logit is not finite is refused in words, never written into a reply.
- `rangecheck` on a Mac checks the whole model on the Apple GPU, the stages in one process (each its own model of its own
  layers) and, with `--workers`, a worker process a stage: the workers give the in-process stages' tokens, each reply's
  `logit` to the bit and the same logits. With `--sessions 2` each worker holds a second session, on another prompt,
  drawn by serve's sampler between the first's steps: its draws are the in-process stages' to the bit.

## Against Compute's proposal (partial-worker-contract.md)

| Compute | here |
| :--- | :--- |
| Describe: version/capability, incarnation, model, level, boundary profile, device, pools, ops, limits | `describe`: all of it but the pool inventory (the allocation is `prepare`'s and `inspect`'s, the engine's own counters) and a `content_hash` of the boundary contract (the boundary is the `boundary` object; hash it on your side) |
| InspectModel: a complete cost profile before loading | `inspect` answers from the loaded stage's actual allocations; before `prepare` it says `available: false`. Costs from the config alone are not given |
| Prepare / Commit | `prepare` loads and allocates (the KV for `--ctx`, the states, the scratch); `commit` is a state transition (nothing runs before it). Readiness is `prepare`'s success; there is no partial allocation to roll back |
| BeginSession with client-owned session/generation, sampling settings | `begin_session` gives the worker's session handle; `--sessions` (1 to 16) sessions a stage at a time; the context is the worker's `--ctx`; sampling is per chunk on the last stage: greedy, or `sampling` with a seed and a step (serve's sampler; the logits as a body where asked). Client-named sessions and generations are the caller's mapping onto the handle |
| RunChunk with DataScope/StepIdentity, ordered TensorLayouts | `run_chunk` with `position_start`, `phase`, `head`, the tokens (first stage) or `rows` and one body in the declared order (residual, mlp_out). The layouts are fixed per model (describe) and not sent with each chunk; the worker checks the body's length against `rows` |
| Status / completion, independently responsive | `status` from the control thread while a chunk runs (`running` {id, op, ms}); completion is the chunk's own reply |
| Cancel: withdraw output, report drain after the device is done | `cancel` marks the session; a chunk under way completes (one GPU pass, not interrupted), its reply is an error and its output is withdrawn; `status` says cancelling until then, then cancelled; `end_session` after it |
| EndSession / Unload with retained pools | `end_session` (waits behind a chunk), `unload` (refused while a session is open) with `retained_bytes` |
| Handles scoped to the incarnation; exact repeats answered from history, conflicting repeats fail, retired sequences cannot execute | the same: incarnation-scoped handles, the kept replies by id (256, 64 MiB of bodies), a stale `position_start` refused |
| Frames: 1 MiB JSON, length-prefixed; bodies up to 64 MiB; never JSON floats | the same limits; the body limit is the stage's own (describe) |
| Process ownership, pipes, environment, credentials | the worker is a plain child on pipes; it reads HF_HUB_CACHE/HF_HOME for a Hub id (a directory needs nothing: a CUDA build loads no GPU library). No network, no shared memory, no broker |

## Supported and measured

- Models: Qwen3.5 dense (9B here; 27B, 3.6-27B and 3.8-27B are the same description, and Config35 takes their configs, so
  the worker takes them; the 27Bs are not run here yet) at every level the engine loads:
  penguin (a lossless save, glyd-v4 or glyd-v7 `mma`, or a bf16 checkpoint packed at load), kestrel, linnet, wren. The
  record has penguin, linnet and kestrel on the 4080 SUPER, two stages (0..16, 16..32) and linnet in three (0..11, 11..23, 23..32):
  every step's logits and token equal to the whole model's, bit for bit, in one process and across worker processes.
- Verify chunks and keep_previous: linnet on the 4080 SUPER, two stages and three (0..11, 11..23, 23..32), prompts of 64
  and 1,024 tokens: drafted equal to plain, bit for bit, every keep from 0 to 7 drafts
  ([rtx4080s-range-rewind-2026-10-22](../benchmarks/gpu/rtx4080s-range-rewind-2026-10-22/README.md)).
- Two sessions a stage (`--sessions 2`): linnet on the 4080 SUPER, two stages and three, prompt 1,024 and 768: each
  session's 256 tokens and logits equal to its own whole-model run, bit for bit, with the passes of the two in turn,
  plain, drafted and mixed, and one session cancelled and ended half way
  ([rtx4080s-range-sessions-2026-10-22](../benchmarks/gpu/rtx4080s-range-sessions-2026-10-22/README.md)).
- Every layout `serve --split` cuts (above): CI's GPU job runs `rangecheck --workers` on random models of the Qwen3.5
  layout, the plain dense kind, the described layers (Granite's), the described layers with experts (Mellum's), Kimi-K3's
  and GLM-5.3-Flash's, in two stages and three, every token and logit against the whole model in one process. A model
  whose description no loader cuts (Gemma 4's layers, which end in a scalar after their add) does not start: the worker
  says so in the loader's words. A stage may not begin inside layers that one stage keeps together (`stage_starts`).
- Speed is not the point here and not tuned: a chunk's boundary goes GPU to host to GPU through pipes (16 KiB a token).

## Known limits

- At most 16 sessions a stage (`--sessions`: as many rows as one pass takes with each row's bits those of its own pass), fixed at start; their room is made at `prepare` whether used or not. One
  sequence a session. Passes on a stage are one at a time (the sessions share the activations). Sampling on the last stage draws the last row only (head_rows 1), with
  no penalties and no logit_bias; the logits come back for anything else on the caller's side.
- The head on at most 64 rows of a chunk (`--head-rows`, fixed at start): past 64 rows a product decodes its matrix
  first, and the LM head is not one the engine makes room to decode. A prefill chunk's rows are not one-row steps: their logits
  equal the whole model's on the same chunk, not a decode step's (the tokens agreed on 8 of 8 rows in the record run);
  a verify chunk's rows are (above).
- Verify chunks: linnet only (the level whose verify pass is checked bit for bit; Qwen3.5's), at most 8 rows (the products' one-row kernel), greedy checks on the
  caller's side. A rewind reaches back one verify chunk only. The exactness is measured on the 4080 SUPER (Ada) with the
  linnet layout; another GPU or layout whose product of 2 to 8 rows takes another kernel than one row's would not be exact.
- `inspect` is the loaded stage's allocation, not a plan from the config.
- A cancel cannot interrupt a chunk's GPU pass; it takes effect at the chunk's end (a 1,024-token prefill chunk of half
  the 9B model is about 100 ms on the 4080 SUPER).
- Transport security, multi-machine networking and a process owner are the caller's (Compute's); the worker is pipes only.
- `rangecheck` is in a development build only; the release build has the worker. CI checks the worker without a GPU
  (describe, the boundary of each layout, the refusal) and with one (`rangecheck --workers`, above).
