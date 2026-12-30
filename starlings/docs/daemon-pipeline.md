# Daemon pipeline (GLY-188)

One chat request runs through two warm `glyd-engine rangeworker` stages held by two
enrolled worker daemons. The coordinator admits the client, owns the request's plan,
leases and grants, and relays text back as SSE. Boundaries and tokens go straight
between the stages over enrolled TLS. Measured on the PC in
[benchmarks/2026-10-22-daemon-pipeline](../benchmarks/2026-10-22-daemon-pipeline/README.md).

## One command per machine (GLY-362, GLY-363)

Install (Linux x86_64, an NVIDIA driver for CUDA 13, no root): unpack the download and run its
`install.sh`. It checks `SHA256SUMS` and puts starlings and glyd-engine in
`~/.local/lib/starlings`, with the license, checksums and uninstall script retained there,
and the command in `~/.local/bin`. It validates the staged executable and restores the
previous installation if activation fails.
`install.sh --uninstall` removes them
(state and models stay); an upgrade is a new download's `install.sh`.
`scripts/build-starlings-linux.sh OUT_DIR` builds starlings against glibc 2.28 in a Rocky Linux 8
container, as the engine release is built. `scripts/package-beta.sh STARLINGS ENGINE_DIR OUT_DIR`
builds the download from that and the engine release: ENGINE_DIR is an unpacked
`glyd-engine-vX.Y.Z-linux-x86_64` bundle of release-gpu.yml, of which it takes `glyd-engine`,
`LICENSE` and `NOTICE` (never a hand build). The engine loads no GPU library in a CUDA build, so the download
holds none.

One machine, both stages (on GPU 0 and 1, or both on GPU 0):

    starlings up --model glyd/Qwen3.8-27B-linnet [--ctx 4096] [--sessions 1-16] [--drafts 7]

`--model` is a directory (absolute, or starting with `./` or `../`) or a Hub name. A name is fetched
by the engine into the Hugging Face cache, after the operator agrees to the download.
An existing cached revision is reused without fetching a newer `main`.
`--engine` defaults to the one installed beside starlings. `--gpu-lib` is optional and has no
default in the download: without it the stage's engine runs its own kernels. A library named with
it (or found beside starlings) is passed on as the engine's `GLYD_GPU_LIB`.

Two to eight machines on one LAN, one stage each:

    first:   starlings up --model glyd/Qwen3.8-27B-linnet --machines N [--host LAN_IP]
    others:  starlings join --model glyd/Qwen3.8-27B-linnet [--host LAN_IP]   (then paste the code)

`up` enrolls a coordinator, its stage worker(s) and a client with the steps below, run as this
binary's own commands. It prints the web UI link and the API address. Both machines need the
same model files and the same engine.

With several machines, two kinds of code are copied by hand:

- A join code goes from the first machine to each other one (the first prints one a machine). It
  holds that machine's one-time worker invitation (valid five minutes), its place (stage k of N),
  and the context, sessions and drafts.
- An approval code goes from each other machine back to the first, in any order. It holds that
  machine's place, node, fingerprint, LAN address, engine digest, model digest, GPU (name, compute
  capability, memory in all and free), the computer's free memory, and the boundary between
  stages its engine describes.

Once every machine is approved, the first sends the plan to each of them over the cluster's own
channel: a worker's heartbeat says which revision of the plan it holds (none, while its `join`
waits), and the coordinator's answer carries a later one (at most 8 KiB). The coordinator keeps
the plan in its state directory, so a restart of it gives the same one, and it refuses an earlier
revision or other words at the same one. The plan holds every machine's node, address and GPU in
stage order, the first machine's boundary, and the plan's level and each stage's layers: each
other machine compares its own engine's plan with them and refuses another split at once, both
named.

Both codes also carry their machine's Glyd release (its engine's `--version`). A cluster runs one
release: the second machine refuses a join code of another release, and the first refuses an
approval code of another, each naming both releases.

The join code is pasted at the second machine's prompt, never given on its command line. Byte
arrays in it are base64, so it fits one terminal line (about 2 KB).

Two checks guard the hand-carried codes:
- The cluster check is 32 hex digits (128 bits) of the coordinator's CA certificate. The first machine prints
  it with the join code; the second shows the one its code carries, and the two must match.
- The approval check is 16 hex digits of the second machine's node and key. The second machine
  prints it, and the first machine's operator must type it to approve. A code swapped on the way
  gives another check, and that node is not approved.

The invitation files are deleted once the machine has joined. The first stage's control listener
is on loopback, and every stage drops a control connection that does not come from the
coordinator's address (or loopback) before its handshake, which gets 2 s. Every run prints the
engine (and the GPU library, if one is named) with their digest prefixes, and the model, before it asks.

The plan is the engine's own. Every machine writes the machines as one made-up machine of one
GPU each, which do not reach each other directly, and asks its approved engine
`glyd-engine fit MODEL --machine FILE --json --context N --users S`; the plan's stages
(`spread.cuts`, one GPU each, in order) are the machines' layers. With one release on every
machine, the same numbers give every machine the same plan. A plan the cluster does not run yet is
refused in words: experts or layers kept in the computer's memory, every layer split across the
GPUs, a plan on fewer machines than were started, or a model one GPU holds whole (serve it
there). `--machines 1` plans two stages on this machine's GPUs (two GPUs, or two halves of one)
the same way.

The level is chosen as on one machine: `--model NAME:LEVEL` names penguin, kestrel, linnet or
wren; with none named the planner takes the best level the machines hold together (never
hummingbird, which a stage does not load and `:hummingbird` is refused). The plan says the level
and its form (kestrel, linnet and wren in six-, five- and four-bit codes; penguin lossless,
coded, or 12-bit where the plan holds bf16 matrices so, and an FP8 release's matrices coded where
only that fits), and every machine prints it. The plan sent to them carries it: each other machine plans
at that level and refuses another (its own `:LEVEL`, or a plan of its engine at another form), and
each stage is launched with it (`rangeworker --layout L [--fp8-coded]`). Before anything starts,
each machine's engine describes a stage, and a stage that would load another level, layout or
FP8 form (a saved pack of another level, say) is refused with the plan's level and its files
named. A stage packs its own layers at load from the release (or reads them from a saved pack of
that level), and reads only its own layers' tensors into memory.

Both the first machine and each other one print a plan check: a digest of the plan's level and
form, every stage's layers and the model files' hash. Each stage reports the check of the plan it
was launched with, and the layers and layout it loaded, in its samples to the first machine over
the cluster's authenticated channel. The first machine's coordinator holds what it expects of
each stage and issues a request to a stage only while that stage's latest sample says exactly
that, on every request: before READY, after a saved restart, and after one machine restarts
alone. Until then a request (through the API or the web UI) is refused as not ready (503,
`CAPACITY_UNAVAILABLE`) and reaches no stage. `up` also compares them and refuses to start, with
no client token made, naming what that machine loaded and what this one planned there. So a machine
that holds another plan (another level, say) does not give a cluster that serves at mixed levels.

The check is each machine's own word. It catches an honest machine that holds another plan (a
saved stage of another level, say) and an older machine that sends no check; it does
not catch a machine that sends the expected words while it runs something else, since the check
can be computed from the plan.

Every machine hashes its model directory (every file at its root and the chat templates, each
whole) and the codes carry the hash and what the files are (a release of N weight files, or a
pack's format and level); two machines whose hashes differ are refused with both named. The codes
also carry a tag of each file's name and hash (up to 64 files), so the refusal names the files
whose bytes differ and those only on one machine; past 64 files each machine's whole hash is
printed. Equal hashes prove the two machines hold byte-identical files when each hashed them. They do not prove
the files are the publisher's (nothing is signed), that a file is not changed after the check
while a stage runs, or that two builds read them alike (the release check and the engine digest
cover that), and a pack of a level is only as faithful as the release it was made from.

A machine's numbers are its own word: each is bounded (a GPU of 1 GiB to 1 TiB, at most that free,
a name of 64 printable characters, at most 64 TiB of the computer's memory free) before the
planner sees it. A machine that overstates its memory is given more layers, and its own stage
then fails to load: its `join` says which layers did not load, and the first machine names the
stage that did not become ready.

Every stage's engine must describe the same boundary (`boundary.tensors` and `bytes_per_row`),
whose first tensor is as wide as the model's `hidden_size`. The first machine compares each
approval code's boundary with its own before it approves, and each other machine compares the
plan's with its own; a mismatch (another build, or another config, on one machine) is
refused with both machines named, before any stage starts.

Macs and NVIDIA machines in one cluster are the exception: a Mac's stage hands on the residual
alone and an NVIDIA machine's the residual and what the next layer adds to it. The engine's plan
then says `boundary: residual`, every stage is launched with `rangeworker --boundary residual`,
and what must agree between two machines is the residual tensor (its name and shape). Each
machine's own GPU is still held to what its own engine describes. The two kinds of GPU round
their sums otherwise, so these answers are not bit for bit one GPU's.

Each other machine shows its GPU and asks before it sends its code, then shows the plan and asks
before it serves its layers (`--yes` skips both). The first machine always asks for each other
node's check before it approves it. Each machine runs only the stage its own operator confirmed.
A pipeline of more than two stages drafts nothing, and neither does one at a level other than
linnet (the only level whose verify pass the engine has checked bit for bit).

A rerun of either command reuses its saved enrollment and split after checking the checkpoint
contents and the saved layers. `up` also checks the context, sessions, drafts, host and number of
selected GPUs. Incompatible or older saved records require a new `--state-dir`; they are never
silently reapproved. The ports are fixed:
- registry 9741, on the first machine's LAN address, and 9742 there: the requests asked at the
  other machines, which pass them ([any machine takes a request](standby.md#any-machine-takes-a-request));
- API 9750 and UI 9751, loopback; the API is on every machine, the UI on the one that coordinates;
- as `glyd cluster`, the coordinator's own listener is at 9749, loopback: the API at 9750 is the engine's
  own server there ([in tokens](#a-request-in-tokens));
- stage k at 9760 + 10k, and its data ports, one a session: from 9841 + 16k, or from 9761 + 10k in a
  setup whose first plan had one or two sessions (a later plan of fewer keeps the ports).

The machines of a saved cluster may be started in any order: a stage waits for the first
machine's coordinator as long as it runs (it is refused only if the coordinator has revoked it).
One that starts later than the others keeps its place in the plan, however late: it serves once its
stage says that it is loaded for that plan.
Stages that start again together come into the registry's epoch as it is. Once the coordinator has
given something in that epoch (a request's lease, a control stream, a link's measurement), the next
stage that starts again opens a new one (one such start every 6 seconds), which ends all that was
given and withdraws every other stage's standing until its next heartbeat. Where a stage's former
program did not say that it stops, its machine is given nothing until that program no longer counts
itself as online, about 6 seconds after it was last answered.
`up` prints READY only once one view of the registry would schedule every stage.

### A machine lost, and one that is back

The first machine reads every machine's standing every 5 seconds. A machine whose daemon has not
answered for 30 seconds is lost (a stage that loads, or whose engine is started again, still
answers); one whose connection is still open has 90 seconds, and where the network reaches no more
than half of the machines (one of two is half), those it does not reach have three minutes.
`up` then asks its engine for a plan of the machines left, at the level it was started
with (or the best they hold, where none was named), from the GPUs they reported as they joined:

- With a plan, it is given to every machine left over the cluster's channel as the next revision.
  Each checks it as it checked the first one, stops its stage and serves its new layers. The
  coordinator takes the new plan while it runs: the API, its tokens and the web UI stay as they
  were, and requests are answered 503 with Retry-After until every stage of the plan is ready.
  Each machine keeps its ports, whatever stage it serves; its data ports are then reached from
  another machine than before.
- With none (the machines left do not hold the model, or only the first is left), it says so once.
  The plan before stays and serves again when its machines are back.

A machine that is heard again before the cluster was planned without it stays in the plan. While the
stages load it is waited for like the others, each for 15 minutes to start and as long to load.
Once the plan serves, its stage has to say, in the registry's present epoch, that it is loaded for
this plan; that the machine is heard is not enough. It is chosen for another plan only once it has
answered for a minute.

A lost machine that answers again (its `join` still ran, or was started again with the same
`--state-dir`) is told it is not in the plan. It frees its GPU and waits. Once it has answered for
a minute, and ten minutes after the last plan, the cluster is planned again with it; where another
machine is lost before that, with it at once. Every stage loads again for a plan; a request that
runs then waits, and goes on after it.

A request whose answer had begun goes on. The first stage sends the coordinator each text with the
tokens it is of. Where a stage's connection or its standing is lost, the coordinator keeps the
client's connection and the tokens so far, and waits until every stage serves a plan again: the new
one, or the same one where only an engine or a daemon was started again. Then the stages take the
prompt and those tokens as one prompt, and the answer goes on after them:

- a stream says `: waiting` (a comment, which a reader of events skips) at once and every 10
  seconds; the text that follows continues it, and the usage counts the answer as one;
- the draws are those of an unbroken answer: each is made from the seed and the token's place in
  the answer. The tokens so far are run again as a prompt is, in chunks, whose last bits are not
  always those of single steps: the answer is often the same one, and may take another turn where
  two tokens are nearly as likely, as any rerun of a longer prompt may. Over three 24 GB cards a
  30B model's greedy answer of 200 tokens was the same after an engine was killed at linnet and
  after a machine was at kestrel, and took another turn in the two other cases;
- it waits 300 seconds at most in all (`resume_seconds` in the pipeline's record; 0, or a record
  without it, ends the request at once as before), and goes on twice at most, so that a request
  that itself stops an engine does not stop it again and again;
- a request without any text yet is answered 503 with Retry-After, as before, and one whose
  coordinator ends is lost with its connection.

`up.json` keeps the plan and every machine `up` started with, so `up` started again serves the
last plan. Started again with a machine missing, it plans without it once the wait for that
machine ends. A setup saved before this keeps its first plan.

The coordinator itself is one of the daemons `up` runs: if it ends on its own, `up` starts it
again (as it does a stage; three times in ten minutes at most). The stages stay loaded and take
its new epoch with their next heartbeats. The web UI has a new link then; the API and its tokens
are the same. The machine that runs `up` holds the API and the coordinator: without a standby the
cluster stops with it. With one (`up --standby K`) another machine goes on in its place
([a standby coordinator](standby.md)).

Stage addresses must be private LAN addresses. Machines on public addresses, such as cloud pods,
need a private network first.

Limits (GLY-366 review):
- The client API allows 4 connections per source address, and local clients all come from
  127.0.0.1. Another user on the same machine can hold them all.
- Checkpoint contents are hashed at approval and stage load. This reads every weight shard;
  startup cost on large checkpoints still needs native measurement. It does not prevent a
  hostile process running as the same user from modifying files while inference runs.
- The download has SHA256SUMS for corruption but is not signed yet.
- The UI's secret link is recorded in the browser's history when it is opened.

`glyd-engine fit MODEL --machine FILE --json` prints the plan of any machines described in FILE
without starting anything.

## Processes

```
starlings --state-dir COORD daemon --pipeline PIPELINE.json --approve DIGEST
starlings --state-dir S0    daemon --stage STAGE0.json --approve DIGEST
starlings --state-dir S1    daemon --stage STAGE1.json --approve DIGEST
```

`model files-digest MODEL_DIR` computes the content identity needed by a manually prepared
stage record. `model stage-digest FILE` and `model pipeline-digest FILE` print a record's digest;
they approve nothing. `cluster service` on a stage daemon shows its state, request
counts and the engine's device report.

`StageRoute` (worker): generation and data listeners, the engine path and SHA-256, the
model directory and required `model_files_sha256`, layer range, `--ctx`/`--chunk`, the per-request maxima (prompt +
output <= ctx), the approved `describe` digest, profile names, device/pool ID, an
engine-bytes bound, the engine's environment (no `LD_*` or `DYLD_*` keys) and, with
`GLYD_GPU_LIB`, that library's approved SHA-256. At start the daemon spawns the engine
(no shell or PATH, cleared environment, own process group) from bytes that cannot change
after their check: on Linux a sealed memfd (no write, grow, shrink or new seals) run as
`/proc/self/fd/N`, elsewhere a copy in a fresh 0700 directory under the state directory.
The engine's `GLYD_GPU_LIB` names a checked copy there too. Then the daemon checks
`describe` against the approved digest, and loads and commits the stage. The path-independent
model identity hashes the names, sizes and contents of root files and chat templates,
including configuration, tokenizer and every safetensors shard. Hub blob file symlinks work;
template directory symlinks are refused. The files are checked before starting the engine and
again during loading. Two machines may use different absolute model paths.
A load past 10 minutes, or a stop, kills it. The stage stays loaded across requests;
each request has one engine session, which stays open after it for the conversation's next turn
([below](#a-conversations-next-turn-200)).
While warm, the heartbeat sample advertises the backend with `layer_sharding`, so the
coordinator's plan check sees the stage as eligible.

`PipelineRoute` (coordinator): the loopback client listener, a `layer_pipeline` plan
template of two to eight stages, each stage's generation and data address, the prefill
chunk, the output maximum, the lease lifetime (<= 60 s) and the stop token IDs.

## Middle stages

With three or more stages, each stage between the first and the last takes the boundary
from the stage before it and sends its own to the next; the last stage's tokens go to the
first only. A middle stage sees no tokens, so it works out every step from the plan alone:
the prompt in chunks, then one row a decode step at the next position (a pipeline with a
middle stage does not draft; `draft_tokens` must be 0). It admits, for each step, exactly
that step's header: its sequence, phase, position and rows, and the plan's width (the
boundary's words a row, below), type (bf16) and route (the stage before it to this one), all checked
before anything is allocated. At most `prefill + max_output - 1` steps are taken, none past
the context. The answer's end is the stage before closing its connection where a decode
step would begin. A wait for data is at most 60 s (the stage before may have other requests'
passes to run), and data that has begun has 10 s in all. The wait ends at once where that stage
closes its connection. Where it falls silent instead (its process stopped, a cable pulled), the
coordinator gives up on it two seconds after its last record, and the wait ends with its grant, at
most two seconds after that. Anything else fails the request.

## The boundary between stages

A stage hands the next what its engine describes (`describe`'s `boundary.tensors`, under the
approved descriptor digest): the residual first, then the layout's other tensors, each bf16
`[rows, its width]`. Qwen3.5's is the residual and the MLP's output, `hidden` wide each; the
described layers' add two more, Kimi-K3's the completed blocks, GLM-5.3-Flash's and
DeepSeek-V4's the residual streams. On the wire a step's boundary is one tensor of shape
`[rows, width]`, `width` the tensors' widths added (`bytes_per_row` / 2): their bytes one after
the other, each `[rows, its width]` row-major, in the descriptor's order. Every receiving stage
admits exactly that shape, type and size for the step, and splits the bytes back into the
engine's tensors by the approved layouts. A layout whose stages after the first read the token
ids (`boundary.tokens`: Hunyuan's, Qwen3.8-Flash-Next's), or whose boundary is more than seven
tensors, is refused when the stage starts, before it loads a weight
(`STAGE_LAYOUT_UNSUPPORTED`). A model whose layers the engine does not cut into stages (Gemma 4)
is refused by the engine itself, in its words.

## One request

1. `admit` checks the bearer token, the model and the body, as for whole requests.
   Temperature 0 is greedy; above 0 the last stage draws with the engine's sampler
   from (seed, step, logits), so a request alone fixes its tokens.
2. The coordinator gives the request a slot (a session number, the same on every stage), connects to
   every stage and claims the slot there; a stage answers once the request that had it before has
   unwound, so a client that leaves gives its place back as soon as the step it was in has ended.
   Then the first stage counts: it tokenizes the system/user/assistant conversation with the model's
   chat template (the engine's `tokenize`, `chat: true`). A stage that is claimed hears `Wait` from
   the coordinator at least every two seconds until its next command, for 100 s at most; one that
   hears nothing for two seconds gives the place back.
3. Per request the coordinator writes a plan (its epoch, a new ID and times), one
   lease and one session per stage, and a `StageIssuer` for the live client
   (`stage_issuer_for`: the same plan/token/permission checks as `stage_issuer`).
   Each stage gets the assignment, then Prepare, Commit and Begin. The stage holds
   its backend reservation right after Prepare and checks the plan's stage entry
   (node, layers, build, backend, device) and the session's counts against its record.
4. `Start` gives both stages the leases, data addresses, chunk size and stop IDs.
   Each renews its two route grants (0→1 and 1→0) now and then every 0.9 s while it
   answers the coordinator's polls; a grant lasts 2 s from its request.
5. The stages connect 0→1, then 1→0. A stage takes its peer's data connection only
   from the peer's data address, only if it speaks within 250 ms, and only after the
   stage handshake for that route's grant; anything else is dropped and counted
   (`refused_connections`) while it waits, up to 20 s. The engine session opens on the
   steps thread, so polls and renewals go on meanwhile. Step k has sequence k and
   invocation ID
   `step_invocation(generation, k)` on both stages. The prompt runs in chunks:
   stage 0 starts each one locally (`enqueue_prompt`, on the 1→0 grant), sends its
   boundary (one bf16 `[rows, width]` tensor, below) and
   moves on; stage 1 runs each boundary in order. The head step returns its token to
   stage 0 as step k + 1: decode phase, position = start + rows, one u32 row. Stage 0
   detokenizes the answer so far and sends only the new text to the coordinator.
   Each stage opens its next receive (and grants its credit) as soon as its own output
   is on the wire, before that output's receipt returns ([data flow](data-flow.md)), so
   a token costs one round trip between the stages; stage 0 detokenizes after the next
   step has gone out.
6. Both stages stop at the same token: the output maximum or a stop ID. Each checks
   with `status` that its engine session is at rest, and reports
   layers, steps, rows, token counts and digests, engine time and the tokens the session
   holds. The session of a request that failed ends instead. The coordinator fails the request unless both reports agree (token count
   and digest, stop, prompt count, at most `max_tokens`). It logs `PIPELINE_REPORT`
   without token IDs; the prompt and answer digests are logged only by test-backend
   builds.
7. A lease is 60 s at most and is never renewed. A request that is not done 5 s before its lease
   ends (a quarter of the time of a lease under 20 s) pauses there: stage 0 stops at a token and
   closes its data connection, which the stages after it take as an answer's end; the reports say
   `paused`, and the coordinator starts another run at once, with a plan and leases of its own,
   whose prompt ends in the answer's tokens so far; it goes on from the sessions the run left. A
   prompt that takes longer than a lease to read pauses the same way between two of its chunks,
   early enough that every stage is done with the chunks it was sent (the longest chunk so far,
   once a stage and once more). A run that made no token and read no more of the prompt than one
   before it ends the request instead.

## A conversation's next turn (#200)

A run that ends well leaves its engine session in its slot on every stage, and the first stage
remembers its tokens. At a request's Count the first stage compares the prompt with what the slots
hold of the same client machine and the same scope, and names the longest beginning in common: a
slot, its session and a
number of tokens, at most all but the prompt's last. The request's own slot may always be used up;
another one only where the prompt has at least as much of that conversation as would be lost with
it, so two conversations that share no more than a system prompt keep a slot each.

`Go` carries that find to every stage, which goes back to it (the engine's `begin_session` with
`from`, [range-worker.md](../../docs/range-worker.md)) and answers how many tokens it then holds.
Where all hold the same number the run begins after them. Where one holds fewer (a sliding
window goes on from where all its layers still hold it, a stage may have started again meanwhile),
the run begins anew on all of them and the kept sessions end. The answer is the same either way.
The report has `kept_tokens`.

A model with recurrent states goes on from two places of a session alone: its end, and the place
where the stages copied the states aside while they read its last prompts (`mark` of `Go`, and of
the engine's `run_chunk`). That place is on a block of 16 tokens, 16 or more before the prompt's
end, so a turn that has another answer than the one given, or none, or one without its reasoning,
still begins with all the tokens before it. A chunk of the prompt ends there on every stage. The
coordinator says where, as it is one place for all stages: the first stage's Count says after how
many tokens the session found has its copy, and a new one is made a chunk or more past that alone,
for it is a pass more. A session has one copy, which its next run keeps where it makes none; a
cancelled or failed run leaves no session, and so none. A prompt that parts from the one before
ahead of the copy (a question in other words, an earlier turn changed) is read from its first
token. The plan counts each session's states twice.

A scope is a request's credential (its client token) and its `cache_salt` together. `Claim` gives it
to every stage as one name, an HMAC under a key that the coordinator draws as it starts and keeps to
itself: a stage can compare it and tell nothing by it, neither the token's hash nor the salt (the
Count's request has none). So one machine with several tokens has several scopes, and a gateway with
one token gives each of its callers a `cache_salt`, as with `glyd serve`. Only a request with a salt
is told how many of its prompt's tokens were held (`prompt_tokens_details.cached_tokens` of the
usage, where there were any). By the time to the first token a caller can still tell whether a
prompt that begins as its own was run before in its scope.

- No memory is set aside for it: a slot's keys and values are the stage's for as long as it serves.
- A session kept ends when its slot is taken for another conversation, when a request that would go
  on from it fails before its run begins, and with its stage. It also ends once its credential is
  withdrawn or has run out, or its machine or that one's permission is gone: the coordinator asks
  that of every slot's last request once a second, and tells each stage which scopes are over
  (`Forget`, in place of a request's `Claim`) until all have said that theirs have ended; what a run
  under way at that moment would leave ends with it. A coordinator that starts again has another key
  and another epoch, and a stage ends what it kept of any epoch but the present one.
- An engine that does not confirm the end of a session is stopped and started again, so that no
  session is left there without an owner.
- The plan, leases, grants and session records are the new run's own. Its records count the tokens
  it reads itself: its first step is at 0, and each stage adds what the session held.

## Several requests at once (#200)

A stage has one engine and one thread a request. What the engine runs next is worked out from what
waits (`pipeline/turns.rs`): a short call first (a session begun or ended, tokens made text); then a
prompt's chunk and a pass of rows in turn, the prompts' chunks one of each prompt in turn. A pass of
rows takes every request that waits with its next token, in one `run_step` of the engine
([range-worker.md](../../docs/range-worker.md)); the thread that finds the pass due runs it for all of
them, and each then sends its own row on. A row's bits do not depend on the rows beside it.

A pass is held a moment for rows that are about to come, a quarter of the last pass's time at most,
and never while a prompt's chunk waits. Two kinds of row are waited for:

- a request that shared its last pass with one that waits, from when the first of them came. Requests
  that ran together come back together, but not at the same instant; without the wait the stage takes
  the first row alone and the bunch falls apart;
- a request that is due: it was away for some time between its last two passes, and that time is over
  within the quarter, counted from when the pass could go. Without this wait three bunches over two
  stages never meet: each comes to the busy stage just after a pass there has begun, every time.

With as many bunches as stages every stage is busy all the time, and a pass has as many rows as there
are requests a stage. Each report has the passes of rows its stage ran while the request was in flight
and the rows they had (`passes`, `pass_rows`).

Every record stays a request's own: a request has its own plan, leases, grants, data connections and
engine session on every stage, so one that fails, or whose client leaves, ends alone. The number of
sessions is the plan's, the same on every stage (`up` asks the engine's planner for as many as fit).

## A request in tokens

As `glyd cluster` every machine answers the whole API of `glyd serve` with that program's own server, whose
model is somewhere else: it reads the request, writes the prompt with the model's chat template, and asks the
coordinator for the tokens that follow. The request goes over the channel of 9742, the coordinator's own machine's
too, as `POST /v1/cluster/tokens` with the client's token, which the coordinator checks before it reads the body.

- Both sides say the release of Glyd, the digest of the model's files, and the digest of the tokenizer, the chat
  templates and the settings (`api::words`); one that differs is refused in words, before anything runs.
- The prompt, the reply's tokens so far and the ends are checked against the vocabulary and the context here,
  whatever the machine that asks has checked.
- No stage tokenizes: the first is given the tokens (`Start`), and the coordinator streams each token's number with
  its place in the reply. The machine that asks ends a run whose next place is not the one it waits for.
- A run makes at most 1,024 tokens. The machine that asks goes on after them with a new run, `made` being the tokens
  it has: the draw of token n is of (seed, n), so it is the one the first run would have made. The new run
  goes on from the session the last one left, where that is still there, else it reads the prompt and the reply so
  far again. A run whose machine was lost goes on in the same way.
- The scope is of the client's own token, which came with the request, and not of the machine that passed it. The
  request's `cache_salt` comes as a digest of it (`PassedTokens::cache_salt`). Only a run that has one is told how
  many of its prompt's tokens were held, in its stream's first event, and the machine's server says that in the
  usage as `glyd serve` does.
- A machine asks for 8 runs at once, the rest wait in its line for up to 60 seconds.

## Drafted decode (GLY-360)

With `draft_tokens` k > 0 in the pipeline route, a greedy request's decode steps carry the
last accepted token and up to k guesses after it (at most 7, and a step is at most one chunk).
The last stage's route sets `head_rows` (the engine's `--head-rows`, k + 1 or more) so it can
return a token per row; 0, the default, passes nothing, as before. Both stages make the same
guesses: an n-gram lookup over the prompt's token IDs and the tokens accepted so far. Only a
drafted request (greedy, k > 0) has the first stage return the prompt's IDs at Count and the
coordinator pass them to the last stage at Start; any other request sends none. Each stage can therefore
predict the other's next message exactly, and every receive still admits one exact header.

- Stage 0 runs [t, d1..dk] at position p, as an engine `verify` chunk on both stages.
- Stage 1 runs it with `head_rows` k+1 and returns every row's greedy token g0..gk: k+1
  TokenIds rows at p+1, one per position.
- Both take a, the longest prefix with g(i) = d(i+1). The new tokens are g0..ga, and both stop
  at the same token.
- Stage 0 builds its next input locally (`enqueue_decode`): [g_a, next guesses] at p+a+1. Both
  engines then keep a+1 rows of the verify chunk (`keep_previous`) before running it.
- The core admits a decode step of 1 to 8 rows, and after a multi-row step a start anywhere in
  (start, end]. Sampled requests send no guesses (the engine draws only a chunk's last row).
  Reports count `drafted` and `accepted`.

## When an engine stops answering

Every engine call in a request is bounded: the stage's control loop ends the request
at its lease end (or on a daemon stop) and cancels its grants; data waits end with them.
A chunk still running gets the engine's `cancel`: it finishes, its output is withdrawn,
and the stage stays warm. Only a step still blocked after max(3 s, 4 x the longest chunk
so far) is ended by killing the engine's process group, which closes its pipes. A
watchdog also kills the engine 75 s into any one call.
A killed or ambiguous engine leaves the stage `failed`: it stops advertising and takes
no more requests until the daemon restarts; the daemon still stops on request.

## Web UI (GLY-364)

`daemon --pipeline FILE --approve DIGEST --ui 127.0.0.1:PORT --ui-client CLIENT_NODE` also serves a
page (plain `daemon --ui ...` serves it without chat). The daemon prints
`UI_READY: http://127.0.0.1:PORT/#k=SECRET`; open that address.

- Cluster: the cluster as the coordinator sees it (`view` in the state, the record that
  `cluster status` prints and `GET /v1/cluster` answers, there without the machines' addresses):
  the model with its phase and which
  machine holds which layers; each machine by its name, with what it says of itself (memory,
  GPUs with load, heat and power, disk, networks), its downloads and what needs a hand; what was
  measured between them. The members of one computer, one for each GPU, are one machine.
- Chat, where `--ui-client` is given: system prompt, history, temperature and seed. Under each answer: tokens, decode tok/s,
  time to first text, setup, engine time per stage, the rest (pipeline time minus engine time),
  drafts held, and whether both stages reported the same tokens.
- Requests: the last 50 `PIPELINE_REPORT` records (they now carry `id`, `at` and
  `first_text_ms`). The page polls every 2 s, not while its tab is hidden, and one poll at a time.

A machine that joined serves the same page at the same address of its own, without chat and
requests: it asks the coordinator for the view over the cluster's channel, as the member it is.

Security. The listener binds loopback only. It takes `Host` only as `127.0.0.1:PORT` (or the
bound address) or `localhost:PORT`, refuses any other `Origin` or a cross-site `Sec-Fetch-Site`,
answers only GET and POST (no preflight, no CORS headers), and bounds headers (8 KiB), bodies
(512 KiB), request time (5 s) and connections (8). `/ui/v1/*` needs the launch's random secret in
`X-Starlings-UI`, compared in constant time; the page reads it from the URL fragment, which a
browser never sends, and keeps it in the tab's session storage. The API reads state, apart from
chat. Chat posts to the pipeline's own client listener, so it passes the same admission and
dispatch as any client. It acts as `--ui-client`, an enrolled client that must already hold infer
permission for the model: the coordinator issues that client a 10-minute token in memory (never
written out, renewed after 5 minutes). The UI can do what that client can do. A caller on another
machine reaches neither the listener nor the token, and the client listener still refuses browsers.

## Limits

- Two to eight stages, with 1 to 16 concurrent sessions according to the approved route; only a
  pipeline of two stages drafts, and only for a request that is alone when its run starts.
- A stage must connect from the IP of its own data listener; one handshake is tried at a
  time, so a connection from that IP that speaks and then stalls holds the wait for up
  to a second.
- One chunk of a prompt must pass every stage within one 60 s lease (a longer prompt, or answer,
  goes on in another).
- What a client's earlier requests left is found again on the same machines' slots only: nothing is
  copied from slot to slot, or kept past a stage's restart.
- The engine's device bytes in the heartbeat are its report at prepare, not a live sample.
- Text is detokenized from the whole answer at each token (quadratic in its length).
- A bare stage daemon needs an operator restart after engine failure. `up` supervises local
  stages and permits at most three restarts in ten minutes.
- The engine runs as a memfd, so it finds nothing beside its own path: it looks there only
  for an optional cuBLAS (a CUDA build loads no GPU library unless `GLYD_GPU_LIB` names
  one). A host that ships cuBLAS beside the engine sets `GLYD_CUBLAS` in the stage
  environment (not checked).
- Web UI: a link is there once it was measured. Requests lists answered requests only; a
  refused or failed one shows only in the chat.
