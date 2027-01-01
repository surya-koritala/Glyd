# Several GPUs and Starlings

Two things share the name "more than one GPU": the engine across the GPUs of one machine, and Starlings, which puts one
model across machines.

## The engine, one machine

`glyd run` and `serve` use the GPU with the most free memory. A model too big for it (Kimi-K3, GLM-5.3-Flash,
DeepSeek-V4, Muse Spark) is split over all the GPUs the process can see, by their free memory.

```bash
CUDA_VISIBLE_DEVICES=0,1 glyd serve MODEL                 # the GPUs to choose from
glyd serve MODEL --split CUTS --devices GPUS              # your own split, see below
```

- Which families split, and at which levels, is the [Models](models.md) table, column "Weights split over GPUs". Qwen3.8-Flash-Next splits at penguin as the others do;
  its codes packs (hummingbird) run on one GPU through `glyd run` and over several through Ibis's `qwenserve --gpus 0,1`.
- `--split CUTS --devices GPUS` is the layer cuts and the GPUs they go to. `fit MODEL` shows the placement the planner
  would choose. If the GPUs do not hold the model, `run` says how much it needs and stops (exit 3).
- A model one GPU holds stays on one GPU; more GPUs are used only where one does not hold it.
- A model cut into stages serves several users at once where every user's keys and values fit beside the stages: `serve --users N`
  holds them, each user's reply the reply alone. A prompt's chunks and a step's users are queued through the stages, so the
  stages work at the same time on different chunks or users. This is held on one GPU (every stage on GPU 0, each its own
  thread, the hand-over through the computer's memory as between GPUs) and has run on four A10Gs: Qwen3.8-27B at penguin
  in the planner's four stages served four users at once, each reply the reply alone. How much faster the queue makes a
  long prompt on several GPUs is not measured.
- Every layer across GPUs serves several users at once as one GPU does: a step is one pass of the model for all their tokens, and
  the GPUs exchange the results of all of them together. Several prompts, or the replies in progress beside a new prompt, share a
  pass as well. A model that cannot run so (one with experts under `--exact`, or too little memory left for every user's keys and
  values) gives each user a pass, and the server says so once as it starts. An attention whose heads share out runs by heads: each GPU
  computes its own heads and holds their keys and values alone, so on two GPUs a user's cache is halved on each. The keys and values
  of the other attentions (latent and compressed ones, one whose heads do not share out among the GPUs) and the recurrent states are
  whole on every GPU. `serve --users N` holds as many as fit on every GPU (`fit` says where fewer), and each reply is the reply one
  GPU gives beside the same requests (some of Kimi's and GLM's differ); with `--exact`, the reply that request gets alone. With its experts in the computer's memory
  it holds one. Held on small random models with two and four places of one GPU; on real GPUs see below.
- With layers split and one user, one GPU works at a time during decode. On datacenter GPUs that reach each other directly (A100, H100, B200), Kimi-K3
  and DeepSeek-V4 put every layer across all of them where no one GPU holds the model, so every GPU works on every token. The
  start checks two gathers of known values and refuses where the GPUs' writes to each other arrive wrong.
- GPUs that do not reach each other directly (many GeForce cards) can still put every layer across them: the slices are
  gathered through pinned memory of the computer that every GPU maps, with the same kernels. The planner does not choose
  that yet (it cuts such a machine's model into stages); a development build's `GLYD_TP=1` asks for it.
- `--collectives nccl` puts every layer across the GPUs, whether or not they reach each other, and gathers the slices with NVIDIA's NCCL in place of
  Glyd's own kernels. It opens the computer's `libnccl.so.2` as it starts (Ubuntu, with NVIDIA's CUDA repository: `apt install libnccl2`); Glyd ships
  none, and refuses with that advice where there is none. It counts for a model no one GPU holds, of a family whose loader slices its matrices; `fit
  MODEL --collectives nccl` shows the plan. NCCL takes about 0.2 GB of each GPU, which the plan sets aside. Run on four L40S cards that do not reach
  each other: the random models of Kimi-K3 (two GPUs only), GLM-5.3-Flash, DeepSeek-V4, the described layers, Hunyuan and Inkling 2 gave the one-GPU
  run's logits to the bit on two and four GPUs, and Qwen3.6-35B-A3B at penguin served four users at once, each reply the reply alone.
- New and experimental, off by default: every layer across the GPUs of several Linux machines, each running the same command with its own `--group-rank`:

  ```bash
  glyd serve MODEL --group-leader 10.0.0.1:29600 --group-size 2 --group-rank 0 \
    --group-secret group.secret --group-interface eth1
  ```

  Rank 0 leads: it has the server and the plan, and its `--context`, `--users` and port are the ones that count. The others have no server; they load
  their part of the model and run the leader's steps. Every machine needs its own copy of the model, the same Glyd, the same version of NCCL and GPUs
  of the same generation; the leader compares them before a weight is loaded, and refuses a machine that differs, saying what differs. The start checks
  two gathers of known values across the machines. It takes the penguin level, all of the model on the GPUs, and the families `--collectives nccl`
  takes; no adapters, no `--split`, no `--with`.

  The machines talk over TLS with keys made of the secret file, the same file on every machine (`(umask 077; openssl rand -hex 32 > group.secret)`).
  What NCCL sends between the GPUs is not encrypted: name the interface of a private network with `--group-interface`. NCCL is held to that interface and
  to sockets, so InfiniBand is not used yet. A machine that ends, or is silent for ten seconds, ends the group: requests end with an error and every
  process ends. Start all of them again for a new group. It has not been run on two machines yet.
- New and experimental, off by default: in such a group, a mixture of experts can keep its experts whole. With `--wide-experts` each GPU holds some of a
  layer's experts, still packed, in place of a slice of every expert. Every GPU runs the pairs of token and expert that are its own, and the GPUs then
  give each other those rows and add them as one GPU does.

  ```bash
  glyd serve MODEL --group-leader 10.0.0.1:29600 --group-size 2 --group-rank 0 --group-secret group.secret --group-interface eth1 \
    --wide-experts --expert-copies 4 --expert-counts counts.json
  ```

  `--expert-copies N` gives each GPU room for N more experts of every layer, and the busiest experts get the copies. `--expert-counts FILE` is where the leader
  keeps how often each expert is chosen: it places the experts by the file at the start and adds this run's counts when it ends, so the first start with a new
  file places every expert alike. The placement stays as it is while the server runs. The options count on the leader, as `--context` does.
  `fit MODEL --collectives nccl --wide-experts --expert-copies 4` counts the copies and the buffers of the exchange, and gives no speed.

  It takes the penguin level, and models whose experts' outputs are weighed and added as they are; a model released with FP8 experts and one whose layers
  share a bank of experts are refused, with the reason. A lost machine ends the group, also where every expert has a copy on another machine. It has not
  been run on two GPUs or two machines yet.
- What has run where: every layer across GPUs over both paths, and for the families whose loaders slice their matrices
  (Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, the described layers, Hunyuan, Inkling 2 and Muse Spark), is held on one GPU with
  virtual devices (two places of the group on GPU 0, each its own thread), every logit the one-GPU run's to the bit. On
  four A10Gs (24 GB, no peer access between them, so every gather went through the computer's memory) the same random
  models gave the one-GPU run's bits across two GPUs, and DeepSeek-V4's, the described layers', Inkling 2's and Muse
  Spark's across four; on four L4s (no peer access either) the same, but Muse Spark's prompt pass differs in the last bits
  (its decode steps do not). The plain dense kind's do not: its prompt's pass differs in the last bits in the `mma`
  layout (an L4's), and every pass does in the `mma12` layout an A10G's plan picks. Nothing about its speed is tuned.
- More loaders slice their matrices across GPUs: the Qwen3.5 layout (Qwen3.5, 3.6 and 3.8, dense and with experts), GLM-5.3, AliceAI, ERNIE 5.5,
  Nemotron-H and Qwen4. Experts whose first product applies the activation are split in gate-and-up pairs (each GPU its rows of the gate's half and the
  same rows of the up's), and experts whose rows do not share out in 64s are held whole on every GPU rather than refused. With two places of one L4,
  AliceAI's, ERNIE 5.5's, Qwen4's and GLM-5.3's random models give the one-GPU run's logits to the bit; the Qwen3.5 layout's and Nemotron-H's differ
  in the last bits (up to 0.03 in a logit), as the plain dense kind's prompt pass does, and their greedy replies are the one-GPU replies. The Qwen3.5
  layout takes it where a development build asks (`GLYD_TP=1`); the planner does not choose it yet.

### The placement `fit` prints

On a machine of several GPUs, `fit` prints one placement: what each GPU holds and its bytes (weights and its share of the
cache), how the parts meet, and what the computer's memory holds. Qwen3.5-9B at penguin on two 16 GB GeForce cards:

```text
Placement on 2 of the 2 GPUs (they do not reach each other directly):
  GPU 0 (NVIDIA GeForce RTX 4080 SUPER, 15.2 GiB free): layers 0-15, the embedding: 6.5 GiB of weights and cache
  GPU 1 (NVIDIA GeForce RTX 4080 SUPER, 15.2 GiB free): layers 16-31, the head: 6.5 GiB of weights and cache
  a stage hands its rows to the next through the computer's memory; the stages work at once on different chunks or users
```

On one 24 GB card the same model is whole, and `fit` says the other card holds nothing.

`fit --json` has the same as `placement_gpus`. To plan for a machine you do not have, describe it in a file and give it to
`--machine`; `"peer"` says whether its GPUs reach each other directly (peer access). Where the file does not say, datacenter
GPUs (A100, H100, B200) do and every other card (GeForce, L4, workstation cards) does not: such a machine's model is cut into
stages, and put across the GPUs only with `--collectives nccl`.

```json
{"name": "two 4090s", "ram_free_gib": 120, "peer": false,
 "gpus": [{"name": "NVIDIA GeForce RTX 4090", "cc": [8, 9], "total_gib": 24},
          {"name": "NVIDIA GeForce RTX 4090", "cc": [8, 9], "total_gib": 24}]}
```
- To see a split before you rent the machines: `glyd fit zai-org/GLM-5.3-Flash --machine 8xh100` plans GLM-5.3-Flash at
  penguin over the eight GPUs of the preset. Measurements of the split are in
  [research/tp-8xa100-2026-10-22](https://github.com/surya-koritala/Glyd/tree/main/research/tp-8xa100-2026-10-22).
- The largest releases of these families (GLM-5.3, Qwen3.8-2.4T-A95B, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash and DeepSeek-V4's
  DSpark releases) are described from their configs and file headers, planned by `glyd fit` on the `h100` and `8xh100` presets,
  and held on small random models of their layer kinds against the engine's CPU reference on one GPU. None of these releases
  has been loaded: no machine of the size they need has run them, so their first `glyd run` on such a machine is untested.

## Starlings, one model across machines

Starlings is a beta. One model across two GPUs in one machine, or two machines on one LAN, NVIDIA on Linux, Qwen3.5, 3.6 and 3.8
models. Each GPU holds a contiguous range of layers. At a lossless level (penguin) the answer is the whole model's in one
process at the same prompt chunks: the rows handed between stages are the bf16 rows the engine keeps there on one card too,
so nothing is rounded that one process does not round (the GPU job checks the tokens equal, two and three stages). It is not
always bit for bit one card's `glyd serve` answer. `glyd cluster` reads a prompt in the chunk the engine's own plan gives the
model, which is the one `serve` reads it in (the plan prints it); where the context is too short for that chunk it reads 32
tokens a pass, and then a greedy answer can part at a near tie (seen once in 128 tokens on two L4s against one).

`glyd.exe` has the same commands as `glyd cluster`, but no cluster has been run on Windows with a GPU yet: use Linux, or a Mac
(below), for each machine.

Build it (from the repository root; the binary is `target/release/starlings`):

```bash
cargo build --release -p starlings-cli
```

Run it, from the [beta guide](https://github.com/surya-koritala/Glyd/blob/main/starlings/docs/beta.md):

```bash
starlings up --model glyd/Qwen3.8-27B-linnet                 # one machine, its GPUs
starlings up --model glyd/Qwen3.8-27B-linnet --machines 2    # first machine: waits for the second
starlings join                                               # second machine: finds the first; a yes on both lets it in
```

How another machine joins:

- `join` lists the clusters that wait for machines on its networks, with each one's name, address and release; Enter asks the
  only one, a number one of several. `--cluster NAME` picks one by its name (`up --cluster NAME` gives it, else it is the first
  machine's own name). A cluster of another release is listed with what to do, and not joined: a cluster runs one release.
  Update Glyd on all its machines together: one that is left on another release is refused, and the first machine's screen says so. A machine whose coordinator gives it no answer says that on its own screen: the coordinator is probably the one that was left on an older release.
- Both screens then show the same four check words, and both operators are asked. Say yes only where the words are the same:
  other words mean that another machine stands between the two. Without the yes on the first machine nothing joins, and being
  seen on the network gives a machine nothing. The first machine asks about one machine at a time. A machine it said no to is
  heard again after 30 seconds, then a minute, then two, up to ten: one that keeps asking and is always told no is on the
  screen five times in the first ten minutes, and after that once in ten minutes at most. No address is heard more than six
  times in ten minutes, and all of them together not more than forty.
- The machine uses its own copy of the model where its Hugging Face cache has the same files, else it asks whether to take them
  from the first machine. `--model DIR|NAME` names a copy; a Mac needs one of its own.
- While the first machine waits for others, and only then, it is announced by multicast DNS on its private networks and listens
  on TCP 9743. What is announced is the cluster's name, its Glyd release and its address, to everyone on those networks, so
  anyone there sees which release waits. Where the machine's own name is not for them, give `--cluster NAME`, or start `up`
  with `--no-announce`. Once all are there both end. `glyd cluster status` on the first machine says
  so while it is open; `glyd cluster ls` has it as `joining` in each entry.
- Where nothing is found, the likely reasons are a Mac that has not let the program onto the local network (System Settings >
  Privacy & Security > Local Network), a firewall or a network that stops multicast (guest Wi-Fi, most VPNs), and an `up` that does
  not wait for machines. `join --at ADDRESS`, the address the first machine shows, needs no multicast.
- The codes carried by hand work as before, on any network: press Enter on the first machine for a join code, paste it at `join`'s
  prompt, and paste the approval code back.

- It opens a web UI and an API on loopback (port 9750). As `glyd cluster` the API is the whole one that `glyd serve` answers, on every
  machine: [A cluster's API](cluster.md). The `starlings` program answers `/v1/chat/completions` alone.
- A mixture of experts may be larger than the machines' GPUs together: each machine then keeps the experts of its own
  layers in its own memory and copies those a step asks for to its GPU. The plan counts each machine's memory apart: a
  machine with less of it gets fewer layers, and the experts need not fit in any one machine's.
- Macs and NVIDIA machines can hold one model between them (a release at penguin, the lossless level, of a layout the Apple GPU
  runs): the plan counts each machine's layers as its own GPU holds them, and the stages hand each other one tensor both can
  read. The two kinds of GPU round their sums otherwise, so an answer can differ from one GPU's in its last bits; the plan
  says so.
- It answers several requests at once: as many as fit beside the layers, up to 8, or as `--sessions` says (1 to 16). `up`
  prints how many. Every session has its own keys and values on every stage, for the whole context, and the plan counts them;
  more sessions never lower the level or the context. A number named that does not fit is refused before any stage loads, with
  the number that does. One more request waits its turn (at most 16 waiting, for at most 60 s); past that it is answered 503
  with `Retry-After`.
- The requests that are being answered share their passes: a machine takes the next token of all that wait on it in one pass
  of its GPU, and while one machine runs some of them the next runs the others. A new prompt is read in chunks between those
  passes, so a long prompt holds the others up by one chunk at a time. Each request gets the answer it gets by itself, to the
  bit at every level. Guessed tokens (`--drafts`) are for a request that is alone.
- A conversation's next turn goes on from what the machines still hold of it: only the new tokens are read. Each session keeps
  its last conversation until another takes its place, and a prompt that begins as an earlier one did (the same instructions
  and files, say) goes on from there too. As with `glyd serve` without `--exact-replies`, such an answer can part from the one
  a prompt read from its first token gets, where two tokens are nearly as likely. A model with recurrent states goes on at a
  conversation's end, or shortly before its last answer where the client changed that answer or left its reasoning out; a
  question asked again in other words is read from its start on models with recurrent states. One with a sliding window goes
  on near a conversation's end, from a place where all its layers still hold their window, and reads the prompt again where
  it parts earlier. The plan counts a model's recurrent states twice a session.
- What one token's requests leave is found by that token's requests alone, and ends when the token is withdrawn or runs out.
  Callers who share a token and are not to learn of each other's prompts each send a `cache_salt` (any string that is not
  empty; a gateway before the callers sets it): a request with one finds only what requests with the same one left. The usage
  says how many tokens were found (`prompt_tokens_details.cached_tokens`) only where the request has a `cache_salt`. By how
  soon its first token comes, a caller can still tell whether a prompt that begins as its own was run before in the same
  scope.
- An answer, or the reading of a prompt, may take longer than the 60 seconds for which a machine's room is given to a request:
  it then goes on after the tokens it has, in the same stream.
- A client that closes its connection ends only its own request: the stage finishes the step it is on (a prompt's chunk) and
  gives the session back. A stage whose engine stops (it died, or stayed silent past 75 s in one call) starts a new one by
  itself and serves the next request; after four stops in ten minutes it ends, and its machine's `join` is started again.
- With three machines or more, one that is lost is planned without: the machines left load its layers
  between them, where they hold the model, and requests are served again (503 with `Retry-After` meanwhile). They may hold
  fewer sessions than before; the requests past those wait their turn. An answer that
  had begun waits and goes on where it was. The machine is planned with again once it has been back for a minute, at most
  every ten minutes. A machine that starts later than the others, or is back before the model serves, keeps its place: it
  serves as soon as its layers are loaded.
- When a machine counts as lost depends on what became of its connection, and `up` says which it was. One that was stopped
  there, whose program ended or that the network does not reach is lost after 30 seconds. One whose
  connection is open while it says nothing is there and busy (it loads a model, its disk holds it up): it has 90 seconds,
  and so has one that starts its part again for a new plan.
  Where the network reaches no more than half of the machines, it is rather the network than so many machines at once:
  `up` says `HOLDING` and moves no layers for three minutes. In a cluster of two machines that is so for the other machine
  alone: one that the network does not reach has the three minutes there. The time for which the first machine itself slept or stood
  still is held against no other. `glyd cluster nodes` gives the same for each machine in its field `presence`.
- A machine may come back under another address (a router gives it a new one after a restart, or it moves from Wi-Fi to a
  cable). It says `MOVED`, tells the first machine, and is planned with where it is now. Nothing is asked and no code is
  needed: a machine is known by the key it joined with, not by its address.
- Where the first machine has another address, `up` goes on there by itself. While a machine of the cluster is missing, the
  first one is announced on its private networks (the cluster's name, its release and its address, as while it waits for new
  machines), and the machines that lost it look for that. They go only to the one that proves the key they joined with, and say
  `FOUND`. New machines are not let in by this. With `up --no-announce`, or where the network stops multicast, start `join --at
  ADDRESS` again on each of the others, with the address the first machine shows.
- `up --standby 2` names machine 2 to coordinate where the first machine itself is lost: once more than half of the machines
  no longer hear the first one, machine 2 plans the cluster again over those left and serves the same API with the same
  token on its own 127.0.0.1:9750. The first machine, started again, follows it and stands by.
  `--standby 2,3` names several, and `--standby any` every machine: one of them goes on, and the next where that one is lost
  too, as long as more than half of the machines are left. Three machines go on after one loss, five after two in turn.
  A standby holds a copy of the cluster's keys, so name only machines you trust as the first
  ([how it works](https://github.com/surya-koritala/Glyd/blob/main/starlings/docs/standby.md)). More may be named when `up`
  is started again; none can be left out again.
  Without `--standby` the first machine is the one the cluster cannot lose.
- Every machine of the cluster answers the API at its own 127.0.0.1:9750 with the cluster's token: one that does not
  coordinate passes the request to the one that does. A client on any of them asks its own machine and changes nothing where
  a standby goes on in the first machine's place; while none coordinates it is answered 503 with `Retry-After`.
- The chat listener of `starlings` on 127.0.0.1 takes 32 connections at once from all local callers together (what the sessions and the
  queue hold); one more is answered 503 with `Retry-After`.
- The machines need one LAN with private addresses, and a request crosses every machine in a ring: the last stage sends to the
  first. The first machine accepts TCP 9743 from the others until they have joined, TCP 9741-9742 (the cluster) from every
  other machine and its stage's data ports, one a session, from the last machine; machine k+1 accepts its stage's port (9760 + 10k) from the first machine and its data ports
  from machine k. Machine k+1's data ports start at 9841 + 16k (with one or two sessions they are the ports after its stage's:
  9761 + 10k). Two machines with 8 sessions: 9741-9742 and 9841-9848 from the second to the first, 9770 and 9857-9864 the
  other way. `up` and `join` print this table for the machines at hand. The ports of further models are in
  [A cluster's API](cluster.md#more-models-on-the-same-machines). Before it says READY, `up` tries every path a
  request takes, both ways, and a closed one stops it, naming the machine, the address and the port.
- Each machine reads in full only the weight files of its own layers, once the plan is known, where the model came from the
  Hugging Face cache (`glyd-engine fetch`, or a Hub name) and that cache's `blobs` folder and files only your account (or
  root) can write, on Linux: there a weight file's name is the SHA-256 of its bytes. This changes what approving a machine
  means. A machine is approved on the release's names, sizes, small files (config, tokenizer, index) and every weight
  file's header; the bytes of the layers it runs are checked on that machine after the plan, before they load, and a file
  whose bytes are wrong is refused then, after the approval, by its name ("the bytes of FILE are not the release's"), and
  that stage does not start. Its engine reads no other file's tensors. The files the engine names are in its `describe`
  (`files`). A model in a plain folder, or on macOS or Windows, is read whole on every machine before the codes, as
  before; `--verify-files` reads every file at every check.
- `up` and `join` fetch the [GPU kernels](backends.md) this computer's GPU takes where they are not here yet, with your proxy,
  certificates or mirror, before anything starts. A stage itself downloads nothing and does not see your environment: no token,
  no proxy and no library path reaches it, only Glyd's cache folder and the package of kernels you chose (`GLYD_BACKEND`). With
  `HF_HUB_OFFLINE=1` nothing is fetched, and `glyd backend install FILE` takes the kernels from a file. A driver that only
  `LD_LIBRARY_PATH` finds is not found by a stage: add its folder to the system's own list (a file in `/etc/ld.so.conf.d`, then
  `ldconfig`).
- Each GPU needs about half the model free (the 27B: about 10 GB) plus 1 GiB.
- Measurements are in [starlings/benchmarks](https://github.com/surya-koritala/Glyd/tree/main/starlings/benchmarks).
- One GPU for both halves works and is slower than the whole model: it proves the setup.

The same commands are in `glyd` as `glyd cluster up`, `join`, `ls` and `leave`: an experiment, for trying out and not for serving users yet
([ROADMAP](https://github.com/surya-koritala/Glyd/blob/main/ROADMAP.md)). It is not part of the engine's `serve`. A model that
one GPU of the machines holds makes no cluster: `up` says so before it downloads the model, and `glyd serve` runs it there.
