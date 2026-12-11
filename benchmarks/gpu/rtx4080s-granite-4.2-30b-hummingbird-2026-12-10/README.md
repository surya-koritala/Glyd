# ibm-granite/granite-4.2-30b at the hummingbird level on an RTX 4080 SUPER (16 GB) (2026-12-10)

The release of 2026-08-07 (public; revision 9e668ce1; 29.3B parameters, 58.6 GB of bf16, a dense model of the described layers), its
hummingbird level made by the engine with no Python and served on the 16 GB card: every attention and MLP matrix as codebook rows of 2 or
3 bits in a rotated basis (`glyd-hbg/1` with a `dense` record, recipe `hbd40`), the embedding and the head at kestrel.

**Result. The directory is 12 GB (10.4 GB of coded matrices, 1.65 GB of the release's other tensors). `glyd-engine serve DIR` on the RTX 4080
SUPER is ready in 22.3 s, then 22.2 s at the second start (the server's own line: 19 s), all of it on the GPU (10.3 GiB of weights, 4,096
tokens for each of 4 users). It answered `Paris`, made a tool call (`get_weather`, `{"city": "Paris"}`, `tool_calls`) and wrote a paragraph
on the history of Paris; one user decodes 512 tokens in 12.6 s (about 40 tokens a second; `fit` predicted about 55). The same release at
wren keeps its last 18 layers' matrices in the computer's memory on this card and `fit` predicts about 5 tokens a second.
Its quality: KL 0.64 from wren over 192 prefixes, the best token wren's at 64.6% of them, reasoning 10 of 10 as wren, code 4 of 10 where
wren has 7. Past the bar the level was published under for experts (KL 0.12, 90%): a dense model's every matrix at 2 to 3 bits with
nearest rounding loses much more than a mixture's experts alone.**

Machines: the corpus pass, the pack and both quality runs on one NVIDIA L4 (24 GB, sm_89; 8 vCPUs, 30 GiB of RAM, a network disk), the
serving on the RTX 4080 SUPER (16,376 MiB; AMD Ryzen 9 7950X3D, 60.9 GiB of RAM, Ubuntu 26.04), each GPU run in turn under the machine's GPU
queue. The directory was made on the L4 because the PC's disk was full that hour (the release and the directory need about 71 GB beside
other work); the same commands make it on the PC (`fit.txt` predicts about 3 minutes there, the pass at penguin with 47 layers in RAM; on the L4 it took 45 minutes, see the steps: `fit`'s rates are a Ryzen's with an NVMe disk, and its figure for loading the release at penguin is far too small for a dense model). Engine:
this branch, built in the GPU job's image.

## Steps

1. `glyd-engine pull ibm-granite/granite-4.2-30b`: 58.6 GB.
2. The corpus pass (the first run at the level, `glyd-engine quality ibm-granite/granite-4.2-30b:hummingbird` on the L4, which starts the
   server that makes the directory): at penguin with the matrices of its last 34 layers in the computer's memory (the first level whose plan
   loads there), loaded in 8 min 49 s (the release packed lossless as it loads), then 32,768 tokens of the built-in corpus in about 4 minutes,
   each product's input summed by column: 257 products (the 256 coded and the head) in 12 min 58 s. The pack that run then started was cut off
   by the quality command's 30-minute limit on a server's start; it was made again from the same statistics by the command alone (step 3).
3. The pack (`pack.txt`): `glyd-engine pack ibm-granite/granite-4.2-30b DIR --layout hummingbird --usage stats.safetensors --threads 8`.
   Each matrix's error at 2 and at 3 bits on 256 of its rows, weighed by its input (597 s, most of it reading the release from the
   network disk), then each decoder layer's 4 matrices coded (17 s a layer), then 131 other tensors copied: 1,940 s in all. 96 matrices at
   3 bits and 160 at 2, 40% of the coded weights at 3: the queries, keys and values of 56 layers, the gate and up of 36 (the later ones),
   the output projection and the down projection of the last two layers; every other at 2 bits (the directory's `glyd.json`, kept in parts in
   `glyd-json/`: `scripts/glyd_json.py > glyd.json` writes it back byte for byte, sha256 a9cd575285f4c6c73ad0ae7387b1318630ac6da9bfbb02b201ffea258cf1e51f;
   one file of 61,837 bytes before 2026-12-11, split as it neared the tree's 64 KB for a data file).
4. On the PC: the directory copied (12 GB), `fit DIR`, then `glyd-engine serve DIR --yes` three times (`scripts/serve.sh`,
   `serve-1.txt` to `serve-3.txt`), each timed from the command to the API answering, and three requests (greedy; `replies/` holds the
   third start's, with room for the thinking the release does before it answers). `scripts/speed.sh`: two replies of 512 tokens.
5. Quality (`scripts/rel.sh`): `glyd-engine quality` of the release at wren and at hummingbird on the L4 (the next-token distributions after
   192 fixed prefixes, 10 reasoning and 10 code tasks), and the card of the second against the first (`quality-card.json`; the wren run
   relabelled as the reference, since a card is taken against penguin and penguin does not run whole on a 24 GB card).
6. Smaller cards, simulated on the L4 (`scripts/sim.sh`): `glyd-engine gpuhold` holds all but 7.4 or 11.2 GiB of the card, and `glyd-engine
   run ibm-granite/granite-4.2-30b --yes --prompt ...` with no level named (`simulated-8gb.txt`, `simulated-12gb.txt`). No 8 or 12 GB card
   ran this.

## serve on the RTX 4080 SUPER

| | first start | second start | third start |
| :--- | ---: | ---: | ---: |
| The command to the API answering | 22.3 s | 22.2 s | 27.3 s |
| The server's line | 19 s | 19 s | 24 s |
| Weights on the GPU | 10.3 GiB | 10.3 GiB | 10.3 GiB |
| In the computer's memory | none | none | none |

Replies (third start): `Paris` (82 tokens with the thinking); the tool call `get_weather {"city": "Paris"}`; a paragraph of 360 tokens on
the history of Paris. At the first two starts the replies had 20 to 200 tokens of room and the thinking took all of them; the tool call's
argument then carried the model's closing markup (`"Paris\n</parameter"`), which the third start's longer room did not.

## Quality (KL from wren, the highest level that fits a 24 GB card whole)

| | KL mean | KL max | best token wren's | reasoning | code |
| :--- | ---: | ---: | ---: | ---: | ---: |
| prose | 0.834 | 8.36 | 54.2% | | |
| code | 0.141 | 1.11 | 91.7% | | |
| how-to | 0.694 | 5.18 | 62.5% | | |
| dialogue | 0.903 | 3.49 | 50.0% | | |
| all 192 prefixes | 0.643 | 8.36 | 64.6% | 10 of 10 (wren 10) | 4 of 10 (wren 7) |

## Smaller cards, simulated (an L4 with the rest of its memory held)

| free memory | the plan with no level named | answer | from the command |
| :--- | :--- | :--- | ---: |
| about 7.4 GiB (an 8 GB card's) | wren, its last 49 layers' matrices (11.5 GiB) in RAM; 4.2 GiB on the GPU; hummingbird does not fit (13.3 GiB at 4,096 tokens) | `Paris` | 156 s |
| about 11.2 GiB (a 12 GB card's) | wren, its last 33 layers' matrices (7.7 GiB) in RAM; 7.9 GiB on the GPU; hummingbird does not fit | `Paris` | 147 s |

Not shown here: an 8 or 12 GB card itself, and the make on the PC (the same code; only its time differs).
