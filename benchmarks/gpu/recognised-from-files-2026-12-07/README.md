# A release no builder takes, read from its own files, on an RTX 4080 SUPER (2026-12-07)

The generic reading (`glyd-engine/src/runtime/generic.rs`, pull request 847) on one GPU: the two cases of the logits checks that are written builders' cases with
their configs' type names taken out, and a real release of a model type no builder of the engine takes, loaded through `glyd fit`, `glyd run` and `glyd serve`
and compared token for token with vLLM on the same token ids.

## Setup

- **Machine:** the project's PC, NVIDIA GeForce RTX 4080 SUPER (16 GB, sm_89), Ryzen 9 7950X3D, 60 GiB of RAM, Linux; the GPU shared with CI's runners, every
  run under the machine's GPU lock once no other program held the card (`scripts/step*.sh`).
- **Engine:** `glyd-engine` built from the pull request's branch (release profile, kernels for sm_89, no LTO).
- **Reference engine:** vLLM 0.30.0 (torch 2.13.0+cu130, transformers 5.18.0), its own `Qwen3MoeForCausalLM`, `trust_remote_code=False`, bf16,
  `enforce_eager=True`, `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **Release:** [alea-institute/alea-r4-3B-A0.7B-Base](https://huggingface.co/alea-institute/alea-r4-3B-A0.7B-Base) at revision d45638f4b530fd15757c6864dfef0552c552977a,
  created 2026-11-15: model type `qwen3_moe`, which no description builder of the engine takes; 32 layers 1,280 wide, 16 query and 8 key-value heads of
  128 with q and k norms, 48 experts of 512 a layer of which a token takes 6 (`norm_topk_prob` true), the head the embedding; 3.3B parameters in one bf16 file
  of 6.6 GB.

## The cases read from their files (`kindcheck-logitscheck.txt`)

`glyd-engine kindcheck dense-generic mellum-generic dense mellum`, then `glyd-engine logitscheck dense-generic mellum-generic mellum --fixtures glyd-engine/tests/logits`:

| | kindcheck (worst of each kind, against its bound) | logitscheck at penguin (14 rows) |
| :--- | :--- | :--- |
| dense-generic | attention 6.87e-3 (2e-2), MLP 5.03e-3 (1e-2), head 2.74e-3 (1e-2): PASS | KL mean 6.36e-6, max 1.07e-5, best token 10/10: PASS |
| mellum-generic | attention 9.29e-3 (2e-2), MoE 4.88e-3 (2e-2), MLP 3.90e-3 (1e-2): PASS | KL mean 7.86e-6, max 9.90e-6, best token 10/10: PASS |
| mellum (its builder's) | the same bounds kept: PASS | KL mean 7.86e-6, max 9.90e-6: the same figures as mellum-generic's |

## The release: intake, fit, run, serve (`fit.txt`, `run.txt`, `serve.log`, `info.json`)

- `glyd-engine intake` (headers by ranges): `Verdict: recognised generically`, 32 attention and 32 MoE blocks, 4,898 of its 4,898 tensors read, the described layers'
  row at penguin, kestrel, linnet and wren. What it took that no file says: the RMS norm times its weight, the rotary's pairs (i, i + d/2), the router's softmax,
  scores scaled by 1/sqrt(128).
- `glyd fit` (`fit.txt`): penguin, 4.2 GiB of weights, 4,096 tokens of context, the note "recognised from its files; this family has no entry in Glyd and has not been
  checked against a reference", and its lossless level said as "every weight is the release's; recognised from its files, not checked against a reference".
- `glyd run ... --prompt "The capital of France is" --max-tokens 24` (`run.txt`): downloaded, read as stored, ready in 1 min 09 s (the download within it), the note
  printed, a reply written.
- `glyd serve` (`serve.log`): ready in 19 s, 4 users; `/v1/glyd/info` (`info.json`): `model.recognised_from_files` true with its note, `level.lossless` false,
  `precision.weights` "the release's weights as stored; the arithmetic around them recognised from its files, not checked against a reference".

## Greedy tokens against vLLM on the same ids (`glyd.json`, `vllm.json`, `compare.json`)

Six prompts tokenized by the served model (`/tokenize`), each given to both engines as the same token ids, 32 tokens greedy (temperature 0, `ignore_eos`), with
each place's top 5 log-probabilities:

| Prompt | Tokens | Agree from the first | Where they part: Glyd's margin, vLLM's (top-1 less top-2 log-probability) |
| :--- | ---: | ---: | :--- |
| The capital of France is | 4 | 7 of 32 | 0.0625, 0.0 |
| def fibonacci(n): ... | 22 | 32 of 32 | |
| In 1905, Albert Einstein published four papers that | 14 | 12 of 32 | 0.0625, 0.0625 |
| The three primary colors of light are | 6 | 11 of 32 | 0.125, 0.0 |
| Water boils at a temperature of | 6 | 32 of 32 | |
| Once upon a time, in a small village by the sea, | 10 | 32 of 32 | |

Three of six replies are the same 32 tokens; the other three agree for 7, 12 and 11 tokens and part where vLLM's own top two are tied (0.0) or one step
apart (0.0625), and Glyd's 0.0625 to 0.125 apart: near ties that bf16 arithmetic takes either way. On the 126 places where both had written the same tokens
so far, the chosen token's log-probability differs by 0.015 on average and 0.100 at most.

## Not shown here

- No reference implementation of this model type's own was run beside it other than vLLM's; transformers was not run.
- The lossy levels of the release were not loaded (`fit` plans them); a save of a model read from its files was not loaded on a GPU.
