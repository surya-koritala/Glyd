# Qwen 4 35B on one H100: one user, five engines

How fast five engines write for one person: a file given back with one function renamed, code, a story, a short answer and an answer about a long text. Measured on 30 December 2026.

| Tokens a second | File edit | Code | Story | Short answer | Long text (3,400 tokens) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Glyd 0.47.0, linnet (5.5 bits) | **1,134** | 379 | 227 | 282 | 275 |
| Glyd 0.47.0, linnet, calibrated pack | 1,143 | 372 | 234 | 295 | 271 |
| Glyd 0.47.0, wren (4.5 bits) | 1,291 | 410 | 253 | 305 | 299 |
| vLLM, DFlash draft model | 890 | **514** | 236 | 271 | 245 |
| vLLM, the model's own draft head | 464 | 374 | 244 | 277 | 281 |
| SGLang, DFlash draft model | 774 | 435 | 200 | 229 | 242 |
| Strata | 523 | 349 | 252 | 287 | 273 |
| llama.cpp | 306 | 260 | 163 | 197 | 179 |

Tokens of the reply after the first one, by each server's own count; higher is better. Each figure is the median of three counted rounds, after one that does not count. Every round has texts of its own. Every edited file was the file asked for, line by line, 3 of 3 for every engine.

**Glyd is not ahead everywhere.** With the DFlash draft model vLLM and SGLang write new code faster. On stories, short answers and long texts Glyd, vLLM with the model's own head and Strata are close together.

Why a file edit is so much faster than the rest: nearly all of the reply is in the prompt already. Glyd copies up to 15 tokens a step from there, and the model checks each one.

## Closeness

The engines do not run the same file. On 336 chat texts we read how far each model file is from the release (KL, lower is closer), all of them on our own engine but vLLM's and SGLang's, which ran on their own: Glyd's calibrated linnet pack 0.065, Strata's file 0.081, vLLM 0.088, SGLang 0.095, Glyd's wren 0.0995. The plain linnet form, whose file edit is on the README, was not read.

## The machine

One NVIDIA H100 PCIe, 80 GB, driver 595.91.07, in a rented cloud server; one engine at a time. Glyd 0.47.0 ran in the afternoon, the others in the night before, on another server of the same kind.

## The engines

| Engine | Version | Model file | Guesses |
| :--- | :--- | :--- | :--- |
| Glyd | 0.47.0, as `install.sh` installs it | `Qwen/Qwen4-35B-A3B`, revision `c93e56b8`, packed by Glyd | the model's own draft head, up to 3, and copies of up to 15 tokens |
| vLLM | nightly `c389fd6fa035` | `nvidia/Qwen4-35B-A3B-NVFP4`, revision `00b1f612` | DFlash, 7; or the model's own head, 3 |
| SGLang | 1.0.1 | the same file as vLLM | DFlash, block size 8 |
| Strata | 0.2.46 | GSQ-RCO Q4_K_S GGUF | the model's own head, 3 |
| llama.cpp | `server-cuda` image of 29 December 2026 | the same file as Strata | the model's own head, 3 |

The DFlash model is `RadixArk/Qwen4-35B-A3B-Dflash2`, revision `162f0a55`.

## The commands

Glyd:

```
glyd serve Qwen/Qwen4-35B-A3B:linnet --users 1 --port 8011
glyd serve Qwen/Qwen4-35B-A3B:wren --users 1 --port 8011

glyd pack Qwen/Qwen4-35B-A3B linnet-cal --level linnet --parts mlp=linnet,rest=kestrel --calibrate
glyd serve ./linnet-cal --users 1 --port 8011
```

vLLM (for its own head: `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`, and no `--hf-overrides`):

```
--speculative-config '{"method":"dflash","model":"DRAFT","num_speculative_tokens":7}' --hf-overrides '{"aux_hidden_state":"hc_mix"}' \
  --tokenizer MODEL/tokenizer-compat --tokenizer-mode hf --max-num-batched-tokens 16384
```

SGLang:

```
--speculative-algorithm DFLASH --speculative-draft-model-path DRAFT --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification
```

Strata: `strata launch --family qwen4-35b-a3b --model-path FILE --context 32k --vision off --mtp on`

llama.cpp: `--spec-type draft-mtp --spec-draft-n-max 3 --backend-sampling`

The client is `ask.py` (`python3 ask.py URL NAME OUT.json`); the `.jsonl` files hold every round without the replies' texts.
