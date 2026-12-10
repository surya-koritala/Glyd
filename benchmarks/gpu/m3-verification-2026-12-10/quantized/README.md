# Quantized releases against engines that run them as stored: bitsandbytes NF4, ModelOpt NVFP4, compressed-tensors MXFP8, NVFP4, MXFP4, FP8 and INT8 (#842, from #178)

The line of #842 carried from #178. The record `benchmarks/gpu/l4-quantized-releases-2026-12-10` (#980) held each quantized release that Glyd
decodes at load to its family's bf16 release, in Glyd. Owed: each against vLLM or SGLang running the same repository as stored (its own
arithmetic), likeliest tokens and log-probabilities, as `../../rtx4080s-quantized-safetensors-2026-12-07` did for AWQ and compressed-tensors INT4.

**Result. All seven releases ran against a reference reading the same files. Five against vLLM 0.35.0 reading the repository as stored. Cosmos3-Edge's
NF4 release against transformers with bitsandbytes: vLLM 0.35.0 has no bitsandbytes method, and SGLang 1.0.0 does not load the release's 4-bit head.
Aion 2.3B's NVFP4 release against vLLM reading it as a Mellum checkpoint: no engine reads Aion without the repository's own Python; Aion's layers are
Mellum's with a dense MLP in every layer, and on the bf16 release that reading and Glyd pick the same token at all 363 places. On the L4, Glyd's
likeliest token is the reference's at 95 to 99.7% of the places compared (78 of 82 to 306 of 307). Where the reference computes from the codes with
16-bit activations (Marlin's NVFP4, MXFP8 and MXFP4 products: sm_89 has no FP4 or MX tensor-core path; transformers' bitsandbytes), every parting is a
near tie (one engine's two likeliest within 0.25 nat), and Glyd is within the reference's own spread where it has one: Dory NVFP4 against vLLM in
float16, largest 0.87 nat, under the 1.20 between vLLM's float16 and bf16 runs; Granite 4.2 MXFP4 against SGLang, 0.75, under vLLM against SGLang's 1.12.
On the two releases that also quantize the activations (Granite Docling's FP8 and INT8 W8A8), vLLM quantizes them a token at a time and multiplies
on sm_89's FP8 and INT8 tensor cores; Glyd decodes the weights and keeps the activations in bf16. There Glyd is further from vLLM (mean 0.20 and 0.26
nat) and nearer vLLM's run of the bf16 release than vLLM's own run of the quantized release is (mean 0.19 against 0.28 for FP8, 0.13 against 0.24 for
INT8). Where both engines keep the activations in 16 bits, each is as far from its own bf16 release as the other (Dory NVFP4: Glyd mean 0.50, vLLM
0.52; Granite MXFP4: 0.78 and 0.79; Cosmos3-Edge NF4: 0.81 and transformers 0.81). No reference ran a quantized release in float32: each refuses it.
Nothing moves to #841 or #840.**

## What ran

- Machines: the L4 test machine (AWS g6.2xlarge, one NVIDIA L4 23,034 MiB, sm_89, driver 620.70.06, 8 vCPU, 30 GiB of RAM), 2026-12-10 11:51 to 12:51
  UTC, every family's runs there; and, first, the RTX 4080 SUPER (16 GB, sm_89), 11:07 to 11:27 UTC, the quantized releases of Dory, Granite 4.2 and
  Granite Docling against vLLM, until CI's GPU job took its card for the rest of the morning (its queue now waits for that job); those runs are kept
  as a repeat on a second card (below). Every server ran in a container of its own under the machine's GPU queue, one step (one server's start,
  prompts and stop) a turn.
- Glyd: main at 4d754dad does not read bitsandbytes or compressed-tensors' float forms (#976 and #980 were open when this ran; #976 merged at 11:50).
  So the engine is #980's head 772cbbd0, which carries #976 (main at 1f3e5f752, v0.39.0 and what merged through #948, plus both), built in the GPU
  job's image for sm_89 (`scripts/build.sh`; sha256 of `glyd-engine` 8daa2d0e...), the same binary on both cards. `glyd-engine serve REPO:penguin
  --users 1 --ctx 8192 --no-draft --yes`, the Hub cache offline: at the start it decodes each quantized matrix to bf16 (rounded to the nearest) into a
  16-bit checkpoint, then plans and packs that at penguin as it would a bf16 release. Its start lines and `/v1/glyd/info` call each one as lossy as
  the checkpoint (`load.txt`, `info-*.json`).
- vLLM 0.35.0, its official image `vllm/vllm-openai:v0.35.0` (sha256:626d4b15...; torch 2.14.0+cu132, transformers 5.25.1): `vllm serve SNAPSHOT
  --dtype bfloat16|float16|float32 --max-model-len 8192 --max-logprobs 20 --enforce-eager --gpu-memory-utilization 0.85`, with `--limit-mm-per-prompt
  '{"image":0,"video":0}'` for the vision-language releases. Its debug log names the kernel of every layer (`load.txt`).
- SGLang 1.0.0, its official image `lmsysorg/sglang:v1.0.0-runtime` (sha256:3770a68e...; torch 2.14.1+cu130, transformers 5.19.0), as the second
  reference on Granite 4.2's MXFP4 release and on Cosmos3-Edge's bf16 release, asked through its own `/generate` route.
- transformers 5.19.0 with bitsandbytes 0.50.2 from PyPI, in a throwaway container of SGLang's image (`scripts/tf_run.sh`, `scripts/tf_ask.py`), for
  Cosmos3-Edge's NF4 release and its bf16 release: the library's own Cosmos3-Edge model, the checkpoint's quantization as saved, greedy, the float32
  logits' log-softmax.
- No `trust_remote_code` anywhere; no repository's Python was downloaded (`scripts/pull.sh` leaves `*.py`, GGUF files, images and evaluation folders).

## The releases

All public, read with no token. Revisions in `pull.log`. Published: the Hub's creation date.

| Release | Published | Stored form, as Glyd lists it | Its family's bf16 release | The reference on sm_89 |
| :--- | :--- | :--- | :--- | :--- |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4` (first party) | 2026-10-16 | ModelOpt NVFP4, W4A16 (288 matrices) | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (2026-10-16) | vLLM: Marlin's NVFP4 product on 180 layers, weight-only |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8` (first party) | 2026-10-16 | compressed-tensors MXFP8 (288 matrices) | the same | vLLM: Marlin's MXFP8 product, activations left unquantized |
| `quark75/granite-4.2-3b-MXFP4A16-GPTQ` | 2026-09-24 | compressed-tensors MXFP4 (280 matrices) | `ibm-granite/granite-4.2-3b` (2026-08-07) | vLLM and SGLang: Marlin's MXFP4 product, weight-only |
| `UntrainedExperts/granite-docling-v2-2b-FP8` | 2026-12-05 | compressed-tensors FP8, a scale a channel (168 matrices) | `ibm-granite/granite-docling-v2-2b` (2026-11-23) | vLLM (transformers backend): CUTLASS FP8 W8A8, activations to FP8 a token at a time |
| `Beling86/granite-docling-v2-2b-W8A8-INT8` | 2026-12-09 | compressed-tensors INT8 (330 matrices) | the same | vLLM (transformers backend): CUTLASS INT8 W8A8, activations to INT8 a token at a time |
| `ubr-physical-ai/Cosmos3-Edge-NF4-bnb` | 2026-09-11 | bitsandbytes NF4, double quantization (169 matrices) | `nvidia/Cosmos3-Edge` (2026-07-01) | transformers: bitsandbytes' 4-bit product (169 `Linear4bit`, the head among them) |
| `PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16` | 2026-11-20 | compressed-tensors NVFP4 (196 matrices) | `microsoft/Aion-1.0-Instruct-2.3B` (2026-11-18) | vLLM through transformers' Mellum: Marlin's NVFP4 product on 112 layers |

Which engine dequantizes and which computes from the codes: Glyd decodes every matrix once, at load, and multiplies in bf16. vLLM's Marlin products
read the 4- or 8-bit codes and their scales inside the product and multiply them against bf16 activations, accumulating in float32: on sm_89 there is
no native FP4 path, and vLLM says so ("Your GPU does not have native support for FP4 computation ... Weight-only FP4 compression will be used
leveraging the Marlin kernel"); the MX checkpoints ask for MXFP8 or MXFP4 activations and vLLM runs them "as unquantized". vLLM's CUTLASS products
for the Docling releases are true W8A8: the activations are quantized a token at a time (dynamic, as the checkpoints say) and the FP8 or INT8 codes
are multiplied on the tensor cores, the scales applied after. In every engine the embedding and the head of six of the releases are bf16 as stored;
Cosmos3-Edge's NF4 release quantized its head too, and Glyd decodes it with the rest.

## Method

As `../references2`: the eight prompts of the earlier records (`prompts.jsonl`, byte for byte); Glyd's server asked for each prompt's token ids
(`POST /tokenize`: the chats through the model's template with the reply's turn opened), and those ids fed to every engine as a completion whose
prompt is the array (`scripts/tok.sh`, `scripts/mkids.sh`; `ids/`); greedy, 64 new tokens, five log-probabilities a place, each engine's default stop.
vLLM was also asked for its own ids of the prompts: the same as Glyd's on every release and prompt (`compare-*.txt`, first table). The bf16 releases
were fed the ids Glyd made of their quantized release (the same tokenizer and template). Compared as the earlier records (`scripts/compare.sh`,
`stats.sh`, `summary_pairs.sh`, `report.sh`, `reports.sh`): the made tokens place by place, and over the places both runs reached with the same tokens
before them (up to and including the first place they part), the likeliest token and the absolute differences of the log-probabilities of the tokens
both list, in nats. The reference's own spread is its second pass of the same ids, and its run in a finer arithmetic where it would run one: float32
is refused by every reference on every quantized release (below), float16 runs on vLLM's NVFP4 products; on the bf16 releases vLLM ran in float32.

## The figures (the L4)

| Release | Reference | Glyd against the reference: likeliest the same / places | mean | p99 | largest | The reference's own spread | Glyd from its bf16 release: likeliest / places, mean | The reference from its bf16 release |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| Dory 4B NVFP4 | vLLM bf16 | 352/356 | 0.076 | 0.361 | 0.882 | float16 against bf16: 358/363, largest 1.204 | 231/237, 0.500 | 176/183, 0.518 |
| | vLLM float16 | 367/371 | 0.063 | 0.292 | 0.866 | | | |
| Dory 4B MXFP8 | vLLM bf16 | 399/403 | 0.083 | 0.377 | 2.826 | second pass: 482/483, largest 0.380 | 383/387, 0.211 | 416/420, 0.200 |
| Granite 4.2 3B MXFP4 | vLLM bf16 | 436/439 | 0.089 | 0.500 | 0.875 | vLLM against SGLang: 462/464, largest 1.124 | 168/175, 0.777 | 168/175, 0.789 |
| | SGLang bf16 | 486/487 | 0.089 | 0.500 | 0.750 | SGLang's second pass: 512/512, largest 1.000 | | |
| Granite Docling 2B FP8 | vLLM bf16 | 78/82 | 0.204 | 1.018 | 1.087 | second pass: 111/113, largest 0.990 | 87/91, 0.184 | 87/91, 0.282 |
| Granite Docling 2B INT8 | vLLM bf16 | 97/100 | 0.260 | 1.195 | 1.545 | second pass: the same to the last digit | 122/126, 0.146 | 86/90, 0.238 |
| Cosmos3-Edge NF4 | transformers + bitsandbytes | 321/324 | 0.099 | 0.496 | 0.998 | second pass: the same to the last digit | 92/99, 0.806 | 100/107, 0.813 |
| Aion 2.3B NVFP4 | vLLM bf16, as Mellum | 306/307 | 0.041 | 0.227 | 0.312 | float16 against bf16: 363/363, largest 0.242 | 216/219, 0.290 | 214/217, 0.291 |
| | vLLM float16, as Mellum | 306/307 | 0.035 | 0.156 | 0.445 | | | |

And on the bf16 releases, the two engines and the reference's float32 run (each `compare-*.txt`):

| bf16 release | Glyd against the reference in bf16: likeliest / places, largest | the reference's float32 against its bf16 run | Glyd against the float32 run |
| :--- | :--- | :--- | :--- |
| Dory 4B | vLLM: 349/353, 0.840 | float32 does not start on the L4 (below) | |
| Granite 4.2 3B | vLLM: 470/471, 2.375 | 356/361, 0.747 | 398/402, 0.737 |
| Granite Docling 2B | vLLM: 107/110, 0.251 | 104/107, 0.289 | 121/123, 0.251 |
| Cosmos3-Edge | vLLM: 308/311, 0.718; transformers: 298/301, 0.433; SGLang: 332/334, 0.471 | 290/294, 0.565 | 303/306, 0.472; transformers 344/347, 0.347 |
| Aion 2.3B | vLLM as Mellum: 363/363, 0.254 | 363/363, 0.567 | 363/363, 0.337 |

Every prompt's ids were the same in every pair. Where a largest difference is over 1 nat with the likeliest token the same, it is on a token far down
the list (Dory MXFP8's 2.83: token 14340 at -10.83 in vLLM, -8.00 in Glyd, where the chosen token is at -0.001; `scripts/place.sh`).

## Dory 4B in ModelOpt NVFP4 (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4`, 2026-10-16)

Read by vLLM's own Dory reader, the method `modelopt_fp4` from the release's `hf_quant_config.json` (W4A16_NVFP4), `MarlinNvFp4LinearKernel` on all
180 fused layers. Glyd against vLLM: 352 of 356 places, mean 0.076. The four partings are at vLLM margins of 0.002 to 0.097 nat (`c-short` 17,
`c-long` 31, `chat-turns` 14, `chat-long` 34). vLLM's float16 run (the same Marlin product, activations with three more bits) is 0.048 from its bf16
run on average and parts from it at five places of the same kind; Glyd is nearer to it (mean 0.063, largest 0.866) than vLLM's two runs are to each
other at their largest (1.204). float32: "torch.float32 is not supported for quantization method modelopt_fp4". Each engine is half a nat from its
own bf16 release on average (Glyd 0.500, vLLM 0.518), its replies parting from the bf16 release's on six (Glyd) and seven (vLLM) of the eight
prompts: that is NVFP4's own error, the same in both engines. This is the first time a ModelOpt NVFP4 release Glyd decodes has been held to an engine running it as stored.

## Dory 4B in compressed-tensors MXFP8 (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8`, 2026-10-16)

vLLM's scheme `CompressedTensorsW8A8Mxfp8`; on sm_89 `MarlinMxfp8LinearKernel`, which "runs ... activations as unquantized": the E4M3 codes and
their E8M0 scales read in the product against bf16 activations, what Glyd computes after decoding. Glyd against vLLM: 399 of 403, mean 0.083; the
four partings at vLLM margins of 0.012 to 0.10 nat. vLLM has no finer path here: float32 ends with "marlin_gemm ... `a` must be float16 or bfloat16",
float16 with "marlin_mm ... Invalid thread config ... num_bits = 8 ... group_size = 32" (on the RTX 4080 SUPER, `load-pc.txt`). Its second pass is
482 of 483, largest 0.380. Distances from the bf16 release: Glyd 0.211, vLLM 0.200.

## Granite 4.2 3B in compressed-tensors MXFP4 (`quark75/granite-4.2-3b-MXFP4A16-GPTQ`, 2026-09-24)

vLLM's scheme `CompressedTensorsW4A4Mxfp4`, run on sm_89 by `MarlinMxFp4LinearKernel` with the activations unquantized (the checkpoint asks for none);
SGLang's `CompressedTensorsW4A16Mxfp4` is the same Marlin FP4 product (its source says it was adapted from vLLM's). Glyd against vLLM: 436 of 439,
mean 0.089, every parting at a margin of 0 to 0.25 nat in both engines. Against SGLang: 486 of 487, mean 0.089, largest 0.750; the two references
are 462 of 464 apart, largest 1.124, and SGLang is not the same as itself on a second pass of the same ids (mean 0.079, largest 1.000, every token
the same). vLLM refuses float32 and float16 as for MXFP8 (`load-pc.txt`). Distances from the bf16 release: Glyd 0.777, vLLM 0.789 (168 of 175 places
in both): MXFP4's coarse scales, the largest of the error of the seven. On the bf16 release Glyd is within vLLM's float32 spread (0.737 against 0.747).

## Granite Docling 2B in compressed-tensors FP8 (`UntrainedExperts/granite-docling-v2-2b-FP8`, 2026-12-05)

No engine has a Granite Docling reader of its own; vLLM runs it through its transformers backend (`TransformersMultiModalForCausalLM`), the 96 text
layers on `CutlassFP8ScaledMMLinearKernel` (scheme `CompressedTensorsW8A8Fp8`: the weights FP8 a channel as stored, the activations quantized to
FP8 a token at a time, as the checkpoint's `input_activations` say). Glyd reads the same weights and does not quantize the activations (they run in
bf16, as a weight-only reading does). That is a difference of arithmetic, and it shows: 78 of 82 places, mean 0.204, partings at vLLM margins up to
1.06 nat (`chat-long` place 2: vLLM's FP8 run puts token 593 first at -0.539, its run of the bf16 release puts 198 first at -0.735 and 593 at -1.86;
Glyd's FP8 reading keeps the bf16 release's order, 198 at -0.838). Against vLLM's run of the bf16 release, Glyd's FP8 reading is at mean 0.191,
vLLM's own FP8 run at 0.282. The replies are short (the model ends three of the four chats in 2 to 16 tokens, and `c-code` at once), so few
places are compared. float32 ends in
`cutlass_scaled_mm` ("assert out_dtype is torch.bfloat16 or out_dtype is torch.float16"). vLLM's float16 run parts from its bf16 run at the first
token of five prompts, at margins of up to 2.4 nat: not a finer path for this model, so it is not used as a spread (`compare-dfp8.txt` has it).

## Granite Docling 2B in compressed-tensors INT8 (`Beling86/granite-docling-v2-2b-W8A8-INT8`, 2026-12-09)

The same reading in vLLM with `CutlassInt8ScaledMMLinearKernel` (scheme `CompressedTensorsW8A8Int8`, activations to INT8 a token at a time,
symmetric). Glyd against vLLM: 97 of 100, mean 0.260; at `chat-turns` place 2 vLLM's INT8 run puts 578 first at -0.351 (margin 0.94), where its run
of the bf16 release and Glyd's INT8 reading both put 220 first (-0.646 and -0.649). Against vLLM's bf16 release Glyd's INT8 reading is at mean 0.133,
vLLM's INT8 run at 0.238. vLLM's second pass is the same to the last digit. Glyd's distance from its bf16 release (0.146, 122 of 126) is the
weights' rounding alone. The release quantizes the vision tower's layers too (162 of its 330 matrices); no image was sent, so they did not run here.

## Cosmos3-Edge in bitsandbytes NF4 (`ubr-physical-ai/Cosmos3-Edge-NF4-bnb`, 2026-09-11)

- vLLM 0.35.0: "Unknown quantization method: bitsandbytes" (its list has no such method; the image has no bitsandbytes package either).
- SGLang 1.0.0 has a bitsandbytes method, but its image does not have the package ("Please install bitsandbytes>=0.46.1"); with it installed in the
  container from PyPI, its Cosmos3-Edge reader finds no weights (it reads the official release's `transformer/` and `vision_encoder/` folders, and
  this release keeps the same tensors in one root file); given that file as `transformer/model.safetensors`, it stops at the head:
  "AssertionError: self.org_vocab_size=131072 ... loaded_weight.shape[output_dim]=134217728". The release quantized `lm_head` (its card says so:
  169 `Linear4bit` modules, the head among them), and SGLang reads the head as a 16-bit matrix.
- transformers 5.19.0 with bitsandbytes 0.50.2 loads it as saved (169 `Linear4bit`) and is the reference: its product is bitsandbytes' `matmul_4bit`,
  the NF4 codes and their double-quantized block maxima read by that library's kernels against bf16 activations.

Glyd against transformers: 321 of 324 places, mean 0.099, largest 0.998; the three partings at margins of 0 to 0.125 nat. transformers' second pass
is the same to the last digit. On the bf16 release transformers is within vLLM's float32 spread (344 of 347, largest 0.347), as Glyd is (303 of 306,
0.472, against vLLM's own 0.565), and SGLang agrees as closely (332 of 334 with Glyd). Each engine's NF4 reading is 0.8 nat from its bf16 release
on average (Glyd 0.806, transformers 0.813, against vLLM's run of the bf16 release 0.798 and 0.818): NF4's own error, and the same in both.

## Aion 2.3B in compressed-tensors NVFP4 (`PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16`, 2026-11-20)

Aion's model is the repository's own Python (`auto_map`); neither engine has a reader of it, and both refuse the release without running that code
(vLLM: "The repository ... contains custom code which must be executed to correctly load the model ... Please pass the argument
`trust_remote_code=True`"; SGLang the same, from transformers). It was not run. What runs it instead: Aion's layers are Mellum's with a dense MLP in
every layer (Qwen3-style attention with q and k norms a head, a rotary a layer type, yarn on the full layers and plain on the sliding ones, window
2048, a gated SiLU MLP, a tied head), under the same tensor names, and transformers' Mellum reads all of that from its config. `scripts/aion_mellum.py`
links the release's files as they are and writes `config.json` as the release's with `model_type` `mellum`, the architecture `MellumForCausalLM`,
`mlp_layer_types` dense in all 28 layers and no `auto_map`; vLLM runs it through its transformers backend, the NVFP4 layers on
`MarlinNvFp4LinearKernel` (scheme `CompressedTensorsW4A4Fp4`, weight-only). The reading is checked on the bf16 release first: there it and Glyd make
the same 64 or fewer tokens on all eight prompts, 363 of 363 places, largest 0.254, and Glyd is within its float32 spread (0.337 against 0.567).

On the NVFP4 release: 306 of 307 places, mean 0.041, largest 0.312; the one parting at `chat-long` place 7, a margin of 0.125 in the reference and 0
in Glyd. The reference's float16 run is 0.035 from its bf16 run on average (largest 0.242), every token the same; Glyd against it, largest 0.445.
Distances from the bf16 release: Glyd 0.290, the reference 0.291 (216 of 219 and 214 of 217), the same as the earlier record's 0.290 in Glyd.

## The same pairs on the RTX 4080 SUPER

The first pass of this line, before CI's GPU job took the card (`compare-pc.txt`, `load-pc.txt`, `runs-pc.log`): the same engine binary, the same
vLLM image and the same ids.

| Release | vLLM's second pass | vLLM float16 against bf16 | Glyd against vLLM bf16 | Glyd against vLLM float16 |
| :--- | :--- | :--- | :--- | :--- |
| Dory 4B NVFP4 | 448/450, 0.387 | 387/391, 0.570 | 325/330, mean 0.082, largest 1.320 | 341/345, mean 0.066, largest 1.003 |
| Dory 4B MXFP8 | 482/483, 0.526 | refused | 369/373, mean 0.082, largest 1.939 | |
| Granite 4.2 3B MXFP4 | 512/512, 0.811 | refused | 473/475, mean 0.088, largest 1.247 | |
| Granite Docling 2B FP8 | 111/113, 0.990 | 66/72, 2.670 | 78/82, mean 0.206, largest 1.112 | 65/71, mean 0.217, largest 2.928 |
| Granite Docling 2B INT8 | 153/153, 0 | 75/81, 3.702 | 97/100, mean 0.271, largest 1.593 | 76/82, mean 0.198, largest 3.637 |

vLLM's runs of the two Docling releases are the same on both cards to the last digit; on Dory and Granite its two cards' runs part from each other
as its float16 run does from its bf16 one (Dory NVFP4: 399 of 403 places, largest 1.17; Granite MXFP4: 449 of 452, 1.12), and Glyd's figures move
with them by a few places. Dory's bf16 release on that card: Glyd against vLLM 263 of 269, mean 0.086; each
engine from it as on the L4 (NVFP4: Glyd 0.481, vLLM 0.497; MXFP8: 0.205 and 0.189).

## Refused or not started (each start's last lines in `load.txt` and `load-pc.txt`)

- float32 on every quantized release: `modelopt_fp4` (Dory NVFP4) refuses it by name; Marlin (MXFP8, MXFP4): "`a` must be float16 or bfloat16";
  CUTLASS W8A8 (Docling): "assert out_dtype is torch.bfloat16 or out_dtype is torch.float16"; SGLang's bitsandbytes (Cosmos3-Edge NF4): "param_data.shape
  ... loaded_weight.shape" mismatch.
- float16 on the MX releases: Marlin's "Invalid thread config" (num_bits 8 and 4, group 32).
- vLLM in float32 on Dory's bf16 release, on the L4: a Triton kernel needs 116,992 bytes of shared memory where the L4 has 101,376
  ("out of resource: shared memory"). It was not tried on the 16 GB card (16 GB of float32 weights).
- Aion's release in vLLM and SGLang as itself (custom code, above); Cosmos3-Edge's NF4 release in vLLM and SGLang (above).
Nothing here needs hardware we do not have: nothing moves to #841.

## Glyd on the L4

`load.txt`: the start decodes the release (4.6 to 8.0 GB of bf16 weights) and packs it at penguin: Dory NVFP4 and MXFP8 ready in 66 and 67 s (4.9
and 5.0 GiB of weights on the card, about 10.8 bits a weight, in place of 7.4 GiB of bf16), Granite MXFP4 in 52 s (4.5 GiB), Granite Docling in 4
and 6 s (2.1 and 2.3 GiB), Cosmos3-Edge NF4 in 30 s (2.4 GiB), Aion in 7 s (2.8 GiB). `/v1/glyd/info` at penguin (`info-*.json`) says `lossless`
false, names the stored form in `model.checkpoint_quantized` and the weights as the checkpoint's, decoded, in `precision.weights`. Single starts on a
machine whose disk was also downloading, not a speed figure.

## What it does not say

- One start of each server a step; the references' second passes are of the same server, the prompts read from its prefix cache.
- Only penguin; the lossy levels of the decoded models were not run. Only text: no image went to the vision-language releases, whose towers Glyd
  leaves by name (and whose quantized vision layers in the INT8 Docling release did not run in either engine).
- vLLM ran eager; its compiled path with CUDA graphs was not compared.
- The Aion reference is vLLM through transformers' Mellum layers given Aion's tensors and a config that says Mellum; it is not Aion's own code, and
  it was held to Glyd on the bf16 release before it was used.
- Cosmos3-Edge's NF4 reference is transformers with bitsandbytes, not a serving engine: one prompt at a time, no batching.
- vLLM had no finer path than its own second pass on the MX releases, and none at all on the Docling releases (float16 parts at the first token,
  float32 refused); there the comparison stands on the bf16 release's runs.
- Dory and Granite Docling ran on the RTX 4080 SUPER and the L4; Cosmos3-Edge and Aion on the L4 only.

## Files

- `README.md`; `prompts.jsonl`; `compare-dnv.txt` (Dory NVFP4), `compare-dmx.txt` (Dory MXFP8), `compare-gmx.txt` (Granite MXFP4), `compare-dfp8.txt`,
  `compare-di8.txt` (Granite Docling FP8 and INT8), `compare-cnf4.txt` (Cosmos3-Edge NF4), `compare-aion.txt` (Aion NVFP4): each pair's totals and each
  prompt's line, the ids table first; `compare-pc.txt` (the RTX 4080 SUPER's pairs); `ids/` (the ids Glyd made and fed, and vLLM's own);
  `info-*.json` (Glyd's `/v1/glyd/info` of each quantized release at penguin);
  `load.txt`, `load-pc.txt` (each start's lines: Glyd's decoding and plan, the references' kernels, the refusals); `runs.log`, `runs-pc.log` (each
  start's times, memory and containers); `pull.log`.
- `scripts/`: `build.sh`, `pull.sh`, `run.sh` (a release's steps, a turn of the GPU queue each), `all.sh`, `session.sh` (one server, the ids asked,
  the server stopped), `tok.sh`, `mkids.sh`, `ask.sh`, `ask_sglang.sh`, `tf_run.sh` and `tf_ask.py` (transformers), `aion_mellum.py`, `compare.sh`,
  `stats.sh`, `summary_pairs.sh`, `tokcmp.sh`, `report.sh`, `reports.sh`, `load.sh`, `runlog.sh`, `place.sh`, `clean.sh`.
- Not in the tree: each run's made tokens with their log-probabilities and raw replies (`RUN.gen.jsonl`, `RUN.raw.jsonl`).

Discarded: the first queue of the RTX 4080 SUPER's runs, which never started (the work directory's variable unset); SGLang's first start of the NF4
release with bitsandbytes installed, which ended "No accelerator ... is available" through the image's own entrypoint (the next ones ran with
`bash` as the entrypoint and found the card); vLLM in float16 on the Docling releases as a spread (above). All releases, Glyd's decoded copies and
packs, both images and the work directories were deleted from both machines after the runs.
