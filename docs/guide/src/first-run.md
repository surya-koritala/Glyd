# First run

```bash
glyd run
```

opens a chat. The first time it says which model runs well on this computer, how large its download is and about how long that takes on your connection, and downloads it
after a yes; [with no name](#with-no-name), below, has the rest. The other commands name the model.

A few of them (with a source build, `target/release/glyd`):

```bash
glyd doctor                       # what this computer has: GPU, driver, library, disk, Hub
glyd fit granite4.2:3b            # the plan for this GPU, before anything is downloaded (Granite 4.2 3B, ibm-granite/granite-4.2-3b)
glyd run granite4.2:3b            # download, pack, then a chat in the terminal and at http://localhost:8000
```

On a Mac the same commands run a model on the Mac's GPU where it has all of the model's layers ([Install](install.md#on-a-mac) names the families). On a machine with no GPU, and on a Mac for a model
its GPU does not run yet, they run on the CPU backend ([Install](install.md#no-gpu-the-cpu-backend)): correct and slow, the release's weights as
stored. Take a small model there, of 1B or 2B parameters:

```bash
glyd fit LiquidAI/LFM3-1.7B-GGUF:Q4_K_M          # the CPU backend's plan: weights, keys and values, the margin for the system
glyd run LiquidAI/LFM3-1.7B-GGUF:Q4_K_M --prompt "What is the capital of France?" --max-tokens 64
```

On the CPU of an Apple M1 Max that model (its Q4_K_M file, decoded and held as bf16: 3.2 GiB) loads in 3 seconds and writes about 8 tokens a second.

## With no name

`glyd run` by itself opens a chat with the model of the last time. The first time it takes the model that Glyd downloaded before, and asks which where several run here. What Ollama, LM Studio and
llama.cpp have on this computer is offered too, each with how it runs here: those models are read where they are, and `d` goes on to a download instead. Where there is none, it offers the largest recent one of Glyd's catalog that runs well here and comes within an hour over a line of 100 Mbit/s, with its licence and size, and
about how long the download takes over such a line. It asks as soon as that one is known, and looks at the others meanwhile: `m` lists them, each with its size and how it runs here.
Nothing is downloaded before you say so. What the Hugging Face Hub said of the models is kept for a day in Glyd's state folder (`looks/`, for your account alone), so that the next
start asks it nothing; the download itself asks what the Hub has now.

When the model is ready, its page opens in your browser, and the same chat is in the terminal. `--no-open` leaves the browser alone; over SSH, and on a computer with no
screen, no browser is opened. Where nobody is at the terminal (a script, a pipe) nothing is asked and nothing is downloaded, and the last line says what to type.

[`glyd code`](tools.md) with no name finds its model by the same rule. An agent needs a model that calls tools and more context, so the two may offer different ones.

## Names

A model is a Hub id (`ibm-granite/granite-4.2-3b`), a directory, a GGUF file, or a short name: `NAME[:SIZE][:LEVEL]`, for example
`granite4.2`, `qwen3.8:27b`, `granite4.2:3b:wren`. A tag of letters only is a level, so `:27b` is a size. Without a size, `glyd run`, `serve`, `fit` and
`pull` pick the largest size of the family whose plan on this computer reaches 10 tokens a second and 8,192 tokens of context (the
plan `glyd fit` shows, with the level it takes), and say so in one line (this one is `glyd fit granite4.2 --machine rtx4080s`, the preset of an RTX 4080 SUPER):
`glyd: granite4.2 is granite4.2:8b (ibm-granite/granite-4.2-8b) at penguin: the largest size that gets 10 tokens/s and 8192 tokens of context on NVIDIA GeForce RTX 4080 SUPER, about 57 tokens/s, 14065 context; the others: 3b: 124 tokens/s, 32768 context; 30b: 6 tokens/s, 4269 context. To choose another: granite4.2:SIZE[:LEVEL]`.
`granite4.2:30b` (a size, and `:wren` for its level) is taken as it is; a level alone (`granite4.2:wren`) is asked of every size. Where no size
reaches the floors the fastest that fits is taken and the line says so; where none fits, the refusal says why for each. On a Mac, where the plan has no speed, the
size is the one that `glyd run` with no name would take of them, at a lower level where that is what the Mac's memory keeps up with; one that you name is taken as it is, and
where it is slow there, a line says so. On a computer with no graphics card it is the smallest. `glyd fit granite4.2 --machine rtx4090`
shows the choice for another machine. `glyd ls --all` lists the names and what each is:

```bash
glyd ls --all        # name, level, size, how each runs on this computer, repo; "not pulled" with the size of its download
glyd pull granite4.2:3b # download a model by name or Hub id
glyd rm granite4.2:3b   # take it out of the cache
```

Short names offer models released in the last six months: the window moves with the date, and `glyd ls --all` lists the names inside it.
An older model (Gemma 4 12B, released 2026-05-23, is one from 2026-06-08 on) still works by its short name and its Hub id.

## GGUF files

A model that Ollama, LM Studio or llama.cpp has on this computer needs no second download: `glyd ls` lists what is there, with what to type for each. The pages
for people who come from [Ollama](from-ollama.md), [llama.cpp](from-llama-cpp.md), [LM Studio](from-lm-studio.md) and [vLLM](from-vllm.md) put their commands
beside Glyd's.

A GGUF file runs where it holds 16-bit weights (BF16, or F16 and F32 where every value is a bf16 value) or quantized ones of the types below.
The model can be the file, any part of a split file, a directory of GGUF files or a Hub repo of them. Of several files the BF16 one is taken,
else F32, F16, then the quantized one nearest the release (Q8_0, Q6_K, Q5_K_M, Q4_K_M ...); `MODEL:Q4_K_M` names one by its quantization, as
llama.cpp and Ollama do, with the words its name has before it where a repo puts some there (`MODEL:UD-Q4_K_XL`), in whatever folder of the repo it lies.
An n-gram table that a repo keeps once for all its files comes with the file: the Q8_0 table with a quantized one, the BF16 one with a 16-bit one. The families read from GGUF are Qwen (Qwen3 and the Qwen3.5
layout, dense and with experts), Llama and Mistral's dense decoders, Mistral Large, Gemma 4, EmbeddingGemma 2, Nemotron 3.5 Embed, ModernBERT's encoders and rerankers, Apertus 1.5, Granite, Domyn Edge, Mellum, Aion, Dory, Nanbeige, Ricursive, Beam,
Flint, Bienenelfe, LFM, Cohere (its mixture of experts), MiniMax, Muse Glimmer, GLM-5.3, GLM-5.3-Flash, Ling, Nemotron 3 (its mixture of experts),
Qwen 4 (Qwen3.8-Flash-Next and Qwen4), Inkling 2 (both sizes, Inkling 2 Loop's looped layers included) and AliceAI. The
file's metadata becomes the config.json of the family's release and its tensors the release's tensors, what llama.cpp's converter changed undone
(a latent attention's product it stores as two tensors is joined back), so the engine describes and runs the file as it does the release. Where
the converter stored a decay as -exp(A_log) or exp(A_log) (the Qwen3.5 layout, GLM-5.3-Flash, Ling, Nemotron 3), that tensor is read back within an
ulp of the release's, and the run says so. The file's tokenizer must be one the engine
reads from GGUF: byte-level BPE with a pre-tokenizer it knows, SentencePiece, or Gemma 4's and mmBERT's. Another kind is refused, naming it.

A rope scaled as Llama 3's is has no parameters in a GGUF, only the table they make; they are read back from it, and a table they do not make is
refused.

A GGUF of an embedding model does not hold the release's task prompts: type the prompt before the text (EmbeddingGemma 2's `task: search result |
query: `, Nemotron 3.5 Embed's `query: ` and `passage: `), as an `input_type` of a request is refused for such a file. An architecture `mistral3`
file is read where it is an embedding model (`attention.causal` false); Ministral 3 as a model that writes text is refused, as its release is.

Dory's GGUF runs its recurrent loops as many times as the file says (its maker's file says 4, the release's config 2), as llama.cpp does.

A Qwen 4 GGUF's n-gram table is split back into the release's 128 shards and its hash constants are read from the metadata. Its draft layer, the
block after the model's last, is read as the release's own draft head and guesses where that one does: at every level but penguin, and where
the plan has room for it. A separate `mtp-` file holds the same layer again and is not needed. Its vision tower is a file of its own that is
not read. A copy that an earlier version of Glyd made of such a file has no draft layer, so it is made again once.

An Inkling 2 GGUF holds the floats the converter decoded from the release's FP8 and FP4 experts (in a BF16 file each rounded to bf16), so it runs as
a bf16 copy of the release does; its draft layers and its vision tower are not in the file.

An A.X-K2 GGUF holds the product of the queries and their gate as its two blocks that are not zeros (the release's product reads the
normed query latent in the query rows and the raw one in the gate rows); they are put back in their columns of the release's product, zeros
between them, and the latent attention's kv_b is joined back as GLM-5.3's is.

Ergo's and ERNIE 5.5's GGUF files are read as the converter wrote them, which is not the release: Ergo's converter folds each residual gate
into the norm after its block, and ERNIE 5.5's stores each layer's mix of the attention heads as one matrix, neither of which can be split back.
Glyd runs the model as the file holds it and says so wherever the weights are named (`glyd fit`, `glyd run`, `glyd ls`, `glyd show` and the
server's `/v1/glyd/info`), with where the release's own weights are. Its outputs are the release's to a small rounding (each merged factor computed
in f32 by the converter), and as lossy as the file's quantized types.

A GGUF of another family is refused with the reason: Kimi, DeepSeek and Muse Spark's GGUFs hold values the converter changed past undoing, as Hy4
Flash's do, and AliceAI's
files written under the name `aliceai` (another converter's) as not holding the release's tensors.
MiniCPM5's mixture of experts is refused by name: the engine does not run that family. Run their Hugging Face checkpoints instead.

Each family's GGUF files, by the architecture name the file gives (`general.architecture`): read, refused by name with the reason, or no GGUF
form mapped (such a file is refused as an architecture of no family).

| Family | GGUF architectures |
| :--- | :--- |
| Gemma | read: `gemma4`, `gemma-embedding2` |
| Qwen | read: `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp` |
| Llama | read: `llama` |
| Mistral | read: `llama`, `mistral-large4` |
| Nemotron | read: `nemotron_h_moe`, `mistral3`; refused: `nemotron_h` |
| Kimi | refused: `kimi-k3`, `kimi-k31` |
| GLM | read: `glm-dsa`, `glm5-next` |
| DeepSeek | refused: `deepseek4`, `deepseek41` |
| Muse | read: `muse-glimmer`; refused: `muse-spark` |
| Domyn Edge | read: `domynedge` |
| Granite | read: `granite`, `granite_swa` |
| Mellum | read: `mellum` |
| Aion | read: `aion` |
| LFM | read: `lfm3` |
| MiMo | refused: `mimo2` |
| MiniMax | read: `minimax-m3` |
| ERNIE | read, as the converter's merged form (not the release's weights): `ernie5_5` |
| Hunyuan | read: `hy_v4`, `hyv4`; refused: `hy_v4_flash` |
| Ling | read: `bailingmoe3` |
| Flint | read: `flint` |
| Cosmos | no GGUF form mapped |
| Cohere | read: `cohere2moe` |
| Bienenelfe | read: `kolibri1`, `bienenelfe1` |
| Beam | read: `beam` |
| A.X | read: `axk2` |
| AliceAI | read: `alice_ai`; refused: `aliceai` |
| Ricursive | read: `ricursive` |
| Nanbeige | read: `nanbeige` |
| Dory | read: `dory` |
| LongCat | no GGUF form mapped |
| Inkling | read: `inkling2`, `inkling2_loop` |
| dots | refused: `dots3note` |
| MiniCPM | refused: `minicpm5_moe` |
| Alpamayo | no GGUF form mapped |
| Ergo | read, as the converter's merged form (not the release's weights): `ergo` |
| Intern | no GGUF form mapped |
| Unlimited OCR | no GGUF form mapped |
| Step | no GGUF form mapped |
| Apertus | read: `apertus` |
| ModernBERT | read: `modern-bert` |

### Quantized GGUF files

A quantized file (Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q4_0, IQ4_XS ...) of those families runs too. Each tensor is read by its own type (a Q4_K_M file
mixes Q4_K and Q6_K, and keeps some tensors in F32): Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and every IQ type (IQ4_NL,
IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M), Q2_0 and Q1_0 are read, to the values llama.cpp computes from the same blocks;
most of Glyd's products round each to the nearest bf16. What that means:

- On an NVIDIA GPU a file that you name with no level (`glyd run FILE.gguf`) runs as it is: its large matrices are held as the file has them, so it takes about the
  file's size of the GPU's memory, is ready as soon as it is read, and nothing is packed or written. That is so for Q4_0, Q8_0, Q2_K to Q6_K, Q2_0, the IQ4, IQ3
  and IQ2 types, mixed as a file mixes them. The start and `glyd fit FILE.gguf` list what is held, what is unpacked to 16 bits and why, and the memory of each.
- Unpacked to 16 bits are Q4_1, Q5_0, Q5_1, IQ1_S, IQ1_M and Q1_0, small matrices, and a matrix that shares a product with one of those. The whole file is where its
  matrices are shared out over several GPUs, on an AMD GPU, a Mac or the processor, and so are the experts that are kept in the computer's memory.
- With a level (`FILE.gguf:kestrel`, `:penguin` too) the file is unpacked and packed at that level, as a release is.
- The weights are the file's quantized ones: the model is as lossy as the file is. Glyd's penguin level then keeps those values exactly; it
  does not bring the release's weights back, and no command calls such a model lossless. `run`, `serve` and `fit` say so in a line when
  they read the file, `fit`'s quality lines and `/v1/glyd/info` (`model.gguf_quantized`, `level.lossless`) say it again, and `glyd ls` lists a
  repo of GGUF files as `gguf` with its files' quantizations.
- A lossy level rounds the file's values a second time, so the replies are further from the file's own; it packs the model at the first start, once, which can take minutes. With one
  Q4_K_M file that was measured, the likeliest next word was that of the file unpacked to 16 bits at 99 of 100 places or more with the file as it is, at 93 at kestrel, 80 at linnet and 77 at wren.
  So `FILE.gguf:kestrel` is the faster form to take, except on an NVIDIA L4 or RTX A6000 for a file of Q4_K and Q6_K blocks (a Q4_K_M), which is the faster one as it is.
- With no `--context`, a file that runs as it is gets the longest context of up to 32,768 tokens that fits every user. Where that is less than 16,384 tokens, Glyd takes a level that has them whole on the
  GPU, if that level is known to stay close to the file. The start and `glyd fit` then say which `--context` runs the file as it is. Else the file runs as it is, and `glyd fit` says which level has more room.
  An n-gram table in the computer's memory is the file's size, its rows
  decoded as they are used.
- No copy of the weights is written: they are read from the file as they are loaded, on every start, and the file has to stay where it is. A
  folder of the cache (`$GLYD_CACHE/gguf/`) has the model's config and tokenizer, a few megabytes. `glyd pull REPO:Q4_K_M` (or `glyd pull REPO`,
  the file a run takes) downloads the file. `glyd rm REPO` (`glyd rm REPO:Q4_K_M` for one of its files, or `glyd rm FILE.gguf` for a file of your
  own, which stays) takes that folder out with the model's packed copies. Only a cluster still has the 16-bit weights written first, 2 bytes a weight:
  the size is said, and a disk without the room is refused before anything is written.
- An earlier Glyd wrote such a 16-bit copy of every file. One that is there is still read; `glyd ls` shows it as `decoded`, and `glyd rm` gives its room back.
- A file with a type that is not decoded (the ternary ones, NVFP4) is refused, naming the
  types it holds.
- Where the release is on the Hub, its own weights are the better choice: the same memory, and lossless.
- `glyd rm REPO` also takes out the planning folders `glyd fit` made for the repo (a few kilobytes each, not listed).

### Quantized safetensors checkpoints

A Hugging Face checkpoint whose `config.json` has a `quantization_config` of one of these stored forms runs too, given by its repo or its
directory, and so does an MLX checkpoint (mlx-lm's, as the Hub's MLX repos hold them) whose `config.json` has MLX's `quantization` block:

| Stored form | `quant_method` | What is read |
| :--- | :--- | :--- |
| AWQ, 4 bits, GEMM layout (AutoAWQ, GPTQModel) | `awq` | `qweight`, `qzeros`, `scales` |
| GPTQ, 2, 4 or 8 bits (AutoGPTQ, GPTQModel; `gptq` and `gptq_v2`) | `gptq` | `qweight`, `qzeros`, `scales`, `g_idx` where there is one |
| ModelOpt NVFP4 | `modelopt` (`quant_algo` NVFP4) | `weight` (codes), `weight_scale`, `weight_scale_2` |
| ModelOpt NVFP4 with other matrices in MXFP8 | `modelopt` (`quant_algo` MIXED_PRECISION, each module's own in `quantized_layers`: NVFP4, W4A16_NVFP4 or MXFP8) | as NVFP4; for MXFP8 `weight` (8-bit values), `weight_scale_inv` |
| ModelOpt FP8, a scale a tensor | `modelopt` (`quant_algo` FP8) | `weight` (8-bit values), `weight_scale` |
| compressed-tensors integer weights, `pack-quantized`, 2, 4 or 8 bits | `compressed-tensors` | `weight_packed`, `weight_scale`, `weight_zero_point`, `weight_g_idx` |
| compressed-tensors FP8 (`float-quantized`; a scale a tensor, a channel, a group or a block), 8-bit integers (`int-quantized`), MXFP8 (`mxfp8-quantized`) | `compressed-tensors` | `weight` (8-bit values), `weight_scale`, `weight_zero_point` where there is one |
| compressed-tensors NVFP4 (`nvfp4-pack-quantized`) and MXFP4 (`mxfp4-pack-quantized`) | `compressed-tensors` | `weight_packed` (two codes a byte), `weight_scale`, `weight_global_scale` (NVFP4) |
| MLX affine, 1 to 6 or 8 bits, groups of 32, 64 or 128 (mlx-lm) | none: the `quantization` block (`group_size`, `bits`, `mode` affine, and a module's own setting) | `weight` (32-bit words of codes), `scales`, `biases` |
| bitsandbytes 4-bit, NF4 or FP4, with or without double quantization (transformers' `load_in_4bit`, unsloth's `-bnb-4bit` repos) | `bitsandbytes` | `weight` (codes), `weight.absmax`, `weight.quant_map`, `weight.nested_absmax`, `weight.nested_quant_map`, `weight.quant_state.bitsandbytes__nf4` |
| bitsandbytes 8-bit (`load_in_8bit`, LLM.int8) | `bitsandbytes` | `weight` (8-bit codes), `SCB` |

Each matrix is decoded to the values the format's own readers compute from its codes and what its form stores beside them (scales and zero points; an MLX
weight's scales and biases; a bitsandbytes weight's block maxima), in the order of `g_idx` where the checkpoint has one (an MLX weight is `scale * code + bias`
of its group, a row's codes one little-endian stream of bits), and held as
bf16, rounded to the nearest; the model then loads as a 16-bit one does. An MLX checkpoint's embedding and head are stored so too and are
decoded as the other matrices are; a module the block gives its own bits (the mixed recipes, 8 bits for the embedding and some projections)
is read at those. A bitsandbytes 4-bit weight is its code's value in the 16 of `quant_map` times its block's maximum (itself decoded from a
byte where the checkpoint quantizes the maxima too); the matrix's shape and blocks are in its `quant_state`, which `fit` of a repo that is not
downloaded reads by a small range request. The modules a bitsandbytes config leaves in 16 bits (the head, routers, towers) are kept as
they are. A compressed-tensors checkpoint may hold several of its forms at once (each module is read by its own tensors), and its quantized
activations (`input_activations`) are not applied: the weights are the checkpoint's, the activations run in bf16, as a weight-only reading of
it does; a float form that a family's own reader takes as released (Kimi-K3's MXFP4 experts) stays that reader's. `glyd pull` of any of these
repos downloads it and decodes it into the cache at once, so the first run starts from the decoded directory.

An MLX checkpoint is read under its release's names, by the rules mlx-lm and mlx-vlm convert by, read backwards: mlx-vlm's text model
(`language_model.model.`) and head (`language_model.lm_head`) are the release's `model.language_model.` and `lm_head`; a stack of experts in
mlx-lm's switch layers (`switch_mlp`, one tensor of every expert) is the release's experts one by one; a depthwise convolution stored with
MLX's channels last is read at the release's shape; and the norms that the Qwen3.5 layout's MLX conversions store as one plus the release's
value (the layers' input and post-attention norms, the query and key norms, the final norm) are taken back to it. The vision tower and the
projector of an mlx-vlm checkpoint are the release's too, each tensor by the end of its name and a convolution stored with MLX's channels last at
the release's shape, where they are the tensors of the tower its config describes, one for one, and are stored as floats. Any other tower is
not read: the text model runs, and `run` says so.

On a Mac, a dense model or a plain mixture of experts is not decoded: its GPU multiplies by the codes, scales and
biases as the files store them, each matrix at its own bits. The model takes the memory its files take, `glyd fit` counts the same bytes, and no copy is
written to the cache (a small folder there points at the checkpoint, which must stay where it is). `--device cpu`, a lossy level (`:kestrel`) and
`glyd cluster` still make the 16-bit copy.

Each family's MLX checkpoints, as far as they have been checked: run on Apple hardware against MLX's own logits of the same checkpoint,
read from their recorded headers to what the family's description reads (not run), refused with the reason, or not checked:

| Family | MLX checkpoints |
| :--- | :--- |
| Gemma | no MLX release checked |
| Qwen | no MLX release checked |
| Llama | no MLX release checked |
| Mistral | no MLX release checked |
| Nemotron | no MLX release checked |
| Kimi | no MLX release checked |
| GLM | its MLX releases decode to what its description reads (not run yet) |
| DeepSeek | no MLX release checked |
| Muse | no MLX release checked |
| Domyn Edge | no MLX release checked |
| Granite | runs on a Mac's GPU as stored (an Apple M1 Max and an M4), its logits MLX's own in 32-bit arithmetic within 0.001% of the largest |
| Mellum | runs on a Mac's GPU as stored (an Apple M1 Max and an M4), its logits MLX's own in 32-bit arithmetic within 0.001% of the largest |
| Aion | no MLX release checked |
| LFM | loads; run on an NVIDIA GPU, decoded to 16 bits (its logits not compared with MLX's own) |
| MiMo | no MLX release checked |
| MiniMax | no MLX release checked |
| ERNIE | no MLX release checked |
| Hunyuan | no MLX release checked |
| Ling | no MLX release checked |
| Flint | no MLX release checked |
| Cosmos | no MLX release checked |
| Cohere | no MLX release checked |
| Bienenelfe | no MLX release checked |
| Beam | no MLX release checked |
| A.X | no MLX release checked |
| AliceAI | no MLX release checked |
| Ricursive | no MLX release checked |
| Nanbeige | runs on a Mac's GPU as stored (an Apple M1 Max and an M4), its logits MLX's own in 32-bit arithmetic within 0.001% of the largest |
| Dory | refused: its MLX conversion joins the attention's four products and the MLP's two into one matrix each, which are not split back yet |
| LongCat | no MLX release checked |
| Inkling | refused: its MLX conversions store the stacked experts without biases, which is not MLX's affine mode |
| dots | no MLX release checked |
| MiniCPM | runs on a Mac's GPU as stored (an Apple M1 Max and an M4), its logits MLX's own in 32-bit arithmetic within 0.001% of the largest; decoded to 16 bits on the CPU backend, within 1.5% (an Apple M4) |
| Alpamayo | no MLX release checked |
| Ergo | no MLX release checked |
| Intern | no MLX release checked |
| Unlimited OCR | no MLX release checked |
| Step | no MLX release checked |
| Apertus | no MLX release checked |
| ModernBERT | no MLX release checked |

As with a GGUF file:

- The weights are the checkpoint's quantized ones: the model is as lossy as the checkpoint is, and no command calls it lossless. `run`,
  `serve` and `fit` say so when they read it; `fit`'s quality lines and `/v1/glyd/info` (`model.checkpoint_quantized`, `level.lossless`)
  say it again.
- Memory and speed are a 16-bit model's at the level it runs at: nothing but an MLX checkpoint on a Mac's GPU runs from the checkpoint's own integers yet. The
  first run decodes the checkpoint into a directory of the cache (`$GLYD_CACHE/quantized/`, 2 bytes a weight).
- Refused, by name: AWQ at other than 4 bits, in another layout than GEMM, or without zero points; GPTQ at 3 bits or in the Marlin
  layout; compressed-tensors' other forms (integers other than 8 bits unpacked, blocks that are not square), sparsity and transforms; MLX's other modes (`mxfp4`, `mxfp8`,
  `nvfp4`); bitsandbytes' 4-bit codes stored in another type than bytes. Other float forms (a release's own FP8 with block scales, MXFP4 under
  its own names) are the engine's other readers' to load or refuse.
- Checked by unit tests only, with no published checkpoint of the form run yet: `gptq_v2`, GPTQ at 2 and 8 bits, bitsandbytes 8-bit and FP4, and ModelOpt
  FP8 (its published header is read). The other forms of the table have each been run from a published checkpoint: GPTQ at 4 bits, NVFP4 with other
  matrices in MXFP8 (those a vision tower's, decoded but not used: the model ran on text), and MLX at 4 and 8 bits on an NVIDIA GPU too
  ([the record of 2026-12-30](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/rtx6000ada-quantized-checkpoints-2026-12-30)).

## doctor

`doctor` prints one line for each thing the engine needs and ends with "Everything glyd run needs is here." (exit 0) or
"N thing(s) to fix." (exit 1); `glyd doctor --short` says the same in a few lines. [Troubleshooting](troubleshooting.md) goes through each line.

## fit

`fit` reads the model's `config.json` from the Hub and prints the plan: the level, where the weights go, the context, and a
predicted speed. For granite-4.2-3b with `--machine rtx4090`, the preset for an RTX 4090 with 23 GiB free (the plan line and the levels; the lines
between them and the ones after, on quality and on where the speeds come from, are left out):

```
Plan: penguin (10.8 bits) · GPU 0 (NVIDIA GeForce RTX 4090) · 32768 tokens of context · ~159 tokens/s (143-175) · prompts ~10960 tokens/s
  penguin        4.6 GiB    32768 ctx  ~ 159 tok/s  GPU 0 (NVIDIA GeForce RTX 4090)  <- chosen
  kestrel        2.8 GiB    32768 ctx  ~ 228 tok/s  GPU 0 (NVIDIA GeForce RTX 4090)
  linnet         2.4 GiB    32768 ctx  ~ 253 tok/s  GPU 0 (NVIDIA GeForce RTX 4090)
  wren           1.9 GiB    32768 ctx  ~ 283 tok/s  GPU 0 (NVIDIA GeForce RTX 4090)
```

It lists every level the model runs at with its size on your GPU, and marks the one it chose. The speeds are predictions for
one user at about 1,000 positions, from the rate your GPU reads its memory at. `fit` measures that rate the first time it uses a GPU and
keeps it in the cache. The plan line also shows a p10-p90 band and the prompts' speed. Each
reply that runs alone is recorded with the plan that loaded it, and from then on the predictions on that GPU follow what
those runs reached. `fit --json` has the same figures (`tokens_per_second`, `tokens_per_second_p10`, `tokens_per_second_p90`,
`prefill_tokens_per_second`). For a model whose step those figures do not cover (a sparse attention that picks the blocks it reads at
every step), `fit` says "no estimate" in place of a speed, and null in the JSON, until the model has run on that GPU at that level; then
it gives what the run measured. The plan ends with the commands that run it as planned (`To run this plan:`): `glyd serve` with the level, the context and the users, and over
several GPUs the cuts and the GPUs; `glyd cluster up` for a cluster's machines; the Helm chart's values for a pod. Without `--users` the plan is `glyd run`'s, one chat: where a server, which
keeps more for each user, would load another level or context, the plan's own command is `glyd run` and the server's is given beside it. `--json` has them as `launch`.
[`glyd tune MODEL`](tune.md) tries the settings on your computer and finds the fastest.
`--cluster 16,16,24` plans for the machines of a `glyd cluster` before they are joined (each machine's free GPU memory in GiB, with its free
computer memory after a colon where known: `16:32,24:64`) and prints each machine's layers and bytes. `--goal latency`, `throughput` or `max-context` chooses the level for that among those that load, where you name none: the level predicted
fastest for one user, the fastest that holds every user in GPU memory, or the longest context (`run` and `serve` take it too). `--machine NAME` plans for another computer (`rtx4060-laptop`, `rtx4080s`,
`rtx4090`, `2x3090`, `l4`, `a6000`, `a100-80g`, `h100`, `8xh100`, `rx7900xtx`, `m4max-64g`, `dgx-spark`, `strix-halo-128g`), so
you can see the plan before you buy or rent. `--context N` and `--users N` change what it plans for.
`glyd preflight MODEL` says whether the engine will certainly run the model here (exit 0 yes, 3 no with the reason).

### How many replicas a workload needs

`glyd fit MODEL --fleet` answers with replicas in place of one computer's plan: how many, on which of the GPU types you have on offer, with how many GPUs, which
level and how many users each. You give the workload (`--rate` requests a second, `--prompt-tokens`, `--output-tokens`, and `--shared-prefix`, the share of a
prompt that requests have in common), a target or two (`--itl-ms` between tokens, `--ttft-ms` for the first one) and `--offer`, the names `--machine` takes, each
with a price of your own for one GPU an hour if you want the cheapest (`--offer a6000=0.8,h100=2.5`; Glyd has no price list):

```bash
glyd fit MODEL:wren --fleet --rate 5 --prompt-tokens 1000 --output-tokens 200 --itl-ms 40 --offer rtx4080s,rtx4090
```

Every figure says where it comes from:

- **Measured**: `--measured NAME=http://HOST:PORT` reads a running `glyd serve`'s own capacity answer (its key in `GLYD_API_KEY`; only the address you name is asked),
  and `--measured NAME=FILE` a result of `glyd bench --out`. NAME is the type of `--offer` it was measured on.
- **Predicted**: the planner's figures, where its recorded runs on that class of GPU cover the load: as many requests at once, as long, at that kind of level, on one GPU.
- **Outside the calibration**: shown with what is missing, and never answered from. Where nothing on offer is measured or covered there is no fleet, and `fit` exits 3. It
  does too where no offer meets the targets, and names the nearest miss.

How long a request waits before its prompt starts is in no figure the planner has, so without a bench result the first token is given as "at least" its prompt's own time.

The arithmetic: a request runs `U` prompt tokens (those not shared) and writes `O`. With `m` requests at once, a decode step takes `t`, a prompt `p = U / (prompt tokens a
second)`, and a request's own decoding `D = (O - 1) t`. A replica then carries `m / (D + m p)` requests a second, since the steps are shared and the prompts are not, and a request
sees `t (D + m p) / (D + p)` between its tokens, since the others' prompts stand in between. `fit` takes the `m` that carries the most within the targets, keeps `--headroom` of it free
(0.3), and rounds the replicas up. It assumes requests of one length, spread evenly, each replica holding the shared prefix; bursts are what the headroom is for.

`--write-values FILE` writes the answer as values for the [Helm chart](kubernetes.md#autoscaling), with the bounds and targets of its autoscaling. `--json` prints it as `glyd-fleet/1`.

When a model does not load at the level asked for, `fit` prints the degrade ladder: a shorter context, experts in the computer's memory, the last layers' dense matrices there too, then a lower level, each with its cost in speed. `run` says the same steps in its first lines and asks before one that costs over 30% of the speed, lowers the level, or keeps a dense model's last layers in the computer's memory ([Choosing a level](levels.md#a-dense-model-larger-than-the-gpu)) (`--yes`, or `GLYD_DEGRADE=yes`, takes them; `GLYD_DEGRADE=no` refuses); `serve`, the service and a `run` with no terminal never stop to ask and refuse without `--yes`.
A mixture of experts is whole on the GPU by itself only where every user keeps at least 8,192 tokens of context. With less, its experts go to the computer's memory where they fit there, slower and with the
longer context; nothing is asked, and the plan says which `--context` has the whole model on the GPU.

With no level named, nothing was asked for that a lower level would break: `run`, `serve` and `prepare` take the level `fit` shows, the first that loads on this computer, and do not ask, with a terminal or without. Where that level is lossy, one of the first lines says so: `No level was named: NAME runs at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's weights bit for bit): the first of its levels that loads on this machine (penguin: ...). Name a level to hold it: MODEL:kestrel`. The ladder then starts at that level. A level you name (`MODEL:penguin`) is that level or a refusal that says which level loads; it is never changed for another.
A context you name (`--context N`) is the longest the plan holds: where no level holds it, the ladder's first step is the longest shorter
context that loads, and `fit` plans that (exit 0, its first line of the ladder saying so), as `run` and `serve` load it. The shorter context is
taken without asking; a step after it that asks first (the last layers in the computer's memory) is asked about as above. A context past the
model's own limit is refused, and so is one where no shorter context loads either.

`fit` reads the model's file headers by range requests (two small reads a shard, kept in the cache), so a model's sizes are exact before anything is downloaded; nothing of the weights is fetched to plan. The plan is what loads. For every family of `glyd-engine/src/support.rs` (once its files are here, the models that run over several GPUs too), `fit` sizes the model with the
functions `run` and `serve` do, from the same GPU's free memory: the weights, the cache for the context and the users, the engine's work, and a
small reserve the GPU keeps. Where `run` would refuse, `fit` refuses in the same words and exits 3. `run` prints its plan before it loads
(`Plan: ...`). `fit --json` prints the plan as `glyd-plan/1` for scripts: `level`, `context`, `users`, the bytes of each part, `kv_format`
(`bf16`, or `12-bit` where `GLYD_KV=lossless` asks for the lossless 12-bit pages and they reserve no more than bf16 for the plan; `fit` and `run` say which in their plan line, "keys and values in bf16" or "in 12-bit pages", and `run` and `serve` load what the plan says), and `experts`
(places a layer on the GPU, bytes in the computer's memory and on the disk) where a mixture of experts keeps them off the GPU. `pack` is what a
save of the plan's level by `glyd pack` takes on the disk, where the release is on this computer and the level is kestrel, linnet or wren.

The one size `fit` estimates is the lossless level's (penguin), which depends on how well the weights compress: 10.75 bits a weight
(12.04 on A100, H100 and B200). Measured on an RTX 4080 SUPER, Qwen3-8B loaded 0.2% above that and Qwen3-0.6B 2.3% below it. After a
model's first load, `fit` and `run` plan the GPU's memory with what that load took beyond its plan (up to 1 GiB).

## run

The first run downloads the model into the Hugging Face cache and packs it for this GPU (and makes the 12-bit KV tables where its plan has those pages: `GLYD_KV=lossless` asks for them). Later runs start
from the packed copy.

- `--prompt "TEXT"` gives one answer and exits. The answer is 2,048 tokens at most (`--max-tokens N`), or what the context has left. A model
  that thinks before it answers thinks on the standard error, and its thinking takes at most half of that room: there it is closed for the
  model and the answer follows, with a line that says so. `--reasoning-budget N` gives the thinking N tokens (`-1`: no bound), and
  `--no-think` turns it off.
- In the chat: `/bye` (or Ctrl-D) leaves, `/clear` starts a new chat, `/think` turns the thinking on or off, `/speed` shows
  or hides the speed under each answer (hidden at first), `/?` lists these, and a line that starts with `"""` begins a message of several
  lines, which the next `"""` ends. Ctrl-C stops an answer. The thinking is shown dimmed (`NO_COLOR=1`: plain) between `Thinking...` and `...done thinking.`
- `MODEL:LEVEL` picks a level: [Choosing a level](levels.md). `--context N` sets the context.
- The chat page is at `http://localhost:8000` while it runs, or at the next free port, which the first line of the chat says: the same page and API as
  [serve](serve.md), from the one model that is loaded, for this computer alone. `glyd serve MODEL --host ADDRESS` is for other computers too. One answer
  (`--prompt`), a pipe and a log have no page.
- A gated model needs a Hugging Face token: `glyd login`, or `HF_TOKEN` in the environment.
- The packed models are in `$GLYD_CACHE` (default `~/.cache/glyd`), the downloads in the Hub cache (`$HF_HOME`, default
  `~/.cache/huggingface`). Set either to put them on another drive.
