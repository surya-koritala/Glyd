- A 16-bit GGUF file (BF16, or F16 and F32 where every value is a bf16 value) of more families now runs: Qwen (Qwen3 and the Qwen3.5 layout,
  dense and with experts), Llama and Mistral's dense decoders, Gemma 4, Granite, Domyn Edge, Mellum, Nanbeige, Ricursive, Beam, Flint, Kolibri and
  LFM. `glyd run`, `serve`, `fit` and the other commands that take a model take the file, a directory of GGUF files or a Hub repo of them, as before
  for Qwen3. The file's metadata becomes the config.json of the family's release and its tensors the release's tensors, what llama.cpp's converter
  changed undone (query and key rows turned for its rotary, norms stored as 1 + w, value heads reordered, products merged, experts stacked), so the
  engine describes and loads the file as it does the release. A decay the converter stores as -exp(A_log) (the Qwen3.5 layout's) is read back
  within an ulp of the release's, and the run says so. The file's tokenizer is read as before (byte-level BPE with a pre-tokenizer the engine
  knows, or SentencePiece): a GGUF whose tokenizer is of another kind, Gemma 4's own among them, is still refused, naming it.
- A GGUF of a family whose file cannot be turned back into the release is refused with the reason: Kimi (the attention residuals' norm and
  projection stored as their product), DeepSeek (FP8 matrices stored as Q8_0, the engram's weights stored as their product), Muse Spark (residual
  gates stored as clamped sigmoids), Mistral Large (Mistral's own layout, the rotary's alpha stored as exp(-alpha)). The other families the engine
  runs whose GGUF form is not read yet are refused by name.
- A GGUF's YaRN or linear rope scaling is read; another kind of rope scaling is refused by name. A quantized GGUF is still refused, naming its types.
