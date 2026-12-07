- GGUF files of three more families load (#557): Cohere's mixture of experts (`cohere2moe`), MiniMax M3 (`minimax-m3`) and Muse Glimmer
  (`muse-glimmer`). `glyd run`, `serve` and `fit` take a 16-bit or a quantized file of them as they take the release; before, each was refused
  as not mapped yet.
  - Muse Glimmer's file holds the scale of its normed queries and keys as a tensor's values, so a plan of a file that is not downloaded
    (`glyd fit` on a Hub repo) asks for the download.
  - Still refused, each now with what stands in the way: GLM-5.3, GLM-5.3-Flash and Ling (llama.cpp's converter stores one product of the
    latent attention as two tensors, which the engine does not join yet), Qwen3.8 Flash-Next (the converter joins the n-gram embedding's
    shards and moves its hash constants into the metadata) and Nemotron 3 (its Mamba-2 layers are not mapped yet).
  - Not proven on a real file: every check is the family's small random model written as a GGUF in the tests and read back.
