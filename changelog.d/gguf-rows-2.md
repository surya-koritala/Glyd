- GGUF files of four more families load (#557): GLM-5.3 (`glm-dsa`), GLM-5.3-Flash (`glm5-next`), Ling (`bailingmoe3`) and Nemotron 3's
  mixture of experts (`nemotron_h_moe`). `glyd run`, `serve` and `fit` take a 16-bit or a quantized file of them as they take the release; before,
  each was refused.
  - llama.cpp's converter stores the latent attention's kv_b product of GLM-5.3, GLM-5.3-Flash and Ling as two tensors (each head's key rows
    turned, and its value rows): the reading joins them back into the release's one tensor, bit for bit from a 16-bit file.
  - GLM-5.3's and Ling's draft layer is read as the draft head the release's description has; GLM-5.3-Flash's and Nemotron 3's is left, as their
    descriptions leave it.
  - A_log, which the converter stores as exp(A_log) (Ling) or -exp(A_log) (GLM-5.3-Flash, Nemotron 3), is read back within an ulp of the release's,
    and the run says so.
  - Still refused, with the reason: Qwen3.8 Flash-Next (the converter joins the n-gram embedding's shards into one table and moves its hash
    constants, int64 tensors of the release, into the metadata), and the dense form of Nemotron-H (`nemotron_h`), whose MLP layers the engine
    does not run.
  - Not proven on a real file: every check is the family's small random model written as a GGUF in the tests and read back.
