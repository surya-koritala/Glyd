- A.X-K2's GGUF is read (`axk2`, its maker's IQ4_XS file): the product of the queries and their output gate, which the release holds by blocks and
  the file as its two blocks that are not zeros, is put back in its columns with the zeros between (a new form of join in the GGUF table, for any
  family whose parts each fill their own columns), kv_b is joined back as GLM-5.3's is, and YaRN's mscale_all_dim is read as DeepSeek's converter
  writes it. The file's description and tensors are the release's; its tokenizer (the `axk2` pre-tokenizer) and chat template are the release's.
  The model is as lossy as the file is, and decoded to bf16 it takes about 1.4 TB.
- `glyd-engine ggufmap` finds a release's tensor the file stores in parts (each part in every column, or in its own), and says where a config key it
  picked shares its value with another key of the file.
