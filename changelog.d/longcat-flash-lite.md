- LongCat-Flash-Lite (`LongcatFlashNgramForCausalLM`, whose config names no model type) is described: LongCat-Flash's layers after its hashed
  n-gram embedding, a new part of the embedding kind. For each order of 2 up to `emb_neighbor_num` there are `emb_split_num` tables, table i of
  `ngram_vocab_size_ratio` times the vocabulary plus 2 i + 1 rows, each row a part of the hidden width with a projection of its own; a token reads
  one row of each table from itself and the tokens before it (the sum of the tokens times powers of the vocabulary, mod the table's rows), the walk
  back ending before an earlier end token, and the embedding is the mean of the word row and the projected rows. The release's 12 tables (about
  63 GB) are held on the host by the description. Every tensor of the release is read but its draft layer's, and every shape is the checkpoint's.
  The CPU reference computes it, and a small model of it has a reference fixture (`longcat-lite`).
- The executor does not run it yet: `glyd run` and `glyd fit` refuse the model in the embedding's name at every level. What is missing is the
  embedding's own operations on the GPU (its hash is another than the n-gram tables' the executor has, and its rows are projected a table and
  averaged with the word row before the first norm) in each pass the executor makes, and kindcheck's embedding row. No GPU has run any part of it;
  its logits case is the CPU reference's alone, and the GPU job skips it by name.
- Where its readers differ: a token that is the end token reads its own n-grams in SGLang's kernel and unsloth's reader, which the description
  follows, and row 0 of every table in vLLM's kernel; mlx-lm's reader does not end the walk at an end token at all.
- LongCat-Flash-Lite-Sparse (`LongcatCausalLM`) stays refused, now by what it adds to Flash-Lite: an indexer on each layer's first attention that
  none of its readers computes (they load its tensors and attend to every key), and its own names for the n-gram keys and tensors (`oe_*`).
