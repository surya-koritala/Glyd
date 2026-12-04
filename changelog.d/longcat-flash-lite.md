- LongCat-Flash-Lite (`LongcatFlashNgramForCausalLM`, whose config names no model type) is described: LongCat-Flash's layers after its hashed
  n-gram embedding, a new part of the embedding kind. For each order of 2 up to `emb_neighbor_num` there are `emb_split_num` tables, table i of
  `ngram_vocab_size_ratio` times the vocabulary plus 2 i + 1 rows, each row a part of the hidden width with a projection of its own; a token reads
  one row of each table from itself and the tokens before it (the sum of the tokens times powers of the vocabulary, mod the table's rows), the walk
  back ending before an earlier end token, and the embedding is the mean of the word row and the projected rows. The release's 12 tables (about
  63 GB) are held on the host by the description. Every tensor of the release is read but its draft layer's, and every shape is the checkpoint's.
  The CPU reference computes it, and a small model of it has a reference fixture (`longcat-lite`).
- The executor runs it at penguin (`glyd run`, `glyd serve`, on one GPU or its layers cut over several): the lowering of the latent attention on plain
  residuals begins the first layer with the embedding's own operations, before the first norm. The host gathers each pass's rows of the tables (the
  reference's hash, the sum mod a table's rows, from the pass's tokens and the sequence's last tokens, a state on the GPU), the GPU multiplies each
  table's row by its projection and adds it to the token's row, each add rounded to bf16, and scales the sum by 1 over the terms: operations the
  executor had, in a prompt's pass, a step of several sequences' rows and a step's graph alike. The tables are never on the GPU (a placement that
  asks for them there is refused in words: the kernels' hash is the n-gram blocks'), and the planner counts them in the computer's memory. Orders up
  to 9 (the release's is 4, the small model's 5).
- A GPU ran it (an RTX 4080 SUPER, the small model): `kindcheck` holds the embedding to the CPU reference (the embedding into the first block, 1.2e-2 of
  the reference's largest value under a bound of 2e-2) with every block of its layers; `logitscheck` holds its logits to the reference's fixture (KL
  mean 2.1e-6, max 3.8e-6); `usercheck` at four sequences gives each reply as alone, logit for logit, graphs on or off. The release itself has not
  been run: its tables take about 63 GB of the computer's memory, and no machine here held it.
- Where its readers differ: a token that is the end token reads its own n-grams in SGLang's kernel and unsloth's reader, which the description
  follows, and row 0 of every table in vLLM's kernel; mlx-lm's reader does not end the walk at an end token at all.
- LongCat-Flash-Lite-Sparse (`LongcatCausalLM`) is refused by name, by what it adds to Flash-Lite: an indexer on each layer's first attention that
  none of its readers computes (they load its tensors and attend to every key), and its own names for the n-gram keys and tensors (`oe_*`).
