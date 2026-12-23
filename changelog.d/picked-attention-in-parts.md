- Faster: the decode steps of a sparse attention whose indexer picks the tokens (Qwen 4's full attention layers). Each
  user's picked tokens are read in parts that run beside each other on the GPU, as every other attention kind already
  reads its keys, where one block walked them 32 at a time and left most of the GPU idle.
