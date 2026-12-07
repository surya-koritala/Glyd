- Qwen4 runs (`Qwen/Qwen4-35B-A3B`, `qwen4_moe`): the release of the Qwen 4 preview's layers (Gated DeltaNet, the sparse attention's indexer, four
  residual streams, the hashed n-gram embedding, 256 experts) at its own counts. Penguin needs about 63 GiB of GPU memory; on a 16 GB card
  `glyd fit` plans kestrel, the experts in the computer's memory (about 24 GiB) and a cache of them on the GPU, the n-gram table (39 GiB) read
  from the release's files where it lies. Its prompts are tokenized as the release's own tokenizer does it: each part of the conversation on its
  own, so that `<think>` written by a user stays text and the token ids are the release's (its README's example, id for id). Its FP8 release is
  refused by name: its n-gram table has one scale for the whole table, which no table reader takes yet.
