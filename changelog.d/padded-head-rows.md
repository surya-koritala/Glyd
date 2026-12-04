- Inkling and Inkling 2: the head's rows past `unpadded_vocab_size` (966 of the releases' 201,024) are padding that the family's other readers
  drop. They are never written: their logits are held at a value whose probability is 0, in the CPU reference and on the GPU alike, so no sampler
  picks one and none shows among the log-probabilities. A description says the range (`Head::masked`); a size of 0 or past the vocabulary is
  refused. Inkling 2 Mini's head is padded the same way and masked the same way. The small models have a padded head, and on a GPU they pass the
  logits check with it (CI's GPU job).
- A looped model that another layout is given is refused by its loop before its masked head is named.
