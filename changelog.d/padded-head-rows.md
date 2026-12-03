- Inkling and Inkling 2: the head's rows past `unpadded_vocab_size` (966 of the releases' 201,024) are padding that the family's other readers drop,
  and were entries a reply could sample. They are now never written: their logits are held at a value whose probability is 0, in the CPU reference
  and on the GPU alike, so no sampler picks one and none shows among the log-probabilities. A description says the range (`Head::masked`); a size of
  0 or past the vocabulary is refused. The two small models have a padded head, and their reference fixtures are recorded anew; no GPU has run the
  fill yet (CI's GPU job does).
