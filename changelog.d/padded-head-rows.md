- Inkling and Inkling 2: the head's rows past `unpadded_vocab_size` (966 of the releases' 201,024) are padding that the family's other readers drop,
  and were entries a reply could sample. They are now never written: their logits are held at a value whose probability is 0, in the CPU reference
  and on the GPU alike, so no sampler picks one and none shows among the log-probabilities. A description says the range (`Head::masked`); a size of
  0 or past the vocabulary is refused. The two small models have a padded head, and their reference fixtures are recorded anew; no GPU has run the
  fill yet (CI's GPU job does).
- Inkling 2 Mini's head is padded the same way and masked the same way (its builder is Inkling 2's). Its small model's reference fixture is recorded
  anew with the mask, and on a draw that says more: its head at 0.4375 of a head's size and its message gates' matrices at a third of a matrix's,
  so that 6 of its 14 rows have a best token with a clear lead (one had) while its noise floor stays within a tenth of the bound.
- A looped model that another layout is given is refused by its loop before its masked head is named.
