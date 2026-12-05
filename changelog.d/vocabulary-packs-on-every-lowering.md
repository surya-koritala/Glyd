- A release whose vocabulary is not a multiple of 64 loads on every family's layers, not the Qwen3.5 layout alone. The library packs a
  matrix whose rows are a multiple of 64; an embedding of other rows was held as saved, which no operation reads, and the model stopped as it
  started: "the embedding is not packed". Every lowering now pads the embedding and the head with zero rows to the next 64, the logits are that
  wide, and the entries past the vocabulary are masked, so none is ever a token: the plain dense layers (Aion 1.0's 200,029, Granite Docling's
  133,800, Domyn Edge's 115,272, Granite Speech's 100,353) and each other family's, whose releases today all have vocabularies that pack. The
  Qwen3.5 layout with experts (MiniCPM-V 4.7 35B's 248,144) was already padded with the dense layout: its lowering is the same one, now held by
  a test with experts, tied and with a head of its own. A head that already masks entries up to its last keeps them masked; one whose
  masked entries end before such a vocabulary's last is refused in words (no release has one).
  - On an RTX 4080 SUPER: Aion-1.0-Instruct-2.3B (2026-11-18; a tied head) stopped at "the embedding is not packed" before, and now serves at
    penguin, kestrel, linnet and wren at 8,192 tokens of context (186, 277, 311 and 356 tokens a second on short prompts), two fresh starts the same
    token for token and log-probability for log-probability on eight prompts' first eight tokens (a third session, whose long prompt was already
    in the cache, made the same tokens with other log-probabilities on that prompt, as the Granite Swash record found), its three short chats ended at the turn's end, no token past its
    vocabulary listed; the layer check on its own tensors along 800 real tokens passes (attention 1.08e-2 of 2e-2, the head 3.0e-3 of 1e-2).
    granite-docling-v2-500m (2026-07-24) stopped the same way and now serves at penguin. Small random models with 34 rows cut off their vocabulary
    stopped the same way and now serve and pass the layer check: the dense layers with a head of its own, GLM-5.3-Flash and Kimi-K3; Nemotron-H's
    passes the layer check (it has no tokenizer to serve with); the Qwen3.5 layout's with experts served before and after and passes it.
  - Not run on a GPU: the other families' lowerings with such a vocabulary (held by a test that lowers every fixture's config with one), a release
    with experts and such a vocabulary (MiniCPM-V 4.7 35B does not fit the card), a head of its own on a release (Granite Speech 5.0's is published
    in a form the downloader refuses).
  - Found and not changed: Aion-1.0-Instruct-2.3B with `--users 1 --ctx 4096` is refused at its start in other words ("their pools hold 256 blocks
    of 16 tokens of a group whose one sequence takes 257"); at 8,192 tokens and at the defaults it loads.
