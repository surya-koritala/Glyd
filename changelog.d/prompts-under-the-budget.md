- Faster: the first tokens of a prompt through a sparse attention whose indexer picks what each token reads (Qwen 4's full attention layers). Until a text is
  longer than what the indexer keeps (about 2,050 tokens on Qwen 4 35B) every token reads all of the text before it, whatever would be picked. Those tokens now
  take the prompt attention of other models, which reads the kept text once for many tokens, and their picks are no longer scored; the tokens after them read
  their picks as before. The arithmetic is the reference's in both ways, but the order of its sums differs, so a reply may differ in places from the release before, with `--exact-replies` too.
