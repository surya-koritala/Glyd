- Encoder models of ModernBERT's class are served: embeddings on `/v1/embeddings`, `/api/embed` and the other embedding routes, and rerankers on `/v1/rerank`
  and `/v1/score`. Every token reads every other, within a window on both sides in the sliding layers.
- A reranker whose score head is in its checkpoint (`*ForSequenceClassification`, with no sentence-transformers modules) is read, and one whose pairs are its
  tokenizer's two texts.
- An embedding model or a reranker published in float16 or 32-bit floats is run: its matrices are rounded to bf16 as they are read, and the start says so.
- A truncation saved in a release's `tokenizer.json` no longer cuts an input without saying so: a text is read whole up to the model's own length, and a longer
  one is refused or, where the request asks for it, cut.
- An embedding model's or a reranker's start no longer times a text reply or readies drafting for one.
