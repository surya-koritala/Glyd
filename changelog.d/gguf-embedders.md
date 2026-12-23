- GGUF files of Nemotron 3.5 Embed (architecture `mistral3`, `attention.causal` false) are read and served on the embedding routes. The file holds none of
  the release's prompts: put `query: ` or `passage: ` before the text yourself.
- GGUF files of ModernBERT models (`modern-bert`) are read, embedding models and rerankers, with mmBERT's tokenizer (`mmbert`).
