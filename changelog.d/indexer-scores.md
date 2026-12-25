- Faster: prompts, and steps of several users, on the models whose sparse attention picks what each token reads by an indexer (Qwen 4, GLM-5.3-Flash, DeepSeek-V4), most of all where the server's
  context is long. The indexer's scores were laid out for every block of tokens the context could hold, however short the text was; they now take the text's own, a prompt's tokens read
  the blocks' keys together, and the best blocks are found in fewer passes over the scores. No reply changes. On Qwen 4 their room takes less of the GPU's memory too, which goes to conversations.
