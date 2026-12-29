- GGUF repos that name their files `UD-Q4_K_XL`, `GSQ-RCO-Q3_K` and the like run by those names (`glyd run ORG/NAME-GGUF:UD-Q4_K_XL`), a repo that keeps
  Qwen 4's n-gram table once for all its files is read whole, a draft head beside a model is no longer taken for the model, and `glyd fit` plans Muse Glimmer's
  GGUF files before they are downloaded.
