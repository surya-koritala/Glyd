- DeepSeek-V4.1's tool calls are read: its release's chat template writes DSML as `<｜DSML｜ calls>` (a space, and `calls`), which the row written for
  DeepSeek-V4 did not read. Found by comparing the row derived from each family's template with the written one, now done for every template the
  tests hold.
