- An LFM model saved by `glyd-engine pack` at kestrel, linnet or wren now loads: its attention layers' gate matrix, which the save keeps in bf16 beside
  the packed q, k and v, is packed at load and joined to them, as the engine stacks the four. Before, loading such a save failed (q's pack read as the
  attention's whole product). Models run from the Hub were not affected. Every family on the dense engine is now checked to load from its save as from
  its source, matrix for matrix.
