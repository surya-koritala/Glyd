- `--reasoning-budget-message TEXT` (llama.cpp's flag): where a budget ends a reply's thinking, TEXT's tokens are put in before the closing mark and the
  model goes on from them. None unless set; it has its `GLYD_` variable and config key, and `glyd service` passes it to each model.
