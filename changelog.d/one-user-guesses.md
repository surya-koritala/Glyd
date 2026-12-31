- `glyd serve MODEL --users 1` guesses ahead by the reply's own text for models with short-convolution layers and no experts, LFM3 among them, as it did for several users. The plan keeps room for the
  model's states after each guess, beside the whole context. Before, the start said "Not drafted: this model cannot take a wrong guess back".
