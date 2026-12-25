- Faster: steps of 17 tokens and more, and prompts of up to a few hundred tokens, of models with experts. An expert's tokens are taken 16 at a time while the experts have few tokens each, which leaves
  room for two blocks of work at once on each of the GPU's processors where groups of 32 or 64 took a processor each. Measured on an L40S and an H100, with and without a gate, in the layouts of four
  to six bits. Replies are the same to the last digit.
