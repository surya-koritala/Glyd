- Mixture-of-experts models at the wren level read a prompt and write replies faster on GeForce Ada GPUs, the L4 and the L40S: a layer's experts, both matrices and their sum, are now one piece of work on the GPU in place of three, with no gap
  between them. On an L40S, Qwen 4 35B with 16 users wrote 8% more and its first token came 13% sooner. Every value a layer computes is the same to the bit.
