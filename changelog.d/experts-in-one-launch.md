- Mixture-of-experts models at the wren level read a prompt and write replies faster on GeForce Ada GPUs, the L4 and the L40S: a layer's experts, both matrices and their sum, are now one piece of work on the GPU in place of three, with no gap
  between them. Every value the experts compute is the same to the bit.
