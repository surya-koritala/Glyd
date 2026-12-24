- Models of the Qwen 4 family write replies faster: around each block, the update of the model's four residual streams and the norm that follows it are one piece of work on the GPU in place of two, and so are the weights of the block's output and the
  mix of the streams. Every value they compute is the same to the bit.
