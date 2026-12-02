- Command A+ (Cohere2 MoE) runs: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, as a family of the described
  layers, its experts in the computer's memory where the GPU does not hold them. Each layer is a parallel block, one norm then the attention and the
  feed-forward from it; the attention's rotary turns interleaved pairs, on the windowed layers and the dense first ones, and the other full layers have
  no positions; the experts are weighed by the softmax of the chosen logits alone or by their sigmoids, beside a shared expert averaged with them or
  added. A config the family's readers read two ways is refused by name.
- `glyd fit` sizes North-Mini-Code-1.0 from its description, 61.0 GB of bf16: 41.2 GB at penguin, 24.9 GB at kestrel, 21.1 GB at linnet and 17.3 GB at
  wren. It plans penguin on an A100 of 80 GB and an H100, linnet on an RTX 4090 and wren on an L4 with every expert on the GPU, and kestrel on an RTX
  4080 SUPER with its experts in the computer's memory.
- A small random model of the family is a case of the logits checks and of `kindcheck`, with the softmax of the chosen logits and an averaged shared
  expert, held to the CPU reference on its routers' choices. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
