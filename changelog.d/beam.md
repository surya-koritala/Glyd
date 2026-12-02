- A Beam release is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren on one GPU, its
  experts in the computer's memory where the GPU does not hold them. Sliding layers turn with the rotary and full layers run with no positions, their
  queries scaled by position; the attention's output is gated a channel with a bias a head; each part sits between two norms and is added by a
  residual of two factors of its depth; its experts are chosen inside the best groups, with no shared expert, and its head is soft-capped. Its
  routers, fp32 as released, are held as bf16. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- A block's residual can keep the residual times one constant and add the block's output times another, each block its own pair (Beam's
  depth-scaled residual), on the GPU by the gated residual's operation.
- An attention's queries can be scaled by their position, (1 + (position + 1) / base)^power, and its output gate can add a bias a head (two new
  arguments of the attention's preparation kernel and one of its gate).
- `glyd fit` sizes a Beam release from its description, 1,002.5 GB of bf16: 677.8 GB at penguin, 411.2 GB at kestrel, 348.7 GB at linnet and 286.3 GB
  at wren. It plans kestrel on a machine of H100s with 1,800 GiB of memory, its experts in the computer's memory.
- A small random model of the layout is a case of the logits checks and of `kindcheck`, held to the CPU reference on its routers' choices. No GPU has
  run it yet.
