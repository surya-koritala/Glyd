- Ergo (`ergo`, ErgoForCausalLM) is a family of the described layers: its layers are described from its config and run on the executor at penguin,
  on one GPU. Each layer is an attention, then a feed-forward, each between two norms and added by a gate a channel: the residual times
  sqrt(1 - b^2) plus the normed output times b, b the sigmoid of the block's own parameter. Its attention takes q, k and v as rows of one stored
  matrix; three layers in four see a window of 512 positions with the rotary in interleaved pairs, the fourth the whole context with no positions.
  Its first layer's MLP is dense (relu(x)^2, no gate); the others hold 256 experts of that MLP, 8 a token by sigmoid scores and a choice bias,
  times 2 sqrt(2), each expert's output normed by its own weight before it is weighed, beside a shared expert normed so.
- A description can name a matrix, or a stack of experts' matrices, stored transposed (Ergo's router, shared expert and experts are stored
  [in, out]): the CPU reference and the loader turn each as they read it. An fp32 matrix (Ergo's embedding) and fp32 norm weights are held as bf16.
- On the GPU, each pair's row of the experts' second product is normed by its expert's own weight, weighed and summed in fp32 by one new kernel
  (`moe_out_norm_sum`, rows up to 8,192 wide); the shared expert is the lowering's own products and norm, added to the sum.
- `glyd fit` sizes Ergo-bf16 from its files' headers, 2,211.4 GB of bf16: penguin needs about 1,393.1 GiB of GPU memory, which no machine of the
  presets has on one GPU, so no plan is made. Its lossy levels are refused by name: the packer does not write experts stacked in one tensor a layer
  yet. The MXFP8 release is refused at every level by name: its experts are FP8 stacked a layer, which no loader reads yet.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
