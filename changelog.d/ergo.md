- Ergo (`ergo`, ErgoForCausalLM) is a family of the described layers: `glyd fit`, `run` and `serve` take it at penguin, kestrel, linnet and wren, on
  one GPU. Each layer is an attention, then a feed-forward, each between two norms and added by a gate a channel: the residual times
  sqrt(1 - b^2) plus the normed output times b, b the sigmoid of the block's own parameter. Its attention takes q, k and v as rows of one stored
  matrix; three layers in four see a window of 512 positions with the rotary in interleaved pairs, the fourth the whole context with no positions.
  Its first layer's MLP is dense (relu(x)^2, no gate); the others hold 256 experts of that MLP, 8 a token by sigmoid scores and a choice bias,
  times 2 sqrt(2), each expert's output normed by its own weight before it is weighed, beside a shared expert normed so.
- A description can name a matrix, or a stack of experts' matrices, stored transposed (Ergo's router, shared expert and experts are stored
  [in, out]): the CPU reference and the loader turn each as they read it. An fp32 matrix (Ergo's embedding) and fp32 norm weights are held as bf16.
- Ergo's router is computed as the model's own code and the engines that serve it compute it: its matrix, stored in fp32, is rounded to bf16 before
  the product (accumulated in fp32), and each chosen expert's weight is rounded to bf16 after the scale, in the CPU reference and on the GPU alike
  (the selection kernel's new `MOE_WBF16` flag).
- On the GPU, each pair's row of the experts' second product is normed by its expert's own weight, weighed and summed in fp32 by one new kernel
  (`moe_out_norm_sum`, rows up to 8,192 wide); the shared expert is the lowering's own products and norm, added to the sum.
- Its three releases are read, each at the row's levels. Ergo-bf16 is read as stored. The MXFP8 release (Amazon-FMR/Ergo-mxfp8) holds its routed
  experts in FP8 (E4M3) stacked a layer [experts, out, in] with a byte's power-of-two scale a run of 32 values of a row; the MXFP4 release
  (Amazon-FMR/Ergo) holds them as FP4 (E2M1) codes two a byte ([experts, out, in / 2], a row's even column in its byte's low four bits) with the same
  scales. Both are decoded to bf16 an expert at a time as the loader and the packer read them, each weight the release's own value (the code's
  value times 2^(scale - 127), exact in bf16), then held as the bf16 release's experts are; their lossy saves read each expert's codes by their
  scales. The lossy levels are saves of the experts a pack an expert (the entry on stacked experts).
- Ergo's DSpark draft model (Amazon-FMR/Ergo-dspark, `DSparkDraftModel`) is refused by name, as a drafter released apart from the model it drafts
  for, which holds no embedding and no head of its own.
- `glyd fit` sizes Ergo-bf16 from its files' headers, 2,211.4 GB of bf16: penguin needs about 1,393.1 GiB of GPU memory, and `fit` plans it on no
  preset machine at any level (the row runs on one GPU). The MXFP8 and MXFP4 releases are sized as the bf16 they decode to.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference), of `levelcheck` at kestrel, linnet and wren
  and of `kindcheck`; on a GPU it passes them (CI's GPU job). The stored forms were checked on the same small model written again with its experts
  stored that way: MXFP8 on the host only, against the bf16 form; MXFP4 on the host (every expert's weights, packs and lossy saves the bf16 form's
  to the byte) and on an RTX 4080 SUPER, where `glyd serve` of both forms at penguin, kestrel, linnet and wren gave the same 16 tokens and top-5
  log-probabilities. The MXFP4 release's tensor names, types and shapes are those its header gave. No release of Ergo has been loaded on a GPU, and
  the CPU reference does not read stacks of codes.
