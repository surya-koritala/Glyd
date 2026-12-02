- A LongCat-Flash release (`LongcatFlashForCausalLM`, whose config names no model type) is a family of its own: `glyd fit` and `run` take it at
  penguin on the dynamic route, on one GPU or with its layers cut over several, every expert of a stage on its GPU. Each of its layers is two latent
  attentions and two MLPs, then the shortcut-connected experts, which read the normed input of the layer's first MLP and add their output after its
  second. Its experts include ones that are the identity (a chosen one adds its weight times the input), chosen with the routed ones by one softmax
  of the router's fp32 logits plus a choice bias, unnormalized, times 6; its latent attentions scale their normed latents. Its norms are the release's
  (the normed value rounded to bf16, then times the weight) and its logits bf16. Its draft layer is not read.
- On the GPU, the identity experts are routed nowhere by the experts' products and their weights times the input join the routed experts' sum, one
  rounding in all (one kernel takes two more arguments, `moe_sum_host`). The shortcut's input is a slot of its own, which the first MLP's norm writes
  and the experts read. The latents' scales multiply their norms' weights at load: exact for the release's query latent's factor of 2, one more
  rounding of each weight for its key-value latent's factor of sqrt(12).
- `glyd fit` sizes LongCat-Flash-Chat from its files' headers, 1,121.3 GB of bf16 (560.7B parameters, 32.2B a token): penguin needs about 752.7 GiB of
  GPU memory, which no machine of the presets has, and the expert cache does not hold identity experts yet, so no expert is kept in the computer's
  memory and no plan is made.
- LongCat-Flash-Lite and LongCat-Flash-Lite-Sparse are refused by name: their hashed n-gram embedding, averaged with the word embedding, has no
  kind yet.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
