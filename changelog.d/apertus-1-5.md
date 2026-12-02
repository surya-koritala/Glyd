- Apertus 1.5's text model is a family of the described layers: `glyd fit`, `run` and `serve` take its layout at penguin, kestrel, linnet and wren on
  one GPU, loaded by the dense loader: attention with its queries and keys normed and the llama3 rotary, and an MLP of no gate whose activation is the
  xIELU, its four numbers each layer's own. Its head holds the text's rows alone, so a prompt of image or audio codes is refused; its image and audio
  tokenizers are not read.
- The xIELU activation runs on the GPU (the experts' kernels' new `moe_xielu`, its numbers read from the model's tensors) and in the CPU reference.
- `glyd fit` sizes Apertus 1.5's 8B layout from its published config, 17.2 GB of bf16: 11.6 GB at penguin, 7.0 GB at kestrel, 6.0 GB at linnet
  and 4.9 GB at wren; penguin on an RTX 4090, an RTX 4080 SUPER, an L4 and an H100. The release's weights are gated on the Hub, so its file
  headers have not been read.
- A small random model of the layout is a case of the logits checks and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
