- dots3.note (`dots3_note`: dots3-note-prev) is in the GLM-5.3 row by its text model: `glyd fit` and `run` take it at penguin on the dynamic
  route. Its layers are the latent attention of two sorts: over the whole context through GLM-5's indexer, or sliding over a window of 513 with
  latents of 1,024, each sort with its own rotary base; both latents are scaled after their norms, the shared key part is RMS-normed before its
  rotary, and each head's output is gated by a value of its own. The first layer's feed-forward is a dense MLP, the others 256 sigmoid-routed experts
  beside a shared one. Its vision and audio encoders and its draft layer are left by name.
- The latent attention's kernel attends over latents of up to 1,024 (512 before), and a model's latent attentions may each turn by a rotary table of
  their own.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- Granite Switch (`granite_switch`) is refused by name: its control-token LoRA switch (activated-LoRA adapters chosen a token by its latest control
  token) has no layer kind yet.
