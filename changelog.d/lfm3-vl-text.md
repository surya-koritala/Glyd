- LFM3-VL's release (`lfm3_vl`, LiquidAI/LFM3-VL-2B) runs as its text model alone, a family of the described layers: the LFM layout under the
  wrapper's names (`model.language_model.`), at penguin, kestrel, linnet and wren. The vision tower and its projector are left by name, and an
  image is refused, as for any model with no tower loaded.
- A small random model of the layout under the wrapper's names is a case of the logits checks (`lfm3-vl`) and of kindcheck. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
