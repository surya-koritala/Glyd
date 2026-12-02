- Inkling 2 (`inkling2`: Inkling-2-Small) is described from its config and its recorded header, every tensor read at its shape but the vision
  tower and the draft layers, left by name. Its layers are Inkling's (relative-position logits, a log-scaled temperature on the full layers, short
  convolutions with their residual), with parts of their own, each a new option of a layer kind and computed by the CPU reference:
  - queries, keys and relative states clipped to an L2 length after a learned scale (`Attn::clip`); the values normed with no weight;
  - the convolutions' sums divided by sqrt(taps + 1) (`ConvRes::scaled`), and on the full layers the keys' and values' convolutions dynamic: each
    token's own taps, a product of its input, beside the static ones, divided by sqrt(2 taps + 1) (`Attn::kv_dyn`);
  - an attention sink of each token's own product (`Attn::token_sinks`) and an output gate, the sigmoid of a product of the input;
  - on the full layers, the queries', keys' and values' inputs three mixes of the residual, each normed by its own weight (`Attn::kv_in`);
  - residuals mixed by attention over groups of six layers (`DepthMixP::normed`, the block attention residuals): every block reads the normed sources'
    mix by a learned query of its own, and the final norm the mix by the model's (`Collapse::NormedMix`);
  - experts of the soft-capped SwiGLU (the situ activation), chosen by sigmoid scores and a choice bias; the logits capped at 30.
- On the executor, Inkling 2 is a lowering of its own (`dynamic::inkling2`, in the Ling row: penguin on the dynamic route), every expert on the GPU:
  the depth mix kernel takes the normed form (`depth_mix`'s `normed`), the short convolution kernel a divisor (`sc_res`), new kernels run the dynamic
  convolutions (`sc_dyn`, `sc_dyn_rows`) and the L2 clips (`head_clip`), the attention's warp and parts kernels read a sink a row (`AttnArgs::sink_rs`),
  and a full layer's three products are laid out in the projection's rows by copies (`Op::Cols`). On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
- The release's FP8 experts (a byte's power-of-two scale a run of 32 of a row) are described with their scales; no loader reads them in their stacks of
  interleaved gate and up rows yet, so `glyd fit` plans none and says so by name.
- Inkling 2 Mini (`inkling2_loop`) is refused by name: its looped layers start each pass again from the residual the run was entered with and take a
  message from the previous pass through a gate of rank 64, a form no layer kind holds yet.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`.
