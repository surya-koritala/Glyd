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
- On the executor, Inkling 2 is a lowering of its own (`dynamic::inkling2`, in the Ling row: penguin on the dynamic route):
  the depth mix kernel takes the normed form (`depth_mix`'s `normed`), the short convolution kernel a divisor (`sc_res`), new kernels run the dynamic
  convolutions (`sc_dyn`, `sc_dyn_rows`) and the L2 clips (`head_clip`), the attention's warp and parts kernels read a sink a row (`AttnArgs::sink_rs`),
  and a full layer's three products are laid out in the projection's rows by copies (`Op::Cols`).
- Inkling 2's release (Inkling-2-Small-MXFP8) loads at penguin: its routed experts, FP8 (E4M3) in stacks whose gate and up rows are interleaved,
  with a byte's power-of-two scale a run of 32 values of a row, are decoded to bf16 an expert at a time as they are read (each weight the release's
  own value), their halves put back, then held as bf16 experts are. `glyd fit` sizes such stacks as the bf16 they decode to, their scales on no
  GPU: on a machine of H100s it plans the release over seven of them with 214 places of its 384 experts a layer. Checked on the host only, against
  the bf16 form of the same small model: no GPU has loaded this release.
- Inkling 2 Mini (`inkling2_loop`) runs its looped layers. Its middle layers run three times: each later pass starts again from the residual and
  the groups of layers the run was entered with, and every query, key, value and feed-forward input of its layers takes a message from the pass
  before (a mix, by a learned query, of the groups that pass closed and the residual it left) through a gate. The description, the CPU reference
  and the executor run it at penguin, one GPU, every expert on it; a looped model cut over GPUs or with its experts in the expert cache is refused
  in words. The release itself is refused, by its stored form: its experts are stored by modelopt (NVFP4 on twenty layers, with an fp32 factor an
  expert that no operation of the experts applies yet, and MXFP8 on four), which no loader reads; a bf16 copy of it runs.
- Small random models of both layouts are cases of the logits checks (recorded on the CPU reference) and of `kindcheck` (`inkling2`,
  `inkling2-mini`). On a GPU both pass them (CI's GPU job), and an RTX 4080 SUPER ran Mini's small model with four users at once and a conversation
  kept and gone on with. No release of either has been loaded on a GPU.
