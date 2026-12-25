- The logits a reply's tokens are chosen from are fp32, no longer rounded to 16 bits. On large logits 16 bits gave many tokens the same value, and where
  the two likeliest were among them the lower token number decided. A greedy reply may now go another way than it did at such a place, and a reply's
  log-probabilities are nearer to those of the released weights. This holds at every level, for drafting heads too, and for sampled tokens as for greedy
  ones. A range worker's `logits: true` answers in 16 bits as before; `logits: "f32"` gives the floats.
