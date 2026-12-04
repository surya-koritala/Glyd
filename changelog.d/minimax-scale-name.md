- A MiniMax M3 checkpoint whose FP8 scales are named `X.weight_scale`, as newer exports of the format name them, is read: the description named
  `X.weight_scale_inv` alone and such a checkpoint stopped at load on a missing tensor. The tensor and its arithmetic are the same under both names.
