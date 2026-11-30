- A layer may be a parallel block, as Cohere's are: attention and the feed-forward both read one normed input, and both outputs are added to the residual
  in one step. The CPU reference computes it, and the executor runs it in the families whose description is the whole of them: one norm a layer, the
  attention and the feed-forward from it, then the residual plus the attention's output plus the feed-forward's, summed in that order as the release's
  readers sum them, on the operations the engine had. Another route's model with such a block is refused by name.
