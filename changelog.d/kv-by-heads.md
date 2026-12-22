- A model with every layer across several GPUs splits its attention by heads where the heads share out among them: each GPU computes its own heads and holds
  their keys and values alone, so the KV cache is shared out as the weights are, and more users or a longer context fit. The replies are what they were. (#195)
