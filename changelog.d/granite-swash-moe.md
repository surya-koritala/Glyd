- Granite Swash with experts (`granitemoe_swa`: granite-swash-3b-a600m) is a family of the described layers: `glyd fit` and `run` take it at
  penguin on one GPU. Its layers are the dense Granite Swash's (the embedding, each block's output and the logits scaled, a sink a head, a window of
  128 on the sliding layers), and each feed-forward is a mixture of experts: the router's best 4 of 48 weighed by the softmax over those alone, the
  experts stacked a layer as released, beside a shared MLP added in full.
- A description can name a role as a range of a tensor's rows: the shared MLP's gate and up are the two halves of one stored matrix
  (`shared_mlp.input_linear`), read whole as the shared expert's first product. A description's check holds every tensor so cut to its rows: no row
  read twice, none left out.
- `glyd fit` sizes granite-swash-3b-a600m from its header: penguin 4.1 GB, planned lossless on every preset GPU. Its lossy levels are refused by
  name: the packer does not write experts stacked in one tensor a layer yet.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. On a GPU its small model passes the logits check and `kindcheck` (CI's GPU job); no release of it has been loaded on a GPU.
