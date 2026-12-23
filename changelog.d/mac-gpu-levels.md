- A Mac's GPU runs kestrel, linnet and wren, not penguin alone: `glyd run MODEL:kestrel`, `glyd serve` and `glyd fit` take the dense models and the
  plain mixtures of experts of the Metal backend at every one of the four levels, from the model's packs as they are, with several users in one pass
  and conversations kept between turns. Before, a lossy level went to the CPU backend, which holds the weights decoded: Granite 4.2 3B at kestrel now
  takes 2.8 GiB where it took 6.8. `glyd fit` names the Mac's GPU as the place of each level it runs there.
- A mixture of experts whose release keeps a layer's experts as a tensor each, or stacked in one, runs on a Mac's GPU from the release's own weights
  at penguin.
- The Mac's GPU backend is made faster: the products of the four levels and attention have kernels of their own for a token and for a prompt, the next
  step is launched before the one before it is read back (#1275), and a server reads a new prompt in the same pass as the replies being written.
