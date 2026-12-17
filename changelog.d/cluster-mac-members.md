- `glyd cluster up` and `join` on a Mac report its Apple GPU as the engine's Metal backend sees it (its name, its memory shared with the
  computer, Metal's working-set limit, and what a stage may take now within it) instead of asking `nvidia-smi`, and the planner is given
  them as Apple GPUs. A cluster that mixes Macs and NVIDIA machines is refused in words before anything starts (their stages hand each
  other the model's activations in different forms); start it with machines of one kind. A machine whose
  code names one kind of GPU while its engine describes stages on the other is refused by name.
