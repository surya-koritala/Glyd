- On a Mac, `glyd doctor` and `glyd fit` name the Apple GPU as Metal reports it: its unified memory and its working-set limit (the
  memory Metal recommends a program keep on the GPU, and how to raise it). `fit MODEL` marks the Metal backend as planned; models
  still run on the CPU backend.
