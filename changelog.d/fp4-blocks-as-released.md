- A development build with kernels for `120f`, set to `GLYD_ENGINE_FP4=blocks`, keeps the matrices of an NVFP4 or MXFP4 release as released on a consumer
  Blackwell GPU and rounds each product's input to FP4, where the release's own config asks for it. It has not run on such a GPU yet, so releases decode those
  matrices to 16 bits as before.
