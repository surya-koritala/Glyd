- LFM3-VL reads images. Its vision tower and projector were left by name and the model answered text alone; they are now described, computed by a
  CPU reference and run on the GPU, and an image part of a request is read as for the engine's first tower (asked here on the OpenAI chat API alone).
  - The tower is described as stages (`TowerDesc`): how an image is cut into patches, the patch stage (a product and an RMS norm), layers of a
    gated depthwise convolution over the grid of patches or of attention under a 2-D axial rotary, each with a gated MLP, the projector (a
    LayerNorm, a block of patches as one row, two products with a GELU between) and the splice of its rows into the text at their places in the
    sequence. The description is lowered to steps the executor runs (`tower::lower`, `kernels/tower.cu`); a tower the kernels do not take is
    refused in words and the model is served for text.
  - The image processor's settings are read from `processor_config.json` where a release has no `preprocessor_config.json`, and an image part is
    written into the prompt as the model's own template writes one.
  - A save of the model keeps the tower's tensors as they are; a lossy level is lossy in the text model alone.
  - `glyd-engine towercheck MODEL IMAGE...` (development) holds each stage to the reference on the engine's own input.
  - On an RTX 4080 SUPER the release of 2026-10-19 answers image requests at penguin and at kestrel. With the repetition penalty off in both
    engines its tokens at penguin are llama.cpp's on the same image and prompt for 160 of 160 and 138 of 160 tokens (a prompt of text alone:
    160 of 160), and for a whole answer of 104 tokens on a larger picture; the prompts' token ids are the same, and the pixel tensor is
    transformers' processor's to the bit for four images. Record: `benchmarks/gpu/vision-lfm3-vl-2026-12-05`.
  - Not done: video, and a default of `--image-pixels` that is lower than the release's processor's own top bound, which makes an image over
    1,048,576 pixels fewer tokens than another engine reads it as.
