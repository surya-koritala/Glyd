- Granite Vision reads images. Its vision tower and projectors were left by name and the model answered text alone; an image part of a request
  is now read (asked here on the OpenAI chat API alone), one image or several, in the first turn or a later one.
  - An image is read as the release's processor reads it: a base tile and a grid of tiles of 384 pixels, so a large or a long picture keeps its
    detail. An image is up to 1,704 tokens of the prompt; `--image-pixels` does not apply to this model.
  - A message with an image reaches the model's chat template as a list of parts, as the release's processor gives it one. A message given as
    a plain string is written as transformers writes it, which for this template is after eight spaces: vLLM writes it without them, so the two
    are different prompts by a token.
  - `glyd fit` no longer counts a vision tower's tensors as weights on the GPU for this model and LFM3-VL: they are read for each image and
    held between images by no GPU.
  - On an RTX 4080 SUPER the release of 2026-10-14 answers image requests at penguin and at kestrel. With the repetition penalty off, its
    tokens at penguin are vLLM 0.30.0's on the same images and prompts, whose token ids are the same: the whole answer on six of seven
    prompts and 82 of 96 tokens on the seventh (two images). The pixel tensor is transformers' processor's to the bit for six images.
    Record: `benchmarks/gpu/vision-granite-2026-12-05`.
  - Not done: images where the model is split across GPUs (it is then served for text), and video.
