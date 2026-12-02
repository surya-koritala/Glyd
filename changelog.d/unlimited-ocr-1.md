- Unlimited OCR (`unlimited_ocr`) is described, its text model alone, and joins the described layers: `glyd fit` and `run` take it by the dense
  loader. Its layers are plain multi-head attention with the rotary over the whole head, a dense MLP in the first layer and softmax-routed experts
  beside shared ones in the others. Its vision encoders (SAM and CLIP), its projector and the two vectors an image's rows and views end with are left
  by name: it reads no images, and a prompt with one is refused.
- A new option of the attention kind, a window that keeps the prompt (the family's reference sliding window): a token of the prompt attends to every
  token before it, and a token the model writes attends to the whole prompt and to its last positions, its own among them; the keys between are
  masked. The CPU reference computes it from the sequence's prompt length. On the executor it is the attention over the whole context reading a mask a
  row, which a small kernel writes from the row's position, its sequence's prompt length and the window; the scheduler tells the step each
  sequence's prompt length as it takes a slot (the whole prompt, also where its log-probabilities are read a step each). Such a model's passes run
  eager, with no captured graph, its keys and values in bf16 rings, on one GPU with no draft model; any other lowering refuses the option by name.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck`. No GPU has run the family,
  its new kernel or its case: what has run is the Mac's tests and the CPU reference.
- A repo that holds its checkpoint twice at its top (`model.safetensors` beside the numbered shards their index names, as this release does) is read
  once: the shards are read and the other copy is left, in a download too.
