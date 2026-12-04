- Unlimited OCR (`unlimited_ocr`) is described, its text model alone, and joins the described layers: `glyd fit`, `run` and `serve` take it by the
  dense loader. Its layers are plain multi-head attention with the rotary over the whole head, a dense MLP in the first layer and softmax-routed experts
  beside shared ones in the others. Its vision encoders (SAM and CLIP), its projector and the two vectors an image's rows and views end with are left
  by name: it reads no images, and a prompt with one is refused.
- A new option of the attention kind, a window that keeps the prompt (the family's reference sliding window): a token of the prompt attends to every
  token before it, and a token the model writes attends to the whole prompt and to its last positions, its own among them; the keys between are
  masked. The CPU reference computes it from the sequence's prompt length. On the executor it is the attention over the whole context reading a mask a
  row, which a small kernel writes from the row's position, its sequence's prompt length and the window; the scheduler tells the step each
  sequence's prompt length as it takes a slot (the whole prompt, also where its log-probabilities are read a step each). Such a model's passes run
  eager, with no captured graph, its keys and values in bf16 rings, on one GPU with no draft model; any other lowering refuses the option by name.
- A model whose attention's window keeps the prompt, either release of the family, keeps no finished sequence in its slot and finds no start in
  its cache: each request runs its prompt whole. A token the model wrote read the prompt and its last positions alone, which is not what the same
  token reads as part of a later request's prompt, so a conversation's next turn that went on from the first turn's keys and values would not
  give the reply the same prompt gives alone. `keepcheck` says so for such a case.
- A small random model of the layout is a case of the logits checks (recorded on the CPU reference) and of `kindcheck` (`unlimited-ocr`). On a
  GPU it passes both and is served at penguin through `serve` (CI's GPU job); the first release itself has not been loaded on a GPU.
- A repo that holds its checkpoint twice at its top (`model.safetensors` beside the numbered shards their index names, as this release does) is read
  once: the shards are read and the other copy is left, in a download too.
