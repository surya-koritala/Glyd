- Unlimited OCR's second release (`unlimited-ocr`) is described, its text model alone: the first release's layers, each attention DASH sparse
  attention. `glyd run` and `glyd fit` still refuse it, now by the one part the executor lacks, in DASH's name: the CPU reference computes the
  model, and no GPU path runs it yet. Its vision encoders, its projector and the two vectors are left by name, as the first release's are, and with
  them the tensors of an earlier indexer that the family's readers drop beside the router.
- A new form of the indexer kind, DASH's router (`IndexForm::Dash`), written from the family's two readers: a query and a key a token from products of
  their own, normed by one plus a weight and turned by the attention's rotary; a block's summary the mean of its keys weighed by a learned vector; of
  the remote blocks' scores the 16 best take a 1.5-entmax prior, the best of those are read, each key with a bias of its block's log prior, in one
  softmax with the keys of the local window. The window that keeps the prompt is the local one: a token the model writes is read through its window
  alone, and only the prompt's keys are remote (one reader's default, which the release's own window keys say; the other reads written keys remotely
  too). Where the two readers default a setting differently the config must say it, and the entmax is over the 16 best blocks as one reader fixes it
  (the other takes it over every candidate: the same priors while no more than 16 blocks take part).
- Only a prompt of text is computed: every token is then in page 0, its position the sequence's, and the rotary's page pairs do not turn. That is
  what one of the family's readers computes for such a prompt, with a warning that it is not the training's layout; the other refuses it. The page
  coordinates of a prompt with images come with the vision towers; an image is refused until then.
- The CPU reference computes all of it and is held by tests written by hand (the entmax, a block's summary, a row's keys and biases, the rotary, the
  attention against its parts). A small random model of the layout is a case of the logits checks, its fixture the CPU reference's: `logitscheck`
  skips its levels (no engine yet) and `kindcheck` does not run it, each said by name. No GPU has run the family.
