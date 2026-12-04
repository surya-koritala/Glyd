- Unlimited OCR's second release (`unlimited-ocr`) is described, its text model alone: the first release's layers, each attention DASH sparse
  attention. `glyd fit`, `run` and `serve` take it by the dense loader, at penguin, kestrel, linnet and wren, for a prompt of text. Its vision encoders, its projector and the two
  vectors are left by name, as the first release's are, and with them the tensors of an earlier indexer that the family's readers drop beside the
  router.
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
  attention against its parts). A small random model of the layout is a case of the logits checks and of `kindcheck`, its fixture the CPU
  reference's: on its fixed tokens every layer's router leaves remote blocks out and reads others with biases that are not 0, which a host test
  holds.
- On the executor the dense lowering runs the kind (kernels/qwen4x.cu and kernels/attn.cu), rounded where the reference rounds
  (`dash-router-rounding.md`): the router's query and each token's key, normed, held to the clamp and turned by the attention's rotary, the key into a ring; a
  block's summary, made once by the row that closes the block, into another; the pick, which scores the remote blocks, takes the 16 best, gives them
  their entmax priors and reads the best of those, writing a mask of the keys the row reads (its local window's and the read blocks' keys of the
  prompt) and a bias a block; and the attention over the masks, a key behind the window taking its block's bias before the softmax. The rotary is a
  table of its own frequencies: the pairs that turn by position, the page's pair left as it is. The block a prompt ends in is summarised by the
  pick, of its prompt's keys alone, so a summary in the cache does not depend on where a prompt ends and the rings are paged, kept, shared and found
  by name as the keys and values are.
- What does not run it says so in words: every lowering but the dense one; a router that is not one head a head wide, blocks that neither divide a
  page's 16 positions nor are a multiple of them (64 at most), more than 32 blocks under the entmax, a window that is not the local one keeping
  the prompt, sinks, relative logits, a soft-cap or a rotary with a scaling beside it, a model with a vision tower. As with the first release's
  window, the pick is told each sequence's prompt length when a pass is launched: such a model captures no graph, runs on one GPU with no draft
  model, and its keys and values are not held in 12-bit pages. An image is refused: the model reads none.
- The small model on a GPU. An RTX 4080 SUPER ran it: `logitscheck` holds the engine to the reference on the engine's own choices (each of the
  router's choices apart judged by the reference's router on the engine's own router queries and keys: every one the reference's choice there),
  `kindcheck` holds each layer, and `usercheck` four sequences at once, prompts in one pass or one a pass. The same model with blocks of 32
  positions (a summary in its block's last 16 rows, as the release's; one remote block read of two, so no bias there) passes `kindcheck` too, and
  so does a prompt that ends inside a block. A deliberate fault in the pick (the worst blocks taken) and one in the bias (none written) each fail
  both checks. CI's GPU job runs its logits check and `kindcheck` and serves it at penguin through `serve`.
- The release on a GPU. baidu/Unlimited-OCR-2 ran on an RTX 4080 SUPER, prompts of text alone
  (benchmarks/gpu/rtx4080s-real-models-vs-vllm-2026-12-03). `glyd fit` plans it at every level there (penguin 3.7 GiB of weights, 7.8 GiB in all at
  32,768 tokens of context) and at penguin on every preset GPU, over 32,768 positions (30,052 on an 8 GB card). Kestrel, linnet and wren load
  and serve, 27 timed requests and none refused: 433, 452 and 584 tokens a second after a prompt of 213 tokens (wren's reply ended at 58 tokens),
  352, 364 and 377 after 2,250 tokens, and 222, 227 and 232 after 10,124. The three levels part from each other within the first nine tokens on
  every prompt. The layer check on the release's own tensors takes a prompt of at most 64 tokens there, inside the local window, so it reads no
  remote block; it passed in two of its three runs (with 48 random tokens it failed: 4 of the 52 rows of one layer's experts past the bound near
  a tie, more than the check allows). At penguin that record's load failed, a fault fixed since (the entry on penguin of
  releases whose experts are a tensor each). A later record (benchmarks/gpu/rtx4080s-unlimited-ocr-2-2026-12-03, four users of 32,768 tokens
  each) holds the release at penguin and at the three lossy levels: ready at penguin in 12.2 s on the first start with nothing packed, 398 to
  407, 302 to 303 and 202 tokens a second after prompts of 213, 2,250 and 10,124 tokens, the same 64 tokens in every run of a level, and GPU
  memory within 2% under the plan's sum. There the layer check on the release's tensors takes a longer context: with 800 real tokens and 21
  remote blocks, 61 of 61 comparisons within bounds; with 800 random rows, one row of 804 in the second layer's attention was past its bound in
  that record, where a block's score sits at the edge of the entmax's support and the engine rounded the router's products where the CPU
  reference did not; with the router rounded on both sides as the family's reader rounds (the entry on the router's rounding), that run is 61
  of 61, by a later run by hand that no record holds. No reference engine at hand reads
  the release (vLLM 0.30.0 with transformers 5.18.0 ends on its config), so its output is held to nothing outside Glyd.
