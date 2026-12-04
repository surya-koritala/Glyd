- Granite's dense layout (Granite 4.2, and Granite Speech's, Granite Docling's and Granite Vision's text models): the CPU reference of its attention
  rounds where the family's readers in bf16 and the engine round. It was the f32 function, and the layer check on granite-4.2-3b's own tensors with
  800 real tokens put five attention blocks' decode steps past the 2e-2 bound (up to 3.39e-2). The decode path was not at fault: the same positions
  run as rows of a prompt of 804 differ from the f32 function by as much (up to 3.3e-2 of their own magnitude), and 2,758 of the prompt's 32,000
  attention rows are past 2e-2 of their own magnitude; a prompt's pass is held to its largest row, and a decode step is a pass of one row. What
  differed is rounding the reference did not have: the query, key and value products, the probabilities and the output in bf16 (with those, one block
  of the five is still past the bound, at 2.77e-2), and the rotary's cos and sin as bf16 values, which transformers (`cos.to(dtype)`), vLLM (its
  `cos_sin_cache`) and the engine's table all hold. With both (`AttnRounding::FlashTable`) the check passes 201 of 201 with no bound changed:
  attention 1.14e-2 on the prompt's rows and 8.21e-3 on the steps, and the other split (804 rows and one step) passes too. The engine's arithmetic is
  unchanged, so what it serves is unchanged. The four small models' reference fixtures are recorded again (every row moved; their bounds are the same).
- `GLYD_KINDCHECK_ROWS` also prints each pass's scale and each row's own largest magnitude, which is how the above was read.
