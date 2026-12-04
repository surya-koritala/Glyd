- Ergo: the router is computed as the model's own code and the engines that serve it compute it. Its matrix, stored in fp32, is rounded to bf16
  before the product (accumulated in fp32), and each chosen expert's weight is rounded to bf16 after the scale. Before, both were fp32 unrounded,
  which could choose another expert where two scores were nearly tied and weighed every chosen expert a last bf16 place apart. The CPU reference and
  the GPU agree (the selection kernel's new `MOE_WBF16` flag); the small model's reference fixtures are recorded anew.
