- Glyd's engine runs on NVIDIA Turing cards with tensor cores: the T4 and the RTX 20 series (checked on a T4). The products run in fp16 on the
  tensor cores; a row or a column with a value fp16 does not hold is computed without them, whatever runs beside it. The kernels that take
  more than a Turing block's 64 KiB of shared memory have smaller shapes. The installers, `glyd doctor` and `glyd fit` take such a card; Volta
  and Pascal are still refused in words. (#190)
