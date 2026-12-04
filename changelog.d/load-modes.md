- `--load-mode auto|mmap|lock|direct` (`GLYD_LOAD_MODE`, `load_mode` in the config file) on `glyd run`, `serve`, `service` and `fit` says how the weights are
  read and held. `lock` locks in RAM the weights the computer's memory keeps for the host's reads (the tables read by rows, the experts a codes pack leaves
  mapped); the experts and dense layers kept there are pinned, and so locked, in every mode. `direct` reads the weights bound for the GPU past the page cache
  (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows) and drops the model's files' pages after the load on Linux. `auto`, the default,
  reads the GPU's weights past the page cache where the plan keeps weights in the computer's memory, and through it otherwise; it locks nothing.
- A lock reads the system's limit first (RLIMIT_MEMLOCK, macOS's wired limit, Linux's CAP_IPC_LOCK); one the limit does not hold, or that the system refuses,
  is a warning that names the limit and how to raise it, and the weights stay mapped: the load goes on. `glyd doctor` says the limit.
- `glyd fit` says what each mode leaves in the computer's memory (locked, pinned, in the page cache), and `fit --json` has it as `load`.
- `/v1/glyd/info` says how the weights were read and held (`load`: the mode, its choice, the bytes locked and pinned, the limit and the warnings), under
  `info_version` 7.
- Windows reads the experts of the disk tier past the system's cache as Linux and macOS do (FILE_FLAG_NO_BUFFERING).
- Measured on an RTX 4080 SUPER with gemma-4-12B at kestrel, whose plan puts every weight on the GPU (benchmarks/gpu/rtx4080s-load-modes-2026-12-02;
  the median of five loads a mode from a cold page cache and five from a warm one). `direct` leaves none of the weights' 9.05 GiB in the page cache
  and drops what was there; it is ready in 4.52 s from a cold cache where `mmap` takes 4.98 s, and in 4.60 s from a warm one where `mmap` takes
  4.20 s. `auto` chooses what `mmap` does (4.92 s and 4.20 s). `lock` has nothing to lock on this model (0 bytes) and is `mmap` (4.97 s and 4.19 s).
  The time a token is the same in all four, 15.18 ms. What `lock` locks, that it stays under memory pressure, and what a low limit does were seen
  only on a small random model with mapped tables. Not measured: a released model whose plan keeps weights in the computer's memory, other cards,
  Windows and macOS.
- `--load-mode` takes llama.cpp's spellings of the same modes, so its users' configs work: `mlock` and `mmap+mlock` as `lock`, `dio` as `direct`. Its
  `none` (a plain read with no mapping) is refused in words.
