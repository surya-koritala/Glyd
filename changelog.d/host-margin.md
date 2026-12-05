- The computer's memory a plan needs is counted in full, and a machine that runs other things can say so. A level that keeps experts in the
  computer's memory needed them and 6 GiB free; the server holds more than its experts (Nemotron 3.5 Bolt's held 2.5 and 3.0 GiB over them at
  its peak at wren and linnet), which came out of those 6 GiB, and its kestrel was planned as loading on a 60.9 GiB machine with 0.7 GiB to
  spare. The need is now three parts: the experts; the server's own besides them, 1 GiB and a twentieth of the experts, at most 4 GiB (an
  allowance measured on that one model at two levels, whose peaks were 2.5 and 3.0 GiB: a larger server's own use is not measured, and nothing
  measured supports more); and the margin kept for the system: 6 GiB, or a tenth of the computer's memory where that is more, at most 16 GiB.
- `--host-margin GIB` (`GLYD_HOST_MARGIN`, `host_margin` in the config file) sets the margin, on `run`, `serve`, `service`, `fit` and
  `prepare`, over the 6 and the 16 GiB either way: more on a computer that runs other programs (the plan reads the memory free at one moment and keeps nothing for what they take
  later), less on one that runs nothing else.
- `glyd fit` prints, for each level that loads from the computer's memory, what it holds there and what it leaves: `The computer's memory
  (60.9 GiB in all, 56.9 GiB free; 6.1 GiB kept for the system and other programs: --host-margin GIB sets it):` and a line a level, `linnet
  42.4 GiB of experts and 3.1 GiB the server's own: 11.4 GiB left of 56.9 GiB free, 5.3 GiB over the margin` (`host` in `--json`).
- A level that loaded before and no longer does says why with the three parts and the flag: `it needs 59.6 GiB of the computer's memory (50.1
  GiB of experts, 3.5 GiB the server's own besides them and 6.1 GiB kept for the system, which --host-margin GIB sets) ... and this computer
  has 56.9 GiB free`. On the 60.9 GiB machine Bolt's kestrel is refused so with nothing else running; linnet and wren load. In a container
  limited to 50 GiB its linnet (51.6 GiB needed) no longer loads without `--host-margin`.
- `glyd doctor`'s memory line gives the same margin.
- In a container (or under any control group) with a memory limit, the computer's memory in all is the limit, not the host's: the tenth is of
  what the server may ever hold.
