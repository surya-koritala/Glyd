- `glyd prepare` no longer packs a level and then refuses it. In a container with a memory limit, 0.36.0 planned Nemotron 3.5 Bolt's linnet (48.4
  GiB of the computer's memory needed, 50 GiB allowed), packed it in 3m21s, planned again and stopped with `this computer has 43.4 GiB free`: the
  second plan counted what the packer still held of its own working memory against the machine. After a pack is written the process now gives
  its freed memory back to the system, and what it still holds of the packer's is not counted against the plan that follows (`prepare`'s, or the
  load's in `serve` and `run`), so the plan after packing reads the machine as the plan before it did. The memory a control group has free also
  counts the kernel's reclaimable memory for the files read and written (`slab_reclaimable`) with the file cache.
