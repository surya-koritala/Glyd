- Faster: a prompt's step, on the models that keep a table in the computer's memory (Qwen 4's n-gram table), and any step beside which conversations' key-value blocks are copied to the
  computer's memory on the models that wait for a step before they prepare the next (such a table, adapters, exact replies). The copies were put before that wait, so the GPU stood idle after them
  until the next step was prepared; they now go behind it. And a prompt's thousands of rows held in memory are copied by several threads, where one copied them all.
