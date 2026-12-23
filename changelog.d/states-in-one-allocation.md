- Fixed: a model with recurrent states (Qwen 3.8, Qwen 4, Nemotron and others with linear attention or state-space layers) took more GPU memory for each user than its plan
  said, and `glyd serve` with many users and no `--ctx` could refuse to start on a card that holds them. Each layer's state was an allocation of its own, which the driver
  rounds up to 2 MiB. A user's states are one allocation now.
