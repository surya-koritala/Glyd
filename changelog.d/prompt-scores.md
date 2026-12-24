- The log-probabilities of a prompt's tokens (`prompt_logprobs`, a completion's `echo` with `logprobs`) are made in the prompt's own passes, with the
  model's head on every row, in place of a decode step for each token: evaluation tools that score long texts finish in a small part of the time. The reply
  after them is the one the request has without the option. With `--exact-replies`, and for a model over several GPUs, a prompt is still read a token a step,
  and the server's log says so.
