- The log-probabilities of a prompt's tokens (`prompt_logprobs`, a completion's `echo` with `logprobs`) are of the head's logits in fp32, no longer rounded to 16
  bits: on average they are nearer to those of the released weights.
