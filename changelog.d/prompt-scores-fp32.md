- The log-probabilities of a prompt's tokens (`prompt_logprobs`, a completion's `echo` with `logprobs`) are of the head's logits in fp32, no longer rounded to 16
  bits as a decode step's are: on average they are nearer to those of the released weights. A reply's own log-probabilities are of the logits its tokens were
  chosen from, as before.
