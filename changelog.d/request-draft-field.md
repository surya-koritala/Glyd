- A request may turn speculative decoding off for itself: `"draft": false` on chat and completions requests (any other value than true, false or null
  is refused). The reply's tokens are made a step each; drafted or not, greedy replies are the same tokens.
