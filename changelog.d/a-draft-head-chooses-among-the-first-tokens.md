- On an RTX 6000 Ada, the draft head of the Qwen 4 family chooses its guesses for one user among the first third of the vocabulary, which makes its passes shorter. Each guess is still checked by the model, and a text with many
  other tokens is guessed by the whole vocabulary.
