- Fixed: a model with a sliding window (Gemma 4) could end a reply early with "the cache holds fewer with nothing else running", where the reply ran in an engine with
  room for one user (`glyd run`, or `glyd serve --users 1`) and was drafted by prompt lookup, and could answer an edited or shortened conversation from keys and
  values that were no longer that conversation's. Guessed tokens that are not kept no longer cost a sequence a block of its window. The early end is in v0.43.0 too; there
  `--no-draft` avoids it.
