- With no level named, the line that says which level `run`, `serve` and `prepare` took now says that it is lossy: `No level was named: NAME runs
  at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's weights bit for bit): the first of its levels that loads on this
  machine (penguin: ...). Name a level to hold it: MODEL:kestrel`. The rule is unchanged: no level named is the first level that loads, taken
  without a question; a level you name is that level or a refusal.
- `glyd fit MODEL` no longer says the opposite. With no level named its ladder started at penguin and printed the lower level as a step that
  "asks first" and that a run with no terminal refuses without `--yes`; `run` never asked. The ladder now starts at the level `fit` chose, the one
  `run` takes, and `fit` prints the same `No level was named` line. The guide's pages on levels and the first run said an untagged `run` uses
  penguin and asks before a lower level; they now say what the commands do. `glyd help run` no longer calls penguin "the default".
