- A level you name is that level or a refusal, never another. In 0.36.0 `glyd serve MODEL:kestrel --yes` could begin packing wren and
  `MODEL:penguin --yes` linnet, by the memory free at that second: `--yes` took the ladder's step to a lower level with the others. Now a named
  level (`MODEL:LEVEL`, `:penguin` too, or `--lossy`) has no step to another level: `--yes` (or `GLYD_DEGRADE=yes`) takes the steps that level
  asks about (experts in the computer's memory, a shorter context) and nothing else, and where the level does not load the command stops in that
  level's own words and names the first lower level that does (`It loads at the linnet level (4096 tokens of context): glyd run MODEL:linnet`),
  with `--yes` or without. `glyd fit MODEL:LEVEL` prints the same (`"named"` and `"lower"` in `--json`'s `degrade`).
- With no level named, `run`, `serve` and `prepare` choose one as before, and now say which and why: `No level was named: NAME runs at the linnet
  level, the first of its levels that loads on this machine (penguin: ...; kestrel: ...). Name a level to hold it: MODEL:linnet`. A lower level
  is then a step that asks first, as it was.
- The step to experts in the computer's memory asks first at every level where the experts the GPU does not hold are copied in as they are read
  (the computer's memory holds the experts and not the CPU's copies besides): the cost the ladder printed for it is the computing host's, and
  Nemotron 3.5 Bolt's kestrel took the step unasked where its linnet and wren asked.
- The ladder reads `--ctx` as it reads `--context`: `serve MODEL --ctx 4096` no longer prints a step from 32,768 tokens that no one asked for.
- The refusal of a level that loads only with steps says so (`NAME loads at the wren level on this machine only with the steps above, which need
  your word`) where it said the level "does not load at the wren level as asked ...; it loads at wren".
