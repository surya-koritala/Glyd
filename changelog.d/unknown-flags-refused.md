- A flag that no command reads is refused, on every command, before anything is read, downloaded or started: `glyd serve MODEL --exact-reply`
  says "serve: --exact-reply is not a flag of glyd's, and nothing was started. Did you mean --exact-replies? glyd help serve lists this command's
  flags" and exits 1. Until now such a flag was dropped without a word: a slip of the hand, or a flag of a later release given to an older one,
  started a server without what the flag asked for. `--max_tokens` is answered with `--max-tokens`. A flag that another command reads is still
  taken by every command (only `--json` and `--machine` are refused on a command that does not take them).
