- `glyd run`, `glyd serve` and `glyd service` write a record of a crash on this computer when they end by a panic, or by an engine error nothing can go on after (the GPU's
  context lost): a small text file in `crashes/` of glyd's state folder (`$XDG_STATE_HOME/glyd`, else `~/.local/state/glyd`), with the version, the flags, the GPU and driver, the
  panic's message and place, and the last lines of the engine's own log where it has one. No prompt, no path under your home folder and no token is in it (a flag's value is kept only
  where it is a number or a time), the last 5 are kept, and nothing is sent anywhere. `glyd doctor --report` ends with the latest record (without the log's lines). `GLYD_NO_CRASH_RECORD=1`
  turns it off. The opt-in public table of machines and models that work is not part of this.
