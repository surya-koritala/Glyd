- A model split across GPUs (`glyd serve --split`) has each stage's step watched by the step watchdog: where one passes the bound, the words and the crash
  record name the stage, its GPU and its layers, and `/metrics` has each stage's step as `glyd_stage_step_seconds`.
