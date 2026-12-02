- llama.cpp's router options on `glyd service`: `--no-models-autoload` (a request for a model that is not loaded is refused 400 `model is not loaded`
  unless its `?autoload=true` says to load it), `--models-memory-margin N` (the MiB a load leaves free beside its model: 768 unless set, as before) and
  `--stop-timeout SECS` (an unloaded model's program is asked to end and killed only past it: 0 unless set, killed at once as before). Each has its
  `GLYD_` variable and config key.
