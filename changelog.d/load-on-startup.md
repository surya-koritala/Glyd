- `load_on_startup = true` in a model's section of the config file (llama.cpp's preset key): `glyd service` loads that model when it starts, before a
  request names it; with `pin = true` it stays.
