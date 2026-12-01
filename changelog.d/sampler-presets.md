- Dynamic temperature (`dynatemp_range`, `dynatemp_exponent`) and adaptive-p (`adaptive_target`, `adaptive_decay`, the sampler `adaptive_p`), by llama.cpp's
  fields, in a request and in Ollama's `options`: the temperature follows the list's entropy within the range, and adaptive-p draws tokens whose probabilities
  average its target. Both are off unless set, and adaptive-p runs only where `samplers` names it.
- `samplers` (and `--samplers`) take a preset: `llama.cpp` is llama.cpp's default order (`edskypmxt`, the temperature last), `glyd` Glyd's default, which is
  unchanged. llama.cpp's letter `a` names adaptive-p, and `--sampling-seq` and `--sampler-seq` are taken as `--samplers`.
