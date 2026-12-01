- `--tool-strict function` (vLLM's level of the same name) holds every call the model makes to its envelope: the family's markup and a function of the request,
  its arguments free (a tool that says `"strict": true` has its arguments held to its schema), and a forced call as `forced` does. `docs/serve-api.md` says how
  Glyd's levels map to vLLM's `auto`, `function` and `parameter`; `--tool-strict auto` and `--tool-strict parameter` are refused at the start with why and the
  nearest level, since they would hold some calls otherwise than vLLM does.
