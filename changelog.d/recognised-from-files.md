- A model whose type no description builder takes is now read from its own files before it is refused: its `config.json` and the headers of its
  safetensors, by the structure of its tensors (a pre-norm decoder of attention with grouped heads, rotary positions, windows by layer type, and
  a gated MLP or experts with a router), each tensor accounted for by a layer kind the engine has. It runs in the row of the described layers,
  and `glyd fit`, `glyd run`, `glyd serve` and `/v1/glyd/info` (`model.recognised_from_files`, `info_version` 18) say that it was recognised from
  its files and has not been checked against a reference; no level of it is called lossless. Where a tensor, a config key or an option is not
  settled by the files, it is refused with every one of them named, and `glyd-engine intake` says `Verdict: recognised generically` or
  `Verdict: refused` with the list. Of the 145 configs the tests hold, 5 are recognised this way and each describes exactly as its family's builder
  does; none is read differently.
