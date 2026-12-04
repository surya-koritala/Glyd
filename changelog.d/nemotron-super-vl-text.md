- Nemotron 3.5 Super-VL's release (`nemotron_h_omni` over a `nemotron_h` text model) is read as its text model alone: the Nemotron-H row takes it,
  its config from `llm_config` (the key the release uses for `text_config`), its layers counted from their list of types, its tensors under
  `language_model.`. `glyd fit` and `glyd run` take it at the levels Nemotron-H has. The RADIO vision tower, the norm of its features, its
  projector and the text model's draft head are left by name: an image is refused, as for any model with no tower loaded. A release of the wrapper
  with an audio encoder is refused in words.
- No GPU has loaded a Super-VL checkpoint. Its layers are Nemotron-H's, which the GPU job checks; a small model under the same wrapper with a puzzle
  text model (Bolt's layout, `nemotron-puzzle`) passes its checks there; and Super-VL's own names are held to the release's recorded header by tests.
