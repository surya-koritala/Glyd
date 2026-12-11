- Audio input through the API, for Muse Spark (the one family whose audio tower the engine runs): an OpenAI chat message's `input_audio` part
  (a WAV file in base64) or vLLM's `audio_url` part, and Ollama's `images` carrying a WAV file, are read as clips. A clip is decoded in the engine
  (PCM of 8, 16, 24 or 32 bits or float, any channels averaged), resampled to the tower's 24 kHz in the engine's own code (torchaudio's windowed
  sinc, vLLM's resampler) and placed in the prompt as the release's processor places it: a token every 80 ms between `<|soft_audio_start|>` and
  `<|soft_audio_end|>`. A clip may be 60 seconds and 25 MB, a prompt may carry 16 (`--limit-mm-per-prompt '{"audio": N}'`); MP3 is refused in words.
  `/v1/glyd/info` says how a clip is read (`modalities.audio`), and `capabilities` lists `audio`. Anthropic's Messages API has no audio block.
- `towercheck` reads WAV files at any usual rate (resampled to the tower's) and in more formats.
