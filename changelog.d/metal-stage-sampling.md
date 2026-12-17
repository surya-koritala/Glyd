- A Mac's stage of a pipeline (`glyd-engine rangeworker` on the Apple GPU) now samples: temperature, top-p, top-k and
  min-p are drawn by the same sampler as on an NVIDIA GPU, and a stage holds two sessions at once (`--sessions 2`), so a
  cluster of Macs is not greedy only and serves two users. At a long context a chunk
  longer than a pass the Apple GPU finishes in time runs as several passes instead of being refused.
