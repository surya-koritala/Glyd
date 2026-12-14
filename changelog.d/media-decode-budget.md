- Images and clips of audio are decoded within one budget of the server's memory, `--media-memory BYTES` (a quarter of the computer's memory, at most
  4 GiB). Each item's cost is read from its file's header before it is decoded, so a small PNG that would inflate to half a gigabyte takes its share
  first or is refused: a caller (the address it connects from, never its token) holds at most a quarter of the budget and half of the decodes that
  run at once (half the cores, 1 to 8); an item past a caller's share is refused 413, one that finds no room within 10 s 429 with `Retry-After`. A
  clip's resampling is held to 512 M multiplications and its length to 60 s by its header, before it is decoded. A client that disconnects stops its
  request's decoding.
