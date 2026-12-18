- An embedding request's inputs are pooled as each one's pass gives its rows, so a request holds its vectors while its other inputs run, not every token's
  row (one request of 300,000 tokens at a width of 1,024 held about 1.1 GB of rows before).
- A rerank answer that echoes its documents is written once into one string, so it holds what it counts, not each result and their join beside it.
- An answer of a stated length is written in whole within 60 s, or its length at 1 MiB a second where that is longer. A client that reads slowly no longer
  holds it, its thread and its counted bytes for as long as it keeps each write going.
