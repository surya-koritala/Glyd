- `glyd batch MODEL IN OUT` runs a file of requests in OpenAI's batch format (one JSON object a line: `custom_id`, `method`, `url`,
  `body`) through a model loaded as `glyd serve` loads it, and writes each answer, by its `custom_id`, to OUT in the batch output
  format; requests that fail go to an errors file and the run goes on. A run that was stopped and is started again sends only the
  lines not yet answered, so no line is written twice. Chat completions, completions, Responses, embeddings, rerank and score;
  `--by-prefix` runs lines that begin alike together; `--against URL` sends the file to a server that is running; exit status 0
  when every line is answered, 2 when some failed, 1 when the run did not finish. See docs/guide/src/batch.md.
