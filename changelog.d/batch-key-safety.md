- `glyd batch --against URL` sends a key only where it is asked to: `--api-key-env NAME` sends the key the variable NAME holds, and
  `OPENAI_API_KEY` is read for OpenAI's own API (`https://api.openai.com`) alone; `GLYD_API_KEY`, `VLLM_API_KEY` and `OPENAI_API_KEY` are no
  longer sent to whatever server is named. A key goes over https or to this computer; over plain http to another computer only with
  `--send-key-over-http`. It is never written to the output or errors file, or said on the standard error.
