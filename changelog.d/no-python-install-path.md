- The terminal chat of `glyd run` takes `/exit`, `/quit`, `/?` and a `"""` message that starts and ends on a line with text, says so for a slash word
  that is no command, cleans the model's text of control characters, and says when an answer was cut off or the window is nearly used; the chat
  through the background service has the same commands and shows the thinking.
- The docs' default path names no Python: `GLYD_WITH_VLLM=1` and `pip install "glyd[vllm]"` are in a section of their own for the vLLM path,
  which is frozen (security fixes only).
