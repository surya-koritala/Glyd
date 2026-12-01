- `continue_final_message` (vLLM's chat field), refused before, is read: the conversation's last message is left open and the reply goes on with it, a prefill
  of the answer, rendered as transformers renders it (the end of the turn cut where the message's text ends, no generation prompt). With
  `add_generation_prompt: true`, a call `tool_choice` requires, or a grammar for the reply, it is refused in words.
