- A chat template that asks `tojson` for an indent past 64 spaces a level is refused in words. A template is one of a model's files, and one that asked for
  millions of spaces a level took the memory of the server at the first nested value it wrote; the `chat_template` fuzz target found it.
