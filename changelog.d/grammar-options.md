- vLLM's grammar options are read from a request's `structured_outputs`, where they were passed over before: `disable_any_whitespace` holds JSON to no white
  space between its tokens, `disable_additional_properties` closes object schemas that say nothing of other properties, and `enable_in_reasoning` holds the
  reply to its grammar from its first token, the thinking's too. A value that is not true or false is refused in words.
