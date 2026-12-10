- A streamed chat reply's chunk now carries one `tool_calls` entry for each call: a call's id and name and the arguments that come in the same chunk are one entry, as
  OpenAI and vLLM stream them. LlamaIndex reads only the first entry of a chunk, so its streamed agents lost the arguments' `{` where a forced call's start and its first
  arguments came together, and failed on the call's arguments as not JSON.
