- Gemma 4's tool calls are held by a grammar, at every `--tool-strict` level the other families have. Gemma 4 writes a call in a syntax of its own that is not
  JSON (`<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3}<tool_call|>`), so the server writes the tool's JSON schema in that syntax: a forced call (`tool_choice`
  a function or `required`) is held from the opening the prompt ends with, a call the model makes itself from its `<|tool_call>` mark (at `all`, or where a tool
  says `"strict": true`), and at `function` the envelope alone. Held: `type`, `nullable`, `enum`, `const`, `properties` and `required` (the keys in the order
  Gemma 4's template writes them), `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, a number's bounds and `multipleOf`, `anyOf`, `oneOf` of
  distinct types, and `$ref` into the tool's own parameters. Before, a Gemma 4 call was opened by the prompt and its arguments were the model's own.
- A request whose Gemma 4 call would be held to a schema the syntax cannot hold is refused, 400, with the tool, the keyword and where it is: `pattern`,
  `minLength` above 0, `maxLength`, `uniqueItems`, `contains`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, `not`, `if`, `allOf` of
  several schemas, `additionalProperties` beside listed `properties`, a schema nested more than 64 deep. Such a request was served unheld before; `--tool-strict
  off` serves it unheld still. `format` holds nothing, as in JSON Schema.
- `/v1/glyd/info` says `tool_calls.forced: "grammar"` for Gemma 4.
- Fix: a held call of Kimi-K3's own accord (`tool_choice` auto) is not looked for inside its think channel: the tools' mark written there starts no grammar.
- Checked on the test engine with Gemma 4's own chat template and a test tokenizer that has its marks as special tokens, and by calls written at random and
  random walks through the grammar read back by Gemma 4's reader. Not run with a loaded Gemma 4 model or its own tokenizer.
