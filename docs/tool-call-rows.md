# Adding a family's tool-call row

The server reads every family's tool calls and thinking with one parser. A family's markup is one row of a table (`glyd-engine/src/tools.rs`,
`Row::table`). The parser reads a whole reply (`tools::extract`) and a streamed one (`tools::ToolStream`) from the row. The opening of a forced call
(`Row::forced`) and its grammar (`constrain::call_grammar`) come from the same row. A family whose calls are a block in its text needs a row and no code.

## A row

| field | what it holds |
| :--- | :--- |
| `name` | the row's name; `/v1/glyd/info` says it as `tool_calls.reader` |
| `reasoning` | the marks that open and close the thinking in the reply's own text (`<think>`, `</think>`), or none |
| `call` | the call's shape and its marks (below) |
| `sep` | what the template writes inside a block between its marks and what they hold (a new line, or nothing) |
| `gap` | text between the reply's text and a block, part of neither (DeepSeek-V4's two new lines) |
| `turn` | a family whose turns have a markup of their own (Kimi-K3, Gemma 4, Muse, Inkling): its row of the turn markups, read first (below); none for the rest |

A call has one of these shapes:

- `Shape::Json`: each block holds one JSON object of the name and the arguments. Its fields are `open`, `close`, and the keys of the name and the
  arguments. This is Qwen3's `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, vLLM's `hermes`. Ergo's row is this shape between its control
  tokens, `<ctrl3>{"name":...,"arguments":{...}}<ctrl4>`, with nothing between the marks and the object (`sep` empty); its thinking is `<ctrl1>` ...
  `<ctrl2>`, which its generation prompt opens.
- `Shape::Tagged`: blocks of functions of parameters. Its fields are `open`, `close`, `func` and `name_end` around a function's name, `func_end`, and
  `param` and `param_end` around a parameter. `typing` says how a value is read: by the tool's schema (`Typing::Schema`, where the key ends at
  `key_end`; `trim` takes one new line off each end of the value), or by a flag the parameter carries (`Typing::Flag`, DSML's `string="true|false"`).
  `one_per_block` is true where each block holds one function, as XML's does. It is false where one block holds the reply's calls, as DSML's and
  ATEM's do. `bare` is true where the functions stand in the reply with no block around them, each a block of its own whose marks are the
  function's (MiniCPM5's `<function name="NAME"><param name="KEY">VALUE</param></function>`). `wrap` holds the marks a text value is written
  between where its characters would else be read as markup (MiniCPM5's `<![CDATA[` and `]]>`); a value wholly between them is what they hold.
  A value whose schema is not text is read as JSON, else as a Python literal (`['a', 'b']`, `{'k': True}`), as vLLM's `ast.literal_eval` does,
  else as text.
- `Shape::Pairs`: each block holds one call, its name the text before its first key, then keys and values between their marks (GLM's). A call of keys
  and values is sent whole when its block closes.
- `Shape::Func`: each block holds one call written as a function with its arguments in a syntax of the family's own, not JSON: Gemma 4's
  `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3}<tool_call|>`. Its fields are `open`, `close`, `lead` (`call:`) and `quote` (the mark around a
  text). The family's reader reads such a call and passes it on as a JSON one, so a row of this shape is only the family's `raw` row: the markup as
  the model writes it, which a forced call's opening and the call's grammar are made from (`glyd-engine/src/constrain/func.rs` writes a tool's JSON
  schema in the syntax).

## The families' rows

Each family whose chat template the tests hold, the row that serves it (a written row of the table, a row derived from its template, or a turn
markup's reader), its calls' marks as its model writes them, its thinking's marks, and what the row derived from its template is beside the written
one. The table is made from the rows by a test and checked against them, so it changes when a row does.

<!-- generated from the rows (families::every_template_is_derived_or_its_difference_listed; GLYD_WRITE_DOCS=1 writes it) -->

| Family | Row | Its calls | Its thinking | From its template |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3 | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | `<think>` ... `</think>` | the written row |
| Qwen3.5 | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| Qwen3.8 | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| Qwen4 | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| Qwen3.8-2.4T-A95B | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| Nemotron 3 | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| LFM3-VL | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| GLM-5.3-Flash | `glm` | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | the written row |
| GLM-5.3 | `glm` | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | the written row |
| DeepSeek-V4 | `dsml` | `<｜DSML｜tool_calls>` `<｜DSML｜invoke name="` NAME`">` ... `</｜DSML｜invoke>` `</｜DSML｜tool_calls>` | `<think>` ... `</think>` | the written row |
| DeepSeek-V4.1 | `dsml` | `<｜DSML｜ calls>` `<｜DSML｜ invoke name="` NAME`">` ... `</｜DSML｜ invoke>` `</｜DSML｜ calls>` | `<think>` ... `</think>` | the written row |
| DeepSeek-V4.1 (first) | `dsml` | `<｜DSML｜ calls>` `<｜DSML｜ invoke name="` NAME`">` ... `</｜DSML｜ invoke>` `</｜DSML｜ calls>` | `<think>` ... `</think>` | the written row |
| Ergo | `ergo` | `<ctrl3>` JSON of `name` and `arguments` `<ctrl4>` | `<ctrl1>` ... `<ctrl2>` | differs in reasoning |
| Granite Vision | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | none | differs in gap |
| MiniCPM-V | `xml` | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | the written row |
| MiniCPM5 | derived | `<function name="` NAME`">` ... `</function>` (no block around it); a text between `<![CDATA[` and `]]>` | `<think>` ... `</think>` | serves it |
| Inkling | `inkling` (turn markup) | its blocks (a turn markup) | `<\|content_thinking\|>` ... `<\|end_message\|>` | differs in reasoning, call, sep |
| Inkling 2 | `inkling` (turn markup) | its blocks (a turn markup) | `<\|content_thinking\|>` ... `<\|end_message\|>` | none |
| Gemma 4 | `gemma` (turn markup) | `<\|tool_call>` `call:`NAME{...} `<tool_call\|>` | `<\|channel>` ... `<channel\|>` | none |
| Muse | `atem` (turn markup) | `<atem:function_calls>` `<atem:invoke name="` NAME`">` ... `</atem:invoke>` `</atem:function_calls>` | `self<\|message\|>` ... `<\|eom\|>` | none |
| Kimi-K3 | `xtml` (turn markup) | `<\|open\|>tools<\|sep\|>` `<\|open\|>call tool="` NAME`" index="1"<\|sep\|>` ... `<\|close\|>call<\|sep\|>` `<\|close\|>tools<\|sep\|>` | `<\|open\|>think<\|sep\|>` ... `<\|close\|>think<\|sep\|>` | none |
| North | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | none | none |
<!-- end of the generated table -->

## Steps

1. Read how the family's chat template shows a call, and how a reference engine (vLLM, llama.cpp, Ollama) reads it. Write the row from the marks.
   Copy no code.
2. Add a constructor beside `Row::xml` and the others. Add the row to `Row::table`, with the text that tells its markup in a template. Put it before
   any row whose mark its template also names. The first row whose marks a template names is the template's row.
3. Add the family's template under `glyd-engine/tests/fixtures/`. Add a test to `glyd-engine/src/families.rs`. The test renders a conversation with a
   call and a thinking through the template, cuts the call out, and reads it back whole and in pieces of every size. Add the family to `saved` and run
   `every_family_streams_as_recorded` once with `GLYD_WRITE_RECORD=1`, so the record holds what its replies stream.
4. Add the row to the forced calls of `constrain.rs`'s `forced_calls_of_every_format_are_the_calls_the_reader_reads`, and to the fuzz target
   `fuzz/fuzz_targets/tool_calls.rs`.

`tools::tests::a_made_up_markup_is_a_row` shows a markup no family writes, read by its row alone.

## Turn markups

A family whose replies are channels, messages or blocks around the calls needs a row of the turn markups as well (`tools::Turns`, beside `Row`). The
one turn reader (`reader::Turned`) reads a reply from it before the table's parser: it writes the thinking as `<think>` ... `</think>`, the answer as
text, and passes each call on in the row's shape. A row of the turn markups says:

- `between`: what stands between the parts. `Text`: the answer (Gemma 4, whose answer is outside its channels). `Header`: a header the reply does not
  show, up to the mark that opens the part (Muse's messages, Inkling's blocks).
- `opens`: the marks that open a part and what each holds (`Think`, `Text`, `Call`, or `Named`, which the header names by the key of `named`: Muse's
  `to=self` is the thinking, `to=user` the answer, any other recipient a call). `closes`: the marks that close a part. `dropped`: marks that carry nothing.
- `think_word` (Gemma 4's `thought`), `header_leads` and `close_word` (Muse's `<|start|>assistant`), `stop` (Inkling's end of sampling), `header` (the mark
  every header begins with: a call's name is the header's text after it, and text no part holds is the answer).
- `body`: how a call is passed on. `AsIs` (Muse's ATEM block, which its row reads); `Json` with the keys of the name and the arguments (Inkling's, written
  whole when its block closes); `Func` with the `lead` and `quote` of a `Shape::Func` row (Gemma 4's, written as JSON as it comes).

Gemma 4, Muse and Inkling are rows (`Turns::gemma`, `Turns::muse`, `Turns::inkling`). Kimi-K3's replies are a tag language, any tag
`<|open|>NAME KEY="VALUE"<|sep|>` nested in another, a value escaped as XML's, a call's index and an argument's type in attributes that change from call to
call, so its reader is a tag parser of its own (`xtml::Xtml`).

## Rows derived from a template

A template that no row of the table fits gets a row derived from it (`Chat::derive_row` in `glyd-engine/src/chat.rs`), as llama.cpp works out a
template's markup. The server renders a conversation with a call in the assistant's turn and the same conversation without it. The difference is the
call as the template writes it. The probe's function name, its text and integer parameters and their values set apart the marks. The shape follows
from them: a JSON object between marks; functions of parameters, their values typed by the schema or by a flag that differs between the text and the
integer; functions with no block around them, where one mark comes before the name and each of two calls opens at it; or keys and values. A second
call tells whether a block holds one call. A third render, with a text value that holds a new line, a `<` and a `&`, finds the marks a template
writes around such a value (`wrap`). The thinking's marks are those around a probe thinking, else the
mark the generation prompt ends with.

`/v1/glyd/info` says `tool_calls.row: "derived"` for such a row. A template that writes no call the server can read gets no row, and a request with
tools is refused with the reason. The renders are bounded as every render is, and a call of more than 64 KiB is not read.

The marks around a tool's answer and around a tool of the list of tools are taken the same way (`Chat::derive_tool_result`, `Chat::derive_tool_list`):
the template is rendered with the tool's answer and without, with the list and without, and the marks around the probe's answer or the probe tool's
definition in the difference are the pair of marks of one name nearest it (`<tool_response>` and `</tool_response>`, Gemma 4's `<|tool_response>` and
`<tool_response|>`); for an answer with no such pair, the nearest marks on each side; for a list written as a fenced block of JSON, the fence.

`families::every_template_is_derived_or_its_difference_listed` derives a row, the answer's marks and the list's marks from every template under
`glyd-engine/tests/fixtures/` (and the two the engine writes, Kimi-K3's and DeepSeek-V4's), and holds each to the written row or to the difference listed
in the test. A template fixture with no line there fails it, so a new family's template is compared when it is added. Gemma 4, Inkling 2, Muse and
Kimi-K3 write their calls inside a markup of their own, which only their turn rows (or Kimi-K3's tag parser) read; the test lists why for each.
