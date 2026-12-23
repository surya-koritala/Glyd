# Adding a family's tool-call row

The server reads every family's tool calls and thinking with one parser. A family's markup is one row (`glyd-engine/src/tools.rs`, `Row`), derived
from its chat template where the template takes tools (Rows derived from a template, below), else written in a table (`Row::table`). The parser reads a
whole reply (`tools::extract`) and a streamed one (`tools::ToolStream`) from the row. The opening of a forced call (`Row::forced`) and its grammar
(`constrain::call_grammar`) come from the same row. A family whose calls are a block in its text needs no code, and most need no written row.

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

- `Shape::Json`: each block holds one JSON object of the name and the arguments. Its fields are `open`, `close`, the keys of the name and the
  arguments, `compact` (the template writes the object with no space after its colons and commas, as a forced call's opening and the grammar then
  write it) and `head`. This is Qwen3's `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, vLLM's `hermes`. Ergo's row is this shape between its
  control tokens, `<ctrl3>{"name":...,"arguments":{...}}<ctrl4>`, compact, with nothing between the marks and the object (`sep` empty); its thinking is
  `<ctrl1>` ... `<ctrl2>`, which its generation prompt opens. `head` is the mark a call's name is written after before its block, the name then written
  again in the object: Inkling's `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`. A row with a head is a
  family's `raw` row only, as `Shape::Func`'s is: its turn reader reads the blocks, and the row is what a forced call's opening (the head, or for a
  named function the head, the name, the mark and the object up to the arguments) and the call's grammar are made from.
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
| Qwen3 | derived | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | `<think>` ... `</think>` | serves it, the `hermes` row |
| Qwen3.5 | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Qwen3.8 | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Qwen4 | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Qwen3.8-2.4T-A95B | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Nemotron 3 | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| LFM3-VL | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| GLM-5.3-Flash | derived | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | serves it, the `glm` row |
| GLM-5.3 | derived | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | serves it, the `glm` row |
| DeepSeek-V4 | derived | `<｜DSML｜tool_calls>` `<｜DSML｜invoke name="` NAME`">` ... `</｜DSML｜invoke>` `</｜DSML｜tool_calls>` | `<think>` ... `</think>` | serves it, the `dsml` row |
| DeepSeek-V4.1 | derived | `<｜DSML｜ calls>` `<｜DSML｜ invoke name="` NAME`">` ... `</｜DSML｜ invoke>` `</｜DSML｜ calls>` | `<think>` ... `</think>` | serves it, the `dsml` row |
| DeepSeek-V4.1 (first) | derived | `<｜DSML｜ calls>` `<｜DSML｜ invoke name="` NAME`">` ... `</｜DSML｜ invoke>` `</｜DSML｜ calls>` | `<think>` ... `</think>` | serves it, the `dsml` row |
| Ergo | `ergo` | `<ctrl3>` compact JSON of `name` and `arguments` `<ctrl4>` | `<ctrl1>` ... `<ctrl2>` | differs in reasoning |
| Granite Vision | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | none | differs in gap |
| Granite Docling | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | none | none |
| MiniCPM-V | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| MiniCPM5 | derived | `<function name="` NAME`">` ... `</function>` (no block around it); a text between `<![CDATA[` and `]]>` | `<think>` ... `</think>` | serves it |
| Inkling | `inkling` (turn markup) | `<\|message_model\|>` NAME `<\|content_invoke_tool_json\|>` compact JSON of `name` and `args` `<\|end_message\|>` (the name before the block and in it) | `<\|content_thinking\|>` ... `<\|end_message\|>` | its calls' markup (`raw`) |
| Inkling 2 | `inkling` (turn markup) | `<\|message_model\|>` NAME `<\|content_invoke_tool_json\|>` compact JSON of `name` and `args` `<\|end_message\|>` (the name before the block and in it) | `<\|content_thinking\|>` ... `<\|end_message\|>` | its calls' markup (`raw`) |
| Gemma 4 | `gemma` (turn markup) | `<\|tool_call>` `call:`NAME{...} `<tool_call\|>` | `<\|channel>` ... `<channel\|>` | none |
| Muse | `atem` (turn markup) | `<atem:function_calls>` `<atem:invoke name="` NAME`">` ... `</atem:invoke>` `</atem:function_calls>` | `self<\|message\|>` ... `<\|eom\|>` | none |
| Muse Spark | `atem` (turn markup) | `<atem:function_calls>` `<atem:invoke name="` NAME`">` ... `</atem:invoke>` `</atem:function_calls>` | `self<\|message\|>` ... `<\|eom\|>` | none |
| Kimi-K3 | `xtml` (turn markup) | `<\|open\|>tools<\|sep\|>` `<\|open\|>call tool="` NAME`" index="1"<\|sep\|>` ... `<\|close\|>call<\|sep\|>` `<\|close\|>tools<\|sep\|>` | `<\|open\|>think<\|sep\|>` ... `<\|close\|>think<\|sep\|>` | none |
| North | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | none | none |
| Ling 3 | derived | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | serves it, the `glm` row |
| Intern-S2-Mobius | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Flint | derived | `<tool_call>` NAME `<arg_key>` ... `<arg_value>` ... `</tool_call>` | `<think>` ... `</think>` | serves it |
| Beam | derived | `assistant to=` NAME`<\|channel\|>analysis <\|constrain\|>xml<\|message\|>` ... `<\|call\|>` (no block around it) | `<\|channel\|>analysis<\|message\|>` ... `<\|end\|>` | serves it |
| Domyn Edge | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| AliceAI | `aliceai` (turn markup) | `[TOOL_CALL_START]` NAME, a new line and the arguments' JSON (no closing mark) | `[COT_START]` ... `[COT_END]` | none |
| Muse Glimmer | `atem` (turn markup) | `<atem:function_calls>` `<atem:invoke name="` NAME`">` ... `</atem:invoke>` `</atem:function_calls>` | `self<\|message\|>` ... `<\|eom\|>` | none |
| Cosmos3, Alpamayo 2 | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it |
| Step | derived | `<tool_call>` `<function=` NAME`>` ... `</function>` `</tool_call>` | `<think>` ... `</think>` | serves it, the `xml` row |
| Mellum 2 | `hermes` | `<tool_call>` JSON of `name` and `arguments` `</tool_call>` | `<think>` ... `</think>` | differs in reasoning |
| dots3.note | derived | `<dots_function_call>` `<invoke name="` NAME`">` ... `</invoke>` `</dots_function_call>` | `</dots_function_call><\|endofsystem\|><\|user\|>glyd_probe_question<\|endofuser\|><\|assistant\|><think>` ... `</think>` | serves it |
<!-- end of the generated table -->

## Steps

1. Read how the family's chat template shows a call, and how a reference engine (vLLM, llama.cpp, Ollama) reads it. Copy no code. Add the
   template under `glyd-engine/tests/fixtures/` and see what row is derived from it (Rows derived from a template, below): where it is the family's
   markup, the family needs no written row.
2. Where the derivation cannot read the markup, or says less than the family needs (Ergo's thinking's close), write a row: a constructor beside
   `Row::ergo` and the others, in `Row::table` with the text that tells its markup in a template, before any row whose mark its template also names.
   A written row serves a template where the derived row has its call and differs from it elsewhere, or where nothing can be derived.
3. Add a test to `glyd-engine/src/families.rs`. The test renders a conversation with a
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

Gemma 4, Muse and Inkling are rows (`Turns::gemma`, `Turns::muse`, `Turns::inkling`). A family whose reader passes its calls on as hermes ones has
its calls' markup as the model writes them in its row's `raw` (Gemma 4's `Shape::Func` row; Inkling's `Shape::Json` row with a head, derived from its
template), which a forced call's opening and the call's grammar are made from. Kimi-K3's replies are a tag language, any tag
`<|open|>NAME KEY="VALUE"<|sep|>` nested in another, a value escaped as XML's, a call's index and an argument's type in attributes that change from call to
call, and a call's arguments either typed tags or one tag of raw JSON. No row of the table reads that without loss: a function's name ends at a fixed
mark (Kimi-K3's `" index="N"<|sep|>` changes with each call), a name and a key are read as written (Kimi-K3 escapes `"` and `&` in them), and a call
has one form of its parameters. So its reader is a tag parser of its own (`xtml::Xtml`); its calls' grammar is made from a row of its tags
(`Row::kimi_tags`, which writes each call's index as 1). It is the one family whose replies are read outside the table, and it stays so: a row
shape for an attribute that changes from call to call, escaped names and keys and two forms of the arguments would serve this family alone.

## Rows derived from a template

A template that takes tools gets a row derived from it (`Chat::derive_row` in `glyd-engine/src/chat.rs`), as llama.cpp works out a template's
markup. The server renders a conversation with a call in the assistant's turn and the same conversation without it. The difference is the
call as the template writes it. The probe's function name, its text and integer parameters and their values set apart the marks. The shape follows
from them: a JSON object between marks (compact where no space follows the name's key; with a head where the name is also written before the
block's mark, the head being the mark before it); functions of parameters, their values typed by the schema or by a flag that differs between the
text and the integer; functions with no block around them, where one mark comes before the name and each of two calls opens at it; or keys and
values. A second
call tells whether a block holds one call. A third render, with a text value that holds a new line, a `<` and a `&`, finds the marks a template
writes around such a value (`wrap`). The thinking's marks are those around a probe thinking, else the
mark the generation prompt ends with.

The derived row serves the template, but where a written row of the table whose marks the template names has the derived row's call and differs from
it elsewhere (Ergo's thinking, Granite Vision's gap), or where nothing is derived and the template names the marks of a written row of a markup of its
own (Ergo's control tokens; `<tool_call>` alone is not taken for hermes's, since other markups write their calls in it too). The rows the derivation finds for
Qwen3.5 to Qwen4, Nemotron 3, LFM3-VL, MiniCPM-V, GLM-5.3 and DeepSeek-V4 and V4.1 were written rows; they are not in the table now, and a test holds
each family's derived row to the row it was, mark for mark (`Same` in the test below). `/v1/glyd/info` says `tool_calls.row: "derived"` for a derived
row. A template that writes no call the server can read gets no row, and a request with tools is refused with the reason; so is one that writes a
call's name before its block and has no turn reader of its own. The renders are bounded as every render is, and a call of more than 64 KiB is not read.

The marks around a tool's answer and around a tool of the list of tools are taken the same way (`Chat::derive_tool_result`, `Chat::derive_tool_list`):
the template is rendered with the tool's answer and without, with the list and without, and the marks around the probe's answer or the probe tool's
definition in the difference are the pair of marks of one name nearest it (`<tool_response>` and `</tool_response>`, Gemma 4's `<|tool_response>` and
`<tool_response|>`); for an answer with no such pair, the nearest marks on each side; for a list written as a fenced block of JSON, the fence.
The opening of such a pair of one name ends a reply to a request with tools where the model writes it in its answer (`Chat::reply_ends`), unless the
template writes it in an assistant's turn (Gemma 4's `<|tool_response>`, which its model writes after its calls) or the user's next turn begins with it:
a model that writes a tool's answer or the list of tools is writing what its client gives it. The reply is the answer before the mark, with its calls
(`families::a_reply_ends_where_it_writes_a_tools_answer` holds it on the families' templates).

`families::every_template_is_derived_or_its_difference_listed` derives a row, the answer's marks and the list's marks from every template under
`glyd-engine/tests/fixtures/` (and the two the engine writes, Kimi-K3's and DeepSeek-V4's), and holds each to the written row or to the difference listed
in the test. A template fixture with no line there fails it, so a new family's template is compared when it is added. Gemma 4, Muse and Kimi-K3 write
their calls inside a markup of their own, which only their turn rows (or Kimi-K3's tag parser) read; Inkling's derived row is its raw row; the test
lists why for each.
