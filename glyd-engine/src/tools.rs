//! Tool calls as vLLM serves them, in the markup of the model's chat template: a request's `tools` and `tool_choice` read and checked, its messages made into what the template
//! reads (a tool call's arguments an object, text parts joined), and the model's calls read back as OpenAI tool calls, whole (`extract`, vLLM's `extract_tool_calls`) or as they are
//! written (`ToolStream`, its `extract_tool_calls_streaming`: the name when it is complete, the arguments in the pieces the model writes them).
//!
//! One parser reads every family: a family's markup is a row of a table (`Row`), its calls' shape (`Shape`: a JSON object, functions of parameters, keys and values) with their
//! marks, how a value is typed, and the marks of its thinking. A new family whose calls are a block in its text is a new row, not new code (docs/tool-call-rows.md). A block that is
//! not a call stays text, and nothing here panics on what a model writes.

use crate::chat::{py_dumps, Chat};
use crate::sampler::fresh_seed;
use glyd_gpu::json::{self, Value};

/// One row of the table of tool-call and reasoning parsers: how a family writes its calls and its thinking. The one parser (`extract`, `ToolStream`), the opening of a
/// forced call (`Row::forced`) and the grammar of a call (`constrain::call_grammar`) read a family's markup from its row alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Its name (`/v1/glyd/info`'s `tool_calls.reader`).
    pub name: String,
    /// Made from the chat template (`derive`), not written in the table.
    pub derived: bool,
    /// The marks of the thinking in the reply's own text, what opens it and what closes it (None: the family has no thinking). The closing one is what a thinking past
    /// its budget is ended with (`sched::Thinking`).
    pub reasoning: Option<(String, String)>,
    /// What a call is.
    pub call: Shape,
    /// What the template writes inside a block between its marks and what they hold (a new line): a forced call's opening writes it, and the grammar of a call.
    pub sep: String,
    /// The text between the reply's text and a block of calls, part of neither (DeepSeek-V4's two new lines).
    pub gap: String,
    /// A family whose replies are turns of a markup of its own (channels, messages, tags), read first by its reader (`reader::Reader`: the one turn reader of its
    /// row of the turn markups, `Turn::markup`, or Kimi-K3's tag parser), which puts the thinking between marks of its own (`reader::THINK`) and passes its calls on in `call`'s shape.
    pub turn: Option<Turn>,
    /// The markup of the calls as the model writes it, where the family's reader passes them on in another shape (`call`): the row its grammar is made from (Kimi-K3's
    /// tags, Gemma 4's function-call syntax).
    pub raw: Option<Box<Row>>,
}

/// The families whose turns have a markup of their own (`reader::ReaderKind`): Gemma 4's, Muse's and Inkling's are rows of the turn markups (`Turns`), read by the
/// one turn reader (`reader::Turned`); Kimi-K3's is a tag language read by code of its own (`xtml::Xtml`, see `Turn::markup`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Kimi-K3's tags (`xtml::Xtml`).
    Kimi,
    /// Gemma 4's thought channel and calls (`Turns::gemma`).
    Gemma,
    /// Muse's messages to a recipient (`Turns::muse`).
    Muse,
    /// Inkling's and Inkling 2's blocks (`Turns::inkling`).
    Inkling,
    /// Beam's channels (`Turns::beam`).
    Beam,
    /// AliceAI's thinking and calls (`Turns::alice`).
    Alice,
}

impl Turn {
    /// The family's row of the turn markups, None for Kimi-K3: its replies are a tag language, any tag `<|open|>NAME KEY="VALUE" ...<|sep|>` nested in
    /// another, a value escaped as XML's (`&quot;`), a call's index and an argument's type in attributes whose values change from call to call, and a
    /// call's arguments either typed tags or one tag of raw JSON; a part of the turn markups opens and closes at fixed marks, so its reader stays a tag
    /// parser of its own.
    pub fn markup(self) -> Option<Turns> {
        match self {
            Turn::Kimi => None,
            Turn::Gemma => Some(Turns::gemma()),
            Turn::Muse => Some(Turns::muse()),
            Turn::Inkling => Some(Turns::inkling()),
            Turn::Beam => Some(Turns::beam()),
            Turn::Alice => Some(Turns::alice()),
        }
    }
}

/// A row of the turn markups: how a family whose replies are parts of a markup of its own (channels, messages, blocks) sets its parts apart, read by the one
/// turn reader (`reader::Turned`), which puts the thinking between marks of its own (`reader::THINK`), the answer as text, and each call in the shape the family's row of
/// the table reads, and drops the rest of the markup. A new family whose turns are parts between fixed marks is a new row here, not a new reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turns {
    /// What stands between a reply's parts.
    pub between: Between,
    /// The marks that open a part, each with what the part holds.
    pub opens: Vec<(String, Part)>,
    /// The marks that close a part: the thinking's where text stands between the parts; any part's where a header does.
    pub closes: Vec<String>,
    /// Marks that carry nothing, dropped where they stand (where text stands between the parts).
    pub dropped: Vec<String>,
    /// The word a thinking part begins with that is the format's, dropped with the new line after it (Gemma 4's `thought`); empty where there is none.
    pub think_word: String,
    /// Where a part is named by its header (`Part::Named`): the key whose value names it, the value that names the thinking, and those that name the answer
    /// (a header without the key names the answer); any other value names a tool, and the part is a call.
    pub named: Option<(String, String, Vec<String>)>,
    /// Where a header has no key of `named`: the part a mark it holds names (Beam's `<|channel|>analysis` the thinking), the answer where none does.
    pub channels: Vec<(String, Part)>,
    /// What a header may begin with that is dropped (Muse's `<|start|>assistant`), the first that fits.
    pub header_leads: Vec<String>,
    /// A closing mark and the word after it that is dropped with it (Muse's `<|start|>` and `assistant`).
    pub close_word: Option<(String, String)>,
    /// The mark that ends the turn between parts, dropped (Inkling's end of sampling).
    pub stop: Option<String>,
    /// The mark every header begins with (Inkling's `<|message_model|>`): a call's name is the header's text after the last one, and text that no part holds
    /// at the reply's end, the mark dropped, is the answer. None: a header is all name, and text that no part holds is dropped.
    pub header: Option<String>,
    /// How a call's part is passed on.
    pub body: Body,
}

/// What stands between a reply's parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Between {
    /// The answer's text (Gemma 4's, whose answer is outside its channels).
    Text,
    /// A part's header, not shown: up to the mark that opens the part (Muse's messages, Inkling's blocks).
    Header,
}

/// What a part of a turn holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Think,
    Text,
    Call,
    /// Named by its header (`Turns::named`).
    Named,
}

/// How a call's part is passed on to the table's parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body {
    /// As it is, as it comes (Muse's ATEM block, which the family's row reads).
    AsIs,
    /// A JSON object of the name (key `name`) and the arguments (key `args`), written as a hermes call when its part closes, its arguments the text the model
    /// wrote, its name the header's where the object has none (Inkling's).
    Json { name: String, args: String },
    /// A function in the syntax of a `Shape::Func` row (`lead` before its name, `quote` around a text), its arguments ended by their closing brace, written as
    /// a hermes call as they come (Gemma 4's).
    Func { lead: String, quote: String },
    /// A call's name up to `name_end`, then its arguments, a JSON object written as they come and ended by their closing brace, written as a hermes call
    /// (AliceAI's `[TOOL_CALL_START]NAME` and a new line before the object, with no mark after it).
    Args { name_end: String },
    /// As the model wrote it, its header with the header's lead before its mark (`lead`, the lead the reader dropped), and `close` after the body: the
    /// family's row, derived from its template, reads it (Beam's `<|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|>` ...
    /// `<|call|>`).
    Header { lead: String, close: String },
}

impl Turns {
    /// Gemma 4's: its answer is text, its thinking the thought channel `<|channel>thought\n` ... `<channel|>`, a call the syntax of its `Shape::Func` row
    /// (`Row::gemma_calls`), and the marks of a turn's end and a tool's answer dropped.
    pub fn gemma() -> Turns {
        let calls = Row::gemma_calls();
        let Shape::Func { open, close, lead, quote } = calls.call else { unreachable!("Gemma 4's calls are a function syntax") };
        Turns {
            between: Between::Text,
            opens: vec![(s("<|channel>"), Part::Think), (open, Part::Call)],
            closes: vec![s("<channel|>")],
            dropped: vec![s("<|tool_response>"), s("<tool_response|>"), s("<turn|>"), s("<|turn>"), close],
            think_word: s("thought"),
            named: None,
            channels: Vec::new(),
            header_leads: Vec::new(),
            close_word: None,
            stop: None,
            header: None,
            body: Body::Func { lead, quote },
        }
    }

    /// Muse's ATEM: messages `[<|start|>assistant] to=RECIPIENT<|message|>BODY` ended by `<|eom|>`, `<|eot|>` or the next `<|start|>`; to `self` the thinking,
    /// to `user` the answer, to a tool a call, its `<atem:function_calls>` block passed on as it is (`Row::atem`).
    pub fn muse() -> Turns {
        Turns {
            between: Between::Header,
            opens: vec![(s("<|message|>"), Part::Named)],
            closes: vec![s("<|eom|>"), s("<|eot|>"), s("<|start|>")],
            dropped: Vec::new(),
            think_word: String::new(),
            named: Some((s("to="), s("self"), vec![String::new(), s("user")])),
            channels: Vec::new(),
            header_leads: vec![s("<|start|>assistant"), s("<|start|>")],
            close_word: Some((s("<|start|>"), s("assistant"))),
            stop: None,
            header: None,
            body: Body::AsIs,
        }
    }

    /// Beam's channels: messages `<|start|>assistant[ to=RECIPIENT]<|channel|>CHANNEL[ <|constrain|>xml]<|message|>BODY`, each ended by `<|end|>`, `<|call|>` or
    /// `<|return|>`; its generation prompt opens the first (`<|start|>assistant`). The `analysis` channel with no recipient is the thinking, `final` the
    /// answer, and a message to a tool a call, passed on as the model wrote it (`Body::Header`) for the row derived from its template.
    pub fn beam() -> Turns {
        Turns {
            between: Between::Header,
            opens: vec![(s("<|message|>"), Part::Named)],
            closes: vec![s("<|end|>"), s("<|call|>"), s("<|return|>"), s("<|start|>")],
            dropped: Vec::new(),
            think_word: String::new(),
            named: Some((s("to="), String::new(), Vec::new())),
            channels: vec![(s("<|channel|>analysis"), Part::Think), (s("<|channel|>final"), Part::Text)],
            header_leads: vec![s("<|start|>assistant"), s("<|start|>")],
            close_word: Some((s("<|start|>"), s("assistant"))),
            stop: None,
            header: None,
            body: Body::Header { lead: s(BEAM_LEAD), close: s("<|call|>") },
        }
    }

    /// AliceAI's: its answer is text, its thinking `[COT_START]` ... `[COT_END]`, and each call `[TOOL_CALL_START]NAME`, a new line and the arguments' JSON
    /// object, with no mark after it (the next call's mark, or the turn's end, follows).
    pub fn alice() -> Turns {
        Turns {
            between: Between::Text,
            opens: vec![(s("[COT_START]"), Part::Think), (s("[TOOL_CALL_START]"), Part::Call)],
            closes: vec![s("[COT_END]")],
            dropped: Vec::new(),
            think_word: String::new(),
            named: None,
            channels: Vec::new(),
            header_leads: Vec::new(),
            close_word: None,
            stop: None,
            header: None,
            body: Body::Args { name_end: s("\n") },
        }
    }

    /// Inkling's and Inkling 2's blocks, each `<|message_model|>` and a content mark, its body, `<|end_message|>`: the thinking, the answer's text (and the two
    /// content marks the release's response template reads as text), and a call `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`; the turn ends at
    /// `<|content_model_end_sampling|>`.
    pub fn inkling() -> Turns {
        use crate::reader::{INK_CALL, INK_END, INK_HEADER, INK_STOP, INK_TEXT, INK_THINK};
        Turns {
            between: Between::Header,
            opens: vec![
                (s(INK_THINK), Part::Think),
                (s(INK_TEXT), Part::Text),
                (s(INK_CALL), Part::Call),
                (s("<|content_tool_error|>"), Part::Text),
                (s("<|content_invoke_tool_text|>"), Part::Text),
            ],
            closes: vec![s(INK_END), s(INK_STOP)],
            dropped: Vec::new(),
            think_word: String::new(),
            named: None,
            channels: Vec::new(),
            header_leads: Vec::new(),
            close_word: None,
            stop: Some(s(INK_STOP)),
            header: Some(s(INK_HEADER)),
            body: Body::Json { name: s("name"), args: s("args") },
        }
    }
}

/// The shape of a call, with its marks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Each block one call, a JSON object of its name and arguments: `OPEN {"NAME": ..., "ARGS": {...}} CLOSE` (vLLM's `hermes`). `compact`: the template writes
    /// the object with no space after its colons and commas (`{"name":...,"args":...}`), as a forced call's opening and the call's grammar write it. `head`: the
    /// mark the call's name is written after before its block, the name then written again in the object (Inkling's `<|message_model|>NAME<|content_invoke_tool_json|>
    /// {"name":"NAME","args":{...}}<|end_message|>`), empty where there is none. A row with a head is a family's `raw` row only (as `Func`'s): the family's turn
    /// reader reads its blocks and passes each call on as a hermes one; the row is what a forced call's opening and the call's grammar are made from.
    Json { open: String, close: String, name: String, args: String, compact: bool, head: String },
    /// Blocks of functions of parameters (see `Tagged`).
    Tagged(Tagged),
    /// Each block one call, its name the text before its first key, then its keys and values: `OPEN NAME KEY k KEY_END VALUE v VALUE_END ... CLOSE` (GLM's); a value typed
    /// by the tool's schema, a call read whole when its block closes.
    Pairs { open: String, close: String, key: String, key_end: String, value: String, value_end: String },
    /// Each block one call, a function with its arguments in a syntax of the family's own: `OPEN LEAD NAME{key:value,...} CLOSE`, a string between `QUOTE` marks with nothing
    /// escaped, a key bare, a number, `true`, `false` and `null` bare, an object in braces and a list in brackets (Gemma 4's). The family's reader reads it and passes it on as
    /// a JSON call (`Body::Func`), so a row of this shape is only the markup as the model writes it (`Row::raw`): what the call's grammar is made from
    /// (constrain/func.rs, which writes a tool's schema in the syntax) and what a forced call's opening is written in.
    Func { open: String, close: String, lead: String, quote: String },
}

/// Blocks of functions of parameters: `OPEN FUNC name NAME_END PARAM key ... VALUE PARAM_END ... FUNC_END CLOSE` (the XML of Qwen3.5 and Nemotron 3, vLLM's
/// `qwen3_coder`; DeepSeek-V4's DSML; Muse's ATEM).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tagged {
    pub open: String,
    pub close: String,
    pub func: String,
    pub name_end: String,
    pub func_end: String,
    pub param: String,
    pub param_end: String,
    /// How a parameter's value is typed, and where its key ends.
    pub typing: Typing,
    /// A block holds one function (XML's: a forced call's opening writes the function's mark), not the reply's calls together (DSML's, ATEM's).
    pub one_per_block: bool,
    /// The functions stand in the reply with no block around them (MiniCPM5's `<function name="NAME">...</function>`): each function is a block of its own,
    /// whose marks are the function's (`open` is `func` and `close` is `func_end`).
    pub bare: bool,
    /// The marks a text value is written between where its characters would else be read as the markup's (MiniCPM5's `<![CDATA[` and `]]>`, around a value
    /// with a `<`, a `&` or a new line): not the value's, and taken off where a value is wholly between them.
    pub wrap: Option<(String, String)>,
}

/// How a parameter's value is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Typing {
    /// By the tool's schema (`typed`): `KEY{key_end}VALUE`; `trim`: the value loses one new line at each end.
    Schema { key_end: String, trim: bool },
    /// By a flag the parameter carries: `KEY{attr}FLAG{end}VALUE`, JSON where the flag is `json` and the value is JSON, else text (a forced call's grammar writes `text` for
    /// a text value, and `json` for another, or, where `json` is `{json-type}`, the JSON type of the value: `number`, `boolean`, `object` ...).
    Flag { attr: String, end: String, json: String, text: String },
}

fn s(t: &str) -> String {
    t.to_string()
}

/// What Beam's reader writes back before a call's header: the lead of a message to a tool, as the row derived from its template opens a call (`assistant to=`;
/// the `<|start|>` before it is the markup's, dropped).
pub const BEAM_LEAD: &str = "assistant";

impl Shape {
    /// The text that opens a block of calls.
    pub fn open(&self) -> &str {
        match self {
            Shape::Json { open, .. } | Shape::Pairs { open, .. } | Shape::Func { open, .. } => open,
            Shape::Tagged(t) => &t.open,
        }
    }

    /// The text that closes a block of calls.
    pub fn close(&self) -> &str {
        match self {
            Shape::Json { close, .. } | Shape::Pairs { close, .. } | Shape::Func { close, .. } => close,
            Shape::Tagged(t) => &t.close,
        }
    }

    /// The text a forced call's opening begins with after the row's gap: the mark the call's name is written after where the call has one before its block
    /// (`Json`'s `head`), else the block's opening.
    pub fn start(&self) -> &str {
        match self {
            Shape::Json { head, .. } if !head.is_empty() => head,
            s => s.open(),
        }
    }
}

impl Row {
    /// Qwen3's `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` (vLLM's `hermes`), what the readers of the families with a markup of their own write, and the
    /// row of a template that takes no tools. A template that names `<tool_call>` is served by it where the row derived from the template has its call and differs
    /// elsewhere (Granite Vision's, whose gap the derivation reads), or where no row can be derived; the row derived from Qwen3's is this one.
    pub fn hermes() -> Row {
        Row::plain(
            "hermes",
            Shape::Json { open: s("<tool_call>"), close: s("</tool_call>"), name: s("name"), args: s("arguments"), compact: false, head: String::new() },
        )
    }

    /// Qwen3.5's, Qwen3.6's, Qwen3.8's and Nemotron 3's `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` (vLLM's `qwen3_coder`), a value typed by the
    /// tool's schema. Not a row of the table: the row derived from each of these families' templates is this one and serves it
    /// (`families::every_template_is_derived_or_its_difference_listed`); kept as the markup the tests and the fuzz target read.
    pub fn xml() -> Row {
        Row::plain(
            "xml",
            Shape::Tagged(Tagged {
                open: s("<tool_call>"),
                close: s("</tool_call>"),
                func: s("<function="),
                name_end: s(">"),
                func_end: s("</function>"),
                param: s("<parameter="),
                param_end: s("</parameter>"),
                typing: Typing::Schema { key_end: s(">"), trim: true },
                one_per_block: true,
                bare: false,
                wrap: None,
            }),
        )
    }

    /// DeepSeek-V4's DSML: `<｜DSML｜tool_calls>`, in it `<｜DSML｜invoke name="NAME">`, in that `<｜DSML｜parameter name="KEY" string="true|false">VALUE</｜DSML｜parameter>`; the two new
    /// lines before the block are not text. Not a row of the table: the row derived from DeepSeek-V4's template is this one and serves it.
    pub fn dsml() -> Row {
        Row::dsml_of("｜DSML｜", "tool_calls")
    }

    /// DeepSeek-V4.1's DSML, as its release's template writes it: a space after the marks' `｜DSML｜`, and the block `calls`: `<｜DSML｜ calls>`, in it
    /// `<｜DSML｜ invoke name="NAME">`, in that `<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>`. Not a row of the table: the row
    /// derived from DeepSeek-V4.1's templates is this one and serves them (`families::every_template_is_derived_or_its_difference_listed`).
    pub fn dsml_v41() -> Row {
        Row::dsml_of("｜DSML｜ ", "calls")
    }

    /// DSML whose marks begin with `dsml` and whose block is `block`.
    fn dsml_of(dsml: &str, block: &str) -> Row {
        let mut r = Row::plain(
            "dsml",
            Shape::Tagged(Tagged {
                open: format!("<{dsml}{block}>"),
                close: format!("</{dsml}{block}>"),
                func: format!("<{dsml}invoke name=\""),
                name_end: s("\">"),
                func_end: format!("</{dsml}invoke>"),
                param: format!("<{dsml}parameter name=\""),
                param_end: format!("</{dsml}parameter>"),
                typing: Typing::Flag { attr: s("\" string=\""), end: s("\">"), json: s("false"), text: s("true") },
                one_per_block: false,
                bare: false,
                wrap: None,
            }),
        );
        r.gap = s("\n\n");
        r
    }

    /// Muse's ATEM: `<atem:function_calls>`, in it `<atem:invoke name="NAME">`, in that `<atem:parameter name="KEY">VALUE</atem:parameter>` (a string and a scalar as it is, a list and
    /// an object JSON; the value is not stripped).
    pub fn atem() -> Row {
        Row::plain(
            "atem",
            Shape::Tagged(Tagged {
                open: s("<atem:function_calls>"),
                close: s("</atem:function_calls>"),
                func: s("<atem:invoke name=\""),
                name_end: s("\">"),
                func_end: s("</atem:invoke>"),
                param: s("<atem:parameter name=\""),
                param_end: s("</atem:parameter>"),
                typing: Typing::Schema { key_end: s("\">"), trim: false },
                one_per_block: false,
                bare: false,
                wrap: None,
            }),
        )
    }

    /// GLM's `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>`, a value a string as it is or JSON (typed by the tool's schema). Not a
    /// row of the table: the row derived from GLM-5.3's templates is this one and serves them.
    pub fn glm() -> Row {
        let mut r = Row::plain(
            "glm",
            Shape::Pairs {
                open: s("<tool_call>"),
                close: s("</tool_call>"),
                key: s("<arg_key>"),
                key_end: s("</arg_key>"),
                value: s("<arg_value>"),
                value_end: s("</arg_value>"),
            },
        );
        r.sep = String::new();
        r
    }

    /// Ergo's `<ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>`, each call a block of its own written with nothing between the marks and the JSON, compact (its control
    /// tokens: a mark is read by its id where the tokenizer holds it as one, `Marks`); its thinking `<ctrl1>` ... `<ctrl2>` (`reasoning_of`), which the row derived
    /// from its template does not have (it takes the thinking's close from its open mark), so this row serves it.
    pub fn ergo() -> Row {
        let mut r = Row::plain(
            "ergo",
            Shape::Json { open: s("<ctrl3>"), close: s("<ctrl4>"), name: s("name"), args: s("arguments"), compact: true, head: String::new() },
        );
        r.sep = String::new();
        r
    }

    /// Kimi-K3's calls as the model writes them, for their grammar (its reader writes them as hermes ones): `<|open|>tools<|sep|>`, in it `<|open|>call tool="NAME" index="1"<|sep|>`,
    /// in that `<|open|>argument key="KEY" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>`, a string's value as it is and any other's JSON, its type JSON's word for it
    /// (`{json-type}`). The grammar writes each call's index as 1 (the reader does not read it).
    pub fn kimi_tags() -> Row {
        let mut r = Row::plain(
            "xtml",
            Shape::Tagged(Tagged {
                open: s("<|open|>tools<|sep|>"),
                close: s("<|close|>tools<|sep|>"),
                func: s("<|open|>call tool=\""),
                name_end: s("\" index=\"1\"<|sep|>"),
                func_end: s("<|close|>call<|sep|>"),
                param: s("<|open|>argument key=\""),
                param_end: s("<|close|>argument<|sep|>"),
                typing: Typing::Flag { attr: s("\" type=\""), end: s("\"<|sep|>"), json: s("{json-type}"), text: s("string") },
                one_per_block: false,
                bare: false,
                wrap: None,
            }),
        );
        r.sep = String::new();
        r
    }

    /// Gemma 4's calls as the model writes them, for their grammar and a forced call's opening (its reader writes them as hermes ones):
    /// `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3,more:{...},list:[...]}<tool_call|>`, nothing between the marks and the call.
    pub fn gemma_calls() -> Row {
        let mut r = Row::plain("gemma", Shape::Func { open: s("<|tool_call>"), close: s("<tool_call|>"), lead: s("call:"), quote: s("<|\"|>") });
        r.sep = String::new();
        r
    }

    /// The marks of a call, its block's and its parts', as one text (what a grammar writes as literals).
    pub fn marks(&self) -> String {
        match &self.call {
            Shape::Func { open, close, quote, .. } => format!("{open} {close} {quote}"),
            Shape::Json { open, close, head, .. } => format!("{head} {open} {close}"),
            Shape::Pairs { open, close, key, key_end, value, value_end } => format!("{open} {close} {key} {key_end} {value} {value_end}"),
            Shape::Tagged(t) => {
                let wrap = t.wrap.as_ref().map_or(String::new(), |(a, b)| format!(" {a} {b}"));
                format!("{} {} {} {} {} {} {}{wrap}", t.open, t.close, t.func, t.name_end, t.func_end, t.param, t.param_end)
            }
        }
    }

    /// The row a call's grammar is made from: the markup as the model writes it (`raw`), else the row's own.
    pub fn markup(&self) -> &Row {
        self.raw.as_deref().unwrap_or(self)
    }

    fn plain(name: &str, call: Shape) -> Row {
        Row { name: s(name), derived: false, reasoning: None, call, sep: s("\n"), gap: String::new(), turn: None, raw: None }
    }

    /// The written rows, each with the marks that tell its markup in a chat template (a template names them where it shows its model a call), in the order they are
    /// tried: the first that fits is the template's. A written row is kept where it says what the row derived from its family's template does not (Ergo's thinking's
    /// close, Granite Vision's gap kept as text) or where none can be derived (Muse's ATEM, whose calls are messages to a recipient); the rows the derivation finds
    /// for a family whose template it reads (`Row::xml`, `Row::glm`, `Row::dsml`, `Row::dsml_v41`; hermes for Qwen3's) are not here, or do not serve it: the derived
    /// row serves those families (`Row::of`).
    pub fn table() -> Vec<(&'static [&'static str], Row)> {
        vec![(&["<atem:function_calls>"], Row::atem()), (&["<ctrl3>", "<ctrl4>"], Row::ergo()), (&["<tool_call>"], Row::hermes())]
    }

    /// The row of a chat template, and why its tool calls are refused where they are. Kimi-K3's, Gemma 4's and Inkling's markup are read by their readers, which write
    /// their calls as hermes ones, with the markup as the model writes it (`raw`: Kimi-K3's tags, Gemma 4's function syntax, and Inkling's blocks, the row derived from
    /// its template) for the call's grammar and a forced call's opening. For a template that takes tools, the row derived from it (`Chat::derive_row`), but where the
    /// first row of the table whose marks the template names has the derived row's call and differs from it elsewhere (it says more than the derivation does), or
    /// where nothing can be derived and the template names the marks of a written row of a markup of its own (Ergo's); else none, the reason said. For a template
    /// that takes no tools, the table's row it names, else hermes. With the marks of the family's thinking (`reasoning_of`, or those the derivation found).
    pub fn of(template: &Chat) -> (Row, Option<String>) {
        let turn = if template.is_xtml() {
            Some(Turn::Kimi)
        } else if template.is_gemma() {
            Some(Turn::Gemma)
        } else if template.is_muse() {
            Some(Turn::Muse)
        } else if template.is_inkling() {
            Some(Turn::Inkling)
        } else if template.is_beam() {
            Some(Turn::Beam)
        } else if template.is_alice() {
            Some(Turn::Alice)
        } else {
            None
        };
        let written = match turn {
            Some(Turn::Kimi | Turn::Gemma | Turn::Inkling | Turn::Alice) => Some(Row::hermes()),
            // (Beam's calls are the row derived from its template, behind its reader)
            Some(Turn::Beam) => None,
            _ => Row::table().into_iter().find(|(marks, _)| marks.iter().all(|m| template.mentions(m))).map(|(_, r)| r),
        };
        let reads = matches!(turn, None | Some(Turn::Beam)) && template.mentions("tools");
        let (mut row, refused) = match (written, reads.then(|| template.derive_row())) {
            // (a family whose turns are read by its reader: its row is the reader's; Muse's ATEM; a template that takes no tools)
            (Some(w), None) => (w, None),
            (None, None) => (Row::hermes(), None),
            (Some(w), Some(Ok(d))) if d.call == w.call && (d.sep != w.sep || d.gap != w.gap || d.reasoning != reasoning_of(template, turn)) => (w, None),
            // (a row with a head is a family's raw row: no reader takes it alone)
            (_, Some(Ok(d))) if matches!(&d.call, Shape::Json { head, .. } if !head.is_empty()) => (
                Row::hermes(),
                Some(
                    "this model's chat template writes a call's name before the call's block, which the server reads only behind its family's own reader, \
                     so its tool calls cannot be read: a request with tools cannot be served here"
                        .to_string(),
                ),
            ),
            (_, Some(Ok(d))) => (d, None),
            // (nothing derived: a written row of a markup of its own its marks name (Ergo's control tokens); `<tool_call>` alone is not taken for hermes's, since
            // other markups write their calls in it too)
            (Some(w), Some(Err(_))) if w.name != "hermes" => (w, None),
            (_, Some(Err(why))) => (Row::hermes(), Some(why)),
        };
        match turn {
            Some(Turn::Kimi) => {
                row.name = s("xtml");
                row.raw = Some(Box::new(Row::kimi_tags()));
            }
            Some(Turn::Gemma) => {
                row.name = s("gemma");
                row.raw = Some(Box::new(Row::gemma_calls()));
            }
            // (AliceAI's reader passes its calls on as hermes ones; no row is made of its markup, so a call cannot be required of it: `Row::forces`)
            Some(Turn::Alice) => row.name = s("aliceai"),
            // (Inkling's reader passes its calls on as hermes ones; its markup as the model writes it, a call's name before its block and again inside it, is the
            // row derived from its template, where it is one of that form: the call's grammar and a forced call's opening are made from it, `Row::forces`)
            Some(Turn::Inkling) => {
                row.name = s("inkling");
                row.raw = template
                    .derive_row()
                    .ok()
                    .filter(|d| matches!(&d.call, Shape::Json { head, .. } if !head.is_empty()))
                    .map(|d| Box::new(Row { name: s("inkling"), reasoning: None, turn: None, ..d }));
            }
            _ => {}
        }
        row.turn = turn;
        if !row.derived || row.reasoning.is_none() || turn == Some(Turn::Beam) {
            row.reasoning = reasoning_of(template, turn);
        }
        (row, refused)
    }

    /// What the prompt gets after the generation prompt where the reply must be a call: the block's opening and, for a named function, the call's name and where its
    /// arguments begin (hermes: their key, the reply is then the arguments; the functions of parameters: the line after the name, the reply is then the parameters);
    /// where the reply names the function, the opening of a function where a block holds one. The model's words go on from there; those words are part of the reply's
    /// text for the parsers. A call whose name is written before its block (`Json`'s `head`): the head alone where the reply names the function (the model writes the
    /// name, the block's mark and the object), else the head, the name, the block's mark and the object up to the arguments. None where the choice forces no call.
    pub fn forced(&self, choice: &ToolChoice) -> Option<String> {
        let base = format!("{}{}{}", self.gap, self.call.open(), self.sep);
        let name = match choice {
            ToolChoice::Named(n) => Some(n.as_str()),
            ToolChoice::Required => None,
            _ => return None,
        };
        let key = |k: &str| py_dumps(&Value::from(k));
        Some(match (&self.call, name) {
            (Shape::Json { head, .. }, None) if !head.is_empty() => format!("{}{head}", self.gap),
            (Shape::Json { name: k, args, compact, head, open, .. }, Some(n)) if !head.is_empty() => {
                let (colon, comma) = if *compact { (":", ",") } else { (": ", ", ") };
                format!("{}{head}{n}{open}{}{{{}{colon}{}{comma}{}{colon}", self.gap, self.sep, key(k), key(n), key(args))
            }
            (Shape::Json { name: k, compact, .. }, None) => format!("{base}{{{}{}\"", key(k), if *compact { ":" } else { ": " }),
            (Shape::Json { name: k, args, compact, .. }, Some(n)) => {
                let (colon, comma) = if *compact { (":", ",") } else { (": ", ", ") };
                format!("{base}{{{}{colon}{}{comma}{}{colon}", key(k), key(n), key(args))
            }
            // (a function with no block around it: the block's opening is the function's mark, which the base writes)
            (Shape::Tagged(t), None) => format!("{base}{}", if t.one_per_block && !t.bare { t.func.as_str() } else { "" }),
            (Shape::Tagged(t), Some(n)) if t.bare => format!("{base}{n}{}{}", t.name_end, self.sep),
            (Shape::Tagged(t), Some(n)) => format!("{base}{}{n}{}{}", t.func, t.name_end, self.sep),
            (Shape::Pairs { .. }, None) => base,
            (Shape::Pairs { .. }, Some(n)) => format!("{base}{n}"),
            (Shape::Func { lead, .. }, None) => format!("{base}{lead}"),
            (Shape::Func { lead, .. }, Some(n)) => format!("{base}{lead}{n}{{"),
        })
    }

    /// What opens the thinking at the start of a reply, as the model writes it where its template leaves the opening to the model: what a prompt is given so that a
    /// reply held to a grammar thinks first (#568). `<think>` and a new line for the think-tag families; Gemma 4's thought channel, as its template opens it after a
    /// tool's answer; the head of Muse's message to itself. None for a family with no thinking, and for Kimi-K3, whose template opens its think channel itself.
    pub fn thinking_opening(&self) -> Option<&'static str> {
        match (self.turn, &self.reasoning) {
            (Some(Turn::Gemma), _) => Some(crate::reader::GEMMA_THINK),
            (Some(Turn::Muse), _) => Some(crate::reader::MUSE_THINK),
            (Some(Turn::Beam), _) => Some(crate::reader::BEAM_THINK),
            (Some(Turn::Alice), _) => Some("[COT_START]"),
            (None, Some((open, _))) if open == "<think>" => Some("<think>\n"),
            _ => None,
        }
    }

    /// Whether the family thinks unless it is told not to, with no switch in its template to open the thinking by (Muse: its reply begins with a message to itself
    /// or with one to the user, as the model chooses). The others think where their template says so.
    pub fn thinks_unasked(&self) -> bool {
        self.turn == Some(Turn::Muse)
    }

    /// What the family writes between the mark that closes its thinking and its answer, where the answer does not follow the mark at once: Kimi-K3's response
    /// channel opened, Muse's message to the user begun. A reply held to a grammar that waits for the thinking is given these after the mark, and the grammar holds
    /// from the token after them (`sched::Thinking::after`).
    pub fn answer_opening(&self) -> &'static str {
        match self.turn {
            Some(Turn::Kimi) => "<|open|>response<|sep|>",
            Some(Turn::Muse) => "<|start|>assistant to=user<|message|>",
            Some(Turn::Inkling) => "<|message_model|><|content_text|>",
            Some(Turn::Beam) => "<|start|>assistant<|channel|>final<|message|>",
            _ => "",
        }
    }

    /// Why a call cannot be required of the family, None where one can: an Inkling template from which no row of its calls' markup is derived (a call's name before
    /// its block and again inside it, `Row::of`), and AliceAI's (a name, a new line and the arguments' JSON, with no closing mark), so that no forced call's opening
    /// or call's grammar is made. Their calls are read where the model makes them of its own accord.
    pub fn forces(&self) -> Option<&'static str> {
        if self.turn == Some(Turn::Alice) {
            return Some(
                "this model's chat template writes its calls in a form the server makes no call's grammar from: tool_choice \"auto\" is served, a required or a named call is not",
            );
        }
        (self.turn == Some(Turn::Inkling) && self.raw.is_none())
            .then_some("this model's chat template writes its calls in a form the server does not derive a forced call's opening from: tool_choice \"auto\" is served, a required or a named call is not")
    }

    /// The canonical marks the reasoning split reads (`conv::Splitter`): a reader's own (`reader::THINK`), which no text has; the others' (`<think>` where none).
    pub fn split_marks(&self) -> (String, String) {
        match (&self.reasoning, self.turn) {
            (_, Some(_)) => (s(crate::reader::THINK), s(crate::reader::THOUGHT)),
            (Some((o, c)), None) => (o.clone(), c.clone()),
            _ => (s("<think>"), s("</think>")),
        }
    }
}

/// The marks of a row that are special tokens of the model's tokenizer (a family whose tokenizer has `<tool_call>` or `</think>` as one), matched by their ids as vLLM's
/// token-id terminals are: a mark is the token the model writes, not the same characters written as text, and it is read whether or not the reply's text leaves out the
/// special tokens. A call's grammar writes such a mark as its token (constrain.rs, `<[id]>`), the sampler finds it by its id (`constrain::Calls`), and the reader reads it
/// as a character of its own that no text has (`hide`: one of Unicode's noncharacters, U+FDD0 on), which a client is sent as the mark's name (`show`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Marks {
    /// Each special token the marks name: its name and id, the longest name first.
    ids: Vec<(String, u32)>,
}

/// The character the first mark read by its id stands for in the reader's text (`Marks::hide`): Unicode's noncharacters U+FDD0 to U+FDEF are a process's own.
pub const HIDDEN: u32 = 0xFDD0;

/// How many marks are read by their ids (the noncharacters from `HIDDEN`).
const HIDDEN_N: usize = 32;

impl Marks {
    /// The special tokens (`specials`: the tokenizer's, `Tok::special_tokens`) that the row's marks name: its calls' as the model writes them (`Row::markup`) and its
    /// thinking's.
    pub fn of(row: &Row, specials: &[(String, u32)]) -> Marks {
        let text = Marks::text(row);
        let mut ids: Vec<(String, u32)> = specials.iter().filter(|(n, _)| n.chars().count() > 1 && text.contains(n.as_str())).cloned().collect();
        ids.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        ids.truncate(HIDDEN_N);
        Marks { ids }
    }

    /// `of` for the special tokens the tokenizer `tok` reads in the row's marks: one that is only a part of a longer added token there is not a mark's
    /// (MiniCPM5's `/think` is special and a part of its `</think>`, an added token that is not: the model writes `</think>` as that one token, whose
    /// text closes the thinking).
    pub fn read_by(row: &Row, tok: &crate::tok::Tok) -> Marks {
        let Ok(read) = tok.encode_with(&Marks::text(row), false) else { return Marks::of(row, tok.special_tokens()) };
        let specials: Vec<(String, u32)> = tok.special_tokens().iter().filter(|(_, id)| read.contains(id)).cloned().collect();
        Marks::of(row, &specials)
    }

    /// The row's marks as one text: its calls' as the model writes them (`Row::markup`) and its thinking's.
    fn text(row: &Row) -> String {
        let text = row.markup().marks();
        match &row.reasoning {
            Some((o, c)) => format!("{text} {o} {c}"),
            None => text,
        }
    }

    /// The marks' special tokens, each name with its id.
    pub fn ids(&self) -> &[(String, u32)] {
        &self.ids
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn hidden(i: usize) -> char {
        char::from_u32(HIDDEN + i as u32).unwrap_or('\u{FFFD}')
    }

    /// Each mark's token and the character it reads as.
    pub fn chars(&self) -> Vec<(u32, char)> {
        self.ids.iter().enumerate().map(|(i, x)| (x.1, Marks::hidden(i))).collect()
    }

    /// `text` with each mark's name as its character: a row's marks, a forced call's opening and a stop string as the reader takes them.
    pub fn hide(&self, text: &str) -> String {
        if self.ids.is_empty() {
            return text.to_string();
        }
        let (mut out, mut rest) = (String::with_capacity(text.len()), text);
        'next: while let Some(c) = rest.chars().next() {
            for (i, (n, _)) in self.ids.iter().enumerate() {
                if let Some(r) = rest.strip_prefix(n.as_str()) {
                    out.push(Marks::hidden(i));
                    rest = r;
                    continue 'next;
                }
            }
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
        out
    }

    /// `text` with each mark's character as the mark's name (`keep`: the reply's text keeps the special tokens), or as nothing: what a client is sent.
    pub fn show(&self, text: &str, keep: bool) -> String {
        if self.ids.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        for c in text.chars() {
            match (c as u32).checked_sub(HIDDEN).and_then(|i| self.ids.get(i as usize)) {
                Some((n, _)) if keep => out.push_str(n),
                Some(_) => {}
                None => out.push(c),
            }
        }
        out
    }

    /// The row with its marks hidden (`hide`): the row a reply whose marks are their characters is read by.
    pub fn row(&self, row: &Row) -> Row {
        if self.ids.is_empty() {
            return row.clone();
        }
        let h = |t: &String| self.hide(t);
        let typing = |t: &Typing| match t {
            Typing::Schema { key_end, trim } => Typing::Schema { key_end: h(key_end), trim: *trim },
            Typing::Flag { attr, end, json, text } => Typing::Flag { attr: h(attr), end: h(end), json: json.clone(), text: text.clone() },
        };
        let call = match &row.call {
            Shape::Json { open, close, name, args, compact, head } => {
                Shape::Json { open: h(open), close: h(close), name: name.clone(), args: args.clone(), compact: *compact, head: h(head) }
            }
            Shape::Tagged(t) => Shape::Tagged(Tagged {
                open: h(&t.open),
                close: h(&t.close),
                func: h(&t.func),
                name_end: h(&t.name_end),
                func_end: h(&t.func_end),
                param: h(&t.param),
                param_end: h(&t.param_end),
                typing: typing(&t.typing),
                one_per_block: t.one_per_block,
                bare: t.bare,
                wrap: t.wrap.as_ref().map(|(a, b)| (h(a), h(b))),
            }),
            Shape::Pairs { open, close, key, key_end, value, value_end } => {
                Shape::Pairs { open: h(open), close: h(close), key: h(key), key_end: h(key_end), value: h(value), value_end: h(value_end) }
            }
            Shape::Func { open, close, lead, quote } => Shape::Func { open: h(open), close: h(close), lead: lead.clone(), quote: h(quote) },
        };
        Row {
            reasoning: row.reasoning.as_ref().map(|(o, c)| (h(o), h(c))),
            call,
            sep: h(&row.sep),
            gap: h(&row.gap),
            raw: row.raw.as_ref().map(|r| Box::new(self.row(r))),
            ..row.clone()
        }
    }
}

/// The marks of a family's thinking in its reply's own text, by the markup its chat template writes (None: the template has no thinking): `<think>` ... `</think>` (Qwen,
/// Nemotron, GLM, DeepSeek), Kimi-K3's think channel, Gemma 4's thought channel, Muse's message to itself, which ends as any of its messages does, and
/// Inkling's thinking block, which ends as any of its blocks does.
fn reasoning_of(chat: &Chat, turn: Option<Turn>) -> Option<(String, String)> {
    let pair = |o: &str, c: &str| Some((s(o), s(c)));
    match turn {
        Some(Turn::Kimi) => pair(crate::conv::XTML_THINK, "<|close|>think<|sep|>"),
        Some(Turn::Gemma) => pair("<|channel>", "<channel|>"),
        Some(Turn::Muse) => pair("self<|message|>", "<|eom|>"),
        Some(Turn::Inkling) => pair(crate::reader::INK_THINK, crate::reader::INK_END),
        Some(Turn::Beam) => pair(crate::reader::BEAM_THINK, "<|end|>"),
        Some(Turn::Alice) => pair("[COT_START]", "[COT_END]"),
        // (Ergo's control tokens around its thinking, which its template opens after the assistant's label)
        None if chat.mentions("<ctrl1>") && chat.mentions("<ctrl2>") => pair("<ctrl1>", "<ctrl2>"),
        None if chat.mentions("enable_thinking") || chat.mentions("<think>") || chat.mentions("</think>") => pair("<think>", "</think>"),
        None => None,
    }
}

/// How a request chooses among its tools.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    /// The tools are shown to the model and its text is not read for calls.
    None,
    Auto,
    /// The reply is a call: it begins with the call's opening.
    Required,
    /// The reply is a call of this function.
    Named(String),
}

/// A request's tools, as the chat template is given them, and how they are used.
#[derive(Clone, Debug)]
pub struct Tools {
    pub list: Vec<Value>,
    pub choice: ToolChoice,
    /// More than one call in a reply (`parallel_tool_calls`; false, or a named tool, keeps the first).
    pub parallel: bool,
}

/// A random id for a tool call, as vLLM writes them: `chatcmpl-tool-` and 16 hex digits.
pub fn new_id() -> String {
    format!("chatcmpl-tool-{:016x}", fresh_seed())
}

pub(crate) fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// The request's `tools` and `tool_choice` as vLLM reads them, or the message of its refusal. None where there are no tools. Each tool becomes what the template is given: `{"type": "function", "function":
/// {"name", "description", "parameters"}}` (a missing description or parameters as null, `strict` where given), as vLLM's own model dumps it.
pub fn tools_of(v: &Value) -> Result<Option<Tools>, String> {
    let choice = v.get("tool_choice").filter(|c| **c != Value::Null);
    let list = match v.get("tools") {
        None | Some(Value::Null) => {
            return match choice {
                Some(Value::String(s)) if s == "none" => Ok(None),
                Some(_) => Err("When using `tool_choice`, `tools` must be set.".to_string()),
                None => Ok(None),
            }
        }
        Some(Value::Array(a)) if a.is_empty() => {
            return Err("`tools` must not be an empty array. Either provide at least one tool or omit the field entirely.".to_string())
        }
        Some(Value::Array(a)) => a,
        Some(_) => return Err("`tools` must be a list.".to_string()),
    };
    let mut out = Vec::new();
    for t in list {
        let ty = t.get("type").and_then(Value::as_str).unwrap_or("function");
        let f = t.get("function").filter(|f| matches!(f, Value::Object(_)));
        let (true, Some(f)) = (ty == "function", f) else { return Err("each of `tools` is {\"type\": \"function\", \"function\": {...}}".to_string()) };
        let Some(name) = f.get("name").and_then(Value::as_str) else { return Err("a tool's function needs a `name`".to_string()) };
        let mut pairs = vec![
            ("name", Value::from(name)),
            ("description", f.get("description").cloned().filter(|d| matches!(d, Value::String(_))).unwrap_or(Value::Null)),
            ("parameters", f.get("parameters").cloned().filter(|p| matches!(p, Value::Object(_))).unwrap_or(Value::Null)),
        ];
        if let Some(b @ Value::Bool(_)) = f.get("strict") {
            pairs.push(("strict", b.clone()));
        }
        out.push(obj(vec![("type", Value::from("function")), ("function", obj(pairs))]));
    }
    let names: Vec<&str> = out.iter().filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str)).collect();
    let choice = match choice {
        None => ToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            other => return Err(format!("Invalid value for `tool_choice`: {other}! Only named tools, \"none\", \"auto\" or \"required\" are supported.")),
        },
        Some(c @ Value::Object(_)) => {
            let correct = "Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`";
            let Some(f @ Value::Object(_)) = c.get("function") else {
                return Err(format!("Invalid value for `function`: `{}` in `tool_choice`! {correct}", c.get("function").map_or("None".to_string(), py_dumps)));
            };
            let Some(n) = f.get("name") else { return Err(format!("Expected field `name` in `function` in `tool_choice`! {correct}")) };
            match n.as_str() {
                Some(n) if !n.is_empty() => {
                    if !names.contains(&n) {
                        return Err("The tool specified in `tool_choice` does not match any of the specified `tools`".to_string());
                    }
                    ToolChoice::Named(n.to_string())
                }
                _ => return Err(format!("Invalid `name` in `function`: `{}` in `tool_choice`! {correct}", py_dumps(n))),
            }
        }
        Some(other) => {
            return Err(format!("Invalid value for `tool_choice`: {}! Only named tools, \"none\", \"auto\" or \"required\" are supported.", py_dumps(other)))
        }
    };
    // a named tool is one call to it, as vLLM's guided decoding makes it
    let parallel = !matches!(choice, ToolChoice::Named(_)) && v.get("parallel_tool_calls").and_then(Value::as_bool) != Some(false);
    Ok(Some(Tools { list: out, choice, parallel }))
}

/// What a request's messages carry besides their text, for a model that reads it (`server::messages_for`): whether the model reads images (`sees`) and
/// clips of audio (`hears`), and each image's URL and each clip's source in the order of their parts (each kind apart).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Media {
    pub sees: bool,
    pub hears: bool,
    pub images: Vec<String>,
    pub clips: Vec<Sound>,
}

/// A clip as a message part gives it: `input_audio`'s `data` (base64 of the file; OpenAI's `format` is not needed, the bytes say what they are), or a
/// URL (a data: URL, or http(s): `audio_url`'s `url`, or `input_audio`'s `data` or `url` given as one).
#[derive(Clone, Debug, PartialEq)]
pub enum Sound {
    Data(String),
    Url(String),
}

/// The clip of an `input_audio` or `audio_url` part (`ty`), else what is missing, in words.
fn sound_of(p: &Value, ty: &str) -> Result<Sound, String> {
    let field = p.get(ty);
    let s = match ty {
        "input_audio" => field.and_then(|a| a.get("data").or_else(|| a.get("url"))).and_then(Value::as_str).ok_or("an input_audio part with no data")?,
        _ => field.and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str))).ok_or("an audio_url part with no url")?,
    };
    let t = s.trim_start();
    Ok(if ty == "audio_url" || t.starts_with("data:") || t.starts_with("http://") || t.starts_with("https://") {
        Sound::Url(s.to_string())
    } else {
        Sound::Data(s.to_string())
    })
}

/// The text of the content parts of a message, joined by a new line as vLLM joins them for a template that reads a string; a part that is not text is refused (the model reads text).
/// Where the model reads images (`media`'s `sees`), an image part (`image_url`: a URL, or an object with one) is the template's place for an image, its URL pushed to the images; where
/// it reads audio (`hears`), an `input_audio` or `audio_url` part is the place for a clip (`audio_place`), its source pushed to the clips; a message with either has its parts joined as
/// the template joins a list of them (with nothing between). A message whose text has the places for its images already, as many as its image parts (`<PAGE><image>` as Unlimited
/// OCR 2's readers have a client write it), keeps them where it wrote them, as vLLM adds the missing ones alone.
fn parts_text(parts: &[Value], mut media: Option<&mut Media>) -> Result<String, String> {
    let mut texts = Vec::new();
    let mut saw_media = false;
    // (the image parts, by their place among the texts)
    let mut images = Vec::new();
    for p in parts {
        match p {
            Value::String(s) => texts.push(s.as_str()),
            Value::Object(_) => {
                let ty = p.get("type").and_then(Value::as_str).unwrap_or(if p.get("text").is_some() { "text" } else { "" });
                if let Some(m) = media.as_deref_mut() {
                    if ty == "image_url" && m.sees {
                        let url = p
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                            .ok_or("an image_url part with no url")?;
                        m.images.push(url.to_string());
                        images.push(texts.len());
                        texts.push(image_place());
                        saw_media = true;
                        continue;
                    }
                    if matches!(ty, "input_audio" | "audio_url") && m.hears {
                        m.clips.push(sound_of(p, ty)?);
                        texts.push(audio_place());
                        saw_media = true;
                        continue;
                    }
                }
                if ty != "text" {
                    let reads = match media.as_deref().map(|m| (m.sees, m.hears)) {
                        Some((true, true)) => ", image_url and input_audio parts",
                        Some((true, false)) => " and image_url parts",
                        Some((false, true)) => " and input_audio parts",
                        _ => " only",
                    };
                    return Err(format!("a message part of type {ty:?}: this model reads text{reads}{}", crate::dynamic::media_off_note()));
                }
                texts.push(p.get("text").and_then(Value::as_str).ok_or("a text part with no text")?);
            }
            _ => return Err("a message part that is not an object".to_string()),
        }
    }
    let own: Vec<&str> = texts.iter().enumerate().filter(|(i, _)| !images.contains(i)).map(|(_, t)| *t).collect();
    if !images.is_empty() && own.iter().map(|t| t.matches(image_place()).count()).sum::<usize>() == images.len() {
        return Ok(own.join(if own.contains(&audio_place()) { "" } else { "\n" }));
    }
    Ok(texts.join(if saw_media { "" } else { "\n" }))
}

/// How the line begins that Claude Code writes before its system prompt for its own provider. The rest of it is a list, `cc_version=2.1.358.71e; cc_entrypoint=sdk-cli;`: every name begins
/// with `cc`, no value has a space, each pair ends with `;`. The prompt comes right behind the last one, on the next line, or in a block of its own. The end of `cc_version` is another in
/// each session; `cch=a5145;`, which other releases write, is another in each request.
const CLIENT_LINE: &str = "x-anthropic-billing-header:";

/// What follows the client's line (`CLIENT_LINE`) in `text`, without the line end between the two. None where the text does not begin with the line, or where its list is not as expected:
/// then all of the text is the prompt's.
fn after_client_line(text: &str) -> Option<&str> {
    let mut rest = text.strip_prefix(CLIENT_LINE)?;
    let mut pairs = 0;
    loop {
        // (another pair: a name of the client's, or any name after `; `, where the list goes on. Anything else is the prompt)
        let next = rest.trim_start_matches(' ');
        let name = next.split_once('=').map(|(n, _)| n).filter(|n| !n.is_empty() && n.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_')));
        let Some(name) = name.filter(|n| n.starts_with("cc") || next.len() < rest.len()) else { break };
        let (value, after) = next[name.len() + 1..].split_once(';')?;
        if !name.starts_with("cc") || value.contains(char::is_whitespace) {
            return None;
        }
        (rest, pairs) = (after, pairs + 1);
    }
    (pairs > 0).then(|| rest.strip_prefix('\n').unwrap_or(rest))
}

/// The request `v` without the client's line (`CLIENT_LINE`) where its system prompt, the first message, begins with it; None where it does not. The line says nothing to a model and
/// changes where the prompt behind it does not: a session that kept it shared its first few tokens with the one before and no more, and read the agent's instructions and tools again. It
/// comes on Anthropic's route, and on chat completions from a gateway that made one of such a request.
pub fn without_client_line(v: &Value) -> Option<Value> {
    let messages = v.get("messages")?.as_array()?;
    let first = messages.first().filter(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")))?;
    // (a part, or a message, that was the line alone goes with it)
    let content = match first.get("content")? {
        Value::Array(parts) => {
            let left = after_client_line(parts.first().and_then(|p| p.as_str().or_else(|| p.get("text").and_then(Value::as_str)))?)?;
            let left = Some(left).filter(|t| !t.is_empty()).map(|t| obj(vec![("type", Value::from("text")), ("text", Value::from(t))]));
            Some(left.into_iter().chain(parts[1..].iter().cloned()).collect::<Vec<_>>()).filter(|p| !p.is_empty()).map(Value::Array)
        }
        c => Some(after_client_line(c.as_str()?)?).filter(|t| !t.is_empty()).map(Value::from),
    };
    let set = |v: &Value, key: &str, to: Value| match v {
        Value::Object(fields) => Value::Object(fields.iter().map(|(k, x)| (k.clone(), if k == key { to.clone() } else { x.clone() })).collect()),
        v => v.clone(),
    };
    let first = match content {
        None if messages.len() > 1 => None,
        c => Some(set(first, "content", c.unwrap_or(Value::from("")))),
    };
    Some(set(v, "messages", Value::Array(first.into_iter().chain(messages[1..].iter().cloned()).collect())))
}

/// Each message of the request that was given as parts of text alone (strings, or `{"type": "text", "text": ...}`; one part or more): those parts, each
/// as `{"type": "text", "text": ...}`. None for a message given as a string, as nothing, or with a part that is not text (an image's place is written
/// into the flattened text, `parts_text`).
pub fn text_parts(v: &Value) -> Vec<Option<Vec<Value>>> {
    fn part(p: &Value) -> Option<&str> {
        match p {
            Value::String(s) => Some(s.as_str()),
            Value::Object(_) if p.get("type").and_then(Value::as_str).is_none_or(|t| t == "text") => p.get("text").and_then(Value::as_str),
            _ => None,
        }
    }
    let of = |m: &Value| match m.get("content") {
        Some(Value::Array(parts)) if !parts.is_empty() => {
            parts.iter().map(|p| part(p).map(|t| obj(vec![("type", Value::from("text")), ("text", Value::from(t))]))).collect::<Option<Vec<Value>>>()
        }
        _ => None,
    };
    v.get("messages").and_then(Value::as_array).map(|l| l.iter().map(of).collect()).unwrap_or_default()
}

/// Each message of the request that was given as parts with an image among them, every part text or an image (`image_url`): those parts as a
/// template reads typed parts, a text as `{"type": "text", "text": ...}` and an image as `{"type": "image"}`. None for any other message.
pub fn image_parts(v: &Value) -> Vec<Option<Vec<Value>>> {
    media_parts(v, true, false)
}

/// `image_parts` of the kinds asked for: images (`images`: an `image_url` part a `{"type": "image"}`) and clips (`audio`: an `input_audio` or
/// `audio_url` part a `{"type": "audio"}`). Each message given as parts with one of them among them, every part text or one of them; None for any other.
pub fn media_parts(v: &Value, images: bool, audio: bool) -> Vec<Option<Vec<Value>>> {
    let kind = |p: &Value| -> Option<&'static str> {
        match p.get("type").and_then(Value::as_str) {
            Some("image_url") if images => Some("image"),
            Some("input_audio" | "audio_url") if audio => Some("audio"),
            _ => None,
        }
    };
    let part = |p: &Value| -> Option<Value> {
        match p {
            Value::String(s) => Some(obj(vec![("type", Value::from("text")), ("text", Value::from(s.as_str()))])),
            Value::Object(_) => match p.get("type").and_then(Value::as_str).unwrap_or(if p.get("text").is_some() { "text" } else { "" }) {
                "text" => p.get("text").and_then(Value::as_str).map(|t| obj(vec![("type", Value::from("text")), ("text", Value::from(t))])),
                _ => kind(p).map(|k| obj(vec![("type", Value::from(k))])),
            },
            _ => None,
        }
    };
    let of = |m: &Value| match m.get("content") {
        Some(Value::Array(parts)) if parts.iter().any(|p| kind(p).is_some()) => parts.iter().map(part).collect::<Option<Vec<Value>>>(),
        _ => None,
    };
    v.get("messages").and_then(Value::as_array).map(|l| l.iter().map(of).collect()).unwrap_or_default()
}

/// A clip's place in the text for the model served: its audio tower's (`audio::Hearing::place`, Muse Spark's `<|audio|>`).
pub fn audio_place() -> &'static str {
    crate::audio::PREP.get().map_or("<|audio|>", |h| h.place)
}

/// An image's place in the text as Qwen's chat templates write it: the image's tokens are the one `<|image_pad|>` token repeated (the server's, once the image is read).
pub const IMAGE_PLACE: &str = crate::runtime::kinds::QWEN_IMAGE_PLACE;

/// An image's place in the text for the model served: its tower's own (`vision::Prep::place`), Qwen's where no model that reads images is loaded.
pub fn image_place() -> &'static str {
    crate::vision::PREP.get().map_or(IMAGE_PLACE, |p| p.place)
}

/// An assistant's tool call as the template reads it: the arguments an object (a string is read as JSON; one that is not an object, or not JSON, is an empty object, as vLLM does so that a conversation with a bad
/// turn can go on).
fn call_for_template(c: &Value) -> Result<Value, String> {
    let Value::Object(pairs) = c else { return Err("assistant tool_calls entries must be objects.".to_string()) };
    let f = c.get("function").filter(|f| matches!(f, Value::Object(_)));
    if c.get("type").and_then(Value::as_str).unwrap_or("function") != "function" || f.is_none() {
        return Err("chat completions only support assistant tool_calls of type 'function'.".to_string());
    }
    let args = match f.and_then(|f| f.get("arguments")) {
        Some(Value::String(s)) if !s.is_empty() => json::parse(s).ok().filter(|v| matches!(v, Value::Object(_))).unwrap_or(Value::Object(vec![])),
        Some(o @ Value::Object(_)) => o.clone(),
        _ => Value::Object(vec![]),
    };
    let Some(Value::Object(fp)) = f else { unreachable!() };
    let mut fp = fp.clone();
    match fp.iter_mut().find(|(k, _)| k == "arguments") {
        Some(e) => e.1 = args,
        None => fp.push(("arguments".to_string(), args)),
    }
    Ok(Value::Object(pairs.iter().map(|(k, x)| if k == "function" { (k.clone(), Value::Object(fp.clone())) } else { (k.clone(), x.clone()) }).collect()))
}

/// The request's messages as the chat template reads them (as vLLM makes them): `content` a string (null is empty, text parts are joined by new lines), an assistant's `tool_calls` with their arguments as objects
/// (an empty list is none), its thinking as `reasoning_content` and `reasoning` both, a tool message's `tool_call_id`, and a `name`.
pub fn template_messages(v: &Value) -> Result<Vec<Value>, String> {
    template_messages_with(v, None)
}

/// `template_messages` where the model reads images or audio too: their places in the messages' text, their URLs and clips pushed to `media` in order (a system message may have
/// none, as the template has it).
pub fn template_messages_with(v: &Value, mut media: Option<&mut Media>) -> Result<Vec<Value>, String> {
    let list = v.get("messages").and_then(Value::as_array).ok_or("no messages")?;
    if list.is_empty() {
        return Err("no messages".to_string());
    }
    let mut out = Vec::new();
    for m in list {
        if !matches!(m, Value::Object(_)) {
            return Err("a message that is not an object".to_string());
        }
        let role = m.get("role").and_then(Value::as_str).ok_or("a message with no role")?;
        let content = match m.get("content") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let count = |m: Option<&Media>| m.map_or((0, 0), |m| (m.images.len(), m.clips.len()));
                let before = count(media.as_deref());
                let t = parts_text(parts, media.as_deref_mut())?;
                let after = count(media.as_deref());
                if role == "system" && after.0 > before.0 {
                    return Err("System message cannot contain images.".to_string());
                }
                if role == "system" && after.1 > before.1 {
                    return Err("System message cannot contain audio.".to_string());
                }
                t
            }
            Some(_) => return Err("a message whose content is not text".to_string()),
        };
        let mut o = vec![("role", Value::from(role)), ("content", Value::String(content))];
        if role == "assistant" {
            if let Some(Value::Array(calls)) = m.get("tool_calls") {
                if !calls.is_empty() {
                    o.push(("tool_calls", Value::Array(calls.iter().map(call_for_template).collect::<Result<_, _>>()?)));
                }
            }
            if let Some(r) = m.get("reasoning").or_else(|| m.get("reasoning_content")).and_then(Value::as_str) {
                o.push(("reasoning", Value::from(r)));
                o.push(("reasoning_content", Value::from(r)));
            }
        }
        if role == "tool" {
            if let Some(id) = m.get("tool_call_id") {
                o.push(("tool_call_id", id.clone()));
            }
        }
        if let Some(n @ Value::String(_)) = m.get("name") {
            o.push(("name", n.clone()));
        }
        out.push(obj(o));
    }
    Ok(out)
}

/// A tool call read from a reply: the function and its arguments as the JSON text a client parses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub name: String,
    pub arguments: String,
}

/// What a whole reply holds: whether it called tools, the calls, and the text before the first (None where it is empty or only white space).
#[derive(Clone, Debug, PartialEq)]
pub struct Extracted {
    pub called: bool,
    pub calls: Vec<Call>,
    pub content: Option<String>,
}

/// The reply's tool calls, read by the model's row (`tools`: the request's, for the types of a parameter's value), and the text before the first.
pub fn extract(text: &str, row: &Row, tools: &[Value]) -> Extracted {
    let mut e = match &row.call {
        Shape::Json { open, close, name, args, .. } => extract_json(text, open, close, name, args),
        Shape::Tagged(t) => extract_tagged(text, tools, t, &row.gap),
        Shape::Pairs { .. } => extract_pairs(text, tools, &row.call),
        // (the markup as the model writes it: its reader reads it, and what the reader writes is read by the row the reader names)
        Shape::Func { .. } => Extracted { called: false, calls: vec![], content: Some(text.to_string()) },
    };
    for c in &mut e.calls {
        c.name = known_name(&c.name, tools);
    }
    e
}

/// A call's name as the request's tools have it: the model's own where it is one of them, else without a `functions.` namespace where that one is (a model made to
/// begin a call at once, with no thinking first, can write OpenAI's: Nemotron 3.5 Lightning with `tool_choice` required), else as written.
fn known_name(name: &str, tools: &[Value]) -> String {
    let has = |n: &str| tools.iter().filter_map(|t| t.get("function")).any(|f| f.get("name").and_then(Value::as_str) == Some(n));
    match name.strip_prefix("functions.") {
        Some(s) if !has(name) && has(s) => s.to_string(),
        _ => name.to_string(),
    }
}

/// The reply's tool calls, as vLLM's hermes parser reads them from the whole text: every block (from `open` to its `close`, or to the end) is JSON with a name (`name_key`)
/// and arguments (`args_key`), the arguments written again as Python's `json.dumps` writes them. If one block is not that, there are no calls and all the text is content, and
/// nothing fails.
fn extract_json(text: &str, open: &str, close: &str, name_key: &str, args_key: &str) -> Extracted {
    let plain = || Extracted { called: false, calls: vec![], content: Some(text.to_string()) };
    let Some(first) = text.find(open) else { return plain() };
    let (mut calls, mut pos) = (Vec::new(), 0);
    while let Some(r) = text[pos..].find(open) {
        let from = pos + r + open.len();
        let (block, next) = match text[from..].find(close) {
            Some(e) => (&text[from..from + e], from + e + close.len()),
            None => (&text[from..], text.len()),
        };
        pos = next;
        let Ok(v) = json::parse(block) else { return plain() };
        let (Some(name), Some(args)) = (v.get(name_key).and_then(Value::as_str), v.get(args_key)) else { return plain() };
        calls.push(Call { name: name.to_string(), arguments: py_dumps(args) });
    }
    let content = Some(text[..first].to_string()).filter(|c| !c.trim().is_empty());
    Extracted { called: true, calls, content }
}

/// The blocks of `text` from `open` to `close`: each one's inside (to its close, or to the end: not closed), where it starts and ends.
fn blocks_of<'a>(text: &'a str, open: &str, close: &str) -> Vec<(usize, usize, &'a str, bool)> {
    let (mut out, mut pos) = (Vec::new(), 0);
    while let Some(r) = text[pos..].find(open) {
        let (from, at) = (pos + r, pos + r + open.len());
        match text[at..].find(close) {
            Some(e) => {
                out.push((from, at + e + close.len(), &text[at..at + e], true));
                pos = at + e + close.len();
            }
            None => {
                out.push((from, text.len(), &text[at..], false));
                break;
            }
        }
    }
    out
}

/// A block's call where the call is keys and values (`Shape::Pairs`): its name (the text before the first key) and its arguments, each value typed by the tool's schema as an
/// XML call's are; None where it has no name or a key without its value.
fn pairs_call(block: &str, tools: &[Value], shape: &Shape) -> Option<Call> {
    let Shape::Pairs { key: k_open, key_end, value: v_open, value_end, .. } = shape else { return None };
    let (name, mut rest) = match block.find(k_open.as_str()) {
        Some(i) => (block[..i].trim(), &block[i..]),
        None => (block.trim(), ""),
    };
    if name.is_empty() || name.contains('<') {
        return None;
    }
    let name = known_name(name, tools);
    let props = properties(tools, &name);
    let mut items: Vec<(String, String)> = Vec::new();
    while let Some(k0) = rest.find(k_open.as_str()) {
        let after = &rest[k0 + k_open.len()..];
        let ke = after.find(key_end.as_str())?;
        let key = after[..ke].trim().to_string();
        let after = &after[ke + key_end.len()..];
        let v0 = after.find(v_open.as_str())? + v_open.len();
        let ve = after[v0..].find(value_end.as_str())?;
        let item = typed(after[v0..v0 + ve].trim_matches('\n'), props.and_then(|p| p.get(&key)));
        match items.iter_mut().find(|(k, _)| *k == key) {
            Some(x) => x.1 = item,
            None => items.push((key, item)),
        }
        rest = &after[v0 + ve + value_end.len()..];
    }
    let args = items.iter().map(|(k, v)| format!("{}: {v}", py_dumps(&Value::from(k.as_str())))).collect::<Vec<_>>().join(", ");
    Some(Call { name, arguments: format!("{{{args}}}") })
}

/// The reply's calls of keys and values: every block that is one (else all the text is content, as for the other shapes), and the text before the first.
fn extract_pairs(text: &str, tools: &[Value], shape: &Shape) -> Extracted {
    let plain = || Extracted { called: false, calls: vec![], content: Some(text.to_string()) };
    let blocks = blocks_of(text, shape.open(), shape.close());
    let Some(first) = blocks.first().map(|b| b.0) else { return plain() };
    let mut calls = Vec::new();
    for (_, _, inner, _) in &blocks {
        let Some(c) = pairs_call(inner, tools, shape) else { return plain() };
        calls.push(c);
    }
    let content = Some(text[..first].to_string()).filter(|c| !c.trim().is_empty());
    Extracted { called: true, calls, content }
}

/// The `properties` of the parameters of the tool `name` among a request's tools (None: there is no such tool, or its schema lists none).
fn properties<'a>(tools: &'a [Value], name: &str) -> Option<&'a Value> {
    let f = tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Value::as_str) == Some(name))?;
    f.get("parameters")?.get("properties")
}

/// A parameter's text as the JSON text of its value, typed by the parameter's schema (`schema`) as vLLM's `qwen3_coder` parser types it: `null` in any case is null; a string, and a parameter with no schema (it, or its function,
/// is not among the tools), stay text; an integer or a number is read where it is one (else it stays text; a number with no fraction is an integer); a boolean is true for `true` in any case and false for any other text;
/// an object, an array, an `anyOf` and any other type are read as JSON where the text is JSON, else as a Python literal where it is one (vLLM's `ast.literal_eval`: a template
/// that prints a value as Jinja does writes a list or a dict so, `['a', 'b']`), else they stay text.
fn typed(v: &str, schema: Option<&Value>) -> String {
    let text = || py_dumps(&Value::from(v));
    if v.to_lowercase() == "null" {
        return "null".to_string();
    }
    let Some(schema) = schema else { return text() };
    let ty = type_word(schema);
    let starts = |words: &[&str]| words.iter().any(|w| ty.starts_with(w));
    if is_text(schema) {
        text()
    } else if starts(&["int", "uint", "long", "short", "unsigned"]) {
        v.trim().parse::<i128>().map_or_else(|_| text(), |n| n.to_string())
    } else if starts(&["num", "float"]) {
        match v.trim().parse::<f64>() {
            Ok(f) if f.is_finite() && f.fract() == 0.0 => format!("{:.0}", f + 0.0), // (+ 0.0: -0.0 is written 0, as Python's int writes it)
            Ok(f) if f.is_finite() => f.to_string(),
            _ => text(),
        }
    } else if ["boolean", "bool", "binary"].contains(&ty.as_str()) {
        (v.to_lowercase() == "true").to_string()
    } else {
        json::parse(v).ok().or_else(|| py_literal(v)).map_or_else(text, |j| py_dumps(&j))
    }
}

/// A Python literal as JSON, where the whole text is one: a dict (its keys strings or numbers), a list or a tuple, a string in single or double quotes,
/// a number as JSON writes one, `True`, `False` and `None`; nested at most 64 deep. None for anything else (an expression, a set, bytes).
pub fn py_literal(text: &str) -> Option<Value> {
    fn ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }
    fn string(t: &str, i: &mut usize) -> Option<String> {
        let b = t.as_bytes();
        let q = b[*i];
        *i += 1;
        let mut out = String::new();
        loop {
            let c = t[*i..].chars().next()?;
            *i += c.len_utf8();
            match c {
                c if c as u32 == q as u32 => return Some(out),
                '\\' => {
                    let e = t[*i..].chars().next()?;
                    *i += e.len_utf8();
                    let hex = |i: &mut usize, n: usize| -> Option<char> {
                        let h = t.get(*i..*i + n)?;
                        *i += n;
                        char::from_u32(u32::from_str_radix(h, 16).ok()?)
                    };
                    out.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '0' => '\0',
                        'x' => hex(i, 2)?,
                        'u' => hex(i, 4)?,
                        'U' => hex(i, 8)?,
                        '\\' | '\'' | '"' => e,
                        '\n' => continue,
                        _ => return None,
                    });
                }
                '\n' => return None,
                c => out.push(c),
            }
        }
    }
    fn value(t: &str, i: &mut usize, depth: usize) -> Option<Value> {
        let b = t.as_bytes();
        ws(b, i);
        if depth > 64 || *i >= b.len() {
            return None;
        }
        let word = |i: &mut usize, w: &str, v: Value| -> Option<Value> {
            t[*i..].starts_with(w).then(|| {
                *i += w.len();
                v
            })
        };
        match b[*i] {
            b'\'' | b'"' => string(t, i).map(Value::String),
            b'T' => word(i, "True", Value::Bool(true)),
            b'F' => word(i, "False", Value::Bool(false)),
            b'N' => word(i, "None", Value::Null),
            open @ (b'[' | b'(' | b'{') => {
                let close = match open {
                    b'[' => b']',
                    b'(' => b')',
                    _ => b'}',
                };
                *i += 1;
                let (mut items, mut pairs) = (Vec::new(), Vec::new());
                loop {
                    ws(b, i);
                    if b.get(*i) == Some(&close) {
                        *i += 1;
                        break;
                    }
                    let v = value(t, i, depth + 1)?;
                    if open == b'{' {
                        let key = match v {
                            Value::String(k) => k,
                            Value::Number(n) => n,
                            _ => return None,
                        };
                        ws(b, i);
                        (b.get(*i) == Some(&b':')).then_some(())?;
                        *i += 1;
                        pairs.push((key, value(t, i, depth + 1)?));
                    } else {
                        items.push(v);
                    }
                    ws(b, i);
                    match b.get(*i) {
                        Some(b',') => *i += 1,
                        Some(c) if *c == close => {}
                        _ => return None,
                    }
                }
                Some(if open == b'{' { Value::Object(pairs) } else { Value::Array(items) })
            }
            b'-' | b'0'..=b'9' => {
                let start = *i;
                *i += 1;
                while *i < b.len() && (b[*i].is_ascii_digit() || matches!(b[*i], b'.' | b'e' | b'E' | b'+' | b'-')) {
                    *i += 1;
                }
                let n = &t[start..*i];
                matches!(json::parse(n), Ok(Value::Number(_))).then(|| Value::Number(n.to_string()))
            }
            _ => None,
        }
    }
    let mut i = 0;
    let v = value(text, &mut i, 0)?;
    ws(text.as_bytes(), &mut i);
    (i == text.len()).then_some(v)
}

/// The type a parameter's schema gives, as `typed` reads it: its `type` (lowercased), `object` for an `anyOf`, and `string` for a schema with neither (an `enum` alone).
fn type_word(schema: &Value) -> String {
    match (schema.get("type"), schema.get("anyOf")) {
        (Some(Value::String(t)), _) => t.trim().to_lowercase(),
        (Some(other), _) => py_dumps(other).to_lowercase(),
        (None, Some(_)) => "object".to_string(),
        (None, None) => "string".to_string(),
    }
}

/// Whether the formats that type a value by its schema (XML and GLM: `typed`) take a parameter's value as text, not JSON: the one rule the reader and the forced-call grammar
/// (constrain.rs `call_grammar`) share, so a value the grammar lets a model write is the value the reader reads.
pub fn is_text(schema: &Value) -> bool {
    ["string", "str", "text", "varchar", "char", "enum"].contains(&type_word(schema).as_str())
}

/// A parameter as an item of its call's arguments: `"KEY": VALUE`, the value typed by the schema `props` (the function's `properties`) gives its key.
fn item(k: &str, v: &str, props: Option<&Value>) -> String {
    format!("{}: {}", py_dumps(&Value::from(k)), typed(v, props.and_then(|p| p.get(k))))
}

/// A parameter of a call as its key and its item of the arguments (`item`), from the text after its mark to its end, as `typing` reads it: `KEY{key_end}VALUE`, typed by the
/// schema `props` (the value less one new line at each end where `trim`), or `KEY{attr}FLAG{end}VALUE`, JSON where the flag says so and the value is JSON, else a string.
/// None where it is not that.
fn param_item<'a>(tags: &Tagged, g: &'a str, props: Option<&Value>) -> Option<(&'a str, String)> {
    // (a value wholly between the row's wrapping marks is what they hold)
    let unwrap = |v: &'a str| match &tags.wrap {
        Some((a, b)) => v.strip_prefix(a.as_str()).and_then(|x| x.strip_suffix(b.as_str())).unwrap_or(v),
        None => v,
    };
    match &tags.typing {
        Typing::Schema { key_end, trim } => {
            let (k, v) = g.split_once(key_end.as_str())?;
            let v = if *trim { v.strip_prefix('\n').unwrap_or(v) } else { v };
            let v = if *trim { v.strip_suffix('\n').unwrap_or(v) } else { v };
            Some((k, item(k, unwrap(v), props)))
        }
        Typing::Flag { attr, end, json: as_json, .. } => {
            let (k, rest) = g.split_once(attr.as_str())?;
            let (flag, v) = rest.split_once(end.as_str())?;
            let v = unwrap(v);
            let value = match (flag == as_json, json::parse(v)) {
                (true, Ok(j)) => py_dumps(&j),
                _ => py_dumps(&Value::from(v)),
            };
            Some((k, format!("{}: {value}", py_dumps(&Value::from(k)))))
        }
    }
}

/// A `<function=NAME>` of an XML reply: its parameters whose end is written, each as `KEY>VALUE` (see `param_of`), and whether it has ended (its `</function>` is written, or the `</tool_call>` of its block).
struct XmlFn<'a> {
    name: &'a str,
    params: Vec<&'a str>,
    closed: bool,
}

/// A `<tool_call>` block of an XML reply: where it is in the text, and its functions (those whose name is written).
struct XmlBlock<'a> {
    from: usize,
    to: usize,
    funcs: Vec<XmlFn<'a>>,
}

/// The parameters of a function's text, each as `KEY>VALUE`: from a `<parameter=` to the first of its `</parameter>` and the next `<parameter=`, or, where `closed` (the function has ended), to the end of the text less its last
/// new line (the end of vLLM's pattern is before it); a parameter that has no end yet is not in the list.
fn xml_params<'a>(f: &'a str, closed: bool, tags: &Tagged) -> Vec<&'a str> {
    let (mut out, mut pos) = (Vec::new(), 0);
    while let Some(r) = f[pos..].find(tags.param.as_str()) {
        let start = pos + r + tags.param.len();
        let rest = &f[start..];
        let open = rest.find(tags.param.as_str());
        // (a `</parameter>` after the next `<parameter=` is not this one's end: the search stops there)
        match rest[..open.unwrap_or(rest.len())].find(tags.param_end.as_str()).map(|e| (e, e + tags.param_end.len())).or(open.map(|e| (e, e))) {
            Some((end, next)) => {
                out.push(&rest[..end]);
                pos = start + next;
            }
            None if closed => {
                out.push(rest.strip_suffix('\n').unwrap_or(rest));
                break;
            }
            None => break,
        }
    }
    out
}

/// The functions of a block's text: each `<function=` to the first `</function>` after it (else to the end of the block, which ends it where `ended`), kept where its `>` is written
/// and what stands before it is a name: no `<` and no line break in it (Cosmos3-Edge's NF4 checkpoint wrote `<function=weather_in_paris():\n<parameter>...`).
fn xml_funcs<'a>(block: &'a str, ended: bool, tags: &Tagged) -> Vec<XmlFn<'a>> {
    let (mut out, mut pos) = (Vec::new(), 0);
    while let Some(r) = block[pos..].find(tags.func.as_str()) {
        let start = pos + r + tags.func.len();
        let (end, next, closed) = match block[start..].find(tags.func_end.as_str()) {
            Some(e) => (start + e, start + e + tags.func_end.len(), true),
            None => (block.len(), block.len(), ended),
        };
        pos = next;
        let f = &block[start..end];
        if let Some(gt) = f.find(tags.name_end.as_str()).filter(|&gt| !f[..gt].contains(['<', '\n'])) {
            out.push(XmlFn { name: &f[..gt], params: xml_params(&f[gt + tags.name_end.len()..], closed, tags), closed });
        }
    }
    out
}

/// The blocks of an XML reply as vLLM's `qwen3_coder` parser finds them: each `<tool_call>` to its `</tool_call>`, or to the end of the text. `last`: the text is the whole reply, so a block, a function or a parameter that has
/// no end runs to the end of the text (less its last new line, for a block). A function written before any `<tool_call>` (Cosmos3-Edge writes its calls with no block around them)
/// begins one block of functions that runs to the end of the text, whole or not, as vLLM's parser reads a `<function=` outside a block as a call's start, whole and streamed alike.
fn xml_scan<'a>(text: &'a str, last: bool, tags: &Tagged) -> Vec<XmlBlock<'a>> {
    // (a function before any block: a function of a row whose functions stand with no block is a block of its own, below)
    let first = (!tags.bare).then(|| text.find(tags.func.as_str())).flatten();
    if let Some(at) = first.filter(|&at| !text[..at].contains(tags.open.as_str())) {
        return vec![XmlBlock { from: at, to: text.len(), funcs: xml_funcs(&text[at..], last, tags) }];
    }
    let (mut out, mut pos) = (Vec::new(), 0);
    while let Some(r) = text[pos..].find(tags.open.as_str()) {
        let (from, body) = (pos + r, pos + r + tags.open.len());
        // (a function with no block around it: the block is the function, its marks with it)
        let inner = if tags.bare { from } else { body };
        match text[body..].find(tags.close.as_str()) {
            Some(e) => {
                let to = body + e + tags.close.len();
                out.push(XmlBlock { from, to, funcs: xml_funcs(&text[inner..if tags.bare { to } else { body + e }], true, tags) });
                pos = to;
            }
            None => {
                let rest = &text[inner..];
                out.push(XmlBlock { from, to: text.len(), funcs: xml_funcs(if last { rest.strip_suffix('\n').unwrap_or(rest) } else { rest }, last, tags) });
                break;
            }
        }
    }
    out
}

/// The reply's tool calls, as vLLM's `qwen3_coder` parser (v0.21.0) reads them from the whole text: each `<function=NAME>` of a `<tool_call>` block is a call, and each `<parameter=KEY>` in it a key of its arguments, the value
/// with one new line taken off each end and typed by the tool's schema (`typed`); the arguments are written as Python's `json.dumps` writes them, a key that comes again keeping its place and taking the last value. The text
/// before the first `<tool_call>` is the content. A reply with no call, one with a parameter that has no `>`, and one whose functions all lack a `>` (vLLM drops its text) are all content, and nothing fails.
/// Every row of functions of parameters (`Tagged`) is read the same way, its parameters by `param_item`; the row's gap before the first block is not content.
fn extract_tagged(text: &str, tools: &[Value], tags: &Tagged, gap: &str) -> Extracted {
    let plain = || Extracted { called: false, calls: vec![], content: Some(text.to_string()) };
    if !text.contains(tags.func.as_str()) {
        return plain();
    }
    let mut calls = Vec::new();
    for f in xml_scan(text, true, tags).iter().flat_map(|b| &b.funcs) {
        let props = properties(tools, &known_name(f.name, tools));
        let mut items: Vec<(&str, String)> = Vec::new();
        for g in &f.params {
            let Some((k, it)) = param_item(tags, g, props) else { return plain() };
            match items.iter_mut().find(|(n, _)| *n == k) {
                Some(x) => x.1 = it,
                None => items.push((k, it)),
            }
        }
        calls.push(Call { name: f.name.to_string(), arguments: format!("{{{}}}", items.into_iter().map(|(_, it)| it).collect::<Vec<_>>().join(", ")) });
    }
    if calls.is_empty() {
        return plain();
    }
    let first = text.find(tags.open.as_str()).into_iter().chain(text.find(tags.func.as_str())).min().unwrap_or(0);
    let before = if gap.is_empty() { &text[..first] } else { text[..first].strip_suffix(gap).unwrap_or(&text[..first]) };
    let content = Some(before.to_string()).filter(|c| !c.trim().is_empty());
    Extracted { called: true, calls, content }
}

/// The longest start of `tag` that ends `text` (its length): text that may be the beginning of the tag (a start that ends between a character's bytes is none: DSML's `｜`).
fn partial_tag_overlap(text: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|&k| tag.is_char_boundary(k) && text.ends_with(&tag[..k])).unwrap_or(0)
}

/// What a reply being written adds for the client.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolEv {
    /// Text that is not a call.
    Content(String),
    /// A call's function (its name is complete): the call's index, its id and the name.
    Start { index: usize, id: String, name: String },
    /// More of a call's arguments (hermes: as the model wrote them; XML: the next items of the JSON object they make).
    Args { index: usize, args: String },
}

struct Started {
    name: Option<String>,
    streamed: String,
    /// An XML call: how many of its parameters were read (sent or skipped), and whether its arguments were closed.
    params: usize,
    closed: bool,
}

struct Block {
    json: String,
    complete: bool,
    from: usize,
    to: usize,
}

/// A reply read as it is written, as vLLM's parsers read it in a stream: the whole text so far is read again at each piece and what is new is sent. The text before the first block is content (what may be the start
/// of its mark is held back). A JSON call (hermes): its function is sent when its name is complete, then its arguments as the text after its key grows, up to the closing of the call. Functions of parameters: a function
/// is sent when its name is written, then the `{` that opens its arguments, each parameter as `"KEY": VALUE` (typed as the row says) when its end is written, and the `}` where the function ends. Keys and values: a call
/// whole when its block closes. The text of a block that never named a function is content at the end.
pub struct ToolStream {
    text: String,
    sent: usize,
    calls: Vec<Started>,
    row: Row,
    tools: Vec<Value>,
    /// A call was sent (the reply is a tool call's: its finish reason is `tool_calls`).
    pub emitted: bool,
}

impl ToolStream {
    /// A reader of a reply in the markup of `row`; `tools` are the request's (a parameter's value is typed by its schema).
    pub fn new(row: &Row, tools: &[Value]) -> ToolStream {
        ToolStream { text: String::new(), sent: 0, calls: Vec::new(), row: row.clone(), tools: tools.to_vec(), emitted: false }
    }

    /// `delta` of the reply's text, and what it adds.
    pub fn feed(&mut self, delta: &str) -> Vec<ToolEv> {
        self.text.push_str(delta);
        self.step(false)
    }

    /// The reply's end: what was held back as the start of a mark, and the text of the blocks that were not calls.
    pub fn finish(&mut self) -> Vec<ToolEv> {
        let mut out = self.step(true);
        match &self.row.call {
            Shape::Json { .. } => {
                let named = self.calls.iter().filter(|c| c.name.is_some()).count();
                for b in self.blocks().iter().skip(named) {
                    out.push(ToolEv::Content(self.text[b.from..b.to].to_string()));
                }
            }
            Shape::Tagged(t) => {
                for b in xml_scan(&self.text, false, t).iter().filter(|b| b.funcs.is_empty()) {
                    out.push(ToolEv::Content(self.text[b.from..b.to].to_string()));
                }
            }
            Shape::Pairs { .. } => {
                // (a last block not closed: a call where it reads as one, else its text)
                let shape = &self.row.call;
                let blocks: Vec<(String, bool, Option<Call>)> = blocks_of(&self.text, shape.open(), shape.close())
                    .iter()
                    .map(|b| (self.text[b.0..b.1].to_string(), b.3, pairs_call(b.2, &self.tools, shape)))
                    .collect();
                for (i, (text, closed, call)) in blocks.into_iter().enumerate().skip(self.calls.len()) {
                    match (closed, call) {
                        (false, Some(c)) => self.whole_call(i, c, &mut out),
                        _ => out.push(ToolEv::Content(text)),
                    }
                }
            }
            Shape::Func { .. } => {}
        }
        out
    }

    /// A call whole: its start and all its arguments (a call of keys and values is read when its block closes).
    fn whole_call(&mut self, index: usize, c: Call, out: &mut Vec<ToolEv>) {
        self.calls.push(Started { name: Some(c.name.clone()), streamed: c.arguments.clone(), params: 0, closed: true });
        self.emitted = true;
        out.push(ToolEv::Start { index, id: new_id(), name: c.name });
        out.push(ToolEv::Args { index, args: c.arguments });
    }

    /// The calls of keys and values whose blocks are closed: each sent whole, in order (a block that is not a call stops them: its text goes out at the end).
    fn pairs_calls(&mut self, out: &mut Vec<ToolEv>) {
        let shape = &self.row.call;
        let blocks: Vec<(bool, Option<Call>)> =
            blocks_of(&self.text, shape.open(), shape.close()).iter().map(|b| (b.3, pairs_call(b.2, &self.tools, shape))).collect();
        for (i, (closed, call)) in blocks.into_iter().enumerate().skip(self.calls.len()) {
            match (closed, call) {
                (true, Some(c)) => self.whole_call(i, c, out),
                _ => break,
            }
        }
    }

    /// The JSON calls' blocks: each one's JSON (trimmed), whether it is whole, and where it is.
    fn blocks(&self) -> Vec<Block> {
        let (open, close) = (self.row.call.open(), self.row.call.close());
        let (t, mut out, mut pos) = (&self.text, Vec::new(), 0);
        while let Some(r) = t[pos..].find(open) {
            let (from, js) = (pos + r, pos + r + open.len());
            match t[js..].find(close) {
                Some(e) => {
                    out.push(Block { json: t[js..js + e].trim().to_string(), complete: true, from, to: js + e + close.len() });
                    pos = js + e + close.len();
                }
                None => {
                    let raw = &t[js..];
                    let raw = &raw[..raw.len() - partial_tag_overlap(raw, close)];
                    let json = raw.trim().to_string();
                    let complete = !json.is_empty() && json::parse(&json).is_ok();
                    out.push(Block { json, complete, from, to: t.len() });
                    break;
                }
            }
        }
        out
    }

    fn step(&mut self, last: bool) -> Vec<ToolEv> {
        let mut out = Vec::new();
        let open = self.row.call.open();
        // (XML's functions read where no block is around them, `xml_scan`: the text ends at the first function's mark too, and what may be its start waits)
        let func = match &self.row.call {
            Shape::Tagged(t) if !t.bare => Some(t.func.as_str()),
            _ => None,
        };
        let found = self.text.find(open).into_iter().chain(func.and_then(|f| self.text.find(f))).min();
        let mut sendable = match found {
            Some(i) => i,
            None if last => self.text.len(),
            None => self.text.len() - partial_tag_overlap(&self.text, open).max(func.map_or(0, |f| partial_tag_overlap(&self.text, f))),
        };
        // (the row's gap before a block is not text, so what may be it waits)
        let gap = self.row.gap.as_str();
        if !gap.is_empty() && (found.is_some() || !last) {
            let t = &self.text[..sendable];
            let held = (1..=gap.len()).rev().find(|&k| gap.is_char_boundary(k) && t.ends_with(&gap[..k])).unwrap_or(0);
            sendable = t.len() - held;
        }
        if sendable > self.sent {
            out.push(ToolEv::Content(self.text[self.sent..sendable].to_string()));
            self.sent = sendable;
        }
        match &self.row.call {
            Shape::Json { .. } => self.json_calls(&mut out),
            Shape::Tagged(_) => self.tagged_calls(&mut out, last),
            Shape::Pairs { .. } => self.pairs_calls(&mut out),
            Shape::Func { .. } => {}
        }
        out
    }

    /// The JSON calls so far: each block's function when its name is complete, then its arguments as they grow.
    fn json_calls(&mut self, out: &mut Vec<ToolEv>) {
        let Shape::Json { name: name_key, args: args_key, .. } = &self.row.call else { return };
        let (name_key, args_key) = (name_key.clone(), args_key.clone());
        for (i, b) in self.blocks().iter().enumerate() {
            if i >= self.calls.len() {
                self.calls.push(Started { name: None, streamed: String::new(), params: 0, closed: false });
            }
            if self.calls[i].name.is_none() {
                // (a call after one that has no name yet waits for it)
                let Some(name) = name_in(&b.json, &name_key).map(|n| known_name(&n, &self.tools)) else { break };
                self.calls[i].name = Some(name.clone());
                self.emitted = true;
                out.push(ToolEv::Start { index: i, id: new_id(), name });
            }
            if let Some(args) = args_in(&b.json, &args_key, b.complete) {
                let done = self.calls[i].streamed.len();
                if args.len() > done {
                    out.push(ToolEv::Args { index: i, args: args[done..].to_string() });
                    self.calls[i].streamed = args;
                }
            }
        }
    }

    /// The XML calls so far: each function when its `<function=NAME>` is written, the `{` of its arguments a step later (as vLLM sends the name and the `{` in two chunks) or with whatever else is new, then its
    /// parameters, each when its end is written, and the `}` when the function ends. At the reply's end (`last`) a function, a block or a parameter with no end ends with the text, as the whole reply's
    /// reader ends them (`xml_scan`), so a call begun is sent whole: its arguments one JSON object.
    fn tagged_calls(&mut self, out: &mut Vec<ToolEv>, last: bool) {
        let Shape::Tagged(tags) = &self.row.call else { return };
        let blocks = xml_scan(&self.text, last, tags);
        for (i, f) in blocks.iter().flat_map(|b| &b.funcs).enumerate() {
            let fresh = i >= self.calls.len();
            if fresh {
                let name = known_name(f.name, &self.tools);
                self.calls.push(Started { name: Some(name.clone()), streamed: String::new(), params: 0, closed: false });
                self.emitted = true;
                out.push(ToolEv::Start { index: i, id: new_id(), name });
            }
            let (s, props) = (&mut self.calls[i], properties(&self.tools, &known_name(f.name, &self.tools)));
            let mut items = String::new();
            for g in f.params.get(s.params..).unwrap_or_default() {
                if let Some((_, it)) = param_item(tags, g, props) {
                    if s.streamed.len() > 1 || !items.is_empty() {
                        items.push_str(", ");
                    }
                    items.push_str(&it);
                }
            }
            s.params = f.params.len();
            let close = f.closed && !s.closed;
            let mut add = String::new();
            if s.streamed.is_empty() && (!fresh || !items.is_empty() || close) {
                add.push('{');
            }
            add.push_str(&items);
            if close {
                add.push('}');
                s.closed = true;
            }
            if !add.is_empty() {
                s.streamed.push_str(&add);
                out.push(ToolEv::Args { index: i, args: add });
            }
        }
    }
}

/// The function's name in a block's JSON where it is complete: what follows `"KEY":` (`key`: the row's) as a string with its closing quote.
fn name_in(j: &str, key: &str) -> Option<String> {
    let mark = format!("\"{key}\"");
    let mut at = 0;
    while let Some(r) = j[at..].find(&mark) {
        let rest = j[at + r + mark.len()..].trim_start();
        if let Some(rest) = rest.strip_prefix(':').map(str::trim_start).and_then(|r| r.strip_prefix('"')) {
            if let Some(end) = rest.find('"').filter(|&e| e > 0) {
                return Some(rest[..end].to_string());
            }
        }
        at += r + mark.len();
    }
    None
}

/// The arguments in a block's JSON: the text after `"KEY":` (`key`: the row's), and where the block is complete without the `}` that closes the call.
fn args_in(j: &str, key: &str, complete: bool) -> Option<String> {
    let mark = format!("\"{key}\"");
    let mut at = 0;
    while let Some(r) = j[at..].find(&mark) {
        let rest = j[at + r + mark.len()..].trim_start();
        if let Some(raw) = rest.strip_prefix(':').map(str::trim_start) {
            let mut raw = raw;
            if complete {
                raw = raw.trim_end();
                if let Some(r) = raw.strip_suffix('}') {
                    raw = r.trim_end();
                }
            }
            return Some(raw.to_string());
        }
        at += r + mark.len();
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn v(t: &str) -> Value {
        json::parse(t).unwrap()
    }

    fn xml_tags() -> Tagged {
        let Shape::Tagged(t) = Row::xml().call else { unreachable!() };
        t
    }

    fn hermes(text: &str) -> Extracted {
        extract(text, &Row::hermes(), &[])
    }

    const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;

    /// The line Claude Code writes before its system prompt is no part of the prompt, in each form it comes in: the prompt right behind it, on the next line, in a block of its own (sent
    /// as parts, or joined to one text by the Messages route or a gateway).
    #[test]
    fn a_clients_own_line_is_left_out_in_each_of_its_forms() {
        let content = |c: &str| {
            let read = without_client_line(&v(&format!(
                r#"{{"model":"m","messages":[{{"role":"system","content":{c}}},{{"role":"user","content":"hi"}}],"seed":1}}"#
            )))?;
            assert_eq!(
                (read.get("model").and_then(Value::as_str), read.get("seed").and_then(Value::as_u64), read.get("messages")?.as_array()?.last()),
                (Some("m"), Some(1), Some(&v(r#"{"role":"user","content":"hi"}"#)))
            );
            Some(read.get("messages")?.as_array()?.iter().rev().nth(1).map(|m| py_dumps(m.get("content").unwrap())).unwrap_or_default())
        };
        let lists = [
            // (as releases 2.1.358, 2.1.101 and 2.1.220 write it, and one with more of the names 2.1.355 has)
            "cc_version=2.1.358.71e; cc_entrypoint=sdk-cli;",
            "cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;",
            "cc_version=2.1.220.300; cc_entrypoint=claude-desktop; cch=7adab;",
            "cc_version=2.1.355.0af; cc_entrypoint=cli; cc_turn_index=4; cc_is_subagent=true; cch=00000; cc_prompt_id=5f0c1f52-9d0e;",
        ];
        for list in lists {
            let line = format!("x-anthropic-billing-header: {list}");
            for between in ["", "\\n"] {
                assert_eq!(content(&format!(r#""{line}{between}You are brief.\nBe kind; a=1;""#)).unwrap(), r#""You are brief.\nBe kind; a=1;""#);
                assert_eq!(
                    content(&format!(r#"[{{"type":"text","text":"{line}{between}You are brief."}},{{"type":"text","text":"Be kind."}}]"#)).unwrap(),
                    r#"[{"type": "text", "text": "You are brief."}, {"type": "text", "text": "Be kind."}]"#
                );
            }
            // (a block of its own, which goes with it; so does a message with nothing else in it)
            assert_eq!(
                content(&format!(r#"[{{"type":"text","text":"{line}"}},{{"type":"text","text":"You are brief."}}]"#)).unwrap(),
                r#"[{"type": "text", "text": "You are brief."}]"#
            );
            assert_eq!(content(&format!(r#"["{line}","You are brief."]"#)).unwrap(), r#"["You are brief."]"#);
            assert_eq!(content(&format!(r#"[{{"type":"text","text":"{line}"}}]"#)).unwrap(), "");
            assert_eq!(content(&format!(r#""{line}""#)).unwrap(), "");
            // (the only message there is stays, with nothing in it)
            let alone = without_client_line(&v(&format!(r#"{{"messages":[{{"role":"system","content":"{line}"}}]}}"#))).unwrap();
            assert_eq!(py_dumps(&alone), r#"{"messages": [{"role": "system", "content": ""}]}"#);
        }
    }

    /// Whatever else a system prompt says stays as the client sent it: the header's name further on, alone or with other words, a list that is not as expected, the line in a later part, a
    /// later message or a user's.
    #[test]
    fn a_system_prompt_that_is_not_the_clients_own_line_is_left_alone() {
        const LINE: &str = "x-anthropic-billing-header: cc_version=2.1.101.e51; cch=a5145;";
        let left = |messages: &str| assert_eq!(without_client_line(&v(&format!(r#"{{"messages":[{messages}]}}"#))), None, "{messages}");
        for text in [
            "You are brief.",
            "",
            "x-anthropic-billing-header",
            "x-anthropic-billing-header:",
            "x-anthropic-billing-header: say nothing of it; a=b;",
            "x-anthropic-version: cc_version=2.1.101.e51; cch=a5145;",
            // (the list: a last pair with no end, a value with a space, a name that is none of the client's among them)
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cch=a5145",
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cch=a5145\\nYou are brief; and kind.",
            "x-anthropic-billing-header: cc_version=2.1.101.e51; user=me; cch=a5145;You are brief.",
            " x-anthropic-billing-header: cc_version=2.1.101.e51; cch=a5145;You are brief.",
        ] {
            left(&format!(r#"{{"role":"system","content":"{text}"}},{{"role":"user","content":"hi"}}"#));
            left(&format!(r#"{{"role":"system","content":[{{"type":"text","text":"{text}"}}]}},{{"role":"user","content":"hi"}}"#));
        }
        left(&format!(r#"{{"role":"system","content":"Never print {LINE}"}},{{"role":"user","content":"hi"}}"#));
        left(&format!(
            r#"{{"role":"system","content":[{{"type":"text","text":"You are brief."}},{{"type":"text","text":"{LINE}"}}]}},{{"role":"user","content":"hi"}}"#
        ));
        left(&format!(r#"{{"role":"user","content":"{LINE} what is this?"}}"#));
        left(&format!(r#"{{"role":"user","content":"hi"}},{{"role":"system","content":"{LINE}You are brief."}}"#));
        assert_eq!(without_client_line(&v(r#"{"prompt":"x-anthropic-billing-header: cch=a5145;"}"#)), None);
        // (what follows the list is the prompt, also where it has pairs of its own)
        for prompt in ["x=1; y=2;", "LANG=C is set.", " You are brief."] {
            let read = without_client_line(&v(&format!(r#"{{"messages":[{{"role":"system","content":"{LINE}{prompt}"}},{{"role":"user","content":"hi"}}]}}"#)))
                .unwrap();
            assert_eq!(read.get("messages").unwrap().as_array().unwrap()[0].get("content").unwrap().as_str(), Some(prompt));
        }
    }

    /// `tools` and `tool_choice` as vLLM reads them: the template's tools are its model dump (a missing description or parameters is null), the choice defaults to auto where there are tools and to none where there are
    /// not, and what is wrong is said in its words.
    #[test]
    fn tools_and_the_choice_among_them() {
        let t = tools_of(&v(&format!(r#"{{"tools":[{WEATHER},{{"function":{{"name":"bare"}}}}]}}"#))).unwrap().unwrap();
        assert_eq!((t.choice.clone(), t.parallel), (ToolChoice::Auto, true));
        assert_eq!(
            py_dumps(&t.list[0]),
            r#"{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#
        );
        assert_eq!(py_dumps(&t.list[1]), r#"{"type": "function", "function": {"name": "bare", "description": null, "parameters": null}}"#);
        let with = |extra: &str| tools_of(&v(&format!(r#"{{"tools":[{WEATHER}],{extra}}}"#)));
        assert_eq!(with(r#""tool_choice":"none""#).unwrap().unwrap().choice, ToolChoice::None);
        assert_eq!(with(r#""tool_choice":"required""#).unwrap().unwrap().choice, ToolChoice::Required);
        assert_eq!(with(r#""tool_choice":null"#).unwrap().unwrap().choice, ToolChoice::Auto);
        assert_eq!(
            with(r#""tool_choice":{"type":"function","function":{"name":"get_weather"}}"#).unwrap().unwrap().choice,
            ToolChoice::Named("get_weather".into())
        );
        assert!(!with(r#""parallel_tool_calls":false"#).unwrap().unwrap().parallel);
        assert!(!with(r#""tool_choice":{"type":"function","function":{"name":"get_weather"}}"#).unwrap().unwrap().parallel);
        // none: no tools, no choice, or a choice of none
        assert!(
            tools_of(&v("{}")).unwrap().is_none()
                && tools_of(&v(r#"{"tools":null}"#)).unwrap().is_none()
                && tools_of(&v(r#"{"tool_choice":"none"}"#)).unwrap().is_none()
        );
        // refused, in vLLM's words
        let bad = |t: &str| tools_of(&v(t)).unwrap_err();
        assert!(bad(r#"{"tools":[]}"#).contains("must not be an empty array"));
        assert!(bad(r#"{"tool_choice":"auto"}"#).contains("When using `tool_choice`, `tools` must be set."));
        assert!(bad(&format!(r#"{{"tools":[{WEATHER}],"tool_choice":"sometimes"}}"#)).contains("Invalid value for `tool_choice`: sometimes!"));
        assert!(bad(&format!(r#"{{"tools":[{WEATHER}],"tool_choice":{{"type":"function","function":{{"name":"nope"}}}}}}"#))
            .contains("does not match any of the specified `tools`"));
        assert!(bad(&format!(r#"{{"tools":[{WEATHER}],"tool_choice":{{"type":"function"}}}}"#)).contains("Invalid value for `function`"));
        assert!(bad(&format!(r#"{{"tools":[{WEATHER}],"tool_choice":{{"function":{{}}}}}}"#)).contains("Expected field `name`"));
        assert!(bad(r#"{"tools":[{"type":"retrieval"}]}"#).contains("type"));
        assert!(bad(r#"{"tools":[{"type":"function","function":{}}]}"#).contains("`name`"));
        assert!(bad(r#"{"tools":"x"}"#).contains("list"));
    }

    /// The messages as the template reads them: text parts joined by new lines, null content empty, a tool call's arguments an object (an unreadable string an empty one), the thinking under both names, a tool
    /// message's id, and what the model cannot read refused.
    #[test]
    fn messages_as_the_template_reads_them() {
        let m = template_messages(&v(r#"{"messages":[
            {"role":"system","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"user","content":"hi"},
            {"role":"assistant","content":null,"reasoning_content":"plan","tool_calls":[
                {"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"days\": 2}"}},
                {"id":"c2","function":{"name":"bad","arguments":"not json"}},
                {"id":"c3","type":"function","function":{"name":"list","arguments":"[1]"}},
                {"id":"c4","type":"function","function":{"name":"obj","arguments":{"x":1}}},
                {"id":"c5","type":"function","function":{"name":"none"}}]},
            {"role":"assistant","content":"x","tool_calls":[]},
            {"role":"tool","tool_call_id":"c1","name":"get_weather","content":[{"type":"text","text":"sunny"},{"type":"text","text":"20C"}]}]}"#))
        .unwrap();
        assert_eq!(py_dumps(&m[0]), r#"{"role": "system", "content": "a\nb"}"#);
        assert_eq!(
            py_dumps(&m[2]),
            r#"{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}, {"id": "c2", "function": {"name": "bad", "arguments": {}}}, {"id": "c3", "type": "function", "function": {"name": "list", "arguments": {}}}, {"id": "c4", "type": "function", "function": {"name": "obj", "arguments": {"x": 1}}}, {"id": "c5", "type": "function", "function": {"name": "none", "arguments": {}}}], "reasoning": "plan", "reasoning_content": "plan"}"#
        );
        assert_eq!(py_dumps(&m[3]), r#"{"role": "assistant", "content": "x"}"#, "an empty list of calls is none");
        assert_eq!(py_dumps(&m[4]), r#"{"role": "tool", "content": "sunny\n20C", "tool_call_id": "c1", "name": "get_weather"}"#);
        let bad = |t: &str| template_messages(&v(t)).unwrap_err();
        assert!(bad(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#).contains("image_url"));
        assert!(bad(r#"{"messages":[{"role":"assistant","tool_calls":[{"type":"code","function":{"name":"f"}}]}]}"#).contains("type 'function'"));
        assert!(bad(r#"{"messages":[{"role":"assistant","tool_calls":["x"]}]}"#).contains("must be objects"));
        assert!(
            bad(r#"{"messages":[{"content":"x"}]}"#).contains("no role")
                && bad(r#"{"messages":[]}"#).contains("no messages")
                && bad(r#"{"messages":[3]}"#).contains("not an object")
                && bad(r#"{"messages":[{"role":"user","content":5}]}"#).contains("not text")
        );
        // where the model reads images: an image part is its place in the text (the parts joined as the template joins them), its URL kept in order
        let mut urls = Media { sees: true, ..Media::default() };
        let m = template_messages_with(&v(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Look: "},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}},{"type":"image_url","image_url":"http://x/b.jpg"},{"type":"text","text":"which?"}]}]}"#), Some(&mut urls)).unwrap();
        assert_eq!(m[0].get("content").and_then(Value::as_str), Some(format!("Look: {IMAGE_PLACE}{IMAGE_PLACE}which?").as_str()));
        assert_eq!(urls.images, ["data:image/png;base64,AA", "http://x/b.jpg"]);
        // (a message whose text has its images' places already keeps them where it wrote them; with fewer than its images, each part is its own place)
        let own = |text: &str| {
            let parts = format!(
                r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":"http://x/a"}},{{"type":"image_url","image_url":"http://x/b"}},{{"type":"text","text":"{text}"}}]}}]}}"#
            );
            let mut urls = Media { sees: true, ..Media::default() };
            let m = template_messages_with(&v(&parts), Some(&mut urls)).unwrap();
            assert_eq!(urls.images, ["http://x/a", "http://x/b"]);
            m[0].get("content").and_then(Value::as_str).unwrap().to_string()
        };
        let p = IMAGE_PLACE;
        assert_eq!(own(&format!("one {p} two {p} read")), format!("one {p} two {p} read"));
        assert_eq!(own(&format!("one {p} read")), format!("{p}{p}one {p} read"));
        assert!(template_messages_with(&v(r#"{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#), Some(&mut urls))
            .unwrap_err()
            .contains("System message"));
        // (an audio part where the model reads images alone: refused, naming what it reads)
        let clip = r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}}]}]}"#;
        assert!(template_messages_with(&v(clip), Some(&mut urls)).unwrap_err().contains(r#"type "input_audio": this model reads text and image_url parts"#));
        assert!(bad(clip).contains("this model reads text only"));
    }

    /// Where the model reads audio: an `input_audio` part (base64, or a URL in its data) and an `audio_url` part are each a clip's place in the text,
    /// their sources kept in order beside the images'; a system message carries none; typed, each is a `{"type": "audio"}`.
    #[test]
    fn audio_parts_are_clips_in_order() {
        let v = |t: &str| json::parse(t).unwrap();
        let mut m = Media { sees: true, hears: true, ..Media::default() };
        let r =
            v(r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"and"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}},{"type":"audio_url","audio_url":{"url":"https://x/a.wav"}},
            {"type":"input_audio","input_audio":{"data":"data:audio/wav;base64,UklGRg=="}}]}]}"#);
        let out = template_messages_with(&r, Some(&mut m)).unwrap();
        let place = audio_place();
        assert_eq!(out[0].get("content").and_then(Value::as_str), Some(format!("{place}and{IMAGE_PLACE}{place}{place}").as_str()));
        assert_eq!(m.images, ["data:image/png;base64,AA"]);
        assert_eq!(m.clips, [Sound::Data("UklGRg==".into()), Sound::Url("https://x/a.wav".into()), Sound::Url("data:audio/wav;base64,UklGRg==".into())]);
        let typed = media_parts(&r, true, true);
        let kinds: Vec<&str> = typed[0].as_ref().unwrap().iter().filter_map(|p| p.get("type").and_then(Value::as_str)).collect();
        assert_eq!(kinds, ["audio", "text", "image", "audio", "audio"]);
        // (images alone typed: the message's clip leaves it as it was)
        assert_eq!(media_parts(&r, true, false), vec![None]);
        let sys = v(r#"{"messages":[{"role":"system","content":[{"type":"input_audio","input_audio":{"data":"AA"}}]}]}"#);
        assert!(template_messages_with(&sys, Some(&mut m)).unwrap_err().contains("System message cannot contain audio"));
        let empty = v(r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]}"#);
        assert!(template_messages_with(&empty, Some(&mut m)).unwrap_err().contains("an input_audio part with no data"));
        let hears = Media { hears: true, ..Media::default() };
        assert!(template_messages_with(&v(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":"x"}]}]}"#), Some(&mut hears.clone()))
            .unwrap_err()
            .contains("this model reads text and input_audio parts"));
    }

    /// The prompt's opening of a forced call, which the reply goes on from.
    #[test]
    fn a_forced_call_begins_in_the_prompt() {
        assert_eq!(Row::hermes().forced(&ToolChoice::Auto), None);
        assert_eq!(Row::hermes().forced(&ToolChoice::Required).unwrap(), "<tool_call>\n{\"name\": \"");
        assert_eq!(Row::hermes().forced(&ToolChoice::Named("get_weather".into())).unwrap(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ");
        // the prefix and what the model writes after it are one reply for the parser
        let e = hermes(&(Row::hermes().forced(&ToolChoice::Named("f".into())).unwrap() + "{\"a\": 1}}\n</tool_call>"));
        assert_eq!(e.calls, vec![Call { name: "f".into(), arguments: "{\"a\": 1}".into() }]);
        let e = hermes(&(Row::hermes().forced(&ToolChoice::Required).unwrap() + "g\", \"arguments\": {}}\n</tool_call>"));
        assert_eq!(e.calls, vec![Call { name: "g".into(), arguments: "{}".into() }]);
    }

    /// vLLM's hermes parser on a whole reply: the calls with their arguments written as Python writes them, the text before them as content (None where it is white space), and a reply with a block that is not a call is
    /// all text.
    #[test]
    fn calls_read_from_a_whole_reply() {
        let one = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\",\"n\":2.50,\"é\":[1,null,true]}}\n</tool_call>";
        let e = hermes(one);
        assert_eq!(
            e,
            Extracted {
                called: true,
                calls: vec![Call { name: "get_weather".into(), arguments: r#"{"city": "Paris", "n": 2.5, "é": [1, null, true]}"#.into() }],
                content: None
            }
        );
        // text before the first call is the content; white space is none; two calls, in order; the text after the last is dropped, as vLLM drops it
        let e = hermes(&format!("Let me check.\n{one}\n<tool_call>\n{{\"name\": \"b\", \"arguments\": {{}}}}\n</tool_call>\nDone."));
        assert_eq!((e.content.as_deref(), e.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>()), (Some("Let me check.\n"), vec!["get_weather", "b"]));
        assert_eq!(hermes(&format!("\n\n{one}")).content, None);
        // a block with no closing tag is read to the end of the text, where it is JSON
        let e = hermes("<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}");
        assert_eq!(e.calls, vec![Call { name: "f".into(), arguments: "{\"a\": 1}".into() }]);
        // arguments that are a string stay a string (written again as JSON text)
        assert_eq!(hermes("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>").calls[0].arguments, r#""{\"a\": 1}""#);
        // no tag: text
        assert_eq!(hermes("Hello <tool_call"), Extracted { called: false, calls: vec![], content: Some("Hello <tool_call".into()) });
        // malformed, in each way a model can: all text, no call, no failure
        for bad in [
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1</tool_call>",
            "<tool_call>\n{\"name\": \"f\"}\n</tool_call>",
            "<tool_call>\n{\"arguments\": {}}\n</tool_call>",
            "<tool_call>\n{\"name\": 3, \"arguments\": {}}\n</tool_call>",
            "<tool_call>\n</tool_call>",
            "<tool_call>\n[1, 2]\n</tool_call>",
            "<tool_call>\nnot json\n</tool_call>",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>\n<tool_call>\noops\n</tool_call>",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1",
            "<tool_call>",
        ] {
            assert_eq!(hermes(bad), Extracted { called: false, calls: vec![], content: Some(bad.to_string()) }, "{bad:?}");
        }
    }

    /// A tool with a parameter of each type vLLM's `qwen3_coder` parser converts, for the tests of the XML format.
    const FORECAST: &str = r#"{"type":"function","function":{"name":"forecast","description":"Forecast","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"ratio":{"type":"number"},"metric":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"},"either":{"anyOf":[{"type":"string"},{"type":"null"}]}},"required":["city"]}}}"#;

    fn xml(text: &str) -> Extracted {
        extract(text, &Row::xml(), &[v(FORECAST)])
    }

    fn call(name: &str, arguments: &str) -> Call {
        Call { name: name.into(), arguments: arguments.into() }
    }

    fn text_only(text: &str) -> Extracted {
        Extracted { called: false, calls: vec![], content: Some(text.to_string()) }
    }

    /// A reply is read in the format of the chat template: XML where the template writes `<function=` (the tools parts of Qwen/Qwen3.5-0.8B's template at revision 2fc06364 and of Nemotron 3 Super's, in tests/fixtures), hermes
    /// for Qwen3's, which writes `<function-name>` and a JSON object.
    #[test]
    fn the_format_is_the_templates() {
        let of = |src: &str| Row::of(&Chat::from_template(src).unwrap()).0.call;
        assert_eq!(of(include_str!("../tests/fixtures/chat_qwen35_tools.jinja")), Row::xml().call);
        assert_eq!(of(include_str!("../tests/fixtures/chat_nemotron3_tools.jinja")), Row::xml().call);
        let qwen3 = v(include_str!("../tests/fixtures/chat_qwen3.json"));
        assert_eq!(of(qwen3.get("template").unwrap().as_str().unwrap()), Row::hermes().call);
    }

    /// The prompt's opening of a forced XML call: the function's name and the line after it for a named one, the reply then the parameters; for a required one the model names the function.
    #[test]
    fn a_forced_xml_call_begins_in_the_prompt() {
        assert_eq!(Row::xml().forced(&ToolChoice::Auto), None);
        assert_eq!(Row::xml().forced(&ToolChoice::None), None);
        let named = Row::xml().forced(&ToolChoice::Named("forecast".into())).unwrap();
        assert_eq!(named, "<tool_call>\n<function=forecast>\n");
        let required = Row::xml().forced(&ToolChoice::Required).unwrap();
        assert_eq!(required, "<tool_call>\n<function=");
        // the prefix and what the model writes after it are one reply for the parser
        let rest = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(&(named + rest)).calls, vec![call("forecast", r#"{"city": "Paris"}"#)]);
        assert_eq!(xml(&(required + "forecast>\n" + rest)).calls, vec![call("forecast", r#"{"city": "Paris"}"#)]);
    }

    /// vLLM's `qwen3_coder` parser on a whole reply: each function a call, its parameters the arguments written as Python writes them, the text before the first `<tool_call>` as content (None where it is white space), the
    /// text after the last block dropped, a value's one new line at each end taken off and no other white space.
    #[test]
    fn xml_calls_read_from_a_whole_reply() {
        let one = "<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(one), Extracted { called: true, calls: vec![call("forecast", r#"{"city": "Paris", "days": 3}"#)], content: None });
        let rome = "<tool_call>\n<function=forecast>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>";
        let e = xml(&format!("Let me check.\n\n{one}\n{rome}\nDone."));
        assert_eq!(
            (e.content.as_deref(), e.calls),
            (Some("Let me check.\n\n"), vec![call("forecast", r#"{"city": "Paris", "days": 3}"#), call("forecast", r#"{"city": "Rome"}"#)])
        );
        assert_eq!(xml(&format!("\n\n{one}")).content, None);
        // two functions in one block are two calls
        let both = "<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n</function>\n<function=forecast>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(both).calls, vec![call("forecast", r#"{"city": "Paris"}"#), call("forecast", r#"{"city": "Rome"}"#)]);
        // a value that spans lines keeps them, its inner blank lines and spaces, and all but one new line at each end; non-ASCII text is written as it is
        let lines = "<tool_call>\n<function=forecast>\n<parameter=city>\nThis is the value\nthat can span\n\n  multiple lines é\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(lines).calls, vec![call("forecast", r#"{"city": "This is the value\nthat can span\n\n  multiple lines é"}"#)]);
        let ends = "<tool_call>\n<function=forecast>\n<parameter=city>\nx\n\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(ends).calls, vec![call("forecast", r#"{"city": "x\n"}"#)]);
        // a function with no parameters; a key that comes again keeps its place and takes the last value
        assert_eq!(xml("<tool_call>\n<function=forecast>\n</function>\n</tool_call>").calls, vec![call("forecast", "{}")]);
        let again = "<tool_call>\n<function=forecast>\n<parameter=city>\nA\n</parameter>\n<parameter=days>\n1\n</parameter>\n<parameter=city>\nB\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(again).calls, vec![call("forecast", r#"{"city": "B", "days": 1}"#)]);
        // no call: an ordinary answer is content
        assert_eq!(xml("The weather is fine."), text_only("The weather is fine."));
    }

    /// Each parameter is read by the type its tool's schema gives it, as vLLM's parser reads it: a string stays text; an integer or a number is read where it is one (a number with no fraction is an integer, anything else stays
    /// text); a boolean is true for `true` in any case and false otherwise; an object, an array and `anyOf` are read as JSON where they are JSON; `null` is null whatever the type; a parameter the schema lacks, and a function it
    /// lacks, leave the text as it is.
    #[test]
    fn xml_values_are_typed_by_the_schema() {
        let typed = "<tool_call>\n<function=forecast>\n<parameter=city>\n12\n</parameter>\n<parameter=days>\nthree\n</parameter>\n<parameter=ratio>\n2.50\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=tags>\n[\"a\", \"é\"]\n</parameter>\n<parameter=opts>\n{\"k\":[1,2.50,null,true]}\n</parameter>\n<parameter=either>\n7\n</parameter>\n<parameter=extra>\n5\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            xml(typed).calls,
            vec![call(
                "forecast",
                r#"{"city": "12", "days": "three", "ratio": 2.5, "metric": true, "tags": ["a", "é"], "opts": {"k": [1, 2.5, null, true]}, "either": 7, "extra": "5"}"#
            )]
        );
        let more = "<tool_call>\n<function=forecast>\n<parameter=days>\n 7 \n</parameter>\n<parameter=ratio>\n3.0\n</parameter>\n<parameter=metric>\nyes\n</parameter>\n<parameter=tags>\nnot json\n</parameter>\n<parameter=either>\nhi\n</parameter>\n<parameter=city>\nNULL\n</parameter>\n<parameter=opts>\nnull\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            xml(more).calls,
            vec![call("forecast", r#"{"days": 7, "ratio": 3, "metric": false, "tags": "not json", "either": "hi", "city": null, "opts": null}"#)]
        );
        let bad = "<tool_call>\n<function=forecast>\n<parameter=days>\n3.0\n</parameter>\n<parameter=ratio>\nabc\n</parameter>\n<parameter=metric>\nfalse\n</parameter>\n<parameter=opts>\n{\"a\": 1\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(bad).calls, vec![call("forecast", r#"{"days": "3.0", "ratio": "abc", "metric": false, "opts": "{\"a\": 1"}"#)]);
        let unknown = "<tool_call>\n<function=mystery>\n<parameter=n>\n5\n</parameter>\n<parameter=z>\nnull\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(xml(unknown).calls, vec![call("mystery", r#"{"n": "5", "z": null}"#)]);
        // a request with no tools reads every value as text
        assert_eq!(
            extract("<tool_call>\n<function=forecast>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>", &Row::xml(), &[]).calls,
            vec![call("forecast", r#"{"days": "3"}"#)]
        );
    }

    /// A reply that is not well formed, as vLLM's parser reads it: a function with no `</function>` and a parameter with no `</parameter>` end where the next thing begins or the block does, a reply cut off in a value is read
    /// to its end, and a function written without a `<tool_call>` is a call; a block that holds no function, a function with no `>` and a parameter with no `>` leave the whole reply as text (vLLM drops the text of the
    /// first), and a function after one that is not is a call.
    #[test]
    fn an_xml_reply_that_is_malformed() {
        let paris = vec![call("forecast", r#"{"city": "Paris"}"#)];
        assert_eq!(xml("<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n</tool_call>").calls, paris);
        assert_eq!(xml("<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</function>\n</tool_call>").calls, paris);
        assert_eq!(
            xml("<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n<parameter=days>\n2\n</function>\n</tool_call>").calls,
            vec![call("forecast", r#"{"city": "Paris", "days": 2}"#)]
        );
        assert_eq!(xml("<tool_call>\n<function=forecast>\n<parameter=city>\nPar").calls, vec![call("forecast", r#"{"city": "Par"}"#)]);
        assert_eq!(xml("<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n").calls, paris, "the new line that ends the text is not the value's");
        let bare = xml("Sure.\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n</function>");
        assert_eq!((bare.calls, bare.content.as_deref()), (paris, Some("Sure.\n")));
        let second = xml(
            "<tool_call>\n<function=forecast\n</tool_call>\n<tool_call>\n<function=forecast>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
        );
        assert_eq!(second.calls, vec![call("forecast", r#"{"city": "Rome"}"#)]);
        for bad in [
            "<tool_call>\n</tool_call>",
            "<tool_call>\n</tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n</function>",
            "<tool_call>\n{\"name\": \"forecast\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "<tool_call>\n<function=forecast\n</tool_call>",
            "<tool_call>\n<function=forecast>\n<parameter=city</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=",
            "<function=forecast",
            "<tool_call>",
        ] {
            assert_eq!(xml(bad), text_only(bad), "{bad:?}");
        }
    }

    /// What a stream says for a reply, in the order it says it: (the kind, what it carries) for each event.
    fn run(pieces: &[&str]) -> (Vec<String>, bool) {
        run_in(&Row::hermes(), &[], pieces)
    }

    fn run_in(row: &Row, tools: &[Value], pieces: &[&str]) -> (Vec<String>, bool) {
        let mut s = ToolStream::new(row, tools);
        let mut evs = Vec::new();
        for p in pieces {
            evs.extend(s.feed(p));
        }
        evs.extend(s.finish());
        let mut ids = Vec::new();
        let described = evs
            .iter()
            .map(|e| match e {
                ToolEv::Content(c) => format!("content {c:?}"),
                ToolEv::Start { index, id, name } => {
                    ids.push(id.clone());
                    assert!(id.starts_with("chatcmpl-tool-") && id.len() == "chatcmpl-tool-".len() + 16, "{id}");
                    format!("start {index} {name}")
                }
                ToolEv::Args { index, args } => format!("args {index} {args:?}"),
            })
            .collect();
        assert_eq!(ids.iter().collect::<std::collections::HashSet<_>>().len(), ids.len(), "the ids of the calls are different");
        (described, s.emitted)
    }

    fn chars(t: &str) -> Vec<String> {
        t.chars().map(|c| c.to_string()).collect()
    }

    /// A reply written a piece at a time: the text before the call as content (what may begin the tag held back), the function when its name is complete, its arguments as they are written, the same for a call of another
    /// index; and whatever the pieces are the calls are the same.
    #[test]
    fn calls_read_as_they_are_written() {
        let text = "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let whole = run(&[text]);
        assert_eq!(
            whole,
            (vec!["content \"Sure.\\n\"".to_string(), "start 0 get_weather".to_string(), "args 0 \"{\\\"city\\\": \\\"Paris\\\"}\"".to_string()], true)
        );
        // a character at a time: the pieces differ, what they add up to does not
        let pieces: Vec<String> = chars(text);
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let (evs, emitted) = run(&refs);
        assert!(emitted);
        let (mut content, mut args, mut names) = (String::new(), String::new(), Vec::new());
        for e in &evs {
            if let Some(c) = e.strip_prefix("content ") {
                content.push_str(json::parse(c).unwrap().as_str().unwrap());
            } else if let Some(a) = e.strip_prefix("args 0 ") {
                args.push_str(json::parse(a).unwrap().as_str().unwrap());
            } else {
                names.push(e.clone());
            }
        }
        assert_eq!((content.as_str(), args.as_str(), names), ("Sure.\n", "{\"city\": \"Paris\"}", vec!["start 0 get_weather".to_string()]));
        // a call straight after the generation prompt, and two calls
        let two = "<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
        assert_eq!(run(&[two]).0, vec!["start 0 a", "args 0 \"{\\\"x\\\": 1}\"", "start 1 b", "args 1 \"{}\""]);
        // the tag split between pieces is held, not sent as content
        assert_eq!(run(&["Hi <tool", "_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>"]).0, vec!["content \"Hi \"", "start 0 a", "args 0 \"{}\""]);
        // a piece that ends in what is not the tag after all is content
        assert_eq!(run(&["a <tool", " b"]).0, vec!["content \"a \"", "content \"<tool b\""]);
        assert_eq!(run(&["a <tool"]).0, vec!["content \"a \"", "content \"<tool\""], "the held text is sent where the reply ends");
        // plain text with tools offered: content, no call (an ordinary answer)
        assert_eq!(run(&["The weather ", "is fine."]), (vec!["content \"The weather \"".to_string(), "content \"is fine.\"".to_string()], false));
    }

    /// A block that never names a function is text at the end; one that did stays what was sent; nothing is lost and nothing fails.
    #[test]
    fn a_block_that_is_not_a_call_is_text() {
        let (evs, emitted) = run(&["Ok <tool_call>\nnot json at all\n</tool_call>"]);
        assert_eq!((evs, emitted), (vec!["content \"Ok \"".to_string(), "content \"<tool_call>\\nnot json at all\\n</tool_call>\"".to_string()], false));
        // cut off in the middle of the name
        let (evs, emitted) = run(&["<tool_call>\n{\"name\": \"get_wea"]);
        assert_eq!((evs, emitted), (vec!["content \"<tool_call>\\n{\\\"name\\\": \\\"get_wea\"".to_string()], false));
        // cut off in the arguments: the name and the arguments so far were sent
        let (evs, emitted) = run(&["<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1"]);
        assert_eq!((evs, emitted), (vec!["start 0 f".to_string(), "args 0 \"{\\\"a\\\": 1\"".to_string()], true));
        // a bad block after a good one: the good one was sent, the bad one is text
        let (evs, _) = run(&["<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call><tool_call>garbage</tool_call>"]);
        assert_eq!(evs, vec!["start 0 f", "args 0 \"{}\"", "content \"<tool_call>garbage</tool_call>\""]);
    }

    /// The arguments a stream sends add up to the whole parse's, for well-formed calls, whatever the pieces.
    #[test]
    fn the_stream_and_the_whole_parse_agree() {
        let reply = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": [1, 2, {\"b\": \"c\"}], \"d\": \"é\"}}\n</tool_call>";
        let want = hermes(reply).calls;
        for step in [1usize, 2, 3, 7, 50] {
            let cs: Vec<char> = reply.chars().collect();
            let mut s = ToolStream::new(&Row::hermes(), &[]);
            let (mut name, mut args) = (String::new(), String::new());
            let mut feed = |evs: Vec<ToolEv>| {
                for e in evs {
                    match e {
                        ToolEv::Start { name: n, .. } => name = n,
                        ToolEv::Args { args: a, .. } => args.push_str(&a),
                        ToolEv::Content(c) => panic!("content {c:?}"),
                    }
                }
            };
            for chunk in cs.chunks(step) {
                feed(s.feed(&chunk.iter().collect::<String>()));
            }
            feed(s.finish());
            assert_eq!(vec![Call { name, arguments: args }], want, "pieces of {step}");
        }
    }

    /// What a stream of `pieces` adds up to: the content, and the calls (the name and the arguments the pieces add up to) by index.
    fn sum(row: &Row, tools: &[Value], pieces: &[&str]) -> (String, Vec<Call>) {
        let mut s = ToolStream::new(row, tools);
        let mut evs = Vec::new();
        for p in pieces {
            evs.extend(s.feed(p));
        }
        evs.extend(s.finish());
        let (mut content, mut calls) = (String::new(), Vec::<Call>::new());
        for e in evs {
            match e {
                ToolEv::Content(c) => content.push_str(&c),
                ToolEv::Start { index, name, .. } => {
                    assert_eq!(index, calls.len(), "calls begin in order");
                    calls.push(call(&name, ""));
                }
                ToolEv::Args { index, args } => calls[index].arguments.push_str(&args),
            }
        }
        (content, calls)
    }

    /// An XML reply written a piece at a time, as vLLM's `qwen3_coder` parser streams it: the text before the first call as content (what may begin the tag held back), a function when its `<function=NAME>` is written, the
    /// `{` of its arguments with it, each parameter as `"KEY": VALUE` when its end is written, the `}` when the function ends; and whatever the pieces are the calls are the same.
    #[test]
    fn xml_calls_read_as_they_are_written() {
        let tools = [v(FORECAST)];
        let reply =
            "Sure.\n<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let whole = run_in(&Row::xml(), &tools, &[reply]);
        assert_eq!(
            whole,
            (
                vec![
                    "content \"Sure.\\n\"".to_string(),
                    "start 0 forecast".to_string(),
                    "args 0 \"{\\\"city\\\": \\\"Paris\\\", \\\"days\\\": 3}\"".to_string()
                ],
                true
            )
        );
        // a character at a time: the pieces of arguments are the `{`, the parameters as their ends come, and the `}`
        let pieces = chars(reply);
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let (evs, emitted) = run_in(&Row::xml(), &tools, &refs);
        assert!(emitted);
        let calls: Vec<&str> = evs.iter().filter(|e| !e.starts_with("content")).map(String::as_str).collect();
        assert_eq!(calls, vec!["start 0 forecast", "args 0 \"{\"", "args 0 \"\\\"city\\\": \\\"Paris\\\"\"", "args 0 \", \\\"days\\\": 3\"", "args 0 \"}\""]);
        assert_eq!(sum(&Row::xml(), &tools, &refs), ("Sure.\n".to_string(), vec![call("forecast", r#"{"city": "Paris", "days": 3}"#)]));
        // a call straight after the generation prompt, and two calls (two blocks, or two functions in one)
        let two = "<tool_call>\n<function=forecast>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bare>\n</function>\n</tool_call>";
        assert_eq!(run_in(&Row::xml(), &tools, &[two]).0, vec!["start 0 forecast", "args 0 \"{\\\"city\\\": \\\"A\\\"}\"", "start 1 bare", "args 1 \"{}\""]);
        let one_block = "<tool_call>\n<function=forecast>\n</function>\n<function=bare>\n</function>\n</tool_call>";
        assert_eq!(run_in(&Row::xml(), &tools, &[one_block]).0, vec!["start 0 forecast", "args 0 \"{}\"", "start 1 bare", "args 1 \"{}\""]);
        // the function is sent alone, the `{` with the next piece
        assert_eq!(
            run_in(&Row::xml(), &tools, &["<tool_call>\n<function=bare>\n", "\n", "</function>"]).0,
            vec!["start 0 bare", "args 0 \"{\"", "args 0 \"}\""]
        );
        assert_eq!(
            run_in(&Row::xml(), &tools, &["<tool_call>\n<function=bare>\n"]).0,
            vec!["start 0 bare", "args 0 \"{}\""],
            "the reply's end is the next piece, and ends the function"
        );
        // the tag split between pieces is held, not sent as content; so is a function's tag, which is not content either
        assert_eq!(
            run_in(&Row::xml(), &tools, &["Hi <tool", "_call>\n<func", "tion=bare>\n</function>"]).0,
            vec!["content \"Hi \"", "start 0 bare", "args 0 \"{}\""]
        );
        assert_eq!(run_in(&Row::xml(), &tools, &["a <tool", " b"]).0, vec!["content \"a \"", "content \"<tool b\""]);
        // plain text with tools offered: content, no call (an ordinary answer); a function with no block is a call, as vLLM's parser reads a `<function=` in the text (#1010)
        assert_eq!(
            run_in(&Row::xml(), &tools, &["The weather ", "is fine."]),
            (vec!["content \"The weather \"".to_string(), "content \"is fine.\"".to_string()], false)
        );
        assert_eq!(run_in(&Row::xml(), &tools, &["<function=bare>\n</function>"]), (vec!["start 0 bare".to_string(), "args 0 \"{}\"".to_string()], true));
        // the arguments wait for a parameter's end: its value is typed by then
        assert_eq!(
            run_in(&Row::xml(), &tools, &["<tool_call>\n<function=forecast>\n<parameter=days>\n12", "\n</para", "meter>\n"]).0,
            vec!["start 0 forecast", "args 0 \"{\"", "args 0 \"\\\"days\\\": 12\"", "args 0 \"}\""]
        );
    }

    /// A block that holds no function is text at the end; a call that was begun stays what was sent; a function with no `</function>` ends with its block; nothing is lost and nothing fails.
    #[test]
    fn an_xml_block_that_is_not_a_call_is_text() {
        let tools = [v(FORECAST)];
        let json_call = "<tool_call>\n{\"name\": \"forecast\", \"arguments\": {}}\n</tool_call>";
        assert_eq!(run_in(&Row::xml(), &tools, &[&format!("Ok {json_call}")]), (vec!["content \"Ok \"".to_string(), format!("content {json_call:?}")], false));
        // cut off in the middle of the name
        assert_eq!(run_in(&Row::xml(), &tools, &["<tool_call>\n<function=fore"]), (vec!["content \"<tool_call>\\n<function=fore\"".to_string()], false));
        // cut off in a parameter: the function and the parameters whose end was written are sent as they are written, then at the end the rest as the whole reply's
        // reader reads it, and the `}` (#1010: the arguments are one JSON object)
        let (evs, emitted) = run_in(&Row::xml(), &tools, &["<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3"]);
        assert_eq!(
            (evs, emitted),
            (vec!["start 0 forecast".to_string(), "args 0 \"{\\\"city\\\": \\\"Paris\\\"\"".to_string(), "args 0 \", \\\"days\\\": 3}\"".to_string()], true)
        );
        // a function with no `</function>` ends with its block, and a parameter with no `</parameter>` where the next begins or the function ends
        let (_, calls) = sum(&Row::xml(), &tools, &["<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n<parameter=days>\n2\n</tool_call>"]);
        assert_eq!(calls, vec![call("forecast", r#"{"city": "Paris", "days": 2}"#)]);
        // a bad block after a good one: the good one was sent, the bad one is text; before it: the same, and the call is the first
        let good = "<tool_call>\n<function=bare>\n</function>\n</tool_call>";
        assert_eq!(
            run_in(&Row::xml(), &tools, &[&format!("{good}<tool_call>garbage</tool_call>")]).0,
            vec!["start 0 bare", "args 0 \"{}\"", "content \"<tool_call>garbage</tool_call>\""]
        );
        assert_eq!(
            run_in(&Row::xml(), &tools, &[&format!("<tool_call>garbage</tool_call>{good}")]).0,
            vec!["start 0 bare", "args 0 \"{}\"", "content \"<tool_call>garbage</tool_call>\""]
        );
        // a parameter with no `>` is left out of the stream
        let (_, calls) = sum(
            &Row::xml(),
            &tools,
            &["<tool_call>\n<function=forecast>\n<parameter=city</parameter>\n<parameter=days>\n4\n</parameter>\n</function>\n</tool_call>"],
        );
        assert_eq!(calls, vec![call("forecast", r#"{"days": 4}"#)]);
    }

    /// The calls a stream adds up to are those of the whole parse, whatever the pieces: a character, a few, uneven ones, the whole reply.
    #[test]
    fn the_xml_stream_and_the_whole_parse_agree() {
        let tools = [v(FORECAST)];
        let replies = [
            "Sure.\n<tool_call>\n<function=forecast>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            "Let me look.\n\n<tool_call>\n<function=forecast>\n<parameter=city>\nThis is the value\nthat can span\n\n  multiple lines é\n</parameter>\n<parameter=ratio>\n2.50\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=forecast>\n<parameter=tags>\n[\"a\", \"é\"]\n</parameter>\n<parameter=opts>\n{\"k\":[1,2.50,null,true]}\n</parameter>\n<parameter=either>\n7\n</parameter>\n<parameter=extra>\nnull\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=forecast>\n<parameter=city>\nA\n</parameter>\n</function>\n<function=mystery>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bare>\n</function>\n</tool_call>",
            "<tool_call>\n<function=forecast>\n<parameter=city>\nx\n\n</parameter>\n<parameter=days>\n 7 \n</parameter>\n</function>\n</tool_call>",
        ];
        for reply in replies {
            let want = extract(reply, &Row::xml(), &tools);
            let want_content = reply[..reply.find("<tool_call>").unwrap()].to_string();
            assert_eq!(want.content.clone().unwrap_or_default().trim(), want_content.trim());
            let cs: Vec<char> = reply.chars().collect();
            let uneven = [1usize, 4, 2, 9, 3, 16, 1, 5];
            let mut patterns: Vec<Vec<usize>> = [1usize, 2, 3, 7, 50, 1000].iter().map(|&n| vec![n]).collect();
            patterns.push(uneven.to_vec());
            patterns.push(uneven.iter().rev().cloned().collect());
            for pattern in patterns {
                let (mut pieces, mut at, mut k) = (Vec::new(), 0, 0);
                while at < cs.len() {
                    let n = pattern[k % pattern.len()].min(cs.len() - at);
                    pieces.push(cs[at..at + n].iter().collect::<String>());
                    at += n;
                    k += 1;
                }
                let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
                let (content, calls) = sum(&Row::xml(), &tools, &refs);
                assert_eq!((content, calls), (want_content.clone(), want.calls.clone()), "pieces {pattern:?} of {reply:?}");
            }
        }
    }

    /// A reply that is a flood of `<parameter=` (a model stuck in a loop writes such text) is read in time proportional to its length: each parameter's search for its end stops at the next `<parameter=`, so a closing tag
    /// far off is not looked for again and again (a flood of 1 MB took tens of seconds with the search to the end of the text).
    #[test]
    fn a_flood_of_parameter_tags_is_read_in_linear_time() {
        // (the bound has a wide margin for a slow CI runner: linear time takes well under a second here, the quadratic search took tens of seconds)
        let flood = "<parameter=".repeat(100_000);
        let t = std::time::Instant::now();
        assert_eq!(xml_params(&flood, false, &xml_tags()).len(), 99_999, "each but the last ends where the next begins");
        assert_eq!(xml_params(&flood, true, &xml_tags()).len(), 100_000);
        assert!(t.elapsed() < std::time::Duration::from_secs(10), "{:?}", t.elapsed());
        let t = std::time::Instant::now();
        let reply = format!("<tool_call>\n<function=forecast>\n{}", &flood[..11 * 20_000]);
        assert_eq!(xml(&reply).calls.len(), 0, "a parameter with no `>` leaves the reply as text");
        assert!(t.elapsed() < std::time::Duration::from_secs(10), "{:?}", t.elapsed());
    }

    const DSML_REPLY: &str = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"word\" string=\"true\">glyph</｜DSML｜parameter>\n<｜DSML｜parameter name=\"limit\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"opts\" string=\"false\">{\"deep\":true,\"tags\":[\"a\"]}</｜DSML｜parameter>\n<｜DSML｜parameter name=\"n\" string=\"false\">not json</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"ping\">\n\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

    /// DeepSeek-V4's DSML calls: its template's format; each invoke a call, a string parameter as it is, another as JSON (text that is not JSON stays a string); the text before the block, less
    /// its two new lines, the content; a reply with no block all text.
    /// A name the tools have without OpenAI's `functions.` namespace is read as theirs, whole and streamed; one they have with it, or one they do not have at all, as written.
    #[test]
    fn a_functions_namespace_is_the_tools_name() {
        let tools = vec![json::parse(
            r#"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}"#,
        )
        .unwrap()];
        let reply = "<tool_call>\n<function=functions.get_weather>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>";
        let e = extract(reply, &Row::xml(), &tools);
        assert_eq!(e.calls, vec![Call { name: "get_weather".into(), arguments: "{\"n\": 2}".into() }]);
        let mut st = ToolStream::new(&Row::xml(), &tools);
        let evs = [st.feed(reply), st.finish()].concat();
        assert!(evs.iter().any(|e| matches!(e, ToolEv::Start { name, .. } if name == "get_weather")));
        assert_eq!(known_name("functions.other", &tools), "functions.other");
        assert_eq!(known_name("get_weather", &tools), "get_weather");
        let hermes = extract(r#"<tool_call>{"name": "functions.get_weather", "arguments": {}}</tool_call>"#, &Row::hermes(), &tools);
        assert_eq!(hermes.calls[0].name, "get_weather");
    }

    #[test]
    fn dsml_calls_read_from_a_whole_reply() {
        assert_eq!(Row::of(&Chat::from_template(crate::chat::DSV4_CHAT).unwrap()).0.call, Row::dsml().call);
        let want = vec![
            call("lookup", r#"{"word": "glyph", "limit": 2}"#),
            call("lookup", r#"{"opts": {"deep": true, "tags": ["a"]}, "n": "not json"}"#),
            call("ping", "{}"),
        ];
        assert_eq!(extract(DSML_REPLY, &Row::dsml(), &[]), Extracted { called: true, calls: want.clone(), content: None });
        assert_eq!(
            extract(&format!("Let me look.{DSML_REPLY}"), &Row::dsml(), &[]),
            Extracted { called: true, calls: want, content: Some("Let me look.".into()) }
        );
        assert_eq!(extract("No tools needed.\n\n", &Row::dsml(), &[]), text_only("No tools needed.\n\n"));
        // a forced call: the block's opening (and a named one's invoke) is in the prompt, and the reply read with it
        assert_eq!(Row::dsml().forced(&ToolChoice::Required).unwrap(), "\n\n<｜DSML｜tool_calls>\n");
        let named = Row::dsml().forced(&ToolChoice::Named("ping".into())).unwrap();
        assert_eq!(named, "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"ping\">\n");
        assert_eq!(extract(&format!("{named}\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"), &Row::dsml(), &[]).calls, vec![call("ping", "{}")]);
    }

    /// A DSML reply streamed in any pieces adds up to the whole parse, and its content holds no new lines of the block's.
    #[test]
    fn the_dsml_stream_and_the_whole_parse_agree() {
        for reply in [DSML_REPLY.to_string(), format!("Let me look.{DSML_REPLY}"), "Just text\n\nwith lines\n\n".to_string()] {
            let want = extract(&reply, &Row::dsml(), &[]);
            let cs: Vec<char> = reply.chars().collect();
            for n in [1usize, 2, 3, 7, 1000] {
                let pieces: Vec<String> = cs.chunks(n).map(|c| c.iter().collect()).collect();
                let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
                let (content, calls) = sum(&Row::dsml(), &[], &refs);
                assert_eq!((content, calls), (want.content.clone().unwrap_or_default(), want.calls.clone()), "pieces of {n} of {reply:?}");
            }
        }
    }

    /// A markup no family writes, made up for this test: `<<calls>>`, in it `<<fn NAME>>`, in that `<<arg KEY as=text|json>>VALUE<</arg>>`. As a row of the table, with no code of its
    /// own, its calls are read whole and streamed in pieces of any size, the text before them the content, and a forced call opens in it.
    pub(crate) fn made_up() -> Row {
        let mut r = Row::xml();
        r.name = "made-up".into();
        r.call = Shape::Tagged(Tagged {
            open: "<<calls>>".into(),
            close: "<</calls>>".into(),
            func: "<<fn ".into(),
            name_end: ">>".into(),
            func_end: "<</fn>>".into(),
            param: "<<arg ".into(),
            param_end: "<</arg>>".into(),
            typing: Typing::Flag { attr: " as=".into(), end: ">>".into(), json: "json".into(), text: "text".into() },
            one_per_block: false,
            bare: false,
            wrap: None,
        });
        r
    }

    /// A value whose schema is not text is read as a Python literal where it is not JSON (a template that prints a list or a dict as Jinja does, MiniCPM5's):
    /// vLLM's `ast.literal_eval`. What is not a literal stays text.
    #[test]
    fn a_python_literal_is_read_as_json() {
        let j = |t: &str| py_literal(t).map(|v| json::to_compact(&v));
        assert_eq!(j("['Bern', \"Basel\", 3, -1.5e2, True, None]").as_deref(), Some(r#"["Bern","Basel",3,-1.5e2,true,null]"#));
        assert_eq!(j(" {'pace': 'slow', 2: (1, 2,), 'esc': 'it\\'s\\n'} ").as_deref(), Some(r#"{"pace":"slow","2":[1,2],"esc":"it's\n"}"#));
        let deep = "[".repeat(100);
        for bad in ["[1, 2", "{'a' 1}", "x", "[1] + [2]", "{1, 2}", "'a' 'b'", "'\\q'", "01x", deep.as_str()] {
            assert_eq!(j(bad), None, "{bad}");
        }
        let list = v(r#"{"type":"array"}"#);
        assert_eq!(typed("['a', 'b']", Some(&list)), r#"["a", "b"]"#);
        assert_eq!(typed("[a, b]", Some(&list)), r#""[a, b]""#);
    }

    #[test]
    fn a_made_up_markup_is_a_row() {
        let row = made_up();
        let reply = "Sure.<<calls>>\n<<fn forecast>>\n<<arg city as=text>>São Paulo<</arg>>\n<<arg days as=json>>3<</arg>>\n<</fn>>\n<<fn forecast>>\n<<arg city as=text>>Rome<</arg>>\n<</fn>>\n<</calls>>";
        let want = vec![call("forecast", r#"{"city": "São Paulo", "days": 3}"#), call("forecast", r#"{"city": "Rome"}"#)];
        let e = extract(reply, &row, &[v(FORECAST)]);
        assert_eq!((e.content.as_deref(), e.calls.clone()), (Some("Sure."), want.clone()));
        let cs: Vec<char> = reply.chars().collect();
        for n in [1usize, 2, 5, 1000] {
            let pieces: Vec<String> = cs.chunks(n).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            assert_eq!(sum(&row, &[v(FORECAST)], &refs), ("Sure.".to_string(), want.clone()), "pieces of {n}");
        }
        assert_eq!(row.forced(&ToolChoice::Named("forecast".into())).as_deref(), Some("<<calls>>\n<<fn forecast>>\n"));
        assert_eq!(extract("No calls <<here>>.", &row, &[]), text_only("No calls <<here>>."));
    }

    /// #1010: Cosmos3-Edge's replies with a tool, recorded on an L4 (v0.40.0, temperature 0, the bf16 release and the NF4 checkpoint), read by the row derived from
    /// its template. The model writes its call with no `<tool_call>` around it and its arguments in markups of its own (`<parameter>city</parameter>\nvalue=Paris`,
    /// `<parameter>\ncity=Paris`), not its template's `<parameter=city>`: the function is a call with no arguments, as vLLM's `qwen3_coder` reads it, whole and
    /// streamed alike (the stream read no call of a function outside a block, and sent its markup as text with the finish reason `stop`). A reply whose function
    /// has no `<` (the NF4 checkpoint's `function=get_weather`) is text, whole and streamed.
    #[test]
    fn cosmos3_edge_replies_are_read_the_same_whole_and_streamed() {
        let row = Chat::from_template(include_str!("../tests/fixtures/chat_cosmos3.jinja")).unwrap().row().clone();
        let tools = vec![json::parse(r#"{"type":"function","function":{"name":"get_weather","description":"Get the current weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"}},"required":["city"]}}}"#).unwrap()];
        let replies: [(&str, Vec<&str>, Option<&str>); 6] = [
            // the bf16 release, chat completions, the reply after its thinking (a completion of the same prompt, its tokens)
            (
                "bf16 auto",
                vec![
                    "\n",
                    "<",
                    "function",
                    "=",
                    "get",
                    "_",
                    "weather",
                    ">\n",
                    "<",
                    "parameter",
                    ">",
                    "city",
                    "</",
                    "parameter",
                    ">\n",
                    "value",
                    "=",
                    "Paris",
                    "\n",
                    "</",
                    "parameter",
                    ">\n",
                    "<",
                    "description",
                    ">The",
                    " current",
                    " weather",
                    " in",
                    " Paris",
                    ".\n",
                    "```",
                ],
                Some("get_weather"),
            ),
            // streamed: the pieces the stream sent as text
            (
                "bf16 auto streamed",
                vec!["<function=", "get", "_", "weather", ">", "\n<parameter", ">", "\ncity", "=", "Paris", "\n</", "parameter", ">", "\n</", "function", ">"],
                Some("get_weather"),
            ),
            // the Anthropic route, streamed (thinking off)
            (
                "bf16 messages streamed",
                vec![
                    "<function=get",
                    "_",
                    "weather",
                    ">",
                    "\n<parameter",
                    ">",
                    "Paris",
                    "</",
                    "parameter",
                    ">",
                    "\n</",
                    "parameters",
                    ">",
                    "\n<parameter",
                    ">",
                    "cloud",
                    "y",
                    "</",
                    "box",
                    ">",
                    "\n<description",
                    ">The",
                    " current",
                    " weather",
                    " in",
                    " Paris",
                    ".</",
                    "description",
                    ">",
                    "\n</",
                    "function",
                    ">",
                ],
                Some("get_weather"),
            ),
            // the NF4 checkpoint: as the issue has it, and its streams
            ("nf4 auto", vec!["function=get_weather\n", "<parameter>city</parameter>\n", "value=Paris\n", "</parameter>\n", "</function>"], None),
            (
                "nf4 messages streamed",
                vec!["<function=get_weather>", "\n<parameter>\n<city>Paris</city>\n<optional>weather</parameter>", "\n</parameter>\n</function>"],
                Some("get_weather"),
            ),
            ("nf4 auto streamed", vec!["<function=weather_in_paris():", "\n<parameter>city=Paris</parameter>"], None),
        ];
        for (what, pieces, called) in replies {
            let whole = extract(&pieces.concat(), &row, &tools);
            let (content, calls) = sum(&row, &tools, &pieces);
            assert_eq!((whole.content.clone().unwrap_or_default(), whole.calls.clone()), (content.clone(), calls.clone()), "{what}: whole and streamed");
            match called {
                Some(name) => assert_eq!((whole.called, calls), (true, vec![call(name, "{}")]), "{what}"),
                None => assert!(!whole.called && calls.is_empty() && content == pieces.concat(), "{what}: {calls:?} {content:?}"),
            }
            // (a character at a time, the same)
            let cs = chars(&pieces.concat());
            let refs: Vec<&str> = cs.iter().map(String::as_str).collect();
            assert_eq!(sum(&row, &tools, &refs), (content, whole.calls), "{what}: a character at a time");
        }
    }

    /// GLM's calls, whole and streamed in pieces of any size: the name, each value typed by the tool's schema (a string as it is, an integer read, an object as JSON),
    /// the text before the first call as content; a block with no name is text; the forced prefixes; the format known by its template.
    #[test]
    fn glm_calls_whole_and_streamed() {
        let tools = vec![json::parse(r#"{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"word": {"type": "string"}, "limit": {"type": "integer"}, "opts": {"type": "object"}}}}}"#).unwrap()];
        let calls = "<tool_call>lookup<arg_key>word</arg_key><arg_value>12</arg_value><arg_key>limit</arg_key><arg_value>2</arg_value><arg_key>opts</arg_key><arg_value>{\"deep\": true}</arg_value></tool_call><tool_call>lookup\n<arg_key>word</arg_key>\n<arg_value>glyph</arg_value>\n</tool_call>";
        let reply = format!("Let me look.{calls}");
        let want = vec![
            Call { name: "lookup".into(), arguments: r#"{"word": "12", "limit": 2, "opts": {"deep": true}}"#.into() },
            Call { name: "lookup".into(), arguments: r#"{"word": "glyph"}"#.into() },
        ];
        let e = extract(&reply, &Row::glm(), &tools);
        assert_eq!((e.content.as_deref(), e.calls.clone()), (Some("Let me look."), want.clone()));
        let cs: Vec<char> = reply.chars().collect();
        for n in [1usize, 2, 3, 7, 1000] {
            let pieces: Vec<String> = cs.chunks(n).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            assert_eq!(sum(&Row::glm(), &tools, &refs), ("Let me look.".to_string(), want.clone()), "pieces of {n}");
        }
        assert!(!extract("<tool_call><arg_key>x</arg_key><arg_value>1</arg_value></tool_call>", &Row::glm(), &tools).called);
        assert_eq!(Row::glm().forced(&ToolChoice::Required).as_deref(), Some("<tool_call>"));
        assert_eq!(Row::glm().forced(&ToolChoice::Named("lookup".into())).as_deref(), Some("<tool_call>lookup"));
        // (the format is the one the template writes: derived from GLM-5.3-Flash's; a template that names the marks and writes no call is refused, not guessed)
        let t = Chat::from_template(include_str!("../tests/fixtures/chat_glm53_tools.jinja")).unwrap();
        assert_eq!(Row::of(&t).0.call, Row::glm().call);
        let t = Chat::from_template("{% if tools %}<tool_call>{name}<arg_key>{key}</arg_key><arg_value>{value}</arg_value></tool_call>{% endif %}").unwrap();
        assert!(Row::of(&t).1.is_some_and(|why| why.contains("writes no tool call")), "{:?}", Row::of(&t).1);
    }
}
