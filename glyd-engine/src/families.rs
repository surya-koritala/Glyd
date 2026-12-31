//! Each family's tool calls and reasoning as its own chat template writes them: a conversation with a tool call and a reasoning is rendered through the family's real template, the call and the reasoning are cut out
//! of the rendered text (as the model writes them: a template shows its model what a call looks like), and read back through the family's reader and parser, whole and in pieces of every size. What comes
//! back is what went in. A change to a template or a parser that breaks a family breaks its test here.

use crate::chat::{Chat, Options};
use crate::reader::{Reader, Turned};
use crate::tools::{self, Call, Row, ToolEv, ToolStream, Turns};
use glyd_gpu::json::{self, Value};

const QWEN38: &str = include_str!("../tests/fixtures/chat_qwen38_tools.jinja");
const GLM53: &str = include_str!("../tests/fixtures/chat_glm53_tools.jinja");
const GEMMA4: &str = include_str!("../tests/fixtures/chat_gemma4_tools.jinja");
const MUSE: &str = include_str!("../tests/fixtures/chat_muse_atem.jinja");
const ERGO: &str = include_str!("../tests/fixtures/chat_ergo.jinja");
const INKLING: &str = include_str!("../tests/fixtures/chat_inkling.jinja");
const INKLING2: &str = include_str!("../tests/fixtures/chat_inkling2.jinja");
const MINICPM5: &str = include_str!("../tests/fixtures/chat_minicpm5.jinja");

/// The tool the conversation calls: a string, an integer, a number, a boolean, a list and an object of its parameters.
const TOOL: &str = r#"{"type":"function","function":{"name":"plan_trip","description":"Plan a trip","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"budget":{"type":"number"},"refundable":{"type":"boolean"},"stops":{"type":"array","items":{"type":"string"}},"prefs":{"type":"object"}},"required":["city"]}}}"#;
const ARGS: &str = r#"{"city":"Zürich","days":3,"budget":1250.5,"refundable":true,"stops":["Bern","Basel"],"prefs":{"pace":"slow","museums":2}}"#;
const THOUGHT: &str = "The user wants a trip plan, so I call the tool.";

fn parse(t: &str) -> Value {
    json::parse(t).unwrap()
}

/// The conversation rendered through `template`: the user's question, the assistant's reasoning and call, the tool's answer; the text the template writes for the assistant's turn (from the reasoning to the call's end).
fn rendered(template: &str, kwargs: Vec<(&str, Value)>) -> String {
    let chat = Chat::from_template(template).unwrap();
    let req = parse(&format!(
        r#"{{"messages":[{{"role":"user","content":"Plan a trip."}},{{"role":"assistant","content":"","reasoning_content":{reason},"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"plan_trip","arguments":{args}}}}}]}},{{"role":"tool","tool_call_id":"call_1","name":"plan_trip","content":"ok"}}],"tools":[{TOOL}]}}"#,
        reason = crate::server::jstr(THOUGHT),
        args = crate::server::jstr(ARGS)
    ));
    let messages = tools::template_messages(&req).unwrap();
    let mut o = Options::new(false);
    o.tools = req.get("tools").and_then(|t| t.as_array()).map(<[Value]>::to_vec);
    o.kwargs = kwargs.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    chat.render_json(&Value::Array(messages), &o).unwrap()
}

fn tools() -> Vec<Value> {
    vec![parse(TOOL)]
}

/// A JSON value written with its keys in order (a template that sorts a call's keys writes them in another order than the tool's schema does).
fn canon(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut m: Vec<&(String, Value)> = m.iter().collect();
            m.sort_by(|a, b| a.0.cmp(&b.0));
            format!("{{{}}}", m.iter().map(|(k, v)| format!("{k:?}:{}", canon(v))).collect::<Vec<_>>().join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canon).collect::<Vec<_>>().join(",")),
        other => json::to_compact(other),
    }
}

fn same_json(got: &str, want: &str) {
    assert_eq!(canon(&parse(got)), canon(&parse(want)), "{got}");
}

/// The calls a reply holds, whole.
fn whole(text: &str, row: &Row) -> Vec<Call> {
    let e = tools::extract(text, row, &tools());
    assert!(e.called, "no call in {text:?}");
    e.calls
}

/// The same reply through the tool parser as a stream, in pieces of `n` characters: the calls made of what it sends (a call's name when it is complete, its arguments in the pieces they come).
fn streamed(text: &str, row: &Row, n: usize) -> Vec<Call> {
    let mut s = ToolStream::new(row, &tools());
    let chars: Vec<char> = text.chars().collect();
    let mut calls: Vec<Call> = Vec::new();
    let mut take = |evs: Vec<ToolEv>| {
        for e in evs {
            match e {
                ToolEv::Start { index, name, .. } => {
                    assert_eq!(index, calls.len());
                    calls.push(Call { name, arguments: String::new() });
                }
                ToolEv::Args { index, args } => calls[index].arguments.push_str(&args),
                ToolEv::Content(_) => {}
            }
        }
    };
    for c in chars.chunks(n) {
        take(s.feed(&c.iter().collect::<String>()));
    }
    take(s.finish());
    calls
}

/// A family's call, read back in every way: whole, and streamed in pieces of several sizes.
fn round_trip(text: &str, row: &Row) {
    for c in whole(text, row) {
        assert_eq!(c.name, "plan_trip");
        same_json(&c.arguments, ARGS);
    }
    for n in [1, 3, 8, 1000] {
        let calls = streamed(text, row, n);
        assert_eq!(calls.len(), 1, "pieces of {n}: {calls:?}");
        assert_eq!(calls[0].name, "plan_trip");
        same_json(&calls[0].arguments, ARGS);
    }
}

/// The text of the assistant's turn that follows the user's question, from `from` to the first `to` after it (both kept).
fn cut<'a>(text: &'a str, from: &str, to: &str) -> &'a str {
    let turn = &text[text.find("Plan a trip.").unwrap_or_else(|| panic!("no question in {text}"))..];
    let a = turn.find(from).unwrap_or_else(|| panic!("no {from} in {turn}"));
    let b = a + turn[a..].find(to).unwrap_or_else(|| panic!("no {to} in {turn}")) + to.len();
    &turn[a..b]
}

/// The reasoning, read through `reader` (where there is one) and the reasoning split, in pieces of several sizes.
fn reasoning(text: &str, reader: Option<fn() -> Box<dyn Reader>>, in_thinking: bool) {
    for n in [1, 4, 1000] {
        let mut r = reader.map(|f| f());
        let mut split = if r.is_some() { crate::conv::Splitter::read() } else { crate::conv::Splitter::new(in_thinking) };
        let (mut think, mut answer) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        let mut feed = |piece: &str, split: &mut crate::conv::Splitter| {
            for (part, t) in split.feed(piece) {
                match part {
                    crate::conv::Part::Reasoning => think.push_str(&t),
                    crate::conv::Part::Content => answer.push_str(&t),
                }
            }
        };
        for c in chars.chunks(n) {
            let piece: String = c.iter().collect();
            let read = match &mut r {
                Some(r) => r.feed(&piece),
                None => piece,
            };
            feed(&read, &mut split);
        }
        let tail = r.as_mut().map(|r| r.finish()).unwrap_or_default();
        feed(&tail, &mut split);
        for (part, t) in split.finish() {
            match part {
                crate::conv::Part::Reasoning => think.push_str(&t),
                crate::conv::Part::Content => answer.push_str(&t),
            }
        }
        assert_eq!(think.trim(), THOUGHT, "pieces of {n}");
        assert!(answer.trim().is_empty(), "{answer:?}");
    }
}

/// Qwen3.8: `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>` (the XML of Qwen3.5 and Nemotron 3, vLLM's `qwen3_coder`), the thinking in `<think>`.
#[test]
fn qwen_3_8() {
    let t = rendered(QWEN38, vec![]);
    let chat = Chat::from_template(QWEN38).unwrap();
    assert_eq!((chat.row().derived, &chat.row().call, chat.row().reasoning.clone()), (true, &Row::xml().call, Some(("<think>".into(), "</think>".into()))));
    round_trip(cut(&t, "<tool_call>", "</tool_call>"), chat.row());
    reasoning(cut(&t, "<think>", "</think>"), None, false);
}

/// GLM-5.3-Flash: `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>`, the thinking in `<think>`.
#[test]
fn glm_5_3_flash() {
    let t = rendered(GLM53, vec![]);
    let chat = Chat::from_template(GLM53).unwrap();
    assert_eq!((chat.row().derived, &chat.row().call, chat.row().reasoning.clone()), (true, &Row::glm().call, Some(("<think>".into(), "</think>".into()))));
    round_trip(cut(&t, "<tool_call>", "</tool_call>"), chat.row());
    reasoning(cut(&t, "<think>", "</think>"), None, false);
}

/// The releases larger than one machine, each through its own release's template (#333): GLM-5.3's (`glm_moe_dsa`, not -Flash's: its media are a
/// reminder, not marks), Qwen3.8-2.4T-A95B's (no vision marks; thinking cannot be turned off) and the first DeepSeek-V4.1-Flash's (before -1017's
/// effort names and content blocks). Each is read by its family's row, whole and in pieces, and its thinking split as the family's is.
#[test]
fn the_large_releases_own_templates() {
    let glm = include_str!("../tests/fixtures/chat_glm_moe_dsa.jinja");
    let chat = Chat::from_template(glm).unwrap();
    assert_eq!((chat.row().derived, &chat.row().call, chat.row().reasoning.clone()), (true, &Row::glm().call, Some(("<think>".into(), "</think>".into()))));
    let t = rendered(glm, vec![]);
    round_trip(cut(&t, "<tool_call>", "</tool_call>"), chat.row());
    reasoning(cut(&t, "<think>", "</think>"), None, false);
    let qwen = include_str!("../tests/fixtures/chat_qwen38_moe.jinja");
    let chat = Chat::from_template(qwen).unwrap();
    assert_eq!((chat.row().derived, &chat.row().call, chat.row().reasoning.clone()), (true, &Row::xml().call, Some(("<think>".into(), "</think>".into()))));
    let t = rendered(qwen, vec![]);
    round_trip(cut(&t, "<tool_call>", "</tool_call>"), chat.row());
    reasoning(cut(&t, "<think>", "</think>"), None, false);
    // (its template refuses a request that turns thinking off, in its own words)
    let c = Chat::from_template(qwen).unwrap();
    let mut o = Options::new(false);
    o.kwargs = vec![("enable_thinking".to_string(), Value::Bool(false))];
    let user = parse(r#"[{"role":"user","content":"hi"}]"#);
    let e = c.render_json(&user, &o).unwrap_err().msg;
    assert!(e.contains("Disabling thinking is not supported"), "{e}");
    let ds = include_str!("../tests/fixtures/chat_deepseek_v41_first.jinja");
    let chat = Chat::from_template(ds).unwrap();
    assert_eq!(chat.row().call, Row::dsml_v41().call);
    round_trip(cut(&rendered(ds, vec![]), "<｜DSML｜ calls>", "</｜DSML｜ calls>"), chat.row());
}

/// Ergo: `<ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>` a call (its release's control tokens), the thinking in `<ctrl1>` ... `<ctrl2>`, which the generation
/// prompt opens after the assistant's label (and closes at once where `enable_thinking` is false).
#[test]
fn ergo() {
    let t = rendered(ERGO, vec![]);
    let chat = Chat::from_template(ERGO).unwrap();
    assert_eq!((chat.row().name.as_str(), chat.row().reasoning.clone()), ("ergo", Some(("<ctrl1>".into(), "<ctrl2>".into()))));
    assert_eq!(chat.row().call, Row::ergo().call);
    round_trip(cut(&t, "<ctrl3>", "<ctrl4>"), chat.row());
    // (the thinking between its marks, as the reply writes it, the marks the row's)
    let thought = cut(&t, "<ctrl1>", "<ctrl2>");
    for n in [1, 4, 1000] {
        let mut split = crate::conv::Splitter::with_marks(false, "<ctrl1>", "<ctrl2>");
        let (mut think, mut answer) = (String::new(), String::new());
        let chars: Vec<char> = thought.chars().collect();
        let pieces: Vec<String> = chars.chunks(n).map(|c| c.iter().collect()).collect();
        let mut parts: Vec<(crate::conv::Part, String)> = pieces.iter().flat_map(|p| split.feed(p)).collect();
        parts.extend(split.finish());
        for (part, x) in parts {
            match part {
                crate::conv::Part::Reasoning => think.push_str(&x),
                crate::conv::Part::Content => answer.push_str(&x),
            }
        }
        assert_eq!((think.trim(), answer.trim()), (THOUGHT, ""), "pieces of {n}");
    }
    // (the generation prompt opens the thinking, and closes it where it is turned off)
    let prompt = |thinking: Option<bool>| {
        let m = Value::Array(vec![parse(r#"{"role":"user","content":"Hi"}"#)]);
        chat.render_json(&m, &Options::new(true).thinking(thinking)).unwrap()
    };
    assert!(prompt(None).ends_with("\nAssistant<ctrl0><ctrl1>") && prompt(Some(false)).ends_with("<ctrl1><ctrl2>"), "{}", prompt(None));
}

/// MiniCPM5: `<function name="NAME"><param name="KEY">VALUE</param>...</function>`, a call with no block around it, a text with a new line, a `<` or a `&`
/// between `<![CDATA[` and `]]>`, the thinking in `<think>`. No row is written for it: the row derived from its template serves it, and reads its calls whole
/// and in pieces, a text value written between the wrapping marks as what they hold.
#[test]
fn minicpm5() {
    let chat = Chat::from_template(MINICPM5).unwrap();
    let row = chat.row();
    assert!(row.derived && chat.tools_refused().is_none(), "{row:?}");
    let tools::Shape::Tagged(t) = &row.call else { panic!("{row:?}") };
    assert_eq!(
        (t.open.as_str(), t.func.as_str(), t.name_end.as_str(), t.param.as_str(), t.param_end.as_str(), t.func_end.as_str(), t.close.as_str()),
        ("<function name=\"", "<function name=\"", "\">", "<param name=\"", "</param>", "</function>", "</function>")
    );
    assert!(t.bare && t.one_per_block && t.wrap == Some(("<![CDATA[".into(), "]]>".into())), "{t:?}");
    assert_eq!(row.reasoning, Some(("<think>".into(), "</think>".into())));
    let text = rendered(MINICPM5, vec![]);
    round_trip(cut(&text, "<function name=", "</function>"), row);
    reasoning(cut(&text, "<think>", "</think>"), None, false);
    // (a text that holds a new line, a `<` and a `&`, as the template writes it: between the wrapping marks, read back as it was)
    let reply = "<function name=\"plan_trip\"><param name=\"city\"><![CDATA[Zürich\n<old town> & lake]]></param><param name=\"days\">3</param></function>";
    let e = tools::extract(reply, row, &tools());
    assert_eq!(e.calls.len(), 1, "{e:?}");
    same_json(&e.calls[0].arguments, r#"{"city":"Zürich\n<old town> & lake","days":3}"#);
    for n in [1, 5, 1000] {
        let calls = streamed(reply, row, n);
        same_json(&calls[0].arguments, r#"{"city":"Zürich\n<old town> & lake","days":3}"#);
    }
    // (a call forced by name opens at the function's mark, and its name; one required opens at the mark)
    use tools::ToolChoice;
    assert_eq!(row.forced(&ToolChoice::Named("plan_trip".into())).as_deref(), Some("<function name=\"plan_trip\">"));
    assert_eq!(row.forced(&ToolChoice::Required).as_deref(), Some("<function name=\""));
}

/// Gemma 4: `<|tool_call>call:NAME{key:<|"|>text<|"|>,...}<tool_call|>`, the thinking in `<|channel>thought\n...<channel|>`; both through its reader, the call then read as a hermes one.
#[test]
fn gemma_4() {
    let t = rendered(GEMMA4, vec![("preserve_thinking", Value::Bool(true))]);
    let chat = Chat::from_template(GEMMA4).unwrap();
    assert!(chat.is_gemma() && chat.row().name == "gemma" && chat.row().call == Row::hermes().call && chat.row().turn == Some(tools::Turn::Gemma));
    let row = chat.row();
    let call = cut(&t, "<|tool_call>", "<tool_call|>");
    for n in [1, 3, 8, 1000] {
        let mut g = Turned::new(Turns::gemma(), false, false);
        let chars: Vec<char> = call.chars().collect();
        let mut read: String = chars.chunks(n).map(|c| g.feed(&c.iter().collect::<String>())).collect();
        read.push_str(&g.finish());
        let calls = whole(&read, row);
        assert_eq!(calls.len(), 1, "pieces of {n}: {read}");
        assert_eq!(calls[0].name, "plan_trip");
        same_json(&calls[0].arguments, ARGS);
        // (read as a stream: the same call, its arguments in pieces)
        let calls = streamed(&read, row, 5);
        assert_eq!(calls.len(), 1);
        same_json(&calls[0].arguments, ARGS);
    }
    reasoning(cut(&t, "<|channel>thought\n", "<channel|>"), Some(|| Box::new(Turned::new(Turns::gemma(), false, false))), false);
}

/// Muse (ATEM): `<|start|>assistant to=self<|message|>REASONING<|eom|>`, then `to=NAME<|message|><atem:function_calls>...</atem:function_calls>`, the answer to `user`; through its reader.
#[test]
fn muse() {
    let t = rendered(MUSE, vec![]);
    let chat = Chat::from_template(MUSE).unwrap();
    assert!(chat.is_muse() && chat.row().name == "atem" && chat.row().turn == Some(tools::Turn::Muse));
    let row = chat.row();
    // the call, as the model writes the message (header and block), read through the reader and parsed as ATEM
    let msg = cut(&t, "<|start|>assistant to=plan_trip<|message|>", "</atem:function_calls>");
    for n in [1, 3, 8, 1000] {
        let mut m = Turned::new(Turns::muse(), false, false);
        let chars: Vec<char> = msg.chars().collect();
        let mut read: String = chars.chunks(n).map(|c| m.feed(&c.iter().collect::<String>())).collect();
        read.push_str(&m.finish());
        assert!(read.starts_with("<atem:function_calls>"), "{read:?}");
        round_trip(&read, row);
    }
    // the reasoning, then the call: the thinking, the markup gone
    let both = format!("{}{}", cut(&t, "<|start|>assistant to=self<|message|>", "<|eom|>"), msg);
    let mut m = Turned::new(Turns::muse(), false, false);
    let read = m.feed(both.trim_start_matches("<|start|>assistant")) + &m.finish();
    let read = crate::reader::named(&read);
    assert!(read.starts_with("<think>") && read.contains(&format!("{THOUGHT}</think><atem:function_calls>")), "{read}");
    reasoning(cut(&t, "<|start|>assistant to=self<|message|>", "<|eom|>"), Some(|| Box::new(Turned::new(Turns::muse(), false, false))), false);
}

/// Inkling and Inkling 2 (the releases' templates): a turn is blocks under `<|message_model|>`, each closed by `<|end_message|>`: the thinking after
/// `<|content_thinking|>`, the answer after `<|content_text|>`, a call `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`; read through the
/// family's reader, the call then a hermes one. The reply as the template writes the turn, with its first header (Inkling 2 writes no generation
/// prompt) and without it (Inkling's generation prompt is the header), is read whole and streamed in pieces of several sizes: the thinking, no text,
/// one call and its arguments. So are a turn of thinking and an answer, two calls in a turn, and text under no mark, which is the answer.
#[test]
fn inkling() {
    use crate::reader::{ReaderKind, INK_END, INK_HEADER, INK_TEXT, INK_THINK};
    for (family, src) in [("Inkling", INKLING), ("Inkling 2", INKLING2)] {
        let t = rendered(src, vec![]);
        let chat = Chat::from_template(src).unwrap();
        let row = chat.row().clone();
        assert!(chat.is_inkling() && chat.tools_refused().is_none(), "{family}");
        assert_eq!((row.name.as_str(), &row.call, row.turn), ("inkling", &Row::hermes().call, Some(tools::Turn::Inkling)), "{family}");
        assert_eq!(row.reasoning, Some((INK_THINK.to_string(), INK_END.to_string())), "{family}");
        assert_eq!((row.split_marks().0.as_str(), row.answer_opening()), (crate::reader::THINK, "<|message_model|><|content_text|>"), "{family}");
        // (its calls' markup as the model writes them, derived from its template: the name after the block's head, the call's mark, the compact object of the
        // name and `args`, the block's close; a forced call's opening is made from it)
        let raw = row.raw.as_deref().unwrap_or_else(|| panic!("{family}: no raw row"));
        let want = tools::Shape::Json {
            open: "<|content_invoke_tool_json|>".into(),
            close: INK_END.into(),
            name: "name".into(),
            args: "args".into(),
            compact: true,
            head: INK_HEADER.into(),
        };
        assert_eq!((&raw.call, raw.sep.as_str(), raw.gap.as_str(), row.forces()), (&want, "", "", None), "{family}");
        assert_eq!(raw.forced(&tools::ToolChoice::Required).as_deref(), Some(INK_HEADER), "{family}");
        assert_eq!(
            raw.forced(&tools::ToolChoice::Named("plan_trip".into())).as_deref(),
            Some("<|message_model|>plan_trip<|content_invoke_tool_json|>{\"name\":\"plan_trip\",\"args\":"),
            "{family}"
        );
        // (the turn as the template writes it: the thinking's block, then the call's, its name before the mark and in the JSON, its keys sorted)
        let turn = cut(&t, INK_HEADER, "<|content_model_end_sampling|>");
        // (Inkling's template writes a turn's text block whatever it holds, Inkling 2's only where there is text)
        let empty = if family == "Inkling" { format!("{INK_HEADER}{INK_TEXT}{INK_END}") } else { String::new() };
        let head =
            format!("{INK_HEADER}{INK_THINK}{THOUGHT}{INK_END}{empty}{INK_HEADER}plan_trip<|content_invoke_tool_json|>{{\"name\":\"plan_trip\",\"args\":{{");
        assert!(turn.starts_with(&head) && turn.ends_with(&format!("}}}}{INK_END}<|content_model_end_sampling|>")), "{family}: {turn}");
        same_json(&turn[head.len() - 1..turn.len() - format!("}}{INK_END}<|content_model_end_sampling|>").len()], ARGS);
        let kind = Some(ReaderKind::Inkling { in_answer: false });
        for reply in [turn, &turn[INK_HEADER.len()..], turn.trim_end_matches("<|content_model_end_sampling|>")] {
            for n in [1, 3, 8, 1000] {
                let s = seen(kind, row.clone(), false, reply, n);
                assert_eq!((s.reasoning.concat().trim(), s.content.trim(), s.finish, s.calls.len()), (THOUGHT, "", "tool_calls", 1), "{family}, pieces of {n}");
                assert_eq!(s.calls[0].0, "plan_trip", "{family}, pieces of {n}");
                same_json(&s.calls[0].1.concat(), ARGS);
            }
            // (whole: the reader's text through the reasoning split and the tool parser)
            let mut r = Turned::new(Turns::inkling(), false, false);
            let read = r.feed(reply) + &r.finish();
            let (think, rest) = crate::conv::Splitter::read().whole(&read);
            assert_eq!(think.trim(), THOUGHT, "{family}: {read}");
            round_trip(&rest, &row);
        }
        reasoning(&format!("{INK_HEADER}{INK_THINK}{THOUGHT}{INK_END}"), Some(|| Box::new(Turned::new(Turns::inkling(), false, false))), false);
        // (thinking, then an answer; the answer alone; an answer the prompt opened, `inkling_answer`; text under no mark)
        let answer = "Three days in Zürich.";
        let thought = format!("{INK_THINK}{THOUGHT}{INK_END}{INK_HEADER}{INK_TEXT}{answer}{INK_END}<|content_model_end_sampling|>");
        for (reply, in_answer, think) in [
            (thought.clone(), false, THOUGHT),
            (format!("{INK_HEADER}{thought}"), false, THOUGHT),
            (format!("{INK_HEADER}{INK_TEXT}{answer}{INK_END}"), false, ""),
            (format!("{answer}{INK_END}"), true, ""),
            (answer.to_string(), false, ""),
        ] {
            for n in [1, 4, 1000] {
                let s = seen(Some(ReaderKind::Inkling { in_answer }), row.clone(), false, &reply, n);
                assert_eq!(
                    (s.reasoning.concat().trim(), s.content.trim(), s.finish, s.calls.len()),
                    (think, answer, "stop", 0),
                    "{family}: {reply}, pieces of {n}"
                );
            }
        }
        // (two calls in a turn, each a block of its own)
        let call = |args: &str| format!("{INK_HEADER}plan_trip<|content_invoke_tool_json|>{{\"name\":\"plan_trip\",\"args\":{args}}}{INK_END}");
        let two = format!("{}{}", call(ARGS), call(ARGS2));
        for n in [1, 5, 1000] {
            let s = seen(kind, row.clone(), false, &two, n);
            assert_eq!((s.calls.len(), s.content.trim(), s.finish), (2, "", "tool_calls"), "{family}, pieces of {n}");
            same_json(&s.calls[0].1.concat(), ARGS);
            same_json(&s.calls[1].1.concat(), ARGS2);
        }
        // (where the prompt leaves the reply: at the header or before it, a block not yet begun; inside a text block the prompt opened)
        let m = Value::Array(vec![parse(r#"{"role":"user","content":"Hi"}"#)]);
        let prompt = chat.render_json(&m, &Options::new(true)).unwrap();
        assert_eq!(prompt.ends_with(INK_HEADER), family == "Inkling", "{family}: {prompt}");
        assert_eq!(ReaderKind::of(&row, &prompt), Some(ReaderKind::Inkling { in_answer: false }), "{family}");
        let opened = format!("{prompt}{}", crate::reader::inkling_answer(&prompt));
        assert!(opened.ends_with(&format!("<|end_message|>{INK_HEADER}{INK_TEXT}")), "{family}: {opened}");
        assert_eq!(ReaderKind::of(&row, &format!("{opened}{{")), Some(ReaderKind::Inkling { in_answer: true }), "{family}");
        // (the reader's row serves it; the row derived from the template is its calls' markup, which no reader takes alone: a template of that markup and no
        // turn reader of its own is refused in words)
        let d = chat.derive_row().unwrap();
        assert_eq!(&d.call, &want, "{family}");
        let alone = src.replace("<|end_message|>", "<|end_block|>");
        let other = Chat::from_template(&alone).unwrap();
        assert!(
            !other.is_inkling() && other.tools_refused().is_some_and(|why| why.contains("name before the call's block")),
            "{family}: {:?}",
            other.tools_refused()
        );
    }
}

/// An answer to the user after thinking: Muse's `to=user` message is the text, Gemma's text follows its channel.
#[test]
fn the_answer_after_the_reasoning() {
    let split = |reply: &str, mut r: Box<dyn Reader>| {
        let read = r.feed(reply) + &r.finish();
        crate::conv::Splitter::read().whole(&read)
    };
    let want = (THOUGHT.to_string(), "Three days in Zürich.".to_string());
    assert_eq!(
        split(&format!("<|channel>thought\n{THOUGHT}<channel|>Three days in Zürich.<turn|>"), Box::new(Turned::new(Turns::gemma(), false, false))),
        want
    );
    assert_eq!(
        split(
            &format!(" to=self<|message|>{THOUGHT}<|eom|><|start|>assistant to=user<|message|>Three days in Zürich.<|eot|>"),
            Box::new(Turned::new(Turns::muse(), false, false))
        ),
        want
    );
}

/// A tokenizer whose tokens are `pieces`, and their ids in the order given (a piece that comes again is the same token).
fn tokens_of(pieces: &[&str]) -> (crate::tok::Tok, Vec<u32>) {
    let mut words: Vec<&str> = Vec::new();
    let ids = pieces
        .iter()
        .map(|p| {
            let at = words.iter().position(|w| w == p).unwrap_or_else(|| {
                words.push(p);
                words.len() - 1
            });
            at as u32 + 1
        })
        .collect();
    (crate::tok::tests::toy(&words), ids)
}

/// `pieces` of a reply, each a token of its own, through the choice the server makes: the thinking, the answer and the calls' names, streamed or whole.
fn parted(row: &Row, pieces: &[&str], stream: bool) -> (String, String, Vec<String>) {
    use crate::choice::{Cfg, Choice, ToolsCfg};
    let (tok, ids) = tokens_of(pieces);
    let tools = ToolsCfg { choice: tools::ToolChoice::Auto, parallel: true, row: row.clone(), list: tools(), prefix: String::new(), stream };
    let reader = crate::reader::ReaderKind::of(row, "");
    let mut c = Choice::new(Cfg { chat: true, tools: Some(tools), reader, marks: Some(row.split_marks()), ..Cfg::default() });
    let (mut think, mut answer, mut calls) = (String::new(), String::new(), Vec::new());
    let mut take = |d: crate::choice::Delta| {
        think.push_str(&d.reasoning);
        answer.push_str(&d.content);
        calls.extend(d.calls.into_iter().filter_map(|e| if let ToolEv::Start { name, .. } = e { Some(name) } else { None }));
    };
    ids.into_iter().for_each(|id| take(c.token(&tok, id).unwrap()));
    let (d, done) = c.end(&tok, crate::sched::Finish::Stop).unwrap();
    take(d);
    if stream {
        (think, answer, calls)
    } else {
        (c.reasoning.clone(), done.content.unwrap_or_default(), done.calls.into_iter().map(|c| c.name).collect())
    }
}

/// `reply` read as `want` (thinking, answer, calls), streamed and whole, a character at a time and cut in two at every place.
fn parts_as(family: &str, row: &Row, reply: &str, want: (&str, &str, &[&str])) {
    let want = (want.0.to_string(), want.1.to_string(), want.2.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    for stream in [true, false] {
        let ends: Vec<usize> = reply.char_indices().map(|(i, _)| i).skip(1).chain([reply.len()]).collect();
        for &at in &ends {
            let pieces: Vec<&str> = [&reply[..at], &reply[at..]].into_iter().filter(|p| !p.is_empty()).collect();
            assert_eq!(parted(row, &pieces, stream), want, "{family}, stream {stream}, cut at {at}: {reply:?}");
        }
        let one: Vec<&str> = std::iter::once(0).chain(ends.iter().copied()).zip(&ends).map(|(a, &b)| &reply[a..b]).collect();
        assert_eq!(parted(row, &one, stream), want, "{family}, stream {stream}, a character at a time: {reply:?}");
    }
}

/// Each family whose turns a reader reads: its row, and how it writes an answer's text, a thought, and the call of `plan_trip`.
type Writes = (&'static str, Row, fn(&str) -> String, fn(&str) -> String, &'static str);
fn turn_families() -> Vec<Writes> {
    let file = |f: &str| std::fs::read_to_string(format!("{}/tests/fixtures/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let row = |src: &str| Chat::from_template(src).unwrap().row().clone();
    vec![
        ("Gemma 4", row(GEMMA4), |t| t.to_string(), |t| format!("<|channel>thought\n{t}<channel|>"), "<|tool_call>call:plan_trip{days:3}<tool_call|>"),
        (
            "Muse",
            row(MUSE),
            |t| format!("<|start|>assistant to=user<|message|>{t}<|eom|>"),
            |t| format!("<|start|>assistant to=self<|message|>{t}<|eom|>"),
            "<|start|>assistant to=plan_trip<|message|><atem:function_calls><atem:invoke name=\"plan_trip\"><atem:parameter name=\"days\">3</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
        ),
        (
            "Inkling",
            row(INKLING),
            |t| format!("<|message_model|><|content_text|>{t}<|end_message|>"),
            |t| format!("<|message_model|><|content_thinking|>{t}<|end_message|>"),
            "<|message_model|>plan_trip<|content_invoke_tool_json|>{\"name\":\"plan_trip\",\"args\":{\"days\":3}}<|end_message|>",
        ),
        (
            "Beam",
            row(&file("chat_beam.jinja")),
            |t| format!("<|start|>assistant<|channel|>final<|message|>{t}<|end|>"),
            |t| format!("<|start|>assistant<|channel|>analysis<|message|>{t}<|end|>"),
            "<|start|>assistant to=plan_trip<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"days\">\n3\n</rfl:parameter><|call|>",
        ),
        ("AliceAI", row(&file("chat_aliceai.jinja")), |t| t.to_string(), |t| format!("[COT_START]{t}[COT_END]"), "[TOOL_CALL_START]plan_trip\n{\"days\":3}"),
        (
            "Kimi-K3",
            row(crate::chat::KIMI_CHAT),
            |t| format!("<|open|>response<|sep|>{t}<|close|>response<|sep|>"),
            |t| format!("<|open|>think<|sep|>{t}<|close|>think<|sep|>"),
            "<|open|>tools<|sep|><|open|>call tool=\"plan_trip\" index=\"1\"<|sep|><|open|>argument key=\"days\" type=\"number\"<|sep|>3<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
        ),
    ]
}

/// A model may think again after it has begun its answer (Gemma 4 opens an empty channel between two pieces of text): what stands between the family's own marks
/// is thinking wherever it stands, the marks are in neither part, and thinking with nothing in it leaves nothing. The text around it stays as it was written.
#[test]
fn thinking_after_the_answer_began_is_thinking() {
    for (family, row, text, thought, call) in turn_families() {
        let (a, b) = (text("Let me look.\n"), text("\nIt is mended."));
        for (inside, read) in [("", ""), ("Is m[3] a string?", "Is m[3] a string?")] {
            let t = thought(inside);
            parts_as(family, &row, &format!("{a}{t}{b}"), (read, "Let me look.\n\nIt is mended.", &[]));
            // (and before a call, and where the reply ends with it)
            parts_as(family, &row, &format!("{a}{t}{call}"), (read, "Let me look.\n", &["plan_trip"]));
        }
        // (thought before the answer and again within it: both, a line between them)
        let twice = format!("{}{a}{}{b}", thought("One."), thought("Two."));
        parts_as(family, &row, &twice, ("One.\nTwo.", "Let me look.\n\nIt is mended.", &[]));
    }
}

/// The marks a reader puts about the thinking are its own: where a reply is not split (a plain completion) a client is sent their names, a client's stop string that
/// names one is found at the mark, and the same characters in the model's text are none of them.
#[test]
fn a_readers_marks_are_named_or_found_and_never_written() {
    use crate::choice::{Cfg, Choice};
    let row = Chat::from_template(GEMMA4).unwrap().row().clone();
    let reader = crate::reader::ReaderKind::of(&row, "");
    let read = |cfg: Cfg, reply: &str| {
        let pieces: Vec<String> = reply.chars().map(String::from).collect();
        let (tok, ids) = tokens_of(&pieces.iter().map(String::as_str).collect::<Vec<_>>());
        let mut c = Choice::new(Cfg { reader, marks: Some(row.split_marks()), ..cfg });
        for id in ids {
            c.token(&tok, id).unwrap();
            if c.stopped() {
                break;
            }
        }
        let (_, done) = c.end(&tok, crate::sched::Finish::Stop).unwrap();
        (c.reasoning.clone(), done.content.unwrap_or_default(), done.stop)
    };
    let reply = "One.<|channel>thought\nHm.<channel|>Two.";
    let (none, of) = (String::new(), |s: &str| s.to_string());
    assert_eq!(read(Cfg::default(), reply), (none.clone(), of("One.<think>Hm.</think>Two."), None));
    let stop = Cfg { chat: true, stops: vec![of("</think>")], ..Cfg::default() };
    assert_eq!(read(stop, reply), (of("Hm."), of("One."), Some(of("</think>"))));
    let written = format!("One{}Two{}.", crate::reader::THINK, crate::reader::THOUGHT);
    assert_eq!(read(Cfg { chat: true, ..Cfg::default() }, &written), (none, of("One\u{FFFD}Two\u{FFFD}."), None));
}

/// `<think>` and `</think>` that a model of such a family writes as text are text, at the start of its answer and within it: its thinking has marks of its own.
#[test]
fn a_think_tag_written_as_text_is_text() {
    for (family, row, text, thought, _) in turn_families() {
        for said in ["<think>x</think> are marks.", "The marks <think> and </think> stand alone.", "```\n<think>\n```", "</think>"] {
            parts_as(family, &row, &text(said), ("", said, &[]));
            parts_as(family, &row, &format!("{}{}", thought("Hm: </think>?"), text(said)), ("Hm: </think>?", said, &[]));
        }
    }
}

/// The reader that the template names, and none for the formats the server reads as they are.
#[test]
fn which_reader() {
    use crate::reader::ReaderKind;
    let kind = |src: &str, prompt: &str| ReaderKind::of(Chat::from_template(src).unwrap().row(), prompt);
    assert_eq!(kind(GEMMA4, "<|turn>model\n<|channel>thought\n<channel|>"), Some(ReaderKind::Gemma { in_think: false }));
    assert_eq!(kind(GEMMA4, "<|turn>model\n<|channel>thought\n"), Some(ReaderKind::Gemma { in_think: true }));
    assert_eq!(kind(MUSE, "<|start|>assistant"), Some(ReaderKind::Muse { in_think: false, in_answer: false }));
    assert_eq!(kind(MUSE, "<|start|>assistant to=self<|message|>"), Some(ReaderKind::Muse { in_think: true, in_answer: false }));
    assert_eq!(kind(MUSE, "<|start|>assistant to=user<|message|>"), Some(ReaderKind::Muse { in_think: false, in_answer: true }));
    assert_eq!(kind(QWEN38, "<think>\n"), None);
    assert_eq!(kind(GLM53, "<|assistant|><think>"), None);
}

// ---- Kimi-K3 and DeepSeek-V4 (their formats as the engine's own templates write them: both releases keep their chat format in Python code, not a template) ----

/// Kimi-K3: the think channel, a response, and calls as `<|open|>call tool=...<|sep|><|open|>argument key=... type=...<|sep|>VALUE<|close|>argument<|sep|>`, read through its reader (a call is written when it closes).
#[test]
fn kimi_k3() {
    use crate::reader::Reader;
    let t = rendered(crate::chat::KIMI_CHAT, vec![]);
    let chat = Chat::from_template(crate::chat::KIMI_CHAT).unwrap();
    assert!(chat.is_xtml() && chat.row().name == "xtml" && chat.row().turn == Some(tools::Turn::Kimi));
    // the reply as the model writes it, from inside the think channel the prompt opened, to the end of its calls
    let turn = &t[t.find("Plan a trip.").unwrap()..];
    let reply = {
        let a = turn.find("<|open|>think<|sep|>").unwrap() + "<|open|>think<|sep|>".len();
        let b = turn.find("<|close|>tools<|sep|>").unwrap() + "<|close|>tools<|sep|>".len();
        &turn[a..b]
    };
    for n in [1, 4, 1000] {
        let mut x = crate::xtml::Xtml::new(true);
        let chars: Vec<char> = reply.chars().collect();
        let mut read: String = chars.chunks(n).map(|c| Reader::feed(&mut x, &c.iter().collect::<String>())).collect();
        read.push_str(&Reader::finish(&mut x));
        let (think, answer) = crate::conv::Splitter::read().whole(&read);
        assert_eq!(think.trim(), THOUGHT, "pieces of {n}");
        for c in whole(&answer, chat.row()) {
            assert_eq!(c.name, "plan_trip");
            same_json(&c.arguments, ARGS);
        }
    }
}

/// DeepSeek-V4: the thinking in `<think>`, and calls in DSML blocks (`<｜DSML｜tool_calls>`), a string by `string="true"`, any other value as JSON.
#[test]
fn deepseek_v4() {
    let t = rendered(crate::chat::DSV4_CHAT, vec![]);
    let chat = Chat::from_template(crate::chat::DSV4_CHAT).unwrap();
    assert_eq!((chat.row().derived, &chat.row().call, chat.row().gap.as_str()), (true, &Row::dsml().call, "\n\n"));
    let block = cut(&t, "<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>");
    round_trip(block, chat.row());
    // (its template drops the reasoning of an earlier turn: the reply that opens the think block, as the prompt ends with `<think>`)
    reasoning(&format!("{THOUGHT}</think>\n\n"), None, true);
}

/// DeepSeek-V4.1 (its release's template): DSML with a space after `｜DSML｜` and the block `calls` (`Row::dsml_v41`), read back whole and in pieces.
#[test]
fn deepseek_v4_1() {
    let src = include_str!("../tests/fixtures/chat_deepseek_v41.jinja");
    let chat = Chat::from_template(src).unwrap();
    assert_eq!(chat.row().call, Row::dsml_v41().call);
    round_trip(cut(&rendered(src, vec![]), "<｜DSML｜ calls>", "</｜DSML｜ calls>"), chat.row());
}

// ---- the whole path: a recorded reply, token by token, as the server's choice reads it ----

/// What a client sees of a reply made of tokens: the reasoning's deltas, the content, each call's name and its arguments' pieces, and how the reply ended.
struct Seen {
    reasoning: Vec<String>,
    content: String,
    calls: Vec<(String, Vec<String>)>,
    finish: &'static str,
}

/// `reply` (the text a family's model writes, from where its generation prompt ends) as tokens of `n` characters, through the choice the server makes (its reader, its reasoning split, its tool parser, streaming).
fn seen(kind: Option<crate::reader::ReaderKind>, row: Row, in_thinking: bool, reply: &str, n: usize) -> Seen {
    seen_ending(kind, row, in_thinking, reply, n, &[])
}

/// `seen`, the reply ending where its answer writes one of `ends` (`choice::Cfg::ends`, as the server gives a reply with tools its template's `Chat::reply_ends`).
fn seen_ending(kind: Option<crate::reader::ReaderKind>, row: Row, in_thinking: bool, reply: &str, n: usize, ends: &[String]) -> Seen {
    use crate::choice::{Cfg, Choice, ToolsCfg};
    use crate::sched::Finish;
    use crate::tools::ToolChoice;
    let chars: Vec<char> = reply.chars().collect();
    let pieces: Vec<String> = chars.chunks(n).map(|c| c.iter().collect()).collect();
    let mut words: Vec<&str> = Vec::new();
    for p in &pieces {
        if !words.contains(&p.as_str()) {
            words.push(p);
        }
    }
    let tok = crate::tok::tests::toy(&words);
    // (a family whose thinking's marks are not `<think>`'s: its row's, as the server gives them)
    let marks = Some(row.split_marks()).filter(|m| m.0 != "<think>");
    let tools = ToolsCfg { choice: ToolChoice::Auto, parallel: true, row, list: tools(), prefix: String::new(), stream: true };
    let mut c = Choice::new(Cfg { chat: true, in_thinking, tools: Some(tools), reader: kind, marks, ends: ends.to_vec(), ..Cfg::default() });
    let mut seen = Seen { reasoning: Vec::new(), content: String::new(), calls: Vec::new(), finish: "" };
    let take = |d: crate::choice::Delta, seen: &mut Seen| {
        if !d.reasoning.is_empty() {
            seen.reasoning.push(d.reasoning);
        }
        seen.content.push_str(&d.content);
        for e in d.calls {
            match e {
                ToolEv::Start { index, name, .. } => {
                    assert_eq!(index, seen.calls.len());
                    seen.calls.push((name, Vec::new()));
                }
                ToolEv::Args { index, args } => seen.calls[index].1.push(args),
                ToolEv::Content(_) => {}
            }
        }
    };
    for p in &pieces {
        let id = words.iter().position(|w| w == p).unwrap() as u32 + 1;
        let d = c.token(&tok, id).unwrap();
        take(d, &mut seen);
    }
    let (d, done) = c.end(&tok, Finish::Stop).unwrap();
    take(d, &mut seen);
    seen.finish = done.finish_reason;
    seen
}

/// The recorded reply of a family: its assistant turn as its template writes it, from where the generation prompt ends to the end of the call.
fn recorded(family: &str) -> (Option<crate::reader::ReaderKind>, Row, bool, String) {
    use crate::reader::ReaderKind;
    let turn_of = |t: &str| t[t.find("Plan a trip.").unwrap()..].to_string();
    let upto = |turn: &str, from: &str, to: &str| {
        let a = turn.find(from).unwrap_or_else(|| panic!("no {from} in {turn}")) + from.len();
        let b = a + turn[a..].find(to).unwrap_or_else(|| panic!("no {to} in {turn}")) + to.len();
        turn[a..b].to_string()
    };
    match family {
        "qwen" | "glm" => {
            let src = if family == "qwen" { QWEN38 } else { GLM53 };
            let row = Chat::from_template(src).unwrap().row().clone();
            let turn = turn_of(&rendered(src, vec![]));
            // (the prompt ends with `<think>`: the reply is the thinking, its end and the call)
            (None, row, true, upto(&turn, "<think>", "</tool_call>").trim_start_matches('\n').to_string())
        }
        "minicpm5" => {
            let row = Chat::from_template(MINICPM5).unwrap().row().clone();
            let turn = turn_of(&rendered(MINICPM5, vec![]));
            // (the prompt ends with the assistant's label: the reply is the thinking with its marks, and the call)
            let a = turn.find("<think>").unwrap();
            (None, row, false, upto(&turn[a..], "", "</function>"))
        }
        "ergo" => {
            let row = Chat::from_template(ERGO).unwrap().row().clone();
            let turn = turn_of(&rendered(ERGO, vec![]));
            // (the prompt ends with `<ctrl1>`: the reply is the thinking, its end and the call)
            (None, row, true, upto(&turn, "<ctrl1>", "<ctrl4>"))
        }
        "gemma" => {
            let turn = turn_of(&rendered(GEMMA4, vec![("preserve_thinking", Value::Bool(true))]));
            let a = turn.find("<|channel>thought\n").unwrap();
            let b = turn.find("<tool_call|>").unwrap() + "<tool_call|>".len();
            (Some(ReaderKind::Gemma { in_think: false }), Chat::from_template(GEMMA4).unwrap().row().clone(), false, turn[a..b].to_string())
        }
        "muse" => {
            let turn = turn_of(&rendered(MUSE, vec![]));
            (
                Some(ReaderKind::Muse { in_think: false, in_answer: false }),
                Chat::from_template(MUSE).unwrap().row().clone(),
                false,
                upto(&turn, "<|start|>assistant", "</atem:function_calls>"),
            )
        }
        "kimi" => {
            let turn = turn_of(&rendered(crate::chat::KIMI_CHAT, vec![]));
            let row = Chat::from_template(crate::chat::KIMI_CHAT).unwrap().row().clone();
            (Some(ReaderKind::Kimi { in_think: true }), row, false, upto(&turn, "<|open|>think<|sep|>", "<|close|>tools<|sep|>"))
        }
        "dsv4" => {
            let turn = turn_of(&rendered(crate::chat::DSV4_CHAT, vec![]));
            let block =
                turn[turn.find("<｜DSML｜tool_calls>").unwrap()..turn.find("</｜DSML｜tool_calls>").unwrap() + "</｜DSML｜tool_calls>".len()].to_string();
            (None, Chat::from_template(crate::chat::DSV4_CHAT).unwrap().row().clone(), true, format!("{THOUGHT}</think>\n\n{block}"))
        }
        other => panic!("{other}"),
    }
}

// ---- what a client is sent of each family's saved replies, byte for byte: the record the table of parsers was checked against ----

/// The second call of a reply with two.
const ARGS2: &str = r#"{"city":"Bern","days":1}"#;

/// The conversation of `rendered` with `calls` calls in the assistant's turn (the first with `ARGS`, the second with `ARGS2`), and the assistant's turn as the
/// template writes it: from the user's question to the end of the last call.
fn turn_with(template: &str, kwargs: Vec<(&str, Value)>, calls: usize, last: &str) -> String {
    let chat = Chat::from_template(template).unwrap();
    let call =
        |i: usize, args: &str| format!(r#"{{"id":"call_{i}","type":"function","function":{{"name":"plan_trip","arguments":{}}}}}"#, crate::server::jstr(args));
    let list: Vec<String> = [ARGS, ARGS2].iter().take(calls).enumerate().map(|(i, a)| call(i + 1, a)).collect();
    let req = parse(&format!(
        r#"{{"messages":[{{"role":"user","content":"Plan a trip."}},{{"role":"assistant","content":"","reasoning_content":{reason},"tool_calls":[{list}]}},{{"role":"tool","tool_call_id":"call_1","name":"plan_trip","content":"TOOL-ANSWER"}}],"tools":[{TOOL}]}}"#,
        reason = crate::server::jstr(THOUGHT),
        list = list.join(",")
    ));
    let messages = tools::template_messages(&req).unwrap();
    let mut o = Options::new(false);
    o.tools = req.get("tools").and_then(|t| t.as_array()).map(<[Value]>::to_vec);
    o.kwargs = kwargs.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let t = chat.render_json(&Value::Array(messages), &o).unwrap();
    let turn = &t[t.find("Plan a trip.").unwrap()..t.find("TOOL-ANSWER").unwrap()];
    turn[..turn.rfind(last).unwrap_or_else(|| panic!("no {last} in {turn}")) + last.len()].to_string()
}

/// A family's saved replies (the text its model writes from where the prompt ends): its call, two calls, and an answer after its thinking.
fn saved(family: &str) -> Vec<(&'static str, String)> {
    let from = |turn: &str, mark: &str| turn[turn.find(mark).unwrap_or_else(|| panic!("no {mark} in {turn}")) + mark.len()..].to_string();
    let answer = "Three days in Zürich.";
    let two = match family {
        "qwen" => from(&turn_with(QWEN38, vec![], 2, "</tool_call>"), "<think>").trim_start_matches('\n').to_string(),
        "glm" => from(&turn_with(GLM53, vec![], 2, "</tool_call>"), "<think>").trim_start_matches('\n').to_string(),
        "ergo" => from(&turn_with(ERGO, vec![], 2, "<ctrl4>"), "<ctrl1>"),
        "minicpm5" => {
            let t = turn_with(MINICPM5, vec![], 2, "</function>");
            t[t.find("<think>").unwrap()..].to_string()
        }
        "gemma" => {
            let t = turn_with(GEMMA4, vec![("preserve_thinking", Value::Bool(true))], 2, "<tool_call|>");
            t[t.find("<|channel>thought\n").unwrap()..].to_string()
        }
        "muse" => from(&turn_with(MUSE, vec![], 2, "</atem:function_calls>"), "<|start|>assistant"),
        "kimi" => from(&turn_with(crate::chat::KIMI_CHAT, vec![], 2, "<|close|>tools<|sep|>"), "<|open|>think<|sep|>"),
        "dsv4" => {
            let t = turn_with(crate::chat::DSV4_CHAT, vec![], 2, "</｜DSML｜tool_calls>");
            format!("{THOUGHT}</think>\n\n{}", &t[t.find("<｜DSML｜tool_calls>").unwrap()..])
        }
        other => panic!("{other}"),
    };
    let said = match family {
        "qwen" | "glm" | "dsv4" => format!("{THOUGHT}\n</think>\n\n{answer}"),
        "ergo" => format!("{THOUGHT}<ctrl2>{answer}"),
        "minicpm5" => format!("<think>\n{THOUGHT}\n</think>\n\n{answer}"),
        "gemma" => format!("<|channel>thought\n{THOUGHT}<channel|>{answer}<turn|>"),
        "muse" => format!(" to=self<|message|>{THOUGHT}<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>"),
        "kimi" => format!("{THOUGHT}<|close|>think<|sep|><|open|>response<|sep|>{answer}<|close|>response<|sep|><|close|>message<|sep|>"),
        other => panic!("{other}"),
    };
    vec![("call", recorded(family).3), ("two", two), ("answer", said)]
}

/// Everything a client is sent of `reply` as tokens of `n` characters through the server's choice, streamed or whole: each delta's reasoning, content and call
/// events (a call's id left out: it is random), then the finish, the calls and the content of the reply's end.
fn transcript(family: &str, reply: &str, n: usize, stream: bool) -> String {
    use crate::choice::{Cfg, Choice, ToolsCfg};
    use crate::sched::Finish;
    use crate::tools::ToolChoice;
    let (kind, row, in_thinking, _) = recorded(family);
    let chars: Vec<char> = reply.chars().collect();
    let pieces: Vec<String> = chars.chunks(n).map(|c| c.iter().collect()).collect();
    let mut words: Vec<&str> = Vec::new();
    for p in &pieces {
        if !words.contains(&p.as_str()) {
            words.push(p);
        }
    }
    let tok = crate::tok::tests::toy(&words);
    // (a family whose thinking's marks are not `<think>`'s: its row's, as the server gives them)
    let marks = Some(row.split_marks()).filter(|m| m.0 != "<think>");
    let tools = ToolsCfg { choice: ToolChoice::Auto, parallel: true, row, list: tools(), prefix: String::new(), stream };
    let mut c = Choice::new(Cfg { chat: true, in_thinking, tools: Some(tools), reader: kind, marks, ..Cfg::default() });
    let mut out = String::new();
    let take = |d: crate::choice::Delta, out: &mut String| {
        if !d.reasoning.is_empty() {
            out.push_str(&format!("R {:?}\n", d.reasoning));
        }
        if !d.content.is_empty() {
            out.push_str(&format!("C {:?}\n", d.content));
        }
        for e in d.calls {
            out.push_str(&match e {
                ToolEv::Start { index, name, .. } => format!("S {index} {name:?}\n"),
                ToolEv::Args { index, args } => format!("A {index} {args:?}\n"),
                ToolEv::Content(t) => format!("T {t:?}\n"),
            });
        }
    };
    for p in &pieces {
        let id = words.iter().position(|w| w == p).unwrap() as u32 + 1;
        let d = c.token(&tok, id).unwrap();
        take(d, &mut out);
    }
    let (d, done) = c.end(&tok, Finish::Stop).unwrap();
    take(d, &mut out);
    out.push_str(&format!("F {} {:?} {:?}\n", done.finish_reason, done.calls, done.content));
    out
}

/// FNV-1a, 64 bits: a transcript's digest in the record.
fn digest(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Every family's saved replies, token by token in tokens of several sizes, streamed and whole: what a client is sent is what the record says, byte for byte
/// (`tests/fixtures/family_streams.txt`: a digest of each transcript, made by the parsers before the table of rows replaced them; GLYD_WRITE_RECORD=1 writes it again).
#[test]
fn every_family_streams_as_recorded() {
    let mut lines = Vec::new();
    for family in ["qwen", "glm", "gemma", "muse", "kimi", "dsv4", "ergo", "minicpm5"] {
        for (what, reply) in saved(family) {
            for n in [1, 3, 7, 1000] {
                for stream in [true, false] {
                    let t = transcript(family, &reply, n, stream);
                    // (what the record covers: two calls are two, an answer is no call and its text)
                    let calls = if stream { t.matches("\nS ").count() + t.starts_with("S ") as usize } else { t.matches("Call {").count() };
                    assert_eq!(calls, [("call", 1), ("two", 2), ("answer", 0)].iter().find(|w| w.0 == what).unwrap().1, "{family} {what} {n} {stream}: {t}");
                    assert!(what != "answer" || t.contains("Zürich."), "{family} {n} {stream}: {t}");
                    lines.push(format!("{family} {what} {n} {stream} {:016x}", digest(&t)));
                }
            }
        }
    }
    let got = lines.join("\n") + "\n";
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("family_streams.txt");
    if std::env::var_os("GLYD_WRITE_RECORD").is_some() {
        std::fs::write(&path, &got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
    for (g, w) in got.lines().zip(want.lines()) {
        if g != w {
            let mut f = g.split(' ');
            let (family, what, n, stream) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
            let reply = saved(family).into_iter().find(|(x, _)| *x == what).unwrap().1;
            panic!("{g} is not {w}:\n{}", transcript(family, &reply, n.parse().unwrap(), stream == "true"));
        }
    }
    assert_eq!(got.lines().count(), want.lines().count());
}

/// Each family's reply, token by token: the reasoning arrives as deltas and is the reasoning, the answer is empty, the call is `plan_trip` with the arguments it was written with, and the reply ends as a call's does.
/// Where a family writes its arguments as it goes (XML, DSML, ATEM, Gemma's), they arrive in pieces that make the arguments; where it writes a call whole (GLM's, Kimi's), in one.
#[test]
fn every_family_token_by_token() {
    // (family, its arguments arrive in pieces)
    for (family, in_pieces) in
        [("qwen", true), ("glm", false), ("gemma", true), ("muse", true), ("kimi", false), ("dsv4", true), ("ergo", true), ("minicpm5", true)]
    {
        let (kind, row, in_thinking, reply) = recorded(family);
        for n in [1, 3, 7, 1000] {
            let s = seen(kind, row.clone(), in_thinking, &reply, n);
            assert_eq!(s.reasoning.concat().trim(), THOUGHT, "{family}, tokens of {n}");
            if n == 1 {
                assert!(s.reasoning.len() > 5, "{family}: the reasoning comes as it is written: {:?}", s.reasoning);
            }
            assert!(s.content.trim().is_empty(), "{family}, tokens of {n}: {:?}", s.content);
            assert_eq!(s.calls.len(), 1, "{family}, tokens of {n}: {:?}", s.calls);
            assert_eq!(s.calls[0].0, "plan_trip", "{family}");
            same_json(&s.calls[0].1.concat(), ARGS);
            if n == 1 {
                assert_eq!(s.calls[0].1.len() > 1, in_pieces, "{family}: {:?}", s.calls[0].1);
            }
            assert_eq!(s.finish, "tool_calls", "{family}, tokens of {n}");
        }
    }
}

/// A reply with tools ends where its answer opens a tool's answer or the list of tools as its template writes them (`Chat::reply_ends`): each family's recorded
/// call, then a tool's answer the model made up, written as its template writes the tool's answer of `rendered`, and the call again, read as the server reads
/// it in tokens of 1, 3, 7 and 1000 characters: the first call alone, the reply a call's (without the marks, a family read by the table's parser reads the
/// second call too). A made-up answer with no call before it is not sent as text. A thinking that names the mark is not cut. Every template fixture's
/// marks are its own: the opening of a pair of one name the template writes around the tool's answer or a tool of the list, and nowhere in an assistant's turn
/// of a call (the conversation of `rendered` with no answer and a user's question after it). A family with none is read as before (Kimi-K3: its answer's marks
/// are `<|sep|>` and `<|close|>`, which every one of its turns writes; Ergo: control tokens of two names and a fence).
#[test]
fn a_reply_ends_where_it_writes_a_tools_answer() {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let qwen = s(&["<tool_response>", "<tools>"]);
    let cases: [(&str, &str, Vec<String>); 8] = [
        ("qwen", QWEN38, qwen.clone()),
        ("glm", GLM53, qwen.clone()),
        ("minicpm5", MINICPM5, qwen),
        ("gemma", GEMMA4, s(&["<|tool>"])),
        ("muse", MUSE, s(&["<tool_output name=\""])),
        ("dsv4", crate::chat::DSV4_CHAT, s(&["<tool_result>"])),
        ("kimi", crate::chat::KIMI_CHAT, Vec::new()),
        ("ergo", ERGO, Vec::new()),
    ];
    for (family, src, want) in cases {
        let chat = Chat::from_template(src).unwrap();
        assert_eq!(chat.reply_ends(), &want[..], "{family}");
        let Some(open) = want.iter().find(|m| chat.derive_tool_result().is_some_and(|r| r.0.starts_with(m.as_str()))) else { continue };
        // (the tool's answer as the template writes it, from its opening mark to its closing one)
        let t = rendered(src, vec![("preserve_thinking", Value::Bool(true))]);
        let close = chat.derive_tool_result().unwrap().1;
        let a = t.rfind(open.as_str()).unwrap();
        let made_up = &t[a..a + t[a..].find(close.as_str()).unwrap() + close.len()];
        assert!(made_up.contains("ok"), "{family}: {made_up}");
        let (kind, row, in_thinking, call) = recorded(family);
        let reply = format!("{call}\n{}\n{call}", made_up.replace("ok", "sunny, made up"));
        for n in [1, 3, 7, 1000] {
            let seen = seen_ending(kind, row.clone(), in_thinking, &reply, n, &want);
            assert_eq!(seen.calls.len(), 1, "{family}, tokens of {n}: {:?}", seen.calls);
            same_json(&seen.calls[0].1.concat(), ARGS);
            assert!(!seen.content.contains("made up") && seen.content.trim().is_empty(), "{family}, tokens of {n}: {:?}", seen.content);
            assert_eq!(seen.finish, "tool_calls", "{family}, tokens of {n}");
            // (without the marks: the call after the made-up answer is read too, where the table's parser reads the family)
            let all = seen_ending(kind, row.clone(), in_thinking, &reply, n, &[]);
            assert!(kind.is_some() || all.calls.len() == 2, "{family}, tokens of {n}: {:?}", all.calls);
        }
        // (a made-up answer and no call: nothing of it is sent, where without the marks it is the reply's text)
        if kind.is_none() {
            let lone = made_up.replace("ok", "sunny, made up");
            let think = if in_thinking { format!("{THOUGHT}{}", row.split_marks().1) } else { String::new() };
            let reply = format!("{think}{lone}");
            let s = seen_ending(kind, row.clone(), in_thinking, &reply, 3, &want);
            assert!(s.content.trim().is_empty() && s.calls.is_empty() && s.finish == "stop", "{family}: {:?}", s.content);
            assert!(seen_ending(kind, row.clone(), in_thinking, &reply, 3, &[]).content.contains("made up"), "{family}");
        }
    }
    // (a thinking that names the mark goes on: the mark ends an answer)
    let (_, row, _, _) = recorded("qwen");
    let reply = "I will not write <tool_response> myself.\n</think>\n\nThree days.";
    let seen = seen_ending(None, row, true, reply, 3, Chat::from_template(QWEN38).unwrap().reply_ends());
    assert_eq!((seen.reasoning.concat().trim(), seen.content.trim(), seen.finish), ("I will not write <tool_response> myself.", "Three days.", "stop"));
    // (every template fixture's marks: openings of a pair of one name the template writes, none in an assistant's turn of a call)
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let mut srcs = vec![("kimi".to_string(), crate::chat::KIMI_CHAT.to_string()), ("dsv4".to_string(), crate::chat::DSV4_CHAT.to_string())];
    for f in std::fs::read_dir(&dir).unwrap() {
        let name = f.unwrap().file_name().to_string_lossy().to_string();
        if name.starts_with("chat_") && name.ends_with(".jinja") {
            srcs.push((name.clone(), std::fs::read_to_string(dir.join(&name)).unwrap()));
        }
    }
    let mut with_ends = 0;
    for (name, src) in srcs {
        let chat = Chat::from_template(&src).unwrap();
        let ends = chat.reply_ends();
        with_ends += !ends.is_empty() as usize;
        let derived: Vec<String> = [chat.derive_tool_result(), chat.derive_tool_list()].into_iter().flatten().map(|p| p.0).collect();
        let next = parse(&format!(
            r#"{{"messages":[{{"role":"user","content":"Plan a trip."}},{{"role":"assistant","content":"Done.","reasoning_content":{reason},"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"plan_trip","arguments":{args}}}}}]}},{{"role":"user","content":"Thanks."}}],"tools":[{TOOL}]}}"#,
            reason = crate::server::jstr(THOUGHT),
            args = crate::server::jstr(ARGS)
        ));
        let mut o = Options::new(false);
        o.tools = next.get("tools").and_then(|t| t.as_array()).map(<[Value]>::to_vec);
        let Ok(t) = chat.render_json(&Value::Array(tools::template_messages(&next).unwrap()), &o) else { continue };
        let (Some(a), Some(b)) = (t.find("Plan a trip."), t.rfind("Thanks.")) else { continue };
        for e in ends {
            assert!(derived.iter().any(|d| d.starts_with(e.as_str())), "{name}: {e} is not an opening the template writes: {derived:?}");
            assert!(!t[a..b].contains(e.as_str()), "{name}: {e} is in an assistant's turn");
        }
    }
    assert!(with_ends >= 10, "{with_ends} templates with marks that end a reply");
}

// ---- marks that are special tokens, read by their ids ----

/// GLM-5.3-Flash's marks as special tokens of its tokenizer (a tokenizer may have its calls' and thinking's marks so: vLLM matches them by their ids).
const GLM_SPECIALS: [&str; 8] = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

/// `reply` as tokens: each special token of `specials` one token, the text between in tokens of `n` characters.
fn special_pieces(reply: &str, specials: &[&str], n: usize) -> Vec<String> {
    let (mut out, mut text, mut rest) = (Vec::new(), String::new(), reply);
    let flush = |text: &mut String, out: &mut Vec<String>| {
        let chars: Vec<char> = std::mem::take(text).chars().collect();
        out.extend(chars.chunks(n).map(|c| c.iter().collect::<String>()));
    };
    'next: while let Some(c) = rest.chars().next() {
        for s in specials {
            if let Some(r) = rest.strip_prefix(s) {
                flush(&mut text, &mut out);
                out.push(s.to_string());
                rest = r;
                continue 'next;
            }
        }
        text.push(c);
        rest = &rest[c.len_utf8()..];
    }
    flush(&mut text, &mut out);
    out
}

/// What a client is sent of `pieces` (tokens) through the choice of a GLM reply whose marks are special tokens read by their ids: the reasoning, the content, the calls
/// (streamed ones made whole), the finish.
fn glm_by_id(pieces: &[String], stream: bool, skip: bool) -> (String, String, Vec<Call>, &'static str) {
    use crate::choice::{Cfg, Choice, ToolsCfg};
    let mut words: Vec<&str> = GLM_SPECIALS.to_vec();
    for p in pieces {
        if !words.contains(&p.as_str()) {
            words.push(p);
        }
    }
    let tok = crate::tok::tests::toy_with(&words, &GLM_SPECIALS);
    let row = Chat::from_template(GLM53).unwrap().row().clone();
    let by_id = tools::Marks::of(&row, tok.special_tokens());
    assert_eq!(by_id.ids().len(), GLM_SPECIALS.len(), "{by_id:?}");
    let t = ToolsCfg { choice: tools::ToolChoice::Auto, parallel: true, row: row.clone(), list: tools(), prefix: String::new(), stream };
    let mut c = Choice::new(Cfg { chat: true, in_thinking: true, tools: Some(t), skip_special: skip, marks: Some(row.split_marks()), by_id, ..Cfg::default() });
    let mut calls: Vec<Call> = Vec::new();
    let take = |d: crate::choice::Delta, calls: &mut Vec<Call>| {
        for e in d.calls {
            match e {
                ToolEv::Start { name, .. } => calls.push(Call { name, arguments: String::new() }),
                ToolEv::Args { index, args } => calls[index].arguments.push_str(&args),
                ToolEv::Content(_) => {}
            }
        }
    };
    for p in pieces {
        let d = c.token(&tok, words.iter().position(|w| w == p).unwrap() as u32 + 1).unwrap();
        take(d, &mut calls);
    }
    let (d, done) = c.end(&tok, crate::sched::Finish::Stop).unwrap();
    take(d, &mut calls);
    let calls = if stream { calls } else { done.calls.clone() };
    (c.reasoning.clone(), done.content.clone().unwrap_or_default(), calls, done.finish_reason)
}

/// A family whose tokenizer has its marks as special tokens (GLM-5.3-Flash's template, its marks special tokens of a tokenizer made for the test): the reply's marks are
/// read by their ids, streamed and whole, whether or not the text leaves out the special tokens: the reasoning, the call, and no mark in the content. The same
/// characters written as text are no mark: a reply that writes `<tool_call>` in its answer is that answer, no call; a mark's token outside a call is sent as its name,
/// or as nothing where the special tokens are skipped.
#[test]
fn marks_that_are_special_tokens_are_read_by_their_ids() {
    let (_, _, _, reply) = recorded("glm");
    for n in [1, 3, 1000] {
        let pieces = special_pieces(&reply, &GLM_SPECIALS, n);
        assert!(pieces.iter().filter(|p| GLM_SPECIALS.contains(&p.as_str())).count() >= 10, "{pieces:?}");
        for (stream, skip) in [(true, true), (false, true), (true, false), (false, false)] {
            let (think, content, calls, finish) = glm_by_id(&pieces, stream, skip);
            assert_eq!((think.trim(), content.trim(), finish), (THOUGHT, "", "tool_calls"), "tokens of {n}, stream {stream}, skip {skip}");
            assert_eq!(calls.len(), 1, "tokens of {n}, stream {stream}, skip {skip}: {calls:?}");
            assert_eq!(calls[0].name, "plan_trip");
            same_json(&calls[0].arguments, ARGS);
        }
    }
    // (the characters of a mark written as text: the answer, no call; without the ids, GLM's reader would take ` to call.` for a function's name)
    let answer = format!("{THOUGHT}</think>Write <tool_call> to call.");
    for stream in [true, false] {
        let pieces = special_pieces(&answer, &["</think>"], 1);
        let (think, content, calls, finish) = glm_by_id(&pieces, stream, true);
        assert_eq!((think.as_str(), content.as_str(), calls.len(), finish), (THOUGHT, "Write <tool_call> to call.", 0, "stop"), "stream {stream}");
    }
    // (a mark's token where no call is: its name in the text, or nothing where the special tokens are skipped)
    let stray = special_pieces(&format!("{THOUGHT}</think>a</arg_key>b"), &GLM_SPECIALS, 1);
    assert_eq!(glm_by_id(&stray, true, false).1, "a</arg_key>b");
    assert_eq!(glm_by_id(&stray, true, true).1, "ab");
}

// ---- rows derived from the templates (#559) ----

/// How a row derived from a family's template compares with the written one.
enum Derived {
    /// The row derived from its template serves the family, and it is this written row, part for part (the call with all its marks, `sep`, `gap`, the thinking's marks,
    /// no turn): a row the derivation finds, not in the table (`Row::xml`, `Row::glm`, `Row::dsml`, `Row::dsml_v41`), or hermes, Qwen3's.
    Same(fn() -> Row),
    /// A written row of the table serves it: the derived row has its call, and differs from it in these of its other parts (of `reasoning`, `sep`, `gap`), each said why
    /// in the test.
    Differs(&'static [&'static str]),
    /// None: the derivation says why in a sentence that holds these words.
    Refused(&'static str),
    /// No written row fits its template: the row derived from it serves the family.
    Only,
    /// A family whose turns its reader reads: the row derived from its template is its calls' markup as the model writes them (`Row::raw`: a call's name before its
    /// block and again in it), what a forced call's opening and the call's grammar are made from (Inkling's).
    Raw,
}

/// Every family with a template fixture (each `tests/fixtures/chat_*` file, and the two the engine writes itself, Kimi-K3's and DeepSeek-V4's): a row derived from its
/// template (`Chat::derive_row`: rendered with a call and without, the difference read for its marks) is the written row of the table, or the difference is listed
/// here; and the marks the template writes around a tool's answer and around a tool of the list (`Chat::derive_tool_result`, `Chat::derive_tool_list`, each the
/// difference of a render with it and without) are the ones listed. A fixture with no line here fails the test. The listed differences:
/// - The families whose derived row is a written one (`Same`): the derived row serves them, and the written rows it equals for every family they served are not in
///   the table (`Row::xml` for Qwen3.5, Qwen3.8, Qwen4, Qwen3.8-2.4T-A95B, Nemotron 3, LFM3-VL and MiniCPM-V; `Row::glm` for GLM-5.3 and -Flash; `Row::dsml` and
///   `Row::dsml_v41` for DeepSeek-V4 and V4.1); hermes stays, for Granite Vision.
/// - Ergo: its thinking closes at `<ctrl2>`, which the written row says and the derivation, taking the close from the open mark, does not.
/// - Granite Vision: its template writes a new line before a call (a gap), which the written hermes row leaves to the text.
/// - Inkling and Inkling 2: a call's name before its block's mark (`<|message_model|>NAME<|content_invoke_tool_json|>`) and again in its compact JSON; the derived
///   row is the family's raw row (`Raw`), its turns read by its row of the turn markups.
/// - Gemma 4, Muse and Kimi-K3: their calls are inside a markup of their own (a function syntax, messages to a recipient, tags), which no call block of the text is
///   derived from: their turn rows (`tools::Turns`) and Kimi-K3's tag parser read them.
/// - MiniCPM5: its calls are `<function name="NAME"><param name="KEY">VALUE</param></function>`, with no block around them, which no written row has: the
///   row derived from its template serves it (`Only`; `minicpm5`). Its thinking is read (`<think>` ... `</think>`, added tokens of its own that are not special).
/// - North: its template writes no tool call, no tool's answer and no list of tools (it reads text and images), so nothing is derived; it names no
///   tools, so a request with tools is served by the hermes row as any such template's.
/// - The families of #549 (their releases' templates: `the_releases_templates_render_as_transformers_renders_them`): Ling 3's calls are GLM's pairs (`Row::glm`);
///   Domyn Edge's and Step's the XML of Qwen3.5 (`Row::xml`); Flint's GLM's pairs with no new lines, its thinking `<think>` ... `</think>` with no mark of the
///   generation prompt to derive it from, which the served row reads (`Only`); Cosmos3's and Alpamayo 2's (one template) the XML with a new line before the
///   call (a gap, `Only`); Beam's a message to the function, `<|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|>`, its parameters
///   `<rfl:parameter name="KEY">` ... `</rfl:parameter>`, ended by `<|call|>`, which the derived row reads (`Only`) behind Beam's turn reader, which splits
///   its analysis channel as the thinking (`tools::Turns::beam`); Mellum 2's hermes JSON, its template writing no thinking, which the hermes row reads where a
///   reply has it (`Differs` in reasoning); Muse Glimmer's ATEM, as Muse's. AliceAI's (the template its base release ships for fine-tuning) are
///   `[TOOL_CALL_START]NAME`, a new line and the arguments' JSON with no mark after them, from which no row is derived (`Refused`): its turn reader reads
///   them and its thinking, `[COT_START]` ... `[COT_END]` (`tools::Turns::alice`), and passes each call on as a hermes one.
/// - A tool's answer between marks of no one name is given by the nearest marks (Ergo's, Nemotron 3's, Inkling's, Kimi-K3's, Beam's; Qwen4's, a turn of the
///   tool's own with no `<tool_response>` in it); a list of tools with no marks of one name around a tool has none (DeepSeek-V4's and V4.1's, in the system
///   prompt's text; Muse's and Muse Glimmer's, a list of recipients; Inkling's, a block of JSON; Beam's, TypeScript declarations; AliceAI's, a line each).
#[test]
fn every_template_is_derived_or_its_difference_listed() {
    use Derived::*;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let file = |n: &str| std::fs::read_to_string(dir.join(n)).unwrap();
    let qwen3 = parse(&file("chat_qwen3.json")).get("template").and_then(Value::as_str).unwrap().to_string();
    type Marks = Option<(&'static str, &'static str)>;
    let tr: Marks = Some(("<tool_response>", "</tool_response>"));
    let tools: Marks = Some(("<tools>", "</tools>"));
    let cases: Vec<(&str, &str, String, Derived, Marks, Marks)> = vec![
        ("Qwen3", "chat_qwen3.json", qwen3, Same(Row::hermes), tr, tools),
        ("Qwen3.5", "chat_qwen35_tools.jinja", file("chat_qwen35_tools.jinja"), Same(Row::xml), tr, tools),
        ("Qwen3.8", "chat_qwen38_tools.jinja", QWEN38.to_string(), Same(Row::xml), tr, tools),
        ("Qwen4", "chat_qwen4.jinja", file("chat_qwen4.jinja"), Same(Row::xml), Some(("<|im_start|>", "<|im_end|>")), tools),
        ("Qwen3.8-2.4T-A95B", "chat_qwen38_moe.jinja", file("chat_qwen38_moe.jinja"), Same(Row::xml), tr, tools),
        (
            "Nemotron 3",
            "chat_nemotron3_tools.jinja",
            file("chat_nemotron3_tools.jinja"),
            Same(Row::xml),
            Some(("<|im_start|>", "<|im_end|>")),
            Some(("<function>", "</function>")),
        ),
        ("LFM3-VL", "chat_lfm3_vl.jinja", file("chat_lfm3_vl.jinja"), Same(Row::xml), tr, tools),
        ("GLM-5.3-Flash", "chat_glm53_tools.jinja", GLM53.to_string(), Same(Row::glm), tr, tools),
        ("GLM-5.3", "chat_glm_moe_dsa.jinja", file("chat_glm_moe_dsa.jinja"), Same(Row::glm), tr, tools),
        ("DeepSeek-V4", "", crate::chat::DSV4_CHAT.to_string(), Same(Row::dsml), Some(("<tool_result>", "</tool_result>")), None),
        ("DeepSeek-V4.1", "chat_deepseek_v41.jinja", file("chat_deepseek_v41.jinja"), Same(Row::dsml_v41), Some(("<tool_result>", "</tool_result>")), None),
        (
            "DeepSeek-V4.1 (first)",
            "chat_deepseek_v41_first.jinja",
            file("chat_deepseek_v41_first.jinja"),
            Same(Row::dsml_v41),
            Some(("<tool_result>", "</tool_result>")),
            None,
        ),
        ("Ergo", "chat_ergo.jinja", ERGO.to_string(), Differs(&["reasoning"]), Some(("<ctrl0>", "<ctrl100>")), Some(("```json", "```"))),
        ("Granite Vision", "chat_granite_vision.jinja", file("chat_granite_vision.jinja"), Differs(&["gap"]), tr, tools),
        (
            "Granite Docling",
            "chat_granite_docling.jinja",
            file("chat_granite_docling.jinja"),
            Refused("writes no tool call"),
            Some(("<|end_of_role|>", "<|end_of_text|>")),
            None,
        ),
        ("MiniCPM-V", "chat_minicpm_v.jinja", file("chat_minicpm_v.jinja"), Same(Row::xml), tr, tools),
        ("MiniCPM5", "chat_minicpm5.jinja", file("chat_minicpm5.jinja"), Only, tr, tools),
        ("Inkling", "chat_inkling.jinja", INKLING.to_string(), Raw, Some(("<|content_text|>", "<|end_message|>")), None),
        ("Inkling 2", "chat_inkling2.jinja", INKLING2.to_string(), Raw, Some(("<|content_text|>", "<|end_message|>")), None),
        (
            "Gemma 4",
            "chat_gemma4_tools.jinja",
            GEMMA4.to_string(),
            Refused("not in order"),
            Some(("<|tool_response>", "<tool_response|>")),
            Some(("<|tool>", "<tool|>")),
        ),
        ("Muse", "chat_muse_atem.jinja", MUSE.to_string(), Refused("no marks between"), Some(("<tool_output name=\"{name}\">", "</tool_output>")), None),
        (
            "Muse Spark",
            "chat_muse_spark.jinja",
            file("chat_muse_spark.jinja"),
            Refused("no marks between"),
            Some(("<tool_output name=\"{name}\">", "</tool_output>")),
            None,
        ),
        ("Kimi-K3", "", crate::chat::KIMI_CHAT.to_string(), Refused("no marks between"), Some(("<|sep|>", "<|close|>")), Some(("```json", "```"))),
        ("North", "chat_north.jinja", file("chat_north.jinja"), Refused("writes no tool call"), None, None),
        ("Ling 3", "chat_ling3.jinja", file("chat_ling3.jinja"), Same(Row::glm), tr, tools),
        ("Intern-S2-Mobius", "chat_intern_s2_mobius.jinja", file("chat_intern_s2_mobius.jinja"), Same(Row::xml), tr, tools),
        ("Flint", "chat_flint.jinja", file("chat_flint.jinja"), Only, tr, tools),
        ("Beam", "chat_beam.jinja", file("chat_beam.jinja"), Only, Some(("<|message|>", "<|end|>")), None),
        ("Domyn Edge", "chat_domyn_edge.jinja", file("chat_domyn_edge.jinja"), Same(Row::xml), tr, tools),
        ("AliceAI", "chat_aliceai.jinja", file("chat_aliceai.jinja"), Refused("the function's name and then its arguments as JSON"), None, None),
        (
            "Muse Glimmer",
            "chat_muse_glimmer.jinja",
            file("chat_muse_glimmer.jinja"),
            Refused("no marks between"),
            Some(("<tool_output name=\"{name}\">", "</tool_output>")),
            None,
        ),
        ("Cosmos3, Alpamayo 2", "chat_cosmos3.jinja", file("chat_cosmos3.jinja"), Only, tr, Some(("<function>", "</function>"))),
        ("Step", "chat_step5.jinja", file("chat_step5.jinja"), Same(Row::xml), tr, tools),
        ("Mellum 2", "chat_mellum2.jinja", file("chat_mellum2.jinja"), Differs(&["reasoning"]), tr, tools),
        ("dots3.note", "chat_dots3_note.jinja", file("chat_dots3_note.jinja"), Only, Some(("<dots_function_response>", "</dots_function_response>")), tools),
    ];
    // (every template fixture has its line)
    for f in std::fs::read_dir(&dir).unwrap() {
        let name = f.unwrap().file_name().to_string_lossy().to_string();
        if name.starts_with("chat_") && (name.ends_with(".jinja") || name.ends_with(".json")) {
            assert!(cases.iter().any(|c| c.1 == name), "{name}: a template fixture with no line in this test");
        }
    }
    let pair = |m: Marks| m.map(|(o, c)| (o.to_string(), c.to_string()));
    let mut guide = Vec::new();
    for (family, _, src, want, result, list) in cases {
        let chat = Chat::from_template(&src).unwrap();
        let written = chat.row();
        guide.push(guide_line(family, &chat, &want));
        assert_eq!(written.derived, matches!(want, Only | Same(_)), "{family}: the derived row serves it, or a written one where it says more");
        assert_eq!(chat.tools_refused(), None, "{family}: every family's template is served tool calls");
        let think = Some(("<think>".to_string(), "</think>".to_string()));
        match (chat.derive_row(), &want) {
            (Ok(d), Only) => assert_eq!((&d.call, &d.sep, &d.gap), (&written.call, &written.sep, &written.gap), "{family}"),
            // (the written row the derived one is, part for part: the markup, its separator and gap, the thinking's marks, no turn and no raw row; only its name
            // and its `derived` say whose it is)
            (Ok(d), Same(w)) => {
                let w = w();
                assert_eq!(*written, d, "{family}: the derived row serves it");
                assert_eq!((&d.call, &d.sep, &d.gap, &d.reasoning, d.turn, &d.raw), (&w.call, &w.sep, &w.gap, &think, None, &None), "{family}: {}", w.name);
            }
            (Ok(d), Differs(listed)) => {
                assert_eq!(d.call, written.call, "{family}: the written row serving it has the derived one's call");
                let parts = [("reasoning", d.reasoning == written.reasoning), ("sep", d.sep == written.sep), ("gap", d.gap == written.gap)];
                let differ: Vec<&str> = parts.iter().filter(|p| !p.1).map(|p| p.0).collect();
                assert_eq!(&differ, listed, "{family}:\n{d:?}\n{written:?}");
            }
            (Ok(d), Raw) => {
                let raw = written.raw.as_deref().unwrap_or_else(|| panic!("{family}: no raw row"));
                assert_eq!((&raw.call, &raw.sep, &raw.gap, written.forces()), (&d.call, &d.sep, &d.gap, None), "{family}");
                assert!(matches!(&d.call, tools::Shape::Json { head, compact: true, .. } if !head.is_empty()), "{family}: {d:?}");
            }
            (Err(why), Refused(words)) => assert!(why.contains(words), "{family}: {why}"),
            (got, _) => panic!("{family}: {got:?}"),
        }
        assert_eq!(chat.derive_tool_result(), pair(result), "{family}: a tool's answer");
        assert_eq!(chat.derive_tool_list(), pair(list), "{family}: the list of tools");
        // (a family whose turns are a row of the turn markups: the marks around a tool's answer are the row's, which it drops or reads)
        if let (Some(t), Some((open, close))) = (written.turn.and_then(tools::Turn::markup), chat.derive_tool_result()) {
            let known: Vec<&String> = t.opens.iter().map(|o| &o.0).chain(&t.closes).chain(&t.dropped).collect();
            assert!(t.body == tools::Body::AsIs || (known.contains(&&open) && known.contains(&&close)), "{family}: {open} {close} {t:?}");
        }
    }
    // (the guide's table of the families' rows is this test's: docs/tool-call-rows.md, between its marks; GLYD_WRITE_DOCS=1 writes it again)
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("docs").join("tool-call-rows.md");
    let doc = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
    let (head, rest) = doc.split_once(GUIDE_FROM).expect("the guide's mark where its table of rows begins");
    let (_, tail) = rest.split_once(GUIDE_TO).expect("the guide's mark where its table of rows ends");
    let table = format!("\n| Family | Row | Its calls | Its thinking | From its template |\n| :--- | :--- | :--- | :--- | :--- |\n{}\n", guide.join("\n"));
    let made = format!("{head}{GUIDE_FROM}{table}{GUIDE_TO}{tail}");
    if std::env::var_os("GLYD_WRITE_DOCS").is_some() {
        std::fs::write(&path, &made).unwrap();
    }
    assert!(made == doc, "docs/tool-call-rows.md's table of rows is not the families' rows: run this test with GLYD_WRITE_DOCS=1 to write it\n{table}");
}

/// The chat templates recorded for the families of #549, each from the newest release's own files on the Hub (`chat_ling3.jinja`: inclusionAI/Ling-3.2-flash,
/// 2026-12-07, its chat_template.jinja, which the engine reads before tokenizer_config.json's copy, whose `enable_thinking` defaults to false;
/// `chat_flint.jinja`: RecursiveSI/flint-v1.1, 2026-12-02; `chat_beam.jinja`: reflection/Beam-1.0-501B-A23B, 2026-10-07; `chat_domyn_edge.jinja`:
/// domyn/Domyn-Edge-Teacher-IF-delooped, 2026-11-30; `chat_aliceai.jinja`: yandex/AliceAI-Foundation-80B-A3B-Base, 2026-09-12, the template it ships beside
/// its fine-tuning script, finetune/chat_template.jinja, which a fine-tune of it writes; `chat_muse_glimmer.jinja`: meta-models/Muse-Glimmer-30B, 2026-08-09;
/// `chat_cosmos3.jinja`: nvidia/Cosmos3-Edge, 2026-07-01, byte for byte Cosmos3-Edge-FP8's (2026-09-14) and Alpamayo 2's, Alpamayo2-Edge (2026-08-12) and
/// Alpamayo2-Edge-Robotics (2026-11-30); `chat_step5.jinja`: stepfun-ai/Step-5-Preview, 2026-09-20, as its NVFP4 release's; `chat_mellum2.jinja`:
/// JetBrains/Mellum2.1-12B-A2.5B-Instruct, 2026-11-13). Granite Swash's releases and Unlimited-OCR-2 ship no chat template.
///
/// Each is rendered by the engine on the fixture conversations (a call with tools and a system message; two calls, their answers and an answer after them;
/// a system message; several turns, one with its thinking; one message), with and without the generation prompt and with `enable_thinking` false, from the
/// requests as a client sends them (`tools::template_messages`), with its release's special tokens: each text is the one
/// `tests/fixtures/template_renderings.json` records, byte for byte. The record was made once, outside the engine and its CI, by Python's jinja2 (3.1.2) in
/// the environment transformers' `apply_chat_template` builds (trim_blocks, lstrip_blocks, loop controls, its `tojson` with `ensure_ascii=False`,
/// `raise_exception`, `strftime_now` at this test's clock, `{% generation %}` written through), from the messages as vLLM makes them of the same requests
/// (an assistant's arguments parsed to an object, its reasoning under `reasoning` and `reasoning_content`) and as transformers then aliases them
/// (`thinking`).
#[test]
fn the_releases_templates_render_as_transformers_renders_them() {
    let rec = parse(include_str!("../tests/fixtures/template_renderings.json"));
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let conversations = rec.get("conversations").unwrap();
    let cases = rec.get("cases").and_then(Value::as_array).unwrap();
    let Some(Value::Object(templates)) = rec.get("templates") else { panic!("no templates") };
    assert_eq!(templates.len(), 9);
    // (the engine's tests' clock: 2026-10-05 14:30:00 UTC, which the record's `strftime_now` reads too)
    let clock: std::sync::Arc<dyn Fn() -> crate::chat::Civil + Send + Sync> = std::sync::Arc::new(|| crate::chat::Civil::from_unix(1_791_210_600, 0));
    for (fixture, t) in templates {
        let src = std::fs::read_to_string(dir.join(fixture)).unwrap();
        let Some(Value::Object(toks)) = t.get("tokens") else { panic!("{fixture}: no tokens") };
        let tokens = toks
            .iter()
            .map(|(k, v)| {
                let k = ["bos_token", "eos_token", "pad_token", "unk_token"].into_iter().find(|n| *n == k.as_str()).unwrap_or_else(|| panic!("{fixture}: {k}"));
                (k, v.as_str().unwrap().to_string())
            })
            .collect();
        let chat = Chat::with_clock(&src, clock.clone()).unwrap().with_tokens(tokens);
        let texts = t.get("texts").and_then(Value::as_array).unwrap();
        assert_eq!(texts.len(), cases.len(), "{fixture}");
        for (case, want) in cases.iter().zip(texts) {
            let case = case.as_array().unwrap();
            let (conv, gen) = (case[0].as_str().unwrap(), case[1].as_bool().unwrap());
            let req = conversations.get(conv).unwrap();
            let mut o = Options::new(gen);
            o.tools = req.get("tools").and_then(Value::as_array).map(<[Value]>::to_vec);
            if let Value::Object(kw) = &case[2] {
                o.kwargs = kw.clone();
            }
            let got = chat.render_json(&Value::Array(tools::template_messages(req).unwrap()), &o);
            match (got, want) {
                (Ok(got), Value::String(want)) => assert!(&got == want, "{fixture}, {case:?}:\n{got}\n-- the record --\n{want}"),
                (Err(e), Value::Object(_)) => {
                    let words = want.get("error").and_then(Value::as_str).unwrap();
                    assert!(e.msg.contains(words), "{fixture}, {case:?}: {}", e.msg);
                }
                (got, want) => panic!("{fixture}, {case:?}: {got:?}, the record {want:?}"),
            }
        }
    }
}

/// The calls and the thinking of the families of #549, as their releases' templates write them (`the_releases_templates_render_as_transformers_renders_them`):
/// each call is cut from the conversation the template renders and read back by the row the template is served, whole and in pieces of several sizes, and
/// the thinking is split as the row splits it. Ling 3's and Flint's calls are GLM's pairs, Domyn Edge's, Cosmos3's (Alpamayo 2's) and Step's the XML of
/// Qwen3.5, Mellum 2's hermes JSON (its template writes no thinking), Muse Glimmer's ATEM through Muse's reader. Beam's and AliceAI's go through their turn
/// readers (#549): Beam's analysis channel is its thinking and a call, a message to the function with `rfl:parameter` blocks, is read by the row derived from
/// its template; AliceAI's thinking is `[COT_START]` ... `[COT_END]` and a call, `[TOOL_CALL_START]NAME`, a new line and the arguments' JSON, is passed on as a
/// hermes one.
#[test]
fn the_releases_calls_and_thinking_read_back() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let file = |n: &str| std::fs::read_to_string(dir.join(n)).unwrap();
    // (family, fixture, a call's first and last marks, its thinking's marks where its template writes them)
    let think = Some(("<think>", "</think>"));
    for (family, fixture, open, close, thought) in [
        ("Ling 3", "chat_ling3.jinja", "<tool_call>", "</tool_call>", think),
        ("Flint", "chat_flint.jinja", "<tool_call>", "</tool_call>", think),
        ("Domyn Edge", "chat_domyn_edge.jinja", "<tool_call>", "</tool_call>", think),
        ("Cosmos3, Alpamayo 2", "chat_cosmos3.jinja", "<tool_call>", "</tool_call>", think),
        ("Step", "chat_step5.jinja", "<tool_call>", "</tool_call>", think),
        ("Mellum 2", "chat_mellum2.jinja", "<tool_call>", "</tool_call>", None),
    ] {
        let src = file(fixture);
        let chat = Chat::from_template(&src).unwrap();
        assert!(chat.tools_refused().is_none(), "{family}: {:?}", chat.tools_refused());
        let t = rendered(&src, vec![]);
        round_trip(cut(&t, open, close), chat.row());
        if let Some((o, c)) = thought {
            assert_eq!(chat.row().reasoning, Some((o.to_string(), c.to_string())), "{family}");
            reasoning(cut(&t, o, c), None, false);
        }
    }
    // (Muse Glimmer: the call as the model writes the message, read through Muse's reader and parsed as ATEM; the thinking, a message to itself)
    let src = file("chat_muse_glimmer.jinja");
    let chat = Chat::from_template(&src).unwrap();
    assert!(chat.is_muse() && chat.row().name == "atem" && chat.row().turn == Some(tools::Turn::Muse));
    let t = rendered(&src, vec![]);
    let msg = cut(&t, "<|start|>assistant to=plan_trip<|message|>", "</atem:function_calls>");
    for n in [1, 3, 8, 1000] {
        let mut m = Turned::new(Turns::muse(), false, false);
        let chars: Vec<char> = msg.chars().collect();
        let mut read: String = chars.chunks(n).map(|c| m.feed(&c.iter().collect::<String>())).collect();
        read.push_str(&m.finish());
        assert!(read.starts_with("<atem:function_calls>"), "{read:?}");
        round_trip(&read, chat.row());
    }
    reasoning(cut(&t, "<|start|>assistant to=self<|message|>", "<|eom|>"), Some(|| Box::new(Turned::new(Turns::muse(), false, false))), false);
    // (Beam and AliceAI: the reply after the generation prompt, its thinking and its call, read through the family's turn reader in pieces of several sizes;
    // the thinking split, and the call read back by the family's row)
    let think_beam: fn() -> Box<dyn Reader> = || Box::new(Turned::new(Turns::beam(), false, false));
    let think_alice: fn() -> Box<dyn Reader> = || Box::new(Turned::new(Turns::alice(), false, false));
    for (family, fixture, turn, reader, (from, to), (o, c)) in [
        ("Beam", "chat_beam.jinja", tools::Turn::Beam, think_beam, (crate::reader::BEAM_THINK, "<|call|>"), (crate::reader::BEAM_THINK, "<|end|>")),
        ("AliceAI", "chat_aliceai.jinja", tools::Turn::Alice, think_alice, ("[COT_START]", "\"museums\":2}}"), ("[COT_START]", "[COT_END]")),
    ] {
        let src = file(fixture);
        let chat = Chat::from_template(&src).unwrap();
        assert_eq!((chat.row().turn, chat.tools_refused()), (Some(turn), None), "{family}");
        assert_eq!(chat.row().reasoning, Some((o.to_string(), c.to_string())), "{family}");
        let t = rendered(&src, vec![]);
        let reply = cut(&t, from, to);
        for n in [1, 3, 8, 1000] {
            let mut r = reader();
            let chars: Vec<char> = reply.chars().collect();
            let mut read: String = chars.chunks(n).map(|c| r.feed(&c.iter().collect::<String>())).collect();
            read.push_str(&r.finish());
            assert!(crate::reader::named(&read).starts_with(&format!("<think>{THOUGHT}</think>")), "{family}, pieces of {n}: {read:?}");
            round_trip(&read, chat.row());
        }
        reasoning(cut(&t, o, c), Some(reader), false);
    }
    // (AliceAI's calls cannot be required: no row is made of their markup)
    assert!(Chat::from_template(&file("chat_aliceai.jinja")).unwrap().row().forces().is_some());
}

/// The marks the guide's generated table of rows stands between.
const GUIDE_FROM: &str = "<!-- generated from the rows (families::every_template_is_derived_or_its_difference_listed; GLYD_WRITE_DOCS=1 writes it) -->\n";
const GUIDE_TO: &str = "<!-- end of the generated table -->";

/// A family's line of the guide's table: the row that serves it (written, derived, or a turn markup's reader), its calls' marks as the model writes them, its
/// thinking's marks, and how the row derived from its template compares.
fn guide_line(family: &str, chat: &Chat, want: &Derived) -> String {
    let row = chat.row();
    let code = |t: &str| if t.is_empty() { String::new() } else { format!("`{}`", t.replace('|', "\\|").replace('\n', "\\n")) };
    let m = row.markup();
    let calls = match &m.call {
        tools::Shape::Tagged(t) if t.bare => format!("{} NAME{} ... {} (no block around it)", code(&t.func), code(&t.name_end), code(&t.func_end)),
        tools::Shape::Tagged(t) => format!("{} {} NAME{} ... {} {}", code(&t.open), code(&t.func), code(&t.name_end), code(&t.func_end), code(&t.close)),
        tools::Shape::Json { open, close, name, args, compact, head } => {
            let json = format!("{}JSON of `{name}` and `{args}`", if *compact { "compact " } else { "" });
            match head.as_str() {
                "" => format!("{} {json} {}", code(open), code(close)),
                h => format!("{} NAME {} {json} {} (the name before the block and in it)", code(h), code(open), code(close)),
            }
        }
        tools::Shape::Pairs { open, close, key, value, .. } => format!("{} NAME {} ... {} ... {}", code(open), code(key), code(value), code(close)),
        tools::Shape::Func { open, close, lead, .. } => format!("{} {}NAME{{...}} {}", code(open), code(lead), code(close)),
    };
    let wrap = match &m.call {
        tools::Shape::Tagged(t) => t.wrap.as_ref().map_or(String::new(), |(a, b)| format!("; a text between {} and {}", code(a), code(b))),
        _ => String::new(),
    };
    let args = row.turn.and_then(tools::Turn::markup).filter(|t| matches!(t.body, tools::Body::Args { .. }));
    let calls = match args.and_then(|t| t.opens.into_iter().find(|o| o.1 == tools::Part::Call)) {
        // (a reader's own markup of a call, its name then its arguments' JSON: AliceAI's)
        Some((mark, _)) => format!("{} NAME, a new line and the arguments' JSON (no closing mark)", code(&mark)),
        None if row.forces().is_some() => "its blocks (a turn markup)".to_string(),
        None => format!("{calls}{wrap}"),
    };
    let thinking = row.reasoning.as_ref().map_or("none".to_string(), |(o, c)| format!("{} ... {}", code(o), code(c)));
    let name = match (row.derived, row.turn) {
        (true, _) => "derived".to_string(),
        (false, Some(_)) => format!("`{}` (turn markup)", row.name),
        (false, None) => format!("`{}`", row.name),
    };
    let derived = match want {
        Derived::Same(w) => format!("serves it, the `{}` row", w().name),
        Derived::Differs(parts) => format!("differs in {}", parts.join(", ")),
        Derived::Refused(_) => "none".to_string(),
        Derived::Only => "serves it".to_string(),
        Derived::Raw => "its calls' markup (`raw`)".to_string(),
    };
    format!("| {family} | {name} | {calls} | {thinking} | {derived} |")
}

/// A template no row of the table fits, made up for this test: its calls are `[CALL] {"fn": NAME, "input": ARGS} [/CALL]` and its thinking `<reason>` ... `</reason>`. A row is
/// derived from it, and the calls of a reply in its markup are read, whole and streamed, token by token, with no code of their own.
#[test]
fn a_made_up_template_gets_its_calls_read() {
    const MADE_UP: &str = "{%- if tools %}TOOLS {{ tools | tojson }}\n{% endif -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}BOT: {% if m.reasoning_content %}<reason>{{ m.reasoning_content }}</reason> {% endif %}{{ m.content }}
{%- for c in m.tool_calls or [] %} [CALL] {\"fn\": {{ c.function.name | tojson }}, \"input\": {{ c.function.arguments | tojson }}} [/CALL]{% endfor %}
{% else %}{{ m.role | upper }}: {{ m.content }}
{% endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}BOT: <reason>{% endif -%}";
    let chat = Chat::from_template(MADE_UP).unwrap();
    let row = chat.row();
    assert!(row.derived && chat.tools_refused().is_none(), "{row:?} {:?}", chat.tools_refused());
    let want =
        tools::Shape::Json { open: "[CALL]".into(), close: "[/CALL]".into(), name: "fn".into(), args: "input".into(), compact: false, head: String::new() };
    assert_eq!(row.call, want);
    assert_eq!(row.reasoning, Some(("<reason>".into(), "</reason>".into())));
    let reply = format!("{THOUGHT}</reason> Let me plan. [CALL] {{\"fn\": \"plan_trip\", \"input\": {ARGS}}} [/CALL]");
    for stream in [true, false] {
        for n in [1, 4, 1000] {
            use crate::choice::{Cfg, Choice, ToolsCfg};
            let chars: Vec<char> = reply.chars().collect();
            let pieces: Vec<String> = chars.chunks(n).map(|c| c.iter().collect()).collect();
            let mut words: Vec<&str> = Vec::new();
            for p in &pieces {
                if !words.contains(&p.as_str()) {
                    words.push(p);
                }
            }
            let tok = crate::tok::tests::toy(&words);
            let t = ToolsCfg { choice: tools::ToolChoice::Auto, parallel: true, row: row.clone(), list: tools(), prefix: String::new(), stream };
            let mut c = Choice::new(Cfg { chat: true, in_thinking: true, tools: Some(t), marks: Some(row.split_marks()), ..Cfg::default() });
            let mut calls: Vec<Call> = Vec::new();
            let mut take = |d: crate::choice::Delta| {
                for e in d.calls {
                    match e {
                        ToolEv::Start { name, .. } => calls.push(Call { name, arguments: String::new() }),
                        ToolEv::Args { index, args } => calls[index].arguments.push_str(&args),
                        ToolEv::Content(_) => {}
                    }
                }
            };
            for p in &pieces {
                take(c.token(&tok, words.iter().position(|w| w == p).unwrap() as u32 + 1).unwrap());
            }
            let (d, done) = c.end(&tok, crate::sched::Finish::Stop).unwrap();
            take(d);
            let calls = if stream { calls } else { done.calls.clone() };
            assert_eq!((c.reasoning.trim(), done.finish_reason, calls.len()), (THOUGHT, "tool_calls", 1), "stream {stream}, pieces of {n}");
            assert_eq!(calls[0].name, "plan_trip");
            same_json(&calls[0].arguments, ARGS);
            assert_eq!(done.content.as_deref().map(str::trim), Some("Let me plan."), "stream {stream}, pieces of {n}");
        }
    }
}

// ---- the grammar of every family's calls (#560) ----

/// Every family's calls have a grammar in its own markup, Muse's among them (its calls' grammar lets go of the reply after the block, where Muse ends its message with tokens of
/// its own): the forced call's grammar, from the opening the prompt ends with, and the grammar of a call the model opens itself, from the call's opening mark, take the call as
/// the family's template writes it, a byte at a time, whole at its end; and a value of the wrong type is refused where it begins (the tool's `days` is an integer). Kimi-K3's
/// grammar is of its tags as the model writes them (`Row::markup`), and Gemma 4's of its own call syntax (a function with arguments that are not JSON: the tool's schema
/// written in that syntax, constrain/func.rs), its keys in the order its template sorts them.
#[test]
fn every_family_has_a_grammar_of_its_calls() {
    use crate::constrain::{auto_grammar, forced_grammar, Grammars, Spec};
    let g = Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300)
        .unwrap();
    // (the bytes of `text` the grammar takes from its start, and whether it is whole there)
    let takes = |lark: &str, text: &str| {
        let mut gram = g.compile(&Spec::Grammar(lark.to_string())).unwrap_or_else(|e| panic!("{e}\n{lark}")).start();
        for (i, &b) in text.as_bytes().iter().enumerate() {
            if !gram.allowed()[b as usize] {
                return (i, false);
            }
            gram.consume(b as u32);
        }
        (text.len(), gram.accepting())
    };
    for (family, src) in [("Qwen3.8", QWEN38), ("GLM-5.3", GLM53), ("DeepSeek-V4", crate::chat::DSV4_CHAT), ("Muse", MUSE)] {
        let chat = Chat::from_template(src).unwrap();
        let row = chat.row();
        let block = cut(&rendered(src, vec![]), row.call.open(), row.call.close()).to_string();
        let after_open = &block[row.call.open().len()..];
        let auto = auto_grammar(&tools(), row).unwrap();
        assert_eq!(takes(&auto, after_open), (after_open.len(), true), "{family}: {after_open:?}\n{auto}");
        let opening = row.forced(&tools::ToolChoice::Named("plan_trip".into())).unwrap();
        let rest = block.strip_prefix(&opening[row.gap.len()..]).unwrap_or_else(|| panic!("{family}: {block:?} does not begin with {opening:?}"));
        let forced = forced_grammar(&tools(), Some("plan_trip"), row, &opening).unwrap();
        assert_eq!(takes(&forced, rest), (rest.len(), true), "{family}: {rest:?}\n{forced}");
        // (the integer's value: `days`, then its 3)
        let at = after_open.find("days").unwrap();
        let three = at + after_open[at..].find('3').unwrap();
        assert_eq!(takes(&auto, &format!("{}three", &after_open[..three])).0, three, "{family}: an integer is not text");
    }
    // (Kimi-K3: its tags as the model writes them, the forced call's opening the one the prompt ends with)
    let chat = Chat::from_template(crate::chat::KIMI_CHAT).unwrap();
    let row = chat.row().markup();
    let block = cut(&rendered(crate::chat::KIMI_CHAT, vec![]), row.call.open(), row.call.close()).to_string();
    let after_open = &block[row.call.open().len()..];
    let auto = auto_grammar(&tools(), row).unwrap();
    assert_eq!(takes(&auto, after_open), (after_open.len(), true), "Kimi-K3: {after_open:?}\n{auto}");
    let opening = crate::xtml::forced(false, Some("plan_trip"));
    let opening = &opening[opening.find(row.call.open()).unwrap()..];
    let forced = forced_grammar(&tools(), Some("plan_trip"), row, opening).unwrap();
    let rest = block.strip_prefix(opening).unwrap();
    assert_eq!(takes(&forced, rest), (rest.len(), true), "Kimi-K3: {rest:?}\n{forced}");
    let at = after_open.find("days").unwrap();
    let three = at + after_open[at..].find('3').unwrap();
    assert_eq!(takes(&auto, &format!("{}three", &after_open[..three])).0, three, "Kimi-K3: an integer is not text");
    // (Gemma 4: its call syntax as the model writes it, the forced call's opening the one the prompt ends with: `call:` and the function's name and brace)
    let chat = Chat::from_template(GEMMA4).unwrap();
    let row = chat.row().markup();
    assert!(chat.row().turn.is_some() && matches!(row.call, tools::Shape::Func { .. }));
    let block = cut(&rendered(GEMMA4, vec![]), row.call.open(), row.call.close()).to_string();
    let after_open = &block[row.call.open().len()..];
    let auto = auto_grammar(&tools(), row).unwrap();
    assert_eq!(takes(&auto, after_open), (after_open.len(), true), "Gemma 4: {after_open:?}\n{auto}");
    let opening = row.forced(&tools::ToolChoice::Named("plan_trip".into())).unwrap();
    let rest = block.strip_prefix(&opening).unwrap_or_else(|| panic!("Gemma 4: {block:?} does not begin with {opening:?}"));
    let forced = forced_grammar(&tools(), Some("plan_trip"), row, &opening).unwrap();
    assert_eq!(takes(&forced, rest), (rest.len(), true), "Gemma 4: {rest:?}\n{forced}");
    let opening = row.forced(&tools::ToolChoice::Required).unwrap();
    let rest = block.strip_prefix(&opening).unwrap();
    assert_eq!(takes(&forced_grammar(&tools(), None, row, &opening).unwrap(), rest), (rest.len(), true), "Gemma 4: {rest:?}");
    let at = after_open.find("days").unwrap();
    let three = at + after_open[at..].find('3').unwrap();
    assert_eq!(takes(&auto, &format!("{}three", &after_open[..three])).0, three, "Gemma 4: an integer is not text");
    // (and the call the template writes is the one `write_call` writes, which the grammar's tests are written by)
    let written = crate::constrain::write_call("plan_trip", &parse(ARGS), "call:", "<|\"|>").unwrap();
    assert_eq!(format!("{written}<tool_call|>"), after_open);
    // (MiniCPM5, its row derived: a function with no block around it, from its mark on; a list and a dict as JSON, which the grammar writes and the reader
    // reads (its template prints them as Python does, which the reader reads too); a text between the wrapping marks; the call read back)
    let chat = Chat::from_template(MINICPM5).unwrap();
    let row = chat.row();
    let after_open = "plan_trip\"><param name=\"city\"><![CDATA[Zürich\n& Bern]]></param><param name=\"days\">3</param><param name=\"stops\">[\"Bern\", \"Basel\"]</param><param name=\"prefs\">{\"pace\": \"slow\"}</param></function>";
    let auto = auto_grammar(&tools(), row).unwrap();
    assert_eq!(takes(&auto, after_open), (after_open.len(), true), "MiniCPM5: {after_open:?}\n{auto}");
    for choice in [tools::ToolChoice::Named("plan_trip".into()), tools::ToolChoice::Required] {
        let opening = row.forced(&choice).unwrap();
        let name = if let tools::ToolChoice::Named(n) = &choice { Some(n.as_str()) } else { None };
        let block = format!("{}{after_open}", row.call.open());
        let rest = block.strip_prefix(&opening).unwrap_or_else(|| panic!("MiniCPM5: {block:?} does not begin with {opening:?}"));
        assert_eq!(takes(&forced_grammar(&tools(), name, row, &opening).unwrap(), rest), (rest.len(), true), "MiniCPM5: {rest:?}");
    }
    let e = tools::extract(&format!("{}{after_open}", row.call.open()), row, &tools());
    same_json(&e.calls[0].arguments, r#"{"city":"Zürich\n& Bern","days":3,"stops":["Bern","Basel"],"prefs":{"pace":"slow"}}"#);
    let three = after_open.find(">3<").unwrap() + 1;
    assert_eq!(takes(&auto, &format!("{}three", &after_open[..three])).0, three, "MiniCPM5: an integer is not text");
    // (Inkling and Inkling 2, their calls' markup derived from their templates (`Row::raw`): a call the model opens itself is held from its mark, the compact
    // object of the name and `args`, the block's close; a forced one from the block's head, the name and the mark, or from the arguments where the prompt names
    // the function; a call as the template writes it, whole, its arguments in the order of the tool's schema (the JSON grammar's; the template sorts them); an
    // integer is not text)
    for (family, src) in [("Inkling", INKLING), ("Inkling 2", INKLING2)] {
        let chat = Chat::from_template(src).unwrap();
        let row = chat.row().markup();
        let tools::Shape::Json { head, open, close, .. } = &row.call else { panic!("{family}: {row:?}") };
        let lead = format!("{head}plan_trip{open}{{\"name\":\"plan_trip\",\"args\":");
        let written = cut(&rendered(src, vec![]), &lead, close).to_string();
        assert!(written.starts_with(&lead) && written.ends_with(&format!("}}}}{close}")), "{family}: {written}");
        same_json(&written[lead.len()..written.len() - 1 - close.len()], ARGS);
        let block = format!("{lead}{ARGS}}}{close}");
        let after_open = &block[block.find(open.as_str()).unwrap() + open.len()..];
        let auto = auto_grammar(&tools(), row).unwrap();
        assert_eq!(takes(&auto, after_open), (after_open.len(), true), "{family}: {after_open:?}\n{auto}");
        for choice in [tools::ToolChoice::Named("plan_trip".into()), tools::ToolChoice::Required] {
            let opening = row.forced(&choice).unwrap();
            let name = if let tools::ToolChoice::Named(n) = &choice { Some(n.as_str()) } else { None };
            let rest = block.strip_prefix(&opening).unwrap_or_else(|| panic!("{family}: {block:?} does not begin with {opening:?}"));
            let forced = forced_grammar(&tools(), name, row, &opening).unwrap();
            assert_eq!(takes(&forced, rest), (rest.len(), true), "{family}: {rest:?}\n{forced}");
            // (a call of a function the tools do not have is not taken)
            if name.is_none() {
                assert_eq!(takes(&forced, "plan_tour").0, "plan_t".len(), "{family}");
            }
        }
        let three = after_open.find("\"days\":").unwrap() + "\"days\":".len();
        assert_eq!(takes(&auto, &format!("{}three", &after_open[..three])).0, three, "{family}: an integer is not text");
        // (the call the grammar takes, through the family's reader, is the template's)
        let mut r = crate::reader::Turned::new(tools::Turns::inkling(), false, false);
        let read = r.feed(&block) + &r.finish();
        let e = tools::extract(&read, chat.row(), &tools());
        assert_eq!((e.calls.len(), e.calls[0].name.as_str()), (1, "plan_trip"), "{family}: {read}");
        same_json(&e.calls[0].arguments, ARGS);
    }
}
