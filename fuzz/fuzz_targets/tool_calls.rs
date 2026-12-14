#![no_main]
use libfuzzer_sys::fuzz_target;

use glyd_engine::reader::ReaderKind;
use glyd_engine::tools::{self, Row, ToolStream};
use glyd_gpu::json;

// A reply's tool calls read back out of the model's text, whole and as the stream's pieces come, by each row of the table of parsers, against the tools of a request (after a line
// holding a NUL): nothing a model writes makes the parser panic, and text with no call in it stays text. And by the readers of the families whose replies are turns of a
// markup of their own (Gemma 4's calls in its own syntax, a function with arguments that are not JSON; Muse's messages; Inkling's blocks), whose calls the table's rows then read: whole
// and in pieces, from a prompt that left the thinking open and from one that did not.
fuzz_target!(|data: &[u8]| {
    let p = glyd_fuzz::parts(data, 2);
    let Ok(text) = std::str::from_utf8(p[0]) else { return };
    let tools: Vec<json::Value> =
        std::str::from_utf8(p[1]).ok().and_then(|t| json::parse(t).ok()).and_then(|v| v.as_array().map(|a| a.to_vec())).unwrap_or_else(|| {
            vec![json::parse(r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}"#)
                .unwrap()]
        });
    // (functions with no block around them and a text between wrapping marks, as a row derived from MiniCPM5's template has them)
    let mut bare = Row::xml();
    bare.name = "bare".into();
    bare.sep = String::new();
    bare.call = tools::Shape::Tagged(tools::Tagged {
        open: "<function name=\"".into(),
        close: "</function>".into(),
        func: "<function name=\"".into(),
        name_end: "\">".into(),
        func_end: "</function>".into(),
        param: "<param name=\"".into(),
        param_end: "</param>".into(),
        typing: tools::Typing::Schema { key_end: "\">".into(), trim: false },
        one_per_block: true,
        bare: true,
        wrap: Some(("<![CDATA[".into(), "]]>".into())),
    });
    for row in [Row::hermes(), Row::xml(), Row::dsml(), Row::dsml_v41(), Row::glm(), Row::atem(), Row::ergo(), bare] {
        let e = tools::extract(text, &row, &tools);
        if !text.contains(row.call.open()) && !matches!(&row.call, tools::Shape::Tagged(t) if text.contains(t.func.as_str())) {
            assert!(!e.called && e.content.as_deref() == Some(text), "{}: a reply with no call is its text", row.name);
        }
        let mut s = ToolStream::new(&row, &tools);
        // the text in pieces of up to seven characters, as a stream gives it
        let mut piece = String::new();
        for (i, c) in text.chars().enumerate() {
            piece.push(c);
            if i % 7 == 6 {
                let _ = s.feed(&piece);
                piece.clear();
            }
        }
        let _ = s.feed(&piece);
        let _ = s.finish();
    }
    let kinds = [
        (ReaderKind::Gemma { in_think: false }, Row::hermes()),
        (ReaderKind::Gemma { in_think: true }, Row::hermes()),
        (ReaderKind::Muse { in_think: false, in_answer: false }, Row::atem()),
        (ReaderKind::Muse { in_think: true, in_answer: false }, Row::atem()),
        (ReaderKind::Muse { in_think: false, in_answer: true }, Row::atem()),
        (ReaderKind::Inkling { in_answer: false }, Row::hermes()),
        (ReaderKind::Inkling { in_answer: true }, Row::hermes()),
        (ReaderKind::Alice { in_think: false }, Row::hermes()),
        (ReaderKind::Alice { in_think: true }, Row::hermes()),
    ];
    for (i, (kind, row)) in kinds.into_iter().enumerate() {
        let mut whole = kind.build();
        let read = whole.feed(text) + &whole.finish();
        // (Gemma 4's marks all begin with `<`: a reply with none is its own text)
        if i == 0 && !text.contains('<') {
            assert_eq!(read, text, "a reply with no mark is its text");
        }
        let _ = tools::extract(&read, &row, &tools);
        let mut pieces = kind.build();
        let mut piece = String::new();
        for (i, c) in text.chars().enumerate() {
            piece.push(c);
            if i % 5 == 4 {
                let _ = pieces.feed(&piece);
                piece.clear();
            }
        }
        let _ = pieces.feed(&piece);
        let _ = pieces.finish();
    }
});
