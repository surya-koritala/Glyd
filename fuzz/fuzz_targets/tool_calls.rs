#![no_main]
use libfuzzer_sys::fuzz_target;

use glyd_engine::tools::{self, Row, ToolStream};
use glyd_gpu::json;

// A reply's tool calls read back out of the model's text, whole and as the stream's pieces come, by each row of the table of parsers, against the tools of a request (after a line
// holding a NUL): nothing a model writes makes the parser panic, and text with no call in it stays text.
fuzz_target!(|data: &[u8]| {
    let p = glyd_fuzz::parts(data, 2);
    let Ok(text) = std::str::from_utf8(p[0]) else { return };
    let tools: Vec<json::Value> =
        std::str::from_utf8(p[1]).ok().and_then(|t| json::parse(t).ok()).and_then(|v| v.as_array().map(|a| a.to_vec())).unwrap_or_else(|| {
            vec![json::parse(r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}"#)
                .unwrap()]
        });
    for row in [Row::hermes(), Row::xml(), Row::dsml(), Row::glm(), Row::atem(), Row::ergo()] {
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
});
