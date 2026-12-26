//! Qwen4's chat encoding: its release gives the chat format as code (`encoding_qwen4.py`, read as a specification) and the token ids of a conversation are
//! not those of its text taken whole. The conversation is a list of segments, each the protocol's own (its marks: `<|im_start|>`, `<think>`, `<tool_call>`
//! ..., read as the special tokens they are) or data (a message's text, a reasoning, a tool's schema, a call's body), and each segment is tokenized on its
//! own: a data segment's text never becomes a special token (a user who writes `<think>` writes text), and no pair of bytes is merged across two segments
//! (a tool's schema ends in `}` and the line after it is the protocol's `\n`: `}` and `\n`, not `}\n`).
//!
//! The release's Jinja template (its `tokenizer-compat/chat_template.jinja`, which the engine renders the text by) writes the same text as the code; the
//! segments here are held to that text before they are used (`ids`): where they are not that text (a conversation the two order otherwise, a form this
//! reading does not take), the text is tokenized whole, as before.

use crate::chat::{py_dumps, Options};
use crate::tok::Tok;
use glyd_gpu::json::Value as Json;

/// A piece of a conversation: the protocol's (`special`: its special tokens read as such) or data (its text tokenized as text alone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

fn sp(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), special: true });
    }
}

fn dt(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), special: false });
    }
}

/// The reasoning efforts the release takes.
const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// The effort the release's code takes from `enable_thinking` and `reasoning_effort` (its `THINKING_MAPPING`): neither given, high; thinking off, the
/// effort off; on, the effort given or high. None where they conflict or a value is not one it takes.
fn effort(thinking: Option<&Json>, effort: Option<&Json>) -> Option<&'static str> {
    let thinking = match thinking {
        None | Some(Json::Null) => None,
        Some(Json::Bool(b)) => Some(*b),
        Some(_) => return None,
    };
    let asked = match effort {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(*EFFORTS.iter().find(|e| **e == s.as_str())?),
        Some(_) => return None,
    };
    match (thinking, asked) {
        (None, None) | (Some(true), None) => Some("high"),
        (None, Some(e)) => Some(e),
        (Some(false), None | Some("off")) => Some("off"),
        (Some(false), Some(_)) | (Some(true), Some("off")) => None,
        (Some(true), Some(e)) => Some(e),
    }
}

/// A value as the release's code writes it as text: a string as it is, anything else as Python's `json.dumps(v, ensure_ascii=False)`.
fn as_text(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        v => py_dumps(v),
    }
}

/// A message's content as segments: its text as data, an image's, a video's or an audio's place as the protocol's marks. None for a part of no type the
/// release takes.
fn content(segs: &mut Vec<Segment>, c: Option<&Json>) -> Option<()> {
    match c {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) => dt(segs, s),
        Some(Json::Array(parts)) => {
            for p in parts {
                match p {
                    Json::String(s) => dt(segs, s),
                    p => match p.get("type").and_then(Json::as_str) {
                        Some("text") => dt(segs, p.get("text").and_then(Json::as_str).unwrap_or("")),
                        Some("image" | "image_url") => sp(segs, "<|vision_start|><|image_pad|><|vision_end|>"),
                        Some("video" | "video_url") => sp(segs, "<|vision_start|><|video_pad|><|vision_end|>"),
                        Some("audio" | "audio_url") => sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>"),
                        _ => return None,
                    },
                }
            }
        }
        Some(v) => dt(segs, &py_dumps(v)),
    }
    Some(())
}

/// A message's reasoning as the text of its think block: a string as it is, a list's text parts joined (any other part as JSON).
fn reasoning(r: Option<&Json>) -> String {
    match r {
        None | Some(Json::Null) => String::new(),
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Json::String(s) => s.clone(),
                p if matches!(p.get("type"), None | Some(Json::Null)) || p.get("type").and_then(Json::as_str) == Some("text") => {
                    p.get("text").and_then(Json::as_str).unwrap_or("").to_string()
                }
                p => py_dumps(p),
            })
            .collect(),
        Some(v) => py_dumps(v),
    }
}

/// A call's arguments as their pairs, in order: a mapping's, a JSON string's (an empty one none), a list of mappings' each in turn. None for anything else.
fn arguments(a: Option<&Json>) -> Option<Vec<(String, Json)>> {
    let owned;
    let a = match a {
        None | Some(Json::Null) => return Some(Vec::new()),
        Some(Json::String(s)) if s.trim().is_empty() => return Some(Vec::new()),
        Some(Json::String(s)) => {
            owned = glyd_gpu::json::parse(s.trim()).ok()?;
            &owned
        }
        Some(v) => v,
    };
    match a {
        Json::Object(o) => Some(o.clone()),
        Json::Array(items) => {
            let mut out = Vec::new();
            for x in items {
                out.extend(x.as_object()?.iter().cloned());
            }
            Some(out)
        }
        _ => None,
    }
}

/// A call as the protocol writes it: its marks, and between them its body as one piece of data (`<function=NAME>`, each parameter, `</function>`).
fn call(segs: &mut Vec<Segment>, tc: &Json) -> Option<()> {
    let (name, args) = match tc.get("function") {
        Some(f @ Json::Object(_)) => (f.get("name"), f.get("arguments")),
        _ => (tc.get("name"), tc.get("arguments")),
    };
    let name = match name {
        None | Some(Json::Null) => String::new(),
        Some(n) => as_text(n),
    };
    let mut body = format!("<function={name}>\n");
    for (k, v) in arguments(args)? {
        body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
    }
    body.push_str("</function>\n");
    sp(segs, "<tool_call>\n");
    dt(segs, &body);
    sp(segs, "</tool_call>");
    Some(())
}

/// The tools a request declares, each as a function's schema the protocol lists (`{"type": "function", "function": ...}`).
fn tool_schema(t: &Json) -> Option<Json> {
    let function = || Some(Json::Object(vec![("type".into(), Json::from("function")), ("function".into(), t.get("function")?.clone())]));
    match t {
        Json::Object(_) if t.get("type").and_then(Json::as_str) == Some("function") && t.get("function").is_some() => Some(t.clone()),
        Json::Object(_) if t.get("function").is_some() => function(),
        Json::Object(_) => Some(Json::Object(vec![("type".into(), Json::from("function")), ("function".into(), t.clone())])),
        _ => None,
    }
}

/// The tools' block of the first system turn.
fn tools(segs: &mut Vec<Segment>, list: &[Json]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML \
         tags:\n<tools>\n",
    );
    for t in list {
        dt(segs, &py_dumps(t));
        sp(segs, "\n");
    }
    sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp(segs, "<tool_call>\n");
    dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    sp(segs, "</tool_call>");
}

/// Each run of tool results in the order of the calls before it, where every result of the run names a call of the assistant's turn before it by its id
/// (`tool_call_id`) and its content is text alone; else the run as it is.
fn ordered(messages: Vec<Json>) -> Vec<Json> {
    let (mut out, mut ids): (Vec<Json>, Vec<String>) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].get("role").and_then(Json::as_str);
        if role != Some("tool") {
            if role == Some("assistant") {
                ids = messages[i]
                    .get("tool_calls")
                    .and_then(Json::as_array)
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|c| c.get("id").filter(|v| !matches!(v, Json::Null)).map(as_text))
                    .collect();
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < messages.len() && messages[i].get("role").and_then(Json::as_str) == Some("tool") {
            i += 1;
        }
        let run = &messages[start..i];
        let text_only = |m: &Json| match m.get("content") {
            None | Some(Json::Null | Json::String(_)) => true,
            Some(Json::Array(parts)) => parts.iter().all(|p| matches!(p, Json::String(_)) || p.get("type").and_then(Json::as_str) == Some("text")),
            Some(_) => false,
        };
        let place = |m: &Json| -> Option<usize> {
            let id = m.get("tool_call_id").filter(|v| !matches!(v, Json::Null)).map(as_text)?;
            ids.iter().position(|x| *x == id)
        };
        let places: Option<Vec<usize>> = run.iter().map(|m| place(m).filter(|_| text_only(m))).collect();
        match places {
            Some(p) => {
                let mut keyed: Vec<(usize, usize, &Json)> = run.iter().enumerate().map(|(k, m)| (p[k], k, m)).collect();
                keyed.sort_by_key(|x| (x.0, x.1));
                out.extend(keyed.into_iter().map(|x| x.2.clone()));
            }
            None => out.extend(run.iter().cloned()),
        }
    }
    out
}

/// The conversation `messages` (as the chat template is given them) with the options of the render `o` (its tools, its generation prompt, the variables
/// `enable_thinking`, `reasoning_effort` and `preserve_thinking`) as the release's code makes its segments. None where the code refuses it (a role, a
/// content part or an argument form it does not take, settings that conflict).
pub fn segments(messages: &Json, o: &Options) -> Option<Vec<Segment>> {
    let var = |k: &str| o.kwargs.iter().rev().find(|(x, _)| x == k).map(|(_, v)| v);
    let effort = effort(var("enable_thinking"), var("reasoning_effort"))?;
    let preserve = match var("preserve_thinking") {
        None | Some(Json::Null) => true,
        Some(Json::Bool(b)) => *b,
        Some(_) => return None,
    };
    let mut msgs: Vec<Json> = messages.as_array()?.to_vec();
    for m in msgs.iter_mut() {
        let Json::Object(fields) = m else { return None };
        for (k, v) in fields.iter_mut() {
            if k == "role" && v.as_str() == Some("developer") {
                *v = Json::from("system");
            }
        }
        if !["system", "user", "assistant", "tool"].contains(&m.get("role").and_then(Json::as_str)?) {
            return None;
        }
    }
    let last_user = msgs.iter().rposition(|m| m.get("role").and_then(Json::as_str) == Some("user"));
    let msgs = ordered(msgs);
    let list: Vec<Json> = match &o.tools {
        Some(t) => t.iter().map(tool_schema).collect::<Option<_>>()?,
        None => Vec::new(),
    };
    let mut segs = Vec::new();
    // (the reasoning effort's system turn first, the tools in it)
    sp(&mut segs, "<|im_start|>system\n");
    dt(&mut segs, &format!("Reasoning effort is set to {effort}."));
    if !list.is_empty() {
        sp(&mut segs, "\n\n");
        tools(&mut segs, &list);
    }
    sp(&mut segs, "<|im_end|>\n");
    for (i, m) in msgs.iter().enumerate() {
        match m.get("role").and_then(Json::as_str)? {
            r @ ("system" | "user") => {
                sp(&mut segs, &format!("<|im_start|>{r}\n"));
                content(&mut segs, m.get("content"))?;
                sp(&mut segs, "<|im_end|>\n");
            }
            "tool" => {
                sp(&mut segs, "<|im_start|>tool\n");
                content(&mut segs, m.get("content"))?;
                sp(&mut segs, "\n<|im_end|>\n");
            }
            _ => {
                sp(&mut segs, "<|im_start|>assistant\n");
                let mut body = Vec::new();
                content(&mut body, m.get("content"))?;
                // (the content's outer whitespace trimmed, up to its first and from its last mark)
                for s in body.iter_mut() {
                    if s.special {
                        break;
                    }
                    s.text = s.text.trim_start().to_string();
                    if !s.text.is_empty() {
                        break;
                    }
                }
                for s in body.iter_mut().rev() {
                    if s.special {
                        break;
                    }
                    s.text = s.text.trim_end().to_string();
                    if !s.text.is_empty() {
                        break;
                    }
                }
                body.retain(|s| !s.text.is_empty());
                // (the reasoning of a turn before the last user's is dropped where the request does not keep it)
                let r = m.get("reasoning_content").or_else(|| m.get("reasoning"));
                let thought = if !preserve && last_user.is_some_and(|u| i < u) { String::new() } else { reasoning(r).trim().to_string() };
                sp(&mut segs, "<think>");
                dt(&mut segs, &thought);
                sp(&mut segs, "</think>");
                segs.extend(body);
                for tc in m.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]) {
                    call(&mut segs, tc)?;
                }
                sp(&mut segs, "<|im_end|>");
                sp(&mut segs, "\n");
            }
        }
    }
    if o.add_generation_prompt {
        sp(&mut segs, "<|im_start|>assistant\n");
        sp(&mut segs, "<think>");
        if effort == "off" {
            sp(&mut segs, "</think>");
        }
    }
    Some(segs)
}

/// The token ids of the chat prompt `text`, rendered by the template from `messages` and `o`, as Qwen4's tokenizer makes them: each segment of the
/// release's code (`segments`) tokenized on its own, where they are `text` (or its beginning: what the engine writes after the template, a forced call's
/// opening, is tokenized whole after them), the data's looked up where they were read before in the cache scope `scope` (`Tok::encode_text_kept`). None where the tokenizer is not one that tokenizes so (`Tok::segmented`), or the segments are not the text.
pub fn ids(tok: &Tok, text: &str, messages: &Json, o: &Options, scope: u64) -> Option<Vec<u32>> {
    if !tok.segmented() {
        return None;
    }
    let segs = segments(messages, o)?;
    let whole: String = segs.iter().map(|s| s.text.as_str()).collect();
    let rest = text.strip_prefix(&whole)?;
    let mut ids = Vec::new();
    for s in &segs {
        ids.extend(if s.special { tok.encode_with(&s.text, false).ok()? } else { tok.encode_text_kept(&s.text, scope).ok()? });
    }
    if !rest.is_empty() {
        ids.extend(tok.encode_with(rest, false).ok()?);
    }
    Some(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Chat;

    fn chat() -> Chat {
        Chat::from_template(include_str!("../tests/fixtures/chat_qwen4.jinja")).unwrap()
    }

    fn parse(s: &str) -> Json {
        glyd_gpu::json::parse(s).unwrap()
    }

    /// The segments' text is the text the release's own template writes (tests/fixtures/chat_qwen4.jinja, its `tokenizer-compat/chat_template.jinja`),
    /// for the conversations the two write alike: plain turns; a system message of the request's own after the effort's; tools in the effort's turn; an
    /// assistant's reasoning, its content trimmed, its calls with arguments as a mapping and as a JSON string; tool results; an image; each effort and
    /// thinking setting; reasoning dropped before the last user turn where it is not kept. The protocol's marks are segments of their own, a message's text
    /// is data (a user's `<think>` is data), and a call's body is one piece of data between its marks.
    #[test]
    fn the_segments_are_the_templates_text() {
        let c = chat();
        let tools = vec![parse(
            r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
        )];
        let convs = [
            r#"[{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]"#,
            r#"[{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}]"#,
            r#"[{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "  Let me look.\n", "reasoning_content": " I should call it. ", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}]}, {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 20}"}, {"role": "user", "content": "And Rome?"}]"#,
            r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "tool_calls": [{"function": {"name": "f", "arguments": {"x": [1, 2]}}}]}, {"role": "tool", "content": "ok"}]"#,
            r#"[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}]"#,
            r#"[{"role": "developer", "content": "Be kind."}, {"role": "user", "content": "x"}, {"role": "assistant", "content": "y", "reasoning": "z"}, {"role": "user", "content": "w"}]"#,
        ];
        let settings: Vec<Vec<(String, Json)>> = vec![
            vec![],
            vec![("reasoning_effort".into(), Json::from("low"))],
            vec![("enable_thinking".into(), Json::Bool(false))],
            vec![("enable_thinking".into(), Json::Bool(true)), ("reasoning_effort".into(), Json::from("xhigh"))],
            vec![("preserve_thinking".into(), Json::Bool(false))],
        ];
        for conv in convs {
            let m = parse(conv);
            for kwargs in &settings {
                for (gen, tools) in [(true, None), (false, None), (true, Some(tools.clone()))] {
                    let o = Options { add_generation_prompt: gen, tools, kwargs: kwargs.clone() };
                    let want = c.render_json(&m, &o).unwrap();
                    let segs = segments(&m, &o).unwrap_or_else(|| panic!("{conv} {kwargs:?}"));
                    assert_eq!(segs.iter().map(|s| s.text.as_str()).collect::<String>(), want, "{conv} {kwargs:?}");
                    assert!(segs.iter().filter(|s| !s.special).all(|s| !s.text.starts_with("<|im_")), "{conv}");
                }
            }
        }
        let m = parse(convs[0]);
        let segs = segments(&m, &Options::new(true)).unwrap();
        let data: Vec<&str> = segs.iter().filter(|s| !s.special).map(|s| s.text.as_str()).collect();
        assert_eq!(data, ["Reasoning effort is set to high.", "Write a Python function to merge two sorted linked lists. <think>"]);
        assert_eq!(segs.last().unwrap(), &Segment { text: "<think>".into(), special: true });
        let m = parse(convs[3]);
        let segs = segments(&m, &Options::new(false)).unwrap();
        let body = segs.iter().position(|s| s.text == "<tool_call>\n").unwrap();
        assert_eq!(
            (&segs[body + 1], &segs[body + 2]),
            (
                &Segment { text: "<function=f>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n".into(), special: false },
                &Segment { text: "</tool_call>".into(), special: true }
            )
        );
        // (arguments as a JSON string, as the release's code takes them too: the same body)
        let m = parse(r#"[{"role": "assistant", "content": "b", "tool_calls": [{"function": {"name": "f", "arguments": "{\"x\": [1, 2]}"}}]}]"#);
        assert!(segments(&m, &Options::new(false)).unwrap().iter().any(|s| s.text == "<function=f>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n"));
        // (settings the release refuses, and a part it does not take: no segments)
        let o = Options { kwargs: vec![("enable_thinking".into(), Json::Bool(false)), ("reasoning_effort".into(), Json::from("high"))], ..Options::new(true) };
        assert!(segments(&parse(convs[1]), &o).is_none());
        assert!(segments(&parse(r#"[{"role": "user", "content": [{"type": "table"}]}]"#), &Options::new(true)).is_none());
        assert!(segments(&parse(r#"[{"role": "critic", "content": "x"}]"#), &Options::new(true)).is_none());
    }

    /// The release's own tokenizer's ids (QWEN4_DIR: a directory with its tiktoken.model, tokenizer_config.json and config.json): the example its
    /// README-tokenizer.md prints, a user's `<think>` as text (` <`, `think`, `>`), not the special token, and the prompt ending in the special `<think>`.
    #[test]
    fn the_releases_example_is_its_ids() {
        let Some(dir) = std::env::var_os("QWEN4_DIR") else { return };
        let tok = Tok::load(std::path::Path::new(&dir)).unwrap();
        assert!(tok.segmented());
        let m = parse(r#"[{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]"#);
        let o = Options { kwargs: vec![("reasoning_effort".into(), Json::from("high"))], ..Options::new(true) };
        let text = chat().render_json(&m, &o).unwrap();
        let got = ids(&tok, &text, &m, &o, 0).unwrap();
        assert_eq!(ids(&tok, &text, &m, &o, 0).unwrap(), got, "read again from what was kept");
        let want = [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
            11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
        ];
        assert_eq!(got, want);
        // (the text taken whole reads the user's `<think>` as the special token: what the segments are for)
        assert_ne!(tok.encode_with(&text, false).unwrap(), want);
    }
}
