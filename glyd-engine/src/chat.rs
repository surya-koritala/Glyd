//! A model's chat template (the Jinja text of tokenizer_config.json's `chat_template`, or chat_template.jinja) rendered as transformers does: the same variables
//! (`messages`, `tools`, `documents`, `add_generation_prompt`, the tokenizer's special tokens, the caller's extra ones such as `enable_thinking`), blocks trimmed as its
//! environment trims them (trim_blocks, lstrip_blocks), Python's string methods (split, strip, startswith ...) that the templates call, `tojson` as Python's json.dumps writes it, and `strftime_now`.

use crate::ffi::{err, Error, Result};
use glyd_gpu::json::{self, Value as Json};
use minijinja::value::Kwargs;
use minijinja::{Environment, ErrorKind, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub struct Chat {
    env: Environment<'static>,
    /// The template's own text (what it mentions: `tools`, `enable_thinking`).
    src: String,
    /// The tokenizer's special tokens the template can name (`bos_token`, `eos_token`, `pad_token`, `unk_token`): only those the tokenizer sets, as transformers passes them.
    tokens: Vec<(&'static str, String)>,
    /// Whose the template is (`origin`).
    origin: &'static str,
    /// The row of the table of tool-call and reasoning parsers its markup is read by, and why its tool calls are refused where they are (`row`), made once.
    row: std::sync::OnceLock<(crate::tools::Row, Option<String>)>,
    /// The roles whose content the template reads as a list of typed parts (`typed_roles`), found once.
    typed: std::sync::OnceLock<[bool; 3]>,
    /// Whether the template writes a system message after a user's turn where it stands (`later_system`), found once.
    later: std::sync::OnceLock<bool>,
    /// What the template writes for an image part of a user's message (`image_part`), found once.
    image: std::sync::OnceLock<Option<String>>,
    /// `renders_of` an image part (`image_turn`).
    image_renders: std::sync::OnceLock<Option<(String, String)>>,
    /// What the template writes for an audio part of a user's message (`audio_part`), found once.
    audio: std::sync::OnceLock<Option<String>>,
    /// The marks a reply with tools ends at (`reply_ends`), found once.
    ends: std::sync::OnceLock<Vec<String>>,
    /// What the template is given for each reasoning effort it refuses (`effort_table`), found once.
    efforts: std::sync::OnceLock<Vec<(String, Json)>>,
}

/// One turn of a conversation: its role (system, user, assistant) and its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.to_string(), content: content.to_string() }
    }
}

/// What a render takes besides the messages.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub add_generation_prompt: bool,
    /// The functions the model may call (the request's `tools`): None is `tools = none` in the template, as transformers passes it.
    pub tools: Option<Vec<Json>>,
    /// Variables for the template (the request's `chat_template_kwargs`: `enable_thinking`, `reasoning_effort`, `date_string` ...), after the tokens: a name given here wins.
    pub kwargs: Vec<(String, Json)>,
}

impl Options {
    pub fn new(add_generation_prompt: bool) -> Options {
        Options { add_generation_prompt, ..Options::default() }
    }

    /// `enable_thinking` set where `thinking` says (Some(false) closes the thinking of a template that has it).
    pub fn thinking(mut self, thinking: Option<bool>) -> Options {
        if let Some(b) = thinking {
            self.kwargs.push(("enable_thinking".to_string(), Json::Bool(b)));
        }
        self
    }
}

/// Plain messages as the JSON messages a template is given (`render_with`): each its role and its text.
pub fn messages_json(messages: &[Message]) -> Json {
    Json::Array(
        messages
            .iter()
            .map(|m| Json::Object(vec![("role".to_string(), Json::from(m.role.as_str())), ("content".to_string(), Json::from(m.content.as_str()))]))
            .collect(),
    )
}

/// A date and time as `strftime_now` formats them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Civil {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    /// Days since Monday (Python's weekday()).
    pub weekday: u32,
    /// 1 to 366.
    pub yday: u32,
}

impl Civil {
    /// The calendar date and time of `unix` seconds (UTC) moved by `offset` seconds (a local time zone's).
    pub fn from_unix(unix: i64, offset: i64) -> Civil {
        let t = unix + offset;
        let (days, rem) = (t.div_euclid(86_400), t.rem_euclid(86_400));
        // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        let year = yoe + era * 400 + (month <= 2) as i64;
        let leap = (year % 4 == 0 && year % 100 != 0) || year.rem_euclid(400) == 0;
        const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let yday = CUM[month as usize - 1] + day + (leap && month > 2) as u32;
        Civil {
            year,
            month,
            day,
            hour: (rem / 3600) as u32,
            minute: (rem % 3600 / 60) as u32,
            second: (rem % 60) as u32,
            weekday: (days + 3).rem_euclid(7) as u32,
            yday,
        }
    }

    /// Now, in the computer's local time (as Python's `datetime.now()` gives it, which is what transformers' `strftime_now` reads).
    #[cfg(windows)]
    pub fn now() -> Civil {
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
        Civil::from_unix(unix, crate::os::win::utc_offset())
    }

    /// (WebAssembly, the guide's calculator: no clock is read there, and no chat is made)
    #[cfg(not(any(unix, windows)))]
    pub fn now() -> Civil {
        Civil::from_unix(0, 0)
    }

    #[cfg(unix)]
    pub fn now() -> Civil {
        #[repr(C)]
        struct Tm {
            sec: i32,
            min: i32,
            hour: i32,
            mday: i32,
            mon: i32,
            year: i32,
            wday: i32,
            yday: i32,
            isdst: i32,
            gmtoff: i64,
            zone: *const std::ffi::c_char,
        }
        extern "C" {
            fn time(t: *mut i64) -> i64;
            fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
        }
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
        // SAFETY: `time` and `localtime_r` of the C library, on a Tm of the layout glibc and Darwin share (nine ints, the offset, the zone's name); the result is read after the call fills it.
        let off = unsafe {
            let mut t = time(std::ptr::null_mut());
            if t == 0 {
                t = unix;
            }
            let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
            if localtime_r(&t, tm.as_mut_ptr()).is_null() {
                0
            } else {
                tm.assume_init().gmtoff
            }
        };
        Civil::from_unix(unix, off)
    }
}

const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

/// `fmt` as Python's strftime writes it for `t` (the C locale), for the directives templates use: %Y %y %m %d %e %H %M %S %j %a %A %b %B %p %I %%. Another is an error, not a guess.
pub fn strftime(fmt: &str, t: &Civil) -> Result<String> {
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(d) = it.next() else { return err("strftime: a format ending in %") };
        match d {
            'Y' => out.push_str(&t.year.to_string()),
            'y' => out.push_str(&format!("{:02}", t.year.rem_euclid(100))),
            'm' => out.push_str(&format!("{:02}", t.month)),
            'd' => out.push_str(&format!("{:02}", t.day)),
            'e' => out.push_str(&format!("{:2}", t.day)),
            'H' => out.push_str(&format!("{:02}", t.hour)),
            'I' => out.push_str(&format!("{:02}", if t.hour.is_multiple_of(12) { 12 } else { t.hour % 12 })),
            'M' => out.push_str(&format!("{:02}", t.minute)),
            'S' => out.push_str(&format!("{:02}", t.second)),
            'p' => out.push_str(if t.hour < 12 { "AM" } else { "PM" }),
            'j' => out.push_str(&format!("{:03}", t.yday)),
            'a' => out.push_str(&DAYS[t.weekday as usize][..3]),
            'A' => out.push_str(DAYS[t.weekday as usize]),
            'b' => out.push_str(&MONTHS[t.month as usize - 1][..3]),
            'B' => out.push_str(MONTHS[t.month as usize - 1]),
            '%' => out.push('%'),
            other => return err(format!("strftime: %{other} is not a directive this engine formats")),
        }
    }
    Ok(out)
}

/// `v` as Python's `json.dumps(v, ensure_ascii=False, indent=indent)` writes it: ", " and ": " between items without an indent; "," and a new line with one.
/// The most spaces a level `tojson`'s `indent` may ask for: past any template's use (they ask for 2 or 4), and small enough that a nested value costs nothing.
const TOJSON_MAX_INDENT: usize = 64;

fn py_json(v: &Value, indent: Option<usize>, level: usize, out: &mut String) -> std::result::Result<(), minijinja::Error> {
    py_json_with(v, &JsonForm { indent, seps: None, sort: false }, level, out)
}

/// How json.dumps writes a value: its indent, its `separators` (item, key), its `sort_keys`.
struct JsonForm {
    indent: Option<usize>,
    seps: Option<(String, String)>,
    sort: bool,
}

fn py_json_with(v: &Value, f: &JsonForm, level: usize, out: &mut String) -> std::result::Result<(), minijinja::Error> {
    use minijinja::value::ValueKind;
    let indent = f.indent;
    let item_sep = f.seps.as_ref().map_or(if indent.is_some() { "," } else { ", " }, |s| s.0.as_str());
    let key_sep = f.seps.as_ref().map_or(": ", |s| s.1.as_str());
    let pad = |level: usize| " ".repeat(indent.unwrap_or(0) * level);
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => out.push_str(&v.to_string()),
        ValueKind::String => json_string(v.as_str().unwrap_or(""), out),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if indent.is_some() {
                    out.push('\n');
                    out.push_str(&pad(level + 1));
                }
                py_json_with(x, f, level + 1, out)?;
            }
            if indent.is_some() {
                out.push('\n');
                out.push_str(&pad(level));
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if f.sort {
                keys.sort_by_key(|k| k.to_string());
            }
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if indent.is_some() {
                    out.push('\n');
                    out.push_str(&pad(level + 1));
                }
                json_string(&k.to_string(), out);
                out.push_str(key_sep);
                py_json_with(&v.get_item(k)?, f, level + 1, out)?;
            }
            if indent.is_some() {
                out.push('\n');
                out.push_str(&pad(level));
            }
            out.push('}');
        }
        _ => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson: a value JSON has no form for")),
    }
    Ok(())
}

fn json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `v` as Python's `json.dumps(v, ensure_ascii=False)` writes it (the text `tojson` gives a template).
pub fn py_dumps(v: &Json) -> String {
    let mut out = String::new();
    let _ = py_json(&to_value(v), None, 0, &mut out);
    out
}

/// A JSON value as a template value (an object's keys in their order).
pub fn to_value(v: &Json) -> Value {
    match v {
        Json::Null => Value::from(()),
        Json::Bool(b) => Value::from(*b),
        Json::Number(n) => n.parse::<i64>().map(Value::from).or_else(|_| n.parse::<f64>().map(Value::from)).unwrap_or_else(|_| Value::from(n.as_str())),
        Json::String(s) => Value::from(s.as_str()),
        Json::Array(a) => a.iter().map(to_value).collect::<Vec<_>>().into_iter().collect(),
        Json::Object(o) => Value::from_pairs(o.iter().map(|(k, x)| (Value::from(k.as_str()), to_value(x)))),
    }
}

/// A template's `{% generation %}` and `{% endgeneration %}` (the marks of the reply a training mask reads, as Muse Spark's template has them; no
/// output of their own) as an `if true` block, with the same whitespace control.
fn generation_plain(src: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(src.len()), src);
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let tag = &rest[i..];
        // (past the opening's own `%`: `{%}` has no end)
        let Some(j) = tag[2..].find("%}").map(|k| k + 2) else { break };
        let inner = &tag[2..j];
        let word = match inner.trim_matches('-').trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match word {
            Some(w) => out.push_str(&format!("{{%{} {w} {}%}}", if inner.starts_with('-') { "-" } else { "" }, if inner.ends_with('-') { "-" } else { "" })),
            None => out.push_str(&tag[..j + 2]),
        }
        rest = &tag[j + 2..];
    }
    out.push_str(rest);
    out
}

/// The filter each value a namespace is given goes through (`held_apart`), and how deep such a value may nest.
const HELD: &str = "glyd_held";
const HELD_DEPTH: usize = 200;

/// A template whose namespaces cannot hold a namespace: the value of each `{% set NS.NAME = VALUE %}` goes through the filter `HELD` (`held`). A namespace that
/// holds itself (`{% set ns.x = [ns] %}`) has no end, and the template engine's printing of it takes the thread's whole stack, and the process with it. The tags
/// are read by the engine's own tokenizer; a source it does not read is left as it is, for its own error.
fn held_apart(src: &str) -> String {
    use minijinja::machinery::{tokenize, Token};
    let (mut out, mut done) = (String::with_capacity(src.len()), 0);
    // (in a `set` tag: whether its target has a dot, and where its value starts)
    let (mut opened, mut set): (bool, Option<(bool, Option<usize>)>) = (false, None);
    for token in tokenize(src, false, Default::default()) {
        let Ok((token, at)) = token else { return src.to_string() };
        match (&token, &mut set) {
            (Token::Ident("set"), None) if opened => set = Some((false, None)),
            (Token::Dot, Some((dotted, None))) => *dotted = true,
            // (`{% set ns.x | filter(a=1) %}`: a block's text, which is a string)
            (Token::Pipe, Some((_, None))) => set = None,
            (Token::Assign, Some((_, value @ None))) => *value = Some(at.end_offset as usize),
            (Token::BlockEnd, Some((true, Some(from)))) => {
                let end = at.start_offset as usize;
                out.push_str(&src[done..*from]);
                out.push_str(&format!(" ({})|{HELD} ", &src[*from..end]));
                done = end;
                set = None;
            }
            (Token::BlockEnd, _) => set = None,
            _ => {}
        }
        opened = matches!(token, Token::BlockStart);
    }
    out + &src[done..]
}

/// The value `v`, which a namespace is given: refused where a namespace is in it, at any depth, or where it nests past `HELD_DEPTH` (`{% set ns.x = [ns.x] %}` in
/// a loop: printed or dropped, a level of it is a frame of the stack).
fn held(state: &minijinja::State, v: Value) -> std::result::Result<Value, minijinja::Error> {
    let no = |m: String| Err(minijinja::Error::new(ErrorKind::InvalidOperation, m));
    let mut left = vec![(v.clone(), 0)];
    while let Some((x, depth)) = left.pop() {
        let Some(o) = x.as_object() else { continue };
        if o.type_name().ends_with("::Namespace") {
            return no("a namespace is given a value that holds a namespace, and could hold itself".to_string());
        }
        if depth >= HELD_DEPTH {
            return no(format!("a namespace is given a value nested more than {HELD_DEPTH} deep"));
        }
        let before = left.len();
        match o.try_iter_pairs().filter(|_| x.kind() == minijinja::value::ValueKind::Map) {
            Some(p) => left.extend(p.map(|(_, x)| (x, depth + 1))),
            None => left.extend(o.try_iter().into_iter().flatten().map(|x| (x, depth + 1))),
        }
        // (an item costs what the template engine's own filters charge for one, of the render's `TEMPLATE_FUEL`)
        state.consume_fuel(1 + (left.len() - before) as u64 / 2)?;
    }
    Ok(v)
}

/// Where a release whose chat format is code (its tokenizer's own, Qwen4's `encoding_qwen4.py`) keeps the Jinja template it gives other engines, beside
/// the files at its top: the same text as its code writes (`qwen4_chat` makes the token ids its code makes of it).
pub const COMPAT_TEMPLATE: &str = "tokenizer-compat/chat_template.jinja";

/// DeepSeek-V4's chat format, from its release's encoding notes. The system's text follows the start token, then the tools where the request has them. A user
/// turn is `<｜User｜>TEXT`, and tool results join it as `<tool_result>TEXT</tool_result>`. Before an assistant turn, and at the generation prompt, come
/// `<｜Assistant｜>` and `<think>` where `enable_thinking` is set, else `</think>`. An assistant turn keeps its reasoning after the last user turn, or in every
/// turn where there are tools. Its calls are a DSML block (`<｜DSML｜tool_calls>`), which its row, `tools::Row::dsml`, reads back.
pub const DSV4_CHAT: &str = r#"<｜begin▁of▁sentence｜>
{%- set thinking = enable_thinking is defined and enable_thinking -%}
{%- set keep = tools is defined and tools -%}
{%- set ns = namespace(last=-1) -%}
{%- for m in messages -%}{%- if m['role'] in ['user', 'tool'] -%}{%- set ns.last = loop.index0 -%}{%- endif -%}{%- endfor -%}
{%- set head -%}
## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜tool_calls>" block like the following:

<｜DSML｜tool_calls>
<｜DSML｜invoke name="$TOOL_NAME">
<｜DSML｜parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜parameter>
...
</｜DSML｜invoke>
<｜DSML｜invoke name="$TOOL_NAME2">
...
</｜DSML｜invoke>
</｜DSML｜tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas
{%- endset -%}
{%- set described -%}{%- if keep -%}{{ '\n\n' }}{{ head }}{{ '\n\n' }}
{%- for t in tools -%}{%- if not loop.first -%}{{ '\n' }}{%- endif -%}{{ t['function'] | tojson }}{%- endfor -%}
{{- '\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n' }}{%- endif -%}{%- endset -%}
{%- if messages[0]['role'] != 'system' -%}{{ described }}{%- endif -%}
{%- for m in messages -%}
{%- set before = loop.previtem['role'] if loop.previtem else none -%}
{%- set after = loop.nextitem['role'] if loop.nextitem else none -%}
{%- if m['role'] == 'system' -%}
{{- m['content'] -}}{%- if loop.first -%}{{ described }}{%- endif -%}
{%- elif m['role'] in ['user', 'tool'] -%}
{%- if before in ['user', 'tool'] -%}{{ '\n\n' }}{%- else -%}<｜User｜>{%- endif -%}
{%- if m['role'] == 'tool' -%}<tool_result>{{ m['content'] }}</tool_result>{%- else -%}{{ m['content'] }}{%- endif -%}
{%- if after == 'assistant' or (after is none and add_generation_prompt) -%}<｜Assistant｜>{%- if thinking and (keep or loop.index0 >= ns.last) -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}
{%- elif m['role'] == 'assistant' -%}
{%- if thinking and (keep or loop.index0 > ns.last) -%}{{ m.get('reasoning_content') or '' }}</think>{%- endif -%}
{{- m['content'] -}}
{%- if m.get('tool_calls') -%}{{ '\n\n<｜DSML｜tool_calls>\n' }}
{%- for tc in m['tool_calls'] -%}{%- if not loop.first -%}{{ '\n' }}{%- endif -%}<｜DSML｜invoke name="{{ tc['function']['name'] }}">{{ '\n' }}
{%- for k, v in tc['function']['arguments'] | items -%}{%- if not loop.first -%}{{ '\n' }}{%- endif -%}<｜DSML｜parameter name="{{ k }}" string="{{ 'true' if v is string else 'false' }}">{{ v if v is string else v | tojson }}</｜DSML｜parameter>{%- endfor -%}
{{- '\n' }}</｜DSML｜invoke>
{%- endfor -%}
{{- '\n</｜DSML｜tool_calls>' }}
{%- endif -%}<｜end▁of▁sentence｜>
{%- endif -%}
{%- endfor -%}"#;

/// Unlimited OCR's chat format where a release gives no template, as its second does not (vLLM's for the family, `template_deepseek_ocr.jinja`; the first
/// release's own `chat_template.jinja` writes a message's images before its texts, and no start token): the start token, a system message's
/// text, then each message's text with nothing between them, a user's and an assistant's in turn.
pub const OCR_CHAT: &str = r#"
{{- bos_token -}}
{%- set first = 1 if messages[0]['role'] == 'system' else 0 -%}
{%- for m in messages -%}
{%- if loop.index0 >= first and (m['role'] == 'user') != ((loop.index0 - first) % 2 == 0) -%}
{{- raise_exception("the conversation's messages must be a user's and an assistant's in turn, a system message before them") -}}
{%- endif -%}
{{- m['content'] -}}
{%- endfor -%}"#;

/// Glyd's template for a release whose own files give none, by its config.json's model type.
fn of_a_type(dir: &Path) -> Option<&'static str> {
    let c = json::parse(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    match c.get("model_type").and_then(Json::as_str)? {
        "unlimited_ocr" | "unlimited-ocr" => Some(OCR_CHAT),
        _ => None,
    }
}

/// Kimi-K3's chat format as a template (the release has its encoder in Python alone, encoding_k3.py; research/kimi-k3.md 8.3): every message
/// `<|open|>message role="..."<|sep|>` its text `<|close|>message<|sep|><|end_of_msg|>`; the tools declared first in a system message of their JSON (keys
/// sorted, compact); an assistant's think channel (thinking is on unless `enable_thinking` is false: the reasoning of every turn kept), its response and
/// its calls (each argument by its type: a string as it is, any other value as JSON); a tool's result with its call's name and its place among the
/// results since the assistant. The generation prompt opens the think channel, or the response where thinking is off. An attribute's `&` and `"` escaped.
pub const KIMI_CHAT: &str = r#"
{%- set thinking = enable_thinking is not defined or enable_thinking -%}
{%- macro q(v) -%}{{ v | string | replace('&', '&amp;') | replace('"', '&quot;') }}{%- endmacro -%}
{%- if tools is defined and tools -%}
<|open|>message role="system" type="tool-declare"<|sep|># Tools
Here are the available tools, described in JSONSchema.

```json
{{ tools | tojson(sort_keys=true, separators=(',', ':')) }}
```<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}
{%- set ns = namespace(calls=[], n=0) -%}
{%- for m in messages -%}
{%- if m['role'] == 'assistant' -%}
<|open|>message role="assistant"<|sep|>
{%- if thinking -%}<|open|>think<|sep|>{{ m.get('reasoning_content') or '' }}<|close|>think<|sep|>{%- endif -%}
<|open|>response<|sep|>{{ m['content'] or '' }}<|close|>response<|sep|>
{%- if m.get('tool_calls') -%}<|open|>tools<|sep|>
{%- for tc in m['tool_calls'] -%}<|open|>call tool="{{ q(tc['function']['name']) }}" index="{{ loop.index }}"<|sep|>
{%- for k, v in tc['function']['arguments'] | items -%}
{%- if v is none -%}{%- set t = 'null' -%}{%- elif v is boolean -%}{%- set t = 'boolean' -%}{%- elif v is number -%}{%- set t = 'number' -%}{%- elif v is string -%}{%- set t = 'string' -%}{%- elif v is mapping -%}{%- set t = 'object' -%}{%- else -%}{%- set t = 'array' -%}{%- endif -%}
<|open|>argument key="{{ q(k) }}" type="{{ t }}"<|sep|>{{ v if v is string else v | tojson }}<|close|>argument<|sep|>
{%- endfor -%}<|close|>call<|sep|>
{%- endfor -%}<|close|>tools<|sep|>
{%- endif -%}<|close|>message<|sep|><|end_of_msg|>
{%- set ns.calls = m.get('tool_calls') or [] -%}{%- set ns.n = 0 -%}
{%- elif m['role'] == 'tool' -%}
{%- set ns.n = ns.n + 1 -%}
{%- set nm = namespace(name='') -%}
{%- for tc in ns.calls -%}{%- if tc.get('id') == m.get('tool_call_id') -%}{%- set nm.name = tc['function']['name'] -%}{%- endif -%}{%- endfor -%}
<|open|>message role="tool" tool="{{ q(nm.name) }}" index="{{ ns.n }}"<|sep|>{{ m['content'] }}<|close|>message<|sep|><|end_of_msg|>
{%- else -%}
<|open|>message role="{{ q(m['role']) }}"<|sep|>{{ m['content'] }}<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|open|>message role="assistant"<|sep|>{%- if thinking -%}<|open|>think<|sep|>{%- else -%}<|open|>response<|sep|>{%- endif -%}{%- endif -%}"#;

/// What a render may spend, in the template engine's instructions (a loop's turn is a few): a conversation of thousands of messages takes millions, and a template that loops over `range` inside `range`, as a
/// repository's file could, runs out of it and is refused where it would hold the engine's thread for hours.
const TEMPLATE_FUEL: u64 = 50_000_000;

impl Chat {
    pub fn from_template(src: &str) -> Result<Chat> {
        Chat::with_clock(src, Arc::new(Civil::now))
    }

    /// `from_template` with the clock `strftime_now` reads (a fixed one, for a test).
    pub fn with_clock(src: &str, clock: Arc<dyn Fn() -> Civil + Send + Sync>) -> Result<Chat> {
        let mut env = Environment::new();
        env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| Error(e.to_string()))?);
        env.set_fuel(Some(TEMPLATE_FUEL));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // Python's `iterable` test: none is not one (minijinja iterates none as an empty sequence), and a template may ask `tools is iterable and tools | length > 0` of its `tools = none`
        env.add_test("iterable", |v: Value| !v.is_none() && v.try_iter().is_ok());
        env.add_filter(HELD, held);
        env.add_function("raise_exception", |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", move |fmt: String| -> std::result::Result<String, minijinja::Error> {
            strftime(&fmt, &clock()).map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))
        });
        // transformers' own `tojson` (not Jinja's, which writes no spaces and escapes < > & '): json.dumps with ensure_ascii off (GLM-5.3-Flash's template says so) unless asked on,
        // and the indent asked for
        env.add_filter("tojson", |v: Value, kwargs: Kwargs| -> std::result::Result<Value, minijinja::Error> {
            let indent: Option<usize> = kwargs.get("indent")?;
            let ascii: Option<bool> = kwargs.get("ensure_ascii")?;
            let sort: Option<bool> = kwargs.get("sort_keys")?;
            // (separators=(item, key): Kimi-K3's tools declaration is compact, (",", ":"))
            let seps: Option<Value> = kwargs.get("separators")?;
            kwargs.assert_all_used()?;
            // (a template is a model's file, not the operator's: an indent of millions is gigabytes of spaces at the first nested value)
            if indent.is_some_and(|n| n > TOJSON_MAX_INDENT) {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, format!("tojson: indent is at most {TOJSON_MAX_INDENT}")));
            }
            let seps = match seps {
                Some(p) => {
                    let parts: Vec<String> = p.try_iter()?.map(|x| x.as_str().unwrap_or("").to_string()).collect();
                    match parts.as_slice() {
                        [a, b] => Some((a.clone(), b.clone())),
                        _ => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson: separators is (item, key)")),
                    }
                }
                None => None,
            };
            let mut s = String::new();
            py_json_with(&v, &JsonForm { indent, seps, sort: sort.unwrap_or(false) }, 0, &mut s)?;
            if ascii == Some(true) {
                // (json.dumps's \uXXXX for every character past ASCII, a pair of them past the BMP)
                s = s
                    .chars()
                    .map(|c| if c.is_ascii() { c.to_string() } else { c.encode_utf16(&mut [0; 2]).iter().map(|u| format!("\\u{u:04x}")).collect() })
                    .collect();
            }
            Ok(Value::from(s))
        });
        env.add_template_owned("chat", held_apart(&generation_plain(src))).map_err(|e| Error(format!("the chat template: {e}")))?;
        Ok(Chat {
            env,
            src: src.to_string(),
            tokens: Vec::new(),
            origin: "model",
            row: std::sync::OnceLock::new(),
            typed: std::sync::OnceLock::new(),
            later: std::sync::OnceLock::new(),
            image: std::sync::OnceLock::new(),
            image_renders: std::sync::OnceLock::new(),
            audio: std::sync::OnceLock::new(),
            ends: std::sync::OnceLock::new(),
            efforts: std::sync::OnceLock::new(),
        })
    }

    /// The operator's template, read from `file` at the start (`--chat-template FILE`): it stands in the place of the model's own, or gives a model that has none
    /// its template. `dir`: the model's directory, for the special tokens its tokenizer names. A file that does not parse is an error that names its line; so is one
    /// that does not render a conversation of one user message, the least a server is asked.
    pub fn from_file(file: &Path, dir: Option<&Path>) -> Result<Chat> {
        let src = std::fs::read_to_string(file).map_err(|e| Error(format!("--chat-template {}: {e}", file.display())))?;
        let at = |line: Option<usize>, what: &str| {
            Error(format!("--chat-template {}: {}{what}", file.display(), line.map_or(String::new(), |l| format!("line {l}: "))))
        };
        // (parsed apart first, for the error's line: `from_template` gives the same template its functions and filters)
        let mut probe = Environment::new();
        probe.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| Error(e.to_string()))?);
        if let Err(e) = probe.add_template_owned("chat", generation_plain(&src)) {
            return Err(at(e.line(), &format!("the template does not parse: {}", e.detail().map_or_else(|| e.kind().to_string(), str::to_string))));
        }
        let tokens = dir
            .and_then(|d| std::fs::read_to_string(d.join("tokenizer_config.json")).ok())
            .and_then(|t| json::parse(&t).ok())
            .map_or_else(Vec::new, |cfg| tokens_of(&cfg));
        let chat = Chat { origin: "operator", ..Chat::from_template(&src)?.with_tokens(tokens) };
        let one = Json::Array(vec![Json::Object(vec![("role".to_string(), Json::from("user")), ("content".to_string(), Json::from("hi"))])]);
        if let Err(e) = chat.try_render(&one, &Options::new(true)) {
            let why = e.detail().map_or_else(|| e.kind().to_string(), str::to_string);
            return Err(at(e.line(), &format!("the template does not render a conversation of one user message: {why}")));
        }
        Ok(chat)
    }

    /// The template a model is served with: the operator's file where one is given (`from_file`), else the model's own (`load_or`).
    pub fn serving(dir: &Path, fallback: Option<&str>, file: Option<&Path>) -> Result<Option<Chat>> {
        match file {
            Some(f) => Chat::from_file(f, Some(dir)).map(Some),
            None => Chat::load_or(dir, fallback),
        }
    }

    /// The template's own text.
    pub fn source(&self) -> &str {
        &self.src
    }

    /// Whose the template is: `model` (the model's own files give it), `builtin` (Glyd's, for a release whose files give none) or `operator` (a file given at
    /// the start: `from_file`).
    pub fn origin(&self) -> &'static str {
        self.origin
    }

    /// The special tokens the template may name (`bos_token` ...), as the tokenizer's configuration sets them.
    pub fn tokens(&self) -> &[(&'static str, String)] {
        &self.tokens
    }

    /// Whether the template's text says `word` (a variable it reads: `tools`, `enable_thinking`).
    pub fn mentions(&self, word: &str) -> bool {
        self.src.contains(word)
    }

    /// The row of the table of tool-call and reasoning parsers that reads the model's replies (`tools::Row::of`), made the first time it is asked for.
    pub fn row(&self) -> &crate::tools::Row {
        &self.row.get_or_init(|| crate::tools::Row::of(self)).0
    }

    /// Why a request with tools is refused for this template (it writes no call the server can read: `tools::Row::of`), None where its calls are read.
    pub fn tools_refused(&self) -> Option<&str> {
        self.row.get_or_init(|| crate::tools::Row::of(self)).1.as_deref()
    }

    /// What the template is given for each reasoning effort a request may name (`server::EFFORTS`) that the template refuses, where it takes some and refuses
    /// others (Qwen4's takes xhigh, high and low, and raises on any other): found once, as llama.cpp's server finds a template's levels, by rendering a user's
    /// message with thinking on and each effort. `none` and `minimal` are thinking off with no effort given (llama.cpp's reading of `none`; Glyd's Responses
    /// read `minimal` as `none`), where the template turns thinking off by `enable_thinking`; any other effort is the nearest the template takes in the order
    /// none, minimal, low, medium, high, xhigh, max, the higher of two as near (a client asking for `medium` is given no less). Empty for a template that takes
    /// every effort, ignores them, or renders none of them. The operator's `--reasoning-effort-map` goes over it effort by effort.
    pub fn effort_table(&self) -> &[(String, Json)] {
        self.efforts.get_or_init(|| {
            use crate::server::EFFORTS;
            if !self.mentions("reasoning_effort") {
                return Vec::new();
            }
            let one = Json::Array(vec![Json::Object(vec![("role".to_string(), Json::from("user")), ("content".to_string(), Json::from("User message"))])]);
            let takes = |e: &str| {
                let kwargs = vec![("enable_thinking".to_string(), Json::Bool(true)), ("reasoning_effort".to_string(), Json::from(e))];
                self.try_render(&one, &Options { kwargs, ..Options::new(true) }).is_ok()
            };
            let taken: Vec<bool> = EFFORTS.iter().map(|e| takes(e)).collect();
            if taken.iter().all(|&t| t) || !taken.iter().any(|&t| t) {
                return Vec::new();
            }
            let off = self.mentions("enable_thinking");
            let mut out = Vec::new();
            for (i, e) in EFFORTS.iter().enumerate().filter(|(i, _)| !taken[*i]) {
                if off && matches!(*e, "none" | "minimal") {
                    out.push((e.to_string(), Json::Object(vec![("enable_thinking".to_string(), Json::Bool(false))])));
                    continue;
                }
                // (the nearest effort it takes, the higher where two are as near; none and minimal are not efforts to think at)
                let near = (2..EFFORTS.len()).filter(|&j| taken[j]).min_by_key(|&j| (j.abs_diff(i), std::cmp::Reverse(j)));
                if let Some(j) = near {
                    out.push((e.to_string(), Json::from(EFFORTS[j])));
                }
            }
            out
        })
    }

    /// The names of the arguments that say whether and how hard the model thinks: the two of the API, and what the template's own table (`effort_table`) and the operator's `map` give for an effort.
    pub fn thinking_names(&self, map: &[(String, Json)]) -> Vec<String> {
        let mut names = vec!["enable_thinking".to_string(), "reasoning_effort".to_string()];
        for (k, _) in self.effort_table().iter().chain(map).filter_map(|(_, v)| v.as_object()).flatten() {
            if !names.iter().any(|n| n == k) {
                names.push(k.to_string());
            }
        }
        names
    }

    /// Whether the template writes Kimi-K3's tag format (its replies are read through `xtml::Xtml`).
    pub fn is_xtml(&self) -> bool {
        self.mentions("<|open|>message")
    }

    /// Whether the template writes Gemma 4's markup (its replies are read through the turn reader of `tools::Turns::gemma`): the thought channel and the tool call's own marks.
    pub fn is_gemma(&self) -> bool {
        self.mentions("<|tool_call>call:") && self.mentions("<|channel>")
    }

    /// Whether the template writes Muse's ATEM protocol (its replies are read through the turn reader of `tools::Turns::muse`): messages to a recipient, tool calls as `<atem:function_calls>` blocks.
    pub fn is_muse(&self) -> bool {
        self.mentions("<atem:function_calls>") && self.mentions("<|message|>")
    }

    /// Whether the template writes Inkling's blocks (its replies are read through the turn reader of `tools::Turns::inkling`): the model's turns under `<|message_model|>`, each
    /// block a content mark and `<|end_message|>`, its calls `<|content_invoke_tool_json|>` blocks.
    pub fn is_inkling(&self) -> bool {
        self.mentions("<|message_model|>") && self.mentions("<|content_invoke_tool_json|>") && self.mentions("<|end_message|>")
    }

    /// Whether the template writes Beam's channels (its replies are read through the turn reader of `tools::Turns::beam`): the analysis and final channels,
    /// and its calls as messages to a tool in the XML of `<|constrain|>xml`.
    pub fn is_beam(&self) -> bool {
        self.mentions("<|channel|>analysis<|message|>") && self.mentions("<|channel|>final<|message|>") && self.mentions("<|constrain|>xml")
    }

    /// Whether the template writes AliceAI's marks (its replies are read through the turn reader of `tools::Turns::alice`): `[COT_START]` ... `[COT_END]`
    /// around its thinking, `[TOOL_CALL_START]` before each call.
    pub fn is_alice(&self) -> bool {
        self.mentions("[TOOL_CALL_START]") && self.mentions("[COT_START]") && self.mentions("[COT_END]")
    }

    /// The special tokens (`bos_token` ...) the template may name.
    pub fn with_tokens(mut self, tokens: Vec<(&'static str, String)>) -> Chat {
        self.tokens = tokens;
        self
    }

    /// The template of the model's directory: tokenizer_config.json's `chat_template` (a string) or chat_template.jinja, with the tokenizer's special tokens; None where it has none.
    pub fn load(dir: &Path) -> Result<Option<Chat>> {
        Chat::load_or(dir, None)
    }

    /// `load`, with `fallback` where the directory has no template (a release that gives its chat format as code: DeepSeek-V4's, `DSV4_CHAT`). A release
    /// that gives its chat format as code and keeps a Jinja template beside it for other engines (`COMPAT_TEMPLATE`: Qwen4's) is read by that template. One
    /// that gives none is read by Glyd's for its model type (`of_a_type`); a template of such a type that leaves the start token out (Unlimited OCR's
    /// first release's) is read behind it, as the family's processor puts it before every prompt.
    pub fn load_or(dir: &Path, fallback: Option<&str>) -> Result<Option<Chat>> {
        let p = dir.join("tokenizer_config.json");
        let cfg = match std::fs::read_to_string(&p) {
            Ok(text) => Some(json::parse(&text).map_err(|e| Error(format!("{}: {e}", p.display())))?),
            Err(_) => None,
        };
        let own = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(t) => Some(t),
            Err(_) => cfg.as_ref().and_then(|v| v.get("chat_template")).and_then(Json::as_str).map(str::to_string),
        };
        let own = own.or_else(|| std::fs::read_to_string(dir.join(COMPAT_TEMPLATE)).ok());
        let own = own.map(|t| if t.contains("bos_token") || of_a_type(dir).is_none() { t } else { ["{{- bos_token -}}", &t].concat() });
        let origin = if own.is_some() { "model" } else { "builtin" };
        let Some(template) = own.or_else(|| fallback.or_else(|| of_a_type(dir)).map(str::to_string)) else { return Ok(None) };
        let tokens = cfg.as_ref().map_or_else(Vec::new, tokens_of);
        Chat::from_template(&template).map(|c| Some(Chat { origin, ..c.with_tokens(tokens) }))
    }

    /// The conversation as text. `thinking`: Some(false) for a template that has `enable_thinking` (Qwen3's) to close its thinking at once.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool, thinking: Option<bool>) -> Result<String> {
        self.render_with(messages, &Options::new(add_generation_prompt).thinking(thinking))
    }

    pub fn render_with(&self, messages: &[Message], o: &Options) -> Result<String> {
        self.render_json(&messages_json(messages), o)
    }

    /// The conversation given as the JSON messages of an API request (a message may carry `tool_calls`, a `tool_call_id` ...): what the template reads of them it reads as transformers' does.
    pub fn render_json(&self, messages: &Json, o: &Options) -> Result<String> {
        self.try_render(messages, o).map_err(|e| Error(format!("the chat template: {e}")))
    }

    /// The conversation with its last message left open for the model to go on with (vLLM's `continue_final_message`, as transformers renders it): a mark is put
    /// after the message's text (its last text part), the conversation is rendered without a generation prompt, and the text is cut where the mark is, so what
    /// the template writes after the message (the end of its turn) is not there. A template that strips the text's end has the mark's space stripped too: the
    /// text is then cut at the mark and its own end stripped. Err, in words, where the last message has no text or the template does not write it whole.
    pub fn render_continuing(&self, messages: &Json, o: &Options) -> Result<String> {
        const TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";
        let mut m = messages.clone();
        let last = match &mut m {
            Json::Array(l) => l.last_mut(),
            _ => None,
        };
        let Some(Json::Object(last)) = last else { return Err(Error("continue_final_message is set but the conversation is empty!".into())) };
        let content = last.iter_mut().find(|(k, _)| k == "content").map(|(_, c)| c);
        let text = match content {
            Some(Json::String(t)) => t,
            // (a list of parts: its last text part)
            Some(Json::Array(parts)) => match parts.iter_mut().rev().find_map(|p| match p {
                Json::Object(f) => f.iter_mut().find(|(k, _)| k == "text").and_then(|(_, t)| match t {
                    Json::String(t) => Some(t),
                    _ => None,
                }),
                _ => None,
            }) {
                Some(t) => t,
                None => return Err(Error("continue_final_message is set but we could not find any text to continue in the final message!".into())),
            },
            _ => return Err(Error("continue_final_message is set but the final message has no \"content\" to continue!".into())),
        };
        let said = text.trim().to_string();
        text.push_str(TAG);
        let o = Options { add_generation_prompt: false, ..o.clone() };
        let rendered = self.render_json(&m, &o)?;
        let Some(at) = rendered.rfind(TAG.trim()).filter(|_| rendered.contains(&said)) else {
            return Err(Error(
                "continue_final_message is set but the final message does not appear in the chat after applying the chat template: the template \
                 deletes portions of the final message"
                    .into(),
            ));
        };
        Ok(if rendered[at..].starts_with(TAG) { rendered[..at].to_string() } else { rendered[..at].trim_end().to_string() })
    }

    /// `render_json` with the template engine's own error (its line, for the check of an operator's file).
    fn try_render(&self, messages: &Json, o: &Options) -> std::result::Result<String, minijinja::Error> {
        let mut ctx: BTreeMap<String, Value> = BTreeMap::new();
        for (k, v) in &self.tokens {
            ctx.insert((*k).to_string(), Value::from(v.as_str()));
        }
        ctx.insert("messages".to_string(), to_value(messages));
        ctx.insert("tools".to_string(), o.tools.as_ref().map_or_else(|| Value::from(()), |t| to_value(&Json::Array(t.clone()))));
        ctx.insert("documents".to_string(), Value::from(()));
        ctx.insert("add_generation_prompt".to_string(), Value::from(o.add_generation_prompt));
        for (k, v) in &o.kwargs {
            ctx.insert(k.clone(), to_value(v));
        }
        self.env.get_template("chat")?.render(Value::from(ctx))
    }
}

// ---- a row of the table of tool-call and reasoning parsers, derived from the template (#559) ----

/// The probe the template is rendered with: a function's name, a text parameter and its value, an integer parameter and its value, a thinking.
const PROBE_FN: &str = "glyd_probe_fn";
const PROBE_TEXT: (&str, &str) = ("glyd_probe_text", "glyd_probe_value");
const PROBE_COUNT: (&str, i64) = ("glyd_probe_count", 7311);
const PROBE_THOUGHT: &str = "glyd_probe_thought";

/// The most text a call of the probe may be in a template's render: a template that writes more is not read.
const PROBE_MAX: usize = 1 << 16;

/// Where a mark may begin or end: the text before `i` ends one (white space, or a closing `>`, `]`, `}`), or the text at `i` begins one (`<`, `[`).
fn at_edge(t: &str, i: usize) -> bool {
    i == 0 || i >= t.len() || t[..i].ends_with(|c: char| c.is_whitespace() || ">]}".contains(c)) || t[i..].starts_with(['<', '['])
}

/// The text of `with` that `without` does not have: between their longest common start and end, both moved out to where a mark may begin or end.
fn difference<'a>(with: &'a str, without: &str) -> &'a str {
    let mut a = with.bytes().zip(without.bytes()).take_while(|(x, y)| x == y).count();
    while a > 0 && !(with.is_char_boundary(a) && at_edge(with, a)) {
        a -= 1;
    }
    let most = with.len().min(without.len()) - a;
    let mut b = with.len() - with.bytes().rev().zip(without.bytes().rev()).take(most).take_while(|(x, y)| x == y).count();
    while b < with.len() && !(with.is_char_boundary(b) && at_edge(with, b)) {
        b += 1;
    }
    &with[a..b.max(a)]
}

/// Where the text `part`, a slice of `t`, begins in `t`.
fn at_of(t: &str, part: &str) -> usize {
    part.as_ptr() as usize - t.as_ptr() as usize
}

/// The longest end `a` and `b` share, from where a mark may begin: at its last `<` or `[`, else after its last white space.
fn shared_mark(a: &str, b: &str) -> String {
    let mut k = a.len() - a.bytes().rev().zip(b.bytes().rev()).take_while(|(x, y)| x == y).count();
    while !a.is_char_boundary(k) {
        k += 1;
    }
    let end = &a[k..];
    match (end.rfind(['<', '[']), end.rfind(char::is_whitespace)) {
        (Some(i), _) => end[i..].to_string(),
        (None, Some(i)) => end[i + end[i..].chars().next().map_or(1, char::len_utf8)..].to_string(),
        (None, None) => end.to_string(),
    }
}

/// The marks of a text: split at white space between marks (after a `>`, `]` or `}`, or before a `<` or `[`), not at white space within one (`<｜DSML｜invoke name="`).
fn marks(t: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    let b = t.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            let j = i + b[i..].iter().take_while(|c| c.is_ascii_whitespace()).count();
            let split = start.is_none() || (i > 0 && b"]>}".contains(&b[i - 1])) || (j < b.len() && b"<[".contains(&b[j]));
            if split {
                if let Some(s) = start.take() {
                    out.push(&t[s..i]);
                }
            }
            i = j;
            continue;
        }
        start.get_or_insert(i);
        i += 1;
    }
    if let Some(s) = start {
        out.push(&t[s..]);
    }
    out
}

/// Two texts' common start and end, each up to where a word does not run on (`attr="` and `">` of `attr="true">` and `attr="false">`), and what is between in each.
fn flag_of(a: &str, b: &str) -> Option<(String, String, String, String)> {
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut p = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    while p > 0 && word(a.as_bytes()[p - 1]) {
        p -= 1;
    }
    let mut q = a.bytes().rev().zip(b.bytes().rev()).take_while(|(x, y)| x == y).count().min(a.len() - p).min(b.len() - p);
    while q > 0 && word(a.as_bytes()[a.len() - q]) {
        q -= 1;
    }
    if ![a.is_char_boundary(p), a.is_char_boundary(a.len() - q), b.is_char_boundary(p), b.is_char_boundary(b.len() - q)].iter().all(|&x| x) {
        return None;
    }
    let (ma, mb) = (&a[p..a.len() - q], &b[p..b.len() - q]);
    (!ma.is_empty() && !mb.is_empty()).then(|| (a[..p].to_string(), a[a.len() - q..].to_string(), ma.to_string(), mb.to_string()))
}

/// The JSON object that holds `name` as a value in `t`: where it begins and ends, the key of the name, and the key of the object of the arguments (which holds `key`).
fn json_call(t: &str, name: &str, key: &str) -> Option<(usize, usize, String, String)> {
    let at = t.find(&format!("\"{name}\""))?;
    // (the nearest few openings before the name: a call's object is one of them, and a text of nothing but openings is not read for long)
    for start in t[..at].rmatch_indices('{').map(|(i, _)| i).take(8) {
        let (mut depth, mut in_str, mut esc) = (0i32, false, false);
        for (j, c) in t[start..].char_indices() {
            match c {
                _ if esc => esc = false,
                '\\' if in_str => esc = true,
                '"' => in_str = !in_str,
                '{' | '[' if !in_str => depth += 1,
                '}' | ']' if !in_str => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                let end = start + j + 1;
                if let Ok(Json::Object(pairs)) = json::parse(&t[start..end]) {
                    let name_key = pairs.iter().find(|(_, v)| v.as_str() == Some(name)).map(|(k, _)| k.clone());
                    let args_key = pairs.iter().find(|(_, v)| v.get(key).is_some()).map(|(k, _)| k.clone());
                    if let (Some(n), Some(a)) = (name_key, args_key) {
                        return Some((start, end, n, a));
                    }
                }
                break;
            }
        }
    }
    None
}

/// Whether `t` has `name` and, after it, a JSON object that holds `key` itself: the arguments with no object of the call around them.
fn bare_arguments(t: &str, name: &str, key: &str) -> bool {
    let Some(after) = t.find(name).map(|i| &t[i + name.len()..]) else { return false };
    let Some(object) = after.find('{').map(|i| &after[i..]) else { return false };
    let mut closes = object.match_indices('}').take(8).map(|(i, _)| i);
    closes.any(|end| matches!(json::parse(&object[..=end]), Ok(o @ Json::Object(_)) if o.get(key).is_some()))
}

/// The angle marks of `t` (`<...>`, no `<` or new line inside), each with where it begins and ends.
fn angle_marks(t: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(a) = t[from..].find('<').map(|i| from + i) {
        let Some(len) = t[a + 1..].find(['<', '>', '\n']).filter(|&j| t.as_bytes()[a + 1 + j] == b'>') else {
            from = a + 1;
            continue;
        };
        out.push((a, a + len + 2));
        from = a + len + 2;
    }
    out
}

/// The name a mark opens or closes, its attributes and its `/` and `|` left out (`<tools>` and `</tools>`, `<|tool>` and `<tool|>`, `<tool_output name="f">`
/// and `</tool_output>` name the same).
fn mark_name(m: &str) -> String {
    let inner = m.trim_start_matches('<').trim_end_matches('>');
    inner.split_whitespace().next().unwrap_or("").chars().filter(|c| *c != '/' && *c != '|').collect()
}

/// The marks a template writes around `first` ... `last` (two places in `t`, `last` at or after `first`), looked for within `from..to`: the nearest pair that
/// opens before and closes after under one name (`mark_name`) and are not the same mark (a quote's, Gemma 4's `<|"|>`); else the nearest marks on each side that
/// are not the same mark (where `nearest`). None where a side has no mark.
fn marks_around(t: &str, (from, to): (usize, usize), first: usize, last: usize, nearest: bool) -> Option<(String, String)> {
    let all = angle_marks(&t[from..to]);
    let before: Vec<&str> = all.iter().rev().filter(|m| from + m.1 <= first).map(|m| &t[from + m.0..from + m.1]).collect();
    let after: Vec<&str> = all.iter().filter(|m| from + m.0 >= last).map(|m| &t[from + m.0..from + m.1]).collect();
    for open in &before {
        let name = mark_name(open);
        if let Some(close) = after.iter().find(|c| !name.is_empty() && mark_name(c) == name && c != &open) {
            return Some((open.to_string(), close.to_string()));
        }
    }
    if !nearest {
        return None;
    }
    before.iter().zip(&after).find(|(o, c)| o != c).map(|(o, c)| (o.to_string(), c.to_string()))
}

/// Where `d`, a slice of `with` (`difference`), lies in it, widened to take in a mark that touches either end of it.
fn span_of(with: &str, d: &str) -> (usize, usize) {
    let a = d.as_ptr() as usize - with.as_ptr() as usize;
    let b = a + d.len();
    let a = if with[..a].ends_with('>') { with[..a].rfind('<').unwrap_or(a) } else { a };
    let b = if with[b..].starts_with('<') { with[b..].find('>').map_or(b, |j| b + j + 1) } else { b };
    (a, b)
}

/// The probe's answer of a tool.
const PROBE_RESULT: &str = "glyd_probe_result";

impl Chat {
    /// The marks the template writes around a tool's answer, as llama.cpp finds a template's markup: the conversation of a call is rendered with the tool's
    /// answer after it and without, and the marks are those around the answer in the difference (`marks_around`; a tool's name in a mark is `{name}`). None
    /// where the template writes no answer of a tool, or no mark around it.
    pub fn derive_tool_result(&self) -> Option<(String, String)> {
        let call = format!(r#"{{"id":"call_1","type":"function","function":{{"name":"{PROBE_FN}","arguments":{{"{}":"{}"}}}}}}"#, PROBE_TEXT.0, PROBE_TEXT.1);
        let turns = |answer: bool| {
            let tool = format!(r#",{{"role":"tool","tool_call_id":"call_1","name":"{PROBE_FN}","content":"{PROBE_RESULT}"}}"#);
            json::parse(&format!(
                r#"[{{"role":"user","content":"glyd_probe_question"}},{{"role":"assistant","content":"","tool_calls":[{call}]}}{}]"#,
                if answer { tool.as_str() } else { "" }
            ))
            .ok()
        };
        let o = Options { tools: Some(vec![self.probe_tool().ok()?]), ..Options::new(false) };
        let with = self.render_json(&turns(true)?, &o).ok()?;
        let without = self.render_json(&turns(false)?, &o).ok()?;
        let d = difference(&with, &without);
        let i = with.find(PROBE_RESULT).filter(|_| d.contains(PROBE_RESULT) && d.len() <= PROBE_MAX)?;
        // (a mark that names the tool, Muse's `<tool_output name="...">`, with `{name}` for the name)
        let (open, close) = marks_around(&with, span_of(&with, d), i, i + PROBE_RESULT.len(), true)?;
        Some((open.replace(PROBE_FN, "{name}"), close.replace(PROBE_FN, "{name}")))
    }

    /// The marks the template writes around a tool of the list of tools: a user's question rendered with the probe's tool and without tools, and the pair of
    /// marks of one name around the tool's definition (from its name to the last of its probe words) in the difference (`marks_around`), else the fence of a
    /// block of JSON. None where the template writes no list of tools, or no such marks around one.
    pub fn derive_tool_list(&self) -> Option<(String, String)> {
        let question = json::parse(r#"[{"role":"user","content":"glyd_probe_question"}]"#).ok()?;
        let with = self.render_json(&question, &Options { tools: Some(vec![self.probe_tool().ok()?]), ..Options::new(false) }).ok()?;
        let without = self.render_json(&question, &Options::new(false)).ok()?;
        let d = difference(&with, &without);
        let (a, b) = span_of(&with, d);
        let mut first = a + with[a..b].find(PROBE_FN)?;
        let mut last = [PROBE_FN, "A probe.", PROBE_TEXT.0, PROBE_COUNT.0].iter().filter_map(|w| with[a..b].rfind(w).map(|i| a + i + w.len())).max()?;
        // (a pair that holds the tool's name alone is a field of its definition, Nemotron 3's `<name>`: the pair around it is looked for)
        for _ in 0..4 {
            let Some((open, close)) = marks_around(&with, (a, b), first, last, false) else { break };
            if !(with[..first].ends_with(&open) && with[last..].starts_with(&close)) {
                return Some((open, close));
            }
            (first, last) = (first - open.len(), last + close.len());
        }
        // (a list written as a fenced block of JSON, Kimi-K3's: the fence's marks)
        let fence = with[a..first].rfind("```").map(|i| a + i)?;
        let close = with[last..b].find("```")?;
        let open = with[fence..first].split_whitespace().next()?;
        (close > 0).then(|| (open.to_string(), "```".to_string()))
    }

    /// The marks a reply with tools ends at where the model writes them in its answer: the openings the template writes before a tool's answer and before the
    /// list of tools (`derive_tool_result`, `derive_tool_list`; one that names the tool, up to the name), each where it is one of a pair of one name (`<tool_response>`
    /// and `</tool_response>`, not the nearest marks of a turn or a fence) and the template writes it nowhere from the user's question to the next question (the
    /// probe's assistant turn with its thinking, a call and an answer: Gemma 4 writes its `<|tool_response>` there to hand its calls back, Kimi-K3 its `<|sep|>`
    /// everywhere). A model that writes one is writing what its caller gives it (a tool's answer) or what its prompt holds (the tools): the reply is the model's up
    /// to it, its calls read (`choice::Cfg::ends`). Found once; none where the template takes no tools.
    pub fn reply_ends(&self) -> &[String] {
        self.ends.get_or_init(|| {
            if !self.mentions("tools") {
                return Vec::new();
            }
            let Ok(t) = self.probe(&[PROBE_TEXT.1], Some(PROBE_THOUGHT), "glyd_probe_answer", true) else { return Vec::new() };
            let (Some(a), Some(b)) = (t.find("glyd_probe_question"), t.rfind("glyd_probe_next")) else { return Vec::new() };
            let turn = &t[a..b.max(a)];
            [self.derive_tool_result(), self.derive_tool_list()]
                .into_iter()
                .flatten()
                .filter(|(open, close)| open.starts_with('<') && !mark_name(open).is_empty() && mark_name(open) == mark_name(close))
                .map(|(open, _)| open.split("{name}").next().unwrap_or_default().to_string())
                .filter(|open| open.len() > 2 && !turn.contains(open.as_str()))
                .collect()
        })
    }

    /// The tool of the probe: a function of a text and an integer parameter.
    fn probe_tool(&self) -> std::result::Result<Json, String> {
        json::parse(&format!(
            r#"{{"type":"function","function":{{"name":"{PROBE_FN}","description":"A probe.","parameters":{{"type":"object","properties":{{"{}":{{"type":"string"}},"{}":{{"type":"integer"}}}},"required":["{}"]}}}}}}"#,
            PROBE_TEXT.0, PROBE_COUNT.0, PROBE_TEXT.0
        ))
        .map_err(|e| e.to_string())
    }

    /// The probe conversation: the user's question, the assistant's turn (its calls of the probe function, each with its two parameters, the first's text in `calls`; its
    /// thinking; its answer), and, where `next`, the user's next question.
    fn probe(&self, calls: &[&str], thought: Option<&str>, answer: &str, next: bool) -> std::result::Result<String, String> {
        let call = |i: usize, text: &str| {
            format!(
                r#"{{"id":"call_{i}","type":"function","function":{{"name":"{PROBE_FN}","arguments":{{"{}":"{text}","{}":{}}}}}}}"#,
                PROBE_TEXT.0, PROBE_COUNT.0, PROBE_COUNT.1
            )
        };
        let list: Vec<String> = calls.iter().enumerate().map(|(i, t)| call(i + 1, t)).collect();
        let mut msgs = vec![r#"{"role":"user","content":"glyd_probe_question"}"#.to_string()];
        let reasoning = thought.map_or(String::new(), |t| format!(r#","reasoning":"{t}","reasoning_content":"{t}""#));
        let tool_calls = if list.is_empty() { String::new() } else { format!(r#","tool_calls":[{}]"#, list.join(",")) };
        msgs.push(format!(r#"{{"role":"assistant","content":"{answer}"{reasoning}{tool_calls}}}"#));
        // (a turn of the user's after it, the same with a call and without, so that the renders differ in the assistant's turn alone)
        if next {
            msgs.push(r#"{"role":"user","content":"glyd_probe_next"}"#.to_string());
        }
        let messages = json::parse(&format!("[{}]", msgs.join(","))).map_err(|e| e.to_string())?;
        let o = Options { tools: Some(vec![self.probe_tool()?]), ..Options::new(false) };
        self.render_json(&messages, &o).map_err(|e| e.to_string())
    }

    /// Whether the template reads the content of a system, a user's and an assistant's message as a list of typed parts (`[{"type": "text", "text":
    /// ...}]`), each role by a render of a probe conversation with that role's content given so: the probe's text is written and the list itself is
    /// not (a template that reads a string alone writes the list as Jinja prints one). A message the client gave as parts of text reaches such a
    /// template as parts (`server::messages_for`), as transformers' `apply_chat_template` hands a template the content in the form it was given: Gemma
    /// 4's writes a space after each part of a system message and none after a string, and a user's parts with nothing between them.
    pub fn typed_roles(&self) -> [bool; 3] {
        *self.typed.get_or_init(|| {
            const PART: &str = r#"[{"type":"text","text":"glyd_probe_parts"}]"#;
            let reads = |messages: String| {
                let Ok(m) = json::parse(&messages) else { return false };
                self.render_json(&m, &Options::new(false)).is_ok_and(|t| t.contains("glyd_probe_parts") && !t.contains("\"type\"") && !t.contains("'type'"))
            };
            [
                reads(format!(r#"[{{"role":"system","content":{PART}}},{{"role":"user","content":"glyd_probe_question"}}]"#)),
                reads(format!(r#"[{{"role":"user","content":{PART}}}]"#)),
                reads(format!(
                    r#"[{{"role":"user","content":"glyd_probe_question"}},{{"role":"assistant","content":{PART}}},{{"role":"user","content":"glyd_probe_next"}}]"#
                )),
            ]
        })
    }

    /// Whether the template writes a system message that comes after a user's turn, or after a tool's result, where it stands: found by renders of a probe conversation with one, at the end and
    /// before the assistant's turn, behind a system prompt and with none. A template that refuses such a message, leaves it out, or writes it before what it follows has no place for it. (A
    /// conversation that the template does not write without it says nothing of it.)
    pub fn later_system(&self) -> bool {
        *self.later.get_or_init(|| {
            let says = |role: &str, word: &str| (format!(r#"{{"role":"{role}","content":"glyd_probe_{word}"}}"#), format!("glyd_probe_{word}"));
            let (first, asked, later, answer, next) =
                (says("system", "first"), says("user", "asked"), says("system", "later"), says("assistant", "answer"), says("user", "next"));
            let call = format!(
                r#"{{"role":"assistant","content":"","tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"{PROBE_FN}","arguments":{{"{}":"glyd_probe_call","{}":{}}}}}}}]}}"#,
                PROBE_TEXT.0, PROBE_COUNT.0, PROBE_COUNT.1
            );
            let call = (call, "glyd_probe_call".to_string());
            let result = (r#"{"role":"tool","tool_call_id":"call_1","content":"glyd_probe_result"}"#.to_string(), "glyd_probe_result".to_string());
            // (whether the template writes the conversation with each message's word once, in their order)
            let written = |list: &[&(String, String)], tools: bool| {
                let texts: Vec<&str> = list.iter().map(|m| m.0.as_str()).collect();
                let Ok(messages) = json::parse(&format!("[{}]", texts.join(","))) else { return false };
                let tools = if tools { self.probe_tool().ok().map(|t| vec![t]) } else { None };
                let Ok(text) = self.render_json(&messages, &Options { tools, ..Options::new(true) }) else { return false };
                let at: Vec<Option<usize>> = list.iter().map(|m| text.find(&m.1).filter(|_| text.matches(&m.1).count() == 1)).collect();
                at.iter().all(Option::is_some) && at.is_sorted()
            };
            let mut said = Vec::new();
            for (before, tools) in [(vec![&asked], false), (vec![&first, &asked], false), (vec![&asked, &call, &result], true)] {
                for after in [vec![], vec![&answer, &next]] {
                    if written(&[before.clone(), after.clone()].concat(), tools) {
                        said.push(written(&[before.clone(), vec![&later], after].concat(), tools));
                    }
                }
            }
            !said.is_empty() && said.iter().all(|w| *w)
        })
    }

    /// What the template writes for an image part (`{"type": "image"}`) of a user's message given as typed parts: the probe conversation rendered
    /// with a part of text alone and with an image part before it, and what the second has where the first has nothing, before the text. None where
    /// the template reads no typed parts of a user's, writes nothing for an image, or writes the two otherwise than alike around it. A message with
    /// an image reaches such a template as its parts where what it writes for an image is the served model's own place for one
    /// (`server::messages_for`): Granite Vision's writes the content of a string after eight spaces and a list's parts with none, so the two are
    /// different prompts by a token, and the release's processor gives it the list.
    pub fn image_part(&self) -> Option<String> {
        self.image.get_or_init(|| self.part_of("image")).clone()
    }

    /// Whether the template writes an image part as `place`, the served model's place for one: `image_part` is it, or, in a template that writes every part
    /// as a turn of its own (Inkling 2's), a message with an image part has `place` in it whole, and is with it taken out the message without the part.
    pub fn writes_image_as(&self, place: &str) -> bool {
        match self.image_part() {
            Some(p) => p == place,
            None => self.image_turn(place),
        }
    }

    /// `writes_image_as`, of a template that writes every part as a turn of its own.
    pub fn image_turn(&self, place: &str) -> bool {
        let renders = self.image_renders.get_or_init(|| if self.typed_roles()[1] { self.renders_of("image") } else { None });
        renders.as_ref().is_some_and(|(text, both)| {
            both.len() == text.len() + place.len()
                && both.match_indices(place).any(|(at, _)| text.get(..at) == Some(&both[..at]) && text.get(at..) == Some(&both[at + place.len()..]))
        })
    }

    /// What the template writes for an audio part (`{"type": "audio"}`) of a user's message given as typed parts, as `image_part` finds an image's
    /// (Muse Spark's writes `<|audio|>`). A message with a clip reaches such a template as its parts where that is the served model's own place for one.
    pub fn audio_part(&self) -> Option<String> {
        self.audio.get_or_init(|| self.part_of("audio")).clone()
    }

    /// What the template writes for a part of type `kind` of a user's message given as typed parts: the probe rendered with a part of text alone and
    /// with the part before it, what the second has where the first has nothing. None where it reads no typed parts or writes nothing for it.
    fn part_of(&self, kind: &str) -> Option<String> {
        if !self.typed_roles()[1] {
            return None;
        }
        let (text, both) = self.renders_of(kind)?;
        let (a, b) = (text.find("glyd_probe_parts")?, both.find("glyd_probe_parts")?);
        (b > a && both[..a] == text[..a] && both[b..] == text[a..] && !both[a..b].contains("\"type\"")).then(|| both[a..b].to_string())
    }

    /// A user's message of a part of text alone as the template writes it, and with a part of type `kind` before the text.
    fn renders_of(&self, kind: &str) -> Option<(String, String)> {
        let render = |parts: &str| {
            let m = json::parse(&format!(r#"[{{"role":"user","content":[{parts}{{"type":"text","text":"glyd_probe_parts"}}]}}]"#)).ok()?;
            self.render_json(&m, &Options::new(false)).ok()
        };
        Some((render("")?, render(&format!(r#"{{"type":"{kind}"}},"#))?))
    }

    /// What the template writes after an assistant's reply to end its turn (`<|im_end|>` and a new line; `<turn|>` and a new line): the probe
    /// conversation rendered with a reply and a turn of the user's after it, and what stands between the reply and that turn's start as the template
    /// writes a first user's turn. None where the reply is not found in the render, or nothing follows it. A model writes this when its reply is done,
    /// so its first token is one a chat ends at (`Tok::turn_ends`), whatever the config's end tokens are.
    pub fn turn_end(&self) -> Option<String> {
        let t = self.probe(&[], None, "glyd_probe_answer", true).ok()?;
        let after = &t[t.find("glyd_probe_answer")? + "glyd_probe_answer".len()..];
        let end = after.trim_start();
        (!end.is_empty() && !end.starts_with("glyd_probe")).then(|| end.to_string())
    }

    /// Whether the template writes `mark` inside an assistant's turn, before its reply: between the probe's thinking and its answer. Such a mark closes
    /// a part of a turn and not the turn (Kimi-K3's `<|close|>`, which closes the thinking and the response alike), so a reply does not end at it.
    /// False where the template writes no thinking of a turn.
    pub fn writes_within_turn(&self, mark: &str) -> bool {
        let Ok(t) = self.probe(&[], Some(PROBE_THOUGHT), "glyd_probe_answer", false) else { return false };
        match (t.find(PROBE_THOUGHT), t.find("glyd_probe_answer")) {
            (Some(a), Some(b)) if a + PROBE_THOUGHT.len() <= b => t[a + PROBE_THOUGHT.len()..b].contains(mark),
            _ => false,
        }
    }

    /// A row of the table of tool-call and reasoning parsers made from the template itself, as llama.cpp works out a template's markup: the template is rendered with a call in
    /// the assistant's turn and without it, and the difference is the call as the template writes it; the probe's name, keys and values in it set apart the call's marks and
    /// its shape (a JSON object; functions of parameters, their values typed by the tool's schema or by a flag that differs between a text and a number; keys and values), and a
    /// second call says whether a block holds one call or the reply's calls. The thinking's marks are those around the probe's thinking (else what the generation prompt ends
    /// with). The error, where nothing can be derived, says why in a sentence. The renders are the template's bounded ones (`TEMPLATE_FUEL`), and a call of more than
    /// `PROBE_MAX` bytes is not read.
    pub fn derive_row(&self) -> std::result::Result<crate::tools::Row, String> {
        use crate::tools::{Row, Shape, Tagged, Typing};
        let no = |why: &str| Err(format!("this model's chat template {why}, so its tool calls cannot be read: a request with tools cannot be served here"));
        let with = self.probe(&[PROBE_TEXT.1], None, "", true).map_err(|e| format!("this model's chat template does not render a tool call: {e}"))?;
        let without = self.probe(&[], None, "", true).map_err(|e| format!("this model's chat template does not render an assistant's turn: {e}"))?;
        let d = difference(&with, &without);
        if d.len() > PROBE_MAX {
            return no("writes a call longer than the server reads");
        }
        if !d.contains(PROBE_FN) {
            return no("writes no tool call in an assistant's turn");
        }
        let gap: String = d.chars().take_while(|c| c.is_whitespace()).collect();
        let reasoning = self.derive_reasoning();
        // (an empty thinking the template writes before a call where the turn has none, Nemotron 3's `<think></think>`: the reasoning split reads it, not the call)
        let t = &d[gap.len()..];
        let t = match &reasoning {
            Some((o, c)) => t.strip_prefix(o.as_str()).and_then(|r| r.trim_start().strip_prefix(c.as_str())).map_or(t, str::trim_start),
            None => t,
        };
        let row = |name: &str, call: Shape, sep: &str| Row {
            name: name.to_string(),
            derived: true,
            reasoning: reasoning.clone(),
            call,
            sep: sep.to_string(),
            gap: gap.clone(),
            turn: None,
            raw: None,
        };
        // (a JSON object of the name and the arguments, between marks; compact where the template writes no space after the name's key)
        if let Some((start, end, name, args)) = json_call(t, PROBE_FN, PROBE_TEXT.0) {
            let compact = t[start..end].contains(&format!("\"{name}\":\"{PROBE_FN}\""));
            let open = t[..start].trim_end();
            // (the call's name written before its block, and again in it (Inkling's `<|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>`): the
            // mark before the name is the call's head, the one after it the block's opening; a head or a close the renders share, written for any block of a
            // turn, is the mark of the render with the call next to the name or the object)
            if let Some(i) = open.find(PROBE_FN) {
                let at = t.as_ptr() as usize - with.as_ptr() as usize;
                let (lead, after) = (open[..i].trim(), &open[i + PROBE_FN.len()..]);
                let mark = after.trim_start();
                let head = match lead {
                    "" => angle_marks(&with[..at + i]).last().filter(|m| m.1 == at + i).map(|m| &with[m.0..m.1]).unwrap_or(""),
                    l => l,
                };
                let close = match t[end..].trim() {
                    "" => angle_marks(&with[at + end..]).first().filter(|m| m.0 == 0).map(|m| &with[at + end..at + end + m.1]).unwrap_or(""),
                    c => c,
                };
                if head.is_empty()
                    || mark.is_empty()
                    || close.is_empty()
                    || [head, mark, close].iter().any(|m| marks(m).len() != 1)
                    || mark.len() != after.len()
                {
                    return no("writes a call's name before its block in a way the server does not read");
                }
                let sep = &t[at_of(t, mark) + mark.len()..start];
                let call = Shape::Json { open: mark.to_string(), close: close.to_string(), name, args, compact, head: head.to_string() };
                return Ok(row("derived", call, sep));
            }
            let (sep, close) = (&t[open.len()..start], t[end..].trim());
            if open.is_empty() || close.is_empty() || marks(open).len() != 1 || marks(close).len() != 1 {
                return no("writes a call as JSON that is not between marks of its own");
            }
            return Ok(row("derived", Shape::Json { open: open.to_string(), close: close.to_string(), name, args, compact, head: String::new() }, sep));
        }
        // (the function's name, then its arguments as a JSON object of their own: `functions.NAME:0<|...|>{...}`, LLaDA2.2's)
        if bare_arguments(t, PROBE_FN, PROBE_TEXT.0) {
            return no("writes a call as the function's name and then its arguments as JSON, a form the server does not read yet");
        }
        // (the probe's words in the call, in order: the name, the text key and value, the count key and value)
        let count = PROBE_COUNT.1.to_string();
        let mut at = Vec::new();
        let mut from = 0;
        for w in [PROBE_FN, PROBE_TEXT.0, PROBE_TEXT.1, PROBE_COUNT.0, count.as_str()] {
            let Some(i) = t[from..].find(w) else { return no("writes a call whose name, keys and values are not in order") };
            at.push((from + i, from + i + w.len()));
            from += i + w.len();
        }
        let piece = |i: usize| &t[at[i - 1].1..at[i].0];
        let (p0, p1, p2, p3, p4, p5) = (&t[..at[0].0], piece(1), piece(2), piece(3), piece(4), &t[at[4].1..]);
        let param = shared_mark(p1, p3);
        let (Some(p1), Some(p3)) = (p1.strip_suffix(param.as_str()), p3.strip_suffix(param.as_str())) else { return no("writes no mark before a parameter") };
        if param.is_empty() {
            return no("writes no mark before a parameter");
        }
        let value_end = p3.trim();
        let Some(tail) = p5.trim_start().strip_prefix(value_end) else { return no("ends a call's last value in another way than the others") };
        let head = marks(p0);
        // (how a parameter's value is typed: by the tool's schema where the text's and the count's keys end alike, else by the flag that differs between them)
        let typing = || -> std::result::Result<Typing, String> {
            if p2 == p4 {
                Ok(Typing::Schema { key_end: p2.trim().to_string(), trim: p2.ends_with('\n') && p3.starts_with('\n') })
            } else {
                match flag_of(p2, p4) {
                    Some((attr, end, text, json)) => Ok(Typing::Flag { attr, end, json, text }),
                    None => Err(no("writes a parameter's type in a way the server does not read").unwrap_err()),
                }
            }
        };
        // (functions of parameters with no block around them: one mark before the name and one after the last value, and each of two calls opens at that
        // mark: Kimi-K3's one mark before the name is its block's and its call's, which a second call does not write again)
        let bare = match head.as_slice() {
            [func] if !p1.trim().is_empty() && p0.trim() == *func && marks(tail).len() == 1 => {
                self.probe(&[PROBE_TEXT.1, "glyd_probe_again"], None, "", true).is_ok_and(|two| difference(&two, &without).matches(*func).count() == 2)
            }
            _ => false,
        };
        match head.as_slice() {
            // (functions of parameters with no block around them: the call opens at the function's own mark, its name then the name's end (MiniCPM5's
            // `<function name="NAME">`), each function a block of its own)
            [func] if bare => {
                let typing = typing()?;
                let func_end = marks(tail)[0];
                if matches!(&typing, Typing::Schema { key_end, .. } if key_end.is_empty()) {
                    return no("writes a call's end in a way the server does not read");
                }
                let wrap = self.derive_wrap(&typing, value_end, &without);
                let call = Shape::Tagged(Tagged {
                    open: func.to_string(),
                    close: func_end.to_string(),
                    func: func.to_string(),
                    name_end: p1.trim().to_string(),
                    func_end: func_end.to_string(),
                    param,
                    param_end: value_end.to_string(),
                    typing,
                    one_per_block: true,
                    bare: true,
                    wrap,
                });
                Ok(row("derived", call, ""))
            }
            // (keys and values: the name follows the block's opening)
            [open] => {
                let sep = &p0[open.len()..];
                let (key_end, value) = match marks(p2).as_slice() {
                    [k, v] => (k.to_string(), v.to_string()),
                    [kv] => match kv.find("><") {
                        Some(i) => (kv[..=i].to_string(), kv[i + 1..].to_string()),
                        None => return no("writes a key and its value with no marks between"),
                    },
                    _ => return no("writes a key and its value with no marks between"),
                };
                let close = tail.trim();
                if close.is_empty() || !p1.trim().is_empty() || p4.trim() != p2.trim() {
                    return no("writes keys and values in a way the server does not read");
                }
                let call = Shape::Pairs { open: open.to_string(), close: close.to_string(), key: param, key_end, value, value_end: value_end.to_string() };
                Ok(row("derived", call, sep))
            }
            // (functions of parameters: the block's opening, then the function's)
            [.., func] => {
                let p0 = p0.trim();
                let open = p0[..p0.len() - func.len()].trim_end();
                let sep = &p0[open.len()..p0.len() - func.len()];
                let typing = typing()?;
                let ends = marks(tail);
                let (Some(func_end), Some(close)) = (ends.first(), ends.last()) else { return no("writes no mark that ends a call") };
                if ends.len() != 2 || matches!(&typing, Typing::Schema { key_end, .. } if key_end.is_empty()) {
                    return no("writes a call's end in a way the server does not read");
                }
                // (a second call: a block of its own, or the same block)
                let two = self
                    .probe(&[PROBE_TEXT.1, "glyd_probe_again"], None, "", true)
                    .map_err(|e| format!("this model's chat template does not render two tool calls: {e}"))?;
                let one_per_block = difference(&two, &without).matches(open).count() > 1;
                let wrap = self.derive_wrap(&typing, value_end, &without);
                let call = Shape::Tagged(Tagged {
                    open: open.to_string(),
                    close: close.to_string(),
                    func: func.to_string(),
                    name_end: p1.trim().to_string(),
                    func_end: func_end.to_string(),
                    param,
                    param_end: value_end.to_string(),
                    typing,
                    one_per_block,
                    bare: false,
                    wrap,
                });
                Ok(row("derived", call, sep))
            }
            [] => no("writes a call with no mark before it"),
        }
    }

    /// The marks a text value is written between where it holds a new line, a `<` and a `&` (MiniCPM5's `<![CDATA[` and `]]>`): what stands between the
    /// key's end and such a probe value, and between the value and its parameter's end, in the render of a call with it (one new line at each end taken off
    /// where the values are trimmed). None where the template writes such a value as it is, and for a value typed by a flag.
    fn derive_wrap(&self, typing: &crate::tools::Typing, param_end: &str, without: &str) -> Option<(String, String)> {
        let crate::tools::Typing::Schema { key_end, trim } = typing else { return None };
        let (first, last) = ("glyd_probe_wrap", "glyd_probe_end");
        let t = self.probe(&[&format!("{first}\\n<&{last}")], None, "", true).ok()?;
        let d = difference(&t, without);
        let a = d.find(first)?;
        let b = a + d[a..].find(last)? + last.len();
        let key = d[..a].rfind(PROBE_TEXT.0)? + PROBE_TEXT.0.len();
        let before = d[key..a].strip_prefix(key_end.as_str())?;
        let after = &d[b..b + d[b..].find(param_end)?];
        let (before, after) = if *trim { (before.strip_prefix('\n').unwrap_or(before), after.strip_suffix('\n').unwrap_or(after)) } else { (before, after) };
        (!before.is_empty() && !after.is_empty() && before.len() + after.len() <= 64).then(|| (before.to_string(), after.to_string()))
    }

    /// The marks of the thinking as the template writes them: the mark before the probe's thinking and the one after it in an assistant's turn; else, where the template
    /// writes no thinking of a turn, the mark the generation prompt ends with and its closing (`<think>`, `</think>`). None where neither is a mark.
    fn derive_reasoning(&self) -> Option<(String, String)> {
        let is_mark = |m: &str| m.contains(['<', '[', '|']);
        if let Ok(t) = self.probe(&[], Some(PROBE_THOUGHT), "glyd_probe_answer", false) {
            if let Some(i) = t.find(PROBE_THOUGHT) {
                let open = marks(&t[..i]).last().map(|m| m.to_string());
                let close = marks(&t[i + PROBE_THOUGHT.len()..]).first().map(|m| m.to_string());
                if let (Some(o), Some(c)) = (open, close) {
                    if is_mark(&o) && is_mark(&c) && o != c && !c.contains("glyd_probe") {
                        return Some((o, c));
                    }
                }
            }
        }
        let messages = json::parse(r#"[{"role":"user","content":"glyd_probe_question"}]"#).ok()?;
        let prompt = self.render_json(&messages, &Options::new(true).thinking(Some(true))).ok()?;
        let prompt = prompt.trim_end();
        let name = prompt.strip_suffix('>')?;
        let name = &name[name.rfind('<')? + 1..];
        (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then(|| (format!("<{name}>"), format!("</{name}>")))
    }
}

/// The special tokens a tokenizer_config.json sets (a string, or an added token's `content`).
fn tokens_of(cfg: &Json) -> Vec<(&'static str, String)> {
    ["bos_token", "eos_token", "pad_token", "unk_token"]
        .into_iter()
        .filter_map(|k| {
            let v = cfg.get(k)?;
            let s = v.as_str().or_else(|| v.get("content").and_then(Json::as_str))?;
            Some((k, s.to_string()))
        })
        .collect()
}

/// A conversation as the calibration corpus holds it: a JSON list of {"role": ..., "content": ...}.
pub fn parse_messages(json: &str) -> Result<Vec<Message>> {
    let v = glyd_gpu::json::parse(json).map_err(|e| Error(format!("messages: {e}")))?;
    let Some(list) = v.as_array() else { return err("messages: not a list") };
    list.iter()
        .map(|m| {
            let role = m.get("role").and_then(glyd_gpu::json::Value::as_str).ok_or_else(|| Error("a message with no role".into()))?;
            let content = m.get("content").and_then(glyd_gpu::json::Value::as_str).ok_or_else(|| Error("a message with no text".into()))?;
            Ok(Message::new(role, content))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A template that writes a call as the function's name and then its arguments as JSON (LLaDA2.2's markup) is refused with that reason; one whose call is a
    /// JSON object that holds the name is read.
    #[test]
    fn a_call_of_a_name_and_then_its_arguments_is_refused_by_what_it_is() {
        let of = |call: &str| {
            let head = "{% for m in messages %}<role>{{ m.role }}</role>{{ m.content }}{% for c in m.tool_calls or [] %}{% set f = c.function %}";
            Chat::from_template(&format!("{head}{call}{{% endfor %}}{{% endfor %}}{{% if tools %}}{{% endif %}}")).unwrap()
        };
        let named = of("<|tool_call_begin|>functions.{{ f.name }}:0<|tool_call_argument_begin|>{{ f.arguments | tojson }}<|tool_call_end|>");
        let why = named.tools_refused().expect("refused");
        assert!(why.contains("the function's name and then its arguments as JSON") && why.ends_with("a request with tools cannot be served here"), "{why}");
        let object = of("<tool_call>{\"name\": \"{{ f.name }}\", \"arguments\": {{ f.arguments | tojson }}}</tool_call>");
        assert_eq!(object.tools_refused(), None);
    }

    /// A template of the Qwen3 kind: a system turn, the turns, thinking closed for the answers after the last question, the generation prompt.
    const SMALL: &str = "{%- for message in messages %}\n    {%- if message.role == 'system' and loop.first %}\n        {{- '<|im_start|>system\\n' + message.content + '<|im_end|>\\n' }}\n    {%- elif message.role == 'user' %}\n        {{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}\n    {%- else %}\n        {{- '<|im_start|>assistant\\n' + message.content.strip('\\n') + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}";

    /// A template's namespace that holds itself, or nests without end, is an error where it is made (its printing took the thread's stack and the process); a macro
    /// that calls itself without end is one too; and what the templates of models give their namespaces is given as it was.
    #[test]
    fn a_template_without_end_is_refused() {
        // (half the stack that a server's thread has. Code that is not optimized takes five times the stack a level of a macro, and has more than such a thread's: with 1 MiB this test ended the whole run wherever the system had no larger
        // stack of an ended thread to give it.)
        let stack = if cfg!(debug_assertions) { 4 << 20 } else { 1 << 20 };
        let on_half = |src: &str| {
            let c = Chat::from_template(src).unwrap();
            let run = move || c.render(&[Message::new("user", "hi")], false, None).map_err(|e| e.to_string());
            std::thread::Builder::new().stack_size(stack).spawn(run).unwrap().join().unwrap()
        };
        for (value, print) in
            [("ns", "{{ ns }}"), ("(ns,)", "{{ ns }}"), ("[{'a': ns}]", "{{ ns ~ '' }}"), ("1, ns", "{{ ns | string }}"), ("[ns] if ns else 2", "{{ [ns] }}")]
        {
            let e = on_half(&format!("{{% set ns = namespace(x=0) %}}{{%- set ns.x = {value} -%}}{print}")).unwrap_err();
            assert!(e.contains("holds a namespace"), "{value}: {e}");
        }
        // (the input a nightly fuzz run ended on, #664)
        let e = on_half(concat!(
            "{% set ns = namespace(n=0) %}s\u{18}\0\0\0% for m in messag %}{% set ns.n = ns %}{{ ns.n }}{{ range(2) | list }},",
            "{{ 'a bDDDDDDDDDDDDDDDD\0\0\0\0\0\0 \0DD\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\u{1}\0\0\0\t\tI\tFndfor %}@@@\0\0\0\0\0\0e_th '.split(mac) | j}}}-"
        ))
        .unwrap_err();
        assert!(e.contains("holds a namespace"), "{e}");
        let e = on_half("{% set ns = namespace(x=0) %}{% for i in range(100000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns }}").unwrap_err();
        assert!(e.contains("deep"), "{e}");
        let e = on_half("{% macro f(x) %}{{ f(x) | trim }}{% endmacro %}{{ f(1) }}").unwrap_err();
        assert!(e.contains("recursion"), "{e}");
        // (a tag's text in a comment, a string or raw text is no tag; a value over a string that ends a tag; the whitespace of each form)
        for (src, want) in [
            ("{% set ns = namespace(a='') %}[ {%- set ns.a = 'x %}' ~ messages[0]['content'] -%} ]{{ ns.a }}", "[]x %}hi"),
            ("{% set ns = namespace(a=0, b=0) %}{% set ns.a, ns.b = 1, [2, 3] %}{{ ns.a }}{{ ns.b }}", "1[2, 3]"),
            ("{% set ns = namespace(a=0) %}{# {% set ns.a = 1 %} #}{% raw %}{% set ns.a = 2 %}{% endraw %}{{ '{% set ns.a = 3 %}' }}{{ ns.a }}", "{% set ns.a = 2 %}{% set ns.a = 3 %}0"),
            ("{% set ns = namespace(a=0) %}{% set ns.a | tojson(indent=2) %}abc{% endset %}{{ ns.a }}", "\"abc\""),
            ("{% set ns = namespace(a=0) %}{% set ns.a = missing %}{% set ns.b = {'k': messages} if messages else none %}{{ ns.a is defined }}{{ ns.b.k[0].role }}", "Falseuser"),
        ] {
            assert_eq!(on_half(src).as_deref(), Ok(want), "{src}");
        }
    }

    /// A template that loops without end in all but name runs out of fuel and is an error (it held the process for minutes), and one of a big conversation still renders.
    /// What each family's own chat template writes to end an assistant's turn (the fixtures the repository holds, and Kimi-K3's built in): the mark a
    /// chat reply ends at (`Tok::turn_ends`). Kimi-K3's `<|close|>` closes its thinking too, so it is no end of a turn.
    #[test]
    fn each_templates_end_of_turn() {
        let qwen3 = json::parse(include_str!("../tests/fixtures/chat_qwen3.json")).unwrap();
        let qwen3 = qwen3.get("template").unwrap().as_str().unwrap().to_string();
        for (family, template, mark, within) in [
            ("Qwen3", qwen3.as_str(), "<|im_end|>", false),
            ("Qwen3.5", include_str!("../tests/fixtures/chat_qwen35_tools.jinja"), "<|im_end|>", false),
            ("Qwen3.8", include_str!("../tests/fixtures/chat_qwen38_tools.jinja"), "<|im_end|>", false),
            ("Gemma 4", include_str!("../tests/fixtures/chat_gemma4_tools.jinja"), "<turn|>", false),
            ("GLM-5.3", include_str!("../tests/fixtures/chat_glm53_tools.jinja"), "<|user|>", false),
            ("DeepSeek-V4.1", include_str!("../tests/fixtures/chat_deepseek_v41.jinja"), "<｜end▁of▁sentence｜>", false),
            ("Nemotron 3", include_str!("../tests/fixtures/chat_nemotron3_tools.jinja"), "<|im_end|>", false),
            ("Ergo", include_str!("../tests/fixtures/chat_ergo.jinja"), "<ctrl100>", false),
            ("Muse", include_str!("../tests/fixtures/chat_muse_atem.jinja"), "<|eot|>", false),
            ("Kimi-K3", KIMI_CHAT, "<|close|>", true),
            // (Inkling's two: a reply's message closes with `<|end_message|>`, which closes its thinking's message too, so it ends no reply; the
            // turn's own end comes after it, `<|content_model_end_sampling|>`, which is the config's end token)
            ("Inkling", include_str!("../tests/fixtures/chat_inkling.jinja"), "<|end_message|>", true),
            ("Inkling 2", include_str!("../tests/fixtures/chat_inkling2.jinja"), "<|end_message|>", true),
        ] {
            let c = Chat::from_template(template).unwrap();
            let end = c.turn_end().unwrap_or_else(|| panic!("{family}: no end of a turn"));
            assert!(end.starts_with(mark), "{family}: {end:?}");
            assert_eq!(c.writes_within_turn(mark), within, "{family}");
        }
        for t in [include_str!("../tests/fixtures/chat_inkling.jinja"), include_str!("../tests/fixtures/chat_inkling2.jinja")] {
            let end = Chat::from_template(t).unwrap().turn_end().unwrap();
            assert!(end.starts_with("<|end_message|><|content_model_end_sampling|>"), "{end:?}");
        }
        // (a template that writes nothing after a reply has no end of a turn)
        assert_eq!(Chat::from_template("{% for m in messages %}{{ m.content }}{% endfor %}").unwrap().turn_end(), None);
    }

    #[test]
    fn a_template_that_loops_for_hours_is_refused() {
        let spin = Chat::from_template("{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}x").unwrap();
        let start = std::time::Instant::now();
        let e = spin.render(&[Message::new("user", "hi")], false, None).unwrap_err().to_string();
        assert!(e.contains("fuel"), "{e}");
        assert!(start.elapsed() < std::time::Duration::from_secs(60), "{:?}", start.elapsed());
        let t = Chat::from_template("{% for m in messages %}{{ m.role }}: {{ m.content | trim }}\n{% endfor %}").unwrap();
        let many: Vec<Message> = (0..20_000).map(|i| Message::new(if i % 2 == 0 { "user" } else { "assistant" }, "some words of a turn")).collect();
        assert!(t.render(&many, true, None).unwrap().len() > 400_000);
    }

    /// A tag that opens and never closes, or closes on its own opening's `%` (`{%}`), is left to the template engine to refuse: it was a panic in the scan for `generation` marks.
    #[test]
    fn a_tag_with_no_end_is_an_error_not_a_panic() {
        for src in ["{%}", "{%", "a{%}b", "{% if x %}{%}", "{%-}", "{{ 1 }}{%", "{%%}"] {
            assert!(Chat::from_template(src).is_err() || generation_plain(src).contains("{%"), "{src:?}");
        }
        assert_eq!(generation_plain("{%}x"), "{%}x");
    }

    /// `{% generation %}` blocks render their text, whitespace control kept.
    #[test]
    fn generation_marks_are_plain_blocks() {
        let c = Chat::from_template("a{%- generation %}b{% endgeneration -%} c{% generation %}{{ messages | length }}{% endgeneration %}").unwrap();
        assert_eq!(c.render(&[Message::new("user", "x")], false, None).unwrap(), "abc1");
    }

    /// DeepSeek-V4's format: the case of its release's encoding notes (two turns, reasoning kept after the last question only), and the prompts a reply starts from.
    #[test]
    fn deepseek_v4_chat() {
        let c = Chat::from_template(DSV4_CHAT).unwrap();
        let m = json::parse(r#"[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "The user said hello, I should greet back.", "content": "Hi there! How can I help you?"},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "reasoning_content": "The user asks about the capital of France. It is Paris.", "content": "The capital of France is Paris."}]"#).unwrap();
        assert_eq!(c.render_json(&m, &Options::new(false).thinking(Some(true))).unwrap(), "<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜><think>The user asks about the capital of France. It is Paris.</think>The capital of France is Paris.<｜end▁of▁sentence｜>");
        // without thinking, no turn shows its reasoning
        assert_eq!(c.render_json(&m, &Options::new(false)).unwrap(), "<｜begin▁of▁sentence｜>You are a helpful assistant.<｜User｜>Hello<｜Assistant｜></think>Hi there! How can I help you?<｜end▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>The capital of France is Paris.<｜end▁of▁sentence｜>");
        let q = vec![Message::new("user", "What is 2+2?")];
        assert_eq!(c.render(&q, true, None).unwrap(), "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜></think>");
        assert_eq!(c.render(&q, true, Some(true)).unwrap(), "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜><think>");
    }

    /// DeepSeek-V4.1's release's own template (tests/fixtures/chat_deepseek_v41.jinja, its chat_template.jinja: thinking by default) renders on this engine's
    /// templates: a question's prompt, with thinking and without, and a turn with its reasoning.
    #[test]
    fn deepseek_v41_releases_template_renders() {
        let c = Chat::from_template(include_str!("../tests/fixtures/chat_deepseek_v41.jinja")).unwrap();
        let q = vec![Message::new("user", "What is 2+2?")];
        for thinking in [None, Some(true), Some(false)] {
            let t = c.render(&q, true, thinking).unwrap();
            assert!(t.starts_with("<｜begin▁of▁sentence｜>") && t.contains("What is 2+2?") && t.contains("<｜Assistant｜>"), "{thinking:?}: {t}");
        }
        let m = json::parse(r#"[{"role": "user", "content": "Hello"}, {"role": "assistant", "reasoning_content": "Greet back.", "content": "Hi!"}]"#).unwrap();
        let t = c.render_json(&m, &Options::new(false)).unwrap();
        assert!(t.contains("Hello") && t.contains("Hi!"), "{t}");
    }

    /// DeepSeek-V4 with tools: the tools after the system's text, a call as a DSML block (a string as it is, other values as JSON), the tool's result in the
    /// next user turn, and every turn's reasoning kept.
    #[test]
    fn deepseek_v4_tools() {
        let c = Chat::from_template(DSV4_CHAT).unwrap();
        let tool = json::parse(r#"{"type": "function", "function": {"name": "lookup", "description": "Find a word", "parameters": {"type": "object", "properties": {"word": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["word"]}}}"#).unwrap();
        let m = json::parse(r#"[{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Define glyph."},
            {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {"word": "glyph", "limit": 2}}}]},
            {"role": "tool", "content": "{\"meaning\": \"a carved symbol\"}"}, {"role": "assistant", "content": "A carved symbol.", "reasoning_content": "Got it."}]"#).unwrap();
        let o = Options { tools: Some(vec![tool]), ..Options::new(false) }.thinking(Some(true));
        let t = c.render_json(&m, &o).unwrap();
        assert!(t.starts_with("<｜begin▁of▁sentence｜>Answer briefly.\n\n## Tools\n\nYou have access to a set of tools"), "{t}");
        assert!(t.contains("### Available Tool Schemas\n\n{\"name\": \"lookup\", \"description\": \"Find a word\", \"parameters\": {\"type\": \"object\", \"properties\": {\"word\": {\"type\": \"string\"}, \"limit\": {\"type\": \"integer\"}}, \"required\": [\"word\"]}}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n<｜User｜>"), "{t}");
        let calls = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"word\" string=\"true\">glyph</｜DSML｜parameter>\n<｜DSML｜parameter name=\"limit\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
        assert!(t.ends_with(&format!("<｜User｜>Define glyph.<｜Assistant｜><think>Look it up.</think>{calls}<｜end▁of▁sentence｜><｜User｜><tool_result>{{\"meaning\": \"a carved symbol\"}}</tool_result><｜Assistant｜><think>Got it.</think>A carved symbol.<｜end▁of▁sentence｜>")), "{t}");
        // without thinking; a generation prompt after the tool's result; no system message (the tools come first)
        let o = Options { tools: o.tools.clone(), ..Options::new(true) };
        let Json::Array(all) = &m else { unreachable!() };
        let t = c.render_json(&Json::Array(all[1..4].to_vec()), &o).unwrap();
        assert!(t.starts_with("<｜begin▁of▁sentence｜>\n\n## Tools\n\n"), "{t}");
        assert!(t.ends_with(&format!("tool calls.\n<｜User｜>Define glyph.<｜Assistant｜></think>{calls}<｜end▁of▁sentence｜><｜User｜><tool_result>{{\"meaning\": \"a carved symbol\"}}</tool_result><｜Assistant｜></think>")), "{t}");
    }

    /// Kimi-K3's format: the spec's plain turn with thinking on (research/kimi-k3.md 8.3), and with thinking off; the tools declared first (keys sorted,
    /// compact), a call's arguments by type, its result with the call's name and place.
    #[test]
    fn kimi_k3_chat() {
        let c = Chat::from_template(KIMI_CHAT).unwrap();
        assert!(c.is_xtml());
        let hi = json::parse(r#"[{"role": "user", "content": "Hi"}]"#).unwrap();
        let o = Options::new(true);
        assert_eq!(
            c.render_json(&hi, &o).unwrap(),
            "<|open|>message role=\"user\"<|sep|>Hi<|close|>message<|sep|><|end_of_msg|><|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>"
        );
        assert!(c.render_json(&hi, &Options::new(true).thinking(Some(false))).unwrap().ends_with("role=\"assistant\"<|sep|><|open|>response<|sep|>"));
        let tool = json::parse(
            r#"{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"word": {"type": "string"}}}}}"#,
        )
        .unwrap();
        let m = json::parse(r#"[{"role": "user", "content": "Define glyph."},
            {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": {"word": "glyph", "limit": 2, "opts": {"deep": true}, "x": null}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a carved symbol"}]"#).unwrap();
        let o = Options { tools: Some(vec![tool]), ..Options::new(true) };
        let t = c.render_json(&m, &o).unwrap();
        assert!(t.starts_with("<|open|>message role=\"system\" type=\"tool-declare\"<|sep|># Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n[{\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"word\":{\"type\":\"string\"}},\"type\":\"object\"}},\"type\":\"function\"}]\n```<|close|>message<|sep|><|end_of_msg|>"), "{t}");
        let call = "<|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"word\" type=\"string\"<|sep|>glyph<|close|>argument<|sep|><|open|>argument key=\"limit\" type=\"number\"<|sep|>2<|close|>argument<|sep|><|open|>argument key=\"opts\" type=\"object\"<|sep|>{\"deep\": true}<|close|>argument<|sep|><|open|>argument key=\"x\" type=\"null\"<|sep|>null<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>";
        assert!(t.contains(&format!("<|open|>think<|sep|>Look it up.<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>{call}<|close|>message<|sep|><|end_of_msg|><|open|>message role=\"tool\" tool=\"lookup\" index=\"1\"<|sep|>a carved symbol<|close|>message<|sep|><|end_of_msg|>")), "{t}");
    }

    #[test]
    fn a_conversation_as_text() {
        let c = Chat::from_template(SMALL).unwrap();
        let m = vec![Message::new("system", "Be brief."), Message::new("user", "Hi"), Message::new("assistant", "\nHello\n")];
        assert_eq!(
            c.render(&m, false, None).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
        );
        assert_eq!(c.render(&m[..2], true, None).unwrap(), "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(
            c.render(&m[..2], true, Some(false)).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    /// Unlimited OCR's messages are their texts one after another behind the start token (`OCR_CHAT`), which a directory of its model type with no template
    /// of its own is read by; turns that are not a user's and an assistant's in turn are refused, as its readers' template refuses them.
    #[test]
    fn unlimited_ocrs_chat_is_its_texts() {
        let dir = std::env::temp_dir().join(format!("glyd-ocr-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Chat::load(&dir).unwrap().is_none());
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<bos>"}"#).unwrap();
        for kind in ["unlimited_ocr", "unlimited-ocr"] {
            std::fs::write(dir.join("config.json"), format!(r#"{{"model_type": "{kind}"}}"#)).unwrap();
            let c = Chat::load(&dir).unwrap().unwrap();
            assert_eq!(c.origin(), "builtin");
            let said = |m: &str| c.render_json(&json::parse(m).unwrap(), &Options::new(true)).map_err(|e| e.to_string());
            assert_eq!(said(r#"[{"role":"user","content":"<image>\nRead it."}]"#).unwrap(), "<bos><image>\nRead it.");
            let turns = r#"{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}"#;
            assert_eq!(said(&format!(r#"[{{"role":"system","content":"s "}},{turns}]"#)).unwrap(), "<bos>s abc");
            assert!(said(r#"[{"role":"user","content":"a"},{"role":"user","content":"b"}]"#).unwrap_err().contains("in turn"));
        }
        // (a release's own template of the family, a message's images before its texts and no start token in it: read behind that token)
        let own = "{%- for m in messages -%}{%- if m['content'] is string -%}{{- m['content'] -}}{%- else -%}\
            {%- for c in m['content'] | selectattr('type', 'equalto', 'image') -%}{{- '<image>' -}}{%- endfor -%}\
            {%- for c in m['content'] | selectattr('type', 'equalto', 'text') -%}{{- c['text'] -}}{%- endfor -%}{%- endif -%}{%- endfor -%}";
        std::fs::write(dir.join("chat_template.jinja"), own).unwrap();
        let c = Chat::load(&dir).unwrap().unwrap();
        assert_eq!(c.origin(), "model");
        let parts = r#"[{"role":"user","content":[{"type":"text","text":"Read it."},{"type":"image"}]}]"#;
        assert_eq!(c.render_json(&json::parse(parts).unwrap(), &Options::new(true)).unwrap(), "<bos><image>Read it.");
        assert!(c.writes_image_as("<image>"), "{:?}", c.image_part());
        std::fs::remove_file(dir.join("chat_template.jinja")).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type": "other"}"#).unwrap();
        assert!(Chat::load(&dir).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Nemotron 3's template asks `tools is iterable and tools | length > 0` of the `tools = none` that a render without tools gives it: none is not iterable, as in Python's Jinja (minijinja iterates it as an
    /// empty sequence, and the length of none is an error there); a list of tools, a string and the undefined are.
    #[test]
    fn none_is_not_iterable_as_in_python() {
        let c = Chat::from_template(
            "{%- if tools is iterable and tools | length > 0 %}tools: {{ tools | length }}{%- else %}none{%- endif %}|{{ messages | length }}",
        )
        .unwrap();
        let m = vec![Message::new("user", "Hi")];
        assert_eq!(c.render(&m, false, None).unwrap(), "none|1");
        let with = Options { tools: Some(vec![glyd_gpu::json::parse(r#"{"type": "function", "function": {"name": "f"}}"#).unwrap()]), ..Options::default() };
        assert_eq!(c.render_with(&m, &with).unwrap(), "tools: 1|1");
        let t =
            Chat::from_template("{{ 'a' is iterable }} {{ [1] is iterable }} {{ 3 is iterable }} {{ none is iterable }} {{ nothing is iterable }}").unwrap();
        assert_eq!(t.render(&m, false, None).unwrap(), "True True False False True");
    }

    #[test]
    fn messages_of_the_corpus() {
        let m = parse_messages(r#"[{"role": "user", "content": "a\nb"}, {"role": "assistant", "content": "é"}]"#).unwrap();
        assert_eq!(m, vec![Message::new("user", "a\nb"), Message::new("assistant", "é")]);
        assert!(parse_messages(r#"{"role": "user"}"#).is_err());
    }

    /// Qwen3's own template, as transformers renders it (tests/fixtures/chat_qwen3.json: tools/chat_fixtures.py): the corpus's chats and others, with and without the generation prompt and thinking.
    #[test]
    fn qwen3s_template_as_transformers() {
        let f = glyd_gpu::json::parse(include_str!("../tests/fixtures/chat_qwen3.json")).unwrap();
        let c = Chat::from_template(f.get("template").unwrap().as_str().unwrap()).unwrap();
        let cases = f.get("cases").unwrap().as_array().unwrap();
        assert!(cases.len() >= 30);
        for (i, case) in cases.iter().enumerate() {
            let msgs: Vec<Message> = case
                .get("messages")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|m| Message::new(m.get("role").unwrap().as_str().unwrap(), m.get("content").unwrap().as_str().unwrap()))
                .collect();
            let gen = case.get("gen").unwrap().as_bool().unwrap();
            let thinking = case.get("thinking").and_then(glyd_gpu::json::Value::as_bool);
            let want = case.get("text").unwrap().as_str().unwrap();
            assert_eq!(
                c.render(&msgs, gen, thinking).unwrap(),
                want,
                "case {i}: {:?} gen {gen} thinking {thinking:?}",
                msgs.iter().map(|m| &m.role).collect::<Vec<_>>()
            );
        }
    }

    fn fixed() -> Arc<dyn Fn() -> Civil + Send + Sync> {
        Arc::new(|| Civil::from_unix(1_791_210_600, 0)) // 2026-10-05 14:30:00 UTC, the date the fixtures were made on
    }

    /// Without the tokenizer's tokens a Llama prompt has no BOS (what the engine did before): the tokens are what put it there.
    #[test]
    fn the_bos_comes_from_the_tokenizers_tokens() {
        let t = "{{- bos_token }}{%- for m in messages %}[{{ m['content'] }}]{%- endfor %}{%- if eos_token is defined %}{{ eos_token }}{%- endif %}";
        let msgs = [Message::new("user", "hi")];
        let bare = Chat::from_template(t).unwrap();
        assert_eq!(bare.render(&msgs, false, None).unwrap(), "[hi]");
        let with = Chat::from_template(t).unwrap().with_tokens(vec![("bos_token", "<s>".to_string()), ("eos_token", "</s>".to_string())]);
        assert_eq!(with.render(&msgs, false, None).unwrap(), "<s>[hi]</s>");
    }

    /// tokenizer_config.json's tokens as a string or as an added token's object; null (Qwen's bos_token) is not passed, so a template that tests `bos_token is defined` sees it undefined.
    #[test]
    fn tokens_of_a_tokenizer_config() {
        let v = json::parse(r#"{"bos_token": null, "eos_token": "<|im_end|>", "pad_token": {"content": "<pad>", "lstrip": false}, "unk_token": {"__type": "AddedToken", "content": "<unk>"}}"#).unwrap();
        assert_eq!(tokens_of(&v), vec![("eos_token", "<|im_end|>".to_string()), ("pad_token", "<pad>".to_string()), ("unk_token", "<unk>".to_string())]);
        let dir = std::env::temp_dir().join(format!("glyd-engine-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token": "<s>", "chat_template": "{{ bos_token }}{{ messages[0]['content'] }}{% if bos_token is defined %}!{% endif %}"}"#,
        )
        .unwrap();
        let c = Chat::load(&dir).unwrap().unwrap();
        assert_eq!(c.render(&[Message::new("user", "x")], false, None).unwrap(), "<s>x!");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `tools` and `documents` are passed as none where none are given (transformers does), so `tools is defined` is true there; a list is passed as it is.
    #[test]
    fn tools_are_none_unless_given() {
        let c = Chat::from_template("{% if tools is none %}no tools{% else %}{{ tools | length }} tools{% endif %}, {{ documents is none }}").unwrap();
        let m = [Message::new("user", "x")];
        assert_eq!(c.render(&m, false, None).unwrap(), "no tools, True");
        let tool = json::parse(r#"{"type": "function", "function": {"name": "f"}}"#).unwrap();
        assert_eq!(c.render_with(&m, &Options { tools: Some(vec![tool]), ..Options::default() }).unwrap(), "1 tools, True");
    }

    /// The template's variables from the request's `chat_template_kwargs`, as they are (a string, a number, a boolean).
    #[test]
    fn extra_variables_reach_the_template() {
        let c = Chat::from_template("{{ reasoning_effort }}|{{ n + 1 }}|{{ enable_thinking is false }}").unwrap();
        let o = Options::new(false).thinking(Some(false));
        let o = Options { kwargs: [o.kwargs, vec![("reasoning_effort".to_string(), Json::from("low")), ("n".to_string(), Json::from(41u64))]].concat(), ..o };
        assert_eq!(c.render_with(&[], &o).unwrap(), "low|42|True");
    }

    /// #567: the operator's template file stands in the place of the model's own and gives a model that has none its template, with the tokenizer's special tokens;
    /// a file that does not parse, or that does not render one user message, is an error that names the file and the line.
    #[test]
    fn the_operators_template_file() {
        let dir = std::env::temp_dir().join(format!("glyd-chat-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // a model with no template of its own: none, until the operator gives one
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<s>", "eos_token": {"content": "</s>"}}"#).unwrap();
        assert!(Chat::serving(&dir, None, None).unwrap().is_none());
        let file = dir.join("mine.jinja");
        std::fs::write(
            &file,
            "{{ bos_token }}{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}",
        )
        .unwrap();
        let c = Chat::serving(&dir, None, Some(&file)).unwrap().unwrap();
        assert_eq!((c.origin(), c.render(&[Message::new("user", "hi")], true, None).unwrap().as_str()), ("operator", "<s>[user] hi\n[assistant]"));
        // a model with one: the operator's is the one that renders
        std::fs::write(dir.join("chat_template.jinja"), "the model's").unwrap();
        assert_eq!(Chat::serving(&dir, None, None).unwrap().unwrap().origin(), "model");
        assert_eq!(Chat::serving(&dir, Some("ours"), Some(&file)).unwrap().unwrap().source(), c.source());
        // a file that does not parse: the line is named
        std::fs::write(&file, "line one\n{% for m in messages %}\n{{ m.content }\n{% endfor %}").unwrap();
        let e = Chat::from_file(&file, None).err().unwrap().to_string();
        assert!(e.contains("mine.jinja") && e.contains("line 3: the template does not parse"), "{e}");
        // one that parses and cannot render a conversation: its line too
        std::fs::write(&file, "ok\n{{ messages | nosuchfilter }}").unwrap();
        let e = Chat::from_file(&file, None).err().unwrap().to_string();
        assert!(e.contains("line 2: ") && e.contains("does not"), "{e}");
        std::fs::write(&file, "{{ raise_exception('only pairs of turns') }}").unwrap();
        let e = Chat::from_file(&file, None).err().unwrap().to_string();
        assert!(e.contains("line 1: the template does not render a conversation of one user message: only pairs of turns"), "{e}");
        // a file that is not there
        assert!(Chat::from_file(&dir.join("none.jinja"), None).err().unwrap().to_string().contains("none.jinja"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An indent past the bound is refused in words, not written: a template of a model's files that asks for millions of spaces a level would take the server's
    /// memory at its first nested value (found by the `chat_template` fuzz target as an out-of-memory input).
    #[test]
    fn tojson_refuses_an_indent_past_its_bound() {
        let msgs = Json::Array(vec![]);
        let x = json::parse(r#"{"a": [1]}"#).unwrap();
        let o = Options { kwargs: vec![("x".to_string(), x)], ..Options::new(false) };
        let c = Chat::from_template("{{ x | tojson(indent=55555558) }}").unwrap();
        let e = c.render_json(&msgs, &o).unwrap_err().to_string();
        assert!(e.contains("tojson: indent is at most 64"), "{e}");
        let c = Chat::from_template("{{ x | tojson(indent=64) }}").unwrap();
        assert!(c.render_json(&msgs, &o).unwrap().contains(&" ".repeat(128)));
    }

    /// `tojson` as Python's json.dumps(ensure_ascii=False): ", " and ": " between items, the order of the keys kept, non-ASCII as it is, < > & ' not escaped; `indent=4` as json.dumps(indent=4).
    #[test]
    fn tojson_as_python() {
        let c = Chat::from_template("{{ x | tojson }}\n{{ x | tojson(indent=4) }}").unwrap();
        let x = json::parse(r#"{"b": [1, 2.5, "é<&>'\n\"", null, true], "a": {}, "c": [], "d": {"e": false}}"#).unwrap();
        let msgs = Json::Array(vec![]);
        let o = Options { kwargs: vec![("x".to_string(), x)], ..Options::new(false) };
        let want = "{\"b\": [1, 2.5, \"é<&>'\\n\\\"\", null, true], \"a\": {}, \"c\": [], \"d\": {\"e\": false}}\n{\n    \"b\": [\n        1,\n        2.5,\n        \"é<&>'\\n\\\"\",\n        null,\n        true\n    ],\n    \"a\": {},\n    \"c\": [],\n    \"d\": {\n        \"e\": false\n    }\n}";
        assert_eq!(c.render_json(&msgs, &o).unwrap(), want);
        // (GLM-5.3-Flash's template asks for ensure_ascii=False, json.dumps's on escapes past ASCII: é, and 😀 as a pair)
        let c = Chat::from_template("{{ y | tojson(ensure_ascii=False) }}|{{ y | tojson(ensure_ascii=True) }}").unwrap();
        let o = Options { kwargs: vec![("y".to_string(), Json::String("é😀a".into()))], ..Options::new(false) };
        assert_eq!(c.render_json(&msgs, &o).unwrap(), "\"é😀a\"|\"\\u00e9\\ud83d\\ude00a\"");
        // (sort_keys and compact separators, as json.dumps(sort_keys=True, separators=(",", ":")) writes nested maps)
        let c = Chat::from_template("{{ z | tojson(sort_keys=true, separators=(',', ':')) }}").unwrap();
        let o = Options { kwargs: vec![("z".to_string(), json::parse(r#"{"b": [1, {"y": 2, "x": 1}], "a": "é"}"#).unwrap())], ..Options::new(false) };
        assert_eq!(c.render_json(&msgs, &o).unwrap(), r#"{"a":"é","b":[1,{"x":1,"y":2}]}"#);
    }

    /// strftime as Python writes it, for the dates templates ask for ("%d %b %Y", "%Y-%m-%d").
    #[test]
    fn strftime_as_python() {
        let t = Civil::from_unix(1_791_210_600, 0);
        assert_eq!(strftime("%d %b %Y", &t).unwrap(), "05 Oct 2026");
        assert_eq!(strftime("%Y-%m-%d %H:%M:%S %A %B %j %y|%e|%a %p %I %%", &t).unwrap(), "2026-10-05 14:30:00 Monday October 278 26| 5|Mon PM 02 %");
        let leap = Civil::from_unix(1_709_251_199, 0);
        assert_eq!(strftime("%d %b %Y|%Y-%m-%d|%A %B %j|%H:%M:%S", &leap).unwrap(), "29 Feb 2024|2024-02-29|Thursday February 060|23:59:59");
        assert_eq!(strftime("%d %b %Y|%A|%j", &Civil::from_unix(0, 0)).unwrap(), "01 Jan 1970|Thursday|001");
        assert_eq!(strftime("%Y-%m-%d|%A|%j|%y", &Civil::from_unix(978_264_000, 0)).unwrap(), "2000-12-31|Sunday|366|00");
        // a time zone's offset moves the date (New York, UTC-4, in October: 23:30 UTC of the 4th is 19:30 there)
        assert_eq!(strftime("%d %b %Y %H", &Civil::from_unix(1_791_210_600 - 15 * 3600, -4 * 3600)).unwrap(), "04 Oct 2026 19");
        assert_eq!(strftime("%d %b %Y %H", &Civil::from_unix(1_791_210_600 - 15 * 3600, 9 * 3600)).unwrap(), "05 Oct 2026 08");
        assert!(strftime("%Z", &t).unwrap_err().to_string().contains("%Z"));
        assert!(strftime("100%", &t).is_err());
        // the template's function
        let c = Chat::with_clock("{{ strftime_now('%d %b %Y') }}", fixed()).unwrap();
        assert_eq!(c.render(&[], false, None).unwrap(), "05 Oct 2026");
        assert!(Civil::now().year >= 2026);
    }
}
