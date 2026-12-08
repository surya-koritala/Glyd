//! The engine as a library on the scheduler's CPU model (`sched::tests::Fake`) and a tokenizer whose words are its tokens: what a program sees through the
//! Rust API and through the C interface, with no GPU; and the C header held to the C interface.

use super::c::*;
use super::*;
use crate::sched::tests::Fake;
use std::ffi::{c_char, c_int, c_void, CStr, CString};

/// The toy tokenizer's words: ids 1 to 8 (0 is `<unk>`, the made-up model's end token).
const WORDS: [&str; 8] = ["hello", "world", "sky", "blue", "<|im_start|>", "<|im_end|>", "user", "assistant"];

/// A model that says `script` after any prompt, then its end token, greedy by default.
fn model_saying(script: &[u32]) -> Model {
    let mut f = Fake::new(64, 32);
    f.script = Some(script.to_vec());
    model_of(f, None)
}

fn model_of(f: Fake, chat: Option<Chat>) -> Model {
    Model::over_step(f, crate::tok::tests::toy(&WORDS), chat, Params { temperature: 0.0, ..Params::default() }, 2048)
}

/// Everything a reply's callback heard: the prompt's (done, total) and the tokens with their texts.
#[derive(Default, Debug)]
struct Heard {
    prompt: Vec<(usize, usize)>,
    tokens: Vec<(u32, String)>,
    prompt_after_token: bool,
}

fn listen(h: &mut Heard, e: Event<'_>) {
    match e {
        Event::Prompt { done, total } => {
            h.prompt_after_token |= !h.tokens.is_empty();
            h.prompt.push((done, total));
        }
        Event::Token { id, text } => h.tokens.push((id, text.to_string())),
    }
}

#[test]
fn a_model_is_send_and_sync() {
    fn both<T: Send + Sync>() {}
    both::<Model>();
}

/// A reply hears its prompt read, chunk by chunk, up to its whole, before its first token; then each token with its text; and ends where the model ends it,
/// or at `max_tokens`. The model goes on serving after.
#[test]
fn a_reply_hears_its_prompt_then_each_token() {
    let m = model_saying(&[3, 4, 1, 2]);
    assert_eq!(m.context(), 1024);
    let prompt: Vec<u32> = (0..70).map(|i| 1 + i % 4).collect();
    let mut h = Heard::default();
    let g = m
        .generate(Prompt::Tokens(&prompt), &GenerateOptions::default(), |e| {
            listen(&mut h, e);
            true
        })
        .unwrap();
    assert_eq!(g, Generation { finish: Finish::Stop, prompt_tokens: 70, completion_tokens: 4 });
    let texts: Vec<(u32, &str)> = h.tokens.iter().map(|(i, t)| (*i, t.as_str())).collect();
    assert_eq!(texts, vec![(3, "sky"), (4, "blue"), (1, "hello"), (2, "world")]);
    assert!(!h.prompt_after_token && h.prompt.len() >= 2, "{h:?}");
    assert!(h.prompt.windows(2).all(|w| w[0].0 < w[1].0) && h.prompt.iter().all(|p| p.1 == 70) && h.prompt.last() == Some(&(70, 70)), "{h:?}");
    // (at max_tokens: the length)
    let short = GenerateOptions { max_tokens: 2, ..GenerateOptions::default() };
    let g = m.generate(Prompt::Text("hello world"), &short, |_| true).unwrap();
    assert_eq!(g, Generation { finish: Finish::Length, prompt_tokens: 2, completion_tokens: 2 });
}

/// A callback that says stop ends the reply: at a token (that token is the reply's last heard), or while the prompt is read (no token at all). The model
/// serves the next reply whole.
#[test]
fn the_callback_stops_a_reply() {
    let m = model_saying(&[1, 2, 3, 4, 1, 2, 3, 4]);
    let mut seen = Vec::new();
    let g = m
        .generate(Prompt::Text("sky blue"), &GenerateOptions::default(), |e| match e {
            Event::Token { id, .. } => {
                seen.push(id);
                seen.len() < 2
            }
            Event::Prompt { .. } => true,
        })
        .unwrap();
    assert_eq!((g.finish, g.completion_tokens, seen), (Finish::Cancelled, 2, vec![1, 2]));
    let mut tokens = 0;
    let g = m
        .generate(Prompt::Text("sky blue"), &GenerateOptions::default(), |e| {
            tokens += matches!(e, Event::Token { .. }) as usize;
            matches!(e, Event::Token { .. })
        })
        .unwrap();
    assert_eq!((g.finish, g.completion_tokens, tokens), (Finish::Cancelled, 0, 0));
    let g = m.generate(Prompt::Text("sky blue"), &GenerateOptions::default(), |_| true).unwrap();
    assert_eq!((g.finish, g.completion_tokens), (Finish::Stop, 8));
}

/// Replies asked for from several threads at once each run whole (one at a time), each hearing its own tokens.
#[test]
fn threads_share_a_model() {
    let m = model_saying(&[3, 4, 3]);
    std::thread::scope(|s| {
        let hands: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    let mut ids = Vec::new();
                    let g = m
                        .generate(Prompt::Text("hello"), &GenerateOptions::default(), |e| {
                            if let Event::Token { id, .. } = e {
                                ids.push(id);
                            }
                            true
                        })
                        .unwrap();
                    (g.finish, ids)
                })
            })
            .collect();
        for h in hands {
            assert_eq!(h.join().unwrap(), (Finish::Stop, vec![3, 4, 3]));
        }
    });
}

/// A conversation is read through the chat template (its thinking option given to it), and a model with none reads `role: text` lines.
#[test]
fn a_conversation_goes_through_the_chat_template() {
    let template = "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> {% endfor %}{% if enable_thinking is defined and not enable_thinking %}hello {% endif %}<|im_start|> assistant";
    let m = model_of(
        {
            let mut f = Fake::new(64, 32);
            f.script = Some(vec![3]);
            f
        },
        Some(Chat::from_template(template).unwrap()),
    );
    let turns = [ChatMessage { role: "user", content: "sky blue" }];
    let g = m.generate(Prompt::Chat(&turns), &GenerateOptions::default(), |_| true).unwrap();
    // (<|im_start|> user sky blue <|im_end|> <|im_start|> assistant)
    assert_eq!((g.finish, g.prompt_tokens, g.completion_tokens), (Finish::Stop, 7, 1));
    let off = GenerateOptions { thinking: Some(false), ..GenerateOptions::default() };
    assert_eq!(m.generate(Prompt::Chat(&turns), &off, |_| true).unwrap().prompt_tokens, 8);
    let plain = model_saying(&[3]);
    // ("user: sky blue\nassistant:", read as the toy reads: words, and each colon a token it does not know)
    assert_eq!(plain.generate(Prompt::Chat(&turns), &GenerateOptions::default(), |_| true).unwrap().prompt_tokens, 6);
}

/// Text to ids and back, the special tokens kept or left out; an id past the vocabulary is refused.
#[test]
fn text_and_tokens_round_trip() {
    let m = model_saying(&[]);
    let ids = m.tokenize("hello <|im_end|> world", false).unwrap();
    assert_eq!(ids, vec![1, 6, 2]);
    assert_eq!(m.detokenize(&ids, false).unwrap(), "hello<|im_end|>world");
    assert_eq!(m.detokenize(&ids, true).unwrap(), "helloworld");
    let e = m.detokenize(&[1, 4096], false).unwrap_err();
    assert!(e.kind == ErrorKind::InvalidArgument && e.message.contains("4096"), "{e:?}");
}

/// What a reply cannot be is refused in words, before anything runs.
#[test]
fn what_a_reply_cannot_be_is_refused() {
    let m = model_saying(&[1]);
    let d = GenerateOptions::default();
    let refused = |p: Prompt<'_>, o: &GenerateOptions| m.generate(p, o, |_| true).unwrap_err();
    for (e, words) in [
        (refused(Prompt::Tokens(&[]), &d), "no tokens"),
        (refused(Prompt::Tokens(&[1; 1024]), &d), "context holds 1024"),
        (refused(Prompt::Tokens(&[1, 9999]), &d), "9999"),
        (refused(Prompt::Chat(&[]), &d), "no messages"),
        (refused(Prompt::Text("hello"), &GenerateOptions { max_tokens: 0, ..d.clone() }), "max_tokens"),
        (refused(Prompt::Text("hello"), &GenerateOptions { temperature: Some(-1.0), ..d.clone() }), "temperature"),
        (refused(Prompt::Text("hello"), &GenerateOptions { top_p: Some(0.0), ..d.clone() }), "top_p"),
        (refused(Prompt::Text("hello"), &GenerateOptions { min_p: Some(2.0), ..d.clone() }), "min_p"),
    ] {
        assert!(e.kind == ErrorKind::InvalidArgument && e.message.contains(words), "{e:?} ({words})");
    }
    assert_eq!(m.generate(Prompt::Text("hello"), &d, |_| true).unwrap().finish, Finish::Stop);
}

/// An open's options are checked before anything starts; a model that is not there fails in words after the first stage is heard; a callback that says
/// stop at once ends the open as cancelled.
#[test]
fn an_open_is_checked_heard_and_stopped() {
    let o = OpenOptions::default();
    let invalid = |m: &str, o: &OpenOptions| Model::open(m, o, |_| true).err().unwrap();
    for (e, words) in [
        (invalid(" ", &o), "no model"),
        (invalid("org/name", &OpenOptions { context: Some(0), ..o.clone() }), "context of 0"),
        (invalid("org/name", &OpenOptions { device: Some(-2), ..o.clone() }), "device -2"),
        (invalid("org/name", &OpenOptions { level: Some("wren!".into()), ..o.clone() }), "level"),
        (invalid("org/name:wren", &OpenOptions { level: Some("wren".into()), ..o.clone() }), "give it once"),
    ] {
        assert!(e.kind == ErrorKind::InvalidArgument && e.message.contains(words), "{e:?} ({words})");
    }
    let empty = std::env::temp_dir().join(format!("glyd-embed-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let dir = empty.to_string_lossy().to_string();
    let mut heard = Vec::new();
    let e = Model::open(&dir, &o, |p| {
        heard.push(*p);
        true
    })
    .err()
    .unwrap();
    assert!(e.kind == ErrorKind::Failed && !e.message.is_empty(), "{e:?}");
    assert_eq!(heard.first(), Some(&LoadProgress { stage: LoadStage::Files, bytes_done: 0, bytes_total: 0 }));
    let e = Model::open(&dir, &o, |_| false).err().unwrap();
    assert_eq!((e.kind, e.message.as_str()), (ErrorKind::Cancelled, crate::load_watch::STOPPED));
    let _ = std::fs::remove_dir_all(&empty);
}

// ---- the C interface ----------------------------------------------------------------------------------------------------------------------------------

fn last_error() -> String {
    // SAFETY: the library's string, read before this thread's next call.
    unsafe { CStr::from_ptr(glyd_engine_last_error()) }.to_string_lossy().into_owned()
}

/// A model as the C interface hands one out.
fn handle(m: Model) -> *mut glyd_engine_model {
    Box::into_raw(Box::new(m)) as *mut glyd_engine_model
}

/// What a C callback heard: the events' kinds, tokens and texts, and the token after which it says stop (0: never).
struct Seen {
    events: Vec<(u32, u32, String, u64, u64)>,
    stop_after: usize,
}

unsafe extern "C" fn on_event(e: *const glyd_engine_event, user: *mut c_void) -> c_int {
    let (e, seen) = (&*e, &mut *(user as *mut Seen));
    let text = std::slice::from_raw_parts(e.text as *const u8, e.text_len);
    assert_eq!(*e.text.add(e.text_len), 0, "the text has a NUL after it");
    seen.events.push((e.kind, e.token, String::from_utf8(text.to_vec()).unwrap(), e.prompt_done, e.prompt_total));
    let tokens = seen.events.iter().filter(|x| x.0 == GLYD_ENGINE_EVENT_TOKEN).count();
    (seen.stop_after == 0 || tokens < seen.stop_after) as c_int
}

unsafe extern "C" fn stop_at_once(_: *const glyd_engine_load_progress, user: *mut c_void) -> c_int {
    *(user as *mut u32) += 1;
    0
}

/// A C program's calls: the version, a reply streamed and one stopped from its callback, a conversation, tokens and text with their sizes asked first, and
/// every refusal of what is not given (NULL, not UTF-8, a buffer too small), each with its words as the last error.
#[test]
fn a_c_program_runs_a_model() {
    assert_eq!(unsafe { CStr::from_ptr(glyd_engine_version()) }.to_str().unwrap(), version());
    assert_eq!((glyd_engine_abi_version(), GLYD_ENGINE_ABI_VERSION), (ABI_VERSION, ABI_VERSION));
    let m = handle(model_saying(&[3, 4, 1, 2]));
    unsafe {
        assert_eq!(glyd_engine_context(m), 1024);
        assert_eq!(glyd_engine_context(std::ptr::null()), 0);
        let prompt = CString::new("hello world").unwrap();
        let mut seen = Seen { events: Vec::new(), stop_after: 0 };
        let mut out = glyd_engine_generation::default();
        let o = glyd_engine_generate_options_default();
        let r = glyd_engine_generate(m, prompt.as_ptr(), &o, Some(on_event), &mut seen as *mut Seen as *mut c_void, &mut out);
        assert_eq!((r, last_error().as_str()), (GLYD_ENGINE_OK, ""));
        assert_eq!(out, glyd_engine_generation { finish: GLYD_ENGINE_FINISH_STOP, prompt_tokens: 2, completion_tokens: 4 });
        let tokens: Vec<(u32, &str)> = seen.events.iter().filter(|e| e.0 == GLYD_ENGINE_EVENT_TOKEN).map(|e| (e.1, e.2.as_str())).collect();
        assert_eq!(tokens, vec![(3, "sky"), (4, "blue"), (1, "hello"), (2, "world")]);
        assert_eq!(seen.events.first().map(|e| (e.0, e.4)), Some((GLYD_ENGINE_EVENT_PROMPT, 2)));
        // (stopped from the callback at its second token; NULL options are the defaults, a NULL out is not written)
        let mut seen = Seen { events: Vec::new(), stop_after: 2 };
        let r = glyd_engine_generate(m, prompt.as_ptr(), std::ptr::null(), Some(on_event), &mut seen as *mut Seen as *mut c_void, &mut out);
        assert_eq!((r, out.finish, out.completion_tokens), (GLYD_ENGINE_OK, GLYD_ENGINE_FINISH_CANCELLED, 2));
        assert_eq!(glyd_engine_generate(m, prompt.as_ptr(), std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()), GLYD_ENGINE_OK);
        // (a conversation)
        let (role, content) = (CString::new("user").unwrap(), CString::new("sky").unwrap());
        let turns = [glyd_engine_message { role: role.as_ptr(), content: content.as_ptr() }];
        assert_eq!(glyd_engine_chat(m, turns.as_ptr(), 1, std::ptr::null(), None, std::ptr::null_mut(), &mut out), GLYD_ENGINE_OK);
        assert_eq!((out.finish, out.prompt_tokens), (GLYD_ENGINE_FINISH_STOP, 5));
        // (tokens: the count asked with no room, then written)
        let text = "hello <|im_end|> world";
        let (mut ids, mut n) = ([0u32; 3], 0usize);
        let r = glyd_engine_tokenize(m, text.as_ptr() as *const c_char, text.len(), 0, std::ptr::null_mut(), 0, &mut n);
        assert_eq!((r, n), (GLYD_ENGINE_TOO_SMALL, 3));
        assert!(last_error().contains("3 tokens"), "{}", last_error());
        assert_eq!(glyd_engine_tokenize(m, text.as_ptr() as *const c_char, text.len(), 0, ids.as_mut_ptr(), 3, &mut n), GLYD_ENGINE_OK);
        assert_eq!(ids, [1, 6, 2]);
        // (text: its length asked, then written with a NUL)
        let (mut buf, mut len) = ([0 as c_char; 32], 0usize);
        assert_eq!(glyd_engine_detokenize(m, ids.as_ptr(), 3, 1, buf.as_mut_ptr(), 4, &mut len), GLYD_ENGINE_TOO_SMALL);
        assert_eq!(len, "helloworld".len());
        assert_eq!(glyd_engine_detokenize(m, ids.as_ptr(), 3, 1, buf.as_mut_ptr(), 11, &mut len), GLYD_ENGINE_OK);
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "helloworld");
        // (what is not given, or not text)
        let bad = [0xffu8, 0];
        let mut out_m: *mut glyd_engine_model = std::ptr::null_mut();
        // (each call's words read before the next call: they are the thread's last error)
        let calls: [(&mut dyn FnMut() -> c_int, &str); 8] = [
            (
                &mut || glyd_engine_generate(std::ptr::null(), prompt.as_ptr(), std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()),
                "model is NULL",
            ),
            (&mut || glyd_engine_generate(m, std::ptr::null(), std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()), "prompt is NULL"),
            (&mut || glyd_engine_generate(m, bad.as_ptr() as *const c_char, std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()), "not UTF-8"),
            (&mut || glyd_engine_chat(m, std::ptr::null(), 2, std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()), "messages is NULL"),
            (&mut || glyd_engine_tokenize(m, text.as_ptr() as *const c_char, text.len(), 0, std::ptr::null_mut(), 0, std::ptr::null_mut()), "count is NULL"),
            (&mut || glyd_engine_detokenize(m, [9999u32].as_ptr(), 1, 0, buf.as_mut_ptr(), 32, &mut len), "9999"),
            (&mut || glyd_engine_open(std::ptr::null(), std::ptr::null(), None, std::ptr::null_mut(), &mut out_m), "model is NULL"),
            (&mut || glyd_engine_open(prompt.as_ptr(), std::ptr::null(), None, std::ptr::null_mut(), std::ptr::null_mut()), "out is NULL"),
        ];
        for (call, words) in calls {
            assert_eq!(call(), GLYD_ENGINE_INVALID_ARGUMENT, "{words}");
            assert!(last_error().contains(words), "{} ({words})", last_error());
        }
        // (a zeroed options struct is not the defaults: a top_p of 0 is refused)
        let zero = glyd_engine_generate_options { max_tokens: 4, temperature: 0.0, top_p: 0.0, top_k: 0, min_p: 0.0, thinking: 0, seed: 0 };
        assert_eq!(glyd_engine_generate(m, prompt.as_ptr(), &zero, None, std::ptr::null_mut(), std::ptr::null_mut()), GLYD_ENGINE_INVALID_ARGUMENT);
        glyd_engine_close(m);
        glyd_engine_close(std::ptr::null_mut());
    }
}

/// An open from C: a model that is not there fails with its words, and a load callback that says stop ends it as cancelled (its out NULL either way).
#[test]
fn a_c_open_fails_or_is_stopped() {
    let empty = std::env::temp_dir().join(format!("glyd-embed-c-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let dir = CString::new(empty.to_string_lossy().as_bytes()).unwrap();
    unsafe {
        let mut out = std::ptr::NonNull::<glyd_engine_model>::dangling().as_ptr();
        assert_eq!(glyd_engine_open(dir.as_ptr(), std::ptr::null(), None, std::ptr::null_mut(), &mut out), GLYD_ENGINE_ERROR);
        assert!(out.is_null() && !last_error().is_empty());
        let mut calls = 0u32;
        let o = glyd_engine_open_options { level: c"wren".as_ptr(), context: 4096, device: 0 };
        let r = glyd_engine_open(dir.as_ptr(), &o, Some(stop_at_once), &mut calls as *mut u32 as *mut c_void, &mut out);
        assert_eq!((r, calls, out.is_null()), (GLYD_ENGINE_CANCELLED, 1, true));
        assert_eq!(last_error(), crate::load_watch::STOPPED);
    }
    let _ = std::fs::remove_dir_all(&empty);
}

/// A panic in the library is caught at the boundary and said as the last error.
#[test]
fn a_panic_does_not_cross_the_boundary() {
    assert_eq!(guard(|| panic!("a bug")), GLYD_ENGINE_PANIC);
    assert!(last_error().contains("a bug"), "{}", last_error());
    assert_eq!(guard(|| Ok(GLYD_ENGINE_OK)), GLYD_ENGINE_OK);
    assert_eq!(last_error(), "");
}

// ---- the header ---------------------------------------------------------------------------------------------------------------------------------------

const HEADER: &str = include_str!("../../../include/glyd_engine.h");
const INTERFACE: &str = include_str!("c.rs");

/// A type of the C interface as the header spells it, spaces taken out (`*const c_char` is `constchar*`).
fn c_type(rust: &str) -> String {
    let t = rust.trim();
    if let Some(p) = t.strip_prefix("*mut ") {
        return format!("{}*", c_type(p));
    }
    if let Some(p) = t.strip_prefix("*const ") {
        return format!("const{}*", c_type(p));
    }
    match t {
        "c_char" => "char",
        "c_int" => "int",
        "c_void" | "()" => "void",
        "u32" => "uint32_t",
        "i32" => "int32_t",
        "u64" => "uint64_t",
        "usize" => "size_t",
        "f32" => "float",
        other => other,
    }
    .to_string()
}

/// A declaration's parameters (`name: type, ...`) as C types.
fn rust_params(p: &str) -> String {
    p.split(',').filter(|x| !x.trim().is_empty()).map(|x| c_type(x.split_once(':').map_or(x, |y| y.1))).collect::<Vec<_>>().join(",")
}

/// The C interface's declarations (src/library/c.rs), one line each: its constants, structs, callbacks and functions (each function `#[no_mangle]`).
fn rust_declarations(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for l in src.lines().map(str::trim) {
        if let Some(rest) = l.strip_prefix("pub const GLYD_ENGINE_") {
            let (name, value) = (rest.split(':').next().unwrap(), l.rsplit('=').next().unwrap().trim().trim_end_matches(';'));
            out.push(format!("const GLYD_ENGINE_{name} {value}"));
        }
        if let Some(rest) = l.strip_prefix("pub type glyd_engine_") {
            let (name, ty) = rest.split_once(" = ").unwrap();
            let inner = ty.trim_end_matches(';').strip_prefix("Option<unsafe extern \"C\" fn(").unwrap().strip_suffix('>').unwrap();
            let (params, ret) = inner.rsplit_once(") -> ").unwrap();
            out.push(format!("callback glyd_engine_{name}({})->{}", rust_params(params), c_type(ret)));
        }
    }
    let mut rest = src;
    while let Some(i) = rest.find("#[repr(C)]") {
        let s = &rest[i..];
        let at = s.find("pub struct ").unwrap() + "pub struct ".len();
        let (name, body) = s[at..].split_once(" {").unwrap();
        let body = &body[..body.find('}').unwrap()];
        let fields: Vec<String> = body
            .split(',')
            .map(str::trim)
            .filter_map(|f| f.strip_prefix("pub "))
            .map(|f| {
                let (n, t) = f.split_once(':').unwrap();
                format!("{} {}", c_type(t), n.trim())
            })
            .collect();
        out.push(if fields.is_empty() { format!("struct {name} opaque") } else { format!("struct {name}{{{}}}", fields.join(";")) });
        rest = &s[at..];
    }
    let mut rest = src;
    while let Some(i) = rest.find("extern \"C\" fn glyd_engine_") {
        let attrs = rest[..i].trim_end().trim_end_matches("unsafe").trim_end().trim_end_matches("pub").trim_end();
        let s = &rest[i + "extern \"C\" fn ".len()..];
        let open = s.find('(').unwrap();
        let close = open + s[open..].find(')').unwrap();
        let ret = s[close + 1..s.find('{').unwrap()].trim();
        let ret = ret.strip_prefix("->").map_or("()", str::trim);
        let name = &s[..open];
        out.push(format!(
            "fn {name}({})->{}{}",
            rust_params(&s[open + 1..close]),
            c_type(ret),
            if attrs.ends_with("#[no_mangle]") { "" } else { " (not #[no_mangle])" }
        ));
        rest = &s[close..];
    }
    out.sort();
    out
}

/// The header's declarations in the same lines as `rust_declarations` (its comments and the C++ guard left out).
fn header_declarations(h: &str) -> Vec<String> {
    let mut text = String::new();
    let mut rest = h;
    while let Some(i) = rest.find("/*") {
        text.push_str(&rest[..i]);
        rest = &rest[i + rest[i..].find("*/").expect("a comment of the header is not closed") + 2..];
    }
    text.push_str(rest);
    let mut out = Vec::new();
    let mut code = String::new();
    for l in text.lines().map(|l| l.split("//").next().unwrap().trim()) {
        if let Some(d) = l.strip_prefix("#define GLYD_ENGINE_") {
            if let Some((name, value)) = d.split_once(char::is_whitespace) {
                out.push(format!("const GLYD_ENGINE_{name} {}", value.trim().trim_end_matches('u')));
            }
        } else if !l.starts_with('#') && l != "extern \"C\" {" && l != "}" {
            code.push_str(l);
            code.push(' ');
        }
    }
    // (a parameter or a field: its type with the spaces taken out, its name after it where it has one)
    let typed = |p: &str| -> (String, String) {
        let p = p.trim();
        let name_at = p.rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
        (p[..name_at].replace(' ', ""), p[name_at..].to_string())
    };
    let params = |p: &str| -> String {
        if p.trim() == "void" {
            return String::new();
        }
        p.split(',').map(|x| typed(x).0).collect::<Vec<_>>().join(",")
    };
    let mut rest = code.as_str();
    let mut statements = Vec::new();
    while let Some(i) = rest.find("typedef struct ") {
        statements.extend(rest[..i].split(';').map(str::to_string));
        let s = &rest[i + "typedef struct ".len()..];
        let end = s.find(';').unwrap();
        match s.find('{').filter(|&b| b < end) {
            Some(b) => {
                let close = s.find('}').unwrap();
                let fields: Vec<String> = s[b + 1..close]
                    .split(';')
                    .filter(|f| !f.trim().is_empty())
                    .map(|f| {
                        let (t, n) = typed(f);
                        format!("{t} {n}")
                    })
                    .collect();
                out.push(format!("struct {}{{{}}}", s[..b].trim(), fields.join(";")));
                rest = &s[close + s[close..].find(';').unwrap() + 1..];
            }
            None => {
                out.push(format!("struct {} opaque", s[..end].split_whitespace().next().unwrap()));
                rest = &s[end + 1..];
            }
        }
    }
    statements.extend(rest.split(';').map(str::to_string));
    for st in statements.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        if let Some(t) = st.strip_prefix("typedef ") {
            let (ret, after) = t.split_once("(*").unwrap();
            let (name, ps) = after.split_once(")(").unwrap();
            out.push(format!("callback {name}({})->{}", params(ps.trim_end_matches(')')), ret.replace(' ', "")));
        } else {
            let open = st.find('(').unwrap_or_else(|| panic!("not a declaration of the interface: {st}"));
            let (ret, name) = typed(&st[..open]);
            out.push(format!("fn {name}({})->{ret}", params(&st[open + 1..st.rfind(')').unwrap()])));
        }
    }
    out.sort();
    out
}

/// Where the header and the C interface differ: what one declares and the other does not, or declares otherwise.
fn header_differences(header: &str, rust: &str) -> Vec<String> {
    let (h, r) = (header_declarations(header), rust_declarations(rust));
    let mut d: Vec<String> = h.iter().filter(|x| !r.contains(x)).map(|x| format!("the header: {x}")).collect();
    d.extend(r.iter().filter(|x| !h.contains(x)).map(|x| format!("src/library/c.rs: {x}")));
    d
}

/// include/glyd_engine.h is the C interface: every function the library exports (`#[no_mangle]`), every struct with its fields in order, every callback and
/// every constant, with the same types, and nothing else; GLYD_ENGINE_ABI_VERSION is `ABI_VERSION`. A header that drifts is caught.
#[test]
fn the_header_is_the_c_interface() {
    let (h, r) = (header_declarations(HEADER), rust_declarations(INTERFACE));
    assert!(r.iter().filter(|d| d.starts_with("fn ")).count() == 13 && r.iter().filter(|d| d.starts_with("struct ")).count() == 7, "{r:#?}");
    assert_eq!(header_differences(HEADER, INTERFACE), Vec::<String>::new(), "\nthe header's:\n{h:#?}\nthe interface's:\n{r:#?}");
    assert!(h.contains(&format!("const GLYD_ENGINE_ABI_VERSION {ABI_VERSION}")));
    for (from, to) in [
        ("glyd_engine_tokenize(", "glyd_engine_tokenise("),
        ("uint64_t bytes_total;", "uint32_t bytes_total;"),
        ("#define GLYD_ENGINE_TOO_SMALL 4", "#define GLYD_ENGINE_TOO_SMALL 6"),
        ("size_t text_len,", "size_t text_len, int extra,"),
    ] {
        assert!(HEADER.contains(from), "{from}");
        assert!(!header_differences(&HEADER.replacen(from, to, 1), INTERFACE).is_empty(), "{from} -> {to} was not caught");
    }
    assert!(!header_differences(
        HEADER,
        &INTERFACE.replacen("#[no_mangle]\npub unsafe extern \"C\" fn glyd_engine_close", "pub unsafe extern \"C\" fn glyd_engine_close", 1)
    )
    .is_empty());
}

/// The header compiles as C99 and as C++, with every warning an error, and the C example program over it compiles as C (where this computer has `cc` and
/// `c++`; a computer with neither says so and passes).
#[test]
fn the_header_compiles_as_c_and_cpp() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let include = format!("{root}/include");
    let example = format!("{root}/glyd-engine-c/examples/generate.c");
    let dir = std::env::temp_dir().join(format!("glyd-embed-header-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cpp = dir.join("header.cpp");
    std::fs::write(&cpp, "#include \"glyd_engine.h\"\nint main() { return glyd_engine_abi_version() == GLYD_ENGINE_ABI_VERSION ? 0 : 1; }\n").unwrap();
    for (cc, std, file) in [("cc", "-std=c99", example.as_str()), ("c++", "-std=c++11", cpp.to_str().unwrap())] {
        let Ok(out) = std::process::Command::new(cc).args([std, "-Wall", "-Wextra", "-pedantic", "-Werror", "-fsyntax-only", "-I", &include, file]).output()
        else {
            eprintln!("no {cc} here: the header is not compiled with it");
            continue;
        };
        assert!(out.status.success(), "{cc} {file}:\n{}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
