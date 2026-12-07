//! The C interface of the engine as a library: `embed`'s functions behind `extern "C"`, declared in include/glyd_engine.h (the test
//! `the_header_is_the_c_interface` holds the two to each other: every function, struct, callback and constant, with its types). The C library
//! (glyd-engine-c) is built of this file, taken by its path; the engine's tests build it as well and call it as a C program does.
//!
//! At the boundary: a panic is caught and said (GLYD_ENGINE_PANIC, its words the thread's last error); a model is an opaque pointer that
//! `glyd_engine_close` alone frees; a string given is UTF-8, NUL-terminated or of the length given beside it, as the header says of each; a string
//! the library gives is its own, valid for as long as the header says.

#![allow(non_camel_case_types)]

use super::{ChatMessage, Error, ErrorKind, Event, Finish, GenerateOptions, LoadStage, Model, OpenOptions, Prompt};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// `library::ABI_VERSION`, as the header has it.
pub const GLYD_ENGINE_ABI_VERSION: u32 = 1;

pub const GLYD_ENGINE_OK: c_int = 0;
pub const GLYD_ENGINE_ERROR: c_int = 1;
pub const GLYD_ENGINE_CANCELLED: c_int = 2;
pub const GLYD_ENGINE_INVALID_ARGUMENT: c_int = 3;
pub const GLYD_ENGINE_TOO_SMALL: c_int = 4;
pub const GLYD_ENGINE_PANIC: c_int = 5;

pub const GLYD_ENGINE_STAGES: u32 = 3;
pub const GLYD_ENGINE_STAGE_FILES: u32 = 1;
pub const GLYD_ENGINE_STAGE_WEIGHTS: u32 = 2;
pub const GLYD_ENGINE_STAGE_READY: u32 = 3;

pub const GLYD_ENGINE_EVENT_PROMPT: u32 = 1;
pub const GLYD_ENGINE_EVENT_TOKEN: u32 = 2;

pub const GLYD_ENGINE_FINISH_STOP: u32 = 1;
pub const GLYD_ENGINE_FINISH_LENGTH: u32 = 2;
pub const GLYD_ENGINE_FINISH_CANCELLED: u32 = 3;

/// A model open: a `Model` behind it, never read through this type.
#[repr(C)]
pub struct glyd_engine_model {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct glyd_engine_open_options {
    pub level: *const c_char,
    pub context: u32,
    pub device: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct glyd_engine_generate_options {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub thinking: i32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct glyd_engine_load_progress {
    pub stage: u32,
    pub stages: u32,
    pub stage_name: *const c_char,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct glyd_engine_event {
    pub kind: u32,
    pub token: u32,
    pub text: *const c_char,
    pub text_len: usize,
    pub prompt_done: u64,
    pub prompt_total: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct glyd_engine_message {
    pub role: *const c_char,
    pub content: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct glyd_engine_generation {
    pub finish: u32,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

pub type glyd_engine_load_callback = Option<unsafe extern "C" fn(progress: *const glyd_engine_load_progress, user: *mut c_void) -> c_int>;
pub type glyd_engine_event_callback = Option<unsafe extern "C" fn(event: *const glyd_engine_event, user: *mut c_void) -> c_int>;

thread_local! {
    /// The words of the last call on this thread that failed ("" after one that did not).
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last(words: &str) {
    LAST.with(|l| *l.borrow_mut() = CString::new(words.replace('\0', " ")).unwrap_or_default());
}

/// A call's failure: its status and its words.
type Failure = (c_int, String);

fn invalid(words: impl Into<String>) -> Failure {
    (GLYD_ENGINE_INVALID_ARGUMENT, words.into())
}

fn status(e: Error) -> Failure {
    let code = match e.kind {
        ErrorKind::Cancelled => GLYD_ENGINE_CANCELLED,
        ErrorKind::InvalidArgument => GLYD_ENGINE_INVALID_ARGUMENT,
        ErrorKind::Failed => GLYD_ENGINE_ERROR,
    };
    (code, e.message)
}

/// `f` run with a panic caught: its status, its words kept as the thread's last error.
pub(crate) fn guard(f: impl FnOnce() -> Result<c_int, Failure>) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(code)) => {
            set_last("");
            code
        }
        Ok(Err((code, words))) => {
            set_last(&words);
            code
        }
        Err(p) => {
            let words = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
            set_last(&format!("a panic in the library: {words}"));
            GLYD_ENGINE_PANIC
        }
    }
}

/// A NUL-terminated UTF-8 string given, `what` naming it in the words of a refusal.
unsafe fn text_in<'a>(p: *const c_char, what: &str) -> Result<&'a str, Failure> {
    if p.is_null() {
        return Err(invalid(format!("{what} is NULL")));
    }
    CStr::from_ptr(p).to_str().map_err(|_| invalid(format!("{what} is not UTF-8")))
}

unsafe fn model_in<'a>(m: *const glyd_engine_model) -> Result<&'a Model, Failure> {
    if m.is_null() {
        return Err(invalid("model is NULL"));
    }
    Ok(&*(m as *const Model))
}

fn stage_name(s: LoadStage) -> *const c_char {
    match s {
        LoadStage::Files => c"files".as_ptr(),
        LoadStage::Weights => c"weights".as_ptr(),
        LoadStage::Ready => c"ready".as_ptr(),
    }
}

/// The engine's version, NUL-terminated ("0.37.0"): the library's own, for as long as it is loaded.
#[no_mangle]
pub extern "C" fn glyd_engine_version() -> *const c_char {
    static V: std::sync::OnceLock<CString> = std::sync::OnceLock::new();
    V.get_or_init(|| CString::new(super::version()).unwrap_or_default()).as_ptr()
}

#[no_mangle]
pub extern "C" fn glyd_engine_abi_version() -> u32 {
    GLYD_ENGINE_ABI_VERSION
}

/// The words of the last call of this thread that failed, NUL-terminated UTF-8 ("" after one that did not): valid until this thread's next call.
#[no_mangle]
pub extern "C" fn glyd_engine_last_error() -> *const c_char {
    LAST.with(|l| l.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn glyd_engine_gpu_bytes() -> u64 {
    super::gpu_bytes()
}

#[no_mangle]
pub extern "C" fn glyd_engine_open_options_default() -> glyd_engine_open_options {
    glyd_engine_open_options { level: std::ptr::null(), context: 0, device: -1 }
}

#[no_mangle]
pub extern "C" fn glyd_engine_generate_options_default() -> glyd_engine_generate_options {
    let d = GenerateOptions::default();
    glyd_engine_generate_options { max_tokens: d.max_tokens as u32, temperature: -1.0, top_p: -1.0, top_k: -1, min_p: -1.0, thinking: -1, seed: 0 }
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_open(
    model: *const c_char,
    options: *const glyd_engine_open_options,
    on_load: glyd_engine_load_callback,
    user: *mut c_void,
    out: *mut *mut glyd_engine_model,
) -> c_int {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        *out = std::ptr::null_mut();
        let name = text_in(model, "model")?;
        let o = if options.is_null() { glyd_engine_open_options_default() } else { *options };
        let level = if o.level.is_null() { None } else { Some(text_in(o.level, "options.level")?.to_string()) };
        let opts = OpenOptions { level, context: (o.context > 0).then_some(o.context as usize), device: (o.device >= 0).then_some(o.device) };
        let m = Model::open(name, &opts, |p| match on_load {
            None => true,
            Some(f) => {
                let c = glyd_engine_load_progress {
                    stage: p.stage.index(),
                    stages: LoadStage::COUNT,
                    stage_name: stage_name(p.stage),
                    bytes_done: p.bytes_done,
                    bytes_total: p.bytes_total,
                };
                f(&c, user) != 0
            }
        })
        .map_err(status)?;
        *out = Box::into_raw(Box::new(m)) as *mut glyd_engine_model;
        Ok(GLYD_ENGINE_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_close(model: *mut glyd_engine_model) {
    if model.is_null() {
        return;
    }
    guard(|| {
        drop(Box::from_raw(model as *mut Model));
        Ok(GLYD_ENGINE_OK)
    });
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_context(model: *const glyd_engine_model) -> u32 {
    match model_in(model) {
        Ok(m) => catch_unwind(AssertUnwindSafe(|| m.context() as u32)).unwrap_or(0),
        Err(_) => 0,
    }
}

/// The options given, or the defaults where none are: a negative value is the model's own default.
unsafe fn generate_options(o: *const glyd_engine_generate_options) -> GenerateOptions {
    let o = if o.is_null() { glyd_engine_generate_options_default() } else { *o };
    GenerateOptions {
        max_tokens: o.max_tokens as usize,
        temperature: (o.temperature >= 0.0 || o.temperature.is_nan()).then_some(o.temperature),
        top_p: (o.top_p >= 0.0 || o.top_p.is_nan()).then_some(o.top_p),
        top_k: (o.top_k >= 0).then_some(o.top_k as usize),
        min_p: (o.min_p >= 0.0 || o.min_p.is_nan()).then_some(o.min_p),
        seed: (o.seed != 0).then_some(o.seed),
        thinking: (o.thinking >= 0).then_some(o.thinking > 0),
    }
}

/// A reply to `prompt` on `model`, its events given to `on_event`, how it ended written to `out` (where it is not NULL).
unsafe fn reply(
    model: *const glyd_engine_model,
    prompt: Prompt<'_>,
    options: *const glyd_engine_generate_options,
    on_event: glyd_engine_event_callback,
    user: *mut c_void,
    out: *mut glyd_engine_generation,
) -> Result<c_int, Failure> {
    let m = model_in(model)?;
    let o = generate_options(options);
    // (a token's text with a NUL after it, for the length of the call)
    let mut text: Vec<u8> = Vec::new();
    let g = m
        .generate(prompt, &o, |e| {
            let Some(f) = on_event else { return true };
            let ev = match e {
                Event::Prompt { done, total } => glyd_engine_event {
                    kind: GLYD_ENGINE_EVENT_PROMPT,
                    token: 0,
                    text: c"".as_ptr(),
                    text_len: 0,
                    prompt_done: done as u64,
                    prompt_total: total as u64,
                },
                Event::Token { id, text: t } => {
                    text.clear();
                    text.extend_from_slice(t.as_bytes());
                    text.push(0);
                    glyd_engine_event {
                        kind: GLYD_ENGINE_EVENT_TOKEN,
                        token: id,
                        text: text.as_ptr() as *const c_char,
                        text_len: t.len(),
                        prompt_done: 0,
                        prompt_total: 0,
                    }
                }
            };
            f(&ev, user) != 0
        })
        .map_err(status)?;
    if !out.is_null() {
        let finish = match g.finish {
            Finish::Stop => GLYD_ENGINE_FINISH_STOP,
            Finish::Length => GLYD_ENGINE_FINISH_LENGTH,
            Finish::Cancelled => GLYD_ENGINE_FINISH_CANCELLED,
        };
        *out = glyd_engine_generation { finish, prompt_tokens: g.prompt_tokens as u32, completion_tokens: g.completion_tokens as u32 };
    }
    Ok(GLYD_ENGINE_OK)
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_generate(
    model: *const glyd_engine_model,
    prompt: *const c_char,
    options: *const glyd_engine_generate_options,
    on_event: glyd_engine_event_callback,
    user: *mut c_void,
    out: *mut glyd_engine_generation,
) -> c_int {
    guard(|| reply(model, Prompt::Text(text_in(prompt, "prompt")?), options, on_event, user, out))
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_chat(
    model: *const glyd_engine_model,
    messages: *const glyd_engine_message,
    count: usize,
    options: *const glyd_engine_generate_options,
    on_event: glyd_engine_event_callback,
    user: *mut c_void,
    out: *mut glyd_engine_generation,
) -> c_int {
    guard(|| {
        if messages.is_null() && count > 0 {
            return Err(invalid("messages is NULL"));
        }
        let given = if count == 0 { &[][..] } else { std::slice::from_raw_parts(messages, count) };
        let mut turns = Vec::with_capacity(count);
        for (i, m) in given.iter().enumerate() {
            turns.push(ChatMessage { role: text_in(m.role, &format!("messages[{i}].role"))?, content: text_in(m.content, &format!("messages[{i}].content"))? });
        }
        reply(model, Prompt::Chat(&turns), options, on_event, user, out)
    })
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_tokenize(
    model: *const glyd_engine_model,
    text: *const c_char,
    text_len: usize,
    add_special: c_int,
    tokens: *mut u32,
    capacity: usize,
    count: *mut usize,
) -> c_int {
    guard(|| {
        let m = model_in(model)?;
        if count.is_null() {
            return Err(invalid("count is NULL"));
        }
        if text.is_null() && text_len > 0 {
            return Err(invalid("text is NULL"));
        }
        let bytes = if text_len == 0 { &[][..] } else { std::slice::from_raw_parts(text as *const u8, text_len) };
        let text = std::str::from_utf8(bytes).map_err(|e| invalid(format!("text is not UTF-8 ({e})")))?;
        let ids = m.tokenize(text, add_special != 0).map_err(status)?;
        *count = ids.len();
        if ids.len() > capacity {
            return Err((GLYD_ENGINE_TOO_SMALL, format!("{} tokens, where tokens holds {capacity}", ids.len())));
        }
        if !ids.is_empty() {
            if tokens.is_null() {
                return Err(invalid("tokens is NULL"));
            }
            std::ptr::copy_nonoverlapping(ids.as_ptr(), tokens, ids.len());
        }
        Ok(GLYD_ENGINE_OK)
    })
}

#[no_mangle]
pub unsafe extern "C" fn glyd_engine_detokenize(
    model: *const glyd_engine_model,
    tokens: *const u32,
    count: usize,
    skip_special: c_int,
    text: *mut c_char,
    capacity: usize,
    length: *mut usize,
) -> c_int {
    guard(|| {
        let m = model_in(model)?;
        if length.is_null() {
            return Err(invalid("length is NULL"));
        }
        if tokens.is_null() && count > 0 {
            return Err(invalid("tokens is NULL"));
        }
        let ids = if count == 0 { &[][..] } else { std::slice::from_raw_parts(tokens, count) };
        let s = m.detokenize(ids, skip_special != 0).map_err(status)?;
        *length = s.len();
        if s.len() >= capacity {
            return Err((GLYD_ENGINE_TOO_SMALL, format!("{} bytes and a NUL, where text holds {capacity}", s.len())));
        }
        if text.is_null() {
            return Err(invalid("text is NULL"));
        }
        std::ptr::copy_nonoverlapping(s.as_ptr(), text as *mut u8, s.len());
        *text.add(s.len()) = 0;
        Ok(GLYD_ENGINE_OK)
    })
}
