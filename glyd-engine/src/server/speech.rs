//! Speech to text over OpenAI's routes (#596): `POST /v1/audio/transcriptions` and `POST /v1/audio/translations`, a form (multipart/form-data) with the file
//! of audio and what is asked of it. The file is read as a waveform and cut into pieces at quiet places (src/listen.rs); each piece is a chat of one turn with
//! the model served, its clip and one line that says what to write, so the pieces go the way every clip of a chat goes: the audio tower, the media budget, the
//! prompt's tokens counted by the planner and the scheduler. The pieces are asked one after another, and their texts joined are the answer.
//!
//! The file is an upload: its size is the body's bound and `audio::MAX_BYTES`, its form is read within bounds of its own (`form`), its name is never used, and no
//! address is fetched for it. A model with no audio tower refuses the request in words, before its form is read.

use super::{body_of, client_gone, drive, error_body, jstr, prompt_status, respond_with, retry_headers, sse_comment, start_chat, Started, Tracked, WAIT_TICK};
use super::{media, Job, Out, Refused, Req, Shared};
use crate::choice::Choice;
use crate::conn::Conn;
use crate::listen;
use glyd_gpu::json::Value;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{RecvTimeoutError, Sender};

/// The routes, the transcription's first.
pub(crate) const PATHS: [&str; 2] = ["/v1/audio/transcriptions", "/v1/audio/translations"];

/// What a model that reads no audio says.
const NO_EAR: &str =
    "this model reads no audio, so it cannot write speech down: serve a model of a family that has an audio tower (glyd serve MODEL; the Muse \
     Spark family has one), or send this model text. GET /v1/glyd/info says what a model reads, in modalities";

/// The most parts a form may have, the most bytes of a part's headers, and the most of a field that is not the file.
const MOST_PARTS: usize = 64;
const MOST_HEADER: usize = 8 << 10;
const MOST_FIELD: usize = 64 << 10;

/// The tokens a piece's text may take: these many for a piece of any length (the family's short thinking among them), and these for each second of it (SGLang's
/// bound of a transcription is 15 a second and 448 at least).
const LEAST_TOKENS: usize = 1024;
const TOKENS_A_SECOND: usize = 15;

/// The languages that OpenAI's route takes, by their codes of ISO 639-1, and the names a model is told them by.
const LANGUAGES: &[(&str, &str)] = &[
    ("af", "Afrikaans"),
    ("ar", "Arabic"),
    ("az", "Azerbaijani"),
    ("be", "Belarusian"),
    ("bg", "Bulgarian"),
    ("bs", "Bosnian"),
    ("ca", "Catalan"),
    ("cs", "Czech"),
    ("cy", "Welsh"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("et", "Estonian"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("gl", "Galician"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("hr", "Croatian"),
    ("hu", "Hungarian"),
    ("hy", "Armenian"),
    ("id", "Indonesian"),
    ("is", "Icelandic"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("kk", "Kazakh"),
    ("kn", "Kannada"),
    ("ko", "Korean"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("mi", "Maori"),
    ("mk", "Macedonian"),
    ("mr", "Marathi"),
    ("ms", "Malay"),
    ("ne", "Nepali"),
    ("nl", "Dutch"),
    ("no", "Norwegian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sr", "Serbian"),
    ("sv", "Swedish"),
    ("sw", "Swahili"),
    ("ta", "Tamil"),
    ("th", "Thai"),
    ("tl", "Tagalog"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
    ("ur", "Urdu"),
    ("vi", "Vietnamese"),
    ("zh", "Chinese"),
];

/// A part of a form: its name and its bytes as they came.
#[derive(Debug, PartialEq)]
struct Part<'a> {
    name: String,
    data: &'a [u8],
}

/// The value of the parameter `name` of a header's value (`form-data; name="file"; filename="a.wav"`): its quotes taken off and what they escape read; a `;`
/// within quotes ends nothing. None where it is not there.
fn param(value: &str, name: &str) -> Option<String> {
    let mut rest = value.split_once(';')?.1;
    loop {
        let (key, after) = rest.split_once('=')?;
        let after = after.trim_start();
        let (v, tail) = match after.strip_prefix('"') {
            Some(q) => {
                let (mut v, mut end, mut escaped) = (String::new(), None, false);
                for (i, c) in q.char_indices() {
                    match c {
                        _ if escaped => {
                            v.push(c);
                            escaped = false;
                        }
                        '\\' => escaped = true,
                        '"' => {
                            end = Some(i + 1);
                            break;
                        }
                        _ => v.push(c),
                    }
                }
                (v, &q[end?..])
            }
            None => {
                let end = after.find(';').unwrap_or(after.len());
                (after[..end].trim().to_string(), &after[end..])
            }
        };
        if key.trim().eq_ignore_ascii_case(name) {
            return Some(v);
        }
        rest = tail.trim_start().strip_prefix(';')?;
    }
}

/// Where `what` begins in `b`.
fn find(b: &[u8], what: &[u8]) -> Option<usize> {
    let first = *what.first()?;
    let mut at = 0;
    while let Some(i) = b[at..].iter().position(|x| *x == first) {
        if b[at + i..].starts_with(what) {
            return Some(at + i);
        }
        at += i + 1;
    }
    None
}

/// The parts of a multipart/form-data body (RFC 7578), `ctype` the request's Content-Type. Err: what is wrong with the form.
fn form<'a>(ctype: &str, body: &'a [u8]) -> Result<Vec<Part<'a>>, String> {
    let bad = |why: &str| format!("the form cannot be read: {why}");
    let mark = param(ctype, "boundary").filter(|b| !b.is_empty() && b.len() <= 70).ok_or_else(|| bad("its Content-Type gives no boundary"))?;
    let open = format!("--{mark}");
    let between = format!("\r\n--{mark}");
    // (what comes before the first boundary is no part)
    let mut rest = match body.strip_prefix(open.as_bytes()) {
        Some(r) => r,
        None => &body[find(body, between.as_bytes()).ok_or_else(|| bad("its boundary is not in it"))? + between.len()..],
    };
    let mut parts = Vec::new();
    while !rest.starts_with(b"--") {
        if parts.len() == MOST_PARTS {
            return Err(bad(&format!("it has more than {MOST_PARTS} parts")));
        }
        rest = rest.strip_prefix(b"\r\n").ok_or_else(|| bad("a boundary is not followed by a line's end"))?;
        let within = &rest[..rest.len().min(MOST_HEADER)];
        let end = find(within, b"\r\n\r\n").ok_or_else(|| bad("a part's headers have no end"))?;
        let head = std::str::from_utf8(&rest[..end]).map_err(|_| bad("a part's headers are not UTF-8"))?;
        let mut name = None;
        for (k, v) in head.split("\r\n").filter_map(|l| l.split_once(':')) {
            match k.trim().to_ascii_lowercase().as_str() {
                "content-disposition" => name = param(v, "name"),
                "content-transfer-encoding" if !matches!(v.trim().to_ascii_lowercase().as_str(), "binary" | "8bit" | "7bit") => {
                    return Err(bad("a part is sent in an encoding: send its bytes as they are"));
                }
                _ => {}
            }
        }
        rest = &rest[end + 4..];
        let len = find(rest, between.as_bytes()).ok_or_else(|| bad("its last boundary is missing: the upload was cut off"))?;
        parts.push(Part { name: name.ok_or_else(|| bad("a part has no name"))?, data: &rest[..len] });
        rest = &rest[len + between.len()..];
    }
    Ok(parts)
}

/// The model that a form names, for the service that passes the request on to that model's server.
pub(crate) fn model_of(ctype: &str, body: &[u8]) -> Option<String> {
    let parts = form(ctype, body).ok()?;
    let p = parts.iter().find(|p| p.name == "model")?;
    std::str::from_utf8(p.data).ok().map(|m| m.trim().to_string())
}

/// How the answer is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Json,
    Text,
    Verbose,
}

/// What a request asks for, its file aside.
#[derive(Debug)]
struct Ask {
    translate: bool,
    model: Option<String>,
    language: Option<(&'static str, &'static str)>,
    prompt: Option<String>,
    form: Form,
    stream: bool,
    /// The sampling's numbers, by the names a chat has them by.
    numbers: Vec<(&'static str, String)>,
}

/// What a form asks for, and its file. Err: the field that is refused, and why.
fn ask_of<'a>(parts: &[Part<'a>], translate: bool) -> Result<(Ask, &'a [u8]), String> {
    let mut a = Ask { translate, model: None, language: None, prompt: None, form: Form::Json, stream: false, numbers: Vec::new() };
    let mut file = None;
    let mut seen: Vec<&str> = Vec::new();
    for p in parts {
        // (a list's name is its field's with `[]` after it, given once for each of its values)
        let name = p.name.strip_suffix("[]").unwrap_or(&p.name);
        if name == p.name {
            if seen.contains(&name) {
                return Err(format!("the form has {name} twice"));
            }
            seen.push(name);
        }
        if name == "file" {
            file = Some(p.data);
            continue;
        }
        if p.data.len() > MOST_FIELD {
            return Err(format!("{name} is longer than the {MOST_FIELD} bytes a field may be"));
        }
        let v = std::str::from_utf8(p.data).map_err(|_| format!("{name} is not UTF-8"))?.trim();
        // (a field left empty is one that was not given, as a client's form sends it)
        if v.is_empty() {
            continue;
        }
        let number = |least: f64, most: f64| -> Result<String, String> {
            v.parse::<f64>()
                .ok()
                .filter(|x| (least..=most).contains(x))
                .map(|x| x.to_string())
                .ok_or_else(|| format!("{name} must be a number from {least} to {most}"))
        };
        match name {
            "model" => a.model = Some(v.to_string()),
            "language" => {
                let low = v.to_ascii_lowercase();
                let known = LANGUAGES.iter().find(|(c, n)| *c == low || n.eq_ignore_ascii_case(v));
                a.language = Some(*known.ok_or_else(|| format!("language {v:?} is not one that is known here: give its ISO 639-1 code, as en or fr"))?);
            }
            "prompt" => a.prompt = Some(v.to_string()),
            "response_format" => {
                a.form =
                    match v {
                        "json" => Form::Json,
                        "text" => Form::Text,
                        "verbose_json" => Form::Verbose,
                        "srt" | "vtt" => {
                            return Err(format!(
                                "response_format {v} needs the time of each line, which this model does not give: json, text and verbose_json are written"
                            ))
                        }
                        "diarized_json" => return Err(
                            "response_format diarized_json needs to know who speaks, which this model does not say: json, text and verbose_json are written"
                                .into(),
                        ),
                        _ => return Err(format!("response_format {v:?} is not known: json, text and verbose_json are written")),
                    }
            }
            "temperature" => a.numbers.push(("temperature", number(0.0, 2.0)?)),
            "top_p" => a.numbers.push(("top_p", number(0.0, 1.0)?)),
            "seed" => a.numbers.push(("seed", v.parse::<i64>().map_err(|_| "seed must be an integer".to_string())?.to_string())),
            "stream" => {
                a.stream = match v {
                    "true" | "True" | "1" => true,
                    "false" | "False" | "0" => false,
                    _ => return Err("stream must be true or false".into()),
                }
            }
            "timestamp_granularities" if v == "segment" => {}
            "timestamp_granularities" => return Err(format!("timestamp_granularities {v:?}: this model gives no times of words; segment is taken")),
            "chunking_strategy" if v == "auto" => {}
            "chunking_strategy" => return Err("chunking_strategy: only auto is taken, long audio cut at its quiet places".into()),
            "include" => return Err(format!("include {v:?} is not supported here: a transcription's log-probabilities are not given")),
            _ => return Err(format!("the form's field {name:?} is not known here")),
        }
    }
    if a.stream && translate {
        return Err("stream is for a transcription: a translation is answered whole".into());
    }
    if a.stream && a.form == Form::Verbose {
        return Err("response_format verbose_json is not streamed: ask for json, or for no stream".into());
    }
    let file = file.ok_or("the form has no file: send the audio as its field file")?;
    if file.len() > crate::audio::MAX_BYTES {
        return Err(format!("the file is larger than the {} MB an upload may be: send it in parts, or compressed", crate::audio::MAX_BYTES >> 20));
    }
    Ok((a, file))
}

impl Ask {
    /// The line that says what to write of a clip.
    fn words(&self) -> String {
        let name = self.language.map(|l| l.1);
        let mut w = match (self.translate, name) {
            (false, None) => "Transcribe this audio.".to_string(),
            (false, Some(n)) => format!("Transcribe this audio into {n}."),
            (true, None) => "Translate this audio into English.".to_string(),
            (true, Some(n)) => format!("Translate this audio from {n} into English."),
        };
        w.push_str(" Write only the words that are said, with nothing before or after them.");
        if let Some(p) = &self.prompt {
            w.push_str(" The text before it, or its names and terms, for their spelling: ");
            w.push_str(p);
        }
        w
    }

    /// The chat that asks for the text of one piece, a WAV file of `seconds`: greedy unless the request says otherwise, and with as little thinking as the
    /// family's template can ask for.
    fn chat(&self, wav: &[u8], seconds: f64) -> Value {
        let obj = |f: Vec<(&str, Value)>| Value::Object(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        let text = |s: &str| Value::String(s.to_string());
        let clip =
            obj(vec![("type", text("input_audio")), ("input_audio", obj(vec![("data", Value::String(crate::code::base64(wav))), ("format", text("wav"))]))]);
        let line = obj(vec![("type", text("text")), ("text", Value::String(self.words()))]);
        let most = LEAST_TOKENS + (seconds.max(0.0) * TOKENS_A_SECOND as f64) as usize;
        let mut o = vec![
            ("messages", Value::Array(vec![obj(vec![("role", text("user")), ("content", Value::Array(vec![clip, line]))])])),
            ("max_tokens", Value::Number(most.to_string())),
            ("stream", Value::Bool(self.stream)),
            ("reasoning_effort", text("low")),
            ("chat_template_kwargs", obj(vec![("enable_thinking", Value::Bool(false))])),
        ];
        if !self.numbers.iter().any(|(k, _)| *k == "temperature") {
            o.push(("temperature", Value::Number("0".into())));
        }
        o.extend(self.numbers.iter().map(|(k, n)| (*k, Value::Number(n.clone()))));
        o.extend(self.model.iter().map(|m| ("model", text(m))));
        obj(o)
    }
}

/// The pieces' texts as one: the space around each piece's text is dropped, and two pieces have one space between them unless they meet in a script that is
/// written with none.
#[derive(Default)]
struct Joined {
    text: String,
    /// Space that has come and is written only if more of its piece does.
    held: String,
    /// The piece has written something.
    begun: bool,
}

/// Whether `c` is of a script whose words have no space between them: Han, kana, Thai, Lao, Khmer or Burmese, or the punctuation set full width.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x0e00..=0x0eff | 0x1000..=0x109f | 0x1780..=0x17ff | 0x3000..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0xff00..=0xffef | 0x20000..=0x3ffff)
}

impl Joined {
    /// More of the piece's text: what of it is written now.
    fn push(&mut self, t: &str) -> String {
        let t = if self.begun { t } else { t.trim_start() };
        let body = t.trim_end();
        if body.is_empty() {
            if self.begun {
                self.held.push_str(t);
            }
            return String::new();
        }
        let mut out = std::mem::take(&mut self.held);
        if !self.begun {
            let meet = self.text.chars().next_back().zip(body.chars().next());
            if meet.is_some_and(|(a, b)| !unspaced(a) && !unspaced(b)) {
                out.push(' ');
            }
            self.begun = true;
        }
        out.push_str(body);
        self.held = t[body.len()..].to_string();
        self.text.push_str(&out);
        out
    }

    /// The piece has ended: the next text is another's.
    fn end(&mut self) {
        self.held.clear();
        self.begun = false;
    }
}

/// Why a request ended before its answer.
enum Stop {
    /// Its client went, or it was cancelled.
    Gone,
    Failed(u16, String),
}

/// An event of the stream, as OpenAI's are: its data alone, its kind in it.
fn event(s: &mut dyn Conn, data: &str) -> bool {
    let ev = format!("data: {data}\n\n");
    s.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes()).and_then(|_| s.flush()).is_ok()
}

/// A request's answer as its pieces are asked for.
struct Answer<'a> {
    sh: &'a Shared,
    tx: &'a Sender<Job>,
    s: &'a mut dyn Conn,
    req: &'a Req,
    tracked: &'a Tracked<'a>,
    stream: bool,
    /// The stream's head is written: what fails from here on is an event of it.
    begun: bool,
    text: Joined,
    /// The tokens read and written, every piece's.
    tokens: (usize, usize),
}

impl Answer<'_> {
    /// The stream's head, once.
    fn begin(&mut self, prompt_tokens: usize) -> bool {
        if !self.stream || std::mem::replace(&mut self.begun, true) {
            return true;
        }
        let more = super::stream_headers(self.req, prompt_tokens);
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{}{more}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            self.req.cors
        );
        self.s.write_all(head.as_bytes()).is_ok()
    }

    /// More of a piece's text, and the stream's event for it.
    fn write(&mut self, t: &str) -> bool {
        let new = self.text.push(t);
        !self.stream || new.is_empty() || event(self.s, &format!("{{\"type\":\"transcript.text.delta\",\"delta\":{}}}", jstr(&new)))
    }

    /// One piece asked for and its text written.
    fn piece(&mut self, o: &Value) -> Result<(), Stop> {
        let Started { h, cfg, prompt_tokens, api, .. } = start_chat(self.sh, self.tx, o, true).map_err(|(code, m)| Stop::Failed(code, m))?;
        self.tracked.seq(&h.abort);
        let (sh, abort) = (self.sh, h.abort.clone());
        let (out, events) = std::sync::mpsc::channel::<Out>();
        let done = std::thread::scope(|sc| {
            let (tok, pace) = (&sh.tok, api.pace());
            sc.spawn(move || drive(0, h, Choice::new(cfg), tok, pace, out, None, &[]));
            loop {
                let on = match events.recv_timeout(WAIT_TICK) {
                    Err(RecvTimeoutError::Timeout) => !client_gone(self.s) && self.begin(prompt_tokens) && (!self.stream || sse_comment(self.s)),
                    Ok(Out::Progress(..)) => true,
                    Ok(Out::Delta(_, d)) => !self.stream || (self.begin(prompt_tokens) && self.write(&d.content)),
                    // (cancelled by its id: a part of the text is not given as the whole)
                    Ok(Out::Done { done, .. }) if done.finish_reason == "cancelled" => {
                        return Err(Stop::Failed(400, "the request was cancelled before its audio was read".into()))
                    }
                    Ok(Out::Done { last, done, .. }) => {
                        let rest = if self.stream { last.content } else { done.content.unwrap_or_default() };
                        self.tokens.0 += prompt_tokens;
                        self.tokens.1 += done.tokens;
                        if self.begin(prompt_tokens) && self.write(&rest) {
                            return Ok(());
                        }
                        false
                    }
                    Ok(Out::Failed(e, status)) => return Err(Stop::Failed(status, e)),
                    Err(RecvTimeoutError::Disconnected) => return Err(Stop::Failed(500, "the engine stopped".into())),
                };
                if !on {
                    self.tracked.gone();
                    abort.store(true, Ordering::Relaxed);
                    return Err(Stop::Gone);
                }
            }
        });
        self.text.end();
        done
    }
}

/// Seconds as the answer writes them: to the hundredth.
fn secs(x: f64) -> String {
    format!("{x:.2}")
}

/// The whole answer's body and its type: `segments` each piece's start, its end and its text.
fn body_as(a: &Ask, text: &str, seconds: f64, segments: &[(f64, f64, String)]) -> (&'static str, String) {
    // (OpenAI's usage of a model that is billed by the audio's length; its translations have none)
    let usage = if a.translate { String::new() } else { format!(",\"usage\":{{\"type\":\"duration\",\"seconds\":{}}}", seconds.ceil() as u64) };
    match a.form {
        Form::Json => ("application/json", format!("{{\"text\":{}{usage}}}", jstr(text))),
        Form::Text => ("text/plain; charset=utf-8", format!("{text}\n")),
        Form::Verbose => {
            let task = if a.translate { "translate" } else { "transcribe" };
            // (the language the text is in, where it is known: English of a translation, else what the request said)
            let language = if a.translate { Some("english".to_string()) } else { a.language.map(|l| l.1.to_ascii_lowercase()) };
            let list: Vec<String> = segments
                .iter()
                .enumerate()
                .map(|(i, (from, to, t))| format!("{{\"id\":{i},\"start\":{},\"end\":{},\"text\":{}}}", secs(*from), secs(*to), jstr(t)))
                .collect();
            let body = format!(
                "{{\"task\":\"{task}\",\"language\":{},\"duration\":{},\"text\":{},\"segments\":[{}]{usage}}}",
                language.map_or("null".to_string(), |l| jstr(&l)),
                secs(seconds),
                jstr(text),
                list.join(",")
            );
            ("application/json", body)
        }
    }
}

/// A request that is refused, or that failed before its answer began.
fn fail(s: &mut dyn Conn, req: &Req, code: u16, m: &str) {
    let extra = if code == 429 { format!("{}Retry-After: 1\r\n", req.cors) } else { retry_headers(&req.cors, code, m) };
    respond_with(s, code, "application/json", &extra, error_body(m, code).as_bytes());
}

/// The request's form read and its file decoded; the body is let go.
fn heard(req: &Req, translate: bool) -> Result<(Ask, crate::audio::Wave), Refused> {
    let kind = req.ctype.split(';').next().unwrap_or("").trim();
    if !kind.eq_ignore_ascii_case("multipart/form-data") {
        return Err((415, "the audio is sent as a form: Content-Type multipart/form-data, the audio in its field file".into()));
    }
    let body = body_of(req)?;
    let (ask, wave) = {
        let parts = form(&req.ctype, &body).map_err(|m| (400, m))?;
        let (ask, file) = ask_of(&parts, translate).map_err(|m| (400, m))?;
        let (wave, room) = listen::decode(file, media::room).map_err(|e| (prompt_status(&e), e.msg))?;
        room.keep(wave.samples.len() * 4);
        (ask, wave)
    };
    drop(body);
    req.body.done();
    Ok((ask, wave))
}

/// One request of `PATHS` on `s`; `translate`: the second's.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, translate: bool) {
    if let Err((code, m)) = super::engine_failed(sh) {
        return fail(s, req, code, &m);
    }
    if crate::audio::PREP.get().is_none() {
        return fail(s, req, 400, NO_EAR);
    }
    let (ask, wave) = match heard(req, translate) {
        Ok(x) => x,
        Err((code, m)) => return fail(s, req, code, &m),
    };
    let id = format!("transcribe-{}", crate::service::random_hex(16));
    let Some(tracked) = Tracked::begin(&sh.rt, &id) else { return fail(s, req, 400, &format!("a request with the id {id} is running")) };
    let rate = wave.rate as f64;
    let mut a = Answer { sh, tx, s, req, tracked: &tracked, stream: ask.stream, begun: false, text: Joined::default(), tokens: (0, 0) };
    let mut segments = Vec::new();
    for r in listen::pieces(&wave.samples, wave.rate) {
        let (from, to, at) = (r.start as f64 / rate, r.end as f64 / rate, a.text.text.len());
        let o = ask.chat(&listen::wav_file(&wave.samples[r], wave.rate), to - from);
        match a.piece(&o) {
            Ok(()) => segments.push((from, to, a.text.text[at..].trim_start().to_string())),
            Err(Stop::Gone) => return,
            Err(Stop::Failed(code, m)) => {
                eprintln!("glyd: a request failed: {m}");
                tracked.failed(&m);
                if a.begun {
                    let _ = event(a.s, &error_body(&m, code)) && a.s.write_all(b"0\r\n\r\n").is_ok();
                    return;
                }
                return fail(a.s, req, code, &m);
            }
        }
    }
    let (text, (read, made)) = (std::mem::take(&mut a.text.text), a.tokens);
    if ask.stream {
        let done = format!(
            "{{\"type\":\"transcript.text.done\",\"text\":{},\"usage\":{{\"type\":\"tokens\",\"input_tokens\":{read},\"output_tokens\":{made},\"total_tokens\":{}}}}}",
            jstr(&text),
            read + made
        );
        let _ = event(a.s, &done) && a.s.write_all(b"0\r\n\r\n").is_ok();
        return;
    }
    let (ctype, body) = body_as(&ask, &text, wave.samples.len() as f64 / rate, &segments);
    respond_with(a.s, 200, ctype, &req.cors, body.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::{at, call, qwen3_template, serve_script_with};
    use glyd_gpu::json;

    const TYPE: &str = "multipart/form-data; boundary=xYz";

    /// A form of `fields` as a client writes it, the file last.
    fn sent(fields: &[(&str, &str)], file: Option<&[u8]>) -> Vec<u8> {
        let mut b = Vec::new();
        for (k, v) in fields {
            b.extend(format!("--xYz\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").bytes());
        }
        if let Some(f) = file {
            b.extend(b"--xYz\r\nContent-Disposition: form-data; name=\"file\"; filename=\"../a;\\\" name=x.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
            b.extend(f);
            b.extend(b"\r\n");
        }
        b.extend(b"--xYz--\r\n");
        b
    }

    fn asked(fields: &[(&str, &str)], translate: bool) -> Result<Ask, String> {
        let b = sent(fields, Some(b"RIFF"));
        let parts = form(TYPE, &b)?;
        ask_of(&parts, translate).map(|x| x.0)
    }

    #[test]
    fn a_form_is_read_as_a_client_writes_it() {
        // (bytes that begin as a boundary does, and a file name with a quote and a semicolon in it)
        let file = b"RIFF\r\n--xY\0\r\n\r\n--";
        let b = sent(&[("model", "m"), ("prompt", "")], Some(file));
        let parts = form(TYPE, &b).unwrap();
        assert_eq!(parts.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["model", "prompt", "file"]);
        assert_eq!((parts[0].data, parts[1].data, parts[2].data), (&b"m"[..], &b""[..], &file[..]));
        assert_eq!(model_of(TYPE, &b).as_deref(), Some("m"));
        assert_eq!(form("multipart/form-data; charset=utf-8; boundary=\"xYz\"", &b).unwrap().len(), 3);
        assert_eq!(param(" form-data; filename=\"a; name=\\\"no\\\"\"; name=\"file\"", "name").as_deref(), Some("file"));
    }

    #[test]
    fn a_form_that_is_none_is_refused_in_words() {
        let whole = sent(&[("model", "m")], Some(b"RIFF"));
        let many: Vec<(&str, &str)> = vec![("a", "b"); MOST_PARTS + 1];
        let long = "h".repeat(MOST_HEADER);
        let head = format!("--xYz\r\nContent-Disposition: form-data; name=\"{long}\"\r\n\r\nv\r\n--xYz--");
        for (ctype, body, why) in [
            ("multipart/form-data", &whole[..], "no boundary"),
            (TYPE, &b"none"[..], "boundary is not in it"),
            (TYPE, &whole[..whole.len() - 12], "cut off"),
            (TYPE, &sent(&many, None)[..], "more than 64 parts"),
            (TYPE, head.as_bytes(), "headers have no end"),
            (TYPE, &b"--xYz\r\nContent-Type: a/b\r\n\r\nv\r\n--xYz--"[..], "no name"),
            (TYPE, &b"--xYz\r\nContent-Disposition: form-data; name=\"file\"\r\nContent-Transfer-Encoding: base64\r\n\r\nv\r\n--xYz--"[..], "in an encoding"),
        ] {
            let e = form(ctype, body).unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        }
    }

    #[test]
    fn what_a_form_asks_for() {
        let a = asked(
            &[("model", "m"), ("language", "FR"), ("response_format", "verbose_json"), ("timestamp_granularities[]", "segment"), ("temperature", "0.2")],
            false,
        )
        .unwrap();
        assert_eq!((a.model.as_deref(), a.language, a.form, a.stream), (Some("m"), Some(("fr", "French")), Form::Verbose, false));
        assert!(asked(&[("stream", "true"), ("chunking_strategy", "auto"), ("language", "")], false).unwrap().stream);
        for (fields, translate, why) in [
            (&[("response_format", "srt")][..], false, "time of each line"),
            (&[("response_format", "diarized_json")][..], false, "who speaks"),
            (&[("timestamp_granularities[]", "word")][..], false, "no times of words"),
            (&[("language", "qq")][..], false, "ISO 639-1"),
            (&[("temperature", "warm")][..], false, "a number from 0 to 2"),
            (&[("include[]", "logprobs")][..], false, "log-probabilities"),
            (&[("stream", "true")][..], true, "answered whole"),
            (&[("stream", "true"), ("response_format", "verbose_json")][..], false, "not streamed"),
            (&[("model", "a"), ("model", "b")][..], false, "twice"),
            (&[("colour", "red")][..], false, "not known"),
        ] {
            let e = asked(fields, translate).unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        }
        let b = sent(&[("model", "m")], None);
        assert!(ask_of(&form(TYPE, &b).unwrap(), false).unwrap_err().contains("no file"));
    }

    #[test]
    fn a_piece_is_a_chat_with_its_clip_and_one_line() {
        let a = asked(&[("model", "m"), ("language", "de"), ("prompt", "Glyd, Muse")], false).unwrap();
        let o = a.chat(b"RIFF", 10.0);
        let parts = at(&o, &["messages", "0", "content"]).as_array().unwrap();
        assert_eq!(at(&parts[0], &["input_audio", "data"]).as_str(), Some("UklGRg=="));
        let line = at(&parts[1], &["text"]).as_str().unwrap();
        assert!(line.starts_with("Transcribe this audio into German.") && line.ends_with("Glyd, Muse"), "{line}");
        assert_eq!((at(&o, &["model"]).as_str(), at(&o, &["temperature"])), (Some("m"), &Value::Number("0".into())));
        assert_eq!(at(&o, &["max_tokens"]), &Value::Number((LEAST_TOKENS + 150).to_string()));
        let t = asked(&[("language", "de")], true).unwrap().words();
        assert!(t.starts_with("Translate this audio from German into English."), "{t}");
    }

    #[test]
    fn the_pieces_are_joined_as_they_are_written() {
        let mut j = Joined::default();
        let mut out = String::new();
        for piece in [&[" Hel", "lo", " ", "there. ", "\n"][..], &["", "  And", " on"], &["\u{4f60}\u{597d}"], &["\u{4e16}\u{754c}"]] {
            for t in piece {
                out.push_str(&j.push(t));
            }
            j.end();
        }
        assert_eq!(out, "Hello there. And on\u{4f60}\u{597d}\u{4e16}\u{754c}");
        assert_eq!(j.text, out);
    }

    #[test]
    fn the_answers_forms() {
        let segments = [(0.0, 29.4, "One.".to_string()), (29.4, 31.25, "Two.".to_string())];
        let of = |fields: &[(&str, &str)], translate| body_as(&asked(fields, translate).unwrap(), "One. Two.", 31.25, &segments);
        assert_eq!(of(&[], false), ("application/json", r#"{"text":"One. Two.","usage":{"type":"duration","seconds":32}}"#.to_string()));
        assert_eq!(of(&[], true).1, r#"{"text":"One. Two."}"#);
        assert_eq!(of(&[("response_format", "text")], false), ("text/plain; charset=utf-8", "One. Two.\n".to_string()));
        let v = json::parse(&of(&[("response_format", "verbose_json"), ("language", "en")], false).1).unwrap();
        assert_eq!((at(&v, &["task"]).as_str(), at(&v, &["language"]).as_str()), (Some("transcribe"), Some("english")));
        assert_eq!(at(&v, &["segments", "1", "start"]), &Value::Number("29.40".into()));
        assert_eq!(at(&v, &["segments", "1", "text"]).as_str(), Some("Two."));
        let v = json::parse(&of(&[("response_format", "verbose_json")], false).1).unwrap();
        assert_eq!(at(&v, &["language"]), &Value::Null);
    }

    #[test]
    fn a_model_that_reads_no_audio_says_what_can_be_done() {
        let addr = serve_script_with("ok", &qwen3_template());
        for p in PATHS {
            let (st, b) = call(addr, p, "{}");
            let v = json::parse(&b).unwrap();
            let m = at(&v, &["error", "message"]).as_str().unwrap();
            assert!(st == 400 && m.contains("reads no audio") && m.contains("audio tower"), "{p}: {st} {b}");
        }
    }
}
