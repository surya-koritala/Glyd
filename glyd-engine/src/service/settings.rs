//! Glyd's settings as a screen shows and changes them (Glyd Code's settings, `code/`): `POST /v1/glyd/settings`, signed with the account's secret and taken from this
//! computer alone. Which settings, in which words, with what limits, which value holds and why, what a change needs and whether it fits: all of it is said here, so
//! that a screen has no list of its own. A key's kind and its default come from the table of flags, the file is written by the code of `glyd config set`, and what
//! fits is what `glyd fit` says. Nothing that opens the server to others is among the settings.

use super::*;
use crate::cmdtable::{self, Flag, Kind, Scope};
use crate::config::{ident, Source};
use serde_json::{json, Value};

/// The route. Its body: `{"do": "show" | "fits" | "check" | "save" | "load" | "try", "model": NAME}`, and for a change `"key"`, `"value"` (null: back to the default) and, to
/// save, `"when"` (`Moment`).
pub(crate) const PATH: &str = "/v1/glyd/settings";

/// The part of the screen a setting is in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The model in use: kept in its own section of the file.
    Model,
    /// Every model: kept in `[global]`.
    All,
    /// As `All`; shown when it is asked for.
    More,
}

/// One setting of the screen: a key of the config file, in plain words.
struct Row {
    key: &'static str,
    part: Part,
    title: &'static str,
    text: &'static str,
    /// Its values, each with its word, where it is one of a few.
    words: &'static [(&'static str, &'static str)],
    /// What is typed, where it is typed, and its least and its most.
    entry: &'static str,
    least: f64,
    most: f64,
}

const ON: &[(&str, &str)] = &[("true", "On"), ("false", "Off")];

const fn pick(key: &'static str, part: Part, title: &'static str, words: &'static [(&'static str, &'static str)], text: &'static str) -> Row {
    Row { key, part, title, text, words, entry: "", least: 0.0, most: 0.0 }
}

const fn typed(key: &'static str, part: Part, title: &'static str, entry: &'static str, least: f64, most: f64, text: &'static str) -> Row {
    Row { key, part, title, text, words: &[], entry, least, most }
}

/// How long a model stays whose time is `never`.
const UNTIL_NEEDED: &str = "Until memory is needed";

const A_TIME: &str = "a time such as 90s, 5m or 2h, or never";

const ROWS: &[Row] = &[
    typed(
        "context",
        Part::Model,
        "Chat length",
        "a number of tokens",
        512.0,
        16_777_216.0,
        "How much of the conversation the model can see, in tokens. 1,000 tokens are about 750 words.",
    ),
    // (its words are the levels: `words_of`)
    pick(
        "level",
        Part::Model,
        "Level",
        &[],
        "How tightly the model is packed. Fewer bits take less memory, and the answers are a little further from the original.",
    ),
    typed(
        "users",
        Part::Model,
        "Requests at once",
        "a number of requests",
        1.0,
        1024.0,
        "How many answers the model writes side by side. More of them need more memory.",
    ),
    pick("no_draft", Part::Model, "Drafting", &[("false", "On"), ("true", "Off")], "The model guesses a few words ahead and checks each one. Often faster."),
    typed(
        "keep_alive",
        Part::Model,
        "Stays loaded for",
        A_TIME,
        0.0,
        0.0,
        "How long the model stays in memory after its last answer: 90s, 5m, 2h, or never to keep it until memory is needed.",
    ),
    pick("pin", Part::Model, "Always loaded", ON, "Keep this model in memory, even when it is idle or another model needs the room."),
    pick(
        "no_think",
        Part::Model,
        "Thinking",
        &[("false", "As the model does"), ("true", "Off")],
        "Whether the model thinks before it answers. What you choose under /variants goes over it.",
    ),
    typed(
        "temperature",
        Part::Model,
        "Temperature",
        "a number from 0 to 2",
        0.0,
        2.0,
        "How freely the model picks its words: 0 is the likeliest word each time, 1 is as it was trained.",
    ),
    typed(
        "max_loaded",
        Part::All,
        "Models loaded at once",
        "a number of models",
        1.0,
        64.0,
        "How many models are held in memory, where there is room for them.",
    ),
    typed(
        "keep_alive",
        Part::All,
        "Idle models stay for",
        A_TIME,
        0.0,
        0.0,
        "How long a model stays in memory after its last answer, where it has no time of its own.",
    ),
    typed(
        "model_folders",
        Part::All,
        "Folders with models",
        "folders, with commas between them",
        0.0,
        0.0,
        "Folders of your own where models are looked for, beside Glyd's. Nothing in them is changed.",
    ),
    typed(
        "long_prefill_token_threshold",
        Part::More,
        "Long prompts in parts",
        "a number of tokens, 0 for no limit",
        0.0,
        16_777_216.0,
        "The most of one prompt that is read in a step while another answer is written, so that a long prompt does not hold the others up. \
         Leave it unless several people use this model at once.",
    ),
    typed(
        "max_long_partial_prefills",
        Part::More,
        "Long prompts side by side",
        "a number of prompts",
        1.0,
        1024.0,
        "How many of the prompts above that limit are read at the same time; the next one waits, and shorter ones go ahead of it. \
         Leave it unless you have set the limit above.",
    ),
    typed(
        "prefill_schedule_interval",
        Part::More,
        "Steps between prompts",
        "a number of steps, 1 for none",
        1.0,
        1024.0,
        "While an answer is written, new prompts are read in one step of every so many: with 4 the words come more evenly, and a new answer begins later. \
         Leave it unless answers stutter when someone else asks.",
    ),
    pick(
        "admission_order",
        Part::More,
        "Who goes first",
        &[("fcfs", "Who asked first"), ("lpm", "Whose conversation is in memory already"), ("shortest-prefill-first", "Who has the least to read")],
        "The order in which waiting requests begin. Leave it unless requests often wait.",
    ),
    pick(
        "scheduling_policy",
        Part::More,
        "Requests with a priority",
        &[("fcfs", "Treated as all others"), ("priority", "Go first")],
        "Whether a program may name a priority for its request. Leave it unless your programs do: Glyd Code names none.",
    ),
    typed(
        "kv_host_memory",
        Part::More,
        "Memory for kept conversations",
        "a number of GiB, 0 for none",
        0.0,
        4096.0,
        "The computer's memory that keeps conversations which had to leave the graphics card, so that they go on without being read again. \
         Give it more if you go back and forth between long conversations.",
    ),
    typed(
        "reply_room",
        Part::More,
        "Room for each answer",
        "a number of tokens",
        256.0,
        16_777_216.0,
        "The most tokens of one answer in Glyd Code. Its thinking counts as part of it.",
    ),
    // (and what it saves with this model, or why it does not: `packed`)
    pick(
        "kv",
        Part::More,
        "Compress chat memory",
        &[("bf16", "Off"), ("lossless", "On")],
        "Worth it with many people at once: keeps their chats in up to about a fifth less memory and loses nothing of them. \
         The model does not draft while it is on.",
    ),
];

impl Row {
    fn flag(&self) -> Option<&'static Flag> {
        cmdtable::file_flags(true).chain(cmdtable::file_flags(false)).find(|f| f.key() == self.key)
    }

    /// The kind of the key's value, as the config file has it. None: this build's file has no such key, and the screen does not show it.
    fn kind(&self) -> Option<Kind> {
        let other = || cmdtable::MODEL_KEYS.iter().chain(cmdtable::GLOBAL_KEYS).find(|k| k.name == self.key).map(|k| k.kind);
        self.flag().map(Flag::kind).or_else(other)
    }

    fn words_of(&self) -> Vec<(&'static str, String)> {
        match self.key {
            "level" => crate::levels::LEVELS.iter().map(|l| (l.name, level_words(l))).collect(),
            _ => self.words.iter().map(|(v, w)| (*v, w.to_string())).collect(),
        }
    }

    /// `value`, as a person reads it.
    fn say(&self, value: &str) -> String {
        if let Some((_, w)) = self.words_of().into_iter().find(|(v, _)| *v == value) {
            return w;
        }
        match self.key {
            "keep_alive" if parse_duration(value) == Ok(None) => UNTIL_NEEDED.into(),
            "context" | "reply_room" => format!("{} tokens", grouped(value)),
            "kv_host_memory" => format!("{value} GiB"),
            _ => value.to_string(),
        }
    }

    /// What was typed or picked, as the file takes it. Err: what the setting takes, in words.
    fn read(&self, typed: &str) -> Result<String, String> {
        let text = typed.trim();
        let wrong = |holds: &str| format!("{}: {typed} is not {holds}", self.title);
        let words = self.words_of();
        if !words.is_empty() {
            let known = words.iter().find(|(v, _)| *v == text).map(|(v, _)| v.to_string());
            return known.ok_or_else(|| wrong(&format!("one of {}", words.iter().map(|(_, w)| w.as_str()).collect::<Vec<_>>().join("; "))));
        }
        match self.kind() {
            Some(Kind::Integer) => {
                let plain: String = text.chars().filter(|c| !matches!(c, ',' | '_' | ' ')).collect();
                let n = plain.parse::<u64>().ok().filter(|n| (self.least..=self.most).contains(&(*n as f64)));
                n.map(|n| n.to_string())
                    .ok_or_else(|| wrong(&format!("a whole number from {} to {}", grouped(&self.least.to_string()), grouped(&self.most.to_string()))))
            }
            Some(Kind::Number) => {
                let n = text.parse::<f64>().ok().filter(|n| (self.least..=self.most).contains(n));
                n.map(|n| n.to_string()).ok_or_else(|| wrong(&format!("a number from {} to {}", self.least, self.most)))
            }
            Some(Kind::Time) => parse_duration(text).map(|_| text.to_string()).map_err(|_| wrong(A_TIME)),
            _ if text.is_empty() => Err(format!("{}: {}", self.title, self.entry)),
            _ => Ok(text.to_string()),
        }
    }
}

/// A level as a person tells it from another: `penguin, lossless`, `wren, 4.5 bits`.
fn level_words(l: &crate::levels::Level) -> String {
    let bits = l.bits.split(' ').next().unwrap_or("").replace('-', " to ");
    if l.lossless {
        format!("{}, lossless", l.name)
    } else {
        format!("{}, {bits} bits", l.name)
    }
}

/// `65536` as `65,536`; another text as it is.
fn grouped(n: &str) -> String {
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return n.to_string();
    }
    let mut out = String::new();
    for (i, c) in n.chars().enumerate() {
        if i > 0 && (n.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Where the value that holds comes from.
#[derive(Clone, Debug, PartialEq)]
enum Origin {
    Default,
    /// The section of this model's name, or `[global]`.
    File(Option<String>),
    /// What Glyd was started with.
    Start(Source),
    /// The level that the model's name ends with.
    Name,
    /// `glyd service pin`, while the service runs.
    Pinned,
}

/// The value of `row` that holds for `model`, as the file would have it, and where it comes from.
fn stands(models: &Models, model: &str, row: &Row, pinned: Option<bool>) -> (Option<String>, Origin) {
    let switch = |v: &Option<String>| Some(v.is_some().to_string());
    let sections = || models.file.sections_for(model, &ident).into_iter().rev();
    match row.key {
        "level" => match ident(model).1 {
            Some(l) => (Some(l), Origin::Name),
            None => sections().find_map(|s| Some((Some(s.level.clone()?), Origin::File(Some(s.name.clone()))))).unwrap_or((None, Origin::Default)),
        },
        "pin" => match pinned {
            Some(p) => (Some(p.to_string()), Origin::Pinned),
            None => sections().find_map(|s| Some((Some(s.pin?.to_string()), Origin::File(Some(s.name.clone()))))).unwrap_or((None, Origin::Default)),
        },
        key => {
            let Some(flag) = row.flag() else {
                // (a key that is no flag's, as the file has it)
                let v = models.place.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| t.parse::<toml::Table>().ok());
                let text = match v.as_ref().and_then(|t| t.get("global")?.get(key)) {
                    Some(toml::Value::String(s)) => Some(s.clone()),
                    Some(toml::Value::Array(a)) => Some(a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", ")),
                    _ => None,
                };
                return text.map_or((None, Origin::Default), |t| (Some(t), Origin::File(None)));
            };
            let as_text = |v: &Option<String>| if flag.kind() == Kind::Switch { switch(v) } else { v.clone() };
            if let Some((_, v, source)) = models.started.iter().find(|(n, ..)| *n == flag.name) {
                return (as_text(v), Origin::Start(source.clone()));
            }
            let own = if row.part == Part::Model || flag.scope == Scope::Model && key != "keep_alive" {
                sections().find_map(|s| s.set.iter().rev().find(|(n, _)| *n == flag.name).map(|(_, v)| (as_text(v), Origin::File(Some(s.name.clone())))))
            } else {
                None
            };
            let global = || models.file.global.iter().rev().find(|(n, _)| *n == flag.name).map(|(_, v)| (as_text(v), Origin::File(None)));
            own.or_else(global).unwrap_or((None, Origin::Default))
        }
    }
}

/// What holds where nothing sets `row`, in words. `agent`: in the service that `glyd code` starts.
fn default_words(row: &Row, agent: bool) -> String {
    match row.key {
        "level" => "the one that fits this computer".into(),
        "context" if agent => "what fits, up to 65,536 tokens".into(),
        "context" => "what fits".into(),
        "reply_room" => "Automatic".into(),
        "users" if agent => crate::code::USERS.into(),
        "keep_alive" if agent => UNTIL_NEEDED.into(),
        "pin" => "Off".into(),
        "no_draft" => "On".into(),
        "no_think" => "As the model does".into(),
        "temperature" => "the model's own".into(),
        "model_folders" => "none".into(),
        "max_long_partial_prefills" => "no limit".into(),
        "long_prefill_token_threshold" => "no limit".into(),
        "prefill_schedule_interval" => "1".into(),
        "kv_host_memory" => "8 GiB, where the computer has that free".into(),
        _ => row.flag().map_or(String::new(), |f| row.say(f.default)),
    }
}

/// When a change that has the model load again takes hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Moment {
    /// Once the replies that are being written have ended.
    After,
    /// At once: they stop.
    Now,
}

/// Why a change is not taken: the status, the words, and the nearest value that would be.
pub(super) struct No {
    code: u16,
    why: String,
    nearest: Option<String>,
}

impl No {
    pub(super) fn new(code: u16, why: &str) -> No {
        No { code, why: why.into(), nearest: None }
    }
}

impl std::convert::From<String> for No {
    fn from(why: String) -> No {
        No { code: 422, why, nearest: None }
    }
}

impl std::convert::From<(u16, String)> for No {
    fn from((code, why): (u16, String)) -> No {
        No { code, why, nearest: None }
    }
}

/// A change that was looked at and may be saved.
struct Change {
    file: crate::config::Changed,
    models: Models,
    row: &'static Row,
    /// The key the model is loaded under now, where it has to load again.
    again: Option<String>,
    /// The key it is loaded under then: another where the level is.
    next: String,
    /// What the person is told of it besides.
    more: String,
}

impl Change {
    /// From when the value holds, where nothing has to load again for it.
    fn holds(&self) -> &'static str {
        match (self.row.key, self.row.part) {
            ("keep_alive" | "pin" | "max_loaded" | "model_folders", _) => "It holds at once.",
            ("reply_room", _) => "It holds in a few seconds, from the next answer on: the model does not load again.",
            (_, Part::Model) => "It holds the next time the model is loaded.",
            _ => "It holds for each model the next time it is loaded.",
        }
    }
}

/// What a plan (`glyd fit --json`) says of a model that is to be loaded: its context, or why it would not load as it is asked. `agent`: by the service that
/// `glyd code` starts, which takes some of the steps that another waits for a yes to.
fn planned(v: &Value, agent: bool) -> Result<usize, String> {
    let d = &v["degrade"];
    if !d.is_null() && d["loads"] != true {
        return Err(d["refusal"].as_str().unwrap_or("the model does not fit with it").to_string());
    }
    let steps = d["steps"].as_array().into_iter().flatten();
    if let Some(s) = steps.filter(|s| s["confirm"] == true).find(|s| !crate::code::takes_step(agent, v, s)) {
        return Err(format!("the model would only load with {}", s["what"].as_str().unwrap_or("part of it in the computer's memory")));
    }
    let context = if d.is_null() { &v["context"] } else { &d["context"] };
    context.as_u64().map(|n| n as usize).ok_or_else(|| "the model does not fit with it".to_string())
}

/// The largest value that fits between `fits`, which does, and `not`, which does not, found in a few looks: a multiple of `step`, or `fits` itself.
fn between(mut fits: usize, mut not: usize, step: usize, looks: usize, ok: &mut dyn FnMut(usize) -> bool) -> usize {
    for _ in 0..looks {
        let mid = (fits + (not - fits) / 2) / step * step;
        if mid <= fits || mid >= not {
            break;
        }
        if ok(mid) {
            fits = mid;
        } else {
            not = mid;
        }
    }
    fits
}

impl Server {
    /// `POST PATH`: the answer to `body`.
    pub(super) fn settings(&self, s: &mut Stream, body: &[u8]) {
        let v: Value = serde_json::from_slice(body).unwrap_or_default();
        let answer = match v["do"].as_str() {
            Some("show") => self.show_settings(&v),
            Some("fits") => self.what_fits(&v),
            Some("check") => self.look_at(&v).map(|c| self.asked_of(&c, v["model"].as_str().unwrap_or(""))),
            Some("save") => self.save_setting(&v),
            Some("load") => self.load_again(&v),
            Some("try") => self.try_settings(&v),
            _ => Err(No { code: 400, why: "\"do\": show, fits, check, save, load or try".into(), nearest: None }),
        };
        match answer {
            Ok(v) => respond(s, 200, "application/json", &v.to_string()),
            Err(no) => respond(s, no.code, "application/json", &json!({"error": {"message": no.why, "nearest": no.nearest}}).to_string()),
        }
    }

    pub(super) fn spec_now(&self, models: &Models, name: &str) -> Result<Spec, (u16, String)> {
        models.spec(name, &self.manifest, &(self.local)(), &ident)
    }

    /// `spec_now`; None where no model is named.
    fn spec_named(&self, models: &Models, name: &str) -> Result<Option<Spec>, (u16, String)> {
        if name.is_empty() {
            Ok(None)
        } else {
            self.spec_now(models, name).map(Some)
        }
    }

    /// What the server of the loaded model with this key says of itself. None: it is not loaded, or it does not answer.
    fn info_of(&self, key: &str) -> Option<Value> {
        let port = self.pool.port_of(key)?;
        let secret = &self.secret;
        let (code, text) =
            send_proved(("127.0.0.1", port), secret, Role::Serve, "GET", "/v1/glyd/info", None, self.key.as_deref(), None, Duration::from_secs(5)).ok()?;
        (code == 200).then(|| serde_json::from_str(&text).ok()).flatten()
    }

    fn show_settings(&self, v: &Value) -> Result<Value, No> {
        let name = v["model"].as_str().unwrap_or("");
        let models = self.models();
        // (a conversation on another model than Glyd's has what is for all of Glyd's)
        let spec = self.spec_named(&models, name)?;
        let info = spec.as_ref().and_then(|s| self.info_of(&s.arg));
        let level = info.as_ref().and_then(|i| i["level"]["effective"].as_str().map(str::to_string));
        let packed = spec.as_ref().and_then(|s| self.packed(s));
        let packs = spec.as_ref().is_some_and(|s| flag_of(s, "kv") == Some("lossless"));
        let row = |r: &'static Row| {
            let kind = r.kind()?;
            let (value, from) = stands(&models, name, r, spec.as_ref().and_then(|s| self.pool.pin_set(&s.arg)));
            // (what the engine took where nothing says it)
            let took = info.as_ref().filter(|_| from == Origin::Default).and_then(|i| match r.key {
                "context" => i["limits"]["context_tokens"].as_u64().map(|n| n.to_string()),
                "level" => level.clone(),
                _ => None,
            });
            let usual = default_words(r, models.agent);
            let undrafted = r.key == "no_draft" && packs && matches!(packed, Some(Ok(_)));
            let shown = value.as_deref().or(took.as_deref()).map_or(usual.clone(), |v| r.say(v));
            let shown = if undrafted { "Off".to_string() } else { shown };
            // (what it comes to with the chat length that the model has now)
            let window = info.as_ref().and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
            let shown = match window.filter(|_| r.key == "reply_room" && value.is_none()) {
                Some(w) => format!("{usual}, {} tokens now", grouped(&crate::code::reply_room(w).to_string())),
                None => shown,
            };
            let flag = r.flag().map(|f| f.name).unwrap_or(r.key);
            let thinks_not =
                r.key == "no_think" && info.as_ref().and_then(|i| i["capabilities"].as_array()).is_some_and(|c| !c.iter().any(|c| c == "thinking"));
            let held = match &from {
                Origin::Start(Source::Env(var)) => Some(format!("Set by the variable {var}: it cannot be changed here.")),
                Origin::Start(_) => Some(format!("Set by --{flag} when Glyd was started: it cannot be changed here.")),
                Origin::Name => Some("It is part of the model's name. The same model at another level is another line of the list of models.".to_string()),
                _ if thinks_not => Some("This model does not think.".to_string()),
                _ if undrafted => Some("The model does not draft while its chat memory is compressed.".to_string()),
                // (one that is on may be turned off)
                _ if r.key == "kv" && !packs => packed.as_ref().and_then(|p| p.as_ref().err()).map(|why| format!("Not with this model: {why}.")),
                _ if models.place.is_none() => Some("Glyd was started without a settings file (--config none): nothing can be kept.".to_string()),
                _ if copies(spec.as_ref()) && r.part != Part::All => {
                    Some("Several copies of this model run (replicas in the file): change it there.".to_string())
                }
                _ => None,
            };
            let source = match &from {
                Origin::Default => "default",
                Origin::File(None) if r.part == Part::Model => "Set in your settings file, for all models",
                Origin::File(_) => "Set in your settings file",
                Origin::Start(Source::Env(_)) => "Set by a variable",
                Origin::Start(_) => "Set when Glyd was started",
                Origin::Name => "Part of the model's name",
                Origin::Pinned => "Set with glyd service pin",
            };
            let own = matches!(&from, Origin::File(Some(_)) | Origin::Pinned) || from == Origin::File(None) && r.part != Part::Model;
            let words = r.words_of();
            let text = match packed.as_ref().filter(|_| r.key == "kv") {
                Some(Ok(saves)) => format!("{} {saves}", r.text),
                Some(Err(why)) if packs => format!("{} It is not used with this model: {why}.", r.text),
                _ => r.text.to_string(),
            };
            Some(json!({
                "key": r.key, "part": format!("{:?}", r.part).to_lowercase(), "title": r.title, "text": text,
                "choices": (!words.is_empty()).then(|| words.iter().map(|(v, w)| json!({"value": v, "label": w})).collect::<Vec<_>>()),
                "entry": r.entry, "list": kind == Kind::List,
                "value": value, "shown": shown, "source": source, "held": held, "default": usual, "changed": own,
            }))
        };
        let part = |p: Part, title: String| json!({"id": format!("{p:?}").to_lowercase(), "title": title, "rows": ROWS.iter().filter(|r| r.part == p).filter_map(row).collect::<Vec<_>>()});
        let file = models.place.as_ref().map(|p| crate::os::tilde(p));
        Ok(json!({
            "object": "glyd.settings", "model": name, "level": level, "loaded": spec.as_ref().is_some_and(|s| self.pool.is_loaded(&s.arg)), "file": file,
            "parts": spec.iter().map(|_| part(Part::Model, format!("This model: {name}")))
                .chain([part(Part::All, "All models".into()), part(Part::More, "More".into())]).collect::<Vec<_>>(),
            // (`trying`: on a Mac it was not tried yet; several copies of a model share one section of the file)
            "try": spec.as_ref().filter(|s| models.place.is_some() && !copies(Some(s)) && !cfg!(target_os = "macos")).map(|_| json!({
                "title": "Find the best for this computer", "label": "Try them",
                "text": "Glyd tries the model with other settings, times each, and asks before it changes any. It takes a few minutes, and the model answers nobody meanwhile.",
            })),
            "last": file.map(|f| format!("All other settings are in {f}. glyd config page lists them, glyd config set changes one.")),
        }))
    }

    /// The plan of `spec` with the memory it has once the model that is loaded has gone.
    fn plan_of(&self, spec: &Spec) -> Option<Value> {
        self.pool.launcher.says(spec, self.pool.room_without_idle(&spec.arg))
    }

    /// What compressing the chats of `spec`'s model saves here, in words, by its plans: the one with it beside the one that keeps them as they are, for the same chats and
    /// with nothing drafted in either. Err: why it is not used with this model. None: no plan says it.
    fn packed(&self, spec: &Spec) -> Option<Result<String, String>> {
        let on = self.plan_of(&with_flag(spec, "kv", Some("lossless")))?;
        if on["kv_lossless"]["taken"] != true {
            return on["kv_lossless"]["why"].as_str().map(|w| Err(w.to_string()));
        }
        let context = on["context"].as_u64()? as usize;
        let plain = with_flag(&with_flag(&with_context(spec, context), "kv", Some("bf16")), "no-draft", None);
        let agent = self.models().agent;
        let off = self.plan_of(&plain).filter(|v| v["level"] == on["level"] && planned(v, agent).is_ok_and(|n| n >= context));
        let Some(off) = off else {
            return Some(Ok(format!("It makes room here for a chat length of {} tokens.", grouped(&context.to_string()))));
        };
        let (plain, packed) = (off["kv_bytes"].as_f64()?, on["kv_bytes"].as_f64()?);
        let saved = plain - packed;
        // (chats that fill the graphics card do so either way: more of them are there at once)
        let full = on["gpu_total_bytes"].as_f64().zip(on["free_bytes"].as_f64()).is_some_and(|(all, free)| all >= 0.98 * free);
        Some(Ok(match saved >= 0.05 * plain {
            true if saved < 0.095e9 => "It saves less than 0.1 GB with this model as it is set.".into(),
            true => format!("It saves about {:.1} GB with this model as it is set.", saved / 1e9),
            false if full => "The graphics card is as full with it, and holds more of the chats at once.".into(),
            false => "It saves less than 5% with this model as it is set.".into(),
        }))
    }

    /// What of the model's settings fits this computer: slower than the rest, so asked for on its own.
    fn what_fits(&self, v: &Value) -> Result<Value, No> {
        let models = self.models();
        let spec = self.spec_now(&models, v["model"].as_str().unwrap_or(""))?;
        let longest = self.longest(&spec);
        let words = longest.map(|(n, whole)| match whole {
            true => format!("Up to {} fit on this computer, which is all this model can read.", grouped(&n.to_string())),
            false => format!("Up to {} fit on this computer.", grouped(&n.to_string())),
        });
        Ok(json!({"object": "glyd.settings.fits", "context": {"most": longest.map(|l| l.0), "words": words}}))
    }

    /// The longest context `spec`'s model loads with here, and whether it is the longest the model reads. None: no plan says it.
    fn longest(&self, spec: &Spec) -> Option<(usize, bool)> {
        let now = self.plan_of(spec)?;
        let least = planned(&now, self.models().agent).ok()?;
        let most = now["model_context"].as_u64()? as usize;
        if least >= most {
            return Some((most, true));
        }
        let at = |n: usize| self.plan_of(&with_context(spec, n)).and_then(|v| planned(&v, self.models().agent).ok());
        Some(match at(most) {
            Some(n) => (n, n >= most),
            None => (between(least, most, 1024, 5, &mut |n| at(n).is_some_and(|c| c >= n)), false),
        })
    }

    /// Whether the change that makes `new` of `old` fits: what there is to say of it. Err: why not, with the nearest that does.
    fn fits(&self, row: &Row, value: Option<&str>, old: &Spec, new: &Spec) -> Result<String, No> {
        let mut more = String::new();
        if let ("kv", Some("lossless")) = (row.key, value) {
            match self.packed(new) {
                Some(Err(why)) => return Err(format!("Chat memory is not compressed with this model: {why}.").into()),
                Some(Ok(saves)) => more = format!(" {saves}"),
                None => {}
            }
        }
        let asked = value.and_then(|v| v.parse::<usize>().ok());
        let of_context = row.key == "context";
        let Some(v) = self.plan_of(new) else {
            // (past what the model reads there is no plan at all)
            if let (true, Some(n), Some((most, whole))) = (of_context, asked, self.longest(old)) {
                if n > most {
                    return Err(self.too_long(n, most, if whole { "this model reads no more at once" } else { "there is not enough memory for it" }));
                }
            }
            return Ok(more);
        };
        let got = planned(&v, self.models().agent);
        let want = context_of(new);
        match (got, want) {
            (Ok(n), Some(w)) if n < w && of_context => Err(self.too_long(w, n, "there is not enough memory for it")),
            (Err(why), _) if of_context => match self.longest(old) {
                Some((most, _)) => Err(self.too_long(want.unwrap_or(0), most, &why)),
                None => Err(why.into()),
            },
            (Ok(n), w) if w.is_none_or(|w| n >= w) => {
                let before = self.plan_of(old).and_then(|v| planned(&v, self.models().agent).ok()).filter(|_| w.is_none());
                Ok(before.filter(|b| *b != n).map_or(more.clone(), |b| {
                    format!("{more} The chat length is then {} tokens, and {} as it is now.", grouped(&n.to_string()), grouped(&b.to_string()))
                }))
            }
            (got, _) => {
                let why = got
                    .err()
                    .unwrap_or_else(|| format!("no room is left for the chat length of {} tokens that is set", grouped(&want.unwrap_or(0).to_string())));
                let mut nearest = None;
                if let ("users", Some(n)) = (row.key, asked) {
                    let mut ok = |n: usize| {
                        let mut s = new.clone();
                        s.own.flags.retain(|(f, _)| f != "users");
                        s.own.flags.push(("users".into(), Some(n.to_string())));
                        self.plan_of(&s).and_then(|v| planned(&v, self.models().agent).ok()).is_some_and(|c| context_of(&s).is_none_or(|w| c >= w))
                    };
                    nearest = ok(1).then(|| between(1, n, 1, 6, &mut ok).to_string());
                }
                let most = nearest.as_ref().map_or(String::new(), |n| format!(" The most that fit are {n}."));
                Err(No { code: 422, why: format!("{}: {why}.{most}", said(row, value)), nearest })
            }
        }
    }

    /// That an answer of `n` tokens leaves the conversation its part of the chat length that `spec`'s model has, or would have. Err: the most that does.
    fn leaves_room(&self, n: usize, spec: &Spec) -> Result<(), No> {
        let has = self.info_of(&spec.arg).and_then(|i| i["limits"]["context_tokens"].as_u64()).map(|n| n as usize);
        let window = has.or_else(|| self.plan_of(spec).and_then(|v| planned(&v, self.models().agent).ok()));
        let Some((window, most)) = window.map(|w| (w, crate::code::most_room(w))).filter(|(_, most)| n > *most) else { return Ok(()) };
        let [n, w, m] = [n, window, most].map(|n| grouped(&n.to_string()));
        let why = format!("An answer of {n} tokens leaves too little of the chat length of {w} for the conversation. The most that does is {m}.");
        Err(No { code: 422, why, nearest: Some(most.to_string()) })
    }

    fn too_long(&self, asked: usize, most: usize, why: &str) -> No {
        let (a, m) = (grouped(&asked.to_string()), grouped(&most.to_string()));
        No { code: 422, why: format!("A chat length of {a} tokens does not fit: {why}. The longest that fits is {m}."), nearest: Some(most.to_string()) }
    }

    /// The change that `v` asks for, looked at: nothing is written yet.
    fn look_at(&self, v: &Value) -> Result<Change, No> {
        let name = v["model"].as_str().unwrap_or("");
        let part = v["part"].as_str();
        let row = ROWS
            .iter()
            .find(|r| {
                v["key"].as_str() == Some(r.key)
                    && (r.part != Part::Model || !name.is_empty())
                    && part.is_none_or(|p| format!("{:?}", r.part).eq_ignore_ascii_case(p))
                    && r.kind().is_some()
            })
            .ok_or_else(|| No { code: 404, why: "this is no setting that a screen changes: glyd config set changes the others".into(), nearest: None })?;
        let models = self.models();
        let old = self.spec_named(&models, name)?;
        let (_, from) = stands(&models, name, row, old.as_ref().and_then(|s| self.pool.pin_set(&s.arg)));
        let fixed = match &from {
            Origin::Start(_) => Some("it was set when Glyd was started, and holds until Glyd is started without it"),
            Origin::Name => Some("it is part of the model's name"),
            _ if copies(old.as_ref()) && row.part != Part::All => Some("several copies of this model run: change it in the file"),
            _ => None,
        };
        if let Some(why) = fixed {
            return Err(No { code: 409, why: format!("{} cannot be changed here: {why}.", row.title), nearest: None });
        }
        let place = models.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let value = match &v["value"] {
            Value::Null => None,
            Value::String(s) => Some(row.read(s)?),
            other => Some(row.read(&other.to_string())?),
        };
        if let (Some(n), Some(spec)) = (value.as_deref().filter(|_| row.key == "reply_room").and_then(|v| v.parse::<usize>().ok()), &old) {
            self.leaves_room(n, spec)?;
        }
        // (a value is changed where it stands, if that is a model's section; a model's own goes into its section, another into [global])
        let section = match (&from, row.part) {
            (Origin::File(Some(s)), _) => Some(s.clone()),
            (_, Part::Model) => Some(models.file.sections_for(name, &ident).last().map_or(name.to_string(), |s| s.name.clone())),
            _ => None,
        };
        let file = crate::config::changed(&place, section.as_deref(), row.key, value.as_deref())?;
        let mut new = models.with_file(file.file.clone());
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let (mut more, mut again, mut next) = (String::new(), None, String::new());
        if let (Some(old), Some(spec)) = (&old, self.spec_named(&new, name)?) {
            if spec.arg != old.arg || spec.own.flags != old.own.flags {
                more = self.fits(row, value.as_deref(), old, &spec)?;
                if self.pool.status(&old.arg) == "loading" {
                    return Err(No { code: 409, why: format!("{name} is being loaded: change it once it is there."), nearest: None });
                }
                again = self.pool.is_loaded(&old.arg).then(|| old.arg.clone());
                next = spec.arg;
            }
        }
        Ok(Change { file, models: new, row, again, next, more })
    }

    /// What the person is asked before `c` is saved, and the ways to save it.
    fn asked_of(&self, c: &Change, name: &str) -> Value {
        let Some(key) = &c.again else {
            return json!({"ask": !c.more.is_empty(), "again": false, "words": format!("{}{}", c.holds(), c.more), "ways": [{"when": "after", "label": "Save"}]});
        };
        // (a time that was measured here, or none)
        let took = self.pool.last_load(&c.next).map_or(String::new(), |t| format!(" That took {} last time.", seconds(t)));
        let mut words = format!("To change this, {name} has to load again.{took}{}", c.more);
        if took.is_empty() && c.next != *key {
            words += " The first time at a level takes longer: the weights are made ready for it.";
        }
        let busy = self.pool.in_flight(key);
        if busy > 0 {
            words += &format!(" It is writing {} now.", if busy == 1 { "a reply".to_string() } else { format!("{busy} replies") });
        }
        let others = self.windows.get().map_or(0, |w| w.others());
        if others > 0 {
            let open = if others == 1 { "Another window of Glyd Code is open".to_string() } else { format!("{others} other windows of Glyd Code are open") };
            words += &format!(" {open}: where it works on this model, it waits until the model is back.");
        }
        let after = json!({"when": "after", "label": if busy > 0 { "Save and reload after the reply" } else { "Save and reload" }});
        let now = json!({"when": "now", "label": "Save and reload now: what is being written stops"});
        json!({"ask": true, "again": true, "words": words, "ways": if busy > 0 { vec![after, now] } else { vec![after] }})
    }

    /// The model loaded, with the settings as they are now: the answer comes when it is there.
    fn load_again(&self, v: &Value) -> Result<Value, No> {
        let spec = self.spec_now(&self.models(), v["model"].as_str().unwrap_or(""))?;
        self.pool.release(self.pool.acquire(&spec)?);
        Ok(json!({"object": "glyd.settings.loaded", "words": format!("{} is loaded.", spec.name)}))
    }

    /// That the settings file is as the screen's window knows it: its text, and whether that window holds the file (`known`).
    pub(super) fn the_file_is_known(&self, v: &Value) -> Result<(String, bool), No> {
        let models = self.models();
        let text = models.place.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        let held = known(v, &models, &text)?;
        Ok((text, held))
    }

    /// The chat length and the requests at once that `spec`'s model is loaded with here, where nothing sets them.
    pub(super) fn usual(&self, spec: &Spec) -> Value {
        let agent = self.models().agent;
        let context = self.plan_of(spec).and_then(|v| planned(&v, agent).ok());
        let users = flag_of(spec, "users").and_then(|n| n.parse::<usize>().ok()).or_else(|| crate::code::USERS.parse().ok().filter(|_| agent));
        json!({"context": context, "users": users})
    }

    /// The settings file as `glyd tune` wrote it at the person's word, whose words are `words`: it holds from the next load on. `wrote`: the text it was to write, of the one that the
    /// person knows; where the file has another, nothing of it is taken, and their window shows them what is new. `held`: their window holds the file.
    pub(super) fn read_again(&self, v: &Value, words: &str, wrote: &str, held: bool) -> Result<Value, No> {
        let old = self.models();
        let place = old.place.clone().ok_or_else(|| "Glyd was started without a settings file (--config none)".to_string())?;
        let text = std::fs::read_to_string(&place).map_err(|e| format!("{}: {e}", crate::os::tilde(&place)))?;
        if text != wrote {
            return Err(No::new(409, "Your settings file has another change beside your choice: say first whether to keep it. It holds once you have."));
        }
        let mut new = old.with_file(crate::config::File::parse(&text, &place)?);
        if new.agent {
            new.for_an_agent();
        }
        new.check(&ident)?;
        let models = Arc::new(new);
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = models.clone();
        self.pool.take_settings(&|key| models.own(key, &ident), None);
        let name = v["model"].as_str().unwrap_or("");
        self.pool.events.emit("settings", "tune", name, json!({}));
        Ok(json!({"object": "glyd.settings.saved", "file": held.then_some(text), "again": true, "words": words}))
    }

    fn save_setting(&self, v: &Value) -> Result<Value, No> {
        // (one at a time: each is a change of the file as the one before left it)
        let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let c = self.look_at(v)?;
        let held = known(v, &c.models, c.file.texts().0)?;
        // (the window of the screen that asked knows it from its answer)
        c.file.write(crate::config::By::Asked)?;
        let moment = if v["when"] == "now" { Moment::Now } else { Moment::After };
        let models = Arc::new(c.models.clone());
        *self.models.write().unwrap_or_else(|e| e.into_inner()) = models.clone();
        if c.row.key == "pin" {
            if let Ok(spec) = self.spec_now(&models, v["model"].as_str().unwrap_or("")) {
                self.pool.pin_unset(&spec.arg);
            }
        }
        self.pool.set_limits(models.keep_alive(), models.max_loaded());
        self.pool.take_settings(&|key| models.own(key, &ident), c.again.as_deref().map(|k| (k, moment)));
        let file = models.place.as_ref().map_or(String::new(), |p| crate::os::tilde(p));
        self.pool.events.emit("settings", c.row.key, v["model"].as_str().unwrap_or(""), json!({}));
        Ok(
            json!({"object": "glyd.settings.saved", "file": held.then(|| c.file.texts().1), "again": c.again.is_some(), "words": format!("Saved in {file}.{}", if c.again.is_some() { String::new() } else { format!(" {}", c.holds()) })}),
        )
    }
}

/// Whether the screen's window holds the settings file of `models`, whose text is `text`: it says which state of the file it knows, and a change by another program is not taken along
/// with the person's (Err). (`of`: the file that it holds; a service that was started with another file has no part in that)
fn known(v: &Value, models: &Models, text: &str) -> Result<bool, No> {
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let held = v["of"].as_str().is_some_and(|of| models.place.as_deref().is_some_and(|p| real(p) == real(Path::new(of))));
    if held && v["known"] != crate::own_settings::sum_of(text) {
        return Err(No::new(409, "The settings file has a change that you have not answered for: say first whether to keep it."));
    }
    Ok(held)
}

/// Whether several copies of the model run, which share one section of the file and are not loaded again as one.
fn copies(spec: Option<&Spec>) -> bool {
    spec.is_some_and(|s| s.own.replicas > 1)
}

/// What `spec`'s flag `name` holds.
fn flag_of<'a>(spec: &'a Spec, name: &str) -> Option<&'a str> {
    spec.own.flags.iter().rev().find(|(f, _)| f == name)?.1.as_deref()
}

/// `spec` with its flag `name` set to `value` (None: a switch, on).
fn with_flag(spec: &Spec, name: &str, value: Option<&str>) -> Spec {
    let mut s = spec.clone();
    s.own.flags.retain(|(f, _)| f != name);
    s.own.flags.push((name.into(), value.map(str::to_string)));
    s
}

/// `value` of `row` at the head of a sentence.
fn said(row: &Row, value: Option<&str>) -> String {
    match (row.key, value) {
        ("users", Some(n)) => format!("{n} requests at once do not fit this computer"),
        (_, Some(v)) => format!("{}, {}, does not fit this computer", row.title, row.say(v)),
        (_, None) => format!("{} does not fit this computer with its default", row.title),
    }
}

/// A load's time, for a person.
fn seconds(t: f64) -> String {
    match t {
        t if t < 1.0 => "less than a second".into(),
        t if t < 1.5 => "a second".into(),
        t if t < 90.0 => format!("{t:.0} seconds"),
        t => format!("{:.0} minutes", t / 60.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{live_with, Fakes, SECRET};
    use super::*;
    use std::sync::atomic::Ordering;

    /// A folder with a config file, gone with the test.
    struct Kept(PathBuf);

    impl Kept {
        fn new(text: &str) -> Kept {
            let dir = std::env::temp_dir().join(format!("glyd-settings-{}-{}", std::process::id(), random_hex(6)));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.toml"), text).unwrap();
            Kept(dir)
        }

        fn file(&self) -> PathBuf {
            self.0.join("config.toml")
        }

        fn text(&self) -> String {
            std::fs::read_to_string(self.file()).unwrap()
        }

        /// The settings of a service that was started with this file.
        fn models(&self) -> Models {
            let file = crate::config::File::parse(&self.text(), &self.file()).unwrap();
            Models { file, place: Some(self.file()), usual_max: 2, ..Models::default() }
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn ask_as(addr: SocketAddr, secret: &str, body: Value) -> (u16, Value) {
        let body = body.to_string();
        let auth = control_auth(secret, addr.port(), "POST", PATH, &body, now_secs());
        let (code, text) = send_as(addr, "POST", PATH, Some(&body), None, Some(&auth), Duration::from_secs(20)).unwrap();
        (code, serde_json::from_str(&text).unwrap())
    }

    fn ask(addr: SocketAddr, body: Value) -> (u16, Value) {
        ask_as(addr, SECRET, body)
    }

    fn row<'v>(shown: &'v Value, part: &str, key: &str) -> &'v Value {
        let part = shown["parts"].as_array().unwrap().iter().find(|p| p["id"] == part).unwrap();
        part["rows"].as_array().unwrap().iter().find(|r| r["key"] == key).unwrap_or_else(|| panic!("no {key} in {part}"))
    }

    fn why(v: &Value) -> &str {
        v["error"]["message"].as_str().unwrap()
    }

    /// Every setting of the screen is a key of the file, of the part that it is shown in, and none is one that opens the server to others or gives a program more
    /// than it has.
    #[test]
    fn the_screen_has_keys_of_the_file_and_none_that_weakens_it() {
        for r in ROWS {
            if r.key == "model_folders" && r.kind().is_none() {
                continue;
            }
            let kind = r.kind().unwrap_or_else(|| panic!("{} is no key of the file", r.key));
            let model = cmdtable::file_flags(true).any(|f| f.key() == r.key) || cmdtable::MODEL_KEYS.iter().any(|k| k.name == r.key);
            assert!(r.part != Part::Model || model, "{} is no key of a model's section", r.key);
            assert_eq!(r.words.is_empty() && r.key != "level", !r.entry.is_empty(), "{}", r.key);
            assert!(kind != Kind::Switch || r.words.len() == 2, "{}", r.key);
            assert!(r.text.ends_with('.') && !default_words(r, false).is_empty() && !default_words(r, true).is_empty(), "{}", r.key);
            for bad in ["host", "port", "api_key", "allow", "insecure", "tls", "uds", "mcp", "chat_template", "lora"] {
                assert!(!r.key.starts_with(bad), "{} is not for a screen", r.key);
            }
        }
        // the words of a choice are the flag's own: the engine takes each
        for (key, flag) in [("admission_order", "admission-order"), ("scheduling_policy", "scheduling-policy"), ("kv", "kv")] {
            let text = cmdtable::flag(flag).unwrap().text;
            let r = ROWS.iter().find(|r| r.key == key).unwrap();
            assert!(r.words.iter().all(|(v, _)| text.contains(v)), "{key}: {text}");
        }
    }

    #[test]
    fn what_is_typed_is_read_as_a_person_writes_it() {
        let of = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        for (key, typed, read) in [
            ("context", " 65,536 ", "65536"),
            ("temperature", "0.70", "0.7"),
            ("keep_alive", "2h", "2h"),
            ("keep_alive", "never", "never"),
            ("pin", "true", "true"),
        ] {
            assert_eq!(of(key).read(typed).as_deref(), Ok(read), "{key}");
        }
        for (key, typed) in [
            ("context", "lots"),
            ("context", "1"),
            ("users", "0"),
            ("users", "1.5"),
            ("temperature", "3"),
            ("temperature", "NaN"),
            ("keep_alive", "soon"),
            ("pin", "maybe"),
            ("level", "eagle"),
        ] {
            let no = of(key).read(typed).unwrap_err();
            assert!(no.starts_with(of(key).title) && no.contains(typed), "{no}");
        }
        assert_eq!([grouped("1"), grouped("999"), grouped("1000"), grouped("16777216")], ["1", "999", "1,000", "16,777,216"]);
    }

    #[test]
    fn a_level_and_a_time_are_said_in_words() {
        let of = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        let levels: Vec<String> = of("level").words_of().into_iter().map(|(_, w)| w).collect();
        assert_eq!(levels, ["penguin, lossless", "kestrel, 6.5 bits", "linnet, 5.5 bits", "wren, 4.5 bits", "hummingbird, 2 to 3 bits"]);
        assert_eq!([of("keep_alive").say("never"), of("keep_alive").say("5m")], ["Until memory is needed", "5m"]);
        assert_eq!([seconds(0.4), seconds(1.2), seconds(14.2), seconds(200.0)], ["less than a second", "a second", "14 seconds", "3 minutes"]);
    }

    /// A change of the context: looked at, kept in the model's own section with the rest of the file as it was, and there when the model is loaded again.
    #[test]
    fn a_context_is_kept_and_holds_when_the_model_is_loaded_again() {
        let kept = Kept::new("# mine\n[global]\nkeep_alive = \"10m\"  # a while\n");
        let f = Fakes::new();
        f.room.store(80_000, Ordering::SeqCst);
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        let spec = |sv: &Server| sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec(&sv)).unwrap());
        let (code, shown) = ask(addr, json!({"do": "show", "model": "a/x"}));
        assert_eq!(code, 200, "{shown}");
        let r = row(&shown, "model", "context");
        assert_eq!((&r["value"], &r["source"], &r["changed"], &r["held"]), (&Value::Null, &json!("default"), &json!(false), &Value::Null));
        let r = row(&shown, "model", "keep_alive");
        assert_eq!((&r["value"], &r["source"], &r["changed"]), (&json!("10m"), &json!("Set in your settings file, for all models"), &json!(false)));
        assert_eq!(row(&shown, "all", "keep_alive")["changed"], true);
        assert_eq!(
            ask(addr, json!({"do": "fits", "model": "a/x"})).1["context"]["words"],
            "Up to 65,536 fit on this computer, which is all this model can read."
        );

        let change = |go: &str| ask(addr, json!({"do": go, "model": "a/x", "key": "context", "part": "model", "value": "32768"}));
        let (code, asked) = change("check");
        assert_eq!((code, &asked["ask"], &asked["again"], asked["ways"].as_array().unwrap().len()), (200, &json!(true), &json!(true), 1), "{asked}");
        assert!(asked["words"].as_str().unwrap().starts_with("To change this, a/x has to load again. That took less than a second last time."), "{asked}");
        assert!(!kept.text().contains("32768"), "a look writes nothing");
        let (code, saved) = change("save");
        assert_eq!((code, &saved["again"]), (200, &json!(true)), "{saved}");
        assert_eq!(kept.text(), "# mine\n[global]\nkeep_alive = \"10m\"  # a while\n\n[model.\"a/x\"]\ncontext = 32768\n");
        assert!(!sv.pool.is_loaded("a/x"), "it is unloaded, and the next request loads it");
        assert_eq!(context_of(&spec(&sv)), Some(32_768));
        let (code, loaded) = ask(addr, json!({"do": "load", "model": "a/x"}));
        assert_eq!((code, &loaded["words"], sv.pool.is_loaded("a/x")), (200, &json!("a/x is loaded."), true));
        // and back to the default: the key is taken out again
        let (code, _) = ask(addr, json!({"do": "save", "model": "a/x", "key": "context", "value": null}));
        assert_eq!((code, kept.text().contains("32768"), context_of(&spec(&sv))), (200, false, None));
    }

    #[test]
    fn what_does_not_fit_is_refused_with_the_nearest_that_does() {
        let kept = Kept::new("");
        let f = Fakes::new();
        f.room.store(40_000, Ordering::SeqCst);
        let (addr, _sv) = live_with(&f, None, None, true, kept.models());
        let check = |key: &str, value: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
        let (code, v) = check("context", "50000");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("40000")), "{v}");
        assert_eq!(why(&v), "A chat length of 50,000 tokens does not fit: there is not enough memory for it. The longest that fits is 40,000.");
        // past what the model reads
        let (code, v) = check("context", "100000");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("40000")), "{v}");
        // more requests than leave room for the context that is set
        assert_eq!(check("context", "10000").0, 200);
        let (code, v) = check("users", "9");
        assert_eq!((code, &v["error"]["nearest"]), (422, &json!("4")), "{v}");
        assert_eq!(
            why(&v),
            "9 requests at once do not fit this computer: no room is left for the chat length of 10,000 tokens that is set. The most that fit are 4."
        );
        assert_eq!(check("users", "4").0, 200);
        assert_eq!(kept.text(), "[model.\"a/x\"]\ncontext = 10000\nusers = 4\n");
    }

    /// Compressed chats: what they save is the plans', a model they save nothing with is refused and says why, and with them on Drafting is held.
    #[test]
    fn compressed_chats_say_what_they_save_here_or_why_not() {
        let kept = Kept::new("");
        let f = Fakes::new();
        f.room.store(200_000, Ordering::SeqCst);
        let (addr, _sv) = live_with(&f, None, None, true, kept.models());
        let shown = |key: &str| {
            let (code, v) = ask(addr, json!({"do": "show", "model": "a/x"}));
            assert_eq!(code, 200, "{v}");
            row(&v, if key == "kv" { "more" } else { "model" }, key).clone()
        };
        let set = |key: &str, value: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
        // one request at a time: nothing is saved, and it cannot be turned on
        let r = shown("kv");
        let why_not = "it would save no memory with 8192 tokens of context and one request at a time.";
        assert_eq!((&r["shown"], &r["held"]), (&json!("Off"), &json!(format!("Not with this model: {why_not}"))), "{r}");
        let (code, v) = set("kv", "lossless");
        assert_eq!((code, why(&v).to_string(), kept.text().as_str()), (422, format!("Chat memory is not compressed with this model: {why_not}"), ""));
        // two: next to nothing, said, and it may be turned on all the same
        assert_eq!(set("users", "2").0, 200);
        let r = shown("kv");
        assert!(r["held"].is_null() && r["text"].as_str().unwrap().ends_with("It saves less than 5% with this model as it is set."), "{r}");
        // four: what the plans say
        assert_eq!((set("users", "4").0, set("context", "32768").0), (200, 200));
        let r = shown("kv");
        assert_eq!(r["held"], Value::Null, "{r}");
        assert!(r["text"].as_str().unwrap().ends_with("It saves about 0.3 GB with this model as it is set."), "{r}");
        assert_eq!(shown("no_draft")["held"], Value::Null);
        let (code, v) = ask(addr, json!({"do": "check", "model": "a/x", "key": "kv", "value": "lossless"}));
        assert!(code == 200 && v["words"].as_str().unwrap().contains("It saves about 0.3 GB"), "{v}");
        assert_eq!(set("kv", "lossless").0, 200);
        assert!(kept.text().contains("[global]\nkv = \"lossless\"\n"), "for all models: {}", kept.text());
        assert_eq!(
            (shown("kv")["shown"].clone(), shown("no_draft")["held"].clone()),
            (json!("On"), json!("The model does not draft while its chat memory is compressed."))
        );
        // back to one request: it is on, is not used, and can be turned off
        assert_eq!(set("users", "1").0, 200);
        let r = shown("kv");
        assert!(r["held"].is_null() && r["text"].as_str().unwrap().contains("It is not used with this model: it would save no memory"), "{r}");
        assert_eq!((shown("no_draft")["held"].clone(), set("kv", "bf16").0), (Value::Null, 200));
    }

    /// What Glyd was started with goes over the file: it is shown as held there, and is not changed.
    #[test]
    fn a_value_from_the_start_is_held() {
        let kept = Kept::new("[model.\"a/x\"]\nusers = 3\n");
        let held = Models {
            started: vec![("users".into(), Some("8".into()), Source::Env("GLYD_USERS".into())), ("context".into(), Some("4096".into()), Source::Flag)],
            ..kept.models()
        };
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, held);
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!(row(&shown, "model", "users")["held"], "Set by the variable GLYD_USERS: it cannot be changed here.");
        assert_eq!(row(&shown, "model", "users")["shown"], "8");
        assert_eq!(row(&shown, "model", "context")["held"], "Set by --context when Glyd was started: it cannot be changed here.");
        for (key, value) in [("users", json!("2")), ("context", json!("8192")), ("users", Value::Null)] {
            let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": value}));
            assert_eq!(code, 409, "{v}");
        }
        assert_eq!(kept.text(), "[model.\"a/x\"]\nusers = 3\n");
        // a level in the model's name is the name's
        let named = ask(addr, json!({"do": "show", "model": "a/x:penguin"})).1;
        assert!(row(&named, "model", "level")["held"].as_str().unwrap().starts_with("It is part of the model's name."));
    }

    /// The account's own program on this computer alone: no API key's holder, no page of another origin, no other key's signature; and only the settings of the screen.
    #[test]
    fn nobody_else_reads_or_changes_a_setting() {
        let kept = Kept::new("");
        let (addr, _sv) = live_with(&Fakes::new(), None, Some("sk"), true, kept.models());
        let body = json!({"do": "save", "model": "a/x", "key": "pin", "value": "true"}).to_string();
        let sent = |key: Option<&str>, auth: Option<&str>| send_as(addr, "POST", PATH, Some(&body), key, auth, Duration::from_secs(20)).unwrap().0;
        let good = control_auth(SECRET, addr.port(), "POST", PATH, &body, now_secs());
        let theirs = control_auth("another account's", addr.port(), "POST", PATH, &body, now_secs());
        let other = control_auth(SECRET, addr.port(), "POST", "/v1/glyd/unload", &body, now_secs());
        assert_eq!([sent(None, Some(&good)), sent(Some("sk"), None), sent(Some("sk"), Some(&theirs)), sent(Some("sk"), Some(&other))], [401, 403, 403, 403]);
        assert_eq!(kept.text(), "");
        assert_eq!(sent(Some("sk"), Some(&good)), 200);
        assert_eq!(kept.text(), "[model.\"a/x\"]\npin = true\n");
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, kept.models());
        for key in ["host", "port", "allowed_origins", "allow_remote_manage", "insecure_no_auth", "api_key", "chat_template", "", "pin\"]\nhost"] {
            assert_eq!(ask(addr, json!({"do": "save", "model": "a/x", "key": key, "value": "true"})).0, 404, "{key}");
        }
        assert_eq!(kept.text(), "[model.\"a/x\"]\npin = true\n");
    }

    /// A reply that is being written ends before its model goes, and a request that comes meanwhile waits for the model as it is loaded then; or it goes at once.
    #[test]
    fn a_model_in_use_loads_again_after_its_reply_or_now() {
        let kept = Kept::new("");
        let f = Fakes::new();
        let (addr, sv) = live_with(&f, None, None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        let set = |v: &str, when: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": "context", "value": v, "when": when})).1;
        let reply = sv.pool.acquire(&spec).unwrap();
        let asked = ask(addr, json!({"do": "check", "model": "a/x", "key": "context", "value": "2048"})).1;
        assert!(asked["words"].as_str().unwrap().ends_with("It is writing a reply now."), "{asked}");
        assert_eq!(asked["ways"].as_array().unwrap().iter().map(|w| w["when"].as_str().unwrap()).collect::<Vec<_>>(), ["after", "now"]);
        set("2048", "after");
        assert!(sv.pool.is_loaded("a/x"));
        let (sv2, spec2) = (sv.clone(), spec.clone());
        let next = std::thread::spawn(move || sv2.pool.acquire(&spec2).unwrap());
        std::thread::sleep(Duration::from_millis(100));
        assert!(!next.is_finished(), "the next request waits");
        sv.pool.release(reply);
        let next = next.join().unwrap();
        let flags = |sv: &Server| sv.pool.lock().entries.iter().map(|e| e.spec.own.flags.clone()).collect::<Vec<_>>();
        assert_eq!(flags(&sv), [vec![("context".to_string(), Some("2048".to_string()))]], "it was asked for before the change, and has it all the same");
        // now: the reply that is written stops, and its end says nothing of the model that is loaded after it
        set("4096", "now");
        assert!(!sv.pool.is_loaded("a/x"));
        let new = sv.pool.acquire(&spec).unwrap();
        sv.pool.release(next);
        assert_eq!(sv.pool.in_flight("a/x"), 1);
        sv.pool.release(new);
        assert_eq!(f.log.lock().unwrap().iter().filter(|l| l.starts_with("start")).count(), 3);
    }

    /// A change on the screen is made to the state of the file that the person knows, and to no other.
    #[test]
    fn a_change_by_another_program_is_not_taken_along_with_the_persons() {
        let kept = Kept::new("[global]\nmax_loaded = 3\n");
        let known = crate::own_settings::sum_of(&kept.text());
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, kept.models());
        let save = |known: &str| ask(addr, json!({"do": "save", "model": "a/x", "key": "pin", "value": "true", "of": kept.file(), "known": known}));
        let theirs = "[global]\nmax_loaded = 3\nhost = \"0.0.0.0\"\n";
        std::fs::write(kept.file(), theirs).unwrap();
        let (code, v) = save(&known);
        assert_eq!((code, kept.text().as_str()), (409, theirs), "{v}");
        let (code, v) = save(&crate::own_settings::sum_of(theirs));
        assert_eq!((code, v["file"].as_str().unwrap()), (200, kept.text().as_str()));
        assert!(kept.text().contains("pin = true"));
        // (a window that holds another file than this service's says nothing of this one)
        let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "key": "pin", "value": "false", "of": "/no/such/file.toml", "known": "x"}));
        assert_eq!((code, &v["file"]), (200, &Value::Null));
    }

    /// What needs no load holds at once.
    #[test]
    fn how_long_a_model_stays_holds_for_the_loaded_one() {
        let kept = Kept::new("");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec).unwrap());
        let status = || serde_json::from_str::<Value>(&sv.pool.status_json(1)).unwrap();
        let save = |part: &str, key: &str, value: Value| {
            let (code, v) = ask(addr, json!({"do": "save", "model": "a/x", "part": part, "key": key, "value": value}));
            assert_eq!((code, &v["again"]), (200, &json!(false)), "{v}");
        };
        save("all", "keep_alive", json!("1h"));
        assert_eq!((&status()["models"][0]["keep_alive_secs"], &status()["keep_alive_secs"]), (&json!(3600), &json!(3600)));
        save("model", "keep_alive", json!("2h"));
        assert_eq!(status()["models"][0]["keep_alive_secs"], 7200);
        save("all", "max_loaded", json!("7"));
        assert_eq!(status()["max_loaded"], 7);
        sv.pool.pin("a/x", false);
        save("model", "pin", json!("true"));
        assert_eq!(status()["models"][0]["pinned"], true);
        assert_eq!(kept.text(), "[global]\nkeep_alive = \"1h\"\nmax_loaded = 7\n\n[model.\"a/x\"]\nkeep_alive = \"2h\"\npin = true\n");
        save("all", "max_loaded", Value::Null);
        assert_eq!(status()["max_loaded"], 2);
    }

    /// The room for an answer is Glyd Code's own: nothing loads again for it, the list of models says it, and one that leaves the conversation too little is refused with the most that does.
    #[test]
    fn the_room_for_an_answer_holds_without_a_load() {
        let kept = Kept::new("");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        sv.pool.release(sv.pool.acquire(&spec).unwrap());
        let set = |v: Value| ask(addr, json!({"do": "save", "model": "a/x", "part": "more", "key": "reply_room", "value": v}));
        let listed = || {
            serde_json::from_str::<Value>(&sv.models_json()).unwrap()["data"].as_array().unwrap().iter().find(|m| m["id"] == "a/x").unwrap()["reply_room"]
                .clone()
        };
        assert_eq!(listed(), Value::Null);
        let window = sv.plan_of(&spec).and_then(|v| planned(&v, false).ok()).unwrap();
        let most = crate::code::most_room(window);
        let (code, v) = set(json!((most + 1).to_string()));
        assert_eq!((code, v["error"]["nearest"].as_str()), (422, Some(most.to_string().as_str())), "{v}");
        assert!(why(&v).contains("too little of the chat length"), "{v}");
        let (code, v) = set(json!(most.to_string()));
        assert_eq!((code, &v["again"]), (200, &json!(false)), "{v}");
        assert!(v["words"].as_str().unwrap().contains("does not load again") && sv.pool.is_loaded(&spec.arg), "{v}");
        assert_eq!((listed(), kept.text()), (json!(most), format!("[global]\nreply_room = {most}\n")));
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!(row(&shown, "more", "reply_room")["shown"], format!("{} tokens", grouped(&most.to_string())));
        set(Value::Null);
        assert_eq!(listed(), Value::Null);
        assert!(row(&ask(addr, json!({"do": "show", "model": "a/x"})).1, "more", "reply_room")["shown"].as_str().unwrap().starts_with("Automatic"));
    }

    /// What `glyd tune` wrote at the person's word holds in the service from the next load on, and the window that asked is told of the file; nothing begins unasked, beside a reply, or
    /// where the file has a change that the person does not know of.
    #[test]
    #[cfg(unix)]
    fn what_was_tried_and_chosen_holds() {
        let kept = Kept::new("[model.\"a/x\"]\nno_draft = true\n");
        let (addr, sv) = live_with(&Fakes::new(), Some(Duration::from_secs(300)), None, true, kept.models());
        let told = |v: Value| ask(addr, v);
        let (code, v) = told(json!({"do": "try", "model": "a/x"}));
        assert!(code == 409 && why(&v).contains("nothing is being tried"), "{v}");
        let spec = sv.spec_now(&sv.models(), "a/x").unwrap();
        let reply = sv.pool.acquire(&spec).unwrap();
        let (code, v) = told(json!({"do": "try", "model": "a/x", "begin": true}));
        assert!(code == 409 && why(&v).contains("at work"), "{v}");
        sv.pool.release(reply);
        // (`more`: what another program puts into the file meanwhile)
        let stand_in = |more: &str| {
            let mut c = std::process::Command::new("sh");
            let run = r#"echo '{"text": "found", "section": "a/x", "choices": [{"n": 1, "label": "drafting on", "sets": [["no_draft", "false"]]}]}'; read n; printf '[model."a/x"]\nno_draft = false\n%s' "$2" > "$1"; echo "Written for a/x""#;
            c.args(["-c", run, "sh"]).arg(kept.file()).arg(more);
            *sv.trying.lock().unwrap() = Some(super::super::trying::Trying::start("a/x", c).unwrap());
            (0..200).find(|_| {
                std::thread::sleep(Duration::from_millis(20));
                told(json!({"do": "try", "model": "a/x"})).1["found"] == true
            })
        };
        assert!(stand_in("").is_some());
        let of = kept.file().display().to_string();
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": "another"}));
        assert!(code == 409 && why(&v).contains("not answered for"), "{v}");
        assert!(kept.text().contains("true"));
        let known = crate::own_settings::sum_of(&kept.text());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": known}));
        assert_eq!(
            (code, v["object"].as_str(), v["words"].as_str(), v["file"].as_str()),
            (200, Some("glyd.settings.saved"), Some("Written for a/x"), Some(kept.text().as_str())),
            "{v}"
        );
        assert!(kept.text().contains("false"));
        let (value, _) = stands(&sv.models(), "a/x", ROWS.iter().find(|r| r.key == "no_draft").unwrap(), None);
        assert_eq!(value.as_deref(), Some("false"));
        // (a window that names a file it does not hold is told nothing of this one)
        std::fs::write(kept.file(), "[model.\"a/x\"]\nno_draft = true\n").unwrap();
        assert!(stand_in("").is_some());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": "/another/config.toml", "known": "another"}));
        assert_eq!((code, &v["file"]), (200, &Value::Null), "{v}");
        // (a change by another program while it ran is not taken along with the choice)
        std::fs::write(kept.file(), "[model.\"a/x\"]\nno_draft = true\n").unwrap();
        assert!(stand_in("temperature = 1.5\n").is_some());
        let known = crate::own_settings::sum_of(&kept.text());
        let (code, v) = told(json!({"do": "try", "model": "a/x", "answer": "1", "of": of, "known": known}));
        assert!(code == 409 && why(&v).contains("another change beside your choice"), "{v}");
        let row = |key: &str| ROWS.iter().find(|r| r.key == key).unwrap();
        assert_eq!(stands(&sv.models(), "a/x", row("temperature"), None).0, None);
        // (stopped, nothing is there to answer)
        assert!(stand_in("").is_some());
        assert_eq!(told(json!({"do": "try", "model": "a/x", "answer": "stop"})).1["stopped"], true);
        assert_eq!(told(json!({"do": "try", "model": "a/x", "answer": "1"})).0, 409);
    }

    /// `glyd code`'s service: two requests at once and no end to a model's stay, where the person has said nothing.
    #[test]
    fn an_agents_service_has_its_own_defaults_and_the_file_goes_over_them() {
        let kept = Kept::new("[model.\"a/x\"]\nload_on_startup = true\n");
        let mut models = kept.models();
        models.for_an_agent();
        assert_eq!((models.keep_alive(), models.file.on_startup().len()), (None, 0));
        let said = crate::config::File::parse("[global]\nkeep_alive = \"10m\"\n", &kept.file()).unwrap();
        assert_eq!(models.with_file(said).keep_alive(), Some(Duration::from_secs(600)));
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, models);
        let shown = ask(addr, json!({"do": "show", "model": "a/x"})).1;
        assert_eq!([&row(&shown, "model", "users")["shown"], &row(&shown, "model", "keep_alive")["shown"]], ["2", "Until memory is needed"]);
        // with no model of Glyd's in use, there is what is for all of them
        let shown = ask(addr, json!({"do": "show", "model": ""})).1;
        assert_eq!(shown["parts"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect::<Vec<_>>(), ["all", "more"]);
        assert_eq!(ask(addr, json!({"do": "save", "model": "", "part": "all", "key": "max_loaded", "value": "3"})).0, 200);
        assert!(kept.text().contains("[global]\nmax_loaded = 3\n"));
    }
}
