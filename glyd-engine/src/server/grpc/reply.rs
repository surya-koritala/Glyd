//! A completion as the gRPC services read it: asked of `/v1/completions` with its tokens' ids, and read back, event by event or whole, into pieces whose tokens and
//! log-probabilities stand side by side.

use super::*;

/// `x` as it is written in JSON, the shortest that reads back as it. A client's infinity or NaN is no value of any field.
fn number(name: &str, x: f32) -> std::result::Result<String, Status> {
    if !x.is_finite() {
        return Err(Status::invalid(format!("{name} must be a finite number, not {x}")));
    }
    Ok(x.to_string())
}

/// A request's body for `/v1/completions`, written as JSON's text a field at a time: a long prompt of ids is never a parsed value for each here, which its message's bytes would
/// not have been counted for (`dispatch` counts them before it parses them: `json_hold`).
#[derive(Default)]
pub(super) struct Body {
    text: String,
    names: Vec<&'static str>,
}

impl Body {
    /// `k`, its value to be written after it.
    fn name(&mut self, k: &'static str) -> &mut String {
        self.names.push(k);
        self.text.push(if self.text.is_empty() { '{' } else { ',' });
        self.text.push_str(&jstr(k));
        self.text.push(':');
        &mut self.text
    }

    pub fn text(&mut self, k: &'static str, x: &str) {
        let x = jstr(x);
        self.name(k).push_str(&x);
    }

    pub fn truth(&mut self, k: &'static str, x: bool) {
        self.name(k).push_str(if x { "true" } else { "false" });
    }

    pub fn count(&mut self, k: &'static str, x: impl Into<i64>) {
        let x: i64 = x.into();
        self.name(k).push_str(&x.to_string());
    }

    pub fn float(&mut self, k: &'static str, x: f32) -> Done {
        let x = number(k, x)?;
        self.name(k).push_str(&x);
        Ok(())
    }

    /// `k` where the message sets it.
    pub fn some_float(&mut self, k: &'static str, x: Option<f32>) -> Done {
        x.map_or(Ok(()), |x| self.float(k, x))
    }

    pub fn ids(&mut self, k: &'static str, l: &[u32]) {
        let to = self.name(k);
        list(to, l, |to, t| to.push_str(&t.to_string()));
    }

    pub fn lists_of_ids(&mut self, k: &'static str, l: &[pb::TokenIds]) {
        let to = self.name(k);
        list(to, l, |to, w| list(to, &w.ids, |to, t| to.push_str(&t.to_string())));
    }

    pub fn strings(&mut self, k: &'static str, l: &[String]) {
        let to = self.name(k);
        list(to, l, |to, s| to.push_str(&jstr(s)));
    }

    /// Added to every token's score by its id.
    pub fn bias(&mut self, of: impl Iterator<Item = (i64, f32)>) -> Done {
        let each: Vec<String> = of.map(|(t, x)| Ok(format!("\"{t}\":{}", number("logit_bias", x)?))).collect::<std::result::Result<_, Status>>()?;
        if !each.is_empty() {
            self.name("logit_bias").push_str(&format!("{{{}}}", each.join(",")));
        }
        Ok(())
    }

    /// The form the reply is held to. A schema goes as its text, which the completion reads.
    pub fn form(&mut self, f: pb::vllm::Form) {
        use pb::vllm::Form;
        let (k, x) = match f {
            Form::Json(s) => ("json", jstr(&s)),
            Form::Regex(s) => ("regex", jstr(&s)),
            Form::Choice(c) => {
                let mut l = String::new();
                list(&mut l, &c.choices, |to, s| to.push_str(&jstr(s)));
                ("choice", l)
            }
            Form::Grammar(s) => ("grammar", jstr(&s)),
            Form::JsonObject(true) => ("json_object", "true".to_string()),
            // (a form that is said not to be asked for)
            Form::JsonObject(false) => return,
            Form::StructuralTag(s) => ("structural_tag", jstr(&s)),
        };
        self.name("structured_outputs").push_str(&format!("{{\"{k}\":{x}}}"));
    }

    pub fn has(&self, k: &str) -> bool {
        self.names.contains(&k)
    }

    pub fn json(mut self) -> String {
        self.text.push(if self.text.is_empty() { '{' } else { '}' });
        if self.text == "{" {
            self.text.push('}');
        }
        self.text
    }
}

fn list<T>(to: &mut String, l: &[T], one: impl Fn(&mut String, &T)) {
    to.push('[');
    for (i, x) in l.iter().enumerate() {
        if i > 0 {
            to.push(',');
        }
        one(to, x);
    }
    to.push(']');
}

/// A token of the reply with what is said of it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Scored {
    pub logprob: f32,
    pub rank: u32,
    /// The likeliest at its place (or the ones the request named), as the request asked for them.
    pub top: Vec<(u32, f32)>,
}

/// A token of the prompt, scored: its own, and all that is listed at its place, each with its place among them.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PromptScored {
    pub logprob: f32,
    pub rank: u32,
    pub top: Vec<(u32, f32, u32)>,
}

/// What ended a reply.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Stop {
    /// A stop string of the request.
    Text(String),
    /// A stop token of the request.
    Token(u32),
    /// The model's own end.
    Own,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Finish {
    /// `stop`, `length` or `cancelled`.
    pub reason: String,
    pub stop: Stop,
}

/// A piece of one choice.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Piece {
    pub index: u32,
    pub text: String,
    pub ids: Vec<u32>,
    /// One for each of `ids`, where the request asked for log-probabilities; else none.
    pub scored: Vec<Scored>,
    pub finish: Option<Finish>,
    /// The prompt's ids, where this event says them, and its tokens' scores (none for its first), where they were asked for.
    pub prompt: Option<Vec<u32>>,
    pub prompt_scored: Option<Vec<Option<PromptScored>>>,
}

/// The tokens a reply took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Usage {
    pub prompt: u32,
    pub reply: u32,
    /// Of the prompt's, those found in the cache: told only where the server tells it.
    pub cached: Option<u32>,
}

fn small(v: &Value) -> Option<u32> {
    v.as_u64().and_then(|x| u32::try_from(x).ok())
}

fn items(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).unwrap_or(&[])
}

fn float(v: &Value) -> f32 {
    match v {
        Value::Number(n) => n.parse().unwrap_or(f32::NEG_INFINITY),
        _ => f32::NEG_INFINITY,
    }
}

/// `token_id:N`, as the ids are written in log-probabilities where the request asks for them so.
fn named(k: &str) -> Option<u32> {
    k.strip_prefix("token_id:")?.parse().ok()
}

fn usage_of(v: &Value) -> Option<Usage> {
    let u = v.get("usage").filter(|u| u.as_object().is_some())?;
    let n = |k: &str| u.get(k).and_then(small).unwrap_or(0);
    Some(Usage {
        prompt: n("prompt_tokens"),
        reply: n("completion_tokens"),
        cached: u.get("prompt_tokens_details").and_then(|d| d.get("cached_tokens")).and_then(small),
    })
}

/// The scores a choice's `logprobs` and `token_ranks` hold.
fn scored_of(c: &Value) -> Vec<Scored> {
    let Some(l) = c.get("logprobs").filter(|l| l.as_object().is_some()) else { return Vec::new() };
    let (tops, ranks) = (items(l.get("top_logprobs")), items(c.get("token_ranks")));
    items(l.get("token_logprobs"))
        .iter()
        .enumerate()
        .map(|(i, x)| Scored {
            logprob: float(x),
            rank: ranks.get(i).and_then(small).unwrap_or(1),
            top: tops.get(i).and_then(Value::as_object).unwrap_or(&[]).iter().filter_map(|(k, x)| Some((named(k)?, float(x)))).collect(),
        })
        .collect()
}

/// The scores of a prompt whose tokens are `ids` (`prompt_logprobs`): none for its first token.
fn prompt_scored_of(c: &Value, ids: &[u32]) -> Option<Vec<Option<PromptScored>>> {
    let l = c.get("prompt_logprobs")?.as_array()?;
    let one = |(i, at): (usize, &Value)| {
        let mut top: Vec<(u32, f32, u32)> =
            at.as_object()?.iter().filter_map(|(k, e)| Some((k.parse().ok()?, e.get("logprob").map(float)?, e.get("rank").and_then(small)?))).collect();
        let own = *top.iter().find(|t| Some(&t.0) == ids.get(i))?;
        top.sort_by_key(|t| t.2);
        Some(PromptScored { logprob: own.1, rank: own.2, top })
    };
    Some(l.iter().enumerate().map(one).collect())
}

fn piece_of(c: &Value) -> Piece {
    let ids: Vec<u32> = items(c.get("token_ids")).iter().filter_map(small).collect();
    let finish = c.get("finish_reason").and_then(Value::as_str).map(|r| Finish {
        reason: r.to_string(),
        stop: match c.get("stop_reason") {
            Some(Value::String(s)) => Stop::Text(s.clone()),
            Some(n @ Value::Number(_)) => small(n).map_or(Stop::Own, Stop::Token),
            _ => Stop::Own,
        },
    });
    let prompt: Option<Vec<u32>> = c.get("prompt_token_ids").and_then(Value::as_array).map(|l| l.iter().filter_map(small).collect());
    Piece {
        index: c.get("index").and_then(small).unwrap_or(0),
        text: c.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
        scored: scored_of(c),
        prompt_scored: prompt_scored_of(c, prompt.as_deref().unwrap_or(&[])),
        ids,
        finish,
        prompt,
    }
}

/// A completion being read.
pub(super) struct Reply {
    asked: Option<Asked>,
    /// The request asked for log-probabilities: a token waits here until its own has come (a stream says a token's id as it is made and its log-probability with its text).
    scores: bool,
    waiting: Vec<(Vec<u32>, Vec<Scored>)>,
    /// What is read and not yet given.
    ready: std::collections::VecDeque<Piece>,
    /// The choices that have not ended, and the end that waits for the usage: the last choice's.
    open: usize,
    last: Option<Piece>,
    pub usage: Option<Usage>,
}

impl Reply {
    /// Asks for the completion `body` (as `Body` made it, `n` choices), streamed where `stream`: the ids of its tokens and its usage are asked for with it. `count`: the message's
    /// share of the bodies held, let go once the body made of it is counted in its place.
    pub async fn ask(
        call: &Call,
        mut body: Body,
        n: usize,
        stream: bool,
        request_id: Option<String>,
        count: conns::Held,
    ) -> std::result::Result<Reply, Status> {
        let scores = body.has("logprobs");
        for k in ["return_token_ids", "return_tokens_as_token_ids"] {
            body.truth(k, true);
        }
        if stream {
            body.truth("stream", true);
            body.name("stream_options").push_str(r#"{"include_usage":true}"#);
        }
        // (the name its client ends it by: the completion's own, and with it the log's)
        if let Some(id) = &request_id {
            body.text("request_id", id);
        }
        let asked = call.ask("POST", "/v1/completions", body.json(), request_id).await?;
        drop(count);
        let mut r =
            Reply { asked: None, scores, waiting: vec![Default::default(); n.max(1)], ready: Default::default(), open: n.max(1), last: None, usage: None };
        if stream && asked.status == 200 {
            r.asked = Some(asked);
            return Ok(r);
        }
        let whole = asked.whole().await?;
        let v = std::str::from_utf8(&whole).ok().and_then(|t| json::parse(t).ok()).ok_or_else(|| Status::new(code::INTERNAL, "the completion is not JSON"))?;
        r.take(&v)?;
        r.end()?;
        Ok(r)
    }

    /// An event's choices (or a whole completion's), their tokens put beside their scores.
    fn take(&mut self, v: &Value) -> Done {
        if let Some(u) = usage_of(v) {
            self.usage = Some(u);
        }
        for c in items(v.get("choices")) {
            let mut p = piece_of(c);
            let Some((ids, scored)) = self.waiting.get_mut(p.index as usize) else { continue };
            if self.scores {
                ids.append(&mut p.ids);
                scored.append(&mut p.scored);
                let n = ids.len().min(scored.len());
                p.ids = ids.drain(..n).collect();
                p.scored = scored.drain(..n).collect();
                if p.finish.is_some() && !(ids.is_empty() && scored.is_empty()) {
                    return Err(Status::new(code::INTERNAL, "the reply's tokens and their log-probabilities are not as many"));
                }
            }
            if p.finish.is_some() {
                self.open = self.open.saturating_sub(1);
                if self.open == 0 {
                    self.last = Some(p);
                    continue;
                }
            }
            if p.finish.is_some() || p.prompt.is_some() || !p.ids.is_empty() || !p.text.is_empty() {
                self.ready.push_back(p);
            }
        }
        Ok(())
    }

    /// The answer has ended: the last choice's end goes out, the usage read.
    fn end(&mut self) -> Done {
        match self.last.take() {
            Some(p) => {
                self.ready.push_back(p);
                Ok(())
            }
            None => Err(Status::new(code::INTERNAL, "the reply ended before its end")),
        }
    }

    /// The next piece; None after the last.
    pub async fn next(&mut self) -> std::result::Result<Option<Piece>, Status> {
        loop {
            if let Some(p) = self.ready.pop_front() {
                return Ok(Some(p));
            }
            let Some(a) = self.asked.as_mut() else { return Ok(None) };
            match a.event().await? {
                Some(v) => self.take(&v)?,
                None => {
                    self.asked = None;
                    self.end()?;
                }
            }
        }
    }
}
