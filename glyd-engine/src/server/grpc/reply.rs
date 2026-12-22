//! A completion as the gRPC services read it: asked of `/v1/completions` with its tokens' ids, and read back, event by event or whole, into pieces whose tokens and
//! log-probabilities stand side by side.

use super::*;

/// A JSON number of a message's `float`: the shortest that reads back as it. A client's infinity or NaN is no value of any field.
pub(super) fn number(name: &str, x: f32) -> std::result::Result<Value, Status> {
    if !x.is_finite() {
        return Err(Status::invalid(format!("{name} must be a finite number, not {x}")));
    }
    Ok(Value::Number(format!("{x}")))
}

pub(super) fn ids(l: &[u32]) -> Value {
    Value::Array(l.iter().map(|&t| Value::from(u64::from(t))).collect())
}

pub(super) fn strings(l: &[String]) -> Value {
    Value::Array(l.iter().map(|s| Value::from(s.as_str())).collect())
}

/// A request's body for `/v1/completions`, field by field.
#[derive(Default)]
pub(super) struct Body(pub Vec<(String, Value)>);

impl Body {
    pub fn put(&mut self, k: &str, v: Value) {
        self.0.push((k.to_string(), v));
    }

    /// `k` where the message sets it.
    pub fn float(&mut self, k: &str, x: Option<f32>) -> Done {
        if let Some(x) = x {
            self.put(k, number(k, x)?);
        }
        Ok(())
    }

    /// Added to every token's score by its id.
    pub fn bias(&mut self, of: impl Iterator<Item = (i64, f32)>) -> Done {
        let each: Vec<(String, Value)> = of.map(|(t, x)| Ok((t.to_string(), number("logit_bias", x)?))).collect::<std::result::Result<_, Status>>()?;
        if !each.is_empty() {
            self.put("logit_bias", Value::Object(each));
        }
        Ok(())
    }

    /// The form the reply is held to. `json` is a schema's text.
    pub fn form(&mut self, f: pb::vllm::Form) -> Done {
        use pb::vllm::Form;
        let one = match f {
            Form::Json(s) => ("json", json::parse(&s).map_err(|e| Status::invalid(format!("the JSON schema is not JSON: {e}")))?),
            Form::Regex(s) => ("regex", Value::from(s.as_str())),
            Form::Choice(c) => ("choice", strings(&c.choices)),
            Form::Grammar(s) => ("grammar", Value::from(s.as_str())),
            Form::JsonObject(true) => ("json_object", Value::Bool(true)),
            // (a form that is said not to be asked for)
            Form::JsonObject(false) => return Ok(()),
            Form::StructuralTag(s) => ("structural_tag", Value::from(s.as_str())),
        };
        self.put("structured_outputs", tools::obj(vec![one]));
        Ok(())
    }

    pub fn has(&self, k: &str) -> bool {
        self.0.iter().any(|(n, _)| n == k)
    }

    pub fn json(self) -> String {
        json::to_compact(&Value::Object(self.0))
    }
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

fn list(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).unwrap_or(&[])
}

fn floats(v: &Value) -> f32 {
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
    let (tops, ranks) = (list(l.get("top_logprobs")), list(c.get("token_ranks")));
    list(l.get("token_logprobs"))
        .iter()
        .enumerate()
        .map(|(i, x)| Scored {
            logprob: floats(x),
            rank: ranks.get(i).and_then(small).unwrap_or(1),
            top: tops.get(i).and_then(Value::as_object).unwrap_or(&[]).iter().filter_map(|(k, x)| Some((named(k)?, floats(x)))).collect(),
        })
        .collect()
}

/// The scores of a prompt whose tokens are `ids` (`prompt_logprobs`): none for its first token.
fn prompt_scored_of(c: &Value, ids: &[u32]) -> Option<Vec<Option<PromptScored>>> {
    let l = c.get("prompt_logprobs")?.as_array()?;
    let one = |(i, at): (usize, &Value)| {
        let mut top: Vec<(u32, f32, u32)> =
            at.as_object()?.iter().filter_map(|(k, e)| Some((k.parse().ok()?, e.get("logprob").map(floats)?, e.get("rank").and_then(small)?))).collect();
        let own = *top.iter().find(|t| Some(&t.0) == ids.get(i))?;
        top.sort_by_key(|t| t.2);
        Some(PromptScored { logprob: own.1, rank: own.2, top })
    };
    Some(l.iter().enumerate().map(one).collect())
}

fn piece_of(c: &Value) -> Piece {
    let ids: Vec<u32> = list(c.get("token_ids")).iter().filter_map(small).collect();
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
    /// Asks for the completion `body` (as `Body` made it, `n` choices), streamed where `stream`: the ids of its tokens and its usage are asked for with it.
    pub async fn ask(call: &Call, mut body: Body, n: usize, stream: bool, request_id: Option<String>) -> std::result::Result<Reply, Status> {
        let scores = body.has("logprobs");
        for k in ["return_token_ids", "return_tokens_as_token_ids"] {
            body.put(k, Value::Bool(true));
        }
        if stream {
            body.put("stream", Value::Bool(true));
            body.put("stream_options", tools::obj(vec![("include_usage", Value::Bool(true))]));
        }
        // (the name its client ends it by: the completion's own, and with it the log's)
        if let Some(id) = &request_id {
            body.put("request_id", Value::from(id.as_str()));
        }
        let asked = call.ask("POST", "/v1/completions", &body.json(), request_id).await?;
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
        for c in list(v.get("choices")) {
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
