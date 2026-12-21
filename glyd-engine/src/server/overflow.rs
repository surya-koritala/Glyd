//! A prompt longer than the context (#562). Where a request asks for it, a chat's oldest turns are dropped until its prompt fits: Ollama's API asks for it unless a
//! request says `truncate: false`, and the OpenAI and Anthropic APIs where a request sets `truncate_prompt_tokens` (vLLM's field; `truncation_side` too, for a
//! plain prompt). Elsewhere such a prompt is refused, as before. A turn is a user's message with all that follows it up to the next, so the system messages are
//! always kept, a turn is never cut inside, and a tool call is never parted from its result. Ollama's `shift` lets a reply go on past the context's end: the
//! oldest half of what the model has read, past the system prompt, is dropped and the rest is read again (`drive_shifting`).

use super::*;

/// How a request asks its prompt to be cut where it is too long: to fit the context with room for the reply (`most` None: `truncate_prompt_tokens` -1, Ollama's
/// `truncate`), or to at most `most` tokens; a plain prompt keeps its end, or its start where `right` (`truncation_side: "right"`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Cut {
    pub most: Option<usize>,
    pub right: bool,
}

/// What was dropped for a reply: the messages and the tokens taken from its prompt to fit, and the tokens dropped while it was written (`shift`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Truncated {
    pub messages: usize,
    pub tokens: usize,
    pub shifted: usize,
    /// `tokens` is an estimate: a text was past the bound of what is tokenized whole, and its tokens were counted from the slice of it that was
    /// tokenized (`Tok::encode_kept`). The reply says so (`"tokens_estimated":true`).
    pub estimated: bool,
}

impl Truncated {
    /// The field a reply carries where something was dropped (`,"truncated":{"messages":M,"tokens":N}`, with `"shifted_tokens"` where a shift dropped some), else
    /// nothing.
    pub(super) fn field(t: Option<Truncated>) -> String {
        match t.filter(|t| *t != Truncated::default()) {
            None => String::new(),
            Some(t) => {
                let shifted = if t.shifted > 0 { format!(",\"shifted_tokens\":{}", t.shifted) } else { String::new() };
                let estimated = if t.estimated { ",\"tokens_estimated\":true" } else { "" };
                format!(",\"truncated\":{{\"messages\":{},\"tokens\":{}{shifted}{estimated}}}", t.messages, t.tokens)
            }
        }
    }
}

/// The request's cut (`truncate_prompt_tokens`, `truncation_side`): None where it asks for none, and its prompt is then refused where it is too long. Err in words for a
/// value that is not one.
pub(super) fn cut_of(v: &Value, chat: bool) -> std::result::Result<Option<Cut>, String> {
    let right = match v.get("truncation_side") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "left" => false,
        Some(Value::String(s)) if s == "right" => true,
        Some(_) => return Err("`truncation_side` must be \"left\" or \"right\"".to_string()),
    };
    let most = match int_field(v, "truncate_prompt_tokens")? {
        None => return Ok(None),
        Some(-1) => None,
        Some(k) if k >= 1 => Some(k as usize),
        Some(_) => return Err("`truncate_prompt_tokens` must be -1 (as much as fits the context) or a number of tokens, at least 1".to_string()),
    };
    if chat && right {
        return Err("a chat is cut by its oldest turns: `truncation_side` \"right\" is for a plain prompt".to_string());
    }
    Ok(Some(Cut { most, right }))
}

/// A chat's messages as the turns it may lose: how many system messages it begins with (always kept), and where each turn after them begins. A turn is a user's
/// message with all that follows it up to the next user's (the assistant's answer, its tool calls and their results); what comes before the first user's message is
/// the first turn's.
pub(super) fn turns(messages: &[Value]) -> (usize, Vec<usize>) {
    let role = |m: &Value| m.get("role").and_then(Value::as_str).unwrap_or("").to_string();
    let head = messages.iter().take_while(|m| matches!(role(m).as_str(), "system" | "developer")).count();
    let starts = (head..messages.len()).filter(|&i| i == head || role(&messages[i]) == "user").collect();
    (head, starts)
}

/// The room a reply is given where its prompt is cut to fit the context: the length it asks for (`max_completion_tokens`, `max_tokens`) up to half the context,
/// else a quarter of the context.
/// The most tokens a prompt keeps where the request asks for it to be truncated (`cut`): the request's own number, else the context less the reply's room.
pub(super) fn keep_of(cut: Cut, v: &Value, window: usize) -> usize {
    cut.most.unwrap_or_else(|| window.saturating_sub(room(v, window))).min(window.saturating_sub(1)).max(1)
}

fn room(v: &Value, window: usize) -> usize {
    let asked = int_field(v, "max_completion_tokens").ok().flatten().or_else(|| int_field(v, "max_tokens").ok().flatten());
    asked.filter(|&n| n > 0).map_or(window / 4, |n| (n as usize).min(window / 2))
}

/// The request's prompts, cut as it asks (`Api::cut`): none is then longer than the tokens asked for, or than the context (`window`: the server's, or the request's
/// own `num_ctx` where less) less the reply's room (`room`). A chat loses its oldest turns, the fewest that make it fit; a plain prompt its start (its end where
/// `right`), but one with a `suffix`, whose parts the model's own tokens hold together, is not cut. What was dropped, where anything was. Err where a chat's system
/// messages and newest turn alone are too long.
pub(super) fn fitted(
    sh: &Shared,
    v: &Value,
    chat: bool,
    api: &Api,
    r: &Request,
    prompts: Vec<Prompt>,
    window: usize,
) -> Result<(Vec<Prompt>, Option<Truncated>)> {
    let Some(cut) = api.cut else { return Ok((prompts, None)) };
    let most = keep_of(cut, v, window);
    if prompts.iter().all(|p| p.ids.len() <= most && p.dropped == 0) {
        return Ok((prompts, None));
    }
    if chat {
        let full = prompts.into_iter().next().expect("a chat's prompt");
        let (p, t) = chat_fit(sh, v, api, r, full, most)?;
        return Ok((vec![p], Some(t)));
    }
    if v.get("suffix").is_some_and(|s| *s != Value::Null) {
        return Ok((prompts, None));
    }
    let mut t = Truncated::default();
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        t.tokens += p.dropped;
        // (tokens dropped before the text was tokenized: counted from the slice that was, `Tok::encode_kept`)
        t.estimated |= p.dropped > 0;
        if p.ids.len() <= most {
            out.push(p);
            continue;
        }
        let over = p.ids.len() - most;
        let ids = if cut.right { p.ids[..most].to_vec() } else { p.ids[over..].to_vec() };
        t.tokens += over;
        out.push(Prompt { text: sh.tok.decode(&ids)?, ids, ..p });
    }
    Ok((out, Some(t)))
}

/// A chat's prompt with its oldest turns dropped, the fewest that bring it to `most` tokens, found by halves (each try is the template's rendering of what is kept).
fn chat_fit(sh: &Shared, v: &Value, api: &Api, r: &Request, full: Prompt, most: usize) -> Result<(Prompt, Truncated)> {
    let msgs: Vec<Value> = v.get("messages").and_then(Value::as_array).map(<[Value]>::to_vec).unwrap_or_default();
    let (head, starts) = turns(&msgs);
    let with = |k: usize| -> Result<Prompt> {
        let mut kept = msgs[..head].to_vec();
        kept.extend_from_slice(&msgs[starts[k]..]);
        let mut w = v.clone();
        if let Value::Object(m) = &mut w {
            if let Some(slot) = m.iter_mut().find(|(k, _)| k == "messages") {
                slot.1 = Value::Array(kept);
            }
        }
        Ok(prompts_of(sh, &w, true, api, r)?.remove(0))
    };
    let too_long = |n: usize| {
        Error(format!(
            "This prompt has {} tokens; with its oldest turns dropped, its system messages and its newest turn are still {n}, more than the {most} the context has room for \
             beside the reply: maximum context length (a longer one: --context N)",
            full.ids.len() + full.dropped
        ))
    };
    // (a try's tokens: a rendering too long to tokenize whole counts its tokens in pieces, `Prompt::dropped`)
    let len = |p: &Prompt| p.ids.len() + p.dropped;
    let last = starts.len().saturating_sub(1);
    if last == 0 {
        return Err(too_long(len(&full)));
    }
    let (mut lo, mut hi, mut best) = (1, last, None);
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let p = with(mid)?;
        if p.dropped == 0 && p.ids.len() <= most {
            best = Some((mid, p));
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    match best {
        Some((k, p)) => {
            let t = Truncated { messages: starts[k] - head, tokens: len(&full).saturating_sub(p.ids.len()), shifted: 0, estimated: full.dropped > 0 };
            Ok((p, t))
        }
        None => Err(too_long(len(&with(last)?))),
    }
}

/// The tokens a chat's prompt begins with that a shift keeps: what the template writes for its system messages and before them, found as the tokens the prompt shares
/// with the rendering of those messages alone. 0 where the template cannot render them alone, and for a model with no template.
pub(super) fn kept_head(sh: &Shared, v: &Value, r: &Request, ids: &[u32]) -> usize {
    let Some(c) = sh.chat.as_ref() else { return 0 };
    let msgs: Vec<Value> = v.get("messages").and_then(Value::as_array).map(<[Value]>::to_vec).unwrap_or_default();
    let (head, _) = turns(&msgs);
    let mut w = v.clone();
    if let Value::Object(m) = &mut w {
        m.retain(|(k, _)| k != "messages");
        m.push(("messages".to_string(), Value::Array(msgs[..head].to_vec())));
    }
    let messages = if head == 0 { Ok(Vec::new()) } else { super::messages_for(Some(c), &w, None, super::json_rule(v).is_some(), false) };
    let mut o = r.template_options();
    o.add_generation_prompt = false;
    match messages.ok().and_then(|m| c.render_json(&Value::Array(m), &o).ok()).and_then(|t| sh.tok.encode_with(&t, false).ok()) {
        Some(head_ids) => head_ids.iter().zip(ids).take_while(|(a, b)| a == b).count(),
        None => 0,
    }
}

/// The tokens of a prompt `ids` a shift keeps at its start: llama.cpp's `n_keep` (Ollama's `num_keep`) where the request gives one, -1 the whole prompt, and the
/// BOS token beside them where the prompt begins with the template's, as llama.cpp counts it; at most the context less 4, as llama.cpp holds it. Where the request
/// gives none, a chat's system prompt (`kept_head`), and nothing of a plain prompt.
pub(super) fn kept(sh: &Shared, v: &Value, r: &Request, ids: &[u32], chat: bool, window: usize) -> usize {
    let bos = || {
        let t = sh.chat.as_ref()?.tokens().iter().find(|(k, _)| *k == "bos_token")?.1.clone();
        sh.tok.encode_with(&t, false).ok().filter(|b| b.len() == 1 && ids.first() == Some(&b[0]))
    };
    let most = window.saturating_sub(4);
    match int_field(v, "n_keep").ok().flatten() {
        Some(n) if n < 0 => ids.len().min(most),
        Some(n) => (n as usize + bos().is_some() as usize).min(most),
        None if chat => kept_head(sh, v, r, ids),
        None => 0,
    }
}

/// What a request's `n_keep` and `n_discard` (llama.cpp's fields) are refused for, in words: `n_keep` below -1, `n_discard` below 0, either not a whole number.
pub(super) fn shift_fields(v: &Value) -> std::result::Result<(), String> {
    if int_field(v, "n_keep")?.is_some_and(|n| n < -1) {
        return Err("`n_keep` must be -1 (the whole prompt) or the prompt's tokens a shift keeps, 0 or more".to_string());
    }
    if int_field(v, "n_discard")?.is_some_and(|n| n < 0) {
        return Err("`n_discard` must be 0 (half of what is not kept) or the tokens a shift drops".to_string());
    }
    Ok(())
}

/// What a reply that may go on past the context's end needs to go on: its prompt as it ran, the reply asked for (its length the request's own, not the room the
/// context had), the cache scope (with its pin and its priority: `Remote::start_in`), the tokens a shift keeps (`kept`), and those it drops (llama.cpp's `n_discard`; None: half of what is not kept). None for a reply
/// that is not shifted: one held to a grammar (its place in the grammar is not read again) or one with images.
pub(super) struct Again {
    pub ids: Vec<u32>,
    pub reply: Reply,
    pub want: usize,
    pub scope: (u64, u32, i32),
    pub keep: usize,
    pub discard: Option<usize>,
    /// What the cache held of a prompt read again may be told (`told`): else its tokens are all counted as run.
    pub tell: bool,
}

/// `drive` for a reply that may go on past the context's end (Ollama's `shift`): where the sequence ends because the context is full and the reply has not its
/// length yet, the oldest half of what the model has read past the kept head (the system prompt) is dropped, and a new sequence reads the rest, the reply so far
/// included, and goes on writing into the same choice. What the model has read changes: the turns it no longer sees are gone from its context. The tokens dropped are
/// added to `shifted`, and those run again beyond what the cache held to `ran`. The thinking's budget, where there is one, is counted again from the shift.
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_shifting(
    h: Handle,
    mut c: Choice,
    tok: &Tok,
    pace: Pace,
    out: Sender<Out>,
    again: Again,
    remote: Remote,
    (shifted, ran): (&std::sync::atomic::AtomicUsize, &std::sync::atomic::AtomicUsize),
) {
    let (mut h, mut all, mut made) = (h, again.ids.clone(), 0usize);
    let mut held = Held::new(pace.every);
    // (the first sequence's stop flag is the request's, which a cancel or a client gone sets: a sequence started for a shift is stopped with it)
    let asked = h.abort.clone();
    // (a sequence started for a shift: its prompt's length, until its first event says what the cache held of it)
    let mut read_again: Option<usize> = None;
    loop {
        let ev = h.events.recv();
        if asked.load(Ordering::Relaxed) {
            h.abort.store(true, Ordering::Relaxed);
        }
        if let Ok(Ev::Progress(p)) = ev {
            if out.send(Out::Progress(0, p)).is_err() {
                return settle(&h);
            }
            continue;
        }
        if let Some(n) = read_again.take() {
            let held = if again.tell { h.cached.load(Ordering::Relaxed) as usize } else { 0 };
            ran.fetch_add(n.saturating_sub(held), Ordering::Relaxed);
        }
        let ended = matches!(ev, Ok(Ev::End(_)) | Err(_));
        let step: std::result::Result<Option<Finish>, (String, u16)> = match ev {
            Ok(Ev::Lp(lp)) => {
                c.lp(lp);
                Ok(None)
            }
            Ok(Ev::Progress(_)) => Ok(None),
            Ok(Ev::Token(t)) => {
                all.push(t);
                made += 1;
                match c.token(tok, t) {
                    Ok(d) => {
                        for d in held.token(d) {
                            if out.send(Out::Delta(0, d)).is_err() {
                                return settle(&h);
                            }
                        }
                        if c.stopped() {
                            h.abort.store(true, Ordering::Relaxed);
                            Ok(Some(Finish::Stopped))
                        } else {
                            Ok(None)
                        }
                    }
                    Err(e) => Err((e.to_string(), 400)),
                }
            }
            // (a reply that ends by its length before the length it asked for ended for the context's room)
            Ok(Ev::End(Ok(Finish::Length))) if made < again.want && all.len() + 1 >= remote.window && !asked.load(Ordering::Relaxed) => {
                // the context is full and the reply goes on: the oldest half past the head is dropped (or the tokens the request's `n_discard` names: at least what
                // leaves the context two blocks to read the rest again and go on, at most all but one of them, as llama.cpp holds it), and the rest is read again
                let keep = again.keep.min(all.len());
                let left = all.len() - keep;
                let least = all.len().saturating_sub(remote.window.saturating_sub(2 * crate::kv::PAGE));
                let drop = again.discard.map_or(left / 2, |n| n.max(least).min(left.saturating_sub(1)));
                let next: Vec<u32> = all[..keep].iter().chain(&all[keep + drop..]).copied().collect();
                if drop == 0 || next.len() + 1 >= remote.window {
                    Ok(Some(Finish::Length))
                } else {
                    let mut reply = again.reply.clone();
                    // (the progress asked for is the prompt's: a shift's tokens are read again unseen)
                    reply.progress = false;
                    reply.max_new = (again.want - made).min(remote.window - next.len()).max(1);
                    reply.params.seed = reply.params.seed.wrapping_add(made as u64);
                    if let Some(t) = reply.params.thinking.as_mut() {
                        t.inside = c.in_thinking();
                    }
                    match remote.start_in(&next, Vec::new(), &reply, again.scope) {
                        Ok(nh) => {
                            shifted.fetch_add(drop, Ordering::Relaxed);
                            read_again = Some(next.len());
                            (h, all) = (nh, next);
                            continue;
                        }
                        Err(e) => Err((e.to_string(), 500)),
                    }
                }
            }
            Ok(Ev::End(Ok(f))) => Ok(Some(f)),
            Ok(Ev::End(Err(e))) => Err((e.msg.clone(), super::failure_status(&e))),
            Err(_) => Err(("the engine stopped".to_string(), 500)),
        };
        match step {
            Ok(None) => continue,
            Ok(Some(f)) => {
                let _ = match c.end(tok, f) {
                    Ok((last, done)) => {
                        let (before, last) = held.end(last);
                        if let Some(d) = before {
                            let _ = out.send(Out::Delta(0, d));
                        }
                        out.send(Out::Done { i: 0, last, done, thinking: pace.whole.then(|| c.reasoning.clone()) })
                    }
                    Err(e) => out.send(Out::Failed(e.to_string(), 400)),
                };
            }
            Err((e, status)) => {
                let _ = out.send(Out::Failed(e, status));
            }
        }
        if !ended {
            settle(&h);
        }
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(roles: &[&str]) -> Vec<Value> {
        roles.iter().map(|r| json::parse(&format!(r#"{{"role":"{r}","content":"x"}}"#)).unwrap()).collect()
    }

    /// #562: the turns a chat may lose: the system messages it begins with are kept; a turn begins at each user's message and holds what follows up to the next, so a
    /// tool call and its result are in one turn; what comes before the first user's message is the first turn's.
    #[test]
    fn a_chat_is_cut_by_whole_turns() {
        assert_eq!(turns(&msgs(&["system", "user", "assistant", "user", "assistant", "tool", "assistant", "user"])), (1, vec![1, 3, 7]));
        assert_eq!(turns(&msgs(&["system", "developer", "assistant", "tool", "user"])), (2, vec![2, 4]));
        assert_eq!(turns(&msgs(&["user"])), (0, vec![0]));
        assert_eq!(turns(&msgs(&["system"])), (1, vec![]));
        let v = |t: &str| json::parse(t).unwrap();
        assert_eq!(cut_of(&v("{}"), true), Ok(None));
        assert_eq!(cut_of(&v(r#"{"truncate_prompt_tokens":-1}"#), true), Ok(Some(Cut { most: None, right: false })));
        assert_eq!(cut_of(&v(r#"{"truncate_prompt_tokens":50,"truncation_side":"right"}"#), false), Ok(Some(Cut { most: Some(50), right: true })));
        assert!(cut_of(&v(r#"{"truncate_prompt_tokens":0}"#), true).unwrap_err().contains("at least 1"));
        assert!(cut_of(&v(r#"{"truncate_prompt_tokens":5,"truncation_side":"right"}"#), true).unwrap_err().contains("oldest turns"));
        assert_eq!(Truncated::field(Some(Truncated::default())), "");
        assert_eq!(
            Truncated::field(Some(Truncated { messages: 2, tokens: 40, shifted: 0, estimated: false })),
            ",\"truncated\":{\"messages\":2,\"tokens\":40}"
        );
        assert_eq!(
            Truncated::field(Some(Truncated { messages: 0, tokens: 40, shifted: 3, estimated: true })),
            ",\"truncated\":{\"messages\":0,\"tokens\":40,\"shifted_tokens\":3,\"tokens_estimated\":true}"
        );
    }

    /// A chat of a system prompt, six turns of twenty words each way (the third with a tool call and its result) and a last question: some 290 tokens on the
    /// made-up model's tokenizer, a word a token.
    fn long_chat(extra: &str) -> String {
        long_chat_as(extra, false)
    }

    /// `long_chat` as the OpenAI API has it, or as Anthropic's (`anthropic`: the system prompt beside the messages, and no tool call).
    fn long_chat_as(extra: &str, anthropic: bool) -> String {
        let words = |who: &str, i: usize| (0..20).map(|k| format!("{who}{i}x{k}")).collect::<Vec<_>>().join(" ");
        let mut m = if anthropic { vec![] } else { vec![r#"{"role":"system","content":"be brief"}"#.to_string()] };
        for i in 0..6 {
            m.push(format!(r#"{{"role":"user","content":"{}"}}"#, words("u", i)));
            if i == 2 && !anthropic {
                m.push(
                    r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#.to_string(),
                );
                m.push(r#"{"role":"tool","tool_call_id":"c1","content":"the result"}"#.to_string());
            }
            m.push(format!(r#"{{"role":"assistant","content":"{}"}}"#, words("a", i)));
        }
        m.push(r#"{"role":"user","content":"what now"}"#.to_string());
        let system = if anthropic { r#","system":"be brief""# } else { "" };
        format!(r#"{{"model":"fake"{system},"messages":[{}]{extra}}}"#, m.join(","))
    }

    /// #562: a chat longer than the context. Through Ollama's API it is answered: its oldest turns are dropped, its system prompt and newest turns kept, a turn is
    /// whole (the kept part begins with a user's message, never a tool's result), and the reply says what was dropped, the prompt count what ran. Through the OpenAI
    /// and Anthropic APIs it is refused as before, unless the request asks with `truncate_prompt_tokens`; `truncate: false` refuses it through Ollama's too.
    #[test]
    fn a_chat_longer_than_the_context_loses_its_oldest_turns_where_it_asks() {
        use crate::server::tests::{at, call, serve_fake, Fake};
        let addr = serve_fake(Fake::new(8, 32), None, 2);
        let o = |extra: &str| json::parse(&call(addr, "/api/chat", &long_chat(&format!(r#","stream":false,"options":{{"num_predict":4}}{extra}"#))).1).unwrap();
        let d = o("");
        let (messages, tokens) = (at(&d, &["truncated", "messages"]).as_u64().unwrap(), at(&d, &["truncated", "tokens"]).as_u64().unwrap());
        let ran = at(&d, &["prompt_eval_count"]).as_u64().unwrap();
        assert!(messages >= 2 && tokens > 100 && ran + 4 <= 128 && at(&d, &["eval_count"]).as_u64() == Some(4), "{d:?}");
        let (st, body) = call(addr, "/api/chat", &long_chat(r#","stream":false,"truncate":false"#));
        assert!(st == 400 && body.contains("maximum context length"), "{body}");
        // what is kept: the system prompt, then whole turns from a user's message on, the newest last
        let sh = Shared {
            tok: crate::tok::tests::toy(&[]),
            chat: None,
            name: "fake".to_string(),
            defaults: Params::default(),
            window: 128,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::new(),
        };
        let p = prepare(&sh, &json::parse(&long_chat(r#","max_tokens":4,"truncate_prompt_tokens":-1"#)).unwrap()).unwrap();
        let kept: Vec<&str> = p.pr.text.lines().collect();
        assert!(kept[0] == "system: be brief" && kept[1].starts_with("user: u") && kept[kept.len() - 2] == "user: what now", "{kept:?}");
        assert_eq!(p.truncated.map(|t| t.messages as u64), Some(messages));
        assert!(!p.pr.text.contains("u0x0") && p.pr.text.contains("u5x0"), "{}", p.pr.text);
        // the OpenAI and Anthropic APIs: refused, unless the request asks
        let (st, body) = call(addr, "/v1/chat/completions", &long_chat(r#","max_tokens":4"#));
        assert!(st == 400 && body.contains("context_length_exceeded"), "{body}");
        let (st, body) = call(addr, "/v1/chat/completions", &long_chat(r#","max_tokens":4,"truncate_prompt_tokens":-1"#));
        let d = json::parse(&body).unwrap();
        assert!(
            st == 200 && at(&d, &["truncated", "messages"]).as_u64() == Some(messages) && at(&d, &["usage", "prompt_tokens"]).as_u64() == Some(ran),
            "{body}"
        );
        let (st, _) = call(addr, "/v1/messages", &long_chat_as(r#","max_tokens":4"#, true));
        assert_eq!(st, 400);
        let (st, body) = call(addr, "/v1/messages", &long_chat_as(r#","max_tokens":4,"truncate_prompt_tokens":-1"#, true));
        assert!(st == 200 && json::parse(&body).unwrap().get("truncated").is_some(), "{body}");
    }

    /// Ollama's `num_ctx` of a request, the model not loaded again: at most the server's context (128 here), the request is held to it: its chat loses its oldest
    /// turns to fit it with room for the reply, and is refused past it with `truncate: false`; its reply ends where that context does, or goes on past it with
    /// `shift`. Past the server's context, the server's holds and the reply says so (`num_ctx`: what it asked, what it had); 0 is the server's.
    #[test]
    fn a_requests_num_ctx_holds_it_within_the_servers_context() {
        use crate::server::tests::{at, call, serve_fake, Fake};
        let addr = serve_fake(Fake::new(8, 32), None, 2);
        let o = |body: &str| json::parse(&call(addr, "/api/chat", body).1).unwrap();
        let d = o(&long_chat(r#","stream":false,"options":{"num_predict":4,"num_ctx":64}"#));
        let ran = at(&d, &["prompt_eval_count"]).as_u64().unwrap();
        assert!(at(&d, &["truncated", "messages"]).as_u64() > Some(2) && ran + 4 <= 64 && d.get("num_ctx").is_none(), "{d:?}");
        let (st, body) = call(addr, "/api/chat", &long_chat(r#","stream":false,"truncate":false,"options":{"num_ctx":64}"#));
        assert!(st == 400 && body.contains("the request's context of 64 tokens (num_ctx; the server's is 128)"), "{body}");
        let short = |options: &str, shift: bool| {
            o(&format!(
                r#"{{"model":"fake","stream":false,"shift":{shift},"messages":[{{"role":"user","content":"go on"}}],"options":{{"num_predict":300{options}}}}}"#
            ))
        };
        let made = |d: &Value| at(d, &["eval_count"]).as_u64().unwrap() + at(d, &["prompt_eval_count"]).as_u64().unwrap();
        for (num_ctx, ends) in [(40, 40), (0, 128)] {
            let d = short(&format!(r#","num_ctx":{num_ctx}"#), false);
            assert_eq!((made(&d), at(&d, &["done_reason"]).as_str(), d.get("num_ctx").is_none()), (ends, Some("length"), true), "num_ctx {num_ctx}: {d:?}");
        }
        let d = short(r#","num_ctx":40"#, true);
        assert_eq!(at(&d, &["eval_count"]).as_u64(), Some(300), "{d:?}");
        // (the sequence never holds more than 40 tokens: of the 300 and the prompt, all but fewer than 40 were dropped)
        assert!(at(&d, &["truncated", "shifted_tokens"]).as_u64().is_some_and(|n| n >= 260), "shifted within a context of 40: {d:?}");
        // (past the server's: its context, and the reply says what was asked)
        let d = short(r#","num_ctx":100000"#, false);
        assert_eq!((made(&d), at(&d, &["num_ctx", "asked"]).as_u64(), at(&d, &["num_ctx", "used"]).as_u64()), (128, Some(100000), Some(128)), "{d:?}");
    }

    /// llama.cpp's `n_keep` (Ollama's `options.num_keep`) and `n_discard` in a shift: the prompt's first `n_keep` tokens kept, the BOS token beside them where the
    /// prompt begins with the template's, -1 the whole prompt, at most the context less 4, the system prompt where none is given; each shift drops `n_discard`
    /// tokens and the reply goes on to its length; what is not a count is refused in words.
    #[test]
    fn a_shift_keeps_and_drops_what_the_request_says() {
        use crate::server::tests::{at, call, serve_fake, Fake};
        let sh = Shared {
            tok: crate::tok::tests::toy_with(&["<s>", "a"], &["<s>"]),
            chat: Some(Chat::from_template("{{ bos_token }}").unwrap().with_tokens(vec![("bos_token", "<s>".to_string())])),
            name: "fake".to_string(),
            defaults: Params::default(),
            window: 128,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: crate::runtime::context::Context::new(),
        };
        let v = |t: &str| json::parse(t).unwrap();
        let (r, ids) = (Request::default(), [1u32, 2, 2, 2, 2, 2]);
        let keep = |t: &str, ids: &[u32], chat: bool| kept(&sh, &v(t), &r, ids, chat, 128);
        assert_eq!((keep(r#"{"n_keep":2}"#, &ids, true), keep(r#"{"n_keep":2}"#, &ids[1..], true), keep(r#"{"n_keep":-1}"#, &ids, true)), (3, 2, 6));
        assert_eq!((keep(r#"{"n_keep":500}"#, &ids, true), keep("{}", &ids, false)), (124, 0));
        assert!(shift_fields(&v(r#"{"n_keep":-2}"#)).unwrap_err().contains("n_keep"));
        assert!(shift_fields(&v(r#"{"n_discard":-1}"#)).unwrap_err().contains("n_discard"));
        let addr = serve_fake(Fake::new(8, 32), None, 2);
        let ask = |options: &str, top: &str| {
            let q = format!(
                r#"{{"model":"fake","stream":false,"shift":true{top},"messages":[{{"role":"system","content":"be brief"}},{{"role":"user","content":"go on"}}],"options":{{"num_predict":300{options}}}}}"#
            );
            call(addr, "/api/chat", &q)
        };
        let d = json::parse(&ask(r#","num_keep":-1"#, r#","n_discard":40"#).1).unwrap();
        let shifted = at(&d, &["truncated", "shifted_tokens"]).as_u64().unwrap();
        assert!(at(&d, &["eval_count"]).as_u64() == Some(300) && shifted > 0 && shifted % 40 == 0, "{d:?}");
        let (st, body) = ask(r#","num_keep":-5"#, "");
        assert!(st == 400 && body.contains("`n_keep` must be -1"), "{body}");
    }

    /// #562: a reply that goes on past the context's end with Ollama's `shift`: asked for 300 tokens on a context of 128, it has them all, and says how many
    /// tokens were dropped while it was written; without `shift` it ends where the context does.
    #[test]
    fn a_reply_shifted_past_the_context_goes_on() {
        use crate::server::tests::{at, call, serve_fake, Fake};
        let addr = serve_fake(Fake::new(8, 32), None, 2);
        let body = |shift: bool| {
            format!(
                r#"{{"model":"fake","stream":false,"shift":{shift},"messages":[{{"role":"system","content":"be brief"}},{{"role":"user","content":"go on"}}],"options":{{"num_predict":300}}}}"#
            )
        };
        let d = json::parse(&call(addr, "/api/chat", &body(true)).1).unwrap();
        assert_eq!((at(&d, &["eval_count"]).as_u64(), at(&d, &["done_reason"]).as_str()), (Some(300), Some("length")), "{d:?}");
        assert!(at(&d, &["truncated", "shifted_tokens"]).as_u64().is_some_and(|n| n >= 128), "{d:?}");
        let d = json::parse(&call(addr, "/api/chat", &body(false)).1).unwrap();
        let (made, prompt) = (at(&d, &["eval_count"]).as_u64().unwrap(), at(&d, &["prompt_eval_count"]).as_u64().unwrap());
        assert!(made + prompt == 128 && d.get("truncated").is_none(), "{d:?}");
    }
}
