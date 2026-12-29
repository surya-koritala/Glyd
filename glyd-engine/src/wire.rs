//! The OpenAI JSON of a reply that is more than a string: log-probabilities (a chat's and a plain completion's), a usage object. Written by hand (no serde), as the rest of the server's JSON is.

use crate::sampler::Lp;
use crate::server::jstr;
use crate::tok::Tok;
use std::collections::HashMap;

/// A log-probability as a JSON number: vLLM holds it to -9999 at the lowest (JSON has no infinity).
pub fn lp_num(x: f64) -> String {
    let x = if x.is_nan() { -9999.0 } else { x.max(-9999.0) };
    format!("{x}")
}

/// A token's text as vLLM writes it in log-probabilities: its own decoding, or `token_id:N` where the request asks for ids.
fn token_text(tok: &Tok, id: u32, as_ids: bool, cache: &mut HashMap<u32, String>) -> String {
    if as_ids {
        return format!("token_id:{id}");
    }
    cache.entry(id).or_insert_with(|| tok.decode(&[id]).unwrap_or_default()).clone()
}

fn bytes_json(s: &str) -> String {
    format!("[{}]", s.bytes().map(|b| b.to_string()).collect::<Vec<_>>().join(","))
}

/// A chat's log-probabilities of the tokens `lps`: `{"content": [{"token", "logprob", "bytes", "top_logprobs": [...]}, ...]}`.
pub fn chat_logprobs(tok: &Tok, lps: &[Lp], as_ids: bool) -> String {
    let mut cache = HashMap::new();
    let entries: Vec<String> = lps
        .iter()
        .map(|lp| {
            let t = token_text(tok, lp.token, as_ids, &mut cache);
            let top: Vec<String> = lp
                .top
                .iter()
                .map(|&(id, l)| {
                    let s = token_text(tok, id, as_ids, &mut cache);
                    format!("{{\"token\":{},\"logprob\":{},\"bytes\":{}}}", jstr(&s), lp_num(l), bytes_json(&s))
                })
                .collect();
            format!("{{\"token\":{},\"logprob\":{},\"bytes\":{},\"top_logprobs\":[{}]}}", jstr(&t), lp_num(lp.logprob), bytes_json(&t), top.join(","))
        })
        .collect();
    format!("{{\"content\":[{}]}}", entries.join(","))
}

/// A plain completion's log-probabilities of the tokens `lps`, as the legacy API has them: `text_offset` (where each token's text begins in the reply, from `*offset`, which moves on), `token_logprobs`, `tokens`
/// and `top_logprobs` (for each token an object of the likeliest tokens' text and log-probability, and last the token itself where it is not one of them: OpenAI's
/// API and vLLM list it always, so there may be one more than were asked for. Tokens of one text are one entry, the likeliest's, which is the first).
pub fn text_logprobs(tok: &Tok, lps: &[Lp], as_ids: bool, offset: &mut usize) -> String {
    let mut cache = HashMap::new();
    let (mut offsets, mut lp_list, mut tokens, mut tops) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for lp in lps {
        let t = token_text(tok, lp.token, as_ids, &mut cache);
        offsets.push(offset.to_string());
        *offset += t.chars().count();
        lp_list.push(lp_num(lp.logprob));
        let mut seen: Vec<String> = Vec::new();
        let mut top = Vec::new();
        for (id, l) in lp.top.iter().copied().chain([(lp.token, lp.logprob)]) {
            let s = token_text(tok, id, as_ids, &mut cache);
            if !seen.contains(&s) {
                top.push(format!("{}:{}", jstr(&s), lp_num(l)));
                seen.push(s);
            }
        }
        tokens.push(jstr(&t));
        tops.push(format!("{{{}}}", top.join(",")));
    }
    format!(
        "{{\"text_offset\":[{}],\"token_logprobs\":[{}],\"tokens\":[{}],\"top_logprobs\":[{}]}}",
        offsets.join(","),
        lp_list.join(","),
        tokens.join(","),
        tops.join(",")
    )
}

/// The prompt's log-probabilities as vLLM's clients read them (`prompt_logprobs`, #576): `null` for the prompt's first token (nothing comes before it), then for
/// each of its other tokens an object keyed by token id (a string) of that token and the likeliest at its place, each with its `logprob`, its `rank` (1 the
/// likeliest; a token that is not among the likeliest given has its place in the whole row, `Lp::rank`) and its `decoded_token`.
pub fn prompt_logprobs(tok: &Tok, lps: &[Lp], as_ids: bool) -> String {
    let mut cache = HashMap::new();
    let mut out = vec!["null".to_string()];
    for lp in lps {
        // (the likeliest are ranked as they are listed, equal ones too; the token itself is one of them, or has its own place in the row)
        let place = |id: u32| lp.top.iter().position(|t| t.0 == id).map(|i| i as u32 + 1);
        let mut entries = vec![(lp.token, lp.logprob, place(lp.token).unwrap_or(lp.rank))];
        entries.extend(lp.top.iter().zip(1..).filter(|((id, _), _)| *id != lp.token).map(|(&(id, x), r)| (id, x, r)));
        let fields: Vec<String> = entries
            .iter()
            .map(|&(id, x, rank)| {
                let t = token_text(tok, id, as_ids, &mut cache);
                format!("\"{id}\":{{\"logprob\":{},\"rank\":{rank},\"decoded_token\":{}}}", lp_num(x), jstr(&t))
            })
            .collect();
        out.push(format!("{{{}}}", fields.join(",")));
    }
    format!("[{}]", out.join(","))
}

/// A plain completion's log-probabilities where it echoes its prompt (`echo` with `logprobs`): the prompt's tokens first, its first token (`first`) with no
/// log-probability (`null`, and `null` likeliest), its others with theirs (`prompt`), then the reply's (`reply`), the offsets running on from the prompt's.
pub fn echo_logprobs(tok: &Tok, first: u32, prompt: &[Lp], reply: &[Lp], as_ids: bool) -> String {
    let mut cache = HashMap::new();
    let head = token_text(tok, first, as_ids, &mut cache);
    let mut offset = head.chars().count();
    let rest: Vec<Lp> = prompt.iter().chain(reply).cloned().collect();
    let body = text_logprobs(tok, &rest, as_ids, &mut offset);
    // (the first token's entry put before the others' in each of the four lists)
    let lists = [("text_offset", "0".to_string()), ("token_logprobs", "null".to_string()), ("tokens", jstr(&head)), ("top_logprobs", "null".to_string())];
    let mut out = body;
    for (key, first) in lists {
        let at = format!("\"{key}\":[");
        let sep = if out.contains(&format!("{at}]")) { "" } else { "," };
        out = out.replacen(&at, &format!("{at}{first}{sep}"), 1);
    }
    out
}

/// A usage object: the prompt counted once, the tokens of every choice added.
pub fn usage(prompt: usize, completion: usize) -> String {
    usage_with(prompt, completion, 0, None)
}

/// `usage`, with the prompt tokens that were found in the cache and not run again where there were any (`prompt_tokens_details.cached_tokens`, as OpenAI's API has it: they are
/// among `prompt_tokens`), and the thinking's share of the completion's tokens where the server follows the model's thinking (`completion_tokens_details.reasoning_tokens`,
/// as OpenAI's API has it: they are among `completion_tokens`; None: a plain completion, or a model with no thinking to count).
pub fn usage_with(prompt: usize, completion: usize, cached: usize, reasoning: Option<usize>) -> String {
    let mut details = if cached > 0 { format!(",\"prompt_tokens_details\":{{\"cached_tokens\":{cached}}}") } else { String::new() };
    if let Some(r) = reasoning {
        details.push_str(&format!(",\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}", r.min(completion)));
    }
    format!("{{\"prompt_tokens\":{prompt},\"completion_tokens\":{completion},\"total_tokens\":{}{details}}}", prompt + completion)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tok::tests::toy;

    #[test]
    fn log_probabilities_as_the_openai_api_writes_them() {
        let t = toy(&["Hi", " there", "é"]);
        let lps =
            vec![Lp { token: 1, logprob: -0.25, top: vec![(1, -0.25), (2, -1.5)], rank: 1 }, Lp { token: 3, logprob: f64::NEG_INFINITY, top: vec![], rank: 1 }];
        let want = "{\"content\":[{\"token\":\"Hi\",\"logprob\":-0.25,\"bytes\":[72,105],\"top_logprobs\":[{\"token\":\"Hi\",\"logprob\":-0.25,\"bytes\":[72,105]},{\"token\":\" there\",\"logprob\":-1.5,\"bytes\":[32,116,104,101,114,101]}]},{\"token\":\"é\",\"logprob\":-9999,\"bytes\":[195,169],\"top_logprobs\":[]}]}";
        assert_eq!(chat_logprobs(&t, &lps, false), want);
        assert_eq!(chat_logprobs(&t, &lps[..1], true), "{\"content\":[{\"token\":\"token_id:1\",\"logprob\":-0.25,\"bytes\":[116,111,107,101,110,95,105,100,58,49],\"top_logprobs\":[{\"token\":\"token_id:1\",\"logprob\":-0.25,\"bytes\":[116,111,107,101,110,95,105,100,58,49]},{\"token\":\"token_id:2\",\"logprob\":-1.5,\"bytes\":[116,111,107,101,110,95,105,100,58,50]}]}]}");
        // the legacy form: offsets in characters from where the reply's text begins
        let mut at = 0;
        let got = text_logprobs(&t, &lps, false, &mut at);
        assert_eq!(
            got,
            "{\"text_offset\":[0,2],\"token_logprobs\":[-0.25,-9999],\"tokens\":[\"Hi\",\"é\"],\"top_logprobs\":[{\"Hi\":-0.25,\" there\":-1.5},{\"é\":-9999}]}"
        );
        assert_eq!(at, 3);
        assert_eq!(usage(10, 5), "{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}");
        assert_eq!(usage_with(10, 5, 0, None), usage(10, 5));
        assert_eq!(
            usage_with(10, 5, 8, None),
            "{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":8}}"
        );
        // (the thinking's share, where the server follows the model's thinking: among the completion's tokens, never more than them)
        assert_eq!(
            usage_with(10, 5, 0, Some(3)),
            "{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"completion_tokens_details\":{\"reasoning_tokens\":3}}"
        );
        assert!(
            usage_with(10, 5, 8, Some(9)).ends_with("\"prompt_tokens_details\":{\"cached_tokens\":8},\"completion_tokens_details\":{\"reasoning_tokens\":5}}")
        );
        assert!(glyd_gpu::json::parse(&got).is_ok() && glyd_gpu::json::parse(want).is_ok());
    }

    /// #576: the prompt's log-probabilities as vLLM's clients read them (null for the first token, then the token and the likeliest by id, each with its rank),
    /// and a plain completion's echo with the prompt's tokens first; with token ids shown, every token is had back from its id, a piece of a character too.
    #[test]
    fn the_prompts_log_probabilities_as_vllm_writes_them() {
        let t = toy(&["Hi", " there", "é"]);
        let lps =
            vec![Lp { token: 2, logprob: -1.5, top: vec![(1, -0.25), (2, -1.5)], rank: 1 }, Lp { token: 3, logprob: -3.0, top: vec![(1, -0.5)], rank: 7 }];
        assert_eq!(
            prompt_logprobs(&t, &lps, false),
            "[null,{\"2\":{\"logprob\":-1.5,\"rank\":2,\"decoded_token\":\" there\"},\"1\":{\"logprob\":-0.25,\"rank\":1,\"decoded_token\":\"Hi\"}},\
             {\"3\":{\"logprob\":-3,\"rank\":7,\"decoded_token\":\"é\"},\"1\":{\"logprob\":-0.5,\"rank\":1,\"decoded_token\":\"Hi\"}}]"
        );
        assert!(prompt_logprobs(&t, &lps, true).contains("\"3\":{\"logprob\":-3,\"rank\":7,\"decoded_token\":\"token_id:3\"}"));
        let reply = [Lp { token: 1, logprob: -0.1, top: vec![], rank: 1 }];
        assert_eq!(
            echo_logprobs(&t, 1, &lps, &reply, false),
            "{\"text_offset\":[0,2,8,9],\"token_logprobs\":[null,-1.5,-3,-0.1],\"tokens\":[\"Hi\",\" there\",\"é\",\"Hi\"],\
             \"top_logprobs\":[null,{\"Hi\":-0.25,\" there\":-1.5},{\"Hi\":-0.5,\"é\":-3},{\"Hi\":-0.1}]}"
        );
        assert_eq!(echo_logprobs(&t, 2, &[], &[], false), "{\"text_offset\":[0],\"token_logprobs\":[null],\"tokens\":[\" there\"],\"top_logprobs\":[null]}");
        // (ids shown: each token is its id, whatever its text is alone)
        let ids = echo_logprobs(&t, 3, &lps[..1], &[], true);
        assert!(ids.contains("\"tokens\":[\"token_id:3\",\"token_id:2\"]"), "{ids}");
        assert!(glyd_gpu::json::parse(&echo_logprobs(&t, 1, &lps, &reply, true)).is_ok());
    }
}
