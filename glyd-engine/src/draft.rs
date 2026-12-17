//! Speculative decoding's drafters (#145): what proposes the tokens a drafting round checks. A round takes the sequence's last token and up to `k` drafted
//! tokens through the model in one verify pass, keeps the drafts up to the model's first disagreement (greedy) or as `Sampler::check_draft` keeps each one
//! (sampled: a draft is kept with the probability the request's draw gives it, else a token is drawn from the rest, so the tokens are distributed as the
//! model's own draws are), adds the model's own token after the last one kept, and goes back in the cache to the kept tokens (`dynamic::Dyn::rewind`: the
//! attention's rows past them are written over, the recurrent states made again over the kept rows). Every route checks drafts the same way
//! (`dynamic::accept`); what differs is where the drafts come from:
//!
//! - `PromptLookup` (here): the tokens that followed the latest earlier occurrence of the context's last few tokens. No weights, no GPU work: a model that
//!   repeats what it was given (code edited, a document quoted, a list continued) has its repeats drafted.
//! - `dynamic::DraftModel`: a smaller model of any family the executor loads, with the served model's tokenizer (`same_vocabulary`), drafting greedily on
//!   the GPU from its own cache of the sequence (`--draft DIR`).
//! - Gemma 4's "-assistant" draft model and the model's own multi-token-prediction head where its description has one (src/dynamic/mod.rs `spec_round`):
//!   drafted on the GPU, reading the big model's hidden state.
//!
//! A model whose state a verify pass cannot go back in (`dynamic::unverifiable_op`) is not drafted, and the start says so.

/// Tokens proposed to follow a sequence.
pub trait Drafter {
    /// Up to `k` tokens proposed to follow `ctx` (the sequence's tokens: its prompt and its reply so far, the last the one the round starts from). Empty:
    /// nothing to propose this round (the round is then a plain step). An error is the GPU's (a draft model's pass).
    fn propose(&mut self, ctx: &[u32], k: usize) -> crate::ffi::Result<Vec<u32>>;
    /// The drafter's name, as the start's line says it.
    fn name(&self) -> &'static str;
}

/// Prompt lookup (n-gram drafting): for n from `max` down to `min`, the context's last n tokens found earlier in it, the latest such place first; the
/// draft the tokens that followed it, up to `k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PromptLookup {
    pub min: usize,
    pub max: usize,
}

impl Default for PromptLookup {
    /// Matches of 2 to 4 tokens: one token alone matches too often to be worth a pass's rows.
    fn default() -> PromptLookup {
        PromptLookup { min: 2, max: 4 }
    }
}

impl Drafter for PromptLookup {
    fn propose(&mut self, ctx: &[u32], k: usize) -> crate::ffi::Result<Vec<u32>> {
        Ok(lookup(ctx, self.min, self.max, k))
    }
    fn name(&self) -> &'static str {
        "prompt lookup"
    }
}

/// `PromptLookup::propose`: the longest suffix of `ctx` of `min` to `max` tokens that occurs earlier in it, at its latest place, and the up to `k` tokens
/// after that place (they may run into the suffix itself, as a repeat does).
pub fn lookup(ctx: &[u32], min: usize, max: usize, k: usize) -> Vec<u32> {
    let len = ctx.len();
    if k == 0 || min == 0 {
        return Vec::new();
    }
    for n in (min..=max.min(len.saturating_sub(1))).rev() {
        let tail = &ctx[len - n..];
        // (a place p whose n tokens are the tail's, before the tail itself: p + n < len; the latest first)
        if let Some(p) = (0..len - n).rev().find(|&p| &ctx[p..p + n] == tail) {
            let from = p + n;
            return ctx[from..(from + k).min(len)].to_vec();
        }
    }
    Vec::new()
}

/// Whether a draft model's tokenizer is the served model's (`draft`, `served`: their tokenizers' pieces by id): the same number of tokens, each id the same
/// piece. Where it is not, why in words: a draft model's tokens are checked as the served model's ids, so another vocabulary drafts nothing it would keep.
pub fn same_vocabulary(draft: &crate::tok::Tok, served: &crate::tok::Tok) -> std::result::Result<(), String> {
    let (d, s) = (draft.vocab_size(), served.vocab_size());
    if d != s {
        return Err(format!("its tokenizer has {d} tokens, the served model's {s}: a draft model must have the served model's tokenizer"));
    }
    match (0..d as u32).find(|&i| draft.piece(i) != served.piece(i)) {
        Some(i) => Err(format!(
            "its tokenizer's token {i} is {:?}, the served model's {:?}: a draft model must have the served model's tokenizer",
            draft.piece(i).unwrap_or_default(),
            served.piece(i).unwrap_or_default()
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{Params, Sampler};

    /// The longest suffix that occurs before wins, at its latest place; the draft is what followed, at most k tokens, and may run into the suffix.
    #[test]
    fn prompt_lookup_drafts_what_followed_the_latest_longest_match() {
        // (the suffix [7 8] occurs at 1 and at 5: the latest, 5, gives [9 4])
        assert_eq!(lookup(&[1, 7, 8, 2, 3, 7, 8, 9, 4, 7, 8], 2, 4, 2), vec![9, 4]);
        // (k caps the draft; the context's end caps it too)
        assert_eq!(lookup(&[1, 7, 8, 9, 4, 7, 8], 2, 4, 1), vec![9]);
        assert_eq!(lookup(&[5, 6, 5, 6], 2, 4, 8), vec![5, 6]);
        // (a longer match is taken before a shorter, later one: [3 7 8] at 2 over [7 8] at 6)
        assert_eq!(lookup(&[0, 1, 3, 7, 8, 1, 7, 8, 2, 9, 3, 7, 8], 2, 4, 3), vec![1, 7, 8]);
        // (a repeated token: the draft runs on into the suffix)
        assert_eq!(lookup(&[4, 4, 4, 4], 2, 4, 3), vec![4]);
        // (no match of min tokens: nothing; nor with k 0, nor a context of one token)
        assert!(lookup(&[1, 2, 3, 4, 5], 2, 4, 4).is_empty());
        assert!(lookup(&[1, 2, 1, 2], 2, 4, 0).is_empty());
        assert!(lookup(&[1], 1, 4, 4).is_empty());
        // (min 1: a single token matches)
        assert_eq!(lookup(&[1, 2, 3, 1], 1, 4, 2), vec![2, 3]);
        let mut d = PromptLookup::default();
        assert_eq!((d.name(), d.propose(&[1, 7, 8, 9, 7, 8], 4).expect("a lookup")), ("prompt lookup", vec![9, 7, 8]));
    }

    /// A draft model's tokenizer must be the served model's: the same pieces at the same ids; another count of tokens, or a piece at another id, is refused
    /// in words.
    #[test]
    fn a_draft_model_must_have_the_served_models_tokenizer() {
        let tok = |name: &str, vocab: &str| {
            let dir = std::env::temp_dir().join(format!("glyd-draftvocab-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let json = format!(
                r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"<unk>"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#
            );
            std::fs::write(dir.join("tokenizer.json"), json).unwrap();
            let t = crate::tok::Tok::load(&dir).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            t
        };
        let served = tok("served", r#""<unk>":0,"a":1,"b":2"#);
        assert_eq!(same_vocabulary(&tok("same", r#""<unk>":0,"a":1,"b":2"#), &served), Ok(()));
        let more = same_vocabulary(&tok("more", r#""<unk>":0,"a":1,"b":2,"c":3"#), &served).unwrap_err();
        assert!(more.contains("4 tokens, the served model's 3"), "{more}");
        let moved = same_vocabulary(&tok("moved", r#""<unk>":0,"b":1,"a":2"#), &served).unwrap_err();
        assert!(moved.contains("token 1 is \"b\", the served model's \"a\""), "{moved}");
    }

    /// A verify pass's rows as a draw reads them: row i's logits (the model's after the round's tokens up to i), and nothing made on a GPU.
    struct Rows(Vec<Vec<f32>>);

    impl crate::sched::Rows for Rows {
        fn top(&mut self, _row: usize) -> Option<Vec<(u32, f32)>> {
            None
        }
        fn processed(&mut self, _row: usize) -> bool {
            false
        }
        fn remake(&mut self, _row: usize, _proc: Option<crate::sampler::Proc>) -> bool {
            false
        }
        fn total(&mut self, _row: usize, _max: f32, _temperature: f32) -> Option<u64> {
            None
        }
        fn bins(&mut self, _row: usize, _q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
            None
        }
        fn tokens(&mut self, _row: usize, _q: &crate::sampler::Query, _cap: usize) -> Option<Vec<(u32, f32)>> {
            None
        }
        fn logit(&mut self, _row: usize, _t: u32) -> Option<f32> {
            None
        }
        fn logits(&mut self, row: usize) -> crate::ffi::Result<Vec<f32>> {
            Ok(self.0[row].clone())
        }
    }

    /// A model of four tokens whose next token turns on the last alone (row `t` its logits after token t).
    const MODEL: [[f32; 4]; 4] = [[1.0, 0.2, -0.5, 0.3], [0.1, -1.0, 1.2, 0.4], [0.6, 0.6, -0.2, -1.5], [-0.3, 1.1, 0.0, 0.5]];

    /// The draw's probabilities of row `l` at `temperature`, its `top_k` largest kept (0: all).
    fn probs(l: &[f32; 4], temperature: f32, top_k: usize) -> [f64; 4] {
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        let kept = if top_k == 0 { 4 } else { top_k };
        let mut p = [0f64; 4];
        for &i in &order[..kept] {
            p[i] = ((l[i] - l[order[0]]) as f64 / temperature as f64).exp();
        }
        let sum: f64 = p.iter().sum();
        p.map(|x| x / sum)
    }

    /// Speculative sampling keeps the model's distribution: a round from token 0 drafts [1 2] (a draft the draw seldom gives, then one it favours), the model's
    /// rows checked by `dynamic::accept` as a GPU's round checks them; the round's first two tokens (the second drawn by a plain step where the round gave one)
    /// over 120,000 rounds, each its own seed, against the exact chance of each pair, at two temperatures with and without a top-k. A chi-square of 16 cells
    /// (15 degrees of freedom) under 45 (a chance below 1 in 10,000 of a correct sampler failing); a draft kept every time, or never, fails it by thousands.
    #[test]
    fn a_sampled_round_keeps_the_models_distribution() {
        let rounds = 120_000u64;
        for (temperature, top_k) in [(1.0f32, 0usize), (0.7, 0), (0.9, 3)] {
            let mut count = [[0u64; 4]; 4];
            let mut kept = 0u64;
            for seed in 0..rounds {
                let mut s = Sampler::new(Params { temperature, top_k, seed, ..Params::default() }, &[]);
                let seq = [0u32, 1, 2];
                let mut rows = Rows(seq.iter().map(|&t| MODEL[t as usize].to_vec()).collect());
                let (mut out, k) = crate::dynamic::accept(&seq, &[0, 0, 0], &mut rows, Some(&mut s)).expect("a round");
                kept += k as u64;
                assert_eq!(out.len(), k + 1);
                if out.len() < 2 {
                    out.push(s.sample(&MODEL[out[0] as usize]));
                }
                count[out[0] as usize][out[1] as usize] += 1;
            }
            let mut chi = 0f64;
            let p0 = probs(&MODEL[0], temperature, top_k);
            for (a, row) in count.iter().enumerate() {
                let p1 = probs(&MODEL[a], temperature, top_k);
                for (b, &c) in row.iter().enumerate() {
                    let want = rounds as f64 * p0[a] * p1[b];
                    if want > 0.0 {
                        chi += (c as f64 - want).powi(2) / want;
                    } else {
                        assert_eq!(c, 0, "a pair the draw never gives: ({a}, {b}) at temperature {temperature}, top-k {top_k}");
                    }
                }
            }
            assert!(chi < 45.0, "temperature {temperature}, top-k {top_k}: chi-square {chi:.1} over 15 degrees of freedom; counts {count:?}");
            // (the drafts were kept some of the time, not always: the check is not one that keeps or drops every draft)
            assert!(kept > rounds / 10 && kept < 2 * rounds, "drafts kept {kept} of {}", 2 * rounds);
        }
    }

    /// Greedy rounds are the model's own greedy tokens: the drafts kept up to the first that is not the model's choice, then the model's choice there.
    #[test]
    fn a_greedy_round_is_the_models_greedy_tokens() {
        let seq = [0u32, 0, 2, 0];
        // (the model's greedy token after each row: 0, 2, 0, 1)
        let big = [0u32, 2, 1, 1];
        let mut rows = Rows(Vec::new());
        assert_eq!(crate::dynamic::accept(&seq, &big, &mut rows, None).expect("a round"), (vec![0, 2, 1], 2));
        // (every draft kept: the model's token after the last too)
        assert_eq!(crate::dynamic::accept(&[0, 0, 2, 1], &big, &mut rows, None).expect("a round"), (vec![0, 2, 1, 1], 3));
        // (the first draft not the model's: one token, the model's)
        assert_eq!(crate::dynamic::accept(&[0, 3], &big, &mut rows, None).expect("a round"), (vec![0], 0));
    }
}
