//! A draft model with no keys of its own beside a random Gemma 4 (`usercheck gemma4 --draft K`): the case's model, and what it guesses for several sequences held to what it guesses for one in the
//! rounds of its own.
use super::{agreeing, gemma4_random, DynOpts};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use std::path::Path;

/// The draft model's config beside `GEMMA4_RANDOM_CONFIG`'s model: its vocabulary, heads and window, another width, a layer of either kind.
const CONFIG: &str = r#"{"architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant", "backbone_hidden_size": 512, "eos_token_id": [1, 106], "tie_word_embeddings": true,
        "text_config": {"model_type": "gemma4_text", "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1,
        "attention_k_eq_v": true, "head_dim": 256, "global_head_dim": 512, "intermediate_size": 512, "vocab_size": 4096, "rms_norm_eps": 1e-6, "sliding_window": 32, "num_kv_shared_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"], "final_logit_softcapping": null, "max_position_embeddings": 4096, "enable_moe_block": false, "hidden_size_per_layer_input": 0,
        "hidden_activation": "gelu_pytorch_tanh", "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}}}}"#;

/// `gemma4_random`'s model in `dir` and a random draft model in its `draft` directory, every tensor at the shape its description gives and drawn as `gemma4_random` draws the model's: the q norms in
/// [0.1, 0.3], the other norms in [0.5, 1.5], a layer's scalar in [0.5, 1], every matrix in +-sqrt(3 / its columns). `agree`: made two that often write the same (`agreed`).
pub(super) fn random(dir: &Path, agree: bool) -> Result<()> {
    gemma4_random(dir)?;
    let own = dir.join("draft");
    let io = |e: std::io::Error| Error(format!("{}: {e}", own.display()));
    std::fs::create_dir_all(&own).map_err(io)?;
    std::fs::write(own.join("config.json"), CONFIG).map_err(io)?;
    let c = crate::gemma4::ConfigG4::load_for(&own, true)?;
    let d = crate::dynamic::gemma4::draft_of(&own, &crate::runtime::config::ModelConfig::load(dir)?)?;
    let mut shapes: Vec<(String, Vec<u64>)> = Vec::new();
    for m in &d.mats {
        shapes.extend(m.members.iter().map(|n| (n.clone(), vec![(m.rows / m.members.len()) as u64, m.cols as u64])));
    }
    for n in &d.small {
        let layer = || n.split('.').find_map(|p| p.parse::<usize>().ok()).unwrap_or(0);
        let long = match n {
            _ if n.ends_with("layer_scalar") => 1,
            _ if n.ends_with("q_norm.weight") => c.attn_of(c.kinds[layer()]).0,
            _ => c.hidden,
        };
        shapes.push((n.clone(), vec![long as u64]));
    }
    shapes.sort();
    let mut r = 0x2026_1224_0000_0004u64;
    let mut uni = move |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    let tensors: Vec<_> = shapes
        .into_iter()
        .map(|(n, shape)| {
            let (lo, hi) = match shape[..] {
                [_, cols] => (-(3.0 / cols as f32).sqrt(), (3.0 / cols as f32).sqrt()),
                _ if n.ends_with("layer_scalar") => (0.5, 1.0),
                _ if n.ends_with("q_norm.weight") => (0.1, 0.3),
                _ => (0.5, 1.5),
            };
            let bytes = (0..shape.iter().product::<u64>()).flat_map(|_| crate::weights::bf16_bits(uni(lo, hi)).to_le_bytes()).collect();
            (n, "BF16".to_string(), shape, bytes)
        })
        .collect();
    if agree {
        return agreed(dir, &own, tensors);
    }
    agreeing::written(&own, &tensors)
}

/// How large a value of the embedding is on average where the first layer reads it, in the values the draft model has room for: a layer's part is about 1. A draft model of the last token alone
/// then guesses about half of what the model writes, and another adapter still changes the reply; at 16 a reply goes round in two or three tokens whatever the adapter.
const LOUD: f32 = 8.0;

/// The model in `dir` and the draft model `small` of its directory `own` written as two that agree often, as `agreeing` makes a model and its draft head: both go mostly by the last token. The
/// embedding is the model's head too, so a loud one would write the last token again for ever: the final norm turns every other value's sign. The draft model reads and writes the first
/// values of the model's embedding, which are the loud ones, and its layers add little.
fn agreed(dir: &Path, own: &Path, mut small: Vec<agreeing::Tensor>) -> Result<()> {
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let mut big = agreeing::tensors(dir)?;
    let values = |t: &agreeing::Tensor| -> Vec<f32> { t.3.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| crate::weights::bf16_bits(x).to_le_bytes()).collect() };
    let of = |ts: &[agreeing::Tensor], end: &str| {
        ts.iter().position(|t| t.0.ends_with(end) && !t.0.contains(".layers.")).ok_or_else(|| Error(format!("no tensor {end}")))
    };
    let (table, norm) = (of(&big, &d.embed)?, of(&big, &d.final_norm)?);
    let (own_table, own_norm, front) = (of(&small, "embed_tokens.weight")?, of(&small, "norm.weight")?, of(&small, "pre_projection.weight")?);
    let (wide, narrow) = (big[table].2[1] as usize, small[own_table].2[1] as usize);
    let mut e = values(&big[table]);
    e.iter_mut().enumerate().for_each(|(i, x)| *x *= if i % wide < narrow { LOUD } else { 1.0 / LOUD });
    let mut w = values(&big[norm]);
    w.iter_mut().skip(1).step_by(2).for_each(|x| *x = -*x);
    small[own_table].3 = bytes(&e.chunks_exact(wide).flat_map(|r| r[..narrow].to_vec()).collect::<Vec<f32>>());
    small[own_norm].3 = bytes(&w[..narrow]);
    (big[table].3, big[norm].3) = (bytes(&e), bytes(&w));
    // (its front takes the token's embedding as it is, in the first half of a row's values, and an eighth of what the model's state gives)
    let mut v = values(&small[front]);
    v.iter_mut().enumerate().for_each(|(i, x)| {
        let (r, c) = (i / (2 * wide), i % (2 * wide));
        *x = if c >= wide { *x / LOUD } else { (r == c) as u8 as f32 };
    });
    small[front].3 = bytes(&v);
    for t in small.iter_mut().filter(|t| t.0.ends_with("post_attention_layernorm.weight") || t.0.ends_with("post_feedforward_layernorm.weight")) {
        t.3 = bytes(&values(t).iter().map(|x| x / LOUD).collect::<Vec<f32>>());
    }
    agreeing::written(dir, &big)?;
    agreeing::written(own, &small)
}

/// The Gemma 4 in `dir` with the draft model of its `draft` directory, `k` guesses at most a round.
pub(super) fn load(dir: &Path, o: &DynOpts, k: usize) -> Result<Dyn> {
    crate::dynamic::gemma4::load_of(dir, &crate::runtime::config::ModelConfig::load(dir)?, Some((&dir.join("draft"), k)), o)
}

/// What the draft model guesses when it follows several sequences against what it guesses for each in a round of its own (`Dyn::spec_round`), on a plain random pair made in `dir`, whose guesses go by
/// everything the draft model reads: after the same prompts, some of them longer than the window its sliding layers read, read one a pass and several in one; and once more after steps whose rows carried
/// guesses, for every other sequence the model's own next tokens with a wrong one behind them, so that some rounds keep several.
///
/// The round starts from the same state and reads the same keys (`Dyn::round_guesses_in`), and every guess has to be the same. That the state is the one after the sequence's own last token is held
/// against an engine that has read the prompt alone: near that one's, and far from any other sequence's. Not the same, for a prompt read beside others is rounded another way than alone, and a random
/// model's guesses are near ties now and then: how many are the same as of the prompt read alone is printed without a verdict. Then with a fault planted, which the same counts are to show. How many
/// failed (1 or none).
pub(super) fn as_in_its_rounds(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::sched::{Followed, ModelStep, PrefillJob, Row};
    let k = crate::plan::HEAD_GUESSES;
    let o = DynOpts { chunk: 512, ctx: 1024, ..*o };
    std::fs::create_dir_all(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    random(dir, false)?;
    const LENS: [usize; 7] = [5, 31, 32, 33, 64, 97, 130];
    let lens: Vec<usize> = [LENS; 3].concat();
    let mut one = load(dir, &o, k)?;
    let vocab = one.desc().vocab;
    let texts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(u, &n)| (0..n).map(|i| ((i * 7919 + u * 104_729) % (vocab - 3) + 3) as u32).collect()).collect();
    // (of each prompt: the token after it, the guesses there; then a round of the guesses given, and the guesses after the tokens it kept)
    let (mut alone, mut leads_of, mut froms) = (Vec::new(), Vec::new(), Vec::new());
    for (u, t) in texts.iter().enumerate() {
        one.reset()?;
        let first = one.prefill(t)?.token;
        let (guesses, leads, from) = one.round_guesses(first)?;
        let mut given = guesses.clone();
        if u % 2 == 0 {
            let mut own = vec![first];
            while own.len() <= k {
                let next = one.spec_round(own[own.len() - 1], None)?;
                own.extend(next);
            }
            given = own[1..=k].to_vec();
            given[k - 1] = (given[k - 1] + 1) % vocab as u32;
            one.reset()?;
            one.prefill(t)?;
        }
        let kept = one.round_given(first, &given)?;
        let (after, leads_after, from_after) = one.round_guesses(kept[kept.len() - 1])?;
        alone.push((first, guesses, given, kept, after));
        leads_of.push((leads, leads_after));
        froms.push([from, from_after]);
    }
    drop(one);
    let mut leads: Vec<f32> = leads_of.iter().flat_map(|(a, b)| a.iter().chain(b)).copied().collect();
    leads.sort_by(f32::total_cmp);
    let several = alone.iter().filter(|a| a.3.len() > 1).count();
    // (as many sequences a step as have their rows and guesses in one of the most rows the engine makes logits for)
    let together_in_a_step = crate::dynamic::EXACT_ROWS / (1 + k);
    // (how far a state is from another, as a share of the other's length)
    let apart = |a: &[u16], b: &[u16]| -> f32 {
        let of = |x: &u16| f32::from_bits((*x as u32) << 16);
        let (d, l) = a.iter().zip(b).fold((0.0f32, 0.0f32), |(d, l), (x, y)| (d + (of(x) - of(y)).powi(2), l + of(y).powi(2)));
        (d / l).sqrt()
    };
    // Of a sequence, after its prompt and after its step: what the draft model guessed as it followed them all, and in a round of the sequence's own from there; how far the state it went on from is from
    // the one of the prompt read alone, and from the nearest of the other sequences'.
    #[derive(Clone, Default, PartialEq)]
    struct Got {
        followed: Vec<u32>,
        own: Vec<u32>,
        far: f32,
        others: f32,
    }
    // (`fault`: a planted one, which guesses go on from another sequence's state, or are asked a place early)
    let run = |together: bool, fault: Option<fn(&Dyn, bool)>| -> Result<Vec<[Got; 2]>> {
        let mut e = load(dir, &o, k)?;
        if e.serve_rows(lens.len())?.is_none_or(|n| n < lens.len()) || !e.head_follows() {
            return err(format!("{case}: the draft model does not follow {} sequences", lens.len()));
        }
        if let Some(f) = fault {
            f(&e, true);
        }
        let slots: Vec<[i32; 1]> = (0..lens.len() as i32).map(|s| [s]).collect();
        let a_pass = if together { LENS.len() } else { 1 };
        let passes: Vec<Vec<usize>> = (0..lens.len()).collect::<Vec<_>>().chunks(a_pass).map(<[usize]>::to_vec).collect();
        let mut out = vec![<[Got; 2]>::default(); lens.len()];
        // (`seqs` are the sequences `us` after their prompts, or `i` 1 after their steps: followed all at once, then each in a round of its own)
        let mut asked = |e: &mut Dyn, us: &[usize], seqs: &[Followed], i: usize| -> Result<()> {
            let followed = e.follow(seqs)?;
            let states = e.head_saw();
            if states.len() != us.len() {
                return err(format!("{case}: {} states read for the guesses of {} sequences", states.len(), us.len()));
            }
            for (((&u, q), followed), state) in us.iter().zip(seqs).zip(followed).zip(&states) {
                let own = e.round_guesses_in(q.slot as usize, q.pos + q.next.len(), state, q.next[q.next.len() - 1])?;
                let others = (0..lens.len()).filter(|&v| v != u).flat_map(|v| &froms[v]).map(|x| apart(state, x)).fold(f32::MAX, f32::min);
                out[u][i] = Got { followed, own, far: apart(state, &froms[u][i]), others };
            }
            Ok(())
        };
        e.head_saw();
        for pass in passes {
            for &u in &pass {
                e.grow(slots[u][0], lens[u])?;
            }
            let jobs: Vec<PrefillJob> = pass.iter().map(|&u| PrefillJob { pages: &slots[u], start: 0, tokens: &texts[u], last: true }).collect();
            e.prefill_many(&jobs)?;
            drop(jobs);
            let next: Vec<Vec<u32>> = pass.iter().map(|&u| texts[u][1..].iter().copied().chain([alone[u].0]).collect()).collect();
            let seqs: Vec<Followed> = pass.iter().zip(&next).map(|(&u, next)| Followed { slot: slots[u][0], pos: 0, next, guesses: k }).collect();
            asked(&mut e, &pass, &seqs, 0)?;
        }
        // (steps of all of them, each row's guesses those the round was given, and the draft model asked after the tokens the round kept)
        for (u, a) in alone.iter().enumerate() {
            e.grow(slots[u][0], lens[u] + 1 + a.2.len())?;
        }
        let all: Vec<usize> = (0..lens.len()).collect();
        for step in all.chunks(together_in_a_step) {
            let rows: Vec<Row> = step.iter().map(|&u| Row { drafts: &alone[u].2, ..Row::new(alone[u].0, lens[u], &slots[u]) }).collect();
            ModelStep::decode(&mut e, &rows)?;
            let seqs: Vec<Followed> = step.iter().map(|&u| Followed { slot: slots[u][0], pos: lens[u], next: &alone[u].3, guesses: k }).collect();
            asked(&mut e, step, &seqs, 1)?;
        }
        Ok(out)
    };
    let mut fails = 0;
    let all = lens.len() * k;
    for together in [false, true] {
        let (got, again) = (run(together, None)?, run(together, None)?);
        // (the same guesses of `all`, after the prompts and after the steps; a list too short has none the same at its missing places)
        let same = |a: &dyn Fn(usize, usize) -> Vec<u32>, b: &dyn Fn(usize, usize) -> Vec<u32>| {
            [0, 1].map(|i| (0..lens.len()).map(|u| a(u, i).iter().zip(&b(u, i)).filter(|(x, y)| x == y).count()).sum::<usize>())
        };
        let read_alone = |u: usize, i: usize| if i == 0 { alone[u].1.clone() } else { alone[u].4.clone() };
        let own = same(&|u, i| got[u][i].followed.clone(), &|u, i| got[u][i].own.clone());
        let most = got.iter().flatten().map(|g| g.far).fold(0.0, f32::max);
        let least = got.iter().flatten().map(|g| g.others).fold(f32::MAX, f32::min);
        let good = several > 1 && got == again && own == [all; 2] && most < 0.05 && least > 0.5;
        fails += !good as usize;
        let how = if together { "seven in one pass" } else { "one a pass" };
        println!(
            "{} {case}: the draft model's guesses for {} sequences after prompts of {LENS:?} tokens read {how}: {} of {all} those of a round of the sequence's own from there, and after steps that carried \
             guesses, of which {several} sequences kept some, {} of {all}; read again {}; the states they go on from at most {most:.4} of their length from those of the prompts read alone, where another \
             sequence's is {least:.2} away or more",
            if good { "PASS" } else { "FAIL" },
            lens.len(),
            own[0],
            own[1],
            if got == again { "the same" } else { "OTHERS" },
        );
        // (of each sequence whose guesses are others than the prompt's read alone: how sure that one's round was of the first of them)
        let lone = same(&|u, i| got[u][i].followed.clone(), &read_alone);
        let unsure = (0..lens.len()).flat_map(|u| [(u, 0, &leads_of[u].0), (u, 1, &leads_of[u].1)]).filter_map(|(u, i, l)| {
            let b = read_alone(u, i);
            (0..k).find(|&j| got[u][i].followed.get(j) != b.get(j)).map(|j| l[j])
        });
        println!(
            "  {case}: read {how}, {} and {} of {all} guesses are those after the prompt read alone; the first others had a lead of at most {:.3} there, the median lead is {:.3}",
            lone[0],
            lone[1],
            unsure.fold(0.0, f32::max),
            leads[leads.len() / 2]
        );
    }
    // (the check sees a fault: with one planted the guesses are others, the first ones too where they are asked a place early, and the first ones alone the same where the later go on from another's state)
    let faults: [(&str, fn(&Dyn, bool), bool); 2] =
        [("the later guesses going on from another sequence's state", Dyn::head_astray, true), ("the guesses asked a place early", Dyn::head_early, false)];
    for (said, fault, first_alike) in faults {
        let got = run(true, Some(fault))?;
        let at = |places: std::ops::Range<usize>| -> (usize, usize) {
            let pairs = got.iter().flatten().flat_map(|g| places.clone().map(move |i| g.followed.get(i) == g.own.get(i)));
            pairs.fold((0, 0), |(same, of), x| (same + x as usize, of + 1))
        };
        let ((first, of), (later, later_of)) = (at(0..1), at(1..k));
        let good = 10 * later < 9 * later_of && if first_alike { first == of } else { 10 * first < 9 * of };
        fails += !good as usize;
        println!(
            "{} {case}: a planted fault, {said}: {first} of {of} first guesses and {later} of {later_of} later ones those of the rounds of their own",
            if good { "PASS" } else { "FAIL" }
        );
    }
    Ok((fails > 0) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamic::gemma4::made_for;
    use crate::gemma4::ConfigG4;

    /// A draft model is one of the model it was made for: one for another width, with other tokens, or whose query heads the model's key-value heads do not share evenly is told apart before anything of it is
    /// loaded, and what does not fit is said. The model's own is taken, whether its config names the width or not, and so is one with more query heads that are shared evenly.
    #[test]
    fn a_draft_model_of_another_model_is_named_as_one() {
        let c = ConfigG4::parse(super::super::GEMMA4_RANDOM_CONFIG, None, false).unwrap();
        let of = |from: &str, to: &str, width: Option<u64>| {
            assert!(CONFIG.contains(from), "{from}");
            made_for(&ConfigG4::parse(&CONFIG.replacen(from, to, 1), None, true).unwrap(), width, &c).map_err(|e| e.msg)
        };
        let (heads, tokens) = (r#""num_attention_heads": 4"#, r#""vocab_size": 4096"#);
        for r in [of(heads, heads, Some(512)), of(heads, heads, None), of(heads, r#""num_attention_heads": 8"#, Some(512))] {
            assert_eq!(r, Ok(()));
        }
        let said = |r: std::result::Result<(), String>, why: &str| assert!(r.as_ref().is_err_and(|e| e.contains(why)), "{r:?}");
        said(of(heads, heads, Some(384)), "made for a model 384 wide, and this one is 512 wide");
        said(of(tokens, r#""vocab_size": 8192"#, Some(512)), "writes 8192 tokens, and this model has 4096");
        said(
            of(heads, r#""num_attention_heads": 1"#, Some(512)),
            "its number of query heads (1) is not a multiple of the 2 key-value heads of this model's sliding attention",
        );
        said(of(heads, r#""num_attention_heads": 3"#, Some(512)), "its number of query heads (3) is not a multiple of the 2");
        let global = ConfigG4 { kinds: vec![crate::gemma4::KindG4::Global; c.layers], ..c.clone() };
        let own = ConfigG4::parse(CONFIG, None, true).unwrap();
        said(made_for(&own, Some(512), &global).map_err(|e| e.msg), "reads the keys of a sliding attention layer, and this model has none");
    }
}
