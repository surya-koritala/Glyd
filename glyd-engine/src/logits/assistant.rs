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
/// [0.1, 0.3], the other norms in [0.5, 1.5], a layer's scalar in [0.5, 1], every matrix in +-sqrt(3 / its columns).
pub(super) fn random(dir: &Path) -> Result<()> {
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
    agreeing::written(&own, &tensors)
}

/// The Gemma 4 in `dir` with the draft model of its `draft` directory, `k` guesses at most a round.
pub(super) fn load(dir: &Path, o: &DynOpts, k: usize) -> Result<Dyn> {
    crate::dynamic::gemma4::load_of(dir, &crate::runtime::config::ModelConfig::load(dir)?, Some((&dir.join("draft"), k)), o)
}

/// What the draft model guesses when it follows several sequences against what it guesses for each alone in the rounds of its own (`Dyn::spec_round`), after the same prompts, some of them longer than
/// the window its sliding layers read: read one a pass and all in one, and once more after a step whose rows carried guesses. Nine in ten of them are to be the same at least (a prompt read beside others may
/// leave its last state another last bit, and the guesses of a random model are nearly ties now and then); and the same again when the sequences are read again. How many failed (1 or none).
pub(super) fn as_in_its_rounds(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sched::{Followed, ModelStep, PrefillJob, Row};
    let k = crate::plan::HEAD_GUESSES;
    let o = DynOpts { chunk: 512, ctx: 1024, ..*o };
    let lens = [5usize, 31, 32, 33, 64, 97, 130];
    let mut one = load(dir, &o, k)?;
    let vocab = one.desc().vocab;
    let texts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(u, &n)| (0..n).map(|i| ((i * 7919 + u * 104_729) % (vocab - 3) + 3) as u32).collect()).collect();
    // (of each prompt: the token after it, the guesses there; then a round, and the guesses after the tokens it kept)
    let mut alone = Vec::new();
    for t in &texts {
        one.reset()?;
        let first = one.prefill(t)?.token;
        let guesses = one.round_guesses(first)?;
        let kept = one.spec_round(first, None)?;
        let after = one.round_guesses(kept[kept.len() - 1])?;
        alone.push((first, guesses, kept, after));
    }
    drop(one);
    let run = |together: bool| -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let mut e = load(dir, &o, k)?;
        if e.serve_rows(lens.len())?.is_none_or(|n| n < lens.len()) || !e.head_follows() {
            return err(format!("{case}: the draft model does not follow {} sequences", lens.len()));
        }
        let slots: Vec<[i32; 1]> = (0..lens.len() as i32).map(|s| [s]).collect();
        let passes: Vec<Vec<usize>> = if together { vec![(0..lens.len()).collect()] } else { (0..lens.len()).map(|u| vec![u]).collect() };
        let mut out = vec![(Vec::new(), Vec::new()); lens.len()];
        for pass in passes {
            for &u in &pass {
                e.grow(slots[u][0], lens[u])?;
            }
            let jobs: Vec<PrefillJob> = pass.iter().map(|&u| PrefillJob { pages: &slots[u], start: 0, tokens: &texts[u], last: true }).collect();
            e.prefill_many(&jobs)?;
            drop(jobs);
            let next: Vec<Vec<u32>> = pass.iter().map(|&u| texts[u][1..].iter().copied().chain([alone[u].0]).collect()).collect();
            let seqs: Vec<Followed> = pass.iter().zip(&next).map(|(&u, next)| Followed { slot: slots[u][0], pos: 0, next, guesses: k }).collect();
            for (&u, g) in pass.iter().zip(e.follow(&seqs)?) {
                out[u].0 = g;
            }
        }
        // (one step of all of them, each row's guesses those the round was given, and the draft model asked after the tokens the round kept)
        for (u, a) in alone.iter().enumerate() {
            e.grow(slots[u][0], lens[u] + 1 + a.1.len())?;
        }
        let rows: Vec<Row> = (0..lens.len()).map(|u| Row { drafts: &alone[u].1, ..Row::new(alone[u].0, lens[u], &slots[u]) }).collect();
        ModelStep::decode(&mut e, &rows)?;
        let seqs: Vec<Followed> = alone.iter().enumerate().map(|(u, a)| Followed { slot: slots[u][0], pos: lens[u], next: &a.2, guesses: k }).collect();
        for (o, g) in out.iter_mut().zip(e.follow(&seqs)?) {
            o.1 = g;
        }
        Ok(out)
    };
    let mut fails = 0;
    for together in [false, true] {
        let (got, again) = (run(together)?, run(together)?);
        let count = |f: &dyn Fn(usize) -> (Vec<u32>, Vec<u32>)| {
            let pairs: Vec<(Vec<u32>, Vec<u32>)> = (0..lens.len()).map(f).collect();
            (
                pairs.iter().map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count()).sum::<usize>(),
                pairs.iter().map(|(a, b)| a.len().max(b.len())).sum::<usize>(),
            )
        };
        let (prompts, of) = count(&|u| (got[u].0.clone(), alone[u].1.clone()));
        let (steps, steps_of) = count(&|u| (got[u].1.clone(), alone[u].3.clone()));
        let good = got == again && of == lens.len() * k && steps_of == lens.len() * k && 10 * prompts >= 9 * of && 10 * steps >= 9 * steps_of;
        fails += !good as usize;
        println!(
            "{} {case}: the draft model's guesses for {} sequences after prompts of {lens:?} tokens read {}: {prompts} of {of} those of its own rounds, and after a step that carried guesses {steps} of {steps_of}; run again they are {}",
            if good { "PASS" } else { "FAIL" },
            lens.len(),
            if together { "in one pass" } else { "one a pass" },
            if got == again { "the same" } else { "OTHERS" }
        );
    }
    Ok((fails > 0) as usize)
}
