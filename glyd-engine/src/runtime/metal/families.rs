//! Every layer kind the Metal backend runs, on small random models of the families that have it (`small`), held to the CPU reference: as released and at each
//! level, a prompt in parts and the replies after it, several users in one pass, a conversation taken up again from a marked position. A kernel made wrong on
//! purpose has to be seen.
use super::gpu::{Gpu, SOURCE};
use super::model::tests::{f32_reference, held_to, kept_apart};
use super::model::MetalModel;
use super::small;
use crate::runtime::config::ModelConfig;
use crate::runtime::reference::model::RefModel;
use crate::sched::{ModelStep, PrefillJob, Row};
use crate::weights::Layout;
use std::path::Path;
use std::sync::Arc;

/// The reference of the release in `dir`, its sums f32 and its keys and values bf16 as the backend's.
fn reference(dir: &Path, c: &ModelConfig) -> RefModel {
    let (mut d, _) = crate::runtime::describe::describe_dir_of(dir, c).unwrap();
    d.desc.f32_over_bf16_keys();
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
    let src = crate::runtime::reference::model::described_source(&ck, &d);
    RefModel::load(&d, &src).unwrap()
}

/// What `f` stops with, or None where it runs to its end.
fn stops(f: impl FnOnce()) -> Option<String> {
    let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).err()?;
    let words = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
    Some(words.unwrap_or_else(|| "a panic with no words".into()))
}

/// The small models that run, each written as a release and given to `f` with its name and folder; the names of those `f` stopped at, with why, all at once.
fn each(of: Option<&[&str]>, mut f: impl FnMut(&str, &Path)) {
    let (mut ran, mut failed) = (0, Vec::new());
    for (name, config) in small::taken().into_iter().filter(|(n, _)| of.is_none_or(|of| of.contains(&n.as_str()))) {
        let mut dir = None;
        if let Some(why) = stops(|| f(&name, dir.insert(small::release(&name, &config)))) {
            failed.push(format!("FAIL {name}: {why}"));
        }
        if let Some(dir) = dir {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        ran += 1;
    }
    println!("{ran} small models run");
    assert_eq!(of.map_or(ran, <[_]>::len), ran, "a model named here does not run");
    assert!(ran > 0 && failed.is_empty(), "{} of {ran} models:\n{}", failed.len(), failed.join("\n"));
}

/// Each small model as released: a prompt of 37 tokens in passes of 16 and nine steps after it, the logits and the greedy tokens the reference's (`held_to`,
/// which also runs the reference on its own numbers from start to end).
#[test]
fn every_small_model_as_released_gives_the_references_logits_and_tokens() {
    let gpu = Arc::new(Gpu::open().unwrap());
    each(None, |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let mut m = MetalModel::load(gpu.clone(), dir, &c, 128).unwrap();
        held_to(&mut m, &mut reference(dir, &c), name);
    });
}

/// Each small model at penguin, packed as it loads, and saved at wren; the ones with experts, with Mamba-2 and with linear attention at the two levels between
/// too: the reference's on the weights the CPU decodes from the same packs.
#[test]
fn every_small_model_at_its_levels_gives_the_references_logits_and_tokens() {
    let gpu = Arc::new(Gpu::open().unwrap());
    each(None, |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let (mut m, layouts) = MetalModel::load_penguin(gpu.clone(), dir, &c, 128).unwrap();
        held_to(&mut m, &mut reference(dir, &c), &format!("{name} at penguin ({layouts:?})"));
        let every = ["qwen35moe", "nemotron_latent"].contains(&name);
        for level in [Layout::Int6, Layout::Int5, Layout::Int4].into_iter().filter(|&l| every || l == Layout::Int4) {
            let save = dir.join(level.name());
            crate::pack::run_with(&dir.to_string_lossy(), &save, 2, level, true).unwrap();
            let c = ModelConfig::load(&save).unwrap();
            let (mut m, layouts) = MetalModel::load_saved(gpu.clone(), &save, &c, 128).unwrap();
            held_to(&mut m, &mut f32_reference(&save, &c), &format!("{name} at {} ({layouts:?})", level.name()));
        }
    });
}

/// How far `a` is from `b`, of the largest of `b`.
fn off(a: &[f32], b: &[f32]) -> f32 {
    let most = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / most.max(f32::MIN_POSITIVE)
}

/// Three users of one model whose prompts come while the others are answered, their rows and chunks in the same passes; then a conversation that goes on from
/// inside a reply, and one shared into another slot: each sequence's logits are those of its tokens read alone from the start by a model that has nothing else.
/// Where every pass is computed one way (exact replies) they are the same to the bit. Where a prompt's pass is computed its own way, its sums differ in their
/// last bits from a reply's: each key and value kept is then held to the other's, element by element, and the logits are within 1e-4 of the largest while every
/// one of them is the same bf16. A model with recurrent layers goes on from the marked end of its prompt, any other from where it is asked to.
#[test]
fn users_and_talks_on_one_model_are_each_their_own() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut judged = [0usize; 2];
    each(Some(&["dense", "lfm3", "nemotron", "qwen35", "qwen35moe"]), |name, dir| {
        for exact in [true, false] {
            judged[exact as usize] += users_and_talks(&gpu, name, dir, exact);
        }
    });
    println!("rows held to their own pass: {} to the bit, {} in passes of their own way", judged[1], judged[0]);
    assert!(judged.iter().all(|&n| n >= 100), "{judged:?}");
}

/// `users_and_talks_on_one_model_are_each_their_own` for the model in `dir`, every pass one way (`exact`) or each its own; how many rows of logits it judged.
fn users_and_talks(gpu: &Arc<Gpu>, name: &str, dir: &Path, exact: bool) -> usize {
    let mut judged = 0;
    let (mut worst, mut moved) = (0f32, 0);
    let name = &format!("{name}{}", if exact { ", exact" } else { "" });
    let c = ModelConfig::load(dir).unwrap();
    let load = || {
        let mut m = MetalModel::load(gpu.clone(), dir, &c, 128).unwrap();
        m.set_exact(exact);
        m
    };
    // (the logits `got` of the sequence in slot `s` of `m`, which holds the tokens `text`, against those tokens read whole)
    let mut judge = |m: &MetalModel, s: usize, alone: &mut MetalModel, text: &[u32], got: &[f32], what: &str| -> Vec<f32> {
        let want = alone.forward_last(0, text, 0).unwrap();
        let far = off(got, &want);
        let other = kept_apart(m, s, alone, &format!("{name}, {what}"));
        assert!(!exact || (far == 0.0 && other == 0), "{name}, {what}: off its tokens read whole by {far:.2e}, {other} keys and values another bf16");
        assert!(far <= 1e-4 || other > 0, "{name}, {what}: off its tokens read whole by {far:.2e} with the same keys and values");
        (worst, moved, judged) = (worst.max(far), moved + other, judged + 1);
        want
    };
    let (mut m, mut alone) = (load(), load());
    m.set_users(4).unwrap();
    let lengths = [23usize, 9, 40];
    let mut text: Vec<Vec<u32>> = lengths.iter().enumerate().map(|(s, &n)| (0..n as u32).map(|i| (i * 37 + 11 * s as u32 + 5) % 4000 + 3).collect()).collect();
    let slots = [[0i32], [1], [2], [3]];
    // (each prompt's tokens read so far; the prompts begin two rounds apart, in chunks of 16)
    let mut read = [0usize; 3];
    for round in 0..14 {
        let going: Vec<usize> = (0..3).filter(|&s| read[s] == lengths[s]).collect();
        let coming: Vec<usize> = (0..3).filter(|&s| read[s] < lengths[s] && round >= 2 * s).collect();
        let rows: Vec<Row> = going.iter().map(|&s| Row::new(*text[s].last().unwrap(), text[s].len() - 1, &slots[s])).collect();
        let ends: Vec<usize> = coming.iter().map(|&s| (read[s] + 16).min(lengths[s])).collect();
        let jobs: Vec<PrefillJob> = coming
            .iter()
            .zip(&ends)
            .map(|(&s, &e)| PrefillJob { pages: &slots[s], start: read[s], tokens: &text[s][read[s]..e], last: e == lengths[s] })
            .collect();
        let (a, b) = ModelStep::round(&mut m, &rows, &jobs).unwrap();
        let mut heads: Vec<(usize, u32)> = going.iter().zip(&a).map(|(&s, x)| (s, x.token)).collect();
        for ((&s, &e), x) in coming.iter().zip(&ends).zip(&b) {
            read[s] = e;
            if let Some(x) = x {
                m.mark(s as i32, e).unwrap();
                heads.push((s, x.token));
            }
        }
        for (row, (s, token)) in heads.into_iter().enumerate() {
            let got = ModelStep::logits(&mut m, row).unwrap();
            let want = judge(&m, s, &mut alone, &text[s], &got, &format!("round {round}, user {s}"));
            assert_eq!(token, crate::runtime::cpu::largest(&want).token, "{name}, round {round}, user {s}: the token");
            text[s].push(token);
        }
    }
    let recurs = !name.starts_with("dense");
    // (the first user's talk taken up five tokens into the reply, with other words from there)
    let from = m.resume(0, lengths[0] + 5).unwrap();
    assert_eq!(from, lengths[0] + if recurs { 0 } else { 5 }, "{name}: where the talk goes on from");
    let mut next = text[0][..lengths[0] + 5].to_vec();
    next.extend((0..21).map(|i| i * 53 % 4000 + 7));
    let got = m.forward_last(0, &next[from..], from).unwrap();
    judge(&m, 0, &mut alone, &next, &got, &format!("the talk taken up at {from}"));
    // (and the third's shared into the fourth slot: none of a recurrent model's before the marked position)
    assert_eq!(m.share(2, 3, lengths[2] - 1).unwrap(), if recurs { 0 } else { lengths[2] - 1 }, "{name}: shared before the mark");
    m.reset(3).unwrap();
    assert_eq!(m.share(2, 3, lengths[2]).unwrap(), lengths[2], "{name}: shared at the mark");
    let mut other = text[2][..lengths[2]].to_vec();
    other.extend([9u32, 1234, 77]);
    let got = m.forward_last(3, &other[lengths[2]..], lengths[2]).unwrap();
    judge(&m, 3, &mut alone, &other, &got, "the shared talk");
    // (the one it came from goes on as it was)
    let last = text[2].len() - 1;
    let got = m.forward_last(2, &text[2][last..], last).unwrap();
    judge(&m, 2, &mut alone, &text[2], &got, "the talk that was shared");
    println!("{name}: {judged} rows, the largest distance {worst:.2e}, keys and values another bf16 {moved}");
    judged
}

/// A kernel of each kind made wrong on purpose: the check of `every_small_model_as_released...` stops at the model that has the kind, for what it judges (the
/// keys and values kept, the logits, the token) and for nothing else; it passes with the kernels as they are before the faults and after them.
#[test]
fn a_wrong_kernel_of_each_kind_is_seen() {
    // (the model, what is wrong, the kernel's words and what stands in their place)
    let plants = [
        ("qwen35", "the delta rule adds what the state gives", "* (v - a), o = 0.0f;", "* (v + a), o = 0.0f;"),
        ("qwen35", "the state's decay", "-a * softplus_of(x));", "-a * softplus_of(-x));"),
        ("qwen35", "a convolution's state between two passes", "0.0f : from[(ulong)c * h + t + j]);", "0.0f : 0.0f);"),
        ("qwen35", "an L2 norm over the mean", "(p.kind == 1 ? s : s / float(p.D))", "(s / float(p.D))"),
        ("qwen35", "a gate added", "v = p.with == 1 ? v * u : v + u;", "v += u;"),
        ("nemotron", "the scan's state not decayed", "float e = s[n] * da + fed * B[n];", "float e = s[n] + fed * B[n];"),
        ("nemotron", "the scan's state between two passes", "s[n] = p.fresh != 0 ? 0.0f : s0[n];", "s[n] = 0.0f;"),
        ("nemotron", "a part of a row from its start", "* p.stride + p.at + i % p.wide]", "* p.stride + i % p.wide]"),
        ("lfm3", "what a convolution leaves for the next pass", "to[(ulong)c * h + i] = p.T + i >= h ?", "to[(ulong)c * h + i] = p.T + i > h ?"),
    ];
    let registers = Gpu::open().unwrap().registers;
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut seen = 0;
    each(Some(&["lfm3", "nemotron", "qwen35"]), |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let mut want = reference(dir, &c);
        let mut check = |gpu: &Arc<Gpu>, what: &str| {
            let mut m = MetalModel::load(gpu.clone(), dir, &c, 128).unwrap();
            stops(|| {
                held_to(&mut m, &mut want, what);
            })
        };
        assert_eq!(check(&gpu, name), None, "{name}: with the kernels as they are");
        for (_, what, from, to) in plants.iter().filter(|p| p.0 == name) {
            assert_eq!(SOURCE.matches(from).count(), 1, "{what}: the words to change");
            let wrong = Arc::new(Gpu::built_from(registers, &SOURCE.replace(from, to)).unwrap());
            let why = check(&wrong, &format!("{name}, planted: {what}")).unwrap_or_else(|| panic!("{what}: a wrong kernel was not seen"));
            let judged = ["is kept as", "off the f32 reference by", "the greedy token"].iter().any(|w| why.contains(w));
            assert!(judged, "{what}: the check stopped, and not at what it judges: {why}");
            println!("seen: {why}");
            seen += 1;
        }
        assert_eq!(check(&gpu, name), None, "{name}: with the kernels as they are, after the faults");
    });
    assert_eq!(seen, plants.len(), "every planted fault");
}
