//! Every layer kind the Metal backend runs, on small random models of the families that have it (`small`), held to the CPU reference: as released and at each
//! level, a prompt in parts and the replies after it, several users in one pass, a conversation taken up again from a marked position. A kernel made wrong on
//! purpose has to be seen.
use super::gpu::{Gpu, SOURCE};
use super::model::tests::{a_step_is_seen, f32_reference, head_in_f32, held_to, keeps_prompt, kept_apart, prompt_tokens, recurs, slot_held_to};
use super::model::MetalModel;
use super::small;
use super::takes::{kinds, RUNS};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::Described;
use crate::runtime::kinds::{
    Act, Attn, Between, Block, Body, Comp, Ffn, GateFrom, Mixer, Mla, Mlp, ModelDesc, Moe, Norm, NormKind, NormWeight, Residual, RouterScore,
};
use crate::runtime::reference::model::RefModel;
use crate::sched::{ModelStep, PrefillJob, Row};
use crate::weights::Layout;
use std::path::Path;
use std::sync::Arc;

/// The positions a check's model has room for: 128, or 192 where its prompt is longer (`prompt_tokens`).
fn room(d: &ModelDesc) -> usize {
    if prompt_tokens(d) > 37 {
        192
    } else {
        128
    }
}

/// `room` of the release in `dir`.
fn room_of(dir: &Path, c: &ModelConfig) -> usize {
    room(&crate::runtime::describe::describe_dir_of(dir, c).unwrap().0.desc)
}

/// The reference of the release in `dir`, its sums f32 and its keys and values bf16 as the backend's.
pub fn reference(dir: &Path, c: &ModelConfig) -> RefModel {
    let (mut d, _) = crate::runtime::describe::describe_dir_of(dir, c).unwrap();
    d.desc.f32_over_bf16_keys();
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
    let src = crate::runtime::reference::model::described_source(&ck, &d);
    let mut m = RefModel::load(&d, &src).unwrap();
    crate::runtime::cpu::put_token_map(&mut m, dir).unwrap();
    m
}

/// What `f` stops with, or None where it runs to its end.
pub fn stops(f: impl FnOnce()) -> Option<String> {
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

/// How many models were held to the reference with each kind the backend says it runs (`RUNS`), and how far the furthest was. A kind that none of them had is
/// one whose check held nothing, unless each model with it is of a family that has no such level on any GPU (`none`).
struct Held(Vec<(usize, f32)>, Vec<usize>);

impl Held {
    fn new() -> Held {
        Held(vec![(0, 0.0); RUNS.len()], vec![0; RUNS.len()])
    }

    /// The model in `dir` has no save to hold: its family has no such level.
    fn none(&mut self, dir: &Path, c: &ModelConfig) {
        let of = kinds(&crate::runtime::describe::describe_dir_of(dir, c).unwrap().0).names();
        self.1.iter_mut().zip(RUNS).filter(|(_, k)| of.contains(k)).for_each(|(n, _)| *n += 1);
    }

    /// The model in `dir` was held, `off` its largest distance.
    fn put(&mut self, dir: &Path, c: &ModelConfig, m: &MetalModel, off: f32) {
        let d = crate::runtime::describe::describe_dir_of(dir, c).unwrap().0;
        // (what a plan counts of its index caches is what they hold, a pool begun counted whole)
        let (held, planned) = (m.index_bytes() as f64, super::takes::beside(&d).0 * super::gpu::cache_rows(room(&d.desc)) as f64);
        assert!(held >= planned - 1.0 && held <= planned * 1.05, "{}: {held} bytes of index caches, {planned} planned", dir.display());
        let of = kinds(&d).names();
        for (h, _) in self.0.iter_mut().zip(RUNS).filter(|(_, k)| of.contains(k)) {
            *h = (h.0 + 1, h.1.max(off));
        }
    }

    fn told(&self, what: &str) {
        for (((n, off), left), k) in self.0.iter().zip(&self.1).zip(RUNS) {
            println!("KIND {k} | {what}: {n} small models, the largest distance {off:.2e}; {left} of families without the level");
        }
        let none: Vec<_> = self.0.iter().zip(&self.1).zip(RUNS).filter(|((h, left), _)| h.0 == 0 && **left == 0).map(|(_, k)| k).collect();
        assert!(none.is_empty(), "{what}: no model was held with {none:?}");
    }
}

/// Each small model as released: a prompt (`prompt_tokens`) in passes of 16 and nine steps after it, the logits and the greedy tokens the reference's (`held_to`,
/// which also runs the reference on its own numbers from start to end).
#[test]
fn every_small_model_as_released_gives_the_references_logits_and_tokens() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut held = Held::new();
    each(None, |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let mut m = MetalModel::load(gpu.clone(), dir, &c, room_of(dir, &c)).unwrap();
        let off = held_to(&mut m, &mut reference(dir, &c), name);
        held.put(dir, &c, &m, off);
    });
    held.told("as released");
}

/// The limit within which a kept key may be another rounding than the reference's grows with the layers before it, and a model of attention among other layers
/// has more of them than one of attention alone. A key a single bf16 step off, where it is no near tie, is seen all the same, in every attention layer.
#[test]
fn a_key_one_step_off_is_seen_in_a_mixed_model() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut layers = 0;
    let of = ["lfm3", "minicpm", "nemotron", "qwen35", "qwen35moe"];
    each(Some(&of), |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let mut m = MetalModel::load(gpu.clone(), dir, &c, room_of(dir, &c)).unwrap();
        layers += a_step_is_seen(&mut m, &mut reference(dir, &c), name);
    });
    println!("a step seen in each of {layers} layers");
    assert!(layers >= of.len(), "{layers} layers of attention");
}

/// Each small model at penguin, packed as it loads, and saved at kestrel, linnet and wren (and at penguin where the packer makes such a save,
/// `small::saved_at_penguin`; a family that the engine runs at penguin alone has no others): the reference's on the weights the CPU decodes from the same packs.
#[test]
fn every_small_model_at_its_levels_gives_the_references_logits_and_tokens() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut penguin = Held::new();
    let mut lossy = [Layout::Int6, Layout::Int5, Layout::Int4].map(|l| (l, Held::new()));
    let mut penguins = 0;
    each(None, |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let (mut m, layouts) = MetalModel::load_penguin(gpu.clone(), dir, &c, room_of(dir, &c)).unwrap();
        let off = held_to(&mut m, &mut reference(dir, &c), &format!("{name} at penguin ({layouts:?})"));
        penguin.put(dir, &c, &m, off);
        let has_them = small::lossy(&c);
        for level in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            if level != Layout::Tiered && !has_them {
                lossy.iter_mut().filter(|(l, _)| *l == level).for_each(|(_, h)| h.none(dir, &c));
                continue;
            }
            let save = dir.join(level.name());
            match level {
                Layout::Tiered if !small::saved_at_penguin(name, dir, &save) => continue,
                Layout::Tiered => penguins += 1,
                _ => crate::pack::run_with(&dir.to_string_lossy(), &save, 2, level, true).unwrap(),
            }
            let c = ModelConfig::load(&save).unwrap();
            let (mut m, layouts) = MetalModel::load_saved(gpu.clone(), &save, &c, room_of(dir, &c)).unwrap();
            let off = held_to(&mut m, &mut f32_reference(&save, &c), &format!("{name} at {} ({layouts:?})", level.name()));
            lossy.iter_mut().filter(|(l, _)| *l == level).for_each(|(_, h)| h.put(&save, &c, &m, off));
            std::fs::remove_dir_all(&save).unwrap();
        }
    });
    println!("{penguins} small models held from a save at penguin too");
    assert!(penguins >= 15, "{penguins} saves at penguin");
    penguin.told("at penguin");
    lossy.iter().for_each(|(l, h)| h.told(&format!("at {}", l.name())));
}

/// Three users of one model whose prompts come while the others are answered, their rows and chunks in the same passes; then a conversation that goes on from
/// inside a reply, and one shared into another slot. Where every pass is computed one way (exact replies), each sequence's logits, keys and values are to the
/// bit those of its tokens read alone from the start by a model that has nothing else. Where a prompt's pass is computed its own way, its sums differ in their
/// last bits from a reply's: each sequence is then held to the reference on its own tokens and on the keys and values it keeps (`slot_held_to`). A model with
/// recurrent layers goes on from the marked end of its prompt, any other from where it is asked to.
#[test]
fn users_and_talks_on_one_model_are_each_their_own() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut judged = [0usize; 2];
    // (each state a sequence has of its own: keys and values, a convolution's rows, Mamba-2's, the two delta rules', latents, a cache a pass of looped depth, the
    // prompt's end that a window reads, the last tokens an n-gram memory reads, an indexer's keys and its pools, a compressed attention's, another layer's)
    let of = [
        "deepseek_v4",
        "deepseek_v41",
        "dense",
        "hunyuan",
        "inkling",
        "inkling2",
        "lfm3",
        "ling",
        "ling_looped",
        "minimax",
        "nemotron",
        "qwen35",
        "qwen35moe",
        "qwen4x",
        "step5",
        "unlimited_ocr",
    ];
    each(Some(&of), |name, dir| {
        for exact in [true, false] {
            judged[exact as usize] += users_and_talks(&gpu, name, dir, exact);
        }
    });
    println!("rows held: {} to the bit to their tokens read alone, {} to the reference", judged[1], judged[0]);
    assert!(judged.iter().all(|&n| n >= 100), "{judged:?}");
}

/// `users_and_talks_on_one_model_are_each_their_own` for the model in `dir`, every pass one way (`exact`) or each its own; how many rows of logits it judged.
fn users_and_talks(gpu: &Arc<Gpu>, name: &str, dir: &Path, exact: bool) -> usize {
    let mut judged = 0;
    let mut worst = 0f32;
    let name = &format!("{name}{}", if exact { ", exact" } else { "" });
    let c = ModelConfig::load(dir).unwrap();
    let load = || {
        let mut m = MetalModel::load(gpu.clone(), dir, &c, room_of(dir, &c)).unwrap();
        m.set_exact(exact);
        head_in_f32(&mut m);
        m
    };
    let (mut m, mut alone, mut reference) = (load(), load(), reference(dir, &c));
    // (the logits `got` of the sequence in slot `s` of `m`, which holds the tokens `text`, the first `prompt` its prompt, against those tokens read whole; the
    // logits those give)
    let mut judge = |m: &MetalModel, s: usize, text: &[u32], prompt: usize, got: &[f32], what: &str| -> Vec<f32> {
        let what = format!("{name}, {what}");
        judged += 1;
        if !exact {
            let (off, want) = slot_held_to(&mut reference, m, s, text, got, &what);
            worst = worst.max(off);
            return want;
        }
        alone.prompt_len(0, prompt).unwrap();
        let want = alone.forward_last(0, text, 0).unwrap();
        let bits = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let other = kept_apart(m, s, &alone, &what);
        assert!(bits == 0 && other == 0, "{what}: {bits} logits and {other} keys and values are not to the bit those of its tokens read whole");
        want
    };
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
        for &s in &coming {
            m.prompt_len(s as i32, lengths[s]).unwrap();
        }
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
            let want = judge(&m, s, &text[s], lengths[s], &got, &format!("round {round}, user {s}"));
            assert_eq!(token, crate::runtime::cpu::largest(&want).token, "{name}, round {round}, user {s}: the token");
            text[s].push(token);
        }
    }
    let recurs = recurs(&m);
    // (a token written under a window that keeps the prompt is not what it is in a longer prompt: the talk goes on from the prompt's end)
    let windowed = keeps_prompt(&m);
    // (the first user's talk taken up five tokens into the reply, with other words from there)
    let from = m.resume(0, lengths[0] + 5).unwrap();
    assert_eq!(from, lengths[0] + if recurs || windowed { 0 } else { 5 }, "{name}: where the talk goes on from");
    let mut next = text[0][..lengths[0] + 5].to_vec();
    next.extend((0..21).map(|i| i * 53 % 4000 + 7));
    m.prompt_len(0, next.len()).unwrap();
    let got = m.forward_last(0, &next[from..], from).unwrap();
    judge(&m, 0, &next, next.len(), &got, &format!("the talk taken up at {from}"));
    // (and the third's shared into the fourth slot: none of a recurrent model's before the marked position)
    assert_eq!(m.share(2, 3, lengths[2] - 1).unwrap(), if recurs { 0 } else { lengths[2] - 1 }, "{name}: shared before the mark");
    m.reset(3).unwrap();
    assert_eq!(m.share(2, 3, lengths[2]).unwrap(), lengths[2], "{name}: shared at the mark");
    let mut other = text[2][..lengths[2]].to_vec();
    other.extend([9u32, 1234, 77]);
    m.prompt_len(3, other.len()).unwrap();
    let got = m.forward_last(3, &other[lengths[2]..], lengths[2]).unwrap();
    judge(&m, 3, &other, other.len(), &got, "the shared talk");
    // (the one it came from goes on as it was)
    let last = text[2].len() - 1;
    let got = m.forward_last(2, &text[2][last..], last).unwrap();
    judge(&m, 2, &text[2], lengths[2], &got, "the talk that was shared");
    // (nor is a written token shared with another prompt)
    m.reset(3).unwrap();
    let (all, whole) = (text[2].len(), if windowed { lengths[2] } else { text[2].len() });
    assert_eq!(m.share(2, 3, all).unwrap(), whole, "{name}: shared with what was written");
    println!("{name}: {judged} rows, the largest distance from the f32 reference {worst:.2e}");
    judged
}

/// A kernel of each kind made wrong on purpose: the check of `every_small_model_as_released...` stops at the model that has the kind, for what it judges (the
/// keys and values kept, the logits, the token) and for nothing else; it passes with the kernels as they are before the faults and after them.
#[test]
fn a_wrong_kernel_of_each_kind_is_seen() {
    let plants = small::PLANTS;
    let mut of: Vec<&str> = plants.iter().map(|p| p.0).collect();
    of.sort_unstable();
    of.dedup();
    let registers = Gpu::open().unwrap().registers;
    let gpu = Arc::new(Gpu::open().unwrap());
    let mut seen = 0;
    each(Some(&of), |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let mut want = reference(dir, &c);
        let mut check = |gpu: &Arc<Gpu>, what: &str| {
            let mut m = MetalModel::load(gpu.clone(), dir, &c, room_of(dir, &c)).unwrap();
            stops(|| {
                held_to(&mut m, &mut want, what);
            })
        };
        assert_eq!(check(&gpu, name), None, "{name}: with the kernels as they are");
        for (_, what, from, to) in plants.iter().filter(|p| p.0 == name) {
            assert_eq!(SOURCE.matches(from).count(), 1, "{what}: the words to change");
            let wrong = Arc::new(Gpu::built_from(registers, &SOURCE.replace(from, to)).unwrap());
            let why = check(&wrong, &format!("{name}, planted: {what}")).unwrap_or_else(|| panic!("{what}: a wrong kernel was not seen"));
            assert!(judged(&why), "{what}: the check stopped, and not at what it judges: {why}");
            println!("seen: {why}");
            seen += 1;
        }
        assert_eq!(check(&gpu, name), None, "{name}: with the kernels as they are, after the faults");
    });
    assert_eq!(seen, plants.len(), "every planted fault");
}

fn blocks(d: &mut Described, f: impl FnMut(&mut Block)) {
    d.desc.blocks.iter_mut().for_each(f)
}

fn norms(d: &mut Described, f: impl Fn(&mut Norm)) {
    blocks(d, |b| f(&mut b.norm_in));
    f(&mut d.desc.final_norm);
}

fn attentions(d: &mut Described, f: impl Fn(&mut Attn)) {
    blocks(d, |b| {
        if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
            f(a)
        }
    })
}

fn latents(d: &mut Described, f: impl Fn(&mut Mla)) {
    blocks(d, |b| {
        if let Body::Mixer(Mixer::Mla(a)) = &mut b.body {
            f(a)
        }
    })
}

fn compressed(d: &mut Described) -> impl Iterator<Item = &mut Comp> {
    d.desc.blocks.iter_mut().filter_map(|b| if let Body::Mixer(Mixer::Compressed(c)) = &mut b.body { Some(c) } else { None })
}

fn mixtures(d: &mut Described, f: impl Fn(&mut Moe)) {
    blocks(d, |b| {
        if let Body::Ffn(Ffn::Moe(m)) = &mut b.body {
            f(m)
        }
    })
}

/// Every MLP: a dense one, the experts', the one beside them.
fn mlps(d: &mut Described, f: impl Fn(&mut Mlp)) {
    blocks(d, |b| match &mut b.body {
        Body::Ffn(Ffn::Mlp(m)) => f(m),
        Body::Ffn(Ffn::Moe(m)) => [Some(&mut m.expert), m.shared.as_mut()].into_iter().flatten().for_each(&f),
        _ => {}
    })
}

fn another(a: &mut Act) {
    *a = if *a == Act::Silu { Act::GeluTanh } else { Act::Silu };
}

/// The model `d` with the kind `kind` left out, or read as the plain one beside it; or, where its weights would not fit then, the tensors that are to be given
/// it in the opposite order: those of a role of the first block that has the kind.
fn without(kind: &str, d: &mut Described) -> Vec<String> {
    let at = kinds(d).0.iter().find(|x| x.1 == kind).and_then(|x| x.0);
    let turned = |d: &Described, roles: &[&str]| -> Vec<String> {
        // (a kind the model's head has too is no one block's: the first block with one of the roles)
        let first = at.or_else(|| d.blocks.iter().position(|b| b.iter().any(|(r, _)| roles.contains(&r.as_str()))));
        let of = d.blocks[first.expect("a block with the kind")].iter().filter(|(r, _)| roles.contains(&r.as_str()));
        let names: Vec<String> = of.flat_map(|(_, s)| s.names()).collect();
        assert!(!names.is_empty(), "{kind}: none of the roles {roles:?}");
        names
    };
    let own = |d: &Described, role: &str| -> Vec<String> {
        let of = d.blocks.iter().flatten().chain(&d.extra).filter(|(r, _)| r == role);
        of.flat_map(|(_, s)| s.names()).collect()
    };
    let plain = |b: &mut Block| b.residual = Residual::Add;
    match kind {
        "a norm after a block" => blocks(d, |b| b.norm_out = None),
        "a LayerNorm" => norms(d, |n| n.kind = if n.kind == NormKind::Layer { NormKind::Rms } else { n.kind }),
        "an L2 norm" => norms(d, |n| n.kind = if n.kind == NormKind::L2 { NormKind::Rms } else { n.kind }),
        "an RMS norm with a gate" => norms(d, |n| n.kind = if n.kind == NormKind::GatedRms { NormKind::Rms } else { n.kind }),
        "compressed attention" => return turned(d, &["o_a"]),
        // (the first that reads another's, over its window alone)
        "compressed attention over another layer's pools" => {
            let first = compressed(d).find(|c| c.share.is_some_and(|s| s.entries.is_some())).expect("a reader of another's pools");
            (first.ratio, first.indexer, first.share) = (0, None, None);
        }
        "compressed attention that chooses among its pools" => compressed(d).flat_map(|c| &mut c.indexer).for_each(|x| x.top_k = 4096),
        "an output gate made of a query latent" => {
            compressed(d).flat_map(|c| &mut c.gate).for_each(|g| another(&mut g.act));
            latents(d, |a| a.gate.iter_mut().filter(|g| g.from == GateFrom::Latent).for_each(|g| another(&mut g.act)));
        }
        "a latent attention's heads mixed with each other" => {
            compressed(d).for_each(|c| (c.head_mix, c.mix_whole) = (0, false));
            latents(d, |a| (a.head_mix, a.mix_whole) = (0, false));
        }
        "experts chosen by a table" => mixtures(d, |m| m.router.hash = false),
        "several routers" => return turned(d, &["router"]),
        "an RMS norm whose weight scales its input" => {
            norms(d, |n| n.weight = if n.weight == NormWeight::InputPlusOne { NormWeight::PlusOne } else { n.weight })
        }
        "a block with no norm before it" => blocks(d, |b| {
            if b.norm_in.kind == NormKind::Identity {
                b.norm_in = Norm::rms_bare(1e-6);
            }
        }),
        "a gated residual" | "a residual scaled after its add" | "the normalized residual" => blocks(d, plain),
        // (its two factors the other way round. Left out, the model would be the same: the factors of all adds together scale the whole residual, and every
        // reader of it norms it first)
        "a residual of two factors" => blocks(d, |b| {
            if let Residual::Mixed { keep, add } = &mut b.residual {
                std::mem::swap(keep, add);
            }
        }),
        "looped depth" => {
            let l = d.looped.as_mut().expect("a loop");
            l.between = if l.between == Between::AsIs { Between::FinalNorm } else { Between::AsIs };
        }
        "looped depth that starts again from its entry" => d.looped.as_mut().expect("a loop").between = Between::FinalNorm,
        "attention with biases" => return turned(d, &["q_bias", "k_bias", "v_bias", "qkv_bias", "o_bias"]),
        "an attention's output gate" | "an attention's output gate, a value a head" => attentions(d, |a| a.gate.iter_mut().for_each(|g| another(&mut g.act))),
        "a norm of the heads' outputs" => attentions(d, |a| a.gate.iter_mut().for_each(|g| g.norm = None)),
        "queries and keys normed by another norm than RMS" => attentions(d, |a| {
            for n in [&mut a.q_norm, &mut a.k_norm].into_iter().flatten() {
                (n.kind, n.weight) = (NormKind::Rms, if n.weight == NormWeight::InputPlusOne { NormWeight::PlusOne } else { n.weight });
            }
        }),
        "a norm of the values" => attentions(d, |a| a.v_norm = None),
        "values that are the keys" => attentions(d, |a| a.v_scale = if a.k_eq_v { 0.5 } else { a.v_scale }),
        "values times a factor" => attentions(d, |a| a.v_scale = 1.0),
        "keys and values of another layer" => {
            // (the keys of the layer before the one it reads, of the same shape)
            let own: Vec<_> = d.desc.blocks.iter().map(|b| if let Body::Mixer(Mixer::Attention(a)) = &b.body { Some(a.clone()) } else { None }).collect();
            let of = |j: usize| own[j].as_ref().map(|a| (a.kv_heads, a.head_dim, a.v_head_dim));
            let mut moved = 0;
            blocks(d, |b| {
                if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                    let Some(j) = a.kv_from else { return };
                    if let Some(i) = (0..j).rev().find(|&i| of(i) == of(j) && own[i].as_ref().is_some_and(|a| a.kv_from.is_none())) {
                        (a.kv_from, moved) = (Some(i), moved + 1);
                    }
                }
            });
            assert!(moved > 0, "{kind}: no other layer's keys of the same shape");
        }
        "linear attention (Gated DeltaNet)" | "linear attention (Kimi delta)" => return turned(d, &["a_log"]),
        "Mamba-2" => return turned(d, &["d"]),
        "gated short convolutions" => return turned(d, &["conv"]),
        "an MLP of another activation than SwiGLU" => mlps(d, |m| another(&mut m.act)),
        "an MLP with biases" => return turned(d, &["gate_bias", "up_bias", "gate_up_bias", "down_bias"]),
        "an MLP with limits" => mlps(d, |m| m.clamp = None),
        "an MLP times a learned factor" => mlps(d, |m| m.out_scale = false),
        "the normalized MLP" => mlps(d, |m| (m.norm, m.scales) = (None, m.scales.map(|s| 2.0 * s))),
        "a convolution after a feed-forward" => {
            mlps(d, |m| m.conv = None);
            mixtures(d, |m| m.conv = None);
        }
        "a router's bias an expert" => mixtures(d, |m| m.router.bias = false),
        "experts chosen by groups" => mixtures(d, |m| (m.router.groups, m.router.groups_zero) = (None, false)),
        "a router of another score than softmax or sigmoid" => mixtures(d, |m| m.router.score = RouterScore::Sigmoid),
        "a router's logits times a factor" => mixtures(d, |m| m.router.logit_scale = 1.0),
        "a router's learned factors" => mixtures(d, |m| (m.router.expert_scale, m.router.learned_scale) = (false, false)),
        "a router rounded to 16 bits" => mixtures(d, |m| m.router.rounded = false),
        "experts in a latent space" => return turned(d, &["latent_up"]),
        "a norm of each expert's output" => mixtures(d, |m| m.out_norm = None),
        "a shared expert's gate" => mixtures(d, |m| m.shared_gate = false),
        "a shared expert averaged with the others" => mixtures(d, |m| m.shared_average = false),
        "experts that are the identity" | "more than 1,024 experts" => return turned(d, &["router"]),
        "experts that read an earlier block's input" => mixtures(d, |m| m.input_of = None),
        "experts every token takes" => return turned(d, &["sink_gate_up"]),
        // (each reader the bank of another block)
        "experts several layers read" => {
            let of = |b: &Block| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m.experts_from) } else { None };
            let holds: Vec<usize> = (0..d.desc.blocks.len()).filter(|&i| of(&d.desc.blocks[i]) == Some(None)).collect();
            let first = d.desc.blocks.iter().filter_map(|b| of(b).flatten()).min().expect("a block that reads another's experts");
            let other = *holds.iter().find(|&&i| i != first).expect("two banks");
            mixtures(d, |m| m.experts_from = m.experts_from.map(|j| if j == first { other } else { first }));
        }
        "a norm of the embedding" => d.desc.embed.norm = None,
        // (the layers' own inputs in the opposite order)
        "inputs a layer made at the embedding" => {
            let layers = d.desc.embed.per_layer.expect("the inputs").layers;
            blocks(d, |b| {
                if let Body::PerLayer(x) = &mut b.body {
                    x.layer = layers - 1 - x.layer;
                }
            })
        }
        "attention and feed-forward side by side" => blocks(d, plain),
        "latent attention" => return turned(d, &["kv_b"]),
        "a latent attention's output gate" | "a latent attention's output gate, a value a head" | "a latent attention's output gate among its queries" => {
            latents(d, |a| a.gate.iter_mut().for_each(|g| another(&mut g.act)))
        }
        "a latent attention's queries as one product" => return turned(d, &["q"]),
        "a query latent read beside its norm" => return turned(d, &["q_b"]),
        "latents times a factor" => latents(d, |a| a.lora_scales = None),
        "a norm of a latent attention's rotary keys" => latents(d, |a| a.k_rope_norm = None),
        "rotary frequencies that were learned" => latents(d, |a| a.rope_learned = false),
        "a latent attention's queries scaled by their position" => latents(d, |a| a.pos_scale = false),
        "a latent attention's sinks" => latents(d, |a| a.sinks = false),
        "a latent attention within a window" => latents(d, |a| a.window = None),
        // (those of the layer before the one it reads, of the same shape)
        "latents of another layer" => {
            let own: Vec<_> = d.desc.blocks.iter().map(|b| if let Body::Mixer(Mixer::Mla(a)) = &b.body { Some(a.clone()) } else { None }).collect();
            let of = |j: usize| own[j].as_ref().map(|a| (a.kv_lora, a.rope_dim, a.rope.is_some()));
            let mut moved = 0;
            blocks(d, |b| {
                if let Body::Mixer(Mixer::Mla(a)) = &mut b.body {
                    let Some(j) = a.kv_from else { return };
                    if let Some(i) = (0..j).rev().find(|&i| of(i) == of(j) && own[i].as_ref().is_some_and(|a| a.kv_from.is_none())) {
                        (a.kv_from, moved) = (Some(i), moved + 1);
                    }
                }
            });
            assert!(moved > 0, "{kind}: no other layer's latents of the same shape");
        }
        "values wider than 256" => attentions(d, |a| a.v_scale *= if a.v_head_dim > 256 { 0.5 } else { 1.0 }),
        "attention scores through a soft cap" => attentions(d, |a| a.softcap = None),
        "queries scaled by their position" => attentions(d, |a| (a.q_pos_scale, a.log_scale) = (None, None)),
        "values that read the embedding" => attentions(d, |a| a.v_res = false),
        "the normalized attention" => attentions(d, |a| (a.q_chan, a.gate_scale, a.o_norm) = (None, None, None)),
        "relative-position logits" => attentions(d, |a| a.rel = None),
        "convolutions of the keys and values" => attentions(d, |a| (a.conv, a.kv_dyn) = (None, false)),
        "queries and keys clipped to a length" => attentions(d, |a| a.clip = None),
        "a sink of each token's own" => attentions(d, |a| a.token_sinks = false),
        "a window that keeps the prompt" => attentions(d, |a| a.prompt_kept = false),
        "residual streams" => return turned(d, &["hc_fn", "mix_down"]),
        // (every block's query: the first ones have one sum to read and no choice)
        "a mix over the depth's sums" => return [own(d, "mix_proj"), own(d, "mix_query")].concat(),
        "keys and values of inputs of their own" => return own(d, "k_in_norm"),
        "an n-gram memory" | "n-gram tables averaged with the embedding" => return own(d, "ngram"),
        // (every pool and every key kept)
        "an indexer of a latent attention's tokens" | "an indexer of pools of latent tokens" | "an indexer of closed groups of latent tokens" => {
            latents(d, |a| a.indexer.iter_mut().for_each(|x| x.top_k = x.block.max(1) * 128))
        }
        "an indexer's choice that later layers share" => latents(d, |a| a.indexer = a.indexer.clone().filter(|x| !x.shared)),
        "an indexer's queries of the layer's input" => return turned(d, &["indexer_wq_b"]),
        "an indexer's rotary on the last channels" => latents(d, |a| a.indexer.iter_mut().for_each(|x| x.rope_tail = false)),
        "an indexer of pools of keys" | "an indexer of blocks by their best key" | "an indexer of closed regions" => {
            attentions(d, |a| a.indexer.iter_mut().for_each(|x| x.top_k = x.block.max(1) * 128))
        }
        _ => panic!("{kind}: no fault is planted for it"),
    }
    Vec::new()
}

/// Every kind the backend says it runs (`RUNS`), left out of a small model that has it or read as the plain one beside it (`without`): the check of
/// `every_small_model_as_released...` stops at each, for what it judges and for nothing else, and passes with the model as it is before the faults and after them.
#[test]
fn a_kind_left_out_of_a_model_is_seen() {
    let gpu = Arc::new(Gpu::open().unwrap());
    let has: Vec<(String, Vec<&str>)> = small::taken().into_iter().map(|(n, c)| (n, kinds(&crate::runtime::describe::describe(&c).unwrap()).names())).collect();
    let first = |k: &str| has.iter().find(|(_, of)| of.contains(&k)).unwrap_or_else(|| panic!("{k}: no small model has it")).0.as_str();
    let of: Vec<(&str, &str)> = RUNS.iter().map(|&k| (k, first(k))).collect();
    let mut names: Vec<&str> = of.iter().map(|x| x.1).collect();
    names.sort_unstable();
    names.dedup();
    let mut seen = 0;
    each(Some(&names), |name, dir| {
        let c = ModelConfig::load(dir).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
        let mut want = reference(dir, &c);
        let (mut as_it_is, _) = crate::runtime::describe::describe_dir_of(dir, &c).unwrap();
        let map = super::memory::token_map(&mut as_it_is, dir).unwrap();
        let stored = crate::runtime::reference::model::described_source(&ck, &as_it_is);
        let whole = |n: &str| if n == super::memory::TOKEN_MAP { map.clone().map(|m| (vec![m.len()], m)) } else { stored(n) };
        let mut check = |kind: Option<&str>| {
            let mut d = as_it_is.clone();
            let turned = kind.map_or(Vec::new(), |k| without(k, &mut d));
            let src = |n: &str| {
                whole(n).map(|(shape, mut v)| {
                    if turned.iter().any(|t| t == n) {
                        v.reverse();
                    }
                    (shape, v)
                })
            };
            let what = format!("{name}{}", kind.map_or(String::new(), |k| format!(", without {k}")));
            let mut m = MetalModel::from_described(gpu.clone(), &d, &src, room(&d.desc)).unwrap_or_else(|e| panic!("{what}: not loaded: {}", e.msg));
            stops(|| {
                held_to(&mut m, &mut want, &what);
            })
        };
        assert_eq!(check(None), None, "{name}: as it is");
        for (kind, _) in of.iter().filter(|x| x.1 == name) {
            let why = check(Some(kind)).unwrap_or_else(|| panic!("{name}: a model without {kind} was not seen"));
            assert!(judged(&why), "{kind}: the check stopped, and not at what it judges: {why}");
            println!("PLANT {kind} | {name} | {why}");
            seen += 1;
        }
        assert_eq!(check(None), None, "{name}: as it is, after the faults");
    });
    assert_eq!(seen, RUNS.len(), "every kind");
}

/// Whether `why` is a stop of `held_to` at what it judges: a key or a value kept, the logits, the token.
fn judged(why: &str) -> bool {
    ["is kept as", "off the f32 reference by", "the greedy token"].iter().any(|w| why.contains(w))
}
