//! One text read several ways by one model (`glyd-engine textways`, development): whole as a prompt, in passes of 32, 64 and 128 tokens, a token a step, and a part as a prompt and the rest in steps.
//! What each way gives for the next token at every place of a reply, held to each other way: the way that stands apart is the one to look at. Differences that grow with the steps are a running
//! state's; one that comes at a single place is a choice taken the other way, and the routers' choices are said there.

use super::{Dyn, Opts};
use crate::ffi::{err, Result};
use std::collections::BTreeMap;

/// The most rows of a pass whose logits are read.
const HEAD: usize = 64;

/// A way to read a text: the tokens of the pass that begins at a place, by the place, the text's tokens and those of its prompt.
struct Way {
    name: &'static str,
    pass: fn(usize, usize, usize) -> usize,
}

/// The way whose rows are the CPU reference's (`exactly`), where it read the text.
const EXACT: usize = 7;

const WAYS: [Way; 8] = [
    // (each run's last `HEAD` places are read, so the text is run again for every `HEAD` places, up to where they end)
    Way { name: "whole", pass: |_, _, _| usize::MAX },
    Way { name: "128", pass: |_, _, _| 128 },
    Way { name: "64", pass: |_, _, _| 64 },
    Way { name: "32", pass: |_, _, _| 32 },
    Way { name: "steps", pass: |_, _, _| 1 },
    Way { name: "prompt+steps", pass: |at, _, prompt| if at < prompt { prompt - at } else { 1 } },
    Way { name: "half+steps", pass: |at, all, _| if at < all / 2 { all / 2 - at } else { 1 } },
    Way { name: "fp32", pass: |_, _, _| 1 },
];

/// The logits after each token of `text` from place `from` on (None: not read, a pass's rows before its last `HEAD`), the text read as `way` says. `routes`: each place's experts, with their router's input.
#[allow(clippy::type_complexity)]
fn read(
    e: &mut Dyn,
    way: &Way,
    text: &[u32],
    prompt: usize,
    from: usize,
    to: usize,
    routes: bool,
) -> Result<(Vec<Option<Vec<f32>>>, BTreeMap<usize, Vec<super::RowRoute>>)> {
    let mut out: Vec<Option<Vec<f32>>> = vec![None; to];
    e.reset()?;
    if routes {
        e.trace_row_routes(true);
    }
    let (mut at, mut io, vocab) = (0, Vec::new(), e.desc().vocab);
    while at < to {
        let n = (way.pass)(at, text.len(), prompt).min(to - at).min(e.one);
        let head = n.min(HEAD);
        e.hold_blocks(at + n)?;
        // (a prompt's pass, or a step)
        e.dec.set(if n > 1 { 0 } else { usize::MAX });
        let r = e.stage_rows(&text[at..at + n], at, &mut io, head);
        e.dec.set(usize::MAX);
        r?;
        if at + n > from {
            let words = e.head_out(head, true)?.1;
            for (j, w) in words.chunks(vocab).enumerate().filter(|(j, _)| at + n - head + j >= from) {
                out[at + n - head + j] = Some(w.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect());
            }
        }
        at += n;
    }
    let seq = e.seq;
    let routes = if routes { e.trace_row_routes(false).into_iter().filter(|(k, _)| k.0 == seq).map(|(k, v)| (k.1, v)).collect() } else { BTreeMap::new() };
    Ok((out, routes))
}

/// `read` of the places `from..to`; the whole text as one pass is run again for every `HEAD` of them.
fn read_all(e: &mut Dyn, way: &Way, text: &[u32], prompt: usize, from: usize, to: usize) -> Result<Vec<Option<Vec<f32>>>> {
    if way.name != "whole" {
        return Ok(read(e, way, text, prompt, from, to, false)?.0);
    }
    let mut out = vec![None; to];
    let mut end = to;
    loop {
        let got = read(e, way, text, prompt, from, end, false)?.0;
        out.iter_mut().zip(got).filter(|(_, g)| g.is_some()).for_each(|(o, g)| *o = g);
        if end <= from + HEAD {
            return Ok(out);
        }
        end -= HEAD;
    }
}

/// What the CPU reference makes of a text: the logits after each token from a place on, and each block of experts' choices, all tokens' in turn.
struct Exact {
    rows: Vec<Option<Vec<f32>>>,
    chosen: Vec<Vec<usize>>,
}

/// The model in `dir` on the CPU reference of the layer kinds in fp32, a token a time, over each of `texts` (its tokens and the place its rows begin at): the weights as the saved directory holds
/// them, a block's decoded as it is run and let go after it, so that a model larger than the memory is run.
fn exactly(dir: &std::path::Path, texts: &[(Vec<u32>, usize)]) -> Result<Vec<Exact>> {
    use crate::ffi::Error;
    use crate::runtime::reference::{model, Params, RefLayer};
    let (d, label) = crate::runtime::describe::describe_dir(dir)?;
    if d.looped.is_some() || d.desc.embed.streams > 1 || !d.desc.blocks.iter().all(|b| b.residual == crate::runtime::kinds::Residual::Add) {
        return err(format!("{label}: read a block at a time only where every block adds to one residual"));
    }
    let io = |e: std::io::Error| Error(format!("{}: {e}", dir.display()));
    let (packs, ck) = (glyd_gpu::save::ByName::open(dir).map_err(io)?, glyd_gpu::safetensors::Checkpoint::open(dir).map_err(io)?);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    // (the tensors of `names`, a pack's decoded on a thread of their own)
    let read = |names: &[String]| -> Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>> {
        let got: Vec<Result<Vec<(String, (Vec<usize>, Vec<f32>))>>> = std::thread::scope(|s| {
            let parts: Vec<_> = names
                .chunks(names.len().div_ceil(cores).max(1))
                .map(|c| {
                    let (packs, ck) = (&packs, &ck);
                    s.spawn(move || {
                        let mut out = Vec::new();
                        for n in c {
                            match packs.pack(n).map_err(io)? {
                                Some(all) => out.extend(all.into_iter().map(|(n, s, v)| (n, (s.iter().map(|&x| x as usize).collect(), v.f32s())))),
                                None => out.extend(model::checkpoint_tensor(ck, n).map(|t| (n.clone(), t))),
                            }
                        }
                        Ok(out)
                    })
                })
                .collect();
            parts.into_iter().map(|t| t.join().unwrap_or_else(|_| err("a thread that decoded a pack ended"))).collect()
        });
        Ok(got.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect())
    };
    let one =
        |name: &str| -> Result<(Vec<usize>, Vec<f32>)> { read(&[name.to_string()])?.remove(name).ok_or_else(|| Error(format!("{label}: no tensor {name}"))) };
    let roles = |of: &[(String, crate::runtime::describe::Source)]| -> Result<Params> {
        let held = read(&of.iter().flat_map(|r| r.1.names()).collect::<Vec<_>>())?;
        let mut p = Params::new();
        for (role, s) in of {
            let (shape, v) = model::load(&|n: &str| held.get(n).cloned(), role, s)?;
            p.put(role, &shape, v);
        }
        Ok(p)
    };
    let (es, embed) = one(&d.embed)?;
    let mut m = model::RefModel {
        embed: crate::runtime::reference::Held::new(es, embed),
        final_norm: one(&d.final_norm)?.1,
        head: None,
        layers: Vec::new(),
        p: roles(&d.extra)?,
        record: None,
        rounds: false,
        order: Vec::new(),
        before: Vec::new(),
        slot: model::Slot::default(),
        desc: d.desc.clone(),
    };
    let scale = crate::runtime::reference::bf16(d.desc.embed.scale);
    let mut x: Vec<Vec<f32>> = texts.iter().map(|t| t.0.iter().flat_map(|&t| m.embed_row(t as usize)).map(|v| v * scale).collect()).collect();
    let mut out: Vec<Exact> = texts.iter().map(|_| Exact { rows: Vec::new(), chosen: Vec::new() }).collect();
    let (t0, mut loading) = (std::time::Instant::now(), 0.0);
    for (b, (block, of)) in d.desc.blocks.iter().zip(&d.blocks).enumerate() {
        let t = std::time::Instant::now();
        let mut l = RefLayer::new(block.clone(), d.desc.hidden, roles(of)?);
        loading += t.elapsed().as_secs_f64();
        for (i, (text, _)) in texts.iter().enumerate() {
            let moe = matches!(block.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(_)));
            l.routes = moe.then(Vec::new);
            let pos: Vec<u32> = (0..text.len() as u32).collect();
            l.forward_with(None, &pos, &vec![i as u32; text.len()], text, &mut x[i])?;
            out[i].chosen.extend(l.routes.take());
        }
        if (b + 1) % 13 == 0 {
            println!(
                "     the CPU reference: block {} of {} at {:.0} s, {loading:.0} s of them its weights",
                b + 1,
                d.desc.blocks.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(h) = &d.head {
        let (s, v) = one(h)?;
        m.head = Some(crate::runtime::reference::Held::new(s, v));
    }
    for ((o, x), (_, from)) in out.iter_mut().zip(&x).zip(texts) {
        for (t, xt) in x.chunks(d.desc.hidden).enumerate() {
            o.rows.push(if t < *from { None } else { Some(m.logits_of(&m.final_h(xt, None)?)?) });
        }
    }
    println!("     the CPU reference: {} texts in {:.0} s", texts.len(), t0.elapsed().as_secs_f64());
    Ok(out)
}

/// How many of a row's likeliest tokens `few` holds two rows to each other by.
const FEW: usize = 20;

/// A row's `FEW` likeliest tokens and their log-probabilities, the likeliest first.
fn tops(l: &[f32]) -> Vec<(usize, f32)> {
    let mut at: Vec<usize> = (0..l.len()).collect();
    let by = |a: &usize, b: &usize| l[*b].total_cmp(&l[*a]).then(a.cmp(b));
    at.select_nth_unstable_by(FEW - 1, by);
    at.truncate(FEW);
    at.sort_unstable_by(by);
    at.into_iter().map(|t| (t, l[t])).collect()
}

/// The KL as far as the first row's `FEW` likeliest tokens say it, a token the second has not among its own taken at that one's least: what can be made of an engine that gives no more of a row.
fn few(a: &[(usize, f32)], b: &[(usize, f32)]) -> f64 {
    let least = b.last().map_or(f32::NEG_INFINITY, |x| x.1);
    a.iter().map(|&(t, x)| (x as f64).exp() * (x as f64 - b.iter().find(|y| y.0 == t).map_or(least, |y| y.1) as f64)).sum()
}

/// Logits as log-probabilities.
fn logs(l: &[f32]) -> Vec<f32> {
    let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = l.iter().map(|&x| ((x - top) as f64).exp()).sum();
    let all = top as f64 + sum.ln();
    l.iter().map(|&x| (x as f64 - all) as f32).collect()
}

fn best(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap_or(0)
}

/// What two ways gave, held to each other over all places.
#[derive(Clone, Default)]
struct Held {
    n: usize,
    same: usize,
    kl: f64,
    kl_max: f64,
    /// `kl` and `kl_max` by the likeliest tokens alone (`few`).
    few: f64,
    few_max: f64,
    /// The places where their likeliest tokens are two, and those where either way's lead of its own over the other's is 1 and more.
    apart: usize,
    far: usize,
    /// The KL by how many tokens of the reply come before the place, 32 at a time: its sum and the places.
    by: [(f64, usize); 8],
}

impl Held {
    fn saw(&mut self, a: &[f32], b: &[f32], tops: (&[(usize, f32)], &[(usize, f32)]), place: usize) {
        let part = few(tops.0, tops.1);
        self.few += part;
        self.few_max = self.few_max.max(part);
        let kl: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64).exp() * (x as f64 - y as f64)).sum();
        let (i, j) = (best(a), best(b));
        self.n += 1;
        self.same += (a == b) as usize;
        self.kl += kl;
        self.kl_max = self.kl_max.max(kl);
        self.apart += (i != j) as usize;
        self.far += (i != j && (a[i] - a[j]).max(b[j] - b[i]) >= 1.0) as usize;
        let x = &mut self.by[(place / 32).min(7)];
        (x.0, x.1) = (x.0 + kl, x.1 + 1);
    }
}

/// The ways held to each other over the first `n` texts, and the replies' own tokens (`own`: the places where one is not a way's likeliest, by 1 and more, and by how much at most).
fn table(held: &[Held], own: &[(usize, usize, f32)], n: usize) {
    let k = WAYS.len();
    println!("{n} replies; every way against every other, the first as the truth:");
    println!(
        "{:>13} {:>13} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9} {:>6} {:>6}   KL by 32 places of the reply",
        "", "against", "places", "bits =", "KL mean", "KL max", "by top 20", "max", "apart", "by 1+"
    );
    for i in 0..k {
        for j in 0..k {
            let h = &held[i * k + j];
            if h.n > 0 {
                let by: Vec<String> = h.by.iter().filter(|x| x.1 > 0).map(|x| format!("{:.1e}", x.0 / x.1 as f64)).collect();
                println!(
                    "{:>13} {:>13} {:>7} {:>7} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} {:>6} {:>6}   {}",
                    WAYS[i].name,
                    WAYS[j].name,
                    h.n,
                    h.same,
                    h.kl / h.n as f64,
                    h.kl_max,
                    h.few / h.n as f64,
                    h.few_max,
                    h.apart,
                    h.far,
                    by.join(" ")
                );
            }
        }
    }
    for (w, x) in WAYS.iter().zip(own) {
        println!("the replies' own tokens by {:>13}: not its likeliest at {} places, by 1 and more at {}, at most {:.2}", w.name, x.0, x.1, x.2);
    }
}

/// `glyd-engine textways DIR PROMPTS.json [--loads a:16] [--tokens 128] [--ctx 4096] [--level L] [--layout T] [--worst 12] [--truth 1,3] [--steps false]
/// [--out FILE]`: the replies of the model in DIR to the prompts, at temperature 0 and several at
/// once by plain steps, each then read `WAYS` ways by the same model, one text at a time; every two ways held to each other over all the replies' places, and the places where the reply's token is least
/// what a way would have taken, with every way's log-probability of it and of its own likeliest token, and the layers whose routers chose other experts there.
pub fn cmd(a: &crate::args::Args) -> Result<()> {
    let dir = std::path::Path::new(a.need(1, "DIR")?);
    let (tokens, ctx, worst): (usize, usize, usize) = (a.num("tokens", 128usize)?, a.num("ctx", 4096usize)?, a.num("worst", 12usize)?);
    let o = Opts { ctx, chunk: a.num("chunk", 512usize)?, part: 0, graph: true, device: 0, layout: a.layout()? };
    // (the texts: a prompt and its reply, and the reply's kind and user)
    let texts = super::follow::plain_replies(a, dir, &o, tokens)?;
    let mut e = super::head::load_of(dir, &o, None)?;
    e.set_head_rows(HEAD)?;
    let k = WAYS.len();
    // (the texts the CPU reference reads too)
    let asked: Vec<usize> = a.flag("truth").map_or(Ok(Vec::new()), |v| {
        v.split(',').map(|x| x.parse().map_err(|_| crate::ffi::Error(format!("--truth {v}: texts by their place")))).collect::<Result<_>>()
    })?;
    if let Some(i) = asked.iter().find(|&&i| i >= texts.len()) {
        return err(format!("--truth {i}: there are {} texts", texts.len()));
    }
    let long: Vec<(Vec<u32>, usize)> =
        asked.iter().map(|&i| (texts[i].1.iter().chain(&texts[i].2[..texts[i].2.len() - 1]).copied().collect(), texts[i].1.len() - 1)).collect();
    let mut exact: BTreeMap<usize, Exact> = asked.iter().copied().zip(if long.is_empty() { Vec::new() } else { exactly(dir, &long)? }).collect();
    let tok = crate::tok::Tok::load(dir)?;
    let mut lists: Vec<serde_json::Value> = Vec::new();
    let mut held = vec![Held::default(); k * k];
    // (the reply's own token against each way's likeliest: places apart, and by 1 and more)
    let mut own = vec![(0usize, 0usize, 0.0f32); k];
    let mut far: Vec<(f32, usize, usize)> = Vec::new();
    let mut said: BTreeMap<(usize, usize), Vec<Option<(f32, usize, f32)>>> = BTreeMap::new();
    for (t, (_, prompt, reply)) in texts.iter().enumerate() {
        let begun = std::time::Instant::now();
        let text: Vec<u32> = prompt.iter().chain(reply).copied().collect();
        let (from, to) = (prompt.len() - 1, text.len() - 1);
        let mut got: Vec<Vec<Option<Vec<f32>>>> = Vec::new();
        for (i, w) in WAYS.iter().enumerate() {
            // (the reference's, where it read this text; the ways of a token a step, unless they are left out)
            let r = match i {
                EXACT => exact.get_mut(&t).map_or_else(|| vec![None; to], |x| std::mem::take(&mut x.rows)),
                4..=6 if a.flag("steps") == Some("false") => vec![None; to],
                _ => read_all(&mut e, w, &text, prompt.len(), from, to)?,
            };
            got.push(r.into_iter().map(|l| l.map(|l| logs(&l))).collect());
        }
        let top: Vec<Vec<Option<Vec<(usize, f32)>>>> = got.iter().map(|w| w.iter().map(|l| l.as_ref().map(|l| tops(l))).collect()).collect();
        if a.flag("out").is_some() {
            let ways: serde_json::Map<String, serde_json::Value> =
                WAYS.iter().zip(&top).map(|(w, r)| (w.name.to_string(), serde_json::json!(r[from..].iter().collect::<Vec<_>>()))).collect();
            lists.push(serde_json::json!({ "name": texts[t].0, "prompt": prompt, "reply": reply, "ways": ways }));
        }
        for at in from..to {
            let mut most = 0.0f32;
            let mut words = vec![None; k];
            for i in 0..k {
                let Some(l) = &got[i][at] else { continue };
                let (b, r) = (best(l), text[at + 1] as usize);
                let lead = l[b] - l[r];
                own[i].0 += (b != r) as usize;
                own[i].1 += (lead >= 1.0) as usize;
                own[i].2 = own[i].2.max(lead);
                most = most.max(lead);
                words[i] = Some((l[r], b, l[b]));
                for j in 0..k {
                    if let (true, Some(m), Some(x), Some(y)) = (i != j, &got[j][at], &top[i][at], &top[j][at]) {
                        held[i * k + j].saw(l, m, (x, y), at - from);
                    }
                }
            }
            if most >= 0.5 {
                far.push((most, t, at));
                said.insert((t, at), words);
            }
        }
        // (as they come: a run that is cut off leaves what it has read)
        if let Some(f) = a.flag("out") {
            std::fs::write(f, serde_json::Value::Array(lists.clone()).to_string()).map_err(|x| crate::ffi::Error(format!("{f}: {x}")))?;
        }
        println!("text {t}, {}: read in {:.1} s; it begins {:?}", texts[t].0, begun.elapsed().as_secs_f64(), tok.decode(&reply[..reply.len().min(20)])?);
        if (t + 1).is_power_of_two() && t + 1 < texts.len() {
            table(&held, &own, t + 1);
        }
    }
    table(&held, &own, texts.len());
    // (the experts of every way at every place of the texts the reference read, held to the reference's)
    for (&t, x) in &exact {
        let (_, prompt, reply) = &texts[t];
        let text: Vec<u32> = prompt.iter().chain(reply).copied().collect();
        let to = text.len() - 1;
        for way in WAYS.iter().take(EXACT) {
            // (whole: one pass)
            let routes = read(&mut e, way, &text, prompt.len(), to, to, true)?.1;
            let (mut rows, mut apart, mut others, mut by) = (0, 0, 0, vec![0usize; to]);
            for (p, of) in &routes {
                for (c, all) in of.iter().zip(&x.chosen) {
                    let n = c.chosen.len();
                    let own: std::collections::BTreeSet<i64> = c.chosen.iter().copied().collect();
                    let miss = all[p * n..(p + 1) * n].iter().filter(|&&i| !own.contains(&(i as i64))).count();
                    (rows, apart, others) = (rows + 1, apart + (miss > 0) as usize, others + miss);
                    by[*p] += (miss > 0) as usize;
                }
            }
            println!(
                "text {t}, experts of {:>13} against the reference's: others in {apart} of {rows} rows of a layer, {others} experts; by 32 places {:?}",
                way.name,
                by.chunks(32).map(|c| c.iter().sum::<usize>()).collect::<Vec<_>>()
            );
        }
    }
    let routers = crate::logits::Routers::load(dir, &e).map_err(|x| println!("the routers were not read: {}", x.msg)).ok();
    far.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    println!("{} places where some way gives the reply's token 0.5 and more less than its own:", far.len());
    for &(most, t, at) in far.iter().take(worst) {
        let (name, prompt, reply) = &texts[t];
        let place = at + 1 - prompt.len();
        println!(
            "{name}, token {place} of the reply (place {at}): {most:.3}, after {:?}, the reply's {:?}",
            tok.decode(&reply[..place])?,
            tok.decode(&reply[place..=place])?
        );
        for (w, x) in WAYS.iter().zip(&said[&(t, at)]) {
            if let Some((r, b, l)) = x {
                println!("  {:>13}: the reply's token {r:.3}, its likeliest {b} {:?} {l:.3}", w.name, tok.decode(&[*b as u32])?);
            }
        }
        // (the routers' choices, from the first place to this one: where the way as the reply ran and the whole text part first, and how near their ties were)
        let text: Vec<u32> = prompt.iter().chain(reply).copied().collect();
        let of = |e: &mut Dyn, w: usize| read(e, &WAYS[w], &text, prompt.len(), at, at + 1, true).map(|x| x.1);
        let whole = of(&mut e, 0)?;
        for w in [4, 5] {
            let other = of(&mut e, w)?;
            let (mut apart, mut rows, mut first, mut here) = (0, 0, None, Vec::new());
            for (p, x) in &whole {
                let Some(y) = other.get(p) else { continue };
                for (c, d) in x.iter().zip(y) {
                    let set = |v: &[i64]| v.iter().copied().collect::<std::collections::BTreeSet<_>>();
                    rows += 1;
                    let (one, two) = (set(&c.chosen), set(&d.chosen));
                    if one == two {
                        continue;
                    }
                    apart += 1;
                    let lead = |c: &super::RowRoute| -> f32 {
                        let super::ChoiceFrom::Router(x) = &c.from else { return f32::NAN };
                        let x: Vec<f32> = x.iter().map(|&w| f32::from_bits((w as u32) << 16)).collect();
                        routers.as_ref().and_then(|r| r.last_lead(c.layer, &x, c.chosen.len()).ok()).unwrap_or(f32::NAN)
                    };
                    let words = format!(
                        "layer {} {} of {} others, the last pick's lead {:.4} and {:.4}",
                        c.layer,
                        one.difference(&two).count(),
                        one.len(),
                        lead(c),
                        lead(d)
                    );
                    first.get_or_insert_with(|| format!("first at place {p}: {words}"));
                    if *p == at {
                        here.push(words);
                    }
                }
            }
            println!(
                "    experts, whole against {}: other ones in {apart} of {rows} rows of a layer; {}; at this place: {}",
                WAYS[w].name,
                first.unwrap_or_else(|| "none".into()),
                if here.is_empty() { "the same in every layer".to_string() } else { here.join("; ") }
            );
        }
    }
    if texts.is_empty() {
        return err("no reply to read");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ways cut a text as they say, each to its end; and two rows of logits are held to each other by their likeliest tokens and the lead of either.
    #[test]
    fn the_ways_cut_a_text_and_hold_two_rows_to_each_other() {
        let cuts = |w: &Way| {
            let (mut at, mut v) = (0, Vec::new());
            while at < 300 {
                let n = (w.pass)(at, 300, 40).min(300 - at);
                v.push(n);
                at += n;
            }
            v
        };
        let of: Vec<Vec<usize>> = WAYS.iter().map(cuts).collect();
        assert_eq!((&of[0][..], &of[1][..], of[2].len(), of[3].len(), of[4].len()), (&[300][..], &[128, 128, 44][..], 5, 10, 300));
        assert_eq!((of[5][0], of[5].len(), of[6][0], of[6].len()), (40, 261, 150, 151));
        let (a, b) = (logs(&[1.0, 3.0, 0.0]), logs(&[1.0, 0.5, 0.0]));
        assert!((a.iter().map(|x| x.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
        let mut h = Held::default();
        let few = |l: &[f32]| -> Vec<(usize, f32)> { l.iter().copied().enumerate().collect() };
        h.saw(&a, &b, (&few(&a), &few(&b)), 40);
        h.saw(&a, &a, (&few(&a), &few(&a)), 0);
        assert!((h.few - h.kl).abs() < 1e-9);
        assert_eq!((h.n, h.same, h.apart, h.far, h.by[1].1), (2, 1, 1, 1, 1));
        assert!(h.kl > 0.5 && h.by[0].0 == 0.0);
    }
}
