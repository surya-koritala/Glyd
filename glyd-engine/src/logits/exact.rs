//! The checks of exact replies (`--exact-replies`, src/dynamic/rows.rs `exact`): `roundcheck CASE --exact` holds a row's logits to the bit at every row count,
//! chunking and cache state the step can give it (the batched way, `ExactWay::Batched`), and `usercheck CASE --exact` holds whole replies through the scheduler
//! (either way): alone, beside others, asked again, a conversation's next turn against the same conversation sent whole, sent back for room and for the KV cache
//! made another size. Nothing here is counted: a logit that differs fails the check.

use super::{fill, fill_from, level_layout, load_dyn, random_dyn_with, room, user_prompt, DynOpts};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use std::path::Path;

/// The case's model with exact replies on: the model in `--dir` (a real one, at `--ctx` and `--chunk`: 4,096 and 512 where none), else the case's random model
/// (1,024 and 64 where none).
/// With `--kv12`, its keys and values in 12-bit pages.
/// With `--refuse`, the load and the step are expected to be refused in words: `Ok(None)` then, the words printed.
fn open(a: &crate::args::Args, tag: &str, users: usize) -> Result<Option<Dyn>> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    crate::dynamic::set_exact(true);
    let layout = a.layout()?.or(level_layout(level)?);
    let num = |name: &str, default: usize| -> Result<usize> { a.num(name, default) };
    let made = match a.flag("dir") {
        Some(dir) => {
            let o = DynOpts { ctx: num("ctx", 4096)?, chunk: num("chunk", 512)?, part: 0, graph: true, device: 0, layout };
            load_dyn(case, Path::new(dir), &o, level)
        }
        None => random_dyn_with(case, level, tag, &DynOpts { ctx: num("ctx", 1024)?, chunk: num("chunk", 64)?, part: 0, graph: true, device: 0, layout })
            .map(|x| x.0),
    };
    let refused = |why: &str| -> Result<Option<Dyn>> {
        if a.has("refuse") && why.contains("--exact-replies") {
            println!("PASS {case} at {level} is refused with exact replies, in words: {why}");
            return Ok(None);
        }
        err(why.to_string())
    };
    let mut e = match made {
        Ok(e) => e,
        Err(x) => return refused(&x.msg),
    };
    use crate::conv::Gen;
    // (--kv12: the keys and values in 12-bit lossless pages, of tables made on prompts of the model's tokens, as a server's that takes them)
    if a.has("kv12") {
        let vocab = e.desc().vocab as u32;
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| user_prompt(i, 320, vocab)).collect();
        let t = crate::dynamic::kv12::calibrate(&mut e, &prompts, tag)?;
        e.set_kv12(Some(t));
    }
    match e.as_step(users) {
        Err(x) => return refused(&x.msg),
        Ok(None) => return refused(&crate::dynamic::exact_refused("it runs one sequence a step")),
        Ok(Some(_)) => {}
    }
    if a.has("refuse") {
        return err(format!("{case} at {level}: expected to be refused with exact replies, and it was taken"));
    }
    if a.has("kv12") {
        let held = Gen::held(&e).map_or("", |h| h.kv_type);
        if held != crate::plan::kv_format_of(true) {
            return err(format!("{case} at {level} --kv12: its keys and values are in {held:?}, not in 12-bit pages"));
        }
        println!("{case} at {level}: keys and values in 12-bit pages");
    }
    match e.exact_way() {
        Ok(crate::dynamic::ExactWay::Batched) => {
            let (tiles, steps) = e.exact_forms();
            println!(
                "{case} at {level}: layout {:?}, exact replies batched; a prompt's rows take the prompt kernel's tile in {tiles} of its {} matrices and the step product in {steps}",
                e.layout,
                tiles + steps
            );
        }
        Ok(crate::dynamic::ExactWay::OneAPass) => println!(
            "{case} at {level}: layout {:?}, exact replies one a pass (the batched way is not held: {}); rows that decode in passes of at most {}{}",
            e.layout,
            e.batched_refusal().unwrap_or_default(),
            e.exact_rows_most(),
            if e.rows_exact() { "" } else { ", a sequence a step (experts not held to the bit beside others)" }
        ),
        Err(why) => return err(format!("{case} at {level}: taken with exact replies, and its way says it is refused: {why}")),
    }
    Ok(Some(e))
}

/// The logits that differ between two lists of rows, and the rows compared (a list shorter than the other counts its missing rows' logits).
fn differ(want: &[Vec<f32>], got: &[Vec<f32>]) -> (usize, usize) {
    let mut d = 0;
    for (w, g) in want.iter().zip(got) {
        d += w.iter().zip(g).filter(|(a, b)| a.to_bits() != b.to_bits()).count() + w.len().abs_diff(g.len());
    }
    let short = want.len().abs_diff(got.len());
    (d + short * want.first().map_or(1, Vec::len), want.len().max(got.len()))
}

/// A line of a check: PASS where no logit differs.
fn line(fails: &mut usize, what: &str, want: &[Vec<f32>], got: &[Vec<f32>]) {
    let (d, rows) = differ(want, got);
    let total: usize = want.iter().map(Vec::len).sum();
    *fails += (d > 0 || rows == 0) as usize;
    println!("{} {what}: {d} of {total} logits differ ({rows} rows)", if d > 0 || rows == 0 { "FAIL" } else { "PASS" });
}

/// `roundcheck CASE --exact [--level L] [--users N] [--tokens T] [--dir MODEL --ctx N --chunk N]`: with exact replies, a sequence's logits by what its pass holds
/// and by how its cache was written, every one against the sequence alone, bit for bit:
///   - a row that decodes: alone, in decode steps of 2 to 64 rows with other sequences' rows, and in a step with another sequence's prompt chunk, the pass 17, 64, 65,
///     200, 511, 512 and 1,000 rows (as far as a chunk and the context hold); with 15 other rows that decode and a chunk too;
///   - a prompt: whole, in chunks of 1 to 255 tokens, beside a row that decodes, and with other prompts in one pass, each followed by steps of its own: the logits
///     after its last token and after each step;
///   - the cache: a prompt's last token run again from the kept prompt (a request asked a second time), a prompt gone on with from a kept start, and a sequence cut
///     back to its prompt after it wrote tokens and gone on with, against the same tokens read whole (a conversation's next turn).
pub fn rows(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::{ModelStep, PrefillJob, Row};
    let case = a.need(1, "CASE")?;
    let steps: usize = a.num("tokens", 4usize)?;
    let Some(mut e) = open(a, "exactrows", a.num("users", 64usize)?)? else { return Ok(()) };
    // (a row at every row count, chunking and cache state is the batched way's promise; one a pass a prompt runs as it does alone and nothing is kept: `usercheck --exact`)
    if e.exact_way() == Ok(crate::dynamic::ExactWay::OneAPass) {
        return err(format!(
            "roundcheck {case} --exact: this model's exact replies are held one a pass, not batched ({}); usercheck {case} --exact holds its replies",
            e.batched_refusal().unwrap_or_default()
        ));
    }
    let vocab = e.desc().vocab as u32;
    let text: Option<Vec<u32>> = match a.flag("dir") {
        Some(dir) => Some(crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?),
        None => None,
    };
    let Some((k, s)) = e.as_step(a.num("users", 64usize)?)? else { return err(format!("{case}: no scheduler's step")) };
    let (chunk, window) = (s.chunk(), s.window());
    let toks = |n: usize, seed: u32| -> Vec<u32> {
        match &text {
            Some(t) => (0..n).map(|i| t[(i + 37 * seed as usize) % t.len()]).collect(),
            None => user_prompt(seed as usize, n, vocab),
        }
    };
    println!("{case}: {k} sequences a step, a chunk {chunk}, a sequence {window}; {steps} steps a comparison");
    // (--probe N:C, with a development build's GLYD_OP_DUMP: a prompt of N tokens in chunks of C and nothing else, for two runs' operations to be compared row by row)
    if let Some((n, c)) = a.flag("probe").and_then(|v| v.split_once(':')).and_then(|(n, c)| Some((n.parse::<usize>().ok()?, c.parse::<usize>().ok()?))) {
        fill(s, 0, &toks(n, 7), c, true)?;
        return Ok(());
    }
    let mut fails = 0;
    // a row that decodes: the reference, the sequence alone a row a step
    let (pa, fa) = (toks(40, 1), toks(steps, 2));
    let alone = |s: &mut dyn ModelStep| -> Result<Vec<Vec<f32>>> {
        fill(s, 0, &pa, chunk, false)?;
        let mut out = Vec::new();
        for (t, &f) in fa.iter().enumerate() {
            room(s, 0, pa.len() + t + 2)?;
            s.decode(&[Row::new(f, pa.len() + t, &[0])])?;
            out.push(s.logits(0)?);
        }
        s.release(&[0])?;
        Ok(out)
    };
    let reference = alone(s)?;
    line(&mut fails, "the row alone, a second time", &reference, &alone(s)?);
    for n in [2usize, 16, 17, 33, 64].into_iter().filter(|&n| n <= k) {
        fill(s, 0, &pa, chunk, false)?;
        let others: Vec<(Vec<u32>, Vec<u32>)> = (1..n).map(|j| (toks(9 + j % 5, 50 + j as u32), toks(steps, 100 + j as u32))).collect();
        for (j, (p, _)) in others.iter().enumerate() {
            fill(s, j as i32 + 1, p, chunk, false)?;
        }
        let slots: Vec<[i32; 1]> = (0..n as i32).map(|j| [j]).collect();
        let mut got = Vec::new();
        for t in 0..steps {
            let mut rows = vec![Row::new(fa[t], pa.len() + t, &slots[0])];
            room(s, 0, pa.len() + t + 2)?;
            for (j, (p, f)) in others.iter().enumerate() {
                room(s, j as i32 + 1, p.len() + t + 2)?;
                rows.push(Row::new(f[t], p.len() + t, &slots[j + 1]));
            }
            s.decode(&rows)?;
            got.push(s.logits(0)?);
        }
        s.release(&slots.concat())?;
        line(&mut fails, &format!("{n} rows that decode a step, the row with {} other sequences' rows", n - 1), &reference, &got);
    }
    // the row in a step with another sequence's prompt chunk (`lead` more rows that decode before it), and that prompt's logits after its last chunk
    let mixed = |s: &mut dyn ModelStep, c: usize, lead: usize, prompt: &[u32]| -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let n = prompt.len() / c;
        fill(s, 0, &pa, chunk, false)?;
        let others: Vec<(Vec<u32>, Vec<u32>)> = (0..lead).map(|j| (toks(11 + j % 7, 300 + j as u32), toks(n, 400 + j as u32))).collect();
        for (j, (p, _)) in others.iter().enumerate() {
            fill(s, j as i32 + 2, p, chunk, false)?;
        }
        let slots: Vec<[i32; 1]> = (0..lead as i32 + 2).map(|j| [j]).collect();
        let (mut got, mut after) = (Vec::new(), Vec::new());
        for t in 0..n {
            let mut rows = Vec::new();
            for (j, (p, f)) in others.iter().enumerate() {
                room(s, j as i32 + 2, p.len() + t + 2)?;
                rows.push(Row::new(f[t], p.len() + t, &slots[j + 2]));
            }
            room(s, 0, pa.len() + t + 2)?;
            rows.push(Row::new(fa[t], pa.len() + t, &slots[0]));
            let last = t + 1 == n;
            room(s, 1, (t + 1) * c + last as usize)?;
            s.round(&rows, &[PrefillJob { pages: &[1], start: t * c, tokens: &prompt[t * c..(t + 1) * c], last }])?;
            got.push(s.logits(lead)?);
            if last {
                after = s.logits(lead + 1)?;
            }
        }
        s.release(&slots.concat())?;
        Ok((got, after))
    };
    let whole = |s: &mut dyn ModelStep, slot: i32, p: &[u32]| -> Result<Vec<f32>> {
        let l = fill(s, slot, p, chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
        s.release(&[slot])?;
        Ok(l)
    };
    for (c, lead) in [(16usize, 0usize), (63, 0), (64, 0), (199, 0), (510, 0), (511, 0), (999, 0), (48, 15), (200, 15)] {
        if c + lead + 1 > chunk || c + 2 > window || lead + 2 > k {
            println!("SKIP a step of {} rows: a pass holds {chunk}, a sequence {window}, a step {k} sequences", c + lead + 1);
            continue;
        }
        let n = steps.min((window - 2) / c);
        let px = toks(n * c, 5 + c as u32);
        let (got, after) = mixed(s, c, lead, &px)?;
        let rows = c + lead + 1;
        line(&mut fails, &format!("{rows} rows a step ({} that decode and a prompt's chunk of {c}), the row against alone", lead + 1), &reference[..n], &got);
        let want = whole(s, 1, &px)?;
        line(&mut fails, &format!("{rows} rows a step, the prompt of {} in chunks of {c} beside them against the prompt alone", px.len()), &[want], &[after]);
    }
    // a prompt: whole, then steps of its own; in chunks of other lengths; with other prompts in one pass
    let len = (window.saturating_sub(steps + 48)).min(600).min(4 * chunk);
    let (px, fx) = (toks(len, 7), toks(steps, 8));
    let then_steps = |s: &mut dyn ModelStep, slot: i32, at: usize, first: Vec<f32>| -> Result<Vec<Vec<f32>>> {
        let mut out = vec![first];
        for (t, &f) in fx.iter().enumerate() {
            room(s, slot, at + t + 2)?;
            s.decode(&[Row::new(f, at + t, &[slot])])?;
            out.push(s.logits(0)?);
        }
        s.release(&[slot])?;
        Ok(out)
    };
    let by = |s: &mut dyn ModelStep, c: usize| -> Result<Vec<Vec<f32>>> {
        let first = fill(s, 0, &px, c, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
        then_steps(s, 0, px.len(), first)
    };
    let want = by(s, chunk)?;
    for c in [1usize, 3, 16, 17, 64, 100, 127, 128, 129, 255].into_iter().filter(|&c| c < chunk && c < len) {
        // (a token a chunk: the first 48 tokens of the prompt, a pass each)
        if c == 1 {
            let short = &px[..48.min(len)];
            let w = whole(s, 0, short)?;
            let g = fill(s, 0, short, 1, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
            s.release(&[0])?;
            line(&mut fails, &format!("a prompt of {} a token a pass, against whole", short.len()), &[w], &[g]);
            continue;
        }
        line(&mut fails, &format!("a prompt of {len} in chunks of {c}, its logits and {steps} steps after it, against chunks of {chunk}"), &want, &by(s, c)?);
    }
    for set in [&[7usize, 5, 3][..], &[23, 9, 19, 5], &[37, 9, 23, 5], &[150, 7, 300, 40, 1, 100]] {
        let lens: Vec<usize> = set.iter().copied().take(k.min(s.prefill_rows())).filter(|&l| l + steps + 2 < window).collect();
        if lens.len() < 2 || lens.iter().sum::<usize>() > chunk {
            println!("SKIP prompts of {set:?} in one pass: {} of them fit, and a pass holds {chunk} rows", lens.len());
            continue;
        }
        let ps: Vec<Vec<u32>> = lens.iter().enumerate().map(|(j, &l)| toks(l, 3000 + j as u32)).collect();
        let mut alone = Vec::new();
        for p in &ps {
            let first = fill(s, 0, p, chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
            alone.extend(then_steps(s, 0, p.len(), first)?);
        }
        let slots: Vec<[i32; 1]> = (0..ps.len() as i32).map(|j| [j]).collect();
        for (p, sl) in ps.iter().zip(&slots) {
            room(s, sl[0], p.len() + 2)?;
        }
        let jobs: Vec<PrefillJob> = ps.iter().zip(&slots).map(|(p, sl)| PrefillJob { pages: sl, start: 0, tokens: p, last: true }).collect();
        s.prefill_many(&jobs)?;
        let firsts: Vec<Vec<f32>> = (0..ps.len()).map(|j| s.logits(j)).collect::<Result<_>>()?;
        let mut got = Vec::new();
        for ((p, sl), first) in ps.iter().zip(&slots).zip(firsts) {
            got.extend(then_steps(s, sl[0], p.len(), first)?);
        }
        line(&mut fails, &format!("prompts of {lens:?} in one pass, each one's logits and {steps} steps after it, against alone"), &alone, &got);
    }
    // the cache: the prompt's last token again from the kept prompt; a prompt gone on with; a sequence cut back to its prompt after it wrote tokens, and gone on with
    fill(s, 0, &px, chunk, true)?;
    let kept = s.resume(0, len - 1)?;
    if kept == 0 || kept >= len {
        println!("FAIL a kept prompt of {len} cut to its last token's place: the step holds {kept}");
        fails += 1;
        s.release(&[0])?;
    } else {
        let first = fill_from(s, 0, kept, &px[kept..], chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
        line(
            &mut fails,
            &format!("the prompt asked again: its last {} tokens run from the kept prompt, and {steps} steps, against the first time", len - kept),
            &want,
            &then_steps(s, 0, len, first)?,
        );
    }
    for cut in [len / 3, len - 17].into_iter().filter(|&c| c > 0 && c < len) {
        fill(s, 0, &px[..cut], chunk, true)?;
        let first = fill_from(s, 0, cut, &px[cut..], chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
        line(
            &mut fails,
            &format!("a prompt of {cut} gone on with to {len}, and {steps} steps, against the prompt whole"),
            &want,
            &then_steps(s, 0, len, first)?,
        );
    }
    let turn = len.min(window.saturating_sub(2 * steps + 40) / 2);
    if turn >= 8 {
        let (p1, more) = (&px[..turn], toks(21, 9));
        let next: Vec<u32> = p1.iter().chain(&fx).chain(&more).copied().collect();
        let fresh = {
            let first = fill(s, 0, &next, chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
            then_steps(s, 0, next.len(), first)?
        };
        // (the first turn: its prompt, then the reply's tokens a step each; kept cut back to its prompt, as the scheduler keeps it; the next turn's prompt goes on from there)
        fill(s, 0, p1, chunk, true)?;
        for (t, &f) in fx.iter().enumerate() {
            room(s, 0, turn + t + 2)?;
            s.decode(&[Row::new(f, turn + t, &[0])])?;
        }
        let kept = s.resume(0, turn)?;
        if kept != turn {
            println!("FAIL a sequence of {} cut back to its prompt of {turn}: the step holds {kept}", turn + steps);
            fails += 1;
            s.release(&[0])?;
        } else {
            let first = fill_from(s, 0, turn, &next[turn..], chunk, true)?.ok_or_else(|| Error("no logits after a prompt".into()))?;
            line(
                &mut fails,
                &format!(
                    "a next turn of {} going on from the first turn's kept prompt of {turn}, and {steps} steps, against the conversation read whole",
                    next.len()
                ),
                &fresh,
                &then_steps(s, 0, next.len(), first)?,
            );
        }
    }
    if fails > 0 {
        return err(format!("roundcheck {case} --exact: {fails} failed"));
    }
    println!("roundcheck {case} --exact: PASS");
    Ok(())
}

/// One request's reply as the scheduler gave it: its tokens, the whole row of logits each was chosen from, and the prompt tokens found in the cache.
#[derive(Clone, PartialEq)]
struct Got {
    tokens: Vec<u32>,
    rows: Vec<Vec<f32>>,
    cached: u32,
}

/// `usercheck CASE --exact [--users N] [--tokens T] [--level L] [--dir MODEL --ctx N --chunk N] [--kv12] [--refuse]`: with exact replies, whole replies through the
/// scheduler as a server runs them (batching, the one-step round and kept sequences on), each against the reply alone: its tokens and every logit of every row a
/// token was chosen from. Prompts of mixed lengths (some longer than a chunk where the context holds them); greedy, and drawn at temperature 0.8 with a seed.
///   - at once, and arriving one, two and five rounds apart (a prompt's chunks then run beside rows that decode);
///   - asked a second time on the same scheduler, at once and one at a time: the kept prompts are gone on from, which the count of prompt tokens found shows;
///   - a conversation's next turn (the first prompt, its reply and more) going on from what the first turn left, against the same conversation sent whole to an
///     empty cache; one at a time and all at once;
///   - where GLYD_ENGINE_PAGES makes the pools too small for all at once (a development build's): sequences sent back and run again from their tokens;
///   - at once with the KV cache made a quarter of its size and whole again, as another program's memory makes it (`Sched::resize_in`): every sequence that
///     runs then sent back and run again from its tokens.
/// Held one a pass (`ExactWay::OneAPass`: a model the batched way does not hold), no step holds a prompt's chunk beside rows that decode and nothing is kept, so
/// a reply asked again and a next turn find nothing in the cache; the replies are held to the replies alone all the same. The batched way's run fails where
/// nothing was found in the cache from its start to its end.
/// `--refuse`: the case is one exact replies are not held for, and the check passes where the engine refuses it in words.
pub fn users(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    let case = a.need(1, "CASE")?;
    let users: usize = a.num("users", 4usize)?;
    let tokens: usize = a.num("tokens", 24usize)?;
    // (a Mac: the model on its Apple GPU as `serve` loads it, which reads every row one way; `ExactWay` is the NVIDIA engine's)
    if crate::runtime::metal::probe().is_some() {
        let mut m = open_metal(a, users)?;
        let vocab = m.1;
        let Some((k, step)) = m.0.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        return replies(a, case, vocab, (false, true), (users, tokens), (k, step));
    }
    let Some(mut e) = open(a, "exactusers", users)? else { return Ok(()) };
    let vocab = e.desc().vocab as u32;
    // (held one a pass: no step holds a prompt's chunk beside rows that decode, a model with experts not held to the bit beside others decodes a sequence a step, and nothing is kept to go on from)
    let one = e.exact_way() == Ok(crate::dynamic::ExactWay::OneAPass);
    let several_rows = !one || (e.rows_exact() && e.batchable());
    let Some((k, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    replies(a, case, vocab, (one, several_rows), (users, tokens), (k, step))
}

/// The case's random model, or the one in `--dir`, on a Mac's Apple GPU with exact replies on, by the loader `serve` takes (a lossy level's packs made
/// first), and its vocabulary.
fn open_metal(a: &crate::args::Args, users: usize) -> Result<(Box<dyn crate::conv::Gen>, u32)> {
    let (case, level) = (a.need(1, "CASE")?, a.flag("level").unwrap_or("penguin"));
    crate::dynamic::set_exact(true);
    let made = std::env::temp_dir().join(format!("glyd-exactusers-{case}-{}", std::process::id()));
    let loaded = (|| {
        let mut dir = a.flag("dir").map(std::path::PathBuf::from).unwrap_or_else(|| made.clone());
        if a.flag("dir").is_none() {
            super::random_model(case, &dir)?;
        }
        if let (Some(l), false) = (level_layout(level)?, dir.join("glyd.json").exists()) {
            let save = made.join(l.name());
            crate::pack::run_with(&dir.to_string_lossy(), &save, 4, l, true)?;
            dir = save;
        }
        let c = crate::runtime::config::ModelConfig::load(&dir)?;
        let m = crate::runtime::metal::load(&dir, &c, a.num("ctx", 1024usize)?, users)?;
        println!("{case} at {level}: on the Apple GPU, exact replies held at its load; every token by the kernels of a reply's rows");
        Ok((m, c.num("vocab_size").unwrap_or(0) as u32))
    })();
    let _ = std::fs::remove_dir_all(&made);
    loaded
}

/// `users` on the step `on.1` of up to `on.0` sequences: `ways`, whether it holds replies one a pass and whether its rows run several a step; `ask`, the
/// requests and the tokens each writes.
fn replies(
    a: &crate::args::Args,
    case: &str,
    vocab: u32,
    ways: (bool, bool),
    ask: (usize, usize),
    on: (usize, &mut dyn crate::sched::ModelStep),
) -> Result<()> {
    use crate::sched::{Ev, Finish, ModelStep, Reply, Sched, Submit, SwapMode};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
    use std::sync::Arc;
    let ((one, several_rows), (users, tokens), (k, step)) = (ways, ask, on);
    let text: Option<Vec<u32>> = match a.flag("dir") {
        Some(dir) => Some(crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?),
        None => None,
    };
    if k < users {
        return err(format!("{case}: the step runs {k} sequences, {users} asked"));
    }
    let (chunk, window) = (step.chunk(), step.window());
    // (whether the step's KV cache is made another size where another program wants the GPU's memory: then once more at once, with the cache made a quarter and whole)
    let resizes = step.cache_size().is_some();
    // (a next turn is the prompt, the reply and 21 tokens more, with a reply of its own: every prompt leaves room for it)
    let most = window.saturating_sub(2 * tokens + 40);
    let lens = [9usize, 70, 23, 130, 41, 200, 33, 64, 65, 300, 16, 100, 450, 7, 128, 257];
    let len = |i: usize| match a.flag("prompt-tokens").and_then(|v| v.parse::<usize>().ok()) {
        Some(p) => (p * (i + 1) / users).clamp(1, most),
        None => (lens[i % lens.len()] + 3 * (i / lens.len())).min(most),
    };
    let toks = |n: usize, seed: usize| -> Vec<u32> {
        match &text {
            Some(t) => (0..n).map(|i| t[(i + 53 * seed) % t.len()]).collect(),
            None => user_prompt(seed, n, vocab),
        }
    };
    let prompts: Vec<Vec<u32>> = (0..users).map(|i| toks(len(i), i)).collect();
    println!(
        "{case}: {users} requests of {:?} prompt tokens and {tokens} made; {k} sequences a step, a chunk {chunk}, a sequence {window}",
        prompts.iter().map(Vec::len).collect::<Vec<_>>()
    );
    let reply = |seed: Option<u64>| Reply {
        params: match seed {
            Some(s) => crate::sampler::Params { temperature: 0.8, seed: s, ..Default::default() },
            None => crate::sampler::Params { temperature: 0.0, ..Default::default() },
        },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    // (rows recorded without the routers' choices traced: the passes run as a server's do, graphs and all)
    let mut s = Sched::new(step, k).recording(true).recording_rows(true).tracing_choices(false);
    // (the prompts `gap` rounds apart, in the cache scope `scope`: a scope of its own finds nothing of the runs before it; `drawn`: at temperature 0.8, each request its seed)
    let ask = |s: &mut Sched<&mut dyn ModelStep>, ps: &[Vec<u32>], gap: usize, scope: u64, drawn: bool| -> Result<Vec<Got>> {
        if let Some(r) = s.rows.as_mut() {
            r.clear();
        }
        let (mut rx, mut cached) = (Vec::new(), Vec::new());
        for p in ps {
            let (tx, r) = std::sync::mpsc::channel();
            let c = Arc::new(AtomicU32::new(0));
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply(drawn.then_some(77 + 13 * p.len() as u64)),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: c.clone(),
                created: Default::default(),
                scope,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx.push(r);
            cached.push(c);
            for _ in 0..gap {
                if s.idle() {
                    break;
                }
                s.tick()?;
            }
        }
        while !s.idle() {
            s.tick()?;
        }
        let mut by: std::collections::BTreeMap<u64, Vec<Vec<f32>>> = Default::default();
        for (id, l, _) in s.rows.iter().flatten() {
            by.entry(*id).or_default().push(l.clone());
        }
        let mut rows = by.into_values();
        rx.iter()
            .zip(cached)
            .map(|(r, c)| {
                let mut out = Vec::new();
                loop {
                    match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                        Ev::Token(t) => out.push(t),
                        Ev::Lp(_) | Ev::Progress(_) => {}
                        Ev::End(Ok(Finish::Length)) => break,
                        Ev::End(f) => return err(format!("a sequence ended {f:?} before its {tokens} tokens")),
                    }
                }
                Ok(Got { tokens: out, rows: rows.next().unwrap_or_default(), cached: c.load(Relaxed) })
            })
            .collect()
    };
    let mut fails = 0usize;
    // (the prompt tokens every asking found in the cache, together)
    let all_found = std::cell::Cell::new(0u64);
    // (each reply against its reference: the tokens, and every logit of every row; the prompt tokens found in the cache where `found` asks for some)
    let held = |what: &str, want: &[Got], got: &[Got], found: Option<bool>| -> usize {
        let same = want.iter().zip(got).filter(|(w, g)| w.tokens == g.tokens).count();
        let rows: usize = want.iter().map(|w| w.rows.len()).sum();
        let logits: usize = want.iter().zip(got).map(|(w, g)| differ(&w.rows, &g.rows).0).sum();
        let whole = got.iter().all(|g| g.rows.len() == g.tokens.len() && !g.tokens.is_empty());
        let cached: u32 = got.iter().map(|g| g.cached).sum();
        all_found.set(all_found.get() + cached as u64);
        let cache_ok = found.is_none_or(|f| f == (cached > 0));
        let ok = same == want.len() && want.len() == got.len() && logits == 0 && whole && cache_ok;
        println!(
            "{} {what}: {same} of {} replies the reference's tokens, {logits} logits differ in {rows} rows{}; {cached} prompt tokens found in the cache{}",
            if ok { "PASS" } else { "FAIL" },
            want.len(),
            if whole { "" } else { " (a row was not recorded for every token)" },
            match (found, cache_ok) {
                (Some(true), false) => " (some were to be found: nothing was gone on from)",
                (Some(false), false) => " (none was to be found)",
                _ => "",
            }
        );
        !ok as usize
    };
    let squeezed = std::env::var_os("GLYD_ENGINE_PAGES").is_some();
    for drawn in [false, true] {
        let how = if drawn { "drawn at 0.8 with a seed" } else { "greedy" };
        let base = if drawn { 100 } else { 0 };
        // the references: each request alone, nothing of it in the cache
        let mut alone = Vec::new();
        for p in &prompts {
            alone.push(ask(&mut s, std::slice::from_ref(p), 0, base + 1, drawn)?.remove(0));
        }
        if alone.iter().any(|g| g.cached > 0) {
            println!("FAIL {how}, alone: a reference found prompt tokens in the cache");
            fails += 1;
        }
        let stat = |s: &Sched<&mut dyn ModelStep>, i: usize| s.context().sched[i].load(Relaxed);
        let (rows0, mixed0, back0) = ((20..27).map(|i| stat(&s, i)).sum::<u64>(), stat(&s, 28), stat(&s, 2));
        fails += held(&format!("{how}, {users} at once"), &alone, &ask(&mut s, &prompts, 0, base + 2, drawn)?, Some(false));
        for gap in [1usize, 2, 5] {
            fails += held(&format!("{how}, arriving {gap} rounds apart"), &alone, &ask(&mut s, &prompts, gap, base + 2 + gap as u64, drawn)?, Some(false));
        }
        let (rows1, mixed1, back1) = ((20..27).map(|i| stat(&s, i)).sum::<u64>(), stat(&s, 28), stat(&s, 2));
        if one && mixed1 > mixed0 {
            println!("FAIL {how}: {} steps of rows that decode and a prompt's chunk, where exact replies are held one a pass", mixed1 - mixed0);
            fails += 1;
        }
        if users > 1 && ((several_rows && rows1 == rows0) || (!one && mixed1 == mixed0)) {
            println!(
                "FAIL {how}: {} decode steps of several rows and {} steps of rows and a prompt's chunk, where both were to happen",
                rows1 - rows0,
                mixed1 - mixed0
            );
            fails += 1;
        } else {
            println!(
                "     {how}: {} decode steps of several rows, {} steps of rows that decode and a prompt's chunk, {} sequences sent back",
                rows1 - rows0,
                mixed1 - mixed0,
                back1 - back0
            );
        }
        if squeezed && back1 == back0 {
            println!("FAIL a page budget of GLYD_ENGINE_PAGES sent no sequence back");
            fails += 1;
        }
        // asked again in a scope that holds them: the kept prompts are gone on from (where a prompt is long enough to be kept, and the batched way keeps them);
        // held one a pass nothing is kept, and nothing is found
        let keeps = prompts.iter().any(|p| p.len() > 48) && !squeezed && !one;
        let found = |keeps: bool| if one { Some(false) } else { keeps.then_some(true) };
        // (a step with a slot a user and none to spare, a Mac's: the requests of the other scopes since have had every slot, so the first asking's prompts are gone.
        // They are asked once more, and what is kept is theirs when they are asked the second time)
        if k <= users {
            ask(&mut s, &prompts, 0, base + 2, drawn)?;
        }
        fails += held(&format!("{how}, at once a second time"), &alone, &ask(&mut s, &prompts, 0, base + 2, drawn)?, found(keeps));
        let mut again = Vec::new();
        for p in &prompts {
            again.push(ask(&mut s, std::slice::from_ref(p), 0, base + 2, drawn)?.remove(0));
        }
        fails += held(&format!("{how}, one at a time a third time"), &alone, &again, found(keeps));
        // a conversation's next turn: the prompt, its reply and more, going on from what the first turn left, against the same sent whole
        let next: Vec<Vec<u32>> =
            prompts.iter().zip(&alone).enumerate().map(|(i, (p, g))| p.iter().chain(&g.tokens).copied().chain(toks(21, 900 + i)).collect()).collect();
        let mut fresh = Vec::new();
        for p in &next {
            fresh.push(ask(&mut s, std::slice::from_ref(p), 0, base + 20, drawn)?.remove(0));
        }
        let mut turns = Vec::new();
        for (p, n) in prompts.iter().zip(&next) {
            ask(&mut s, std::slice::from_ref(p), 0, base + 21, drawn)?;
            turns.push(ask(&mut s, std::slice::from_ref(n), 0, base + 21, drawn)?.remove(0));
        }
        fails += held(
            &format!("{how}, a next turn going on from the first, one conversation at a time, against the conversation whole"),
            &fresh,
            &turns,
            found(keeps),
        );
        ask(&mut s, &prompts, 0, base + 22, drawn)?;
        fails += held(
            &format!("{how}, the next turns of {users} conversations at once, against each whole"),
            &fresh,
            &ask(&mut s, &next, 1, base + 22, drawn)?,
            found(keeps),
        );
        if squeezed && !drawn {
            // (sequences sent back for room run again from their tokens, never swapped: the prompt as a prompt, what they wrote a step each)
            s.set_swapping(SwapMode::Never);
            let before = stat(&s, 2);
            fails += held(
                &format!("{how}, at once with sequences sent back run again from their tokens"),
                &alone,
                &ask(&mut s, &prompts, 0, base + 30, drawn)?,
                Some(false),
            );
            if stat(&s, 2) == before {
                println!("FAIL no sequence was sent back with swapping off");
                fails += 1;
            }
            // (and every one sent back swapped to the host store and copied back: it goes on from its cache as it was, bit for bit)
            s.set_swapping(SwapMode::Always);
            let (swapped, paused, paused_ns) = (s.stats.swapped, s.stats.paused, s.stats.paused_ns);
            s.stats.paused_most_ns = 0;
            fails += held(
                &format!("{how}, at once with sequences sent back swapped to the host and back"),
                &alone,
                &ask(&mut s, &prompts, 0, base + 31, drawn)?,
                Some(false),
            );
            let (swapped, paused, paused_ns) = (s.stats.swapped - swapped, s.stats.paused - paused, s.stats.paused_ns - paused_ns);
            println!(
                "     {swapped} sequences swapped; paused to their next token: {paused}, {:.2} ms on average, {:.2} ms the longest",
                if paused > 0 { paused_ns as f64 / paused as f64 / 1e6 } else { 0.0 },
                s.stats.paused_most_ns as f64 / 1e6
            );
            if swapped == 0 {
                println!("FAIL no sequence was swapped with swapping always");
                fails += 1;
            }
            s.set_swapping(SwapMode::ByCost);
        }
        if resizes {
            // (at once, the KV cache made a quarter of its size 3 rounds in and whole again 12 rounds later, as another program's memory makes it
            // (`Sched::resize_in`): every sequence that runs then is sent back and run again from its tokens, the prompt as a prompt and what it wrote a step each)
            let before = s.stats.preempted;
            s.resize_in(3, 15);
            fails += held(
                &format!("{how}, at once with the KV cache made a quarter of its size and whole again"),
                &alone,
                &ask(&mut s, &prompts, 0, base + 40, drawn)?,
                Some(false),
            );
            match s.stats.preempted - before {
                0 => {
                    println!("FAIL the KV cache made a quarter of its size sent no sequence back");
                    fails += 1;
                }
                n => println!("     {n} sequences sent back for the KV cache made another size, each run again from its tokens"),
            }
        }
    }
    drop(s);
    // (a run that found nothing has not compared a prompt gone on from the cache with one that was read: it does not pass by that. Held one a pass nothing is
    // kept, and with too few pages for all what is kept is given up)
    if !one && !squeezed && all_found.get() == 0 {
        println!("FAIL no prompt token was found in the cache in the whole run: nothing gone on from was compared (one of more than 48 tokens is kept: --prompt-tokens)");
        fails += 1;
    }
    if fails > 0 {
        return err(format!("usercheck {case} --exact: {fails} failed"));
    }
    println!("usercheck {case} --exact: PASS");
    Ok(())
}
