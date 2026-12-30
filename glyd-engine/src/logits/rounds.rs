//! `roundcheck`: what a sequence's logits are by what its step holds beside it (R4a's round that is one step).

use super::by_reference::{ByReference, Kept};
use super::judge::{Hold, Judge, Judged};
use super::{
    across, case_of_form, dyn_opts, exact, fill, hist, host_experts, level_layout, load_dyn, random_model, room, routers_of, Beside, Ch, DynOpts, Scratch,
    BESIDE_KL,
};
use crate::ffi::{err, Error, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// `roundcheck CASE [--short] [--level L] [--tokens T] [--users N] [--ctx N] [--chunk N] [--dir MODEL [--random-tokens]] [--kl BOUND]` (gemma4, qwen35, muse, kimi, glm; R4a's round that is one step): what a sequence's logits are by
/// what its step holds beside it. The case's random model (or the model in MODEL, a real one) as a scheduler's step, and one sequence whose tokens are given, not sampled, so that every way
/// runs the same tokens: its row alone in a step (the reference: a reply alone), with other sequences' rows (decode steps of 2 to 64 rows), and with another sequence's prompt chunk in the
/// same step (`ModelStep::round`), the step 8, 16, 32, 64 rows and on to a chunk's. For each size:
///   - the row's logits against the reference's: the logits that differ (their bits), the largest difference, the KL, whether the largest logit is the same token's;
///   - the row's logits with another prompt of the same length beside it: what a row computes may turn on how many rows its step has (a product's kernel is picked by them), never on what
///     the other sequence holds, so where a step's rows are held to the bit (`rows_exact`) not one bit may differ (a row that read another sequence's keys or state would);
///   - the prompt's side: the logits after its last chunk run beside the row, against the same chunks alone; and, as a yardstick of what the kernels' choice by rows alone does on this model,
///     the same prompt alone in chunks of that size against alone in whole chunks.
///   - prompts of different lengths in one pass (`prefill_many`, prompts that come in together): each prompt's logits after its last token and after the step that follows it, against
///     the prompt alone (every bit where the pass is 16 rows or fewer); and the first prompt beside other prompts of the same lengths: where a step's rows are held to the bit not one may differ.
///
/// Required: in a step of 16 rows or fewer, or of as many rows that decode as the engine says (`Dyn::exact_rows_most`), every logit is the reference's, bit for bit; in steps of 17 rows that decode and more, to as many as the engine says
/// (`Dyn::same_rows_most`: 64 where its few-row products are measured), every logit is that of the step of 17, bit for bit. Where a row alone has other bits than one beside others (`Dyn::alone_apart`: experts that take one launch from 2 rows on),
/// the steps of 2 to 16 rows are held to the bit against the step of 2, that one against the row beside another sequence, and a prompt beside a row against that prompt beside another row; the row alone, and the prompt alone, within the bound. With --users 128, where such steps are run in 80, 96, 112 or 128 rows (`Dyn::steps_between`), those of 65 to 128 rows are
/// every one that of the step of 65, bit for bit (GLYD_ENGINE_STEP_ROWS=fed-uneven, a development build's, plants a fault that they have to show); with --users 192, where larger ones are run in 144, 160, 176 or 192, those that
/// are run in one of these have one set of bits, bit for bit, whatever their count, within the bound of the row alone, and how far one size is from the next is counted;
/// in a larger one every row within the kind's bound (`BESIDE_KL`; --kl in place of its largest KL where one is given), or past it only where a router or an indexer chose otherwise.
/// Such rows are run again with their choices kept, and the first choice made apart is printed. On a random model at a level that loses no bit each of the two runs, and the case's rows together, are then held to the CPU's f32 reference on that run's own choices (`by_reference`); a real
/// model, or a level whose values the reference does not read, has none to run, and its first choice apart has to be a near tie (`Judge`). The other sequence's content changes nothing where a step's rows are held to the bit. An engine that simulates its release's quantizations
/// (DeepSeek-V4's layouts) is run twice: as it is, held to the bit up to 16 rows and its figures past them printed, since a last digit before a quantizer is a whole step after it; and without the
/// simulation, held at every size, as `logitscheck` holds it (`dsv4_also`). With
/// GLYD_ENGINE_BATCH_PREFILL=0 (every reply to be the reply alone) only the decode steps are run, and not a bit may differ at any size. Where the engine computes experts on the
/// host (`host_experts`: which pairs the host takes turns on the call and the places' state, and the host sums a pair in another order than the GPU), what is required bit for
/// bit is held at the kind's lossless bound instead (`Beside`), and the line says why.
pub fn round_check(a: &crate::args::Args) -> Result<()> {
    // (--exact: with exact replies on, every comparison to the bit, `exact::rows`)
    if a.has("exact") {
        return exact::rows(a);
    }
    let case = a.need(1, "CASE")?;
    // (a random model's directory is kept while the check runs: the reference reads it)
    let scratch = a.flag("dir").is_none().then(|| Scratch::new(a)).transpose()?;
    let dir = match (a.flag("dir"), &scratch) {
        (Some(d), _) => PathBuf::from(d),
        (None, Some(s)) => s.dir.join(case),
        (None, None) => return err("no directory for the random model"),
    };
    if scratch.is_some() {
        random_model(case, &dir)?;
    }
    // (the reference reads each expert's own tensors: a case that holds another case's weights in a stacked form is read as that case's own model, made beside it)
    let read = match &scratch {
        Some(s) if case_of_form(case) != case => {
            let own = s.dir.join(case_of_form(case));
            random_model(case_of_form(case), &own)?;
            own
        }
        _ => dir.clone(),
    };
    // (--across N: one prompt either side of the N rows past which the products cut their sums otherwise, and nothing else)
    if a.flag("across").is_some() {
        return across::check(a, case, &dir, &read);
    }
    let (strict, mut fails) = sizes(a, case, &dir, &read, Simulated::AsItIs)?;
    // (every reply to be the reply alone: held to the bit at every size as the engine runs, with nothing left for a run without the simulation)
    if matches!(case, "deepseek-v4" | "deepseek-v41") && !strict {
        fails += sizes(a, case, &dir, &read, Simulated::Off)?.1;
    }
    if fails > 0 {
        return err(format!("roundcheck {case}: {fails} failed"));
    }
    println!("roundcheck {case}: PASS");
    Ok(())
}

/// The release's quantizations that an engine simulates, in a run of `sizes`: as the engine has them, or off.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Simulated {
    AsItIs,
    Off,
}

/// `round_check` of one engine on the model in `dir`, which the CPU reference reads from `read`: whether every reply is to be the reply alone, and the comparisons that failed.
fn sizes(a: &crate::args::Args, case: &str, dir: &Path, read: &Path, sim: Simulated) -> Result<(bool, usize)> {
    use crate::conv::Gen;
    use crate::sched::{ModelStep, PrefillJob, Row};
    let level = a.flag("level").unwrap_or("penguin");
    let steps: usize = a.num("tokens", 8usize)?;
    let bound: Option<f64> = a.flag("kl").map(|b| b.parse().map_err(|_| Error(format!("--kl {b}: a number")))).transpose()?;
    let random = a.flag("dir").is_none();
    let o = match random {
        true => DynOpts { ctx: a.num("ctx", 1024usize)?, chunk: a.num("chunk", 64usize)?, ..dyn_opts(level_layout(level)?) },
        false => DynOpts { ctx: a.num("ctx", 4096usize)?, chunk: a.num("chunk", 512usize)?, part: 0, graph: true, device: 0, layout: level_layout(level)? },
    };
    let mut e = match sim {
        Simulated::AsItIs => load_dyn(case, dir, &o, level)?,
        Simulated::Off => crate::dynamic::deepseek_v4::load_sim(dir, &o, false)?,
    };
    let routers = routers_of(dir, &e)?;
    // (the reference reads the release's own values: at a level that loses bits it computes another model, and a choice apart is a near tie or a failure, as for a real model)
    let on_cpu = routers.as_ref().filter(|_| random && o.layout.is_none()).map(|r| ByReference::new(read, r));
    // (figures alone past 16 rows where the quantizations are simulated)
    let simulates = matches!(case, "deepseek-v4" | "deepseek-v41") && sim == Simulated::AsItIs;
    match sim {
        Simulated::AsItIs if simulates => {
            println!("{case} as it runs, its release's quantizations simulated: past 16 rows its figures are printed and not judged")
        }
        Simulated::Off => println!("{case} without the simulation of its release's quantizations"),
        _ => {}
    }
    let (vocab, exact, experts, host, most) = (e.desc().vocab as u32, e.rows_exact(), e.has_experts(), host_experts(&e), e.exact_rows_most());
    let (same, between, apart) = (e.same_rows_most(), e.steps_between(), exact && e.alone_apart()?);
    // (a real model's sequence is a text's tokens, the tokens given after the prompt the text's own next ones: what a reply looks like; the bench's passage, begun again where it ends)
    let text: Option<Vec<u32>> = match a.flag("dir").filter(|_| !a.has("random-tokens")) {
        Some(dir) => {
            let mut t = crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?;
            // (the model's first token before the text, where its config names one: a text as the model was trained to read it)
            let cfg: Option<Value> = std::fs::read_to_string(Path::new(dir).join("config.json")).ok().and_then(|c| serde_json::from_str(&c).ok());
            if let Some(bos) = cfg.as_ref().and_then(|c| c["bos_token_id"].as_u64().or(c["text_config"]["bos_token_id"].as_u64())) {
                t.insert(0, bos as u32);
            }
            if t.len() < 64 {
                return err(format!("the passage is {} tokens of this model's", t.len()));
            }
            Some(t)
        }
        None => None,
    };
    // (more sequences than a server holds, a row each: its own steps are of more than 64 rows only by the guesses beside them. Asked for, and not come to, is said, for a check that leaves such rows out says nothing of them)
    let users: usize = a.num("users", 64usize)?;
    if users > 64 && between > 0 {
        e.seqs_to(users);
    }
    let Some((k, s)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    if k < 2 {
        return err(format!("{case}: {k} sequences"));
    }
    if users > 64 && (between == 0 || k <= 64) {
        return err(format!(
            "{case}: steps of more than 64 rows are not compared here: {k} sequences for {users}, and steps of 80, 96 and 112 rows are {} on this GPU and pack",
            if between > 0 { "on" } else { "off" }
        ));
    }
    // (GLYD_ENGINE_BATCH_PREFILL=0: the round is two passes and every reply is to be the reply alone, so only the steps of rows that decode are run, and at every size not a bit may differ)
    let strict = !s.one_step();
    let (chunk, window) = (s.chunk(), s.window());
    // (where the engine computes experts on the host, the routers' choices of every row kept by sequence and place: each compared row's in each run, taken right after
    // the run (`row_choices`), judge a row past the kind's bound)
    s.trace_choices(host);
    let chosen = |s: &dyn ModelStep, slot: i32, from: usize, n: usize| -> Vec<Ch> { (from..from + n).map(|p| hist(s, slot, p)).collect() };
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    let passage = |n: usize, from: usize| -> Option<Vec<u32>> { text.as_ref().map(|t| (0..n).map(|i| t[(from + i) % t.len()]).collect()) };
    let (pa, fa) = (passage(40, 0).unwrap_or_else(|| toks(40, 1)), passage(steps, 40).unwrap_or_else(|| toks(steps, 2)));
    // the reference: the sequence alone, a row a step
    let alone = |s: &mut dyn ModelStep| -> Result<Rows> {
        fill(s, 0, &pa, chunk, false)?;
        let mut rows = Vec::new();
        for (t, &f) in fa.iter().enumerate() {
            room(s, 0, pa.len() + t + 2)?;
            s.decode(&[Row::new(f, pa.len() + t, &[0])])?;
            rows.push(s.logits(0)?);
        }
        let ch = chosen(s, 0, pa.len(), steps);
        s.release(&[0])?;
        Ok((rows, ch))
    };
    let (reference, ref_ch) = alone(s)?;
    let margin = reference
        .iter()
        .map(|l| {
            let mut v = l.clone();
            v.sort_by(|a, b| b.total_cmp(a));
            v[0] - v[1]
        })
        .fold(f32::INFINITY, f32::min);
    println!(
        "{case} at {level}: {steps} steps of a sequence after {} prompt tokens ({}); a mixture of experts: {experts}; a step's rows held to the bit: {exact}, those that decode up to {most}{}; experts computed on the host: {host}; a chunk {chunk}, a sequence {window}",
        pa.len(),
        if text.is_some() { "a text's tokens, the bench's passage" } else { "tokens by a rule, not a text's" },
        if apart { " (against the step of 2: a row alone has its experts by other products)" } else { "" }
    );
    println!(
        "the reference (the row alone): its two largest logits are {margin:e} apart at the closest step{}",
        text.as_ref().map_or(String::new(), |t| format!("; the text is {} tokens", t.len()))
    );
    let mut fails = 0;
    // (what a comparison is held to (`Hold`). Where the engine computes experts on the host, bits are the kind's bound instead, or a near tie taken the other way (`Judge`, by the rows'
    // choices `ch`, each pair's). Rows that part further than they may on a model with a mixture of experts are run `again` with their choices kept, which names the first one made apart)
    type Again<'a> = &'a dyn Fn(&mut dyn ModelStep) -> Result<Vec<Kept>>;
    let judged = |rows: &[(&[f32], &[f32])], ch: &[(Ch, Ch)]| -> Result<Judge> {
        let rows: Vec<Judged> =
            rows.iter().enumerate().map(|(i, (w, g))| Judged { alone: w, beside: g, choices: ch.get(i).cloned().unwrap_or((None, None)) }).collect();
        Judge::of_at(&rows, routers.as_ref(), (BESIDE_KL.0, bound.unwrap_or(BESIDE_KL.1)))
    };
    let mut report = |s: &mut dyn ModelStep, what: &str, hold: Hold, pairs: &[(&[f32], &[f32])], ch: &[(Ch, Ch)], again: Again| -> Result<()> {
        if host && hold != Hold::Counted {
            let j = judged(pairs, ch)?;
            let bad = !j.ok() || bound.is_some_and(|k| j.all.kl_max > k);
            fails += bad as usize;
            j.print(what, !bad);
            return Ok(());
        }
        let b = Beside::of(pairs);
        let over = !b.finite || bound.map_or(hold == Hold::Bound && !b.bound(), |k| b.kl_max > k);
        let mut bad = over || (hold == Hold::Bits && b.differ > 0);
        // (a near tie of a router taken the other way is what a last bit does, past the rows whose bits are held)
        let mut notes = Vec::new();
        if bad && experts && hold != Hold::Counted {
            s.trace_choices(true);
            let rows = again(s);
            s.trace_choices(false);
            let rows = rows?;
            let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits());
            let other = pairs.iter().zip(&rows).filter(|(p, t)| bits(p.0, &t.alone) || bits(p.1, &t.beside)).count();
            let (ok, words, more) = match &on_cpu {
                Some(r) => {
                    let v = r.judge(&rows, bound.unwrap_or(BESIDE_KL.1))?;
                    (v.ok(), v.words(), v.notes)
                }
                None => {
                    let traced: Vec<(&[f32], &[f32])> = rows.iter().map(|r| (&r.alone[..], &r.beside[..])).collect();
                    let j = judged(&traced, &rows.iter().map(|r| r.choices.clone()).collect::<Vec<_>>())?;
                    (j.ok(), format!("{} rows within the bound, {} a near tie taken the other way, {} neither", j.held, j.reported, j.failed), j.notes)
                }
            };
            let others = if other > 0 { format!(" ({other} of the rows have other bits in that run)") } else { String::new() };
            notes.push(format!("with their choices kept: {words}{others}"));
            bad = hold == Hold::Bits || !ok;
            notes.extend(more);
        }
        fails += bad as usize;
        println!(
            "{} {what}: {}",
            if bad {
                "FAIL"
            } else if hold != Hold::Counted || bound.is_some() {
                "PASS"
            } else {
                "    "
            },
            b.words(false)
        );
        notes.iter().for_each(|n| println!("       {n}"));
        Ok(())
    };
    // (a comparison that is counted is not run again)
    let never = |_: &mut dyn ModelStep| Ok(Vec::new());
    // (each pair's choices: the reference's and another run's, row for row)
    let paired = |a: &[Ch], b: &[Ch]| -> Vec<(Ch, Ch)> { a.iter().cloned().zip(b.iter().cloned()).collect() };
    let traced = |a: Rows, b: Rows| -> Vec<Kept> {
        let of = |t: usize| pa.iter().chain(&fa[..=t]).copied().collect::<Vec<u32>>();
        let rows = a.0.into_iter().zip(b.0).zip(a.1.into_iter().zip(b.1)).enumerate();
        rows.map(|(t, ((alone, beside), choices))| Kept { alone, beside, choices, tokens: of(t), prompt: pa.len() }).collect()
    };
    // (the rows held to the bit: at more of them another kernel makes the products, and a row's last bits are that kernel's)
    let held = |rows: usize| match rows <= crate::dynamic::EXACT_ROWS && !apart || strict {
        true => Hold::Bits,
        false if simulates => Hold::Counted,
        false => Hold::Bound,
    };
    // with other sequences' rows: decode steps of 2 to 64 rows (`of`: which other sequences)
    let among = |s: &mut dyn ModelStep, n: usize, of: u32| -> Result<Rows> {
        fill(s, 0, &pa, chunk, false)?;
        let others: Vec<(Vec<u32>, Vec<u32>)> = (1..n).map(|j| (toks(9 + j % 5, of + 50 + j as u32), toks(steps, of + 100 + j as u32))).collect();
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
        let ch = chosen(s, 0, pa.len(), steps);
        s.release(&slots.concat())?;
        Ok((got, ch))
    };
    let two = if apart { Some(among(s, 2, 0)?) } else { None };
    let mut past: Option<(usize, Vec<Vec<f32>>)> = None;
    // (`--short`: either side of the row counts at which the kernels change, and one chunk of a prompt; the whole ladder otherwise: 24, 32 and 48 are the few-row products' tiles, 17, 20, 25 and 40 a graph's padded rows)
    let short = a.has("short");
    let counts: &[usize] = if short { &[16, 17, 33, 48, 64] } else { &[2, 4, 8, 16, 17, 20, 24, 25, 32, 40, 48, 63, 64] };
    for n in counts.iter().copied().filter(|&n| n <= k) {
        let (got, got_ch) = among(s, n, 0)?;
        let pairs: Vec<(&[f32], &[f32])> = reference.iter().zip(&got).map(|(w, g)| (&w[..], &g[..])).collect();
        let what = format!("{n} rows a step, the row with {} other sequences' rows, against alone", n - 1);
        let hold = if n <= most && !apart { Hold::Bits } else { held(n) };
        report(s, &what, hold, &pairs, &paired(&ref_ch, &got_ch), &|s| Ok(traced(alone(s)?, among(s, n, 0)?)))?;
        // (where the row alone is no reference for bits: the step of 2 is, and its own row is held beside another sequence)
        if let Some((two, two_ch)) = two.as_ref().filter(|_| n <= most) {
            let (of, what) = match n {
                2 => (2000, "2 rows a step, the row with another sequence's row beside it, against the first".into()),
                _ => (0, format!("{n} rows a step, the row with {} other sequences' rows, against the step of 2", n - 1)),
            };
            let other = if of > 0 { Some(among(s, n, of)?) } else { None };
            let (got, got_ch) = other.as_ref().map_or((&got, &got_ch), |(rows, ch)| (rows, ch));
            let pairs: Vec<(&[f32], &[f32])> = two.iter().zip(got).map(|(w, g)| (&w[..], &g[..])).collect();
            report(s, &what, Hold::Bits, &pairs, &paired(two_ch, got_ch), &|s| Ok(traced(among(s, 2, 0)?, among(s, n, of)?)))?;
        }
        // (past the rows that keep their own passes' bits: one set of bits, whatever the count)
        if n > most && n <= same {
            if let Some((_, first)) = &past {
                let pairs: Vec<(&[f32], &[f32])> = first.iter().zip(&got).map(|(w, g): (&Vec<f32>, &Vec<f32>)| (&w[..], &g[..])).collect();
                report(
                    s,
                    &format!("{n} rows a step, the row with {} other sequences' rows, against the step of {}", n - 1, past.as_ref().map_or(0, |p| p.0)),
                    Hold::Bits,
                    &pairs,
                    &[],
                    &never,
                )?;
            } else {
                past = Some((n, got));
            }
        }
    }
    // (past 64 rows, where a step is run in 80, 96, 112 or 128 of them: one set of bits again, whichever of the graphs runs it)
    if between > 0 && k > 64 {
        let (first, first_ch) = among(s, 65, 0)?;
        let pairs: Vec<(&[f32], &[f32])> = reference.iter().zip(&first).map(|(w, g)| (&w[..], &g[..])).collect();
        report(s, "65 rows a step, the row with 64 other sequences' rows, against alone", held(65), &pairs, &paired(&ref_ch, &first_ch), &|s| {
            Ok(traced(alone(s)?, among(s, 65, 0)?))
        })?;
        for n in [80usize, 81, 96, 97, 112, 113, 128].into_iter().filter(|&n| n <= k) {
            let (got, _) = among(s, n, 0)?;
            let pairs: Vec<(&[f32], &[f32])> = first.iter().zip(&got).map(|(w, g)| (&w[..], &g[..])).collect();
            report(s, &format!("{n} rows a step, the row with {} other sequences' rows, against the step of 65", n - 1), Hold::Bits, &pairs, &[], &never)?;
        }
    }
    // (past 128 rows each size has a tile of its own, and a row the bits of the size its step is run in: held to the bit against another count of rows run in the same one, within the bound against the row alone, and counted from one size to the next)
    let mut before: Option<(usize, Rows)> = None;
    for (few, full) in [(129usize, 144usize), (145, 160), (161, 176), (177, 192)].into_iter().filter(|&(_, n)| between > 128 && n <= k) {
        let (first, first_ch) = among(s, few, 0)?;
        let of = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().cloned().zip(b.iter().cloned()).collect::<Vec<_>>();
        let sides = of(&reference, &first);
        let pairs: Vec<(&[f32], &[f32])> = sides.iter().map(|(w, g)| (&w[..], &g[..])).collect();
        let what = format!("{few} rows a step, the row with {} other sequences' rows, against alone", few - 1);
        report(s, &what, Hold::Bound, &pairs, &paired(&ref_ch, &first_ch), &|s| Ok(traced(alone(s)?, among(s, few, 0)?)))?;
        let sides = of(&first, &among(s, full, 0)?.0);
        let pairs: Vec<(&[f32], &[f32])> = sides.iter().map(|(w, g)| (&w[..], &g[..])).collect();
        report(s, &format!("{full} rows a step, the row with {} other sequences' rows, against the step of {few}", full - 1), Hold::Bits, &pairs, &[], &never)?;
        if let Some((n, rows)) = &before {
            let sides = of(&rows.0, &first);
            let pairs: Vec<(&[f32], &[f32])> = sides.iter().map(|(w, g)| (&w[..], &g[..])).collect();
            report(
                s,
                &format!("{few} rows a step, the row with {} other sequences' rows, against the step of {n}", few - 1),
                Hold::Counted,
                &pairs,
                &[],
                &never,
            )?;
        }
        before = Some((few, (first, first_ch)));
    }
    if strict {
        s.trace_choices(false);
        return Ok((true, fails));
    }
    // with another sequence's prompt chunk in the step
    // (62 and 63: either side of the 64 rows at which a product's kernel changes)
    let ladder: &[usize] = if short { &[47] } else { &[7, 15, 31, 47, 62, 63, 127, 255, 511, 1023] };
    let mut sizes: Vec<usize> = ladder.iter().copied().filter(|&c| c < chunk && c < window).collect();
    if !short && sizes.last().is_none_or(|&c| c != chunk - 1) && chunk - 1 < window {
        sizes.push(chunk - 1);
    }
    for c in sizes {
        // (as many steps as the other sequence's room holds chunks; a real model's other prompt is the text from its first token, as a prompt is, for as many whole chunks as the text has,
        // and tokens by a rule where it has not two)
        let n = steps.min((window - 1) / c);
        let (px, of_text) = match &text {
            Some(t) if t.len() >= 2 * c => (t[..n.min(t.len() / c) * c].to_vec(), true),
            _ => (toks(n * c, 5 + c as u32), false),
        };
        let n = px.len() / c;
        let rows = c + 1;
        // the row beside a prompt's chunks, and the prompt's logits after its last; the row's choices and the prompt's last row's
        let beside_row = |s: &mut dyn ModelStep, prompt: &[u32], (pa, fa): (&[u32], &[u32])| -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<Ch>, Ch)> {
            fill(s, 0, pa, chunk, false)?;
            let (mut got, mut after) = (Vec::new(), Vec::new());
            for t in 0..n {
                room(s, 0, pa.len() + t + 2)?;
                room(s, 1, (t + 1) * c + (t + 1 == n) as usize)?;
                let last = t + 1 == n;
                s.round(&[Row::new(fa[t], pa.len() + t, &[0])], &[PrefillJob { pages: &[1], start: t * c, tokens: &prompt[t * c..(t + 1) * c], last }])?;
                got.push(s.logits(0)?);
                if last {
                    after = s.logits(1)?;
                }
            }
            let (ch, last) = (chosen(s, 0, pa.len(), n), hist(s, 1, n * c - 1));
            s.release(&[0, 1])?;
            Ok((got, after, ch, last))
        };
        let beside = |s: &mut dyn ModelStep, prompt: &[u32]| beside_row(s, prompt, (&pa, &fa));
        let py = toks(n * c, 1005 + c as u32);
        let (gx, after, gx_ch, after_ch) = beside(s, &px)?;
        let (gy, _, _, _) = beside(s, &py)?;
        let pairs: Vec<(&[f32], &[f32])> = reference.iter().zip(&gx).map(|(w, g)| (&w[..], &g[..])).collect();
        report(s, &format!("{rows} rows a step, the row with a prompt's chunk of {c}, against alone"), held(rows), &pairs, &paired(&ref_ch, &gx_ch), &|s| {
            let (got, _, ch, _) = beside(s, &px)?;
            Ok(traced(alone(s)?, (got, ch)))
        })?;
        let kind = if of_text { "the text's" } else { "tokens by a rule" };
        let pairs: Vec<(&[f32], &[f32])> = gx.iter().zip(&gy).map(|(w, g)| (&w[..], &g[..])).collect();
        let same = if exact { Hold::Bits } else { Hold::Counted };
        report(s, &format!("{rows} rows a step, the row with another prompt of {c} beside it, against the first"), same, &pairs, &[], &never)?;
        // the prompt's side: the same chunks alone, and whole chunks alone
        let own = fill(s, 1, &px, c, true)?.expect("the last chunk's logits");
        let own_ch = hist(s, 1, px.len() - 1);
        s.release(&[1])?;
        report(
            s,
            &format!("{rows} rows a step, a prompt of {} ({kind}) in chunks of {c} beside the row, against the chunks alone", px.len()),
            held(rows),
            &[(&own[..], &after[..])],
            &[(own_ch, after_ch)],
            &|s| {
                let w = fill(s, 1, &px, c, true)?.expect("the last chunk's logits");
                let w_ch = hist(s, 1, px.len() - 1);
                s.release(&[1])?;
                let (_, after, _, after_ch) = beside(s, &px)?;
                Ok(vec![Kept { alone: w, beside: after, choices: (w_ch, after_ch), tokens: px.clone(), prompt: px.len() }])
            },
        )?;
        // (where the prompt alone is no reference for bits: beside another row it has those it has beside this one)
        if apart && rows <= crate::dynamic::EXACT_ROWS {
            let (_, other, _, _) = beside_row(s, &px, (&toks(pa.len(), 3), &toks(steps, 4)))?;
            let what = format!("{rows} rows a step, that prompt with another row beside it, against the first");
            report(s, &what, Hold::Bits, &[(&after[..], &other[..])], &[], &never)?;
        }
        let whole = fill(s, 1, &px, chunk, true)?.expect("the last chunk's logits");
        s.release(&[1])?;
        let what = format!("(yardstick) that prompt alone in chunks of {c}, against alone in chunks of {chunk}");
        report(s, &what, Hold::Counted, &[(&whole[..], &own[..])], &[], &never)?;
    }
    // prompts of different lengths in one pass (`prefill_many`: prompts that come in together), each prompt's logits after its last token and after the step that follows it
    // (its state and cache as the pass left them), against the prompt alone; the first prompt beside other prompts of the same lengths, against beside the first ones
    // (each with its two rows' choices: the prompt's last row's, the step's)
    type Two = (Vec<f32>, Vec<f32>, [Ch; 2]);
    let alone_then_step = |s: &mut dyn ModelStep, p: &[u32]| -> Result<Two> {
        let after = fill(s, 0, p, chunk, true)?.expect("the prompt's logits");
        room(s, 0, p.len() + 2)?;
        s.decode(&[Row::new(fa[0], p.len(), &[0])])?;
        let next = s.logits(0)?;
        let ch = [hist(s, 0, p.len() - 1), hist(s, 0, p.len())];
        s.release(&[0])?;
        Ok((after, next, ch))
    };
    let pairs_of = |ps: &[Vec<u32>], a: Vec<Two>, b: Vec<Two>| -> Vec<Kept> {
        a.into_iter()
            .zip(b)
            .zip(ps)
            .flat_map(|((w, g), p)| {
                let ([wa, wb], [ga, gb]) = (w.2, g.2);
                let next: Vec<u32> = p.iter().chain(&fa[..1]).copied().collect();
                [
                    Kept { alone: w.0, beside: g.0, choices: (wa, ga), tokens: p.clone(), prompt: p.len() },
                    Kept { alone: w.1, beside: g.1, choices: (wb, gb), tokens: next, prompt: p.len() },
                ]
            })
            .collect()
    };
    let together = |s: &mut dyn ModelStep, ps: &[Vec<u32>]| -> Result<Vec<Two>> {
        let slots: Vec<[i32; 1]> = (0..ps.len() as i32).map(|j| [j]).collect();
        for (p, sl) in ps.iter().zip(&slots) {
            room(s, sl[0], p.len() + 2)?;
        }
        let jobs: Vec<PrefillJob> = ps.iter().zip(&slots).map(|(p, sl)| PrefillJob { pages: sl, start: 0, tokens: p, last: true }).collect();
        s.prefill_many(&jobs)?;
        let after: Vec<Vec<f32>> = (0..ps.len()).map(|j| s.logits(j)).collect::<Result<_>>()?;
        let mut out = Vec::new();
        for ((p, sl), a) in ps.iter().zip(&slots).zip(after) {
            s.decode(&[Row::new(fa[0], p.len(), sl)])?;
            let ch = [hist(s, sl[0], p.len() - 1), hist(s, sl[0], p.len())];
            out.push((a, s.logits(0)?, ch));
        }
        s.release(&slots.concat())?;
        Ok(out)
    };
    // (15 rows in all: the products' kernels of a pass alone, so every bit is required; then 56 rows, which a pass of 64 holds, and 74: another kernel's sums, counted.
    // A set this step cannot run is said, not passed over: a run that left one out did not hold it)
    let sets: &[&[usize]] = if short { &[&[23, 9, 19, 5]] } else { &[&[7, 5, 3], &[23, 9, 19, 5], &[37, 9, 23, 5]] };
    for &set in sets {
        let lens: Vec<usize> = set.iter().copied().take(k.min(s.prefill_rows())).filter(|&l| l + 2 < window).collect();
        if lens.len() < 2 || lens.iter().sum::<usize>() > chunk {
            println!(
                "SKIP prompts of {set:?} in one pass: {} of them fit ({k} sequences, {} prompts a pass, a sequence of {window}), and a pass holds {chunk} rows",
                lens.len(),
                s.prefill_rows()
            );
            continue;
        }
        let rows: usize = lens.iter().sum();
        let ps: Vec<Vec<u32>> = lens.iter().enumerate().map(|(j, &l)| toks(l, 3000 + j as u32)).collect();
        let alone: Vec<Two> = ps.iter().map(|p| alone_then_step(s, p)).collect::<Result<_>>()?;
        let got = together(s, &ps)?;
        let pairs: Vec<(&[f32], &[f32])> = alone.iter().zip(&got).flat_map(|(w, g)| [(&w.0[..], &g.0[..]), (&w.1[..], &g.1[..])]).collect();
        let ch: Vec<(Ch, Ch)> = alone.iter().zip(&got).flat_map(|(w, g)| [(w.2[0].clone(), g.2[0].clone()), (w.2[1].clone(), g.2[1].clone())]).collect();
        report(
            s,
            &format!("prompts of {lens:?} in one pass ({rows} rows), each one's logits after it and after its next step, against alone"),
            held(rows),
            &pairs,
            &ch,
            &|s| {
                let own = ps.iter().map(|p| alone_then_step(s, p)).collect::<Result<_>>()?;
                Ok(pairs_of(&ps, own, together(s, &ps)?))
            },
        )?;
        let others: Vec<Vec<u32>> = std::iter::once(ps[0].clone()).chain(lens[1..].iter().enumerate().map(|(j, &l)| toks(l, 4000 + j as u32))).collect();
        let beside = together(s, &others)?;
        report(
            s,
            &format!("prompts of {lens:?} in one pass, the first beside other prompts of those lengths, against beside the first ones"),
            if exact { Hold::Bits } else { Hold::Counted },
            &[(&got[0].0[..], &beside[0].0[..]), (&got[0].1[..], &beside[0].1[..])],
            &[],
            &never,
        )?;
    }
    s.trace_choices(false);
    if let Some((held, words)) = on_cpu.as_ref().and_then(|r| r.together()) {
        fails += !held as usize;
        println!("{} {words}", if held { "PASS" } else { "FAIL" });
    }
    Ok((false, fails))
}

/// A sequence's rows as a run gave them, with the choices made for each (`Ch`).
type Rows = (Vec<Vec<f32>>, Vec<Ch>);
