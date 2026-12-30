//! The check that a pass which ends for the rows that are read gives them what a pass of every row does: `glyd-engine readrowscheck [CASE[:LEVEL] ...] [--plant row|keys]` (src/dynamic/read_rows.rs).
//! Each prompt's scores and those of the steps after it are held to the same engine's with every row run to the end: the first say that the right rows were kept, the others that the rows which nothing
//! read left their keys and values.

use super::*;
use crate::dynamic::read_rows::Way;
use crate::sched::{ModelStep, PrefillJob, Row};

/// How far a row's scores may be from those of the pass whose every row ran to the end, a share of their size. The kept rows' products are a step's and not a prompt's, whose sums round elsewhere.
const OFF: f64 = 0.05;

/// The random models it runs where none is named: one or more of every kind of layer a pass can end in, and of every form of residual that is moved; one of them
/// (`embeddinggemma2`) with rows that lie closer than their slot is wide, and one (`deepseek-v4`) whose description names no matrix.
const CASES: [&str; 14] = [
    "dense",
    "gemma4",
    "embeddinggemma2",
    "lfm3",
    "nemotron",
    "qwen35",
    "qwen35moe",
    "muse-glimmer",
    "mellum",
    "glm-dsa",
    "qwen4x",
    "kimi",
    "ling",
    "deepseek-v4",
];

/// `readrowscheck`: the cases one after another; with --plant every case has to fail whose passes can have the fault.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let plant = match a.flag("plant") {
        None => Way::Few,
        Some("row") => Way::RowBefore,
        Some("keys") => Way::KeysOfOne,
        Some(other) => return err(format!("readrowscheck --plant {other}: row or keys")),
    };
    let cases: Vec<String> = if a.pos.len() > 1 { a.pos[1..].to_vec() } else { CASES.iter().map(|c| c.to_string()).collect() };
    let mut fails = 0;
    for name in &cases {
        let (case, level) = name.split_once(':').unwrap_or((name, "penguin"));
        let mut e = random_dyn_with(case, level, "readrows", &dyn_opts(level_layout(level)?))?.0;
        let users = LENS.len() + 2;
        if e.serve_rows(users)?.is_none_or(|n| n < users) {
            return err(format!("{case}: no scheduler's step for {users} sequences"));
        }
        let (whole, none) = read(&mut e, Way::Whole)?;
        // (the control: the same passes again, which have to give the same scores, or a difference says nothing of the rows left out)
        let (again, _) = read(&mut e, Way::Whole)?;
        let (few, passes) = read(&mut e, plant)?;
        let graphs = e.few.whole.get();
        let off =
            |other: &[(&str, Vec<f32>)], what: &str| whole.iter().zip(other).filter(|(w, _)| w.0 == what).map(|(w, f)| apart(&w.1, &f.1)).fold(0f64, f64::max);
        let [prompt, step] = ["prompt", "step"].map(|what| off(&few, what));
        let control = off(&again, "prompt").max(off(&again, "step"));
        // (the chunks and the passes whose rows are not all read, each of which has to have ended so, or to be one graph of all its rows)
        let ran = none == 0 && passes + graphs == PASSES && passes > graphs && whole.len() == few.len();
        let ok = ran && control == 0.0 && prompt <= OFF && step <= OFF;
        println!(
            "{} {case} at {level}: {passes} of {PASSES} passes ended for the rows that are read ({graphs} in one graph), {}; the furthest scores from a pass of every row's: a prompt's {prompt:.2e}, a step's after it {step:.2e} (bound {OFF}; the same passes again {control:.2e}){}",
            if ok { "PASS" } else { "FAIL" },
            e.ends_at(),
            match plant {
                Way::RowBefore => ", the row before each one taken for it",
                Way::KeysOfOne => ", the keys of the rows that nothing reads not stored",
                _ => "",
            }
        );
        fails += !ok as usize;
    }
    match fails {
        0 => Ok(()),
        n => err(format!("readrowscheck: {n} of {} cases failed", cases.len())),
    }
}

/// The prompts read one after another, in chunks of at most 64 tokens, and the passes that takes with those of `read`'s other prompts.
const LENS: [usize; 3] = [41, 100, 23];
const PASSES: usize = 4 + 1 + 1;

/// How far two rows of scores are apart, a share of the first's size.
pub(super) fn apart(a: &[f32], b: &[f32]) -> f64 {
    let sum = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    let d = sum(&mut a.iter().zip(b).map(|(x, y)| *x as f64 - *y as f64)) / sum(&mut a.iter().map(|x| *x as f64));
    if d.is_finite() && a.len() == b.len() {
        d
    } else {
        f64::INFINITY
    }
}

/// The scores after three prompts read each alone, after two that share a pass, and after one whose chunk shares a pass with the rows of the three that decode; and of a step of all of them after each. With
/// the passes that ended for the rows that are read.
#[allow(clippy::type_complexity)]
fn read(e: &mut Dyn, way: Way) -> Result<(Vec<(&'static str, Vec<f32>)>, usize)> {
    e.few.way.set(way);
    e.few.passes.set(0);
    e.few.whole.set(0);
    let vocab = e.desc().vocab as u32;
    let mut out = Vec::new();
    // (a sequence of each prompt in a slot of its own, not in the order of their rows)
    let slots = [[3i32], [1], [0], [2], [4]];
    let lens = [LENS[0], LENS[1], LENS[2], 30, 19];
    let texts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(u, &n)| user_prompt(u, n + 8, vocab)).collect();
    // (room is asked for before every pass, for the tokens a sequence holds after it, as the scheduler asks: a sliding layer has room for the window behind the newest of them alone, and a prompt whose room was
    // asked for at once has none for the keys of its first chunk)
    for u in 0..3 {
        for (at, part) in texts[u][..lens[u]].chunks(64).enumerate() {
            let last = 64 * at + part.len() == lens[u];
            room(e, slots[u][0], 64 * at + part.len() + last as usize)?;
            ModelStep::prefill(e, &slots[u], 64 * at, part, last)?;
        }
        out.push(("prompt", ModelStep::logits(e, 0)?));
    }
    let step = |e: &mut Dyn, users: usize, t: usize, out: &mut Vec<(&'static str, Vec<f32>)>| -> Result<()> {
        let rows: Vec<Row> = (0..users).map(|u| Row::new(texts[u][lens[u] + t], lens[u] + t, &slots[u])).collect();
        (0..users).try_for_each(|u| room(e, slots[u][0], lens[u] + t + 1))?;
        ModelStep::decode(e, &rows)?;
        (0..users).try_for_each(|u| ModelStep::logits(e, u).map(|l| out.push(("step", l))))
    };
    step(e, 3, 0, &mut out)?;
    // (a prompt's chunk beside rows that decode)
    let rows: Vec<Row> = (0..3).map(|u| Row::new(texts[u][lens[u] + 1], lens[u] + 1, &slots[u])).collect();
    let job = |u: usize| PrefillJob { pages: &slots[u], start: 0, tokens: &texts[u][..lens[u]], last: true };
    (0..3).try_for_each(|u| room(e, slots[u][0], lens[u] + 2))?;
    room(e, slots[3][0], lens[3] + 1)?;
    e.round(&rows, &[job(3)])?;
    for r in 0..4 {
        out.push(("prompt", ModelStep::logits(e, r)?));
    }
    for s in &slots[..4] {
        ModelStep::release(e, s)?;
    }
    // (two prompts that share a pass, the second's rows after the first's)
    for u in 3..5 {
        room(e, slots[u][0], lens[u] + 1)?;
    }
    ModelStep::prefill_many(e, &[job(3), job(4)])?;
    for r in 0..2 {
        out.push(("prompt", ModelStep::logits(e, r)?));
    }
    let after: Vec<Row> = (3..5).map(|u| Row::new(texts[u][lens[u]], lens[u], &slots[u])).collect();
    ModelStep::decode(e, &after)?;
    for r in 0..2 {
        out.push(("step", ModelStep::logits(e, r)?));
    }
    ModelStep::release(e, &slots[3])?;
    ModelStep::release(e, &slots[4])?;
    e.few.way.set(Way::Few);
    Ok((out, e.few.passes.get()))
}
