//! The check of what a pass over several prompts does side by side: `glyd-engine promptscheck [CASE[:LEVEL] ...]`. One pass of rows that decode and of long and short prompts, then a step of all of them,
//! on an engine that runs it both ways: the same pass, so every score has to be the same, bit for bit. Prompts that share a launch of a recurrent layer's or an attention's kernels against a launch each
//! (src/dynamic/at_once.rs; an attention's on a GPU whose class has the tiles copied ahead, any with GLYD_ENGINE_PROMPT_ATTN=tiles); and, where a model reads rows of an n-gram table on the host, those gathered while the GPU runs the operations before them against those gathered before the pass
//! (src/dynamic/tables.rs). A development build's GLYD_ENGINE_PROMPTS_AT_ONCE=astray plants a mistake, two prompts of a launch with a wrong state or block table, which every case has to say FAIL of, and
//! GLYD_ENGINE_GATHER_LATE=unread another, the rows of the pass before, which every case with such a table has to.

use super::*;
use crate::sched::{ModelStep, PrefillJob, Row};

/// The random models it runs where none is named: every family of layers with the gated delta rule, and attentions with a window beside whole ones, with a gate, with sinks and beside a Mamba-2 scan.
const CASES: [&str; 7] = ["qwen35", "qwen35moe", "qwen4x", "gemma4", "muse", "granite", "nemotron"];

/// The rows that decode in a pass (the tokens each has before it), and the prompts read in it: long enough for the rule's two passes and not, in turn, so that a row's place in the pass, in a
/// launch's table and in the scratch are three different numbers; then one of a single token beside one that nearly fills the pass.
const DECODING: [usize; 2] = [20, 33];
const PASSES: [&[usize]; 2] = [&[130, 40, 200, 1, 90], &[1, 392, 110]];
/// The tokens the last prompt of a pass has in common with the last row that decodes: whole blocks, which the two hold together where the model's sequences can share a start.
const COMMON: usize = 32;

/// `promptscheck`: the cases one after another.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let cases: Vec<String> = if a.pos.len() > 1 { a.pos[1..].to_vec() } else { CASES.iter().map(|c| c.to_string()).collect() };
    let mut fails = 0;
    for name in &cases {
        let (case, level) = name.split_once(':').unwrap_or((name, "penguin"));
        let mut e = random_dyn_with(case, level, "atonce", &DynOpts { chunk: 512, ..dyn_opts(level_layout(level)?) })?.0;
        let users = DECODING.len() + PASSES.iter().map(|p| p.len()).max().unwrap_or(0);
        if e.serve_rows(users)?.is_none_or(|n| n < users) {
            return err(format!("{case}: no scheduler's step for {users} sequences"));
        }
        for prompts in PASSES {
            fails += pass(&mut e, &format!("{case} at {level}"), prompts)?;
        }
    }
    match fails {
        0 => Ok(()),
        n => err(format!("promptscheck: {n} lines of {} cases failed", cases.len())),
    }
}

/// One pass over `prompts` beside the rows that decode, on the engine `e` of the case `name`: its lines, and how many of them failed.
fn pass(e: &mut Dyn, name: &str, prompts: &[usize]) -> Result<usize> {
    let mut fails = 0;
    let Read { scores: alone, taken: none, early, common } = read(e, prompts, true, true)?;
    // (the control: the same pass again, or a difference says nothing of the launches)
    let again = read(e, prompts, true, true)?.scores;
    let Read { scores: got, taken, .. } = read(e, prompts, false, true)?;
    let differ = |other: &[Vec<f32>]| -> usize {
        alone.iter().zip(other).map(|(x, y)| x.iter().zip(y).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + x.len().abs_diff(y.len())).sum()
    };
    let (control, off, asked) = (differ(&again), differ(&got), e.at_once_ops());
    // (every convolution's prompts shared a launch, every rule's on a GPU that takes its two passes and every attention's on one that has its tiles; none did where each was asked for by itself)
    if asked == [0; 3] {
        println!("NONE {name}: no operation of its prompts shares a launch on this GPU");
        return Ok(if control == 0 && off == 0 && taken == [0; 3] { 0 } else { 1 });
    }
    let shared = common == if e.cuts() { COMMON } else { 0 };
    let ran = shared && taken == asked && none == [0; 3] && alone.len() == 2 * (DECODING.len() + prompts.len()) && got.len() == alone.len();
    let ok = ran && control == 0 && off == 0;
    println!(
        "{} {name}: a pass of {} rows that decode and prompts of {prompts:?} tokens, the last with {common} of its tokens stored already, then a step of all, \
         the prompts of {} convolutions, {} delta rules and {} attentions (of {}, {} and {}) in one launch against a launch each: \
         {off} of {} scores differ ({control} between two passes of a launch each)",
        if ok { "PASS" } else { "FAIL" },
        DECODING.len(),
        taken[0],
        taken[1],
        taken[2],
        asked[0],
        asked[1],
        asked[2],
        alone.iter().map(Vec::len).sum::<usize>(),
    );
    fails += !ok as usize;
    let Some(early) = early else { return Ok(fails) };
    // (at the least the two rows' own prompts and the pass, each block once a pass)
    let Read { scores: got, early: late, .. } = read(e, prompts, true, false)?;
    let (off, late) = (differ(&got), late.unwrap_or(0));
    let ok = early == 0 && late > DECODING.len() && got.len() == alone.len() && control == 0 && off == 0;
    println!(
        "{} {name}: the same, the rows of its n-gram tables gathered {late} times while the GPU runs the operations before them, against before each pass ({early} times then): \
         {off} of {} scores differ",
        if ok { "PASS" } else { "FAIL" },
        alone.iter().map(Vec::len).sum::<usize>(),
    );
    fails += !ok as usize;
    Ok(fails)
}

/// What a pass and the step after it gave.
struct Read {
    /// The scores of the pass's rows, then of the step's.
    scores: Vec<Vec<f32>>,
    /// The operations whose prompts shared launches (`AtOnce::taken`).
    taken: [usize; 3],
    /// How often a block's rows of a table on the host were gathered by its operation (None: no such table).
    early: Option<usize>,
    /// The tokens the last prompt found in the blocks of a row that decodes.
    common: usize,
}

/// The scores of the pass's rows and of a step of all of them after it, each prompt `apart` or as they are taken, and the rows of tables on the host gathered `first` or as they are.
fn read(e: &mut Dyn, prompts: &[usize], apart: bool, first: bool) -> Result<Read> {
    e.gather_first(first);
    e.at_once.apart.set(apart);
    e.at_once.taken.set([0; 3]);
    let vocab = e.desc().vocab as u32;
    let lens: Vec<usize> = DECODING.iter().chain(prompts).copied().collect();
    let mut texts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(u, &n)| user_prompt(u, n + 2, vocab)).collect();
    let slots: Vec<[i32; 1]> = (0..lens.len() as i32).map(|u| [u]).collect();
    let (decoding, last) = (DECODING.len(), lens.len() - 1);
    let start = texts[decoding - 1][..COMMON].to_vec();
    texts[last][..COMMON].copy_from_slice(&start);
    for u in 0..decoding {
        room(e, slots[u][0], lens[u] + 1)?;
        ModelStep::prefill(e, &slots[u], 0, &texts[u][..lens[u]], true)?;
    }
    let common = ModelStep::share(e, slots[decoding - 1][0], slots[last][0], COMMON)?;
    let mut out = Vec::new();
    // (the rows that decode go on by a token in the pass, so the step after it is their second)
    let row = |u: usize, t: usize| Row::new(texts[u][lens[u] + t], lens[u] + t, &slots[u]);
    for u in 0..lens.len() {
        room(e, slots[u][0], lens[u] + 1 + (u < decoding) as usize)?;
    }
    let rows: Vec<Row> = (0..decoding).map(|u| row(u, 0)).collect();
    let from = |u: usize| if u == last { common } else { 0 };
    let jobs: Vec<PrefillJob> =
        (decoding..lens.len()).map(|u| PrefillJob { pages: &slots[u], start: from(u), tokens: &texts[u][from(u)..lens[u]], last: true }).collect();
    e.round(&rows, &jobs)?;
    for r in 0..lens.len() {
        out.push(ModelStep::logits(e, r)?);
    }
    let after: Vec<Row> = (0..lens.len()).map(|u| row(u, (u < decoding) as usize)).collect();
    for u in 0..lens.len() {
        room(e, slots[u][0], lens[u] + 2)?;
    }
    ModelStep::decode(e, &after)?;
    for r in 0..lens.len() {
        out.push(ModelStep::logits(e, r)?);
    }
    for s in &slots {
        ModelStep::release(e, s)?;
    }
    e.at_once.apart.set(false);
    let early = e.gather_first(false);
    Ok(Read { scores: out, taken: e.at_once.taken.get(), early, common })
}
