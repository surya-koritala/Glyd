//! A part of `usercheck CASE --draft K`: the guesses of a draft head, or of a block draft model, whose passes are queued behind the step they follow (src/dynamic/behind.rs) are, at every place, those it makes
//! once the step was read, whoever ends in the step and whoever has a place after another; and the check sees the faults this could have.

use super::judge::Hist;
use super::{load_drafting_dyn, DynOpts, Judge, Judged, Routers, CLEAR_LEAD};
use crate::dynamic::{Dyn, Plant};
use crate::ffi::{err, Error, Result};
use crate::sched::{Followed, Following, ModelStep, PrefillJob, Row, StepMade};
use std::collections::BTreeMap;
use std::path::Path;

/// The sequences of a step, the steps, the one in which one sequence ends, and the one in which all of them do.
const SEQS: usize = 4;
const STEPS: usize = 14;
const ONE_ENDS: usize = 5;
const ALL_END: usize = 9;

/// What a run of the steps says.
#[derive(Default)]
struct Said {
    /// The guesses after each step, a sequence's after the other.
    guesses: Vec<Vec<Vec<u32>>>,
    /// The tokens the model chose at each step's rows.
    chosen: Vec<Vec<u32>>,
    /// The head's keys and values of each sequence at the end, position by position.
    keys: Vec<Vec<Vec<u8>>>,
    /// How many steps kept 0, 1, ... guesses of a sequence.
    kept: Vec<usize>,
    /// Of the steps with the head's passes queued behind them (`Dyn::behind_counts`): all, those whose guesses were taken, those whose rows were read again; and the slots given on while such passes ran.
    counts: [u64; 4],
}

/// The texts of a run: prompts of other lengths, each with what the model says after it, one row a step.
fn texts(case: &str, e: &mut Dyn, n: usize, said: usize) -> Result<Vec<(Vec<u32>, usize)>> {
    let vocab = e.desc().vocab;
    let mut out = Vec::new();
    for u in 0..n {
        let prompt: Vec<u32> = (0..23 + 7 * (u % SEQS)).map(|i| ((i * 7919 + u * 104_729) % (vocab - 3) + 3) as u32).collect();
        let (slot, len) = ([0i32], prompt.len());
        let mut text = prompt;
        if !e.grow(0, len)? {
            return err(format!("{case}: no room for a prompt of {len} tokens"));
        }
        e.following(Following::Not);
        let first = e.prefill_many(&[PrefillJob { pages: &slot, start: 0, tokens: &text, last: true }])?;
        text.extend(first.iter().flatten().map(|s| s.token));
        while text.len() < len + said {
            let at = text.len() - 1;
            e.grow(0, at + 1)?;
            text.push(ModelStep::decode(e, &[Row::new(text[at], at, &slot)])?[0].token);
        }
        e.release(&slot)?;
        out.push((text, len));
    }
    Ok(out)
}

/// A sequence's prompt read into `slot`, and by the head, which makes `k` guesses after it.
fn begin(e: &mut Dyn, slot: i32, prompt: &[u32], k: usize, said: &mut Said) -> Result<Vec<u32>> {
    let (pages, mut text) = ([slot], prompt.to_vec());
    e.grow(slot, prompt.len())?;
    e.following(Following::Landed);
    let first = e.prefill_many(&[PrefillJob { pages: &pages, start: 0, tokens: prompt, last: true }])?;
    text.extend(first.iter().flatten().map(|s| s.token));
    said.guesses.push(e.follow(&[Followed { slot, pos: 0, next: &text[1..], guesses: k }])?);
    Ok(text)
}

/// Four sequences through `STEPS` steps whose rows carry guesses of which none, some or all are the model's own tokens (`texts`), the head's passes queued behind each step or not (`behind`), with
/// `plant` in them. In one step a sequence ends, in a later one all four do, with the head's passes still running and no one to ask for their guesses; each time others take their slots at once.
fn run(e: &mut Dyn, texts: &[(Vec<u32>, usize)], k: usize, behind: bool, plant: Option<Plant>) -> Result<Said> {
    let vocab = e.desc().vocab as u32;
    let was = e.behind_steps(behind);
    e.behind_plant(plant);
    let from = e.behind_counts();
    let mut said = Said { kept: vec![0; k + 1], ..Default::default() };
    let mut whose: Vec<usize> = (0..SEQS).collect();
    let mut next = SEQS;
    let prompt = |t: usize| &texts[t].0[..texts[t].1];
    let mut live = (0..SEQS).map(|u| begin(e, u as i32, prompt(u), k, &mut said)).collect::<Result<Vec<_>>>()?;
    let slots: Vec<[i32; 1]> = (0..SEQS as i32).map(|s| [s]).collect();
    for step in 0..STEPS {
        let at: Vec<usize> = live.iter().map(|t| t.len() - 1).collect();
        // (the first guesses of a sequence those the model makes, the ones after them others)
        let ahead: Vec<Vec<u32>> = (0..SEQS)
            .map(|u| {
                let (right, all) = ((u + step) % (k + 1), if step % 3 == 2 { k } else { (2 * u + step) % (k + 1) });
                let own = |i: usize| texts[whose[u]].0.get(live[u].len() + i).copied().unwrap_or(3);
                (0..all.max(right)).map(|i| if i < right { own(i) } else { 3 + (own(i) + 1) % (vocab - 3) }).collect()
            })
            .collect();
        for (u, a) in ahead.iter().enumerate() {
            e.grow(slots[u][0], at[u] + 1 + a.len())?;
        }
        let rows: Vec<Row> = (0..SEQS).map(|u| Row { drafts: &ahead[u], ..Row::new(live[u][at[u]], at[u], &slots[u]) }).collect();
        e.following(Following::Behind);
        let out: Vec<u32> = ModelStep::decode(e, &rows)?.iter().map(|s| s.token).collect();
        let mut row = 0;
        for (u, a) in ahead.iter().enumerate() {
            let own = &out[row..row + 1 + a.len()];
            let kept = a.iter().zip(own).take_while(|(g, c)| g == c).count();
            said.kept[kept] += 1;
            live[u].extend(&own[..kept + 1]);
            if kept < a.len() {
                e.keep_first(&slots[u], at[u] + 1 + kept)?;
            }
            row += 1 + a.len();
        }
        said.chosen.push(out);
        if step == ALL_END {
            // (nobody asks for the guesses, and the passes that make them may still run)
            for u in 0..SEQS {
                e.release(&slots[u])?;
                (whose[u], next) = (next, next + 1);
                live[u] = begin(e, u as i32, prompt(whose[u]), k, &mut said)?;
            }
            continue;
        }
        // (a reply near its end asks for fewer, and one that ended for none)
        let want = |u: usize| match (step, u) {
            (ONE_ENDS, 1) => 0,
            (s, 1) if s + 1 == ONE_ENDS => 1,
            (s, 2) if s + 2 == ALL_END || s + 1 == ALL_END => 1,
            (s, 3) if s + 1 == ALL_END => k - 1,
            _ => k,
        };
        let asks: Vec<Followed> = (0..SEQS).map(|u| Followed { slot: u as i32, pos: at[u], next: &live[u][at[u] + 1..], guesses: want(u) }).collect();
        said.guesses.push(e.follow(&asks)?);
        if step == ONE_ENDS {
            e.release(&slots[1])?;
            (whose[1], next) = (next, next + 1);
            live[1] = begin(e, 1, prompt(whose[1]), k, &mut said)?;
        }
    }
    said.keys = (0..SEQS).map(|u| e.head_kv(u, live[u].len() - 1, true)).collect::<Result<_>>()?;
    slots.iter().try_for_each(|s| e.release(s))?;
    said.counts = std::array::from_fn(|i| e.behind_counts()[i] - from[i]);
    e.behind_plant(None);
    e.behind_steps(was);
    Ok(said)
}

/// What two runs of the same steps have apart: of the guesses at each place how many there are in the first and how many the second has others or none of, the steps whose own tokens are others, and
/// the positions whose keys are.
fn apart(a: &Said, b: &Said, k: usize) -> (Vec<[usize; 2]>, usize, usize) {
    let mut at = vec![[0usize; 2]; k];
    for (x, y) in a.guesses.iter().zip(&b.guesses).flat_map(|(x, y)| x.iter().zip(y)) {
        for (d, n) in at.iter_mut().enumerate().take(x.len().max(y.len())) {
            n[0] += 1;
            n[1] += (x.get(d) != y.get(d)) as usize;
        }
    }
    let steps = a.chosen.iter().zip(&b.chosen).filter(|(x, y)| x != y).count();
    let keys = a.keys.iter().zip(&b.keys).map(|(x, y)| x.len().abs_diff(y.len()) + x.iter().zip(y).filter(|(x, y)| x != y).count()).sum();
    (at, steps, keys)
}

/// The steps of `run` with the head's passes queued behind them, against the same steps read first. The guesses are to be the same at every place, the head's keys the same bytes, no step's rows read a
/// second time, and no slot given on before the passes behind its sequence's last step have run; once more with what the host staged for the model's steps spoilt before the head's passes. The guesses for
/// replies that draw are checked by what they were drawn from there too (`checked_beside_a_head`). Then each planted fault is to fail by the same measure: every guess taken for one that was kept, a state taken
/// one row further on (of a block draft model: a block that begins with a wrong token), a slot's guesses of the step before, a slot given on without a wait, and of a block draft model the keys of rows
/// that were not kept, not written over. How many failed.
///
/// The blocks of a draft model run in passes of so few rows that each row has the bits of its own (`Dyn::hold_block_passes`): behind a step its context has the rows that are not kept too.
///
/// A model whose embedding is on the host queues none, for a pass's row is known there only once the step was read: its steps are each read first, as they are served, with the noise and without. Then it is
/// loaded once more with the embedding on the GPU, its n-gram tables where they were, for all of the above.
pub(super) fn guesses_as_landed(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    // (on any GPU, though a server's passes are queued so on Hopper alone)
    crate::dynamic::BEHIND_ANYWHERE.set(true);
    let fails = on_this_gpu(case, dir, o);
    crate::dynamic::BEHIND_ANYWHERE.set(false);
    fails
}

/// `guesses_as_landed`, with the engines it loads queueing the head's passes behind the steps whatever the GPU is.
fn on_this_gpu(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    let load = |embed_here: bool| -> Result<(Dyn, usize)> {
        let k = crate::plan::HEAD_GUESSES;
        crate::dynamic::tables::EMBED_HERE.set(embed_here);
        let e = load_drafting_dyn(case, dir, &DynOpts { ctx: 256, chunk: 64, ..*o }, k);
        crate::dynamic::tables::EMBED_HERE.set(false);
        let mut e = e?;
        if e.blocks_a_pass().is_some() {
            e.hold_block_passes(crate::dynamic::EXACT_ROWS);
        }
        if e.serve_rows(SEQS)?.is_none_or(|n| n < SEQS) {
            return err(format!("{case}: no scheduler's step for {SEQS} sequences"));
        }
        let k = e.head_most().min(k);
        Ok((e, k))
    };
    let (mut e, k) = load(false)?;
    let routers = super::routers_of(dir, &e)?;
    if e.behind_steps(true) {
        return queued_as_landed(case, &mut e, k, routers.as_ref());
    }
    // (a model that is meant to queue them and does not is a failure, whatever its guesses are)
    let why = e.behind_not();
    if !e.behind_never() {
        println!("FAIL {case}: the draft head's passes are not queued behind its steps: {why}");
        return Ok(1);
    }
    println!("COUNTED {case}: as it is loaded, no passes of its draft head are queued behind its steps: {why}");
    let texts = texts(case, &mut e, 2 * SEQS + 1, STEPS * (k + 1) + 2)?;
    let landed = run(&mut e, &texts, k, false, None)?;
    let mut fails = noise_changes_nothing(case, &mut e, &texts, k, &landed, false)?;
    drop(e);
    let (mut e, k) = load(true)?;
    if !e.behind_steps(true) {
        println!("FAIL {case}, its embedding on the GPU: the draft head's passes are not queued behind its steps: {}", e.behind_not());
        return Ok(fails + 1);
    }
    let case = format!("{case}, its embedding on the GPU");
    // (the embedding's rows are the same bits there: so are the guesses of steps that are read first)
    let (at, steps, keys) = apart(&landed, &run(&mut e, &texts, k, false, None)?, k);
    let same = at.iter().all(|n| n[0] > 0 && n[1] == 0) && steps == 0 && keys == 0;
    println!(
        "{} {case}: each step read first, against the embedding on the host: {at:?} guesses at each place and others, {steps} steps, {keys} positions of keys",
        if same { "PASS" } else { "FAIL" }
    );
    fails += !same as usize;
    Ok(fails + queued_as_landed(&case, &mut e, k, routers.as_ref())?)
}

/// The run once more with noise where the host staged the rows of the model's steps: the guesses are to be those of `landed`, and the bytes written are said. The noise is written before the head's passes
/// are queued: written later, when they may have run already, it would show nothing. A model whose steps are given no such rows has nothing to judge there, which is said and is no pass. How many failed.
fn noise_changes_nothing(case: &str, e: &mut Dyn, texts: &[(Vec<u32>, usize)], k: usize, landed: &Said, behind: bool) -> Result<usize> {
    e.head_noise(true);
    let noisy = run(e, texts, k, behind, None);
    let bytes = e.head_noise(false);
    let (at, steps, keys) = apart(landed, &noisy?, k);
    let how = if behind { "queued behind the step" } else { "after each step was read" };
    if bytes == 0 {
        println!("COUNTED {case}: the host stages no rows for this model's steps, so there is none to write noise over before the head's passes ({how})");
        return Ok(0);
    }
    let ok = at.iter().all(|n| n[0] > 0 && n[1] == 0) && steps == 0 && keys == 0;
    let of = at.iter().map(|n| format!("{} of {}", n[1], n[0])).collect::<Vec<_>>().join(", ");
    println!(
        "{} {case}: {bytes} bytes of noise written over what the host staged for the steps, before the head's passes ({how}): {of} guesses others, {steps} steps of other tokens, {keys} positions of other keys",
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(!ok as usize)
}

/// `guesses_as_landed` for an engine that queues the head's passes.
fn queued_as_landed(case: &str, e: &mut Dyn, k: usize, routers: Option<&Routers>) -> Result<usize> {
    let mut fails = kept_rows_as_by_the_host(case, e)?;
    let texts = texts(case, e, 2 * SEQS + 1, STEPS * (k + 1) + 2)?;
    let landed = run(e, &texts, k, false, None)?;
    let good = |s: &Said| {
        let (at, steps, keys) = apart(&landed, s, k);
        let taken = s.counts == [STEPS as u64, STEPS as u64 - 1, 0, 0];
        (at.iter().all(|n| n[0] > 0 && n[1] == 0) && steps == 0 && keys == 0 && taken, at, steps, keys)
    };
    let line = |what: &str, s: &Said, seen: Option<()>| {
        let (ok, at, steps, keys) = good(s);
        let of = at.iter().map(|n| format!("{} of {}", n[1], n[0])).collect::<Vec<_>>().join(", ");
        // (a planted fault is to fail by the very same measure)
        let pass = ok == seen.is_none();
        println!(
            "{} {case}: {what}: {of} guesses others than after a step that was read, at the first place and at each later one; {steps} steps of other tokens, {keys} positions of other keys; behind {} steps, \
             taken after {}, read again after {}, {} slots given on before they had run",
            if pass { "PASS" } else { "FAIL" },
            s.counts[0],
            s.counts[1],
            s.counts[2],
            s.counts[3]
        );
        !pass as usize
    };
    let every = landed.kept.iter().all(|&n| n > 0) && landed.counts == [0; 4];
    println!(
        "{} {case}: steps that kept none, one and more of a sequence's guesses: {:?}, all of them read first",
        if every { "PASS" } else { "FAIL" },
        landed.kept
    );
    fails += !every as usize;
    let behind = run(e, &texts, k, true, None)?;
    fails += line("a draft head's passes queued behind the step", &behind, None);
    fails += noise_changes_nothing(case, e, &texts, k, &landed, false)? + noise_changes_nothing(case, e, &texts, k, &landed, true)?;
    fails += served_as_landed(case, e, k, routers)? + drawn_behind(case, e, k)?;
    let blocks = e.blocks_a_pass().is_some();
    let astray = if blocks { "planted: a block that begins with a wrong token" } else { "planted: a state taken one row further on" };
    let faults = [
        ("planted: every guess taken for one that was kept", Plant::Kept),
        (astray, Plant::Astray),
        ("planted: a slot's guesses of the step before", Plant::Stale),
        ("planted: slots given on while the passes run that write their blocks", Plant::Early),
    ];
    for (what, plant) in faults.into_iter().chain(blocks.then_some(("planted: the keys of the rows that were not kept read, not written over", Plant::Unkept)))
    {
        fails += line(what, &run(e, &texts, k, true, Some(plant))?, Some(()));
    }
    Ok(fails)
}

/// `guesses::checked_beside_a_head` of the engine that queues the head's passes behind the steps, whose guesses the host sees only once the next step has their checks: each of them is checked by its own list there
/// as well, and not by the one beside it. How many failed; one more where no pass was queued so.
fn drawn_behind(case: &str, e: &mut Dyn, k: usize) -> Result<usize> {
    let vocab = e.desc().vocab;
    let like = crate::sched::Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: 40,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let prompts: Vec<Vec<u32>> = (0..SEQS).map(|u| prompt_of(u, vocab)).collect();
    // (the room that counts them may be made anew on the way: they are other numbers after it, and none is no steps)
    let from = e.behind_counts()[0];
    let fails = super::guesses::checked_beside_a_head(&format!("{case}, queued behind the steps"), e, SEQS, &prompts, k, &like, [false; 2])?;
    let queued = e.behind_counts()[0];
    let ok = queued > 0 && queued != from;
    if !ok {
        println!("FAIL {case}: no pass was queued behind the steps of the requests that draw");
    }
    Ok(fails + !ok as usize)
}

/// The kernel that finds the last row each sequence keeps, against the host's rule, over steps of up to 64 sequences of one to nine rows whose tokens are of three, so that rows are kept often.
fn kept_rows_as_by_the_host(case: &str, e: &Dyn) -> Result<usize> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut draw = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let (mut apart, mut rows_in_all, cases) = (0, 0, 60);
    for _ in 0..cases {
        let rows: Vec<usize> = (0..1 + draw(64)).map(|_| 1 + draw(9) as usize).collect();
        let n: usize = rows.iter().sum();
        let mut some = |n: usize| (0..n).map(|_| draw(3) as u32).collect::<Vec<u32>>();
        let (given, chosen) = (some(n), some(n));
        apart += e.kept_rows_apart(&rows, &given, &chosen)?;
        rows_in_all += n;
    }
    println!(
        "{} {case}: the last row kept of each sequence of {cases} steps, {rows_in_all} rows, found on the GPU: {apart} values others than the host's",
        if apart == 0 { "PASS" } else { "FAIL" }
    );
    Ok((apart > 0) as usize)
}

/// What a run of requests through the scheduler says: each reply with its end, the head's guesses after each text, in the order they were made, the rounds, guesses and guesses kept, and what the steps
/// with passes behind them were (`Dyn::behind_counts`).
#[derive(Default)]
struct Served {
    replies: Vec<(Vec<u32>, String)>,
    /// Every token chosen with its score, by sequence (`Sched::chosen`), and every step's rows (`Sched::steps`): sequence `u + 1` is request `u`.
    chosen: Vec<(u64, u32, f32)>,
    steps: Vec<StepMade>,
    /// The row of scores each token was chosen from, with the routers' choices of its sequence up to there, by sequence (`Ask::rows`).
    rows: Vec<(u64, Vec<f32>, Option<Hist>)>,
    guessed: Vec<(Vec<u32>, Vec<u32>)>,
    drafts: [u64; 3],
    lost: u64,
    counts: [u64; 4],
}

impl Served {
    /// The place of the step that chose token `at` of request `u`'s reply, and which of the sequence's rows it was.
    fn made_in(&self, u: usize, at: usize, vocab: usize) -> Option<(usize, String)> {
        let (id, pos) = (u as u64 + 1, prompt_of(u, vocab).len() + at - 1);
        // (the last step with that row: one it was guessed in and not kept is run again)
        self.steps.iter().enumerate().rev().find_map(|(i, s)| {
            let row = s.rows.iter().zip(&s.guesses).find(|((i, p), &g)| *i == id && (*p..=*p + g).contains(&pos)).map(|((_, p), _)| pos - p);
            let ends = s.jobs.iter().any(|j| j.0 == id && j.3 && j.1 + j.2 == pos + 1);
            row.map(|g| if g == 0 { "its own row".to_string() } else { format!("the row of guess {g}, kept") })
                .or(ends.then(|| "its prompt's last row".into()))
                .map(|w| (i, w))
        })
    }

    /// That step in words: its rows in all, whose they are, and which of them it was.
    fn step_of(&self, u: usize, at: usize, vocab: usize) -> String {
        let Some((s, which)) = self.made_in(u, at, vocab).map(|(i, w)| (&self.steps[i], w)) else { return "a step that was not recorded".into() };
        let (own, guessed, prompts) = (s.rows.len(), s.guesses.iter().sum::<usize>(), s.jobs.iter().map(|j| j.2).sum::<usize>());
        format!("{which} in a pass of {} rows ({own} sequences', {guessed} guessed, {prompts} of prompts)", rows_of(s))
    }

    /// The pass of each position of request `u`, from its prompt's first token to the one its reply's token `at` was chosen after: the last with that row, for one it was guessed in and not kept is run again.
    fn passes(&self, u: usize, at: usize, vocab: usize) -> Vec<Option<&StepMade>> {
        let id = u as u64 + 1;
        let has = |s: &StepMade, pos: usize| {
            s.rows.iter().zip(&s.guesses).any(|((i, p), &g)| *i == id && (*p..=*p + g).contains(&pos))
                || s.jobs.iter().any(|j| j.0 == id && (j.1..j.1 + j.2).contains(&pos))
        };
        (0..prompt_of(u, vocab).len() + at).map(|pos| self.steps.iter().rev().find(|s| has(s, pos))).collect()
    }
}

/// A pass's rows: the sequences', those of their guesses and the prompts'.
pub(super) fn rows_of(s: &StepMade) -> usize {
    s.rows.len() + s.guesses.iter().sum::<usize>() + s.jobs.iter().map(|j| j.2).sum::<usize>()
}

/// Whether a row has the same bits in two passes: they are the same pass; or all their rows decode, and both have at most `own` or both more and at most `most`, and where a row alone has its own bits (`alone`), both one or
/// neither (`few_rows`). In a prompt's pass a row's last bits depend
/// on its place, which one guess more moves.
fn same_bits(a: &StepMade, b: &StepMade, (own, most, alone): (usize, usize, bool)) -> bool {
    let side = |s: &StepMade| (s.jobs.is_empty() && rows_of(s) <= most).then_some((rows_of(s) <= own, alone && rows_of(s) == 1));
    a == b || side(a).is_some() && side(a) == side(b)
}

/// The rows of a pass up to which a row has the bits of its own pass, and up to which it has one set of bits past them, as the engine says it: beside experts only the first, where it holds that at all;
/// and whether a row alone has other bits than those (`Dyn::alone_apart`).
fn few_rows(e: &Dyn) -> Result<(usize, usize, bool)> {
    Ok(match (e.has_experts(), e.rows_exact()) {
        (false, _) => (e.exact_rows_most(), e.same_rows_most(), false),
        (true, true) => (crate::dynamic::EXACT_ROWS, crate::dynamic::EXACT_ROWS, e.alone_apart()?),
        (true, false) => (0, 0, false),
    })
}

/// What is said of a reply where it parts from the one it is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parted {
    /// Its word is behind the other one by `CLEAR_LEAD` at most, in the row of the reply it is held to: a pass of other rows rounds a row otherwise.
    Near,
    /// It is behind by more, and before that place the two runs took a near tie of a router or an indexer differently, by the limits of every check of rows beside others (`Judge`): from there on they compute with other
    /// experts or pools. It is counted, not failed.
    Tie,
    /// It is behind by more, and nothing shows why.
    Wrong,
}

/// How the requests of `served` are asked.
#[derive(Clone, Copy)]
struct Ask<'a> {
    /// The head's passes queued behind the steps, or after each step was read.
    behind: bool,
    /// The texts guessed from in the head's place while a reply goes on as they do (`Sched::knowing`), and the bits turned over in every such guess (`Sched::knowing_wrong`; 0: one in five is wrong).
    known: &'a [Vec<u32>],
    wrong: u32,
    /// No guess at all (`Params::no_draft`).
    plain: bool,
    /// One request after the other, none given up on: a step has one sequence's rows.
    alone: bool,
    /// The rows of scores recorded, with the routers' choices (each step is then read before the next is launched).
    rows: bool,
}

/// Nine requests for a server of four sequences, greedy ones and ones that draw their tokens, of one to forty tokens, so that replies end within a step's guesses and others take their slots; two of them
/// are given up on by who asked, in the middle of their replies.
fn served(e: &mut Dyn, k: usize, ask: Ask) -> Result<Served> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Reply, Sched, Submit};
    use std::sync::atomic::{AtomicBool, Ordering};
    let vocab = e.desc().vocab;
    let was = e.behind_steps(ask.behind);
    let from = e.behind_counts();
    let mut out = {
        let Some((slots, step)) = e.as_step(SEQS)? else { return err("no scheduler's step") };
        let mut s = Sched::new(step, slots).keeping(false).recording(true).recording_rows(ask.rows);
        s.steps = Some(Vec::new());
        s.heads_most(Some(k));
        match ask.wrong {
            0 => s.knowing(ask.known.to_vec()),
            wrong => s.knowing_wrong(ask.known.to_vec(), wrong),
        }
        let mut asked = Vec::new();
        for (u, max_new) in ASKED.into_iter().enumerate() {
            let (tx, rx) = std::sync::mpsc::channel();
            let abort = std::sync::Arc::new(AtomicBool::new(false));
            let params = crate::sampler::Params { temperature: draws(u) as u32 as f32, seed: 1 + u as u64, no_draft: ask.plain, ..Default::default() };
            s.submit(Submit {
                prompt: prompt_of(u, vocab),
                reply: Reply { params, max_new, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 },
                out: tx,
                abort: abort.clone(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            asked.push((rx, abort));
            while ask.alone && !s.idle() {
                s.tick()?;
            }
        }
        let mut ticks = 0;
        while !s.idle() {
            s.tick()?;
            ticks += 1;
            // (the first and the fourth, once their replies are under way)
            for (at, u) in [(5, 0), (9, 3)] {
                if ticks == at {
                    asked[u].1.store(true, Ordering::Relaxed);
                }
            }
        }
        let mut replies = Vec::new();
        for (rx, _) in asked {
            let mut said = Vec::new();
            let end = loop {
                match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => said.push(t),
                    Ev::End(f) => break format!("{f:?}"),
                    _ => {}
                }
            };
            replies.push((said, end));
        }
        let (chosen, steps) = (s.chosen.take().unwrap_or_default(), s.steps.take().unwrap_or_default());
        let rows = s.rows.take().unwrap_or_default();
        Served {
            replies,
            chosen,
            steps,
            rows,
            guessed: s.guessed.take().unwrap_or_default(),
            drafts: s.stats.drafts,
            lost: s.stats.follow_lost,
            counts: [0; 4],
        }
    };
    if ask.rows {
        // (what was kept of it is in the rows)
        e.trace_row_routes(false);
    }
    out.counts = std::array::from_fn(|i| e.behind_counts()[i] - from[i]);
    e.behind_steps(was);
    Ok(out)
}

/// The requests of `served` with the head's passes queued behind their steps and with each step read first: the same replies, the same guesses after every text, and as many of them kept. How many failed.
///
/// Then once more with the guesses that ride in the steps taken from those replies, some of them another token (`Sched::knowing`): a random head's guesses are seldom kept, and what a step keeps is what
/// its passes behind it go on from. Some have to be kept there and some refused.
fn served_as_landed(case: &str, e: &mut Dyn, k: usize, routers: Option<&Routers>) -> Result<usize> {
    let vocab = e.desc().vocab;
    let (said, fails) = served_both_ways(case, e, k, &[])?;
    let known: Vec<Vec<u32>> = said.replies.iter().enumerate().map(|(u, r)| [prompt_of(u, vocab), r.0.clone()].concat()).collect();
    let (again, more) = served_both_ways(&format!("{case}, guesses that are often kept"), e, k, &known)?;
    let (made, kept) = (again.drafts[1], again.drafts[2]);
    let some = kept > 0 && kept < made;
    println!("{} {case}: guesses that are often kept: {kept} of {made} kept", if some { "PASS" } else { "FAIL" });
    more_of(case, e, k, routers, &known, &said, &again).map(|n| fails + more + !some as usize + n)
}

/// Why a reply with guesses is another than without: the same requests with no guess, one after the other with and without guesses, and with every guess wrong. Each reply of a request that takes the best
/// word is held to its own alone with no guess, and what parts is judged (`parted`), a near tie of a router or an indexer allowed: a sequence's rows are rounded otherwise beside others.
///
/// Where a run kept no guess, its steps have the same sequences at the same tokens as the run at once with none, and a reply is held to that one too: with no near tie allowed where every pass of it gives its
/// row the same bits in both runs (`same_bits`), and else as above, counted by itself. (Where guesses are kept, sequences go forward at other speeds and a step has other sequences beside this one.)
///
/// Of each reply let through for a near tie, the same one with a wrong word at that place has to fail. A reply that is drawn has no best word to be near to: it is held by `refused_rows_touch_nothing` alone.
fn more_of(case: &str, e: &mut Dyn, k: usize, routers: Option<&Routers>, known: &[Vec<u32>], said: &Served, again: &Served) -> Result<usize> {
    use crate::conv::Gen;
    let vocab = e.desc().vocab;
    let ask = Ask { behind: false, known, wrong: 0, plain: false, alone: false, rows: false };
    let own = served(e, k, Ask { plain: true, alone: true, ..ask })?;
    let together = Ask { plain: true, ..ask };
    let company = served(e, k, together)?;
    let runs = [
        ("at once, no guess", together),
        ("alone, guesses often kept", Ask { alone: true, ..ask }),
        ("at once, the head's own guesses", Ask { known: &[], ..ask }),
        ("at once, guesses often kept", ask),
        ("at once, every guess wrong", Ask { wrong: 1, ..ask }),
    ];
    // (the same requests once more, each token's row of scores kept: made where a reply parts)
    let (mut own_rows, mut company_rows): (Option<Served>, Option<Served>) = (None, None);
    let few = few_rows(e)?;
    let mut fails = 0;
    for (how, asked) in runs {
        let made;
        let run = match how {
            "at once, no guess" => &company,
            "at once, the head's own guesses" => said,
            "at once, guesses often kept" => again,
            _ => {
                made = served(e, k, asked)?;
                &made
            }
        };
        let mut run_rows: Option<Served> = None;
        let greedy = || (0..ASKED.len()).filter(|&u| !draws(u));
        let beside = !asked.plain && !asked.alone && run.drafts[1] > 0 && run.drafts[2] == 0;
        for (what, held, kept, plain) in [
            ("their own alone with no guess", &own, &mut own_rows, Ask { plain: true, alone: true, ..ask }),
            ("those at once with none", &company, &mut company_rows, together),
        ]
        .into_iter()
        .take(1 + beside as usize)
        {
            let by_company = std::ptr::eq(held, &company);
            // (replies judged, that part, let through for a near tie, wrong: [with none allowed, with one allowed])
            let mut count = [[0usize; 4]; 2];
            for u in greedy() {
                // (a request given up on ends where its server saw it)
                let n = run.replies[u].0.len().min(held.replies[u].0.len());
                let (got, want) = (&run.replies[u].0[..n], &held.replies[u].0[..n]);
                let at = want.iter().zip(got).take_while(|(a, b)| a == b).count();
                let ends = at.min(n.saturating_sub(1));
                let strict = by_company && {
                    let (a, b) = (held.passes(u, ends, vocab), run.passes(u, ends, vocab));
                    a.iter().zip(&b).all(|x| matches!(x, (Some(a), Some(b)) if same_bits(a, b, few)))
                };
                let c = &mut count[!strict as usize];
                c[0] += 1;
                if at == n {
                    continue;
                }
                c[1] += 1;
                println!(
                    "OTHER {case}: request {u}, {how}, held to {what}: from token {at} of {n}: word {}, there {}; chosen from {}; there from {}",
                    got[at],
                    want[at],
                    run.step_of(u, at, vocab),
                    held.step_of(u, at, vocab)
                );
                if kept.is_none() {
                    *kept = Some(served(e, k, Ask { rows: true, ..plain })?);
                }
                if run_rows.is_none() {
                    run_rows = Some(served(e, k, Ask { rows: true, ..asked })?);
                }
                let (Some(there), Some(here)) = (&*kept, &run_rows) else { return err("the runs with their rows kept") };
                let (is, words) = parted(u, at, (want, there), (got, here), routers, !strict)?;
                println!("{words}");
                match is {
                    Parted::Near => {}
                    Parted::Tie => {
                        c[2] += 1;
                        // (the check's own: the word its row puts last, in the place of this one)
                        let mut wrong = got.to_vec();
                        wrong[at] = worst(here, u, at).unwrap_or(wrong[at]);
                        let seen = parted(u, at, (want, there), (&wrong, here), routers, true)?.0 == Parted::Wrong;
                        println!(
                            "{} {case}: request {u}, {how}: planted: a wrong word at token {at}, after that near tie: {}",
                            if seen { "PASS" } else { "FAIL" },
                            if seen { "seen" } else { "let by" }
                        );
                        fails += !seen as usize;
                    }
                    Parted::Wrong => {
                        c[3] += 1;
                        println!("FAIL {case}: request {u}, {how}: from token {at} it is not the reply it is held to, {what}, by more than a lead of {CLEAR_LEAD} and with no near tie {}", if strict { "allowed" } else { "to show for it" });
                    }
                }
            }
            let [s, l] = count;
            let wrong = s[3] + l[3];
            println!(
                "{} {case}: {how}: {} replies held to {what}, {} part from it: {} let through after a near tie of a router or an indexer, {wrong} by more than a lead of {CLEAR_LEAD} with none{}; guesses made and kept {:?}",
                if wrong == 0 { "PASS" } else { "FAIL" },
                s[0] + l[0],
                s[1] + l[1],
                l[2],
                if by_company { format!(" ({} of the replies in passes that give a row the same bits, where no near tie is allowed: {} part)", s[0], s[1]) } else { String::new() },
                &run.drafts[1..]
            );
            fails += wrong;
        }
    }
    // (what follows runs on several sequences again)
    if e.as_step(SEQS)?.is_none() {
        return err("no scheduler's step");
    }
    for behind in [false, true] {
        fails += refused_rows_touch_nothing(case, e, k, known, behind)?;
    }
    Ok(fails)
}

/// The row of scores that token `at` of request `u`'s reply was chosen from, with the choices of its sequence up to there.
fn row_of(s: &Served, u: usize, at: usize) -> Option<&(u64, Vec<f32>, Option<Hist>)> {
    s.rows.iter().filter(|r| r.0 == u as u64 + 1).nth(at)
}

/// The word that row puts last.
fn worst(s: &Served, u: usize, at: usize) -> Option<u32> {
    let row = &row_of(s, u, at)?.1;
    (0..row.len()).min_by(|&a, &b| row[a].total_cmp(&row[b])).map(|t| t as u32)
}

/// What is said of request `u`'s reply `got`, which parts at token `at` from `held`, the reply it is held to. `there` and `here` are the runs that made the two, once more with their rows kept: they give the scores of the
/// two words in both rows, and the first choice of experts or pools of the sequence up to there that is another in the two runs, with how near it was. Let through for a near tie (`ties`) is only a reply that parts there
/// in the run made again as well, with the word that is the best one of its own row.
fn parted(
    u: usize,
    at: usize,
    (held, there): (&[u32], &Served),
    (got, here): (&[u32], &Served),
    routers: Option<&Routers>,
    ties: bool,
) -> Result<(Parted, String)> {
    let again = |s: &Served, said: &[u32]| s.replies[u].0.get(..=at).is_some_and(|r| Some(r) == said.get(..=at));
    let (Some(&own), Some(&word)) = (held.get(at), got.get(at)) else {
        return Ok((Parted::Wrong, format!("    one of the two replies ends before token {at}")));
    };
    let Some((_, a, choices)) = row_of(there, u, at).filter(|_| again(there, held)) else {
        return Ok((Parted::Wrong, "    the reply it is held to is another one when it is made again with its rows kept: no row to read".into()));
    };
    let lead = |row: &[f32]| row[own as usize] - row[word as usize];
    let words = |row: &[f32]| format!("word {own} at {:.5}, word {word} at {:.5}, a lead of {:.5}", row[own as usize], row[word as usize], lead(row));
    let mut said = format!("    the row it is held to: {}", words(a));
    let mut tie = false;
    match row_of(here, u, at).filter(|_| again(here, got)) {
        None => said += "\n    its own run made again with its rows kept does not part there as it did: no other row to read",
        Some((_, b, others)) => {
            let j = Judge::of(&[Judged { alone: a, beside: b, choices: (choices.clone(), others.clone()) }], routers)?;
            let best = b.iter().all(|&x| x <= b[word as usize]);
            tie = best && j.reported == 1 && j.failed == 0;
            said += &format!(
                "; the row it was chosen from: {}{}\n    {}; {}",
                words(b),
                if best { "" } else { ", NOT the best word of that row" },
                j.all.words(false),
                j.words()
            );
            for n in &j.notes {
                said += &format!("\n      {n}");
            }
        }
    }
    let is = if lead(a) <= CLEAR_LEAD {
        Parted::Near
    } else if ties && tie {
        Parted::Tie
    } else {
        Parted::Wrong
    };
    Ok((is, said))
}

/// Whether a guess that is not kept leaves the replies as they are. Every guess is wrong, in one run by other tokens than in the other: the steps have the same rows, so the same kernels round every row
/// alike, and only what stands in the refused rows is another. Every token chosen is to have the same score then, to the bit, in the rows beside them and in the steps after them, on every model: an
/// expert's sum for a row is that row's own, whatever other rows its group holds. One run is made twice, the control. Then once more with a planted fault, a sequence of a model with recurrent states that
/// goes on from a guess it did not keep, which the same measure has to see. A sequence on the wrong states may keep a guess by chance, in one run alone: the rows are others from the next step on, and only
/// what was chosen before them is held together. Without the fault no step may have other rows.
fn refused_rows_touch_nothing(case: &str, e: &mut Dyn, k: usize, known: &[Vec<u32>], behind: bool) -> Result<usize> {
    if !e.desc().vocab.is_multiple_of(4) {
        return err(format!("{case}: a token with its lowest bits turned over may be none of {}", e.desc().vocab));
    }
    let run = |e: &mut Dyn, wrong| served(e, k, Ask { behind, known, wrong, plain: false, alone: false, rows: false });
    let how = if behind { "the head's passes queued behind the steps" } else { "the head's passes after each step was read" };
    let vocab = e.desc().vocab;
    // (every score with its token, by request and place in the reply, and the step that chose it)
    let scores = |s: &Served| -> Result<BTreeMap<(usize, usize), (u32, f32, usize)>> {
        let (mut all, mut next) = (BTreeMap::new(), BTreeMap::new());
        for &(id, tok, score) in &s.chosen {
            let u = id as usize - 1;
            let at: &mut usize = next.entry(u).or_default();
            let Some((step, _)) = s.made_in(u, *at, vocab) else {
                return err(format!("{case}: token {at} of request {u} was chosen in no step that was recorded"));
            };
            all.insert((u, *at), (tok, score, step));
            *at += 1;
        }
        Ok(all)
    };
    // (the steps before the first of other rows; the scores chosen in them, how many of them are others, and the first of those with the furthest two are apart)
    let apart = |a: &Served, b: &Served| -> Result<(usize, usize, usize, String)> {
        let alike = a.steps.iter().zip(&b.steps).take_while(|(x, y)| x == y).count();
        let (x, y) = (scores(a)?, scores(b)?);
        let held: Vec<_> = x.iter().filter(|(_, v)| v.2 < alike).map(|(at, v)| (at, v, y.get(at))).collect();
        let others: Vec<_> = held.iter().filter(|(_, v, w)| w.is_none_or(|w| (v.0, v.1.to_bits()) != (w.0, w.1.to_bits()))).collect();
        let most = others.iter().filter_map(|(_, v, w)| w.map(|w| (v.1 - w.1).abs())).fold(0f32, f32::max);
        let first = others.first().map_or(String::new(), |((u, at), v, w)| {
            let there = w.map_or("none".to_string(), |w| format!("word {} at {}", w.0, w.1));
            format!(", the first of request {u} at token {at}: word {} at {}, {there}", v.0, v.1)
        });
        Ok((alike, held.len(), others.len(), format!("by {most} at the most{first}")))
    };
    let mut fails = 0;
    for planted in [false, true] {
        if planted && !e.plant_refused(true) {
            println!("COUNTED {case}: it has no recurrent states, so no sequence can be made to go on from a refused guess's ({how})");
            break;
        }
        let made: Result<Vec<Served>> = [1, 1, 2].into_iter().map(|wrong| run(e, wrong)).collect();
        if planted {
            e.plant_refused(false);
        }
        let made = made?;
        let [one, twice, other] = &made[..] else { return err("three runs") };
        let (control, (alike, held, others, by)) = (apart(one, twice)?, apart(one, other)?);
        // (a run that is not its own again, no guess, or no step of the same rows: nothing is judged; and without the fault every step has the same rows and every score is held)
        let again = one.steps == twice.steps && one.chosen.len() == twice.chosen.len() && control.2 == 0;
        let whole = one.steps == other.steps && one.chosen.len() == other.chosen.len() && held == one.chosen.len();
        let good = again && one.drafts[1] > 0 && held > 0 && if planted { others > 0 } else { whole && others == 0 };
        println!(
            "{} {case}: {}every guess wrong, by other tokens in each of two runs ({how}): {others} of {held} scores of chosen tokens others, {by}; {} guesses, {} and {} kept; {alike} of {} steps before \
             one of other rows, which hold {held} of {} scores; the same run twice: {} others",
            if good { "PASS" } else { "FAIL" },
            if planted { "planted, going on from a refused guess: " } else { "" },
            one.drafts[1],
            one.drafts[2],
            other.drafts[2],
            one.steps.len(),
            one.chosen.len(),
            control.2
        );
        fails += !good as usize;
    }
    Ok(fails)
}

/// The tokens each request of `served` asks for.
const ASKED: [usize; 9] = [24, 6, 40, 17, 25, 1, 33, 12, 20];

/// Whether request `u` of `served` draws its tokens.
fn draws(u: usize) -> bool {
    u % 3 == 2
}

/// The prompt of request `u` of `served`.
fn prompt_of(u: usize, vocab: usize) -> Vec<u32> {
    (0..11 + 5 * u).map(|i| ((i * 7919 + u * 15_485_863) % (vocab - 3) + 3) as u32).collect()
}

/// `served_as_landed` with the guesses of `known`: what was served with each step read first, and how many failed.
fn served_both_ways(case: &str, e: &mut Dyn, k: usize, known: &[Vec<u32>]) -> Result<(Served, usize)> {
    let way = |behind| Ask { behind, known, wrong: 0, plain: false, alone: false, rows: false };
    let (landed, behind) = (served(e, k, way(false))?, served(e, k, way(true))?);
    // (each text the head guessed after, and the place of the first guess that is another)
    let others = landed.guessed.iter().zip(&behind.guessed).filter(|(a, b)| a != b).count() + landed.guessed.len().abs_diff(behind.guessed.len());
    let replies = landed.replies.iter().zip(&behind.replies).filter(|(a, b)| a != b).count();
    let ends = landed.replies.iter().filter(|r| r.1.contains("Length")).count();
    let good = others == 0
        && replies == 0
        && landed.drafts == behind.drafts
        && (landed.lost, behind.lost) == (0, 0)
        && landed.counts == [0; 4]
        && behind.counts[0] > 0
        && behind.counts[1..] == [behind.counts[0], 0, 0]
        && landed.drafts[1] > 0
        && ends < landed.replies.len();
    println!(
        "{} {case}: {} requests for {SEQS} places, {} given up on: the head's guesses after {} texts, {others} of them others with its passes queued behind the steps, {replies} replies others; guesses made \
         and kept {:?} and {:?}; behind {} steps, taken after {}, read again after {}, {} slots given on before they had run",
        if good { "PASS" } else { "FAIL" },
        landed.replies.len(),
        landed.replies.len() - ends,
        landed.guessed.len(),
        &landed.drafts[1..],
        &behind.drafts[1..],
        behind.counts[0],
        behind.counts[1],
        behind.counts[2],
        behind.counts[3]
    );
    Ok((landed, !good as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind};

    /// A run of request 0 that said `words`, its token 1 chosen from `row` after a pick of the pool `pool` from `scores` at the position before.
    fn run(words: &[u32], row: &[f32], pool: i64, scores: &[f32]) -> Served {
        let pick = std::rc::Rc::new(Choice { layer: 3, kind: ChoiceKind::Pick, chosen: vec![pool], from: ChoiceFrom::Scores(scores.to_vec()) });
        let rows = vec![(1, vec![0.0; row.len()], None), (2, vec![9.0; row.len()], None), (1, row.to_vec(), Some(vec![vec![pick]]))];
        Served { replies: vec![(words.to_vec(), String::new())], rows, ..Default::default() }
    }

    const NEAR: [f32; 3] = [1.0, 0.999, 0.2];
    const FAR: [f32; 3] = [1.0, 0.9, 0.2];

    /// The reply alone says word 0 by a lead of 0.19; beside others the pool next to it was picked, and word 1 is the best.
    fn runs(scores: &[f32]) -> (Served, Served) {
        (run(&[7, 0, 5], &[3.30, 3.11, 1.0, -2.0], 0, scores), run(&[7, 1, 6], &[2.96, 3.27, 1.0, -2.0], 1, scores))
    }

    fn says(alone: &Served, got: &[u32], beside: &Served, ties: bool) -> Parted {
        parted(0, 1, (&alone.replies[0].0, alone), (got, beside), None, ties).unwrap().0
    }

    #[test]
    fn a_reply_that_parts_past_the_limit_is_let_through_for_a_near_tie_alone() {
        let (alone, beside) = runs(&NEAR);
        assert_eq!(says(&alone, &[7, 1, 6], &beside, true), Parted::Tie);
        assert_eq!(says(&alone, &[7, 1, 6], &beside, false), Parted::Wrong, "where none is allowed");
        // (another choice that was no near tie, and none that is another)
        let (alone, beside) = runs(&FAR);
        assert_eq!(says(&alone, &[7, 1, 6], &beside, true), Parted::Wrong);
        let (alone, _) = runs(&NEAR);
        assert_eq!(says(&alone, &[7, 1, 6], &run(&[7, 1, 6], &[2.96, 3.27, 1.0, -2.0], 0, &NEAR), true), Parted::Wrong);
        // (within the limit nothing has to be shown)
        let close = run(&[7, 0, 5], &[3.30, 3.25, 1.0, -2.0], 0, &FAR);
        assert_eq!(says(&close, &[7, 1, 6], &beside, false), Parted::Near);
    }

    #[test]
    fn a_wrong_word_fails_after_a_near_tie_too() {
        let (alone, beside) = runs(&NEAR);
        assert_eq!(worst(&beside, 0, 1), Some(3));
        for word in [2, 3] {
            // (said by the one run and not when it is made again; and by both, where the row they chose from has a better word)
            assert_eq!(says(&alone, &[7, word, 6], &beside, true), Parted::Wrong);
            let both = run(&[7, word, 6], &[2.96, 3.27, 1.0, -2.0], 1, &NEAR);
            assert_eq!(says(&alone, &[7, word, 6], &both, true), Parted::Wrong);
        }
        // (a reply that ends there, and one held to a run that says something else when it is made again)
        assert_eq!(says(&alone, &[7], &beside, true), Parted::Wrong);
        assert_eq!(parted(0, 1, (&[7, 2, 5], &alone), (&[7, 1, 6], &beside), None, true).unwrap().0, Parted::Wrong);
    }

    #[test]
    fn a_row_has_the_same_bits_on_one_side_of_the_few_rows() {
        let pass = |rows: usize, guesses: usize, prompt: usize| StepMade {
            rows: (0..rows).map(|i| (i as u64 + 1, 40)).collect(),
            guesses: vec![guesses; rows],
            jobs: if prompt > 0 { vec![(9, 0, prompt, true)] } else { Vec::new() },
        };
        let same = |a, b| same_bits(&a, &b, (16, 64, false));
        assert!(same(pass(4, 0, 0), pass(4, 3, 0)), "4 and 16 rows");
        assert!(!same(pass(8, 0, 0), pass(8, 3, 0)), "8 and 32");
        assert!(same(pass(20, 0, 0), pass(20, 2, 0)), "20 and 60");
        assert!(!same(pass(20, 0, 0), pass(20, 3, 0)), "20 and 80");
        // (beside a prompt a row's place counts: only the same pass has the same bits)
        assert!(same(pass(3, 0, 46), pass(3, 0, 46)) && !same(pass(3, 0, 5), pass(3, 1, 5)));
        assert!(!same_bits(&pass(1, 0, 0), &pass(1, 1, 0), (0, 0, false)), "where the engine says it of no pass");
        // (where a row alone has other bits than one beside others: 1 and 4 rows part, 2 and 16 do not, and one pass of a row is another's)
        let apart = |a, b| same_bits(&a, &b, (16, 16, true));
        assert!(same(pass(1, 0, 0), pass(1, 3, 0)) && !apart(pass(1, 0, 0), pass(1, 3, 0)));
        assert!(apart(pass(2, 0, 0), pass(4, 3, 0)) && apart(pass(1, 0, 0), pass(1, 0, 0)) && !apart(pass(4, 0, 0), pass(5, 3, 0)));
    }
}
