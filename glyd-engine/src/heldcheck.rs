//! `heldcheck CASE [--level L] [--exact]`: recurrent states written now and then, the rows since run again from their notes (src/dynamic/held_rows.rs), through the scheduler, on the case's random
//! model (qwen35, qwen35moe, qwen4x: its n-gram table on the GPU or the host by GLYD_TABLES). Against a second engine whose states are written at every step (a development build's GLYD_ENGINE_HELD=0), tokens and the logits they were chosen at, bit for bit:
//!   - replies of mixed lengths at 1, 2, 4, 8 and 16 users, launched ahead and not, twice as many requests as users and one more (each slot is used again after a sequence that ended with rows
//!     held);
//!   - the same at 16 users in the bytes of a plan: every sequence's whole context alone, where the states are written at every step, and with the notes' room beside it, where they are not;
//!   - the same with every sequence sent back in the middle and run again from its tokens, and on pools too small for all of them, those sent back swapped to the host;
//!   - a conversation's next turn after a reply that a stop token ended, and after one whose client went (as at a stop string), each with a step on its way past the reply's end: the turn goes on
//!     from the reply's end, however many rows are held there, and its reply is the one the same steps give on the second engine, with all that ran in them; where a row's bits do not turn on that (no experts, or
//!     exact replies), the one the same passes give by hand as well;
//!   - a request that begins as a running one does, from the states kept at a boundary that the running one's reply reached by a step;
//!   - replies whose tokens are guessed ahead in their steps, one guess in five another token, so that a step's guesses are kept, refused and refused in part, and a sequence goes from steps with
//!     guesses to steps without and back while it holds rows: against an engine that has a place for the states after each guess, by the same steps; with the sequences sent back in the middle too,
//!     run again and swapped to the host; and, where a row's bits do not turn on the rows beside it, against the replies without guesses, launched ahead between the steps with some. Where guesses ride
//!     only beside held rows (`dynamic::held_alone`) there are no such places, and the replies without guesses are the reference of all of these. An engine that guesses for a reply alone runs no guess
//!     in its steps and holds rows, and one of exact replies takes no guesses at all.
//!
//! The first two are run once more on an engine that leaves out the oldest held row (GLYD_ENGINE_HELD=drop), and those with guesses on one that leaves the row of a refused guess among the held ones
//! (GLYD_ENGINE_HELD=refused), and on one for each kind of state that is a sequence's last inputs, which leaves the refused guess's input there in the place of the last kept one's
//! (GLYD_ENGINE_HELD=input:STATE): planted mistakes, which have to differ. Every line says what it tried (rows run again, states written, sequences swapped, prompt tokens found, guesses refused), and
//! fails where that is nothing. `--plant drop`: every line on that engine; `--plant refused`: those with guesses on that one; `--plant wide`: the last without guesses with two prompts in one pass of
//! more rows than have the bits of their own. All of them are to fail. `--exact`: with exact replies on, which are not launched ahead nor guessed, and go on from a prompt's end (not a model
//! whose steps are then a pass a sequence: they hold no rows).
use crate::conv::Gen;
use crate::dynamic::{Dyn, HeldDone, EXACT_ROWS};
use crate::ffi::{err, Error, Result};
use crate::logits::{level_layout, random_dyn_at, room, user_prompt};
use crate::sched::{Ev, Finish, ModelStep, PrefillJob, Reply, Row, Sched, StepMade, Submit, SwapMode};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::Receiver;
use std::sync::Arc;

/// The most sequences of a step, and how far apart the boundaries are that the engines keep states at.
const USERS: usize = 16;
const EVERY: usize = 32;
/// The blocks of a group of pools too small for eight of the requests at once (a development build's GLYD_ENGINE_PAGES).
const SMALL: &str = "24";
/// The context of the engines in a plan's bytes: no more than the replies need, so that the notes would take more than their part of its room.
const CONTEXT: usize = 256;
/// The most conversations the next turns are asked of.
const TURNS: usize = 42;

/// When a request comes: in a round, or once an earlier one's reply has so many tokens.
#[derive(Clone, Copy)]
enum At {
    Round(usize),
    Made(usize, usize),
}

/// A request: its reply's length, its draws' seed (None: the likeliest tokens), a token that ends it, and the tokens after which its client goes.
struct Ask {
    prompt: Vec<u32>,
    max: usize,
    seed: Option<u64>,
    stop: Option<u32>,
    gone: Option<usize>,
    at: At,
}

impl Ask {
    fn new(prompt: Vec<u32>, max: usize, at: At) -> Ask {
        Ask { prompt, max, seed: None, stop: None, gone: None, at }
    }
}

/// A reply: its tokens, the logits each was chosen at, as bits, the prompt tokens it found in the cache, and the pieces the scheduler read the rest of its prompt in.
#[derive(Clone, Default, Debug)]
struct Got {
    tokens: Vec<u32>,
    logits: Vec<u32>,
    found: usize,
    cuts: Vec<usize>,
    /// The token recorded at each of its choices, those past its end too: a step launched ahead draws it there, and has run it. (Where the host draws, the record is the row's likeliest.)
    chose: Vec<u32>,
    /// Whether it ended otherwise than it was asked to: at its length, where a token was to end it.
    astray: bool,
    /// The most rows of a step that had one of its own: past `EXACT_ROWS` a row has not the bits of its own pass, and by hand is no answer.
    widest: usize,
    /// How many of its tokens came of guessing rounds of its own, as the last sequence that runs has them where a row alone carries no guess: those have no logits to compare.
    apart: usize,
}

impl Got {
    /// Its first `n` tokens, or all, with their logits.
    fn start(&self, n: usize) -> (&[u32], &[u32]) {
        (&self.tokens[..n.min(self.tokens.len())], &self.logits[..n.min(self.logits.len())])
    }
}

/// (the pieces are how a prompt was read, not what was replied)
impl PartialEq for Got {
    fn eq(&self, other: &Got) -> bool {
        (&self.tokens, &self.logits, self.found) == (&other.tokens, &other.logits, other.found)
    }
}

/// A request at work.
struct Live {
    out: Receiver<Ev>,
    abort: Arc<AtomicBool>,
    cached: Arc<AtomicU32>,
    got: Got,
    ended: Option<Finish>,
}

type Step<'a> = Sched<&'a mut dyn ModelStep>;

fn submit(s: &mut Step, a: &Ask) -> Live {
    let (tx, out) = std::sync::mpsc::channel();
    let (abort, cached) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)));
    let params = match a.seed {
        Some(seed) => crate::sampler::Params { temperature: 1.0, top_p: 1.0, seed, ..Default::default() },
        None => crate::sampler::Params { temperature: 0.0, ..Default::default() },
    };
    s.submit(Submit {
        prompt: a.prompt.clone(),
        reply: Reply { params, max_new: a.max, ignore_eos: true, logprobs: None, stop_ids: a.stop.into_iter().collect(), progress: false, adapter: 0 },
        out: tx,
        abort: abort.clone(),
        resumed: Default::default(),
        cached: cached.clone(),
        created: Default::default(),
        scope: 0,
        pin: 0,
        priority: 0,
        key: 0,
        images: Vec::new(),
    });
    Live { out, abort, cached, got: Got::default(), ended: None }
}

/// The requests run to their ends, each at its time, whatever else the scheduler runs beside them.
fn serve(s: &mut Step, asks: &[Ask]) -> Result<Vec<Got>> {
    if let Some(c) = s.chosen.as_mut() {
        c.clear();
        s.chosen_apart.clear();
    }
    let from = s.steps.get_or_insert_with(Vec::new).len();
    let mut live: Vec<Live> = Vec::new();
    let mut round = 0;
    loop {
        while let Some(a) = asks.get(live.len()) {
            let now = match a.at {
                At::Round(r) => round >= r,
                At::Made(i, n) => live.get(i).is_some_and(|l| l.got.tokens.len() >= n),
            };
            if !now {
                break;
            }
            live.push(submit(s, a));
        }
        if live.len() == asks.len() && live.iter().all(|l| l.ended.is_some()) {
            break;
        }
        s.tick()?;
        // (a client that goes after so many tokens goes in the round that made the last of them, however busy the computer is)
        s.delivered();
        round += 1;
        if round > 100_000 {
            return err("heldcheck: the requests do not end");
        }
        for (l, a) in live.iter_mut().zip(asks) {
            while let Ok(ev) = l.out.try_recv() {
                match ev {
                    Ev::Token(t) => l.got.tokens.push(t),
                    Ev::Lp(_) | Ev::Progress(_) => {}
                    Ev::End(Ok(f)) => l.ended = Some(f),
                    Ev::End(Err(e)) => return Err(e),
                }
            }
            if a.gone.is_some_and(|n| l.got.tokens.len() >= n) {
                l.abort.store(true, Relaxed);
            }
        }
    }
    for (l, a) in live.iter_mut().zip(asks) {
        l.got.found = l.cached.load(Relaxed) as usize;
        let want = if a.gone.is_some() { Finish::Stopped } else { a.stop.map_or(Finish::Length, |_| Finish::Stop) };
        l.got.astray = l.ended != Some(want);
    }
    // (a request's id rises with the submits; what else ran beside these was submitted before them, and comes first)
    let mut by: std::collections::BTreeMap<u64, (Vec<u32>, Vec<u32>)> = Default::default();
    for &(id, t, l) in s.chosen.iter().flatten() {
        let (tokens, bits) = by.entry(id).or_default();
        tokens.push(t);
        bits.push(l.to_bits());
    }
    let beside = by.len().saturating_sub(live.len());
    let steps = &s.steps.as_ref().expect("the steps are kept")[from..];
    for (l, (id, (chose, bits))) in live.iter_mut().zip(by.into_iter().skip(beside)) {
        l.got.chose = chose;
        l.got.logits = bits;
        l.got.logits.truncate(l.got.tokens.len());
        l.got.apart = s.chosen_apart.get(&id).copied().unwrap_or(0);
        l.got.cuts = steps.iter().flat_map(|m| &m.jobs).filter(|j| j.0 == id).map(|j| j.2).collect();
        let has = |m: &&StepMade| m.rows.iter().any(|r| r.0 == id) || m.jobs.iter().any(|j| j.0 == id);
        l.got.widest = steps.iter().filter(has).map(|m| m.rows.len() + m.jobs.iter().map(|j| j.2).sum::<usize>()).max().unwrap_or(0);
    }
    Ok(live.into_iter().map(|l| l.got).collect())
}

/// Every slot of `e` emptied: a scheduler that keeps finished sequences leaves them in their slots, and the next one takes its slots for empty.
fn emptied(e: &mut Dyn) -> Result<()> {
    step(e)?.release(&(0..USERS as i32).collect::<Vec<_>>())
}

/// The step of `e`'s sequences.
fn step(e: &mut Dyn) -> Result<&mut dyn ModelStep> {
    match e.as_step(USERS)? {
        Some((k, s)) if k >= USERS => Ok(s),
        Some((k, _)) => err(format!("heldcheck: a step of {k} sequences, {USERS} asked")),
        None => err("heldcheck: no scheduler's step"),
    }
}

/// The rows run again and the states written since `was`.
fn since(e: &Dyn, was: &HeldDone) -> (u64, u64) {
    let now = e.held_done();
    (now.again - was.again, now.wrote - was.wrote)
}

/// What a sequence sent back does.
#[derive(Clone, Copy, PartialEq)]
enum Back {
    No,
    /// Whether each copy back is waited for.
    Swapped(bool),
    Again,
}

/// What the replies are guessed from.
#[derive(Clone, Copy)]
enum Guessed<'a> {
    No,
    /// What they are known to be, one guess in five another token: some of them all along, the others for a while.
    From(&'a [Got]),
}

/// Replies of mixed lengths at `users` users; with the sequences swapped to the host.
fn replies(e: &mut Dyn, users: usize, ahead: bool, back: Back) -> Result<(Vec<Got>, u64)> {
    replies_of(e, users, false, ahead, back, Guessed::No).map(|(got, n, ..)| (got, n))
}

/// `replies`, their tokens guessed ahead; the rows that carried guesses, the tokens guessed and those kept; and the steps they took. `once`: no more requests than users and all of them at the start, their prompts together
/// no more than a pass reads, so that every prompt is read in the first step, before a token is guessed.
fn replies_of(e: &mut Dyn, users: usize, once: bool, ahead: bool, back: Back, from: Guessed) -> Result<(Vec<Got>, u64, [u64; 3], Vec<StepMade>)> {
    let vocab = e.desc().vocab as u32;
    let lens = [9usize, 70, 23, 130, 41, 17, 33, 64, 65, 12, 100];
    let pass = step(e)?.chunk();
    let len = |i: usize| if once { pass / users - i % 3 } else { lens[i % lens.len()] + i / lens.len() };
    // (prompts that fit one step together are so short that the small pools run out only under longer replies)
    let more = if once && matches!(back, Back::Swapped(_)) { 48 } else { 0 };
    let asks: Vec<Ask> = (0..if once { users } else { 2 * users + 1 })
        .map(|i| Ask::new(user_prompt(i, len(i), vocab), 24 + more + 5 * (i % 7), At::Round(if once { 0 } else { i })))
        .collect();
    let mut s = Sched::new(step(e)?, users).keeping(false).recording(true).overlapping(ahead);
    if let Guessed::From(known) = from {
        let part = |i: usize, k: &Got| k.tokens.len() * [4, 2, 3][i % 3] / 4;
        s.knowing(asks.iter().zip(known).enumerate().map(|(i, (a, k))| [&a.prompt[..], &k.tokens[..part(i, k)]].concat()).collect());
    }
    match back {
        Back::No => {}
        // (the pools' too few blocks send them back: `SMALL`)
        Back::Swapped(wait) => {
            s.set_swapping(SwapMode::Always);
            s.copies_waited = wait;
        }
        Back::Again => {
            s.set_swapping(SwapMode::Never);
            s.resize_in(20, 40);
        }
    }
    let got = serve(&mut s, &asks)?;
    let n = if matches!(back, Back::Swapped(_)) { s.stats.swapped } else { s.stats.preempted };
    Ok((got, n, s.stats.drafts, s.steps.take().unwrap_or_default()))
}

/// How many replies are not the same, token for token and logit for logit; one without tokens, or with a token that has no logit and did not come of a round of its own (`Got::apart`), is none.
fn differ(a: &[Got], b: &[Got]) -> usize {
    let whole = |g: &Got| !g.tokens.is_empty() && g.logits.len() + g.apart == g.tokens.len();
    a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| (&x.tokens, &x.logits) != (&y.tokens, &y.logits) || !whole(x) || !whole(y)).count()
}

/// What a line says of how two runs came to be compared: whether both took the same steps (a row's bits may turn on the rows beside it), and how many tokens had no logit to compare.
fn alike(a: &[StepMade], b: &[StepMade], got: &[Got]) -> String {
    let parted = a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then_some(a.len().min(b.len())));
    let steps = parted.map_or(format!(" in the same {} steps", a.len()), |k| format!(", their steps the same up to number {k} of {} and {}", a.len(), b.len()));
    let (apart, all) = got.iter().fold((0, 0), |(n, all), g| (n + g.apart, all + g.tokens.len()));
    format!("{steps}, {apart} of {all} tokens compared without a logit (those of a sequence left alone, guessed in rounds of its own)")
}

/// `two`'s reply by hand, in a slot of its own with no other row beside it: `prompt`'s start as `one` ran it (its prompt in the scheduler's pieces, its reply a token a step) up to what
/// `two` found, the rest in the pieces the scheduler read it in, and `two`'s tokens.
fn by_hand(s: &mut dyn ModelStep, prompt: &[u32], one: &Got, two: &Got) -> Result<Got> {
    let (found, reply) = (two.found, &two.tokens);
    let mut got = Got { found, cuts: two.cuts.clone(), ..Got::default() };
    let mut at = 0;
    for &n in &one.cuts {
        if at + n > found {
            break;
        }
        room(s, 0, at + n + 1)?;
        s.prefill(&[0], at, &prompt[at..at + n], false)?;
        at += n;
    }
    for (i, &t) in prompt[at..found].iter().enumerate() {
        room(s, 0, at + i + 2)?;
        s.decode(&[Row::new(t, at + i, &[0])])?;
    }
    let mut last = None;
    let mut at = found;
    for &n in &two.cuts {
        room(s, 0, at + n + 1)?;
        last = s.prefill(&[0], at, &prompt[at..at + n], at + n == prompt.len())?;
        at += n;
    }
    let mut sample =
        last.ok_or_else(|| Error(format!("heldcheck: no sample after a prompt of {} tokens, {found} found, read in pieces of {:?}", prompt.len(), two.cuts)))?;
    for (i, &t) in reply.iter().enumerate() {
        got.tokens.push(sample.token);
        got.logits.push(sample.logit.to_bits());
        if i + 1 < reply.len() {
            room(s, 0, at + i + 2)?;
            sample = s.decode(&[Row::new(t, at + i, &[0])])?[0];
        }
    }
    s.release(&[0])?;
    Ok(got)
}

/// What a talk's sequences ran beside each other: the steps as they were launched, and the tokens of each in the order they came: the reply that goes on, the first turn, the next.
struct Ran {
    steps: Vec<StepMade>,
    tokens: [Vec<u32>; 3],
}

/// `two`'s reply by the talk's own steps again, whatever a row's bits turn on (with experts, the rows beside it too): the first turn in slot 0 with the reply that goes on beside it
/// in slot 1, to the last step before the next turn's. Where one of them ran the first turn past what `two` found, it is run once more, to there and not past it, beside that reply's first
/// steps in slot 2. Then the next turn's steps.
fn in_same_steps(s: &mut dyn ModelStep, ran: &Ran, two: &Got) -> Result<Got> {
    let has = |m: &StepMade, id: u64| m.rows.iter().any(|r| r.0 == id) || m.jobs.iter().any(|j| j.0 == id);
    let ids: std::collections::BTreeSet<u64> = ran.steps.iter().flat_map(|m| m.rows.iter().map(|r| r.0).chain(m.jobs.iter().map(|j| j.0))).collect();
    let ids: Vec<u64> = ids.into_iter().collect();
    let &[_, first, next] = &ids[..] else { return err(format!("heldcheck: a talk of {} sequences, not 3", ids.len())) };
    let begins = ran.steps.iter().position(|m| has(m, next)).expect("the next turn's first step");
    let ends = ran.steps.iter().rposition(|m| has(m, next)).expect("the next turn's last step");
    let mut got = Got { found: two.found, cuts: two.cuts.clone(), ..Got::default() };
    let mut run = |s: &mut dyn ModelStep, steps: &[StepMade], beside: i32| -> Result<()> {
        let slots = [[beside], [0], [0]];
        let of = |id: u64| ids.iter().position(|&i| i == id).expect("a sequence of the talk");
        for m in steps {
            // (a sequence that begins at its first token, a first time or again, does so in an emptied slot)
            for j in m.jobs.iter().filter(|j| j.1 == 0) {
                s.release(&slots[of(j.0)])?;
            }
            for (id, upto) in m.rows.iter().map(|&(id, pos)| (id, pos + 1)).chain(m.jobs.iter().map(|&(id, start, n, _)| (id, start + n))) {
                room(s, slots[of(id)][0], upto)?;
            }
            let token =
                |id: u64, at: usize| ran.tokens[of(id)].get(at).copied().ok_or_else(|| Error(format!("heldcheck: a row at {at}, past its sequence's tokens")));
            let rows = m.rows.iter().map(|&(id, pos)| Ok(Row::new(token(id, pos)?, pos, &slots[of(id)]))).collect::<Result<Vec<_>>>()?;
            let jobs: Vec<PrefillJob> = m
                .jobs
                .iter()
                .map(|&(id, start, n, last)| PrefillJob { pages: &slots[of(id)], start, tokens: &ran.tokens[of(id)][start..start + n], last })
                .collect();
            let l = s.launch(&rows, &jobs)?;
            let (rows, last) = s.finish(l)?;
            let last = m.jobs.iter().zip(last).filter_map(|(j, s)| s.map(|s| (j.0, s)));
            for (_, sample) in m.rows.iter().map(|r| r.0).zip(rows).chain(last).filter(|(id, _)| *id == next) {
                got.tokens.push(sample.token);
                got.logits.push(sample.logit.to_bits());
            }
        }
        Ok(())
    };
    run(s, &ran.steps[..begins], 1)?;
    let past = |m: &StepMade| m.rows.iter().any(|r| r.0 == first && r.1 >= two.found) || m.jobs.iter().any(|j| j.0 == first && j.1 + j.2 > two.found);
    if let Some(past) = ran.steps[..begins].iter().position(past) {
        s.release(&[0])?;
        run(s, &ran.steps[..past], 2)?;
        s.release(&[2])?;
    }
    run(s, &ran.steps[begins..=ends], 1)?;
    got.tokens.truncate(two.tokens.len());
    got.logits.truncate(two.tokens.len());
    s.release(&[0, 1])?;
    Ok(got)
}

pub fn run(a: &crate::args::Args) -> Result<()> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let exact = a.has("exact");
    crate::dynamic::set_exact(exact);
    // (how the states are written is read where the step's rooms are made, `as_step`)
    let engine = |how: &str, small: bool, guesses: bool| -> Result<Dyn> {
        std::env::set_var("GLYD_ENGINE_HELD", how);
        match small {
            true => std::env::set_var("GLYD_ENGINE_PAGES", SMALL),
            false => std::env::remove_var("GLYD_ENGINE_PAGES"),
        }
        let mut e = random_dyn_at(case, level, level_layout(level)?, "heldcheck", None)?;
        e.ask_state_every(EVERY);
        e.set_lookup(guesses.then(crate::draft::PromptLookup::default)).map_err(Error)?;
        step(&mut e)?;
        let (holds, why) = e.holds();
        if holds != (how != "0") {
            return err(format!("heldcheck {case}: GLYD_ENGINE_HELD={how}, and its states are {why}"));
        }
        println!("GLYD_ENGINE_HELD={how}{}{}: states {why}", if small { ", small pools" } else { "" }, if guesses { ", guessed ahead" } else { "" });
        Ok(e)
    };
    // (the lines below on an engine that leaves out the oldest held row, those with guesses on one that leaves a refused guess's row among the held ones, or a pass wider than one whose rows have
    // their own bits: each that tries it has to fail)
    let plant = a.flag("plant").unwrap_or("");
    if !["", "drop", "refused", "wide"].contains(&plant) {
        return err(format!("heldcheck --plant {plant}: drop, refused or wide"));
    }
    let now = if plant == "drop" { "drop" } else { "1" };
    let (mut today, mut held) = (engine("0", false, false)?, engine(now, false, false)?);
    // (by hand is an answer where a row's bits do not turn on what runs beside it: with experts they may, beside a prompt)
    let (alone, vocab) = (exact || !held.has_experts(), held.desc().vocab as u32);
    if plant == "wide" && (exact || !alone) {
        return err(format!(
            "heldcheck {case} --plant wide: only without experts and without --exact are replies held to passes by hand that a wider pass parts from"
        ));
    }
    // (whether a row has the bits of a pass of its own in steps of at most so many rows: with exact replies in any)
    let of_one = |widest: usize| exact || widest <= EXACT_ROWS;
    let mut fails = 0;
    let mut say = |ok: bool, line: String| {
        println!("{} {line}", if ok { "PASS" } else { "FAIL" });
        fails += !ok as usize;
    };
    println!("{case} at {level}{}: states written now and then against states written at every step", if exact { ", exact replies" } else { "" });
    // (exact replies are not launched ahead, nor is a step that reads a table on the host by its tokens: there no step is on its way past a reply's end, and no sequence is set back)
    let ahead = !exact && step(&mut today)?.overlaps();
    let both: &[bool] = if ahead { &[true, false] } else { &[false] };
    for &ahead in both {
        for users in [1usize, 2, 4, 8, 16] {
            let want = replies(&mut today, users, ahead, Back::No)?.0;
            let was = held.held_done();
            let got = replies(&mut held, users, ahead, Back::No)?.0;
            let ((again, wrote), n) = (since(&held, &was), differ(&want, &got));
            // (one user's steps are of one row, which has its sequence's own graph: its states are written at each)
            let tried = users == 1 || again > 0 && wrote > 0;
            say(
                n == 0 && tried,
                format!(
                    "{} replies at {users} users, {}: {n} differ; {again} rows run again, states written {wrote} times",
                    want.len(),
                    if ahead { "steps launched ahead" } else { "each step to its end" }
                ),
            );
        }
    }
    // (in a plan's bytes: every sequence's whole context and no more, of which the notes would take more than their part, so that the states are written at every step; and the notes' room beside those,
    // as a plan has it on a GPU with more memory than the conversations can fill. The same replies, and the rings as many bytes as the plan counted)
    let planned = |noted: bool, guesses: bool| -> Result<(Dyn, u64)> {
        std::env::set_var("GLYD_ENGINE_HELD", now);
        let mut e = random_dyn_at(case, level, level_layout(level)?, "heldcheck", Some(CONTEXT))?;
        e.ask_state_every(EVERY);
        e.set_lookup(guesses.then(crate::draft::PromptLookup::default)).map_err(Error)?;
        let (kv, notes) = e.whole_contexts(USERS, guesses);
        e.take_plan(USERS, kv + if noted { notes } else { 0 });
        step(&mut e)?;
        Ok((e, notes))
    };
    let ((mut full, notes), (mut roomy, _)) = (planned(false, false)?, planned(true, false)?);
    let want = replies(&mut full, USERS, ahead, Back::No)?.0;
    let got = replies(&mut roomy, USERS, ahead, Back::No)?.0;
    let ((again, _), n) = (since(&roomy, &HeldDone::default()), differ(&want, &got));
    let (off, on) = (full.notes_held() == 0, roomy.notes_held() == notes && notes > 0);
    say(
        off && on && n == 0 && again > 0,
        format!(
            "{} replies at {USERS} users in a plan's bytes: with none for the notes {}, with {notes} for them {} held in rings; {n} differ; {again} rows run again",
            want.len(),
            full.holds().1,
            roomy.notes_held()
        ),
    );
    drop((full, roomy));
    let (mut today_small, mut held_small) = (engine("0", true, false)?, engine(now, true, false)?);
    for (back, how) in [(Back::Swapped(true), "swapped to the host"), (Back::Again, "run again from their tokens")] {
        let (today, held) = if back == Back::Again { (&mut today, &mut held) } else { (&mut today_small, &mut held_small) };
        let (want, _) = replies(today, 8, ahead, back)?;
        let was = held.held_done();
        let (got, n) = replies(held, 8, ahead, back)?;
        let ((again, wrote), d) = (since(held, &was), differ(&want, &got));
        say(
            d == 0 && n > 0 && again > 0 && wrote > 0,
            format!(
                "{} replies at 8 users, sent back in the middle and {how}: {d} differ; {n} sent back so, {again} rows run again, states written {wrote} times",
                want.len()
            ),
        );
    }
    // (a conversation's next turn, and a start found at a boundary: the reference is the same passes by hand, where a row's bits do not turn on the rows beside it; and today's engine in the same
    // steps, for the start at a boundary always, for a next turn where that engine can go on from there too)
    let prompt = |k: usize| user_prompt(40 + k, 15, vocab);
    // (what the replies are, so that each can be ended by a token of its own: drawn, or a random model soon repeats itself)
    let first = |k: usize| Ask { seed: Some(900 + k as u64), ..Ask::new(prompt(k), 40, At::Round(0)) };
    // (conversation `k` beside a reply that goes on: the first reply, and where it ends, at its token `n`, by that token or as its client goes, the next turn: its text and the reply)
    let talk = |s: &mut Step, k: usize, end: Option<(usize, u32, bool)>| -> Result<(Got, Option<(Vec<u32>, Got)>, Ran)> {
        s.steps = Some(Vec::new());
        let beside = user_prompt(90 + k, 16, vocab);
        let rider = submit(s, &Ask::new(beside.clone(), 500, At::Round(0)));
        for _ in 0..4 + k {
            s.tick()?;
        }
        let (stop, gone) = end.map_or((None, None), |(n, t, gone)| ((!gone).then_some(t), gone.then_some(n)));
        let one = serve(s, &[Ask { stop, gone, ..first(k) }])?.remove(0);
        let next = match end {
            Some((n, t, _)) => {
                // (the prompt, the reply as the client has it, and others, the first of them not the token the model chose next)
                let mut more = user_prompt(60 + k, 6, vocab);
                if more[0] == t {
                    more[0] = 3 + (more[0] - 2) % (vocab - 3);
                }
                let text = [&prompt(k)[..], &one.tokens[..n.min(one.tokens.len())], &more[..]].concat();
                let two = serve(s, &[Ask::new(text.clone(), 8, At::Round(0))])?.remove(0);
                Some((text, two))
            }
            None => None,
        };
        rider.abort.store(true, Relaxed);
        while !s.idle() {
            s.tick()?;
        }
        s.delivered();
        let wrote = rider.out.try_iter().filter_map(|ev| if let Ev::Token(t) = ev { Some(t) } else { None });
        let (text, two) = next.as_ref().map_or((&[][..], &[][..]), |(text, two)| (&text[..], &two.tokens[..]));
        // (the first turn's tokens are drawn: past what the client has of them, those a step launched ahead drew)
        let past = &one.chose[one.tokens.len().min(one.chose.len())..];
        let tokens = [beside.into_iter().chain(wrote).collect(), [&prompt(k)[..], &one.tokens, past].concat(), [text, two].concat()];
        let ran = Ran { steps: s.steps.take().unwrap_or_default(), tokens };
        Ok((one, next, ran))
    };
    let talks = |e: &mut Dyn, ahead: bool, of: &[(usize, Option<(usize, u32, bool)>)]| -> Result<Vec<(Got, Option<(Vec<u32>, Got)>, Ran)>> {
        let mut s = Sched::new(step(e)?, 2).keeping(true).recording(true).overlapping(ahead);
        let all = of.iter().map(|&(k, end)| talk(&mut s, k, end)).collect::<Result<Vec<_>>>()?;
        drop(s);
        emptied(e)?;
        Ok(all)
    };
    let full: Vec<Vec<u32>> = talks(&mut today, ahead, &(0..TURNS).map(|k| (k, None)).collect::<Vec<_>>())?.into_iter().map(|t| t.0.tokens).collect();
    // (each reply's length: 20 tokens and more, one more each time, to a token it has not had before)
    let ends: Vec<(usize, usize)> = full.iter().enumerate().filter_map(|(k, f)| (20 + k % 7..38).find(|&n| !f[..n].contains(&f[n])).map(|n| (k, n))).collect();
    // (a client goes at any token: ten lengths one after another, two more than the most rows held)
    let goes: Vec<(usize, usize)> = (0..TURNS).map(|k| (k, 20 + k % 10)).collect();
    let mut ways = vec![(false, ahead), (true, ahead)];
    if ahead {
        ways.push((true, false));
    }
    for (gone, ahead) in ways {
        let was = held.held_done();
        let counts = |e: &Dyn| -> Vec<u64> { e.held_done().back.iter().zip(&was.back).map(|(a, b)| a - b).collect() };
        let (mut firsts, mut turns, mut wrong, mut asked, mut unlike, mut hands, mut other, mut same, mut short, mut widest) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // (as many conversations as it takes to have set a sequence back with each number of rows held, or all)
        for some in if gone { &goes } else { &ends }.chunks(TURNS / 3) {
            let of: Vec<_> = some.iter().map(|&(k, n)| (k, Some((n, full[k][n], gone)))).collect();
            let (want, got) = (talks(&mut today, ahead, &of)?, talks(&mut held, ahead, &of)?);
            for ((&(k, n), want), got) in some.iter().zip(&want).zip(&got) {
                turns += 1;
                // (a client that goes is seen a token sooner or later, on either engine: its two replies are the same as far as both go)
                let far = if gone { want.0.tokens.len().min(got.0.tokens.len()) } else { usize::MAX };
                firsts += (want.0.start(far) != got.0.start(far) || got.0.astray || got.0.tokens.len() < n || got.0.tokens[..n] != full[k][..n]) as usize;
                let (text, two) = got.1.as_ref().expect("a next turn");
                widest = widest.max(got.0.widest).max(two.widest);
                // (a client that goes is seen before or after the step of the last token it has)
                let whole = 15 + n;
                short += !(exact || two.found == whole || gone && two.found + 1 == whole) as usize;
                // (states written at every step do not go back to where a reply ended once a step past it is launched: that engine's next turn starts elsewhere, and is an answer only where
                // it does not)
                let there = want.1.as_ref().expect("a next turn").1.found == two.found;
                same += there as usize;
                other += (there && want.1 != got.1) as usize;
                asked += 1;
                wrong += (in_same_steps(step(&mut today)?, &got.2, two)? != *two) as usize;
                if alone {
                    hands += 1;
                    unlike += (by_hand(step(&mut today)?, text, &got.0, two)? != *two) as usize;
                }
            }
            if !ahead || counts(&held)[1..].iter().filter(|&&n| n > 0).count() >= 7 {
                break;
            }
        }
        let back = counts(&held);
        let kinds = back[1..].iter().filter(|&&n| n > 0).count();
        say(
            // (every turn has its answer; and with steps launched ahead they were set back with nearly every number of rows held, as hardly any is without)
            [firsts, wrong, unlike, other, short] == [0; 5] && turns > 7 && asked == turns && hands == if alone { turns } else { 0 } && (!alone || of_one(widest)) && (!ahead || kinds >= 7),
            format!(
                "{turns} next turns after a reply {}: {firsts} of {turns} first replies differ from states written at every step; {wrong} of {asked} next turns differ from the same steps again, with states written at every step; {unlike} of {hands} differ from the same passes by hand; {other} of {same} differ from the engine whose states are written at every step, of those it went on with from there too; {short} did not go on from the reply's end; steps of {widest} rows at most; set back within the held rows, by how many are held there: {back:?}",
                match (gone, ahead) {
                    (false, _) => "that a stop token ended",
                    (true, true) => "whose client went, steps launched ahead",
                    (true, false) => "whose client went, each step to its end",
                }
            ),
        );
    }
    // (the boundary: one the states are kept at and every group's blocks end at. The running one's prompt ends before it, and its reply passes it. `known`: its first tokens, by which the
    // other begins; None: they are asked)
    let bound = (1..).map(|i| i * EVERY).find(|b| b % held.whole_start() == 0).expect("a boundary");
    let begun = bound + 8 - 15;
    // (`guessed`: the running one's tokens are guessed ahead from those, one guess in five another token, each step to its end)
    let shared = |e: &mut Dyn, k: usize, known: Option<&[u32]>, guessed: bool| -> Result<(Vec<u32>, Vec<Got>)> {
        let mut s = Sched::new(step(e)?, 3).keeping(true).recording(true).overlapping(ahead && !guessed);
        if let Some(known) = known.filter(|_| guessed) {
            s.knowing(vec![[&prompt(k)[..], known].concat()]);
        }
        let rider = submit(&mut s, &Ask::new(user_prompt(120, 16, vocab), 300, At::Round(0)));
        // (its own prompt is read before the running one's comes: the two in one pass would be more than `EXACT_ROWS` rows)
        for _ in 0..if plant == "wide" { 0 } else { 4 } {
            s.tick()?;
        }
        let running = Ask { max: begun + 15, ..first(k) };
        let text = [&prompt(k)[..], known.unwrap_or(&[]), &user_prompt(61, 6, vocab)[..]].concat();
        let got = serve(&mut s, &[running, Ask::new(text.clone(), 8, At::Made(0, begun + 3))][..1 + known.is_some() as usize])?;
        rider.abort.store(true, Relaxed);
        while !s.idle() {
            s.tick()?;
        }
        drop(s);
        emptied(e)?;
        Ok((text, got))
    };
    // (a conversation neither engine has seen, its first tokens those a third one gives in the same steps: the blocks of one run before keep its names, and a boundary's states are kept with the
    // block its name finds)
    let known = |e: &mut Dyn, k: usize| -> Result<Vec<u32>> { Ok(shared(e, k, None, false)?.1.remove(0).tokens[..begun].to_vec()) };
    let begins = known(&mut today_small, TURNS)?;
    let known = &begins;
    let was = held.held_done();
    let ((_, want), (text, got)) = (shared(&mut today, TURNS, Some(known), false)?, shared(&mut held, TURNS, Some(known), false)?);
    let (again, _) = since(&held, &was);
    let unguessed = want.clone();
    let widest = got.iter().map(|g| g.widest).max().unwrap_or(0);
    let hand = if alone { Some(by_hand(step(&mut today)?, &text, &got[0], &got[1])?) } else { None };
    let parts =
        hand.as_ref().and_then(|h| (0..got[1].tokens.len()).find(|&i| (h.tokens.get(i), h.logits.get(i)) != (got[1].tokens.get(i), got[1].logits.get(i))));
    say(
        want == got && got[0].tokens[..begun] == known[..] && hand.as_ref().is_none_or(|h| *h == got[1] && of_one(widest)) && (exact || got[1].found == bound) && again > 0,
        format!(
            "a request that begins as a running one does: {} of its {} prompt tokens found, at a boundary the other's reply passed, the rest read in pieces of {:?}, in steps of {widest} rows at most; both replies those of states written at every step: {}; the same passes' by hand: {}",
            got[1].found,
            text.len(),
            got[1].cuts,
            want == got,
            match (&hand, parts) {
                (None, _) => "not asked".into(),
                (Some(h), None) => (*h == got[1]).to_string(),
                (_, Some(i)) => format!("not from token {i} of the reply on"),
            }
        ),
    );
    drop((held, held_small));
    for (back, today) in [(Back::No, &mut today), (Back::Swapped(true), &mut today_small)] {
        let mut planted = engine("drop", back != Back::No, false)?;
        let want = replies(today, 8, ahead, back)?.0;
        let (got, sent) = replies(&mut planted, 8, ahead, back)?;
        let n = differ(&want, &got);
        say(
            n > 0 && (back == Back::No || sent > 0),
            format!(
                "a planted mistake, the oldest held row left out{}: {n} of {} replies differ",
                if back == Back::No { String::new() } else { format!(", {sent} sequences swapped") },
                want.len()
            ),
        );
    }
    // (exact replies are not guessed ahead: an engine asked for both says so and does not start. A description of which an operation takes no guessed row is guessed ahead for a reply alone)
    let rides = match engine("1", false, true).map(|e| (e.drafts_several(), e.drafts_alone())) {
        Err(why) if exact => {
            let why = why.to_string();
            say(why.contains("not drafted"), format!("exact replies asked for guesses too: no engine: {why}"));
            false
        }
        got => {
            let (rides, alone) = got?;
            if exact || !rides {
                let how = if exact { "exact replies asked for guesses too" } else { "a model that is guessed ahead for a reply alone" };
                say(!exact && alone, format!("{how}: a guess rides in their steps: {rides}, and their sequences hold rows"));
            }
            rides && !exact
        }
    };
    // (a planted fault that no line here runs into would end green)
    if plant == "refused" && !rides {
        return err(format!("heldcheck {case} --plant refused: no guess rides in this model's steps, so none is taken back there: --plant drop is the fault its held rows can have"));
    }
    // (the plan's count of them where guesses ride in the steps: rings with room for the guessed rows too)
    if rides {
        let (e, with) = planned(true, true)?;
        say(
            e.notes_held() == with && with > notes,
            format!("in a plan's bytes, guessed ahead: with {with} for the notes {} held in rings, {notes} without guesses", e.notes_held()),
        );
    }
    // (guessed tokens beside each reply's own: where one is not kept, its sequence's length is set back and that is all. Each step to its end: launched ahead, which steps have guesses turns on how
    // long they take, and with other rows beside it a row may have other bits)
    let now = if plant.is_empty() || plant == "wide" { "1" } else { plant };
    // (no engine has places for the states after the guesses of such a description: its replies without guesses are the reference, so every prompt is read in the first step, which no guess has
    // changed, and the steps after it have so few rows that each has the bits of its own pass. A sequence run again from its tokens would be read beside others in a wider one)
    let desc = today.desc().clone();
    let only_held = crate::dynamic::held_alone(&desc);
    let lines = match only_held {
        true => vec![(2usize, Back::No), (4, Back::No), (8, Back::No), (8, Back::Swapped(true))],
        false => vec![(2usize, Back::No), (4, Back::No), (8, Back::No), (16, Back::No), (8, Back::Again), (8, Back::Swapped(true))],
    };
    let inputs = crate::dynamic::held_inputs(&desc);
    // (the tokens one entry of a ring of compressed keys stands for: a guess at the last of them wrote the entry, and is refused there too)
    let ratio = desc.rings.iter().map(|r| r.ratio.clamp(1, 16)).max().unwrap_or(1);
    let at_ends = |d: &HeldDone| d.refused_at.iter().skip(ratio - 1).step_by(ratio).sum::<u64>();
    let mistakes = ["refused".to_string()].into_iter().chain(inputs.iter().map(|(_, state)| format!("input:{state}")));
    for (how, planted) in if rides { std::iter::once((now.to_string(), false)).chain(mistakes.map(|m| (m, true))).collect() } else { vec![] } {
        let how = how.as_str();
        let what = match how.strip_prefix("input:").and_then(|s| inputs.iter().find(|i| i.1.to_string() == s)) {
            Some((op, _)) => format!("a planted mistake, in the last inputs of {op} a refused guess's in the place of the last kept one's: "),
            None if planted => "a planted mistake, a refused guess's row left among the held ones: ".to_string(),
            None => String::new(),
        };
        // (one state's mistake is seen on whole pools as on small ones)
        for small in if how.starts_with("input:") { vec![false] } else { vec![false, true] } {
            let mut places = if only_held { None } else { Some(engine("0", small, true)?) };
            let mut guess = engine(how, small, true)?;
            let plain = if small { &mut today_small } else { &mut today };
            for &(users, back) in lines.iter().filter(|l| matches!(l.1, Back::Swapped(_)) == small && (!planted || l.0 == 8)) {
                let known = replies_of(plain, users, only_held, false, back, Guessed::No)?.0;
                let (want, theirs) = match &mut places {
                    Some(places) => {
                        let (want, _, _, theirs) = replies_of(places, users, false, false, back, Guessed::From(&known))?;
                        (want, Some(theirs))
                    }
                    None => (known.clone(), None),
                };
                let was = guess.held_done();
                let (got, sent, [rounds, guessed, kept], ours) = replies_of(&mut guess, users, only_held, false, back, Guessed::From(&known))?;
                let ((again, wrote), n) = (since(&guess, &was), differ(&want, &got));
                let is = guess.held_done();
                let (refused, turned, ends) = (is.refused - was.refused, is.turned - was.turned, at_ends(&is) - at_ends(&was));
                let tried = kept > 0 && refused > 0 && ends > 0 && turned > 0 && again > 0 && wrote > 0 && (back == Back::No || sent > 0);
                say(
                    tried && (n > 0) == planted,
                    format!(
                        "{what}{} replies at {users} users, guessed ahead{}: {n} differ{}; {rounds} rows carried {guessed} guesses, {kept} of them kept, {refused} refused{}; {turned} times from a step with guesses to one without or back with rows held at both, {again} rows run again, states written {wrote} times",
                        want.len(),
                        match back {
                            Back::No => String::new(),
                            Back::Again => format!(", {sent} sent back in the middle and run again"),
                            Back::Swapped(_) => format!(", {sent} sent back in the middle and swapped to the host"),
                        },
                        theirs.map_or(String::new(), |t| alike(&t, &ours, &got)),
                        if ratio > 1 { format!(", {ends} of them the last of the {ratio} tokens of a compressed key") } else { String::new() },
                    ),
                );
            }
            if !small && !planted {
                let want = match &mut places {
                    Some(places) => shared(places, TURNS, Some(&begins), true)?.1,
                    None => unguessed.clone(),
                };
                let was = guess.held_done();
                let got = shared(&mut guess, TURNS, Some(&begins), true)?.1;
                let ((again, _), refused) = (since(&guess, &was), guess.held_done().refused - was.refused);
                say(
                    want == got && got[1].found == bound && again > 0 && refused > 0,
                    format!(
                        "a request that begins as a running one does, whose tokens are guessed ahead: {} of its prompt tokens found, at a boundary the other's reply passed ({bound}); both replies those of the engine {}: {}; {refused} guesses refused, {again} rows run again",
                        got[1].found,
                        if only_held { "without guesses" } else { "with places" },
                        want == got
                    ),
                );
            }
            // (every prompt read whole in the first step, which no guess has changed; then steps of so few rows that each has the bits of its own pass)
            if small || planted || !guess.rows_exact() {
                continue;
            }
            for users in [4usize, 8] {
                let (want, ..) = replies_of(plain, users, true, ahead, Back::No, Guessed::No)?;
                let was = guess.held_done();
                let (got, _, [_, guessed, kept], _) = replies_of(&mut guess, users, true, ahead, Back::No, Guessed::From(&want))?;
                let ((again, wrote), n) = (since(&guess, &was), differ(&want, &got));
                let (is, cuts) = (guess.held_done(), want.iter().zip(&got).all(|(a, b)| a.cuts.len() == 1 && a.cuts == b.cuts));
                let (refused, turned) = (is.refused - was.refused, is.turned - was.turned);
                say(
                    n == 0 && cuts && kept > 0 && refused > 0 && turned > 0 && again > 0 && wrote > 0,
                    format!(
                        "{users} replies at once, guessed ahead{}, against the replies without guesses: {n} differ{}; {guessed} guesses, {kept} of them kept, {refused} refused; {turned} times from a step with guesses to one without or back with rows held at both, {again} rows run again, states written {wrote} times",
                        if ahead { " and the steps without guesses launched ahead" } else { "" },
                        if cuts { ", every prompt read whole in the first step" } else { ", their prompts not each read whole in the first step" },
                    ),
                );
            }
        }
    }
    std::env::remove_var("GLYD_ENGINE_HELD");
    std::env::remove_var("GLYD_ENGINE_PAGES");
    if fails > 0 {
        return err(format!("heldcheck {case}: {fails} failed"));
    }
    println!("heldcheck {case}: PASS");
    Ok(())
}
