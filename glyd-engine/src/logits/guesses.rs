//! `usercheck CASE --lookup | --draft-model | --draft K`: tokens guessed ahead in the steps of several users, by prompt lookup, by a draft model or by the model's own draft head. The replies are
//! those with no guesses, whole, to their context's last places and where a request draws; the buffers made for the guesses are within the plan's count; and a draft head's passes leave the keys and
//! values that whole ones do.

use super::{assistant, draft_model, dyn_opts, level_layout, load_drafting_dyn, load_dyn, random_dyn_with, served_at_once, DynOpts, Hist, CLEAR_LEAD};
use crate::dynamic::Dyn;
use crate::ffi::{err, Error, Result};
use std::path::{Path, PathBuf};

/// The random models `usercheck all --lookup` takes, a case of each family's layout (src/draft.rs).
pub const LOOKUP_CASES: &[&str] = &[
    "gemma4",
    "qwen35",
    "qwen35-wide",
    "qwen35moe",
    "minicpm",
    "dense",
    "domynedge",
    "granite-swa",
    "granite-moe",
    "granite",
    "mellum",
    "lfm3",
    "muse-glimmer",
    "flint",
    "cohere2-moe",
    "north",
    "kolibri",
    "apertus",
    "ricursive",
    "mimo",
    "minimax",
    "cosmos",
    "alpamayo-edge",
    "ling",
    "mistral",
    "alice",
    "axk2",
    "dots3",
    "longcat",
    "longcat-lite",
    "beam",
    "nanbeige",
    "dory",
    "inkling",
    "inkling2",
    "hunyuan",
    "hy4",
    "muse",
    "kimi",
    "kimi-dsa",
    "glm",
    "glm-dsa",
    "nemotron",
    "deepseek-v4",
    "qwen4x",
    "ernie",
];

/// The replies of `s` to the prompts of `asks`, each with a request of its own. `wait`: the steps run between one prompt's coming and the next one's; 0, all at once. `scope`: the scope their blocks
/// and states are named in.
pub(super) fn replies_of(
    s: &mut crate::sched::Sched<&mut dyn crate::sched::ModelStep>,
    asks: &[(Vec<u32>, crate::sched::Reply)],
    wait: usize,
    scope: u64,
) -> Result<Vec<Vec<u32>>> {
    replies_after(s, asks, scope, |s, _| (0..wait).try_for_each(|_| s.tick()))
}

/// `replies_of`, with `after` run once each request is given to the scheduler (its place in `asks`), before the next one is.
fn replies_after(
    s: &mut crate::sched::Sched<&mut dyn crate::sched::ModelStep>,
    asks: &[(Vec<u32>, crate::sched::Reply)],
    scope: u64,
    mut after: impl FnMut(&mut crate::sched::Sched<&mut dyn crate::sched::ModelStep>, usize) -> Result<()>,
) -> Result<Vec<Vec<u32>>> {
    use crate::sched::{Ev, Finish, Submit};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let mut rx = Vec::new();
    for (i, (p, reply)) in asks.iter().enumerate() {
        let (tx, r) = std::sync::mpsc::channel();
        s.submit(Submit {
            prompt: p.clone(),
            reply: reply.clone(),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        rx.push(r);
        after(s, i)?;
    }
    while !s.idle() {
        s.tick()?;
    }
    rx.iter()
        .zip(asks)
        .map(|(r, (_, reply))| {
            let mut out = Vec::new();
            loop {
                match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => out.push(t),
                    Ev::Lp(_) | Ev::Progress(_) => {}
                    Ev::End(Ok(Finish::Length)) => return Ok(out),
                    Ev::End(f) => return err(format!("a sequence ended {f:?} before its {} tokens", reply.max_new)),
                }
            }
        })
        .collect()
}

/// Requests that draw their tokens, for a check that a guess changes none: a request's draws are its seed's, so its tokens are to be those it has with no guess, whichever guesses were kept. All at
/// temperature 1.0: draws the step can make itself (nothing else on the row, and a top-p), and draws the host makes (penalties, and a grammar). `ends`: the model's end tokens.
pub(super) fn drawing_requests(vocab: usize, ends: &[i64], like: &crate::sched::Reply) -> Result<Vec<(&'static str, crate::sched::Reply)>> {
    use crate::sampler::Params;
    let ends: Vec<u32> = ends.iter().filter(|&&t| t >= 0 && (t as usize) < vocab).map(|&t| t as u32).collect();
    let ends = if ends.is_empty() { vec![vocab as u32 - 1] } else { ends };
    // (a vocabulary for the grammar: the 256 bytes, then words of their own, the end tokens special)
    let mut bytes: Vec<Vec<u8>> = (0..vocab).map(|t| if t < 256 { vec![t as u8] } else { format!("w{t}").into_bytes() }).collect();
    for &t in &ends {
        bytes[t as usize] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
    }
    // (longer than any reply here, so that none ends; behind a 7 there is an x and nothing else, so that a row's mask is another one than that of the row before it)
    let grammar = crate::constrain::Grammars::new(bytes, &ends, vocab)
        .and_then(|g| g.compile(&crate::constrain::Spec::Regex("([a-z0-689 ]|7x){2000}".into())))
        .map_err(Error)?;
    let at = |seed: u64| Params { temperature: 1.0, seed, ..Params::default() };
    let kinds = [
        ("temperature 1.0", at(11)),
        ("top-p 0.9", Params { top_p: 0.9, ..at(12) }),
        ("top-p 0.9, repetition 1.3, presence 0.5", Params { top_p: 0.9, repetition_penalty: 1.3, presence_penalty: 0.5, ..at(13) }),
        ("top-p 0.9, a grammar", Params { top_p: 0.9, constraint: Some(grammar), ..at(14) }),
    ];
    Ok(kinds.into_iter().map(|(name, params)| (name, crate::sched::Reply { params, ..like.clone() })).collect())
}

/// Whether the draw of `r` sees another row than the model's (penalties, a grammar): beside others such a request is not guessed ahead.
fn changes_the_row(r: &crate::sched::Reply) -> bool {
    r.params.repetition_penalty != 1.0 || r.params.presence_penalty != 0.0 || r.params.constraint.is_some()
}

/// A check's drafter of the reply that runs alone: the texts it is told, a prompt and the reply known to follow it each, one token in five another (`draft::known`).
struct Told(Vec<Vec<u32>>);

impl crate::draft::Drafter for Told {
    fn propose(&mut self, ctx: &[u32], k: usize) -> Result<Vec<u32>> {
        Ok(crate::draft::known(&self.0, ctx, k, 0).map_or(Vec::new(), |g| g.toks))
    }

    fn name(&self) -> &'static str {
        "the replies themselves"
    }
}

/// `usercheck --lookup`'s part on requests that draw: each one's reply with guesses is the reply of the same request, and so of the same seed, with none
/// (`Params::no_draft`), token for token: alone, where a round of its own checks them (`dynamic::accept`), and at once, where they ride in the step. The guesses
/// are the replies' own tokens, one in five another, so that rounds keep all of them, some and none, whatever a random model draws. Each way counts the guesses
/// it kept and those it did not. Where the engine guesses (alone, for a model a round can go back in; at once, for one whose guesses ride and requests that
/// change nothing on the row), none of either proves nothing and fails, whether the replies are held or counted: the guesses are given, and run whatever the steps
/// have taken (`Sched::knowing`). Where it does not, the line says NOT GUESSED. `held`: whether a reply alone, and one of several at once, is held to it to the
/// last token (their rows have the bits of their own passes) or counted. How many replies failed.
fn drawn_as_with_no_drafts(case: &str, e: &mut Dyn, users: usize, prompts: &[Vec<u32>], like: &crate::sched::Reply, held: [bool; 2]) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sched::{Reply, Sched};
    let kinds = drawing_requests(e.desc().vocab, &e.desc().eos, like)?;
    let mut fails = 0;
    // (draws the step can make itself, then the host's, apart: one request of the host's among them has the host draw for all)
    for (kinds, by) in kinds.chunks(2).zip(["temperature and top-p", "penalties and a grammar"]) {
        let asks = |no_draft: bool| -> Vec<(Vec<u32>, Reply)> {
            let with = |r: &Reply| Reply { params: crate::sampler::Params { no_draft, ..r.params.clone() }, ..r.clone() };
            prompts.iter().zip(kinds.iter().cycle()).map(|(p, (_, r))| (p.clone(), with(r))).collect()
        };
        let (plain, guessed) = (asks(true), asks(false));
        for (once, held) in [false, true].into_iter().zip(held) {
            let ask = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, asks: &[(Vec<u32>, Reply)]| -> Result<Vec<Vec<u32>>> {
                if once {
                    return replies_of(s, asks, 0, 0);
                }
                asks.iter().map(|a| Ok(replies_of(s, std::slice::from_ref(a), 0, 0)?.remove(0))).collect()
            };
            let (before, alone) = (e.lookup_stats(), e.drafts_alone());
            let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
            let rides = crate::sched::ModelStep::rides(&step).is_some();
            let due = if once { rides && !kinds.iter().any(|k| changes_the_row(&k.1)) } else { alone };
            let mut s = Sched::new(step, slots).keeping(false);
            let want = ask(&mut s, &plain)?;
            let texts: Vec<Vec<u32>> = prompts.iter().zip(&want).map(|(p, r)| p.iter().chain(r).copied().collect()).collect();
            // (told to the scheduler, whose steps carry them where they ride; else told to the engine, whose rounds check those of the one reply that runs)
            if rides {
                s.knowing(texts.clone());
            }
            let mut got = vec![ask(&mut s, &guessed)?];
            let mut n = s.stats.drafts;
            drop(s);
            if !once && alone {
                e.set_drafter(Some(Box::new(Told(texts)))).map_err(Error)?;
                let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
                got.push(ask(&mut Sched::new(step, slots).keeping(false), &guessed)?);
                e.set_lookup(Some(crate::draft::PromptLookup { min: 1, max: 32 })).map_err(Error)?;
            }
            let own = e.lookup_stats();
            n = [n[0] + own.0 - before.0, n[1] + own.1 - before.1, n[2] + own.2 - before.2];
            // (a reply that parts: which request's, where, and the two tokens)
            let apart: Vec<String> = got
                .iter()
                .flat_map(|g| g.iter().zip(&want).enumerate().filter(|(_, (a, b))| a != b))
                .map(|(u, (a, b))| {
                    let at = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                    format!("{} from token {at} on ({:?}, not {:?})", kinds[u % kinds.len()].0, a.get(at), b.get(at))
                })
                .collect();
            let (of, tried) = (got.len() * users, n[2] > 0 && n[2] < n[1]);
            let word = match (apart.is_empty(), held) {
                _ if due && !tried => "FAIL",
                (true, _) if tried => "PASS",
                (true, _) => "NOT GUESSED",
                (false, true) => "FAIL",
                (false, false) => "COUNTED",
            };
            println!(
                "{word} {case}: requests that draw ({by}), {}: {} of {of} replies those of the same seeds with no guess, {} guesses kept and {} not{}{}",
                if once { "at once" } else { "alone" },
                of - apart.len(),
                n[2],
                n[1] - n[2],
                if apart.is_empty() { String::new() } else { format!("; apart: {}", apart.join("; ")) },
                if tried || !due { "" } else { "; some are to be kept and some not, or nothing is shown" }
            );
            fails += (word == "FAIL") as usize * apart.len().max(1);
        }
    }
    Ok(fails)
}

/// Requests that draw and name no seed, beside the draft head of `e` that makes `k` guesses a sequence, one after another and all at once: every guess that ran is checked by what it was drawn from, so the
/// lists that the head's passes left are the guesses' own, in whichever pass and at whichever row each was made. The kernel says so of each (`Dyn::count_checks`); nothing else would, for where it cannot
/// check one the step's own draw stands. In the same run, as a fault: by the list beside its own hardly a guess is checked. And with top-k 1, where each row leaves its likeliest token alone, the replies are
/// those at temperature 0 with no guess, whatever the numbers are: a guess checked by another row than its own, or a token drawn from one, would part them. To the last token where `held` (alone, at once),
/// else counted. How many of these failed.
pub(super) fn checked_beside_a_head(
    case: &str,
    e: &mut Dyn,
    users: usize,
    prompts: &[Vec<u32>],
    k: usize,
    like: &crate::sched::Reply,
    held: [bool; 2],
) -> Result<usize> {
    use crate::sampler::Params;
    use crate::sched::{Reply, Sched};
    let kinds = drawing_requests(e.desc().vocab, &e.desc().eos, like)?;
    let with = |r: &Reply| Reply { params: Params { any_seed: true, ..r.params.clone() }, ..r.clone() };
    let drawing: Vec<(Vec<u32>, Reply)> = prompts.iter().zip(kinds[..2].iter().cycle()).map(|(p, (_, r))| (p.clone(), with(r))).collect();
    let all = |params: Params| -> Vec<(Vec<u32>, Reply)> { prompts.iter().map(|p| (p.clone(), Reply { params: params.clone(), ..like.clone() })).collect() };
    let (plain, likeliest) = (
        all(Params { temperature: 0.0, no_draft: true, ..Params::default() }),
        all(Params { temperature: 1.0, top_k: 1, any_seed: true, ..Params::default() }),
    );
    let mut run = |asks: &[(Vec<u32>, Reply)], once: bool, astray: bool| -> Result<(Vec<Vec<u32>>, [u64; 2], (u64, u64))> {
        let before = e.lookup_stats();
        // (counted once the engine has made its room: one of a single sequence makes it anew each time it is asked for a scheduler's step, and what was to be counted would go with the room before)
        let Some(slots) = e.serve_rows(users)? else { return err(format!("{case}: no scheduler's step")) };
        e.count_checks(true, astray);
        let step: &mut dyn crate::sched::ModelStep = &mut *e;
        let mut s = Sched::new(step, slots).keeping(false);
        s.heads_most(Some(k));
        let got = match once {
            true => replies_of(&mut s, asks, 0, 0)?,
            false => asks.iter().map(|a| Ok(replies_of(&mut s, std::slice::from_ref(a), 0, 0)?.remove(0))).collect::<Result<_>>()?,
        };
        let n = s.stats.drafts;
        drop(s);
        let own = e.lookup_stats();
        Ok((got, [n[1] + own.1 - before.1, n[2] + own.2 - before.2], e.count_checks(false, false)))
    };
    let mut fails = 0;
    for (once, held) in [false, true].into_iter().zip(held).take(if prompts.len() > 1 { 2 } else { 1 }) {
        let how = if once { "at once" } else { "alone" };
        let ((_, [ran, kept], (asked, made)), (.., (all, astray))) = (run(&drawing, once, false)?, run(&drawing, once, true)?);
        let seen = 2 * astray < all;
        let ok = asked > 0 && made == asked && seen;
        fails += !ok as usize;
        println!(
            "{} {case}: requests that draw and name no seed, {}: {made} of {asked} guesses checked by what they were drawn from ({ran} ran, {kept} kept); by the list beside each one's own, a fault: {astray} of {all}{}",
            if ok { "PASS" } else { "FAIL" },
            how,
            if seen { " (seen)" } else { " (NOT seen)" }
        );
        let (want, (got, [ran, kept], (asked, made))) = (run(&plain, once, false)?.0, run(&likeliest, once, false)?);
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        let word = match same == got.len() {
            _ if asked == 0 || made != asked => "FAIL",
            true => "PASS",
            false if held => "FAIL",
            false => "COUNTED",
        };
        fails += (word == "FAIL") as usize;
        println!(
            "{word} {case}: the same of each row's likeliest token alone (top-k 1), {how}: {same} of {} replies those at temperature 0 with no guess, {made} of {asked} guesses checked ({ran} ran, {kept} kept)",
            got.len()
        );
    }
    Ok(fails)
}

/// `usercheck CASE --lookup [--users N] [--tokens T]` (CASE `all`: every case of `LOOKUP_CASES`): the case's random model drafted by prompt lookup (src/draft.rs,
/// `Dyn::set_lookup`), its greedy replies held to the model's own undrafted ones token for token: each prompt through the scheduler alone (each decode step a
/// round of drafts where the lookup finds any, matches of one token on), then all at once (held with GLYD_ENGINE_BATCH_PREFILL=0, else counted). Where drafts ride in
/// the rows of a step of several (`ModelStep::rides`) the replies at once are held to those of the same prompts at once with no drafts. The prompts repeat themselves, so that the lookup finds matches; the rounds, the drafts and those kept are printed. A model prompt lookup does not draft is said with why (`Dyn::lookup_refusal`), and passes:
/// it runs undrafted. Then a sampled reply (temperature 0.8, top-k 40) through the drafted scheduler, which must end at its length, and requests that draw held to
/// their seeds' replies with no drafts (`drawn_as_with_no_drafts`), and the memory after 16 requests held to that after one (`guess_room::one_room_for_guesses`).
///
/// With `dir` (`--dir DIR`): the model in DIR at `level` in place of the random one, each prompt a stretch of the bench's passage and its first words again, which a
/// model goes on copying for a while and then leaves for its own words.
///
/// With `By::Model` (`--draft-model`): the drafter a draft model (src/dynamic/draft_model.rs) of the case's random model loaded again at four bits (wren, its
/// level where the case has no wren: then its drafts are mostly kept), so that its drafts are the model's own tokens often and not always.
///
/// With `By::Head` (`--draft K`, the cases of a joined head: `HEAD_CASES`): the model's own draft head, which follows every sequence of the steps (`Dyn::head_follows`), K guesses at most a sequence.
/// The replies are held to those of the engine without its head; and what the head guesses beside others to what it guessed after the same tokens of a sequence alone, nine in ten of them the
/// same at least (its passes' rows are in kernels of other shapes there, whose last bits part at a near tie of a random head). Then requests that draw and name no seed (`checked_beside_a_head`).
pub(super) fn users_looked_up(case: &str, level: &str, users: usize, tokens: usize, by: By, dir: Option<&Path>) -> Result<()> {
    if case == "all" {
        let mut failed = Vec::new();
        let cases = if let By::Head(_) = by { HEAD_CASES } else { LOOKUP_CASES };
        for c in cases {
            if let Err(e) = users_looked_up(c, level, users, tokens, by, None) {
                println!("FAIL {c}: {}", e.msg);
                failed.push(*c);
            }
        }
        return if failed.is_empty() { Ok(()) } else { err(format!("usercheck {}: {} failed: {failed:?}", by.flag(), failed.len())) };
    }
    if let (By::Head(_), None) = (by, dir) {
        // (the case's random model with its head, which both engines load: the one without it and the one that drafts)
        let made = std::env::temp_dir().join(format!("glyd-usercheck-head-{case}-{}", std::process::id()));
        let r = draft_model(case, &made)
            .and_then(|()| packed_once(case, level, &made))
            .and_then(|at| users_guessed(case, level, users, tokens, by, Some(&at), false));
        let _ = std::fs::remove_dir_all(&made);
        return r;
    }
    users_guessed(case, level, users, tokens, by, dir, dir.is_some())
}

/// The save of the case's random model that `packed_once` makes, in the model's own directory.
const PACKED: &str = "packed";

/// Where the engines of this check load the case's random model from, which is in `made`. At a lossy level that is a save of it in there, packed once: the check loads it some
/// thirty times, and packing it anew each time was most of its time. (The release itself is loaded and packed by `draftcheck`.) A draft model of its own beside it is no part of
/// a save, the lossless level packs as it loads, and a family that has no save at the level (`pack_refusal`) is loaded as it is.
fn packed_once(case: &str, level: &str, made: &Path) -> Result<PathBuf> {
    let family = crate::runtime::config::ModelConfig::load(made)?.family().map(crate::support::row);
    let saved = |l: &glyd_gpu::save::Layout| family.is_some_and(|f| f.pack_refusal(*l, case, case).is_none());
    let Some(layout) = level_layout(level)?.filter(|l| !BLOCK_CASES.contains(&case) && !KEYLESS.contains(&case) && saved(l)) else {
        return Ok(made.to_path_buf());
    };
    let (at, threads) = (made.join(PACKED), std::thread::available_parallelism().map_or(4, |n| n.get()));
    crate::pack::run_with(&made.to_string_lossy(), &at, threads, layout, true)?;
    Ok(at)
}

/// The random models whose draft head, or draft model, follows every sequence of the steps.
pub(super) const HEAD_CASES: &[&str] = &["qwen35", "nemotron-h", "qwen4x", "gemma4"];
/// Those of them that are drafted by a draft model with no keys and values of its own, which one sequence alone has in rounds of its own.
pub(super) const KEYLESS: &[&str] = &["gemma4"];

/// Those with a block draft model that does (`dynamic::block`), whose guesses for a sequence come of one pass.
pub(super) const BLOCK_CASES: &[&str] = &[
    "muse-glimmer",
    "dense",
    "granite-moe+block",
    "granite-moe+spark",
    "qwen35+block",
    "qwen35moe+block",
    "nemotron-h+block",
    "nemotron-h+spark",
    "gemma4+block",
    "qwen4x+block",
    "qwen4x+block-mean",
];

/// One whose head takes the embedding of the token after its row, and whose layers keep recurrent states beside the attention's keys: its rounds are run to the context's last place too
/// (`block_end::to_the_last_place`).
const LAST_PLACE: &str = "qwen35";

/// What guesses the tokens of `users_looked_up`'s replies.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum By {
    Lookup,
    Model,
    Head(usize),
}

impl By {
    fn flag(self) -> &'static str {
        match self {
            By::Lookup => "--lookup",
            By::Model => "--draft-model",
            By::Head(_) => "--draft",
        }
    }
    fn name(self) -> &'static str {
        match self {
            By::Lookup => "prompt lookup",
            By::Model => "a draft model",
            By::Head(_) => "its draft head",
        }
    }
}

/// The replies of `s` to the prompts `ps`, each asked with `reply`. `wait`: the steps run between one prompt's coming and the next one's; 0, all at once. `scope`: the scope their blocks and states
/// are named in.
fn replies_at_once(
    s: &mut crate::sched::Sched<&mut dyn crate::sched::ModelStep>,
    ps: &[Vec<u32>],
    reply: &crate::sched::Reply,
    wait: usize,
    scope: u64,
) -> Result<Vec<Vec<u32>>> {
    replies_of(s, &ps.iter().map(|p| (p.clone(), reply.clone())).collect::<Vec<_>>(), wait, scope)
}

/// The draft head with as many guesses as pay, which the scheduler finds by trials of plain steps whose rows the head reads after them (`sched::Trial`), on the engine `e` as a server has it: one sequence,
/// all of `prompts` at once, and the last of them come in the middle of a trial. The replies are those with no guess, held for one alone where `one_exact` and at once where `exact`; beside a prompt
/// that comes they are counted, as with no head. A run that met no trial says nothing of one, and fails; so does one where the head lacked a row it was to read. The requests are of
/// the first `adapters` adapters and of the model in turn, and each is held to the one of its own adapter too (`of_their_adapters`, beside a prompt that comes `late_beside_others`, and the rows it is made
/// from `rows_beside_others` and, in steps with guesses, `rows_beside_guesses`). How many failed.
pub(super) fn as_many_as_pay(case: &str, dir: &Path, e: &mut Dyn, prompts: &[Vec<u32>], adapters: u32, [one_exact, exact]: [bool; 2]) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sched::{Reply, Sched};
    let (mut fails, all) = (0, prompts.len());
    let beside = if adapters > 0 { " with adapters" } else { "" };
    // (the first trial comes after eight rounds with guesses (`HeadWorth`): the replies are of so many tokens that it comes where every round keeps the seven that a reply's own text gives too, as a random
    // model's does once it says one thing over and over. Beside adapters some requests have no such guesses, and the rounds are as many as the tokens)
    let max_new = if adapters > 0 { 48 } else { 160 };
    let ask = |u: usize, adapter: u32, no_draft: bool| {
        let params = crate::sampler::Params { temperature: 0.0, no_draft, ..Default::default() };
        (prompts[u].clone(), Reply { params, max_new, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter })
    };
    // (the first of them by an adapter, so that one alone is; the model's own requests come after the adapters')
    let own = |u: usize| (u as u32 + 1) % (adapters + 1);
    // (every prompt with no guess by each adapter and by the model, 0: asked alone, and all at once with every one of them by that same adapter, where there is no other to be mixed up with)
    let (mut alone, mut together) = (Vec::new(), Vec::new());
    for a in 0..if adapters > 0 { adapters + 1 } else { 0 } {
        let mut by = |us: std::ops::Range<usize>| {
            let Some((slots, step)) = e.as_step(all)? else { return err(format!("{case}: no scheduler's step")) };
            replies_of(&mut Sched::new(step, slots).keeping(false), &us.map(|u| ask(u, a, true)).collect::<Vec<_>>(), 0, 0)
        };
        alone.push((0..all).map(|u| by(u..u + 1).map(|mut r| r.remove(0))).collect::<Result<Vec<_>>>()?);
        together.push(by(0..all)?);
    }
    let behind = alone.iter().map(|replies| behind_by_each(e, prompts, replies, alone.len())).collect::<Result<Vec<_>>>()?;
    let by = ByAdapter { alone, together, behind };
    for (n, comes) in [(1, false), (all, false), (all, true)].into_iter().take(if all > 1 { 3 } else { 1 }) {
        let mixed = |no_draft: bool| (0..n).map(|u| ask(u, own(u), no_draft)).collect::<Vec<_>>();
        // (the others are read and decode, until a trial has begun and two of its steps have run; with no guess there is none, and the last comes after as many rounds)
        let with = run_late(case, e, all, &mixed(false), if comes { Last::InTrial } else { Last::With }, See::Replies, None)?;
        let last = if comes { Last::After(with.before) } else { Last::With };
        let without = run_late(case, e, all, &mixed(true), last, See::Replies, None)?;
        let (plain, got, met, stats) = (&without.got, &with.got, with.met, with.stats);
        let same = got.iter().zip(plain).filter(|(a, b)| a == b).count();
        let held = if n == 1 { one_exact } else { exact && !comes };
        let word = match same == n {
            _ if stats.trials == 0 || !met || stats.follow_lost > 0 => "FAIL",
            true => "PASS",
            false if held => "FAIL",
            false => "COUNTED",
        };
        fails += (word == "FAIL") as usize;
        println!(
            "{word} {case}: as many guesses as pay{beside}, {n} at once{}: {same} of {n} replies those with no guess; {} trials of plain steps, {} sequences whose rows the head lacked, {} of {} guesses kept",
            if comes { ", the last come in a trial" } else { "" },
            stats.trials,
            stats.follow_lost,
            stats.drafts[2],
            stats.drafts[1]
        );
        if adapters > 0 {
            let which = format!("{n} at once{}", if comes { ", the last come in a trial" } else { "" });
            fails += of_their_adapters(case, &which, (&mut *e, prompts), got, &by, own, held)?;
            if comes {
                let mut again = |of: &[(Vec<u32>, Reply)]| run_late(case, e, all, of, last, See::Replies, None);
                let twice = again(&mixed(true))?;
                let one = (0..=adapters).map(|a| again(&(0..n).map(|u| ask(u, a, true)).collect::<Vec<_>>())).collect::<Result<Vec<_>>>()?;
                fails += late_beside_others(case, &which, &without, &twice, &one, own);
            }
            for last in [Last::With, last].into_iter().take(if n > 1 { 1 + comes as usize } else { 0 }) {
                fails += rows_beside_others(case, &which, dir, (&mut *e, prompts), plain, own, adapters, last)?;
            }
            if n > 1 && !comes {
                fails += rows_beside_guesses(case, &which, (&mut *e, prompts), plain, own, adapters)?;
            }
        }
    }
    Ok(fails)
}

/// Prompts whose log-probabilities are made in passes of their own (`ModelStep::score`), which are prompts like any other to the draft head: a request that asks for them and the next turn of its
/// conversation, which does not, one after the other; then all of `prompts` at once, every second one asking. Held to the same requests with none that asks: the head lacks no row, and guesses the
/// same, alone token for token where the rows' bits are their own (`one_exact`) and beside others nine times in ten after the same tokens. How many failed.
fn after_scored_prompts(case: &str, e: &mut Dyn, prompts: &[Vec<u32>], k: usize, one_exact: bool) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sched::{Reply, Sched};
    let all = prompts.len();
    let ask = |prompt: Vec<u32>, scored: bool| {
        let params = crate::sampler::Params { temperature: 0.0, prompt_logprobs: scored.then_some(0), ..Default::default() };
        (prompt, Reply { params, max_new: 24, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 })
    };
    let mut runs = Vec::new();
    for asks in [false, true] {
        let Some((slots, step)) = e.as_step(all)? else { return err(format!("{case}: no scheduler's step")) };
        if let Err(why) = step.scores() {
            return err(format!("{case}: no log-probabilities made in a prompt's own passes: {why}"));
        }
        let mut s = Sched::new(step, slots).keeping(true).recording(true);
        s.heads_most(Some(k));
        // (the blocks of the two parts are named in scopes of their own, so that the second reads every prompt whole; and in no other check's, for the states kept at a boundary are found by name: another
        // check of the same prompts would compare those that these passes made)
        let scope = 0x5c0 + 2 * asks as u64;
        let first = replies_of(&mut s, &[ask(prompts[0].clone(), asks)], 0, scope)?.remove(0);
        let turn: Vec<u32> = prompts[0].iter().chain(&first).chain(prompts[0].iter().take(5)).copied().collect();
        let second = replies_of(&mut s, &[ask(turn, false)], 0, scope)?.remove(0);
        let (alone, kept) = (s.guessed.replace(Vec::new()).unwrap_or_default(), s.stats.drafts);
        let reqs: Vec<(Vec<u32>, Reply)> = prompts.iter().enumerate().map(|(u, p)| ask(p.clone(), asks && u % 2 == 0)).collect();
        let once = replies_of(&mut s, &reqs, 0, scope + 1)?;
        runs.push(([first, second], alone, kept, once, s.guessed.take().unwrap_or_default(), s.stats));
        // (the slots this scheduler kept for a next turn are the next one's, which knows nothing of them)
        drop(s);
        crate::sched::ModelStep::release(e, &(0..slots as i32).collect::<Vec<_>>())?;
    }
    let (plain, scored) = (&runs[0], &runs[1]);
    let same = scored.1.iter().zip(&plain.1).filter(|(a, b)| a == b).count();
    let (of, lost) = (plain.1.len().max(scored.1.len()), plain.5.follow_lost + scored.5.follow_lost);
    let word = match scored.0 == plain.0 && same == of {
        _ if of == 0 || lost > 0 => "FAIL",
        true => "PASS",
        false if one_exact => "FAIL",
        false => "COUNTED",
    };
    let mut fails = (word == "FAIL") as usize;
    println!(
        "{word} {case}: a prompt scored in its own passes, then the conversation's next turn: {same} of {of} rounds of guesses those with nothing scored, {} of {} kept, {} of {} with nothing scored; \
         {lost} sequences whose rows the head lacked",
        scored.2[2], scored.2[1], plain.2[2], plain.2[1]
    );
    if all > 1 {
        let first: std::collections::HashMap<&[u32], u32> = plain.4.iter().map(|(read, toks)| (&read[..], toks[0])).collect();
        let after: Vec<bool> = scored.4.iter().filter_map(|(read, toks)| Some(*first.get(&read[..])? == toks[0])).collect();
        let (same, of) = (after.iter().filter(|&&x| x).count(), after.len());
        let ok = of > 0 && 10 * same >= 9 * of && lost == 0;
        fails += !ok as usize;
        println!(
            "{} {case}: {all} at once, {} of them scored: {same} of the {of} first guesses after the same tokens as with nothing scored are the same, {} of {} replies; {} of {} guesses kept, {} of {}",
            if ok { "PASS" } else { "FAIL" },
            all.div_ceil(2),
            scored.3.iter().zip(&plain.3).filter(|(a, b)| a == b).count(),
            all,
            scored.5.drafts[2] - scored.2[2],
            scored.5.drafts[1] - scored.2[1],
            plain.5.drafts[2] - plain.2[2],
            plain.5.drafts[1] - plain.2[1]
        );
    }
    Ok(fails)
}

/// When the last of a run's requests comes (`run_late`).
#[derive(Clone, Copy)]
enum Last {
    /// With the others.
    With,
    /// Two rounds after a trial of plain steps has begun, some 40 rounds after the others at most, or as many as there are requests: more of them take more rounds to read.
    InTrial,
    /// After this many rounds of the others.
    After(usize),
}

/// A run of requests at once, the last of which may come late.
struct LateRun {
    got: Vec<Vec<u32>>,
    /// What each round did: its steps, their rows, the tokens guessed in them, the prompt tokens let in and those its passes read.
    rounds: Vec<[u64; 5]>,
    /// The rounds before the last came, and whether it came in a trial (or was to come with the others).
    before: usize,
    met: bool,
    stats: crate::sched::Stats,
    /// Each reply's rows in the order of the requests, with the choices made up to them, where they were kept (`See`).
    rows: Vec<Vec<(Vec<f32>, Option<Hist>)>>,
}

/// What a run keeps beside its replies (`run_late`): nothing, the rows each token was chosen from, or those with the routers' choices up to them, whose passes run eager.
#[derive(Clone, Copy, PartialEq)]
enum See {
    Replies,
    Rows,
    Choices,
}

/// `asks` replied to by `e` with `all` sequences, the last coming when `last` says; with the tokens `forced` in the place of its own where they are given, which the requests that may be guessed for have
/// guessed too, as many as there are rows for, every fifth of them wrong (`Sched::knowing`).
fn run_late(
    case: &str,
    e: &mut Dyn,
    all: usize,
    asks: &[(Vec<u32>, crate::sched::Reply)],
    last: Last,
    see: See,
    forced: Option<&[Vec<u32>]>,
) -> Result<LateRun> {
    use crate::conv::Gen;
    use crate::sched::Sched;
    let Some((slots, step)) = e.as_step(all)? else { return err(format!("{case}: no scheduler's step")) };
    let mut s = Sched::new(step, slots).keeping(false);
    if see != See::Replies {
        s = s.recording_rows(true).tracing_choices(see == See::Choices);
    }
    if let Some(f) = forced {
        s = s.forcing(f.to_vec());
        if asks.iter().any(|a| !a.1.params.no_draft) {
            s.heads_most(Some(usize::MAX));
            s.knowing(asks.iter().zip(f).map(|(a, t)| a.0.iter().chain(t).copied().collect()).collect());
        }
    }
    let (mut rounds, mut before, mut met) = (Vec::new(), 0, matches!(last, Last::With));
    let got = replies_after(&mut s, asks, 0, |s, i| {
        let mut round = |s: &mut Sched<&mut dyn crate::sched::ModelStep>| -> Result<()> {
            let a = s.stats;
            s.tick()?;
            let b = s.stats;
            rounds.push([b.steps - a.steps, b.rows - a.rows, b.drafts[1] - a.drafts[1], b.prompt - a.prompt, b.pass_tokens - a.pass_tokens]);
            Ok(())
        };
        if i + 2 == asks.len() {
            let mut left = match last {
                Last::With => 0,
                Last::InTrial => asks.len().max(40),
                Last::After(n) => n,
            };
            let trial = matches!(last, Last::InTrial);
            while left > 0 && !(trial && s.in_trial()) {
                round(s)?;
                (left, before) = (left - 1, before + 1);
            }
            if trial && left > 0 {
                round(s)?;
                round(s)?;
                before += 2;
                met = s.in_trial();
            }
        }
        if i + 1 == asks.len() {
            while !s.idle() {
                round(s)?;
            }
        }
        Ok(())
    })?;
    // (an id rises with the requests)
    let mut rows: std::collections::BTreeMap<u64, Vec<(Vec<f32>, Option<Hist>)>> = std::collections::BTreeMap::new();
    for (id, l, c) in s.rows.take().into_iter().flatten() {
        rows.entry(id).or_default().push((l, c));
    }
    Ok(LateRun { got, rounds, before, met, stats: s.stats, rows: rows.into_values().collect() })
}

/// The replies of requests by several adapters, the last of which came while the others decode, with no guess (`mixed`): each is token for token the reply of the same request in the run where every
/// request is by that one adapter (`one`, an adapter each), whose last came after as many rounds. There is no other adapter to be mixed up with there, and its rounds hold the same rows and prompt
/// tokens, one by one, so that what a step's number of rows does to a value's last digits is the same in both; a reply alone says nothing here, for the last one's prompt is read beside the others' rows
/// and a near tie may be taken the other way. The mixed run repeats itself first (`twice`), its replies and its rounds: one that does not could not be compared with anything. 1 where it fails, else 0.
fn late_beside_others(case: &str, which: &str, mixed: &LateRun, twice: &LateRun, one: &[LateRun], own: impl Fn(usize) -> u32) -> usize {
    let n = mixed.got.len();
    let repeats = mixed.got == twice.got && mixed.rounds == twice.rounds;
    let steps = one.iter().filter(|r| r.rounds == mixed.rounds).count();
    let apart: Vec<usize> = (0..n).filter(|&u| mixed.got[u] != one[own(u) as usize].got[u]).collect();
    let ok = repeats && steps == one.len() && apart.is_empty();
    println!(
        "{} {case}: by several adapters with no guess, {which}: {} of {n} replies those of the same requests all by that one adapter, the last after {} rounds in each; {} of {} such runs have the same rounds, row for row; the run by several {} itself",
        if ok { "PASS" } else { "FAIL" },
        n - apart.len(),
        mixed.before,
        steps,
        one.len(),
        if repeats { "repeats" } else { "does not repeat" }
    );
    println!("    its rounds: {}", said(&mixed.rounds));
    for r in one.iter().filter(|r| r.rounds != mixed.rounds) {
        println!("    other rounds: {}", said(&r.rounds));
    }
    for u in apart {
        println!("    reply {u}, adapter {}: {:?} by several, {:?} by it alone", own(u), mixed.got[u], one[own(u) as usize].got[u]);
    }
    !ok as usize
}

/// The rounds of a run in words, equal ones that follow each other together.
fn said(rounds: &[[u64; 5]]) -> String {
    let mut runs: Vec<([u64; 5], usize)> = Vec::new();
    for r in rounds {
        match runs.last_mut() {
            Some((x, n)) if x == r => *n += 1,
            _ => runs.push((*r, 1)),
        }
    }
    let one = |([steps, rows, guesses, came, read], n): &([u64; 5], usize)| {
        let part = |what: &str, x: u64| if x > 0 { format!(", {x} {what}") } else { String::new() };
        format!(
            "{n} of {steps} steps with {rows} rows{}{}{}",
            part("guesses", *guesses),
            part("prompt tokens let in", *came),
            part("read in passes of prompts", *read)
        )
    };
    runs.iter().map(one).collect::<Vec<_>>().join("; ")
}

/// A reply's rows are its own adapter's whichever adapters the requests beside it name: `got`'s tokens given again to all of the requests at once, each by its own adapter, and to all of them by one
/// adapter, for each in turn. The rounds hold the same rows and prompt tokens, so every value of every row a token is chosen from has to have the same bits; the next adapter's rows in their place have
/// to be seen. Then, in figures alone, what the requests beside it do by their number, all by the one adapter: each reply is given again with no other beside it, and of the token whose distance from
/// the best one is moved furthest by that, if by more than a near tie (`CLEAR_LEAD`), the first choice of experts made apart is said. How many failed.
#[allow(clippy::too_many_arguments)]
fn rows_beside_others(
    case: &str,
    which: &str,
    dir: &Path,
    (e, prompts): (&mut Dyn, &[Vec<u32>]),
    got: &[Vec<u32>],
    own: impl Fn(usize) -> u32,
    adapters: u32,
    last: Last,
) -> Result<usize> {
    type Rows = [(Vec<f32>, Option<Hist>)];
    let n = got.len();
    let params = crate::sampler::Params { temperature: 0.0, no_draft: true, ..Default::default() };
    let like = crate::sched::Reply { params, max_new: 0, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let ask = |u: usize, adapter: u32| (prompts[u].clone(), crate::sched::Reply { max_new: got[u].len(), adapter, ..like.clone() });
    let routers = super::routers_of(dir, e)?;
    let mut run = |us: std::ops::Range<usize>, by: &dyn Fn(usize) -> u32, last: Last, see: See| {
        run_late(case, e, prompts.len(), &us.clone().map(|u| ask(u, by(u))).collect::<Vec<_>>(), last, see, Some(&got[us]))
    };
    let others = |a: &Rows, b: &Rows| {
        let same = |x: &[f32], y: &[f32]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
        a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(x, y)| !same(&x.0, &y.0)).count()
    };
    let mixed = run(0..n, &own, last, See::Rows)?;
    let one = (0..=adapters).map(|a| run(0..n, &|_| a, last, See::Rows)).collect::<Result<Vec<_>>>()?;
    let rounds = one.iter().filter(|r| r.rounds == mixed.rounds).count();
    let whole = mixed.rows.len() == n && mixed.rows.iter().zip(got).all(|(r, g)| r.len() == g.len() && !g.is_empty());
    let apart: Vec<usize> = (0..n).map(|u| others(&mixed.rows[u], &one[own(u) as usize].rows[u])).collect();
    let seen = (0..n).filter(|&u| others(&mixed.rows[u], &one[((own(u) + 1) % (adapters + 1)) as usize].rows[u]) > 0).count();
    let ok = whole && rounds == one.len() && apart.iter().all(|&x| x == 0) && seen == n;
    println!(
        "{} {case}: the rows of {which}{}, by several adapters against all by one: {} of {} rows of another value, by reply {apart:?}, in {rounds} of {} runs of the same rounds; {seen} of {n} replies seen \
         where the next adapter's rows are planted",
        if ok { "PASS" } else { "FAIL" },
        if matches!(last, Last::After(_)) { ", as they came" } else { ", all at the start" },
        apart.iter().sum::<usize>(),
        got.iter().map(Vec::len).sum::<usize>(),
        one.len()
    );
    // (each row's distance of the token taken from the best one)
    let behind = |row: &[f32], t: u32| row.iter().copied().fold(f32::NEG_INFINITY, f32::max) - row[t as usize];
    let lone = (0..n).map(|u| run(u..u + 1, &own, Last::With, See::Rows)).collect::<Result<Vec<_>>>()?;
    let gap = |u: usize, at: usize, rows: &Rows| behind(&rows[at].0, got[u][at]);
    let moved = |u: usize, at: usize| (gap(u, at, &one[own(u) as usize].rows[u]) - gap(u, at, &lone[u].rows[0])).abs();
    let most = (0..if whole { n } else { 0 }).flat_map(|u| (0..got[u].len()).map(move |at| (u, at))).max_by(|a, b| moved(a.0, a.1).total_cmp(&moved(b.0, b.1)));
    if let Some((u, at)) = most.filter(|x| moved(x.0, x.1) > CLEAR_LEAD) {
        let beside = &one[own(u) as usize].rows[u];
        let (alone, traced) = (run(u..u + 1, &own, Last::With, See::Choices)?, run(0..n, &|_| own(u), last, See::Choices)?);
        let t = got[u][at];
        println!(
            "    reply {u}, token {at}: {:.5} behind the best with {} others of its own adapter, {:.5} with those of several, {:.5} with none; {} of {} of its rows have other bits with none beside it; the run traced has {} others",
            behind(&beside[at].0, t),
            n - 1,
            behind(&mixed.rows[u][at].0, t),
            behind(&alone.rows[0][at].0, t),
            others(&alone.rows[0], beside),
            beside.len(),
            others(&traced.rows[u], beside)
        );
        let first = match (&alone.rows[0][at].1, &traced.rows[u][at].1) {
            (Some(a), Some(b)) => super::judge::first_apart(routers.as_ref(), a, b)?.0,
            _ => None,
        };
        match first {
            Some(x) => println!(
                "      a prompt of {} tokens; {}, with none beside it and with {} of its own adapter: {}",
                prompts[u].len(),
                if x.near() { "a near tie taken the other way" } else { "a choice apart that is no near tie" },
                n - 1,
                x.words()
            ),
            None => println!("      no choice of experts made apart was seen"),
        }
    }
    Ok(!ok as usize)
}

/// What each adapter (0: the model) makes of every prompt with no guess: its replies alone, those with every prompt at once by that same adapter, and how far each adapter puts another's reply alone
/// behind (`behind_by_each`): `behind[a][b][u]` is the one of adapter `a` to prompt `u`, by adapter `b`.
struct ByAdapter {
    alone: Vec<Vec<Vec<u32>>>,
    together: Vec<Vec<Vec<u32>>>,
    behind: Vec<Vec<Vec<(f32, usize)>>>,
}

/// The adapters that prompt `u` tells from adapter `a`, by `ByAdapter::behind`: each puts the other's reply further behind than a near tie (`CLEAR_LEAD`). Two adapters that reply the same, or whose
/// replies part at a near tie, are told apart by no score: what the one replied is as good as the other's.
fn told(behind: &[Vec<Vec<(f32, usize)>>], a: usize, u: usize) -> Vec<usize> {
    (0..behind.len()).filter(|&b| b != a && behind[a][b][u].0.min(behind[b][a][u].0) > CLEAR_LEAD).collect()
}

/// A reply by the scores: how far its own adapter puts it behind and at which token, and the one that puts it the least far behind of the adapters told from its own.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scored {
    reply: usize,
    own: (f32, usize),
    other: usize,
    least: f32,
}

impl Scored {
    /// Whether the reply is its own adapter's: less than half as far behind by it as by any other.
    fn right(&self) -> bool {
        2.0 * self.own.0 < self.least
    }
}

/// The first `n` replies that are `behind` by each adapter, each scored against the adapters `told` from its own; none for a reply where there is no such adapter.
fn scored(n: usize, behind: impl Fn(usize, usize) -> (f32, usize), own: impl Fn(usize) -> u32, told: impl Fn(usize, usize) -> Vec<usize>) -> Vec<Scored> {
    let one = |u: usize| {
        let mine = own(u) as usize;
        let (other, least) = told(mine, u).into_iter().map(|a| (a, behind(a, u).0)).min_by(|x, y| x.1.total_cmp(&y.1))?;
        Some(Scored { reply: u, own: behind(mine, u), other, least })
    };
    (0..n).filter_map(one).collect()
}

/// Each of the replies `got` is its own adapter's, guesses or not, by what each adapter makes with none (`by`) and the adapter `own(u)` that request `u` named. Where the steps' rows have the bits of their
/// own passes (`held`) the reply is that one, token for token: the one alone for one request, the one together for several, whose prompts are read in one pass and round otherwise there than alone, with
/// adapters or none. Beside that the scores say whose each reply is (`scored`): the token its own adapter puts furthest behind the best is less than half as far behind as the one any other adapter does
/// that the prompt tells from it (`told`). (How far a reply goes on like one adapter's or another's tells nothing: where two tokens are a near tie, either may be taken, and another adapter's reply may
/// well go on with the same one.) Then the reply of an adapter told from its own in the place of each, every one of which has to be seen. How many failed.
fn of_their_adapters(
    case: &str,
    which: &str,
    (e, prompts): (&mut Dyn, &[Vec<u32>]),
    got: &[Vec<u32>],
    by: &ByAdapter,
    own: impl Fn(usize) -> u32,
    held: bool,
) -> Result<usize> {
    let (n, of) = (got.len(), if got.len() == 1 { &by.alone } else { &by.together });
    let same = |by: &[Vec<Vec<u32>>]| got.iter().enumerate().filter(|(u, g)| **g == by[own(*u) as usize][*u]).count();
    let (whole, as_alone) = (same(of), same(&by.alone));
    let behind = behind_by_each(e, prompts, got, by.alone.len())?;
    let told = |a: usize, u: usize| told(&by.behind, a, u);
    let judged = scored(n, |a, u| behind[a][u], &own, told);
    let right = judged.iter().filter(|x| x.right()).count();
    let ok = right == judged.len() && (whole == n || !held);
    // (the replies that no score tells are held by the bits of the rows alone: `rows_beside_others`, `rows_beside_guesses`)
    println!(
        "{} {case}: as many guesses as pay with adapters, {which}: {whole} of {n} replies those of their own adapter with no other beside it, {as_alone} of {n} the one alone; {right} of the {} that the scores tell are their own adapter's, no token of any reply more than {:.5} behind the best by its own",
        match ok {
            true if judged.is_empty() => "COUNTED",
            true => "PASS",
            false => "FAIL",
        },
        judged.len(),
        (0..n).map(|u| behind[own(u) as usize][u].0).fold(0f32, f32::max)
    );
    for x in judged.iter().filter(|x| !x.right()) {
        println!(
            "    reply {}: token {} is {:.5} behind the best by its own adapter {}, and no token more than {:.5} by adapter {}",
            x.reply,
            x.own.1,
            x.own.0,
            own(x.reply),
            x.least,
            x.other
        );
    }
    if judged.is_empty() {
        return Ok(!ok as usize);
    }
    let wrong = |u: usize| told(own(u) as usize, u).first().copied().unwrap_or(own(u) as usize);
    let planted = scored(n, |a, u| by.behind[wrong(u)][a][u], &own, told);
    let missed = planted.iter().filter(|x| x.right()).count();
    println!(
        "{} {case}: another adapter's replies planted in their place, {which}: {} of {} are seen",
        if missed == 0 { "PASS" } else { "FAIL" },
        planted.len() - missed,
        planted.len()
    );
    Ok(!ok as usize + (missed > 0) as usize)
}

/// The rows of steps that hold guesses beside the tokens of several adapters' requests are each its own adapter's. Only the model's own requests are guessed for (a request with an adapter has no guesses),
/// and `rows_beside_others` guesses nothing: so no step of its has more rows than requests. Here `got`'s tokens are given again to all of the requests at once, and the model's own are guessed from them,
/// every guess that has a row, some right and some wrong. Then the same once more for each adapter in the place of every other one. A step of the two runs differs in the adapter of some rows and in nothing
/// else, so every value of the rows of the model's requests and of those by that one adapter has to have the same bits; the rows of the requests whose adapter was changed have to be seen. Where the requests
/// have a step of more than `EXACT_ROWS` rows, one has to have run. How many failed.
fn rows_beside_guesses(
    case: &str,
    which: &str,
    (e, prompts): (&mut Dyn, &[Vec<u32>]),
    got: &[Vec<u32>],
    own: impl Fn(usize) -> u32,
    adapters: u32,
) -> Result<usize> {
    use crate::dynamic::EXACT_ROWS;
    let n = got.len();
    let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
    let mut run = |by: &dyn Fn(usize) -> u32| {
        let like = |u: usize| crate::sched::Reply {
            params: params.clone(),
            max_new: got[u].len(),
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: by(u),
        };
        run_late(case, e, prompts.len(), &(0..n).map(|u| (prompts[u].clone(), like(u))).collect::<Vec<_>>(), Last::With, See::Rows, Some(got))
    };
    let mixed = run(&own)?;
    let one = (1..=adapters).map(|a| run(&|u| if own(u) == 0 { 0 } else { a })).collect::<Result<Vec<_>>>()?;
    let differ = |u: usize, r: &LateRun| {
        let same = |x: &[f32], y: &[f32]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
        mixed.rows[u].len().abs_diff(r.rows[u].len()) + mixed.rows[u].iter().zip(&r.rows[u]).filter(|(x, y)| !same(&x.0, &y.0)).count()
    };
    let whole = |r: &LateRun| r.rows.len() == n && r.rows.iter().zip(got).all(|(r, g)| r.len() == g.len());
    if !whole(&mixed) || !one.iter().all(whole) {
        println!("FAIL {case}: the rows of steps with guesses, {which}: a run has not a row for every token of its replies");
        return Ok(1);
    }
    let rounds = one.iter().filter(|r| r.rounds == mixed.rounds).count();
    let (mut kept, mut apart, mut changed, mut seen) = (0, 0, 0, 0);
    for (r, a) in one.iter().zip(1..) {
        for u in 0..n {
            match own(u) == 0 || own(u) == a {
                true => (kept, apart) = (kept + r.rows[u].len(), apart + differ(u, r)),
                false => (changed, seen) = (changed + 1, seen + (differ(u, r) > 0) as usize),
            }
        }
    }
    // (a round's rows and its guesses' rows)
    let sizes: Vec<u64> = mixed.rounds.iter().filter(|r| r[2] > 0).map(|r| r[1] + r[2]).collect();
    let (most, large) = (sizes.iter().max().copied().unwrap_or(0), sizes.iter().filter(|&&r| r > EXACT_ROWS as u64).count());
    let guessed = (0..n).filter(|&u| own(u) == 0).count() * crate::sched::ModelStep::head_most(e);
    let due = crate::sched::ModelStep::draft_rows(e, n, false).min(n + guessed) > EXACT_ROWS;
    let ok = rounds == one.len() && apart == 0 && seen == changed && (guessed == 0 || !sizes.is_empty()) && (large > 0 || !due);
    println!(
        "{} {case}: the rows of steps with guesses, {which}, by several adapters against one in the others' place: {apart} of {kept} rows of another value, in {rounds} of {} runs of the same rounds; {} rounds with guesses, of {most} rows at the most, {large} of more than {EXACT_ROWS}{}; {seen} of {changed} replies seen whose adapter was changed",
        if ok { "PASS" } else { "FAIL" },
        one.len(),
        sizes.len(),
        if due { "" } else { " (these requests have no such step)" }
    );
    Ok(!ok as usize)
}

/// How far the replies `got` to the first of `prompts` are from those each of the `adapters` adapters (0: the model) would make: for each adapter and each reply the most that a token of it is behind the
/// best one of its row, and which token that is; the rows made by that adapter, at the reply's own tokens, with no guess and with no other request beside it, whose rows would move a value's last
/// digits in the reference too.
fn behind_by_each(e: &mut Dyn, prompts: &[Vec<u32>], got: &[Vec<u32>], adapters: usize) -> Result<Vec<Vec<(f32, usize)>>> {
    use crate::conv::Gen;
    let behind = |(row, _): &(Vec<f32>, Option<Hist>), t: u32| {
        let d = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) - row[t as usize];
        if d.is_nan() {
            f32::INFINITY
        } else {
            d
        }
    };
    (0..adapters)
        .map(|a| {
            let params = crate::sampler::Params { temperature: 0.0, no_draft: true, ..Default::default() };
            let reply = crate::sched::Reply {
                params,
                max_new: got[0].len(),
                ignore_eos: true,
                logprobs: None,
                stop_ids: Vec::new(),
                progress: false,
                adapter: a as u32,
            };
            let mut one = |(p, g): (&Vec<u32>, &Vec<u32>)| -> Result<(f32, usize)> {
                let Some((slots, step)) = e.as_step(prompts.len())? else { return err("no scheduler's step") };
                let s = served_at_once(step, slots, std::slice::from_ref(p), &reply, false, false, Some(std::slice::from_ref(g)))?.0.remove(0);
                if s.tokens != *g || s.rows.len() != g.len() {
                    return err(format!("a reply made again at its own tokens has {} of them and {} rows, not {}", s.tokens.len(), s.rows.len(), g.len()));
                }
                Ok(s.rows.iter().zip(g).enumerate().map(|(i, (row, &t))| (behind(row, t), i)).fold((0f32, 0), |m, x| if x.0 > m.0 { x } else { m }))
            };
            prompts.iter().zip(got).map(&mut one).collect()
        })
        .collect()
}

/// Replies that end at the last places of a context, with guesses in the steps' rows up to there (`users_guessed`): the engine `e` of a short context, one sequence and `users` at once, the replies
/// ending where the last token fills the context and one and two before it, then the same prompts asked for more than the context holds, which the scheduler ends one token after it. Guessed from the
/// replies themselves, so that the guesses run to the end of each. The replies are those with no guesses: held where the steps' rows are their own passes' (`exact`: of one alone, of all at once), else counted. One sequence alone
/// whose step has no row for a guess drafts by itself, not from what it is given: its replies are held the same, and no guess has to be kept; nor where a step of all `users` has no row for one. How many failed.
pub(super) fn guessed_to_the_end(case: &str, e: &mut Dyn, users: usize, k: Option<usize>, [one_exact, exact]: [bool; 2]) -> Result<usize> {
    use crate::conv::Gen;
    let (ctx, tokens, vocab) = (crate::sched::ModelStep::window(e), 32, e.desc().vocab as u32);
    if k.is_some() && e.serve_rows(users)?.unwrap_or(0) < users {
        return err(format!("{case}: not {users} sequences at once beside its draft head"));
    }
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    // (whether a step of one sequence and one of them all have a row for a guess)
    let rides_of = |n: usize| step.draft_rows(n, false) > n;
    let (rides_alone, rides_together) = (rides_of(1), k.is_none() || rides_of(users));
    let mut s = crate::sched::Sched::new(step, slots).keeping(false);
    if k.is_some() {
        s.heads_most(k);
    }
    let prompts: Vec<Vec<u32>> =
        (0..users).map(|u| (0..(ctx - tokens - u % 3) as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect()).collect();
    let mut fails = 0;
    for (max_new, said) in [(tokens, "to their context's last places"), (tokens + 8, "past their context's end")] {
        let reply = |no_draft: bool| crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, no_draft, ..Default::default() },
            max_new,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        for n in if users > 1 { vec![1, users] } else { vec![1] } {
            // (one alone: each of the three ends in turn)
            let groups: Vec<&[Vec<u32>]> = if n == 1 { prompts.chunks(1).take(3).collect() } else { vec![&prompts[..]] };
            let (mut same, mut of, before) = (0, 0, s.stats.drafts);
            for ps in groups {
                let plain = replies_at_once(&mut s, ps, &reply(true), 0, 0)?;
                s.knowing(ps.iter().zip(&plain).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
                let got = replies_at_once(&mut s, ps, &reply(false), 0, 0)?;
                s.knowing(Vec::new());
                if let Some(r) = got.iter().zip(ps).find(|(r, p)| r.len() != max_new.min(ctx + 1 - p.len())) {
                    return err(format!("{case}: a reply of {} tokens to a prompt of {} in a context of {ctx}, asked for {max_new}", r.0.len(), r.1.len()));
                }
                (same, of) = (same + got.iter().zip(&plain).filter(|(a, b)| a == b).count(), of + ps.len());
            }
            let kept = s.stats.drafts[2] - before[2];
            let rides = if n > 1 { rides_together } else { rides_alone };
            // (the guesses are given: none kept is no check, where the replies are held as where they are counted)
            let word = match (same == of, if n == 1 { one_exact } else { exact }) {
                _ if kept == 0 && rides => "FAIL",
                (true, _) if kept == 0 => "NOT GUESSED",
                (true, _) => "PASS",
                (false, true) => "FAIL",
                (false, false) => "COUNTED",
            };
            fails += (word == "FAIL") as usize;
            println!(
                "{word} {case}: guessed {said}, {n} at once in a context of {ctx}: {same} of {of} replies those with no drafts, {kept} of {} drafts kept{}",
                s.stats.drafts[1] - before[1],
                match (rides, n > 1) {
                    (true, _) => "",
                    (false, true) => " (a step of all of them has no row for a guess)",
                    (false, false) => " (no places for one row's guesses here: one alone drafts by itself)",
                }
            );
        }
    }
    Ok(fails)
}

/// What the engine makes for a draft head that follows a server's sequences, and what a plan counts for it (`Dyn::head_made`), at a server's own sizes: a prompt's piece of 2,048 tokens, whose activations
/// are the most of it, and the most rows a step has, whose logits and decode are the most of it where the piece is short. A plan that counts less fills the GPU's reserve, so more made than counted fails.
pub(super) fn head_is_counted(case: &str, dir: &Path, o: &DynOpts, k: usize) -> Result<usize> {
    use crate::conv::Gen;
    let mut fails = 0;
    let sizes = [(crate::plan::LOSSY_CHUNK, 1), (crate::plan::LOSSY_CHUNK, 4), (crate::plan::LOSSY_CHUNK, 64), (64, 64)];
    for (chunk, users) in sizes.into_iter().skip(KEYLESS.contains(&case) as usize) {
        let mut e = load_drafting_dyn(case, dir, &DynOpts { chunk, ctx: 2 * crate::plan::LOSSY_CHUNK, ..*o }, k.max(crate::plan::HEAD_GUESSES))?;
        let Some(users) = e.as_step(users)?.map(|x| x.0) else { return err(format!("{case}: no scheduler's step")) };
        let Some((made, counted)) = e.head_made(users) else { return err(format!("{case}: no draft head that follows {users} sequences")) };
        let kib = |b: u64| b as f64 / 1024.0;
        println!(
            "{} {case}: the draft head's and a step's rows' buffers for {users} users and pieces of {chunk} tokens, {:.0} KiB, of {:.0} the plan counts",
            if made <= counted { "PASS" } else { "FAIL" },
            kib(made),
            kib(counted)
        );
        fails += (made > counted) as usize;
    }
    Ok(fails)
}

/// A draft head that follows four sequences with room for the logits of two rows: the pass that asks for more ends in the error (`LogitRows::at`), with nothing written past the room.
fn head_past_its_room(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::conv::Gen;
    let mut e = load_drafting_dyn(case, dir, o, crate::plan::HEAD_GUESSES)?;
    let vocab = e.desc().vocab as u32;
    if e.as_step(4)?.is_none_or(|x| x.0 < 4) {
        return err(format!("{case}: no scheduler's step for four sequences"));
    }
    e.head_logits_for(2)?;
    let Some((slots, step)) = e.as_step(4)? else { return err(format!("{case}: no scheduler's step")) };
    let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
    let like = crate::sched::Reply { params, max_new: 24, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let asks: Vec<_> = (0..4u32).map(|u| ((0..9).map(|i| 3 + (i * 7919 + u * 104_729) % (vocab - 3)).collect(), like.clone())).collect();
    let said = match replies_of(&mut crate::sched::Sched::new(step, slots).keeping(false), &asks, 0, 0) {
        Ok(_) => "no error".to_string(),
        Err(e) => e.to_string(),
    };
    let ok = said.contains("have room for 2");
    println!("{} {case}: a draft head that follows four sequences with room for the logits of two rows: {said}", if ok { "PASS" } else { "FAIL" });
    Ok(!ok as usize)
}

/// A draft head that makes only the keys and values of the rows no guess is asked at (`follow::Brief`) against the same head running every row whole: after the prompts of three sequences, read in pieces
/// of 64, 512 and 2,048 tokens (one sequence's alone, then two sequences' together), and after a step whose rows carry guesses, its keys and values byte for byte. No prompt ends where a block of keys
/// does. Its guesses are counted beside the whole head's (a prompt's last row attends as a step's row does, whose sums may be others in the last place) and have to be the same when it runs again.
fn head_keys_are_whole(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::sched::{Followed, ModelStep, PrefillJob, Row};
    let k = crate::plan::HEAD_GUESSES;
    let mut fails = 0;
    for chunk in [64, 512, crate::plan::LOSSY_CHUNK] {
        let lens = [chunk + chunk / 2 + 5, chunk / 2 + 3, chunk / 4 + 9];
        // (of each sequence its positions' keys and values; the guesses; the texts)
        type Ran = (Vec<Vec<Vec<u8>>>, Vec<Vec<Vec<u32>>>, Vec<Vec<u32>>);
        let ran = |whole: bool| -> Result<Ran> {
            let mut e = load_drafting_dyn(case, dir, &DynOpts { chunk, ctx: 2 * chunk + 64, ..*o }, k)?;
            if whole {
                e.head_reads_whole();
            }
            if e.serve_rows(lens.len())?.is_none_or(|n| n < lens.len()) {
                return err(format!("{case}: no scheduler's step for {} sequences", lens.len()));
            }
            let vocab = e.desc().vocab;
            let slots: Vec<[i32; 1]> = (0..lens.len() as i32).map(|s| [s]).collect();
            let mut texts: Vec<Vec<u32>> =
                lens.iter().enumerate().map(|(u, &n)| (0..n).map(|i| ((i * 7919 + u * 104_729) % (vocab - 3) + 3) as u32).collect()).collect();
            let (mut keys, mut guesses) = (Vec::new(), Vec::new());
            // (the pieces of a pass: the sequence, its first token's position, and the tokens)
            let alone = (0..lens[0]).step_by(chunk).map(|at| vec![(0, at, chunk.min(lens[0] - at))]);
            for pass in alone.chain([vec![(1, 0, lens[1]), (2, 0, lens[2])]]) {
                for &(u, at, n) in &pass {
                    e.grow(slots[u][0], at + n)?;
                }
                let jobs: Vec<PrefillJob> =
                    pass.iter().map(|&(u, at, n)| PrefillJob { pages: &slots[u], start: at, tokens: &texts[u][at..at + n], last: at + n == lens[u] }).collect();
                let chosen = e.prefill_many(&jobs)?;
                drop(jobs);
                for (&(u, ..), s) in pass.iter().zip(&chosen) {
                    texts[u].extend(s.iter().map(|s| s.token));
                }
                let seqs: Vec<Followed> = pass
                    .iter()
                    .map(|&(u, at, n)| Followed {
                        slot: slots[u][0],
                        pos: at,
                        next: &texts[u][at + 1..at + n + 1],
                        guesses: if at + n == lens[u] { k } else { 0 },
                    })
                    .collect();
                guesses.push(e.follow(&seqs)?);
            }
            // (a step whose rows carry guesses, some tokens and not the head's: another guess would be another text, whose keys say nothing of the pass)
            let ahead: Vec<Vec<u32>> = (0..lens.len()).map(|u| (0..k - u % 2).map(|i| ((u * 31 + i * 17 + 5) % vocab) as u32).collect()).collect();
            for (u, a) in ahead.iter().enumerate() {
                e.grow(slots[u][0], lens[u] + 1 + a.len())?;
            }
            let rows: Vec<Row> = (0..lens.len()).map(|u| Row { drafts: &ahead[u], ..Row::new(texts[u][lens[u]], lens[u], &slots[u]) }).collect();
            let out = ModelStep::decode(&mut e, &rows)?;
            let mut row = 0;
            for (u, a) in ahead.iter().enumerate() {
                // (each guess as the text's next token, whatever the model would have kept, so that the head reads every row)
                texts[u].extend(a.iter().copied().chain([out[row + a.len()].token]));
                row += 1 + a.len();
            }
            let seqs: Vec<Followed> =
                (0..lens.len()).map(|u| Followed { slot: slots[u][0], pos: lens[u], next: &texts[u][lens[u] + 1..], guesses: k - u % 2 }).collect();
            guesses.push(e.follow(&seqs)?);
            for (u, t) in texts.iter().enumerate() {
                keys.push(e.head_kv(u, t.len() - 1, false)?);
            }
            Ok((keys, guesses, texts))
        };
        let (brief, again, whole) = (ran(false)?, ran(false)?, ran(true)?);
        let bytes: usize = whole.0.iter().flatten().map(Vec::len).sum();
        let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
        let apart: usize = brief.0.iter().flatten().zip(whole.0.iter().flatten()).map(|(a, b)| differ(a, b)).sum();
        let of = |g: &[Vec<Vec<u32>>]| g.iter().flatten().flatten().copied().collect::<Vec<u32>>();
        let (a, b) = (of(&brief.1), of(&whole.1));
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        let good = apart == 0 && bytes > 0 && !a.is_empty() && brief == again && brief.2 == whole.2;
        println!(
            "{} {case}: the draft head's keys and values of prompts of {lens:?} tokens in pieces of {chunk} and of a step with guesses, only what is read again made of a row: {apart} of {bytes} bytes \
             another than with every row whole; {same} of {} guesses the same; run again it is {}",
            if good { "PASS" } else { "FAIL" },
            b.len(),
            if brief == again { "the same" } else { "ANOTHER" }
        );
        // (where they part: before a prompt's end the pass over the prompt made another row, from there on the step with guesses did, or its text was another)
        for (u, (a, b)) in brief.0.iter().zip(&whole.0).enumerate() {
            let at: Vec<usize> = (0..a.len().max(b.len())).filter(|&p| a.get(p) != b.get(p)).collect();
            if let (Some(first), Some(last)) = (at.first(), at.last()) {
                let before = at.iter().filter(|&&p| p < lens[u]).count();
                println!(
                    "     sequence {u}, a prompt of {}: {} positions apart, {before} of them the prompt's, the first at {first}, the last at {last}; its text is {}",
                    lens[u],
                    at.len(),
                    if brief.2[u] == whole.2[u] { "the same" } else { "ANOTHER" }
                );
            }
        }
        fails += !good as usize;
    }
    Ok(fails)
}

/// The blocks of a conversation sent to the computer's memory, as a server keeps them there by default, and brought back into pools whose every byte was made zero meanwhile: the draft head's keys and
/// values are in them beside the model's, byte for byte. The replies would not say so: a guess made from wrong keys is refused, and the reply is what it was. How many failed (1 or none).
pub(super) fn head_comes_back(case: &str, dir: &Path, o: &DynOpts) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sched::{Followed, ModelStep, PrefillJob};
    let (chunk, n) = (64, 192);
    let mut e = load_drafting_dyn(case, dir, &DynOpts { chunk, ctx: 512, ..*o }, crate::plan::HEAD_GUESSES)?;
    // (a recurrent model goes on from the states kept at the end of a chunk)
    e.ask_state_every(chunk);
    if e.as_step(2)?.is_none_or(|x| x.0 < 2) {
        return err(format!("{case}: no scheduler's step for two sequences"));
    }
    e.host_spill(1 << 28);
    let vocab = e.desc().vocab;
    let text: Vec<u32> = (0..=n).map(|i| ((i * 7919) % (vocab - 3) + 3) as u32).collect();
    let keys = crate::kv::block_names(crate::kv::block_root(0), &text[..n], &[]);
    for at in (0..n).step_by(chunk) {
        e.grow(0, at + chunk)?;
        e.prefill_many(&[PrefillJob { pages: &[0], start: at, tokens: &text[at..at + chunk], last: at + chunk == n }])?;
        e.follow(&[Followed { slot: 0, pos: at, next: &text[at + 1..at + chunk + 1], guesses: 0 }])?;
        e.name(0, at / 16, &keys[at / 16..(at + chunk) / 16])?;
    }
    // (what a later pass reads: a layer's keys before its window stay where they were, and are not brought back)
    let went = e.head_kv(0, n, true)?;
    e.host_save(&keys)?;
    let blocks: Vec<_> = e.host_spilled().into_iter().map(|(k, b)| (k, std::sync::Arc::new(b))).collect();
    e.release(&[0])?;
    e.forget_pools()?;
    let back = e.adopt_host(1, &keys, &blocks)?.unwrap_or(0);
    let came = e.head_kv(1, back, true)?;
    let (all, same) = (went.iter().map(Vec::len).sum::<usize>(), went.iter().flatten().zip(came.iter().flatten()).filter(|(a, b)| a == b).count());
    let kept = went.iter().filter(|p| !p.is_empty()).count();
    let good = back == n && all > 0 && went == came && went.iter().flatten().any(|&b| b != 0);
    println!(
        "{} {case}: a conversation of {n} tokens sent to the computer's memory in {} blocks and brought back to {back}: {same} of the {all} bytes of the draft head's keys and values that a later pass reads, of {kept} positions, those that went",
        if good { "PASS" } else { "FAIL" },
        blocks.len()
    );
    Ok(!good as usize)
}

/// `users_looked_up` of one case, or of the model in `dir`; `worded`: its prompts stretches of the bench's passage.
fn users_guessed(case: &str, level: &str, users: usize, tokens: usize, who: By, dir: Option<&Path>, worded: bool) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::{Reply, Sched};
    // (the tokens between two boundaries where states are kept)
    const BOUNDARY: usize = 64;
    let o = DynOpts { ctx: 2048, ..dyn_opts(level_layout(level)?) };
    let load = |chunk: usize| -> Result<Dyn> {
        match dir {
            Some(d) => load_dyn(case, d, &DynOpts { chunk, ..o }, level),
            None => Ok(random_dyn_with(case, level, "lookupcheck", &DynOpts { chunk, ..o })?.0),
        }
    };
    let mut e = load(o.chunk)?;
    // (the prompts are of lengths that one pass holds together (`sched::PROMPTS_TOGETHER`), where there are such: at once they are all read before a row decodes. One that is read
    // in the next pass is beside the rows of the others, as many as they drafted, and such a pass's rows are not their own passes' to the bit, whatever drafts)
    let length = |u: usize, by: usize| if worded { 52 + by * u } else { 3 * (7 + by * u) + 3 };
    let words = |by: usize| (0..users).map(|u| length(u, by)).sum::<usize>();
    let by = (1..=if worded { 9 } else { 5 }).rev().find(|&by| words(by) <= crate::sched::PROMPTS_TOGETHER).unwrap_or(1);
    let one_pass = words(by) <= crate::sched::PROMPTS_TOGETHER;
    if crate::dynamic::rides(e.desc()) {
        // (a pass that holds every prompt whole)
        let words = words(by);
        drop(e);
        let chunk = (words + users).next_power_of_two().max(o.chunk);
        e = load(chunk)?;
        e.ask_prompts_together(chunk);
    }
    if let Some(why) = e.lookup_refusal().filter(|_| !matches!(who, By::Head(_))) {
        println!("NOT DRAFTED {case} at {level}: {why}");
        return Ok(());
    }
    let vocab = e.desc().vocab as u32;
    // (each prompt a stretch of tokens said three times, then its first few again: a lookup finds the rest)
    let text = dir.filter(|_| worded).map(|d| crate::tok::Tok::load(d)?.encode(crate::bench::PASSAGE)).transpose()?;
    let prompts: Vec<Vec<u32>> = (0..users)
        .map(|u| {
            if let Some(t) = &text {
                let part: Vec<u32> = (0..length(u, by) - 12).map(|i| t[(31 * u + i) % t.len()]).collect();
                return part.iter().chain(&part[..12]).copied().collect();
            }
            let part: Vec<u32> = (0..(7 + by * u) as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect();
            part.iter().chain(&part).chain(&part).chain(&part[..3]).copied().collect()
        })
        .collect();
    let greedy = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    // (the model's own replies, undrafted)
    let want = prompts.iter().map(|p| e.reply(p, &greedy, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?;
    // (the same model with no head: what requests that draw are held to, each alone and all at once. An engine that drops a step's draws gives the likeliest tokens to a request that turns drafting off
    // too, so its own replies would hold nothing)
    let headed = matches!(who, By::Head(_));
    // (beside a head that goes on from every row's state a prompt's pass runs all its rows to the end, so here too: else its last row is made by the kernels of a few rows, whose last bits are others, and
    // a draw near a border is another token)
    if headed && !KEYLESS.contains(&case) {
        e.few.way.set(crate::dynamic::read_rows::Way::Whole);
    }
    // (the model's own replies by whole passes too: where a prompt's likeliest two tokens lie within the last bits of each other, the two ways give two replies, each the model's own)
    let whole = match headed && !KEYLESS.contains(&case) {
        true => prompts.iter().map(|p| e.reply(p, &greedy, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?,
        false => Vec::new(),
    };
    // (requests whose draws a step can make itself, then those whose draws the host makes, each kind of them apart: one request of the host's among them has the host draw for all. The rows that a penalty or a
    // grammar changes are a step's too, unless GLYD_ENGINE_LAY_ROWS=0)
    let drawing: Vec<Vec<(&str, (Vec<u32>, Reply))>> = match headed {
        true => {
            let kinds = drawing_requests(vocab as usize, &e.desc().eos, &greedy)?;
            let of = |kinds: &[(&'static str, Reply)]| prompts.iter().zip(kinds.iter().cycle()).map(|(p, (name, r))| (*name, (p.clone(), r.clone()))).collect();
            kinds.chunks(2).map(of).collect()
        }
        false => Vec::new(),
    };
    let asks: Vec<Vec<(Vec<u32>, Reply)>> = drawing.iter().map(|g| g.iter().map(|d| d.1.clone()).collect()).collect();
    // (each request alone, then all of a kind at once; and how many tokens the steps drew)
    let drawn = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, g: usize| -> Result<([Vec<Vec<u32>>; 2], u64)> {
        let before = s.by_step;
        let alone = asks[g].iter().map(|a| Ok(replies_of(s, std::slice::from_ref(a), 0, 0)?.remove(0))).collect::<Result<_>>()?;
        let once = replies_of(s, &asks[g], 0, 0)?;
        Ok(([alone, once], s.by_step - before))
    };
    let mut fails = 0usize;
    // (how replies to requests that draw stand against those of the same seeds they are held to; `held`: how many tokens of each are to be the same)
    let compare = |g: usize, what: &str, got: &[Vec<u32>], from: &[Vec<u32>], held: usize| -> usize {
        let mut early = false;
        let apart: Vec<String> = (0..users)
            .filter(|&u| got[u] != from[u])
            .map(|u| {
                let at = got[u].iter().zip(&from[u]).take_while(|(a, b)| a == b).count();
                early |= at < held;
                format!("{} from token {at} on ({:?}, not {:?})", drawing[g][u].0, got[u].get(at), from[u].get(at))
            })
            .collect();
        // (a reply that is the likeliest tokens was not drawn, whatever bits the rows have)
        let likeliest = (0..users).filter(|&u| got[u] == want[u]).count();
        let bad = likeliest > 0 || early;
        println!(
            "{} {case}: requests that draw, {what}: {} of {users} replies those of the same seeds{}{}",
            match (apart.is_empty() && !bad, bad) {
                (true, _) => "PASS",
                (false, true) => "FAIL",
                (false, false) => "COUNTED",
            },
            users - apart.len(),
            if apart.is_empty() { String::new() } else { format!("; apart: {}", apart.join("; ")) },
            if likeliest > 0 { format!("; {likeliest} are the likeliest tokens, not drawn") } else { String::new() }
        );
        if bad {
            apart.len().max(likeliest)
        } else {
            0
        }
    };
    let bare: Vec<[Vec<Vec<u32>>; 2]> = if headed {
        // (no head: the host's draws, which every other way is held to; and the steps' own, launched ahead of each other, where neither a head nor a guess has a part)
        let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, slots).keeping(false).overlapping(false);
        let host = [drawn(&mut s, 0)?, drawn(&mut s, 1)?];
        if host[0].1 + host[1].1 > 0 {
            return err(format!("{case}: a step drew where the host was to"));
        }
        drop(s);
        let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let (own, n) = drawn(&mut Sched::new(step, slots).keeping(false).overlapping(true), 0)?;
        println!("  {case}: {n} tokens drawn by steps launched ahead, no guess");
        fails += compare(0, "alone, no guess, the step's draws against the host's", &own[0], &host[0].0[0], usize::MAX);
        fails += compare(0, "at once, no guess, the step's draws against the host's", &own[1], &host[0].0[1], if e.rows_exact() { usize::MAX } else { 0 });
        host.into_iter().map(|h| h.0).collect()
    } else {
        Default::default()
    };
    // (matches of one token too: rounds at most steps, most of their drafts not kept, some kept, so that both ways of a round are run; or a draft model)
    let how = who.name();
    if let (By::Head(k), Some(dir)) = (who, dir) {
        let chunk = crate::sched::ModelStep::chunk(&e);
        drop(e);
        e = load_drafting_dyn(case, dir, &DynOpts { chunk, ..o }, k)?;
    } else if who == By::Model {
        let d = match random_dyn_with(case, "wren", "draftcheck", &DynOpts { ctx: 1024, ..dyn_opts(level_layout("wren")?) }) {
            Ok((d, _)) => d,
            Err(x) => {
                println!("  {case}: no draft model at wren ({}): the model at {level} again", x.msg);
                random_dyn_with(case, level, "draftcheck", &o)?.0
            }
        };
        let dm = crate::dynamic::DraftModel::new(d, "the random model", vocab as usize, crate::dynamic::VERIFY_ROWS).map_err(Error)?;
        e.set_drafter(Some(Box::new(dm))).map_err(Error)?;
    } else {
        e.set_lookup(Some(crate::draft::PromptLookup { min: 1, max: 32 })).map_err(Error)?;
    }
    let (own_bits, states) = (e.rows_exact(), e.can_mark());
    if states {
        e.ask_state_every(BOUNDARY);
    }
    // (first of all, with its planted fault: whatever fails later does not hide whether this check sees it)
    if let (By::Head(k), Some(dir), false) = (who, dir, worded || KEYLESS.contains(&case)) {
        fails += super::follow_alone::guesses_as_alone(case, dir, &o, k)?;
    }
    if headed {
        if e.serve_rows(users)?.unwrap_or(0) < users {
            return err(format!("{case} at {level}: not {users} sequences at once beside its draft head"));
        }
        if !e.head_follows() {
            return err(format!("{case} at {level}: its draft head does not follow the scheduler's steps"));
        }
    }
    let (bits, few) = (e.exact_rows_most(), e.few_rows_most());
    // (the guesses a step of all of them has room for in the plan: `plan::guess_places`, which counts the steps of fewer users too)
    let blocks = BLOCK_CASES.contains(&case);
    let most = crate::dynamic::guess_rows(e.desc(), blocks).min(crate::sched::ModelStep::chunk(&e));
    let each = if let (By::Head(k), true) = (who, blocks) { k } else { crate::plan::HEAD_GUESSES };
    let planned = crate::plan::guess_places(users, most, each, crate::dynamic::copies_alone(e.desc())).min(most.saturating_sub(users));
    let (places, wide) = (if headed { e.head_beside(users) } else { 0 }, e.has_experts() || blocks || e.wide_steps());
    // (the most rows of a step with guesses of the head, the sequences' own among them)
    let guessed = if wide { e.guess_rows_most() } else { few };
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    if headed {
        // (a head beside experts, a block draft model, or a head on a GPU that takes every guess, has a row for every guess the plan keeps a place for, in a step of all the users too; else within the rows of
        // a pass of few. The plan's places are those of the step that guesses most, which may be one of fewer users: a step of all of them has the rows they leave)
        let (rows, due) = (step.draft_rows(users, false).saturating_sub(users), places.min(guessed.saturating_sub(users)));
        fails += (rows != due) as usize;
        println!(
            "{} {case}: a step of all {users} users has rows for {rows} guesses, where {due} are due and places are kept for {places}",
            if rows == due { "PASS" } else { "FAIL" }
        );
    }
    let rides = headed || crate::sched::ModelStep::rides(&step).is_some();
    // (a step that lands before the next is launched, as one that reads a table on the host by its tokens does, leaves every draw to the host)
    let steps_draw = crate::sched::ModelStep::draws_rows(&step);
    // (the replies at once are held where every row of their steps has the bits of its own pass, those of the guesses among them: a draft head beside experts may have more rows than that,
    // `draft_rows`. One reply alone never has: a row and its guesses are few)
    let within = step.draft_rows(users, false) <= bits;
    let exact = own_bits && one_pass && within;
    if let By::Head(k) = who {
        // (as many rows as the plan makes room for: a step that has fewer leaves room nobody uses, and guesses less than the plan says. How many keep their own bits is a matter of a model's own shapes, so a
        // random one's are counted)
        let (rows, places) = (step.draft_rows(users, false).saturating_sub(users), planned.min(users * k));
        let word = match rows >= places {
            true => "PASS",
            false if worded => "FAIL",
            false => "COUNTED",
        };
        fails += (word == "FAIL") as usize;
        println!("{word} {case}: a step of {users} sequences has rows for {rows} guesses beside them, of {places} the plan makes room for");
    }
    let mut s = Sched::new(step, slots).keeping(false).recording(headed);
    if let By::Head(k) = who {
        // (as many as asked, whatever they are worth: a random model's are worth little)
        s.heads_most(Some(k));
    }
    let ask = replies_at_once;
    let mut ask_after = |ps: &[Vec<u32>], reply: &Reply, wait: usize| ask(&mut s, ps, reply, wait, 0);
    for (i, p) in prompts.iter().enumerate() {
        let got = ask_after(std::slice::from_ref(p), &greedy, 0)?.remove(0);
        let by_whole = got != want[i] && whole.get(i) == Some(&got);
        let ok = got == want[i] || by_whole;
        // (a head's guesses ride beside the row they follow: counted where a step's rows are not held to their own bits)
        let counted = headed && !own_bits;
        fails += (!ok && !counted) as usize;
        println!(
            "{} {case}: drafted by {how}, reply {i} alone: {}",
            match (ok, counted) {
                (true, _) => "PASS",
                (false, true) => "COUNTED",
                (false, false) => "FAIL",
            },
            match (ok, by_whole) {
                (true, false) => "the model's own, token for token".into(),
                (true, true) => "the model's own by whole passes, token for token, and another by a pass that ends with its last row".into(),
                _ => format!("{got:?} against {:?}", want[i]),
            }
        );
    }
    // (at once: every reply the model's own where prompts run one a pass (GLYD_ENGINE_BATCH_PREFILL=0); with prompts together a reply may part from it at a
    // near tie whatever drafts (`users_check`), so counted)
    let one_a_pass = std::env::var_os("GLYD_ENGINE_BATCH_PREFILL").is_some_and(|v| v == "0");
    let undrafted = Reply { params: crate::sampler::Params { temperature: 0.0, no_draft: true, ..Default::default() }, ..greedy.clone() };
    let plain = ask_after(&prompts, &undrafted, 0)?;
    let together = ask_after(&prompts, &greedy, 0)?;
    let same = together.iter().zip(&want).filter(|(a, b)| a == b).count();
    if one_a_pass {
        fails += prompts.len() - same;
    }
    if rides {
        // (the prompts are read by one pass in both runs, and a step of 16 rows or fewer gives each row the bits of its own; where that is not held
        // (`rows_exact`) a reply may part at a near tie, as it may beside others with no drafts, and as any may where the prompts are too many for one pass,
        // or a step has more rows with a head's guesses)
        let own = together.iter().zip(&plain).filter(|(a, b)| a == b).count();
        if exact {
            fails += prompts.len() - own;
        }
        let held = match own == prompts.len() {
            true => "PASS",
            false if exact => "FAIL",
            false => "COUNTED",
        };
        println!("{held} {case}: {} prompts at once, their drafts in one pass: {own} of {} replies those at once with no drafts", prompts.len(), prompts.len());
        // (each prompt read beside the drafted rows of those before it: such a pass's rows are not their own passes' to the last bit, with drafts or without, so
        // both are counted against the model's own replies)
        let of = |got: Vec<Vec<u32>>| got.iter().zip(&want).filter(|(a, b)| a == b).count();
        let (bare, drafted) = (of(ask_after(&prompts, &undrafted, 5)?), of(ask_after(&prompts, &greedy, 5)?));
        println!(
            "COUNTED {case}: {} prompts one after another, beside those before them: {drafted} replies the model's own with drafts, {bare} with none",
            prompts.len()
        );
    }
    println!(
        "{} {case}: {} prompts at once{}: {same} of {} replies the model's own",
        if same == prompts.len() {
            "PASS"
        } else if one_a_pass {
            "FAIL"
        } else {
            "COUNTED"
        },
        prompts.len(),
        if one_a_pass { ", one a pass" } else { ", prompts together" },
        prompts.len()
    );
    let sampled = Reply { params: crate::sampler::Params { temperature: 0.8, top_k: 40, seed: 7, ..Default::default() }, ..greedy.clone() };
    let n = ask_after(&prompts[..1], &sampled, 0)?.remove(0).len();
    println!("PASS {case}: a sampled reply through the drafted scheduler, {n} tokens");
    if headed {
        // (the drafter's own guesses, few of them kept of draws of a random model; then guesses from the replies themselves, one token in five another, so that draws after kept ones are made too)
        let held = if exact { usize::MAX } else { 0 };
        let (mut drafted, mut kept) = (0, 0);
        // (the second kind of requests: penalties and a grammar, whose rows the step draws from too where it puts what they change on them)
        let lays = s.lays();
        for (g, by) in ["the step draws", if lays { "the step draws from changed rows" } else { "the host draws" }].into_iter().enumerate() {
            let (own, n) = drawn(&mut s, g)?;
            // (the first token of a request alone is its prompt's, read by the same passes with guesses to come and without: held where the rows of the steps after it are not)
            fails += compare(g, &format!("alone, {by}, against no guess"), &own[0], &bare[g][0], if own_bits { usize::MAX } else { 1 });
            fails += compare(g, &format!("at once, {by}, against no guess"), &own[1], &bare[g][1], held);
            let (before, ridden) = (s.stats.drafts, s.stats.laid[2]);
            // (from the replies one at a time too: at once in more rows than keep their bits a random model's draws may part at their first token, and no guess of such a reply is then kept)
            let texts = |from: &[Vec<u32>]| asks[g].iter().zip(from).map(|(a, r)| a.0.iter().chain(r).copied().collect()).collect();
            s.knowing(texts(&bare[g][0]));
            let told = asks[g].iter().map(|a| Ok(replies_of(&mut s, std::slice::from_ref(a), 0, 0)?.remove(0))).collect::<Result<Vec<_>>>()?;
            fails += compare(g, &format!("alone, {by}, most guesses kept, against no guess"), &told, &bare[g][0], if own_bits { usize::MAX } else { 1 });
            if g == 1 && lays && steps_draw {
                // (the requests in a grammar, with its masks a row late behind their guesses: the planted fault)
                let ridden = s.stats.laid[2] - ridden;
                s.lay_late(true);
                let late = asks[g].iter().map(|a| Ok(replies_of(&mut s, std::slice::from_ref(a), 0, 0)?.remove(0))).collect::<Result<Vec<_>>>()?;
                s.lay_late(false);
                let of: Vec<usize> = (0..users).filter(|&u| asks[g][u].1.params.constraint.is_some()).collect();
                let seen = of.iter().filter(|&&u| late[u] != told[u]).count();
                let ok = of.is_empty() || ridden > 0 && seen > 0;
                fails += !ok as usize;
                println!(
                    "{} {case}: {ridden} masks of a grammar behind guesses; a row late they change {seen} of {} replies",
                    if ok { "PASS" } else { "FAIL" },
                    of.len()
                );
            }
            s.knowing(texts(&bare[g][1]));
            let told = replies_of(&mut s, &asks[g], 0, 0)?;
            s.knowing(Vec::new());
            fails += compare(g, &format!("at once, {by}, most guesses kept, against no guess"), &told, &bare[g][1], held);
            (drafted, kept) = (drafted + s.stats.drafts[1] - before[1], kept + s.stats.drafts[2] - before[2]);
            if (n > 0) != ((g == 0 || lays) && steps_draw) {
                fails += 1;
                println!("FAIL {case}: requests that draw, {by}: {n} tokens drawn by the steps");
            }
        }
        if kept == 0 || kept == drafted {
            fails += 1;
            println!("FAIL {case}: requests that draw: {kept} of {drafted} drafts kept, where some are to be kept and some not");
        }
    }
    let rode = s.stats.drafts;
    if rides {
        // (guessed from the replies with no drafts, one token in five another: rounds that keep all of their drafts, some and none, which a random model's own text seldom gives)
        s.knowing(prompts.iter().zip(&plain).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
        let got = ask(&mut s, &prompts, &greedy, 0, 0)?;
        s.knowing(Vec::new());
        let own = got.iter().zip(&plain).filter(|(a, b)| a == b).count();
        let (drafted, kept) = (s.stats.drafts[1] - rode[1], s.stats.drafts[2] - rode[2]);
        // (the guesses are given, so some are kept and some not on every model, where its replies are held as where they are counted)
        let (same, tried) = (own == prompts.len(), kept > 0 && kept < drafted);
        let word = match (same, exact) {
            _ if !tried => "FAIL",
            (true, _) => "PASS",
            (false, true) => "FAIL",
            (false, false) => "COUNTED",
        };
        fails += (word == "FAIL") as usize;
        println!(
            "{word} {case}: the same at once, guessed from those replies with one token in five another: {own} of {} replies the same, {kept} of {drafted} drafts kept",
            prompts.len()
        );
    }
    if headed {
        // (and with as many as pay, the head falling silent where none does)
        s.heads_most(None);
        s.heads_by_place();
        let own = ask(&mut s, &prompts, &greedy, 0, 0)?.iter().zip(&plain).filter(|(a, b)| a == b).count();
        fails += if exact { prompts.len() - own } else { 0 };
        let word = match own == prompts.len() {
            true => "PASS",
            false if exact => "FAIL",
            false => "COUNTED",
        };
        println!("{word} {case}: the same at once, as many guesses as pay: {own} of {} replies the same", prompts.len());
    }
    if let Some(made) = s.guessed.take().filter(|_| headed) {
        // (the replies alone ran first, so what was guessed first after a sequence's tokens is what the head makes of it alone)
        let mut alone: std::collections::HashMap<Vec<u32>, Vec<u32>> = std::collections::HashMap::new();
        let (mut same, mut of) = (0, 0);
        for (read, toks) in made {
            match alone.get(&read) {
                Some(first) => (same, of) = (same + (first[0] == toks[0]) as usize, of + 1),
                None => {
                    alone.insert(read, toks);
                }
            }
        }
        // (of a block draft model a count: `guesses_as_alone` is the verdict, which asks for every guess)
        let word = match of > 0 && 10 * same >= 9 * of {
            _ if of > 0 && BLOCK_CASES.contains(&case) => "COUNTED",
            true => "PASS",
            false => "FAIL",
        };
        fails += (word == "FAIL") as usize;
        println!("{word} {case}: its head's first guesses beside others: {same} of {of} the ones it made after the same tokens before");
    }
    drop(s);
    if let By::Head(k) = who {
        // (where the host draws every row, it is the draw at a guess's place that decides over it)
        match steps_draw {
            true => fails += checked_beside_a_head(case, &mut e, users, &prompts, k, &greedy, [own_bits, exact])?,
            false => println!("NOT CHECKED {case}: requests that draw and name no seed: its steps leave every draw to the host"),
        }
    }
    if let (By::Head(k), Some(dir)) = (who, dir) {
        fails += after_scored_prompts(case, &mut e, &prompts, k, own_bits)?;
        fails += as_many_as_pay(case, dir, &mut e, &prompts, 0, [own_bits, exact])?;
        // (and with adapters, whose steps are not launched ahead: the head guesses for the model's own requests alone, `Sched`'s `draftable`)
        // (they are drawn to the size of the release's own matrices, which a save of it has in codes)
        let release = dir.parent().filter(|_| dir.ends_with(PACKED)).unwrap_or(dir);
        let adapters = crate::loracheck::random_adapters(release, &dir.join("adapters"), 2)?;
        let chunk = crate::sched::ModelStep::chunk(&e);
        let mut adapted = load_drafting_dyn(case, dir, &DynOpts { chunk, ..o }, k)?;
        adapted.adapt(dir, &crate::runtime::config::ModelConfig::load(dir)?, &adapters, crate::lora::Pool::default())?;
        fails += as_many_as_pay(case, dir, &mut adapted, &prompts, adapters.len() as u32, [own_bits, exact])?;
    }
    let own = e.lookup_stats();
    if who == By::Lookup {
        fails += drawn_as_with_no_drafts(case, &mut e, users, &prompts, &greedy, [own_bits, exact])?;
        if users == 1 && dir.is_none() && crate::dynamic::guessed_in_steps_alone(e.desc()) {
            fails += super::guess_room::one_user_as_planned(case, level)?;
        }
        // (a model with no recurrent states needs no such room: its guesses ride in the step also where one reply runs)
        if e.drafts_alone() && e.guess_room() > 0 {
            fails += !super::guess_room::one_room_for_guesses(case, &mut e, users, &greedy)? as usize;
        }
    }
    if rides && states {
        let exact = own_bits;
        // (the states kept at boundaries: with drafts, those after a guessed row that is not the step's last too, which are to be the bytes the run without them keeps.
        // Prompts that end before the first boundary, read by one pass in both runs, so that every row after it is its own pass's; four of them, two boundaries each: the pool of
        // such copies holds both runs', `snaps::count`. As many of them at once as leave a step the rows that have the bits of their own passes, their guesses among them: past those a reply with guesses may be another than
        // the one without, and its states with it. Of a block draft model one after another, for a block of guesses is as many rows)
        let few: Vec<Vec<u32>> = prompts.iter().filter(|p| p.len() < BOUNDARY).take(4).cloned().collect();
        // (one scheduler for both: it holds the slots of the replies it keeps; each run names its blocks in a scope of its own, so neither finds the other's)
        let mut kept = Vec::new();
        let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let at_once = if BLOCK_CASES.contains(&case) { 1 } else { (1..=few.len()).rev().find(|&n| step.draft_rows(n, false) <= bits).unwrap_or(1) };
        let mut s = Sched::new(step, slots).keeping(true);
        // (every guess run, whatever the steps took: replies with none can have a draft head found slower than plain steps, which are then launched ahead with no guesses in them)
        s.heads_most(Some(usize::MAX));
        for (scope, reply) in [(1u64, &undrafted), (2, &greedy)] {
            let mut got = Vec::new();
            for some in few.chunks(at_once) {
                got.extend(ask(&mut s, some, &Reply { max_new: 2 * BOUNDARY, ..reply.clone() }, 0, scope)?);
            }
            // (the second run guesses from the first's replies, so that states are kept after drafts that were the model's own and gone back to after those that were not)
            s.knowing(few.iter().zip(&got).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
            kept.push(got);
        }
        let [_, guessed, right] = s.stats.drafts;
        drop(s);
        let read = |scope: u64, replies: Vec<Vec<u32>>| -> Result<Vec<_>> {
            let of = |(p, r): (&Vec<u32>, Vec<u32>)| {
                let all: Vec<u32> = p.iter().chain(&r).copied().collect();
                let keys = crate::kv::block_names(crate::kv::block_root(scope), &all, &[]);
                Ok((e.kept_states(&keys, BOUNDARY)?, r))
            };
            few.iter().zip(replies).map(of).collect()
        };
        let kept = kept.into_iter().zip(1..).map(|(r, scope)| read(scope, r)).collect::<Result<Vec<_>>>()?;
        let (mut held, mut same) = (0, 0);
        for ((a, ra), (b, rb)) in kept[0].iter().zip(&kept[1]).filter(|(a, b)| a.1 == b.1 || !exact) {
            for (x, y) in a.iter().zip(b).filter_map(|(x, y)| x.as_ref().zip(y.as_ref())) {
                (held, same) = (held + 1, same + (x == y && ra == rb) as usize);
            }
        }
        // (here too the guesses are given: none kept is no check, on any model)
        let word = match held > 0 && same == held {
            _ if right == 0 => "FAIL",
            true => "PASS",
            false if exact => "FAIL",
            false => "COUNTED",
        };
        fails += (word == "FAIL") as usize;
        println!(
            "{word} {case}: the states kept at {held} boundaries of {} replies, {at_once} at once, {same} of them those kept with no drafts, byte for byte ({right} of {guessed} drafts kept)",
            few.len()
        );
    }
    // (the engine's work beside its weights and its sequences: what the plan counts it at, a draft head's passes with it. A draft model's is planned apart)
    if who != By::Model {
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        // (a model with recurrent states: its copies of them are among all its buffers, and are of the sequences' bytes)
        let kinds: &[&str] = if e.desc().states.is_empty() && who == By::Lookup { &["a step's rows'", "all its"] } else { &["a step's rows'"] };
        let head = e.head_made(users).map(|x| ("its draft head's and a step's rows'", x));
        for (what, (made, planned)) in kinds.iter().copied().zip(e.step_room(users)).chain(head) {
            println!("{} {case}: {what} buffers, {:.1} MiB, of {:.1} the plan counts", if made <= planned { "PASS" } else { "FAIL" }, mib(made), mib(planned));
            fails += (made > planned) as usize;
        }
    }
    if rides && !worded {
        // (a context of 96 tokens: the prompts of `guessed_to_the_end` are of 64 at most, read together)
        drop(e);
        let short = DynOpts { ctx: 96, chunk: (65 * users).next_power_of_two().max(o.chunk), ..o };
        let (mut e, k) = match (who, dir) {
            (By::Head(k), Some(dir)) => (load_drafting_dyn(case, dir, &short, k)?, Some(k)),
            _ => {
                let mut e = random_dyn_with(case, level, "lookupcheck", &short)?.0;
                e.set_lookup(Some(crate::draft::PromptLookup { min: 1, max: 32 })).map_err(Error)?;
                (e, None)
            }
        };
        let exact = own_bits && 64 * users <= crate::sched::PROMPTS_TOGETHER && within;
        fails += guessed_to_the_end(case, &mut e, users, k, [own_bits, exact])?;
        drop(e);
        // (and of a head that takes the next token's embedding, on a model whose layers keep recurrent states too: `LAST_PLACE`)
        if let (By::Head(k), Some(dir), true) = (who, dir, super::BLOCK_CASES.contains(&case) || case == LAST_PLACE) {
            fails += super::block_end::to_the_last_place(case, level, dir, &short, (users, k), [own_bits, exact])?;
        }
        if let (By::Head(k), Some(dir)) = (who, dir) {
            fails += head_is_counted(case, dir, &o, k)? + head_past_its_room(case, dir, &o)? + super::busy::left_by_many_and_back_for_few(case, dir, &o)?;
            fails += super::follow_behind::guesses_as_landed(case, dir, &o)?;
            fails += if KEYLESS.contains(&case) {
                assistant::as_in_its_rounds(case, &dir.join("plain"), &o)?
            } else {
                head_keys_are_whole(case, dir, &o)? + head_comes_back(case, dir, &o)? + super::head_parts::head_parts(case, level, dir, &o, k, own_bits)?
            };
        }
    }
    let (rounds, drafted, kept) = (own.0 + rode[0], own.1 + rode[1], own.2 + rode[2]);
    println!("  {case}: {rounds} rounds of drafts by {how}, {drafted} tokens drafted, {kept} kept");
    let flag = who.flag();
    if fails > 0 {
        return err(format!("usercheck {case} {flag}: {fails} replies not the model's own, parts whose guesses did not run, or memory that grew"));
    }
    // (a lookup's rounds here are printed and held to nothing: a random model seldom repeats itself, and whether a guess runs then turns on the times the steps took. The parts above whose guesses are
    // given hold their own counts. A draft model guesses every round, and a draft head as many as it is told to)
    if who != By::Lookup && rounds == 0 {
        return err(format!("usercheck {case} {flag}: no round was drafted"));
    }
    // (the last line of a whole run, which exits with 0: a log that ends before it is of a run that stopped on its way, whatever it says above. So many lines have whole runs with `--draft 15`, this one
    // and each part's among them: dense 341 at linnet with 8 users and 296 at penguin with 4, muse-glimmer 418 at linnet with 8; more where a reply parts, a line each)
    println!("PASS usercheck {case} {flag}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{scored, told, Scored};

    /// How far each of three adapters puts the replies of each other behind on three prompts, `[a][b][u]`. On the first every adapter replies otherwise; on the second the last two reply the same; on the
    /// third all three do, but for a near tie.
    fn apart() -> Vec<Vec<Vec<(f32, usize)>>> {
        let own = 0.0;
        let by = [[[own; 3], [2.0, 1.5, 0.05], [3.0, 1.5, 0.0]], [[2.0, 1.0, 0.0], [own; 3], [0.7, 0.0, 0.0]], [[2.5, 1.0, 0.0], [0.9, 0.0, 0.0], [own; 3]]];
        by.iter().map(|b| b.iter().map(|u| u.iter().map(|&x| (x, 7)).collect()).collect()).collect()
    }

    /// An adapter is told from those whose reply to the prompt is another one, and not from one that replies the same or parts from it at a near tie, whichever of the two is asked for.
    #[test]
    fn adapters_that_reply_the_same_are_told_apart_by_no_score() {
        let by = apart();
        let of = |u: usize| [0, 1, 2].map(|a| told(&by, a, u));
        assert_eq!(of(0), [vec![1, 2], vec![0, 2], vec![0, 1]]);
        assert_eq!(of(1), [vec![1, 2], vec![0], vec![0]]);
        assert_eq!(of(2), [const { Vec::<usize>::new() }; 3]);
    }

    /// A reply that another adapter would give too is judged against the others alone, and one that every adapter gives is not judged. A reply of an adapter that is told from its own is seen.
    #[test]
    fn a_reply_is_judged_against_the_adapters_that_reply_otherwise() {
        let by = apart();
        let of = |a: usize, u: usize| told(&by, a, u);
        // (the three prompts by the second adapter: its own replies, moved a little by the rows of a larger step)
        let moved = |a: usize, u: usize| if a == 1 { (0.04, 3) } else { by[1][a][u] };
        let got = scored(3, moved, |_| 1, of);
        assert_eq!(got, [Scored { reply: 0, own: (0.04, 3), other: 2, least: 0.7 }, Scored { reply: 1, own: (0.04, 3), other: 0, least: 1.0 }]);
        assert!(got.iter().all(Scored::right));
        // (the first adapter's replies in their place, by which it is the nearest on both)
        let wrong = scored(3, |a, u| by[0][a][u], |_| 1, of);
        assert!(wrong.len() == 2 && wrong.iter().all(|x| !x.right() && x.other == 0 && x.least == 0.0), "{wrong:?}");
    }
}
