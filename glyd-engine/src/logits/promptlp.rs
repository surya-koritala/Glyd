//! The check of a prompt's log-probabilities (`prompt_logprobs`): `promptlpcheck CASE`, the prompt's own passes against a token a step and against the CPU reference.

use super::*;

/// The most a log-probability of the prompt's own passes may be from the one a step makes (`prompt_lp_check`): the two run different kernels, whose last bits differ.
/// Measured on random models of seven families at 48 tokens, and of three at 700, on an L4: 0.091 at most. A release's logits are ten times as large and its
/// figures part by more (Granite 4.2 3B's by 0.06 on average, by far more at single places), so a real model is not held to this.
const PASS_LP: f64 = 0.1;

/// Two readings of the same prompt's log-probabilities: the most a token's figure in one is from its figure in the other (the prompt's own tokens, and the likeliest
/// that both list), the places where the likeliest tokens differ though the figures say which is the likelier by more than `PASS_LP`, and the places compared.
fn lps_apart(a: &[crate::sampler::Lp], b: &[crate::sampler::Lp]) -> (f64, usize, usize) {
    let (mut far, mut parted, mut compared) = (0f64, 0, 0);
    for (x, y) in a.iter().zip(b) {
        compared += 1;
        far = far.max(if x.token == y.token { (x.logprob - y.logprob).abs() } else { f64::INFINITY });
        for &(t, u) in &x.top {
            if let Some(&(_, v)) = y.top.iter().find(|q| q.0 == t) {
                far = far.max((u - v).abs());
            }
        }
        // (the k-th places differ: only a near tie, in both readings, may give two tokens each other's place; the last place's token may be one the other does not list)
        let apart = |p: &[(u32, f64)], q: &[(u32, f64)]| {
            p.iter().enumerate().any(|(k, &(t, u))| q.get(k).is_some_and(|&(w, _)| w != t) && p.iter().any(|&(w, v)| w == q[k].0 && (u - v).abs() > PASS_LP))
        };
        parted += (apart(&x.top, &y.top) || apart(&y.top, &x.top)) as usize;
    }
    (far, parted, compared)
}

/// `promptlpcheck CASE [--tokens N] [--top K]` (development, #576: a prompt's log-probabilities against the CPU reference): the case's random model on the
/// executor at the lossless level, one request through the scheduler that asks for its prompt's log-probabilities (`Params::prompt_logprobs`, the path
/// `prompt_logprobs` takes on the server) with the scheduler recording the row each is read from. Held: one `Lp` for each of the prompt's tokens after the
/// first, of that token; each within 1e-5 of the log-probabilities of the engine's own row (what `samplecheck` holds the GPU's to the host's by); the rows
/// against the case's CPU f32 reference fed the same tokens (the first as its prompt, the rest a step each), within the kind's
/// bound (`KIND_BOUND`, as `logitscheck` holds a row); and the same request again, its prompt then in the cache, the same log-probabilities to the bit, so
/// that a text's sum is the same on a second run; and the figures, which the prompt's own passes make (`ModelStep::score`), against those of the same request read
/// a token a step (`Sched::scoring_by_steps`), within `PASS_LP`. A model that chooses, experts or an indexer's picks, is held on its own choices in place of the last two
/// (`held_to_ref`; where an indexer picks a list a head, which no row's history holds, `held_on_choices` on a run traced for it). Printed beside them: how far each token's log-probability is from the reference's own, the largest and the mean.
pub fn prompt_lp_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sampler::{logprobs_of, Lp, Params};
    use crate::sched::{Ev, Reply, Sched, Submit};
    let case = a.need(1, "CASE")?;
    let (n, k): (usize, usize) = (a.num("tokens", 48usize)?, a.num("top", 5usize)?);
    if n < 2 {
        return err("promptlpcheck: --tokens of 2 at least (the first token has no log-probability)");
    }
    let Some(cpu) = find_case(case)?.cpu else { return err(format!("{case}: no CPU reference")) };
    let dir = std::env::temp_dir().join(format!("glyd-promptlpcheck-{case}-{}", std::process::id()));
    let ran: Result<usize> = (|| {
        random_model(case, &dir)?;
        // (DeepSeek-V4's without its release's simulated quantizations, as the case's own engine and reference are held: `dsv4_also`)
        let mut e = match case {
            "deepseek-v4" | "deepseek-v41" => crate::dynamic::deepseek_v4::load_sim(&dir, &dyn_opts(None), false)?,
            _ => load_dyn(case, &dir, &dyn_opts(None), "penguin")?,
        };
        let p = token_list(n, e.desc().vocab, 0);
        // one request for `p` with its prompt's log-probabilities: they, and the rows they were read from (the last is the reply's one token's)
        let ask = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, asked: Option<usize>| -> Result<(Vec<Lp>, Vec<Vec<f32>>, Option<Hist>)> {
            let (tx, rx) = std::sync::mpsc::channel();
            s.rows = Some(Vec::new());
            s.submit(Submit {
                prompt: p.clone(),
                reply: Reply {
                    params: Params { temperature: 0.0, prompt_logprobs: asked, ..Params::default() },
                    max_new: 1,
                    ignore_eos: true,
                    logprobs: None,
                    stop_ids: Vec::new(),
                    progress: false,
                    adapter: 0,
                },
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            while !s.idle() {
                s.tick()?;
            }
            let mut lps = Vec::new();
            loop {
                match rx.recv().map_err(|_| Error("the scheduler dropped the sequence".into()))? {
                    Ev::Lp(l) => lps.push(l),
                    Ev::Token(_) | Ev::Progress(_) => {}
                    Ev::End(f) => {
                        f.map_err(|e| Error(e.msg))?;
                        break;
                    }
                }
            }
            // (the rows, and the choices of experts and of indexers that the last one's history holds: every position's of the prompt)
            let kept = s.rows.take().unwrap_or_default();
            let hist = kept.last().and_then(|r| r.2.clone());
            Ok((lps, kept.into_iter().map(|r| r.1).collect(), hist))
        };
        // (the prompt without the option first, while no cache holds it; then as a server makes them, in the prompt's own passes, twice; then a token a step)
        let Some((users, step)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
        let own_passes = step.scores();
        let mut s = Sched::new(step, users).recording_rows(true);
        let (_, plain, _) = ask(&mut s, None)?;
        let (lps, rows, hist) = ask(&mut s, Some(k))?;
        let (again, ..) = ask(&mut s, Some(k))?;
        // (the routers' choices no longer traced: a step that is captured into its graph cannot read them)
        drop(s.recording_rows(false));
        let Some((users, step)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
        let (stepped, ..) = ask(&mut Sched::new(step, users).scoring_by_steps(true), Some(k))?;
        // (a model with an indexer whose picks no row's history holds, a list a head: its prompt's own passes once more with every pick traced beside the inputs it was made from)
        let m = ref_model(&dir)?;
        let traced = if own_passes.is_ok() && ref_indexed_blocks(&m).len() > ref_held_picks(&m).len() {
            // (made ready first: a step captured into its graph cannot be read while it runs)
            let Some((users, _)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
            Run::choices(&mut e, true)?;
            let mut s = Sched::new(&mut e as &mut dyn crate::sched::ModelStep, users).recording_rows(true);
            let got = ask(&mut s, Some(k));
            drop(s.recording_rows(false));
            let routing = Run::choices(&mut e, false)?.ok_or_else(|| Error(format!("{case}: its engine gives no view of its choices")))?;
            Some((got?.1, routing))
        } else {
            None
        };
        drop(m);
        let mut fails = 0;
        if lps.len() != n - 1 || rows.len() != n {
            return err(format!("{case}: {} log-probabilities and {} rows for a prompt of {n} tokens ({} and {n} are to be)", lps.len(), rows.len(), n - 1));
        }
        if let Some(j) = (0..n - 1).find(|&j| lps[j].token != p[j + 1] || lps[j].top.len() != k) {
            println!(
                "FAIL place {}: the log-probability is token {}'s with {} likeliest, where the prompt's is {} and {k} were asked",
                j + 1,
                lps[j].token,
                lps[j].top.len(),
                p[j + 1]
            );
            fails += 1;
        }
        // each against the engine's own row
        let off = |x: &Lp, y: &Lp| {
            let tops = x.top.iter().zip(&y.top).map(|(u, v)| if u.0 == v.0 { (u.1 - v.1).abs() } else { f64::INFINITY }).fold(0f64, f64::max);
            (x.logprob - y.logprob).abs().max(tops)
        };
        let own = (0..n - 1).map(|j| off(&lps[j], &logprobs_of(&rows[j], p[j + 1], k, None))).fold(0f64, f64::max);
        let ok = own < 1e-5;
        fails += !ok as usize;
        println!(
            "{} {} log-probabilities of the prompt's tokens, each with its {k} likeliest: {own:.2e} at most from the engine's own rows' (1e-5)",
            if ok { "PASS" } else { "FAIL" },
            n - 1
        );
        // the row the reply begins from: the one a prompt without the option leaves
        let ok = plain.last().zip(rows.last()).is_some_and(|(x, y)| x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
        fails += !ok as usize;
        println!("{} the reply begins from the same row of logits as without the option, bit for bit", if ok { "PASS" } else { "FAIL" });
        // (a model that chooses, its experts or an indexer's picks: two runs may choose apart at a near tie, which is no fault of either; its verdict is the reference's that takes
        // the engine's choices, below)
        let moe: Vec<usize> =
            e.desc().layers.iter().enumerate().filter(|(_, ops)| ops.iter().any(|op| matches!(op, crate::dynamic::Op::Moe(_)))).map(|x| x.0).collect();
        let picks = pick_layers(e.desc());
        let chooses = !moe.is_empty() || !picks.is_empty();
        // the prompt's own passes against a token a step (each figure within `PASS_LP`, the likeliest tokens the same wherever the gap to the next is wider than that)
        match own_passes {
            Err(why) => {
                fails += 1;
                println!("FAIL this model's prompt is read a token a step for its log-probabilities, not in its own passes: {why}");
            }
            Ok(()) => {
                let (far, parted, compared) = lps_apart(&lps, &stepped);
                let near = far <= PASS_LP && parted == 0;
                let ok = compared == n - 1 && (near || chooses);
                fails += !ok as usize;
                println!(
                    "{} the prompt's own passes against a token a step: {compared} rows compared (fails on fewer than {}); {far:.3} at most between two figures of a token ({PASS_LP}); {parted} places where the likeliest tokens part by more",
                    if !ok { "FAIL" } else if near { "PASS" } else { "(a choice apart) " },
                    n - 1
                );
            }
        }
        // the rows against the CPU reference's, and each token's log-probability beside the reference's own
        let mut r = cpu(&dir)?;
        r.reset()?;
        r.prefill(&p[..1])?;
        let mut want = vec![r.logits()?];
        for &t in &p[1..n - 1] {
            r.step(t)?;
            want.push(r.logits()?);
        }
        let apart: Vec<f64> = (0..n - 1).map(|j| (lps[j].logprob - logprobs_of(&want[j], p[j + 1], 0, None).logprob).abs()).collect();
        let want_rows = want.iter().map(|w| Row::from_logits(w)).collect::<Result<Vec<Row>>>()?;
        let v = compare_rows(&want_rows, &KIND_BOUND, &rows[..n - 1]);
        // (where the model chooses these rows are no verdict: the reference taking the engine's choices is, below)
        fails += (!v.ok && !chooses) as usize;
        println!(
            "{} the rows they are read from against {} ({}): KL mean {:.3e}, max {:.3e}; the best token the reference's at {} of {} places with a clear lead; the prompt's tokens' log-probabilities {:.3e} from the reference's at most, {:.3e} on average",
            if v.ok { "PASS" } else if chooses { "(its own choices) " } else { "FAIL" },
            r.describe(),
            bound_words(&KIND_BOUND),
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1,
            apart.iter().cloned().fold(0f64, f64::max),
            apart.iter().sum::<f64>() / apart.len() as f64
        );
        v.notes.iter().for_each(|x| println!("  {x}"));
        // (each of the engine's choices apart from the reference's own held to its margin: `held_to_ref`, or by the traced run where the histories do not hold every pick)
        if let Some((again, routing)) = &traced {
            let same = again.len() == rows.len() && again.iter().zip(&rows).all(|(x, y)| x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
            let mut fx = Fixture {
                case: case.into(),
                family: String::new(),
                model: String::new(),
                provenance: BTreeMap::new(),
                gpu: None,
                bounds: Vec::new(),
                prompt: p[..1].to_vec(),
                decode: p[1..].to_vec(),
                long: Vec::new(),
                rows: Vec::new(),
            };
            let own = ref_drive(&dir, &fx, None, None)?;
            fx.rows = own.rows.iter().map(|r| Row::from_logits(r)).collect::<Result<_>>()?;
            let h = held_on_choices("the prompt's own passes", &dir, &fx, &KIND_BOUND, again, routing, &own, ref_drive)?;
            let ok = same && h.routing && h.logits;
            fails += !ok as usize;
            println!(
                "{} the reference taking the experts and the picks of the prompt's own passes, each traced with its input (the traced run's rows {} those above, bit for bit)",
                if ok { "PASS" } else { "FAIL" },
                if same { "are" } else { "are NOT" }
            );
        } else if chooses {
            let mut scored: Vec<(Vec<f32>, Option<Hist>)> = rows[..n - 1].iter().map(|r| (r.clone(), None)).collect();
            if let Some(l) = scored.last_mut() {
                l.1 = hist;
            }
            let served = [Served { prompt: p[..1].to_vec(), tokens: p[1..].to_vec(), rows: scored }];
            let held = held_to_ref(&mut ref_model(&dir)?, &served, &moe, &picks, true, &KIND_BOUND, None)?;
            fails += !held.fails.is_empty() as usize;
            println!(
                "{} the reference taking the engine's choices: KL mean {:.3e}, max {:.3e}; the best token the reference's at {} of {}",
                if held.fails.is_empty() { "PASS" } else { "FAIL" },
                held.v.mean_kl,
                held.v.max_kl,
                held.v.top1.0,
                held.v.top1.1
            );
            held.fails.iter().take(6).for_each(|x| println!("  {x}"));
        }
        // the same text again, its prompt in the cache: read whole again, the same bits, the same sum
        let bits =
            |l: &[Lp]| l.iter().map(|x| (x.token, x.logprob.to_bits(), x.top.iter().map(|&(t, y)| (t, y.to_bits())).collect::<Vec<_>>())).collect::<Vec<_>>();
        let sum = |l: &[Lp]| l.iter().map(|x| x.logprob).sum::<f64>();
        let ok = bits(&lps) == bits(&again);
        fails += !ok as usize;
        println!(
            "{} a second run of the same text: {} log-probabilities, their sum {:.6} against the first's {:.6}",
            if ok { "PASS" } else { "FAIL" },
            again.len(),
            sum(&again),
            sum(&lps)
        );
        Ok(fails)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let fails = ran?;
    if fails > 0 {
        return err(format!("{fails} checks failed"));
    }
    println!("promptlpcheck {case}: PASS");
    Ok(())
}
