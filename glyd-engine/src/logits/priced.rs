//! The check that one poor reading of the rate the host tier's copies back go at mends itself on a GPU: `keepcheck CASE --poor-rate`.

use super::*;
use crate::conv::Gen;
use crate::kv_host::{rate_text, Again};
use crate::sched::{Ev, Finish, ModelStep, Reply, Sched, Submit};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Arc;

/// A reply: its tokens, each one's logit as bits, and the tokens of its prompt that were found.
type Said = (Vec<u32>, Vec<u32>, usize);

/// The bytes a second planted as the first reading: a thousandth of the poorest ever read beside other work, so that no copy of a small model's blocks is cheap at it.
const POOR: f64 = 7_000.0;

/// How the check serves its conversation: with no host tier; with the tier; with the tier and a first reading of the copies' rates of `POOR` bytes a second, the third turn after the first wait;
/// with the tier, the states the second turn has back those of a boundary before (`Fault::EarlierStates`).
#[derive(Clone, Copy, PartialEq)]
enum How {
    Off,
    On,
    Poor,
    Planted,
}

/// `keepcheck CASE --poor-rate`, a random model, with GLYD_ENGINE_PAGES so few that a conversation's blocks leave. A conversation of three turns, its blocks gone to the host after each, served with no
/// host tier, with the tier, and with the tier and a first reading of the copies' rates of `POOR` bytes a second. Held:
///   - the rates read as the tier is turned on are believed (`Rates::believed`), and with them the second turn has its blocks back, none declined. A model with recurrent states reads a prompt in
///     pieces that end where its states are kept, whether its start was found or not, so there the second turn's reply is to the bit the one with no tier; and it is not where the states that
///     came back are those of a boundary before;
///   - with the poor reading the second turn's copy back is declined, the turn finding what it finds with no tier; once the first wait is over the rates are measured again, once, in the middle of
///     another reply, whose tokens and logits are to the bit the ones it has with no tier; and the third turn has its blocks back. The rate is then the one read without the plant, within what
///     two readings of it differ by.
pub(super) fn poor_rate_mends(a: &crate::args::Args) -> Result<()> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let mut e = random_dyn_routed(case, level, level_layout(level)?, "keepcheck", None)?.0;
    let vocab = e.desc().vocab as u32;
    let (unit, states) = (e.whole_start(), !e.cuts());
    if states {
        e.ask_state_every(if unit % 32 == 0 { unit } else { 2 * unit });
    }
    let bus = crate::dev::pci_address(0).and_then(|gpu| crate::topology::bus_rate(&gpu));
    let Some((k, s)) = e.as_step(3)? else { return err(format!("{case}: no scheduler's step")) };
    if k < 3 || !s.keeps() || !s.shares_starts() {
        return err(format!("keepcheck {case} --poor-rate: {k} sequences, kept when they end ({}) and found by name ({})", s.keeps(), s.shares_starts()));
    }
    let (step, window) = (unit.max(s.snap_every()).max(16), s.window());
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    let other = window.saturating_sub(48).max(2 * step);
    let figures = |sched: &Sched<&mut dyn ModelStep>| -> serde_json::Value {
        serde_json::from_str::<serde_json::Value>(&crate::sched::stats_json_of(sched.context())).map_or(serde_json::Value::Null, |v| v["kv_host"].clone())
    };
    // (each serving in a scope of its own: the engine is the same, and what the one before left in the pools by name is not to be found)
    let scope = std::cell::Cell::new(0u64);
    let ask = |sched: &mut Sched<&mut dyn ModelStep>, prompt: &[u32], n: usize| -> Result<Said> {
        // (prompts priced at 1,000 tokens a second, whatever this GPU does)
        (sched.stats.pass_tokens, sched.stats.pass_ns) = (1000, 1_000_000_000);
        sched.chosen.iter_mut().for_each(Vec::clear);
        let ((tx, rx), cached) = (std::sync::mpsc::channel(), Arc::new(AtomicU32::new(0)));
        sched.submit(Submit {
            prompt: prompt.to_vec(),
            reply: Reply {
                params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
                max_new: n,
                ignore_eos: true,
                logprobs: None,
                stop_ids: Vec::new(),
                progress: false,
                adapter: 0,
            },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            scope: scope.get(),
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        while !sched.idle() {
            sched.tick()?;
        }
        let logits = sched.chosen.iter().flatten().map(|c| c.2.to_bits()).collect();
        let mut out = Vec::new();
        loop {
            match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                Ev::Token(t) => out.push(t),
                Ev::End(Ok(Finish::Length)) => return Ok((out, logits, cached.load(Relaxed) as usize)),
                Ev::End(f) => return err(format!("a sequence ended {f:?}")),
                _ => {}
            }
        }
    };
    // (a serving: its three turns, the reply between the second and the third, the figures after the tier was turned on, after the second turn, after that reply and at the end)
    type Served = ([Said; 3], Said, [serde_json::Value; 4]);
    let serve = |s: &mut dyn ModelStep, how: How| -> Result<Served> {
        s.release(&(0..k as i32).collect::<Vec<_>>())?;
        scope.set(scope.get() + 1);
        let mut sched = Sched::new(s, k)
            .in_context(crate::runtime::context::Context::telling())
            .host_tier(if how == How::Off { 0 } else { 1 << 30 })
            .recording(true)
            .overlapping(true);
        if let (true, (false, why)) = (how != How::Off, sched.host_tier_state()) {
            return err(format!("keepcheck {case} --poor-rate: the host tier is off: {}", why.unwrap_or("not asked for")));
        }
        let began = std::time::Instant::now();
        let start = figures(&sched);
        let leave =
            |sched: &mut Sched<&mut dyn ModelStep>, seed: u32| -> Result<()> { (0..2).try_for_each(|j| ask(sched, &toks(other, seed + j), 8).map(drop)) };
        let first = ask(&mut sched, &toks(4 * step, 1), 20)?;
        let second = [&toks(4 * step, 1)[..], &first.0, &toks(2 * step - 20, 2)].concat();
        leave(&mut sched, 20)?;
        if how == How::Planted {
            crate::dynamic::fail_copy_back(crate::dynamic::Fault::EarlierStates);
        }
        let two = ask(&mut sched, &second, 20)?;
        if how == How::Planted && !crate::dynamic::copy_back_spoiled() {
            return err(format!("keepcheck {case} --poor-rate: no states came back for the plant to change"));
        }
        let after = figures(&sched);
        let third = [&second[..], &two.0, &toks(12, 3)].concat();
        leave(&mut sched, 30)?;
        if how == How::Poor {
            std::thread::sleep(Again::FIRST.saturating_sub(began.elapsed()));
        }
        let beside = ask(&mut sched, &toks(40, 40), 60)?;
        let measured = figures(&sched);
        leave(&mut sched, 50)?;
        let three = ask(&mut sched, &third, 20)?;
        Ok(([first, two, three], beside, [start, after, measured, figures(&sched)]))
    };
    let mut fails = 0usize;
    let mut say = |ok: bool, what: String| {
        fails += !ok as usize;
        println!("{} {what}", if ok { "PASS" } else { "FAIL" });
    };
    let n = |v: &serde_json::Value, k: &str| v[k].as_u64().unwrap_or(0);
    let off = serve(s, How::Off)?;
    let on = serve(s, How::On)?;
    let planted = if states { Some(serve(s, How::Planted)?) } else { None };
    std::env::set_var("GLYD_ENGINE_KV_HOST_FIRST_RATE", POOR.to_string());
    let poor = serve(s, How::Poor);
    std::env::remove_var("GLYD_ENGINE_KV_HOST_FIRST_RATE");
    let poor = poor?;
    let (out, back) = (n(&on.2[0], "out_bytes_per_s") as f64, n(&on.2[0], "back_bytes_per_s") as f64);
    let mut read = crate::kv_host::Rates::default();
    read.out(out as usize, 1.0);
    read.back(back as usize, 1.0);
    say(
        read.believed(bus),
        format!(
            "{case} at {level}: the copies' rates as the tier is turned on: {} out and {} back, the GPU's link {}",
            rate_text(out),
            rate_text(back),
            bus.map_or("not said".into(), rate_text)
        ),
    );
    let returned = |f: &serde_json::Value| (n(f, "declined"), n(f, "returned"));
    say(
        on.0[1].2 > off.0[1].2 && returned(&on.2[1]).0 == 0 && returned(&on.2[1]).1 > 0 && n(&on.2[3], "measured_again") == 0,
        format!(
            "the second turn found {} tokens, {} with no tier; {:?} copies declined and blocks returned; the rates not measured again",
            on.0[1].2,
            off.0[1].2,
            returned(&on.2[1])
        ),
    );
    let reply = |x: &Served| (x.0[1].0.clone(), x.0[1].1.clone());
    if let Some(planted) = &planted {
        say(reply(&on) == reply(&off), "that turn's reply is the one with no tier, its tokens and logits to the bit".into());
        say(
            planted.0[1].2 > 0 && reply(planted) != reply(&off),
            format!("with the states of a boundary before put back that turn, {} tokens found, has another reply", planted.0[1].2),
        );
    }
    say(
        poor.0[1].2 == off.0[1].2 && returned(&poor.2[1]) == (1, 0) && (&poor.0[1].0, &poor.0[1].1) == (&off.0[1].0, &off.0[1].1),
        format!(
            "with a first reading of {} the second turn found {}, {:?} copies declined and blocks returned, its reply the one with no tier to the bit",
            rate_text(n(&poor.2[0], "back_bytes_per_s") as f64),
            poor.0[1].2,
            returned(&poor.2[1])
        ),
    );
    let now = n(&poor.2[2], "back_bytes_per_s") as f64;
    say(
        (n(&poor.2[1], "measured_again"), n(&poor.2[2], "measured_again")) == (0, 1) && now > 100.0 * POOR,
        format!("measured again in the middle of another reply, after the wait of {} s: {} back", Again::FIRST.as_secs(), rate_text(now)),
    );
    say(poor.1 == off.1, format!("that reply of {} tokens is the one with no tier, its tokens and logits to the bit", poor.1 .0.len()));
    let returned_then = returned(&poor.2[3]);
    say(
        poor.0[2].2 > off.0[2].2 && returned_then.0 == 1 && returned_then.1 > 0,
        format!("the third turn found {} tokens, {} with no tier; {returned_then:?} copies declined and blocks returned", poor.0[2].2, off.0[2].2),
    );
    match fails {
        0 => Ok(()),
        n => err(format!("keepcheck {case} --poor-rate: {n} failed")),
    }
}
