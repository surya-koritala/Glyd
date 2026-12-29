//! The check of a sequence's own graph after the GPU had no memory for the pools of keys and values the first time they were made again: `usercheck CASE --remade`.

use super::*;
use crate::sched::{ModelStep, Row};

/// What a run of steps launched: kernels on the stream one by one, graphs replayed, and the kernels that ran as those graphs' nodes.
type Launches = (u32, u32, u32);

/// `usercheck CASE --remade [--tokens T]`: a random model's first sequence alone, T steps launched each before it is read and T run to their end, their kernels counted (src/launches.rs). Then the
/// pools are to be made again and the GPU has no memory for them, which is made so on purpose, and are made at the second try, as a server does it once another program gave the memory back
/// (`Sched::remake`). The same steps after it launch what they did before, and the replies are the same, token for token and each logit to the bit.
pub(super) fn graph_remade(case: &str, level: &str, tokens: usize) -> Result<()> {
    use crate::conv::Gen;
    // (before the load: a graph's kernels are counted as it is captured)
    crate::dev::count_launches();
    let mut e = random_dyn(case, level, "usercheck")?;
    let vocab = e.desc().vocab as u32;
    let Some((_, s)) = e.as_step(2)? else { return err(format!("{case}: no scheduler's step")) };
    let prompt: Vec<u32> = (0..41u32).map(|i| 3 + (i * 7919) % (vocab - 3)).collect();
    let run = |s: &mut dyn ModelStep| -> Result<([Launches; 2], Vec<(u32, u32)>)> {
        s.release(&[0, 1])?;
        room(s, 0, prompt.len() + 1)?;
        let mut next = s.prefill(&[0], 0, &prompt, true)?.ok_or_else(|| Error("no sample after the prompt".into()))?;
        let (mut at, mut out, mut counts) = (prompt.len(), vec![(next.token, next.logit.to_bits())], [(0, 0, 0); 2]);
        for (ahead, count) in [true, false].into_iter().zip(&mut counts) {
            (crate::launches::stage(), crate::launches::replays());
            for _ in 0..tokens {
                room(s, 0, at + 2)?;
                let row = [Row::new(next.token, at, &[0])];
                next = match ahead {
                    true => {
                        let l = s.launch(&row, &[])?;
                        s.finish(l)?.0
                    }
                    false => s.decode(&row)?,
                }
                .remove(0);
                at += 1;
                out.push((next.token, next.logit.to_bits()));
            }
            let g = crate::launches::replays();
            *count = (crate::launches::stage(), g.graphs, g.kernels);
        }
        s.release(&[0])?;
        Ok((counts, out))
    };
    let (before, first) = run(&mut *s)?;
    crate::dev::REFUSE_NEXT.set(Some(4096));
    let refused = matches!(s.resize_cache(1.0), Err(e) if e.out_of_memory());
    crate::dev::REFUSE_NEXT.set(None);
    s.resize_cache(1.0)?;
    let (after, second) = run(&mut *s)?;
    // (a graph replayed is counted where its step is run to its end; of a step launched before it is read, what is left to launch one by one is: what a step run to its end launches beside its graph,
    // and one kernel more, which takes the row's token from the step before)
    let graphs = before[1].1 as usize == tokens && before[0].0 <= before[1].0 + tokens as u32;
    let ok = refused && graphs && before == after && first == second;
    let say =
        |c: &[Launches; 2]| c.map(|(own, graphs, nodes)| format!("{own} kernels one by one and {graphs} graphs of {nodes} in all")).join("; run to their end ");
    println!(
        "{} {case} at {level}: a sequence alone, {tokens} steps launched before they are read and {tokens} run to their end, before the pools are made again: {}; after a try the GPU had no memory for{} and one it had: {}; the replies are {}",
        if ok { "PASS" } else { "FAIL" },
        say(&before),
        if refused { "" } else { " (which was not refused)" },
        say(&after),
        if first == second { "the same to the bit" } else { "NOT the same" }
    );
    match ok {
        true => Ok(()),
        false => err(format!("usercheck {case} --remade failed")),
    }
}
