//! `besidecheck`: whether an engine that has a draft model reads a prompt as the one without does.

use super::read_rows::apart;
use super::*;
use crate::dynamic::read_rows::Way;
use crate::sched::{ModelStep, Row as Next};

/// The steps after a prompt.
const STEPS: usize = 8;

/// `besidecheck [CASE ...] [--level L]`: small random models. A prompt's scores and those of eight steps after it, by an engine without a draft model and by one with. Their last bits may differ for two reasons, both of
/// them other kernels for the same rows: without a draft model a prompt's last layer runs for the row that is read alone (src/dynamic/read_rows.rs), and a short last piece of a prompt attends as a step's rows up to a
/// number of rows (`Dyn::split_rows`) that is larger with one. The engine without a draft model, held to the other's ways in both, has to have its bits everywhere; as it is, it has to have them in the steps after every
/// prompt whose last piece is not such a short one. Beside them how far both are from the CPU reference.
pub fn check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    let level = a.flag("level").unwrap_or("penguin");
    let named: Vec<&str> = a.pos.iter().skip(1).map(|s| s.as_str()).collect();
    let cases = if named.is_empty() { vec!["dense", "muse-glimmer"] } else { named };
    let mut fails = 0;
    for case in cases {
        let dir = std::env::temp_dir().join(format!("glyd-besidecheck-{case}-{}", std::process::id()));
        let o = DynOpts { ctx: 1024, ..dyn_opts(level_layout(level)?) };
        let r: Result<_> = (|| {
            draft_model(case, &dir)?;
            Ok((load_dyn(case, &dir, &o, level)?, load_drafting_dyn(case, &dir, &o, 7)?, ref_model(&dir)?))
        })();
        let _ = std::fs::remove_dir_all(&dir);
        let (mut plain, mut beside, mut reference) = r?;
        if plain.as_step(3)?.is_none() || beside.as_step(3)?.is_none() {
            return err(format!("{case}: no scheduler's step"));
        }
        let vocab = plain.desc().vocab as u32;
        // (each engine's own most rows of a pass: a prompt in other pieces has other bits, with a draft model or without)
        let own = [ModelStep::chunk(&plain), ModelStep::chunk(&beside)];
        println!(
            "{case}: a prompt's piece of up to {} rows attends as a step's without a draft model, of up to {} with one",
            plain.split_rows, beside.split_rows
        );
        println!("{case}: a pass takes {} rows without a draft model and {} with one; the pieces are of the fewer", own[0], own[1]);
        for (n, chunk) in
            [(5usize, 512usize), (16, 16), (17, 512), (31, 16), (100, 64), (333, 512), (500, 16), (900, 512)].map(|(n, c)| (n, c.min(own[0]).min(own[1])))
        {
            let text = user_prompt(n, n + STEPS, vocab);
            plain.few.way.set(Way::Few);
            let few = read(&mut plain, &text, n, chunk)?;
            plain.few.way.set(Way::Whole);
            let own_split = std::mem::replace(&mut plain.split_rows, beside.split_rows);
            let whole = read(&mut plain, &text, n, chunk)?;
            plain.split_rows = own_split;
            let drafting = read(&mut beside, &text, n, chunk)?;
            let want = ref_pass(&mut reference, &text, n - 1, None, None)?.rows;
            let same =
                |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).filter(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())).count();
            let far = |got: &[Vec<f32>]| got.iter().zip(&want).map(|(g, w)| apart(w, g)).collect::<Vec<f64>>();
            let (f, d) = (far(&few), far(&drafting));
            let most = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
            // (a last piece of 2 rows to the limit attends as a step's rows with a draft model alone: its keys have other last bits too, and so have the steps that read them)
            let last = (n - 1) % chunk + 1;
            let other_keys = last > plain.split_rows && last <= beside.split_rows && n > chunk;
            let ok = same(&whole, &drafting) == STEPS + 1 && (other_keys || same(&few[1..], &drafting[1..]) == STEPS);
            fails += !ok as usize;
            println!(
                "{} {case} at {level}, {n} tokens in pieces of {chunk}: with a draft model the bits of every row run to the end in {} of {} rows; the engine without one has them in the prompt's row {}, in the steps after it {} of {STEPS}; \
                 the prompt's rows are {:.2e} apart; from the CPU reference {:.4e} without and {:.4e} with a draft model, the steps after it {:.2e} and {:.2e} at most",
                if ok { "PASS" } else { "FAIL" },
                same(&whole, &drafting),
                STEPS + 1,
                if same(&few[..1], &drafting[..1]) == 1 { "too" } else { "not" },
                same(&few[1..], &drafting[1..]),
                apart(&drafting[0], &few[0]),
                f[0],
                d[0],
                most(&f[1..]),
                most(&d[1..]),
            );
        }
    }
    match fails {
        0 => Ok(()),
        n => err(format!("besidecheck: {n} failed")),
    }
}

/// The scores after the first `n` tokens of `text`, read in pieces of `chunk`, and after each of the others, a step each.
fn read(e: &mut Dyn, text: &[u32], n: usize, chunk: usize) -> Result<Vec<Vec<f32>>> {
    let by = chunk.min(ModelStep::chunk(e));
    let mut out = vec![fill(e, 0, &text[..n], by, true)?.ok_or_else(|| Error("no scores after a prompt".into()))?];
    for (at, &t) in text.iter().enumerate().skip(n) {
        room(e, 0, at + 1)?;
        e.decode(&[Next::new(t, at, &[0])])?;
        out.push(ModelStep::logits(e, 0)?);
    }
    e.release(&[0])?;
    Ok(out)
}
