//! The check that a pass's rows are read through the slots its tables were made from: `glyd-engine passrowscheck [--plant slots]`. A draft head's pass moves the rows a guess is asked at to its first, and a
//! block draft model's holds its blocks', so the pass's own list of slots is not theirs. Every such attention is read by the parts kernel too, which goes by each row's own table (`Dyn::beside`).

use super::*;
use crate::sched::{Followed, ModelStep, PrefillJob, Row};

/// How far a head of a row may be from what the parts kernel reads, a share of its size. Both round the probabilities and the output to bf16, which leaves either within 0.006 of the exact sums (attncheck);
/// a row read by a wrong table is about its whole size away.
const OFF: f64 = 0.03;

/// The random models whose draft head has the attention this is of: its last attention takes the rows asked for a guess, or (`true`) its rows are blocks.
const CASES: [(&str, bool); 3] = [("nemotron-h", false), ("qwen35", false), ("muse-glimmer", true)];

/// `passrowscheck`: the cases one after another; with --plant slots each pass's rows take the slots of the pass's own list, and every case has to fail.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let plant = match a.flag("plant") {
        None => false,
        Some("slots") => true,
        Some(other) => return err(format!("passrowscheck --plant {other}: slots")),
    };
    let mut fails = 0;
    for (case, blocks) in CASES {
        let dir = std::env::temp_dir().join(format!("glyd-passrows-{case}-{}", std::process::id()));
        let read = made(case, blocks, &dir).and_then(|()| read(case, &dir, plant));
        let _ = std::fs::remove_dir_all(&dir);
        let read = read?;
        // (those whose rows are not the pass's own first ones: what this is of)
        let own: Vec<f64> = read.iter().filter(|r| r.1).map(|r| r.2).collect();
        let most = read.iter().map(|r| r.2).fold(0f64, f64::max);
        let ok = !own.is_empty() && most <= OFF;
        println!(
            "{} {case}: {} attentions of {} rows of four sequences, {} of them of {}: the furthest head {most:.2e} from the parts kernel's (bound {OFF}){}",
            if ok { "PASS" } else { "FAIL" },
            read.len(),
            read.iter().map(|r| r.0).sum::<usize>(),
            own.len(),
            if blocks { "a pass's blocks" } else { "the rows asked for a guess" },
            if plant { ", the slots taken from the pass's own list" } else { "" }
        );
        fails += !ok as usize;
    }
    match fails {
        0 => Ok(()),
        n => err(format!("passrowscheck: {n} of {} cases failed", CASES.len())),
    }
}

/// The case's model with its draft head in `dir`; a block draft model with four query heads to a key head, and its first layer's rows in their order.
fn made(case: &str, blocks: bool, dir: &Path) -> Result<()> {
    if !blocks {
        return draft_model(case, dir);
    }
    muse_glimmer_random(dir)?;
    block_drafter(dir, &dir.join("drafter"), |mut c, layers| {
        c["num_key_value_heads"] = json!(2);
        plain_block(c, layers)
    })
}

/// The attentions of the head's passes (`Beside::read`) after the prompts of four sequences, each read alone, and after a step in which each has a token and three guesses: two of the four are asked for guesses then,
/// neither the first of the pass nor beside each other. The sequences' slots are not in the order of their rows.
fn read(case: &str, dir: &Path, first_slots: bool) -> Result<Vec<(usize, bool, f64)>> {
    let (k, slots, lens) = (crate::plan::HEAD_GUESSES, [[3i32], [1], [0], [2]], [41usize, 30, 57, 23]);
    let mut e = load_drafting_dyn(case, dir, &DynOpts { ctx: 256, ..dyn_opts(level_layout("wren")?) }, k)?;
    if e.serve_rows(slots.len())?.is_none_or(|n| n < slots.len()) {
        return err(format!("{case}: no scheduler's step for {} sequences", slots.len()));
    }
    let vocab = e.desc().vocab;
    let mut texts: Vec<Vec<u32>> =
        lens.iter().enumerate().map(|(u, &n)| (0..n).map(|i| ((i * 7919 + u * 104_729) % (vocab - 3) + 3) as u32).collect()).collect();
    // (only the head's passes are looked at: the model's own steps are captured as graphs, which hold no read back)
    let mut all = Vec::new();
    let mut followed = |e: &mut Dyn, seqs: &[Followed]| -> Result<()> {
        *e.beside.borrow_mut() = Some(crate::dynamic::attn::Beside { first_slots, ..Default::default() });
        let r = e.follow(seqs);
        all.extend(e.beside.borrow_mut().take().map(|b| b.read).unwrap_or_default());
        r.map(|_| ())
    };
    for (u, &n) in lens.iter().enumerate() {
        e.grow(slots[u][0], n + 2 + k)?;
        let chosen = e.prefill_many(&[PrefillJob { pages: &slots[u], start: 0, tokens: &texts[u], last: true }])?;
        texts[u].extend(chosen.iter().flatten().map(|s| s.token));
        followed(&mut e, &[Followed { slot: slots[u][0], pos: 0, next: &texts[u][1..], guesses: k }])?;
    }
    // (some tokens and not the head's as the guesses, each then the text's next token whatever the model would have kept: the head reads every row)
    let ahead: Vec<Vec<u32>> = (0..lens.len()).map(|u| (0..k).map(|i| ((u * 31 + i * 17 + 5) % vocab) as u32).collect()).collect();
    let rows: Vec<Row> = (0..lens.len()).map(|u| Row { drafts: &ahead[u], ..Row::new(texts[u][lens[u]], lens[u], &slots[u]) }).collect();
    let out = ModelStep::decode(&mut e, &rows)?;
    drop(rows);
    for (u, a) in ahead.iter().enumerate() {
        texts[u].extend(a.iter().copied().chain([out[u * (k + 1) + k].token]));
    }
    let seqs: Vec<Followed> = (0..lens.len())
        .map(|u| Followed { slot: slots[u][0], pos: lens[u], next: &texts[u][lens[u] + 1..], guesses: if u % 2 == 1 { k } else { 0 } })
        .collect();
    followed(&mut e, &seqs)?;
    Ok(all)
}
