//! A released block draft model held to the CPU reference on its own weights, and to other readings of its config (`headkeep --draft DIR --against RELEASE`, development).
//!
//! `draftcheck` holds small random drafters to the reference. Neither says whether a release was read as its makers meant it: a random drafter's guesses are right for no text, and the engine and the
//! reference take the same description. Nor has a random one a release's shapes: a context's product six layers wide, queries wider than the model, sixteen of them to a key-value head, a context of a
//! thousand tokens. So this reads one reply of a release twice. At a few places its block's rows are the engine's against the reference's, on the taps the engine itself read; and at more places the
//! reference guesses under each of several readings, whose share of right guesses names the one that was meant.
//!
//! What the reference reads is read from the release's own files here, the embedding too, and not taken from what the engine found in them: a release whose mask token's row was not the model's was read
//! wrong by the engine and by a reference that was given the model's table, and every row agreed.

use super::head::BlockTrace;
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{Body, Mixer};
use crate::runtime::reference::{matvec, mtp::RefDSpark, norm::norm};

/// The replies read.
const TEXTS: usize = 2;
/// The places of a reply where a block is kept, by the tokens written before it; and those of them where it is held to the reference on its whole context.
const PLACES: [usize; 8] = [0, 2, 5, 9, 17, 33, 65, 129];
const HELD: [usize; 2] = [0, 65];
/// The context rows a reading is given, the last ones: a rotary's scores are of distances alone, so the block reads them as it would at their own positions.
const NEAR: usize = 128;
/// The most a row's logits may be off the reference's, relative to their size, both without their mean: six-bit codes stand for the 16-bit weights that the reference has.
const OFF: f64 = 0.25;

/// One way to read a release's config or its file. Each is undone by being done again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reading {
    AsRead,
    FirstRow,
    Causal,
    Sinks,
    Places,
    Order,
    Late,
    Codes,
    Alone,
    Mask,
    Whole,
}

impl Reading {
    const ALL: [Reading; 11] = [
        Reading::AsRead,
        Reading::FirstRow,
        Reading::Causal,
        Reading::Sinks,
        Reading::Places,
        Reading::Order,
        Reading::Late,
        Reading::Codes,
        Reading::Alone,
        Reading::Mask,
        Reading::Whole,
    ];

    fn said(self) -> &'static str {
        match self {
            Reading::AsRead => "as the engine reads it",
            Reading::FirstRow => "the first guess from the last token's own row, or not from it",
            Reading::Causal => "the block's rows causal where they are not, and not where they are",
            Reading::Sinks => "without the sinks",
            Reading::Places => "the block one position further from its context, whose last row stands twice",
            Reading::Order => "the taps in the other order",
            Reading::Late => "each context row with the taps of the token before it",
            Reading::Codes => "the two codes of a byte the other way about",
            Reading::Alone => "without a context but its last row",
            Reading::Mask => "the open places from the model's row of the mask token, not from the draft model's own",
            Reading::Whole => "a Markov head's or a selector's choice among the whole vocabulary, not among the largest logits",
        }
    }

    /// The draft model read this way, or again as it was.
    fn turn(self, ds: &mut RefDSpark, layers: usize) -> Result<()> {
        let flash = ds.head.dspark.as_mut().and_then(|d| d.flash.as_mut()).ok_or_else(|| Error("a block draft model without its form".into()))?;
        match self {
            Reading::FirstRow => flash.fill = !flash.fill,
            Reading::Causal => flash.causal = (0..layers).filter(|l| !flash.causal.contains(l)).collect(),
            Reading::Codes => {
                // (a release's codes are of its products alone: the context's, the feed-forwards' and the second table of pairs)
                let swap = |p: &mut crate::runtime::reference::Params, role: &str, cols: usize| -> Result<()> {
                    if let Some(w) = p.opt(role) {
                        let mut w = w.to_vec();
                        w.chunks_exact_mut(2).for_each(|c| c.swap(0, 1));
                        p.put(role, &[w.len() / cols, cols], w);
                    }
                    Ok(())
                };
                let (hidden, rank) = (ds.hidden, flash.pairs.map_or(0, |p| p.rank));
                let wide = ds.p.vec("main_proj")?.len() / hidden;
                swap(&mut ds.p, "main_proj", wide)?;
                if rank > 0 {
                    swap(&mut ds.p, "pair_after", rank)?;
                }
                for b in &mut ds.blocks {
                    let up = b.p.opt("up").map_or(0, <[f32]>::len) / hidden;
                    swap(&mut b.p, "gate", hidden)?;
                    swap(&mut b.p, "up", hidden)?;
                    if up > 0 {
                        swap(&mut b.p, "down", up)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// A block of the engine's: its place in the reply, the tokens of the context, its last token, its guesses and their rows of the model's head.
struct At {
    out: usize,
    pos: usize,
    anchor: u32,
    drafts: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

/// What the reference has of the release, the reply being read and the figures so far.
pub(super) struct Against {
    embed: Vec<f32>,
    head: Vec<f32>,
    /// The mask token, and the model's row of it where the draft model has its own (`Reading::Mask`).
    noise: usize,
    other: Option<Vec<f32>>,
    /// The model's final norm, which the last tap is read through where it is the last layer's.
    last: Option<(crate::runtime::kinds::Norm, Vec<f32>)>,
    ds: RefDSpark,
    targets: usize,
    taps: Vec<Vec<f32>>,
    at: Vec<At>,
    texts: usize,
    /// By reading: the places, those whose first guess is the token written, those whose second is too, and all the guesses up to each place's first wrong one.
    kept: Vec<(Reading, [usize; 4])>,
    /// The engine's own at the same places.
    own: [usize; 4],
    /// The reference's guesses, first ones and later ones, and those that are another token where it chooses among the whole vocabulary (`Reading::Whole`).
    whole: [(usize, usize); 2],
    /// The guessing rows of the engine's blocks, and those of a whole one.
    rows: std::collections::BTreeSet<usize>,
    guesses: usize,
    /// The rows held to the reference: how many, those with the same best token, and the furthest; and the nearest of the same rows to the reference on the taps in the other order.
    held: (usize, usize, f64, f64),
    /// The last tap's rows read by the model's own head, and those that give the token written.
    read: (usize, usize),
}

/// How far `a` is from `b` relative to `b`'s size, both without their mean (a softmax does not see it).
fn off(a: &[f32], b: &[f32]) -> f64 {
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64;
    let (ma, mb) = (mean(a), mean(b));
    let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (&x, &y)| (d + (x as f64 - ma - y as f64 + mb).powi(2), n + (y as f64 - mb).powi(2)));
    match d.is_finite() {
        true => (d / n.max(1e-30)).sqrt(),
        false => f64::INFINITY,
    }
}

fn best(z: &[f32]) -> u32 {
    z.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (t, &v)| if v > b.1 { (t, v) } else { b }).0 as u32
}

/// `v` with the parts of `n` targets in the other order.
fn turned(v: &[f32], n: usize) -> Vec<f32> {
    v.chunks(v.len() / n.max(1)).rev().flatten().copied().collect()
}

impl Against {
    /// The draft model in `drafter` (in 16 bits) beside the model in `dir`, whose embedding, head and final norm `release` holds in 16 bits.
    pub(super) fn of(dir: &std::path::Path, drafter: &std::path::Path, release: &std::path::Path) -> Result<Against> {
        use glyd_gpu::safetensors::Checkpoint;
        let open = |d: &std::path::Path| Checkpoint::open(d).map_err(|e| Error(format!("{}: {e}", d.display())));
        let read = |ck: &Checkpoint, n: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let shape: Vec<usize> = ck.get(n).ok_or_else(|| Error(format!("--against: no tensor {n}")))?.1.shape.iter().map(|&x| x as usize).collect();
            let mut v = vec![0u16; shape.iter().product()];
            ck.read_bf16(n, &mut v).map_err(|e| Error(format!("--against: {n}: {e}")))?;
            Ok((shape, v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()))
        };
        let m = crate::runtime::config::ModelConfig::load(dir)?;
        let kinds = crate::runtime::describe::describe_dir_of(dir, &m)?.0;
        let layers = m.layers().ok_or_else(|| Error(format!("{}: a config that counts no layers", dir.display())))?;
        let target = crate::runtime::drafter::Target { hidden: kinds.desc.hidden, vocab: kinds.desc.vocab, layers };
        let d = crate::runtime::drafter::drafter_in(drafter, target)?;
        let (ck, own) = (open(release)?, open(drafter)?);
        let targets = d.form().targets.clone();
        let last = match targets.last() {
            Some(&l) if l + 1 == layers && kinds.desc.embed.streams <= 1 => Some((kinds.desc.final_norm, read(&ck, &kinds.final_norm)?.1)),
            _ => None,
        };
        // (the draft model's own table where its files hold one, whatever its config says of it; and over it the mask token's row where a file of its own holds that)
        let (noise, wide) = (d.form().noise as usize, d.hidden);
        let mut embed = read(&ck, &kinds.embed)?.1;
        let models = embed.get(noise * wide..(noise + 1) * wide).ok_or_else(|| Error(format!("--against: token {noise} past the embedding")))?.to_vec();
        if own.get("embed_tokens.weight").is_some() {
            let theirs = read(&own, "embed_tokens.weight")?.1;
            let n = theirs.len().min(embed.len());
            embed[..n].copy_from_slice(&theirs[..n]);
        }
        if let Some((_, row)) = &d.tables.mask {
            embed[noise * wide..(noise + 1) * wide].iter_mut().zip(row).for_each(|(e, &x)| *e = f32::from_bits((x as u32) << 16));
        }
        let other = (embed[noise * wide..(noise + 1) * wide] != models[..]).then_some(models);
        Ok(Against {
            embed,
            head: read(&ck, kinds.head.as_deref().unwrap_or(&kinds.embed))?.1,
            noise,
            other,
            last,
            ds: RefDSpark::apart(&d, &|n: &str| read(&own, n).ok())?,
            targets: targets.len(),
            taps: Vec::new(),
            at: Vec::new(),
            texts: 0,
            kept: Reading::ALL.iter().map(|&r| (r, [0; 4])).collect(),
            own: [0; 4],
            whole: Default::default(),
            rows: Default::default(),
            guesses: d.form().guesses(),
            held: (0, 0, 0.0, f64::INFINITY),
            read: (0, 0),
        })
    }

    /// Whether the reply of `written` tokens so far is still read: its passes are traced.
    pub(super) fn reads(&self, written: usize) -> bool {
        self.texts < TEXTS && written <= PLACES[PLACES.len() - 1] + 1
    }

    /// The passes `blocks` the draft model ran since it was last asked, `written` tokens of the reply chosen.
    pub(super) fn add(&mut self, blocks: Vec<BlockTrace>, written: usize) -> Result<()> {
        for b in blocks {
            match b {
                BlockTrace::Context { pos, tokens, taps } => {
                    let wide = taps.len() / tokens.len().max(1);
                    if pos > self.taps.len() || wide == 0 {
                        return err(format!("--against: a context at {pos}, where {} positions were read before it", self.taps.len()));
                    }
                    self.taps.truncate(pos);
                    self.taps.extend(taps.chunks(wide).map(|r| r.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect::<Vec<f32>>()));
                }
                BlockTrace::Block { pos, anchor, drafts, logits, .. } => {
                    if let Some(out) = written.checked_sub(1).filter(|o| PLACES.contains(o)) {
                        self.at.push(At { out, pos, anchor, drafts, logits });
                    }
                }
            }
        }
        Ok(())
    }

    /// The reply `out` is written: its places are read, and the next reply begins.
    pub(super) fn end(&mut self, out: &[u32]) -> Result<()> {
        let (taps, at) = (std::mem::take(&mut self.taps), std::mem::take(&mut self.at));
        if self.texts >= TEXTS || at.is_empty() {
            return Ok(());
        }
        self.texts += 1;
        let layers = self.ds.blocks.len() / 2;
        if let (Some(row), 1..) = (at.first().and_then(|a| taps.get(a.pos.checked_sub(1)?)), self.targets) {
            let rms = |v: &[f32]| (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt();
            let sizes: Vec<String> = row.chunks(row.len() / self.targets).map(|t| format!("{:.3}", rms(t))).collect();
            println!("TAPS of the prompt's last token, the root mean square of each: {}", sizes.join(", "));
        }
        let form = self.ds.head.dspark.clone().ok_or_else(|| Error("--against: a draft model without a block".into()))?;
        for a in &at {
            // (the reference's block is whole, so that one the engine cut has to be the first rows of it; where a drafter that reads both ways is cut by hand, the reference is cut with it)
            if let Some(x) = self.ds.head.dspark.as_mut().filter(|_| super::block::cut_asked() == Some(2)) {
                x.block = form.block - form.guesses() + a.logits.len();
            }
            let ctx = taps.get(..a.pos).ok_or_else(|| Error(format!("--against: a block at {} on a context of {}", a.pos, taps.len())))?;
            // (the tokens written after the block's own)
            let next = &out[a.out + 1..];
            if next.len() < 2 || ctx.is_empty() {
                continue;
            }
            let count = |n: &mut [usize; 4], guesses: &[u32]| {
                // (of a whole block's guesses those the engine was asked for)
                let right = guesses.iter().take(a.drafts.len()).zip(next).take_while(|(g, t)| g == t).count();
                *n = [n[0] + 1, n[1] + (right > 0) as usize, n[2] + (right > 1) as usize, n[3] + right];
            };
            count(&mut self.own, &a.drafts);
            self.rows.insert(a.logits.len());
            if let (Some((n, w)), Some(row)) = (&self.last, ctx.last()) {
                // (the residual after the last layer, through the model's own norm and head: the token it wrote there)
                let x = norm(n, &row[row.len() - self.ds.hidden..], Some(w), None);
                self.read = (self.read.0 + 1, self.read.1 + (best(&matvec(&self.head, self.ds.hidden, &x)) == a.anchor) as usize);
            }
            if HELD.contains(&a.out) {
                let r = self.ds.draft_taking(ctx, a.anchor, &self.embed, &self.head, &a.drafts)?.base;
                let other: Vec<Vec<f32>> = ctx.iter().map(|c| turned(c, self.targets)).collect();
                let other = self.ds.draft_taking(&other, a.anchor, &self.embed, &self.head, &a.drafts)?.base;
                for ((e, r), o) in a.logits.iter().zip(&r).zip(&other) {
                    let h = &mut self.held;
                    *h = (h.0 + 1, h.1 + (best(e) == best(r)) as usize, h.2.max(off(e, r)), h.3.min(off(e, o)));
                    println!("ROW of the block after token {}: {:.4} off the reference's, best token {} and {}", a.pos, off(e, r), best(e), best(r));
                }
            }
            let mut as_read = Vec::new();
            for (reading, n) in &mut self.kept {
                let pairs = self.ds.head.dspark.as_ref().and_then(|x| x.flash.as_ref()).and_then(|f| f.pairs);
                // (a reading of what this release has not is none)
                if *reading == Reading::Mask && self.other.is_none() || *reading == Reading::Whole && pairs.is_none() {
                    continue;
                }
                let mut near: Vec<Vec<f32>> = ctx[ctx.len().saturating_sub(NEAR)..].to_vec();
                match reading {
                    Reading::Places => near.extend(near.last().cloned()),
                    Reading::Order => near.iter_mut().for_each(|c| *c = turned(c, self.targets)),
                    Reading::Late => near.rotate_right(1),
                    Reading::Alone => near.drain(..near.len() - 1).for_each(drop),
                    _ => {}
                }
                if near.is_empty() {
                    continue;
                }
                let sinks: Vec<bool> = self.ds.blocks.iter().map(|b| matches!(&b.block.body, Body::Mixer(Mixer::Attention(a)) if a.sinks)).collect();
                let without = |ds: &mut RefDSpark, on: bool| {
                    for (b, &had) in ds.blocks.iter_mut().zip(&sinks) {
                        if let Body::Mixer(Mixer::Attention(a)) = &mut b.block.body {
                            a.sinks = had && on;
                        }
                    }
                };
                reading.turn(&mut self.ds, layers)?;
                without(&mut self.ds, *reading != Reading::Sinks);
                // (the model's row changed about with the draft model's own, and back)
                let wide = self.ds.hidden;
                let mut turn_row = |embed: &mut [f32]| {
                    if let Some(o) = self.other.as_mut().filter(|_| *reading == Reading::Mask) {
                        embed[self.noise * wide..(self.noise + 1) * wide].swap_with_slice(o);
                    }
                };
                let choices = |ds: &mut RefDSpark, top: Option<usize>| {
                    let of = ds.head.dspark.as_mut().and_then(|x| x.flash.as_mut()).and_then(|f| f.pairs.as_mut());
                    if let (Some(p), Some(top), Reading::Whole) = (of, top, *reading) {
                        p.top = top;
                    }
                };
                turn_row(&mut self.embed);
                choices(&mut self.ds, Some(usize::MAX));
                let r = self.ds.draft(&near, a.anchor, &self.embed, &self.head);
                choices(&mut self.ds, pairs.map(|p| p.top));
                turn_row(&mut self.embed);
                without(&mut self.ds, true);
                reading.turn(&mut self.ds, layers)?;
                let tokens = r?.tokens;
                count(n, &tokens);
                match reading {
                    Reading::AsRead => as_read = tokens,
                    Reading::Whole => {
                        for (j, (x, y)) in as_read.iter().zip(&tokens).enumerate() {
                            let w = &mut self.whole[(j > 0) as usize];
                            *w = (w.0 + 1, w.1 + (x != y) as usize);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The figures, and whether the engine's rows are the reference's.
    pub(super) fn say(&self) -> bool {
        let (rows, same, far, other) = self.held;
        let ok = rows > 0 && far <= OFF && other > OFF;
        println!(
            "{} the released draft model against the CPU reference on its own weights and the taps the engine read: {rows} rows, the furthest {far:.4} off (at most {OFF}), the same best token in {same}; the control, the \
             reference on the taps in the other order: the nearest {other:.4} off (past {OFF})",
            if ok { "PASS" } else { "FAIL" }
        );
        if self.last.is_some() {
            println!("     the last tap through the model's own norm and head gives the token the model wrote at {} of {} places", self.read.1, self.read.0);
        }
        println!(
            "     the engine's guesses at the places read: the first is the model's token at {} of {}, the second too at {}, {:.2} kept a place",
            self.own[1],
            self.own[0],
            self.own[2],
            self.own[3] as f64 / self.own[0].max(1) as f64
        );
        println!("     the rows of a block that guess: {:?} of {}", self.rows, self.guesses);
        let table = match &self.other {
            Some(_) => "its own row of the mask token, which is not the model's",
            None => "the model's row of the mask token, and none of its own",
        };
        println!("     the reference reads {table}");
        for (r, n) in self.kept.iter().filter(|x| x.1[0] > 0) {
            let kept = n[3] as f64 / n[0] as f64;
            println!("READING {}: the first guess is the model's token at {} of {}, the second too at {}, {kept:.2} kept a place", r.said(), n[1], n[0], n[2]);
        }
        if self.whole[0].0 > 0 {
            let [(first, a), (later, b)] = self.whole;
            println!("WHOLE the reference's choice among the whole vocabulary is another token for {a} of {first} first guesses and {b} of {later} later ones");
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    /// The parts of a row in the other order, and a difference that a shift of a whole row does not make.
    #[test]
    fn a_row_turned_and_how_far_two_are_apart() {
        assert_eq!(super::turned(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3), [5.0, 6.0, 3.0, 4.0, 1.0, 2.0]);
        assert_eq!(super::off(&[3.0, 5.0], &[1.0, 3.0]), 0.0);
        assert!(super::off(&[3.0, 1.0], &[1.0, 3.0]) > 1.9 && super::off(&[f32::NAN, 1.0], &[1.0, 3.0]).is_infinite());
        assert_eq!(super::best(&[0.5, 2.0, 2.0]), 1);
    }
}
