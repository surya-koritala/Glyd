//! What `roundcheck` holds the rows of a random model to where a row beside others is past the kind's bound from the same row alone: the CPU's f32 reference taking each run's
//! own choices. After a choice of experts or pools made apart the two runs compute two different sums, so how far their logits are from each other says nothing of either. Each
//! of the two runs is asked instead:
//!   - whether each choice it made is what the router, or the indexer, gives on the input that very run read. Without this a run that took another row's experts would pass: the
//!     reference taking the same wrong experts agrees with it;
//!   - how far its logits lie from the reference's on those choices, in units of what the reference itself moves when what every product reads and gives, and the residual, are in
//!     bf16, which is how the engine stores them. That unit is measured for each row, since one row's logits hang on a last digit a hundred times more than another's, and it is
//!     the mean of `TIMES` runs that round by chance: a single run can happen to move a row's logits hardly at all, and every row would then look far from it.
//!
//! A single row's figure rolls with any change of a last digit, so a row has a wide limit (`ROW`) and the rows of a case together narrow ones: their median (`MEDIAN`), and how many
//! of them lie past `FAR` (`SHARE`). A row within the kind's own bound of the reference is within the first limit whatever its unit. A best token has to be the reference's only where
//! the rounding leaves it the reference's.
//!
//! What this check sees is an error several times the size of rounding in many rows, and a row whose history shows another's choice. One bad row in a whole case, its choices right and its logits
//! less than `ROW` units off, passes (rounding alone moves one row in some 40,000 by 32 of its units, so the limit cannot be much lower). Where a row's experts are computed beside others,
//! `moecheck` holds them bit for bit to the same rows in smaller calls. A product that is off by a last place or two is below this check too: the kernels' own tests and `logitscheck` are held to
//! that, product by product and bit by bit.

use super::{first_apart, ref_indexed_blocks, ref_model, ref_pass_of, Beside, Ch, Hist, RefRun, Routers, BESIDE_KL};
use crate::dynamic::kindcheck::NEAR;
use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind};
use crate::ffi::{err, Error, Result};
use crate::runtime::kinds::{Body, IndexForm, Indexer, Mixer};
use crate::runtime::reference::{ffn::margin_between, mla::Picked, model::RefModel, products_rounded};
use std::cell::RefCell;
use std::collections::{btree_map::Entry, BTreeMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// The most a single row may lie from the reference, in times what the reference moves by rounding.
const ROW: f64 = 64.0;
/// The most the rows of a case may lie from it by their median.
const MEDIAN: f64 = 2.0;
/// Of the rows of a case, the part that may lie further than `FAR` from it.
const SHARE: f64 = 1.0 / 8.0;
const FAR: f64 = 6.0;
/// The runs of the reference with its rounding that a row's unit is the mean of.
const TIMES: u64 = 5;
/// The tokens from which on a sequence's runs of the reference go side by side: under it loading a reference for each takes longer than running them one after another.
const LONG: usize = 128;
/// The least move a distance is measured in: a tenth of the kind's mean bound, under which a KL is the last digits of the logits themselves.
const LEAST: f64 = BESIDE_KL.0 / 10.0;

/// One row of a comparison, run again both ways with the choices kept: its logits alone and beside others, each run's history of choices up to it, its sequence's
/// tokens up to and with its own, and how many of them are the prompt.
pub(super) struct Kept {
    pub alone: Vec<f32>,
    pub beside: Vec<f32>,
    pub choices: (Ch, Ch),
    pub tokens: Vec<u32>,
    pub prompt: usize,
}

/// The rows of a comparison as they were judged: how many held within the kind's bound of the row alone with no choice apart, how many by the reference alone, how many
/// failed, and a line for each row of the last two.
#[derive(Debug, Default)]
pub(super) struct Verdict {
    pub held: usize,
    held_kl: f64,
    pub shown: usize,
    pub failed: usize,
    pub notes: Vec<String>,
}

impl Verdict {
    /// None failed, and the rows with no choice apart are within the kind's mean.
    pub fn ok(&self) -> bool {
        self.failed == 0 && self.held_kl / self.held.max(1) as f64 <= BESIDE_KL.0
    }

    pub fn words(&self) -> String {
        format!(
            "{} rows show no choice apart and are within the kind's bound (KL mean {:.3e}, at most {:e}), {} hold to the reference on each run's own choices, {} fail",
            self.held,
            self.held_kl / self.held.max(1) as f64,
            BESIDE_KL.0,
            self.shown,
            self.failed
        )
    }
}

/// One run of a sequence against the reference on that run's choices.
struct OnOwn {
    rows: Rc<Passes>,
    /// The first position whose choice is not what its own input gives, in words.
    stray: Option<(usize, String)>,
}

/// The reference's logits of a sequence from its prompt's last token on.
struct Passes {
    exact: Vec<Vec<f32>>,
    /// The same with its products and its residual rounded to bf16, `TIMES` times.
    rounded: Vec<Vec<Vec<f32>>>,
}

/// A sequence's tokens and how many of them are its prompt, with the choices taken: the experts a layer and a token, the picks an indexer and a token.
type Taken = (Vec<u32>, usize, Vec<Vec<Vec<usize>>>, Vec<Vec<Vec<usize>>>);

/// The reference's own picks of a sequence, a list an indexer of each token's, and the indexers.
type OwnPicks = (Vec<Vec<Picked>>, Vec<Indexer>);

/// The entries the reference takes for the query at token `i` where a row's history holds the whole pools `pools`; `p`: the reference's own pick of that query. The entries of the pool still
/// open are no choice: the reference's own. A `grouped` indexer picks among the groups closed before the query's own, which the query reads up to itself whatever that scores: so its own
/// group is no pick even where the query is the group's last token.
fn taken_of(p: &Picked, grouped: bool, i: usize, pools: &[usize]) -> Vec<usize> {
    let b = p.block.max(1);
    let whole = if grouped { i / b } else { (i + 1) / b };
    pools.iter().flat_map(|q| q * b..(q + 1) * b).chain(p.own.iter().copied().filter(|e| e / b >= whole)).collect()
}

/// The random model in `dir` on the reference, loaded once, with its routers. A pass over the same tokens and choices as one before it is not run again: most steps past 16
/// rows give a row the same choices.
pub(super) struct ByReference<'a> {
    dir: PathBuf,
    routers: &'a Routers,
    model: RefCell<Option<RefModel>>,
    /// The reference's logits and those with its rounding, by what was taken; and the reference's own picks of a sequence.
    passes: RefCell<BTreeMap<Taken, Rc<Passes>>>,
    own: RefCell<BTreeMap<Vec<u32>, Rc<OwnPicks>>>,
    /// Each judged row's distance from the reference, by its tokens and its logits: a row that several comparisons repeat counts once.
    far: RefCell<BTreeMap<(Vec<u32>, Vec<u32>), f64>>,
}

impl<'a> ByReference<'a> {
    pub fn new(dir: &Path, routers: &'a Routers) -> ByReference<'a> {
        ByReference { dir: dir.to_path_buf(), routers, model: RefCell::new(None), passes: Default::default(), own: Default::default(), far: Default::default() }
    }

    /// The rows judged as the head of this file says, `most` the largest KL of the kind's bound (`BESIDE_KL`'s, or a caller's own in its place).
    pub fn judge(&self, rows: &[Kept], most: f64) -> Result<Verdict> {
        let mut v = Verdict::default();
        // (rows of one sequence are judged by one pass of the reference over the longest of them)
        let longest = |r: &Kept| (0..rows.len()).filter(|&j| rows[j].tokens.starts_with(&r.tokens)).max_by_key(|&j| rows[j].tokens.len());
        let mut runs: BTreeMap<usize, [OnOwn; 2]> = BTreeMap::new();
        for (i, r) in rows.iter().enumerate() {
            let b = Beside::of(&[(&r.alone, &r.beside)]);
            let figures = format!("KL between the two {:.3e}", b.kl_max);
            let first = match &r.choices {
                (Some(a), Some(c)) => first_apart(Some(self.routers), a, c)?.0,
                _ => None,
            };
            let j = longest(r).unwrap_or(i);
            let [few, many] = match runs.entry(j) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => {
                    let (Some(a), Some(c)) = &rows[j].choices else { return err("a row whose choices were not kept") };
                    e.insert([self.on_own(&rows[j], a)?, self.on_own(&rows[j], c)?])
                }
            };
            let (mut good, mut own, mut said) = (true, true, Vec::new());
            for (who, run, l) in [("alone", &*few, &r.alone), ("beside others", &*many, &r.beside)] {
                let at = r.tokens.len() - r.prompt;
                let want = run.rows.exact.get(at).ok_or_else(|| Error(format!("no row {at} of the reference's")))?;
                let moved: Vec<Beside> = run.rows.rounded.iter().filter_map(|r| r.get(at)).map(|r| Beside::of(&[(want, r)])).collect();
                let unit = moved.iter().map(|m| m.kl_max).sum::<f64>() / moved.len().max(1) as f64;
                let d = Beside::of(&[(want, l)]);
                let far = d.kl_max / unit.max(LEAST);
                self.far.borrow_mut().insert((r.tokens.clone(), l.iter().map(|x| x.to_bits()).collect()), far);
                // (the best token is asked for where every rounded run keeps it too)
                let best = d.top_same == d.clear || moved.iter().any(|m| m.top_same != m.clear);
                let within = d.finite && (d.kl_max <= most || far <= ROW) && best;
                let stray = run.stray.as_ref().filter(|s| s.0 < r.tokens.len());
                good &= within;
                own &= stray.is_none();
                said.push(format!(
                    "{who} KL {:.3e} from the reference, {far:.1} times what rounding moves it ({unit:.3e}; at most {ROW}, or a KL of {most:e}){}{}",
                    d.kl_max,
                    if within { "" } else { ": PAST IT" },
                    stray.map_or(String::new(), |s| format!("; {}", s.1))
                ));
            }
            // (the two runs within the kind's bound of each other with no choice apart: what every kind is held to, and a row either way off the reference is the median's)
            if own && first.is_none() && b.finite && b.kl_max <= most && b.top_same == b.clear {
                v.held += 1;
                v.held_kl += b.kl_max;
                continue;
            }
            good &= own;
            let head = if good { "holds" } else { "FAILED" };
            v.shown += good as usize;
            v.failed += !good as usize;
            let apart = first.map_or("no choice apart".to_string(), |f| format!("first apart at {}", f.words()));
            v.notes.push(format!("row {i}: {head}; on each run's own choices: {}; {figures}, {apart}", said.join("; ")));
        }
        Ok(v)
    }

    /// The rows judged so far taken together, each once: whether their median distance from the reference is within `MEDIAN` and no more than `SHARE` of them are past `FAR`, and in
    /// words. None where none was judged.
    pub fn together(&self) -> Option<(bool, String)> {
        together(self.far.borrow().values().copied().collect())
    }

    /// The sequence of `r` on the reference, taking the choices `h` of one run.
    fn on_own(&self, r: &Kept, h: &Hist) -> Result<OnOwn> {
        let n = r.tokens.len();
        if h.len() < n || h[..n].iter().any(Vec::is_empty) {
            return err("a token whose choices were not kept");
        }
        // (each token's experts, a list a layer of experts)
        let of = |kind: ChoiceKind, at: usize| -> Vec<Vec<usize>> {
            let mut v: Vec<&Choice> = h[at].iter().map(|c| &**c).filter(|c| c.kind == kind).collect();
            v.sort_by_key(|c| c.layer);
            v.iter().map(|c| c.chosen.iter().map(|&e| e as usize).collect()).collect()
        };
        let by_layer = |of: Vec<Vec<Vec<usize>>>| -> Result<Vec<Vec<Vec<usize>>>> {
            let layers = of.first().map_or(0, Vec::len);
            if of.iter().any(|t| t.len() != layers) {
                return err("a token whose choices were not kept in every layer");
            }
            Ok((0..layers).map(|l| of.iter().map(|t| t[l].clone()).collect()).collect())
        };
        let take = by_layer((0..n).map(|i| of(ChoiceKind::Route, i)).collect())?;
        let pools = by_layer((0..n).map(|i| of(ChoiceKind::Pick, i)).collect())?;
        // (an indexer's whole pools as the entries the reference takes: `taken_of`)
        let picks: Vec<Vec<Vec<usize>>> = match pools.is_empty() {
            true => Vec::new(),
            false => {
                let run = self.own_picks(r)?;
                let (own, of) = (&run.0, &run.1);
                if own.len() != pools.len() || of.len() != pools.len() {
                    return err(format!("the picks of {} indexers, where the reference has {}", pools.len(), own.len()));
                }
                let entries = |l: usize, i: usize| -> Result<Vec<usize>> {
                    let v = taken_of(&own[l][i], matches!(of[l].form, IndexForm::Grouped { .. }), i, &pools[l][i]);
                    // (a query reads as many entries whichever pools it picks: with another count the reference would be asked for a sum that no choice gives)
                    if v.len() != own[l][i].own.len() {
                        return err(format!("indexer {l}, token {i}: {} entries to take, where the reference's own pick has {}", v.len(), own[l][i].own.len()));
                    }
                    Ok(v)
                };
                (0..own.len()).map(|l| (0..n).map(|i| entries(l, i)).collect()).collect::<Result<_>>()?
            }
        };
        let key: Taken = (r.tokens.clone(), r.prompt, take, picks);
        let known = self.passes.borrow().get(&key).cloned();
        let rows = match known {
            Some(rows) => rows,
            None => {
                let picks = (!key.3.is_empty()).then_some(&key.3[..]);
                let mut runs = self.each_way(r, &key.2, picks)?;
                let rows = Rc::new(Passes { exact: runs.remove(0), rounded: runs });
                self.passes.borrow_mut().insert(key, rows.clone());
                rows
            }
        };
        Ok(OnOwn { rows, stray: self.stray(&r.tokens, h)? })
    }

    /// The rows of `r` on the reference taking `take` and `picks`: as it computes them, then with its rounding by each of the `TIMES` chances. A long sequence's runs go side by side, each on a
    /// reference loaded for it.
    fn each_way(&self, r: &Kept, take: &[Vec<Vec<usize>>], picks: Option<&[Vec<Vec<usize>>]>) -> Result<Vec<Vec<Vec<f32>>>> {
        let seeds = || std::iter::once(None).chain((1..=TIMES).map(Some));
        if r.tokens.len() < LONG {
            return seeds().map(|seed| Ok(self.pass(r, Some(take), picks, seed)?.rows)).collect();
        }
        let (dir, tokens, prompt) = (&self.dir, &r.tokens[..], r.prompt);
        std::thread::scope(|s| {
            let run = |seed| s.spawn(move || Ok(pass(&mut ref_model(dir)?, tokens, prompt, Some(take), picks, seed)?.rows));
            let runs: Vec<_> = seeds().map(run).collect();
            runs.into_iter().map(|h| h.join().unwrap_or_else(|_| err("the reference stopped"))).collect()
        })
    }

    /// `pass` on the reference that is kept.
    fn pass(&self, r: &Kept, take: Option<&[Vec<Vec<usize>>]>, picks: Option<&[Vec<Vec<usize>>]>, rounds: Option<u64>) -> Result<RefRun> {
        let mut held = self.model.borrow_mut();
        let m = match held.as_mut() {
            Some(m) => m,
            None => held.insert(ref_model(&self.dir)?),
        };
        pass(m, &r.tokens, r.prompt, take, picks, rounds)
    }

    /// The reference's own picks on the sequence of `r`, and its indexers.
    fn own_picks(&self, r: &Kept) -> Result<Rc<OwnPicks>> {
        if let Some(p) = self.own.borrow().get(&r.tokens) {
            return Ok(p.clone());
        }
        let run = self.pass(r, None, None, None)?;
        let p = Rc::new((run.picked, run.indexers));
        self.own.borrow_mut().insert(r.tokens.clone(), p.clone());
        Ok(p)
    }

    /// The first choice of `h` that its own input does not give, by `NEAR` or more: the router's experts on the row it read, the best pools by the scores made of them.
    fn stray(&self, tokens: &[u32], h: &Hist) -> Result<Option<(usize, String)>> {
        for (at, (choices, &t)) in h.iter().zip(tokens).enumerate() {
            for c in choices {
                let chosen: Vec<usize> = c.chosen.iter().map(|&e| e as usize).collect();
                let (own, off) = match &c.from {
                    ChoiceFrom::Router(x) => self.routers.off(c.layer, x, t, &chosen)?,
                    ChoiceFrom::Scores(s) => best_of(s, &chosen),
                };
                if off.is_nan() || off >= NEAR {
                    let what = if c.kind == ChoiceKind::Pick { "the indexer's pools" } else { "the router's experts" };
                    return Ok(Some((
                        at,
                        format!(
                            "NOT ITS OWN CHOICE at position {at}, layer {}: {what} {chosen:?}, where the input it read gives {own:?} ({off:.2e} off)",
                            c.layer
                        ),
                    )));
                }
            }
        }
        Ok(None)
    }
}

/// The reference `m` on `tokens`, the first `prompt` of them the prompt, taking `take` and `picks` where given, its products and its residual rounded to bf16 by the chances of `rounds` where given.
fn pass(
    m: &mut RefModel,
    tokens: &[u32],
    prompt: usize,
    take: Option<&[Vec<Vec<usize>>]>,
    picks: Option<&[Vec<Vec<usize>>]>,
    rounds: Option<u64>,
) -> Result<RefRun> {
    // (the tokens an averaged n-gram embedding read last are the model's, not a layer's: `ref_pass` forgets the layers')
    m.before.clear();
    m.rounds = rounds.is_some();
    let of = indexers(m);
    match rounds {
        Some(seed) => products_rounded(seed, || ref_pass_of(m, of, tokens, prompt - 1, take, picks)),
        None => ref_pass_of(m, of, tokens, prompt - 1, take, picks),
    }
}

/// The blocks of the reference whose picks a row's history holds, in the model's order: `ref_indexed_blocks`', and those of the indexer that keeps pools by the mean of their keys, one list for
/// every head, which the other checks leave to the reference's own.
fn indexers(m: &RefModel) -> Vec<(usize, Indexer)> {
    let mean = |b: usize| match &m.layers[b].block.body {
        Body::Mixer(Mixer::Attention(a)) => a.indexer.clone().filter(|ix| matches!(ix.form, IndexForm::Mean { .. })).map(|ix| (b, ix)),
        _ => None,
    };
    let mut all: Vec<(usize, Indexer)> = ref_indexed_blocks(m).into_iter().chain((0..m.layers.len()).filter_map(mean)).collect();
    all.sort_by_key(|x| x.0);
    all
}

impl Routers {
    /// The experts the router of layer `layer` gives token `token` on the input `x` (bf16), and how far `chosen` is off them by its ranks.
    fn off(&self, layer: usize, x: &[u16], token: u32, chosen: &[usize]) -> Result<(Vec<usize>, f32)> {
        let (m, p) = self.0.get(&layer).ok_or_else(|| Error(format!("layer {layer}: no router of a block of experts")))?;
        let x: Vec<f32> = x.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let r = crate::runtime::reference::ffn::route_of(m, p, &x, token, None)?;
        let off = match same(&r.own, chosen) {
            true => 0.0,
            // (a hash table's choice is the token's alone, with no rank to be near by)
            false if m.router.hash => f32::INFINITY,
            false => margin_between(&r.rank, &r.own, chosen),
        };
        Ok((r.own, off))
    }
}

/// `ByReference::together` of the rows' distances `far`.
fn together(mut far: Vec<f64>) -> Option<(bool, String)> {
    far.sort_by(f64::total_cmp);
    let (mid, most) = (*far.get(far.len() / 2)?, *far.last()?);
    let past = far.iter().filter(|&&f| f.is_nan() || f > FAR).count();
    let words = format!(
        "the {} rows judged by the reference, together: {mid:.2} times what rounding moves it by their median (at most {MEDIAN}), {past} past {FAR} times (at most {:.0} in 100), the farthest {most:.1} times",
        far.len(),
        SHARE * 100.0
    );
    Some((mid <= MEDIAN && past as f64 <= SHARE * far.len() as f64, words))
}

/// The same entries, in any order.
fn same(a: &[usize], b: &[usize]) -> bool {
    let sorted = |v: &[usize]| {
        let mut v = v.to_vec();
        v.sort_unstable();
        v
    };
    sorted(a) == sorted(b)
}

/// The best pools by `scores`, as many as `chosen` holds, and how far `chosen` is off them; NaN where a pool was left out and the scores are not known.
fn best_of(scores: &[f32], chosen: &[usize]) -> (Vec<usize>, f32) {
    let mut best: Vec<usize> = (0..scores.len()).collect();
    if chosen.len() < best.len() && scores.iter().any(|s| s.is_nan()) {
        return (Vec::new(), f32::NAN);
    }
    best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    best.truncate(chosen.len());
    let off = if same(&best, chosen) { 0.0 } else { margin_between(scores, &best, chosen) };
    (best, off)
}

#[cfg(test)]
mod tests {
    use super::super::{random_model, ref_moe_blocks};
    use super::*;
    use crate::runtime::kinds::{Body, Ffn};
    use crate::runtime::reference::bf16;

    /// The reference in an engine's place, its residual in bf16: the logits after the last of `tokens`, and the history of its choices. `other`: the experts the last
    /// token takes in the layers of experts, in place of its routers' own (none: its own).
    fn run(dir: &Path, tokens: &[u32], other: &[Vec<usize>]) -> (Vec<f32>, Hist) {
        let mut m = ref_model(dir).unwrap();
        m.rounds = true;
        let moe = ref_moe_blocks(&m);
        for &b in &moe {
            m.layers[b].routed = Some(Vec::new());
        }
        for (ids, &b) in other.iter().zip(&moe) {
            m.layers[b].take = (1..tokens.len()).map(|_| Vec::new()).chain([ids.clone()]).collect();
        }
        let (mut last, mut hist) = (Vec::new(), Vec::new());
        for (i, &t) in tokens.iter().enumerate() {
            let mut seen = Vec::new();
            last = m.forward_seen(&[t], i as u32, &mut |x| seen.push(x.to_vec())).unwrap().pop().unwrap();
            let of = moe.iter().enumerate().map(|(layer, &b)| {
                let chosen = m.layers[b].routed.as_ref().unwrap()[i].ids.iter().map(|&e| e as i64).collect();
                let x = m.layers[b].norm_in(&seen[b]).iter().map(|&v| (bf16(v).to_bits() >> 16) as u16).collect();
                Rc::new(Choice { layer, kind: ChoiceKind::Route, chosen, from: ChoiceFrom::Router(x) })
            });
            hist.push(of.collect());
        }
        (last, hist)
    }

    /// The pools a history holds of the reference's own pick are that pick again, for every indexer whose history holds pools and every query: one at the end of its pool too, which a grouped
    /// indexer reads as its own group and every other picks or leaves.
    #[test]
    fn the_pools_of_a_pick_are_the_entries_it_reads() {
        for (case, grouped) in [("hunyuan", true), ("glm", false), ("kimi-dsa", false)] {
            let dir = std::env::temp_dir().join(format!("glyd-taken-{case}-{}", std::process::id()));
            random_model(case, &dir).unwrap();
            let mut m = ref_model(&dir).unwrap();
            let tokens: Vec<u32> = (0..70u32).map(|i| 3 + (i * 7919 + 104_729) % 2000).collect();
            let run = pass(&mut m, &tokens, tokens.len(), None, None, None).unwrap();
            assert!(!run.picked.is_empty(), "{case}");
            for (own, ix) in run.picked.iter().zip(&run.indexers) {
                assert_eq!(matches!(ix.form, IndexForm::Grouped { .. }), grouped, "{case}");
                for (i, p) in own.iter().enumerate() {
                    let b = p.block.max(1);
                    // (as the engine keeps them: the pools it chose among, which a grouped indexer's own group is not)
                    let closed = |e: usize| if grouped { e / b < i / b } else { (e / b + 1) * b <= i + 1 };
                    let mut pools: Vec<usize> = p.own.iter().filter(|&&e| closed(e)).map(|e| e / b).collect();
                    pools.dedup();
                    assert_eq!(taken_of(p, grouped, i, &pools), p.own, "{case}, token {i}");
                }
                assert!(own.iter().any(|p| !p.score.is_empty()), "{case}: no query left a pool out");
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// A row that takes its neighbour's experts fails, whether the history shows it or not; the same experts chosen because the row's input asks for them hold.
    #[test]
    fn a_row_that_took_its_neighbours_experts_fails() {
        let dir = std::env::temp_dir().join(format!("glyd-byref-{}", std::process::id()));
        random_model("qwen35moe", &dir).unwrap();
        let m = ref_model(&dir).unwrap();
        let routers = ref_moe_blocks(&m).into_iter().map(|b| match &m.layers[b].block.body {
            Body::Ffn(Ffn::Moe(x)) => (x.clone(), m.layers[b].p.clone()),
            _ => unreachable!(),
        });
        let routers = Routers(routers.enumerate().collect());
        let tokens: Vec<u32> = (0..12u32).map(|i| 3 + (i * 7919 + 104_729) % 200).collect();
        let n = tokens.len();
        let (alone, few) = run(&dir, &tokens, &[]);
        let neighbour: Vec<Vec<usize>> = few[n - 2].iter().map(|c| c.chosen.iter().map(|&e| e as usize).collect()).collect();
        let (beside, shown) = run(&dir, &tokens, &neighbour);
        let by = ByReference::new(&dir, &routers);
        let judge = |h: &Hist| {
            let row =
                Kept { alone: alone.clone(), beside: beside.clone(), choices: (Some(few.clone()), Some(h.clone())), tokens: tokens.clone(), prompt: n - 1 };
            by.judge(&[row], BESIDE_KL.1).unwrap()
        };
        // (the history shows the neighbour's experts, on an input that gives others)
        let v = judge(&shown);
        assert!(!v.ok() && v.failed == 1 && v.notes[0].contains("NOT ITS OWN CHOICE"), "{:?}", v.notes);
        // (the history shows the row's own experts, and the logits are of others)
        let v = judge(&few);
        assert!(!v.ok() && v.failed == 1 && v.notes[0].contains("no choice apart"), "{:?}", v.notes);
        // (the row's inputs ask for those experts: its logits are the reference's on its own choices)
        let mut asked = shown.clone();
        asked[n - 1] = few[n - 2].clone();
        let v = judge(&asked);
        assert!(v.ok() && v.shown == 1 && v.held == 0, "{:?}", v.notes);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A router has every weight it reads among the roles that a check loads for it: one with a scalar of its own on every weight, one with a scale an expert, one with neither.
    #[test]
    fn a_router_runs_on_the_roles_that_are_loaded_for_it() {
        for case in ["inkling", "ernie", "qwen35moe"] {
            let dir = std::env::temp_dir().join(format!("glyd-roles-{case}-{}", std::process::id()));
            random_model(case, &dir).unwrap();
            let m = ref_model(&dir).unwrap();
            let blocks = ref_moe_blocks(&m);
            assert!(!blocks.is_empty(), "{case}");
            for b in blocks {
                let Body::Ffn(Ffn::Moe(x)) = &m.layers[b].block.body else { unreachable!() };
                let mut p = m.layers[b].p.clone();
                p.t.retain(|role, _| super::super::ROUTER_ROLES.contains(&role.as_str()));
                let row = vec![0x3f80u16; m.desc.hidden];
                let routers = Routers([(0, (x.clone(), p))].into());
                let (own, _) = routers.off(0, &row, 3, &[]).unwrap_or_else(|e| panic!("{case}, block {b}: {}", e.msg));
                assert!(own.len() >= x.router.top_k, "{case}, block {b}");
                assert_eq!(routers.off(0, &row, 3, &own).unwrap().1, 0.0, "{case}, block {b}");
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// The rows of a case together: rounding's own spread holds, and either a median past its limit or too many rows far off does not, whatever each row's own limit says.
    #[test]
    fn the_rows_together_are_held_by_their_median_and_their_far_ones() {
        let held = |f: Vec<f64>| together(f).unwrap().0;
        let usual: Vec<f64> = (0..40).map(|i| 0.2 + i as f64 * 0.05).collect();
        assert!(held(usual.clone()));
        assert!(held(usual.iter().map(|&f| if f > 2.0 { 7.0 } else { f }).collect()));
        assert!(!held(usual.iter().map(|&f| if f > 1.8 { 7.0 } else { f }).collect()));
        assert!(!held(usual.iter().map(|f| f * 2.0).collect()));
        assert!(!held(vec![1.0, f64::NAN, 1.0]));
        assert!(together(Vec::new()).is_none());
    }

    /// The pools an indexer kept against the best by its scores: the same in any order, a near one, a far one, and scores that are not known.
    #[test]
    fn pools_are_held_to_their_own_scores() {
        let s = [0.5f32, 1.0, 0.999, 0.25];
        assert_eq!(best_of(&s, &[2, 1]).1, 0.0);
        assert!(best_of(&s, &[2]).1 < NEAR);
        assert!(best_of(&s, &[3]).1 > NEAR);
        assert!(best_of(&[f32::NAN; 4], &[0, 1]).1.is_nan());
        assert_eq!(best_of(&[f32::NAN; 2], &[0, 1]).1, 0.0);
    }
}
