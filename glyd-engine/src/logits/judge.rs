//! How a check judges a row beside others against the same row alone where the two are not the same bits: the first discrete choice the two runs made apart
//! (a router's experts, an indexer's pools), whether it was a near tie, and the rows with none apart held to the kind's bound.

use super::{Beside, Routers, BESIDE_KL, CLEAR_LEAD};
use crate::ffi::Result;

/// A sequence's history of discrete choices as a check takes it from a step (`ModelStep::row_choices`), position by position from its first token: each
/// position's choices (an indexer's picks, a router's experts, a layer each), empty where none was seen.
pub(crate) type Hist = Vec<Vec<crate::dynamic::RowRoute>>;

/// The first discrete choice two runs of one sequence made apart (`first_apart`), in causal order: its position, layer and kind, what each run chose there,
/// and how far apart the two are on each run's own input (`Routers::margin` for a router's experts, the pools' scores for an indexer's pick: below
/// `kindcheck::NEAR`, a near tie).
#[derive(Clone, Debug)]
pub(crate) struct FirstApart {
    pub pos: usize,
    pub layer: usize,
    pub kind: crate::dynamic::ChoiceKind,
    pub first: Vec<i64>,
    pub second: Vec<i64>,
    pub margins: (f32, f32),
    /// At its position, each router's input on the two runs (its layer, the difference's RMS over the first run's), every routed layer up to its own: how far
    /// the runs had drifted apart where they first chose apart.
    pub drift: Vec<(usize, f32)>,
}

impl FirstApart {
    pub(super) fn near(&self) -> bool {
        self.margins.0 < crate::dynamic::kindcheck::NEAR && self.margins.1 < crate::dynamic::kindcheck::NEAR
    }

    pub(super) fn words(&self) -> String {
        format!(
            "position {}, layer {}, {}: the first run chose {:?}, the second {:?}; margin {:.2e} on the first run's own input, {:.2e} on the second's",
            self.pos,
            self.layer,
            match self.kind {
                crate::dynamic::ChoiceKind::Pick => "the indexer's pools",
                crate::dynamic::ChoiceKind::Route => "the router's experts",
            },
            self.first,
            self.second,
            self.margins.0,
            self.margins.1
        ) + &if self.drift.is_empty() {
            String::new()
        } else {
            format!(
                "; the routers' inputs there apart by layer (the difference's RMS over the first run's): {}",
                self.drift.iter().map(|(l, d)| format!("{l} {d:.1e}")).collect::<Vec<_>>().join(", ")
            )
        }
    }
}

/// The first choice two runs' histories of one sequence hold apart: over the positions both saw, the earliest position, then the earliest layer, an
/// indexer's pick before the layer's experts; with the positions before it that one of the two runs did not see. A router's choice is measured by
/// `routers` (none: not measured, NaN, never a near tie), an indexer's by its pools' scores (`ffn::margin_between` on them).
pub(super) fn first_apart(routers: Option<&Routers>, a: &Hist, b: &Hist) -> Result<(Option<FirstApart>, usize)> {
    use crate::dynamic::{ChoiceFrom, ChoiceKind};
    use crate::runtime::reference::ffn::margin_between;
    let mut unseen = 0;
    let ids = |v: &[i64]| v.iter().map(|&e| e as usize).collect::<Vec<usize>>();
    for (pos, (ca, cb)) in a.iter().zip(b).enumerate() {
        if ca.is_empty() || cb.is_empty() {
            unseen += 1;
            continue;
        }
        let mut keys: Vec<(usize, ChoiceKind)> = ca.iter().chain(cb).map(|c| (c.layer, c.kind)).collect();
        (keys.sort_unstable(), keys.dedup());
        for (layer, kind) in keys {
            let find = |h: &[crate::dynamic::RowRoute]| h.iter().find(|c| c.layer == layer && c.kind == kind).cloned();
            let (Some(x), Some(y)) = (find(ca), find(cb)) else {
                unseen += 1;
                continue;
            };
            let (mut u, mut v) = (x.chosen.clone(), y.chosen.clone());
            (u.sort_unstable(), v.sort_unstable());
            if u == v {
                continue;
            }
            let (sa, sb) = (ids(&x.chosen), ids(&y.chosen));
            let on = |c: &crate::dynamic::Choice, own: &[usize], other: &[usize]| -> Result<f32> {
                Ok(match (&c.from, kind) {
                    (ChoiceFrom::Router(input), ChoiceKind::Route) => match routers {
                        Some(r) => r.margin(layer, &input.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>(), own, other)?,
                        None => f32::NAN,
                    },
                    (ChoiceFrom::Scores(s), ChoiceKind::Pick) => margin_between(s, own, other).abs(),
                    _ => f32::NAN,
                })
            };
            let margins = (on(&x, &sa, &sb)?, on(&y, &sb, &sa)?);
            // (each router's input at this position on both runs, up to this layer: the drift that moved the choice)
            let bf = |h: &u16| f32::from_bits((*h as u32) << 16) as f64;
            let drift = ca
                .iter()
                .filter(|c| c.kind == ChoiceKind::Route && c.layer <= layer)
                .filter_map(|c| match (&c.from, cb.iter().find(|d| d.layer == c.layer && d.kind == ChoiceKind::Route).map(|d| &d.from)) {
                    (ChoiceFrom::Router(p), Some(ChoiceFrom::Router(q))) if p.len() == q.len() => {
                        let (d, m) = p.iter().zip(q).fold((0f64, 0f64), |(d, m), (u, v)| (d + (bf(u) - bf(v)).powi(2), m + bf(u).powi(2)));
                        Some((c.layer, (d / m.max(1e-300)).sqrt() as f32))
                    }
                    _ => None,
                })
                .collect();
            return Ok((Some(FirstApart { pos, layer, kind, first: x.chosen.clone(), second: y.chosen.clone(), margins, drift }), unseen));
        }
    }
    Ok((None, unseen))
}

/// One row run beside others and the same row alone, as a host-experts check holds them (`Judge`): the alone row's logits and the beside row's, and each run's
/// history of the row's sequence up to the row (None: not seen).
pub(crate) struct Judged<'a> {
    pub alone: &'a [f32],
    pub beside: &'a [f32],
    pub choices: (Option<Hist>, Option<Hist>),
}

/// Rows beside others held to the rows alone where the engine computes experts on the host (the coordinator's causal rule, 2026-11-25), row by row, by the
/// first discrete choice the two runs made apart in the history of the row's sequence up to the row (`first_apart`: experts' routes and indexers' picks,
/// every layer and position, in causal order):
///   - none apart: held to the kind's bound (KL at most `BESIDE_KL`'s max, the best token the same where the alone row's lead clears `CLEAR_LEAD`), always;
///     the held rows' KL mean within the bound's mean too;
///   - the first apart a near tie on each run's own input (below `NEAR`): reported, not failed, with that choice (position, layer, kind, both margins); every
///     later row of the sequence sees the same first choice, and is reported too;
///   - the first apart not a near tie: failed (a fault, not a tie); and a row past the bound whose history shows none apart: failed.
#[derive(Debug, Default)]
pub(crate) struct Judge {
    pub held: usize,
    pub reported: usize,
    pub failed: usize,
    held_kl: f64,
    /// The bound the rows with no choice apart are held to (KL mean, max): the kind's (`BESIDE_KL`), or a tenth of it for a draw's own floor.
    bound: (f64, f64),
    /// Every row's figures, held or not (the line's words).
    pub all: Beside,
    /// A line for each row reported or failed.
    pub notes: Vec<String>,
}

impl Judge {
    /// The rows judged at the kind's bound: `routers` measure a router's choice apart (None: such a choice is never a near tie).
    pub(crate) fn of(rows: &[Judged], routers: Option<&Routers>) -> Result<Judge> {
        Judge::of_at(rows, routers, BESIDE_KL)
    }

    /// `of` with the rows that show no choice apart held to `bound` (KL mean, max).
    pub(crate) fn of_at(rows: &[Judged], routers: Option<&Routers>, bound: (f64, f64)) -> Result<Judge> {
        let pairs: Vec<(&[f32], &[f32])> = rows.iter().map(|r| (r.alone, r.beside)).collect();
        let mut j = Judge { all: Beside::of(&pairs), bound, ..Default::default() };
        for (i, r) in rows.iter().enumerate() {
            let b = Beside::of(&[(r.alone, r.beside)]);
            let within = b.finite && b.kl_max <= bound.1 && b.top_same == b.clear;
            let (first, unseen) = match &r.choices {
                (Some(a), Some(c)) => first_apart(routers, a, c)?,
                _ => (None, usize::MAX),
            };
            let figures = format!("KL {:.3e}, the largest difference {:.3e}, the best token the same: {}", b.kl_max, b.max, b.top_all == 1);
            let seen = match unseen {
                0 => String::new(),
                usize::MAX => " (no history of choices seen)".to_string(),
                n => format!(" ({n} choices before it not seen in both runs)"),
            };
            match first {
                Some(f) if f.near() && b.finite => {
                    j.reported += 1;
                    j.notes.push(format!("row {i}: reported, a near tie taken the other way first at {}{seen}; {figures}", f.words()));
                }
                Some(f) => {
                    j.failed += 1;
                    j.notes.push(format!("row {i}: FAILED, the first choice apart is not a near tie: {}{seen}; {figures}", f.words()));
                }
                None if within => {
                    j.held += 1;
                    j.held_kl += b.kl_max;
                }
                None => {
                    j.failed += 1;
                    let past = if bound == BESIDE_KL { "the kind's bound" } else { "a tenth of the kind's bound" };
                    j.notes.push(format!("row {i}: FAILED, past {past} with no choice apart in its history{seen}; {figures}"));
                }
            }
        }
        Ok(j)
    }

    /// Whether the rows hold: none failed, and the held rows' KL mean within the bound's.
    pub(crate) fn ok(&self) -> bool {
        self.failed == 0 && self.held_kl / self.held.max(1) as f64 <= self.bound.0
    }

    /// The counts in words, and the held rows' KL mean.
    pub(crate) fn words(&self) -> String {
        format!(
            "{}: bits not held; {} rows held to {} (KL mean {:.3e}, at most {:e}; max at most {:e}; the best token where the lead clears {CLEAR_LEAD}), {} reported: a near tie taken the other way, {} failed",
            if self.bound == BESIDE_KL { "experts computed on the host" } else { "the experts' sums in another order" },
            self.held,
            if self.bound == BESIDE_KL { "the kind's bound" } else { "a tenth of the kind's bound" },
            self.held_kl / self.held.max(1) as f64,
            self.bound.0,
            self.bound.1,
            self.reported,
            self.failed
        )
    }

    /// The line, PASS or FAIL as `ok` says (`ok()`, and what else the check holds), and its notes printed.
    pub(crate) fn print(&self, what: &str, ok: bool) {
        self.print_as(if ok { "PASS" } else { "FAIL" }, what)
    }

    /// The line headed `head` (PASS, FAIL, or INFO where the figures are printed and not judged), and its notes.
    pub(crate) fn print_as(&self, head: &str, what: &str) {
        println!("{head} {what}: {}; {}", self.all.words(false), self.words());
        for n in &self.notes {
            println!("  {n}");
        }
    }
}

/// What a comparison of `round_check` is held to: every bit; the kind's bound (`BESIDE_KL`), or past it a near tie of a router or an indexer shown to have been taken the other way (`Judge`);
/// or nothing, its figures printed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Hold {
    Bits,
    Bound,
    Counted,
}

/// The random models whose rows part further than `Hold::Bound` lets them in a pass of more than 16 rows: an open point (issue #1752), so their lines say OPEN and are not failures, up to a
/// largest KL of each one's own, a little above what an L4 showed on 2026-12-24. Past it the line is a failure as any other's, so a change for the worse is seen. A case leaves the list when it holds,
/// and none is added for a change that made it part. Beside each: where it parts first.
pub(super) const OPEN_PAST_16: [(&str, f64, &str); 5] = [
    ("kimi", 7e-2, "the third layer's router chooses another expert, by a margin of 1.9e-2"),
    ("kimi-dsa", 1e-1, "the eighth layer's indexer picks another pool, by a margin of 2.4e-2"),
    ("deepseek-v4", 1.4e-2, "the second layer's indexer picks another pool, by a margin of 2.6e-2"),
    ("deepseek-v41", 5.2e-4, "prompts read in one pass are past the bound with no choice made apart"),
    ("ling", 3.1e-2, "the third layer's router chooses another group of experts, a margin that is not measured"),
];
