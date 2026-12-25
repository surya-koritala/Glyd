//! `sumcheck --values`: single values where `sumcheck` pools them. A pool's error is that of its largest sums, and what it adds up over a matrix's outputs says nothing of one of them. Here each value is held to its own sum
//! rounded once to 16 bits, in units of that rounding's last place, and told by kind of matrix, by layer, by output and by the row's place in the step; beside it, what the row's inputs weighed, whatever their signs: a
//! small sum of large parts is where an order of adding shows. And how many values are others where the same rows lie in other places of the step, or beside other rows.

use super::{judged, round, values, wide, Held};
use std::collections::BTreeMap;

/// The last place of a bf16 of a value's size.
fn place(s: f64) -> f64 {
    let e = ((s.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    2f64.powi(e.max(-126) - 7)
}

/// The layer and the kind of a matrix, by its first tensor's name (`...layers.12.mlp.down_proj.weight`: 12, `mlp.down_proj`).
fn kind(name: &str) -> (usize, String) {
    let Some((_, rest)) = name.split_once("layers.") else { return (0, name.trim_end_matches(".weight").to_string()) };
    let (layer, rest) = rest.split_once('.').unwrap_or((rest, ""));
    (layer.parse().unwrap_or(0), rest.trim_end_matches(".weight").to_string())
}

/// What some values are beside their sums.
#[derive(Default, Clone)]
struct Beside {
    values: usize,
    /// Those that are not the sum rounded once: by one last place, by two or three, by four to fifteen, by more.
    off: [usize; 4],
    /// The squares of the errors in last places: the values', and the sums' own rounded once.
    square: [f64; 2],
    /// The errors along the sums' signs, in last places.
    along: f64,
}

impl Beside {
    fn add(&mut self, v: f64, s: f64) -> usize {
        let (once, u) = (wide(round(s)), place(s));
        let by = ((v - once).abs() / u).round() as usize;
        self.values += 1;
        match by {
            0 => {}
            1 => self.off[0] += 1,
            2..=3 => self.off[1] += 1,
            4..=15 => self.off[2] += 1,
            _ => self.off[3] += 1,
        }
        self.square[0] += ((v - s) / u).powi(2);
        self.square[1] += ((once - s) / u).powi(2);
        self.along += (v - once) / u * s.signum();
        by
    }

    fn others(&self) -> usize {
        self.off.iter().sum()
    }

    fn told(&self) -> String {
        let n = self.values.max(1) as f64;
        let [a, b, c, d] = self.off;
        format!(
            "{:>7.4}% not the sum rounded once (by 1 place {a}, 2 or 3 {b}, 4 to 15 {c}, more {d}) of {} values; error {:.5} of the rounding's; along the sums {:+.1e} places",
            100.0 * self.others() as f64 / n,
            self.values,
            (self.square[0] / self.square[1].max(f64::MIN_POSITIVE)).sqrt(),
            self.along / n
        )
    }
}

/// One value: its product, its row among those judged and its output, what it is, its sum and what its parts weigh.
struct Value<'a> {
    of: &'a Held,
    row: usize,
    output: usize,
    v: f64,
    s: f64,
    mass: f64,
    /// By how much it is not its sum rounded once: in last places, and over the size of its row (the root of the mean square of its sums).
    by: usize,
    share: f64,
}

impl Value<'_> {
    fn told(&self) -> String {
        let (layer, kind) = kind(&self.of.name);
        format!(
            "{} last places, {:.1e} of its row's size: layer {layer}, {kind}, output {}, row {} of {}: {:e} where the sum is {:e}, of parts that weigh {:.1e} ({:.0} times it)",
            self.by,
            self.share,
            self.output,
            judged(self.of.m)[self.row],
            self.of.m,
            self.v,
            self.s,
            self.mass,
            self.mass / self.s.abs().max(f64::MIN_POSITIVE)
        )
    }
}

/// What a way gave, value by value, printed; `sums` and `mass`: each product's sums and what their parts weigh, whatever the signs ([rows judged, outputs]).
pub(super) fn told(way: &str, held: &[&Held], sums: &[&[f64]], mass: &[&[f64]]) {
    let (mut all, mut kinds, mut layers): (Beside, BTreeMap<String, Beside>, BTreeMap<usize, Beside>) = Default::default();
    // (a row's place in its step; and an output of a matrix: the rows that are not their sums rounded once, all of them, what its sums and their parts weigh)
    let mut places: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    let mut outputs: Vec<(usize, usize, f64, f64, usize, usize)> = Vec::new();
    let (mut worst, mut widest): (Vec<Value>, Vec<Value>) = Default::default();
    for (n, h) in held.iter().enumerate().filter(|(_, h)| !h.head() && h.zeros == 0) {
        let (at, (layer, kind)) = (judged(h.m), kind(&h.name));
        let y = values(h, &at);
        let first = outputs.len();
        outputs.extend((0..h.rows).map(|o| (0, 0, 0.0, 0.0, n, o)));
        for (r, &place) in at.iter().enumerate() {
            let of = r * h.rows..(r + 1) * h.rows;
            let (y, s, w) = (&y[of.clone()], &sums[n][of.clone()], &mass[n][of]);
            let size = (s.iter().map(|s| s * s).sum::<f64>() / h.rows as f64).sqrt().max(f64::MIN_POSITIVE);
            for (o, ((&v, &s), &w)) in y.iter().zip(s).zip(w).enumerate() {
                let by = all.add(v, s);
                kinds.entry(kind.clone()).or_default().add(v, s);
                layers.entry(layer).or_default().add(v, s);
                let p = places.entry((h.m, place)).or_default();
                *p = (p.0 + (by > 0) as usize, p.1 + 1);
                let out = &mut outputs[first + o];
                *out = (out.0 + (by > 0) as usize, out.1 + 1, out.2 + s.abs(), out.3 + w, n, o);
                if by > 0 {
                    let share = (v - wide(round(s))).abs() / size;
                    let one = || Value { of: h, row: r, output: o, v, s, mass: w, by, share };
                    if worst.len() < 8 || by > worst[7].by {
                        worst.push(one());
                        worst.sort_by_key(|v| std::cmp::Reverse(v.by));
                        worst.truncate(8);
                    }
                    if widest.len() < 8 || share > widest[7].share {
                        widest.push(one());
                        widest.sort_by(|a, b| b.share.total_cmp(&a.share));
                        widest.truncate(8);
                    }
                }
            }
        }
    }
    println!("VALUES {way}: {}", all.told());
    kinds.iter().for_each(|(k, b)| println!("  kind {k:<28} {}", b.told()));
    layers.iter().for_each(|(l, b)| println!("  layer {l:>3} {}", b.told()));
    worst.iter().for_each(|v| println!("  furthest in places: {}", v.told()));
    widest.iter().for_each(|v| println!("  furthest in its row's size: {}", v.told()));
    // (outputs whose rows are off more often than the others')
    let (n, off) = (outputs.len(), all.others());
    outputs.sort_by(|a, b| (b.0 as f64 / b.1.max(1) as f64).total_cmp(&(a.0 as f64 / a.1.max(1) as f64)).then(b.0.cmp(&a.0)));
    let held_by = |part: usize| 100.0 * outputs[..(n / part).max(1).min(n)].iter().map(|o| o.0).sum::<usize>() as f64 / off.max(1) as f64;
    println!("  outputs: of {n}, a hundredth has {:.1}% of the values that are off, a tenth {:.1}%", held_by(100), held_by(10));
    for &(of, rows, s, w, n, o) in outputs.iter().take(8) {
        let (layer, kind) = kind(&held[n].name);
        println!(
            "  output off most often: layer {layer}, {kind}, output {o}: {of} of {rows} rows; its sums weigh {:.1e}, their parts {:.1e}",
            s / rows as f64,
            w / rows as f64
        );
    }
    // (a row's place: were it nothing to a value, the shares would spread as chance spreads them)
    let steps: std::collections::BTreeSet<usize> = places.keys().map(|k| k.0).collect();
    for m in steps {
        let of: Vec<(usize, (usize, usize))> = places.range((m, 0)..(m + 1, 0)).map(|(k, v)| (k.1, *v)).collect();
        let (off, all) = of.iter().fold((0, 0), |a, (_, v)| (a.0 + v.0, a.1 + v.1));
        let share = off as f64 / all.max(1) as f64;
        let chi: f64 = of.iter().map(|(_, (o, n))| (*o as f64 - *n as f64 * share).powi(2) / (*n as f64 * share).max(f64::MIN_POSITIVE)).sum();
        let by = |v: &(usize, (usize, usize))| v.1 .0 as f64 / v.1 .1.max(1) as f64;
        let (least, most) = (of.iter().min_by(|a, b| by(a).total_cmp(&by(b))), of.iter().max_by(|a, b| by(a).total_cmp(&by(b))));
        if let (Some(a), Some(b)) = (least, most) {
            println!(
                "  steps of {m} rows, by a row's place: from {:.4}% (row {}) to {:.4}% (row {}); chi squared {chi:.0} of {}",
                100.0 * by(a),
                a.0,
                100.0 * by(b),
                b.0,
                of.len() - 1
            );
        }
    }
    let moved = held.iter().fold([0, 0], |a, h| [a[0] + h.moved[0], a[1] + h.moved[1]]);
    println!("  the same rows in other places of the step: {} values are others; every second row beside other rows: {}", moved[0], moved[1]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_held_in_last_places_of_its_own_sum() {
        assert_eq!([1.0, 1.9, 2.0, -3.0, 0.75].map(place), [2f64.powi(-7), 2f64.powi(-7), 2f64.powi(-6), 2f64.powi(-6), 2f64.powi(-8)]);
        let mut b = Beside::default();
        assert_eq!([b.add(1.0, 1.001), b.add(1.0 + 2f64.powi(-7), 1.001), b.add(1.0 + 5.0 * 2f64.powi(-7), 1.001)], [0, 1, 5]);
        assert_eq!((b.values, b.off, b.others()), (3, [1, 0, 1, 0], 2));
        assert_eq!(kind("model.language_model.layers.12.mlp.down_proj.weight"), (12, "mlp.down_proj".to_string()));
    }
}
