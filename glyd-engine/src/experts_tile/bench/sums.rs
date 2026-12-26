//! What the launch writes beside sums in 64 bits, on the host, and beside what the products without it write: what `sumcheck` does for a model's other matrices, whose limits these are (`crate::logits::sums`). The size of
//! the error and what is lost or gained along the sums are judged over all the calls of a layer.
//!
//! Two products are held. The first with the activation after it: a pair's row. And, where it is this launch's, the second with the weighted sum over a row's choices: a row of the layer's output. The other second product
//! that it is held beside reads the launch's own activations, so that both are held to the same sums.

use super::*;
use crate::experts_hopper::Given;
use crate::kcheck_hopper::words;
use crate::logits::sums::{sums, wide, Tally};
use std::collections::hash_map::{Entry, HashMap};

/// The rows of a call that are held to their sums, at most, spread over it.
const JUDGED: usize = 64;
/// One value in so many is moved by the fault that `--plant lean` lays in. (A prime, so that it falls on every column.)
const PLANTED: usize = 997;

/// A pair that is held: its expert, its place in the plan's order, its row's place among those judged, and its weight.
struct Pair {
    expert: usize,
    at: usize,
    row: usize,
    weight: f64,
}

/// A layer held: its experts' matrices as the packs decode them, read as calls choose them, and what its products gave so far.
pub(super) struct Layer<'a> {
    pub(super) name: String,
    pub(super) of: &'a MoeLayer,
    pub(super) sc: &'a MoeScratch,
    /// An expert's first matrix [outputs, hidden] and, where the launch has the second product, the second [hidden, inter]; bf16.
    experts: HashMap<usize, [Vec<u16>; 2]>,
    /// The first product, activated, and the layer's output.
    held: [Tally; 2],
    /// The same beside their sums rounded once alone (`Layer::why`).
    alone: [Tally; 2],
    calls: usize,
}

/// `f` of each of `of`, on the host's threads, in their order.
fn each<T: Sync, R: Send>(of: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    std::thread::scope(|sc| {
        let run: Vec<_> = of.chunks(of.len().div_ceil(threads).max(1)).map(|part| sc.spawn(|| part.iter().map(&f).collect::<Vec<R>>())).collect();
        run.into_iter().flat_map(|t| t.join().expect("a thread of sums stopped")).collect()
    })
}

/// A layer's activation of its gate's value and its up's, or of the up's alone, as the kernel has it (kernels/experts_tile.cu: activation).
fn activated(act: &Act, g: f64, u: f64) -> f64 {
    let far = |limit: Option<f32>| limit.map_or(f64::INFINITY, f64::from);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    match *act {
        Act::SwiGlu { limit } => {
            let (l, g) = (far(limit), g.min(far(limit)));
            g * sigmoid(g) * u.clamp(-l, l)
        }
        Act::GeGlu => crate::kcheck_hopper::gated(2, g) * u,
        Act::Relu2 => u.max(0.0).powi(2),
        Act::SwiGluAfter { limit } => (g * sigmoid(g)).min(limit.into()) * u.clamp(-f64::from(limit), limit.into()),
        Act::SwiGluOai { alpha, limit } => {
            let (l, g) = (far(limit), g.min(far(limit)));
            g * sigmoid(f64::from(alpha) * g) * (u.clamp(-l, l) + 1.0)
        }
        Act::Situ { beta, linear } => {
            let (b, l) = (f64::from(beta), f64::from(linear));
            b * (g / b).tanh() * sigmoid(g) * l * (u / l).tanh()
        }
        // (no layer of experts has it, nor the launch)
        Act::GeGluErf => f64::NAN,
    }
}

impl<'a> Layer<'a> {
    pub(super) fn new(name: String, of: &'a MoeLayer, sc: &'a MoeScratch) -> Layer<'a> {
        Layer { name, of, sc, experts: HashMap::new(), held: Default::default(), alone: Default::default(), calls: 0 }
    }

    /// The call `g` by the launch, held to its sums; what it wrote: the activation's rows and the tokens' sums. `plant`: a value in `PLANTED` is laid a last place nearer to zero before it is judged, too little for
    /// the limit of the error's size and enough for that of what is lost along the sums.
    pub(super) fn hold(&mut self, dev: &Dev, lib: &Lib, g: &Given, plant: bool) -> Result<[Vec<u16>; 2]> {
        let (l, cfg) = (self.of, &self.of.cfg);
        let (h, i, k) = (cfg.hidden, cfg.inter, cfg.router.top_k);
        let got = ask(dev, lib, l, self.sc, g, true)?;
        let both = matches!(l.w.down, Down::Block(_));
        let mut other = [Vec::new(), vec![0u16; if both { g.t * h } else { 0 }]];
        if both {
            let y = Buf::new(g.t * h * 2)?;
            // SAFETY: a live buffer of the call's rows; the scratch holds the plan and the activation of the call before.
            unsafe { l.second_product(lib, self.sc, dev.stream, g.t, y.ptr)? };
            dev.sync()?;
            y.read(0, &mut other[1])?;
        }
        other[0] = ask(dev, lib, l, self.sc, g, false)?[0].clone();

        // the plan's order: by expert, then by the pair's place among the choices
        let mut order: Vec<usize> = (0..g.t * k).filter(|&j| (0..cfg.experts as i64).contains(&g.ids[j])).collect();
        order.sort_by_key(|&j| (g.ids[j], j));
        let n = g.t.min(JUDGED);
        let judged: Vec<usize> = (0..n).map(|r| r * g.t / n).collect();
        let pair =
            |(at, &j): (usize, &usize)| judged.binary_search(&(j / k)).ok().map(|row| Pair { expert: g.ids[j] as usize, at, row, weight: g.wts[j].into() });
        let pairs: Vec<Pair> = order.iter().enumerate().filter_map(pair).collect();
        for p in &pairs {
            if let Entry::Vacant(e) = self.experts.entry(p.expert) {
                // (the second as its columns of the output's rows, where it is read by neurons)
                let by_neurons = if both { words(l, p.expert, false)? } else { Vec::new() };
                let down = (0..by_neurons.len()).map(|at| by_neurons[at % i * h + at / i]).collect();
                e.insert([words(l, p.expert, true)?, down]);
            }
        }
        let of_expert: Vec<&[Pair]> = pairs.chunk_by(|a, b| a.expert == b.expert).collect();
        let parts = each(&of_expert, |pairs| -> (Vec<f64>, Vec<f64>) {
            let ([up, down], m) = (&self.experts[&pairs[0].expert], pairs.len());
            let xs: Vec<f64> = pairs.iter().flat_map(|p| &g.x[judged[p.row] * h..(judged[p.row] + 1) * h]).map(|&v| wide(v)).collect();
            let first = sums(up, &xs, h);
            let gate = if cfg.act.gated() { i } else { 0 };
            let rows =
                (0..m).flat_map(|p| (0..i).map(move |o| (p, o))).map(|(p, o)| activated(&cfg.act, first[o * m + p], first[(o + gate) * m + p])).collect();
            let given: Vec<f64> = pairs.iter().flat_map(|p| &got[0][p.at * i..(p.at + 1) * i]).map(|&v| wide(v)).collect();
            (rows, if both { sums(down, &given, i) } else { Vec::new() })
        });
        let (mut first, mut out): (Vec<f64>, _) = (Vec::with_capacity(pairs.len() * i), vec![0f64; n * h]);
        for (pairs, (rows, second)) in of_expert.iter().zip(parts) {
            first.extend(rows);
            for (o, s) in second.chunks_exact(pairs.len()).enumerate() {
                pairs.iter().zip(s).for_each(|(p, &s)| out[p.row * h + o] += p.weight * s);
            }
        }
        let of = |v: &[Vec<u16>; 2], product: usize, held: &Tally, plant: bool| -> Vec<f64> {
            let taken: Vec<u16> = if product == 0 {
                pairs.iter().flat_map(|p| v[0][p.at * i..(p.at + 1) * i].iter().copied()).collect()
            } else {
                judged.iter().flat_map(|&r| v[1][r * h..(r + 1) * h].iter().copied()).collect()
            };
            let moved = |n: usize, v: u16| if plant && (n + held.values).is_multiple_of(PLANTED) && v & 0x7fff != 0 { v - 1 } else { v };
            taken.into_iter().enumerate().map(|(n, v)| wide(moved(n, v))).collect()
        };
        for (product, sums) in [first, out].iter().enumerate().take(1 + both as usize) {
            let (mine, theirs) = (of(&got, product, &self.held[product], plant), of(&other, product, &self.held[product], false));
            self.held[product].add(&mine, Some(&theirs), sums);
            self.alone[product].add(&mine, None, sums);
        }
        self.calls += 1;
        Ok(got)
    }

    /// Why the product `n` is past the limits, where it is. They are those of the way without the launch, where that is within a rounding of its sums. Where it is not, as on a
    /// release's own layers, its errors hide any lean, and the launch is held to the sums rounded once: no larger an error than theirs, and a lean of no more than its own standard errors allow.
    fn why(&self, n: usize) -> Option<String> {
        let [_, was, once] = self.held[n].sizes();
        if was > crate::logits::sums::SIZE * once {
            self.alone[n].past(true).map(|w| format!("{w} (beside its sums rounded once)"))
        } else {
            self.held[n].past(true)
        }
    }

    /// What was held, a line a product; how many of the products are past the limits.
    pub(super) fn told(&self) -> usize {
        let mut fails = 0;
        for (n, (t, what)) in self.held.iter().zip(["the first product, activated", "the layer's output"]).enumerate().filter(|(_, (t, _))| t.products > 0) {
            let ([size, was, once], [mean, along], own, why) = (t.sizes(), t.leans(), self.alone[n].leans(), self.why(n));
            fails += why.is_some() as usize;
            println!(
                "{} {}, {what}{}: error {:.5} of the sums rounded once (without the launch {:.5}); lean {:+.1e} one way (without it {:+.1e}, {:.0e} a standard error) and {:+.1e} along the sums (without it {:+.1e}, {:.0e}); a standard error of its own {:.0e} and {:.0e}; {} calls, {} values",
                if why.is_none() { "ok  " } else { "FAIL" },
                self.name,
                why.map_or(String::new(), |w| format!(": {w}")),
                size / once,
                was / once,
                mean.0,
                mean.1,
                mean.2,
                along.0,
                along.1,
                along.2,
                own[0].2,
                own[1].2,
                self.calls,
                t.values
            );
        }
        fails
    }
}
