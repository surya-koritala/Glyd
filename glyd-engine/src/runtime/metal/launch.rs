//! The launches of `kinds.metal`: each layer kind's kernels, one launcher a kernel, which holds every buffer to the bytes the kernel's loops reach and every
//! number to what the kernel divides by or indexes with, before the kernel runs (a Metal kernel checks no bound).
use super::gpu::{need, over, sz, u, Arg, Buf, Pass, Plan, LANES};
use super::takes::{MOE_EXPERTS, MOE_TOPK};
use crate::ffi::{err, Result};
use crate::runtime::kinds::{Act, Clamp};

/// What a value goes through (`kind_map`): the activation's number and its own numbers. `None` of a kind the kernel does not have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Through {
    pub f: u32,
    pub num: [f32; 4],
}

impl Through {
    /// The value itself.
    pub const ITSELF: Through = Through { f: 0, num: [0.0; 4] };

    /// The bf16 nearest a value, and the E4M3.
    pub const ROUNDED: Through = Through { f: 10, num: [0.0; 4] };
    pub const E4M3: Through = Through { f: 11, num: [0.0; 4] };

    /// The activation `a` (the xIELU by its four numbers, `xielu`, which are its MLP's roles).
    pub fn of(a: Act, xielu: Option<[f32; 4]>) -> Result<Through> {
        let (f, num) = match a {
            Act::Sigmoid => (1, [0.0; 4]),
            Act::Silu => (2, [0.0; 4]),
            Act::GeluTanh => (3, [0.0; 4]),
            Act::Gelu => (4, [0.0; 4]),
            Act::QuickGelu => (5, [0.0; 4]),
            Act::Relu2 => (6, [0.0; 4]),
            Act::Situ { beta, linear } => (7, [beta, linear, 0.0, 0.0]),
            Act::SwigluOai { alpha } => (8, [alpha, 0.0, 0.0, 0.0]),
            Act::Xielu => match xielu {
                Some(n) => (9, n),
                None => return err("an xIELU without its four numbers"),
            },
        };
        Ok(Through { f, num })
    }
}

/// How `kind_map` puts a value with another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum With {
    Alone,
    Times,
    Plus,
}

/// `Pass::map`: `s` F(a) with b. A value of `a` stands for `each` of the output's, and its `of` values begin again after the last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Map {
    pub through: Through,
    pub with: With,
    pub each: usize,
    pub of: usize,
    /// What b goes through before its product: 0 nothing, 1 situ's cap (its `linear`, `Through::num`), 2 one added (the sharpened SwiGLU's).
    pub up: u32,
    /// The limits of a gated pair.
    pub limit: Option<Clamp>,
    /// Not 0: a and b are the two halves of rows of one input, this many values each (an expert's gate and up).
    pub halves: usize,
    pub s: f32,
}

impl Map {
    /// F(a) x b, value by value.
    pub fn gated(a: Act, limit: Option<Clamp>, n: usize) -> Result<Map> {
        let up = match a {
            Act::Situ { .. } => 1,
            Act::SwigluOai { .. } => 2,
            _ => 0,
        };
        Ok(Map { through: Through::of(a, None)?, with: With::Times, each: 1, of: n, up, limit, halves: 0, s: 1.0 })
    }

    /// a with b, a's `of` values each standing for `each` of b's.
    pub fn plain(with: With, each: usize, of: usize) -> Map {
        Map { through: Through::ITSELF, with, each, of, up: 0, limit: None, halves: 0, s: 1.0 }
    }

    /// `through` of a value alone, times `s`.
    pub fn alone(through: Through, n: usize, s: f32) -> Map {
        Map { through, with: With::Alone, each: 1, of: n, up: 0, limit: None, halves: 0, s }
    }
}

/// A norm as `kind_norm` reads it: `kind` 0 RMS, 1 L2, 2 LayerNorm, 3 none, 4 a row held to the length `eps`, 5 RMS with `eps` outside the root; `mode` 0 no weight, 1 times it, 2 times one plus it, 3 the input times one plus it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormShape {
    pub dim: usize,
    pub kind: u32,
    pub mode: u32,
    /// A token's rows, end to end from the start of its own `stride` values.
    pub many: usize,
    pub stride: usize,
    /// The weights' rows: a token's rows have them one after another, and again from the first.
    pub cycle: usize,
    pub eps: f32,
}

/// A causal convolution a channel (`kind_conv`): the channels, the taps, what its sum goes through (0 nothing, 2 SiLU); with `residual` the input is added
/// and the sum divided by it. The taps read tokens `apart` from one another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvShape {
    pub channels: usize,
    pub taps: usize,
    pub act: u32,
    pub residual: Option<f32>,
    pub apart: usize,
}

impl ConvShape {
    /// The values a sequence keeps: each channel's last inputs.
    pub fn state(&self) -> usize {
        self.channels * self.taps.saturating_sub(1) * self.apart
    }
}

/// A linear attention's delta rule (`kind_delta`): key heads, value heads, a key's and a value's width; a decay a key channel (`per`) or a head; the
/// queries' factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaShape {
    pub kh: usize,
    pub vh: usize,
    pub dk: usize,
    pub dv: usize,
    pub per: bool,
    pub scale: f32,
}

impl DeltaShape {
    pub fn state(&self) -> usize {
        self.vh * self.dk * self.dv
    }

    /// The queries, keys and values of a token.
    pub fn wide(&self) -> usize {
        2 * self.kh * self.dk + self.vh * self.dv
    }

    /// The decays of a token.
    pub fn decays(&self) -> usize {
        self.vh * if self.per { self.dk } else { 1 }
    }
}

/// Mamba-2's scan (`kind_mamba`): heads, a head's channels, a channel's state, the groups of B and C.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MambaShape {
    pub heads: usize,
    pub head_dim: usize,
    pub state: usize,
    pub groups: usize,
}

impl MambaShape {
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The scan's inputs, B and C of a token: the convolution's channels.
    pub fn wide(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    pub fn state(&self) -> usize {
        self.inner() * self.state
    }
}

/// A router's choice as `kind_route` makes it (`kinds::Router`): the experts it scores and those a token takes; the score 0 a softmax, 1 a sigmoid, 2 the
/// logit (then the chosen ones' softmax), 3 the root of its softplus; the routers whose scores add; the groups and how many of them stay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteShape {
    pub experts: usize,
    pub topk: usize,
    pub score: u32,
    pub routers: usize,
    pub renorm: bool,
    pub groups: Option<(usize, usize)>,
    /// The experts of the groups that go rank at 0, not last.
    pub zero: bool,
    /// The bias on the logits, not the scores.
    pub on_logits: bool,
    /// Each weight a bf16.
    pub rounded: bool,
    pub factor: f32,
    pub scale: f32,
    /// The experts after them that every token takes.
    pub sink: usize,
}

/// The most groups of experts `kind_route` takes.
const GROUPS: usize = 64;

/// A run of one sequence's tokens in a batch and its state in a kind: the tokens before it in the batch and its own, the state before it (none of it read where
/// `fresh`: the sequence's first tokens) and after it.
#[derive(Clone, Copy)]
pub struct Stretch<'a> {
    pub at: usize,
    pub tokens: usize,
    pub from: &'a Buf,
    pub to: &'a Buf,
    pub fresh: bool,
}

/// A state's two buffers held to its values, and to be two: a kernel reads the one while it writes the other.
fn states(kernel: &str, s: &Stretch, values: usize) -> Result<()> {
    if std::ptr::eq(s.from, s.to) {
        return err(format!("Metal {kernel}: a state read and written in one buffer"));
    }
    need(kernel, &[(s.from, 0, sz(&[4, values]), "state before"), (s.to, 0, sz(&[4, values]), "state after")])
}

impl Pass<'_> {
    /// out = `m.s` F(a) with b (`Map`), `n` values; b is not read where it goes with none.
    pub fn map(&mut self, a: &Buf, b: Option<&Buf>, out: &Buf, n: usize, m: &Map) -> Result<()> {
        if m.halves != 0 {
            if m.with != With::Times || b.is_some() || n % m.halves != 0 {
                return err(format!("Metal kind_map: {n} values of two halves of {}", m.halves));
            }
        } else if m.each == 0 || m.of == 0 || (m.with == With::Alone) != b.is_none() {
            return err(format!("Metal kind_map: a value for {} of the output, {} of them, with another: {}", m.each, m.of, b.is_some()));
        }
        let most = if m.halves != 0 { sz(&[2, n]) } else { n.div_ceil(m.each).min(m.of) };
        need("kind_map", &[(a, 0, sz(&[4, most]), "input"), (b.unwrap_or(out), 0, sz(&[4, n]), "second input"), (out, 0, sz(&[4, n]), "output")])?;
        let (limit, by) = match m.limit {
            None => (0, 0.0),
            Some(Clamp::Gate(l)) => (1, l),
            Some(Clamp::Activated(l)) => (2, l),
        };
        let with = match m.with {
            With::Alone => 0,
            With::Times => 1,
            With::Plus => 2,
        };
        let w = [u(n)?, m.through.f, with, u(m.each)?, u(m.of)?, m.up, limit, u(m.halves)?, m.s.to_bits(), f32::to_bits(by)];
        let words: Vec<u32> = w.into_iter().chain(m.through.num.map(f32::to_bits)).collect();
        self.run("kind_map", &[Arg::B(a), Arg::B(b.unwrap_or(out)), Arg::B(out), Arg::Words(&words)], over(n))
    }

    /// out = a p + b q, `n` values, the factors `a` and `b` of `of` values each, again from the first.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(&mut self, a: &Buf, p: &Buf, b: &Buf, q: &Buf, out: &Buf, n: usize, of: usize) -> Result<()> {
        if of == 0 {
            return err("Metal kind_mix: factors of no value");
        }
        let (f, v) = (sz(&[4, of.min(n)]), sz(&[4, n]));
        need("kind_mix", &[(a, 0, f, "factors"), (b, 0, f, "second factors"), (p, 0, v, "input"), (q, 0, v, "second input"), (out, 0, v, "output")])?;
        self.run("kind_mix", &[Arg::B(a), Arg::B(p), Arg::B(b), Arg::B(q), Arg::B(out), Arg::U32(u(n)?), Arg::U32(u(of)?)], over(n))
    }

    /// `wide` columns of `rows` rows of x (rows of `from.0` values, the columns from `from.1` on) put into out's (rows of `to.0`, from `to.1` on); `plus`:
    /// added to what is there.
    #[allow(clippy::too_many_arguments)]
    pub fn part(&mut self, x: &Buf, from: (usize, usize), out: &Buf, to: (usize, usize), rows: usize, wide: usize, plus: bool) -> Result<()> {
        if wide == 0 || [from, to].iter().any(|&(stride, at)| at.checked_add(wide).is_none_or(|e| e > stride)) {
            return err(format!("Metal kind_part: {wide} columns of rows of {from:?} into rows of {to:?}"));
        }
        need("kind_part", &[(x, 0, sz(&[4, rows, from.0]), "input"), (out, 0, sz(&[4, rows, to.0]), "output")])?;
        let words = [u(rows)?, u(wide)?, u(from.0)?, u(from.1)?, u(to.0)?, u(to.1)?, plus as u32];
        self.run("kind_part", &[Arg::B(x), Arg::B(out), Arg::Words(&words)], over(rows * wide))
    }

    /// The norm `n` of `tokens` tokens' rows of x (from byte `at`) into y (from byte `to`), its weights and biases where it has them.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(&mut self, x: &Buf, at: usize, w: Option<&Buf>, b: Option<&Buf>, y: &Buf, to: usize, tokens: usize, n: &NormShape) -> Result<()> {
        let inside = n.many.checked_mul(n.dim).is_some_and(|w| w <= n.stride);
        if n.dim == 0 || n.many == 0 || !inside || n.cycle == 0 || n.kind > 5 || n.mode > 3 || (n.mode != 0) != w.is_some() {
            return err(format!("Metal kind_norm: {n:?}, a weight: {}", w.is_some()));
        }
        let (all, own) = (sz(&[4, n.stride, tokens]), sz(&[4, n.dim, n.cycle.min(n.many)]));
        need("kind_norm", &[(x, at, all, "input"), (y, to, all, "output")])?;
        for (o, what) in [(w, "weight"), (b, "bias")] {
            need("kind_norm", &[(o.unwrap_or(y), 0, if o.is_some() { own } else { 0 }, what)])?;
        }
        let words = [u(n.dim)?, n.kind, n.mode, b.is_some() as u32, u(n.many)?, u(n.stride)?, u(n.cycle)?, n.eps.to_bits()];
        let a = [Arg::At(x, at), Arg::B(w.unwrap_or(y)), Arg::B(b.unwrap_or(y)), Arg::At(y, to), Arg::Words(&words)];
        self.run("kind_norm", &a, (sz(&[tokens, n.many]), 1, 1))
    }

    /// The convolution `c` of one sequence's run: y = its sums over x [tokens, channels] (each the batch's rows, the run's own read and written), taps
    /// w [channels, taps], a bias a channel where there is one; the state after it kept. `own`: each token's taps beside w, [tokens, heads, taps] the latest
    /// first, one row for all of a head's channels.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&mut self, c: &ConvShape, x: &Buf, w: &Buf, bias: Option<&Buf>, own: Option<(&Buf, usize)>, y: &Buf, s: &Stretch) -> Result<()> {
        let ConvShape { channels, taps, act, residual, apart } = *c;
        if channels == 0 || taps == 0 || apart == 0 || !matches!(act, 0 | 2) || residual.is_some_and(|r| r <= 0.0) || std::ptr::eq(x, y) {
            return err(format!("Metal kind_conv: {c:?} (into its own input: {})", std::ptr::eq(x, y)));
        }
        let (at, n) = (sz(&[4, s.at, channels]), sz(&[4, s.tokens, channels]));
        need("kind_conv", &[(x, at, n, "input"), (w, 0, sz(&[4, channels, taps]), "taps"), (y, at, n, "output")])?;
        need("kind_conv", &[(bias.unwrap_or(w), 0, if bias.is_some() { sz(&[4, channels]) } else { 0 }, "bias")])?;
        states("kind_conv", s, c.state())?;
        let heads = own.map_or(0, |o| o.1);
        let oa = sz(&[4, s.at, heads, taps]);
        if let Some((o, heads)) = own {
            if heads == 0 || channels % heads != 0 {
                return err(format!("Metal kind_conv: {c:?} with taps of a token's own for {heads} heads"));
            }
            need("kind_conv", &[(o, oa, sz(&[4, s.tokens, heads, taps]), "tokens' taps")])?;
        }
        let words = [
            u(channels)?,
            u(taps)?,
            u(s.tokens)?,
            s.fresh as u32,
            act,
            bias.is_some() as u32,
            residual.is_some() as u32,
            u(heads)?,
            u(apart)?,
            residual.unwrap_or(1.0).to_bits(),
        ];
        let wide = channels.div_ceil(LANES);
        let a = [
            Arg::At(x, at),
            Arg::B(w),
            Arg::B(bias.unwrap_or(w)),
            Arg::B(s.from),
            Arg::At(y, at),
            Arg::Words(&words),
            own.map_or(Arg::B(w), |o| Arg::At(o.0, oa)),
        ];
        self.run("kind_conv", &a, (wide, s.tokens, 1))?;
        if taps == 1 {
            return Ok(());
        }
        self.run("kind_conv_keep", &[Arg::At(x, at), Arg::B(s.from), Arg::B(s.to), Arg::Words(&words)], (wide, 1, 1))
    }

    /// The factors of a linear attention's state, exp(g), of `tokens` tokens' decay products d (`shape.decays()` a token): `bound` where the decay is bounded.
    #[allow(clippy::too_many_arguments)]
    pub fn decay(&mut self, shape: &DeltaShape, bound: Option<f32>, d: &Buf, a_log: &Buf, dt: &Buf, out: &Buf, tokens: usize) -> Result<()> {
        let (row, each) = (shape.decays(), if shape.per { shape.dk } else { 1 });
        if row == 0 || each == 0 {
            return err(format!("Metal kind_decay: {shape:?}"));
        }
        let n = sz(&[4, tokens, row]);
        let head = sz(&[4, shape.vh]);
        need("kind_decay", &[(d, 0, n, "input"), (a_log, 0, head, "logs"), (dt, 0, sz(&[4, row]), "biases"), (out, 0, n, "output")])?;
        let words = [u(sz(&[tokens, row]))?, u(row)?, u(each)?, bound.is_some() as u32, bound.unwrap_or(0.0).to_bits()];
        self.run("kind_decay", &[Arg::B(d), Arg::B(a_log), Arg::B(dt), Arg::B(out), Arg::Words(&words)], over(tokens * row))
    }

    /// The delta rule over one sequence's run (`kind_delta`): x the batch's queries, keys and values (`shape.wide()` a token), beta and the factors f its
    /// tokens', out [tokens, vh dv].
    pub fn delta(&mut self, shape: &DeltaShape, x: &Buf, beta: &Buf, f: &Buf, out: &Buf, s: &Stretch) -> Result<()> {
        let DeltaShape { kh, vh, dk, dv, per, scale } = *shape;
        if kh == 0 || dk == 0 || dv == 0 || vh == 0 || vh % kh != 0 {
            return err(format!("Metal kind_delta: {shape:?}: whole groups of value heads a key head"));
        }
        let of = |w: usize| (sz(&[4, s.at, w]), sz(&[4, s.tokens, w]));
        let ((xa, xn), (ba, bn), (fa, fn_), (oa, on)) = (of(shape.wide()), of(vh), of(shape.decays()), of(vh * dv));
        need("kind_delta", &[(x, xa, xn, "input"), (beta, ba, bn, "rates"), (f, fa, fn_, "decays"), (out, oa, on, "output")])?;
        states("kind_delta", s, shape.state())?;
        let words = [u(kh)?, u(vh)?, u(dk)?, u(dv)?, u(s.tokens)?, per as u32, s.fresh as u32, scale.to_bits()];
        let a = [Arg::At(x, xa), Arg::At(beta, ba), Arg::At(f, fa), Arg::B(s.from), Arg::B(s.to), Arg::At(out, oa), Arg::Words(&words)];
        self.run("kind_delta", &a, (dv.div_ceil(LANES), vh, 1))
    }

    /// Mamba-2's scan over one sequence's run (`kind_mamba`): x the batch's convolved inputs, B and C (`shape.wide()` a token), dt its tokens' products (a
    /// value a head), y [tokens, inner].
    #[allow(clippy::too_many_arguments)]
    pub fn mamba(&mut self, shape: &MambaShape, x: &Buf, dt: &Buf, dt_bias: &Buf, a_log: &Buf, d: &Buf, y: &Buf, s: &Stretch) -> Result<()> {
        let MambaShape { heads, head_dim, state, groups } = *shape;
        if heads == 0 || head_dim == 0 || state == 0 || groups == 0 || heads % groups != 0 {
            return err(format!("Metal kind_mamba: {shape:?}: whole groups of heads"));
        }
        let of = |w: usize| (sz(&[4, s.at, w]), sz(&[4, s.tokens, w]));
        let ((xa, xn), (da, dn), (ya, yn)) = (of(shape.wide()), of(heads), of(shape.inner()));
        let head = sz(&[4, heads]);
        need("kind_mamba", &[(x, xa, xn, "input"), (dt, da, dn, "steps"), (y, ya, yn, "output")])?;
        need("kind_mamba", &[(dt_bias, 0, head, "steps' biases"), (a_log, 0, head, "logs"), (d, 0, head, "factors")])?;
        states("kind_mamba", s, shape.state())?;
        let words = [u(heads)?, u(head_dim)?, u(state)?, u(groups)?, u(s.tokens)?, s.fresh as u32];
        let a = [Arg::At(x, xa), Arg::At(dt, da), Arg::B(dt_bias), Arg::B(a_log), Arg::B(d), Arg::B(s.from), Arg::B(s.to), Arg::At(y, ya), Arg::Words(&words)];
        self.run("kind_mamba", &a, (shape.inner(), 1, 1))
    }

    /// The router's choice `r` for each of `tokens` tokens: logits [tokens, routers experts] to ids and weights [tokens, topk]; `bias` and `each`, a value an
    /// expert, where it has them; `sinks`, the numbers and the weights of the experts every token takes, [tokens, sink] each, where the router scores such;
    /// `table`: the tokens, the experts of each entry of the vocabulary [entries, topk] and how many entries, where they are chosen so. `plan`: made for these
    /// pairs too, of the first `held` experts (the others have no matrices), as `moe_route` makes it.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &mut self,
        r: &RouteShape,
        logits: &Buf,
        bias: Option<&Buf>,
        each: Option<&Buf>,
        ids: &Buf,
        w: &Buf,
        sinks: Option<(&Buf, &Buf)>,
        table: Option<(&Buf, &Buf, usize)>,
        tokens: usize,
        held: usize,
        plan: Option<&Plan>,
    ) -> Result<()> {
        let (e, k) = (r.experts, r.topk);
        let grouped = r.groups.is_none_or(|(g, keep)| g > 0 && g <= GROUPS && e % g == 0 && keep > 0 && keep <= g);
        let sunk = r.sink <= MOE_TOPK && (r.sink == 0 || (sinks.is_some() && r.routers == 1 && r.score == 1));
        if e == 0 || e > MOE_EXPERTS || k == 0 || k > e.min(MOE_TOPK) || r.score > 3 || r.routers == 0 || !grouped || held > e || !sunk {
            return err(format!("Metal kind_route: {r:?} (at most {MOE_TOPK} of {MOE_EXPERTS} experts, whole groups, at most {GROUPS})"));
        }
        let pairs = sz(&[4, tokens, k]);
        need("kind_route", &[(logits, 0, sz(&[4, tokens, r.routers * e + r.sink]), "logits"), (ids, 0, pairs, "choice"), (w, 0, pairs, "weights")])?;
        for (b, what) in [(bias, "bias"), (each, "factors")] {
            need("kind_route", &[(b.unwrap_or(w), 0, if b.is_some() { sz(&[4, e]) } else { 0 }, what)])?;
        }
        let (all, theirs) = sinks.filter(|_| r.sink > 0).unwrap_or((ids, w));
        let every = sz(&[4, tokens, r.sink]);
        need("kind_route", &[(all, 0, every, "numbers"), (theirs, 0, every, "weights of the experts every token takes")])?;
        let (token, table, entries) = table.unwrap_or((ids, ids, 0));
        if entries > 0 {
            need("kind_route", &[(token, 0, sz(&[4, tokens]), "tokens"), (table, 0, sz(&[4, entries, k]), "experts by token")])?;
        }
        // (one token's pairs are each an expert of its own: their plan is made by the same launch, as `moe_route`'s, where every expert has matrices)
        let alone = plan.filter(|_| tokens == 1 && held == e);
        let (list, runs) = match alone {
            Some(p) => {
                need("kind_route", &[(&p.list, 0, sz(&[4, k]), "list"), (&p.runs, 0, sz(&[12, k]), "runs")])?;
                (&p.list, &p.runs)
            }
            None => (ids, ids),
        };
        let (groups, keep) = r.groups.unwrap_or((0, 0));
        let flags = [r.zero, r.on_logits, r.rounded, bias.is_some(), each.is_some(), alone.is_some()].map(|f| f as u32);
        let mut words = vec![u(e)?, u(k)?, r.score, u(r.routers)?, r.renorm as u32, u(groups)?, u(keep)?];
        words.extend(flags);
        words.extend([u(r.sink)?, u(entries)?]);
        words.extend([r.factor.to_bits(), r.scale.to_bits()]);
        let a = [
            Arg::B(logits),
            Arg::B(ids),
            Arg::B(w),
            Arg::B(bias.unwrap_or(w)),
            Arg::B(each.unwrap_or(w)),
            Arg::Words(&words),
            Arg::B(list),
            Arg::B(runs),
            Arg::B(all),
            Arg::B(theirs),
            Arg::B(token),
            Arg::B(table),
        ];
        self.run("kind_route", &a, (tokens, 1, 1))?;
        match (alone, plan) {
            (Some(p), _) => p.made(k, held),
            (None, Some(p)) => self.moe_plan(ids, p, sz(&[tokens, k]), held)?,
            (None, None) => {}
        }
        Ok(())
    }

    /// Each of the `pairs` rows of y [pairs, d] normed (RMS, `eps`) times its expert's row of w [experts, d].
    #[allow(clippy::too_many_arguments)]
    pub fn norm_of(&mut self, y: &Buf, w: &Buf, ids: &Buf, pairs: usize, d: usize, experts: usize, eps: f32) -> Result<()> {
        if d == 0 || experts == 0 {
            return err(format!("Metal kind_norm_of: {experts} experts of {d}"));
        }
        need("kind_norm_of", &[(y, 0, sz(&[4, pairs, d]), "rows"), (w, 0, sz(&[4, experts, d]), "weights"), (ids, 0, sz(&[4, pairs]), "experts")])?;
        self.run("kind_norm_of", &[Arg::B(y), Arg::B(w), Arg::B(ids), Arg::U32(u(d)?), Arg::U32(u(experts)?), Arg::F32(eps)], (pairs, 1, 1))
    }

    /// o [tokens, d] plus each token's row of x times the weights of its chosen experts (`topk` a token) from `experts` on: those that are the identity.
    #[allow(clippy::too_many_arguments)]
    pub fn itself(&mut self, x: &Buf, w: &Buf, ids: &Buf, o: &Buf, tokens: usize, d: usize, topk: usize, experts: usize) -> Result<()> {
        let (rows, pairs) = (sz(&[4, tokens, d]), sz(&[4, tokens, topk]));
        need("kind_itself", &[(x, 0, rows, "input"), (o, 0, rows, "output"), (w, 0, pairs, "weights"), (ids, 0, pairs, "experts")])?;
        let a = [Arg::B(x), Arg::B(w), Arg::B(ids), Arg::B(o), Arg::U32(u(d)?), Arg::U32(u(topk)?), Arg::U32(u(experts)?)];
        self.run("kind_itself", &a, (d.div_ceil(LANES), tokens, 1))
    }
}
