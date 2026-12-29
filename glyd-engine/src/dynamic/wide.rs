//! A mixture of experts over the GPUs of a group (src/dynamic/tp.rs, `--wide-experts`): each GPU holds some of a layer's experts whole, in their packed layout, and the
//! busy ones may have copies on several GPUs. Where it is not asked for, every GPU holds a slice of the rows of every expert.
//!
//! A call of a layer. Every GPU of a group has each token's input whole and routes it itself, so nothing is sent to an expert's GPU. The GPUs first show each
//! other their choices, and a call whose choices differ is refused on all of them. From the same choices and the same placement each works out the same sharing of the
//! pairs (a token and an expert it chose) among the GPUs (`share`), and with it how many rows every GPU sends (`rounds`). A GPU runs its pairs, the rows of their outputs
//! go round in pieces of a fixed size, and every GPU then has each pair's weighted row at its place and adds them as one GPU does (`MoeLayer::rows_sum`).
//!
//! The placement (`Placement`) is made as the model loads, from counts of how often each expert was chosen, and stays. The leader counts the choices while it
//! serves and adds them to a file at its end, for the next start (`--expert-counts`).
//!
//! The rules of `copies_of` and of `Placement::of` (a spare place to the expert whose copies are the busiest, the busiest copy to the least busy GPU) are those of DeepSeek's
//! EPLB as vLLM (vllm/distributed/eplb/policy/default.py) and SGLang (srt/eplb/eplb_algorithms/deepseek.py) have it, both Apache-2.0; its first form is MIT.

use super::tp::Comm;
use crate::args::Args;
use crate::dev::{sync_stream, Buf};
use crate::ffi::{err, Error, Result, Stream};
use crate::hb_codec::{LayerUse, Usage};
use crate::hb_usage::Counts;
use crate::runtime::describe::Described;
use crate::runtime::kinds::{self, Body, Ffn};
use crate::ui::{Done, Refusal};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The options, as `serve` takes them; `fit` takes the first two.
pub const FLAGS: [&str; 3] = ["wide-experts", "expert-copies", "expert-counts"];
/// The most bytes a GPU sends in a piece of an exchange (a sender's room in the group's own gathers: `tp::CAP`).
const PIECE: usize = 4 << 20;
/// The most bytes of a counts file that is read.
const FILE: u64 = 64 << 20;
/// The most copies' places, layers and experts a load names (`super::span::msg`).
pub const LAYERS: usize = 1024;
pub const EXPERTS: usize = 16384;

/// The copies a command line asks for beside each GPU's share of a layer's experts; None where the experts are not to be spread whole.
pub fn asked(a: &Args) -> Done<Option<usize>> {
    let fix = "As --wide-experts --expert-copies 4 --expert-counts counts.json, with the options of a group of machines (fit: with --collectives nccl)";
    if !a.has("wide-experts") {
        return match FLAGS[1..].iter().find(|f| a.has(f)) {
            Some(f) => Err(Refusal::new(format!("--{f} is of --wide-experts, which is not given"), fix)),
            None => Ok(None),
        };
    }
    if !crate::nccl::wanted(a)? {
        return Err(Refusal::new("--wide-experts spreads a model's experts over the GPUs of a group of machines, and none is given", fix));
    }
    let copies = a.flag("expert-copies").map_or(Some(0), |v| v.trim().parse::<usize>().ok()).filter(|c| *c <= EXPERTS);
    copies.map(Some).ok_or_else(|| Refusal::new("--expert-copies takes a number of experts", fix))
}

/// What a group is told of its experts: the copies a GPU has room for beside its share of a layer's, and how often each expert is chosen, by the block's number among
/// the model's blocks of experts (of each its most chosen expert's count is 65,535: every machine makes the same placement of the same whole numbers).
#[derive(Clone, Debug, Default)]
pub struct Ask {
    pub copies: usize,
    pub counts: BTreeMap<usize, Vec<u16>>,
    /// Where the leader's counts go at its end (its own: no other machine is told).
    pub keep: Option<Arc<Keep>>,
}

/// The counts file of a leader, and what it held at the start.
#[derive(Debug)]
pub struct Keep {
    path: PathBuf,
    model: String,
    /// The model's blocks of experts: the number among them, the block in the description, its experts.
    layers: Vec<(usize, usize, usize)>,
    before: Counts,
    tokens: u64,
}

impl Ask {
    /// What the command line says for the model of the description `d`; None where the experts are not to be spread whole. The counts file is read where it is there.
    pub fn of(a: &Args, d: &Described, model: &str) -> Done<Option<Ask>> {
        let Some(copies) = asked(a)? else { return Ok(None) };
        if let Some(why) = refused(d) {
            return Err(Refusal::unsupported(format!("{model}: --wide-experts: {why}"), "Leave out --wide-experts: the group then slices every expert"));
        }
        let Some(path) = a.flag("expert-counts").map(PathBuf::from) else { return Ok(Some(Ask { copies, ..Ask::default() })) };
        let bad = |why: String| {
            Refusal::new(format!("--expert-counts {}: {why}", path.display()), "Name a file of an earlier run of this model, or one that is not there yet")
        };
        let layers: Vec<_> = crate::hb_pack::moe_layers(d).map_err(|e| bad(e.msg))?.iter().enumerate().map(|(i, m)| (i, m.block, m.experts)).collect();
        if !path.parent().is_some_and(|p| p.as_os_str().is_empty() || p.is_dir()) {
            return Err(bad("its directory is not there".into()));
        }
        let (mut before, mut tokens) = (Counts::default(), 0);
        match std::fs::metadata(&path) {
            Ok(m) if !m.is_file() || m.len() > FILE => return Err(bad("not a file of counts".into())),
            Ok(_) => {
                let u = std::fs::read_to_string(&path).map_err(|e| bad(e.to_string())).and_then(|t| Usage::parse(&t).map_err(|e| bad(e.msg)))?;
                (before, tokens) = (counts_in(&u, &layers).map_err(|e| bad(e.msg))?, u.tokens);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(bad(e.to_string())),
        }
        let counts = before.layers.iter().map(|(&l, c)| (l, scaled(c))).collect();
        Ok(Some(Ask { copies, counts, keep: Some(Arc::new(Keep { path, model: model.to_string(), layers, before, tokens })) }))
    }
}

/// A file's counts by the block's number among the blocks of experts, held to the model's `layers` (`Keep::layers`).
fn counts_in(u: &Usage, layers: &[(usize, usize, usize)]) -> Result<Counts> {
    let mut c = Counts::default();
    for l in &u.layers {
        match layers.iter().find(|x| x.1 == l.block) {
            Some(&(layer, _, experts)) if experts == l.counts.len() => drop(c.layers.insert(layer, l.counts.clone())),
            _ => return err(format!("it counts {} experts in block {}, which are not this model's", l.counts.len(), l.block)),
        }
    }
    Ok(c)
}

/// Counts with the largest 65,535, an expert that was chosen at 1 at least.
fn scaled(c: &[u64]) -> Vec<u16> {
    let most = c.iter().copied().max().unwrap_or(0).max(1) as u128;
    c.iter().map(|&x| (x as u128 * 65535).div_ceil(most) as u16).collect()
}

/// Why the experts of a model are not spread whole over a group, in words; None where they are.
pub fn refused(d: &Described) -> Option<String> {
    let mut some = false;
    for b in &d.desc.blocks {
        if let Body::Ffn(Ffn::Moe(m)) = &b.body {
            if let Some(why) = refused_kind(m) {
                return Some(why.into());
            }
            some = true;
        }
    }
    (!some).then(|| "it has no experts".into())
}

/// `refused` of a block of experts.
pub fn refused_kind(m: &kinds::Moe) -> Option<&'static str> {
    Some(if m.experts_from.is_some() {
        "several layers read one bank of experts"
    } else if m.sink > 0 {
        "every token takes some of its experts"
    } else if m.zero_experts > 0 {
        "some of its experts are the identity"
    } else if m.out_norm.is_some() || m.latent.as_ref().is_some_and(|l| l.expert_norm.is_some()) {
        "each expert's output is normed before it is weighed"
    } else {
        return None;
    })
}

/// `refused` of a model as it is lowered: the ways its experts' blocks run.
pub fn refused_ops(d: &super::ModelDesc) -> Option<&'static str> {
    d.layers.iter().flatten().find_map(|op| match op {
        super::Op::Moe(m) if m.expert_norm.is_some() || m.out_norm.is_some() => Some("each expert's output is normed before it is weighed"),
        super::Op::Moe(m) if m.weigh_act => Some("each expert's activation is weighed, not its output"),
        super::Op::Moe(m) if m.bank.is_some() => Some("several layers read one bank of experts"),
        _ => None,
    })
}

/// The refusal of a release whose experts are FP8.
pub const FP8: &str = "its experts are released in FP8, which are not spread whole over GPUs yet";

/// The experts a GPU of `n` has room for of a layer of `experts`, `copies` of them beside its share.
pub fn places(experts: usize, n: usize, copies: usize) -> usize {
    (experts.div_ceil(n.max(1)) + copies).min(experts)
}

/// Which experts of a layer each GPU of the group holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// Each GPU's experts, in order: expert `on[g][p]` is at place p of GPU g.
    pub on: Vec<Vec<usize>>,
    /// Each expert's copies: the GPU and the place there, by GPU.
    pub of: Vec<Vec<(usize, usize)>>,
}

/// The copies each expert has where `n` GPUs have `places` places each: one, and each place that is left to the expert whose copies are the busiest (of two alike the
/// first), no more than one a GPU.
fn copies_of(load: &[u64], n: usize, places: usize) -> Vec<usize> {
    let mut c = vec![1usize; load.len()];
    for _ in load.len()..n * places {
        let mut best: Option<usize> = None;
        for e in (0..load.len()).filter(|&e| c[e] < n) {
            // (load a copy, compared crosswise in whole numbers)
            if best.is_none_or(|b| load[e] as u128 * c[b] as u128 > load[b] as u128 * c[e] as u128) {
                best = Some(e);
            }
        }
        let Some(b) = best else { break };
        c[b] += 1;
    }
    c
}

impl Placement {
    /// The placement of `counts.len()` experts over `n` GPUs of `places` places each: the busiest copy first, each on the least busy GPU that has a place and no copy of it. The same
    /// on every machine: whole numbers alone, ties by the first.
    pub fn of(counts: &[u16], n: usize, places: usize) -> Result<Placement> {
        let experts = counts.len();
        if experts == 0 || n == 0 || places > experts || n * places < experts {
            return err(format!("{experts} experts over {n} GPUs with room for {places} each"));
        }
        // (an expert no one chose yet still weighs a little: the ones not chosen spread out too)
        let load: Vec<u64> = counts.iter().map(|&c| c as u64 + 1).collect();
        let copies = copies_of(&load, n, places);
        let each: Vec<u64> = load.iter().zip(&copies).map(|(&l, &c)| (l << 20) / c as u64).collect();
        let mut order: Vec<usize> = (0..experts).flat_map(|e| std::iter::repeat_n(e, copies[e])).collect();
        order.sort_by_key(|&e| (std::cmp::Reverse(each[e]), e));
        let (mut on, mut busy) = (vec![Vec::<usize>::new(); n], vec![0u64; n]);
        for e in order {
            let free = |g: &usize| on[*g].len() < places;
            let to = match (0..n).filter(free).filter(|&g| !on[g].contains(&e)).min_by_key(|&g| (busy[g], g)) {
                Some(g) => g,
                // (every GPU with a place has a copy: a GPU h without one, which is full, hands the free GPU g the least busy of its experts that g does not have)
                None => {
                    let g = (0..n).find(free).ok_or_else(|| Error("no place is left for an expert's copy".into()))?;
                    let h = (0..n)
                        .filter(|&h| !on[h].contains(&e))
                        .min_by_key(|&h| (busy[h], h))
                        .ok_or_else(|| Error("an expert's copies are more than the GPUs".into()))?;
                    let i = (0..on[h].len())
                        .filter(|&i| !on[g].contains(&on[h][i]))
                        .min_by_key(|&i| (each[on[h][i]], on[h][i]))
                        .ok_or_else(|| Error("two GPUs' experts do not change places".into()))?;
                    let f = on[h].swap_remove(i);
                    on[g].push(f);
                    (busy[h], busy[g]) = (busy[h] - each[f], busy[g] + each[f]);
                    h
                }
            };
            on[to].push(e);
            busy[to] += each[e];
        }
        on.iter_mut().for_each(|o| o.sort_unstable());
        let mut of = vec![Vec::new(); experts];
        for (g, o) in on.iter().enumerate() {
            for (p, &e) in o.iter().enumerate() {
                of[e].push((g, p));
            }
        }
        Ok(Placement { on, of })
    }

    /// The experts whose every copy is on one machine, `machine[g]` GPU g's.
    fn alone(&self, machine: &[usize]) -> usize {
        self.of.iter().filter(|c| c.iter().all(|x| machine.get(x.0) == machine.get(c[0].0))).count()
    }
}

/// The pairs each GPU runs of a call whose choices are `ids` ([tokens, k], a pair its number there), each list in order: the pairs of an expert with one copy at that copy, then
/// the others one by one at the copy whose GPU has the fewest so far.
pub fn share(p: &Placement, ids: &[i64]) -> Result<Vec<Vec<i32>>> {
    let mut to = vec![0usize; ids.len()];
    let mut has = vec![0usize; p.on.len()];
    for one in [true, false] {
        for (i, &e) in ids.iter().enumerate() {
            let Some(c) = usize::try_from(e).ok().and_then(|e| p.of.get(e)) else { return err(format!("a choice of expert {e}, of {}", p.of.len())) };
            if (c.len() == 1) == one {
                let g = c.iter().map(|x| x.0).min_by_key(|&g| (has[g], g)).ok_or_else(|| Error(format!("expert {e} is on no GPU")))?;
                (to[i], has[g]) = (g, has[g] + 1);
            }
        }
    }
    let mut out: Vec<Vec<i32>> = has.iter().map(|&n| Vec::with_capacity(n)).collect();
    for (i, &g) in to.iter().enumerate() {
        out[g].push(i as i32);
    }
    Ok(out)
}

/// One piece of an exchange: every GPU sends `rows` rows, its pairs from the `at`th on (past its last pair, rows no one reads); what comes is each GPU's rows after another's, and
/// row `from[i]` of it is pair `to[i]`'s, of the other GPUs alone.
#[derive(Debug, PartialEq)]
struct Round {
    at: usize,
    rows: usize,
    from: Vec<i32>,
    to: Vec<i32>,
}

/// The pieces in which the rows of the pairs `lists` (`share`'s) go round, of `most` rows a GPU at most, as GPU `rank` takes them.
fn rounds(lists: &[Vec<i32>], rank: usize, most: usize) -> Vec<Round> {
    let (all, most) = (lists.iter().map(Vec::len).max().unwrap_or(0), most.max(1));
    let piece = |at: usize| {
        let rows = most.min(all - at);
        let (mut from, mut to) = (Vec::new(), Vec::new());
        for (g, l) in lists.iter().enumerate().filter(|(g, _)| *g != rank) {
            for (j, &pair) in l.iter().skip(at).take(rows).enumerate() {
                from.push((g * rows + j) as i32);
                to.push(pair);
            }
        }
        Round { at, rows, from, to }
    };
    (0..all).step_by(most).map(piece).collect()
}

/// The bytes the exchange takes of each of `n` GPUs, for calls of up to `pairs` pairs.
pub fn room_bytes(pairs: usize, n: usize) -> u64 {
    ((n + 1) * PIECE + pairs * 12 + n * (pairs * 8).next_multiple_of(16)) as u64
}

/// What a group's engines share of its experts: what was asked, the choices counted so far, and the experts that would be lost with a machine.
pub struct Wide {
    ask: Ask,
    seen: Mutex<(Counts, BTreeMap<usize, u64>)>,
    experts: AtomicUsize,
    alone: AtomicUsize,
}

impl Wide {
    pub fn new(ask: Ask) -> Arc<Wide> {
        Arc::new(Wide { ask, seen: Default::default(), experts: AtomicUsize::new(0), alone: AtomicUsize::new(0) })
    }

    /// The experts of the model's block of experts `layer` (its number among them) as GPU `c` holds them.
    pub fn layer(self: &Arc<Wide>, c: &Comm, layer: usize, experts: usize) -> Result<Layer> {
        let none = vec![0u16; experts];
        let counts = self.ask.counts.get(&layer).unwrap_or(&none);
        if counts.len() != experts {
            return err(format!("block of experts {layer} has {experts}, and the group's counts are of {}", counts.len()));
        }
        let place = Placement::of(counts, c.n, places(experts, c.n, self.ask.copies))?;
        if c.rank == 0 {
            self.experts.fetch_add(experts, Ordering::Relaxed);
            self.alone.fetch_add(place.alone(&c.machines()), Ordering::Relaxed);
        }
        Ok(Layer { wide: self.clone(), layer, rank: c.rank, place })
    }

    /// What a lost machine means for the experts, for the words a group ends with.
    pub fn lost_words(&self) -> String {
        match (self.experts.load(Ordering::Relaxed), self.alone.load(Ordering::Relaxed)) {
            (0, _) => String::new(),
            (all, 0) => format!("; every one of its {all} experts had a copy on another machine, and a group does not serve on without a machine yet"),
            (all, n) => format!("; {n} of its {all} experts had no copy on another machine"),
        }
    }

    /// A call's choices counted.
    fn count(&self, layer: usize, experts: usize, ids: &[i64], tokens: usize) -> Result<()> {
        if self.ask.keep.is_none() {
            return Ok(());
        }
        let mut s = self.seen.lock().map_err(|_| Error("the experts' counts are poisoned".into()))?;
        s.0.add(layer, experts, ids)?;
        *s.1.entry(layer).or_default() += tokens as u64;
        Ok(())
    }

    /// The counts of this run added to the file they are kept in, whole or not at all; the words for it. None where there is nothing to write.
    pub fn save(&self) -> Option<String> {
        let k = self.ask.keep.as_ref()?;
        let s = self.seen.lock().ok()?;
        let u = k.with(&s.0, s.1.values().copied().max().unwrap_or(0))?;
        Some(match k.write(&u) {
            Ok(()) => format!("The experts' counts of {} tokens are in {}: the next start places the experts by them", u.tokens, k.path.display()),
            Err(e) => format!("The experts' counts could not be written to {}: {e}", k.path.display()),
        })
    }
}

impl Keep {
    /// The file's counts and those of a run that read `tokens` tokens, together; None where the run chose no expert.
    fn with(&self, run: &Counts, tokens: u64) -> Option<Usage> {
        // (a draft head's experts are no block of the model's, and no other layer's counts are kept)
        if !self.layers.iter().any(|x| run.layers.contains_key(&x.0)) {
            return None;
        }
        let of = |c: &Counts, l: usize, n: usize| c.layers.get(&l).filter(|c| c.len() == n).cloned().unwrap_or(vec![0; n]);
        let layers = self.layers.iter().map(|&(l, block, n)| {
            let counts = of(&self.before, l, n).iter().zip(of(run, l, n)).map(|(a, b)| a.saturating_add(b)).collect();
            LayerUse { block, counts }
        });
        Some(Usage { model: self.model.clone(), tokens: self.tokens.saturating_add(tokens), layers: layers.collect() })
    }

    fn write(&self, u: &Usage) -> std::io::Result<()> {
        let mut name = self.path.file_name().unwrap_or_default().to_os_string();
        name.push(format!(".{}.part", std::process::id()));
        let part = self.path.with_file_name(name);
        let done = std::fs::write(&part, u.to_json()).and_then(|_| std::fs::rename(&part, &self.path));
        if done.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        done
    }
}

/// The buffers of a GPU's exchanges, one set for a model's layers.
pub struct Room {
    pairs: usize,
    send: Buf,
    recv: Buf,
    lists: Buf,
    ids: Buf,
}

impl Room {
    /// The room for calls of up to `pairs` pairs across `n` GPUs (`room_bytes`).
    pub fn new(pairs: usize, n: usize) -> Result<Room> {
        let ids = (pairs * 8).next_multiple_of(16);
        if ids > PIECE {
            return err(format!("{pairs} choices of experts a pass: more than the GPUs of a group show each other at once"));
        }
        Ok(Room { pairs, send: Buf::new(PIECE)?, recv: Buf::new(n * PIECE)?, lists: Buf::new((pairs * 12).max(16))?, ids: Buf::new(n * ids.max(16))? })
    }

    /// Device bytes of the room.
    pub fn bytes(&self) -> usize {
        [&self.send, &self.recv, &self.lists, &self.ids].iter().map(|b| b.bytes).sum()
    }
}

/// A call of a layer: its tokens, choices a token and the width of a row, and the scratch's buffers: the choices, the place each pair is given here, and the pairs'
/// weighted rows (fp32), which this GPU's products leave and the exchange completes.
pub struct Call<'a> {
    pub t: usize,
    pub k: usize,
    pub width: usize,
    pub ids: &'a Buf,
    pub way: &'a Buf,
    pub rows: &'a Buf,
}

/// A layer's experts over the group, as this GPU has them.
pub struct Layer {
    wide: Arc<Wide>,
    layer: usize,
    rank: usize,
    place: Placement,
}

impl Layer {
    /// The experts this GPU holds, by place.
    pub fn mine(&self) -> &[usize] {
        &self.place.on[self.rank]
    }

    /// The call `c` on stream `s`: `products` runs the pairs `c.way` gives a place on this GPU, and then `c.rows` has every pair's row.
    ///
    /// # Safety
    /// The buffers are live, on this thread's GPU, and `c.rows` holds `t k` rows; every GPU of the group makes the same calls in the same order.
    pub unsafe fn run(&self, room: &Room, s: Stream, c: &Call, products: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        let g = super::tp::comm().ok_or_else(|| Error("experts over a group's GPUs, on a thread of no group".into()))?;
        let pairs = c.t * c.k;
        let line = c.width * 4;
        if pairs == 0 {
            return Ok(());
        }
        if pairs > room.pairs || !line.is_multiple_of(16) || line > PIECE || c.rows.bytes < pairs * line {
            return err(format!("{pairs} pairs of rows of {} values, where the exchange has room for {} pairs", c.width, room.pairs));
        }
        // the choices, every GPU's: the same on all, or the sharing below would not be one
        let sl = (pairs * 4).next_multiple_of(8);
        // SAFETY: the scratch's ids are 16 bytes' multiples long (`MoeScratch`), and the room's hold every GPU's.
        unsafe { g.gather(s, c.ids.ptr, 1, sl, room.ids.ptr, g.n * sl)? };
        sync_stream(s)?;
        let mut all = vec![0i64; g.n * sl / 4];
        room.ids.read(0, &mut all)?;
        let of = |q: usize| &all[q * sl / 4..][..pairs];
        let ids = of(self.rank);
        if let Some(q) = (0..g.n).find(|&q| of(q) != of(0)) {
            return err(format!("GPU {q} of the group chose other experts than its first in block of experts {}: the GPUs do not compute alike", self.layer));
        }
        if self.rank == 0 {
            self.wide.count(self.layer, self.place.of.len(), ids, c.t)?;
        }
        // whose pairs they are, and the pieces their rows go round in
        let lists = share(&self.place, ids)?;
        let mine = &lists[self.rank];
        let mut way = vec![-1i64; pairs];
        for &i in mine {
            let e = ids[i as usize] as usize;
            let p = self.place.of[e].iter().find(|x| x.0 == self.rank).ok_or_else(|| Error(format!("expert {e} is not on this GPU")))?;
            way[i as usize] = p.1 as i64;
        }
        let pieces = rounds(&lists, self.rank, PIECE / line);
        let mut words = mine.clone();
        pieces.iter().for_each(|r| words.extend(r.from.iter().chain(&r.to)));
        c.way.write(0, &way)?;
        room.lists.write(0, &words)?;
        if !mine.is_empty() {
            products()?;
        }
        let list = |at: usize| room.lists.ptr + 4 * at as u64;
        let mut at = mine.len();
        for r in &pieces {
            let (own, came) = (mine.len().saturating_sub(r.at).min(r.rows), r.from.len());
            // SAFETY: the lists name pairs of `c.rows` and rows of the room, written above.
            unsafe {
                g.copy_rows(s, (c.rows.ptr, list(r.at)), (room.send.ptr, 0), own, line)?;
                g.gather(s, room.send.ptr, 1, r.rows * line / 2, room.recv.ptr, g.n * r.rows * line / 2)?;
                g.copy_rows(s, (room.recv.ptr, list(at)), (c.rows.ptr, list(at + came)), came, line)?;
            }
            at += 2 * came;
        }
        Ok(())
    }
}

/// How a group's experts are held, for the line a start says.
pub fn counts_words(ask: &Ask) -> String {
    let of = |p: &Path| match ask.counts.is_empty() {
        true => format!("; the experts' use is counted into {}", p.display()),
        false => format!("; placed by the counts of {}, which this run adds to", p.display()),
    };
    format!("each GPU whole experts, {} beside its share of a layer's{}", ask.copies, ask.keep.as_ref().map_or(String::new(), |k| of(&k.path)))
}

#[cfg(test)]
mod tests {
    use super::super::span::msg;
    use super::*;

    /// Every expert is placed, no GPU has two copies of one or more than its places.
    fn holds(p: &Placement, experts: usize, n: usize, places: usize) {
        assert_eq!((p.on.len(), p.of.len()), (n, experts));
        assert!(p.on.iter().all(|o| o.len() <= places && o.windows(2).all(|w| w[0] < w[1])), "{p:?}");
        assert!(p.of.iter().all(|c| !c.is_empty() && c.windows(2).all(|w| w[0].0 < w[1].0)), "{p:?}");
        assert!(p.of.iter().enumerate().all(|(e, c)| c.iter().all(|&(g, i)| p.on[g][i] == e)));
    }

    #[test]
    fn a_placement_holds_every_expert_and_copies_the_busy() {
        for (experts, n, copies) in [(64, 2, 0), (60, 8, 0), (60, 7, 3), (5, 4, 1), (3, 8, 0), (3, 8, 5), (256, 16, 16)] {
            let s = places(experts, n, copies);
            for seed in 0..20u64 {
                let counts: Vec<u16> = (0..experts as u64).map(|e| ((e * 7919 + seed * 104_729) % 65_521 * (e % 3)) as u16).collect();
                let p = Placement::of(&counts, n, s).unwrap();
                holds(&p, experts, n, s);
                // (every place is taken while an expert may have another copy)
                assert_eq!(p.on.iter().map(Vec::len).sum::<usize>(), (n * s).min(n * experts));
                assert_eq!(p, Placement::of(&counts, n, s).unwrap());
            }
        }
        // the busiest has the copies, and the GPUs are about as busy
        let counts = [60_000u16, 100, 100, 100, 100, 100, 100, 100];
        let p = Placement::of(&counts, 4, 3).unwrap();
        assert_eq!(p.of[0].len(), 4, "{p:?}");
        assert!(Placement::of(&counts, 4, 1).is_err() && Placement::of(&[], 4, 1).is_err() && Placement::of(&counts, 2, 9).is_err());
        assert_eq!((places(60, 8, 2), places(4, 8, 9), places(64, 2, 0)), (10, 4, 32));
    }

    #[test]
    fn the_pairs_are_shared_out_among_the_copies() {
        let p = Placement::of(&[9000, 10, 10, 10], 2, 3).unwrap();
        assert_eq!(p.of[0].len(), 2);
        // (ten pairs of the busy expert and two of others)
        let ids = [0i64, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0];
        let l = share(&p, &ids).unwrap();
        let mut all: Vec<i32> = l.concat();
        all.sort_unstable();
        assert_eq!(all, (0..12).collect::<Vec<_>>());
        assert_eq!((l[0].len(), l[1].len()), (6, 6));
        assert!(l.iter().enumerate().all(|(g, l)| l.iter().all(|&i| p.of[ids[i as usize] as usize].iter().any(|c| c.0 == g))));
        assert!(share(&p, &[4]).is_err() && share(&p, &[-1]).is_err());
        // (the pieces: of a GPU with more pairs than another too)
        let r = rounds(&[vec![0, 2, 4], vec![1]], 1, 2);
        assert_eq!(r, [Round { at: 0, rows: 2, from: vec![0, 1], to: vec![0, 2] }, Round { at: 2, rows: 1, from: vec![0], to: vec![4] }]);
        assert!(rounds(&[vec![], vec![]], 0, 2).is_empty());
    }

    /// A pair's weighted row as a stand-in for a GPU makes it: one of its token, its expert and its weight alone, as a GPU's is.
    fn row(pair: usize, expert: i64, width: usize) -> Vec<f32> {
        (0..width).map(|j| ((pair * 31 + expert as usize * 17 + j * 7) % 1000) as f32 * 0.001_3 - 0.61).collect()
    }

    /// Two machines of a group, a stand-in for a GPU on each, over the connection a group's machines have: each makes the rows of its own pairs, and once they have gone round
    /// both have the sum one GPU makes, to the bit.
    #[test]
    fn two_machines_add_what_one_gpu_adds() {
        let (mut m, joined) = super::super::span::tests::pair();
        let (mut here, mut there) = (m.all.remove(0).conn, joined.conn);
        const WIDTH: usize = 8;
        let (t, k) = (9, 4);
        let counts: Vec<u16> = (0..16).map(|e| 4000 / (e + 1)).collect();
        let p = Placement::of(&counts, 2, places(16, 2, 2)).unwrap();
        let ids: Vec<i64> = (0..t * k).map(|i| ((i / k * 5 + i % k * 3) % 16) as i64).collect();
        let sum = |rows: &[f32]| -> Vec<u32> {
            let add = |tok: usize, j: usize| (0..k).fold(0f32, |a, c| a + rows[(tok * k + c) * WIDTH + j]);
            (0..t).flat_map(|tok| (0..WIDTH).map(move |j| (tok, j))).map(|(tok, j)| add(tok, j).to_bits()).collect()
        };
        let one: Vec<f32> = ids.iter().enumerate().flat_map(|(i, &e)| row(i, e, WIDTH)).collect();
        let machine = |rank: usize, conn: &mut super::super::span::Link| -> Vec<u32> {
            let lists = share(&p, &ids).unwrap();
            let mut rows = vec![f32::NAN; t * k * WIDTH];
            for &i in &lists[rank] {
                rows[i as usize * WIDTH..][..WIDTH].copy_from_slice(&row(i as usize, ids[i as usize], WIDTH));
            }
            for r in rounds(&lists, rank, 5) {
                let mut send = vec![0f32; r.rows * WIDTH];
                for (j, &i) in lists[rank].iter().skip(r.at).take(r.rows).enumerate() {
                    send[j * WIDTH..][..WIDTH].copy_from_slice(&rows[i as usize * WIDTH..][..WIDTH]);
                }
                let bytes: Vec<u8> = send.iter().flat_map(|x| x.to_le_bytes()).collect();
                // (the first sends first)
                let come = if rank == 0 {
                    conn.send(msg::STEP, &bytes).unwrap();
                    conn.recv().unwrap()
                } else {
                    let c = conn.recv().unwrap();
                    conn.send(msg::STEP, &bytes).unwrap();
                    c
                };
                assert_eq!(come.1.len(), bytes.len(), "both sides agree on the size before anything is sent");
                let come: Vec<f32> = come.1.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let all = if rank == 0 { [send, come].concat() } else { [come, send].concat() };
                for (&from, &to) in r.from.iter().zip(&r.to) {
                    rows[to as usize * WIDTH..][..WIDTH].copy_from_slice(&all[from as usize * WIDTH..][..WIDTH]);
                }
            }
            sum(&rows)
        };
        let (a, b) = std::thread::scope(|s| {
            let b = s.spawn(|| machine(1, &mut there));
            (machine(0, &mut here), b.join().unwrap())
        });
        assert_eq!((&a, &b), (&sum(&one), &sum(&one)));
    }

    #[test]
    fn the_counts_of_a_run_are_added_to_the_file() {
        let dir = std::env::temp_dir().join(format!("glyd-wide-{}-{}", std::process::id(), crate::service::random_hex(8)));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("counts.json");
        let layers = vec![(3, 7, 4)];
        let keep = |before: Counts, tokens| Arc::new(Keep { path: path.clone(), model: "m".into(), layers: layers.clone(), before, tokens });
        let w = Wide::new(Ask { keep: Some(keep(Counts::default(), 0)), ..Ask::default() });
        // (a run that chose nothing leaves no file, as a start that failed does)
        assert!(w.save().is_none() && !path.exists());
        w.count(3, 4, &[0, 1, 0, 3], 2).unwrap();
        assert!(w.save().unwrap().contains("2 tokens"));
        let u = Usage::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!((u.tokens, u.layer(7).unwrap().counts.clone()), (2, vec![2, 1, 0, 1]));
        let w = Wide::new(Ask { keep: Some(keep(counts_in(&u, &layers).unwrap(), 2)), ..Ask::default() });
        w.count(3, 4, &[2, 2], 1).unwrap();
        w.save().unwrap();
        let u = Usage::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!((u.tokens, u.layer(7).unwrap().counts.clone()), (3, vec![2, 1, 2, 1]));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(counts_in(&u, &[(3, 7, 5)]).is_err() && counts_in(&u, &[(3, 8, 4)]).is_err());
        assert_eq!((scaled(&[0, 1, 1 << 40]), scaled(&[0, 0])), (vec![0, 1, 65535], vec![0, 0]));
    }

    #[test]
    fn a_lost_machine_is_told_with_the_experts_it_had() {
        let p = Placement::of(&[0; 4], 2, 4).unwrap();
        assert_eq!((p.alone(&[0, 1]), p.alone(&[0, 0])), (0, 4));
        assert_eq!(Placement::of(&[0; 4], 2, 2).unwrap().alone(&[0, 1]), 4);
        let w = Wide::new(Ask::default());
        assert_eq!(w.lost_words(), "");
        w.experts.store(4, Ordering::Relaxed);
        assert!(w.lost_words().contains("does not serve on without a machine yet"));
        w.alone.store(3, Ordering::Relaxed);
        assert!(w.lost_words().contains("3 of its 4 experts had no copy"));
    }

    #[test]
    fn the_options_go_together() {
        let args = |v: &[&str]| crate::args::Args::from(v.iter().map(|s| s.to_string()));
        let of = |v: &[&str]| asked(&args(v)).map_err(|r| r.what);
        assert_eq!(of(&["serve", "m"]), Ok(None));
        assert!(of(&["serve", "m", "--expert-copies", "2"]).unwrap_err().contains("--expert-copies is of --wide-experts"));
        assert!(of(&["serve", "m", "--wide-experts"]).unwrap_err().contains("none is given"));
        assert_eq!(of(&["fit", "m", "--collectives", "nccl", "--expert-copies", "2", "--wide-experts"]), Ok(Some(2)));
        assert!(of(&["fit", "m", "--collectives", "nccl", "--expert-copies", "many", "--wide-experts"]).is_err());
    }
}
