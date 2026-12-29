//! What the machines of a group (`super`) send each other, as bytes: who a machine is, what the leader has it load, a step and its answer. All numbers are little-endian.
//!
//! A step is what the leader's threads tell its own GPUs (`tp::Cmd`) and an answer what they say to it, without the samples, which are read on the leader's first
//! GPU alone. A reader takes nothing from the bytes past its bounds: a count is held to the bytes that are there before memory is taken for it, a slot, a place and a token
//! to what the engine holds (`Bounds`), and bytes left over are an error, as missing ones are.

use crate::dynamic::tp::{Batch, Cmd, Out, Shape};
use crate::dynamic::wide::{Ask, EXPERTS, LAYERS};
use crate::ffi::{err, Error, Kind, NcclId, Result};
use std::sync::Arc;

/// The kinds of message.
pub(in crate::dynamic) const HELLO: u8 = 1;
pub(in crate::dynamic) const WELCOME: u8 = 2;
pub(in crate::dynamic) const REFUSED: u8 = 3;
pub(in crate::dynamic) const LOAD: u8 = 4;
pub(in crate::dynamic) const STEP: u8 = 5;
pub(in crate::dynamic) const ANSWER: u8 = 6;
pub(in crate::dynamic) const BEAT: u8 = 7;
pub(in crate::dynamic) const END: u8 = 8;

/// The most bytes of a step (a prompt of four million tokens), and of every other message.
pub(in crate::dynamic) const MOST_STEP: usize = 16 << 20;
pub(in crate::dynamic) const MOST: usize = 64 << 10;
/// The most bytes of a load, which may name how often each expert of each layer is chosen.
pub(in crate::dynamic) const MOST_LOAD: usize = 4 << 20;
/// The most bytes of a text, and GPUs of a machine.
const TEXT: usize = 2048;
pub(in crate::dynamic) const GPUS: usize = 64;
/// The most sequences a group holds (`Tp::hold`).
pub(in crate::dynamic) const SEQS: usize = 64;

/// Bytes being written.
#[derive(Default)]
struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) -> &mut W {
        self.0.push(v);
        self
    }
    fn u16(&mut self, v: usize) -> Result<&mut W> {
        self.0.extend(u16::try_from(v).map_err(|_| Error(format!("{v} does not go into a message between machines")))?.to_le_bytes());
        Ok(self)
    }
    fn u32(&mut self, v: usize) -> Result<&mut W> {
        self.0.extend(u32::try_from(v).map_err(|_| Error(format!("{v} does not go into a message between machines")))?.to_le_bytes());
        Ok(self)
    }
    fn u64(&mut self, v: u64) -> &mut W {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(&mut self, b: &[u8]) -> &mut W {
        self.0.extend(b);
        self
    }
    /// A text, cut at `TEXT` bytes.
    fn text(&mut self, t: &str) -> &mut W {
        let mut n = t.len().min(TEXT);
        while !t.is_char_boundary(n) {
            n -= 1;
        }
        self.0.extend((n as u16).to_le_bytes());
        self.bytes(&t.as_bytes()[..n])
    }
    fn tokens(&mut self, t: &[u32]) -> Result<&mut W> {
        self.u32(t.len())?;
        t.iter().for_each(|t| self.0.extend(t.to_le_bytes()));
        Ok(self)
    }
}

/// Bytes being read.
struct R<'a>(&'a [u8]);

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let Some((a, b)) = self.0.split_at_checked(n) else { return err("a message between machines ends too early") };
        self.0 = b;
        Ok(a)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn flag(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            x => err(format!("a message between machines has {x} for a yes or no")),
        }
    }
    fn u16(&mut self) -> Result<usize> {
        Ok(u16::from_le_bytes(self.array()?) as usize)
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.array()?) as usize)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    /// A number of at most `most`.
    fn upto(&mut self, most: usize, what: &str) -> Result<usize> {
        let n = self.u32()?;
        if n > most {
            return err(format!("a message between machines names {n} {what}, where {most} is the most"));
        }
        Ok(n)
    }
    /// A text without control characters: it is shown at a terminal.
    fn text(&mut self) -> Result<String> {
        let n = self.u16()?;
        if n > TEXT {
            return err(format!("a text of {n} bytes in a message between machines, where {TEXT} is the most"));
        }
        let t = std::str::from_utf8(self.take(n)?).map_err(|_| Error("a text in a message between machines is not UTF-8".into()))?;
        Ok(crate::ui::clean(t))
    }
    fn tokens(&mut self, b: &Bounds) -> Result<Vec<u32>> {
        let n = self.upto(b.ctx, "tokens")?;
        self.take(4 * n)?.chunks_exact(4).map(|t| b.token(u32::from_le_bytes([t[0], t[1], t[2], t[3]]))).collect()
    }
    fn end(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            err(format!("{} bytes after the end of a message between machines", self.0.len()))
        }
    }
}

/// What a machine's connection is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::dynamic) enum Role {
    /// The steps and their answers.
    Work,
    /// The word every second that each side is there.
    Beat,
}

/// A GPU of a machine, as its driver lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::dynamic) struct Card {
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    pub driver: i32,
    pub total: u64,
    pub free: u64,
}

/// Who a machine says it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::dynamic) struct Hello {
    pub role: Role,
    pub machine: usize,
    pub machines: usize,
    /// The start the connection belongs to: what the leader's welcome of the first connection said (empty there).
    pub session: String,
    pub engine: String,
    pub layouts: String,
    pub nccl: String,
    pub level: String,
    /// `super::files_digest` of the model's files.
    pub model: [u8; 32],
    pub cards: Vec<Card>,
}

impl Hello {
    pub fn bytes(&self) -> Result<Vec<u8>> {
        let mut w = W::default();
        w.u8((self.role == Role::Beat) as u8).u16(self.machine)?.u16(self.machines)?;
        w.text(&self.session).text(&self.engine).text(&self.layouts).text(&self.nccl).text(&self.level).bytes(&self.model);
        w.u16(self.cards.len())?;
        for c in &self.cards {
            w.text(&c.name);
            for v in [c.cc.0, c.cc.1, c.sms, c.driver] {
                w.bytes(&v.to_le_bytes());
            }
            w.u64(c.total).u64(c.free);
        }
        Ok(w.0)
    }

    pub fn read(b: &[u8]) -> Result<Hello> {
        let mut r = R(b);
        let role = if r.flag()? { Role::Beat } else { Role::Work };
        let (machine, machines) = (r.u16()?, r.u16()?);
        let (session, engine, layouts, nccl, level) = (r.text()?, r.text()?, r.text()?, r.text()?, r.text()?);
        let model = r.array()?;
        let n = r.u16()?;
        if n > GPUS {
            return err(format!("a machine of {n} GPUs, where {GPUS} is the most"));
        }
        let mut cards = Vec::new();
        for _ in 0..n {
            let name = r.text()?;
            let mut v = [0; 4];
            for x in &mut v {
                *x = i32::from_le_bytes(r.array()?);
            }
            cards.push(Card { name, cc: (v[0], v[1]), sms: v[2], driver: v[3], total: r.u64()?, free: r.u64()? });
        }
        r.end()?;
        Ok(Hello { role, machine, machines, session, engine, layouts, nccl, level, model, cards })
    }
}

/// A message that is one text (`WELCOME`: the start's name; `REFUSED`, `END`: why, empty for an end that was asked for).
pub(in crate::dynamic) fn text(t: &str) -> Vec<u8> {
    let mut w = W::default();
    w.text(t);
    w.0
}

pub(in crate::dynamic) fn read_text(b: &[u8]) -> Result<String> {
    let mut r = R(b);
    let t = r.text()?;
    r.end()?;
    Ok(t)
}

/// What the leader has every machine load: the group's NCCL ids, each machine's GPUs in the group's order, and the plan's options.
#[derive(Clone)]
pub(in crate::dynamic) struct Load {
    pub ids: [NcclId; 2],
    pub counts: Vec<usize>,
    pub ctx: usize,
    pub chunk: usize,
    pub part: usize,
    pub graph: bool,
    pub twelve: bool,
    /// The release's FP8 matrices are held coded.
    pub coded: bool,
    pub exact: bool,
    /// Each GPU holds whole experts: the copies, and the counts they are placed by.
    pub wide: Option<Ask>,
}

impl Load {
    pub fn bytes(&self) -> Result<Vec<u8>> {
        let mut w = W::default();
        for i in &self.ids {
            w.bytes(&i.0);
        }
        w.u16(self.counts.len())?;
        for &n in &self.counts {
            w.u16(n)?;
        }
        w.u32(self.ctx)?.u32(self.chunk)?.u32(self.part)?;
        for f in [self.graph, self.twelve, self.coded, self.exact] {
            w.u8(f as u8);
        }
        w.u8(self.wide.is_some() as u8);
        if let Some(x) = &self.wide {
            w.u32(x.copies)?.u32(x.counts.len())?;
            for (&layer, c) in &x.counts {
                w.u32(layer)?.u32(c.len())?;
                c.iter().for_each(|c| w.0.extend(c.to_le_bytes()));
            }
        }
        Ok(w.0)
    }

    pub fn read(b: &[u8]) -> Result<Load> {
        let mut r = R(b);
        let ids = [NcclId(r.array()?), NcclId(r.array()?)];
        let n = r.u16()?;
        if !(2..=super::MACHINES).contains(&n) {
            return err(format!("a group of {n} machines"));
        }
        let counts = (0..n).map(|_| r.u16()).collect::<Result<Vec<_>>>()?;
        if counts.iter().any(|c| !(1..=GPUS).contains(c)) {
            return err(format!("a group whose machines have {counts:?} GPUs"));
        }
        let (ctx, chunk, part) = (r.upto(1 << 27, "tokens of context")?, r.upto(1 << 20, "tokens a pass")?, r.upto(1 << 20, "tokens a chunk")?);
        if ctx == 0 || chunk == 0 || part > chunk {
            return err(format!("a load of {ctx} tokens of context, {chunk} a pass and {part} a chunk"));
        }
        let (graph, twelve, coded, exact) = (r.flag()?, r.flag()?, r.flag()?, r.flag()?);
        let wide = match r.flag()? {
            false => None,
            true => {
                let mut x = Ask { copies: r.upto(EXPERTS, "copies of experts")?, ..Ask::default() };
                for _ in 0..r.upto(LAYERS, "layers of experts")? {
                    let layer = r.upto(LAYERS, "layers")?;
                    let n = r.upto(EXPERTS, "experts")?;
                    let c = r.take(2 * n)?.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                    if x.counts.insert(layer, c).is_some() {
                        return err(format!("a load counts the experts of layer {layer} twice"));
                    }
                }
                Some(x)
            }
        };
        let l = Load { ids, counts, ctx, chunk, part, graph, twelve, coded, exact, wide };
        r.end()?;
        Ok(l)
    }
}

/// What a step may name on this machine's engines: what its reader holds the bytes to.
#[derive(Clone, Copy, Debug)]
pub(in crate::dynamic) struct Bounds {
    pub ctx: usize,
    pub vocab: usize,
    /// The sequences the engines hold so far.
    pub seqs: usize,
}

impl Bounds {
    fn token(&self, t: u32) -> Result<u32> {
        if t as usize >= self.vocab {
            return err(format!("a step has token {t}, where the vocabulary has {}", self.vocab));
        }
        Ok(t)
    }
    fn slot(&self, s: usize) -> Result<usize> {
        if s >= self.seqs {
            return err(format!("a step names sequence {s} of {}", self.seqs));
        }
        Ok(s)
    }
    fn place(&self, at: usize, tokens: usize) -> Result<usize> {
        if tokens == 0 || at.checked_add(tokens).is_none_or(|n| n > self.ctx) {
            return err(format!("a step of {tokens} tokens at {at}, where the context holds {}", self.ctx));
        }
        Ok(at)
    }
}

/// A command to the GPUs as the bytes of a step. What only the first GPU is asked (`Tp::one`) has none.
pub(in crate::dynamic) fn step(c: &Cmd) -> Result<Vec<u8>> {
    let mut w = W::default();
    match c {
        Cmd::Reset => drop(w.u8(0)),
        Cmd::ResetSlot(s) => drop(w.u8(1).u32(*s)?),
        Cmd::Apart(n) => drop(w.u8(2).u32(*n)?),
        Cmd::Together(n) => drop(w.u8(3).u32(*n)?),
        Cmd::Eager => drop(w.u8(4)),
        Cmd::Round(b) => {
            w.u8(5).u32(b.rows.len())?;
            for &(slot, token, pos) in &b.rows {
                w.u32(slot.max(0) as usize)?.u32(token as usize)?.u32(pos)?;
            }
            w.u32(b.chunks.len())?;
            for (slot, start, tokens, last) in &b.chunks {
                w.u32((*slot).max(0) as usize)?.u32(*start)?.u8(*last as u8).tokens(tokens)?;
            }
        }
        Cmd::Seqs(n) => drop(w.u8(6).u32(*n)?),
        Cmd::Rows { slot, tokens, at, head, chunk, keep } => {
            // (the row it is kept at and one more: 0 is none)
            w.u8(7).u32(*slot)?.u32(*at)?.u8(*head as u8).u8(*chunk as u8).u32(keep.map_or(0, |k| k + 1))?.tokens(tokens)?;
        }
        Cmd::Fresh(n) => drop(w.u8(8).u32(*n)?),
        Cmd::Prefill(t) => drop(w.u8(9).tokens(t)?),
        Cmd::Step(t) => drop(w.u8(10).u32(*t as usize)?),
        Cmd::ExactPart => drop(w.u8(11)),
        Cmd::TakeExact(b) => drop(w.u8(12).u8(*b as u8)),
        Cmd::Many | Cmd::Logits | Cmd::Logprob(_) | Cmd::Describe | Cmd::Row(_) => return err("a question of the group's first GPU goes to no other machine"),
    }
    Ok(w.0)
}

/// The command a step's bytes are, within `b`.
pub(in crate::dynamic) fn read_step(bytes: &[u8], b: &Bounds) -> Result<Cmd> {
    let mut r = R(bytes);
    let c = match r.u8()? {
        0 => Cmd::Reset,
        1 => Cmd::ResetSlot(b.slot(r.u32()?)?),
        2 => Cmd::Apart(r.upto(SEQS, "sequences")?),
        3 => Cmd::Together(r.upto(SEQS, "sequences")?),
        4 => Cmd::Eager,
        5 => {
            let n = r.upto(b.seqs, "rows")?;
            let mut rows = Vec::with_capacity(n);
            for _ in 0..n {
                let (slot, token, pos) = (b.slot(r.u32()?)?, b.token(r.u32()? as u32)?, r.u32()?);
                rows.push((slot as i32, token, b.place(pos, 1)?));
            }
            let n = r.upto(b.seqs, "prompts")?;
            let mut chunks = Vec::with_capacity(n);
            for _ in 0..n {
                let (slot, start, last) = (b.slot(r.u32()?)?, r.u32()?, r.flag()?);
                let tokens = r.tokens(b)?;
                chunks.push((slot as i32, b.place(start, tokens.len())?, tokens, last));
            }
            Cmd::Round(Arc::new(Batch { rows, chunks }))
        }
        6 => Cmd::Seqs(r.upto(SEQS, "sequences")?),
        7 => {
            let (slot, at, head, chunk, keep) = (b.slot(r.u32()?)?, r.u32()?, r.flag()?, r.flag()?, r.upto(SEQS, "rows")?);
            let tokens = r.tokens(b)?;
            Cmd::Rows { slot, at: b.place(at, tokens.len())?, tokens, head, chunk, keep: keep.checked_sub(1) }
        }
        8 => Cmd::Fresh(r.upto(SEQS, "rows")?),
        9 => {
            let t = r.tokens(b)?;
            b.place(0, t.len())?;
            Cmd::Prefill(t)
        }
        10 => Cmd::Step(b.token(r.u32()? as u32)?),
        11 => Cmd::ExactPart,
        12 => Cmd::TakeExact(r.flag()?),
        x => return err(format!("a step of kind {x}, which this engine does not know")),
    };
    r.end()?;
    Ok(c)
}

/// The answers of a machine's GPUs, in their order: done, why not, or what the leader compares.
pub(in crate::dynamic) fn answers(outs: &[Out]) -> Result<Vec<u8>> {
    let mut w = W::default();
    w.u16(outs.len())?;
    for o in outs {
        match (o.failure(), o) {
            (Some(e), _) => {
                let (kind, status) = match e.kind {
                    Kind::OutOfMemory => (1, 2),
                    Kind::Device { status, .. } => (2, status),
                    _ => (0, 0),
                };
                w.u8(1).u8(kind).bytes(&status.to_le_bytes()).text(&e.msg);
            }
            (_, Out::Apart(Ok(why))) => {
                w.u8(2).u8(why.is_some() as u8).text(why.as_deref().unwrap_or(""));
            }
            (_, Out::Shape(Ok(s))) => {
                w.u8(3);
                for v in [s.seqs, s.chunk, s.prompts, s.short, s.shared, s.graphs] {
                    // (a count of `usize::MAX` is "no bound": it goes as it is)
                    w.u64(v as u64);
                }
                w.u8(s.one_step as u8);
            }
            (_, Out::Flag(f)) => drop(w.u8(4).u8(*f as u8)),
            _ => drop(w.u8(0)),
        }
    }
    Ok(w.0)
}

/// The answers of the `gpus` GPUs of machine `machine`.
pub(in crate::dynamic) fn read_answers(bytes: &[u8], gpus: usize, machine: usize) -> Result<Vec<Out>> {
    let mut r = R(bytes);
    let n = r.u16()?;
    if n != gpus {
        return err(format!("{n} answers of a machine of {gpus} GPUs"));
    }
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(match r.u8()? {
            0 => Out::Done(Ok(())),
            1 => {
                let (kind, status) = (r.u8()?, i32::from_le_bytes(r.array()?));
                let kind = match kind {
                    0 => Kind::Other,
                    1 => Kind::OutOfMemory,
                    2 => Kind::of_status(status),
                    x => return err(format!("an answer with an error of kind {x}")),
                };
                Out::Done(Err(Error::of(kind, format!("machine {machine}: {}", r.text()?))))
            }
            2 => {
                let some = r.flag()?;
                let why = r.text()?;
                Out::Apart(Ok(some.then_some(why)))
            }
            3 => {
                let mut v = [0usize; 6];
                for x in &mut v {
                    *x = usize::try_from(r.u64()?).map_err(|_| Error("a count that does not fit this computer's numbers".into()))?;
                }
                let [seqs, chunk, prompts, short, shared, graphs] = v;
                Out::Shape(Ok(Shape { seqs, chunk, prompts, short, shared, graphs, one_step: r.flag()? }))
            }
            4 => Out::Flag(r.flag()?),
            x => return err(format!("an answer of kind {x}, which this engine does not know")),
        });
    }
    r.end()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: Bounds = Bounds { ctx: 100, vocab: 1000, seqs: 8 };

    fn steps() -> Vec<Cmd> {
        let round = Batch { rows: vec![(3, 999, 99), (0, 7, 0)], chunks: vec![(7, 10, vec![1, 2, 3], true), (1, 0, vec![4], false)] };
        vec![
            Cmd::Reset,
            Cmd::ResetSlot(7),
            Cmd::Apart(8),
            Cmd::Together(64),
            Cmd::Eager,
            Cmd::Round(Arc::new(round)),
            Cmd::Seqs(4),
            Cmd::Rows { slot: 2, tokens: vec![5, 6], at: 98, head: true, chunk: false, keep: Some(0) },
            Cmd::Rows { slot: 0, tokens: vec![5], at: 0, head: false, chunk: true, keep: None },
            Cmd::Fresh(2),
            Cmd::Prefill(vec![1, 2, 3]),
            Cmd::Step(41),
            Cmd::ExactPart,
            Cmd::TakeExact(true),
        ]
    }

    /// Every step comes back as it was sent: its bytes, read and written again, are the same.
    #[test]
    fn a_step_crosses_as_it_is() {
        for c in steps() {
            let b = step(&c).unwrap();
            assert_eq!(step(&read_step(&b, &B).unwrap()).unwrap(), b);
        }
        let Cmd::Round(b) = read_step(&step(&steps()[5]).unwrap(), &B).unwrap() else { panic!("not a round") };
        assert_eq!((&b.rows, &b.chunks), (&vec![(3, 999, 99), (0, 7, 0)], &vec![(7, 10, vec![1, 2, 3], true), (1, 0, vec![4], false)]));
        assert!(step(&Cmd::Logits).is_err());
    }

    /// A step cut short or with bytes after it is an error at every length, and one that names what the engine does not hold.
    #[test]
    fn a_damaged_step_is_an_error() {
        for c in steps() {
            let b = step(&c).unwrap();
            assert!((0..b.len()).all(|n| read_step(&b[..n], &B).is_err()));
            assert!(read_step(&[&b[..], &[0]].concat(), &B).is_err());
        }
        assert!(read_step(&[200], &B).is_err());
        // (a count of four thousand million tokens in nine bytes: no memory is taken for them)
        assert!(read_step(&[9, 255, 255, 255, 255, 1, 0, 0, 0], &Bounds { ctx: usize::MAX, ..B }).is_err());
        let bad = [
            Cmd::Step(1000),
            Cmd::ResetSlot(8),
            Cmd::Together(65),
            Cmd::Prefill(vec![]),
            Cmd::Prefill(vec![1; 101]),
            Cmd::Rows { slot: 0, tokens: vec![1, 2], at: 99, head: true, chunk: true, keep: None },
            Cmd::Round(Arc::new(Batch { rows: vec![(8, 1, 0)], chunks: vec![] })),
            Cmd::Round(Arc::new(Batch { rows: vec![(0, 1, 100)], chunks: vec![] })),
        ];
        assert!(bad.iter().all(|c| read_step(&step(c).unwrap(), &B).is_err()));
    }

    #[test]
    fn answers_cross_with_their_kinds() {
        let shape = Shape { seqs: 4, chunk: 256, prompts: 4, short: usize::MAX, shared: 0, one_step: true, graphs: 8 };
        let outs = [
            Out::Stepped(Ok((Vec::new(), Vec::new()))),
            Out::Done(Err(Error::of(Kind::of_status(719), "lost (719)"))),
            Out::Apart(Ok(Some("why".into()))),
            Out::Apart(Ok(None)),
            Out::Shape(Ok(shape)),
            Out::Flag(true),
        ];
        let b = answers(&outs).unwrap();
        let got = read_answers(&b, 6, 1).unwrap();
        assert!(matches!(&got[0], Out::Done(Ok(()))));
        assert!(matches!(&got[1], Out::Done(Err(e)) if e.sticky() && e.msg == "machine 1: lost (719)"));
        assert!(matches!(&got[2], Out::Apart(Ok(Some(w))) if w == "why") && matches!(&got[3], Out::Apart(Ok(None))));
        assert!(matches!(&got[4], Out::Shape(Ok(s)) if *s == shape) && matches!(&got[5], Out::Flag(true)));
        assert!(read_answers(&b, 5, 1).is_err() && (0..b.len()).all(|n| read_answers(&b[..n], 6, 1).is_err()));
    }

    #[test]
    fn a_hello_and_a_load_cross_as_they_are() {
        let card = Card { name: "a GPU".into(), cc: (9, 0), sms: 132, driver: 13000, total: 80 << 30, free: 79 << 30 };
        let h = Hello {
            role: Role::Work,
            machine: 1,
            machines: 2,
            session: String::new(),
            engine: "1".into(),
            layouts: "2".into(),
            nccl: "3".into(),
            level: "penguin".into(),
            model: [7; 32],
            cards: vec![card; 2],
        };
        let b = h.bytes().unwrap();
        assert_eq!(Hello::read(&b).unwrap(), h);
        assert!((0..b.len()).all(|n| Hello::read(&b[..n]).is_err()));
        let ids = [NcclId([1; 128]), NcclId([2; 128])];
        let l = Load { ids, counts: vec![2, 1], ctx: 4096, chunk: 256, part: 0, graph: true, twelve: true, coded: false, exact: false, wide: None };
        let b = l.bytes().unwrap();
        let got = Load::read(&b).unwrap();
        assert_eq!((got.bytes().unwrap(), got.counts, got.ids[1].0), (b.clone(), vec![2, 1], [2; 128]));
        assert!((0..b.len()).all(|n| Load::read(&b[..n]).is_err()));
        // (and the experts' copies and counts, of layers of different sizes)
        let wide = Some(Ask { copies: 3, counts: [(4, vec![9, 0, 65535]), (7, vec![1; 60])].into(), keep: None });
        let b = Load { wide, ..l.clone() }.bytes().unwrap();
        let got = Load::read(&b).unwrap().wide.unwrap();
        assert_eq!((got.copies, got.counts[&4].clone(), got.counts[&7].len()), (3, vec![9, 0, 65535], 60));
        assert!((0..b.len()).all(|n| Load::read(&b[..n]).is_err()));
        let far = Some(Ask { copies: EXPERTS + 1, ..Ask::default() });
        assert!(Load::read(&Load { wide: far, ..l.clone() }.bytes().unwrap()).is_err());
        assert!(Load::read(&Load { counts: vec![2], ..l.clone() }.bytes().unwrap()).is_err());
        assert!(Load::read(&Load { counts: vec![2, 0], ..l }.bytes().unwrap()).is_err());
    }
}
