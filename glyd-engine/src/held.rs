//! What this process's GPUs hold of a model's weight files, byte for byte (#450, `serve --share-weights`): a pack is copied to the GPU as its file has it, so
//! the file's bytes can be read back from there for another machine that loads the same model (src/share.rs), and not from a disk.
//!
//! Each buffer made of a file's bytes is noted when it is uploaded (`note`), and forgotten as it is freed (`gone`). A range of a file is then read from the
//! buffers that hold it (`read`), and what no buffer holds (a header, a small tensor, a layer on another machine) is the caller's to read from elsewhere.
//! Nothing is noted unless weights are shared (`keep`), and what is noted is only read, by a stream of its own beside the engine's.

use crate::dev::Buf;
use crate::ffi::Result;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Bytes of a weight file that a buffer has as the file does: the file, where they start in it, how many, and where they start in the buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub file: Arc<Path>,
    pub at: u64,
    pub n: u64,
    pub to: u64,
}

/// Where each of a pack's buffers came from (its data, and its layout's other two): nothing where it was packed here, from the release's own weights.
pub type Origin = [Vec<Part>; 3];

/// Bytes of a file on a GPU: how many, their address, and the context they are in.
#[derive(Clone, Copy, Debug)]
struct Span {
    n: u64,
    ptr: u64,
    ctx: usize,
}

/// Each file's spans, by where they start in it.
type Files = HashMap<PathBuf, BTreeMap<u64, Span>>;

static ON: AtomicBool = AtomicBool::new(false);
static HELD: RwLock<Option<Files>> = RwLock::new(None);
/// One copy off the GPU at a time, however many ask: it shares the bus with the model that runs.
static COPY: Mutex<()> = Mutex::new(());

/// From here on what is uploaded of a file is noted. Before the model loads.
pub fn keep() {
    ON.store(true, Ordering::SeqCst);
}

/// Whether it is noted.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// `parts`, each `by` bytes further into the buffer: a pack put after others.
pub fn moved(parts: &[Part], by: u64) -> impl Iterator<Item = Part> + '_ {
    parts.iter().map(move |p| Part { to: p.to + by, ..p.clone() })
}

/// `buf` holds `parts`, as their files have them.
pub fn note(buf: &Buf, parts: &[Part]) {
    if !on() || parts.is_empty() {
        return;
    }
    let mut all = HELD.write().unwrap_or_else(|e| e.into_inner());
    let files = all.get_or_insert_default();
    for p in parts.iter().filter(|p| p.n > 0 && p.to + p.n <= buf.bytes as u64) {
        files.entry(p.file.to_path_buf()).or_default().insert(p.at, Span { n: p.n, ptr: buf.ptr + p.to, ctx: buf.context() });
    }
}

/// The bytes `a .. a + n` of context `ctx` are about to be freed: once this returns no one reads them.
pub fn gone(ctx: usize, a: u64, n: u64) {
    if !on() {
        return;
    }
    if let Some(files) = HELD.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        files.values_mut().for_each(|s| s.retain(|_, x| x.ctx != ctx || x.ptr < a || x.ptr >= a + n));
    }
}

/// The bytes of files on the GPUs now.
pub fn bytes() -> u64 {
    HELD.read().unwrap_or_else(|e| e.into_inner()).iter().flat_map(|f| f.values()).flat_map(|s| s.values()).map(|s| s.n).sum()
}

/// A range of a file and the spans it meets: what of it each span has (its address, its context, where in the range, how many bytes), and the rest.
fn meet(spans: &BTreeMap<u64, Span>, a: u64, n: u64) -> (Vec<(u64, usize, u64, u64)>, Vec<(u64, u64)>) {
    let (mut have, mut rest, mut at, end) = (Vec::new(), Vec::new(), a, a + n);
    let first = spans.range(..=a).next_back().map_or(a, |(s, _)| *s);
    for (&s, x) in spans.range(first..end) {
        let (from, to) = (s.max(at), (s + x.n).min(end));
        if from >= to {
            continue;
        }
        rest.extend((from > at).then_some((at, from - at)));
        have.push((x.ptr + (from - s), x.ctx, from - a, to - from));
        at = to;
    }
    rest.extend((end > at).then_some((at, end - at)));
    (have, rest)
}

/// Bytes `a .. a + out.len()` of `file` that a GPU holds, copied into their places in `out`; the ranges of the file that none does, for the caller.
pub fn read(file: &Path, a: u64, out: &mut [u8]) -> Result<Vec<(u64, u64)>> {
    // (held to the end of the copies: a buffer is freed after them, `gone`)
    let all = HELD.read().unwrap_or_else(|e| e.into_inner());
    let Some(spans) = all.as_ref().and_then(|f| f.get(file)) else { return Ok(vec![(a, out.len() as u64)]) };
    let (have, rest) = meet(spans, a, out.len() as u64);
    let _one = COPY.lock().unwrap_or_else(|e| e.into_inner());
    for (ptr, ctx, at, n) in have {
        // SAFETY: the span is n bytes or more of a live buffer of the context (`note`), which is not freed while `all` is held (`gone`).
        unsafe { crate::dev::read_beside(ctx, ptr, &mut out[at as usize..(at + n) as usize])? };
    }
    Ok(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range is met span by span, in order, with what no span has between them; a span that starts before the range or ends past it gives its part.
    #[test]
    fn a_range_of_a_file_is_what_the_gpu_has_and_the_rest() {
        let spans: BTreeMap<u64, Span> =
            [(100, 50, 1000), (150, 10, 5000), (200, 100, 9000)].map(|(at, n, ptr)| (at, Span { n, ptr, ctx: 7 })).into_iter().collect();
        assert_eq!(meet(&spans, 0, 50), (vec![], vec![(0, 50)]));
        assert_eq!(meet(&spans, 90, 80), (vec![(1000, 7, 10, 50), (5000, 7, 60, 10)], vec![(90, 10), (160, 10)]));
        assert_eq!(meet(&spans, 120, 10), (vec![(1020, 7, 0, 10)], vec![]));
        assert_eq!(meet(&spans, 250, 100), (vec![(9050, 7, 0, 50)], vec![(300, 50)]));
        assert_eq!(meet(&spans, 160, 40), (vec![], vec![(160, 40)]));
        // every byte of any range is in one of the two, once
        for (a, n) in (0..320).flat_map(|a| [1, 7, 60, 400].map(|n| (a, n))) {
            let (have, rest) = meet(&spans, a, n);
            let mut all: Vec<(u64, u64)> = have.iter().map(|h| (a + h.2, h.3)).chain(rest).collect();
            all.sort_unstable();
            assert_eq!(all.iter().fold(a, |at, x| if x.0 == at { at + x.1 } else { u64::MAX / 2 }), a + n, "{a} + {n}");
        }
    }

    /// A pack's parts put after another's in one buffer.
    #[test]
    fn parts_move_with_their_pack() {
        let p = Part { file: Path::new("x").into(), at: 8, n: 4, to: 2 };
        assert_eq!(moved(std::slice::from_ref(&p), 100).collect::<Vec<_>>(), [Part { to: 102, ..p }]);
    }
}
