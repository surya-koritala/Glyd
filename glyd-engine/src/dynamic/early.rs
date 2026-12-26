//! What `earlycheck` (src/logits/early.rs) asks of an engine: its graphs made anew, its launches watched, and every bit of the logits its last pass left.

use super::{Dyn, LogitRows};
use crate::early::{Kind, Plant};
use crate::ffi::{err, Result};

/// A number of all the bits of `words`, on from `h`.
pub(crate) fn told(h: u64, words: impl Iterator<Item = u32>) -> u64 {
    words.fold(h, |h, w| (h ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29))
}

/// Where `told` begins.
pub(crate) const TOLD: u64 = 0xcbf2_9ce4_8422_2325;

impl Dyn {
    /// The graphs of every pass let go: with `on` captured again, each as before the first request, with the launches as they are begun from here on; without, every pass runs without one. No sequence holds a token.
    pub(crate) fn graphs_anew(&mut self, on: bool) -> Result<()> {
        self.dev.sync()?;
        self.rgraphs.clear();
        self.pieces.clear();
        self.graphs_off.set(!on);
        if !on {
            return Ok(());
        }
        if self.graph.take().is_some() {
            self.capture_graph()?;
        }
        self.capture_rows()?;
        self.capture_pieces()
    }

    /// `f`, whose launches on the engine's stream are watched (`early::watch`).
    pub(crate) fn watched<R>(&mut self, plant: Option<Plant>, f: impl FnOnce(&mut Dyn) -> Result<R>) -> Result<(R, Vec<Kind>)> {
        let stream = self.dev.stream;
        crate::early::watch(stream, plant, || f(self))
    }

    /// The second stream for launches beside others, where this engine has one.
    pub(crate) fn beside(&self) -> Option<&crate::aside::Aside> {
        self.aside.as_ref()
    }

    /// How the rows of an indexer's attention are prepared from here on; None: no such attention here.
    pub(crate) fn prepare_by(&self, what: crate::kern::picks::Prepared) -> Option<()> {
        self.kqx.as_ref().map(|k| k.picks.prepare_by(what))
    }

    /// A number of all the bits of each of the first `n` rows of the last pass's logits.
    pub(crate) fn logits_told(&self, n: usize) -> Result<Vec<u64>> {
        rows_told(&self.big.logits, self.big.d.vocab, n)
    }

    /// The same of the draft head's last pass (those of its rows that its logits have room for).
    pub(crate) fn head_told(&self, n: usize) -> Result<Vec<u64>> {
        let Some(dr) = &self.draft else { return err("an engine with no draft head") };
        rows_told(&dr.p.logits, dr.p.d.vocab, n.min(dr.p.logits.rows()))
    }
}

fn rows_told(logits: &LogitRows, vocab: usize, n: usize) -> Result<Vec<u64>> {
    let mut all = vec![0f32; n * vocab];
    logits.read(0, &mut all)?;
    Ok(all.chunks(vocab).map(|row| told(TOLD, row.iter().map(|v| v.to_bits()))).collect())
}
