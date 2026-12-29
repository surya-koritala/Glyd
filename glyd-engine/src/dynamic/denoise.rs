//! A text diffusion model's passes (`ModelDesc::blocks`): whole blocks of one sequence, each row reading every key up to the end of its own block, those after it in the
//! block too.
//!
//! The pass is a prompt chunk's in all but the bound of its rows' keys: the chunk's keys and values are written at their places first, then the attention's kernel of a
//! warp a head reads each row's keys up to its last one (`Dyn::both`), which here is the last position of the row's block. The rows of a pass that is read go through the
//! head as a scored prompt's do (`Dyn::score_rows`). A pass moves the sequence on only where it is told to (`Dyn::keep_blocks`): a block that is run again writes the same
//! places.

use super::Dyn;
use crate::denoise::{Read, Rows, LIKELIEST};
use crate::ffi::{err, Result};
use crate::runtime::kinds::BlockSteps;

/// The last key each of the `n` rows from position `start` on reads, in blocks of `size`: the end of its own block.
pub(super) fn last_keys(size: usize, start: usize, n: usize) -> Vec<i32> {
    (start..start + n).map(|p| ((p / size + 1) * size - 1) as i32).collect()
}

/// Whether `n` tokens at `start` are whole blocks of `size` from the sequence's first token on.
pub(super) fn whole_blocks(size: usize, start: usize, n: usize) -> bool {
    n > 0 && start.is_multiple_of(size) && n.is_multiple_of(size)
}

/// What runs a token at a time says of a text diffusion model.
pub(super) const WHOLE_ALONE: &str = "a text diffusion model's passes are of whole blocks, and this one is not";

impl Dyn {
    /// The model's blocks, where it writes in them.
    pub(super) fn blocks_of(&self) -> Option<BlockSteps> {
        self.big.d.blocks
    }

    /// `ModelStep::block_pass`.
    pub(super) fn pass_blocks(&mut self, slot: usize, start: usize, tokens: &[u32], read: Read) -> Result<Rows> {
        let Some(b) = self.blocks_of() else { return err("this model does not write in blocks") };
        let (n, vocab) = (tokens.len(), self.big.d.vocab);
        self.settle_slot(slot)?;
        self.select(slot)?;
        if !whole_blocks(b.size, start, n) || n > self.one || start != self.n || start + n > self.ctx {
            return err(format!(
                "a pass of {n} tokens at {start} of a sequence that holds {}: whole blocks of {} go on from it, a pass has {} and the cache {}",
                self.n, b.size, self.one, self.ctx
            ));
        }
        if read != Read::Nothing && self.score.is_none() {
            // (a server's was made as it was made ready; a run's here, the plan counting it for both: `StepRoom::score`)
            self.score_room()?;
        }
        self.host_before(&[(slot, start, n)])?;
        self.host_aside();
        let pos: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
        self.dev.sync()?;
        self.pos.write(0, &pos)?;
        self.rope_write(&pos.iter().map(|&p| (slot, p as i64)).collect::<Vec<_>>())?;
        let last = match self.ends.take() {
            Some(b) => b,
            None => crate::dev::Buf::new(4 * self.chunk)?,
        };
        let run = (|| -> Result<Rows> {
            last.write(0, &last_keys(b.size, start, n))?;
            self.start.set(start);
            // SAFETY: live buffers of the engine, sized for a chunk; `last` holds a position for each of the pass's rows, each within the sequence's room
            // (the pass is of whole blocks that end within it).
            unsafe {
                self.embed(tokens)?;
                self.dec.set(0);
                self.both.set(true);
                let r = self.forward(&self.big, n, (self.pos.ptr, last.ptr), 0);
                self.both.set(false);
                self.dec.set(usize::MAX);
                r?;
            }
            if read == Read::Nothing {
                self.dev.sync()?;
                return Ok(Rows::Nothing);
            }
            // (the token after a row is not asked for: the first of the vocabulary stands in)
            let words = read == Read::Whole;
            let next = vec![0u32; n];
            let mut ask = super::score::Ask {
                next: &next,
                k: if words { 1 } else { LIKELIEST.min(vocab) },
                words,
                lps: Vec::with_capacity(n),
                rows: Vec::new(),
                head: Default::default(),
            };
            // SAFETY: right after the pass, whose rows' last residual is on the GPU.
            unsafe { self.score_rows(n, false, &mut ask)? };
            Ok(match words {
                true => Rows::Whole(ask.rows),
                false => Rows::Likeliest(ask.lps.into_iter().map(|l| l.top).collect()),
            })
        })();
        self.ends = Some(last);
        let out = run?;
        self.host_window()?;
        self.end_expert_step()?;
        self.prof_pass(0, n)?;
        Ok(out)
    }

    /// `ModelStep::block_keep`: the `n` tokens the last pass of sequence `slot` ran at `start` are the sequence's.
    pub(super) fn keep_blocks(&mut self, slot: usize, start: usize, n: usize) -> Result<()> {
        let Some(b) = self.blocks_of() else { return err("this model does not write in blocks") };
        self.select(slot)?;
        if self.n != start || !whole_blocks(b.size, start, n) || start + n > self.ctx {
            return err(format!("{n} tokens kept at {start} of a sequence that holds {}, in blocks of {}", self.n, b.size));
        }
        self.n += n;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each row's keys end where its block does, in a pass of one block or of several, wherever it begins.
    #[test]
    fn a_rows_keys_end_with_its_block() {
        assert_eq!(last_keys(4, 0, 8), [3, 3, 3, 3, 7, 7, 7, 7]);
        assert_eq!(last_keys(4, 12, 4), [15; 4]);
        assert_eq!(last_keys(32, 64, 32), [95; 32]);
        for (start, n, ok) in [(0, 8, true), (8, 4, true), (2, 4, false), (4, 6, false), (4, 0, false)] {
            assert_eq!(whole_blocks(4, start, n), ok, "{n} at {start}");
        }
    }
}
