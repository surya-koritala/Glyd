//! The logits a head leaves, rows of the vocabulary's entries on the GPU. What an entry is, and so the bytes of rows and the place of each, is known here alone: a buffer made for entries of another
//! size is written past its end, and nothing says so.

use super::*;

/// An entry of a head's logits.
pub(crate) type Logit = f32;

/// Room for rows of a head's logits (`Part::logits`). An address into it is asked for with the rows meant (`at`): one past the room is an error, not a place in another buffer.
pub(crate) struct LogitRows {
    buf: Buf,
    vocab: usize,
}

impl LogitRows {
    /// The bytes of `rows` rows of `vocab` entries.
    pub(crate) const fn bytes_of(vocab: usize, rows: usize) -> usize {
        vocab * rows * std::mem::size_of::<Logit>()
    }

    /// Where rows `row` to `row` + `n` of `vocab` entries begin in room of `bytes`; an error where they end past it.
    fn place(bytes: usize, vocab: usize, row: usize, n: usize) -> Result<usize> {
        if LogitRows::bytes_of(vocab, row + n) > bytes {
            let room = bytes / LogitRows::bytes_of(vocab.max(1), 1);
            return err(format!("rows {row} to {} of a head's logits, which have room for {room}", row + n));
        }
        Ok(LogitRows::bytes_of(vocab, row))
    }

    pub(crate) fn new(vocab: usize, rows: usize) -> Result<LogitRows> {
        Ok(LogitRows { buf: Buf::new(LogitRows::bytes_of(vocab, rows))?, vocab })
    }

    #[cfg(feature = "dev")]
    pub(crate) fn bytes(&self) -> usize {
        self.buf.bytes
    }

    /// The rows it has room for.
    pub(crate) fn rows(&self) -> usize {
        self.buf.bytes / LogitRows::bytes_of(self.vocab.max(1), 1)
    }

    /// The device address of row `row`, for work on that row and the `n` - 1 after it.
    pub(crate) fn at(&self, row: usize, n: usize) -> Result<u64> {
        Ok(self.buf.ptr + LogitRows::place(self.buf.bytes, self.vocab, row, n)? as u64)
    }

    /// The rows from `row` on, as many as `out` holds, once the stream has made them.
    pub(crate) fn read(&self, row: usize, out: &mut [Logit]) -> Result<()> {
        let at = LogitRows::place(self.buf.bytes, self.vocab, row, out.len().div_ceil(self.vocab.max(1)))?;
        self.buf.read(at, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head asked for more rows than its logits have room for is an error, at whatever row it begins: four users' rows in room for two, and in the room 16-bit entries would take.
    #[test]
    fn a_heads_rows_past_the_room_of_its_logits_are_an_error() {
        let (vocab, four) = (4096, LogitRows::bytes_of(4096, 4));
        assert_eq!(four, 4 * 4096 * 4);
        assert_eq!(LogitRows::place(four, vocab, 0, 4).unwrap(), 0);
        assert_eq!(LogitRows::place(four, vocab, 3, 1).unwrap(), 3 * 4 * 4096);
        for (bytes, row, n) in [(LogitRows::bytes_of(vocab, 2), 0, 4), (vocab * 4 * 2, 0, 4), (four, 1, 4), (four, 4, 1), (four - 1, 0, 4), (0, 0, 1)] {
            let said = LogitRows::place(bytes, vocab, row, n).unwrap_err().to_string();
            assert!(said.contains(&format!("rows {row} to {} of a head's logits, which have room for {}", row + n, bytes / (4 * vocab))), "{said}");
        }
    }
}
