//! The mix of a pass of more than `ROWS_MOST` rows (kernels/mix_many.cu): the up product, the gates and the mean by the same tile as a step's few rows, in blocks of 64 rows, so that the gates (a row's streams once more) are
//! never in memory; and the inject product in the same launch, from the same words of the streams.
//!
//! The down product stays the engine's own for so many rows, but for a pass whose rows by parts still leave each block a processor to itself (`MixParts::down_in_parts`): there it is made by parts, and the inject product with it,
//! as in a pass of fewer rows.

use super::*;

/// The rows a block takes (kernels/mix_parts.cu, `MIX_ROWS`).
const TILE: usize = ROWS[2];

/// Whether a pass of more than `ROWS_MOST` rows has its mixes so on a GPU of the code `code` (`fold::gpu_code`) with `sms` processors: a whole Hopper GPU. Another class, or one with fewer processors, belongs here once these take
/// less time there than the launches they replace (`mixcheck`) and a model's replies were read with them.
pub(crate) fn many_on(code: i64, sms: i64) -> bool {
    crate::fold::whole_hopper(code, sms)
}

/// The kernels, by `LAYOUTS`.
pub(super) struct Many {
    up: [By<crate::kt::mix_up_injectl4>; 4],
    on: bool,
}

impl Many {
    /// On where `many_on` says so. In a development build GLYD_ENGINE_MIX_MANY=0 has them nowhere, =any on every GPU whose mixes of few rows run by parts (`most_rows`).
    pub(super) fn load(dev: &Dev) -> Result<Many> {
        let on = match crate::tune!("GLYD_ENGINE_MIX_MANY").as_deref() {
            Some("0") => false,
            Some("any") => true,
            _ => many_on(crate::fold::gpu_code(dev.cc_pair(), &dev.name), dev.sms.into()),
        };
        let up = [
            dev.by_args::<crate::kt::mix_up_injectl4>()?,
            dev.by_args::<crate::kt::mix_up_injectl5>()?,
            dev.by_args::<crate::kt::mix_up_injectl6>()?,
            dev.by_args::<crate::kt::mix_up_injectl4h>()?,
        ];
        Ok(Many { up, on })
    }
}

/// The room a mix of many rows borrows for its launches: the slot of the gates, which these never write ([n, streams d] in bf16), the workspace of the engine's products, and their counts, zero before and after.
#[derive(Clone, Copy)]
pub(crate) struct Room<'a> {
    pub gates: u64,
    pub ws: &'a Buf,
    pub done: &'a Buf,
}

/// The bytes of the blocks' parts of the inject product of `n` rows: four sums a row and block, whole tiles of rows.
fn inject_bytes(n: usize, d: usize) -> usize {
    n.next_multiple_of(TILE) * (d / VALUES) * 4 * 4
}

impl MixParts {
    /// Whether a mix of `n` rows is one of these kernels', of few rows or of many.
    pub(crate) fn has(&self, n: usize) -> bool {
        n <= self.most || (self.many.on && n > ROWS_MOST)
    }

    /// Whether the down product of `n` rows, more than `ROWS_MOST`, is cut into parts of its columns too: while each of its blocks has a processor to itself and the workspace holds the parts' sums. With more of them the blocks
    /// run in rounds, and the engine's own product shares its columns out as well.
    pub(super) fn down_in_parts(&self, m: &Mats, n: usize, ws: &Buf) -> bool {
        let (k, r) = (m.streams * m.d, m.down.rows as usize);
        blocks_down(n, k, r, m.inject != 0) <= self.processors && room(n, k, r).0 <= ws.bytes
    }

    /// The mix of `n` rows, more than `ROWS_MOST`: what `run` writes. `down`: the engine's own down product with its activation, into `rows.mid`, for a pass whose is not made by parts.
    ///
    /// # Safety
    /// As `run`; `room`'s buffers are the engine's own of those sizes, which no other launch of the stream reads meanwhile.
    pub(crate) unsafe fn run_many(&self, s: Stream, m: &Mats, rows: Rows, n: usize, room: Room, down: impl FnOnce() -> Result<()>) -> Result<()> {
        self.many_by(self.down_in_parts(m, n, room.ws), s, m, rows, n, room, down)
    }

    /// `run_many`, the down product by parts or the engine's.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn many_by(&self, parts: bool, s: Stream, m: &Mats, w: Rows, n: usize, room: Room, down: impl FnOnce() -> Result<()>) -> Result<()> {
        if parts {
            self.down(true, s, m, w, n, (room.ws, room.done))?;
        } else {
            down()?;
        }
        // (the weights are made: by the down product's launch, or none are wanted)
        if parts || m.inject == 0 {
            return self.up(s, m, w, n);
        }
        let (Some((l, base)), Words::Tiered { blocks, .. }) = (layout(m.up), m.up.words) else {
            return err("a mix of many rows of a layout its kernels do not read");
        };
        let tiles = n.div_ceil(TILE);
        if w.mid % 16 != 0 || room.done.bytes < tiles * 4 || inject_bytes(n, m.d) > n * m.streams * m.d * 2 {
            return err(format!("a mix of {n} rows: too few for its launch, more tiles than there are counts, or rows off 16 bytes"));
        }
        launch!(
            self.many.up[l], [(m.d / VALUES) as u32, tiles as u32, 1], [256, 1, 1], s;
            m.up.data, blocks, m.inject, w.mid, w.x, w.h, w.inj, room.gates, room.done.ptr, m.d as i32, m.up.cols as i32, m.streams as i32, n as i32, base
        )
    }
}

/// The blocks of the down product of `n` rows by parts, tiles of the most rows.
fn blocks_down(n: usize, k: usize, r: usize, inject: bool) -> usize {
    k.div_ceil(PART) * (r / 64 + usize::from(inject)) * n.div_ceil(TILE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gates' slot holds the inject product's parts at every number of rows this launch takes, of one stream too.
    #[test]
    fn the_gates_room_holds_the_parts() {
        for n in ROWS_MOST + 1..=4 * ROWS_MOST {
            for d in [512, 2048, 4096] {
                assert!(inject_bytes(n, d) <= n * d * 2, "{n} rows of {d}");
            }
        }
        assert_eq!(inject_bytes(65, 2048), 128 * 64 * 16);
    }

    /// The down product by parts for as many rows as leave a block a processor: by the matrix and the processors, and never by what the rows are.
    #[test]
    fn a_down_product_is_cut_by_parts_while_each_block_has_a_processor() {
        // (four streams of 2,048 at rank 256, on 132 processors: 13 parts of 5 groups)
        assert_eq!([65, 128, 129].map(|n| blocks_down(n, 8192, 256, true)), [130, 130, 195]);
        // (four of 2,560 at rank 320: 16 parts of 6 groups, and 5 without the inject product)
        assert_eq!([64, 65].map(|n| blocks_down(n, 10240, 320, true)), [96, 192]);
        assert_eq!(blocks_down(64, 10240, 320, false), 80);
    }
}
