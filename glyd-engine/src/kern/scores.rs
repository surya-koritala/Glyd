//! An indexer's scores in fp32 (kernels/mla.cu `idx_score`): each row's queries against the keys of the complete pools at or before its position. How a pass is cut into blocks is
//! chosen here by its shape alone, and no choice changes a bit of a score. And the room of the pick after them (`idx_pick`).

use crate::dev::Dev;
use crate::ffi::{err, Result, Stream};
use crate::launch;

/// Pools a warp takes at a time, a lane each (kernels/mla.cu `GM_IDX_POOLS`).
pub(crate) const POOLS: usize = 32;
/// Shared memory a block may take without asking the driver for more: any GPU's.
const SMEM: usize = 48 << 10;
/// Blocks a pass is cut into at least, where its rows are few and the context has the pools for them: more than any GPU here runs at once, so that one long row is spread over the GPU.
const BLOCKS: usize = 512;

/// The scores a call asks for: `rows` rows of `heads` queries of `dim` values, row i's queries at `q + i heads dim`, its head weights at `w + i wsr`, its position at `pos + i`.
pub(crate) struct Ask {
    pub q: u64,
    pub w: u64,
    /// Head weights from a row's to the next's; 0: one row of them for all.
    pub wsr: usize,
    pub w32: bool,
    pub keys: u64,
    /// Values from one key's row to the next's, and the key's row of pool p: p `pstep` + `poff`.
    pub stride: usize,
    pub pstep: usize,
    pub poff: usize,
    /// The block table the keys are read through (0: none), and the entries from one row's table to the next's (0: one table for every row).
    pub tab: u64,
    pub ts: usize,
    pub pos: u64,
    pub scores: u64,
    /// The pools the context could hold: a row of scores' length.
    pub emax: usize,
    pub rows: usize,
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub top_k: usize,
    pub scale: f32,
    pub wscale: f32,
}

/// How a call is cut: `rows` rows a block of `warps` warps, `blocks` blocks a group of rows, and a block's shared memory in bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cut {
    rows: usize,
    warps: usize,
    blocks: usize,
    smem: usize,
}

/// The blocks of each of `groups` groups of rows, which take the group's pools in turn: BLOCKS in all at least, and none that the context's pools (`turns` of them, each what a block takes at a time) could not give work.
pub(crate) fn blocks(groups: usize, turns: usize) -> usize {
    BLOCKS.div_ceil(groups.max(1)).min(turns.max(1))
}

impl Cut {
    /// The rows that share a block are of one table (`shared`), as many as its shared memory holds beside a tile of keys: the more rows, the fewer times a key is read. A row by itself takes more tiles a turn.
    fn of(shared: bool, n: usize, heads: usize, dim: usize, emax: usize) -> Option<Cut> {
        let most = if shared { n } else { 1 };
        let shapes = [8, 4, 2, 1].into_iter().filter(|&r| r <= most).flat_map(|r| [8, 4, 2, 1].into_iter().filter(move |w| w % r == 0).map(move |w| (r, w)));
        let smem = |r: usize, w: usize| (w / r * POOLS + r * heads) * (dim / 2 + 1) * 4;
        let (rows, warps) = shapes.into_iter().find(|&(r, w)| smem(r, w) <= SMEM)?;
        Some(Cut { rows, warps, blocks: blocks(n.div_ceil(rows), emax.div_ceil(warps / rows * POOLS)), smem: smem(rows, warps) })
    }
}

/// The dynamic shared memory a block of the pick (kernels/mla.cu `idx_pick`) is given for a row's keys of `emax` entries, and how many it holds: beside its histogram and its
/// scan, no more than any GPU gives a block without being asked. A row of more entries reads its keys from the scores each time it goes over them.
pub(crate) fn held_keys(emax: usize) -> (u32, i32) {
    let room = emax.min((SMEM - (2 << 10)) / 4);
    (4 * room as u32, room as i32)
}

/// The kernel for four heads at most and the one for more.
pub(crate) struct Scores {
    few: crate::kt::idx_score,
    wide: crate::kt::idx_score_wide,
}

impl Scores {
    pub fn load(dev: &Dev) -> Result<Scores> {
        Ok(Scores { few: dev.typed()?, wide: dev.typed()? })
    }

    /// scores [rows, emax] fp32 of `a`, the rows of no more than `top_k` complete pools left as they are.
    ///
    /// # Safety
    /// Live device buffers of the sizes `a` gives, on the engine's stream; the queries and the keys on 16 bytes.
    pub unsafe fn run(&self, s: Stream, a: &Ask) -> Result<()> {
        if a.dim == 0 || a.dim % 8 != 0 || a.stride % 8 != 0 {
            return err(format!("an indexer of keys of {} values in rows of {}: the engine takes multiples of 8", a.dim, a.stride));
        }
        let Some(c) = Cut::of(a.ts == 0, a.rows, a.heads, a.dim, a.emax) else {
            return err(format!("an indexer of {} heads of {} values: more than a block's shared memory holds", a.heads, a.dim));
        };
        let k = if a.heads <= 4 { self.few.sig() } else { self.wide.sig() };
        launch!(k, [c.blocks as u32, a.rows.div_ceil(c.rows) as u32, 1], [32 * c.warps as u32, 1, 1], smem c.smem as u32, s;
            a.q, (a.heads * a.dim) as i32, a.w, a.wsr as i32, a.w32 as i32, a.keys, a.stride as i32, a.pstep as i32, a.poff as i32, a.tab, a.ts as i64, a.pos, a.scores, a.emax as i32,
            a.rows as i32, c.rows as i32, a.heads as i32, a.dim as i32, a.ratio as i32, a.top_k as i32, a.scale, a.wscale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shape's cut fits a block, covers the context, and is one row a block where the rows read a table each.
    #[test]
    fn a_cut_fits_a_block_of_any_gpu_and_shares_only_one_tables_rows() {
        let mut seen = 0;
        for heads in [1, 4, 16, 32, 64] {
            for dim in [32, 64, 128, 256] {
                // (the one shape here whose queries fill a block's shared memory by themselves)
                if (heads, dim) == (64, 256) {
                    assert_eq!(Cut::of(true, 16, heads, dim, 513), None);
                    continue;
                }
                for n in [1, 3, 16, 48, 2048] {
                    for emax in [1, 513, 5001, 65_537] {
                        for shared in [false, true] {
                            let c = Cut::of(shared, n, heads, dim, emax).unwrap_or_else(|| panic!("no cut for {heads} heads of {dim}"));
                            assert!(c.smem <= SMEM && c.warps % c.rows == 0 && c.rows <= n && (shared || c.rows == 1), "{heads} x {dim}, {n} rows: {c:?}");
                            assert!(c.blocks >= 1 && (c.blocks - 1) * c.warps / c.rows * POOLS < emax, "a block past the context: {c:?} for {emax} pools");
                            seen += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(seen, (5 * 4 - 1) * 5 * 4 * 2);
        // Qwen 4 35B's prompt: eight rows share the keys, a block a group once the rows fill the GPU
        assert_eq!(Cut::of(true, 2048, 4, 128, 5001), Some(Cut { rows: 8, warps: 8, blocks: 2, smem: 16_640 }));
    }
}
