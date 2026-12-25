//! The attention of each row over the tokens an indexer picked for it, heads of 256 with an in-query gate, every family's whose indexer gives a row a list (src/dynamic/picked.rs). Which kernel a call takes
//! is chosen here by the heads to a key-value head, by whether the picks are read in parts, and by the GPU; `Form` says why a call does not take the tensor cores' form.

use crate::dev::Dev;
use crate::ffi::{err, Result, Stream};
use crate::launch;

/// A head's values: the kernels' one width.
const D: usize = 256;
/// The most query heads to a key-value head of the form on the tensor cores (kernels/picks.cu `attn_picks`).
const MOST: usize = 16;
/// Keys a tile of `qx_attn_sel` and its padded row (kernels/qwen4x.cu).
const QX_KB: usize = 32;
const QX_KS: usize = 129;

/// The kernel of a call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Form {
    /// The tensor cores' (kernels/picks.cu `attn_picks`).
    Tiles,
    /// A warp a query head (kernels/qwen4x.cu `qx_attn_sel`), and why.
    Warps(&'static str),
}

impl Form {
    /// By the shape alone and never by how many rows a call has: a prompt cut in other pieces has the same kernel for the same row. (`cores`: the GPU has tensor cores for bf16.)
    pub(crate) fn of(nq: usize, nk: usize, splits: usize, cores: bool) -> Form {
        match nq / nk {
            _ if splits > 1 => Form::Warps("a row that decodes has its picks read in parts beside each other, which their merge puts together"),
            _ if !cores => Form::Warps("this GPU has no tensor cores for bf16: their instructions would be done one product at a time"),
            0..=MOST => Form::Tiles,
            _ => Form::Warps("more than 16 query heads to a key-value head"),
        }
    }
}

/// A call: `rows` rows of queries at `q` (rows `qs` values apart, head h at h 256), the rows its gates are in (`gate`, `gs` apart, head h's 256 gates at h 512 + 256), the cache (`kc`, `vc`), the block table it is
/// read through (0: none) and the entries from one row's table to the next's (0: one table for every row), each row's picks at `sel` (`tmax` apart) and their number at `cnt`, and the output at `out` (`os` apart).
/// With `splits` over 1 the picks are read in that many parts, which wait at `part`.
pub(crate) struct Ask {
    pub q: u64,
    pub qs: usize,
    pub gate: u64,
    pub gs: usize,
    pub kc: u64,
    pub vc: u64,
    pub tab: u64,
    pub ts: usize,
    pub sel: u64,
    pub cnt: u64,
    pub tmax: usize,
    pub out: u64,
    pub os: usize,
    pub nq: usize,
    pub nk: usize,
    pub part: u64,
    pub splits: usize,
    pub rows: usize,
}

pub(crate) struct Picks {
    tiles: crate::kt::attn_picks,
    warps: crate::kt::qx_attn_sel,
    /// (the gated merge of an attention's parts: the attention kind's, src/dynamic/attn.rs)
    merge: crate::kt::attn_merge,
    cores: bool,
}

impl Picks {
    pub(crate) fn load(dev: &Dev) -> Result<Picks> {
        Ok(Picks { tiles: dev.typed()?, warps: dev.typed()?, merge: dev.typed()?, cores: !crate::vendor::amd() && dev.cc.0 >= 8 })
    }

    /// The form this GPU's calls of a shape take.
    pub(crate) fn form(&self, nq: usize, nk: usize, splits: usize) -> Form {
        Form::of(nq, nk, splits, self.cores)
    }

    /// out [rows, nq, 256] of `a`.
    ///
    /// # Safety
    /// Live device buffers of the sizes `a` gives, on the engine's stream; the queries, the gates, the cache and the output on 16 bytes; a table names a block for every position picked.
    pub(crate) unsafe fn run(&self, s: Stream, a: &Ask) -> Result<()> {
        self.run_as(s, a, self.form(a.nq, a.nk, a.splits))
    }

    /// `run` in the form given.
    ///
    /// # Safety
    /// As `run`.
    pub(crate) unsafe fn run_as(&self, s: Stream, a: &Ask, form: Form) -> Result<()> {
        if a.nk == 0 || a.nq == 0 || a.nq % a.nk != 0 || a.splits == 0 {
            return err(format!("an attention over an indexer's picks of {} heads over {} in {} parts", a.nq, a.nk, a.splits));
        }
        let per = a.nq / a.nk;
        let sl2 = (1.0f64 / (D as f64).sqrt() * std::f64::consts::LOG2_E) as f32;
        match form {
            Form::Tiles => {
                launch!(self.tiles, [(a.rows * a.nk * a.splits) as u32, 1, 1], [128, 1, 1], smem per as u32 * 2 * D as u32, s; a.q, a.qs as i32, a.gate, a.gs as i32, a.kc, a.vc, a.tab, a.ts as i64,
                    a.sel, a.cnt, a.tmax as i32, a.out, a.os as i32, a.rows as i32, a.nq as i32, a.nk as i32, sl2, a.part, a.splits as i32)?;
            }
            Form::Warps(_) => {
                let smem = (QX_KB * (QX_KS + D / 2) + D / 2 * per) * 4;
                launch!(self.warps, [a.rows as u32, a.nk as u32, a.splits as u32], [32 * per as u32, 1, 1], smem smem as u32, s; a.q, a.qs as i32, a.gate, a.gs as i32, a.kc, a.vc, a.tab,
                    a.ts as i64, a.sel, a.cnt, a.tmax as i32, a.out, a.os as i32, a.nq as i32, a.nk as i32, sl2, a.part, a.splits as i32)?;
            }
        }
        if a.splits > 1 {
            let m = crate::dynamic::attn::AttnArgs {
                part: a.part,
                S: a.splits as i32,
                d: D as i32,
                nq: a.nq as i32,
                out: a.out,
                os: a.os as i32,
                gate: a.gate + 2 * D as u64,
                gs: a.gs as i32,
                g_step: 2 * D as i32,
                ..Default::default()
            };
            launch!(self.merge, [a.rows as u32, a.nq as u32, 1], [D as u32, 1, 1], s; m)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tensor cores' form is every shape's of up to 16 heads to a key-value head whose picks are read whole; what does not take it says why.
    #[test]
    fn a_prompts_picks_go_to_the_tensor_cores_by_shape_and_what_does_not_says_why() {
        for (nq, nk) in [(16, 2), (24, 2), (8, 8), (36, 4), (32, 2)] {
            assert_eq!(Form::of(nq, nk, 1, true), Form::Tiles, "{nq} heads over {nk}");
        }
        let why = |f: Form| match f {
            Form::Warps(why) => why,
            f => panic!("{f:?}"),
        };
        assert!(why(Form::of(34, 2, 1, true)).contains("more than 16"));
        assert!(why(Form::of(16, 2, 16, true)).contains("in parts"));
        assert!(why(Form::of(16, 2, 1, false)).contains("no tensor cores"));
    }
}
