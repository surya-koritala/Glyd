//! Qwen3.5's kernels (kernels/qwen35.cu, delta.cu, held.cu) with typed launches: the gated delta rule, its convolution and gated norm, the zero-centered norms (`Kern35`), which the executor's
//! Qwen3.5 layout and Ibis run.

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Result, Stream};
use crate::kern::causal_conv::conv_runs;
use crate::kern::prompts::{Prompts, Run};
use crate::kern::{lists, RowKern, Rows};
use crate::launch;

/// Bytes of dynamic shared memory gdn_chunk takes (kernels/qwen35.cu).
const GDN_CHUNK_SMEM: u32 = (2 * 64 * 65 + 64 * 64 + 64 * 64 + 128 * 64 + 2 * 64) * 4;
/// Those of the two-pass delta rule (kernels/delta.cu): `gdn_prep`, `gdn_scan`.
const GDN_PREP_SMEM: u32 = 2 * 64 * 128 * 2 + (3 * 64 * 68 + 192) * 4;
const GDN_SCAN_SMEM: u32 = (2 * 64 * 128 + 3 * 64 * 64 + 2 * 128 * 32 + 4 * 64 * 32) * 2 + 64 * 4;
/// Those of their second forms: `gdn_prep_tri` holds one matrix less, `gdn_scan_ahead` a third buffer of a chunk's queries or keys and the decays of a second chunk.
const GDN_PREP_TRI_SMEM: u32 = 2 * 64 * 128 * 2 + (2 * 64 * 68 + 192) * 4;
const GDN_SCAN_AHEAD_SMEM: u32 = GDN_SCAN_SMEM + 64 * 128 * 2 + 64 * 4;
/// Tokens a chunk of the delta rule's chunked forms.
pub(crate) const GDN_CHUNK: usize = 64;

/// Whether a prompt's delta rule runs in two passes on a GPU of this code (`fold::gpu_code`) and so many processors: the classes both ways were measured on, where two passes were the
/// faster at every length from 65 to 2,048 tokens and at every count of heads tried (`kcheck35` prints both): an L4, an L40S and a GeForce card of the Ada
/// generation, and a whole Hopper GPU by an H100 PCIe. The other classes keep the one pass until they are measured: an L40, Ampere, Blackwell, a slice of a
/// Hopper GPU. The two ways differ in the last bits, so this is a table: two GPUs of one class answer alike. `exact`: every reply is to be the reply alone, whose
/// bits stay as they were: Hopper then keeps the one pass it always had.
pub fn two_passes(code: i64, sms: i32, exact: bool) -> bool {
    use crate::fold::{generation, ADA, GEFORCE, HOPPER, L4, L40S};
    generation(code) == HOPPER && sms >= 114 && !exact || [L4 + ADA, L40S + ADA, GEFORCE + ADA].contains(&code)
}

/// Which kernels make the two passes (kernels/delta.cu). Each form's outputs and states are the first one's, bit for bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Forms {
    /// `gdn_prep`, `gdn_scan`.
    First,
    /// `gdn_prep_tri`, which leaves out the products with zeros and has no sum wait for the one before it, then `gdn_scan`.
    Tri,
    /// `gdn_prep_tri`, then `gdn_scan_ahead`, whose loads of a chunk are asked for while the chunk before is worked on: where a block may have the shared memory of a third buffer.
    Ahead,
}

impl Forms {
    /// The forms on a GPU of this code and so many processors, whose blocks have `room` for the third buffer or not. A whole Hopper GPU's processor holds three blocks of the second preparation
    /// where it held two, and two of the second walk as before; the other classes keep the first forms until `kcheck35`'s times of all of them say otherwise there. In a development build
    /// GLYD_ENGINE_GDN_AHEAD=0 asks for the first forms anywhere, and 1 for the second ones on every GPU.
    fn of(asked: Option<&str>, code: i64, sms: i64, room: bool) -> Forms {
        match asked {
            Some("0") => Forms::First,
            Some("1") if !room => Forms::Tri,
            Some("1") => Forms::Ahead,
            _ if room && crate::fold::whole_hopper(code, sms) => Forms::Ahead,
            _ => Forms::First,
        }
    }
}

/// The two-pass delta rule's scratch, for a prompt's rows: a chunk and value head's T' (two bf16 parts) and M [64, 64] and its decays [64] fp32, then a chunk
/// and key head's normed keys and queries bf16 [64, 128].
pub struct GdnWs {
    buf: Buf,
    /// What it was made for: rows, key heads, value heads.
    of: (usize, usize, usize),
}

impl GdnWs {
    pub fn sized(nk: usize, nv: usize, rows: usize) -> Result<GdnWs> {
        debug_assert!(nk > 0 && nv >= nk, "{nv} value heads to {nk} key heads (`lower::delta_heads`)");
        Ok(GdnWs { buf: Buf::new(Self::room(nk, nv, rows).iter().sum())?, of: (rows, nk, nv) })
    }

    /// The bytes of its parts: T' (its two parts and M take as much each, three times this), the decays, the normed keys, the normed queries.
    fn room(nk: usize, nv: usize, rows: usize) -> [usize; 6] {
        let c = rows.div_ceil(GDN_CHUNK).max(1);
        let (mat, keys) = (c * nv * GDN_CHUNK * GDN_CHUNK * 2, c * nk * GDN_CHUNK * 128 * 2);
        [mat, mat, mat, c * nv * GDN_CHUNK * 4, keys, keys]
    }

    /// Whether a prompt's `rows` rows with these heads take the two passes: more than a chunk of them, and no more than there is room for.
    pub(crate) fn takes(&self, nk: usize, nv: usize, rows: usize) -> bool {
        rows > GDN_CHUNK && rows <= self.of.0 && nk <= self.of.1 && nv <= self.of.2 && !crate::dev::smem64()
    }

    /// The chunks it has room for.
    fn chunks(&self) -> usize {
        self.of.0.div_ceil(GDN_CHUNK).max(1)
    }

    /// Where its parts begin for a call of `rows` rows.
    fn parts(&self, nk: usize, nv: usize, rows: usize) -> [u64; 6] {
        let mut at = self.buf.ptr;
        Self::room(nk, nv, rows).map(|b| {
            let p = at;
            at += b as u64;
            p
        })
    }
}

/// The most rows a sequence holds beside its states, which a step runs again before its own (kernels/causal_conv.h `HELD`).
pub(crate) const HELD: usize = 8;

/// The most inputs a state of a sequence's last ones holds, where its rows are held (kernels/causal_conv.h `HELD_INPUTS`).
const HELD_INPUTS: usize = 32;

/// The bytes of a row's notes in the delta rule of `nk` key heads and `nv` value heads (kernels/held.cu `GdnHeld`).
pub(crate) fn noted_bytes(nk: usize, nv: usize) -> usize {
    4 * (nk * 128 + nv * 129)
}

/// The word that says what a step does with a sequence's held rows (kernels/causal_conv.h `HeldStates`): the `held` rows from the ring's row `first` on are run again, then the step's `rows`; the
/// states are written after `keep` of them all (0: not); the ring has `ring` rows.
pub(crate) fn held_word(first: usize, held: usize, rows: usize, keep: usize, ring: usize) -> u64 {
    debug_assert!(held <= HELD && held + rows <= ring && ring < 256 && first < ring && keep <= held + rows);
    // (in 64 bits whatever the computer's own word: the fit calculator is this crate on a 32-bit one)
    let at = |v: usize, bit: u32| (v as u64) << bit;
    first as u64 | at(held, 8) | at(rows, 16) | at(keep, 24) | at(ring, 32)
}

/// Qwen3.5's kernels with typed launches.
pub struct Kern35 {
    rows: RowKern,
    conv: crate::kt::conv_silu,
    conv_prompts: crate::kt::conv_silu_prompts,
    conv_rows: crate::kt::conv_silu_rows,
    rec: crate::kt::gdn_recurrent,
    rec_rows: crate::kt::gdn_recurrent_rows,
    conv_held: crate::kt::conv_silu_held,
    inputs_held: crate::kt::inputs_held_state,
    held_rows: crate::kt::gdn_held_rows,
    held_state: crate::kt::gdn_held_state,
    chunk: crate::kt::gdn_chunk,
    prep: crate::kt::gdn_prep,
    scan: crate::kt::gdn_scan,
    prep_tri: crate::kt::gdn_prep_tri,
    /// Where a block may have its shared memory.
    scan_ahead: Option<crate::kt::gdn_scan_ahead>,
    forms: Forms,
    gnorm: crate::kt::gated_norm,
    pub(crate) small: super::small_linear::SmallLinear,
}

impl Kern35 {
    pub fn load(dev: &Dev) -> Result<Kern35> {
        let chunk = dev.typed::<crate::kt::gdn_chunk>()?;
        let (prep, scan) = (dev.typed::<crate::kt::gdn_prep>()?, dev.typed::<crate::kt::gdn_scan>()?);
        let prep_tri = dev.typed::<crate::kt::gdn_prep_tri>()?;
        let mut scan_ahead = None;
        if !crate::dev::smem64() {
            chunk.allow_smem(GDN_CHUNK_SMEM)?;
            prep.allow_smem(GDN_PREP_SMEM)?;
            scan.allow_smem(GDN_SCAN_SMEM)?;
            prep_tri.allow_smem(GDN_PREP_TRI_SMEM)?;
            if dev.smem_optin()? >= GDN_SCAN_AHEAD_SMEM {
                let ahead = dev.typed::<crate::kt::gdn_scan_ahead>()?;
                ahead.allow_smem(GDN_SCAN_AHEAD_SMEM)?;
                scan_ahead = Some(ahead);
            }
        }
        let code = crate::fold::gpu_code(dev.cc_pair(), &dev.name);
        let forms = Forms::of(crate::tune!("GLYD_ENGINE_GDN_AHEAD").as_deref(), code, dev.sms.into(), scan_ahead.is_some());
        Ok(Kern35 {
            rows: RowKern::load(dev)?,
            conv: dev.typed()?,
            conv_prompts: dev.typed()?,
            conv_rows: dev.typed()?,
            rec: dev.typed()?,
            rec_rows: dev.typed()?,
            conv_held: dev.typed()?,
            inputs_held: dev.typed()?,
            held_rows: dev.typed()?,
            held_state: dev.typed()?,
            chunk,
            prep,
            scan,
            prep_tri,
            scan_ahead,
            forms,
            gnorm: dev.typed()?,
            small: super::small_linear::SmallLinear::load(dev)?,
        })
    }

    /// out [rows, k] = rmsnorm(x) * (1 + w).
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/qwen35.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm(&self, s: Stream, x: u64, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Result<()> {
        self.rows.run(s, &Rows::norm(lists::NORM_PLUS_ONE, (x, k), w, (out, k), rows, k, eps))
    }

    /// x += y, then out = rmsnorm(x) * (1 + w).
    ///
    /// # Safety
    /// As `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_add(&self, s: Stream, x: u64, y: u64, w: u64, out: u64, rows: u32, k: i32, eps: f32) -> Result<()> {
        self.rows.run(s, &Rows::add_norm(lists::ADD_NORM_PLUS_ONE, x, y, w, out, rows, k, eps))
    }

    /// The causal convolution and SiLU of n rows (the first c channels of rows xs apart), the state read and written.
    ///
    /// # Safety
    /// As `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(&self, s: Stream, x: u64, xs: i32, w: u64, st: u64, y: u64, n: i32, c: i32) -> Result<()> {
        let (runs, cut) = conv_runs(n, 4);
        launch!(self.conv, [(c as u32).div_ceil(256), runs, 1], [256, 1, 1], s; x, xs, w, st, y, n, c, cut)
    }

    /// `conv` of several prompts of a pass in one launch: `runs` says which of the pass's rows, those of x and of y, are each one's, and where its state is. Each prompt's outputs and state are `conv`'s on
    /// it alone.
    ///
    /// # Safety
    /// As `rmsnorm`; no two of `runs` have a row or a state in common.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_prompts(&self, s: Stream, x: u64, xs: i32, w: u64, y: u64, c: i32, runs: &[Run]) -> Result<()> {
        // (runs of as many rows as the longest prompt's are cut into: the bits are the same whatever the cut)
        let (_, cut) = conv_runs(runs.iter().map(|r| r.rows).max().unwrap_or(1) as i32, 4);
        for ps in Prompts::launches(runs, cut as usize, usize::MAX) {
            launch!(self.conv_prompts, [(c as u32).div_ceil(256), ps.places(), 1], [256, 1, 1], s; x, xs, w, y, c, cut, ps)?;
        }
        Ok(())
    }

    /// `conv` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, its output zeroed).
    ///
    /// # Safety
    /// As `rmsnorm`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_rows(&self, s: Stream, x: u64, xs: i32, w: u64, sts: u64, ss: i32, y: u64, rows: u32, c: i32) -> Result<()> {
        launch!(self.conv_rows, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, sts, ss, y, c)
    }

    /// The gated delta rule of `rows` sequences' rows, a token each (`delta`'s recurrence): row r's state at the address `sts` holds at entry r ss (0: a padding row, its
    /// output zeroed).
    ///
    /// # Safety
    /// As `conv_rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_rows(
        &self,
        s: Stream,
        xc: u64,
        c: i32,
        ba: u64,
        sba: i32,
        a_log: u64,
        dt_bias: u64,
        sts: u64,
        ss: i32,
        core: u64,
        rows: u32,
        nk: i32,
        nv: i32,
    ) -> Result<()> {
        launch!(self.rec_rows, [nv as u32, rows, 1], [128, 1, 1], s; xc, c, ba, sba, a_log, dt_bias, sts, ss, core, nk, nv)
    }

    /// `conv_rows` of sequences whose states are written now and then: `table` is the rows' table of states, rings and words, which state this is and of how many.
    ///
    /// # Safety
    /// As `rmsnorm`; the table holds `rows` rows of the layout of kernels/causal_conv.h `HeldStates`, their addresses 0 or a live state and a live ring of the rows their word says.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_held(&self, s: Stream, x: u64, xs: i32, w: u64, table: (u64, i32, i32), y: u64, rows: u32, c: i32) -> Result<()> {
        launch!(self.conv_held, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, table.0, table.1, table.2, y, c)
    }

    /// A state that is a sequence's last `h` inputs of `c` bf16 values (a causal convolution's; an n-gram's last ids, an int two of them), after the held rows `word` names: from the one at `st`
    /// and the ring at `notes`, written to `to`.
    ///
    /// # Safety
    /// As `rmsnorm`: two live states (or one) and a live ring of the rows the word says.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn inputs_held_state(&self, s: Stream, st: u64, notes: u64, word: u64, to: u64, c: usize, h: usize) -> Result<()> {
        if h > HELD_INPUTS {
            return err(format!("a state of the last {h} inputs: the kernel takes up to {HELD_INPUTS}"));
        }
        launch!(self.inputs_held, [(c as u32).div_ceil(256), 1, 1], [256, 1, 1], s; st, notes, word, to, c as i32, h as i32)
    }

    /// `delta_rows` of sequences whose states are written now and then, as `conv_held` of `conv_rows`: `x` the convolved rows and the entries from one to the next, `ba` the gates'.
    ///
    /// # Safety
    /// As `conv_held`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_held(
        &self,
        s: Stream,
        x: (u64, i32),
        ba: (u64, i32),
        a_log: u64,
        dt_bias: u64,
        table: (u64, i32, i32),
        core: u64,
        rows: u32,
        nk: i32,
        nv: i32,
    ) -> Result<()> {
        launch!(self.held_rows, [nv as u32, rows, 1], [128, 1, 1], s; x.0, x.1, ba.0, ba.1, a_log, dt_bias, table.0, table.1, table.2, core, nk, nv)
    }

    /// The delta rule's state after the held rows `word` names, as `inputs_held_state`.
    ///
    /// # Safety
    /// As `inputs_held_state`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_held_state(&self, s: Stream, st: u64, notes: u64, word: u64, to: u64, nk: i32, nv: i32) -> Result<()> {
        launch!(self.held_state, [nv as u32, 1, 1], [128, 1, 1], s; st, notes, word, to, nk, nv)
    }

    /// The gated delta rule over n tokens: one after another, or in chunks of 64 (`chunked`; one after another too where a block has less shared memory than
    /// a chunk takes, `dev::smem64`).
    ///
    /// # Safety
    /// As `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta(
        &self,
        s: Stream,
        chunked: bool,
        xc: u64,
        c: i32,
        ba: u64,
        sba: i32,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        core: u64,
        n: i32,
        nk: i32,
        nv: i32,
    ) -> Result<()> {
        if chunked && !crate::dev::smem64() {
            launch!(self.chunk, [nv as u32, 2, 1], [256, 1, 1], smem GDN_CHUNK_SMEM, s; xc, c, ba, sba, a_log, dt_bias, state, core, n, nk, nv)
        } else {
            launch!(self.rec, [nv as u32, 1, 1], [128, 1, 1], s; xc, c, ba, sba, a_log, dt_bias, state, core, n, nk, nv)
        }
    }

    /// `delta` in chunks for a prompt's n rows, in two passes where `ws` holds them: what does not depend on the state for every chunk at once, then the
    /// chunks in order with the state, on the tensor cores. The same rule, its sums in another order.
    ///
    /// # Safety
    /// As `rmsnorm`; `ws` in use by no other launch of another stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_prompt(
        &self,
        s: Stream,
        ws: Option<&GdnWs>,
        xc: u64,
        c: i32,
        ba: u64,
        sba: i32,
        a_log: u64,
        dt_bias: u64,
        state: u64,
        core: u64,
        n: i32,
        nk: i32,
        nv: i32,
    ) -> Result<()> {
        let run = Run { row: 0, rows: n as usize, state };
        match ws.filter(|w| w.takes(nk as usize, nv as usize, run.rows)) {
            Some(w) => self.delta_prompts(s, w, (xc, c), (ba, sba), (a_log, dt_bias), core, &[run], (nk, nv)),
            None => self.delta(s, true, xc, c, ba, sba, a_log, dt_bias, state, core, n, nk, nv),
        }
    }

    /// The two passes of `delta_prompt` over several prompts of a pass, one launch of each for all of them that `ws` has room for: `runs` says which of the pass's rows, those of xc, ba and core, are
    /// each one's, and where its state is. Each prompt's outputs and state are `delta_prompt`'s on it alone.
    ///
    /// # Safety
    /// As `delta_prompt`; `ws` takes each of `runs` (`GdnWs::takes`), and no two of them have a row or a state in common.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn delta_prompts(
        &self,
        s: Stream,
        ws: &GdnWs,
        (xc, c): (u64, i32),
        (ba, sba): (u64, i32),
        (a_log, dt_bias): (u64, u64),
        core: u64,
        runs: &[Run],
        (nk, nv): (i32, i32),
    ) -> Result<()> {
        self.delta_prompts_by(self.forms, s, ws, (xc, c), (ba, sba), (a_log, dt_bias), core, runs, (nk, nv))
    }

    /// Whether this GPU's blocks have the shared memory `forms` takes (each of them where the two passes run at all, but for the third buffer).
    #[cfg(feature = "dev")]
    pub(crate) fn has(&self, forms: Forms) -> bool {
        forms != Forms::Ahead || self.scan_ahead.is_some()
    }

    /// `delta_prompts` by the kernels `forms` names (those of `Forms::Tri` for `Forms::Ahead` where this GPU does not have them).
    ///
    /// # Safety
    /// As `delta_prompts`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn delta_prompts_by(
        &self,
        forms: Forms,
        s: Stream,
        ws: &GdnWs,
        (xc, c): (u64, i32),
        (ba, sba): (u64, i32),
        (a_log, dt_bias): (u64, u64),
        core: u64,
        runs: &[Run],
        (nk, nv): (i32, i32),
    ) -> Result<()> {
        for ps in Prompts::launches(runs, GDN_CHUNK, ws.chunks()) {
            let chunks = ps.places();
            let [th, tl, m, g, mut kn, mut qn] = ws.parts(nk as usize, nv as usize, chunks as usize * GDN_CHUNK);
            let made = [chunks, nv as u32, 1];
            if forms == Forms::First {
                launch!(self.prep, made, [256, 1, 1], smem GDN_PREP_SMEM, s; xc, c, ba, sba, a_log, dt_bias, ps, nk, nv, th, tl, m, g, kn, qn)?;
            } else {
                launch!(self.prep_tri, made, [256, 1, 1], smem GDN_PREP_TRI_SMEM, s; xc, c, ba, sba, a_log, dt_bias, ps, nk, nv, th, tl, m, g, kn, qn)?;
                // (development: GLYD_ENGINE_GDN_AHEAD=swapped, a planted mistake: the walk after the second preparation takes the keys for the queries)
                if crate::tune!("GLYD_ENGINE_GDN_AHEAD").as_deref() == Some("swapped") {
                    std::mem::swap(&mut kn, &mut qn);
                }
            }
            // (a block for each prompt too: two of them have room on a processor of a Hopper GPU, by either form, so that two prompts are walked side by side)
            let walked = [nv as u32, 4, ps.count()];
            match self.scan_ahead.as_ref().filter(|_| forms == Forms::Ahead) {
                Some(scan) => launch!(*scan, walked, [256, 1, 1], smem GDN_SCAN_AHEAD_SMEM, s; th, tl, m, g, kn, qn, xc, c, core, ps, nk, nv)?,
                None => launch!(self.scan, walked, [256, 1, 1], smem GDN_SCAN_SMEM, s; th, tl, m, g, kn, qn, xc, c, core, ps, nk, nv)?,
            }
        }
        Ok(())
    }

    /// The gated norm of n rows of nv value heads, in place.
    ///
    /// # Safety
    /// As `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_norm(&self, s: Stream, core: u64, z: u64, zs: i32, w: u64, n: u32, nv: i32, eps: f32) -> Result<()> {
        launch!(self.gnorm, [n, nv as u32, 1], [128, 1, 1], s; core, z, zs, w, nv, eps)
    }

    /// y [m, rows] = x [m, cols] W^T for a bf16 W the library does not pack.
    ///
    /// # Safety
    /// As `rmsnorm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn small_linear(&self, s: Stream, x: u64, xs: i32, w: u64, y: u64, ys: i32, m: u32, rows: i32, cols: i32) -> Result<()> {
        self.small.run(s, x, xs, w, y, ys, m, rows, cols)
    }
}

#[cfg(test)]
mod tests {
    /// The classes both ways were measured on take the two passes, and every other keeps the one pass.
    #[test]
    fn a_class_nobody_measured_keeps_the_one_pass() {
        let of = |cc, name| super::two_passes(crate::fold::gpu_code(cc, name), 114, false);
        for name in ["NVIDIA L4", "NVIDIA L40S", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4090"] {
            assert!(of((8, 9), name), "{name}");
        }
        for name in ["NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA GH200 480GB"] {
            assert!(of((9, 0), name), "{name}");
        }
        // (exact replies keep each class's own bits: Ada's of two passes, Hopper's of one; a slice of a Hopper GPU was not measured)
        let (h100, l40s) = (crate::fold::gpu_code((9, 0), "NVIDIA H100 PCIe"), crate::fold::gpu_code((8, 9), "NVIDIA L40S"));
        assert!(!super::two_passes(h100, 114, true) && super::two_passes(l40s, 142, true));
        assert!(!super::two_passes(h100, 60, false) && !super::two_passes(h100, 46, false));
        for (cc, name) in [
            ((8, 9), "NVIDIA L40"),
            ((8, 9), "NVIDIA RTX 6000 Ada Generation"),
            ((8, 0), "NVIDIA A100-SXM4-80GB"),
            ((8, 6), "NVIDIA A10G"),
            ((8, 6), "NVIDIA GeForce RTX 3090"),
            ((10, 0), "NVIDIA B200"),
            ((12, 0), "NVIDIA GeForce RTX 5090"),
        ] {
            assert!(!of(cc, name), "{name}");
        }
    }

    /// The second forms run on a whole Hopper GPU alone unless a development build asks for others, and none is given a block it has no room for.
    #[test]
    fn the_second_forms_run_where_a_block_has_room() {
        use super::Forms::{self, Ahead, First, Tri};
        let code = crate::fold::gpu_code;
        let (h100, ada) = (code((9, 0), "NVIDIA H100 PCIe"), code((8, 9), "NVIDIA GeForce RTX 4080 SUPER"));
        for (asked, gpu, sms, room, want) in [
            (None, h100, 114, true, Ahead),
            (None, h100, 132, true, Ahead),
            (None, h100, 60, true, First),
            (None, ada, 80, false, First),
            (Some("0"), h100, 132, true, First),
            (Some("1"), ada, 80, false, Tri),
            (Some("1"), h100, 60, true, Ahead),
            // (a planted mistake changes no choice)
            (Some("swapped"), h100, 132, true, Ahead),
            (Some("swapped"), ada, 80, false, First),
        ] {
            assert_eq!(Forms::of(asked, gpu, sms, room), want, "{asked:?} {gpu} {sms} {room}");
        }
        // (two blocks of the walk and three of the preparation are what a Hopper processor has room for: 227 KB of its memory at most are blocks')
        let blocks = |bytes: u32| (227 << 10) / bytes;
        assert_eq!([super::GDN_SCAN_SMEM, super::GDN_SCAN_AHEAD_SMEM, super::GDN_PREP_SMEM, super::GDN_PREP_TRI_SMEM].map(blocks), [2, 2, 2, 3]);
        assert_eq!((super::GDN_PREP_TRI_SMEM, super::GDN_SCAN_AHEAD_SMEM), (68_352, 107_008));
    }
}
