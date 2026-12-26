//! The Mamba-2 layer kind's kernels (kernels/nemotron.cu) with typed launches: the scan, its convolution and gated norm (`KernMamba2`) and the chunked scan's
//! buffers (`SsdWs`), which the executor's `Op::MambaConv`, `Op::MambaScan` and `Op::MambaNorm` run for any family whose description has the kind. The kernels
//! compile in the kind's limits they run: heads of `MAMBA2_HEAD` channels, a state of `MAMBA2_STATE` a channel, prompts scanned in chunks of `MAMBA2_CHUNK`
//! tokens, a convolution of 4 taps; a description of other sizes is refused where it is lowered (`lower::nemotron`).

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Result, Stream};
use crate::kern::causal_conv::conv_runs;
use crate::launch;

/// The kernels' limits (kernels/nemotron.cu compiles them in): a Mamba-2 head's channels, the state a channel has, the tokens of a chunk of the chunked scan.
pub const MAMBA2_HEAD: usize = 64;
pub const MAMBA2_STATE: usize = 128;
pub const MAMBA2_CHUNK: usize = 128;

/// Bytes of dynamic shared memory `nh_scan` takes (kernels/scan.cu, SC_SMEM): a chunk's inputs twice, its products' pairs and its sums.
const SCAN_SMEM: u32 = {
    let (t, state, part) = (32, 2 * MAMBA2_STATE + 16, MAMBA2_HEAD + 16);
    (2 * (t * (2 * state + part) + 4 * t) + 2 * MAMBA2_STATE * part + 2 * t * (2 * t + 16) + 2 * t * part + 3 * 4 * t) as u32
};

/// Whether a prompt's scan runs in one launch (kernels/scan.cu), its products on the tensor cores, on a GPU of this code (`fold::gpu_code`). Both ways were timed on an L40S and an
/// H100 of the PCIe card, and one launch took less at every length from 2 to 2,048 tokens. A card of either generation that nobody timed has the same processors, so it takes one launch
/// too, by its generation and not by its name (an H200, a GH200, an L40), and `scancheck` holds it to the exact recurrence on any card. Not so an L4 and GeForce Ada: their recorded
/// results are of the five launches, which they keep until they are timed and recorded again. The two ways differ in the last bits, so this is a table: two GPUs of one class answer alike.
fn one_launch_on(code: i64) -> bool {
    use crate::fold::{generation, ADA, GEFORCE, HOPPER, L4};
    generation(code) == HOPPER || (generation(code) == ADA && ![L4 + ADA, GEFORCE + ADA].contains(&code))
}

/// The same for the GPU `dev`, whose blocks must have the shared memory it takes; a development build's GLYD_ENGINE_SCAN=one and =five ask for one way. (=three: a longer prompt's chunks beside one another, `ScanParts`,
/// and one launch for the shorter.)
pub fn one_launch(dev: &Dev) -> bool {
    !crate::dev::smem64()
        && match crate::tune!("GLYD_ENGINE_SCAN").as_deref() {
            Some(way) => way == "one" || way == "three",
            None => one_launch_on(crate::fold::gpu_code(dev.cc_pair(), &dev.name)),
        }
}

/// The Mamba-2 chunked scan's buffers for up to `rows` tokens a call: dt and its running sum, C B^T of every chunk and group, every chunk's own state.
pub struct SsdWs {
    pub rows: usize,
    dtv: Buf,
    acum: Buf,
    g: Buf,
    st: Buf,
}

impl SsdWs {
    /// For `heads` heads in `groups` groups.
    pub fn sized(heads: usize, groups: usize, rows: usize) -> Result<SsdWs> {
        let nch = rows.div_ceil(MAMBA2_CHUNK).max(1);
        Ok(SsdWs {
            rows,
            dtv: Buf::new(nch * MAMBA2_CHUNK * heads * 4)?,
            acum: Buf::new(nch * MAMBA2_CHUNK * heads * 4)?,
            g: Buf::new(nch * groups * MAMBA2_CHUNK * MAMBA2_CHUNK * 4)?,
            st: Buf::new(nch * heads * MAMBA2_HEAD * MAMBA2_STATE * 4)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.dtv.bytes + self.acum.bytes + self.g.bytes + self.st.bytes
    }
}

/// Bytes of dynamic shared memory of the blocks that make the chunks' changes and of those that make their outputs (kernels/scan_hopper.cu, `AHEAD_SHARED` and `OUTS_SHARED`).
const PARTS_SHARED: [u32; 2] = [65_536, 114_688];

/// Whether a GPU of this compute capability and processors scans the chunks of a longer prompt beside one another: a whole Hopper GPU, the class the kernels were written for. One launch leaves most of
/// its processors with one block that waits on itself; the chunks give every processor several.
pub(crate) fn beside_on(cc: (i32, i32), sms: i32) -> bool {
    cc == (9, 0) && sms >= 114
}

/// A prompt's scan with its chunks beside one another (kernels/scan_hopper.cu): the states before the chunks and each chunk's sum of A dt between its three launches, for up to `rows` tokens a call.
pub struct ScanParts {
    rows: usize,
    heads: usize,
    ahead: crate::kt::nh_scan_ahead,
    states: crate::kt::nh_scan_states,
    outs: crate::kt::nh_scan_outs,
    st: Buf,
    last: Buf,
}

impl ScanParts {
    /// The bytes of its two buffers for `heads` heads and `rows` tokens a call, by which they are made and a plan counts them (`dynamic::StepRoom::on_gpus`): a state a head before each chunk, and its sum.
    pub(crate) fn room(heads: usize, rows: usize) -> [usize; 2] {
        let nch = rows.div_ceil(MAMBA2_CHUNK).max(1);
        [nch * heads * MAMBA2_HEAD * MAMBA2_STATE * 4, nch * heads * 4]
    }

    /// For `heads` heads; None on a GPU that keeps the one launch or the five, or where a development build's GLYD_ENGINE_SCAN names another way than `three`.
    pub fn sized(dev: &Dev, heads: usize, rows: usize) -> Result<Option<ScanParts>> {
        if !beside_on(dev.cc, dev.sms) || crate::dev::smem64() || crate::tune!("GLYD_ENGINE_SCAN").is_some_and(|way| way != "three") {
            return Ok(None);
        }
        let [st, last] = ScanParts::room(heads, rows);
        let (ahead, outs): (crate::kt::nh_scan_ahead, crate::kt::nh_scan_outs) = (dev.typed()?, dev.typed()?);
        ahead.allow_smem(PARTS_SHARED[0])?;
        outs.allow_smem(PARTS_SHARED[1])?;
        Ok(Some(ScanParts { rows, heads, ahead, states: dev.typed()?, outs, st: Buf::new(st)?, last: Buf::new(last)? }))
    }

    /// Whether a run of `n` tokens is scanned so: from the second chunk on there is something to do beside the first, and no more tokens than the buffers were made for.
    pub fn takes(&self, n: usize) -> bool {
        n > MAMBA2_CHUNK && n <= self.rows
    }

    /// `KernMamba2::scan` in three launches: every chunk's own change of the state, the state from chunk to chunk, every chunk's outputs.
    ///
    /// # Safety
    /// As `KernMamba2::conv`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan(
        &self,
        s: Stream,
        xc: u64,
        cs: i32,
        dtr: u64,
        dts: i32,
        dt_bias: u64,
        a_log: u64,
        d: u64,
        state: u64,
        y: u64,
        n: i32,
        nh: i32,
        ng: i32,
        dt_min: f32,
    ) -> Result<()> {
        if n as usize > self.rows || nh as usize > self.heads {
            return err(format!("{n} rows of {nh} heads in a scan that has buffers for {} of {}", self.rows, self.heads));
        }
        let (nch, st, last) = ((n as u32).div_ceil(MAMBA2_CHUNK as u32), self.st.ptr, self.last.ptr);
        launch!(self.ahead, [nh as u32, nch, 1], [256, 1, 1], smem PARTS_SHARED[0], s; xc, cs, dtr, dts, dt_bias, a_log, st, last, n, nh, ng, dt_min)?;
        launch!(self.states, [nh as u32, (MAMBA2_STATE / 32) as u32, 1], [256, 1, 1], s; st, last, state, n, nh)?;
        launch!(self.outs, [nh as u32, nch, 1], [256, 1, 1], smem PARTS_SHARED[1], s; xc, cs, dtr, dts, dt_bias, a_log, d, st, y, n, nh, ng, dt_min)
    }
}

/// The bytes of a row's notes in the scan of `nh` heads in `ng` groups (kernels/held.cu `ScanHeld::size`).
pub(crate) fn scan_noted_bytes(nh: usize, ng: usize) -> usize {
    4 * ((nh * (MAMBA2_HEAD + 1)).next_multiple_of(4) + ng * MAMBA2_STATE / 2)
}

/// The channels of a head a warp of the scan with held rows has (kernels/held.cu `NH_W`).
const HELD_CHANNELS: usize = 4;

/// The Mamba-2 kind's kernels with typed launches.
pub struct KernMamba2 {
    conv: crate::kt::nh_conv,
    conv_rows: crate::kt::nh_conv_rows,
    ssm: crate::kt::nh_ssm,
    ssm_rows: crate::kt::nh_ssm_rows,
    conv_held: crate::kt::nh_conv_held,
    ssm_held: crate::kt::nh_ssm_held,
    held_state: crate::kt::nh_held_state,
    cum: crate::kt::nh_ssd_cum,
    gmat: crate::kt::nh_ssd_g,
    states: crate::kt::nh_ssd_states,
    pass: crate::kt::nh_ssd_pass,
    scan_y: crate::kt::nh_ssd_y,
    scan: crate::kt::nh_scan,
    gnorm: crate::kt::nh_gated_norm,
}

impl KernMamba2 {
    pub fn load(dev: &Dev) -> Result<KernMamba2> {
        let scan: crate::kt::nh_scan = dev.typed()?;
        if !crate::dev::smem64() {
            scan.allow_smem(SCAN_SMEM)?;
        }
        Ok(KernMamba2 {
            conv: dev.typed()?,
            conv_rows: dev.typed()?,
            ssm: dev.typed()?,
            ssm_rows: dev.typed()?,
            conv_held: dev.typed()?,
            ssm_held: dev.typed()?,
            held_state: dev.typed()?,
            cum: dev.typed()?,
            gmat: dev.typed()?,
            states: dev.typed()?,
            pass: dev.typed()?,
            scan_y: dev.typed()?,
            scan,
            gnorm: dev.typed()?,
        })
    }

    /// The causal convolution (kernel 4) with its bias and SiLU over the first `c` channels of `n` rows `xs` apart; the bf16 state [3, c] read and left holding the last three inputs; y [n, c].
    ///
    /// # Safety
    /// Live device buffers of the sizes the kernels read and write (their comments in kernels/nemotron.cu).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(&self, s: Stream, x: u64, xs: i32, w: u64, bias: u64, st: u64, y: u64, n: i32, c: i32) -> Result<()> {
        let (runs, cut) = conv_runs(n, 4);
        launch!(self.conv, [(c as u32).div_ceil(256), runs, 1], [256, 1, 1], s; x, xs, w, bias, st, y, n, c, cut)
    }

    /// `conv` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, its output zeroed).
    ///
    /// # Safety
    /// As `conv`; `sts` holds `rows` entries `ss` apart, each 0 or a live state of the convolution's.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_rows(&self, s: Stream, x: u64, xs: i32, w: u64, bias: u64, sts: u64, ss: i32, y: u64, rows: u32, c: i32) -> Result<()> {
        launch!(self.conv_rows, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, bias, sts, ss, y, c)
    }

    /// `ssm` of `rows` sequences' rows, a token each: row r's state at the address `sts` holds at entry r ss (0: a padding row, its output zeroed).
    ///
    /// # Safety
    /// As `conv_rows`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ssm_rows(
        &self,
        s: Stream,
        xc: u64,
        cs: i32,
        dtr: u64,
        dts: i32,
        dt_bias: u64,
        a_log: u64,
        d: u64,
        sts: u64,
        ss: i32,
        y: u64,
        rows: u32,
        nh: i32,
        ng: i32,
        dt_min: f32,
    ) -> Result<()> {
        launch!(self.ssm_rows, [nh as u32, (MAMBA2_HEAD / 8) as u32, rows], [256, 1, 1], s; xc, cs, dtr, dts, dt_bias, a_log, d, sts, ss, y, nh, ng, dt_min)
    }

    /// `conv_rows` of sequences whose states are written now and then: `table` is the rows' table of states, rings and words, which state this is and of how many.
    ///
    /// # Safety
    /// As `conv`; the table holds `rows` rows of the layout of kernels/causal_conv.h `HeldStates`, their addresses 0 or a live state and a live ring of the rows their word says.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_held(&self, s: Stream, x: u64, xs: i32, (w, bias): (u64, u64), table: (u64, i32, i32), y: u64, rows: u32, c: i32) -> Result<()> {
        launch!(self.conv_held, [(c as u32).div_ceil(256), rows, 1], [256, 1, 1], s; x, xs, w, bias, table.0, table.1, table.2, y, c)
    }

    /// `ssm_rows` of sequences whose states are written now and then, as `conv_held` of `conv_rows`: `x` the convolution's rows and the entries from one to the next, `dt` the dt columns' too.
    ///
    /// # Safety
    /// As `conv_held`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ssm_held(
        &self,
        s: Stream,
        x: (u64, i32),
        dt: (u64, i32),
        (dt_bias, a_log, d): (u64, u64, u64),
        table: (u64, i32, i32),
        y: u64,
        rows: u32,
        (nh, ng): (i32, i32),
        dt_min: f32,
    ) -> Result<()> {
        let grid = [nh as u32, (MAMBA2_HEAD / (8 * HELD_CHANNELS)) as u32, rows];
        launch!(self.ssm_held, grid, [256, 1, 1], s; x.0, x.1, dt.0, dt.1, dt_bias, a_log, d, table.0, table.1, table.2, y, nh, ng, dt_min)
    }

    /// The scan's state after the held rows `word` names: from the one at `st` and the ring at `notes`, written to `to`.
    ///
    /// # Safety
    /// As `conv`: two live states (or one) and a live ring of the rows the word says.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_held_state(&self, s: Stream, st: u64, notes: u64, word: u64, to: u64, nh: i32, ng: i32) -> Result<()> {
        launch!(self.held_state, [nh as u32, (MAMBA2_HEAD / (8 * HELD_CHANNELS)) as u32, 1], [256, 1, 1], s; st, notes, word, to, nh, ng)
    }

    /// The selective state update of n rows, one token after another (a decode step: n = 1): xc [n, cs] the convolution's output, dtr the dt columns of the in_proj's output (rows `dts` apart),
    /// state fp32 [nh, 64, 128] read and written back, y [n, nh 64].
    ///
    /// # Safety
    /// As `conv`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ssm(
        &self,
        s: Stream,
        xc: u64,
        cs: i32,
        dtr: u64,
        dts: i32,
        dt_bias: u64,
        a_log: u64,
        d: u64,
        state: u64,
        y: u64,
        n: i32,
        nh: i32,
        ng: i32,
        dt_min: f32,
    ) -> Result<()> {
        launch!(self.ssm, [nh as u32, (MAMBA2_HEAD / 8) as u32, 1], [256, 1, 1], s; xc, cs, dtr, dts, dt_bias, a_log, d, state, y, n, nh, ng, dt_min)
    }

    /// The same for a prompt, in chunks of MAMBA2_CHUNK tokens (state-space duality); `ws` holds at least n rows.
    ///
    /// # Safety
    /// As `conv`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ssd(
        &self,
        s: Stream,
        ws: &SsdWs,
        xc: u64,
        cs: i32,
        dtr: u64,
        dts: i32,
        dt_bias: u64,
        a_log: u64,
        d: u64,
        state: u64,
        y: u64,
        n: i32,
        nh: i32,
        ng: i32,
        dt_min: f32,
    ) -> Result<()> {
        if n as usize > ws.rows {
            return err(format!("{n} rows in a scan that has buffers for {}", ws.rows));
        }
        let nch = (n as u32).div_ceil(MAMBA2_CHUNK as u32);
        launch!(self.cum, [nch, (nh as u32).div_ceil(128), 1], [128, 1, 1], s; dtr, dts, dt_bias, a_log, ws.dtv.ptr, ws.acum.ptr, n, nh, dt_min)?;
        launch!(self.gmat, [nch, ng as u32, 1], [256, 1, 1], s; xc, cs, ws.g.ptr, n, nh, ng)?;
        launch!(self.states, [nch, nh as u32, 1], [256, 1, 1], s; xc, cs, ws.dtv.ptr, ws.acum.ptr, ws.st.ptr, n, nh, ng)?;
        launch!(self.pass, [((nh as usize * MAMBA2_HEAD * MAMBA2_STATE) as u32).div_ceil(256), 1, 1], [256, 1, 1], s; ws.acum.ptr, ws.st.ptr, state, n, nh, nch as i32)?;
        launch!(self.scan_y, [nch, nh as u32, 2], [256, 1, 1], s; xc, cs, ws.dtv.ptr, ws.acum.ptr, ws.g.ptr, ws.st.ptr, d, y, n, nh, ng)
    }

    /// `ssd` in one launch, without buffers: a block a head's 32 channels, which keeps their state from the first token to the last.
    ///
    /// # Safety
    /// As `conv`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan(
        &self,
        s: Stream,
        xc: u64,
        cs: i32,
        dtr: u64,
        dts: i32,
        dt_bias: u64,
        a_log: u64,
        d: u64,
        state: u64,
        y: u64,
        n: i32,
        nh: i32,
        ng: i32,
        dt_min: f32,
    ) -> Result<()> {
        launch!(self.scan, [nh as u32, (MAMBA2_HEAD / 32) as u32, 1], [256, 1, 1], smem SCAN_SMEM, s; xc, cs, dtr, dts, dt_bias, a_log, d, state, y, n, nh, ng, dt_min)
    }

    /// The gated norm of n rows, in place on y [n, di]: z at z[t * zs ..], the weight bf16 [di], ng groups of di / ng channels (at most 1024).
    ///
    /// # Safety
    /// As `conv`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_norm(&self, s: Stream, y: u64, z: u64, zs: i32, w: u64, n: u32, di: i32, ng: i32, eps: f32) -> Result<()> {
        if ng == 0 || di % ng != 0 || di / ng > 1024 {
            return err(format!("a gated norm of {di} channels in {ng} groups: not supported"));
        }
        launch!(self.gnorm, [n, ng as u32, 1], [256, 1, 1], s; y, z, zs, w, di, ng, eps)
    }
}

#[cfg(test)]
mod tests {
    /// The chunks run beside one another on whole Hopper GPUs alone, by their processors: not on a slice of one, nor on Ada or Blackwell.
    #[test]
    fn a_long_prompts_chunks_run_beside_one_another_on_a_whole_hopper_gpu() {
        assert!(super::beside_on((9, 0), 114) && super::beside_on((9, 0), 132));
        for (cc, sms) in [((9, 0), 60), ((8, 9), 142), ((10, 0), 148), ((12, 0), 188)] {
            assert!(!super::beside_on(cc, sms), "{cc:?} {sms}");
        }
    }

    /// The shared memory the launches ask for is what the kernels lay out.
    #[test]
    fn the_blocks_shared_memory_is_the_kernels() {
        let kernel = include_str!("../../kernels/scan_hopper.cu");
        let [ahead, outs] = super::PARTS_SHARED;
        assert!(kernel.contains(&format!("AHEAD_SHARED == {ahead} && OUTS_SHARED == {outs}")));
    }

    /// Every card of Hopper and of Ada takes the one launch, whatever its name, but an L4 and GeForce; an A100's PCIe card (a class by its name alone) and the other generations keep
    /// the five.
    #[test]
    fn a_prompts_scan_runs_in_one_launch_on_ada_and_hopper() {
        let of = |cc, name| super::one_launch_on(crate::fold::gpu_code(cc, name));
        for (cc, name) in [
            ((8, 9), "NVIDIA L40S"),
            ((8, 9), "NVIDIA L40"),
            ((9, 0), "NVIDIA H100 PCIe"),
            ((9, 0), "NVIDIA H100 80GB HBM3"),
            ((9, 0), "NVIDIA H100 NVL"),
            ((9, 0), "NVIDIA H200"),
            ((9, 0), "NVIDIA GH200 480GB"),
        ] {
            assert!(of(cc, name), "{name}");
        }
        for (cc, name) in [
            ((8, 9), "NVIDIA L4"),
            ((8, 9), "NVIDIA GeForce RTX 4090"),
            ((8, 6), "NVIDIA A10"),
            ((8, 0), "NVIDIA A100-PCIE-40GB"),
            ((12, 0), "NVIDIA GeForce RTX 5090"),
        ] {
            assert!(!of(cc, name), "{name}");
        }
    }
}
