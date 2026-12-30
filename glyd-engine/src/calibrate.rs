//! Calibrated rounding (`glyd pack --calibrate`): a block level's codes chosen so that the products of the inputs a corpus gave each matrix change least, not so that each weight does.
//!
//! For a matrix W and its inputs' sums of products H, an error d of a row of W costs d H d^T. The columns are rounded in runs of 32, those with the largest inputs first; each column's error is made up
//! for in the columns still to come (GPTQ: Frantar and others, 2022), and a run's scale is the packer's own fit (`glyd_gpu::pack::run_fit`) of what the run is by then. The codes and scales are a block
//! layout's as any others: the loader, the kernels and the speed are those of the plain pack.
//!
//! `Rounder` is that solver on the GPU (kernels/calibrate.cu), `on_host` the same on the processor in 64 bits, which it is held to (`check`).

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::launch;
use crate::runtime::config::ModelConfig;
use crate::weights::Layout;
use glyd_gpu::json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};

/// The columns of a step of the solver (kernels/calibrate.cu CAL_STEP): two runs.
const STEP: usize = 64;
/// The columns the factor and the rounding take before their part in all the others is made, in one product of so many terms: its reads and writes of the others are then a small part of its work.
const WIDE: usize = 1024;
/// A tile's side of the products (CAL_TILE).
const TILE: usize = 128;
/// What is added to H's diagonal, of its mean: an input that the corpus gave no other value than a neighbour's leaves H without an inverse, and a pass of so many tokens knows H no better.
pub const DAMP: f64 = 0.05;

/// The kernels, and the small buffers every solve uses.
pub struct Rounder {
    gram: crate::kt::cal_gram,
    carry: crate::kt::cal_carry,
    downdate: crate::kt::cal_downdate,
    products: crate::kt::cal_products,
    narrow: crate::kt::cal_narrow,
    rows: crate::kt::cal_rows,
    diagonal: crate::kt::cal_diagonal,
    even: crate::kt::cal_even,
    swap: crate::kt::cal_swap,
    diag: crate::kt::cal_diag,
    panel: crate::kt::cal_panel,
    round: crate::kt::cal_round,
    round_rows: crate::kt::cal_round_rows,
    /// The widest matrix the buffers below are for.
    widest: usize,
    /// fp32 [widest]: H's diagonal.
    d: Buf,
    /// fp32 [widest / STEP][STEP][STEP]: the inverse of each step's own block of the factor.
    u: Buf,
    /// i32 [widest / 32]: the order of W's runs.
    order: Buf,
    bad: Buf,
}

/// What a solve gives: its codes and scales in the matrix's own order (by rows: in that of its transpose, which a row layout packs), and the sum over its rows of d H d^T, H's mean diagonal 1.
pub struct Rounded {
    pub codes: Vec<i8>,
    pub scales: Vec<u16>,
    pub loss: f64,
}

fn blocks(n: usize, of: usize) -> u32 {
    n.div_ceil(of) as u32
}

/// The runs of 32 columns in the order they are rounded: by the sum of their diagonal `d` (each column's, H's mean 1), the largest first, equals as they stand.
fn run_order(d: &[f32]) -> Vec<i32> {
    let sums: Vec<f32> = d.chunks(32).map(|r| r.iter().sum()).collect();
    let mut o: Vec<i32> = (0..sums.len() as i32).collect();
    o.sort_by(|&a, &b| sums[b as usize].total_cmp(&sums[a as usize]));
    o
}

/// A diagonal made ready: over its mean, a column no input reached 1 (its codes are then the plain fit's), the runs' order by it, and it damped. None where no column had an input.
fn made_ready(d: &mut [f32]) -> Option<(f32, Vec<i32>)> {
    let mean = d.iter().map(|&v| v as f64).sum::<f64>() / d.len().max(1) as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let f = (1.0 / mean) as f32;
    d.iter_mut().for_each(|v| *v = if *v > 0.0 { *v * f } else { 1.0 });
    let order = run_order(d);
    let add = (DAMP * d.iter().map(|&v| v as f64).sum::<f64>() / d.len() as f64) as f32;
    d.iter_mut().for_each(|v| *v += add);
    Some((f, order))
}

impl Rounder {
    /// The solver for matrices of up to `widest` columns.
    pub fn new(dev: &Dev, widest: usize) -> Result<Rounder> {
        let widest = widest.next_multiple_of(STEP);
        Ok(Rounder {
            gram: dev.typed()?,
            carry: dev.typed()?,
            downdate: dev.typed()?,
            products: dev.typed()?,
            narrow: dev.typed()?,
            rows: dev.typed()?,
            diagonal: dev.typed()?,
            even: dev.typed()?,
            swap: dev.typed()?,
            diag: dev.typed()?,
            panel: dev.typed()?,
            round: dev.typed()?,
            round_rows: dev.typed()?,
            widest,
            d: Buf::new(4 * widest)?,
            u: Buf::new(4 * widest * STEP)?,
            order: Buf::new(widest / 8)?,
            bad: Buf::new(4)?,
        })
    }

    /// Whether the solver takes a matrix of `cols` columns: whole steps of them.
    pub fn takes(cols: usize) -> bool {
        cols > 0 && cols.is_multiple_of(STEP)
    }

    /// H [c, c] (fp32) += X^T X for the inputs X [n, c] (bf16), on its diagonal's tiles and above.
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the stream of `dev`.
    pub unsafe fn add(&self, dev: &Dev, x: u64, n: usize, c: usize, h: u64) -> Result<()> {
        let t = blocks(c, TILE);
        launch!(self.gram, [t, t, 1], [32, 16, 1], dev.stream; x, n as i32, c as i32, h)
    }

    /// out [n, c] (bf16) = the rows `ids` (i32 [n]) of x.
    ///
    /// # Safety
    /// As `add`; every id a row of x.
    pub unsafe fn pick(&self, dev: &Dev, x: u64, ids: u64, n: usize, c: usize, out: u64) -> Result<()> {
        launch!(self.rows, [blocks(c, 512), n as u32, 1], [128, 1, 1], dev.stream; x, ids, c as i32, out)
    }

    /// y [t, r] (fp32) = x [t, c] W^T, both bf16.
    ///
    /// # Safety
    /// As `add`.
    pub unsafe fn times(&self, dev: &Dev, x: u64, w: u64, t: usize, r: usize, c: usize, y: u64) -> Result<()> {
        launch!(self.products, [blocks(r, TILE), blocks(t, TILE), 1], [32, 16, 1], dev.stream; x, w, t as i32, r as i32, c as i32, y)
    }

    /// out [n] (bf16) = y [n] (fp32), each the nearest.
    ///
    /// # Safety
    /// As `add`.
    pub unsafe fn narrow(&self, dev: &Dev, y: u64, n: usize, out: u64) -> Result<()> {
        launch!(self.narrow, [blocks(n, 1024), 1, 1], [256, 1, 1], dev.stream; y, n as i32, out)
    }

    /// H [c, c] (`add`'s sums) made into its factor, in place, for `round`: over its diagonal's mean, its runs in the order they are rounded, damped, factored. False where no input was ever other than 0, or H
    /// has no factor: the matrix is then packed as it is.
    pub fn factor(&self, dev: &Dev, h: &Buf, c: usize) -> Result<bool> {
        if !Rounder::takes(c) || c > self.widest || h.bytes < 4 * c * c {
            return err(format!("the sums of {c} columns in {} bytes, for a solver of up to {}", h.bytes, self.widest));
        }
        let (s, n) = (dev.stream, c as i32);
        // SAFETY: h holds c x c floats and the solver's own buffers a row or a step of them, checked above; every launch stays within them.
        unsafe {
            launch!(self.diagonal, [blocks(c, 256), 1, 1], [256, 1, 1], s; h.ptr, n, self.d.ptr)?;
            dev.sync()?;
            let mut d = vec![0f32; c];
            self.d.read(0, &mut d)?;
            let Some((f, order)) = made_ready(&mut d) else { return Ok(false) };
            self.d.write(0, &d)?;
            self.order.write(0, &order)?;
            self.bad.write(0, &[0i32])?;
            launch!(self.even, [blocks(c, 256), c as u32, 1], [256, 1, 1], s; h.ptr, n, f, self.d.ptr)?;
            // (the runs put in their order by exchanges, in place: a second H of 24,576 columns would be 2.3 GB)
            let mut at: Vec<i32> = (0..order.len() as i32).collect();
            for (p, &want) in order.iter().enumerate() {
                let q = p + at[p..].iter().position(|&r| r == want).expect("an order holds every run");
                if q != p {
                    at.swap(p, q);
                    for columns in [0, 1] {
                        launch!(self.swap, [blocks(c, 256), 32, 1], [256, 1, 1], s; h.ptr, n, p as i32, q as i32, columns)?;
                    }
                }
            }
            let place = |row: usize, col: usize| h.ptr + (4 * (row * c + col)) as u64;
            let mut hi = c;
            while hi > 0 {
                let lo = (hi - 1) / WIDE * WIDE;
                for b0 in (lo..hi).step_by(STEP).rev() {
                    let (after, u) = (b0 + STEP, self.u.ptr + (4 * b0 * STEP) as u64);
                    if after < hi {
                        launch!(self.downdate, [1, blocks(after, TILE), 1], [32, 16, 1], s;
                            place(0, after), place(b0, after), after as i32, STEP as i32, (hi - after) as i32, n, place(0, b0), 0)?;
                    }
                    launch!(self.diag, [1, 1, 1], [STEP as u32, 1, 1], s; h.ptr, n, b0 as i32, u, self.bad.ptr)?;
                    if b0 > 0 {
                        launch!(self.panel, [blocks(b0, 8), 1, 1], [256, 1, 1], s; h.ptr, n, b0 as i32, u)?;
                    }
                }
                if lo > 0 {
                    let t = blocks(lo, TILE);
                    launch!(self.downdate, [t, t, 1], [32, 16, 1], s; place(0, lo), place(0, lo), lo as i32, lo as i32, (hi - lo) as i32, n, h.ptr, 1)?;
                }
                hi = lo;
            }
        }
        dev.sync()?;
        let mut bad = [0i32];
        self.bad.read(0, &mut bad)?;
        Ok(bad[0] == 0)
    }

    /// The bytes `round` needs besides the matrix and the factor for `r` rows of `c`: the errors, the codes, the scales and each row's loss.
    pub fn room(r: usize, c: usize) -> usize {
        4 * r * c + r * c + r * c / 16 + 4 * r
    }

    /// The rows W [r, c] (bf16, at `w`) rounded at `bits` by the factor `h` of the last `factor`. `by_rows`: for a row layout, a scale to 32 rows of a column. `plain`: to the nearest codes, as the packer
    /// does, for the loss of that. `work`: `room(r, c)` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn round(&self, dev: &Dev, h: &Buf, w: u64, (r, c): (usize, usize), bits: u32, by_rows: bool, plain: bool, work: &Buf) -> Result<Rounded> {
        if work.bytes < Rounder::room(r, c) || h.bytes < 4 * c * c || c > self.widest || !Rounder::takes(c) || by_rows && !r.is_multiple_of(32) {
            return err(format!("{r} rows of {c} to round in {} bytes, for a solver of up to {} columns", work.bytes, self.widest));
        }
        let (lo_code, q) = glyd_gpu::pack::code_ends(bits);
        let s = dev.stream;
        let (codes_at, scales_at) = (4 * r * c, 5 * r * c);
        let loss_at = scales_at + r * c / 16;
        let work_at = |b: usize| work.ptr + b as u64;
        work.fill_async(0, s)?;
        // SAFETY: `work` holds the four parts laid out above, `h` the factor, and `w` r rows of c (the caller's word).
        unsafe {
            for lo in (0..c).step_by(WIDE) {
                let hi = (lo + WIDE).min(c);
                let v = |row: usize, col: usize| h.ptr + (4 * (row * c + col)) as u64;
                for b0 in (lo..hi).step_by(STEP) {
                    if b0 > lo {
                        launch!(self.carry, [1, blocks(r, TILE), 1], [32, 16, 1], s; work_at(4 * lo), v(lo, b0), r as i32, STEP as i32, (b0 - lo) as i32, c as i32, work_at(4 * b0))?;
                    }
                    let u = self.u.ptr + (4 * b0 * STEP) as u64;
                    if by_rows {
                        launch!(self.round_rows, [blocks(r, 256), 1, 1], [256, 1, 1], s; w, work.ptr, u, self.order.ptr, r as i32, c as i32, b0 as i32, q, lo_code,
                            plain as i32, work_at(codes_at), work_at(scales_at), work_at(loss_at))?;
                    } else {
                        launch!(self.round, [blocks(r, 8), 1, 1], [256, 1, 1], s; w, work.ptr, u, self.order.ptr, r as i32, c as i32, b0 as i32, q, lo_code,
                            plain as i32, work_at(codes_at), work_at(scales_at), work_at(loss_at))?;
                    }
                }
                if hi < c {
                    launch!(self.carry, [blocks(c - hi, TILE), blocks(r, TILE), 1], [32, 16, 1], s; work_at(4 * lo), v(lo, hi), r as i32, (c - hi) as i32, (hi - lo) as i32, c as i32, work_at(4 * hi))?;
                }
            }
        }
        dev.sync()?;
        let (mut codes, mut scales, mut loss) = (vec![0i8; r * c], vec![0u16; r * c / 32], vec![0f32; r]);
        work.read(codes_at, &mut codes)?;
        work.read(scales_at, &mut scales)?;
        work.read(loss_at, &mut loss)?;
        Ok(Rounded { codes, scales, loss: loss.iter().map(|&v| v as f64).sum() })
    }
}

/// `Rounder`'s `factor` and `round` on the processor, in 64 bits and by the inverse of H as the method's authors write it: H [c, c] the whole of the sums, W [r, c] in bf16.
pub fn on_host(h: &[f64], w: &[u16], c: usize, bits: u32, by_rows: bool, plain: bool) -> Option<Rounded> {
    let mut d: Vec<f32> = (0..c).map(|i| h[i * c + i] as f32).collect();
    let (f, order) = made_ready(&mut d)?;
    let of = |j: usize| 32 * order[j / 32] as usize + j % 32;
    let mut hp = vec![0f64; c * c];
    for i in 0..c {
        for j in 0..c {
            hp[i * c + j] = if i == j { d[of(i)] as f64 } else { h[of(i) * c + of(j)] * f as f64 };
        }
    }
    let u = crate::hb_codec::gptq_factor(&mut hp, c, 0.0)?;
    let r = w.len() / c;
    let mut out = Rounded { codes: vec![0; r * c], scales: vec![0; r * c / 32], loss: 0.0 };
    if by_rows {
        let (lo, q) = glyd_gpu::pack::code_ends(bits);
        for g in (0..r).step_by(32) {
            let own = |i: usize, j: usize| crate::hb_codec::f32_of(w[(g + i) * c + of(j)]);
            let mut best: Vec<Vec<f64>> = (0..32).map(|i| (0..c).map(|j| own(i, j) as f64).collect()).collect();
            for j in 0..c {
                let run: [f32; 32] = std::array::from_fn(|i| if plain { own(i, j) } else { best[i][j] as f32 });
                let (s, _) = glyd_gpu::pack::run_fit(&run, bits);
                out.scales[(of(j) * r + g) / 32] = s;
                for (i, b) in best.iter_mut().enumerate() {
                    let code = if s == 0 { 0 } else { (run[i] / crate::hb_codec::f32_of(s)).clamp(lo, q).round_ties_even() as i8 };
                    out.codes[of(j) * r + g + i] = code;
                    let e = (b[j] - crate::hb_codec::f32_of(glyd_gpu::pack::code_value(code, s)) as f64) / u[j * c + j];
                    out.loss += e * e;
                    for k in j + 1..c {
                        b[k] -= e * u[j * c + k];
                    }
                }
            }
        }
        return Some(out);
    }
    for (n, row) in w.chunks_exact(c).enumerate() {
        let own: Vec<f32> = (0..c).map(|j| crate::hb_codec::f32_of(row[of(j)])).collect();
        let mut best: Vec<f64> = own.iter().map(|&v| v as f64).collect();
        for g in (0..c).step_by(32) {
            let run: [f32; 32] = std::array::from_fn(|i| if plain { own[g + i] } else { best[g + i] as f32 });
            // (a run's scale is of what it is as it begins; its codes, one after another, of what the ones before leave)
            let (s, _) = glyd_gpu::pack::run_fit(&run, bits);
            let (lo, q) = glyd_gpu::pack::code_ends(bits);
            out.scales[n * c / 32 + of(g) / 32] = s;
            for j in g..g + 32 {
                let v = if plain { own[j] } else { best[j] as f32 };
                let code = if s == 0 { 0 } else { (v / crate::hb_codec::f32_of(s)).clamp(lo, q).round_ties_even() as i8 };
                out.codes[n * c + of(j)] = code;
                let e = (best[j] - crate::hb_codec::f32_of(glyd_gpu::pack::code_value(code, s)) as f64) / u[j * c + j];
                out.loss += e * e;
                for k in j + 1..c {
                    best[k] -= e * u[j * c + k];
                }
            }
        }
    }
    Some(out)
}

// ---- the corpus pass: each matrix's inputs ---------------------------------------------------------------------------------------------------------------

/// What a pass gathers of the matrices it is asked for: the sums of a product's inputs on the GPU, and the inputs of a block of experts with the experts each token took, in the computer's memory.
struct Gather {
    k: std::rc::Rc<Rounder>,
    /// By the matrix's place in the executor's description (`ModelDesc::mats`): its columns, the rows summed and H.
    sums: BTreeMap<usize, (usize, u64, Buf)>,
    /// By the block of experts' number among the model's.
    experts: BTreeMap<usize, Taken>,
    /// The model's layers up to the last that anything is gathered of.
    layers: usize,
}

impl Gather {
    /// The mistake GLYD_ENGINE_CALIBRATE=astray plants, which `packcheck --calibrated` has to see: every matrix is given the inputs of another one as wide, half of them further on, and every block of
    /// experts those of the next.
    fn astray(&mut self) {
        let widths: BTreeSet<usize> = self.sums.values().map(|s| s.0).collect();
        for w in widths {
            let at: Vec<usize> = self.sums.iter().filter(|s| s.1 .0 == w).map(|s| *s.0).collect();
            let mut of: Vec<_> = at.iter().filter_map(|k| self.sums.remove(k)).collect();
            of.rotate_left(at.len() / 2);
            self.sums.extend(at.into_iter().zip(of));
        }
        let at: Vec<usize> = self.experts.keys().copied().collect();
        let mut of: Vec<_> = std::mem::take(&mut self.experts).into_values().collect();
        if !of.is_empty() {
            of.rotate_left(1);
        }
        self.experts.extend(at.into_iter().zip(of));
    }
}

/// The inputs of a block of experts over a pass: x [n, width] in bf16 and the experts [n, k] each took.
#[derive(Default)]
struct Taken {
    width: usize,
    k: usize,
    x: Vec<u16>,
    ids: Vec<u16>,
}

impl Taken {
    /// The rows of each of the `n` experts.
    fn rows(&self, n: usize) -> Vec<Vec<i32>> {
        let mut out = vec![Vec::new(); n];
        for (row, ids) in self.ids.chunks_exact(self.k.max(1)).enumerate() {
            for &e in ids {
                if let Some(v) = out.get_mut(e as usize) {
                    v.push(row as i32);
                }
            }
        }
        out
    }
}

static ON: AtomicBool = AtomicBool::new(false);
thread_local! {
    static GATHER: RefCell<Option<Gather>> = const { RefCell::new(None) };
}

/// Whether a pass gathers inputs (the executor hands them over only then).
pub fn gathering() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Whether a pass of either kind reads the products' inputs: this one's, or hummingbird's of a dense model.
pub fn reading() -> bool {
    gathering() || crate::hb_dense::recording()
}

/// How many of the model's layers a pass that gathers runs: those up to the last whose inputs it takes. None where no pass gathers.
pub(crate) fn layers() -> Option<usize> {
    if !gathering() {
        return None;
    }
    GATHER.with_borrow(|g| g.as_ref().map(|g| g.layers))
}

/// The executor's call: `m` rows of `cols` at `x` (bf16, on the GPU, on `dev`'s stream) are about to be multiplied by the matrix `mat` of its description.
///
/// # Safety
/// `x` holds the rows.
pub(crate) unsafe fn product(dev: &Dev, mat: usize, x: u64, m: usize, cols: usize) -> Result<()> {
    GATHER.with_borrow_mut(|g| {
        let Some(g) = g.as_mut() else { return Ok(()) };
        let Some((c, rows, h)) = g.sums.get_mut(&mat).filter(|s| s.0 == cols) else { return Ok(()) };
        *rows += m as u64;
        g.k.add(dev, x, m, *c, h.ptr)
    })
}

/// Whether the pass gathers the inputs of the block of experts `moe`.
pub(crate) fn wants(moe: usize) -> bool {
    gathering() && GATHER.with_borrow(|g| g.as_ref().is_some_and(|g| g.experts.contains_key(&moe)))
}

/// The executor's call: the experts of block `moe` took the rows `x` (of `width` values), each those of `ids`.
pub(crate) fn taken(moe: usize, width: usize, x: &[u16], ids: &[i64]) -> Result<()> {
    GATHER.with_borrow_mut(|g| {
        let Some(t) = g.as_mut().and_then(|g| g.experts.get_mut(&moe)) else { return Ok(()) };
        let n = x.len() / width.max(1);
        if n == 0 || !ids.len().is_multiple_of(n) || (t.width, t.k) != (0, 0) && (t.width, t.k) != (width, ids.len() / n) {
            return err(format!("block of experts {moe}: {} choices for {n} rows of {width}", ids.len()));
        }
        (t.width, t.k) = (width, ids.len() / n);
        t.x.extend_from_slice(x);
        t.ids.extend(ids.iter().map(|&e| u16::try_from(e).unwrap_or(u16::MAX)));
        Ok(())
    })
}

// ---- the codes on their way to the saver --------------------------------------------------------------------------------------------------------------------

/// The codes made and not yet taken, by the plan's name of the matrix's first member. The saver's threads wait here for what the GPU has not made yet.
struct Ready {
    /// The matrices that will come.
    due: BTreeSet<String>,
    made: Mutex<Made>,
    changed: Condvar,
    record: Mutex<Value>,
}

#[derive(Default)]
struct Made {
    codes: BTreeMap<String, Option<(Vec<i8>, Vec<u16>)>>,
    held: usize,
    /// No more will come: why.
    over: Option<String>,
}

/// The codes in the computer's memory at most, a byte a weight, before the GPU waits for the saver.
const HELD: usize = 6 << 30;

impl Ready {
    /// `codes` for the matrix `name` (None: none could be made, it is packed as it is), once the saver has taken enough of those before.
    fn put(&self, name: &str, codes: Option<(Vec<i8>, Vec<u16>)>) -> Result<()> {
        let n = codes.as_ref().map_or(0, |c| c.0.len());
        let mut m = self.made.lock().expect("the codes");
        while m.held > 0 && m.held + n > HELD && m.over.is_none() {
            m = self.changed.wait(m).expect("the codes");
        }
        if let Some(why) = &m.over {
            return err(why.clone());
        }
        m.held += n;
        m.codes.insert(name.to_string(), codes);
        drop(m);
        self.changed.notify_all();
        Ok(())
    }

    fn end(&self, why: &str) {
        self.made.lock().expect("the codes").over.get_or_insert(why.to_string());
        self.changed.notify_all();
    }
}

impl glyd_gpu::save::Codes for Ready {
    fn of(&self, members: &[String], rows: &[usize], cols: usize, _: Layout) -> std::io::Result<Option<(Vec<i8>, Vec<u16>)>> {
        let Some(name) = members.first().filter(|n| self.due.contains(*n)) else { return Ok(None) };
        let mut m = self.made.lock().expect("the codes");
        loop {
            if let Some(codes) = m.codes.remove(name) {
                m.held -= codes.as_ref().map_or(0, |c| c.0.len());
                drop(m);
                self.changed.notify_all();
                return match codes {
                    Some((c, s)) if c.len() != rows.iter().sum::<usize>() * cols || s.len() * 32 != c.len() => {
                        Err(std::io::Error::other(format!("{name}: {} codes, where its {rows:?} rows of {cols} are packed", c.len())))
                    }
                    codes => Ok(codes),
                };
            }
            if let Some(why) = &m.over {
                return Err(std::io::Error::other(format!("{name}: no codes: {why}")));
            }
            m = self.changed.wait(m).expect("the codes");
        }
    }

    fn record(&self) -> Value {
        // (the last codes are taken before the rounding has added up what it did)
        let mut m = self.made.lock().expect("the codes");
        while m.over.is_none() {
            m = self.changed.wait(m).expect("the codes");
        }
        drop(m);
        self.record.lock().expect("the record").clone()
    }
}

/// Ends the wait for codes when it goes: a rounding that panics leaves no saver waiting.
struct Ends<'a>(&'a Ready);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.end("the rounding ended");
    }
}

// ---- the pack ----------------------------------------------------------------------------------------------------------------------------------------------

/// The tokens of a piece of text the model reads at once, from an empty context.
pub const PIECE: usize = 1024;
/// The rows of an expert's inputs gathered and multiplied at once.
const ROWS: usize = 8192;
/// The layers whose sums the GPU keeps room for beside a model that would fill it with its experts.
const LAYERS: usize = 4;

/// How `pack` calibrates: the GPU, and the texts where they are not the program's own (a JSON list of lists of token ids).
#[derive(Clone, Debug, Default)]
pub struct Opts {
    pub device: i32,
    pub texts: Option<PathBuf>,
    /// The levels of the model's parts, where they are asked for (`glyd pack --parts`); else the family's.
    pub parts: Option<crate::parts::Parts>,
}

/// A matrix to round: where it is in the plan, its name there, and what its inputs are.
#[derive(Clone, Debug)]
struct Target {
    at: usize,
    name: String,
    rows: usize,
    cols: usize,
    bits: u32,
    /// In a row layout: a scale is of 32 rows of a column.
    by_rows: bool,
    /// The decoder layer (`pack::Group`'s number).
    layer: usize,
    /// None: a product of the executor's; else the block of experts, the expert (`SHARED`: the one every token takes) and whether it is its second matrix.
    expert: Option<(usize, usize, bool)>,
}

/// The number a block's shared expert goes by among its experts, where the block's own kernels multiply by it (`moe::MoeLayer::shared`).
const SHARED: usize = usize::MAX;

/// The matrices of the plan `packs` the pass can round, in the plan's order: each block's products and the routed experts' matrices that lie in block layouts or in row layouts, by what `walk` says each is; not the
/// embedding and the head (one is read by rows and the other scores), nor a draft head's, which reads no prompt, nor the experts of the blocks `narrowed`.
fn targets(packs: &glyd_gpu::save::Packs, kinds: &BTreeMap<String, (usize, crate::pack::Own)>, level: Layout, narrowed: &BTreeSet<usize>) -> Vec<Target> {
    use crate::pack::Own;
    use crate::parts::Part;
    let bits = |l: Layout| match l {
        Layout::Int6 => Some(6),
        Layout::Int5 => Some(5),
        Layout::Int4 => Some(4),
        l => l.row_bits(),
    };
    let all = packs.all().iter().enumerate();
    all.filter_map(|(at, p)| {
        let &(layer, own) = kinds.get(&p.members[0])?;
        let expert = match own {
            Own::Rest(Part::Embedding | Part::Head) => return None,
            Own::Rest(_) => None,
            Own::Expert { moe, .. } if narrowed.contains(&moe) => return None,
            Own::Expert { moe, expert, down, .. } => Some((moe, expert, down)),
        };
        let layout = p.layout.unwrap_or(level);
        let by_rows = layout.row_bits().is_some();
        let bits = bits(layout).filter(|_| Rounder::takes(p.cols) && !(by_rows && !p.rows.is_multiple_of(32)))?;
        Some(Target { at, name: p.members[0].clone(), rows: p.rows, cols: p.cols, bits, by_rows, layer, expert })
    })
    .collect()
}

/// What of the plan `packs` is not among `mine` and so keeps the nearest codes, in words with how many matrices of each; empty where nothing is.
fn left_plain(packs: &glyd_gpu::save::Packs, kinds: &BTreeMap<String, (usize, crate::pack::Own)>, mine: &[Target]) -> String {
    use crate::pack::Own;
    use crate::parts::Part;
    let taken: BTreeSet<usize> = mine.iter().map(|t| t.at).collect();
    let mut left: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, p) in packs.all().iter().enumerate().filter(|(i, _)| !taken.contains(i)) {
        let what = match kinds.get(&p.members[0]).map(|k| k.1) {
            None => "a draft head",
            Some(Own::Rest(Part::Embedding)) => "the embedding",
            Some(Own::Rest(Part::Head)) => "the output layer",
            Some(Own::Rest(_)) => "matrices whose shape or layout the rounding does not take",
            Some(Own::Expert { .. }) => "experts behind a projection of their input",
        };
        *left.entry(what).or_default() += 1;
    }
    left.iter().map(|(what, n)| if *n == 1 { what.to_string() } else { format!("{what} ({n} matrices)") }).collect::<Vec<_>>().join(", ")
}

/// `all`, told what the executor of the passes multiplies by itself (`product`, by a matrix's name): the two matrices of a shared expert it does not are the block's own, beside its experts, and take
/// the block's inputs as an expert that every token chose. A layer of more than one block of experts tells none apart and stays as it is.
fn with_shared(mut all: Vec<Target>, kinds: &BTreeMap<String, (usize, crate::pack::Own)>, product: &dyn Fn(&str) -> bool) -> Vec<Target> {
    use crate::pack::Own;
    let mut blocks: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut shared: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, t) in all.iter().enumerate() {
        match (t.expert, kinds.get(&t.name)) {
            (Some((moe, _, _)), _) => drop(blocks.entry(t.layer).or_default().insert(moe)),
            (None, Some((_, Own::Rest(crate::parts::Part::Shared)))) if !product(&t.name) => shared.entry(t.layer).or_default().push(i),
            _ => {}
        }
    }
    for (layer, two) in shared {
        let (Some(moe), &[a, b]) = (blocks.get(&layer).filter(|m| m.len() == 1).and_then(|m| m.first()), &two[..]) else { continue };
        // (the first makes the second's inputs: a row a column of it, or two where it holds the gate too)
        let first = |a: &Target, b: &Target| a.rows == b.cols || a.rows == 2 * b.cols;
        if first(&all[a], &all[b]) {
            (all[a].expert, all[b].expert) = (Some((*moe, SHARED, false)), Some((*moe, SHARED, true)));
        }
    }
    all
}

/// The texts of a calibration as token ids, each at most `PIECE`: the program's own corpus cut into pieces, or `file`'s lists.
fn texts(dir: &Path, m: &ModelConfig, file: Option<&Path>) -> Result<Vec<Vec<u32>>> {
    let whole: Vec<Vec<u32>> = match file {
        Some(f) => {
            let t = std::fs::read_to_string(f).map_err(|e| Error(format!("{}: {e}", f.display())))?;
            let v = glyd_gpu::json::parse(&t).map_err(|e| Error(format!("{}: {e}", f.display())))?;
            let list = v.as_array().and_then(|a| a.iter().map(|x| x.as_u64s().map(|v| v.iter().map(|&t| t as u32).collect())).collect::<Option<Vec<_>>>());
            list.ok_or_else(|| Error(format!("{}: not a list of lists of token ids", f.display())))?
        }
        None => crate::hb_usage::corpus(dir, m, None, false, PIECE)?.into_iter().map(|d| d.2).collect(),
    };
    Ok(whole.iter().flat_map(|t| t.chunks(PIECE)).filter(|t| t.len() >= 32).map(<[u32]>::to_vec).collect())
}

/// A run of the targets whose inputs one pass gathers: whole layers, as many as the GPU's `room` for their sums and the computer's `host` for their experts' inputs take (one at least).
fn windows(all: &[Target], tokens: usize, room: usize, host: usize) -> Vec<std::ops::Range<usize>> {
    let (mut out, mut from) = (Vec::new(), 0);
    let (mut gpu, mut ram) = (0usize, 0usize);
    let mut blocks = BTreeSet::new();
    for layer in all.chunk_by(|a, b| a.layer == b.layer) {
        let at = all.iter().position(|t| std::ptr::eq(t, &layer[0])).expect("its own");
        let g: usize = layer.iter().filter(|t| t.expert.is_none()).map(|t| 4 * t.cols * t.cols).sum();
        let r: usize = layer.iter().filter_map(|t| t.expert.filter(|e| !e.2).filter(|e| blocks.insert(e.0)).map(|_| 2 * tokens * t.cols)).sum();
        if at > from && (gpu + g > room || ram + r > host) {
            out.push(from..at);
            (from, gpu, ram) = (at, 0, 0);
        }
        (gpu, ram) = (gpu + g, ram + r);
    }
    if from < all.len() {
        out.push(from..all.len());
    }
    out
}

/// `glyd-engine pack MODEL OUT --layout L --calibrate`: the release packed at a block level as `pack` packs it, the codes of its products' and its routed experts' matrices chosen by the inputs that the
/// model, run at six bits a weight over the calibration's texts, gives them. The model runs on one GPU; the matrices are rounded there a window of layers at a time and saved as they come, so that
/// neither their inputs' sums nor their codes are ever on the disk.
pub fn pack(model: &str, out: &Path, threads: usize, level: Layout, how: &Opts, say: &(dyn Fn(&str) + Sync)) -> Result<()> {
    let t0 = std::time::Instant::now();
    let source = glyd_gpu::save::Source::find(model).map_err(|e| Error(e.to_string()))?;
    let m = ModelConfig::load(&source.dir)?;
    if !matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) {
        return err(format!("a calibration is for the block levels, kestrel, linnet and wren: {} is asked", level.name()));
    }
    if let Some(table) = how.parts {
        crate::pack::same_parts(out, &m, level, table)?;
    }
    if let Some(have) = calibration_of(out)? {
        if !have {
            return err(format!("{}: a pack made without a calibration; name another directory", out.display()));
        }
        say(&format!("{}: already packed with a calibration, keeping its files", out.display()));
        return Ok(());
    }
    let plan = crate::pack::level_plan_by(&source.dir, level, Some(&m), None, how.parts)?
        .ok_or_else(|| Error(format!("{model}: a family the packer makes no save of at {}", level.name())))?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(&source.dir).map_err(|e| Error(e.to_string()))?;
    let packs = glyd_gpu::save::Packs::of(&plan, &ck).map_err(|e| Error(e.to_string()))?;
    let kinds = crate::pack::kinds_of(&source.dir, &m)?;
    // (experts that read a projection of the block's input: what the executor hands over is the input before it)
    let (d, _) = crate::runtime::describe::describe_dir_of(&source.dir, &m)?;
    let narrowed: BTreeSet<usize> = blocks_of(&d).iter().enumerate().filter(|(_, b)| b.latent.is_some()).map(|(i, _)| i).collect();
    let all = targets(&packs, &kinds, level, &narrowed);
    if all.is_empty() {
        return err(format!("{model}: no matrix a calibration rounds"));
    }
    let link = m.family().and_then(|f| crate::support::row(f).saves).is_some_and(|s| s.asked);
    say(&crate::pack::disk_words(&source, &plan, level, link, out)?);
    let left = left_plain(&packs, &kinds, &all);
    if !left.is_empty() {
        say(&format!("not calibrated, their codes the nearest ones: {left}"));
    }
    let texts = texts(&source.dir, &m, how.texts.as_deref())?;
    let tokens: usize = texts.iter().map(Vec::len).sum();
    say(&match &how.texts {
        Some(f) => format!("the texts it is calibrated on: {}'s, {tokens} tokens", f.display()),
        None => format!("the texts it is calibrated on: {}, {tokens} tokens; --texts FILE gives others", crate::calib::ORIGIN),
    });
    let ready = Ready { due: all.iter().map(|t| t.name.clone()).collect(), made: Mutex::default(), changed: Condvar::new(), record: Mutex::new(Value::Null) };
    std::thread::scope(|s| {
        let saver = s.spawn(|| {
            // (its own parse of the config: a save reads nothing of this thread's)
            let r = ModelConfig::load(&source.dir).and_then(|c| crate::pack::run_with_codes(&source, &c, out, threads, level, &ready, how.parts));
            if let Err(e) = &r {
                ready.end(&e.msg);
            }
            r
        });
        let ends = Ends(&ready);
        let made = round_all(model, &source.dir, &m, &d, &packs, &kinds, &all, &texts, how.device, &ready, say);
        match &made {
            Err(e) => ready.end(&e.msg),
            Ok(sum) => {
                *ready.record.lock().expect("the record") = Value::Object(vec![
                    ("method".into(), Value::from("gptq")),
                    ("damping".into(), Value::Number(DAMP.to_string())),
                    ("texts".into(), Value::from(if how.texts.is_some() { "given" } else { "built in" })),
                    ("tokens".into(), Value::from(tokens as u64)),
                    ("matrices".into(), Value::from(sum.rounded as u64)),
                    ("of the plain rounding's error".into(), Value::Number(format!("{:.3}", sum.share()))),
                ])
            }
        }
        drop(ends);
        let saved = saver.join().unwrap_or_else(|_| err("the saver panicked"));
        // (the first of the two that failed says why; the other's words are of it)
        let sum = made?;
        saved?;
        say(&format!(
            "{}: {} matrices rounded by the inputs {tokens} tokens gave them, {} with the nearest codes; the products' squared error on those inputs {:.3} of the plain rounding's ({:.0} s)",
            out.display(),
            sum.rounded,
            sum.idle + sum.plain.len(),
            sum.share(),
            t0.elapsed().as_secs_f64()
        ));
        Ok(())
    })
}

/// Whether the save in `out` was made with a calibration; None where there is no whole save.
fn calibration_of(out: &Path) -> Result<Option<bool>> {
    let Ok(t) = std::fs::read_to_string(out.join("glyd.json")) else { return Ok(None) };
    let v = glyd_gpu::json::parse(&t).map_err(|e| Error(format!("{}: glyd.json: {e}", out.display())))?;
    Ok(Some(v.get("calibration").is_some()))
}

/// The products' squared error of the calibrated save in `out` on the inputs its codes were made by, as a share of the plain rounding's.
pub fn error_of(out: &Path) -> Result<f64> {
    let t = std::fs::read_to_string(out.join("glyd.json")).map_err(|e| Error(format!("{}: glyd.json: {e}", out.display())))?;
    let v = glyd_gpu::json::parse(&t).map_err(|e| Error(format!("{}: glyd.json: {e}", out.display())))?;
    let e =
        v.get("calibration").and_then(|c| c.get("of the plain rounding's error")).and_then(|e| if let Value::Number(n) = e { n.parse().ok() } else { None });
    e.ok_or_else(|| Error(format!("{}: glyd.json holds no error of a calibration", out.display())))
}

/// What the rounding did: the matrices rounded by their inputs, those left with the nearest codes, and the two errors summed over the matrices both were made of.
#[derive(Default)]
struct Sum {
    rounded: usize,
    /// The experts (their block, their number) that no token of the texts chose, and how many matrices they have: nothing went through them, so nothing says how to round them.
    unchosen: BTreeSet<(usize, usize)>,
    idle: usize,
    /// The matrices whose inputs the pass did not hand over in whole, or whose sums have no factor: a fault, and none is expected.
    plain: Vec<String>,
    loss: (f64, f64),
}

impl Sum {
    fn share(&self) -> f64 {
        if self.loss.0 > 0.0 {
            self.loss.1 / self.loss.0
        } else {
            1.0
        }
    }

    /// What the rounding left with the nearest codes, of a model of `experts` routed experts, a line for each cause.
    fn left(&self, experts: usize) -> Vec<String> {
        let mut said = Vec::new();
        if self.idle > 0 {
            let (n, were, their) = match self.unchosen.len() {
                1 => (1, "was", "its"),
                n => (n, "were", "their"),
            };
            said.push(format!(
                "{n} of the {experts} experts {were} chosen by no token of the texts, so {their} {} matrices keep the nearest codes, as in a pack without --calibrate",
                self.idle
            ));
        }
        if !self.plain.is_empty() {
            said.push(format!(
                "{} matrices that were to be calibrated keep the nearest codes, for the pass did not see their inputs in whole or could not solve them: {}",
                self.plain.len(),
                some_of(&self.plain)
            ));
        }
        said
    }
}

/// The matrices `all` rounded, window by window, each one's codes handed to `ready` in their order.
#[allow(clippy::too_many_arguments)]
fn round_all(
    model: &str,
    dir: &Path,
    m: &ModelConfig,
    d: &crate::runtime::describe::Described,
    packs: &glyd_gpu::save::Packs,
    kinds: &BTreeMap<String, (usize, crate::pack::Own)>,
    all: &[Target],
    texts: &[Vec<u32>],
    device: i32,
    ready: &Ready,
    say: &(dyn Fn(&str) + Sync),
) -> Result<Sum> {
    let t0 = std::time::Instant::now();
    let tokens: usize = texts.iter().map(Vec::len).sum();
    // (beside the sums, a layer's own work: the largest matrix with its errors and codes, a block of experts' inputs, a piece of an expert's and its products)
    let inputs = all.iter().filter(|t| t.expert.is_some_and(|e| !e.2)).map(|t| 2 * tokens * t.cols).max().unwrap_or(0);
    let own = |t: &Target| {
        2 * t.rows * t.cols + Rounder::room(t.rows, t.cols) + if t.expert.is_some() { 4 * t.cols * t.cols + ROWS * (2 * t.cols + 8 * t.rows) } else { 0 }
    };
    let work = all.iter().map(own).max().unwrap_or(0) + (1 << 30);
    let store = crate::offload::ExpertStore::new();
    // (and the sums of some layers at once: a pass over the texts for each layer would be most of the time)
    let sums_of = |l: &[Target]| l.iter().filter(|t| t.expert.is_none()).map(|t| 4 * t.cols * t.cols).sum::<usize>();
    let sums = all.chunk_by(|a, b| a.layer == b.layer).map(sums_of).max().unwrap_or(0) * LAYERS;
    let (mut e, words) = loaded(dir, model, m, d, (inputs + work + sums) as u64, device, &store)?;
    // (each matrix of the plan in the executor's description: by its first member, which a joined product may hold after others')
    let place: BTreeMap<String, usize> =
        one_of(&e)?.mats().iter().enumerate().flat_map(|(k, it)| it.members.iter().map(move |n| (crate::qwen35::Pack35::saved(n).to_string(), k))).collect();
    let all = &with_shared(all.to_vec(), kinds, &|n| place.contains_key(n))[..];
    let dev = Dev::new(device)?;
    let widest = all.iter().map(|t| t.cols).max().unwrap_or(STEP);
    let k = std::rc::Rc::new(Rounder::new(&dev, widest)?);
    let acts = crate::kern::steps::RowKern::load(&dev)?;
    let free = dev.mem_info()?.0;
    let room = free.saturating_sub(inputs + work);
    let host = crate::offload::host_memory().map_or(usize::MAX, |b| (b / 2) as usize);
    let runs = windows(all, tokens, room, host);
    say(&format!(
        "the model runs {words} ({:.0} s), {:.1} GB free there; {} matrices to round by {tokens} tokens in {} texts, {} passes over them",
        t0.elapsed().as_secs_f64(),
        free as f64 / 1e9,
        all.len(),
        texts.len(),
        runs.len()
    ));
    let mut sum = Sum::default();
    for (i, w) in runs.iter().enumerate() {
        let mine = &all[w.clone()];
        let t = std::time::Instant::now();
        let mut got = pass(&mut e, &k, mine, &place, texts)?;
        if crate::tune!("GLYD_ENGINE_CALIBRATE").as_deref() == Some("astray") {
            got.astray();
        }
        let passed = t.elapsed().as_secs_f64();
        round_window(&dev, &k, &acts, packs, mine, &place, d, tokens as u64, &mut got, ready, &mut sum)?;
        let (a, b) = (mine[0].layer, mine[mine.len() - 1].layer);
        say(&format!(
            "layers {a} to {b} rounded: the pass {passed:.0} s, the rounding {:.0} s; {} of {} windows, {:.0} s",
            t.elapsed().as_secs_f64() - passed,
            i + 1,
            runs.len(),
            t0.elapsed().as_secs_f64()
        ));
    }
    let experts = all.iter().filter_map(|t| t.expert).filter(|e| !e.2 && e.1 != SHARED).count();
    sum.left(experts).iter().for_each(|l| say(l));
    Ok(sum)
}

/// The model of a run on one GPU.
fn one_of(e: &crate::dynamic::split::Run) -> Result<&crate::dynamic::Dyn> {
    match e {
        crate::dynamic::split::Run::One(e) => Ok(e),
        _ => err("a calibration runs the model on one GPU"),
    }
}

/// The model in `dir` loaded for the passes, as hummingbird's corpus pass loads one (`plan::sizing::corpus_plan`): lossless where the GPU `device` holds it so, else at the first block level
/// whose plan loads, its experts in the expert cache where the GPU does not hold them all; `keep` bytes of the GPU's memory left for the rounding. With words that say how.
fn loaded(
    dir: &Path,
    model: &str,
    m: &ModelConfig,
    d: &crate::runtime::describe::Described,
    keep: u64,
    device: i32,
    store: &std::rc::Rc<crate::offload::ExpertStore>,
) -> Result<(crate::dynamic::split::Run, String)> {
    use crate::dynamic::split::{one_gpu, open, Kept, KeptIn, OneGpuLoad, Run};
    let machine = crate::plan::Machine::read()?;
    let Some(gpu) = machine.devices.get(device as usize) else { return err(format!("no GPU {device} here")) };
    let mut target = crate::plan::Target::of(gpu, device, Some(machine.ram_free));
    target.free = target.free.saturating_sub(keep);
    let plan = crate::plan::sizing::corpus_plan(model, m, std::slice::from_ref(&target), &target, &|_| false);
    let plan =
        plan.map_err(|r| Error(format!("{model} does not load on this GPU with {:.1} GB of its memory kept for the rounding: {}", keep as f64 / 1e9, r.what)))?;
    let o = crate::dynamic::Opts { ctx: PIECE + 1, chunk: PIECE, part: 0, graph: false, device, layout: plan.at.layout };
    let Some(level) = plan.at.layout else {
        return Ok((open(dir, &o, &[], &[device])?, plan.words));
    };
    let one = one_gpu(d)?;
    // (an expert the GPU does not hold is copied in: the calibration reads the inputs, not the experts' outputs, but the layers after take those)
    let offload = crate::offload::Offload { mode: crate::offload::Mode::Copy, ..Default::default() };
    let experts = match (plan.at.places, plan.at.dense) {
        (None, 0) => None,
        (places, dense) if one.kept == KeptIn::Cache => {
            Some(Kept::Cache(crate::hbg_store::HbCaching { places: places.unwrap_or(0), ram: None, offload, dense }))
        }
        (Some(places), 0) if one.kept == KeptIn::Store => {
            store.set_offload(offload);
            Some(Kept::Store(places, store))
        }
        _ => return err(format!("{model}: its loader does not keep apart what this GPU does not hold")),
    };
    Ok((
        Run::One((one.load)(dir, m, &OneGpuLoad { o, level, draft: None, head: None, experts, saved: None, embed: false, layered: false, rest: None })?),
        plan.words,
    ))
}

/// The first few of `names`, and how many more.
fn some_of(names: &[String]) -> String {
    let more = names.len().saturating_sub(4);
    format!("{}{}", names[..names.len() - more].join(", "), if more > 0 { format!(" and {more} more") } else { String::new() })
}

/// A pass over the texts, the inputs of `mine` gathered.
fn pass(e: &mut crate::dynamic::split::Run, k: &std::rc::Rc<Rounder>, mine: &[Target], place: &BTreeMap<String, usize>, texts: &[Vec<u32>]) -> Result<Gather> {
    let layers = mine.iter().map(|t| t.layer + 1).max().unwrap_or(0);
    let mut g = Gather { k: k.clone(), sums: BTreeMap::new(), experts: BTreeMap::new(), layers };
    let tokens: usize = texts.iter().map(Vec::len).sum();
    for t in mine {
        match (t.expert, place.get(&t.name)) {
            (Some((moe, _, _)), _) => {
                g.experts.entry(moe).or_insert_with(|| Taken { x: Vec::with_capacity(tokens * t.cols), ..Default::default() });
            }
            (None, Some(&mat)) => {
                g.sums.insert(mat, (t.cols, 0, Buf::zeroed(4 * t.cols * t.cols)?));
            }
            (None, None) => {}
        }
    }
    GATHER.set(Some(g));
    ON.store(true, Ordering::Relaxed);
    let ran = texts.iter().try_for_each(|t| {
        crate::status::STATUS.beat();
        e.reset()?;
        e.prefill(t).map(|_| ())
    });
    ON.store(false, Ordering::Relaxed);
    let g = GATHER.take().ok_or_else(|| Error("a pass of another calibration ran within this one".into()))?;
    ran.map(|()| g)
}

/// The model's blocks of experts, by the number `pack::Own::Expert` and the executor give them.
fn blocks_of(d: &crate::runtime::describe::Described) -> Vec<&crate::runtime::kinds::Moe> {
    use crate::runtime::kinds::{Body, Ffn};
    d.desc.blocks.iter().filter_map(|b| if let Body::Ffn(Ffn::Moe(m)) = &b.body { Some(m) } else { None }).collect()
}

/// A window's matrices rounded by what its pass gathered (`got`, let go of as each is done).
#[allow(clippy::too_many_arguments)]
fn round_window(
    dev: &Dev,
    k: &Rounder,
    acts: &crate::kern::steps::RowKern,
    packs: &glyd_gpu::save::Packs,
    mine: &[Target],
    place: &BTreeMap<String, usize>,
    d: &crate::runtime::describe::Described,
    tokens: u64,
    got: &mut Gather,
    ready: &Ready,
    sum: &mut Sum,
) -> Result<()> {
    let moes = blocks_of(d);
    let largest = |f: &dyn Fn(&Target) -> usize| mine.iter().map(f).max().unwrap_or(0);
    let work = Buf::new(largest(&|t| Rounder::room(t.rows, t.cols)))?;
    let of_experts = |f: &dyn Fn(&Target) -> usize| mine.iter().filter(|t| t.expert.is_some()).map(f).max().unwrap_or(0);
    let h = Buf::new(of_experts(&|t| 4 * t.cols * t.cols).max(4))?;
    let piece = Buf::new(of_experts(&|t| 2 * ROWS * t.cols).max(4))?;
    // (an expert's first products as they are, then in 16 bits, then their activation: the inputs of its second matrix)
    let mids: Vec<Buf> = [4, 2, 2]
        .iter()
        .map(|b| Buf::new(of_experts(&|t| if t.expert.is_some_and(|e| !e.2) { b * ROWS * t.rows } else { 4 }).max(4)))
        .collect::<Result<_>>()?;
    let ids = Buf::new(4 * ROWS)?;
    let every: Vec<i32> = (0..tokens as i32).collect();
    let mut up: Option<((usize, usize), Buf, usize)> = None;
    let mut at: Option<(usize, Buf, Vec<Vec<i32>>)> = None;
    std::thread::scope(|s| {
        // (the release's weights read ahead of the GPU)
        let (to, words) = std::sync::mpsc::sync_channel::<Result<Vec<u16>>>(16);
        s.spawn(move || {
            for t in mine {
                if to.send(packs.read(t.at).map_err(|e| Error(format!("{}: {e}", t.name)))).is_err() {
                    return;
                }
            }
        });
        for t in mine {
            crate::status::STATUS.beat();
            let w16 = words.recv().map_err(|_| Error("the weights' reader stopped".into()))??;
            let w = Buf::new(2 * w16.len())?;
            w.write(0, &w16)?;
            drop(w16);
            let (mut own, mut unchosen) = (None, None);
            let seen = match t.expert {
                None => {
                    own = place.get(&t.name).and_then(|mat| got.sums.remove(mat));
                    // (a matrix some other kernel multiplied by too would have been given part of its inputs)
                    own.as_ref().is_some_and(|x| x.1 == tokens)
                }
                Some((moe, e, down)) => {
                    if at.as_ref().is_none_or(|x| x.0 != moe) {
                        let taken = got.experts.remove(&moe).unwrap_or_default();
                        let x = Buf::new((2 * taken.x.len()).max(4))?;
                        x.write(0, &taken.x)?;
                        // (a block whose inputs the pass gave only in part is one it did not see)
                        let whole = taken.x.len() as u64 == tokens * taken.width as u64;
                        let rows = if whole { taken.rows(moes.get(moe).map_or(0, |m| m.experts)) } else { Vec::new() };
                        at = Some((moe, x, rows));
                    }
                    let (_, x, rows) = at.as_ref().expect("set");
                    unchosen = rows.get(e).filter(|v| v.is_empty()).map(|_| (moe, e));
                    let rows = match e {
                        SHARED if !rows.is_empty() => &every[..],
                        e => rows.get(e).map_or(&[][..], |v| &v[..]),
                    };
                    // SAFETY: the buffers are of the window's largest matrices, checked against each launch's sizes below.
                    if !rows.is_empty() {
                        h.fill_async(0, dev.stream)?;
                        let first = if down { up.as_ref().filter(|u| u.0 == (moe, e)) } else { None };
                        let width = if down { first.map_or(0, |u| u.1.bytes / 2 / u.2) } else { t.cols };
                        for ps in rows.chunks(ROWS) {
                            ids.write(0, ps)?;
                            unsafe {
                                k.pick(dev, x.ptr, ids.ptr, ps.len(), width, piece.ptr)?;
                                if let Some((_, wu, ru)) = first {
                                    k.times(dev, piece.ptr, wu.ptr, ps.len(), *ru, width, mids[0].ptr)?;
                                    k.narrow(dev, mids[0].ptr, ps.len() * ru, mids[1].ptr)?;
                                    // (a shared expert may have a limit of its own)
                                    let (c, own) = crate::dynamic::experts::cfg_shared(moes[moe], d.desc.hidden, t.cols)?;
                                    let act = own.filter(|_| e == SHARED).unwrap_or(c.act);
                                    acts.run(dev.stream, &act.call(mids[1].ptr, mids[2].ptr, ps.len(), t.cols))?;
                                    k.add(dev, mids[2].ptr, ps.len(), t.cols, h.ptr)?;
                                } else {
                                    k.add(dev, piece.ptr, ps.len(), t.cols, h.ptr)?;
                                }
                            }
                            dev.sync()?;
                        }
                    }
                    !rows.is_empty()
                }
            };
            let h = own.as_ref().map_or(&h, |x| &x.2);
            let codes = if seen && k.factor(dev, h, t.cols)? {
                let r = k.round(dev, h, w.ptr, (t.rows, t.cols), t.bits, t.by_rows, false, &work)?;
                // (the plain fit's error beside it, of every product and one expert in sixteen: a second rounding of each would be half the time again)
                if t.expert.is_none_or(|e| e.1 == SHARED || e.1 % 16 == 0) {
                    let p = k.round(dev, h, w.ptr, (t.rows, t.cols), t.bits, t.by_rows, true, &work)?;
                    if r.loss.is_finite() && p.loss.is_finite() {
                        sum.loss = (sum.loss.0 + p.loss, sum.loss.1 + r.loss);
                    }
                }
                sum.rounded += 1;
                Some((r.codes, r.scales))
            } else {
                match unchosen {
                    Some(expert) => {
                        sum.unchosen.insert(expert);
                        sum.idle += 1;
                    }
                    None => sum.plain.push(t.name.clone()),
                }
                None
            };
            ready.put(&t.name, codes)?;
            if let Some((moe, e, false)) = t.expert {
                up = Some(((moe, e), w, t.rows));
            }
        }
        Ok(())
    })
}

/// `glyd-engine calcheck`: the solver on random matrices with random inputs that go together, beside the same in 64 bits on the processor: the plain fit's codes, which have to be the packer's own to the
/// bit; the calibrated ones, whose loss has to be the processor's; and a planted mistake (a step's errors not carried to the next ones), which the same bound has to see. Then the time of the shapes
/// models have.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let dev = Dev::new(0)?;
    let mut bad = 0;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = move || {
        // (xorshift, two of its numbers for a normal one)
        let mut one = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        ((-2.0 * (1.0 - one()).ln()).sqrt() * (std::f64::consts::TAU * one()).cos()) as f32
    };
    println!("{}: the calibrated rounding, against 64 bits on the processor", dev.name);
    for (r, c, t) in [(64usize, 64usize, 300usize), (72, 128, 500), (64, 320, 200), (128, 1088, 3000), (64, 2112, 2500)] {
        // (inputs that go together: each a few hidden ones' mix and a little of its own, the columns of very unlike size)
        let k = 24;
        let mix: Vec<f32> = (0..k * c).map(|_| unit()).collect();
        let size: Vec<f32> = (0..c).map(|_| (0.8 * unit()).exp()).collect();
        let mut x = vec![0u16; t * c];
        for row in x.chunks_exact_mut(c) {
            let z: Vec<f32> = (0..k).map(|_| unit()).collect();
            for (j, v) in row.iter_mut().enumerate() {
                *v = crate::hb_codec::bf16(size[j] * ((0..k).map(|i| z[i] * mix[i * c + j]).sum::<f32>() / (k as f32).sqrt() + 0.5 * unit()));
            }
        }
        let w: Vec<u16> = (0..r * c).map(|_| crate::hb_codec::bf16(0.02 * unit())).collect();
        let xf: Vec<f32> = x.iter().map(|&v| crate::hb_codec::f32_of(v)).collect();
        let h64 = crate::hb_codec::gram(&xf, c, None);
        let k = Rounder::new(&dev, c)?;
        let (xb, wb, h, work) = (Buf::new(2 * t * c)?, Buf::new(2 * r * c)?, Buf::zeroed(4 * c * c)?, Buf::new(Rounder::room(r, c))?);
        xb.write(0, &x)?;
        wb.write(0, &w)?;
        // (in two calls, as a pass makes them: the sums go on)
        let half = t / 3;
        // SAFETY: buffers of the shapes above.
        unsafe {
            k.add(&dev, xb.ptr, half, c, h.ptr)?;
            k.add(&dev, xb.ptr + (2 * half * c) as u64, t - half, c, h.ptr)?;
        }
        dev.sync()?;
        let mut got = vec![0f32; c * c];
        h.read(0, &mut got)?;
        let most = (0..c).map(|i| h64[i * c + i]).fold(0f64, f64::max);
        let far = (0..c).flat_map(|i| (i..c).map(move |j| (i, j))).map(|(i, j)| (got[i * c + j] as f64 - h64[i * c + j]).abs()).fold(0f64, f64::max) / most;
        bad += (far > 1e-5) as usize;
        println!("  {r} x {c}, {t} inputs: their sums {far:.1e} off{}", if far > 1e-5 { "   FAIL" } else { "" });
        if !k.factor(&dev, &h, c)? {
            println!("    no factor   FAIL");
            bad += 1;
            continue;
        }
        for (bits, by_rows) in [(6u32, false), (5, false), (4, false), (6, true), (4, true)] {
            if by_rows && !r.is_multiple_of(32) {
                continue;
            }
            let round = |plain: bool| k.round(&dev, &h, wb.ptr, (r, c), bits, by_rows, plain, &work);
            let (gp, gc) = (round(true)?, round(false)?);
            let (hp, hc) = (on_host(&h64, &w, c, bits, by_rows, true), on_host(&h64, &w, c, bits, by_rows, false));
            let (Some(hp), Some(hc)) = (hp, hc) else { return err("the processor's solver found no factor") };
            let same = gp.codes == hp.codes && gp.scales == hp.scales;
            let (of_plain, of_cal) = ((gp.loss / hp.loss - 1.0).abs(), (gc.loss / hc.loss - 1.0).abs());
            let alike = gc.codes.iter().zip(&hc.codes).filter(|(a, b)| a == b).count() as f64 / gc.codes.len() as f64;
            let fell = gc.loss < 0.9 * gp.loss;
            let ok = same && of_plain < 1e-3 && of_cal < 1e-2 && fell;
            bad += !ok as usize;
            println!(
                "    {bits} bits{}: the plain fit {}, its loss {of_plain:.1e} off; calibrated {:.3} of it, {of_cal:.1e} off the processor's, {:.2}% of the codes the same{}",
                if by_rows { " by rows" } else { "" },
                if same { "the packer's to the bit" } else { "NOT the packer's" },
                gc.loss / gp.loss,
                100.0 * alike,
                if ok { "" } else { "   FAIL" }
            );
        }
        if c > 2 * STEP {
            // (the factor's rows of the first step made zeros past the step itself: its errors reach nothing after it)
            let mut v = vec![0f32; c];
            for i in 0..STEP {
                h.read(4 * i * c, &mut v)?;
                v[STEP..].fill(0.0);
                h.write(4 * i * c, &v)?;
            }
            let g = k.round(&dev, &h, wb.ptr, (r, c), 4, false, false, &work)?;
            let hc = on_host(&h64, &w, c, 4, false, false).ok_or_else(|| Error("the processor's solver found no factor".into()))?;
            // (the loss the solver sums is of the factor it is given, so the codes are weighed by H itself)
            let cost = |o: &Rounded| weighed(&h64, &w, c, false, o);
            let (with, without) = (cost(&hc), cost(&g));
            let seen = without > 1.01 * with;
            bad += !seen as usize;
            println!(
                "    a step's errors carried to nothing, a planted mistake: {:.3} times the loss: {}",
                without / with,
                if seen { "seen" } else { "not seen   FAIL" }
            );
        }
    }
    if bad > 0 {
        return err(format!("calcheck: {bad} of its cases failed"));
    }
    println!("calcheck: every case holds");
    if a.has("time") {
        times(&dev)?;
    }
    Ok(())
}

/// The sum over the rows of d H d^T for the codes and scales of W [r, c] (`Rounded`'s order), d each weight less its code's value.
fn weighed(h: &[f64], w: &[u16], c: usize, by_rows: bool, o: &Rounded) -> f64 {
    let r = w.len() / c;
    let of = |n: usize, j: usize| if by_rows { j * r + n } else { n * c + j };
    let value = |i: usize| crate::hb_codec::f32_of(glyd_gpu::pack::code_value(o.codes[i], o.scales[i / 32]));
    let mut sum = 0.0;
    for (n, row) in w.chunks_exact(c).enumerate() {
        let d: Vec<f64> = (0..c).map(|j| (crate::hb_codec::f32_of(row[j]) - value(of(n, j))) as f64).collect();
        for i in 0..c {
            sum += d[i] * (0..c).map(|j| h[i * c + j] * d[j]).sum::<f64>();
        }
    }
    sum
}

/// The time of the sums, the factor and the rounding at shapes that models have (columns, rows): an expert's two, and a dense layer's.
fn times(dev: &Dev) -> Result<()> {
    println!("  columns   rows   sums of 4,096 inputs ms   factor ms   rounding ms");
    for (c, r) in [(512usize, 2048usize), (2048, 1024), (2560, 8192), (6144, 8192), (24576, 6144)] {
        let k = Rounder::new(dev, c)?;
        let n = 4096;
        let (x, h, w, work) = (Buf::zeroed(2 * n * c)?, Buf::zeroed(4 * c * c)?, Buf::zeroed(2 * r * c)?, Buf::new(Rounder::room(r, c))?);
        // (values of no meaning, but not zeros: a column's own beside a common one)
        let row: Vec<u16> =
            (0..n * c).map(|i| crate::hb_codec::bf16((((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 16777216.0 - 0.5) * 2.0)).collect();
        x.write(0, &row)?;
        w.write(0, &row[..(r * c).min(n * c)])?;
        let t = std::time::Instant::now();
        for _ in 0..4 {
            // SAFETY: buffers of these shapes.
            unsafe { k.add(dev, x.ptr, n, c, h.ptr)? };
        }
        dev.sync()?;
        let sums = t.elapsed().as_secs_f64() * 250.0;
        let t = std::time::Instant::now();
        let held = k.factor(dev, &h, c)?;
        let factor = t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let o = k.round(dev, &h, w.ptr, (r, c), 4, false, false, &work)?;
        println!("  {c:7} {r:6}   {sums:23.2}   {factor:9.1}   {:11.1}   (factor {held}, loss {:.3e})", t.elapsed().as_secs_f64() * 1e3, o.loss);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hb_codec::{bf16, f32_of};

    /// With inputs that do not go together (H the identity) nothing is to be made up for: the calibrated codes are the plain ones, which are the packer's own at six and four bits.
    #[test]
    fn inputs_that_do_not_go_together_give_the_plain_codes() {
        let c = 128;
        let mut h = vec![0f64; c * c];
        (0..c).for_each(|i| h[i * c + i] = 1.0);
        let w: Vec<u16> = (0..64 * c).map(|i| bf16(((i * 7919 % 1009) as f32 / 1009.0 - 0.5) * 0.1)).collect();
        for bits in [6, 5, 4] {
            let (plain, cal) = (on_host(&h, &w, c, bits, true, true).unwrap(), on_host(&h, &w, c, bits, true, false).unwrap());
            assert!(plain.codes == cal.codes && plain.scales == cal.scales, "{bits} bits by rows");
            if bits != 5 {
                let t = glyd_gpu::pack::transpose(&w, 64, c);
                let (a, b) = (glyd_gpu::pack::pack_rows(bits, &t, c, 64), glyd_gpu::pack::pack_rows_runs_checked(bits, &cal.codes, &cal.scales, c, 64));
                assert_eq!(a.expect("a row layout"), b.expect("the codes' row layout"), "{bits} bits by rows");
            }
            let (plain, cal) = (on_host(&h, &w, c, bits, false, true).unwrap(), on_host(&h, &w, c, bits, false, false).unwrap());
            assert!(plain.codes == cal.codes && plain.scales == cal.scales, "{bits} bits");
            let pack = match bits {
                6 => (glyd_gpu::pack::pack_int6(&w, 64, c), glyd_gpu::pack::pack_int6_runs_checked(&cal.codes, &cal.scales, 64, c)),
                4 => (glyd_gpu::pack::pack_int4(&w, 64, c), glyd_gpu::pack::pack_int4_runs_checked(&cal.codes, &cal.scales, 64, c)),
                _ => continue,
            };
            let (Some(a), Some(b)) = pack else { panic!("{bits} bits do not pack") };
            assert!(a.data == b.data && a.blocks == b.blocks, "{bits} bits");
        }
    }

    /// Inputs that do: the calibrated codes cost less of what the products are, by H itself and by the sum the solver keeps, which are one number.
    #[test]
    fn calibrated_codes_cost_less_than_the_plain_ones() {
        let (c, r, t) = (192usize, 32usize, 400usize);
        let x: Vec<f32> = (0..t * c).map(|i| ((i / c * 31 + i % c / 5 * 17) % 101) as f32 / 101.0 - 0.5 + ((i * 7919) % 997) as f32 / 9970.0).collect();
        let h = crate::hb_codec::gram(&x, c, None);
        let w: Vec<u16> = (0..r * c).map(|i| bf16((((i * 104_729) % 7919) as f32 / 7919.0 - 0.5) * 0.05)).collect();
        for (bits, by_rows) in [(6, false), (5, false), (4, false), (6, true), (5, true), (4, true)] {
            let (plain, cal) = (on_host(&h, &w, c, bits, by_rows, true).unwrap(), on_host(&h, &w, c, bits, by_rows, false).unwrap());
            assert!(cal.loss < 0.8 * plain.loss, "{bits} bits: {} for {}", cal.loss, plain.loss);
            let cost = |o: &Rounded| weighed(&h, &w, c, by_rows, o);
            assert!(cost(&cal) < 0.9 * cost(&plain), "{bits} bits");
            // (every value a code times its run's scale, within the ends the width has)
            let (lo, q) = glyd_gpu::pack::code_ends(bits);
            assert!(cal.codes.iter().all(|&v| (lo..=q).contains(&(v as f32))) && cal.scales.iter().all(|&s| f32_of(s).is_finite()));
        }
    }

    fn target(layer: usize, cols: usize, expert: Option<(usize, usize, bool)>) -> Target {
        Target { at: 0, name: format!("{layer}.{cols}.{expert:?}"), rows: 64, cols, bits: 4, by_rows: false, layer, expert }
    }

    /// A pass takes whole layers, as many as the room for their sums and their experts' inputs holds, and one at least; an expert's second matrix takes no room of its own, for its inputs are
    /// made of the first's.
    #[test]
    fn a_pass_takes_whole_layers_up_to_its_room() {
        let layer =
            |l: usize| vec![target(l, 128, None), target(l, 256, Some((l, 0, false))), target(l, 64, Some((l, 0, true))), target(l, 256, Some((l, 1, false)))];
        let all: Vec<Target> = (0..5).flat_map(layer).collect();
        let (sums, inputs) = (4 * 128 * 128, 2 * 1000 * 256);
        assert_eq!(windows(&all, 1000, usize::MAX, usize::MAX), std::iter::once(0..20).collect::<Vec<_>>());
        assert_eq!(windows(&all, 1000, 2 * sums, usize::MAX), [0..8, 8..16, 16..20]);
        assert_eq!(windows(&all, 1000, usize::MAX, 3 * inputs), [0..12, 12..20]);
        assert_eq!(windows(&all, 1000, 0, 0), [0..4, 4..8, 8..12, 12..16, 16..20]);
        assert!(windows(&[], 1000, 1, 1).is_empty());
    }

    /// A shared expert's matrices that the block's own kernels multiply by take the block's inputs; those the executor multiplies by, and a layer of two blocks', stay products.
    #[test]
    fn a_shared_expert_of_the_blocks_own_takes_every_row() {
        use crate::{pack::Own, parts::Part};
        let shaped =
            |layer: usize, name: &str, rows: usize, cols: usize| Target { at: 0, name: name.into(), rows, cols, bits: 4, by_rows: false, layer, expert: None };
        let expert = |layer: usize, moe: usize| Target { expert: Some((moe, 0, false)), ..target(layer, 128, None) };
        let of =
            |layer: usize, moe: usize| [shaped(layer, &format!("{layer}.up"), 512, 128), shaped(layer, &format!("{layer}.down"), 128, 256), expert(layer, moe)];
        let mut all: Vec<Target> = [of(1, 0), of(2, 1), of(3, 2)].into_iter().flatten().collect();
        all.push(expert(3, 3));
        all.push(shaped(1, "1.q", 128, 128));
        let kinds: BTreeMap<String, (usize, Own)> = all
            .iter()
            .filter(|t| t.expert.is_none())
            .map(|t| (t.name.clone(), (t.layer, Own::Rest(if t.name == "1.q" { Part::Attention } else { Part::Shared }))))
            .collect();
        let got = with_shared(all, &kinds, &|n| n.starts_with("2."));
        let as_shared: Vec<_> = got.iter().filter_map(|t| t.expert.filter(|e| e.1 == SHARED).map(|e| (t.name.as_str(), e.0, e.2))).collect();
        assert_eq!(as_shared, [("1.up", 0, false), ("1.down", 0, true)]);
    }

    /// What keeps the nearest codes is said with its cause: an expert that no token chose is no fault, and a matrix whose inputs the pass lost is named.
    #[test]
    fn what_keeps_the_nearest_codes_is_said_with_its_cause() {
        assert!(Sum { rounded: 8, ..Sum::default() }.left(8).is_empty());
        let one = Sum { unchosen: BTreeSet::from([(1, 7)]), idle: 2, ..Sum::default() }.left(256);
        assert_eq!(
            one,
            ["1 of the 256 experts was chosen by no token of the texts, so its 2 matrices keep the nearest codes, as in a pack without --calibrate"]
        );
        let names: Vec<String> = (0..6).map(|i| format!("layers.{i}.q_proj")).collect();
        let both = Sum { unchosen: BTreeSet::from([(1, 2), (9, 131)]), idle: 4, plain: names, ..Sum::default() }.left(10240);
        assert_eq!(both.len(), 2, "{both:?}");
        assert!(both[0].starts_with("2 of the 10240 experts were chosen by no token of the texts, so their 4 matrices keep"), "{}", both[0]);
        assert!(
            both[1].starts_with("6 matrices that were to be calibrated keep the nearest codes") && both[1].ends_with("layers.3.q_proj and 2 more"),
            "{}",
            both[1]
        );
    }

    #[test]
    fn each_expert_has_the_rows_that_took_it() {
        let t = Taken { width: 1, k: 2, x: vec![0; 3], ids: vec![2, 0, 0, 1, 2, 9] };
        assert_eq!(t.rows(4), [vec![0, 1], vec![1], vec![0, 2], vec![]]);
        assert!(Taken::default().rows(2).iter().all(Vec::is_empty));
    }

    /// The saver waits for a matrix's codes, is given none for one that will have none, and is not left waiting where the rounding ends or fails.
    #[test]
    fn the_saver_gets_each_matrix_its_codes_and_is_not_left_waiting() {
        use glyd_gpu::save::Codes;
        let due = |names: &[&str]| Ready {
            due: names.iter().map(|n| n.to_string()).collect(),
            made: Mutex::default(),
            changed: Condvar::new(),
            record: Mutex::new(Value::Null),
        };
        let ask = |r: &Ready, n: &str| r.of(&[n.to_string()], &[2], 32, Layout::Int4);
        let r = due(&["a", "b", "c", "d"]);
        assert!(ask(&r, "the embedding").unwrap().is_none());
        std::thread::scope(|s| {
            let got = s.spawn(|| {
                (ask(&r, "a").unwrap(), ask(&r, "b").unwrap(), ask(&r, "c").unwrap_err().to_string(), ask(&r, "d").unwrap_err().to_string(), r.record())
            });
            r.put("a", Some((vec![1; 64], vec![2; 2]))).unwrap();
            r.put("b", None).unwrap();
            r.put("c", Some((vec![1; 32], vec![2; 1]))).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            *r.record.lock().unwrap() = Value::from("done");
            drop(Ends(&r));
            let (a, b, c, d, record) = got.join().unwrap();
            assert_eq!((a, b), (Some((vec![1; 64], vec![2; 2])), None));
            assert!(c.contains("32 codes") && d.contains("the rounding ended"), "{c}; {d}");
            assert_eq!(record, Value::from("done"));
        });
        // (and the rounding stops where the saver has)
        let r = due(&["a"]);
        r.end("no room");
        assert!(r.put("a", None).unwrap_err().msg.contains("no room"));
    }
}
