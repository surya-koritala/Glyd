//! A pass's products by the model's own matrices, held for `sumcheck` (src/logits/sums.rs): the rows each one read, what it gave, and the kernels that ran it. The same rows can be laid in the place of
//! a later run's, so that two ways of making a product are held to the same sums, whatever the layers before it gave. Or those of its draft model's passes (`Dyn::hold_drafts`): by the draft model's own
//! matrices, and by the LM head it shares with the model.

use super::{Dyn, Mat};
use crate::ffi::{err, Error, Result};
use crate::gpu_ops::GpuOps;
use std::sync::Mutex;

/// The inputs of a row that are laid to zero, of a hundred, in the order a product is held on them: many of a gated layer's inputs are zero or next to it, whose products lose nothing where a sum is cut, so that a
/// kernel may be right on a model's own rows and not on those of another. The rows as they came are last, so that a pass goes on with what it gave itself.
pub(crate) const ZEROS: [usize; 3] = [90, 99, 0];

/// Input `i` of a product's rows laid to zero, where `of` in a hundred are.
fn laid_to_zero(i: usize, of: usize) -> bool {
    ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33) % 100 < of as u64
}

/// Where the numbers of a draft model's matrices begin, past every one of the model's (`Held::mat`).
const DRAFTS: usize = 1 << 32;

/// A product held.
#[derive(Clone, Default, PartialEq, Debug)]
pub(crate) struct Held {
    /// The matrix's place in the model's description (a draft model's: in its own, from `DRAFTS` on), and its first tensor's name.
    pub mat: usize,
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// The rows of the pass, x [m, cols] and y [m, rows] (bf16); of the LM head's product, whose sums are not rounded to 16 bits, `floats` [m, rows] in y's place.
    pub m: usize,
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub floats: Vec<f32>,
    /// The kernels that ran, by name, and each one's blocks.
    pub kernels: Vec<(String, usize)>,
    /// How many of a hundred of the pass's own inputs were laid to zero (`ZEROS`).
    pub zeros: usize,
    /// The values that are others where the same rows lie in other places of the pass, and those of every second row that are others beside other rows (`Products::turned`).
    pub moved: [usize; 2],
}

impl Held {
    /// Whether it is the LM head's, whose values are floats.
    pub fn head(&self) -> bool {
        !self.floats.is_empty()
    }
}

/// What is asked of the passes, and what they gave.
#[derive(Default)]
struct Asked {
    layers: Vec<usize>,
    /// The model's own LM head too.
    head: bool,
    /// A draft model's matrices, each by where it lies, its number and its name: every product by one of them is held.
    drafts: Vec<(usize, usize, String)>,
    /// Whether nothing is held for now (`Products::rest`).
    rests: bool,
    /// The inputs to lay in, in the order the products come (none: each product reads its own).
    given: Vec<Held>,
    /// Whether the products are held on all of `ZEROS`, and not on the rows as they came alone.
    zeros: bool,
    /// Whether a product is made again with its rows in other places, and beside other rows.
    turned: bool,
    held: Vec<Held>,
    /// The products of the layers asked for that are not by one packed or plain matrix on this GPU, by name.
    left: Vec<String>,
}

/// What a part of a pass was that launched kernels (`Part::of`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Of {
    /// A product by a matrix of (rows, columns), `lossless` in the 12-bit layout; or the LM head's, by such a matrix.
    Product {
        rows: usize,
        cols: usize,
        lossless: bool,
    },
    Head {
        rows: usize,
        cols: usize,
    },
    /// A mixture's block but its shared expert's products.
    Experts,
    Attention,
}

/// A part of a pass and the kernels it launched, by name (`Products::hear`).
#[derive(Clone, Debug)]
pub struct Launched {
    pub of: Of,
    /// The rows of its launch, which a pass may have more of: those of a last layer are read alone.
    pub m: usize,
    pub kernels: Vec<String>,
}

/// The holding of a model's products, off until a check begins it; and which kernels ran them, said on stderr where a development build's GLYD_ENGINE_NAME_PRODUCTS is set, or kept for a check (`hear`).
pub(crate) struct Products {
    asked: Mutex<Option<Asked>>,
    /// What was said (None: nothing is).
    said: Option<Mutex<std::collections::BTreeSet<String>>>,
    /// Whether a check hears the parts of the passes, and those it has heard.
    hears: std::sync::atomic::AtomicBool,
    heard: Mutex<Vec<Launched>>,
}

impl Default for Products {
    fn default() -> Products {
        Products {
            asked: Mutex::default(),
            said: crate::tune!("GLYD_ENGINE_NAME_PRODUCTS").map(|_| Mutex::default()),
            hears: Default::default(),
            heard: Mutex::default(),
        }
    }
}

/// The row counts said together: of a step's few rows, of the counts the kernels part at, and past them by the doubled count.
fn counts_of(m: usize) -> (usize, usize) {
    const TO: [usize; 7] = [1, 4, 8, 16, 32, 48, 64];
    match TO.iter().position(|&t| m <= t) {
        Some(0) => (1, 1),
        Some(k) => (TO[k - 1] + 1, TO[k]),
        None => (m.next_power_of_two() / 2 + 1, m.next_power_of_two()),
    }
}

impl Products {
    /// Whether the products of `layer` are asked for.
    pub(super) fn asks(&self, layer: usize) -> bool {
        self.with(|a| a.as_ref().is_some_and(|a| a.layers.contains(&layer)))
    }

    /// A product of a layer asked for that is not looked at, by name.
    pub(super) fn leave(&self, name: String) {
        self.with(|a| a.iter_mut().for_each(|a| a.left.push(name.clone())));
    }

    fn with<R>(&self, f: impl FnOnce(&mut Option<Asked>) -> R) -> R {
        f(&mut self.asked.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn named(&self) -> bool {
        self.said.is_some() || self.hears.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the parts of the passes from here on are kept with their kernels, which are then no longer among those of a `launched_in` around them; and those kept so far.
    pub fn hear(&self, on: bool) -> Vec<Launched> {
        self.hears.store(on, std::sync::atomic::Ordering::Relaxed);
        std::mem::take(&mut *self.heard.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A line said the first time it comes.
    fn say(&self, line: String) {
        if let Some(said) = &self.said {
            if said.lock().unwrap_or_else(|e| e.into_inner()).insert(line.clone()) {
                eprintln!("glyd-engine: {line}");
            }
        }
    }

    pub fn on(&self) -> bool {
        self.with(|a| a.as_ref().is_some_and(|a| !a.rests))
    }

    /// Whether the passes from here on are run as if no product were held, until this is taken back.
    pub fn rest(&self, on: bool) {
        self.with(|a| a.iter_mut().for_each(|a| a.rests = on));
    }

    /// How many products were held so far.
    pub fn count(&self) -> usize {
        self.with(|a| a.as_ref().map_or(0, |a| a.held.len()))
    }

    /// The number and the name of `w` where it is a draft model's own.
    fn draft_of(&self, w: &Mat) -> Option<(usize, String)> {
        let at = w as *const Mat as usize;
        self.with(|a| a.as_ref().and_then(|a| a.drafts.iter().find(|d| d.0 == at)).map(|d| (d.1, d.2.clone())))
    }

    /// The products of `layers`, and with `head` those of the LM head, in the passes from here on, on the inputs `given` where there are any.
    pub fn begin(&self, layers: &[usize], head: bool, given: Vec<Held>) {
        self.with(|a| *a = Some(Asked { layers: layers.to_vec(), head, given, ..Asked::default() }));
    }

    /// Whether the products of the passes from here on are held with a part of their inputs laid to zero too.
    pub fn zeros(&self, on: bool) {
        self.with(|a| a.iter_mut().for_each(|a| a.zeros = on));
    }

    /// Whether the products of the passes from here on are made again with their rows in other places, and with every second row beside other rows (`Held::moved`).
    pub fn turned(&self, on: bool) {
        self.with(|a| a.iter_mut().for_each(|a| a.turned = on));
    }

    /// The holding ended: the products, and the names of those that were not looked at.
    pub fn end(&self) -> (Vec<Held>, Vec<String>) {
        self.with(|a| a.take()).map(|a| (a.held, a.left)).unwrap_or_default()
    }
}

/// The layer a tensor's name says it is of (`...layers.12.mlp...`).
fn layer_of(name: &str) -> Option<usize> {
    let (_, rest) = name.split_once("layers.")?;
    rest.split('.').next()?.parse().ok()
}

impl Dyn {
    /// `run`, which makes the product y [m, rows] = x [m, cols] by `w` (`lin_as`, or a launch that makes another one with it), held where `products` asks for the matrix's layer.
    ///
    /// # Safety
    /// As `lin`.
    pub(super) unsafe fn lin_held(&self, w: &Mat, (x, m, y): (u64, usize, u64), run: &dyn Fn() -> Result<()>) -> Result<()> {
        if let Some(at) = self.products.draft_of(w) {
            // SAFETY: as the caller's.
            return self.hold_own(w, at, (x, m, y), false, run);
        }
        let mat = self.big.mats.iter().position(|v| std::ptr::eq(v, w));
        let name = mat.and_then(|k| self.big.d.mats[k].members.iter().find(|n| layer_of(n).is_some()).cloned());
        let (Some(mat), Some(name)) = (mat, name) else { return run() };
        let layer = layer_of(&name);
        if !layer.is_some_and(|l| self.products.asks(l)) {
            return run();
        }
        // SAFETY: as the caller's.
        self.hold_own(w, (mat, name), (x, m, y), false, run)
    }

    /// `lin_wide_as`, held where `products` asks for the LM head and `w` is the model's own, or where it is a draft model's.
    ///
    /// # Safety
    /// As `lin_wide`.
    pub(super) unsafe fn head_held(&self, w: &Mat, x: u64, m: usize, y: u64, guess: bool) -> Result<()> {
        if let Some(at) = self.products.draft_of(w) {
            // SAFETY: as the caller's.
            return self.hold_own(w, at, (x, m, y), true, &|| unsafe { self.lin_wide_as(w, x, m, y, guess) });
        }
        let lm = self.big.d.lm;
        if !std::ptr::eq(&self.big.mats[lm], w) || !self.products.with(|a| a.as_ref().is_some_and(|a| a.head)) {
            return self.lin_wide_as(w, x, m, y, guess);
        }
        // SAFETY: as the caller's.
        self.hold_own(w, (lm, self.head_name()), (x, m, y), true, &|| unsafe { self.lin_wide_as(w, x, m, y, guess) })
    }

    /// The name of the LM head's matrix, its first tensor's.
    pub(crate) fn head_name(&self) -> String {
        self.big.d.mats[self.big.d.lm].members.first().cloned().unwrap_or_default()
    }

    /// `hold` of one of the model's or its draft model's own matrices, where it is whole on this GPU and its rows can be read back; else its name is kept among those not looked at.
    ///
    /// # Safety
    /// As `lin`.
    unsafe fn hold_own(&self, w: &Mat, at: (usize, String), xmy: (u64, usize, u64), head: bool, run: &dyn Fn() -> Result<()>) -> Result<()> {
        let whole = match w {
            Mat::Packed(p) => p.tp_rows == 0,
            Mat::Dense(..) => true,
            Mat::F8(_) | Mat::Hb(_) => false,
        };
        if !whole {
            self.products.leave(at.1);
            return run();
        }
        self.hold(at, w.whole_shape(), xmy, head, run)
    }

    /// The product `run` of `m` rows, y [m, rows] = x [m, cols] by matrix `mat`, made on every kind of inputs asked for, and what it gave each time held. `head`: y is of floats.
    ///
    /// # Safety
    /// As `lin`: x and y are live device memory, and `run` reads the one and writes the other.
    pub(super) unsafe fn hold(
        &self,
        (mat, name): (usize, String),
        (rows, cols): (usize, usize),
        (x, m, y): (u64, usize, u64),
        head: bool,
        run: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        self.dev.sync()?;
        let zeros = self.products.with(|a| if a.as_ref().is_some_and(|a| a.zeros) { &ZEROS[..] } else { &ZEROS[2..] });
        let mut own = vec![0; m * cols];
        crate::dev::read_dev(x, &mut own)?;
        for &zeros in zeros {
            let (y16, y32) = if head { (0, m * rows) } else { (m * rows, 0) };
            let mut h = Held {
                mat,
                name: name.clone(),
                rows,
                cols,
                m,
                x: own.clone(),
                y: vec![0; y16],
                floats: vec![0.0; y32],
                kernels: Vec::new(),
                zeros,
                moved: [0; 2],
            };
            h.x.iter_mut().enumerate().filter(|(i, _)| laid_to_zero(*i, zeros)).for_each(|(_, v)| *v = 0);
            let given = self.products.with(|a| {
                let a = a.as_ref().expect("on");
                (!a.given.is_empty()).then(|| a.given.get(a.held.len()).filter(|g| (g.mat, g.m, g.cols, g.zeros) == (mat, m, cols, zeros)).map(|g| g.x.clone()))
            });
            match given {
                Some(None) => return err(format!("{}: {m} rows, which is not the product held in its place before", h.name)),
                Some(Some(x)) => h.x = x,
                None => {}
            }
            crate::dev::copy_h2d_async(x, h.x.as_ptr() as *const _, h.x.len() * 2, self.dev.stream)?;
            self.dev.sync()?;
            crate::dev::kprof_start();
            let ran = run().and_then(|_| self.dev.sync());
            crate::dev::kprof_stop();
            h.kernels = crate::dev::kprof_blocks().into_iter().map(|(k, blocks)| (k, blocks as usize)).collect();
            h.kernels.sort();
            ran?;
            if head {
                crate::dev::read_dev(y, &mut h.floats)?;
            } else {
                crate::dev::read_dev(y, &mut h.y)?;
            }
            if zeros == 0 && self.products.with(|a| a.as_ref().is_some_and(|a| a.turned)) {
                h.moved = self.turned((&h.x, m), (x, y), rows * if head { 4 } else { 2 }, run)?;
            }
            self.products.with(|a| a.as_mut().expect("on").held.push(h));
        }
        Ok(())
    }

    /// `Held::moved` of the product `run`, whose `m` rows are `own` and lie at x, and whose values at y have `wide` bytes a row. Both are left as they were found.
    ///
    /// # Safety
    /// As `hold`.
    unsafe fn turned(&self, (own, m): (&[u16], usize), (x, y): (u64, u64), wide: usize, run: &dyn Fn() -> Result<()>) -> Result<[usize; 2]> {
        let cols = own.len() / m;
        let read = || -> Result<Vec<u8>> {
            let mut b = vec![0u8; m * wide];
            crate::dev::read_dev(y, &mut b)?;
            Ok(b)
        };
        let lay = |rows: &[u16]| -> Result<()> {
            crate::dev::copy_h2d_async(x, rows.as_ptr() as *const _, rows.len() * 2, self.dev.stream)?;
            self.dev.sync()
        };
        let was = read()?;
        // (row r in the place of row r + 5; then the rows of odd numbers those of half the pass further on)
        let turn = 5 % m;
        let mut turned = own.to_vec();
        turned.rotate_right(turn * cols);
        lay(&turned)?;
        run()?;
        self.dev.sync()?;
        let mut there = read()?;
        there.rotate_left(turn * wide);
        let mut beside = own.to_vec();
        (1..m).step_by(2).for_each(|r| {
            let from = (r + m / 2) % m;
            beside[r * cols..(r + 1) * cols].copy_from_slice(&own[from * cols..(from + 1) * cols]);
        });
        lay(&beside)?;
        run()?;
        self.dev.sync()?;
        let other = read()?;
        lay(own)?;
        crate::dev::copy_h2d_async(y, was.as_ptr() as *const _, was.len(), self.dev.stream)?;
        self.dev.sync()?;
        // (two bytes a value, or a float's halves)
        let apart = |a: &[u8], b: &[u8]| a.chunks(2).zip(b.chunks(2)).filter(|(a, b)| a != b).count();
        let rows = was.chunks(wide).zip(other.chunks(wide)).step_by(2);
        Ok([apart(&was, &there), rows.map(|(a, b)| apart(a, b)).sum()])
    }

    /// `run`, a product of `m` rows by `w`, and the kernels it launched said once for each shape, choice of kernels and span of row counts (GLYD_ENGINE_NAME_PRODUCTS): what a pass launched, or captured for its replays,
    /// and not what the rules of the choice say of it.
    pub(super) fn lin_named<R>(&self, w: &Mat, m: usize, run: impl FnOnce() -> Result<R>) -> Result<R> {
        let (rows, cols) = w.whole_shape();
        let lossless = matches!(w, Mat::Packed(p) if p.pack.is_twelve());
        self.launches_named(&format!("products by {rows} x {cols}"), Of::Product { rows, cols, lossless }, m, run)
    }

    /// `run`, whose launches are `what` for `m` rows, and the kernels it launched, said as `lin_named` says a product's.
    pub(super) fn launches_named<R>(&self, what: &str, of: Of, m: usize, run: impl FnOnce() -> Result<R>) -> Result<R> {
        if self.products.hears.load(std::sync::atomic::Ordering::Relaxed) {
            let (ran, kernels) = crate::dev::launched_apart(run);
            self.products.heard.lock().unwrap_or_else(|e| e.into_inner()).push(Launched { of, m, kernels });
            return ran;
        }
        let (ran, kernels) = crate::dev::launched_in(run);
        let (from, to) = counts_of(m);
        let whose = if self.dec.get() >= m { "rows that decode" } else { "rows, a prompt's among them" };
        self.products.say(format!("{what}, {from} to {to} {whose}: {}", if kernels.is_empty() { "no launch".to_string() } else { kernels.join(" + ") }));
        ran
    }

    /// Rows `at` to `at + n` of matrix `mat` of the model (past its own, a shared expert's: `Dyn::shared_mat`; from `DRAFTS` on its draft model's) as they stand for its weights (bf16), read back by way of `room` (n rows of it).
    pub(crate) fn weights_of(&self, mat: usize, at: usize, n: usize, room: &crate::dev::Buf) -> Result<Vec<u16>> {
        let of = mat.checked_sub(DRAFTS).map_or_else(|| self.big.mats.get(mat), |k| self.draft.as_ref().and_then(|d| d.p.mats.get(k)));
        let w = match of {
            Some(Mat::Packed(p)) => Ok(p),
            Some(w) => Err(w),
            None => Ok(self.shared_mat(mat).ok_or_else(|| Error(format!("no matrix {mat}")))?),
        };
        let cols = w.as_ref().map_or_else(|w| w.whole_shape().1, |p| p.pack.cols as usize);
        let mut out = vec![0u16; n * cols];
        // SAFETY: rows of the matrix, which the model holds; `room` takes them, and the stream is waited for before it is read.
        unsafe {
            match w {
                Ok(p) => {
                    self.lib.unpack(&p.pack, at as i64, n as i64, room.ptr, self.dev.stream)?;
                    self.dev.sync()?;
                    crate::dev::read_dev(room.ptr, &mut out)?;
                }
                Err(Mat::Dense(b, ..)) => crate::dev::read_dev(b.ptr + (at * cols * 2) as u64, &mut out)?,
                Err(_) => return err(format!("matrix {mat}: its rows are not unpacked")),
            }
        }
        Ok(out)
    }

    /// The holding of the products of this engine's draft model or draft head begun: every one by its own matrices, and those of the LM head, on the inputs `given` where there are any; of the passes that `Products::rest`
    /// leaves in, which are to be the draft model's own (the model's steps read its LM head too). The names of the matrices.
    pub(crate) fn hold_drafts(&self, given: Vec<Held>) -> Result<Vec<String>> {
        let p = &self.draft.as_ref().ok_or_else(|| Error("the products of no draft model".into()))?.p;
        let named = |k: usize| p.d.mats[k].members.first().cloned().unwrap_or_else(|| format!("matrix {k}"));
        // (the tables it reads by row are no products, nor has it a head of its own where it reads the model's)
        let shared = matches!(p.d.first, super::Op::MtpIn { .. });
        let own = |&k: &usize| if k == p.d.lm { !shared } else { k != p.d.embed };
        let drafts: Vec<_> = (0..p.mats.len()).filter(own).map(|k| (&p.mats[k] as *const Mat as usize, DRAFTS + k, named(k))).collect();
        let names = drafts.iter().map(|d| d.2.clone()).collect();
        self.products.with(|a| *a = Some(Asked { head: true, given, drafts, rests: true, ..Asked::default() }));
        Ok(names)
    }

    /// The holding of this model's products (`Products::begin`, `Products::end`).
    pub(crate) fn products(&self) -> std::sync::Arc<Products> {
        self.products.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_many_inputs_are_laid_to_zero_as_are_asked() {
        for of in ZEROS {
            let n = (0..100_000).filter(|&i| laid_to_zero(i, of)).count();
            assert!(n.abs_diff(1000 * of) < 300, "{n} of 100,000 for {of} in a hundred");
        }
    }

    #[test]
    fn no_product_is_held_while_they_rest() {
        let p = Products::default();
        assert!(!p.on());
        p.begin(&[0], true, Vec::new());
        assert!(p.on() && p.asks(0));
        p.rest(true);
        assert!(!p.on());
        p.rest(false);
        assert!(p.on() && p.count() == 0);
        p.end();
        assert!(!p.on());
    }

    #[test]
    fn every_row_count_is_said_in_one_span() {
        let (mut spans, mut last) = (Vec::new(), 0);
        for m in 1..=2048 {
            let (from, to) = counts_of(m);
            assert!((from..=to).contains(&m) && counts_of(from) == (from, to) && counts_of(to) == (from, to), "{m}: {from} to {to}");
            if from != last {
                spans.push((from, to));
                last = from;
            }
        }
        assert_eq!(spans, [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2048)]);
    }

    #[test]
    fn a_tensors_name_says_its_layer() {
        assert_eq!(layer_of("model.language_model.layers.12.mlp.down_proj.weight"), Some(12));
        assert_eq!(layer_of("backbone.layers.0.mixer.in_proj.weight"), Some(0));
        assert_eq!(layer_of("model.embed_tokens.weight"), None);
        assert_eq!(layer_of("model.layers.norm.weight"), None);
    }
}
