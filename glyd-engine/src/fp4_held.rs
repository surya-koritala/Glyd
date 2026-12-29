//! A release's NVFP4 and MXFP4 matrices held on the GPU as released, their four-bit codes and their block scales, and multiplied by the block-scaled FP4
//! matrix instruction of NVIDIA's consumer Blackwell GPUs (kernels/fp4_blocks.cu), in place of the bf16 they decode to (src/quantized.rs).
//!
//! That instruction multiplies FP4 by FP4, so the input of a product is rounded to FP4 as well. It is offered only where the release's own
//! quantization config asks for that rounding (`asks`); a release whose weights alone are quantized keeps its products in bf16, which is what it asks for.
//! The values: a weight is `e2m1(code) x scale x the matrix's own scale`, a run of 16 (NVFP4) or 32 (MXFP4) of a row to a scale, and so is an input
//! (`round_row`), whose runs' scales are made from the row itself. A product's sum is of those values' exact products, added in fp32.
//!
//! Development builds alone: `GLYD_ENGINE_FP4=blocks` turns it on, with kernels built for `120f` (`GLYD_ENGINE_ARCHS`), on a GPU of compute capability 12.0
//! or 12.1 (`refused` says why not elsewhere). Every other run decodes, as before. `quantized::resolve` notes the release for the directory it makes of it
//! (`note`), the loader packs a matrix from the release where every tensor of it is held (`packed`), and the planner counts the same matrices at the same
//! bytes (`Held::item_bytes`, `Held::table`): one rule, `Held::ranges`.

use crate::ffi::{err, Error, Result, Words};
use crate::formats::{e8m0, E2M1};
use crate::quantized::{From, Out};
use crate::weights::{member_rows, Packed, ZERO_ROWS};
use glyd_gpu::fp8::e4m3;
use glyd_gpu::json::Value;
use glyd_gpu::safetensors::Checkpoint;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The rows of a row block, whose matrix's own scale is one number.
const ROWS: usize = 64;
/// The rows and columns of a step: the first operand of one instruction, 512 bytes of codes.
const TILE: usize = 16;
const STEP: usize = 64;
const STEP_BYTES: usize = TILE * STEP / 2;
/// The bytes of the pack's third buffer, which no kernel reads.
const BASE_BYTES: usize = 16;

/// A release's four-bit float form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    /// Runs of 16 of a row, an E4M3 scale each, and an fp32 scale of the whole matrix.
    Nvfp4,
    /// Runs of 32 of a row, a power of two each (E8M0).
    Mxfp4,
}

impl Form {
    /// The values of a run.
    pub(crate) fn run(self) -> usize {
        match self {
            Form::Nvfp4 => 16,
            Form::Mxfp4 => 32,
        }
    }

    /// The form's number in the second word of its pack.
    pub(crate) fn of_word(w: u32) -> Option<Form> {
        [Form::Nvfp4, Form::Mxfp4].get(w as usize).copied()
    }

    fn word(self) -> u32 {
        (self == Form::Mxfp4) as u32
    }

    fn name(self) -> &'static str {
        match self {
            Form::Nvfp4 => "NVFP4",
            Form::Mxfp4 => "MXFP4",
        }
    }

    /// The bytes of `m` rows of `cols` inputs rounded to the form: their codes, then their scales.
    pub(crate) fn row_bytes(self, cols: usize) -> usize {
        cols / 2 + cols / self.run()
    }

    fn of(from: &From) -> Option<Form> {
        match from {
            From::Nvfp4 | From::CtNvfp4 => Some(Form::Nvfp4),
            From::CtMxfp4 => Some(Form::Mxfp4),
            _ => None,
        }
    }
}

/// The bytes before a pack's scales: a row block's own scale and its input's, two floats each, to a whole 128.
pub(crate) fn table_bytes(rows: usize) -> usize {
    (rows / ROWS * 8).next_multiple_of(128)
}

/// Whether the kernels read a matrix of `rows` x `cols`: whole row blocks of whole steps.
pub(crate) fn takes(rows: usize, cols: usize) -> bool {
    rows > 0 && cols > 0 && rows.is_multiple_of(ROWS) && cols.is_multiple_of(STEP)
}

/// Why a GPU of compute capability `cc` does not multiply by these blocks, with kernels built for it (`built`) or not; None where it does.
pub(crate) fn refused(cc: (i32, i32), built: bool) -> Option<String> {
    match cc {
        (12, 0 | 1) if built => None,
        (12, 0 | 1) => Some("this build has no kernels of the block-scaled FP4 instruction (they are built with 120f in GLYD_ENGINE_ARCHS)".into()),
        (10 | 11, _) => {
            Some(format!("compute capability {}.{} multiplies FP4 blocks by another instruction, which the engine has no kernels for yet", cc.0, cc.1))
        }
        _ => Some(format!("a GPU of compute capability {}.{} has no block-scaled FP4 instruction (12.0 and 12.1 have it)", cc.0, cc.1)),
    }
}

/// `refused` of every GPU this computer shows.
fn refused_here() -> Option<String> {
    if cfg!(target_os = "macos") || crate::vendor::here().vendor != crate::plan::Vendor::Nvidia {
        return Some("no NVIDIA GPU is here".into());
    }
    let n = crate::dev::Dev::count().unwrap_or(0);
    if n == 0 {
        return Some("no NVIDIA GPU is here".into());
    }
    (0..n).find_map(|i| match crate::dev::Dev::seen(i) {
        Ok(on) => refused(on.cc, cfg!(fp4_blocks) && crate::fold::on()),
        Err(e) => Some(e.msg),
    })
}

/// Whether this run asks for the blocks.
pub(crate) fn asked() -> bool {
    crate::tune!("GLYD_ENGINE_FP4").as_deref() == Some("blocks")
}

/// Whether the config of a release asks for a product's input rounded to FP4 as its weights of `form` are; Err: what it says instead.
///
/// compressed-tensors: every group of the form names it (`input_activations`: float, 4 bits, symmetric, runs of 16 whose own scales are made from the
/// row and whose matrix's is stored, or runs of 32 all made from the row). ModelOpt: the algorithm `NVFP4` (`W4A16_NVFP4` is the weights' alone).
pub(crate) fn asks(form: Form, config: &Value, hf_quant: Option<&Value>) -> std::result::Result<(), String> {
    let block = |v: &Value| v.get("quantization_config").filter(|q| q.as_object().is_some()).cloned();
    let q = block(config)
        .or_else(|| config.get("text_config").and_then(block))
        .or_else(|| hf_quant.and_then(|h| h.get("quantization").or(Some(h)).cloned()))
        .ok_or("its config names no quantization")?;
    let word = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    let alone = |f: Form| format!("the release's config quantizes the weights alone ({}), so its products' input stays in 16 bits", f.name());
    if let Some(algo) = q.get("quant_algo").and_then(Value::as_str) {
        return if form == Form::Nvfp4 && algo.eq_ignore_ascii_case("NVFP4") { Ok(()) } else { Err(alone(form)) };
    }
    let groups = q.get("config_groups").and_then(Value::as_object).ok_or("its config names no groups of matrices")?;
    let top = word(&q, "format");
    let (name, strategy, dynamic) = match form {
        Form::Nvfp4 => ("nvfp4-pack-quantized", "tensor_group", "local"),
        Form::Mxfp4 => ("mxfp4-pack-quantized", "group", "true"),
    };
    let mut any = false;
    for (_, g) in groups {
        let f = word(g, "format");
        if (if f.is_empty() { &top } else { &f }) != name {
            continue;
        }
        any = true;
        let Some(a) = g.get("input_activations").filter(|a| a.as_object().is_some()) else { return Err(alone(form)) };
        let int = |k: &str| a.get(k).and_then(Value::as_i64);
        let how = match a.get("dynamic") {
            Some(Value::Bool(b)) => b.to_string(),
            _ => word(a, "dynamic"),
        };
        let same = word(a, "type") == "float"
            && int("num_bits") == Some(4)
            && int("group_size") == Some(form.run() as i64)
            && a.get("symmetric").and_then(Value::as_bool) != Some(false)
            && word(a, "strategy") == strategy
            && how == dynamic;
        if !same {
            return Err(format!(
                "the release's config asks for a product's input in {} at {} bits ({}), not in {} blocks",
                word(a, "type"),
                int("num_bits").unwrap_or(0),
                word(a, "strategy"),
                form.name()
            ));
        }
        // (an output rounded too is another arithmetic than this one)
        if g.get("output_activations").is_some_and(|o| o.as_object().is_some()) {
            return Err("the release's config quantizes a product's output too".into());
        }
    }
    match any {
        true => Ok(()),
        false => Err(format!("its config names no {} group", form.name())),
    }
}

/// A tensor held: its form, its shape, the names of its codes, scales and own scale in the release, and the number its input is times before the runs'
/// scales are made (0: not read, a plan by headers).
#[derive(Clone, Debug, PartialEq)]
struct Tensor {
    form: Form,
    rows: usize,
    cols: usize,
    names: [String; 3],
    own: f32,
    input: f32,
}

/// Rows of an item from one tensor: its name, its first row and how many (`None`: rows of zeros).
type Range<'a> = (Option<&'a str>, usize, usize);

/// The release a directory was made of: the tensors held as it has them.
pub(crate) struct Held {
    /// None where a plan read its headers alone.
    release: Option<Checkpoint>,
    /// Each tensor held, by its name in the directory.
    tensors: HashMap<String, Tensor>,
}

/// What of a model's matrices is held, for a plan sized by its config: their bytes in bf16 and on the GPU, in all and each layer's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub(crate) all: (u64, u64),
    pub(crate) layers: Vec<(u64, u64)>,
}

static ANY: AtomicBool = AtomicBool::new(false);
static DIRS: Mutex<Vec<(PathBuf, Arc<Held>)>> = Mutex::new(Vec::new());

/// Whether any directory of this process is held so.
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

fn key(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// Notes that the directory `dir` was made of a release of the tensors `outs` and the configs `config` and `hf_quant`: `release` is its files, None where
/// only their headers were read (a plan of a release on the Hub), `has` says whether it has a tensor. What this does, as text; None where the release
/// has no such matrix.
pub(crate) fn note(
    dir: &Path,
    release: Option<Checkpoint>,
    has: &dyn Fn(&str) -> bool,
    outs: &[Out],
    config: &Value,
    hf_quant: Option<&Value>,
) -> Option<String> {
    let forms: HashSet<Form> = outs.iter().filter_map(|o| Form::of(&o.from)).collect();
    if forms.is_empty() {
        return None;
    }
    let no = |why: String| Some(format!("glyd: GLYD_ENGINE_FP4=blocks is not taken: {why}. The matrices are unpacked to 16 bits, as without it"));
    if let Some(why) = refused_here() {
        return no(why);
    }
    if let Some(why) = forms.iter().find_map(|&f| asks(f, config, hf_quant).err()) {
        return no(why);
    }
    let tensors = held_of(outs, has, release.as_ref());
    if tensors.is_empty() {
        return no("no matrix of it has a shape and scales the kernels read".into());
    }
    let (n, of) = (tensors.len(), outs.iter().filter(|o| Form::of(&o.from).is_some()).count());
    let (dir, mut dirs) = (key(dir), DIRS.lock().unwrap_or_else(|e| e.into_inner()));
    dirs.retain(|x| x.0 != dir);
    dirs.push((dir, Arc::new(Held { release, tensors })));
    ANY.store(true, Ordering::Relaxed);
    Some(format!(
        "glyd: GLYD_ENGINE_FP4=blocks: at the lossless level on one GPU, {n} of {of} matrices are held as released and their products' input is rounded to \
         FP4, as the release's config asks"
    ))
}

/// What `note` noted of `dir`.
pub(crate) fn of(dir: &Path) -> Option<Arc<Held>> {
    if !any() {
        return None;
    }
    let dir = key(dir);
    DIRS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|x| x.0 == dir).map(|x| x.1.clone())
}

/// Refused: a GPU's part of the matrices of a directory held so.
pub(crate) fn whole_only(dir: &Path) -> Result<()> {
    match of(dir) {
        Some(_) => err("GLYD_ENGINE_FP4=blocks: a release's FP4 blocks are held whole on one GPU, not a part of each matrix on each: leave it unset"),
        None => Ok(()),
    }
}

/// Whether a pack is of this layout.
pub(crate) fn is(p: &crate::ffi::Pack) -> bool {
    matches!(p.words, Words::Tiered { tiers, .. } if tiers[0] >> 24 == crate::fold::FP4B_TAG)
}

/// The matrices a product multiplies by together, whose tensors are held all or none: a layer's experts, else the tensors of one module.
fn group(name: &str) -> &str {
    match name.find(".experts.") {
        Some(i) => &name[..i + ".experts.".len()],
        None => name.rsplitn(3, '.').nth(2).unwrap_or(""),
    }
}

/// The routed expert a tensor is of; 0 where it is none's.
fn expert_of(name: &str) -> usize {
    name.split_once(".experts.").and_then(|(_, t)| t.split('.').next()?.parse().ok()).unwrap_or(0)
}

/// Whether the tensor is read otherwise than by a product here: a router's, or a table's read by rows.
fn read_as_bf16(name: &str) -> bool {
    name.ends_with(".gate.weight") || name.contains("router") || name.contains("embed")
}

/// The one fp32 number the tensor `name` holds, positive and finite.
fn number(ck: &Checkpoint, name: &str) -> Option<f32> {
    let (_, t) = ck.get(name)?;
    let b = ck.read(name).ok()?;
    let v = f32::from_le_bytes(b.try_into().ok()?);
    (t.dtype == "F32" && v.is_finite() && v > 0.0).then_some(v)
}

/// The tensors of `outs` held: matrices of a form and a shape the kernels read, with the input's own scale beside them where the form stores one, in a
/// group (`group`) whose every matrix is.
fn held_of(outs: &[Out], has: &dyn Fn(&str) -> bool, release: Option<&Checkpoint>) -> HashMap<String, Tensor> {
    let matrix = |o: &Out| o.shape.len() >= 2 && !read_as_bf16(&o.name);
    let one = |o: &Out| -> Option<Tensor> {
        let form = Form::of(&o.from)?;
        let [rows, cols] = o.shape[..] else { return None };
        let x = o.name.strip_suffix(".weight")?;
        let name = |s: &str| format!("{x}.{s}");
        let (names, input) = match o.from {
            From::Nvfp4 => ([name("weight"), name("weight_scale"), name("weight_scale_2")], Some(name("input_scale"))),
            From::CtNvfp4 => ([name("weight_packed"), name("weight_scale"), name("weight_global_scale")], Some(name("input_global_scale"))),
            _ => ([name("weight_packed"), name("weight_scale"), String::new()], None),
        };
        if !takes(rows as usize, cols as usize) || input.as_ref().is_some_and(|n| !has(n)) {
            return None;
        }
        // (compressed-tensors stores the number the scales were multiplied by, ModelOpt the one that multiplies them back)
        let (own, input) = match (release, input) {
            (_, None) => (1.0, 1.0),
            (None, _) => (0.0, 0.0),
            (Some(ck), Some(n)) => {
                let (w, i) = (number(ck, &names[2])?, number(ck, &n)?);
                if o.from == From::Nvfp4 {
                    (w, 1.0 / i)
                } else {
                    (1.0 / w, i)
                }
            }
        };
        (own.is_finite() && input.is_finite()).then_some(Tensor { form, rows: rows as usize, cols: cols as usize, names, own, input })
    };
    let all: Vec<(&Out, Option<Tensor>)> = outs.iter().filter(|o| matrix(o)).map(|o| (o, one(o))).collect();
    let not: HashSet<&str> = all.iter().filter(|x| x.1.is_none()).map(|x| group(&x.0.name)).collect();
    all.iter().filter(|x| !not.contains(group(&x.0.name))).filter_map(|(o, t)| Some((o.name.clone(), t.clone()?))).collect()
}

impl Held {
    /// The rows an item of `members` stacked is read from, and their form, where every one of them is held, they are `rows` x `cols` in all, and the parts
    /// one product reads together (an expert's; else all of them) have one input; else None (it is decoded).
    fn ranges<'a>(&self, members: &'a [String], rows: usize, cols: usize) -> Option<(Form, Vec<Range<'a>>)> {
        if !takes(rows, cols) {
            return None;
        }
        let (mut out, mut at, mut form) = (Vec::with_capacity(members.len()), 0, None);
        let mut input = HashMap::<usize, f32>::new();
        for (i, m) in members.iter().enumerate() {
            if m == ZERO_ROWS {
                if i + 1 != members.len() || at == 0 || at >= rows || !(rows - at).is_multiple_of(ROWS) {
                    return None;
                }
                out.push((None, 0, rows - at));
                at = rows;
                continue;
            }
            let part = member_rows(m);
            let name = part.map_or(m.as_str(), |p| p.0);
            let t = self.tensors.get(name)?;
            let (a, b) = part.map_or((0, t.rows), |p| (p.1, p.2));
            if t.cols != cols || a >= b || b > t.rows || !a.is_multiple_of(ROWS) || !(b - a).is_multiple_of(ROWS) || at + b - a > rows {
                return None;
            }
            if *form.get_or_insert(t.form) != t.form {
                return None;
            }
            // (one product reads one input: parts whose inputs were scaled apart in the release are not one product of it)
            if *input.entry(expert_of(name)).or_insert(t.input) != t.input {
                return None;
            }
            out.push((Some(name), a, b - a));
            at += b - a;
        }
        (at == rows).then_some((form?, out))
    }

    /// The bytes the item of `members` stacked takes on the GPU, where it is held.
    pub(crate) fn item_bytes(&self, members: &[String], rows: usize, cols: usize) -> Option<u64> {
        self.ranges(members, rows, cols).map(|(f, _)| bytes(f, rows, cols))
    }

    /// Each of `packs` that is held, by its first part's name, with its bytes on the GPU.
    pub(crate) fn packs(&self, packs: &[crate::qwen35::Pack35]) -> HashMap<String, u64> {
        let one = |p: &crate::qwen35::Pack35| {
            let members: Vec<String> = p.parts.iter().map(|x| x.0.clone()).collect();
            Some((members.first()?.clone(), self.item_bytes(&members, p.rows(), p.cols)?))
        };
        packs.iter().filter_map(one).collect()
    }

    /// `packs`' sizes, of a model of `layers` layers.
    pub(crate) fn sizes(&self, packs: &[crate::qwen35::Pack35], layers: usize) -> Sizes {
        let (held, mut s) = (self.packs(packs), Sizes { layers: vec![(0, 0); layers], ..Sizes::default() });
        for p in packs {
            let Some((name, &bytes)) = p.parts.first().and_then(|x| held.get_key_value(&x.0)) else { continue };
            let bf16 = 2 * (p.rows() * p.cols) as u64;
            s.all = (s.all.0 + bf16, s.all.1 + bytes);
            if let Some(l) = crate::sizes::layer_of(name).and_then(|l| s.layers.get_mut(l)) {
                *l = (l.0 + bf16, l.1 + bytes);
            }
        }
        s
    }

    /// `table` with each tensor held at its bytes on the GPU and under its form's name (a routed expert's only where `experts`: the expert cache's places
    /// hold them decoded).
    pub(crate) fn table(&self, table: &crate::sizes::Table, experts: bool) -> crate::sizes::Table {
        let rows = table.rows.iter().map(|r| match self.tensors.get(&r.name) {
            Some(t) if experts || !r.name.contains(".experts.") => {
                crate::sizes::Row { dtype: t.form.name().into(), bytes: bytes(t.form, t.rows, t.cols), ..r.clone() }
            }
            _ => r.clone(),
        });
        crate::sizes::Table { rows: rows.collect() }
    }

    /// The item of `members` stacked, packed from the release; None where it is not held.
    fn pack(&self, members: &[String], rows: usize, cols: usize) -> Result<Option<Packed>> {
        let Some((form, ranges)) = self.ranges(members, rows, cols) else { return Ok(None) };
        let ck = self.release.as_ref().ok_or_else(|| Error(format!("{}: the release's headers alone were read, not its weights", members.join(" + "))))?;
        let mut p = Packer::new(form, rows, cols);
        let mut at = 0;
        for &(name, first, n) in &ranges {
            if let Some((name, t)) = name.and_then(|n| Some((n, self.tensors.get(n)?))) {
                let read = |k: usize, run: usize| -> Result<Vec<u8>> {
                    let b = ck.read(&t.names[k]).map_err(|e| Error(format!("{}: {e}", t.names[k])))?;
                    match b.get(first * cols / run..(first + n) * cols / run) {
                        Some(own) if b.len() == t.rows * cols / run => Ok(own.to_vec()),
                        _ => err(format!("{}: {} bytes for a matrix of {} x {cols}", t.names[k], b.len(), t.rows)),
                    }
                };
                p.put(at, &read(0, 2)?, &read(1, form.run())?, (t.own, t.input)).map_err(|e| Error(format!("{name}: {}", e.msg)))?;
            }
            at += n;
        }
        // (the rows of zeros a matrix ends with: their input is the part's before them)
        p.zeros_input();
        Ok(Some(p.done()))
    }
}

/// The bytes a pack of `rows` x `cols` takes on the GPU: the release's codes and scales, and a row block's two floats.
pub(crate) fn bytes(form: Form, rows: usize, cols: usize) -> u64 {
    (rows * cols / 2 + rows * cols / form.run() + table_bytes(rows) + BASE_BYTES) as u64
}

/// Where the weight of row `r` and column `c` lies in a pack's codes: its byte, and its bits' place there. A step is 16 rows by 64 columns, four words a
/// lane in the order the instruction reads its first operand: lane 4 g + t holds the columns 8 t on of row g, of row g + 8, and the same 32 columns on.
fn code_at(r: usize, c: usize, cols: usize) -> (usize, usize) {
    let step = (r / ROWS * (cols / STEP) + c / STEP) * (ROWS / TILE) + r % ROWS / TILE;
    let (r, c) = (r % TILE, c % STEP);
    let (lane, word) = (4 * (r % 8) + c % 32 / 8, 2 * (c / 32) + r / 8);
    (step * STEP_BYTES + 16 * lane + 4 * word + c % 8 / 2, 4 * (c % 2))
}

/// Where the scale of the run of row `r` and column `c` lies in a pack's scales: a step's rows in order, a row's runs of the step beside each other (the
/// word, or half word, a lane hands the instruction).
fn scale_at(form: Form, r: usize, c: usize, cols: usize) -> usize {
    let (step, runs) = ((r / ROWS * (cols / STEP) + c / STEP) * (ROWS / TILE) + r % ROWS / TILE, STEP / form.run());
    (step * TILE + r % TILE) * runs + c % STEP / form.run()
}

/// A pack being made on the host.
struct Packer {
    form: Form,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    scales: Vec<u8>,
    /// A row block's own scale (times its input's) and its input's.
    table: Vec<[f32; 2]>,
}

impl Packer {
    fn new(form: Form, rows: usize, cols: usize) -> Packer {
        Packer { form, rows, cols, data: vec![0; rows * cols / 2], scales: vec![0; rows * cols / form.run()], table: vec![[0.0; 2]; rows / ROWS] }
    }

    /// Rows `at` on: the release's `codes` (two a byte, the even column in the low four bits) and `scales`, the matrix's `own` scale and the number its
    /// input is times. Refused where a scale is no number or below zero.
    fn put(&mut self, at: usize, codes: &[u8], scales: &[u8], (own, input): (f32, f32)) -> Result<()> {
        let (cols, form) = (self.cols, self.form);
        let bad = |s: u8| match form {
            Form::Nvfp4 => s & 0x7F == 0x7F || s > 0x80,
            Form::Mxfp4 => s == 255,
        };
        if let Some(i) = scales.iter().position(|&s| bad(s)) {
            return err(format!("run {i}'s scale is {:#04x}, which is no scale of {}", scales[i], form.name()));
        }
        if !(own.is_finite() && own > 0.0 && input.is_finite() && input > 0.0 && (own / input).is_finite()) {
            return err(format!("scales' own scales of {own} and {input}"));
        }
        for (r, row) in codes.chunks_exact(cols / 2).enumerate() {
            for (i, &b) in row.iter().enumerate() {
                self.data[code_at(at + r, 2 * i, cols).0] = b;
            }
        }
        for (r, row) in scales.chunks_exact(cols / form.run()).enumerate() {
            for (i, &s) in row.iter().enumerate() {
                // (a zero with a sign is the kernels' zero)
                self.scales[scale_at(form, at + r, i * form.run(), cols)] = if form == Form::Nvfp4 { s & 0x7F } else { s };
            }
        }
        let n = codes.len() * 2 / cols;
        self.table[at / ROWS..(at + n) / ROWS].fill([own / input, input]);
        Ok(())
    }

    /// The input of each row block no `put` gave one: the one before it's.
    fn zeros_input(&mut self) {
        for b in 1..self.table.len() {
            if self.table[b][1] == 0.0 {
                self.table[b][1] = self.table[b - 1][1];
            }
        }
    }

    fn done(self) -> Packed {
        let mut b1: Vec<u8> = self.table.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        b1.resize(table_bytes(self.rows), 0);
        b1.extend(&self.scales);
        let words = Words::Tiered { blocks: 0, block_base: 0, tiers: [crate::fold::FP4B_TAG << 24, self.form.word(), 0] };
        Packed { data: self.data, b1, b2: vec![0; BASE_BYTES], words, rows: self.rows, cols: self.cols, from: Default::default() }
    }
}

/// The item of `members` stacked, of the directory `dir` at `level`; None where the matrix is decoded, at a level that is not lossless too.
pub(crate) fn packed(dir: &Path, members: &[String], rows: usize, cols: usize, level: crate::weights::Layout) -> Result<Option<Packed>> {
    match of(dir).filter(|_| lossless(level)) {
        Some(h) => h.pack(members, rows, cols),
        None => Ok(None),
    }
}

/// The levels at which a release's blocks are held: the lossless ones.
pub(crate) fn lossless(level: crate::weights::Layout) -> bool {
    matches!(level, crate::weights::Layout::Tiered | crate::weights::Layout::Twelve)
}

/// The weights of a pack ([rows, cols]) as the kernels read them, before the row block's own scales: `e2m1(code) x scale`. None where the buffers are not
/// those of such a pack.
pub(crate) fn values(form: Form, data: &[u8], b1: &[u8], rows: usize, cols: usize) -> Option<Vec<f32>> {
    let scales = b1.get(table_bytes(rows)..)?;
    if !takes(rows, cols) || data.len() != rows * cols / 2 || scales.len() != rows * cols / form.run() {
        return None;
    }
    let one = |r: usize, c: usize| {
        let (at, bits) = code_at(r, c, cols);
        let s = scales[scale_at(form, r, c, cols)];
        E2M1[(data[at] >> bits & 15) as usize] * if form == Form::Nvfp4 { e4m3(s) } else { e8m0(s) }
    };
    Some((0..rows * cols).map(|i| one(i / cols, i % cols)).collect())
}

/// Row block `rb`'s two floats of a pack's second buffer: what its sums are times, and what its input is times before it is rounded.
pub(crate) fn block_scales(b1: &[u8], rb: usize) -> [f32; 2] {
    let f = |at: usize| b1.get(at..at + 4).map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    [f(8 * rb), f(8 * rb + 4)]
}

/// The bf16 nearest each weight of a pack: `PackBuf::words`' of the tag. False where the buffers are not those of such a pack.
pub(crate) fn unpack(form: u32, (data, b1): (&[u8], &[u8]), (rows, cols): (usize, usize), out: &mut [u16]) -> bool {
    let Some(v) = Form::of_word(form).and_then(|f| values(f, data, b1, rows, cols)).filter(|v| v.len() == out.len()) else { return false };
    for (i, (o, v)) in out.iter_mut().zip(v).enumerate() {
        let [own, input] = block_scales(b1, i / cols / ROWS);
        *o = crate::gguf::bf16_nearest(v * (own * input));
    }
    true
}

/// The E2M1 code nearest `v`, a tie to the even one, past 6 the largest (kernels/fp4_blocks.cu's `fp4b_e2m1`; no number: 0).
#[cfg(any(test, feature = "dev"))]
pub(crate) fn e2m1_nearest(v: f32) -> u8 {
    let a = v.abs();
    let code = if a < 2.0 {
        (2.0 * a).round_ties_even()
    } else if a < 4.0 {
        4.0 + (a - 2.0).round_ties_even()
    } else {
        (6.0 + (0.5 * (a - 4.0)).round_ties_even()).min(7.0)
    };
    code as u8 | (v.is_sign_negative() as u8) << 3
}

/// The E4M3 byte nearest `v`, zero or above, past 448 the largest (`fp4b_e4m3`).
#[cfg(any(test, feature = "dev"))]
pub(crate) fn e4m3_nearest(v: f32) -> u8 {
    if v >= 448.0 {
        return 0x7E;
    }
    if v < 0.015625 {
        return (v * 512.0).round_ties_even() as u8;
    }
    let b = v.to_bits();
    ((b + 0x7FFFF + (b >> 20 & 1)) >> 20).wrapping_sub(120 << 3).min(0x7E) as u8
}

/// A row of a product's input rounded to `form`, as the kernels round it: each value's code and each run's scale. NVFP4: a run's scale is the E4M3 nearest
/// its largest magnitude over 6 times `input`, and a value's code the E2M1 nearest it times `input` over that scale. MXFP4: a run's scale is the power
/// of two of its largest magnitude, the next one from 1.75 times it on, over 4, and a value's code the E2M1 nearest it over that scale.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn round_row(form: Form, x: &[f32], input: f32) -> (Vec<u8>, Vec<u8>) {
    let (mut codes, mut scales) = (Vec::with_capacity(x.len()), Vec::new());
    for run in x.chunks(form.run()) {
        let most = run.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (scale, by) = match form {
            Form::Nvfp4 => {
                let s = e4m3_nearest(most * input * (1.0 / 6.0));
                (s, if s == 0 { 0.0 } else { input / e4m3(s) })
            }
            Form::Mxfp4 => {
                let e = ((most.to_bits() + (1 << 21)) >> 23).saturating_sub(2).min(253);
                (e as u8, f32::from_bits((254 - e) << 23))
            }
        };
        scales.push(scale);
        codes.extend(run.iter().map(|v| e2m1_nearest(v * by)));
    }
    (codes, scales)
}

/// Y = X W^T of a pack read back (`values`), for X's one row `x` and the row blocks `blocks` of W: the sums of the rounded values, in f64, each beside the
/// sum of its terms' magnitudes. What the kernels are held to.
#[cfg(feature = "dev")]
pub(crate) fn product(form: Form, (w, b1): (&[f32], &[u8]), cols: usize, blocks: std::ops::Range<usize>, x: &[f32]) -> Vec<(f64, f64)> {
    let (codes, scales) = round_row(form, x, block_scales(b1, blocks.start)[1]);
    let xq: Vec<f64> = codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let s = scales[i / form.run()];
            (E2M1[c as usize] * if form == Form::Nvfp4 { e4m3(s) } else { e8m0(s) }) as f64
        })
        .collect();
    (blocks.start * ROWS..blocks.end * ROWS)
        .map(|r| {
            let own = block_scales(b1, r / ROWS)[0] as f64;
            let (s, a) = w[r * cols..][..cols].iter().zip(&xq).fold((0f64, 0f64), |(s, a), (w, x)| (s + *w as f64 * x, a + (*w as f64 * x).abs()));
            (s * own, a * own)
        })
        .collect()
}

/// A release's matrix of a fixed sequence from `seed`, in `units` equal parts of its rows with an input each: its pack, and the release's codes and scales.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn random(form: Form, rows: usize, cols: usize, units: usize, seed: &mut u64) -> (Packed, Vec<u8>, Vec<u8>) {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    };
    let codes: Vec<u8> = (0..rows * cols / 2).map(|_| next() as u8).collect();
    let scales: Vec<u8> =
        (0..rows * cols / form.run()).map(|_| if form == Form::Nvfp4 { (0x30 + next() % 0x40) as u8 } else { (118 + next() % 8) as u8 }).collect();
    let mut p = Packer::new(form, rows, cols);
    for rb in 0..rows / ROWS {
        let unit = rb / (rows / ROWS / units);
        // (each row block another own scale, as a fused matrix's parts have; each unit one input)
        let own = if form == Form::Nvfp4 { (1.0 / (4096.0 + 1000.0 * rb as f32), 100.0 + 37.0 * unit as f32) } else { (1.0, 1.0) };
        let (a, b) = (rb * ROWS * cols, (rb + 1) * ROWS * cols);
        p.put(rb * ROWS, &codes[a / 2..b / 2], &scales[a / form.run()..b / form.run()], own).expect("a scale of the form");
    }
    (p.done(), codes, scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(t: &str) -> Value {
        glyd_gpu::json::parse(t).unwrap()
    }

    /// Every code and every scale of a pack is the release's of the same row and run, read as the kernels find them and by the plain reading of the format;
    /// and no two weights lie in one place.
    #[test]
    fn a_pack_reads_back_as_the_release_does() {
        let mut seed = 7;
        for (form, rows, cols) in [(Form::Nvfp4, 192, 128), (Form::Mxfp4, 128, 192), (Form::Nvfp4, 64, 64), (Form::Mxfp4, 64, 64)] {
            let (p, codes, scales) = random(form, rows, cols, 1, &mut seed);
            let got = values(form, &p.data, &p.b1, rows, cols).unwrap();
            let want = match form {
                Form::Nvfp4 => crate::formats::nvfp4(&codes, &scales, 1.0, rows, cols).unwrap(),
                Form::Mxfp4 => crate::formats::mxfp4(&codes, &scales, rows, cols).unwrap(),
            };
            assert_eq!(got, want, "{form:?} {rows} x {cols}");
            // (and back: the release's bytes from the pack's)
            let mut back = vec![0u8; codes.len()];
            let mut runs = vec![0u8; scales.len()];
            let mut seen = HashSet::new();
            for i in 0..rows * cols {
                let (at, bits) = code_at(i / cols, i % cols, cols);
                assert!(seen.insert((at, bits)));
                back[i / 2] |= (p.data[at] >> bits & 15) << (4 * (i % 2));
                runs[i / form.run()] = p.b1[table_bytes(rows) + scale_at(form, i / cols, i % cols, cols)];
            }
            assert_eq!((back, runs), (codes, scales));
            assert_eq!((p.data.len() + p.b1.len() + p.b2.len()) as u64, bytes(form, rows, cols));
        }
    }

    /// The places are those the instruction's fragments name (PTX ISA, matrix fragments for mma.m16n8k64 with 4-bit elements): lane 0's first word is
    /// row 0's columns 0 to 7, its second row 8's, its third row 0's from column 32; lane 5's first word is row 1's columns 8 to 15.
    #[test]
    fn a_step_lies_as_the_instruction_reads_it() {
        assert_eq!([code_at(0, 0, 64), code_at(0, 1, 64), code_at(0, 7, 64)], [(0, 0), (0, 4), (3, 4)]);
        assert_eq!([code_at(8, 0, 64), code_at(0, 32, 64), code_at(8, 40, 64)], [(4, 0), (8, 0), (16 + 12, 0)]);
        assert_eq!([code_at(1, 8, 64), code_at(16, 0, 64), code_at(0, 64, 128)], [(5 * 16, 0), (512, 0), (4 * 512, 0)]);
        assert_eq!([scale_at(Form::Nvfp4, 1, 16, 64), scale_at(Form::Nvfp4, 16, 0, 64), scale_at(Form::Mxfp4, 3, 32, 64)], [5, 64, 7]);
    }

    /// The nearest codes, held to a search over every value of the type.
    #[test]
    fn values_round_to_the_nearest_with_ties_to_even() {
        let near = |v: f32, of: &[f32]| {
            let d = |i: usize| (of[i] as f64 - v as f64).abs();
            (0..of.len()).min_by(|&a, &b| d(a).total_cmp(&d(b)).then((a % 2).cmp(&(b % 2)))).unwrap() as u8
        };
        let e4: Vec<f32> = (0..0x7F).map(e4m3).collect();
        for i in 0..4000 {
            let v = i as f32 / 500.0;
            assert_eq!(e2m1_nearest(v), near(v, &E2M1[..8]), "{v}");
            assert_eq!(e2m1_nearest(-v), near(v, &E2M1[..8]) | 8, "-{v}");
            for v in [v, v / 256.0, v * 60.0] {
                assert_eq!(e4m3_nearest(v), near(v, &e4), "{v}");
            }
        }
        assert_eq!((e4m3_nearest(1e9), e2m1_nearest(1e9)), (0x7E, 7));
    }

    /// An input rounded is within half a step of itself where its scale is, and a row of zeros is zeros in both forms.
    #[test]
    fn an_input_is_rounded_by_its_own_runs() {
        for form in [Form::Nvfp4, Form::Mxfp4] {
            let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 31.5) / if i < 32 { 7.0 } else { 900.0 }).collect();
            let input = if form == Form::Nvfp4 { 64.0 } else { 1.0 };
            let (codes, scales) = round_row(form, &x, input);
            assert_eq!((codes.len(), scales.len()), (64, 64 / form.run()));
            for (i, (&c, &v)) in codes.iter().zip(&x).enumerate() {
                let s = scales[i / form.run()];
                let s = if form == Form::Nvfp4 { e4m3(s) / input } else { e8m0(s) };
                assert!((E2M1[c as usize] * s - v).abs() <= 1.01 * s, "{form:?} {i}: {v} by {s}");
            }
            assert!(round_row(form, &[0.0; 64], input).0.iter().all(|&c| c == 0));
        }
        // (2^E times 1.5 is 6 at a scale of 2^(E - 2); from 1.75 the next scale)
        assert_eq!((round_row(Form::Mxfp4, &[6.0; 32], 1.0), round_row(Form::Mxfp4, &[7.0; 32], 1.0).1), ((vec![7; 32], vec![127]), vec![128]));
    }

    #[test]
    fn a_gpu_and_a_build_without_the_instruction_are_refused_with_the_reason() {
        assert!(refused((12, 0), true).is_none() && refused((12, 1), true).is_none());
        assert!(refused((12, 0), false).unwrap().contains("120f"));
        assert!(refused((10, 0), true).unwrap().contains("another instruction"));
        for cc in [(8, 0), (8, 9), (9, 0), (13, 0)] {
            assert!(refused(cc, true).unwrap().contains("no block-scaled FP4 instruction"), "{cc:?}");
        }
    }

    #[test]
    fn only_a_release_that_asks_for_fp4_input_has_it() {
        let ct = |format: &str, input: &str| {
            json(&format!(
                r#"{{"quantization_config": {{"quant_method": "compressed-tensors", "format": "{format}", "config_groups": {{"group_0": {{"weights": {{"num_bits": 4, "type": "float"}}, "input_activations": {input}}}}}}}}}"#
            ))
        };
        let nv = r#"{"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16, "symmetric": true, "dynamic": "local"}"#;
        let mx = r#"{"num_bits": 4, "type": "float", "strategy": "group", "group_size": 32, "symmetric": true, "dynamic": true}"#;
        let eight = r#"{"num_bits": 8, "type": "float", "strategy": "group", "group_size": 32, "symmetric": true, "dynamic": true}"#;
        assert_eq!(asks(Form::Nvfp4, &ct("nvfp4-pack-quantized", nv), None), Ok(()));
        assert_eq!(asks(Form::Mxfp4, &ct("mxfp4-pack-quantized", mx), None), Ok(()));
        assert!(asks(Form::Nvfp4, &ct("nvfp4-pack-quantized", "null"), None).unwrap_err().contains("weights alone"));
        assert!(asks(Form::Mxfp4, &ct("mxfp4-pack-quantized", eight), None).unwrap_err().contains("8 bits"));
        assert!(asks(Form::Mxfp4, &ct("nvfp4-pack-quantized", nv), None).is_err());
        let modelopt = |algo: &str| json(&format!(r#"{{"producer": {{"name": "modelopt"}}, "quantization": {{"quant_algo": "{algo}"}}}}"#));
        assert_eq!(asks(Form::Nvfp4, &json("{}"), Some(&modelopt("NVFP4"))), Ok(()));
        assert!(asks(Form::Nvfp4, &json("{}"), Some(&modelopt("W4A16_NVFP4"))).is_err());
        assert!(asks(Form::Nvfp4, &json("{}"), None).is_err());
    }

    /// The choice by shape and by the tensors beside a matrix, and what a matrix of several parts needs of them.
    #[test]
    fn a_matrix_is_held_whole_or_decoded_whole() {
        let out = |name: &str, shape: &[u64], from: From| Out { name: name.into(), shape: shape.to_vec(), from };
        let outs = [
            out("l.0.q_proj.weight", &[256, 128], From::CtNvfp4),
            out("l.0.k_proj.weight", &[64, 128], From::CtNvfp4),
            out("l.0.b.odd.weight", &[100, 128], From::CtNvfp4),
            out("l.0.c.narrow.weight", &[128, 96], From::CtNvfp4),
            out("l.0.d.alone.weight", &[128, 128], From::CtNvfp4),
            out("l.0.mlp.experts.0.up.weight", &[128, 128], From::CtNvfp4),
            out("l.0.mlp.experts.1.up.weight", &[128, 128], From::Copy),
            out("l.0.mlp.gate.weight", &[128, 128], From::CtNvfp4),
            out("l.0.norm.weight", &[128], From::Copy),
        ];
        let tensors = held_of(&outs, &|n| !n.contains(".alone."), None);
        let mut names: Vec<&str> = tensors.keys().map(String::as_str).collect();
        names.sort();
        assert_eq!(names, ["l.0.k_proj.weight", "l.0.q_proj.weight"]);
        let mut h = Held { release: None, tensors };
        let qk = ["l.0.q_proj.weight", "l.0.k_proj.weight"].map(String::from);
        assert_eq!(h.item_bytes(&qk, 320, 128), Some(320 * 64 + 320 * 8 + 128 + 16));
        assert_eq!(h.item_bytes(&qk, 384, 128), None);
        let with = |m: &[String], x: &str| [m, &[x.to_string()]].concat();
        assert_eq!(h.item_bytes(&with(&qk, ZERO_ROWS), 384, 128), Some(384 * 64 + 384 * 8 + 128 + 16));
        assert_eq!(h.item_bytes(&with(&qk, "l.0.b.odd.weight"), 420, 128), None);
        // (parts whose inputs have scales of their own are no one product; the experts of a layer are each a product of its own)
        h.tensors.get_mut("l.0.k_proj.weight").unwrap().input = 3.0;
        assert_eq!(h.item_bytes(&qk, 320, 128), None);
        let experts = [0, 1].map(|e| format!("l.0.mlp.experts.{e}.up.weight"));
        for (name, of) in experts.iter().zip(&qk) {
            let t = h.tensors[of].clone();
            h.tensors.insert(name.clone(), t);
        }
        assert!(h.item_bytes(&experts, 320, 128).is_some());
    }

    /// A scale that is no number is refused by its run, and every number a part's sums are times is the product of the two scales the release stores.
    #[test]
    fn a_scale_that_is_no_number_is_refused() {
        let (codes, good) = (vec![0x21u8; 64 * 32], vec![0x40u8; 64 * 4]);
        let mut p = Packer::new(Form::Nvfp4, 64, 64);
        for bad in [0x7F, 0xFF, 0x90] {
            let mut s = good.clone();
            s[5] = bad;
            assert!(p.put(0, &codes, &s, (0.5, 4.0)).unwrap_err().msg.contains("run 5"));
        }
        assert!(p.put(0, &codes, &good, (f32::NAN, 1.0)).is_err() && p.put(0, &codes, &good, (1.0, 0.0)).is_err());
        p.put(0, &codes, &good, (0.5, 4.0)).unwrap();
        let p = p.done();
        assert_eq!(block_scales(&p.b1, 0), [0.125, 4.0]);
        // (code 1 then 2 at a scale of 2 and an own scale of a half: 0.5 and 1)
        let mut w = vec![0u16; 64 * 64];
        assert!(unpack(0, (&p.data, &p.b1), (64, 64), &mut w));
        assert_eq!([w[0], w[1]].map(|b| f32::from_bits((b as u32) << 16)), [0.5, 1.0]);
        let mut m = Packer::new(Form::Mxfp4, 64, 64);
        assert!(m.put(0, &codes, &[255; 128], (1.0, 1.0)).is_err());
    }
}
