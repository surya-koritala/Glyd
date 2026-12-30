//! A GGUF file's quantized matrices held on the GPU at the file's own size: the k-quants (Q2_K to Q6_K), Q4_0, Q8_0, Q2_0 and the IQ4, IQ3 and IQ2 types'
//! blocks, each row block of 64 rows in its own type, in place of the bf16 they decode to (src/gguf_quant.rs). The products and the lookups of rows read a
//! pack of them as any other layout's (`fold::GGUF_TAG`; gpu/glyd_gpu_kernels.h's `Gguf`, which says where every byte lies), and the values are those the
//! decoded path holds: every weight the bf16 nearest the f32 the file decodes to (but for a zero's sign).
//!
//! A file is held so where it is named with no level (`may`), on an NVIDIA GPU, at the lossless level the planner then has it at; a level that is named packs the decoded values at that level.
//! `gguf::resolve_for` notes the file for the directory it makes of it (`note`), the loader packs a matrix from the file where every tensor of it is held
//! (`packed`), and the planner counts the same matrices at the same bytes (`Held::item_bytes`, `Held::table`): one rule, `Held::ranges`. What is held, what is
//! unpacked and why is one account (`Account`), which a start and `glyd fit` say.

use crate::ffi::{err, Error, Result, Words};
use crate::gguf::{bf16_nearest, f16_to_f32, File, Gguf};
use crate::gguf_arch::{Out, Values};
use crate::gguf_quant::{self as quant, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::support::Family;
use crate::weights::{member_rows, Item, Packed, ZERO_ROWS};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The rows of a row block, whose weights are one type's.
const ROWS: usize = 64;
/// The columns of a step.
const STEP: usize = 16;
/// The bytes of the pack's third buffer, which no kernel reads.
const BASE_BYTES: usize = 16;

/// Q2_0, by ggml's id: 64 values, an f16 scale, 2-bit codes standing for -1 to 2 (held where the decoder knows the type).
const Q2_0: u32 = 42;

/// The types held, by the kernels' number of each (`Gguf::Kind`), with their names.
const TYPES: [(u32, &str); 15] = [
    (Q4_0, "Q4_0"),
    (Q8_0, "Q8_0"),
    (Q4_K, "Q4_K"),
    (Q6_K, "Q6_K"),
    (Q5_K, "Q5_K"),
    (Q3_K, "Q3_K"),
    (Q2_K, "Q2_K"),
    (IQ4_NL, "IQ4_NL"),
    (IQ4_XS, "IQ4_XS"),
    (IQ3_XXS, "IQ3_XXS"),
    (IQ3_S, "IQ3_S"),
    (IQ2_XXS, "IQ2_XXS"),
    (IQ2_XS, "IQ2_XS"),
    (IQ2_S, "IQ2_S"),
    (Q2_0, "Q2_0"),
];

/// Added to a kind whose scales are for units of 128 columns, not 256: a matrix whose columns the file has in another order, by 128s.
const HALVES: u32 = 16;
/// The bits of a kind in the table's word.
const KIND_BITS: u32 = 5;

/// The kernels' number of a type, where they read it.
fn kind(ty: u32) -> Option<u32> {
    TYPES.iter().position(|t| t.0 == ty).map(|k| k as u32)
}

/// How a kind's row block lies (gpu/glyd_gpu_kernels.h's `Gguf`): the bytes of a step's planes of one, two, four and eight bits a weight and of its points
/// and their high bits, in the block's order; then a unit of its scales.
#[derive(Clone, Copy, Debug)]
struct Form {
    one: usize,
    two: usize,
    four: usize,
    eight: usize,
    points: usize,
    high: usize,
    /// The columns of a unit of the scales, and the bytes of its own (d, or d and dmin).
    unit: usize,
    own: usize,
    /// The columns of a run of the unit and the bytes of the run's scales; none where a unit has its own alone.
    run: usize,
    scales: usize,
}

fn form(kind: u32) -> Form {
    let f = Form { one: 0, two: 0, four: 0, eight: 0, points: 0, high: 0, unit: 256, own: 128, run: 16, scales: 0 };
    let f = match TYPES[(kind & 15) as usize].0 {
        Q4_0 | IQ4_NL => Form { four: 512, unit: 32, ..f },
        Q8_0 => Form { eight: 1024, unit: 32, ..f },
        Q2_0 => Form { two: 256, unit: 64, ..f },
        Q4_K => Form { four: 512, own: 256, run: 32, scales: 128, ..f },
        Q5_K => Form { one: 128, four: 512, own: 256, run: 32, scales: 128, ..f },
        Q6_K => Form { two: 256, four: 512, scales: 64, ..f },
        Q3_K => Form { one: 128, two: 256, scales: 64, ..f },
        Q2_K => Form { two: 256, own: 256, scales: 64, ..f },
        IQ4_XS => Form { four: 512, run: 32, scales: 64, ..f },
        IQ3_XXS => Form { one: 128, points: 256, run: 32, scales: 32, ..f },
        IQ3_S => Form { one: 128, points: 256, high: 32, run: 32, scales: 32, ..f },
        IQ2_XXS => Form { one: 128, points: 128, run: 32, scales: 32, ..f },
        IQ2_XS => Form { one: 128, points: 128, high: 16, scales: 32, ..f },
        _ => Form { one: 128, points: 128, high: 32, scales: 32, ..f },
    };
    if kind & HALVES != 0 && f.unit == 256 {
        Form { unit: 128, ..f }
    } else {
        f
    }
}

impl Form {
    /// A step's codes in bytes.
    fn step(&self) -> usize {
        self.one + self.two + self.four + self.eight + self.points + self.high
    }

    /// A unit's scales in bytes.
    fn unit_bytes(&self) -> usize {
        self.own + self.unit / self.run * self.scales
    }

    /// A row block's bytes, `cols` columns: its steps' codes, then its scales.
    fn block(&self, cols: usize) -> usize {
        cols / STEP * self.step() + cols / self.unit * self.unit_bytes()
    }
}

fn block_bytes(kind: u32, cols: usize) -> usize {
    form(kind).block(cols)
}

/// The table's bytes of `blocks` row blocks: a word each, to a whole 16.
fn table_bytes(blocks: usize) -> usize {
    (blocks * 4).next_multiple_of(16)
}

/// Whether the kernels read a matrix of `rows` x `cols` of the type `ty`: whole row blocks of whole blocks of the file.
fn takes(ty: u32, rows: u64, cols: u64) -> bool {
    kind(ty).is_some() && rows > 0 && cols > 0 && rows.is_multiple_of(ROWS as u64) && quant::block(ty).is_some_and(|(n, _)| cols.is_multiple_of(n as u64))
}

/// Rows of an item from one tensor: its name, its first row and how many (`None`: rows of zeros).
type Range<'a> = (Option<&'a str>, usize, usize);

/// A tensor held: where its rows are in the file, and its types (one, or each of the parts' the file stores it as: `Out::join`).
struct Kept {
    out: Out,
    types: Vec<u32>,
}

impl Kept {
    /// Row `i`: its stored tensor, that one's type, and its row there.
    fn row(&self, i: usize) -> (usize, u32, usize) {
        match self.out.joined(i as u64) {
            Some((k, first, _)) => (self.out.join[k].src, self.types[k], (first / self.out.cols) as usize),
            None => (self.out.src, self.types[0], self.out.row(i as u64) as usize),
        }
    }

    /// The kind of the row block that starts at row `i`.
    fn kind(&self, i: usize) -> u32 {
        let k = kind(self.row(i).1).unwrap_or(0);
        k | if self.out.contiguous_cols() || form(k).unit != 256 { 0 } else { HALVES }
    }

    /// The bytes of its row blocks.
    fn data_bytes(&self) -> u64 {
        (0..self.out.rows as usize / ROWS).map(|b| block_bytes(self.kind(b * ROWS), self.out.cols as usize) as u64).sum()
    }

    /// Its types' names.
    fn name(&self) -> String {
        let mut names: Vec<&str> = self.types.iter().map(|t| name_of(*t)).collect();
        names.dedup();
        names.join("+")
    }
}

/// The GGUF file a directory was made of: the tensors held as the file has them.
pub(crate) struct Held {
    /// The file, open; None where a plan read its headers alone.
    file: Option<File>,
    /// Each tensor held, by the release's name.
    tensors: HashMap<String, Kept>,
    /// What of the file is held and what is unpacked, with every expert on the GPU and with them in the computer's memory.
    account: Account,
    apart: Account,
}

/// Why a quantized matrix is not held as the file has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Why {
    /// No product here reads its type.
    Type,
    /// The converter stored its rows, its columns or its values in another form than the products read.
    Form,
    /// It is stacked in one product with a matrix that is not held.
    Beside,
    /// It is an expert's, in the computer's memory, where no expert is held as the file has it.
    Host,
    /// It is a small matrix, or one that is read as 16-bit numbers and not multiplied by.
    Small,
}

impl Why {
    fn words(self) -> &'static str {
        match self {
            Why::Type => "a type that no product here reads yet",
            Why::Form => "stored in another order than the products read",
            Why::Beside => "stacked in one product with a matrix that is unpacked",
            Why::Host => "experts in the computer's memory, which are not held as the file has them yet",
            Why::Small => "small matrices",
        }
    }

    /// Its name in `fit --json`.
    fn name(self) -> &'static str {
        match self {
            Why::Type => "type",
            Why::Form => "form",
            Why::Beside => "beside",
            Why::Host => "host",
            Why::Small => "small",
        }
    }
}

/// Matrices of one type: how many, their bytes in the file and in the GPU's memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sum {
    pub(crate) matrices: usize,
    pub(crate) file: u64,
    pub(crate) memory: u64,
}

impl Sum {
    fn add(&mut self, file: u64, memory: u64) {
        *self = Sum { matrices: self.matrices + 1, file: self.file + file, memory: self.memory + memory };
    }
}

/// What of a GGUF's quantized matrices is held as the file has it, by type, and what is unpacked to 16 bits, by reason and type. The tables that are read by rows in the file are neither.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Account {
    pub(crate) held: BTreeMap<String, Sum>,
    pub(crate) unpacked: BTreeMap<(Why, String), Sum>,
}

impl Account {
    /// Of the file `g`, whose tensors are the release's `outs`: `tensors` held, `rows` those whose rows are read in the file; `apart`: its experts are in the computer's memory.
    fn of(g: &Gguf, outs: &[Out], tensors: &HashMap<String, Kept>, rows: &HashSet<String>, apart: bool) -> Account {
        let mut a = Account::default();
        for o in outs.iter().filter(|o| o.shape.len() >= 2 && !rows.contains(&o.name)) {
            let srcs: Vec<usize> = if o.join.is_empty() { vec![o.src] } else { o.join.iter().map(|p| p.src).collect() };
            let of: Vec<&crate::gguf::Tensor> = srcs.iter().filter_map(|&s| g.tensors.get(s)).filter(|t| quant::block(t.ty).is_some()).collect();
            if of.is_empty() || o.ints.is_some() || o.floats.is_some() {
                continue;
            }
            let mut types: Vec<String> = of.iter().map(|t| t.type_name()).collect();
            types.dedup();
            let types = types.join("+");
            // (its share of the stored tensors': a tensor of a stack has a part of one)
            let values = o.rows * o.cols;
            let each = |t: &crate::gguf::Tensor| t.bytes.unwrap_or(0) as f64 / t.elements().max(1) as f64;
            let file = (of.iter().map(|t| each(t)).sum::<f64>() / of.len() as f64 * values as f64) as u64;
            let host = apart && o.name.contains(".experts.");
            match tensors.get(&o.name).filter(|_| !host) {
                Some(k) => a.held.entry(types).or_default().add(file, k.data_bytes()),
                None => {
                    let why = if host {
                        Why::Host
                    } else if router(&o.name) || !large(o) {
                        Why::Small
                    } else if of.iter().any(|t| kind(t.ty).is_none()) {
                        Why::Type
                    } else if kept_of(g, o).is_some() {
                        Why::Beside
                    } else {
                        Why::Form
                    };
                    a.unpacked.entry((why, types)).or_default().add(file, 2 * values);
                }
            }
        }
        a
    }

    /// The account in lines: what is held, then a line for each reason why something is unpacked.
    pub(crate) fn lines(&self) -> Vec<String> {
        // (what is less than a tenth of a GiB in MiB)
        let gib = |n: u64| if n < (1 << 30) / 10 { format!("{} MiB", n.div_ceil(1 << 20)) } else { crate::ui::gib(n) };
        let many = |n: usize| if n == 1 { "1 matrix".to_string() } else { format!("{n} matrices") };
        let held: Vec<String> = self.held.iter().map(|(t, s)| format!("{t} ({}, {})", many(s.matrices), gib(s.memory))).collect();
        let mut lines = vec![format!("Held as the file has it: {}.", held.join(", "))];
        let mut last: Option<Why> = None;
        for (why, _) in self.unpacked.keys() {
            if last.replace(*why) == Some(*why) {
                continue;
            }
            let of: Vec<(&String, &Sum)> = self.unpacked.iter().filter(|(k, _)| k.0 == *why).map(|(k, s)| (&k.1, s)).collect();
            let (file, memory) = of.iter().fold((0, 0), |a, (_, s)| (a.0 + s.file, a.1 + s.memory));
            let types: Vec<String> = of.iter().map(|(t, s)| format!("{t} ({})", many(s.matrices))).collect();
            lines.push(format!("Unpacked to 16 bits: {}, {}: {} where the file has {}.", types.join(", "), why.words(), gib(memory), gib(file)));
        }
        lines
    }

    pub(crate) fn json(&self) -> serde_json::Value {
        let sum = |t: &str, s: &Sum| serde_json::json!({"type": t, "matrices": s.matrices, "file_bytes": s.file, "bytes": s.memory});
        let held: Vec<serde_json::Value> = self.held.iter().map(|(t, s)| sum(t, s)).collect();
        let unpacked: Vec<serde_json::Value> = self
            .unpacked
            .iter()
            .map(|((why, t), s)| {
                let mut j = sum(t, s);
                j["why"] = why.name().into();
                j
            })
            .collect();
        serde_json::json!({"held": held, "unpacked": unpacked})
    }
}

/// What of a model's matrices is held, for a plan sized by its config: their bytes in bf16 and on the GPU, in all and each layer's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub(crate) all: (u64, u64),
    pub(crate) layers: Vec<(u64, u64)>,
}

static ANY: AtomicBool = AtomicBool::new(false);
static DIRS: Mutex<Vec<(PathBuf, Arc<Held>)>> = Mutex::new(Vec::new());

/// Whether the command `a` may hold a GGUF's blocks at their own size: one that names no level (`named`: the model's own `:level`) and loads the whole model here, on an NVIDIA GPU, this computer's or that of the machine it plans for. A
/// development build's GLYD_ENGINE_GGUF=unpacked decodes them, for a comparison of the two.
pub(crate) fn may(a: &crate::args::Args, named: bool) -> bool {
    use crate::plan::Vendor;
    if named || a.has("lossy") || a.has("weights-dir") || a.has("cluster") || crate::tune!("GLYD_ENGINE_GGUF").as_deref() == Some("unpacked") {
        return false;
    }
    match a.flag("machine") {
        Some(m) => crate::plan::Machine::preset(m).is_none_or(|m| !m.devices.is_empty() && m.devices.iter().all(|d| d.vendor == Vendor::Nvidia)),
        None => !cfg!(target_os = "macos") && crate::vendor::here().vendor == Vendor::Nvidia,
    }
}

/// Whether any directory of this process is held so.
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

fn key(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// Notes that the directory `dir` was made of the GGUF of header `g`, whose tensors are the release's `outs`: `file` is the file itself, None where only its
/// headers were read (a plan). Whether any of its matrices can be held.
pub(crate) fn note(dir: &Path, file: Option<File>, g: &Gguf, outs: &[Out]) -> bool {
    let tensors = held_of(g, outs);
    let rows = crate::runtime::config::ModelConfig::load(dir).map(|c| crate::dynamic::tables::host_names(&c)).unwrap_or_default();
    let rows = rows.into_iter().collect();
    let [account, apart] = [false, true].map(|apart| Account::of(g, outs, &tensors, &rows, apart));
    let held = Held { file, tensors, account, apart };
    let any = !held.tensors.is_empty();
    let (dir, mut dirs) = (key(dir), DIRS.lock().unwrap_or_else(|e| e.into_inner()));
    dirs.retain(|x| x.0 != dir);
    if !held.tensors.is_empty() {
        dirs.push((dir, Arc::new(held)));
        ANY.store(true, Ordering::Relaxed);
    }
    any
}

/// The directory `dir` is read as any other from here on, its blocks decoded.
pub(crate) fn forget(dir: &Path) {
    let dir = key(dir);
    DIRS.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| x.0 != dir);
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
        Some(_) => err("a GGUF's blocks are held whole on one GPU, not a part of each matrix on each: name a level to unpack them (FILE.gguf:penguin)"),
        None => Ok(()),
    }
}

/// The matrices that may be stacked in one product's matrix, whose tensors are held all or none: those of one module (a layer's experts are one) of as many
/// columns.
fn group(name: &str, cols: u64) -> (&str, u64) {
    let module = match name.find(".experts.") {
        Some(i) => &name[..i + ".experts.".len()],
        None => name.rsplitn(3, '.').nth(2).unwrap_or(""),
    };
    (module, cols)
}

/// Whether the tensor is a router's, which its block reads as bf16 and no product here.
fn router(name: &str) -> bool {
    name.ends_with(".gate.weight") || name.contains("router")
}

/// The tensor `o` as the file has it, where its blocks can be held: a matrix of 256 rows and columns or more of types the kernels read, its values as stored
/// and its rows whole rows of the file's in any order (or of the parts the file has it as); its columns in the file's order, or in another by whole blocks
/// or halves of them.
fn kept_of(g: &Gguf, o: &Out) -> Option<Kept> {
    let stored = o.values == Values::Stored && o.turn.is_none() && o.gather.is_empty() && o.batch <= 1 && o.ints.is_none() && o.floats.is_none();
    let whole_parts = o.join.iter().all(|p| !p.turned && p.col == 0 && p.cols == o.cols && p.rows > 0 && p.rows.is_multiple_of(ROWS as u64));
    if !stored || !whole_parts || !large(o) {
        return None;
    }
    let own = [o.shape[o.shape.len() - 2], o.shape[o.shape.len() - 1]];
    if own[1] != o.cols || !own[0].is_multiple_of(ROWS as u64) {
        return None;
    }
    let srcs: Vec<usize> = if o.join.is_empty() { vec![o.src] } else { o.join.iter().map(|p| p.src).collect() };
    let mut types = Vec::with_capacity(srcs.len());
    for s in srcs {
        let t = g.tensors.get(s).filter(|t| t.dims.first() == Some(&o.cols) && takes(t.ty, o.rows, o.cols))?;
        // (columns in another order: every unit of 128, or block of fewer, is one of the file's)
        let unit = quant::block(t.ty)?.0.min(128) as u64;
        let moved = |a: u64| o.col(a).is_multiple_of(unit) && (1..unit).all(|j| o.col(a + j) == o.col(a) + j);
        if !o.contiguous_cols() && !(0..o.cols).step_by(unit as usize).all(moved) {
            return None;
        }
        types.push(t.ty);
    }
    Some(Kept { out: o.clone(), types })
}

/// Whether the tensor is a matrix of 256 rows and columns or more.
fn large(o: &Out) -> bool {
    o.shape.len() >= 2 && o.shape.iter().rev().take(2).all(|&d| d >= 256)
}

/// The tensors of `outs` held (`kept_of`), in a group (`group`) whose every large matrix is.
fn held_of(g: &Gguf, outs: &[Out]) -> HashMap<String, Kept> {
    let all: Vec<(&Out, Option<Kept>)> = outs.iter().filter(|o| large(o) && !router(&o.name)).map(|o| (o, kept_of(g, o))).collect();
    let not: HashSet<(&str, u64)> = all.iter().filter(|x| x.1.is_none()).map(|x| group(&x.0.name, x.0.cols)).collect();
    all.into_iter().filter(|x| !not.contains(&group(&x.0.name, x.0.cols))).filter_map(|(o, k)| Some((o.name.clone(), k?))).collect()
}

impl Held {
    /// Whether every matrix held is of types that the products of a few rows read.
    fn few_rows(&self) -> bool {
        let read = |&ty: &u32| kind(ty).is_some_and(|k| FEW_ROWS >> k & 1 != 0);
        !self.tensors.is_empty() && self.tensors.values().all(|k| k.types.iter().all(read))
    }

    /// What of the file is held and what is unpacked; `apart`: with its experts in the computer's memory.
    pub(crate) fn account(&self, apart: bool) -> &Account {
        if apart {
            &self.apart
        } else {
            &self.account
        }
    }

    /// The rows an item of `members` stacked is read from, where every one of them is held and they are `rows` x `cols` in all; else None (it is decoded).
    fn ranges<'a>(&self, members: &'a [String], rows: usize, cols: usize) -> Option<Vec<Range<'a>>> {
        let (mut out, mut at) = (Vec::with_capacity(members.len()), 0);
        for (i, m) in members.iter().enumerate() {
            if m == ZERO_ROWS {
                if i + 1 != members.len() || at == 0 || at > rows || !takes(Q4_0, (rows - at) as u64, cols as u64) {
                    return None;
                }
                out.push((None, 0, rows - at));
                at = rows;
                continue;
            }
            let part = member_rows(m);
            let name = part.map_or(m.as_str(), |p| p.0);
            let o = &self.tensors.get(name)?.out;
            let (a, b) = part.map_or((0, o.rows as usize), |p| (p.1, p.2));
            // (a tensor of parts changes type at whole row blocks from its first row)
            let odd = !o.join.is_empty() && a % ROWS != 0;
            if o.cols as usize != cols || a >= b || b > o.rows as usize || (b - a) % ROWS != 0 || odd {
                return None;
            }
            out.push((Some(name), a, b - a));
            at += b - a;
        }
        (at == rows && at > 0).then_some(out)
    }

    /// The kind of the row block `b` of `r`.
    fn kind_of(&self, r: &Range, b: usize) -> u32 {
        r.0.and_then(|n| self.tensors.get(n)).map_or(0, |t| t.kind(r.1 + b * ROWS))
    }

    /// The bytes of `r`'s row blocks.
    fn data_bytes(&self, r: &Range, cols: usize) -> u64 {
        (0..r.2 / ROWS).map(|b| block_bytes(self.kind_of(r, b), cols) as u64).sum()
    }

    /// The bytes a pack of `ranges` takes on the GPU.
    fn bytes(&self, ranges: &[Range], cols: usize) -> u64 {
        let data: u64 = ranges.iter().map(|r| self.data_bytes(r, cols)).sum();
        data + (table_bytes(ranges.iter().map(|r| r.2 / ROWS).sum()) + BASE_BYTES) as u64
    }

    /// The bytes the item of `members` stacked takes on the GPU, where it is held.
    pub(crate) fn item_bytes(&self, members: &[String], rows: usize, cols: usize) -> Option<u64> {
        Some(self.bytes(&self.ranges(members, rows, cols)?, cols))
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

    /// `table` with each tensor held at its bytes on the GPU and under its types' names: those every one of the packs `items` with rows of it holds, and
    /// where `experts` the routed experts (the expert cache's places hold them decoded). The bytes of a pack's table go with its first tensor.
    pub(crate) fn table(&self, table: &crate::sizes::Table, items: &[&Item], experts: bool) -> crate::sizes::Table {
        let (mut bytes, mut not) = (HashMap::<&str, u64>::new(), HashSet::<&str>::new());
        for it in items {
            let Some(ranges) = self.ranges(&it.members, it.rows, it.cols) else {
                not.extend(it.members.iter().map(|m| member_rows(m).map_or(m.as_str(), |p| p.0)));
                continue;
            };
            let named: Vec<&Range> = ranges.iter().filter(|r| r.0.is_some()).collect();
            let each: Vec<u64> = named.iter().map(|r| self.data_bytes(r, it.cols)).collect();
            let mut more = self.bytes(&ranges, it.cols) - each.iter().sum::<u64>();
            for (r, own) in named.iter().zip(each) {
                *bytes.entry(r.0.unwrap_or("")).or_default() += own + std::mem::take(&mut more);
            }
        }
        if experts {
            // (a layer's experts stacked: the matrices of one group are one pack)
            let mut stacks = BTreeMap::<(&str, u64), Vec<(&str, &Kept)>>::new();
            for r in table.rows.iter().filter(|r| r.name.contains(".experts.")) {
                if let Some(k) = self.tensors.get(&r.name) {
                    stacks.entry(group(&r.name, k.out.cols)).or_default().push((&r.name, k));
                }
            }
            for ((_, cols), of) in stacks {
                let ranges: Vec<Range> = of.iter().map(|(n, k)| (Some(*n), 0, k.out.rows as usize)).collect();
                let each: Vec<u64> = ranges.iter().map(|r| self.data_bytes(r, cols as usize)).collect();
                let mut more = self.bytes(&ranges, cols as usize) - each.iter().sum::<u64>();
                for ((n, _), own) in of.iter().zip(each) {
                    bytes.insert(n, own + std::mem::take(&mut more));
                }
            }
        }
        let rows = table.rows.iter().map(|r| match (self.tensors.get(&r.name), bytes.get(r.name.as_str())) {
            (Some(k), Some(&bytes)) if !not.contains(r.name.as_str()) => crate::sizes::Row { dtype: k.name(), bytes, ..r.clone() },
            _ => r.clone(),
        });
        crate::sizes::Table { rows: rows.collect() }
    }

    /// The item of `members` stacked, packed from the file; None where it is not held.
    pub(crate) fn pack(&self, members: &[String], rows: usize, cols: usize) -> Result<Option<Packed>> {
        let Some(ranges) = self.ranges(members, rows, cols) else { return Ok(None) };
        let file = self.file.as_ref().ok_or_else(|| Error(format!("{}: the GGUF file's headers alone were read, not its weights", members.join(" + "))))?;
        // (each row block: its range, its first row there and its kind)
        let blocks: Vec<(usize, usize, u32)> =
            ranges.iter().enumerate().flat_map(|(i, r)| (0..r.2 / ROWS).map(move |b| (i, r.1 + b * ROWS, self.kind_of(r, b)))).collect();
        let (mut table, mut at) = (Vec::with_capacity(table_bytes(blocks.len())), 0usize);
        for &(_, _, k) in &blocks {
            let word = table_word(at, k).ok_or_else(|| Error(format!("{}: past {} GiB", members.join(" + "), 128u64 << (32 - KIND_BITS) >> 30)))?;
            table.extend(word.to_le_bytes());
            at += block_bytes(k, cols);
        }
        table.resize(table_bytes(blocks.len()), 0);
        let mut data = vec![0u8; at];
        // (each row block's own bytes, dealt to the threads in runs)
        let mut jobs: Vec<((usize, usize, u32), &mut [u8])> = Vec::with_capacity(blocks.len());
        let mut left = data.as_mut_slice();
        for &b in &blocks {
            let (own, more) = left.split_at_mut(block_bytes(b.2, cols));
            jobs.push((b, own));
            left = more;
        }
        let one = |(i, row, k): (usize, usize, u32), out: &mut [u8]| -> Result<()> {
            let Some(kept) = ranges[i].0.and_then(|n| self.tensors.get(n)) else { return Ok(()) };
            let (o, (src, ty, _)) = (&kept.out, kept.row(row));
            let bytes = file.data(&file.gguf.tensors[src])?;
            let (values, size) = quant::block(ty).unwrap_or((1, 0));
            let each = cols / values * size;
            for r in 0..ROWS {
                let at = kept.row(row + r).2 * each;
                let b = bytes.get(at..at + each).ok_or_else(|| Error(format!("{}: row {} is past its data", o.name, row + r)))?;
                if !put_row(k, r, b, cols, &|c| o.col(c as u64) as usize, out) {
                    return err(format!("{}: row {}: a block's scale is not a finite number", o.name, row + r));
                }
            }
            Ok(())
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(jobs.len() / 16).max(1);
        let run = jobs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let one = &one;
            let all: Vec<_> = jobs.chunks_mut(run).map(|c| s.spawn(move || c.iter_mut().try_for_each(|(b, out)| one(*b, out)))).collect();
            all.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| err("a thread that packs a GGUF's blocks stopped")))
        })?;
        Ok(Some(pack_of(data, table, rows, cols)))
    }
}

/// The table's word of a row block of the kind `k` at the byte `at` of the data; None where it is past what a word places.
fn table_word(at: usize, k: u32) -> Option<u32> {
    u32::try_from(at / 128).ok().filter(|p| p >> (32 - KIND_BITS) == 0).map(|p| p << KIND_BITS | k)
}

/// The types of blocks, a bit each by the kernels' number, that the products of a few rows read (kernels/gguf_rows.cu): Q4_K and Q6_K.
pub(crate) const FEW_ROWS: u32 = 1 << 2 | 1 << 3;

/// The pack of the row blocks `data` that `table` places; tiers[1] has a bit for each type of block in it.
fn pack_of(data: Vec<u8>, table: Vec<u8>, rows: usize, cols: usize) -> Packed {
    let kinds = table.chunks_exact(4).take(rows / ROWS).fold(0, |a, w| a | 1 << (w[0] & 15));
    let words = Words::Tiered { blocks: 0, block_base: 0, tiers: [crate::fold::GGUF_TAG << 24, kinds, 0] };
    Packed { data, b1: table, b2: vec![0; BASE_BYTES], words, rows, cols, from: Default::default() }
}

/// `Held::pack` of the directory `dir` at `level`: None where the matrix is decoded, at a level that is not lossless too.
pub(crate) fn packed(dir: &Path, members: &[String], rows: usize, cols: usize, level: crate::weights::Layout) -> Result<Option<Packed>> {
    match of(dir).filter(|_| lossless(level)) {
        Some(h) => h.pack(members, rows, cols),
        None => Ok(None),
    }
}

/// The levels at which a file's blocks are held: the lossless ones.
pub(crate) fn lossless(level: crate::weights::Layout) -> bool {
    matches!(level, crate::weights::Layout::Tiered | crate::weights::Layout::Twelve)
}

/// What a level that packs a file's values again was measured to cost: of a file of the family, or of any that has no figures of its own (granite 4.2 3B, Q4_K_M); the level; the KL divergence of the next word
/// from the file's own; and of 100 places those whose likeliest next word is the file's (`glyd-engine quality`: 192 places of four texts, 2026-12-30).
const AGAIN: [(Option<Family>, &str, f64, u32); 4] = [
    (None, "kestrel", 0.015, 93),
    (None, "linnet", 0.106, 80),
    (None, "wren", 0.275, 77),
    // (Qwen4-35B-A3B UD-IQ4_XS in the level's smallest form, all but the residual streams' mixers in four bits, as a 24 GB card has it; against the file as it is)
    (Some(Family::Qwen4), "wren", 0.068, 90),
];

/// The divergence up to which a level is close to the file: one is taken in the file's place, for its room, only where a reading says it is. A file and a level nobody read stay with the file as it is.
const CLOSE: f64 = 0.1;

/// What `level` was measured to cost a file of `family`: its own figures, else any file's.
fn measured(family: Option<Family>, level: &str) -> Option<(f64, u32)> {
    let of = |f: Option<Family>| AGAIN.iter().find(|x| x.0 == f && x.1 == level).map(|x| (x.2, x.3));
    family.and_then(|f| of(Some(f))).or_else(|| of(None))
}

/// Whether `level` is known to be close to a file of `family` that it packs again.
pub(crate) fn close(family: Option<Family>, level: &str) -> bool {
    measured(family, level).is_some_and(|m| m.0 <= CLOSE)
}

/// That cost in words; None for a level that was not measured.
pub(crate) fn again(family: Option<Family>, level: &str) -> Option<String> {
    let (_, same) = measured(family, level)?;
    Some(format!(
        "{level} rounds this file's values a second time: with a file that was measured, the likeliest next word was the file's own at {same} of 100 places"
    ))
}

/// The level of a file's faster form: the one whose codes are closest to the file's values. The lower ones are faster still and round what is rounded already much further away.
pub(crate) const FASTER: &str = "kestrel";

/// What a start and `glyd fit` say beside a file that runs as it is: the faster form of it, by the name `model` it was given by, and what that is. None for a family that has no such level, and none for a
/// file whose every held matrix the products of a few rows read (`FEW_ROWS`): as it is it was the faster one where they run (Q4_K_M of two models on an L4, 2026-12-30), and this is said before the GPU is known.
pub(crate) fn faster(held: &Held, model: &str, c: &crate::runtime::config::ModelConfig) -> Option<String> {
    if held.few_rows() {
        return None;
    }
    let bare = crate::levels::split_tag(model).0;
    let row = crate::support::row(c.family()?);
    let bits = crate::plan::sizing::bits(crate::weights::Layout::Int6);
    row.levels_now(bare).contains(&FASTER).then(|| {
        format!(
            "Faster, and close to the file: {bare}:{FASTER}, which rounds the file's values once more, to about {bits:.1} bits a weight, and packs the model once, at its first start."
        )
    })
}

/// The name of a type by the kernels' number.
#[cfg(feature = "dev")]
pub(crate) fn kind_name(kind: u32) -> &'static str {
    TYPES[(kind & 15) as usize].1
}

fn name_of(ty: u32) -> &'static str {
    kind(ty).map_or("", |k| TYPES[k as usize].1)
}

/// A weight's lane, pair and half in its step: a row block's row `r`, column `c` of 16 (row 8 n + g; the pair 2 n + c / 8 of lane 4 g + c % 8 / 2, a weight
/// each half).
fn place(r: usize, c: usize) -> (usize, usize, usize) {
    (4 * (r % 8) + c % 8 / 2, 2 * (r / 8) + c / 8, c % 2)
}

/// Where a weight's bit, two bits, four bits and byte lie in the plane of each: the word's byte, and the bits' place in the word.
fn one_at(r: usize, c: usize) -> (usize, usize) {
    let (lane, pair, half) = place(r, c);
    (4 * lane, pair + 16 * half)
}

fn two_at(r: usize, c: usize) -> (usize, usize) {
    let (lane, pair, half) = place(r, c);
    (4 * (lane + 32 * (pair / 8)), 2 * (pair % 8) + 16 * half)
}

fn four_at(r: usize, c: usize) -> (usize, usize) {
    let (lane, pair, half) = place(r, c);
    (8 * (lane + 32 * (pair / 8)) + 4 * (pair / 4 % 2), 4 * (pair % 4) + 16 * half)
}

fn eight_at(r: usize, c: usize) -> (usize, usize) {
    let (lane, pair, half) = place(r, c);
    (8 * (lane + 32 * (pair / 4)) + 4 * (pair / 2 % 2), 16 * (pair % 2) + 8 * half)
}

/// Where the point of a weight lies in its step's points, and its high bits (`bits` of them) in theirs: points of four values, or of eight.
fn point_at(r: usize, c: usize, four: bool, bits: usize) -> (usize, (usize, usize)) {
    let (lane, pair, _) = place(r, c);
    let i = if four { lane / 2 } else { lane / 4 };
    (16 * i + pair, (2 * bits * i, bits * pair))
}

fn or_bits(out: &mut [u8], (at, bits): (usize, usize), v: u32) {
    out[at + bits / 8] |= (v << (bits % 8)) as u8;
}

fn bits_of(b: &[u8], (at, bits): (usize, usize)) -> u32 {
    (b[at + bits / 8] >> (bits % 8)) as u32
}

/// The bits a point's index has past eight.
fn high_bits(ty: u32) -> usize {
    match ty {
        IQ3_S | IQ2_XS => 1,
        IQ2_S => 2,
        _ => 0,
    }
}

/// The code of value `i` of a block `b` of the type `ty`, with no sign: its high bit (Q5_K, Q3_K), two bits (or Q6_K's high two), four bits and byte, those its
/// planes have.
fn code(ty: u32, b: &[u8], i: usize) -> u32 {
    u32::from(match ty {
        Q4_0 | IQ4_NL => quant::nibble(&b[2..], i),
        Q8_0 => b[2 + i] ^ 0x80,
        Q4_K => quant::paired(&b[16..144], i),
        Q5_K => quant::paired(&b[48..176], i) | (b[16 + i % 32] >> (i / 32) & 1) << 4,
        Q6_K => quant::six(b, i),
        Q3_K => quant::two(&b[32..96], i) | (b[i % 32] >> (i / 32) & 1) << 2,
        Q2_K => quant::two(&b[16..80], i),
        IQ4_XS => quant::nibble(&b[8 + i / 32 * 16..], i % 32),
        _ => b[2 + i / 4] >> (2 * (i % 4)) & 3,
    })
}

/// The scales of the run of values from `i` of a block `b` of the type `ty`, as the pack has them: two bytes, one, or the low four bits of one.
fn scales_at(ty: u32, b: &[u8], i: usize) -> [u8; 2] {
    let run = i / 32;
    match ty {
        Q4_K | Q5_K => quant::scale_offset(&b[4..16], run).into(),
        Q6_K => [b[192 + i / 16], 0],
        Q3_K => [quant::scale_q3(&b[96..108], i / 16) as u8, 0],
        Q2_K => [b[i / 16], 0],
        IQ4_XS => [quant::scale_xs(b, run) as u8, 0],
        IQ3_XXS => [b[69 + 4 * run] >> 4, 0],
        IQ3_S => [b[106 + run / 2] >> (4 * (run % 2)) & 15, 0],
        IQ2_XXS => [b[9 + 8 * run] >> 4, 0],
        IQ2_XS => [b[66 + run] >> (4 * (i / 16 % 2)) & 15, 0],
        IQ2_S => [b[74 + run] >> (4 * (i / 16 % 2)) & 15, 0],
        _ => [0; 2],
    }
}

/// The point's index of the values from `i` (four, or eight) of a block `b` of the IQ3 or IQ2 type `ty`.
fn point(ty: u32, b: &[u8], i: usize) -> u32 {
    let (run, g) = (i / 32, i % 32 / 8);
    let k = i % 32 / 4;
    match ty {
        IQ3_XXS => b[2 + 8 * run + k] as u32,
        IQ3_S => b[2 + 8 * run + k] as u32 | (b[66 + run] as u32 >> k & 1) << 8,
        IQ2_XXS => b[2 + 8 * run + g] as u32,
        IQ2_XS => u16::from_le_bytes([b[2 + 2 * (4 * run + g)], b[3 + 2 * (4 * run + g)]]) as u32 & 511,
        _ => b[2 + 4 * run + g] as u32 | (b[66 + run] as u32 >> (2 * g) & 3) << 8,
    }
}

/// The signs of the eight values from `i` of a block `b` of the IQ3 or IQ2 type `ty`, bit `j` value `j`'s.
fn signs(ty: u32, b: &[u8], i: usize) -> u8 {
    let (run, g) = (i / 32, i % 32 / 8);
    let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    match ty {
        IQ3_XXS => quant::signs(word(66 + 4 * run) >> (7 * g)),
        IQ3_S => b[74 + 4 * run + g],
        IQ2_XXS => quant::signs(word(6 + 8 * run) >> (7 * g)),
        IQ2_XS => quant::signs(b[3 + 2 * (4 * run + g)] as u32 >> 1),
        _ => b[34 + 4 * run + g],
    }
}

/// Where a block's own fp16s lie: d, and dmin where it has one.
fn own_at(ty: u32) -> &'static [usize] {
    match ty {
        Q4_K | Q5_K => &[0, 2],
        Q2_K => &[80, 82],
        Q6_K => &[208],
        Q3_K => &[108],
        _ => &[0],
    }
}

/// Row `r` of a row block, the file's blocks `b`, put in the row block's bytes `out` (zeros before), column `c` of it the file's `col(c)`; false where a scale
/// is not finite.
fn put_row(kind: u32, r: usize, b: &[u8], cols: usize, col: &dyn Fn(usize) -> usize, out: &mut [u8]) -> bool {
    let (f, ty) = (form(kind), TYPES[(kind & 15) as usize].0);
    let Some((values, size)) = quant::block(ty) else { return false };
    let (codes, scales) = out.split_at_mut(cols / STEP * f.step());
    let (at, own) = (8 * (r % 8) + r / 8, own_at(ty));
    let mut ok = true;
    for (u, scales) in scales.chunks_exact_mut(f.unit_bytes()).enumerate() {
        let (from, to) = (col(u * f.unit), u * f.unit);
        let (q, from) = (&b[from / values * size..(from / values + 1) * size], from % values);
        for (j, &h) in own.iter().enumerate() {
            ok &= u16::from_le_bytes([q[h], q[h + 1]]) & 0x7C00 != 0x7C00;
            scales[2 * own.len() * at + 2 * j..][..2].copy_from_slice(&q[h..h + 2]);
        }
        for run in 0..if f.scales > 0 { f.unit / f.run } else { 0 } {
            let (s, to) = (scales_at(ty, q, from + run * f.run), &mut scales[f.own + run * f.scales..][..f.scales]);
            match f.scales {
                128 => to[2 * at..][..2].copy_from_slice(&s),
                64 => to[at] = s[0],
                // (four bits a row, bits 4 n of word g)
                _ => or_bits(to, (4 * (r % 8), 4 * (r / 8)), s[0] as u32),
            }
        }
        for i in 0..f.unit {
            let (c, from) = ((to + i) % STEP, from + i);
            let step = &mut codes[(to + i) / STEP * f.step()..][..f.step()];
            if f.points > 0 {
                or_bits(step, one_at(r, c), (signs(ty, q, from) >> (i % 8) & 1) as u32);
                let (four, bits) = (f.points == 256, high_bits(ty));
                if i % if four { 4 } else { 8 } == 0 {
                    let (index, (low, high)) = (point(ty, q, from), point_at(r, c, four, bits));
                    step[f.one + low] = index as u8;
                    if bits > 0 {
                        or_bits(&mut step[f.one + f.points..], high, index >> 8);
                    }
                }
                continue;
            }
            let v = code(ty, q, from);
            // (the low bits in the widest plane, the others above them)
            let low = if f.four > 0 { 4 } else { 2 };
            if f.eight > 0 {
                or_bits(step, eight_at(r, c), v);
            }
            if f.four > 0 {
                or_bits(&mut step[f.one + f.two..], four_at(r, c), v & 15);
            }
            if f.two > 0 {
                or_bits(&mut step[f.one..], two_at(r, c), if f.four > 0 { v >> 4 } else { v & 3 });
            }
            if f.one > 0 {
                or_bits(step, one_at(r, c), v >> low);
            }
        }
    }
    ok
}

/// The code of a row block's row `r`, column `c` of 16 in its step's bytes, as the kernels make it: with no sign, the IQ types' level plus 128.
fn read_code(kind: u32, f: &Form, step: &[u8], r: usize, c: usize) -> u32 {
    use crate::gguf_iq_grids as grids;
    let ty = TYPES[(kind & 15) as usize].0;
    if f.points > 0 {
        let (four, bits) = (f.points == 256, high_bits(ty));
        let (low, high) = point_at(r, c, four, bits);
        let more = if bits > 0 { bits_of(&step[f.one + f.points..], high) & ((1 << bits) - 1) } else { 0 };
        let i = step[f.one + low] as usize | (more as usize) << 8;
        let level = match ty {
            IQ3_XXS => grids::IQ3XXS_LEVELS[(grids::IQ3XXS[i] >> (3 * (c % 4)) & 7) as usize] as i32,
            IQ3_S => grids::IQ3S_LEVELS[(grids::IQ3S[i] >> (3 * (c % 4)) & 7) as usize] as i32,
            _ => {
                let p = match ty {
                    IQ2_XXS => grids::IQ2XXS[i],
                    IQ2_XS => grids::IQ2XS[i],
                    _ => grids::IQ2S[i],
                };
                f32::from(grids::IQ2_LEVELS[(p >> (2 * (c % 8)) & 3) as usize]) as i32
            }
        };
        return (128 + if bits_of(step, one_at(r, c)) & 1 == 1 { -level } else { level }) as u32;
    }
    let mut v = 0;
    let low = if f.four > 0 { 4 } else { 2 };
    if f.eight > 0 {
        v = bits_of(step, eight_at(r, c)) & 0xFF;
    }
    if f.four > 0 {
        v = bits_of(&step[f.one + f.two..], four_at(r, c)) & 15;
    }
    if f.two > 0 {
        v |= (bits_of(&step[f.one..], two_at(r, c)) & 3) << if f.four > 0 { 4 } else { 0 };
    }
    if f.one > 0 {
        v |= (bits_of(step, one_at(r, c)) & 1) << low;
    }
    match ty {
        IQ4_NL | IQ4_XS => (128 + quant::LEVELS[v as usize] as i32) as u32,
        _ => v,
    }
}

/// The scale and the offset of a row block's row `r` for the 16 values from column `c`, of the row block's scales: a weight is its code times the first less the
/// second.
fn read_scale(kind: u32, f: &Form, scales: &[u8], r: usize, c: usize) -> (f32, f32) {
    let (ty, at) = (TYPES[(kind & 15) as usize].0, 8 * (r % 8) + r / 8);
    let unit = &scales[c / f.unit * f.unit_bytes()..];
    let half = |at: usize| f16_to_f32(u16::from_le_bytes([unit[at], unit[at + 1]]));
    let run = &unit[f.own + c % f.unit / f.run * f.scales..];
    if f.own == 256 {
        let (d, dmin) = (half(4 * at), half(4 * at + 2));
        let (s, m) = if ty == Q2_K { (run[at] & 15, run[at] >> 4) } else { (run[2 * at], run[2 * at + 1]) };
        return (d * s as f32, dmin * m as f32);
    }
    let nibble = || (2 * (bits_of(run, (4 * (r % 8), 4 * (r / 8))) & 15) + 1) as f32;
    let (s, bias) = match ty {
        Q4_0 => (1.0, 8.0),
        Q2_0 => (1.0, 1.0),
        Q6_K => (run[at] as i8 as f32, 32.0),
        Q3_K => (run[at] as i8 as f32, 4.0),
        IQ4_XS => (run[at] as i8 as f32, 128.0),
        IQ3_XXS => (nibble() * 0.25, 128.0),
        IQ3_S => (nibble(), 128.0),
        IQ2_XXS | IQ2_XS | IQ2_S => (nibble() * 0.125, 128.0),
        _ => (1.0, 128.0),
    };
    let s = half(2 * at) * s;
    (s, bias * s)
}

/// The bf16 words of a pack of a file's blocks ([rows, cols]), decoded on the host as the kernels decode it: `PackBuf::words`' of the tag. False where the
/// buffers are not those of such a pack.
pub(crate) fn unpack(data: &[u8], table: &[u8], rows: usize, cols: usize, out: &mut [u16]) -> bool {
    if out.len() != rows * cols || !rows.is_multiple_of(ROWS) || cols == 0 || table.len() < rows / ROWS * 4 {
        return false;
    }
    for (rb, words) in out.chunks_exact_mut(ROWS * cols).enumerate() {
        let word = u32::from_le_bytes([table[4 * rb], table[4 * rb + 1], table[4 * rb + 2], table[4 * rb + 3]]);
        let (kind, at) = (word & ((1 << KIND_BITS) - 1), (word >> KIND_BITS) as usize * 128);
        if (kind & 15) as usize >= TYPES.len() {
            return false;
        }
        let f = form(kind);
        if !cols.is_multiple_of(f.unit) {
            return false;
        }
        let Some(b) = data.get(at..at + f.block(cols)) else { return false };
        let (codes, scales) = b.split_at(cols / STEP * f.step());
        for (r, row) in words.chunks_exact_mut(cols).enumerate() {
            for ((k, run), step) in row.chunks_exact_mut(STEP).enumerate().zip(codes.chunks_exact(f.step())) {
                let (s, m) = read_scale(kind, &f, scales, r, k * STEP);
                for (c, w) in run.iter_mut().enumerate() {
                    *w = bf16_nearest((read_code(kind, &f, step, r, c) as f32).mul_add(s, -m));
                }
            }
        }
    }
    true
}

/// A row's blocks of the type `ty`, its codes and its scales a fixed sequence from `seed`: every scale a finite fp16.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn blocks(ty: u32, values: usize, seed: &mut u64) -> Vec<u8> {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    };
    let (n, size) = quant::block(ty).unwrap_or((1, 0));
    let mut out = Vec::new();
    for _ in 0..values / n {
        let mut b: Vec<u8> = (0..size).map(|_| next() as u8).collect();
        // (fp16 of 2^-9 or so: a model's scales, both signs)
        for &a in own_at(ty) {
            b[a..a + 2].copy_from_slice(&((next() as u16 & 0x83FF) | 0x1800 | (next() as u16 & 0x0400)).to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The bf16 words the decoded path holds of `bytes`, a zero's sign left out (`plain`).
#[cfg(any(test, feature = "dev"))]
pub(crate) fn decoded(ty: u32, bytes: &[u8]) -> Vec<u16> {
    let mut v = Vec::new();
    quant::dequantize(ty, bytes, &mut v);
    v.into_iter().map(bf16_nearest).map(plain).collect()
}

#[cfg(any(test, feature = "dev"))]
pub(crate) fn plain(w: u16) -> u16 {
    if w == 0x8000 {
        0
    } else {
        w
    }
}

/// What of a file is held, as a table for a test: the release's tensors by name, layers together, those decoded with why.
#[cfg(test)]
pub(crate) fn report(g: &Gguf, outs: &[Out]) -> String {
    let held = Held { file: None, tensors: held_of(g, outs), account: Account::default(), apart: Account::default() };
    let mut rows = BTreeMap::<(bool, String), (usize, u64, u64, u64, BTreeMap<String, usize>)>::new();
    for o in outs.iter().filter(|o| o.shape.len() >= 2) {
        let layerless = o.name.split('.').map(|p| if p.bytes().all(|c| c.is_ascii_digit()) { "N" } else { p }).collect::<Vec<_>>().join(".");
        let own = held.tensors.get(&o.name);
        let bf16 = 2 * o.rows * o.cols;
        let gpu = own.map_or(bf16, |_| held.data_bytes(&(Some(o.name.as_str()), 0, o.rows as usize), o.cols as usize));
        let srcs: Vec<usize> = if o.join.is_empty() { vec![o.src] } else { o.join.iter().map(|p| p.src).collect() };
        let file = srcs.iter().filter_map(|&s| g.tensors.get(s)).map(|t| (t.bytes.unwrap_or(0) as f64 / t.dims.iter().product::<u64>().max(1) as f64, t));
        let file: f64 = file.map(|(each, _)| each * (o.rows * o.cols) as f64 / srcs.len() as f64).sum();
        let why = match own {
            Some(k) => k.name(),
            None => format!(
                "{} {:?}{}",
                srcs.iter().filter_map(|&s| g.tensors.get(s)).map(|t| t.type_name()).collect::<Vec<_>>().join("+"),
                o.shape,
                if o.contiguous_cols() { "" } else { " columns moved" }
            ),
        };
        let e = rows.entry((own.is_none(), layerless)).or_default();
        *e = (e.0 + 1, e.1 + bf16, e.2 + file as u64, e.3 + gpu, std::mem::take(&mut e.4));
        *e.4.entry(why).or_default() += 1;
    }
    let gb = |b: u64| b as f64 / 1e9;
    let all = rows.values().fold((0, 0, 0), |a, r| (a.0 + r.1, a.1 + r.2, a.2 + r.3));
    let line = |((no, n), r): (&(bool, String), &(usize, u64, u64, u64, BTreeMap<String, usize>))| {
        format!("  {} {n} x{}: bf16 {:.2} file {:.2} gpu {:.2} GB {:?}\n", if *no { "DECODED" } else { "held" }, r.0, gb(r.1), gb(r.2), gb(r.3), r.4)
    };
    rows.iter().map(line).collect::<String>() + &format!("  in all: bf16 {:.2}, file {:.2}, gpu {:.2} GB\n", gb(all.0), gb(all.1), gb(all.2))
}

/// The kinds a check packs: every type the decoder knows, and those whose scales may be for units of 128 columns so too.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn kinds() -> Vec<u32> {
    let whole = (0..TYPES.len() as u32).filter(|&k| quant::block(TYPES[k as usize].0).is_some());
    whole.clone().chain(whole.filter(|&k| form(k).unit == 256).map(|k| k | HALVES)).collect()
}

/// A pack of `rows` x `cols` whose row blocks are of `kinds()` in turn from `first` on, random, with the bf16 words the decoded path holds of them. A kind of
/// halves has its columns in another order than its blocks', by 128s.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn random(rows: usize, cols: usize, first: usize, seed: &mut u64) -> (Packed, Vec<u16>) {
    let mut kinds = kinds();
    let from = first % kinds.len();
    kinds.rotate_left(from);
    let (p, w) = random_of(rows, cols, &kinds, seed);
    (p, w.into_iter().map(bf16_nearest).map(plain).collect())
}

/// `random` with row blocks of `kinds` in turn, and the file's own values, not rounded.
#[cfg(any(test, feature = "dev"))]
pub(crate) fn random_of(rows: usize, cols: usize, kinds: &[u32], seed: &mut u64) -> (Packed, Vec<f32>) {
    let (mut data, mut table, mut want) = (Vec::new(), Vec::new(), Vec::with_capacity(rows * cols));
    for rb in 0..rows / ROWS {
        let k = kinds[rb % kinds.len()];
        table.extend(table_word(data.len(), k).unwrap_or(0).to_le_bytes());
        let mut out = vec![0u8; block_bytes(k, cols)];
        // (the 128s of columns from the last to the first)
        let col = |c: usize| if k & HALVES != 0 { cols - 128 - c / 128 * 128 + c % 128 } else { c };
        for r in 0..ROWS {
            let ty = TYPES[(k & 15) as usize].0;
            let b = blocks(ty, cols, seed);
            put_row(k, r, &b, cols, &col, &mut out);
            let mut own = Vec::new();
            quant::dequantize(ty, &b, &mut own);
            want.extend((0..cols).map(|c| own[col(c)]));
        }
        data.extend(out);
    }
    table.resize(table_bytes(rows / ROWS), 0);
    (pack_of(data, table, rows, cols), want)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row block packed is, decoded, the decoded path's values of the file's blocks, for each type, in the file's order of columns and in another, at
    /// several widths; and row blocks of different types in one pack are each its own.
    #[test]
    fn a_pack_decodes_to_the_decoded_paths_values() {
        let mut seed = 7;
        let n = kinds().len();
        assert!(n >= 23, "{n} kinds");
        for cols in [256, 512, 1280] {
            let (p, want) = random((n + 1) * ROWS, cols, 0, &mut seed);
            let mut got = vec![0u16; want.len()];
            assert!(unpack(&p.data, &p.b1, p.rows, cols, &mut got));
            for (rb, (g, w)) in got.chunks(ROWS * cols).zip(want.chunks(ROWS * cols)).enumerate() {
                let k = kinds()[rb % n];
                assert!(g.iter().map(|&x| plain(x)).eq(w.iter().copied()), "{} ({k}), {cols} columns", TYPES[(k & 15) as usize].1);
            }
        }
    }

    /// A row block takes about the file's bytes: within a sixteenth, in the file's order of columns.
    #[test]
    fn a_pack_is_about_the_files_size() {
        for k in kinds().into_iter().filter(|k| k & HALVES == 0) {
            let ty = TYPES[k as usize].0;
            let (values, size) = quant::block(ty).unwrap();
            let (own, file) = (block_bytes(k, 256), ROWS * 256 / values * size);
            assert!(own >= file && own * 16 <= file * 17, "{}: {own} of {file}", name_of(ty));
            assert!(own.is_multiple_of(128) && block_bytes(k | HALVES, 256).is_multiple_of(128));
        }
    }

    /// A scale that is no finite number is refused, not packed.
    #[test]
    fn a_scale_that_is_not_finite_is_refused() {
        for k in kinds() {
            let ty = TYPES[(k & 15) as usize].0;
            for &h in own_at(ty) {
                let mut b = blocks(ty, 256, &mut 3);
                b[h..h + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
                assert!(!put_row(k, 0, &b, 256, &|c| c, &mut vec![0u8; block_bytes(k, 256)]), "{}", name_of(ty));
            }
        }
    }

    /// The tensors that may be stacked in one matrix are one group.
    #[test]
    fn a_layers_experts_are_one_group() {
        assert_eq!(group("model.layers.3.mlp.experts.7.gate_proj.weight", 512), group("model.layers.3.mlp.experts.0.up_proj.weight", 512));
        assert_ne!(group("model.layers.3.mlp.experts.7.gate_proj.weight", 512), group("model.layers.3.mlp.experts.0.down_proj.weight", 256));
        assert_eq!(group("model.layers.3.self_attn.q_proj.weight", 512), ("model.layers.3.self_attn", 512));
        assert_ne!(group("model.layers.3.mlp.up_proj.weight", 512), group("model.layers.4.mlp.up_proj.weight", 512));
        assert_eq!(group("lm_head.weight", 512), ("", 512));
    }

    /// The kernels' points of the grids are the decoder's, one grid after another.
    #[test]
    fn the_kernels_grids_are_the_decoders() {
        use crate::gguf_iq_grids as grids;
        let text = include_str!("../../gpu/glyd_gpu_kernels.h");
        let from = text.split_once("GGUF_GRIDS[2560] = {").unwrap().1.split_once('}').unwrap().0;
        let got: Vec<u16> = from.split(',').map(str::trim).filter(|x| !x.is_empty()).map(|x| u16::from_str_radix(&x[2..], 16).unwrap()).collect();
        assert_eq!(got, [&grids::IQ3XXS[..], &grids::IQ3S, &grids::IQ2XXS, &grids::IQ2XS, &grids::IQ2S].concat());
    }
}
