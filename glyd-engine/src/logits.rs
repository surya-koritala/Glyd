//! Per-model logits tests (R7): each model the engine runs has a fixture of reference logits on fixed tokens, and `logitscheck` compares the engine's logits with it on every merge (gpu-tests.yml).
//!
//! A fixture (`tests/logits/CASE.json.gz`, format glyd-logits/1) holds the fixed tokens (a prompt, decode steps fed one at a time, and a longer prompt that crosses the chunk size), and for the
//! last position of each pass a row: the 64 largest logits with their token ids, the log of the sum of exponentials over the vocabulary, and a hash of every logit's bits. It says where the
//! numbers came from (`provenance`: the CPU reference of src/*_ref.rs, transformers on a named GPU, or a release's own engine where no reference exists) and, for each level, the bound the
//! engine must stay within:
//!   bits: the row's hash is the reference's (every logit the same to the bit: where the code promises it, the engine against itself or against a CPU reference of the same arithmetic);
//!   kl:   the KL divergence of the reference's softmax from the engine's, over the reference's 64 largest tokens and the tail as one bin, at most `max` and `mean` on average, and the engine's
//!         best token the reference's at every position where the reference's lead over its second is past 0.1 (a lead within the roundings is a coin's toss), `top1` of them at least.
//!
//! `logitscheck [CASE...] [--fixtures DIR] [--cpu-ref | --cpu-backend]` runs the engine (or, with --cpu-ref, the CPU reference, to see the fixture is still what the reference makes;
//! with --cpu-backend, the CPU backend of src/runtime/cpu.rs through its scheduler's step, to the bit of the layer kinds' reference's fixtures), `logitsrecord CASE --from cpu|engine`
//! writes a fixture, tools/logits_ref_hf.py writes the ones whose reference is transformers. A development build's only.

mod exact;

use crate::cpu_cb::Fmt;
use crate::dynamic::{Dyn, Opts as DynOpts};
use crate::ffi::{err, Error, Result};
use crate::weights::Layout;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "glyd-logits/1";
/// The words of a case's engine that is not built yet (its fixture the CPU reference's): logitscheck skips its levels.
pub const NOT_ON_EXECUTOR: &str = "not on the executor yet";
/// The largest logits a row keeps.
pub const TOPK: usize = 64;
/// A reference's lead of its best logit over its second that counts for the greedy-token check (the bf16 roundings of two near ties decide those).
pub const CLEAR_LEAD: f32 = 0.1;

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// One pass's last position: the largest logits, the log-sum-exp of the whole row, and a hash of its bits.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub lse: f64,
    pub hash: u64,
}

fn lse_of(l: &[f32]) -> f64 {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
}

/// FNV-1a over the bits of every logit.
fn hash_of(l: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in l {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

impl Row {
    /// The row of a full logit vector: its 64 largest (a tie by the smaller token), the log-sum-exp, the hash. A logit that is not a number is an error.
    pub fn from_logits(l: &[f32]) -> Result<Row> {
        if let Some(i) = l.iter().position(|x| !x.is_finite()) {
            return err(format!("logit {i} is {}: not a finite number", l[i]));
        }
        let k = TOPK.min(l.len());
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        let order = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, order);
            idx.truncate(k);
        }
        idx.sort_unstable_by(order);
        Ok(Row { logits: idx.iter().map(|&i| l[i as usize]).collect(), ids: idx, lse: lse_of(l), hash: hash_of(l) })
    }
}

/// What the engine's logits at a level must be within.
#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    Bits,
    Kl { mean: f64, max: f64, top1: f64 },
}

#[derive(Clone, Debug)]
pub struct LevelBound {
    pub level: String,
    pub bound: Bound,
}

#[derive(Clone, Debug)]
pub struct Fixture {
    pub case: String,
    pub family: String,
    pub model: String,
    pub provenance: BTreeMap<String, String>,
    /// The kernel set whose bits these are (`pin_key`: "sm89-geforce-80sm"), where the bound is `bits` of an engine's own output: another set's kernels or launches differ in the
    /// last bits, so a GPU of another key skips them.
    pub gpu: Option<String>,
    pub bounds: Vec<LevelBound>,
    pub prompt: Vec<u32>,
    pub decode: Vec<u32>,
    pub long: Vec<u32>,
    /// The prompt's row, each decode step's, then the long prompt's (where there is one).
    pub rows: Vec<Row>,
}

impl Fixture {
    pub fn expected_rows(&self) -> usize {
        1 + self.decode.len() + (!self.long.is_empty()) as usize
    }

    /// What a comparison with this fixture shows (`Held`): a fixture with a kernel set is the engine's own recorded output, a pin.
    pub fn held(&self) -> Held {
        if self.gpu.is_some() {
            Held::Pin
        } else {
            Held::Reference
        }
    }
}

/// What a fixture holds the engine to. `Reference`: another implementation's numbers (a CPU reference, transformers), within a bound: it shows the logits are right
/// to that bound. `Pin`: the engine's own output as one kernel set recorded it, bit for bit: it shows the logits have not moved since, and nothing of whether
/// they were right when recorded. A case with pins alone is said to be pinned only, never within bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    Reference,
    Pin,
}

impl Held {
    /// The word a passing line starts with: PASS for a reference's bound kept, PIN for recorded bits unchanged.
    pub fn passed(self) -> &'static str {
        match self {
            Held::Reference => "PASS",
            Held::Pin => "PIN ",
        }
    }
    /// The tag a line's bound carries.
    pub fn tag(self) -> &'static str {
        match self {
            Held::Reference => "a reference",
            Held::Pin => "a pin: the engine's own recorded output",
        }
    }
}

/// A run's comparisons counted by what held them, and the cases nothing or a pin alone held.
#[derive(Default, Debug)]
pub struct Tally {
    pub refs: usize,
    pub pins: usize,
    /// Cases whose only comparisons were pins.
    pub pinned_only: Vec<String>,
    /// Cases with nothing compared, each with why: failures.
    pub none: Vec<(String, String)>,
    /// Cases whose engine is not built: named, not held.
    pub waits: Vec<String>,
    /// Cases held to a reference whose pins are all another kernel set's: named, their bits not held on this GPU.
    pub unpinned: Vec<String>,
}

impl Tally {
    pub fn add(&mut self, h: Held) {
        match h {
            Held::Reference => self.refs += 1,
            Held::Pin => self.pins += 1,
        }
    }
    /// A case's end: `refs` and `pins` its comparisons, `waiting` its engine not built, `others` the kernel sets whose bits it has and this GPU cannot be held to
    /// (`pin_key`). The line to print for a case no reference held, if any.
    pub fn case(&mut self, id: &str, refs: usize, pins: usize, waiting: bool, others: &[String]) -> Option<String> {
        if refs > 0 {
            return None;
        }
        if pins > 0 {
            self.pinned_only.push(id.to_string());
            return Some(format!(
                "PIN  {id:12} pinned only: no reference holds this case; its fixtures are the engine's own recorded bits, which show a change and not that the logits are right"
            ));
        }
        if waiting {
            self.waits.push(id.to_string());
            return None;
        }
        if others.is_empty() {
            return None;
        }
        let why = format!("its fixtures are the bits of {}", others.join(", "));
        self.none.push((id.to_string(), why.clone()));
        Some(format!("FAIL {id:12} nothing compared: {why}, another kernel set"))
    }
    /// The cases that fail for having nothing compared.
    pub fn failed(&self) -> Vec<String> {
        self.none.iter().map(|(c, why)| format!("{c}: nothing compared ({why})")).collect()
    }
    /// "N held to a reference, M pinned, K not held", then the cases pinned only and not held by name.
    pub fn summary(&self) -> String {
        let mut s = format!("{} held to a reference, {} pinned, {} not held", self.refs, self.pins, self.none.len() + self.waits.len());
        if !self.pinned_only.is_empty() {
            s += &format!("; pinned only (no reference): {}", self.pinned_only.join(", "));
        }
        if !self.none.is_empty() {
            s += &format!("; not held: {}", self.none.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", "));
        }
        if !self.waits.is_empty() {
            s += &format!("; not held, no engine yet: {}", self.waits.join(", "));
        }
        if !self.unpinned.is_empty() {
            s += &format!("; held to a reference, no pin of this kernel set: {}", self.unpinned.join(", "));
        }
        s
    }
}

use serde_json::{json, Value};

fn row_json(r: &Row) -> Value {
    // (an f32 prints as its shortest text and reads back to the same bits)
    json!({"ids": r.ids, "logits": r.logits.iter().map(|&x| serde_json::Number::from_f64(x as f64).map_or(Value::Null, Value::Number)).collect::<Vec<_>>(), "lse": r.lse, "hash": format!("{:016x}", r.hash)})
}

/// A row as `row_json` writes it.
fn row_of_json(r: &Value) -> Result<Row> {
    let bad = |what: &str| Error(format!("a logits fixture: {what}"));
    let ids = r["ids"]
        .as_array()
        .ok_or_else(|| bad("row ids"))?
        .iter()
        .map(|x| x.as_u64().map(|n| n as u32).ok_or_else(|| bad("row id")))
        .collect::<Result<Vec<_>>>()?;
    let logits = r["logits"]
        .as_array()
        .ok_or_else(|| bad("row logits"))?
        .iter()
        .map(|x| x.as_f64().map(|n| n as f32).ok_or_else(|| bad("row logit")))
        .collect::<Result<Vec<_>>>()?;
    let hash = u64::from_str_radix(r["hash"].as_str().ok_or_else(|| bad("row hash"))?, 16).map_err(|_| bad("row hash"))?;
    if ids.len() != logits.len() || ids.is_empty() {
        return Err(bad("a row's ids and logits differ in count"));
    }
    Ok(Row { ids, logits, lse: r["lse"].as_f64().ok_or_else(|| bad("row lse"))?, hash })
}

fn bound_json(b: &LevelBound) -> Value {
    match &b.bound {
        Bound::Bits => json!({"level": b.level, "kind": "bits"}),
        Bound::Kl { mean, max, top1 } => json!({"level": b.level, "kind": "kl", "mean": mean, "max": max, "top1": top1}),
    }
}

impl Fixture {
    pub fn to_json(&self) -> Value {
        json!({
            "format": FORMAT, "case": self.case, "family": self.family, "model": self.model, "provenance": self.provenance, "gpu": self.gpu,
            "bounds": self.bounds.iter().map(bound_json).collect::<Vec<_>>(),
            "prompt": self.prompt, "decode": self.decode, "long": self.long,
            "rows": self.rows.iter().map(row_json).collect::<Vec<_>>(),
        })
    }

    pub fn from_json(v: &Value) -> Result<Fixture> {
        let bad = |what: &str| Error(format!("a logits fixture: {what}"));
        if v["format"] != FORMAT {
            return err(format!("a logits fixture of format {}, where {FORMAT} is read", v["format"]));
        }
        let s = |k: &str| v[k].as_str().map(str::to_string).ok_or_else(|| bad(k));
        let toks = |k: &str| -> Result<Vec<u32>> {
            v[k].as_array().ok_or_else(|| bad(k))?.iter().map(|x| x.as_u64().map(|n| n as u32).ok_or_else(|| bad(k))).collect()
        };
        let provenance = v["provenance"]
            .as_object()
            .ok_or_else(|| bad("provenance"))?
            .iter()
            .map(|(k, x)| (k.clone(), x.as_str().unwrap_or_default().to_string()))
            .collect();
        let bounds = v["bounds"]
            .as_array()
            .ok_or_else(|| bad("bounds"))?
            .iter()
            .map(|b| {
                let level = b["level"].as_str().ok_or_else(|| bad("bound level"))?.to_string();
                let f = |k: &str| b[k].as_f64().ok_or_else(|| bad(k));
                let bound = match b["kind"].as_str() {
                    Some("bits") => Bound::Bits,
                    Some("kl") => Bound::Kl { mean: f("mean")?, max: f("max")?, top1: f("top1")? },
                    _ => return Err(bad("bound kind")),
                };
                Ok(LevelBound { level, bound })
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = v["rows"].as_array().ok_or_else(|| bad("rows"))?.iter().map(row_of_json).collect::<Result<Vec<_>>>()?;
        let gpu = v["gpu"].as_str().map(str::to_string);
        let f = Fixture {
            case: s("case")?,
            family: s("family")?,
            model: s("model")?,
            provenance,
            gpu,
            bounds,
            prompt: toks("prompt")?,
            decode: toks("decode")?,
            long: toks("long")?,
            rows,
        };
        if f.rows.len() != f.expected_rows() {
            return err(format!(
                "{}: {} rows, where the prompt, {} steps and the long prompt make {}",
                f.case,
                f.rows.len(),
                f.decode.len(),
                f.expected_rows()
            ));
        }
        Ok(f)
    }

    pub fn read(path: &Path) -> Result<Fixture> {
        let raw = io(std::fs::read(path)).map_err(|e| Error(format!("{}: {}", path.display(), e.msg)))?;
        let text = if raw.starts_with(&[0x1f, 0x8b]) {
            let mut s = String::new();
            io(flate2::read::GzDecoder::new(&raw[..]).read_to_string(&mut s))?;
            s
        } else {
            String::from_utf8(raw).map_err(|e| Error(e.to_string()))?
        };
        let v: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Fixture::from_json(&v).map_err(|e| Error(format!("{}: {}", path.display(), e.msg)))
    }

    /// Written compressed (and with a name that ends .gz), one line.
    pub fn write(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string(&self.to_json()).map_err(|e| Error(e.to_string()))?;
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        io(z.write_all(text.as_bytes()))?;
        let bytes = io(z.finish())?;
        if let Some(d) = path.parent() {
            io(std::fs::create_dir_all(d))?;
        }
        io(std::fs::write(path, bytes))
    }
}

/// The result of one level's comparison.
#[derive(Debug, Default)]
pub struct Verdict {
    pub ok: bool,
    pub notes: Vec<String>,
    pub mean_kl: f64,
    pub max_kl: f64,
    /// (positions where the engine's best token is the reference's, positions with a clear best token)
    pub top1: (usize, usize),
    /// The largest difference of a logit among the reference's largest, and the rows whose every logit is the reference's to the bit.
    pub max_dlogit: f32,
    pub identical: usize,
    pub rows: usize,
}

/// KL(p || q) of the reference's softmax from the engine's, over the reference's largest tokens and the rest as one bin.
pub fn kl_of(want: &Row, got: &[f32]) -> f64 {
    let lg = lse_of(got);
    let (mut kl, mut p_sum, mut q_sum) = (0f64, 0f64, 0f64);
    for (&id, &l) in want.ids.iter().zip(&want.logits) {
        let lp = l as f64 - want.lse;
        let lq = got[id as usize] as f64 - lg;
        let p = lp.exp();
        kl += p * (lp - lq);
        p_sum += p;
        q_sum += lq.exp();
    }
    let (pt, qt) = ((1.0 - p_sum).max(0.0), (1.0 - q_sum).max(0.0));
    if pt > 1e-9 {
        kl += pt * (pt / qt.max(1e-300)).ln();
    }
    kl.max(0.0)
}

/// The engine's rows (full logit vectors, in the fixture's order) against the fixture's, within `bound`.
pub fn compare(fx: &Fixture, bound: &Bound, got: &[Vec<f32>]) -> Verdict {
    compare_rows(&fx.rows, bound, got)
}

/// `compare` of the engine's rows `got` against the reference's rows `want`, in the same order.
pub fn compare_rows(want_rows: &[Row], bound: &Bound, got: &[Vec<f32>]) -> Verdict {
    let mut v = Verdict { rows: want_rows.len(), ..Default::default() };
    if got.len() != want_rows.len() {
        v.notes.push(format!("{} rows from the engine, the fixture has {}", got.len(), want_rows.len()));
        return v;
    }
    let (mut sum, mut worst_at) = (0f64, 0usize);
    for (i, (want, g)) in want_rows.iter().zip(got).enumerate() {
        let row = match Row::from_logits(g) {
            Ok(r) => r,
            Err(e) => {
                v.notes.push(format!("row {i}: {}", e.msg));
                return v;
            }
        };
        if row.hash == want.hash {
            v.identical += 1;
        }
        for (&id, &l) in want.ids.iter().zip(&want.logits) {
            v.max_dlogit = v.max_dlogit.max((g[id as usize] - l).abs());
        }
        let kl = kl_of(want, g);
        sum += kl;
        if kl > v.max_kl {
            v.max_kl = kl;
            worst_at = i;
        }
        if want.logits.len() > 1 && want.logits[0] - want.logits[1] > CLEAR_LEAD {
            v.top1.1 += 1;
            let agree = row.ids[0] == want.ids[0];
            v.top1.0 += agree as usize;
            if !agree {
                v.notes.push(format!(
                    "row {i}: the engine's best token is {} ({:.4}), the reference's {} ({:.4})",
                    row.ids[0], row.logits[0], want.ids[0], want.logits[0]
                ));
            }
        }
        if let Bound::Bits = bound {
            if row.hash != want.hash {
                v.notes.push(format!(
                    "row {i}: the logits are not the reference's to the bit (largest difference among its top {}: {:.5}, KL {kl:.3e})",
                    want.ids.len(),
                    (0..want.ids.len()).map(|k| (g[want.ids[k] as usize] - want.logits[k]).abs()).fold(0f32, f32::max)
                ));
            }
        }
    }
    v.mean_kl = sum / v.rows.max(1) as f64;
    v.ok = match bound {
        Bound::Bits => v.identical == v.rows,
        Bound::Kl { mean, max, top1 } => {
            if v.max_kl > *max {
                v.notes.push(format!("row {worst_at}: KL {:.3e} is past the bound {max:.3e}", v.max_kl));
            }
            if v.mean_kl > *mean {
                v.notes.push(format!("mean KL {:.3e} is past the bound {mean:.3e}", v.mean_kl));
            }
            let need = (v.top1.1 as f64 * top1).ceil() as usize;
            if v.top1.0 < need {
                v.notes.push(format!("the best token agrees at {} of {} positions with a clear lead, {need} are needed", v.top1.0, v.top1.1));
            }
            v.max_kl <= *max && v.mean_kl <= *mean && v.top1.0 >= need
        }
    };
    v
}

/// The levels' names, as the CLI's: the layout they pack in (None: the lossless one the GPU runs best).
pub fn level_layout(level: &str) -> Result<Option<Layout>> {
    match level {
        "penguin" => Ok(None),
        "kestrel" => Ok(Some(Layout::Int6)),
        "linnet" => Ok(Some(Layout::Int5)),
        "wren" => Ok(Some(Layout::Int4)),
        other => err(format!("level {other}: penguin, kestrel, linnet or wren")),
    }
}

// ---- what runs the tokens

/// An engine, or a CPU reference, fed tokens: one pass's last logits.
pub trait Run {
    fn describe(&self) -> String;
    fn reset(&mut self) -> Result<()>;
    fn prefill(&mut self, tokens: &[u32]) -> Result<()>;
    fn step(&mut self, token: u32) -> Result<()>;
    fn logits(&mut self) -> Result<Vec<f32>>;
    /// The residual (every token's streams) after each layer of `tokens` as a prompt from a reset: an engine's view of each layer, where it has one.
    fn layers(&mut self, _tokens: &[u32]) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }
    /// The routers of the passes run between `choices(true)` and `choices(false)`, which returns them (`Routing`): for each mixture-of-experts layer
    /// in the model's order, each token's experts and the router's input the engine made, in the order the tokens ran. None: the engine has no view
    /// of them. (Traced passes run eager.)
    fn choices(&mut self, _on: bool) -> Result<Option<Routing>> {
        Ok(None)
    }
    /// Each mixture-of-experts block's routed experts as the GPU holds them, decoded on the host (the first products' rows, the second's), where
    /// the engine holds them all there in a lossless level's layout; None: no such blocks, or no view of them; an error: experts on the GPU in
    /// another layout (a lossy level's codes).
    fn held_experts(&mut self) -> Result<Option<Vec<(Vec<u16>, Vec<u16>)>>> {
        Ok(None)
    }
}

/// One row of an engine's indexer in a traced pass (`dynamic::PickTrace`): its position, its picks (the positions its query attends to, in order), and the
/// inputs they were made from as the engine held them: its queries [heads dim], its head weights' product [heads], and the keys of the complete entries
/// its pass's last row sees (its own the first (position + 1) / block of them); where it picks inside a candidate source's published blocks, the entries
/// they hold (`inside`). Beside a window of its last `window` positions (`dynamic::mla::MlaParts::window`; 0: none) its candidates are the positions before
/// the window, and its picks are among them alone: the window's, which the row reads whatever is picked, are on neither side of a judge's comparison.
pub struct PickRow {
    pub pos: usize,
    pub picks: Vec<usize>,
    pub q: Vec<f32>,
    pub w: Vec<f32>,
    pub keys: std::rc::Rc<Vec<Vec<f32>>>,
    pub inside: Option<Vec<usize>>,
    pub window: usize,
}

impl PickRow {
    /// The positions the row's indexer picks among (those before its window; none while its window holds every position it sees) and the keys of the
    /// complete entries of `block` they make: what a judge runs the reference's choice on.
    pub fn candidates(&self, block: usize) -> (&[Vec<f32>], Vec<usize>) {
        let n = self.pos + 1 - self.window.min(self.pos + 1);
        (&self.keys[..(n / block.max(1)).min(self.keys.len())], (0..n).collect())
    }
}

/// The reference's choice (`mla::choose_among`) on the row's own queries and keys with the head weights `w` (the engine's traced ones, or the reference's
/// product of the row's input), among the row's candidates (`PickRow::candidates`): what the engine's picks are judged against.
pub fn pick_on(ix: &crate::runtime::kinds::Indexer, r: &PickRow, w: &[f32]) -> crate::runtime::reference::mla::Picked {
    let (keys, seen) = r.candidates(ix.block);
    crate::runtime::reference::mla::choose_among(ix, &r.q, w, keys, &seen, r.inside.as_deref())
}

/// An engine's picks: for each latent attention with an indexer, in the model's order, its rows in the order they ran; an attention whose indexer picks a
/// list a key-value head (the block-max indexer) is a list a head, one after another (`ref_indexed_blocks`).
pub type Picks = Vec<Vec<PickRow>>;

/// `Picks` of an engine's traced passes (`Dyn::trace_picks`), by layer.
fn picks_of(traces: Vec<crate::dynamic::PickTrace>) -> Picks {
    // (by layer, and by index head where an indexer picks a list a head: the block-max indexer's, a list of rows a head)
    let mut by: BTreeMap<(usize, usize), Vec<PickRow>> = BTreeMap::new();
    for t in traces {
        let (keys, window) = (std::rc::Rc::new(t.keys), t.window);
        let rows = t.pos.into_iter().zip(t.picks).zip(t.q.into_iter().zip(t.w)).zip(t.inside);
        by.entry((t.layer, t.head)).or_default().extend(rows.map(|(((pos, picks), (q, w)), inside)| PickRow {
            pos,
            picks,
            q,
            w,
            keys: keys.clone(),
            inside,
            window,
        }));
    }
    by.into_values().collect()
}

/// A row where an engine's picks are not the reference's own (in a run that took the engine's earlier choices): the token (in the order the rows ran), the
/// layer among the latent attentions with an indexer, the pools only the reference took and only the engine took, how far apart the two are on the
/// reference's own inputs (`Picked::margin_between`: information), and the reference's indexer on the engine's own inputs for that row (`mla::choose` on
/// its traced queries, head weights and keys): how far its choice is from the engine's there (0: the same).
pub struct PickApart {
    pub token: usize,
    pub layer: usize,
    pub reference: Vec<usize>,
    pub engine: Vec<usize>,
    pub own_margin: f32,
    pub margin: f32,
}

/// Where the engine's `picks` are not the reference's own choices `picked` (each layer's records, a token at a time, of the reference run that took the
/// engine's picks), each judged by the reference's indexer on the engine's own inputs (`PickApart`); `kinds` the layers' indexers.
pub fn picks_apart(picked: &[Vec<crate::runtime::reference::mla::Picked>], picks: &Picks, kinds: &[crate::runtime::kinds::Indexer]) -> Vec<PickApart> {
    let mut v = Vec::new();
    for (l, ((r, e), ix)) in picked.iter().zip(picks).zip(kinds).enumerate() {
        let b = ix.block.max(1);
        for (t, (r, e)) in r.iter().zip(e).enumerate() {
            if r.own == e.picks {
                continue;
            }
            // (the block-max indexer's picks a head: the reference's scoring of the blocks on the engine's own index query of the head and its keys, as
            // traced; a trace without them is judged by the reference's own scores of the blocks. Every other: the reference's choice among the row's
            // candidates, the positions before its window where it has one)
            let on = match ix.form {
                crate::runtime::kinds::IndexForm::Max { local, .. } => (!e.q.is_empty() && e.keys.len() > e.pos)
                    .then(|| {
                        use crate::runtime::reference::attention::{max_choices, KvCache};
                        let one = crate::runtime::kinds::Indexer { heads: 1, ..ix.clone() };
                        let c = KvCache { pos: (0..=e.pos as u32).collect(), ikey: e.keys[..=e.pos].to_vec(), ..Default::default() };
                        max_choices(&one, local, &c, &(0..=e.pos).collect::<Vec<usize>>(), &e.q, e.pos as u32).ok().and_then(|mut v| v.pop())
                    })
                    .flatten(),
                // (the regions indexer's picks a key-value head: the reference's scoring of the closed regions on the engine's own index queries of
                // the head's group, their weights and its summaries, as traced)
                crate::runtime::kinds::IndexForm::Regions { .. } => {
                    (!e.q.is_empty() && e.keys.len() >= e.pos / b).then(|| crate::runtime::reference::attention::regions_on(ix, &e.q, &e.w, &e.keys, e.pos))
                }
                // (DASH's router's blocks: the reference's router on the engine's own router query, its vector that weighs a block's keys and its
                // tokens' router keys, as traced, under the prompt length its pick was told)
                crate::runtime::kinds::IndexForm::Dash(d) => (!e.q.is_empty() && e.keys.len() > e.pos)
                    .then(|| {
                        let prompt = e.inside.as_ref().and_then(|v| v.first().copied());
                        crate::runtime::reference::attention::dash_on(ix, &d, &e.q, &e.w, &e.keys, e.pos, prompt)
                    })
                    .flatten(),
                _ => Some(pick_on(ix, e, &e.w)),
            };
            // (a DASH router's picks are its blocks: a pool each)
            let b = if matches!(ix.form, crate::runtime::kinds::IndexForm::Dash(_)) { 1 } else { b };
            let pools = |a: &[usize], z: &[usize]| {
                let n = r.score.len().max(on.as_ref().map_or(0, |on| on.score.len()));
                let mut p: Vec<usize> = a.iter().filter(|x| !z.contains(x) && **x < n * b).map(|x| x / b).collect();
                p.dedup();
                p
            };
            v.push(PickApart {
                token: t,
                layer: l,
                reference: pools(&r.own, &e.picks),
                engine: pools(&e.picks, &r.own),
                own_margin: r.margin_between(&e.picks),
                margin: match &on {
                    Some(on) if on.own == e.picks => 0.0,
                    Some(on) => on.margin_between(&e.picks),
                    None => r.margin_between(&e.picks),
                },
            });
        }
    }
    v
}

/// Each mixture-of-experts layer's choices, in the model's order: each token's experts, in the order the tokens ran.
pub type Choices = Vec<Vec<Vec<usize>>>;

/// An engine's routers in the passes a check traced: each mixture-of-experts layer's choices and, beside each token's, the router's input row as
/// the engine made it (the block's normed input, its bf16 values), in the same order; and each latent attention's indexer's picks with the inputs
/// they were made from (`Picks`: none where the model has no indexer of its own, or the engine gives no view of them).
pub struct Routing {
    pub choices: Choices,
    pub inputs: Vec<Vec<Vec<f32>>>,
    pub picks: Picks,
}

/// `Routing` of the calls an engine made (`dynamic::Routes`: the layer, the experts a row takes, the rows' experts [rows, k], the router's input
/// rows) in the order run.
fn choices_of(calls: Vec<crate::dynamic::Routes>) -> Result<Routing> {
    let mut by: BTreeMap<usize, (Vec<Vec<usize>>, Vec<Vec<f32>>)> = BTreeMap::new();
    for (l, k, ids, input) in calls {
        if k == 0 || ids.len() % k != 0 || ids.iter().any(|&e| e < 0) {
            return err(format!("layer {l}: {} choices of {k} experts a row, or one below 0", ids.len()));
        }
        let rows = ids.len() / k;
        if rows == 0 || input.len() % rows != 0 || input.is_empty() {
            return err(format!("layer {l}: a router's input of {} values for {rows} rows", input.len()));
        }
        let at = by.entry(l).or_default();
        at.0.extend(ids.chunks(k).map(|r| r.iter().map(|&e| e as usize).collect::<Vec<usize>>()));
        at.1.extend(input.chunks(input.len() / rows).map(|r| r.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>()));
    }
    let (choices, inputs) = by.into_values().unzip();
    Ok(Routing { choices, inputs, picks: Vec::new() })
}

fn widen(v: Vec<Vec<u16>>) -> Vec<Vec<f32>> {
    v.into_iter().map(|r| r.into_iter().map(|h| f32::from_bits((h as u32) << 16)).collect()).collect()
}

impl Run for Dyn {
    fn describe(&self) -> String {
        Dyn::describe(self)
    }
    fn reset(&mut self) -> Result<()> {
        Dyn::reset(self)
    }
    fn prefill(&mut self, t: &[u32]) -> Result<()> {
        Dyn::prefill(self, t).map(|_| ())
    }
    fn step(&mut self, t: u32) -> Result<()> {
        Dyn::step(self, t).map(|_| ())
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Dyn::logits(self)
    }
    fn layers(&mut self, t: &[u32]) -> Result<Option<Vec<Vec<f32>>>> {
        Dyn::reset(self)?;
        self.trace_layers(true);
        let r = Dyn::prefill(self, t);
        let got = self.trace_layers(false);
        r?;
        Ok(Some(widen(got)))
    }
    fn choices(&mut self, on: bool) -> Result<Option<Routing>> {
        let picks = picks_of(self.trace_picks(on));
        choices_of(self.trace_routes(on)).map(|r| Some(Routing { picks, ..r }))
    }
    fn held_experts(&mut self) -> Result<Option<Vec<(Vec<u16>, Vec<u16>)>>> {
        Dyn::held_experts(self)
    }
}

/// A CPU reference one token at a time: its `step` is every pass's way in, and a prompt is its tokens one after another. `source`: which reference it is, in
/// the words a fixture's provenance gives it.
struct CpuRef<F: FnMut(u32) -> Vec<f32>> {
    load: Box<dyn Fn() -> Result<F>>,
    m: Option<F>,
    last: Vec<f32>,
    source: &'static str,
}

impl<F: FnMut(u32) -> Vec<f32>> Run for CpuRef<F> {
    fn describe(&self) -> String {
        self.source.into()
    }
    fn reset(&mut self) -> Result<()> {
        self.m = Some((self.load)()?);
        Ok(())
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        for &t in tokens {
            self.step(t)?;
        }
        Ok(())
    }
    fn step(&mut self, t: u32) -> Result<()> {
        if self.m.is_none() {
            self.reset()?;
        }
        self.last = (self.m.as_mut().unwrap())(t);
        Ok(())
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.last.clone())
    }
}

/// The prompt, each decode token, then (after a reset) the long prompt: every pass's last logits.
pub fn drive(run: &mut dyn Run, prompt: &[u32], decode: &[u32], long: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut rows = Vec::new();
    run.reset()?;
    run.prefill(prompt)?;
    rows.push(run.logits()?);
    for &t in decode {
        run.step(t)?;
        rows.push(run.logits()?);
    }
    if !long.is_empty() {
        run.reset()?;
        run.prefill(long)?;
        rows.push(run.logits()?);
    }
    Ok(rows)
}

// ---- the cases

/// Where a case's weights are from.
pub enum Weights {
    /// A Hub repo, read from the cache or downloaded into it (a recent release that fits a 16 GB card: none of the cases is one yet, as the models released in the last six months are all larger).
    #[allow(dead_code)]
    Hub(&'static str),
    /// A small model of the family's layout made at random (a fixed seed) by this program.
    Random(fn(&Path) -> Result<()>),
}

pub struct Case {
    pub id: &'static str,
    pub family: &'static str,
    pub weights: Weights,
    /// The engine at a level, on the model in the directory.
    pub engine: fn(&Path, &str) -> Result<Box<dyn Run>>,
    /// The family's CPU reference on the same directory, where it has one.
    pub cpu: Option<fn(&Path) -> Result<Box<dyn Run>>>,
    /// The vocabulary of a random model (its fixed tokens are made from it); a Hub model's tokens come from the reference tool.
    pub vocab: usize,
    /// Where Some: the engine is held to the case's CPU reference on its own choices, its routers' and its indexers' (`held_on_choices`), that reference
    /// run taking them by this (the layer kinds' `ref_drive`; DeepSeek-V4's hand-written one, `dsv4_drive`): asked by a case of a described model whose near
    /// ties a bf16 engine takes either way. Its rows against the reference's own are printed all the same.
    pub on_choices: Option<Forced>,
    /// Where Some: what the case holds beside its engine's rows, on each fixture and level of the reference's (`Also`).
    pub also: Option<Also>,
}

/// A CPU reference on a fixture's tokens (`ref_drive`'s order and record), taking an engine's experts and indexer picks where given.
pub type Forced = fn(&Path, &Fixture, Option<&Choices>, Option<&Picks>) -> Result<RefRun>;

/// A case's checks beside its engine's rows against its reference (a GPU's: not under `--cpu-ref`), for a fixture and its level: they print their lines, and
/// say whether they hold (a part that is information only holds). A part that fails fails the case.
pub type Also = fn(&Path, &Fixture, &LevelBound) -> Result<bool>;

/// The fixed list the checks of src/*_ref.rs feed (a first token, then 37 i + 11 modulo the vocabulary).
pub fn token_list(n: usize, vocab: usize, offset: usize) -> Vec<u32> {
    (0..n).map(|i| if i + offset == 0 { 2 } else { (((i + offset - 1) as u32) * 37 + 11) % vocab as u32 }).collect()
}

pub(crate) fn standard_tokens(vocab: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    // (a prompt of 24, then 12 steps; a long prompt of 150 crosses the chunk of 64 twice)
    (token_list(24, vocab, 0), token_list(12, vocab, 24), token_list(150, vocab, 0))
}

fn dyn_opts(layout: Option<Layout>) -> DynOpts {
    DynOpts { ctx: 1024, chunk: 64, graph: true, device: 0, layout }
}

fn boxed<T: Run + 'static>(r: Result<T>) -> Result<Box<dyn Run>> {
    r.map(|x| Box::new(x) as Box<dyn Run>)
}

fn muse_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::muse::load(dir, &dyn_opts(level_layout(level)?)))
}

fn kimi_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::kimi::load(dir, &dyn_opts(level_layout(level)?)))
}

/// DeepSeek-V4's engine without the release's simulated quantizations (the held part of its case, `dsv4_also` says why), or with them as the product runs.
fn dsv4_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::deepseek_v4::load_sim(dir, &dyn_opts(level_layout(level)?), false))
}

fn dsv4_engine_sim(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::deepseek_v4::load_sim(dir, &dyn_opts(level_layout(level)?), true))
}

/// DeepSeek-V4's CPU reference (src/dsv4_ref.rs) without the release's simulated quantizations, the function its case's engine computes.
fn dsv4_cpu(dir: &Path) -> Result<Box<dyn Run>> {
    let d = dir.to_path_buf();
    let load = move || crate::dsv4_ref::RefV4::load(&d, false).map(|mut m| move |t| m.step(t));
    Ok(Box::new(CpuRef { load: Box::new(load), m: None, last: Vec::new(), source: "the CPU reference of src/dsv4_ref.rs" }))
}

/// DeepSeek-V4's CPU reference (src/dsv4_ref.rs) on a fixture's tokens as `ref_drive` runs the kinds' (each sequence from a fresh load, a token at a time),
/// taking an engine's experts (`take`: every layer's) and its indexers' picks (`picks`: the entries each query reads, the indexed layers in order) where
/// given: its rows, each token's routing and each indexer's choice as the kinds' reference records them (an entry a pool of its own), and the indexers as
/// the picks' judge takes them (`picks_apart`: the description's, a pool an entry, a row's position its last entry, as `dynamic::Dyn::trace_comp_pick`
/// traces the engine's). Without the release's simulated quantizations (`dsv4_drive_sim` with them).
pub fn dsv4_drive(dir: &Path, fx: &Fixture, take: Option<&Choices>, picks: Option<&Picks>) -> Result<RefRun> {
    dsv4_drive_with(dir, fx, take, picks, false)
}

fn dsv4_drive_sim(dir: &Path, fx: &Fixture, take: Option<&Choices>, picks: Option<&Picks>) -> Result<RefRun> {
    dsv4_drive_with(dir, fx, take, picks, true)
}

/// `dsv4_drive` with the release's simulated quantizations (`sim`) or without them.
fn dsv4_drive_with(dir: &Path, fx: &Fixture, take: Option<&Choices>, picks: Option<&Picks>, sim: bool) -> Result<RefRun> {
    use crate::runtime::kinds::{Body, Indexer, Mixer};
    let first: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
    let mut out = RefRun { rows: Vec::new(), routed: Vec::new(), picked: Vec::new(), indexers: Vec::new() };
    let mut at = 0usize;
    for (tokens, rows_from) in [(&first, fx.prompt.len().max(1) - 1), (&fx.long, fx.long.len().max(1) - 1)] {
        if tokens.is_empty() {
            continue;
        }
        let mut m = crate::dsv4_ref::RefV4::load(dir, sim)?;
        let (layers, csa) = (m.c.layers, m.c.ratios.iter().take(m.c.layers).filter(|&&r| r == 4).count());
        let short = |n: usize, l: &[usize]| n != l.len() || l.iter().any(|&x| x < at + tokens.len());
        if let Some(t) = take {
            if short(layers, &t.iter().map(Vec::len).collect::<Vec<_>>()) {
                return err(format!(
                    "choices of {} layers of {:?} tokens, where the model has {layers} layers of experts",
                    t.len(),
                    t.iter().map(Vec::len).collect::<Vec<_>>()
                ));
            }
            *m.take.borrow_mut() = t.iter().map(|l| l[at..at + tokens.len()].iter().cloned().collect()).collect();
        }
        if let Some(p) = picks {
            if short(csa, &p.iter().map(Vec::len).collect::<Vec<_>>()) {
                return err(format!(
                    "picks of {} layers of {:?} tokens, where the model has {csa} indexers",
                    p.len(),
                    p.iter().map(Vec::len).collect::<Vec<_>>()
                ));
            }
            m.take_picks = p.iter().map(|l| l[at..at + tokens.len()].iter().map(|r| r.picks.clone()).collect()).collect();
        }
        *m.chose.borrow_mut() = Some(Default::default());
        for (i, &t) in tokens.iter().enumerate() {
            let l = m.step(t);
            if i >= rows_from {
                out.rows.push(l);
            }
        }
        let (routed, picked) = m.chose.borrow_mut().take().unwrap_or_default();
        out.routed.resize_with(routed.len().max(out.routed.len()), Vec::new);
        out.routed.iter_mut().zip(routed).for_each(|(a, g)| a.extend(g));
        out.picked.resize_with(picked.len().max(out.picked.len()), Vec::new);
        out.picked.iter_mut().zip(picked).for_each(|(a, g)| a.extend(g));
        at += tokens.len();
    }
    // (the indexers as the judge takes them: the description's, each entry a pool of its own)
    out.indexers = ref_model(dir)?
        .layers
        .iter()
        .filter_map(|l| match &l.block.body {
            Body::Mixer(Mixer::Compressed(c)) => c.indexer.clone().map(|ix| Indexer { block: 1, ..ix }),
            _ => None,
        })
        .collect();
    Ok(out)
}

/// A model directory's description (`runtime::describe`) on the CPU reference of the layer kinds: its weights read as they are stored (bf16 or f32).
fn ref_model(d: &Path) -> Result<crate::runtime::reference::model::RefModel> {
    ref_model_with(d, |_| {})
}

/// The description of the model of `cfg` in `dir`: from its config, or where no builder takes it from its files as well (`runtime::generic`: the cases read
/// that way, `dense-generic` and `mellum-generic`).
pub(crate) fn described_from(cfg: &Value, dir: &Path) -> Result<crate::runtime::describe::Described> {
    match crate::runtime::describe::describe(cfg) {
        Err(e) if e.msg.contains("has no description builder yet") => Ok(crate::runtime::describe::describe_dir(dir)?.0),
        other => other,
    }
}

/// `ref_model` of the description `edit` changes (a test's: another rounding point, say).
fn ref_model_with(d: &Path, edit: fn(&mut crate::runtime::describe::Described)) -> Result<crate::runtime::reference::model::RefModel> {
    use crate::runtime::reference::model::{described_source, RefModel};
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(d.join("config.json")))?).map_err(|e| Error(format!("config.json: {e}")))?;
    let mut desc = described_from(&cfg, d)?;
    edit(&mut desc);
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(d))?;
    let mut m = RefModel::load(&desc, &described_source(&ck, &desc))?;
    put_token_map(&mut m, d)?;
    Ok(m)
}

/// Engram's compressed vocabulary into the reference's Engram blocks (the CPU backend's loader's, which a release build has too).
pub(crate) use crate::runtime::cpu::put_token_map;

/// The words of a fixture the layer kinds' reference recorded (its provenance's source, as `logitsrecord --from cpu` writes it): the CPU reference and the
/// CPU backend make its rows to the bit.
pub const KINDS_REF: &str = "the model's description (src/runtime/describe.rs) on the CPU reference of the layer kinds (src/runtime/reference)";

/// The CPU backend (src/runtime/cpu.rs) driven through its scheduler's step as `serve` drives it (`logitscheck --cpu-backend`): a prompt told and run in
/// chunks of `chunk` tokens, each decode token a row of a step, a reset its slot given back (the model loaded once). Its context: 1,024 tokens.
pub struct CpuBackend {
    dir: PathBuf,
    chunk: usize,
    /// Whether `dir` is a save (glyd-v7) whose packs the backend decodes (`CpuModel::load_saved`).
    saved: bool,
    m: Option<crate::runtime::cpu::CpuModel>,
    last: Vec<f32>,
}

impl CpuBackend {
    pub fn new(dir: &Path, chunk: usize) -> CpuBackend {
        CpuBackend { dir: dir.to_path_buf(), chunk, saved: false, m: None, last: Vec::new() }
    }

    /// The CPU backend on the save `dir` (a level's packs, decoded as it loads).
    pub fn saved(dir: &Path, chunk: usize) -> CpuBackend {
        CpuBackend { saved: true, ..CpuBackend::new(dir, chunk) }
    }

    fn model(&mut self) -> Result<&mut crate::runtime::cpu::CpuModel> {
        if self.m.is_none() {
            let c = crate::runtime::config::ModelConfig::load(&self.dir)?;
            let mut m = match self.saved {
                true => crate::runtime::cpu::CpuModel::load_saved(&self.dir, &c, 1024, 2)?,
                false => crate::runtime::cpu::CpuModel::load(&self.dir, &c, 1024)?,
            };
            m.set_chunk(self.chunk);
            self.m = Some(m);
        }
        self.m.as_mut().ok_or_else(|| Error("no model".into()))
    }
}

impl Run for CpuBackend {
    fn describe(&self) -> String {
        "the CPU backend (src/runtime/cpu.rs) through its scheduler's step".into()
    }
    fn reset(&mut self) -> Result<()> {
        use crate::sched::ModelStep;
        self.model()?.release(&[0])
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        use crate::sched::ModelStep;
        let m = self.model()?;
        let (start, chunk) = (m.held_tokens(), m.chunk());
        m.prompt_len(0, start + tokens.len())?;
        for (i, part) in tokens.chunks(chunk).enumerate() {
            let at = start + i * chunk;
            m.prefill(&[0], at, part, at + part.len() == start + tokens.len())?;
        }
        self.last = m.logits(0)?;
        Ok(())
    }
    fn step(&mut self, t: u32) -> Result<()> {
        use crate::sched::ModelStep;
        let m = self.model()?;
        let pos = m.held_tokens();
        m.decode(&[crate::sched::Row::new(t, pos, &[0])])?;
        self.last = m.logits(0)?;
        Ok(())
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.last.clone())
    }
}

/// The CPU backend's rows of a case's random model in `dir` against one of its fixtures (`fx`, at penguin). The backend is the layer kinds' reference: a
/// fixture that reference recorded (`KINDS_REF`) is held every row to the bit; any other (transformers', a family's hand-written reference's) holds the
/// backend to that reference run a token at a time on the same model, to the bit, and says how far the fixture is, within its bound or not (the distance
/// of the layer kinds' reference from another implementation: the fixture's own case holds that, not this check). Whether it holds, and its line.
pub fn cpu_backend_held(id: &str, dir: &Path, fx: &Fixture, chunk: usize) -> Result<(bool, String)> {
    let Some(lb) = fx.bounds.iter().find(|b| fx.gpu.is_none() && b.level == "penguin") else {
        return Ok((true, format!("SKIP {id:12} no reference fixture at penguin")));
    };
    let t0 = std::time::Instant::now();
    let mut run = CpuBackend::new(dir, chunk);
    let got = drive(&mut run, &fx.prompt, &fx.decode, &fx.long)?;
    let own = fx.provenance.get("source").is_some_and(|s| s.starts_with(KINDS_REF));
    let v = compare(fx, if own { &Bound::Bits } else { &lb.bound }, &got);
    let (ok, against) = if own {
        (v.ok, "the layer kinds' reference's own rows: every one to the bit".to_string())
    } else {
        let want = drive(described_cpu(dir)?.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
        let rows = want.iter().map(|r| Row::from_logits(r)).collect::<Result<Vec<_>>>()?;
        let bits = compare_rows(&rows, &Bound::Bits, &got);
        (
            bits.ok,
            format!(
                "the layer kinds' reference a token at a time: {} of {} rows to the bit; the fixture's ({}) {} its bound, {}",
                bits.identical,
                bits.rows,
                fx.provenance.get("source").map_or("another reference", |s| s.split([',', '(']).next().unwrap_or(s).trim()),
                if v.ok { "within" } else { "PAST" },
                bound_words(&lb.bound)
            ),
        )
    };
    Ok((
        ok,
        format!(
            "{} {id:12} {} rows: against the fixture bits-equal {}, KL mean {:.2e} max {:.2e} [{against}] ({:.1} s)",
            if ok { "PASS" } else { "FAIL" },
            v.rows,
            v.identical,
            v.mean_kl,
            v.max_kl,
            t0.elapsed().as_secs_f64()
        ),
    ))
}

/// The CPU backend at a lossy `level` (kestrel, linnet or wren) on a case's random model in `dir`: the model packed at the level by the packer that makes
/// the GPU's packs (`pack::run_with`, into `dir`'s `packed-LEVEL`), its packs decoded as the backend loads them, its rows held to the case's penguin
/// fixture `fx` within the level's own bound from the lossless level (`level_bound`: the bound the GPU's rows at that level are held to). Whether it
/// holds, and its line.
pub fn cpu_backend_level(id: &str, dir: &Path, fx: &Fixture, level: &str, chunk: usize) -> Result<(bool, String)> {
    let layout = crate::levels::layout_of(level).ok_or_else(|| Error(format!("{level}: not a level")))?;
    let bound = level_bound(id, level)?;
    let t0 = std::time::Instant::now();
    let out = dir.join(format!("packed-{level}"));
    crate::pack::run_with(&dir.to_string_lossy(), &out, 2, layout, true)?;
    let got = drive(&mut CpuBackend::saved(&out, chunk), &fx.prompt, &fx.decode, &fx.long)?;
    let v = compare(fx, &bound, &got);
    Ok((
        v.ok,
        format!(
            "{} {id:12} {level:8} {} rows against the penguin fixture: KL mean {:.2e} max {:.2e} [{}] ({:.1} s)",
            if v.ok { "PASS" } else { "FAIL" },
            v.rows,
            v.mean_kl,
            v.max_kl,
            bound_words(&bound),
            t0.elapsed().as_secs_f64()
        ),
    ))
}

/// `ref_model` a token at a time: the reference of every case with no hand-written one.
fn described_cpu(dir: &Path) -> Result<Box<dyn Run>> {
    described_cpu_with(dir, |_| {})
}

/// `described_cpu` of the description `edit` changes (a test's: another rounding point, say).
fn described_cpu_with(dir: &Path, edit: fn(&mut crate::runtime::describe::Described)) -> Result<Box<dyn Run>> {
    Ok(Box::new(KindsRef { dir: dir.to_path_buf(), edit, m: None, pos: 0, told: false, last: Vec::new() }))
}

/// The CPU reference of the layer kinds on a model's description, a token at a time (`described_cpu`): a prompt is its tokens one after another, and
/// the first token stepped after them is the first the model wrote, which says where the sequence's prompt ended (`RefModel::prompt_is`: the tokens
/// run before it), as the executor's first step outside the scheduler does (`Dyn::step_with`). An attention whose window keeps the prompt reads it;
/// no other kind does.
struct KindsRef {
    dir: std::path::PathBuf,
    edit: fn(&mut crate::runtime::describe::Described),
    m: Option<crate::runtime::reference::model::RefModel>,
    pos: u32,
    told: bool,
    last: Vec<f32>,
}

impl KindsRef {
    fn token(&mut self, t: u32) -> Result<()> {
        if self.m.is_none() {
            Run::reset(self)?;
        }
        let pos = self.pos;
        let m = self.m.as_mut().expect("a model, loaded above");
        self.last = m.forward(&[t], pos).unwrap_or_else(|e| panic!("the reference at position {pos}: {}", e.msg)).pop().expect("a token's logits");
        self.pos += 1;
        Ok(())
    }
}

impl Run for KindsRef {
    fn describe(&self) -> String {
        "the model's description (src/runtime/describe.rs) on the CPU reference of the layer kinds (src/runtime/reference)".into()
    }
    fn reset(&mut self) -> Result<()> {
        self.m = Some(ref_model_with(&self.dir, self.edit)?);
        (self.pos, self.told) = (0, false);
        Ok(())
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        tokens.iter().try_for_each(|&t| self.token(t))
    }
    fn step(&mut self, t: u32) -> Result<()> {
        if !self.told {
            if self.m.is_none() {
                Run::reset(self)?;
            }
            let pos = self.pos;
            self.m.as_mut().expect("a model, loaded above").prompt_is(Some(pos));
            self.told = true;
        }
        self.token(t)
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.last.clone())
    }
}

/// The CPU reference of the layer kinds on a fixture's tokens, as `drive` runs an engine (the prompt and each decode token; then, from a reset, the long
/// prompt), a token a pass: each pass's last logits (`rows`), every token's routing in each mixture-of-experts block, in the model's order (`routed`), and
/// every token's choice in each latent attention with an indexer of its own (`picked`; their indexers, `indexers`).
pub struct RefRun {
    pub rows: Vec<Vec<f32>>,
    pub routed: Vec<Vec<crate::runtime::reference::ffn::Routed>>,
    pub picked: Vec<Vec<crate::runtime::reference::mla::Picked>>,
    pub indexers: Vec<crate::runtime::kinds::Indexer>,
}

/// `RefRun` of the model in `dir` on `fx`'s tokens. With `take`, each token's experts in each block are those (an engine's `Choices`; a token's empty
/// list: the router's own) in the place of the router's own choice; with `picks`, each token's picks in each latent attention with an indexer of its own
/// those (an engine's `Picks`) in the place of the indexer's own: the reference of the kinds on another engine's choices.
pub fn ref_drive(dir: &Path, fx: &Fixture, take: Option<&Choices>, picks: Option<&Picks>) -> Result<RefRun> {
    ref_drive_with(dir, fx, take, picks, |_| {})
}

/// `ref_drive` of the description `edit` changes (another rounding point, say).
fn ref_drive_with(
    dir: &Path,
    fx: &Fixture,
    take: Option<&Choices>,
    picks: Option<&Picks>,
    edit: fn(&mut crate::runtime::describe::Described),
) -> Result<RefRun> {
    ref_drive_by(dir, fx, take, picks, &|d| ref_model_with(d, edit))
}

/// `ref_drive` of the kinds' reference simulating the release's quantizations of its activations in the form of its FP8 blocks (`RefModel::simulate`):
/// DeepSeek-V4.1's third part's (`dsv41_also`).
fn ref_drive_sim(dir: &Path, fx: &Fixture, take: Option<&Choices>, picks: Option<&Picks>) -> Result<RefRun> {
    ref_drive_by(dir, fx, take, picks, &|d| {
        let mut m = ref_model(d)?;
        let (desc, _) = crate::runtime::describe::describe_dir(d)?;
        m.simulate(&desc, desc.fp8_block.unwrap_or(128))?;
        Ok(m)
    })
}

/// `ref_drive` of the reference `load` makes of the model's directory (a fresh one for each sequence).
fn ref_drive_by(
    dir: &Path,
    fx: &Fixture,
    take: Option<&Choices>,
    picks: Option<&Picks>,
    load: &dyn Fn(&Path) -> Result<crate::runtime::reference::model::RefModel>,
) -> Result<RefRun> {
    let first: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
    let mut out = RefRun { rows: Vec::new(), routed: Vec::new(), picked: Vec::new(), indexers: Vec::new() };
    let mut at = 0usize;
    for (tokens, rows_from) in [(&first, fx.prompt.len().max(1) - 1), (&fx.long, fx.long.len().max(1) - 1)] {
        if tokens.is_empty() {
            continue;
        }
        let mut m = load(dir)?;
        let (moe, mla) = (ref_moe_blocks(&m), ref_indexed_blocks(&m));
        if let Some(t) = take {
            if t.len() != moe.len() || t.iter().any(|l| l.len() < at + tokens.len()) {
                return err(format!(
                    "choices of {} layers of {:?} tokens, where the model has {} mixture-of-experts blocks and the fixture {} tokens",
                    t.len(),
                    t.iter().map(Vec::len).collect::<Vec<_>>(),
                    moe.len(),
                    first.len() + fx.long.len()
                ));
            }
        }
        if let Some(p) = picks {
            if p.len() != mla.len() || p.iter().any(|l| l.len() < at + tokens.len()) {
                return err(format!(
                    "picks of {} layers of {:?} tokens, where the model has {} latent attentions with an indexer and the fixture {} tokens",
                    p.len(),
                    p.iter().map(Vec::len).collect::<Vec<_>>(),
                    mla.len(),
                    first.len() + fx.long.len()
                ));
            }
        }
        let take = take.map(|t| t.iter().map(|l| l[at..at + tokens.len()].to_vec()).collect::<Vec<_>>());
        let picks = picks.map(|p| p.iter().map(|l| l[at..at + tokens.len()].iter().map(|r| r.picks.clone()).collect()).collect::<Vec<_>>());
        let r = ref_pass(&mut m, tokens, rows_from, take.as_deref(), picks.as_deref())?;
        out.rows.extend(r.rows);
        out.routed.resize_with(r.routed.len().max(out.routed.len()), Vec::new);
        out.routed.iter_mut().zip(r.routed).for_each(|(a, g)| a.extend(g));
        out.picked.resize_with(r.picked.len().max(out.picked.len()), Vec::new);
        out.picked.iter_mut().zip(r.picked).for_each(|(a, g)| a.extend(g));
        out.indexers = r.indexers;
        at += tokens.len();
    }
    Ok(out)
}

/// The blocks of a reference model that are mixtures of experts, in the model's order.
fn ref_moe_blocks(m: &crate::runtime::reference::model::RefModel) -> Vec<usize> {
    use crate::runtime::kinds::{Body, Ffn};
    (0..m.layers.len()).filter(|&b| matches!(m.layers[b].block.body, Body::Ffn(Ffn::Moe(_)))).collect()
}

/// The blocks of a reference model with an indexer of their own, in the model's order, each with its indexer as the picks' judge takes it: each latent
/// attention's with one of its own, and each compressed attention's that picks for itself (an index source: DeepSeek-V4.1's, V4's own indexers), each
/// entry a pool of its own; and an attention's whose indexer picks a list a key-value head (the block-max indexer, MiniMax's; the one over closed
/// regions, Step5's), once for each of its key-value heads, in the heads' order (`ref_pass` gives head h's picks to the h-th of a block's entries).
fn ref_indexed_blocks(m: &crate::runtime::reference::model::RefModel) -> Vec<(usize, crate::runtime::kinds::Indexer)> {
    use crate::runtime::kinds::{Body, IndexForm, Indexer, Mixer};
    (0..m.layers.len())
        .flat_map(|b| match &m.layers[b].block.body {
            Body::Mixer(Mixer::Mla(x)) => x.indexer.clone().filter(|ix| !ix.shared).map(|ix| (b, ix)).into_iter().collect::<Vec<_>>(),
            Body::Mixer(Mixer::Compressed(c)) if c.ratio > 0 && c.share.is_none_or(|s| s.picks.is_none()) => {
                c.indexer.clone().map(|ix| (b, Indexer { block: 1, ..ix })).into_iter().collect()
            }
            // (an attention whose indexer picks a list a key-value head: the block-max one, an entry an index head, and the one over closed regions,
            // Step5's, an entry a key-value head (its group of index heads); the block's heads in order)
            Body::Mixer(Mixer::Attention(a)) => match &a.indexer {
                Some(ix @ Indexer { form: IndexForm::Max { .. }, .. }) => vec![(b, ix.clone()); ix.heads],
                Some(ix @ Indexer { form: IndexForm::Regions { .. }, .. }) => vec![(b, ix.clone()); a.kv_heads],
                // (DASH's router: one choice for every head, of the remote blocks it reads, a pool a block)
                Some(ix @ Indexer { form: IndexForm::Dash(_), .. }) => vec![(b, ix.clone())],
                _ => Vec::new(),
            },
            _ => Vec::new(),
        })
        .collect()
}

/// One sequence's `tokens` on the loaded reference `m` from position 0, a token a pass, every sequence's state it held forgotten first (a fresh load's,
/// the same: `tests::a_reference_cleared_is_a_fresh_one`): each pass's last logits from the token `rows_from` on (`rows`), each token's routing in each
/// mixture-of-experts block (`routed`), and each token's choice in each block with an indexer of its own (`picked`; their indexers, `indexers`). With
/// `take` (a list a mixture-of-experts block, in the model's order, of each token's experts: an engine's; a token's empty list, the router's own) and
/// `picks` (a list a block with an indexer of its own, of each token's picks), the reference of the kinds on another engine's choices.
fn ref_pass(
    m: &mut crate::runtime::reference::model::RefModel,
    tokens: &[u32],
    rows_from: usize,
    take: Option<&[Vec<Vec<usize>>]>,
    picks: Option<&[Vec<Vec<usize>>]>,
) -> Result<RefRun> {
    use crate::runtime::kinds::{Body, Mixer};
    use crate::runtime::reference::{comp::CompState, mla::LatentCache, SeqState};
    for l in &mut m.layers {
        l.seqs.clear();
        l.take.clear();
        l.routed = None;
    }
    let (moe, mla) = (ref_moe_blocks(m), ref_indexed_blocks(m));
    if take.is_some_and(|t| t.len() != moe.len()) || picks.is_some_and(|p| p.len() != mla.len()) {
        return err(format!(
            "choices of {:?} blocks of experts and picks of {:?} indexers, where the model has {} and {}",
            take.map(<[_]>::len),
            picks.map(<[_]>::len),
            moe.len(),
            mla.len()
        ));
    }
    for (i, &b) in moe.iter().enumerate() {
        m.layers[b].routed = Some(Vec::new());
        if let Some(t) = take {
            m.layers[b].take = t[i].iter().cloned().collect();
        }
    }
    // (each block with an indexer of its own: its state of the sequence records every query's choice, and takes the engine's picks)
    // (the index head an entry of `mla` is, of an attention whose indexer picks a list a head: its place among its block's entries)
    let head_of = |i: usize| mla[..i].iter().filter(|(b, _)| *b == mla[i].0).count();
    for (i, &(b, _)) in mla.iter().enumerate() {
        let take = picks.map(|p| p[i].iter().cloned().collect()).unwrap_or_default();
        let st = match &m.layers[b].block.body {
            Body::Mixer(Mixer::Compressed(_)) => SeqState::Comp(CompState { take, picked: Some(Vec::new()), ..Default::default() }),
            Body::Mixer(Mixer::Attention(a)) => {
                // (a list a key-value head: the block's cache holds every head's, each given as its entry comes)
                let heads = a.kv_heads;
                let st = m.layers[b].seqs.entry(0).or_insert_with(|| {
                    SeqState::Attention(crate::runtime::reference::attention::KvCache {
                        take: vec![Default::default(); heads],
                        picked: Some(vec![Vec::new(); heads]),
                        ..Default::default()
                    })
                });
                if let SeqState::Attention(c) = st {
                    c.take[head_of(i)] = take;
                }
                continue;
            }
            _ => SeqState::Mla(LatentCache { take, picked: Some(Vec::new()), ..Default::default() }),
        };
        m.layers[b].seqs.insert(0, st);
    }
    let mut out = RefRun { rows: Vec::new(), routed: Vec::new(), picked: Vec::new(), indexers: mla.iter().map(|(_, ix)| ix.clone()).collect() };
    // (the sequence's prompt: its tokens up to the first row asked, the prompt's last; the ones after are those the model wrote, a step each)
    m.prompt_is(Some(rows_from as u32 + 1));
    for (i, &t) in tokens.iter().enumerate() {
        let l = m.forward(&[t], i as u32)?.pop().ok_or_else(|| Error("a token without logits".into()))?;
        if i >= rows_from {
            out.rows.push(l);
        }
    }
    out.routed = moe.iter().map(|&b| m.layers[b].routed.take().unwrap_or_default()).collect();
    out.picked = mla
        .iter()
        .enumerate()
        .map(|(i, &(b, _))| match m.layers[b].seqs.get_mut(&0) {
            Some(SeqState::Mla(c)) => c.picked.take().unwrap_or_default(),
            Some(SeqState::Comp(c)) => c.picked.take().unwrap_or_default(),
            Some(SeqState::Attention(c)) => c.picked.as_mut().and_then(|p| p.get_mut(head_of(i))).map(std::mem::take).unwrap_or_default(),
            _ => Vec::new(),
        })
        .collect();
    Ok(out)
}

/// The lossless level's experts on the GPU against the checkpoint's, bit for bit: each mixture-of-experts block's two stacks as an engine holds them
/// (`Run::held_experts`: each block's once, a bank several layers read its holder's, a looped run's its first pass's) against the description's own reading
/// of the checkpoint (the CPU reference's parameters: the stored bf16 values). The words that differ: 0 where the level is lossless for the experts. A level's
/// name over another layout's experts is the fault this is for: a random model whose experts sit on a lossy level's grid gives the same logits either way.
fn experts_apart(dir: &Path, held: &[(Vec<u16>, Vec<u16>)]) -> Result<usize> {
    use crate::runtime::kinds::{Body, Ffn};
    let m = ref_model(dir)?;
    // (each block of experts the layers own, once (`RefModel::experts_owner`): a bank's readers hold none, nor a looped run's later passes, whose blocks are
    // their first pass's)
    let moe: Vec<_> = (0..m.layers.len())
        .filter(|&b| m.experts_owner(b) == Some(b))
        .filter_map(|b| if let Body::Ffn(Ffn::Moe(k)) = &m.layers[b].block.body { Some((&m.layers[b], k)) } else { None })
        .collect();
    if moe.len() != held.len() {
        return err(format!("{} mixture-of-experts blocks on the GPU, {} in the description", held.len(), moe.len()));
    }
    let mut apart = 0;
    for (b, ((l, k), (up, down))) in moe.iter().zip(held).enumerate() {
        let mut first = l.p.vec(if k.expert.gated { "experts_gate_up" } else { "experts_up" })?.to_vec();
        let mut second = l.p.vec("experts_down")?.to_vec();
        // (experts every token takes sit after the routed ones in the engine's stacks: `Moe::sink`)
        if k.sink > 0 {
            first.extend_from_slice(l.p.vec("sink_gate_up")?);
            second.extend_from_slice(l.p.vec("sink_down")?);
        }
        for (what, want, got) in [("first", &first, up), ("second", &second, down)] {
            if want.len() != got.len() {
                return err(format!("block {b}: the experts' {what} products hold {} values on the GPU, {} in the checkpoint", got.len(), want.len()));
            }
            apart += want.iter().zip(got).filter(|(w, g)| w.to_bits() != (**g as u32) << 16).count();
        }
    }
    Ok(apart)
}

/// `experts_apart` of an engine at the lossless level, in words: None where the engine has no experts to read; else whether every word is the
/// checkpoint's, and the line that says so.
fn experts_line(dir: &Path, run: &mut dyn Run) -> Result<Option<(bool, String)>> {
    Ok(match run.held_experts() {
        Ok(None) => None,
        Ok(Some(h)) => {
            let n = experts_apart(dir, &h)?;
            let words: usize = h.iter().map(|(u, d)| u.len() + d.len()).sum();
            Some((n == 0, format!("the experts on the GPU at the lossless level: {} blocks, {n} of {words} words not the checkpoint's", h.len())))
        }
        Err(e) => Some((false, format!("the experts on the GPU at the lossless level are not a lossless level's: {}", e.msg))),
    })
}

/// The fixture row whose pass ran token `t` of `ref_drive`'s order, and that token's place in words.
fn row_of_token(fx: &Fixture, t: usize) -> (usize, String) {
    let (p, d) = (fx.prompt.len(), fx.decode.len());
    if t < p {
        (0, format!("row 0 (the prompt's token {t})"))
    } else if t < p + d {
        (t - p + 1, format!("row {}", t - p + 1))
    } else {
        (d + 1, format!("row {} (the long prompt's token {})", d + 1, t - p - d))
    }
}

/// An engine's choice of one token that is not the reference's own there: the token (in `ref_drive`'s order), the layer among the mixture-of-experts
/// layers, the experts only the reference took and only the engine took, and how far apart the two choices are by the reference's ranks
/// (`ffn::margin_between`).
pub struct Apart {
    pub token: usize,
    pub layer: usize,
    pub reference: Vec<usize>,
    pub engine: Vec<usize>,
    pub margin: f32,
}

/// Where the engine's `choices` are not the reference's own in `run`: against the reference's own choice at each token (in a run that took the engine's
/// choices, the choice it would have made after the engine's earlier ones).
pub fn apart(run: &RefRun, choices: &Choices) -> Vec<Apart> {
    let mut v = Vec::new();
    let tokens = run.routed.first().map_or(0, Vec::len);
    for t in 0..tokens {
        for (l, (r, c)) in run.routed.iter().zip(choices).enumerate() {
            let (Some(r), Some(c)) = (r.get(t), c.get(t)) else { continue };
            let only = |a: &[usize], b: &[usize]| a.iter().copied().filter(|e| !b.contains(e)).collect::<Vec<usize>>();
            let (reference, engine) = (only(&r.own, c), only(c, &r.own));
            if !reference.is_empty() || !engine.is_empty() {
                v.push(Apart { token: t, layer: l, margin: crate::runtime::reference::ffn::margin_between(&r.rank, &r.own, c), reference, engine });
            }
        }
    }
    v
}

/// What `held_on_choices` found: whether the reference's router, on the engine's own input, takes the engine's choice or one a near tie from it at
/// every choice apart (b1), whether the logits are within the bound of the reference on the engine's choices (b2), and the choices apart.
pub struct OnChoices {
    pub routing: bool,
    pub logits: bool,
    pub apart: Vec<Apart>,
}

/// An engine held to the CPU reference of the layer kinds on the engine's own routers' choices, where a difference past the bound may be a router's
/// choice taken the other way and not arithmetic. `rows` and `routing` are the engine's on `fx`'s tokens (`drive`, `Run::choices`); `own` the
/// reference's own run (`ref_drive` with no choices). Two things are required, and neither has a figure of this run in it:
///   - routing: wherever the engine's choice is not the reference's own (the reference's after the engine's earlier choices), the reference's router
///     (fp32) is run on the ENGINE's own input row for that token and layer (the block's normed input as the engine made it, `Routing::inputs`).
///     Its choice there must be the engine's, or differ from it by less than `kindcheck::NEAR` by its ranks on that same input. A choice that
///     differs by `NEAR` or more on the same input is a router that differs: a fault of the router, not of the arithmetic before it.
///     Why not the margin on the reference's own input: `NEAR` is kindcheck's, where every body runs on the reference's own input, so a choice
///     taken the other way can only come from the body's own arithmetic. In a whole model a later layer's router sees an input that already
///     carries the earlier layers' bf16 roundings (the first random case's fifth layer is 2.3e-2 from fp32 on both of the family's engines),
///     so how near the two choices are on the reference's own input says nothing of the router. That margin is printed, as information.
///   - logits: the engine's rows are within `bound` of the reference run again taking the engine's choices, every row: given the same choices,
///     everything else is the reference's math.
///
/// Each row's KL against the reference's own choices is printed beside the one against the engine's, and each choice apart with both margins.
#[allow(clippy::too_many_arguments)]
pub fn held_on_choices(
    who: &str,
    dir: &Path,
    fx: &Fixture,
    bound: &Bound,
    rows: &[Vec<f32>],
    routing: &Routing,
    own: &RefRun,
    forced: Forced,
) -> Result<OnChoices> {
    use crate::dynamic::kindcheck::NEAR;
    use crate::runtime::kinds::{Body, Ffn};
    use crate::runtime::reference::ffn::{margin_between, route_of};
    let choices = &routing.choices;
    let taken = forced(dir, fx, Some(choices), Some(&routing.picks))?;
    if routing.picks.len() != taken.indexers.len() {
        return err(format!("{who}: picks of {} latent attentions with an indexer, where the model has {}", routing.picks.len(), taken.indexers.len()));
    }
    let (diffs, raw_diffs) = (apart(&taken, choices), apart(own, choices).len());
    let on_taken = Fixture { rows: taken.rows.iter().map(|l| Row::from_logits(l)).collect::<Result<Vec<_>>>()?, ..fx.clone() };
    let v = compare(&on_taken, bound, rows);
    // (b1: the reference's router on the engine's own input row of each choice apart)
    let m = ref_model(dir)?;
    let moe: Vec<usize> = (0..m.layers.len()).filter(|&b| matches!(m.layers[b].block.body, Body::Ffn(Ffn::Moe(_)))).collect();
    let tokens: Vec<u32> = fx.prompt.iter().chain(&fx.decode).chain(&fx.long).copied().collect();
    let mut judged = Vec::with_capacity(diffs.len());
    for d in &diffs {
        let (Some(&b), Some(x), Some(engine), Some(&t)) = (
            moe.get(d.layer),
            routing.inputs.get(d.layer).and_then(|l| l.get(d.token)),
            choices.get(d.layer).and_then(|l| l.get(d.token)),
            tokens.get(d.token),
        ) else {
            return err(format!("{who}: no router's input of token {} in mixture-of-experts layer {}", d.token, d.layer));
        };
        let Body::Ffn(Ffn::Moe(k)) = &m.layers[b].block.body else { return err(format!("block {b} is not a mixture of experts")) };
        // (the router of the layer that owns the block's experts: a bank's reader's its bank's, a looped run's later pass's its first pass's,
        // `RefModel::experts_owner`)
        let owner = m.experts_owner(b).ok_or_else(|| Error(format!("block {b}: no layer owns its experts")))?;
        let r = route_of(k, &m.layers[owner].p, x, t, None)?;
        judged.push((r.own.clone(), margin_between(&r.rank, &r.own, engine)));
    }
    let wrong = |s: f32| s.is_nan() || s >= NEAR;
    let (same, near, far) = (
        judged.iter().filter(|(_, s)| *s == 0.0).count(),
        judged.iter().filter(|(_, s)| *s > 0.0 && !wrong(*s)).count(),
        judged.iter().filter(|(_, s)| wrong(*s)).count(),
    );
    println!(
        "     {who} on its own routers' choices: {} of its choices are not the reference's own there ({raw_diffs} against the reference's own run); on the engine's own router inputs the reference's router takes the engine's choice at {same} of them, a near tie (below {NEAR:e}) at {near}, and differs by {NEAR:e} or more at {far}",
        diffs.len()
    );
    for (d, (on_x, s)) in diffs.iter().zip(&judged) {
        println!(
            "       {}, layer {}: the engine took {:?} where the reference takes {:?} (margin {:.2e} on the reference's own input, information); on the engine's input the reference's router takes {on_x:?}, margin {s:.2e}{}",
            row_of_token(fx, d.token).1,
            d.layer,
            d.engine,
            d.reference,
            d.margin,
            if wrong(*s) { ": a router that differs" } else { "" }
        );
    }
    // (the indexers' picks the same way: the reference's indexer on the engine's own queries, head weights and keys of each pick apart)
    let picks_apart = picks_apart(&taken.picked, &routing.picks, &taken.indexers);
    let pick_far = picks_apart.iter().filter(|d| wrong(d.margin)).count();
    if !taken.indexers.is_empty() {
        let raw: usize = own.picked.iter().zip(&routing.picks).map(|(r, e)| r.iter().zip(e).filter(|(r, e)| r.own != e.picks).count()).sum();
        let same = picks_apart.iter().filter(|d| d.margin == 0.0).count();
        println!(
            "     {who} on its own indexers' picks: {} of its picks are not the reference's own there ({raw} against the reference's own run); on the engine's own indexer inputs the reference's indexer takes the engine's picks at {same} of them, a near tie (below {NEAR:e}) at {}, and differs by {NEAR:e} or more at {pick_far}",
            picks_apart.len(),
            picks_apart.len() - same - pick_far
        );
        for d in &picks_apart {
            println!(
                "       {}, indexer {}: the engine took pools {:?} where the reference takes {:?} (margin {:.2e} on the reference's own input, information); on the engine's input, margin {:.2e}{}",
                row_of_token(fx, d.token).1,
                d.layer,
                d.engine,
                d.reference,
                d.own_margin,
                d.margin,
                if wrong(d.margin) { ": an indexer that differs" } else { "" }
            );
        }
    }
    println!(
        "     {who} against the reference taking its choices: KL mean {:.2e} max {:.2e}, best token {}/{} with a lead ({})",
        v.mean_kl,
        v.max_kl,
        v.top1.0,
        v.top1.1,
        if v.ok { "within the bound".to_string() } else { format!("PAST the bound: {}", v.notes.join("; ")) }
    );
    for (i, (g, (o, t))) in rows.iter().zip(fx.rows.iter().zip(&on_taken.rows)).enumerate() {
        let here: Vec<String> = diffs
            .iter()
            .filter(|d| row_of_token(fx, d.token).0 == i)
            .map(|d| format!("layer {} {:?} for {:?} ({:.1e})", d.layer, d.engine, d.reference, d.margin))
            .chain(
                picks_apart
                    .iter()
                    .filter(|d| row_of_token(fx, d.token).0 == i)
                    .map(|d| format!("indexer {} pools {:?} for {:?} ({:.1e})", d.layer, d.engine, d.reference, d.own_margin)),
            )
            .collect();
        println!(
            "       row {i:2}: KL {:.2e} against the reference's own choices, {:.2e} against the engine's; {}",
            kl_of(o, g),
            kl_of(t, g),
            match here.len() {
                0 => "no choice apart in its pass".to_string(),
                n if n > 4 => format!("{n} apart in its pass (each above): {}, ...", here[..4].join(", ")),
                n => format!("{n} apart in its pass: {}", here.join(", ")),
            }
        );
    }
    Ok(OnChoices { routing: far == 0 && pick_far == 0, logits: v.ok, apart: diffs })
}

/// DeepSeek-V4's case, held in three parts, none with a number set from a run:
///   1. its engine and its reference both WITHOUT the release's simulated quantizations (`dsv4_engine`, `dsv4_cpu`, `dsv4_drive`: the fixture is that reference's), on the
///      engine's own routers' and indexers' choices at the kind's bound (KL mean 1e-4, max 2.5e-4, best token 85%): the arithmetic of the model, whose reference's noise
///      floor is within a tenth of that bound (`tests::deepseek_v4_noise_floor`). That is the verdict of `check` on the case's line.
///   2. the operations the simulation is made of, here: each operation that quantizes as the release does, fed the reference's own input, bit for bit
///      (`dsv4_ref::qcheck_rows`). The case fails where one differs: part 1 leaves them out, and this is where a fault of theirs shows.
///   3. the whole model with them (the product's default), the engine against the reference that simulates them: its figures against the reference's own choices
///      and on the engine's, each choice apart, printed, never a pass or fail. A rounding before a quantizer moves a value near a grid point's edge to the next
///      grid point (an E4M3 step is 6 to 12% of a value, E2M1's more), and such values are a fixed share of every activation whatever its scale, so no draw
///      lowers it: the reference's own noise floor with the simulation, its rounding points against itself in fp32, is eight times the kind's bound
///      (the Mac, 2026-11-25: KL mean 7.75e-4, max 1.04e-3), and an engine that is not the reference bit for bit before each quantizer cannot be held to the
///      kind's bound by it. What the printed figures say is where it stands, not a verdict.
fn dsv4_also(dir: &Path, fx: &Fixture, lb: &LevelBound) -> Result<bool> {
    sim_also(dir, fx, lb, crate::cpu_fp4::Sim::B128, dsv4_drive_sim)
}

/// DeepSeek-V4.1's case's second and third parts, as `dsv4_also`'s for its release's form of FP8 blocks of 32 (src/cpu_fp4.rs `Sim::B32`: activations to E4M3 in
/// 32s, the window's key E4M3 in 32s and the entries E2M1 in 16s at E4M3 scales after their rotary, the indexer's E2M1 unrotated, the output E4M3 before its
/// grouped low rank): its quantizing operations bit for bit on the reference's own input, and the whole model with them against the kinds' reference that
/// simulates them (`RefModel::simulate`), printed. The first part, the case's verdict, is the engine and the kinds' reference both without them.
fn dsv41_also(dir: &Path, fx: &Fixture, lb: &LevelBound) -> Result<bool> {
    sim_also(dir, fx, lb, crate::cpu_fp4::Sim::B32, ref_drive_sim)
}

/// A compressed attention case's parts 2 and 3 (`dsv4_also`) for the simulation's form `sim`, its reference with the simulation driven by `forced`.
fn sim_also(dir: &Path, fx: &Fixture, lb: &LevelBound, sim: crate::cpu_fp4::Sim, forced: Forced) -> Result<bool> {
    println!("     the quantizing operations on the reference's own input, bit for bit:");
    let ops = match crate::dsv4_ref::qcheck_rows(sim, 64) {
        Ok(()) => true,
        Err(e) => {
            println!("FAIL {}", e.msg);
            false
        }
    };
    let mut run = dsv4_engine_sim(dir, &lb.level)?;
    let own = forced(dir, fx, None, None)?;
    let fx = Fixture { rows: own.rows.iter().map(|r| Row::from_logits(r)).collect::<Result<_>>()?, ..fx.clone() };
    run.choices(true)?;
    let rows = drive(run.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
    let Some(routing) = run.choices(false)? else { return err("the compressed attention's engine gives no view of its routers' choices") };
    let v = compare(&fx, &lb.bound, &rows);
    println!(
        "     the whole model with the release's simulated quantizations (information, never a pass or fail): the engine against the reference that simulates them, on the reference's own choices KL mean {:.2e} max {:.2e}, best token {}/{} with a lead",
        v.mean_kl, v.max_kl, v.top1.0, v.top1.1
    );
    held_on_choices("the engine with the simulation", dir, &fx, &lb.bound, &rows, &routing, &own, forced)?;
    Ok(ops)
}

fn nemotron_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    nemotron_at(dir, level_layout(level)?)
}

fn nemotron_at(dir: &Path, layout: Option<Layout>) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::nemotron::load(dir, &dyn_opts(layout), layout.unwrap_or(Layout::Tiered)))
}

/// The case's engine on the model in `dir` at `level` with its packs in `layout`: as the case's own engine (`Case::engine`) runs it, the layout given where the level
/// leaves it to the GPU (penguin: the tiered layout on Ada, the 12-bit one on other GPUs). `packcheck --engine` loads a saved directory and the model it was saved
/// from this way, so that both are in the layout the directory was saved in on any GPU. The cases of `packcheck::SAVED`.
pub(crate) fn engine_at(case: &str, dir: &Path, level: &str, layout: Layout) -> Result<Box<dyn Run>> {
    if let Some(l) = level_layout(level)?.filter(|&l| l != layout) {
        return err(format!("{case} at {level} is packed {}, not {}", l.name(), layout.name()));
    }
    let o = dyn_opts(Some(layout));
    match case_of_form(case) {
        "gemma4" | "gemma4-kv" => gemma4_at(dir, Some(layout)),
        "qwen35" | "qwen35-wide" | "qwen35moe" | "qwen38moe" => boxed(crate::dynamic::qwen35::load(dir, &o)),
        "dense" => boxed(crate::dynamic::dense::load(dir, &o)),
        "nemotron-h" => nemotron_at(dir, Some(layout)),
        other => err(format!("{other}: no saved format of this case is checked (packcheck::SAVED)")),
    }
}

/// GLM-5.3-Flash at a level: its experts at six, five or four bits (the release's levels, as its experts are FP8 there), or at penguin as the random model holds
/// them (bf16, the lossless layout `kindcheck` loads): the level the description's CPU reference is held to.
fn glm_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::glm::load(dir, &dyn_opts(Some(Layout::Tiered)), level_layout(level)?.unwrap_or(Layout::Tiered)))
}

/// GLM-5.3's layout by its kinds alone (`dynamic::glm::load_plain`), the experts at the level asked (penguin's: bf16, as the random model holds them).
fn glm_dsa_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::glm::load_plain(dir, &dyn_opts(level_layout(level)?)))
}

/// AliceAI's layout on the description executor (`dynamic::alice`), every expert on the GPU.
fn alice_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::alice::load(dir, &dyn_opts(level_layout(level)?)))
}

/// Inkling 2's layout on the description executor (`dynamic::inkling2`), every expert on the GPU.
fn inkling2_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::inkling2::load(dir, &dyn_opts(level_layout(level)?)))
}

/// Hunyuan's layout on the description executor (`dynamic::hunyuan`), every expert on the GPU.
fn hunyuan_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::hunyuan::load(dir, &dyn_opts(level_layout(level)?)))
}

/// EmbeddingGemma 2's text encoder on the description executor, as `serve` loads it (`dynamic::gemma4::load_of`: Gemma 4's lowering with per-layer
/// inputs of the projection alone, three blocks a layer). Its logits are the tied head's on a pass read in order, where the two-sided window is the plain
/// one; its embedding pass, read both ways, is `embeddinggemma2_also`'s.
fn embeddinggemma2_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    let m = crate::runtime::config::ModelConfig::load(dir)?;
    boxed(crate::dynamic::gemma4::load_of(dir, &m, None, &dyn_opts(level_layout(level)?)))
}

/// The random EmbeddingGemma 2 (`embeddinggemma2_random`): three sliding layers of a two-sided window of 9 (a radius of 8) and a global one of heads of 512
/// over one key-value head of its own, per-layer inputs of 256 values of the projection alone, a tied head.
pub(crate) const EMBEDDINGGEMMA2_RANDOM_CONFIG: &str = r#"{"architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2",
        "text_config": {"model_type": "embedding_gemma2_text", "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 256, "per_layer_config": {"3": {"head_dim": 512, "num_key_value_heads": 1}}, "intermediate_size": 1024, "vocab_size": 4096,
        "rms_norm_eps": 1e-6, "sliding_window": 8, "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "hidden_size_per_layer_input": 256, "embedding_dim": 768, "max_position_embeddings": 4096, "hidden_activation": "gelu_pytorch_tanh",
        "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}}}}"#;

/// A small EmbeddingGemma 2 at random (a fixed seed), drawn as `gemma4_random` is (its final norm's weights in `GEMMA4_HEAD`).
pub fn embeddinggemma2_random(out: &Path) -> Result<()> {
    gemma4_drawn(out, EMBEDDINGGEMMA2_RANDOM_CONFIG, 0x2026_1218_0e92_0002, (0.1, 0.3), None, GEMMA4_HEAD)
}

/// The cosine of two rows, in f64.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        (ab, aa, bb) = (ab + x as f64 * y as f64, aa + x as f64 * x as f64, bb + y as f64 * y as f64);
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-300)
}

/// The lowest cosine of a token's final normed hidden state, the engine's to the reference's, that `embeddinggemma2_also` holds on the random model's
/// passes read both ways; and of their mean-pooled vectors (an embedding's, before its projection).
pub const EMBEDDINGGEMMA2_ROW_COSINE: f64 = 0.999;
pub const EMBEDDINGGEMMA2_POOLED_COSINE: f64 = 0.9999;

/// EmbeddingGemma 2's case's second part: its embedding pass, read both ways (`ModelStep::hidden`: every row's keys within the two-sided window of its own
/// position in the sliding layers, every key in the global one), against the CPU reference's (`RefModel::hidden_rows`), on the fixture's prompt and on the
/// first 60 tokens of its long prompt (a pass of the engine's chunk of 64 at most), and on the long prompt whole (past a pass: layer by layer over its
/// chunks, `Dyn::hidden_long`): each row's cosine and the mean-pooled rows' (`EMBEDDINGGEMMA2_ROW_COSINE`,
/// `EMBEDDINGGEMMA2_POOLED_COSINE`), and the first row moved by a later token (read both ways, not in order).
fn embeddinggemma2_also(dir: &Path, fx: &Fixture, lb: &LevelBound) -> Result<bool> {
    let m = crate::runtime::config::ModelConfig::load(dir)?;
    read_both_ways(crate::dynamic::gemma4::load_of(dir, &m, None, &dyn_opts(level_layout(&lb.level)?))?, dir, fx)
}

/// ModernBERT's case's second part: its embedding pass, held as EmbeddingGemma 2's is (`embeddinggemma2_also`).
fn modernbert_also(dir: &Path, fx: &Fixture, lb: &LevelBound) -> Result<bool> {
    read_both_ways(crate::dynamic::dense::load(dir, &dyn_opts(level_layout(&lb.level)?))?, dir, fx)
}

/// `embeddinggemma2_also` of the engine `e` of the model in `dir`.
fn read_both_ways(mut e: Dyn, dir: &Path, fx: &Fixture) -> Result<bool> {
    use crate::sched::ModelStep;
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
    let mut r = crate::runtime::reference::model::RefModel::load(&d, &|n: &str| crate::runtime::reference::model::checkpoint_tensor(&ck, n))?;
    let h = d.desc.hidden;
    let mut ok = true;
    let long: Vec<u32> = fx.long.iter().copied().take(60).collect();
    // (and the long prompt whole, past a pass of 64 tokens: its chunks layer by layer, `Dyn::hidden_long`)
    let whole = format!("the long prompt whole, past a pass of {}", dyn_opts(None).chunk);
    for (what, toks) in [("the prompt", fx.prompt.clone()), ("60 tokens of the long prompt", long), (whole.as_str(), fx.long.clone())] {
        let got = e.hidden(&toks, true)?;
        let want = r.hidden_rows(&toks, true)?;
        if got.len() != toks.len() * h || want.len() != toks.len() {
            return err(format!("{what}: {} values and {} rows for {} tokens", got.len(), want.len(), toks.len()));
        }
        let rows: Vec<f64> = want.iter().enumerate().map(|(t, w)| cosine(&got[t * h..(t + 1) * h], w)).collect();
        let low = rows.iter().cloned().fold(1.0, f64::min);
        let mean = |v: &mut dyn Iterator<Item = &[f32]>| -> Vec<f32> {
            let mut s = vec![0f32; h];
            let mut n = 0;
            for row in v {
                s.iter_mut().zip(row).for_each(|(a, b)| *a += b);
                n += 1;
            }
            s.iter().map(|x| x / n as f32).collect()
        };
        let pooled = cosine(&mean(&mut got.chunks(h)), &mean(&mut want.iter().map(|w| &w[..])));
        let held = low >= EMBEDDINGGEMMA2_ROW_COSINE && pooled >= EMBEDDINGGEMMA2_POOLED_COSINE;
        println!(
            "     {} read both ways, {what} ({} tokens): the engine's final hidden rows against the reference's, lowest cosine {low:.6} (bound {EMBEDDINGGEMMA2_ROW_COSINE}), mean-pooled {pooled:.7} (bound {EMBEDDINGGEMMA2_POOLED_COSINE})",
            if held { "ok  " } else { "FAIL" },
            toks.len()
        );
        ok &= held;
    }
    // (several inputs in one pass, `ModelStep::hidden_batch`: each input's rows the same bits as alone, an embedding pass's products those of exact
    // replies; and the time of a pass of one short input against one of eight, which the scheduler's wait to fill a pass is set from, `sched::EMBED_WAIT`)
    // (seven more sequences, a slot each, as a server of eight users holds)
    e.add_seqs(7)?;
    let batch: Vec<Vec<u32>> = vec![fx.prompt.clone(), fx.long[..30].to_vec(), fx.prompt[..7].to_vec()];
    let together = e.hidden_batch(&batch, true)?;
    let mut apart = 0usize;
    for (t, rows) in batch.iter().zip(&together) {
        let alone = e.hidden(t, true)?;
        apart += rows.iter().zip(&alone).filter(|(a, b)| a.to_bits() != b.to_bits()).count() + rows.len().abs_diff(alone.len());
    }
    let held = apart == 0;
    println!("     {} three inputs in one pass: each row against the input's alone, {apart} values not the same bits", if held { "ok  " } else { "FAIL" });
    ok &= held;
    let short: Vec<Vec<u32>> = (0..8).map(|k| fx.long[k * 8..k * 8 + 8].to_vec()).collect();
    let time = |e: &mut crate::dynamic::Dyn, inputs: &[Vec<u32>]| -> Result<f64> {
        let t = std::time::Instant::now();
        for _ in 0..20 {
            e.hidden_batch(inputs, true)?;
        }
        Ok(t.elapsed().as_secs_f64() / 20.0 * 1e3)
    };
    let (one, eight) = (time(&mut e, &short[..1])?, time(&mut e, &short)?);
    println!("     (information) a pass of one input of 8 tokens {one:.2} ms, of eight such inputs {eight:.2} ms");
    // (read both ways: the first token's row moves with a later token's, where a pass in order leaves it)
    let toks = fx.prompt.clone();
    let mut later = toks.clone();
    let last = later.len() - 1;
    later[last] = if later[last] == 3 { 4 } else { 3 };
    let (a, b) = (e.hidden(&toks, true)?, e.hidden(&later, true)?);
    let moved = a[..h] != b[..h];
    let (c, dd) = (e.hidden(&toks, false)?, e.hidden(&later, false)?);
    let kept = c[..h] == dd[..h];
    println!(
        "     {} the first row moves with the last token read both ways ({moved}) and not in order ({})",
        if moved && kept { "ok  " } else { "FAIL" },
        !kept
    );
    // (the step a server of several users makes at its start, which runs rows of several sequences that decode, though an encoder is asked for none)
    let step = crate::conv::Gen::as_step(&mut e, 4)?.map(|(k, _)| k);
    println!("     {} a server's step made for {step:?} users", if step.is_some() { "ok  " } else { "FAIL" });
    Ok(ok && moved && kept && step.is_some())
}

/// Gemma 4 on the description executor, as `serve` runs it (no draft model).
fn gemma4_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    gemma4_at(dir, level_layout(level)?)
}

fn gemma4_at(dir: &Path, layout: Option<Layout>) -> Result<Box<dyn Run>> {
    let c = crate::gemma4::ConfigG4::load(dir)?;
    let o = DynOpts { ctx: 1024, chunk: 64, graph: false, device: 0, layout };
    boxed(crate::dynamic::gemma4::lowered(dir, &c).and_then(|d| Dyn::new(dir, &crate::runtime::config::ModelConfig::load(dir)?, d, None, &o)))
}

/// A small Gemma 4 of the 12B's layer kinds (sliding layers, and a global one whose keys are its values), the heads the engine runs (256 and 512), a soft-capped tied head, at random (a fixed seed).
/// The random Gemma 4 model's config (`gemma4_random`): three sliding layers and a global one.
pub(crate) const GEMMA4_RANDOM_CONFIG: &str = r#"{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "eos_token_id": [1, 106],
        "text_config": {"model_type": "gemma4_text", "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1,
        "attention_k_eq_v": true, "head_dim": 256, "global_head_dim": 512, "intermediate_size": 1024, "vocab_size": 4096, "rms_norm_eps": 1e-6, "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"], "final_logit_softcapping": 30.0, "max_position_embeddings": 4096,
        "enable_moe_block": false, "hidden_size_per_layer_input": 0, "hidden_activation": "gelu_pytorch_tanh",
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}}}}"#;

/// The final norm's weights in [0.25, 0.75] (`GEMMA4_HEAD`), the head's logits about half those of `gemma4_shaped_random`'s [0.5, 1.5]: as drawn there, the
/// GPU against itself (each prompt served alone against all 64 at once, its sums in another order: `usercheck --ref --floor`) moved rows by KL 3.1e-4 at most
/// (A10, 2026-11-26), past the kind's bound itself, its tied head's rows nearly a point (every row's lead past 0.1); and one row of 320 held to the CPU
/// reference was past it (3.6e-4, every operation of its sequence within its kind's bound: `kindcheck --sequence`). Halved, the floor was 5.0e-6 at most and the
/// worst row 5.0e-6; the q and k norms halved instead moved nothing (3.8e-4).
pub fn gemma4_random(out: &Path) -> Result<()> {
    gemma4_drawn(out, GEMMA4_RANDOM_CONFIG, 0x2026_1120_0000_0004, (0.1, 0.3), None, GEMMA4_HEAD)
}

/// The range of `gemma4_random`'s final norm's weights.
pub const GEMMA4_HEAD: (f32, f32) = (0.25, 0.75);

/// A random model of a Gemma 4 config `text`, every tensor at the shape its description gives (`Described::shapes`) and drawn from `seed` in the order of
/// their names: the q and k norms' weights in [0.1, 0.3], the other norms in [0.5, 1.5], layer scalars in [0.5, 1], every matrix in +-sqrt(3 / its
/// columns), the embedding (the tied head) too. The sizes the E2B and E4B releases add (KV sharing, the double-wide MLP) come from the description, so
/// each config's model is its own shape. Both are the draw's conditioning (`tests::gemma4_reference_and_its_draws` measures it):
/// - Gemma 4's scores are not scaled: the q and k norms set them. With those weights in [0.5, 1.5] a random model's scores are about +-17 (RMS) at heads
///   of 256 and +-24 at 512, its softmax nearly one-hot, and a near tie moves under 2^-9 of rounding: on an A10, eight-layer models of six seeds were 2e-3
///   to 3.2e-1 in KL mean from the CPU reference, with KV sharing and without alike.
/// - The embedding in [-1, 1] made the scaled embedding's RMS 13 against the layers' outputs' 1, and the tied head's largest logit 30.00 after the
///   soft-cap (four seeds), where the release's bf16 logits are 1/8 apart: with the q and k norms in [0.1, 0.3] it alone left the CPU reference 8e-5
///   to 1.1e-4 in KL mean from itself with the engine's storage roundings (the norms' outputs and the embedding's scale bf16), 8e-6 to 1.2e-5 with an
///   f32 head. With both draws it was 3e-4 to 1.1e-3; with these ranges, 6e-6 to 1.1e-5.
pub fn gemma4_shaped_random(out: &Path, text: &str, seed: u64) -> Result<()> {
    gemma4_drawn(out, text, seed, (0.1, 0.3), None, (0.5, 1.5))
}

/// `gemma4_shaped_random` with the q and k norms' weights in `qk`, the embedding in +-`emb` where given (the draws `gemma4_shaped_random` replaced, which the
/// conditioning test measures) and the final norm's weights in `head`.
fn gemma4_drawn(out: &Path, text: &str, seed: u64, qk: (f32, f32), emb: Option<f32>, head: (f32, f32)) -> Result<()> {
    let cfg: Value = serde_json::from_str(text).map_err(|e| Error(format!("config.json: {e}")))?;
    let d = crate::runtime::describe::describe(&cfg)?;
    let mut r = seed;
    let mut uni = move |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    let bf = |x: f32| {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let mut t: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    for (name, shape) in &d.shapes {
        let (lo, hi) = if let Some(e) = emb.filter(|_| *name == d.embed) {
            (-e, e)
        } else if *name == d.final_norm {
            head
        } else if name.ends_with("layer_scalar") {
            (0.5, 1.0)
        } else if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
            qk
        } else if shape.len() == 1 {
            (0.5, 1.5)
        } else {
            let a = (3.0 / shape[shape.len() - 1] as f32).sqrt();
            (-a, a)
        };
        let n: usize = shape.iter().product();
        t.push((name.clone(), shape.iter().map(|&x| x as u64).collect(), (0..n).flat_map(|_| bf(uni(lo, hi)).to_le_bytes()).collect()));
    }
    io(std::fs::create_dir_all(out))?;
    io(std::fs::write(out.join("config.json"), text))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = t.iter().map(|(n, s, b)| (n.as_str(), "BF16", s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: a random Gemma 4, {} tensors, {:.0} MB", out.display(), t.len(), t.iter().map(|t| t.2.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// A small Gemma 4 with the E2B and E4B releases' KV sharing and double-wide MLP: eight layers, the last four (three sliding, one global) reading the
/// keys and values of the last sliding and the last global layer before them, their MLPs twice as wide; no K = V (the E sizes have none).
pub fn gemma4_kv_random(out: &Path) -> Result<()> {
    let text = r#"{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "eos_token_id": [1, 106],
        "text_config": {"model_type": "gemma4_text", "hidden_size": 512, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 1,
        "attention_k_eq_v": false, "head_dim": 256, "global_head_dim": 512, "intermediate_size": 512, "vocab_size": 4096, "rms_norm_eps": 1e-6, "sliding_window": 32,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "num_kv_shared_layers": 4, "use_double_wide_mlp": true, "final_logit_softcapping": 30.0, "max_position_embeddings": 4096,
        "enable_moe_block": false, "hidden_size_per_layer_input": 0, "hidden_activation": "gelu_pytorch_tanh",
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}}}}"#;
    gemma4_shaped_random(out, text, 0x2026_1123_0000_00e2)
}

/// Qwen3.8-Flash-Next on the description executor (src/dynamic/qwen4x.rs) at every level, as the other cases' engines: the matrices at the level (penguin's lossless
/// packs where none is), the experts lossless at penguin and in a lossy level's codes at the others. Ibis's own engine (deleted in R3d) ran no level of the case: the family is held to
/// the CPU reference of the kinds, not to that engine's bits (its kestrel rows on an RTX 4080 SUPER are its record, tests/fixtures/qwen4x_ibis_rows.json.gz, which
/// the reference's own test reads), and `paritycheck` holds the executor to the reference alone. The penguin fixture's bound is the kind's (the Qwen3.5
/// layout's fixture's: KL mean 1e-4, max 2.5e-4), and the case asks to be held on its routers' choices (`Case::on_choices`): the random model's 16 experts, 4 a token,
/// leave choices within 1e-2 of the next expert (`reference::ffn::margin`), which a bf16 engine may take either way, and one taken the other way moves its row and
/// the rows after it by more than the bound allows arithmetic. Such a choice is judged by the reference's router on the engine's own input row, and the logits are
/// held, at the same bound, to the reference taking the engine's choices (`held_on_choices`); the figures against the reference's own choices are printed beside them.
fn qwen4x_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::qwen4x::load(dir, &dyn_opts(level_layout(level)?)))
}

/// The random tiny Qwen3.8-Flash-Next of tools/qwen4x_ref.py (8 layers: three Gated DeltaNet and one indexed attention, twice; a layer with per-layer embeddings; 16 experts; hyper-connections): its tensors'
/// names, types and shapes from tests/fixtures/qwen4x_tiny_manifest.json (what that tool wrote), their values at random from a fixed seed by the tool's rules for each kind of tensor.
pub fn qwen4x_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/qwen4x_tiny_manifest.json"), out, 0x2026_1120_0000_0005, false, "Qwen3.8-Flash-Next of the tiny shape")
}

/// A second random model of the Qwen3.8-Flash-Next family (`qwen4_exp`) with other counts than the release's: the tiny model's manifest with 2 residual streams,
/// index heads of 64 over pools of 2 and no n-gram embedding (its kernels take four streams yet); each tensor's shape the counts make (the gated residuals'
/// [2 hidden] norms, [rank, 2 hidden] and [2 hidden, rank] products, [2, 2 hidden] inject weights; the index product's (heads + 1) 64 rows, its norms of 64).
/// Its experts are drawn as its other matrices are, not on the six-bit grid the first case's sit on: only a lossless load holds them; its Gated DeltaNet's
/// decay as the family initializes it (`qwen4x_s2_manifest`).
pub fn qwen4x_s2_random(out: &Path) -> Result<()> {
    manifest_random(&qwen4x_s2_manifest()?, out, 0x2026_1125_0000_0002, false, "Qwen3.8-Flash-Next family of 2 streams, index heads of 64 over pools of 2")
}

/// The small Qwen4 (`qwen4_moe`, the release of Qwen3.8-Flash-Next's layers): the preview's tiny model under the release's class, at the release's ratios
/// and options (`qwen4_manifest`), its tensors drawn by the same rules from a seed of its own.
pub fn qwen4_random(out: &Path) -> Result<()> {
    manifest_random(&qwen4_manifest()?, out, QWEN4_SEED, false, "Qwen4 of the tiny shape")
}

/// The small Qwen4's seed.
const QWEN4_SEED: u64 = 0x2026_1207_0000_0004;

/// `qwen4_random`'s manifest: the preview's tiny model's (tests/fixtures/qwen4x_tiny_manifest.json) under the release's model types and architecture, with
/// what the release has otherwise turned on: two value heads a key head of the Gated DeltaNet (32 over 16), eight query heads a key-value head (16 over 2),
/// the n-gram table padded to 512 rows, the layers' types as the release writes them (`full_attention`), and no count of conv states (the release's config
/// has none). The same tensors by name, each at the shape the release's description says (`runtime::describe`), the int64 tables of the n-gram hashes as
/// the preview's (the same vocabulary and seed).
pub fn qwen4_manifest() -> Result<String> {
    let mut m: Value = serde_json::from_str(include_str!("../tests/fixtures/qwen4x_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let mut c: Value = serde_json::from_str(m["config"].as_str().unwrap_or("{}")).map_err(|e| Error(e.to_string()))?;
    c["architectures"] = json!(["Qwen4MoeForConditionalGeneration"]);
    c["model_type"] = "qwen4_moe".into();
    let t = c["text_config"].as_object_mut().ok_or_else(|| Error("the tiny manifest has no text_config".into()))?;
    t.insert("model_type".into(), "qwen4_moe_text".into());
    t.insert("num_attention_heads".into(), 16.into());
    t.insert("linear_num_value_heads".into(), 4.into());
    t.insert("make_ngram_vocab_size_divisible_by".into(), 512.into());
    t.remove("number_of_conv_states");
    let types: Vec<Value> = t["layer_types"].as_array().cloned().unwrap_or_default();
    let types: Vec<Value> = types.into_iter().map(|x| if x == "indexed_attention" { "full_attention".into() } else { x }).collect();
    t.insert("layer_types".into(), Value::Array(types));
    let d = crate::runtime::describe::describe(&c)?;
    let mut tensors = Vec::new();
    for mut x in m["tensors"].as_array().cloned().unwrap_or_default() {
        let name = x[0].as_str().unwrap_or("").to_string();
        let shape = d.shapes.get(&name).ok_or_else(|| Error(format!("the release's description says no shape of {name}")))?;
        x[2] = json!(shape);
        tensors.push(x);
    }
    m["tensors"] = Value::Array(tensors);
    m["config"] = Value::String(c.to_string());
    // (its Gated DeltaNet's dt_bias about N(-4.6, 1), as the family initializes it (`qwen4x_s2_manifest`): well conditioned for the kind's bound)
    m["dt_bias"] = (-4.6).into();
    Ok(m.to_string())
}

/// The places a layer the expert cache's random case keeps of its 8 experts: fewer than a token takes (4), so every call has misses the host computes.
const QWEN4X_CB_PLACES: usize = 3;

/// The random case of the expert cache (`qwen4x-cb`): `qwen4x_codes_random` with every expert two-bit (the "cb2" form, the release's earliest fast pack's).
pub fn qwen4x_cb_random(out: &Path) -> Result<()> {
    qwen4x_codes_random(out, codes_form("cb2")?)
}

/// The forms of a codes pack the random cases are made in, each its experts' formats (up, down) in turn over a layer's 8 experts: each width alone, a mix of an
/// expert's two matrices in two formats, and the release's packs' mixes (glyd/Qwen3.8-Flash-Next-hummingbird's meta.json, 49 layers of 512 experts each:
/// precise-v2 22,592 q3 and 2,496 q, best-v2 14,672 q3 and 10,416 q4, fast every one q, precise 21,632 cb3 and 3,456 cb2, best 17,696 cb3 and 7,392 cb4, the
/// earlier fast `pack` every one cb2: the "cb2" form).
pub const CODES_FORMS: [(&str, &[(Fmt, Fmt)]); 13] = [
    ("cb2", &[(Fmt::Cb2, Fmt::Cb2)]),
    ("cb3", &[(Fmt::Cb3, Fmt::Cb3)]),
    ("cb4", &[(Fmt::Cb4, Fmt::Cb4)]),
    ("tern", &[(Fmt::Tern, Fmt::Tern)]),
    ("q", &[(Fmt::Tq, Fmt::Tq)]),
    ("q3", &[(Fmt::Tq3, Fmt::Tq3)]),
    ("q4", &[(Fmt::Tq4, Fmt::Tq4)]),
    ("mixed", &[(Fmt::Cb4, Fmt::Tq), (Fmt::Tern, Fmt::Cb3), (Fmt::Tq3, Fmt::Cb2), (Fmt::Cb2, Fmt::Tq4)]),
    ("precise-v2", &[(Fmt::Tq3, Fmt::Tq3), (Fmt::Tq3, Fmt::Tq3), (Fmt::Tq3, Fmt::Tq3), (Fmt::Tq, Fmt::Tq)]),
    ("best-v2", &[(Fmt::Tq3, Fmt::Tq3), (Fmt::Tq4, Fmt::Tq4)]),
    ("fast", &[(Fmt::Tq, Fmt::Tq)]),
    ("precise", &[(Fmt::Cb3, Fmt::Cb3), (Fmt::Cb3, Fmt::Cb3), (Fmt::Cb3, Fmt::Cb3), (Fmt::Cb2, Fmt::Cb2)]),
    ("best", &[(Fmt::Cb3, Fmt::Cb3), (Fmt::Cb4, Fmt::Cb4)]),
];

/// The formats of the form named `name` (`CODES_FORMS`), or the refusal that lists them.
pub fn codes_form(name: &str) -> Result<&'static [(Fmt, Fmt)]> {
    CODES_FORMS
        .iter()
        .find(|f| f.0 == name)
        .map(|f| f.1)
        .ok_or_else(|| Error(format!("a codes form {name:?}: one of {}", CODES_FORMS.iter().map(|f| f.0).collect::<Vec<_>>().join(", "))))
}

/// A random model of the family at the codebook kernels' widths with its routed experts in a codes pack of the form `form` (`CODES_FORMS`: each expert's formats
/// in turn): the tiny model's config at hidden 2,560, experts of 640 neurons (`moe_cb::takes`), two layers (a Gated DeltaNet one, an indexed attention one),
/// 8 experts of which 4 a token, no n-gram embedding. Its routed experts are random experts of those formats (`cb_random::CodesExpert`) written as a pack in
/// `pack/`, and the checkpoint holds them in the model's basis, fp32 (`CodesExpert::weights`), which the CPU reference reads as stored; the shared expert is on the
/// grid the codes block holds it on (int8 rows with a scale each: a row k 2^-m with integers k, the largest |k| 127), so the block's copy is the checkpoint's. Every
/// other tensor of the description at random by the family's rules (`manifest_random`). A shard of each (`model.safetensors`, `experts.safetensors`) and the index
/// that names them. Two-bit experts are the draws of the form before the others were made (the `qwen4x-cb` case's model is the same bytes).
pub fn qwen4x_codes_random(out: &Path, form: &[(Fmt, Fmt)]) -> Result<()> {
    codes_model(out, form, false)
}

/// The release's form of a directory of the family (glyd/Qwen3.8-Flash-Next-hummingbird's `model/` and a pack of its experts): `qwen4x_codes_random` in the
/// form `precise-v2` (the release's default pack's formats) and a third layer, with an n-gram embedding before its second layer (a Gated DeltaNet one, as the
/// release's) at the release's row of 160 values (its `ple_embed_dim` the hidden width), the checkpoint slim (none of its routed experts: they are the pack's alone, `pack/`) and its n-gram table stored at 4 bits
/// (`tables_at_4_bits`), as the release stores it; its index says so in its metadata, in the release's words.
pub fn qwen4x_release_random(out: &Path) -> Result<()> {
    codes_model(out, codes_form("precise-v2")?, true)?;
    tables_at_4_bits(out, &|n| n.contains(".ngram_embedding."))
}

/// `qwen4x_codes_random`, or with `release` the release's form (`qwen4x_release_random`, but its table's form: written in bf16 here).
fn codes_model(out: &Path, form: &[(Fmt, Fmt)], release: bool) -> Result<()> {
    use crate::cb_random::{write_codes, CodesExpert, Rng};
    let m: Value = serde_json::from_str(include_str!("../tests/fixtures/qwen4x_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let mut c: Value = serde_json::from_str(m["config"].as_str().unwrap_or("{}")).map_err(|e| Error(e.to_string()))?;
    // (the release's form: a third layer, its n-gram block before the second (a Gated DeltaNet one), as the release's `ple_layer_ids` [2])
    let types: &[&str] = if release { &["linear_attention", "linear_attention", "indexed_attention"] } else { &["linear_attention", "indexed_attention"] };
    let (hidden, inter, experts, layers) = (2560usize, 640usize, 8usize, types.len());
    let t = &mut c["text_config"];
    for (k, v) in [
        ("hidden_size", json!(hidden)),
        ("moe_intermediate_size", json!(inter)),
        ("shared_expert_intermediate_size", json!(inter)),
        ("num_experts", json!(experts)),
        ("num_hidden_layers", json!(layers)),
        ("layer_types", json!(types)),
        ("ple_layer_ids", if release { json!([2]) } else { json!([]) }),
    ] {
        t[k] = v;
    }
    // (the n-gram block's convolution states, the tiny model's 3, where it has one)
    match release {
        true => t["ple_embed_dim"] = json!(hidden),
        false => t["number_of_conv_states"] = json!(1),
    }
    let text = c.to_string();
    let d = crate::runtime::describe::describe(&c)?;
    let routed = |n: &str| n.contains(".mlp.experts.");
    let shared = |n: &str| n.contains(".mlp.shared_expert.");
    // (the n-gram hash's int64 tensors as the tiny manifest records them: its vocabulary, seed, base and heads are these)
    let i64s: BTreeMap<&str, &Value> =
        m["tensors"].as_array().into_iter().flatten().filter(|e| e[1] == "I64").filter_map(|e| Some((e[0].as_str()?, e))).collect();
    let rest: Vec<Value> = d
        .shapes
        .iter()
        .filter(|(n, _)| !routed(n) && !shared(n))
        .map(|(n, sh)| i64s.get(n.as_str()).map_or_else(|| json!([n, "BF16", sh]), |e| (*e).clone()))
        .collect();
    let manifest = json!({"config": text, "experts": OFF_GRID, "tensors": rest}).to_string();
    manifest_random(&manifest, out, 0x2026_1125_0000_00cb, false, "Qwen3.8-Flash-Next family at the codebook kernels' widths (all but its experts)")?;
    // (the routed experts: a pack's, and their weights in the model's basis; the shared expert on the int8 grid)
    let mut rng = Rng(0x2026_1125_0000_0cb2);
    let mut pack: Vec<(Vec<i8>, Vec<CodesExpert>)> = Vec::new();
    let mut shard: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for l in 0..layers {
        let signs: Vec<i8> = (0..hidden).map(|_| if rng.sym() < 0.0 { -1 } else { 1 }).collect();
        if form.is_empty() {
            return err("a codes form of no formats");
        }
        let ex: Vec<CodesExpert> = (0..experts).map(|e| CodesExpert::random(hidden, inter, form[e % form.len()], &mut rng)).collect();
        let (mut gu, mut dn) = (Vec::with_capacity(experts * 2 * inter * hidden), Vec::with_capacity(experts * hidden * inter));
        for e in &ex {
            let (g, w) = e.weights(&signs, hidden, inter);
            gu.extend(g);
            dn.extend(w);
        }
        let of = |what: &str| d.shapes.keys().find(|n| n.contains(&format!("layers.{l}.mlp.{what}"))).cloned();
        for (what, v) in [("experts.gate_up_proj", gu), ("experts.down_proj", dn)] {
            let name = of(what).ok_or_else(|| Error(format!("no {what} of layer {l} in the description")))?;
            let shape: Vec<u64> = d.shapes[&name].iter().map(|&x| x as u64).collect();
            if shape.iter().product::<u64>() as usize != v.len() {
                return err(format!("{name}: the description's {shape:?}, {} weights made", v.len()));
            }
            shard.push((name, "F32", shape, le(&v)));
        }
        for what in ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"] {
            let name = of(what).ok_or_else(|| Error(format!("no {what} of layer {l} in the description")))?;
            let sh = d.shapes[&name].clone();
            let (rows, cols) = (sh[0], sh[1]);
            // (each row integers in [-127, 127], one of them +-127, times a power of two near the row's usual size: exact in bf16 and in the block's int8 rows)
            let m = (3f32.sqrt() / (cols as f32).sqrt() / 127.0).log2().round();
            let mut b = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows {
                let mut k: Vec<f32> = (0..cols).map(|_| (rng.sym() * 127.0).round()).collect();
                k[(rng.next() % cols as u64) as usize] = if rng.sym() < 0.0 { -127.0 } else { 127.0 };
                b.extend(k.iter().flat_map(|&q| (((q * m.exp2()).to_bits() >> 16) as u16).to_le_bytes()));
            }
            shard.push((name, "BF16", sh.iter().map(|&x| x as u64).collect(), b));
        }
        pack.push((signs, ex));
    }
    // (the release's checkpoint is slim: its routed experts the pack's alone)
    shard.retain(|x| !(release && routed(&x.0)));
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = shard.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("experts.safetensors"), &[("format", "pt".to_string())], &refs)?;
    let mut map = serde_json::Map::new();
    for n in d.shapes.keys().filter(|n| !(release && routed(n))) {
        map.insert(n.clone(), json!(if routed(n) || shared(n) { "experts.safetensors" } else { "model.safetensors" }));
    }
    let index = match release {
        true => json!({"metadata": {"glyd": "slim: routed experts in the Glyd pack; n-gram table at 4 bits (NF4, a bf16 scale a row)"}, "weight_map": map}),
        false => json!({"weight_map": map}),
    };
    io(std::fs::write(out.join("model.safetensors.index.json"), index.to_string()))?;
    write_codes(&out.join("pack"), hidden, inter, &pack)
}

/// A case's name and whether it asks for its tables read by rows stored at 4 bits: `CASE+q4` (`tables_at_4_bits`, every table its description holds on the
/// host: the n-gram table's shards and the embedding, for the family's cases).
pub fn q4_case(case: &str) -> (&str, bool) {
    case.strip_suffix("+q4").map_or((case, false), |b| (b, true))
}

/// The tables the description of the model in `dir` reads by rows on the host (`tables::host_names`) that `keep` keeps, stored at 4 bits in place of their
/// bf16 rows (`formats::q4_name`, as Glyd's slim checkpoints store the n-gram table): each row its scale (its largest magnitude, rounded to bf16), then each
/// value's nearest NF4 level of the scale's (`formats::nf4_encode`). Every file that holds one is written again, the index's names with it. The tables' bf16
/// rows are then the values their 4-bit rows decode to (`tables_decoded`).
pub fn tables_at_4_bits(dir: &Path, keep: &dyn Fn(&str) -> bool) -> Result<()> {
    let c = crate::runtime::config::ModelConfig::load(dir)?;
    let names: std::collections::BTreeSet<String> = crate::dynamic::tables::host_names(&c).into_iter().filter(|n| keep(n)).collect();
    if names.is_empty() {
        return err(format!("{}: its description holds no table read by rows on the host to store at 4 bits", dir.display()));
    }
    let n = rewrite_tensors(dir, &|name, dtype, shape, b| {
        if !names.contains(name) {
            return Ok(None);
        }
        let cols = shape.get(1).copied().unwrap_or(0) as usize;
        if dtype != "BF16" || shape.len() != 2 || cols % 2 != 0 {
            return err(format!("{name}: {dtype} {shape:?}, where a bf16 table of an even number of columns is stored at 4 bits"));
        }
        let q4 = crate::formats::q4_name(name).ok_or_else(|| Error(format!("{name}: no .weight to name its 4-bit form by")))?;
        let rows: Vec<u8> = b.chunks_exact(cols * 2).flat_map(crate::formats::nf4_encode).collect();
        Ok(Some((q4, "U8".into(), vec![shape[0], 2 + cols as u64 / 2], rows)))
    })?;
    if n != names.len() {
        return err(format!("{}: {n} of the {} tables on the host stored at 4 bits", dir.display(), names.len()));
    }
    Ok(())
}

/// `tables_at_4_bits`' tables back in bf16: each 4-bit table (`X.q4`) of the checkpoint in `dir` stored as `X.weight`, the bf16 rows it decodes to
/// (`formats::nf4_row`); its index's names with it. How many it wrote.
pub fn tables_decoded(dir: &Path) -> Result<usize> {
    rewrite_tensors(dir, &|name, dtype, shape, b| {
        if !name.ends_with(".q4") {
            return Ok(None);
        }
        let cols = (shape.get(1).copied().unwrap_or(2) as usize).saturating_sub(2) * 2;
        let rb = crate::formats::q4_row_bytes(dtype, shape, cols).ok_or_else(|| Error(format!("{name}: {dtype} {shape:?}, not a table at 4 bits")))?;
        let mut out = vec![0u8; b.len() / rb * cols * 2];
        for (q, o) in b.chunks_exact(rb).zip(out.chunks_exact_mut(cols * 2)) {
            crate::formats::nf4_row(q, o);
        }
        Ok(Some((crate::formats::stands_for(name).into_owned(), "BF16".into(), vec![shape[0], cols as u64], out)))
    })
}

/// A tensor's new name, type, shape and bytes, where a rewrite replaces it.
type Rewritten = Option<(String, String, Vec<u64>, Vec<u8>)>;

/// Each safetensors file of the checkpoint in `dir` that holds a tensor `f` replaces (`f(name, dtype, shape, bytes)`), written again with the replacements
/// in their places (its metadata `format: pt`), and the index's names with them; how many were replaced.
fn rewrite_tensors(dir: &Path, f: &dyn Fn(&str, &str, &[u64], &[u8]) -> Result<Rewritten>) -> Result<usize> {
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let mut renamed: BTreeMap<String, String> = BTreeMap::new();
    for file in &ck.files {
        let (mut out, mut changed) = (Vec::new(), false);
        for (name, t) in &file.tensors {
            let b = io(file.read(t))?;
            match f(name, &t.dtype, &t.shape, &b)? {
                Some(x) => {
                    renamed.insert(name.clone(), x.0.clone());
                    out.push(x);
                    changed = true;
                }
                None => out.push((name.clone(), t.dtype.clone(), t.shape.clone(), b)),
            }
        }
        if changed {
            let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = out.iter().map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.clone(), &b[..])).collect();
            crate::pack::write_safetensors(&file.path, &[("format", "pt".to_string())], &refs)?;
        }
    }
    let idx = dir.join("model.safetensors.index.json");
    if idx.exists() && !renamed.is_empty() {
        let mut v: Value = serde_json::from_str(&io(std::fs::read_to_string(&idx))?).map_err(|e| Error(format!("{}: {e}", idx.display())))?;
        if let Some(map) = v.get_mut("weight_map").and_then(Value::as_object_mut) {
            for (old, new) in &renamed {
                if let Some(file) = map.remove(old) {
                    map.insert(new.clone(), file);
                }
            }
        }
        io(std::fs::write(&idx, v.to_string()))?;
    }
    Ok(renamed.len())
}

/// The random case's model on the expert cache (`dynamic::qwen4x::load_cached`): the matrices at the level, the routed experts from the case's pack (`PackMode::Best`,
/// which skips none) in `QWEN4X_CB_PLACES` places a layer, the misses computed by the host.
fn qwen4x_cb_load(dir: &Path, o: &DynOpts) -> Result<Dyn> {
    crate::dynamic::qwen4x::load_cached(dir, o, &qwen4x_cb_caching(dir))
}

/// The expert cache's random case's caching: its pack served as best (none skipped), `QWEN4X_CB_PLACES` places a layer, room for 4 sequences.
fn qwen4x_cb_caching(dir: &Path) -> crate::dynamic::qwen4x::Caching {
    use crate::dynamic::qwen4x::{Caching, PackMode};
    Caching { places: Some(QWEN4X_CB_PLACES), ..Caching::new(&dir.join("pack"), PackMode::Best, 4) }
}

fn qwen4x_cb_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(qwen4x_cb_load(dir, &dyn_opts(level_layout(level)?)))
}

/// Ibis's modes (`PackMode`) and their logits cases: each mode's random model (`qwen4x_mode_random`) through the expert cache as `glyd run
/// qwen3.8-flash-next:MODE` loads it (`qwen4x_mode_engine`), held to the CPU reference of the layer kinds.
pub const MODE_CASES: [(crate::qwen4x::PackMode, &str); 3] =
    [(crate::qwen4x::PackMode::Precise, "qwen4x-precise"), (crate::qwen4x::PackMode::Best, "qwen4x-best"), (crate::qwen4x::PackMode::Fast, "qwen4x-fast")];

/// The level of a mode's always-on matrices (`Form::of_mode`): kestrel for precise and best (six bits), wren for fast (four bits; the attention blocks' own
/// matrices and the LM head at five).
pub fn mode_level(mode: crate::qwen4x::PackMode) -> &'static str {
    crate::levels::name_of(crate::dynamic::qwen4x::Form::of_mode(mode, Path::new("")).layout)
}

/// A mode's random model: `qwen4x_codes_random` in the form of the mode's newest published pack (precise-v2, best-v2, fast: `PackMode::folders`), every matrix
/// of the model's own on the grid of the layout the mode holds it at (`on_layout_grid`: six bits for precise and best; four for fast, five for the attention
/// blocks' own matrices and the LM head), so that the mode's packing of them is exact and the CPU reference, reading the checkpoint's bf16 values, reads the
/// weights the mode multiplies by. The routed experts are the pack's (their weights in the checkpoint, fp32), the shared expert on the int8 grid the codes
/// block holds it on: both exact as `qwen4x_codes_random` makes them.
pub fn qwen4x_mode_random(out: &Path, mode: crate::qwen4x::PackMode) -> Result<()> {
    codes_model(out, codes_form(mode.folders()[0])?, false)?;
    let form = crate::dynamic::qwen4x::Form::of_mode(mode, &out.join("pack"));
    on_layout_grid(out, form.layout, form.hi)?;
    Ok(())
}

/// The codes either side of zero a block layout's run of 32 takes (`glyd_gpu::pack`'s six, five and four bits), or the refusal.
fn layout_codes(l: Layout) -> Result<f32> {
    match l {
        Layout::Int6 => Ok(31.0),
        Layout::Int5 => Ok(15.0),
        Layout::Int4 => Ok(7.0),
        other => err(format!("{other:?}: no grid of a block layout (six, five or four bits)")),
    }
}

/// Every bf16 matrix of the checkpoint in `dir` (two dimensions, columns a multiple of 32) but the shared expert's (the codes block holds it as int8 rows) put
/// on the grid of the layout that holds it: the attention blocks' own matrices and the LM head (`Described::attention_and_head`, what `Placing::hi` takes) of
/// `hi` where given, every other of `layout`. On a layout's grid each run of 32 along a row is its codes (-q to q) times a power of two, the run's largest
/// magnitude q of them: the layout's fit (`glyd_gpu::pack::pack_int6`'s, a scale of amax / q the least squared error, zero) takes that scale and those codes,
/// so the packed matrix decodes to the stored one bit for bit. Each run's codes are its weights over the power of two at or above its largest / q, rounded
/// half to even, the largest made q. How many matrices it wrote.
pub fn on_layout_grid(dir: &Path, layout: Layout, hi: Option<Layout>) -> Result<usize> {
    let q = layout_codes(layout)?;
    let q_hi = hi.map(layout_codes).transpose()?.unwrap_or(q);
    let m = crate::runtime::config::ModelConfig::load(dir)?;
    let hi_names = crate::runtime::describe::describe_dir_of(dir, &m)?.0.attention_and_head();
    rewrite_tensors(dir, &|name, dtype, shape, b| {
        if dtype != "BF16" || shape.len() != 2 || shape[1] % 32 != 0 || name.contains(".shared_expert.") {
            return Ok(None);
        }
        let q = if hi_names.contains(name) { q_hi } else { q };
        let mut out = Vec::with_capacity(b.len());
        for run in b.chunks_exact(64) {
            let w: Vec<f32> = run.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect();
            let peak = (0..32).fold(0, |p, i| if w[i].abs() > w[p].abs() { i } else { p });
            let amax = w[peak].abs();
            if amax == 0.0 {
                out.extend_from_slice(run);
                continue;
            }
            // (the power of two at or above amax / q, from its bits: no function of the system's library, so every computer draws the same model)
            let t = (amax / q).to_bits();
            let s = f32::from_bits(if t & 0x007f_ffff == 0 { t } else { (t & 0x7f80_0000) + 0x0080_0000 });
            for (i, &x) in w.iter().enumerate() {
                // (a code of 0 is +0, as the layout decodes it: not the -0 a small negative weight rounds to)
                let c = if i == peak { q.copysign(x) } else { (x / s).round_ties_even().clamp(-q, q) + 0.0 };
                // (at most 31 times a power of two: exact in bf16)
                out.extend_from_slice(&(((c * s).to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        Ok(Some((name.to_string(), dtype.to_string(), shape.to_vec(), out)))
    })
}

/// A mode's case's engine: the mode's random model as `glyd run qwen3.8-flash-next:MODE` loads the published pack (`Form::of_mode`: its always-on matrices'
/// layout and the second layout of the attention blocks' own and the LM head; the mode's sidecar where its pack has one, which the random pack has not) at the
/// mode's level (`mode_level`), or with every matrix lossless at penguin (the mode's experts alone); through the expert cache in `QWEN4X_CB_PLACES` places a
/// layer with the host computing its misses, as `qwen4x-cb`. None of a call's pairs is left out (`skip_rank` 0, as best serves): the mode's skipping of a
/// missed pair the rows rank last (precise 1, fast 3) is a drop the reference of the kinds does not make, held by its own tests (offload.rs `the_tail_skip`,
/// qwen4x.rs `a_packs_mode_takes_its_sidecar_and_skipping`).
fn qwen4x_mode_engine(dir: &Path, level: &str, mode: crate::qwen4x::PackMode) -> Result<Box<dyn Run>> {
    use crate::dynamic::qwen4x::{load_cached, Caching, Form};
    let pack = dir.join("pack");
    let mut form = Form::of_mode(mode, &pack);
    if level == "penguin" {
        form.hi = None;
    } else if level != mode_level(mode) {
        return err(format!("{level}: the {} mode's case runs at penguin or at its own level, {}", mode.name(), mode_level(mode)));
    }
    let mut k = Caching { places: Some(QWEN4X_CB_PLACES), ..Caching::of_form(&pack, &form, 4) };
    k.offload.skip_rank = 0;
    boxed(load_cached(dir, &dyn_opts(level_layout(level)?), &k))
}

/// `glyd-engine codescheck [FORM..] [--places N] [--tokens N]`: the Moe kind's codes block (src/moe_cb.rs) in each form of a codes pack (`CODES_FORMS`, every one
/// where none is named: each width alone, an expert's two matrices in two formats, the release's packs' mixes), on the family's random model at the codebook
/// kernels' widths in that form (`qwen4x_codes_random`), its pack served with none of its pairs skipped. Its experts resident (as many places as a layer keeps:
/// every expert on the GPU) against the expert cache (`--places` a layer, 3 by default: fewer than a token's 4, so every call misses) with each miss copied into a
/// place, for a prompt of `--tokens` (40 by default: one pass of the per-pair products; the streaming prefill of a longer chunk sums its pairs with atomics) and 6
/// decode steps: every logit the same bits, as everywhere the GPU computes every pair (`BESIDE_KL`'s ruling). Then the cache with the host computing its misses
/// (src/cpu_cb.rs: the pack's arithmetic in another implementation, its own sums' order) against the resident run by the tree's causal rule (`Judge`): each
/// row by the first discrete choice the two runs made apart in its history (the routers' experts, measured by the model's router on each run's own input; the
/// indexer's pools, by their scores): none, the kind's lossless bound (`BESIDE_KL`) and the best token the same where the lead clears `CLEAR_LEAD`; a near
/// tie (below `kindcheck::NEAR`), reported; wider, failed. The GPU's decode of every format is the host's to that bound. An error where a form fails.
pub fn codes_check(a: &crate::args::Args) -> Result<()> {
    let named: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    let forms: Vec<&str> = if named.is_empty() { CODES_FORMS.iter().map(|f| f.0).collect() } else { named };
    let (places, n) = (a.num("places", QWEN4X_CB_PLACES)?, a.num("tokens", 40usize)?);
    let mut failed = Vec::new();
    for name in forms {
        let (ok, line) = codes_form_check(name, places, n)?;
        println!("{line}");
        if !ok {
            failed.push(name);
        }
    }
    if !failed.is_empty() {
        return err(format!("codescheck: {} failed", failed.join(", ")));
    }
    println!("PASS codescheck");
    Ok(())
}

/// The forms of the release's codes packs (glyd/Qwen3.8-Flash-Next-hummingbird: precise-v2, best-v2 and fast, which this engine serves, and the earlier
/// precise, best and fast `pack`, the "cb2" form), as `packcheck --engine` loads each (`codes_form_check`).
pub const RELEASED_CODES: [&str; 6] = ["precise-v2", "best-v2", "fast", "precise", "best", "cb2"];

/// `codes_check`'s comparisons of the form `name` (`places` a layer in the cache, a prompt of `n` tokens): whether it passes, and its line.
pub fn codes_form_check(name: &str, places: usize, n: usize) -> Result<(bool, String)> {
    use crate::dynamic::qwen4x::{load_cached, Caching, PackMode};
    use crate::dynamic::RowRoute;
    use crate::offload::Mode;
    use std::collections::HashMap;
    if n == 0 || n >= crate::moe_cb::STREAM_MIN {
        return err(format!("--tokens {n}: 1 to {} (one pass of the per-pair products)", crate::moe_cb::STREAM_MIN - 1));
    }
    let (prompt, decode) = (token_list(n, 2048, 0), token_list(6, 2048, n));
    let form = codes_form(name)?;
    let dir = std::env::temp_dir().join(format!("glyd-codescheck-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    qwen4x_codes_random(&dir, form)?;
    type Choices = HashMap<(usize, usize), Vec<RowRoute>>;
    // (the pack as best serves it: none of a call's pairs skipped; each run's discrete choices traced by row (`Dyn::trace_row_routes`: the routers' experts,
    // the indexer's pools), and the model's routers for the margins of a choice apart (`Routers`))
    let run = |places: usize, mode: Mode| -> Result<(Vec<Vec<f32>>, Choices, Option<Routers>)> {
        let mut k = Caching { places: Some(places), ..Caching::new(&dir.join("pack"), PackMode::Best, 1) };
        k.offload.mode = mode;
        let mut e = load_cached(&dir, &dyn_opts(None), &k)?;
        e.trace_row_routes(true);
        let rows = (|| -> Result<Vec<Vec<f32>>> {
            e.prefill(&prompt)?;
            let mut rows = vec![e.logits()?];
            for &t in &decode {
                e.step(t)?;
                rows.push(e.logits()?);
            }
            Ok(rows)
        })();
        let seen = e.trace_row_routes(false);
        let routers = if mode == Mode::Cpu { None } else { Some(Routers::load(&dir, &e)?) };
        Ok((rows?, seen, routers))
    };
    // (resident: as many places as a layer keeps, the form's random model's 8)
    let runs = (|| Ok::<_, Error>((run(8, Mode::Copy)?, run(places, Mode::Copy)?, run(places, Mode::Cpu)?)))();
    let _ = std::fs::remove_dir_all(&dir);
    let ((resident, seen_r, routers), (copied, ..), (host, seen_h, _)) = runs?;
    let differ: usize = resident.iter().zip(&copied).map(|(r, c)| row_diff(r, c).0).sum();
    let total: usize = resident.iter().map(Vec::len).sum();
    // (the host's run held to the resident run by the tree's causal rule (`Judge`): each row by the first discrete choice the two runs made apart in its
    // sequence's history up to it, the prompt's last position then each decode step's)
    let hist = |m: &Choices, at: usize| -> Option<Hist> {
        let slot = m.keys().map(|k| k.0).min()?;
        Some((0..=at).map(|p| m.get(&(slot, p)).cloned().unwrap_or_default()).collect())
    };
    let rows: Vec<Judged> = resident
        .iter()
        .zip(&host)
        .enumerate()
        .map(|(i, (r, h))| Judged { alone: r, beside: h, choices: (hist(&seen_r, n - 1 + i), hist(&seen_h, n - 1 + i)) })
        .collect();
    let j = Judge::of(&rows, routers.as_ref())?;
    let ok = differ == 0 && resident.len() == copied.len() && j.ok();
    let fmts: Vec<String> = form.iter().map(|&(u, d)| if u == d { u.name().to_string() } else { format!("{}+{}", u.name(), d.name()) }).collect();
    let notes: String = j.notes.iter().map(|x| format!("\n  {x}")).collect();
    Ok((
        ok,
        format!(
            "{} codes {name} ({}): {} rows; resident against the cache's {places} places, misses copied: {differ} of {total} logits differ; the host's misses against \
             resident: {}; {}{notes}",
            if ok { "PASS" } else { "FAIL" },
            fmts.join(" "),
            resident.len(),
            j.all.words(false),
            j.words()
        ),
    ))
}

/// `qwen4x_s2_random`'s manifest, from the tiny model's.
pub fn qwen4x_s2_manifest() -> Result<String> {
    let mut m: Value = serde_json::from_str(include_str!("../tests/fixtures/qwen4x_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let (hc, idim, ratio) = (2usize, 64usize, 2usize);
    let mut c: Value = serde_json::from_str(m["config"].as_str().unwrap_or("{}")).map_err(|e| Error(e.to_string()))?;
    let t = &mut c["text_config"];
    let (hid, old_hc, old_idim, heads) = (
        t["hidden_size"].as_u64().unwrap_or(0) as usize,
        4usize,
        t["indexer_head_dim"].as_u64().unwrap_or(0) as usize,
        t["indexer_n_heads"].as_u64().unwrap_or(0) as usize,
    );
    t["hc_count"] = hc.into();
    t["indexer_head_dim"] = idim.into();
    t["indexer_compress_ratio"] = ratio.into();
    t["ple_layer_ids"] = serde_json::json!([]);
    t["number_of_conv_states"] = 1.into();
    let tensors = m["tensors"].as_array().cloned().unwrap_or_default();
    let mut kept = Vec::new();
    for mut x in tensors {
        let name = x[0].as_str().unwrap_or("").to_string();
        if name.contains(".ple.") {
            continue;
        }
        let shape: Vec<usize> = x[2].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect()).unwrap_or_default();
        let new: Vec<usize> = if name.contains("hyper_connection") {
            shape
                .iter()
                .map(|&d| {
                    if d == old_hc * hid {
                        hc * hid
                    } else if d == old_hc {
                        hc
                    } else {
                        d
                    }
                })
                .collect()
        } else if name.contains("indexer.index_qk_proj") {
            vec![(heads + 1) * idim, shape[1]]
        } else if name.contains("indexer.q_layernorm") || name.contains("indexer.k_layernorm") {
            vec![idim]
        } else {
            shape.clone()
        };
        let _ = old_idim;
        x[2] = serde_json::json!(new);
        kept.push(x);
    }
    m["tensors"] = Value::Array(kept);
    m["config"] = Value::String(c.to_string());
    // (its experts not on the six-bit grid: a lossy level's codes under the lossless level's name then move its logits and its experts' bits)
    m["experts"] = OFF_GRID.into();
    // (its Gated DeltaNet's dt_bias about N(-4.6, 1), as the family initializes it (dt log-uniform from 0.001 to 0.1, its inverse softplus -6.9 to -2.3), not
    // N(0, 1): there the state forgot a token in about a step, and a last place of q or k moved a step's row past the kind's bound (`ref_tests::qwen4x_s2_deltanet_floor`))
    m["dt_bias"] = (-4.6).into();
    Ok(m.to_string())
}

/// A manifest's `experts` where `manifest_random` draws its experts as its other matrices, not on the six-bit grid.
const OFF_GRID: &str = "off the six-bit grid";

/// The family's random model with its draft head (`kinds::MtpInput::Streams`): the `qwen4x` case's tiny model, each of its tensors drawn as that case draws
/// it (the same seed, the same tensors first), and one MTP layer (an indexed attention and its experts, on the six-bit grid as the model's, in gated
/// residuals), the head's front (its two norms and two products) and its own final mixer, every tensor of the head at the shape its description says,
/// drawn after the model's by the same rules.
pub fn qwen4x_mtp_manifest() -> Result<String> {
    with_head(include_str!("../tests/fixtures/qwen4x_tiny_manifest.json"), |c| c["text_config"]["mtp_num_hidden_layers"] = 1.into())
}

/// The manifest `manifest` with the draft head its config counts once `counted` has written it there: the head's tensors after the model's, each at the shape the
/// description says.
fn with_head(manifest: &str, counted: fn(&mut Value)) -> Result<String> {
    let mut m: Value = serde_json::from_str(manifest).map_err(|e| Error(e.to_string()))?;
    let mut c: Value = serde_json::from_str(m["config"].as_str().unwrap_or("{}")).map_err(|e| Error(e.to_string()))?;
    counted(&mut c);
    let head: Vec<Value> = head_shapes(&crate::runtime::describe::describe(&c)?)?.into_iter().map(|(n, s)| json!([n, "BF16", s])).collect();
    m["tensors"].as_array_mut().ok_or_else(|| Error("manifest".into()))?.extend(head);
    m["config"] = Value::String(c.to_string());
    Ok(m.to_string())
}

/// The tensors of the first draft head `d` describes, by name, each with the shape the description says.
pub fn head_shapes(d: &crate::runtime::describe::Described) -> Result<Vec<(String, Vec<usize>)>> {
    let (blocks, own) = d.mtp.first().ok_or_else(|| Error("the description names no draft head".into()))?;
    let mut names: Vec<String> = blocks.iter().flatten().chain(own).flat_map(|(_, s)| s.names()).collect();
    names.sort();
    names.into_iter().map(|n| d.shapes.get(&n).map(|s| (n.clone(), s.clone())).ok_or_else(|| Error(format!("the description has no shape for {n}")))).collect()
}

/// `qwen4x_mtp_manifest`'s model at random: the `qwen4x` case's seed, so its model's weights are that case's to the bit.
pub fn qwen4x_mtp_random(out: &Path) -> Result<()> {
    manifest_random(&qwen4x_mtp_manifest()?, out, 0x2026_1120_0000_0005, false, "Qwen3.8-Flash-Next of the tiny shape with its draft head")
}

/// The CPU reference of the kinds on the model in `dir` over `tokens` (one sequence from position 0): each position's state a draft head of the description
/// reads there (`kinds::MtpInput`): the residual streams after the last block (before the head's collapse), or the final normed hidden state (a joined
/// head's, DeepSeek-V3's form).
pub fn ref_streams(dir: &Path, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut m = ref_model(dir)?;
    let joined = m.desc.mtp.first().is_some_and(|h| h.input == crate::runtime::kinds::MtpInput::Joined);
    let mut last = Vec::new();
    m.forward_seen(tokens, 0, &mut |x| last = x.to_vec())?;
    let w = last.len() / tokens.len().max(1);
    last.chunks(w.max(1)).map(|r| if joined { m.final_h(r, None) } else { Ok(r.to_vec()) }).collect()
}

/// A draft head's row as a check gives it to the CPU reference: its position, the token it reads, the state it continues (the model's last streams [n
/// hidden], or its final normed hidden state: `ref_streams`), and where the row's experts and its indexer's picks are taken in the place of its own (an
/// engine's, `held on its choices`).
#[derive(Clone, Debug)]
pub struct HeadRow {
    pub pos: u32,
    pub token: u32,
    pub streams: Vec<f32>,
    pub take: Option<Vec<usize>>,
    pub picks: Option<Vec<usize>>,
}

/// What `ref_head` gives for each row: its logits by the model's head, its state after the head (the next draft's), its experts as the head's router chose
/// them and as it took them (`ffn::Routed::own`, `ids`), and its indexers' own picks and the ones it took (empty where it has none).
pub struct HeadRef {
    pub logits: Vec<Vec<f32>>,
    pub states: Vec<Vec<f32>>,
    pub routes: Vec<(Vec<usize>, Vec<usize>)>,
    pub picks: Vec<(Vec<usize>, Vec<usize>)>,
}

/// The draft head of the model in `dir` (its description's first, as `edit` leaves it) on the CPU reference of the kinds over `rows` in order (one
/// sequence: a row at a position the head has run before takes its place, `RefMtp::step_streams` or `RefMtp::step` by the head's form).
pub fn ref_head(dir: &Path, rows: &[HeadRow], edit: fn(&mut crate::runtime::describe::Described)) -> Result<HeadRef> {
    ref_head_at(dir, rows, edit, &Default::default())
}

/// The bf16 values `v` [rows, cols] as a level's `layout` holds them: packed and decoded on the CPU, by the packer's and the library's own functions.
#[cfg(feature = "dev")]
fn as_held(v: &[f32], rows: usize, cols: usize, layout: Layout) -> Option<Vec<f32>> {
    use glyd_gpu::pack::{pack_int4, pack_int5, pack_int6, pack_rows, transpose, unpack_int4, unpack_int5, unpack_int6, unpack_rows};
    let w: Vec<u16> = v.iter().map(|&x| crate::weights::bf16_bits(x)).collect();
    let mut out = vec![0u16; w.len()];
    let ok = match layout {
        Layout::Int6 => unpack_int6(&pack_int6(&w, rows, cols)?, &mut out),
        Layout::Int5 => unpack_int5(&pack_int5(&w, rows, cols)?, &mut out),
        Layout::Int4 => unpack_int4(&pack_int4(&w, rows, cols)?, &mut out),
        // (a row layout holds the weight's transpose)
        l => {
            let ok = unpack_rows(&pack_rows(l.row_bits()?, &transpose(&w, rows, cols), cols, rows)?, &mut out);
            out = transpose(&out, cols, rows);
            ok
        }
    };
    ok.then(|| out.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect())
}

/// `ref_head` of the model as a lossy level holds it: each matrix `held` names with the values its layout there keeps (`pack::packed_layouts`), so that what is
/// left between it and the engine is the arithmetic alone, as at penguin.
pub fn ref_head_at(
    dir: &Path,
    rows: &[HeadRow],
    edit: fn(&mut crate::runtime::describe::Described),
    held: &std::collections::BTreeMap<String, Layout>,
) -> Result<HeadRef> {
    use crate::runtime::kinds::{Body, Ffn, Mixer, MtpInput};
    use crate::runtime::reference::{mla::LatentCache, model::described_source, mtp::RefMtp, SeqState};
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(dir.join("config.json")))?).map_err(|e| Error(format!("config.json: {e}")))?;
    let mut desc = described_from(&cfg, dir)?;
    edit(&mut desc);
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let read = described_source(&ck, &desc);
    #[cfg(feature = "dev")]
    let read = |n: &str| match (read(n)?, held.get(n)) {
        ((shape, v), Some(&l)) => as_held(&v, shape[0], *shape.get(1)?, l).map(|v| (shape, v)),
        (as_is, None) => Some(as_is),
    };
    #[cfg(not(feature = "dev"))]
    let _ = held;
    let src = read;
    let m = crate::runtime::reference::model::RefModel::load(&desc, &src)?;
    let mut h = RefMtp::load(&desc, 0, &src)?;
    let moe: Vec<usize> = (0..h.blocks.len()).filter(|&b| matches!(h.blocks[b].block.body, Body::Ffn(Ffn::Moe(_)))).collect();
    for &b in &moe {
        h.blocks[b].routed = Some(Vec::new());
    }
    // (its latent attentions with an indexer of their own: each row's picks recorded, and taken where the row gives them)
    let idx: Vec<usize> = (0..h.blocks.len())
        .filter(|&b| matches!(&h.blocks[b].block.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.as_ref().is_some_and(|i| !i.shared)))
        .collect();
    let mut out = HeadRef { logits: Vec::new(), states: Vec::new(), routes: Vec::new(), picks: Vec::new() };
    for r in rows {
        for &b in &moe {
            h.blocks[b].take = r.take.clone().into_iter().collect();
        }
        for &b in &idx {
            if let SeqState::Mla(c) = h.blocks[b].seqs.entry(0).or_insert_with(|| SeqState::Mla(LatentCache::default())) {
                c.take = r.picks.clone().into_iter().collect();
                c.picked.get_or_insert_with(Vec::new);
            }
        }
        let e = ((r.token as usize) < m.desc.vocab)
            .then(|| m.embed_row(r.token as usize))
            .ok_or_else(|| Error(format!("token {} past the vocabulary", r.token)))?;
        let (x, y) = match h.head.input {
            MtpInput::Streams => h.step_streams(0, r.pos, r.token, &e, &r.streams)?,
            MtpInput::Joined => {
                let y = h.step(0, r.pos, r.token, &e, &r.streams)?;
                (y.clone(), y)
            }
        };
        out.logits.push(m.logits_of(&y)?);
        out.states.push(x);
        let c = moe.first().and_then(|&b| h.blocks[b].routed.as_mut().and_then(Vec::pop));
        out.routes.push(c.map_or((Vec::new(), Vec::new()), |c| (c.own, c.ids)));
        let pk = idx.first().and_then(|&b| match h.blocks[b].seqs.get_mut(&0) {
            Some(SeqState::Mla(c)) => c.picked.as_mut().and_then(Vec::pop),
            _ => None,
        });
        out.picks.push(pk.map_or((Vec::new(), Vec::new()), |p| (p.own, p.picks)));
    }
    Ok(out)
}

/// The DSpark drafter of the model in `dir` (its description's first draft head) on the CPU reference of the kinds (`RefDSpark::load`), and the model's
/// embedding and LM head (f32 [vocab, hidden]) its block reads.
pub fn ref_dspark(dir: &Path) -> Result<(Vec<f32>, Vec<f32>, crate::runtime::reference::mtp::RefDSpark)> {
    use crate::runtime::reference::{model::described_source, mtp::RefDSpark};
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(dir.join("config.json")))?).map_err(|e| Error(format!("config.json: {e}")))?;
    let desc = described_from(&cfg, dir)?;
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let src = described_source(&ck, &desc);
    let t = |n: &str| src(n).map(|x| x.1).ok_or_else(|| Error(format!("the checkpoint has no tensor {n}")));
    let (embed, head) = (t(&desc.embed)?, t(desc.head.as_deref().unwrap_or(&desc.embed))?);
    Ok((embed, head, RefDSpark::load(&desc, &src)?))
}

/// The CPU reference of the kinds on the model in `dir` over `tokens` (one sequence from position 0): each position's taps for its DSpark drafter
/// (`kinds::DSpark::targets`), the mean of the streams each target layer's attention reads (after an n-gram block before it), or of the streams the
/// layer leaves where the drafter reads its targets after them (`DSpark::after`: the next layer's input, the model's last streams after the last
/// layer), the targets' side by side.
pub fn ref_taps(dir: &Path, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut m = ref_model(dir)?;
    let ds = m.desc.mtp.first().and_then(|h| h.dspark.clone()).ok_or_else(|| Error("the description has no DSpark drafter".into()))?;
    // (the block of each target layer's attention: a layer's mixer the l-th of the blocks')
    let mixers: Vec<usize> =
        m.desc.blocks.iter().enumerate().filter(|(_, b)| matches!(b.body, crate::runtime::kinds::Body::Mixer(_))).map(|(i, _)| i).collect();
    let blocks = m.desc.blocks.len();
    let at: Vec<usize> = ds
        .targets
        .iter()
        .map(|&t| match (mixers.get(t), ds.after) {
            (Some(&a), false) => Ok(a),
            (Some(_), true) => Ok(mixers.get(t + 1).copied().unwrap_or(blocks)),
            (None, _) => err(format!("target layer {t} of {}", mixers.len())),
        })
        .collect::<Result<_>>()?;
    let (n, d) = (m.desc.embed.streams.max(1), m.desc.hidden);
    let mut out = vec![vec![0f32; at.len() * d]; tokens.len()];
    let mut b = 0usize;
    m.forward_seen(tokens, 0, &mut |x| {
        for (k, _) in at.iter().enumerate().filter(|(_, &a)| a == b) {
            for (t, xt) in x.chunks(n * d).enumerate() {
                for c in 0..d {
                    out[t][k * d + c] = (0..n).map(|s| xt[s * d + c]).sum::<f32>() / n as f32;
                }
            }
        }
        b += 1;
    })?;
    Ok(out)
}

/// The `deepseek-v4` case's random model with its DSpark drafter (`dsv4_ref::random_dspark`: the case's model to the bit, two draft layers, a block of 8).
pub fn deepseek_v4_dspark_random(out: &Path) -> Result<()> {
    crate::dsv4_ref::random_dspark(out)
}

/// The plain dense kind's small model (a pre-norm decoder of one attention and one gated SiLU MLP a layer: 4 layers, 16 query and 8 key-value heads of 128 with normed
/// queries and keys, a vocabulary of 4096): the kind's case, no release's.
pub fn dense_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/dense_tiny_manifest.json"), out, 0x2026_1120_0000_0006, true, "plain dense model")
}

/// Domyn Edge's small model (the plain dense kind with a norm after each block as well as before it, queries normed with no weight and keys with one: four
/// layers, the first and last over the whole context with heads of 256 and no positions, the two between windowed to 9 positions with heads of 64 and rotary
/// positions; 8 query and 4 key-value heads, a vocabulary of 4096): the family's case, no release's.
pub fn domynedge_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/domynedge_tiny_manifest.json"), out, 0x2026_1127_0000_0041, true, "Domyn Edge model")
}

/// Granite Swash's small model, dense (the plain dense kind with Granite's multipliers: the embedding times 12, each block's output times 0.28 before it is
/// added, the scores times 1/128, the logits over 10; a sink a head on every layer; four layers, the two in the middle windowed to 8 positions; 4 query and 2
/// key-value heads of 128, a vocabulary of 4096): the family's case, no release's.
pub fn granite_swa_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_swa_tiny_manifest.json"), out, 0x2026_1127_0000_0042, true, "Granite Swash model")
}

/// Granite Swash's small model with experts (`granitemoe_swa`: the dense case's attention and multipliers, the embedding times 12, each block's output
/// times 0.26 before it is added, the scores times 1/128, the logits over 5, a sink a head, the two middle layers windowed to 8 positions; in each layer's
/// feed-forward 8 experts of 128 stacked as stored, the router's best 2 weighed by the softmax over them alone, beside a shared MLP of 256 added in full
/// whose gate's and up's rows are one matrix; 4 query and 2 key-value heads of 128, 512 wide, the head the embedding, a vocabulary of 4096): the family's
/// case, no release's, its tensors at the release's names.
pub fn granite_moe_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_moe_tiny_manifest.json"), out, 0x2026_1201_0000_0632, true, "Granite Swash model with experts")
}

/// Granite's small model, dense (`granite`: Llama's layers with Granite's multipliers, the embedding times 12, each block's output times 0.22 before it is
/// added, the scores times 1/128, the logits over 16; four layers 512 wide over the whole context, 4 query and 2 key-value heads of 128, the rotary at base
/// 1e7, a gated SiLU MLP 1024 wide, the head its own, drawn 16 times wider than a matrix's draw so that the logits over 16 have clear leads, a vocabulary of
/// 4096): the family's case, no release's.
pub fn granite_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_tiny_manifest.json"), out, GRANITE_SEED, true, "Granite model")
}

/// The seed of `granite_random`'s draw.
pub const GRANITE_SEED: u64 = 0x2026_1201_0000_0724;

/// Granite Speech's small model, its text model alone (`granite_random`'s layout with the yarn rotary, factor 4 over 2,048 positions at base 1e4, the
/// logits over 8, the head drawn 8 times wider) under the release's names (`language_model.model.`, `language_model.lm_head`). Its config is the release's with a small speech
/// encoder's and projector's keys, whose tensors it has none of (a save holds only what the description reads). The family's case, no release's.
pub fn granite_speech_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_speech_tiny_manifest.json"), out, GRANITE_SPEECH_SEED, true, "Granite Speech model")
}

/// The seed of `granite_speech_random`'s draw.
pub const GRANITE_SPEECH_SEED: u64 = 0x2026_1201_0000_0725;

/// Granite Docling's small model, its text model alone (`granite_random`'s layout with each block's output times 0.263 and the logits over 4, the head the
/// embedding) under the release's names (`model.text_model.`). Its config is the release's with no vision encoder or router (`docling_vl_random` has
/// them) and three draft layers counted, whose tensors it has none of. The family's case, no release's.
pub fn granite_docling_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_docling_tiny_manifest.json"), out, GRANITE_DOCLING_SEED, true, "Granite Docling model")
}

/// The seed of `granite_docling_random`'s draw.
pub const GRANITE_DOCLING_SEED: u64 = 0x2026_1201_0000_0726;

/// Granite Vision's small model: its text model (`granite_random`'s layout with the logits over 10 and the head the embedding, drawn 2.5 times wider
/// so that the logits over 10 are Granite Docling's in size) under the release's names (`model.language_model.`), and after its tensors, which are
/// the ones they were, a small tower of the release's kind: tiles of 64 pixels in patches of 16, four plain layers 128 wide, and four window
/// projectors of one query a window of 2 x 2, two of the mean and two of a corner, one for each layer of the text model (widths the executor's
/// products take). Its config is the release's with those sizes. The family's case, no release's: its logits case is of text.
pub fn granite_vision_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/granite_vision_tiny_manifest.json"), out, GRANITE_VISION_SEED, true, "Granite Vision model")
}

/// The seed of `granite_vision_random`'s draw.
pub const GRANITE_VISION_SEED: u64 = 0x2026_1201_0000_0727;

/// Mellum 2's small model (Qwen3-style attention, queries and keys normed with a weight; four layers, two windowed to 8 positions with the plain rotary and two
/// over the whole context with a yarn rotary; three of them a mixture of 8 experts, the best 2 of the router's softmax divided by their sum, and one a gated
/// MLP; 4 query and 2 key-value heads of 128, a head of its own, a vocabulary of 4096): the family's case, no release's.
pub fn mellum_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/mellum_tiny_manifest.json"), out, 0x2026_1127_0000_0043, true, "Mellum model")
}

/// The plain dense kind's small model (`dense_random`, its weights to the bit) with its config's type names taken out (`runtime::generic::nameless`): no
/// builder takes it, and its description is read from its files, which describe as the `llama` builder's does (`generic`'s
/// `the_generic_reading_against_every_written_builder`).
pub fn dense_generic_random(out: &Path) -> Result<()> {
    dense_random(out)?;
    nameless_in(out)
}

/// Mellum 2's small model (`mellum_random`, its weights to the bit) with its config's type names taken out: read from its files, as `dense_generic_random`.
pub fn mellum_generic_random(out: &Path) -> Result<()> {
    mellum_random(out)?;
    nameless_in(out)
}

/// The config.json in `dir` with its type's names taken out (`runtime::generic::nameless`).
fn nameless_in(dir: &Path) -> Result<()> {
    let p = dir.join("config.json");
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(&p))?).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let text = serde_json::to_string_pretty(&crate::runtime::generic::nameless(&cfg)).map_err(|e| Error(e.to_string()))?;
    io(std::fs::write(&p, text))
}

/// LFM's small model (six layers, each a mixer then the gated MLP between two norms: four of the gated short convolution of 7 taps, one of attention over
/// the whole context with half the head's pairs turned, one of attention windowed to 9 positions with the plain rotary; the attentions' queries and keys
/// normed with a weight and each head's output gated by one value; 4 query and 2 key-value heads of 128, 512 wide, the head the embedding, a vocabulary of
/// 4096): the family's case, no release's. Its embedding, which is its head, is drawn at half a head's width (the manifest's `head`): at a whole one the
/// case's noise floor was past a tenth of its bound (KL mean 1.44e-5 against 1.0e-5, `every_case_held_to_a_reference_is_well_conditioned`), a gated
/// convolution's products carrying a rounding further than a dense layer's.
pub fn lfm3_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/lfm3_tiny_manifest.json"), out, 0x2026_1127_0000_0051, true, "LFM model")
}

/// LFM3-VL's small model: `lfm3_random`'s layers (six layers 512 wide, gated short convolutions beside a full and a sliding attention, each part
/// between two norms, the head the embedding) under the wrapper's names (`names::LFM_VL`: `model.language_model.`), and a small vision tower of the
/// release's kind after them (four layers 128 wide, three gated convolutions and an attention of 2 heads to 1, patches of 16 x 16 pixels two frames
/// deep, a projector of 256 neurons into the text's 512: widths the executor's products take), drawn after the text model's tensors, which are the
/// ones they were. Its config is the release's wrapper's. The family's case, no release's: its logits case is of text.
pub fn lfm3_vl_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/lfm3_vl_tiny_manifest.json"), out, LFM3_VL_SEED, true, "LFM3-VL model")
}

/// The seed of `lfm3_vl_random`'s draw.
pub const LFM3_VL_SEED: u64 = 0x2026_1203_0000_0041;

/// Cosmos3-Edge's small model, its text model alone (four layers 512 wide, each an attention over the whole context then the MLP of two products and no gate,
/// relu(x)^2 between them, 1536 wide; 4 query and 2 key-value heads of 128 with no q or k norm, the rotary M-RoPE of sections 24, 20 and 20 at base 1e8,
/// which a text's tokens turn by as the plain rotary; the head its own matrix, a vocabulary of 4096), in the release's layout: its one shard in the folder
/// `transformer/` and the root index naming it, under the release's names (`names::COSMOS`). Its config is the release's wrapper with a vision tower's
/// keys (a small one's), whose tensors it has none of: the description leaves the tower, and the model reads no images (`cosmos_vl_random` has one that
/// does). The family's case, no release's.
pub fn cosmos_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/cosmos3_edge_tiny_manifest.json"), out, COSMOS_SEED, true, "Cosmos3-Edge model")
}

/// The seed of `cosmos_random`'s draw.
pub const COSMOS_SEED: u64 = 0x2026_1129_0000_0071;

/// Cosmos3-Nano's small model, its text model alone (four layers 512 wide, Qwen3-VL's: 4 query and 2 key-value heads of 128 with their queries and keys
/// normed a head, the rotary M-RoPE of sections 24, 20 and 20 at base 5e6, which a text's tokens turn by as the plain rotary; the gated SiLU MLP of
/// 1536; the head its own matrix, a vocabulary of 4096), in the release's layout: its one shard in the folder `transformer/` and the root index naming
/// it, under the release's names (`names::COSMOS_NANO`: the attention's products and norms as diffusers names them). Its config is the release's
/// wrapper with a vision tower's keys (a small one's), whose tensors it has none of: the description leaves the tower, and the model reads no images.
/// The family's case, no release's.
pub fn cosmos_nano_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/cosmos3_nano_tiny_manifest.json"), out, COSMOS_NANO_SEED, true, "Cosmos3-Nano model")
}

/// The seed of `cosmos_nano_random`'s draw.
pub const COSMOS_NANO_SEED: u64 = 0x2026_1203_0000_0073;

/// Muse Glimmer's small model (four layers 512 wide, each part between two norms times (1 + their weight), the norms after a part at an eps of 1e-8 and the
/// others at 1e-5; the embedding normed with no weight; 4 query and 2 key-value heads of 128, the queries and keys normed with no weight, the queries times
/// 3.87 on top of 1/sqrt(128), each channel of the attention's output gated by its own product; the first three layers windowed to 8 positions with the
/// plain rotary, the last over the whole context with no positions; the gated MLP; the final norm times its weight; the logits times 0.707, then soft-capped
/// at 2 (the release's 20 does not bend a small model's logits); a head of its own, a vocabulary of 4096): the family's case, no release's. Its head is
/// drawn at half a head's width (the manifest's `head`): at a whole one the case's noise floor was past a tenth of its bound (KL mean 1.37e-5 against
/// 1.0e-5, `every_case_held_to_a_reference_is_well_conditioned`), four norms a layer each rounding its output. After its text model's tensors, which are
/// the ones they were, a small vision tower of the release's kind (Muse Spark's random tower's shape: patches of 14 pixels two frames deep in blocks of 2 x
/// 2, a table of 4 x 4 places, three layers 384 wide of 4 heads of 96 and an MLP of 512, over windows of 4 x 4 patches, the image, and windows again; the
/// adapter of 256 into the text's 512), its rotary's type `default` as the release's config says it, its image token 4092.
pub fn muse_glimmer_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/glimmer_tiny_manifest.json"), out, 0x2026_1129_0000_0071, true, "Muse Glimmer model")
}

/// Flint's small model (four layers 512 wide, a vocabulary of 4096, a head of its own; 4 query and 2 key-value heads of 128, the queries and keys normed with
/// a weight, a sink a head on every layer: the first and last layers over the whole context with no positions, the middle two windowed to 8 positions with
/// the plain rotary; the first layer's feed-forward the gated MLP of 1024, the others' 8 experts of 128 by the router's sigmoid scores with no choice bias,
/// the best 2 divided by their sum, beside a shared expert of 256 added in full): the family's case, no release's. Its seed is `FLINT_SEED`.
pub fn flint_random(out: &Path) -> Result<()> {
    flint_draw(out, FLINT_SEED)
}

/// The seed of `flint_random`'s draw.
pub const FLINT_SEED: u64 = 0x2026_1129_0000_0106;

/// `flint_random` drawn from `seed` (not 0).
pub fn flint_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/flint_tiny_manifest.json"), out, seed, true, "Flint model")
}

/// Command A+'s small model, Cohere2 MoE's layout (four layers 512 wide, each a parallel block: one RMS norm, the attention and the feed-forward on its
/// output, both added; 4 query and 2 key-value heads of 128, no biases, the rotary's pairs interleaved at base 50,000; the first layer full and turned (the
/// dense prefix's), the middle two windowed to 9 positions with their own and turned, the last full with no positions; the first feed-forward the gated MLP
/// of 1024, the others 8 experts of 128 weighed by the softmax over the best 2 logits alone, beside a shared expert of 128 averaged with them; the head the
/// embedding, its logits times 0.5; a vocabulary of 4096). The release's router (sigmoid scores, no shared expert) is a form other cases hold; this one holds
/// the family's other two, the class's defaults. The family's case, no release's. Its seed is `COHERE2_MOE_SEED`.
pub fn cohere2_moe_random(out: &Path) -> Result<()> {
    cohere2_moe_draw(out, COHERE2_MOE_SEED)
}

/// The seed of `cohere2_moe_random`'s draw.
pub const COHERE2_MOE_SEED: u64 = 0x2026_1129_0000_0227;

/// `cohere2_moe_random` drawn from `seed` (not 0).
pub fn cohere2_moe_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/cohere2_moe_tiny_manifest.json"), out, seed, true, "Cohere2 MoE model")
}

/// North's small model: its text model (four layers 512 wide, each a parallel block: one LayerNorm with no bias, the attention and the gated MLP of
/// 1024 on its output, both added; 4 query and 2 key-value heads of 128, no biases; the first three layers windowed to 8 positions with their own and turned
/// by M-RoPE of sections 24, 20 and 20 at base 50,000, which a text's tokens turn by as the plain rotary, pairs (i, i + 64); the last full with no positions;
/// the head the embedding, its logits times 0.25; a vocabulary of 4096), and after its tensors, which are the ones they were, a small vision tower of the
/// release's kind (the Qwen-VL tower: patches of 16 x 16 pixels two frames deep, a table of 8 x 8 places, three blocks 128 wide of 2 heads and an MLP of
/// 256, the merger into the text's 512, and two deepstack mergers after the first two blocks, whose rows are added after the text's layers 0 and 1:
/// widths the executor's products take). Its config is the release's wrapper with those sizes. The family's case, no release's: its logits case is of
/// text.
pub fn north_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/north_tiny_manifest.json"), out, NORTH_SEED, true, "North model")
}

/// The seed of `north_random`'s draw.
pub const NORTH_SEED: u64 = 0x2026_1129_0000_0300;

/// Apertus 1.5's small model, in its wrapper (four layers 512 wide, an embedding of 4608 rows and a head of the first 4096, its own; 4 query and 2
/// key-value heads of 128, the queries and keys normed with a weight, the release's llama3 rotary; the MLP up, xIELU, down, its four numbers each layer's
/// own): the family's case, no release's. Its tokenizers' configs are the wrapper's, their tensors none.
pub fn apertus_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/apertus_tiny_manifest.json"), out, 0x2026_1130_0000_0200, true, "Apertus 1.5 model")
}

/// Ricursive's small model (four layers 512 wide, each an attention and a gated MLP of 1024 between two norms; 8 query heads over 2 of 128, twice the
/// hidden width, the queries and keys normed with a weight, an output gate of a value a channel and a value residual; the first and third layers windowed
/// to 8 positions with the plain rotary, the second and fourth over the whole context with no positions; the MLP's gate and up held to 1.5, which its
/// values pass; the embedding times 5.657 as bf16 holds it; a head of its own, a vocabulary of 4096): the family's case, no release's.
pub fn ricursive_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/ricursive_tiny_manifest.json"), out, 0x2026_1130_0000_0300, true, "Ricursive model")
}

/// Nanbeige's small model (three layers 512 wide run twice over the same weights, the residual through the final norm between the passes: looped depth,
/// `kinds::Looped`; each layer a Llama one, 8 query heads over 2 of 128, twice the hidden width, the plain rotary of the release's base, a gated SiLU MLP
/// of 1024; a head of its own, a vocabulary of 4096): the family's case, no release's.
pub fn nanbeige_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/nanbeige_tiny_manifest.json"), out, 0x2026_1130_0000_0552, true, "Nanbeige model")
}

/// Ergo's small model (four layers 256 wide, a vocabulary of 4096, a head of its own drawn at half a head's width; 4 query and 2 key-value heads of 64 cut
/// from one stored `wqkv`, the queries and keys normed with a weight; layers 0 and 2 windowed to 8 positions with the rotary of 1e6 in interleaved pairs,
/// layers 1 and 3 over the whole context with no positions; each part between two norms and added by its gate a channel with no floor; the first layer's
/// MLP of 512 with no gate, relu(x)^2; the others' 8 experts of 128, the same MLP, 2 a token by sigmoid scores and a choice bias, times 2 sqrt(2), each
/// expert's output normed by its own weight, beside a shared expert of 256 normed so): the family's case, no release's, its tensors at the release's
/// names and types (its norms, gates, choice biases and embedding fp32; the router, the shared expert and each expert's matrices stored [in, out]).
pub fn ergo_random(out: &Path) -> Result<()> {
    ergo_draw(out, ERGO_SEED)
}

/// The seed of `ergo_random`'s draw.
pub const ERGO_SEED: u64 = 0x2026_1201_0000_0e60;

/// The model of the directory `dir` rewritten in a GGUF converter's merged form (`gguf_arch::Row::merged`): its config with `key` true (the key the
/// reading of such a file writes), and its tensors as `merge` makes them of the release's (each name's dtype, shape and values; a name it does not give
/// is left out).
#[allow(clippy::type_complexity)]
fn merged_form(
    dir: &Path,
    key: &str,
    merge: &dyn Fn(&BTreeMap<String, (String, Vec<u64>, Vec<f32>)>) -> Vec<(String, &'static str, Vec<u64>, Vec<f32>)>,
) -> Result<()> {
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let mut all = BTreeMap::new();
    for n in ck.names().map(str::to_string).collect::<Vec<_>>() {
        let (_, t) = ck.get(&n).ok_or_else(|| Error(format!("{n}: not in the model")))?;
        let (dtype, shape) = (t.dtype.clone(), t.shape.clone());
        let (_, v) = crate::formats::tensor(&ck, &n).ok_or_else(|| Error(format!("{n}: not read")))?;
        all.insert(n, (dtype, shape, v));
    }
    drop(ck);
    let bf = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    };
    let made: Vec<(String, &str, Vec<u64>, Vec<u8>)> = merge(&all)
        .into_iter()
        .map(|(n, d, s, v)| {
            let b = if d == "F32" { v.iter().flat_map(|x| x.to_le_bytes()).collect() } else { v.iter().flat_map(|x| bf(*x).to_le_bytes()).collect() };
            (n, d, s, b)
        })
        .collect();
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = made.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.as_slice())).collect();
    crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    let p = dir.join("config.json");
    let mut c: Value = serde_json::from_str(&io(std::fs::read_to_string(&p))?).map_err(|e| Error(e.to_string()))?;
    c[key] = Value::Bool(true);
    io(std::fs::write(&p, serde_json::to_string_pretty(&c).map_err(|e| Error(e.to_string()))?))?;
    Ok(())
}

/// A tensor of `merged_form`'s as the release has it.
#[allow(clippy::type_complexity)]
fn kept(n: &str, t: &(String, Vec<u64>, Vec<f32>)) -> (String, &'static str, Vec<u64>, Vec<f32>) {
    (n.to_string(), if t.0 == "F32" { "F32" } else { "BF16" }, t.1.clone(), t.2.clone())
}

/// Ergo's small model (`ergo_random`'s) as its GGUF files hold it (`gguf_arch`'s `ergo` row): each residual gate folded into the norm after its block by
/// the converter's arithmetic (`gguf_arch::fold_ergo_gate`: that norm's weight times sigmoid(s), the residual's factor sqrt(1 - sigmoid(s)^2), each
/// f32), the file's form the description runs (`GateP::merged`).
pub fn ergo_gguf_random(out: &Path) -> Result<()> {
    ergo_random(out)?;
    merged_form(out, "residual_gates_folded", &|all| {
        let mut v = Vec::new();
        for (n, t) in all {
            if let Some(p) = n.strip_suffix("_residual.scale") {
                let Some(w) = all.get(&format!("{p}_norm.weight")) else { continue };
                let (folded, factor) = crate::gguf_arch::fold_ergo_gate(&t.2, &w.2);
                v.push((format!("{p}_residual.factor"), "F32", t.1.clone(), factor));
                v.push((format!("{p}_norm.folded_weight"), "F32", w.1.clone(), folded));
            } else if !(n.ends_with("post_attention_norm.weight") || n.ends_with("post_ffn_norm.weight")) {
                v.push(kept(n, t));
            }
        }
        v
    })
}

/// `ergo_random` drawn from `seed` (not 0).
pub fn ergo_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/ergo_tiny_manifest.json"), out, seed, true, "Ergo model")
}

/// Nemotron-Labs Dory's small model (eight blocks of 256: four layers of an attention, then a gated SiLU MLP of 512, every norm a weightless L2 norm and
/// every residual the normalized one; the attention 2 query heads over 1 of 256, a gate of its own product, the first three layers' windowed to 8
/// positions at the rotary's base 10,000 and the fourth's over the whole context at 10,000,000; the middle two layers run twice, each pass from the
/// entry's norm, keys and values a pass; a head of its own, its logits scaled a vocabulary entry; a vocabulary of 4096): the family's case, no release's.
pub fn dory_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/dory_tiny_manifest.json"), out, 0x2026_1201_0000_0d01, true, "Dory model")
}

/// ModernBERT's small encoder (four layers 256 wide, a vocabulary of 4096: the embedding through a LayerNorm of its own; each layer an attention of 4 heads
/// of 64, its q, k and v rows of one matrix, and an MLP of 512 gated by the GELU's erf form, its gate and up rows of another, each after a LayerNorm but
/// the first attention; the middle two layers' windows 8 positions to either side at the rotary's base 10,000, the others' the whole input at 160,000):
/// the family's case, no release's. Its logits are the tied embedding's on a pass read in order; what it gives is `modernbert_also`'s.
pub fn modernbert_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/modernbert_tiny_manifest.json"), out, 0x2026_1222_0000_1089, true, "ModernBERT encoder")
}

/// Inkling's small model (four layers 256 wide, a vocabulary of 4096, its head its own (`unembed`, drawn at twice a head's size), the final state divided by 4 before it; layers 0 and 2
/// sliding over 16 positions with 4 query heads over 2 of 64, layers 1 and 3 over the whole context with 4 over 1 of 64; no rotary: relative logits of 16
/// values a head over the window and over 32 positions, q and k normed a head, the scores times 1/64, the log-scaled temperature from position 8 (alpha 0.5)
/// on the full layers; the keys, the values and the output each through a short convolution of 4 taps with its residual; layer 0's MLP dense, 512 wide
/// times its learned scalar, the others' 8 experts of 128, 2 a token by sigmoid scores and a choice bias, beside 2 shared experts the router weighs among
/// them, times 2 and the router's scalar; every feed-forward's output through a convolution; the embedding normed by its weight): the family's case, no
/// release's, its tensors at the release's names and types (the gate and up interleaved, the choice bias and the router's scalar fp32).
pub fn inkling_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/inkling_tiny_manifest.json"), out, 0x2026_1201_0000_1553, true, "Inkling model")
}

/// Inkling 2's small model (four layers 256 wide, a vocabulary of 4096, its head its own drawn at half a head's size (at twice, its logits move with the
/// norms' roundings past a tenth of the bound), the logits capped at 30; layers 0
/// and 2 sliding over 16 positions with 4 query heads over 2 of 64, layers 1 and 3 over the whole context with 4 over 1 of 64, their query, key and value
/// inputs three mixes each normed by its own weight; no rotary: relative logits of 16 values a head over the window and over 32 positions; queries, keys
/// and relative states clipped at 3 after their scales, the values normed with no weight, the scores times 1/8, the log-scaled temperature from
/// position 8 (alpha 0.5) on the full layers; a sink a token and a sigmoid output gate; the keys', values' and output's convolutions of 4 taps scaled by
/// 1/sqrt(5), the full layers' keys' and values' dynamic (1/sqrt(9)); 8 experts of 128 a layer, the capped SwiGLU (4, 25), 2 a token by sigmoid scores and
/// a choice bias, times 2, their output through a scaled convolution; every block of the block attention residuals over groups of 3 layers (layer 3, a full
/// one, closes the first group); the embedding normed by its weight): the family's case, no release's, its tensors at the release's names and types (the
/// gate and up interleaved, the choice bias and the residuals' queries fp32).
pub fn inkling2_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/inkling2_tiny_manifest.json"), out, 0x2026_1201_0000_2553, true, "Inkling 2 model")
}

/// A small random model of Inkling 2 Mini's layout (`inkling2_loop`): Inkling 2's layers, eight in groups of two, its layers 2 to 6 (a sliding and a full
/// layer a group, two groups) run three times, each later pass from the run's entry with a message into every input through a gate of rank 16; two
/// layers before the run and two after it; a vocabulary of 4096 whose head's last 96 rows are padding (`unpadded_vocab_size` 4000), never written.
/// Its head is drawn at 0.4375 of a head's size and its message gates' matrices (`controllers.`) at a third of a matrix's (the manifest's `head` and
/// `gates`), chosen together on this draw: 6 of the fixture's 14 rows have a best token with a clear lead (at a head of an eighth, one had), and the
/// noise floor is KL mean 3.8e-6, 2.0e-5 at most, within a tenth of the kind's bound. The gates are what the floor turns on: a pass's message enters
/// through tanh of a product of the rounded gate values, and at a matrix's full size the floor at this head is 20 times this one (measured: gates 1,
/// 0.577, 0.4, 0.33 and 0.25 at a head of 0.5 give a mean of 9.9e-5, 1.7e-5, 1.1e-5, 5.7e-6 and 5.7e-6). At a third a message still weighs about
/// a seventh of an input.
pub fn inkling2_mini_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/inkling2_mini_tiny_manifest.json"), out, 0x2026_1203_0000_2a17, true, "Inkling 2 Mini model")
}

/// dots3.note's small text model (four layers 256 wide, a vocabulary of 4096, a head of its own drawn at half a head's width; the first and last layers' latent
/// attention over the whole context through an indexer of 4 heads of 64 keeping 48 tokens, 4 heads of 64 + 64 and values of 64 over latents of 128 and
/// 128, at base 8e7; the middle two's sliding over 9 positions, 2 heads of 64 + 64 over latents of 128 and 1,024 (the release's sliding layers' width,
/// the attention's second pair of columns a thread), at base 5e4; both latents scaled after their norms, the shared key part normed before its rotary, a
/// sigmoid gate a head; the first layer's feed-forward a dense MLP of 512, the others 8 experts of 128 by sigmoid scores and a choice bias, 2 a token,
/// beside a shared one): the family's case, no release's, its tensors at the release's names and types.
pub fn dots3_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/dots3_tiny_manifest.json"), out, 0x2026_1201_0000_0550, true, "dots3.note text model")
}

/// LongCat-Flash's small model (two layers 256 wide, a vocabulary of 4096, a head of its own drawn at half a head's width; each layer two latent attentions
/// of 2 heads (64 + 64, values of 64) over a query latent of 64 and a key-value latent of 128, scaled after their norms by 2 and sqrt(2) (the release's query
/// factor, and a factor that is no power of two as its key-value one is), turning interleaved pairs at the release's base; two gated SiLU MLPs of 512;
/// then 8 gated SiLU experts of 128 and 4 identity experts on the first MLP's normed input, 3 a token by the softmax of the router's fp32 logits plus a
/// choice bias, unnormalized, times 6, added after the second MLP): the family's case, no release's, its tensors at the release's names and types.
pub fn longcat_random(out: &Path) -> Result<()> {
    longcat_draw(out, LONGCAT_SEED)
}

/// The seed of `longcat_random`'s draw.
pub const LONGCAT_SEED: u64 = 0x2026_1201_0000_0c47;

/// `longcat_random` drawn from `seed` (not 0).
pub fn longcat_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/longcat_tiny_manifest.json"), out, seed, true, "LongCat-Flash model")
}

/// LongCat-Flash-Lite's small model (`longcat_random`'s layers under the release's architecture, `LongcatFlashNgramForCausalLM`, after its hashed n-gram
/// embedding: 2 tables for each order of 2 to 5, table i of 2 x 4096 + 2 i + 1 rows of 32, each with a projection to the width of 256, averaged with the
/// word embedding): the family's case, no release's. The fixed tokens begin with the end token (2), so the walk back of the tokens after it stops there.
/// Its seed is `LONGCAT_LITE_SEED`.
pub fn longcat_lite_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/longcat_lite_tiny_manifest.json"), out, LONGCAT_LITE_SEED, true, "LongCat-Flash-Lite model")
}

/// The seed of `longcat_lite_random`'s draw.
pub const LONGCAT_LITE_SEED: u64 = 0x2026_1203_0000_0c48;

/// Unlimited OCR's small text model (four layers 512 wide, a vocabulary of 4096, a head of its own drawn at half a head's width; 4 heads of 128 over 4
/// key heads with the plain rotary over the head, every layer's attention over a window of 2 positions that keeps the prompt; the first layer's
/// feed-forward the gated MLP of 1024, the others' 16 experts of 128, 4 a token by the softmax of the router's logits, not divided by their sum, beside
/// two shared experts held as one MLP of 256 added in full; the release's wrapper's keys, its text model's in `language_config` and at the top): the
/// family's case, no release's. The fixed tokens' 12 steps after a prompt of 24 cross the window: from the third written token on, keys between the
/// prompt and the window are masked. Its seed is `UNLIMITED_OCR_SEED`.
pub fn unlimited_ocr_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/unlimited_ocr_tiny_manifest.json"), out, UNLIMITED_OCR_SEED, true, "Unlimited OCR text model")
}

/// The seed of `unlimited_ocr_random`'s draw.
pub const UNLIMITED_OCR_SEED: u64 = 0x2026_1202_0000_0001;

/// Unlimited OCR's second release's small text model (`unlimited_ocr_random`'s layers under the release's type, `unlimited-ocr`, each attention DASH
/// sparse attention: a router of one head of 128 a layer, blocks of 4 positions, 2 of them the local window, 3 remote blocks read of the 16 best, a
/// scale and a floor a layer, the rotary DASH's own with one page pair; the window that keeps the prompt the local one, 8 positions): the family's
/// case, no release's. The fixed tokens' prompt of 24 has remote blocks from its ninth token on, its 12 steps read the prompt's blocks alone remotely,
/// and the long prompt of 150 has more remote blocks than the 16 the entmax is over. Its seed is `UNLIMITED_OCR_2_SEED`.
pub fn unlimited_ocr_2_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/unlimited_ocr_2_tiny_manifest.json"), out, UNLIMITED_OCR_2_SEED, true, "Unlimited OCR text model (DASH)")
}

/// The seed of `unlimited_ocr_2_random`'s draw.
pub const UNLIMITED_OCR_2_SEED: u64 = 0x2026_1202_0000_0002;

/// Step5's small text model (four layers 512 wide, a vocabulary of 4096, a head of its own drawn at half a head's width, under the release's wrapper's
/// keys; layers sliding, full, sliding, full: a sliding layer 4 heads of 64 over 4 key-value heads, a window of 8 positions, the rotary over the whole
/// head at theta 10,000; a full layer 8 heads of 64 over the 4, the rotary over half the head at 10,000,000 under the release's llama3 scaling of
/// factor 1, and the sparse indexer: 8 index heads of 64 in 4 groups, 16 channels turned, regions of 4 positions, the 255 best kept beside the query's
/// own, so every key within 1,024 positions, the context the checks run the executor at (`dyn_opts`): its picks' masks hold every key that far;
/// every attention's queries and keys normed a head and its output gated a head; the first and the last layers' feed-forward the gated MLP of
/// 1024, the two between 16 experts of 128, 4 a token by sigmoid scores and a choice bias, divided by their sum and times 3, beside a shared expert of
/// 128, their matrices three stacks a layer as the release holds them; every SwiGLU held to 7): the family's case, no release's. Its reference is the
/// kind's own, the indexer's choices computed at every token (every region, at these lengths; `step5-sparse` is the case whose choices leave
/// regions out). Its seed is `STEP5_SEED`.
pub fn step5_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/step5_tiny_manifest.json"), out, STEP5_SEED, false, "Step5 text model")
}

/// The seed of `step5_random`'s draw.
pub const STEP5_SEED: u64 = 0x2026_1202_0000_0003;

/// Step5's small model past the positions where its indexer keeps every key (the `step5-sparse` case): `step5_random`'s shape with its index
/// heads keeping the 2 best closed regions of 4 positions beside the query's own (`topk` 2, where the family's case keeps 255), so that every key is
/// attended to within 12 positions and no further: on the checks' tokens (a prompt of 24, 12 steps, a long prompt of 150) each key-value head's
/// group of index heads leaves whole regions out from the thirteenth token on, by its summaries' weighted scores, and the engine's full layers are
/// the sparse attention itself (`dynamic::picked::IdxRegions`, the pick's masks, the attention over them), held to this reference on its own
/// choices (`Case::on_choices`). Its seed is `STEP5_SPARSE_SEED`.
pub fn step5_sparse_random(out: &Path) -> Result<()> {
    let parse = |t: &str| -> Result<Value> { serde_json::from_str(t).map_err(|e| Error(e.to_string())) };
    let mut m = parse(include_str!("../tests/fixtures/step5_tiny_manifest.json"))?;
    let mut cfg = parse(m["config"].as_str().ok_or_else(|| Error("the manifest's config is a text".into()))?)?;
    cfg["text_config"]["sparse_config"]["topk"] = Value::from(STEP5_SPARSE_KEPT);
    m["config"] = Value::String(cfg.to_string());
    manifest_random(&m.to_string(), out, STEP5_SPARSE_SEED, false, "Step5 text model (sparse)")
}

/// The closed regions an index group of `step5_sparse_random`'s model keeps, and the seed of its draw.
pub const STEP5_SPARSE_KEPT: usize = 2;
pub const STEP5_SPARSE_SEED: u64 = 0x2026_1203_0000_0001;

/// Step5's `quantization_config` as its release gives it, for the small model: FP8 (E4M3) with fp32 scales a block of 128 x 128, every layer's
/// routed experts but the last sparse layer's, which the list names by vLLM's names of them, as the release's names its last three (they stay bf16).
pub fn step5_quant() -> Value {
    json!({"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["model.layers.2.moe.experts.w13_weight", "model.layers.2.moe.experts.w2_weight"]})
}

/// Step5's small model as the family releases it (the `step5-released` case): `step5_random`'s draw, its config given the release's
/// `quantization_config` (`step5_quant`), the routed experts' three stacks of its first sparse layer then written as released: E4M3 codes
/// [experts, rows, cols] with fp32 scales a block of 128 x 128 of each expert's matrix under `X.weight_scale_inv` [experts, rows / 128, cols / 128]
/// (`formats::fp8_encode`, an expert at a time); its second sparse layer's stacks bf16, as the release's last sparse layers are; every other tensor as
/// drawn. The weights of the first are so the nearest codes to the draw's times their scales, which no bf16 holds: the case's reference reads the
/// stored form by the description (`formats::Stored::tensor`), and its loader holds the stacks as released at penguin (`dynamic::experts::F8`),
/// beside the bf16 shared expert, the sigmoid router with its choice bias and the limit on the activated gate. Held on its routers' choices, as
/// `step5` is (`Case::on_choices`).
pub fn step5_released_random(out: &Path) -> Result<()> {
    step5_random(out)?;
    fp8_released(out, step5_quant(), &[], "Step5's small model")
}

/// Kolibri-1's small model (four layers 512 wide, a vocabulary of 4096, a head of its own; 4 query and 2 key-value heads of 128, the queries and keys normed
/// with a weight, each part between two norms: the first and third layers windowed to 8 positions with the plain rotary, the second and fourth over the
/// whole context with no positions; every layer's feed-forward 8 experts of 128 chosen by the router's logits plus a choice bias, the best 2 weighed by
/// their sigmoid scores, not divided by their sum, beside a shared expert of 256 added in full): the family's case, no release's. Its seed is
/// `KOLIBRI_SEED`.
pub fn kolibri_random(out: &Path) -> Result<()> {
    kolibri_draw(out, KOLIBRI_SEED)
}

/// The seed of `kolibri_random`'s draw.
pub const KOLIBRI_SEED: u64 = 0x2026_1130_0000_0109;

/// `kolibri_random` drawn from `seed` (not 0).
pub fn kolibri_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/kolibri_tiny_manifest.json"), out, seed, true, "Kolibri-1 model")
}
/// Alpamayo 2 Edge's small model, the text model of its vision-language model alone (`cosmos_random`'s: four layers 512 wide, each an attention over the whole
/// context of 4 query and 2 key-value heads of 128 with no q or k norm, the M-RoPE of sections 24, 20 and 20 at base 1e8, then the MLP fc1, relu(x)^2, fc2
/// with no gate, 1536 wide; the head its own, a vocabulary of 4096) under the policy's names (`vlm.model.language_model.`, `vlm.lm_head`). Its config is the
/// release's with a small vision tower's and action expert's keys, whose tensors it has none of (a save holds only what the description reads). The
/// family's case, no release's.
pub fn alpamayo_edge_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/alpamayo2_edge_tiny_manifest.json"), out, ALPAMAYO_EDGE_SEED, true, "Alpamayo 2 Edge model")
}

/// The seed of `alpamayo_edge_random`'s draw.
pub const ALPAMAYO_EDGE_SEED: u64 = 0x2026_1201_0000_00a2;

/// Alpamayo 2 Super's small model, the text model of its vision-language model alone (Qwen3-VL's: four layers 512 wide, each an attention of 4 query and 2
/// key-value heads of 128 with their q and k norms, the M-RoPE of sections 24, 20 and 20 at base 5e6, then a gated SiLU MLP 1536 wide; the head its own, a
/// vocabulary of 4096) under the policy's names; its config the release's with a small vision tower's and action expert's keys, whose tensors it has none
/// of. The family's case, no release's.
pub fn alpamayo_super_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/alpamayo2_super_tiny_manifest.json"), out, ALPAMAYO_SUPER_SEED, true, "Alpamayo 2 Super model")
}

/// The seed of `alpamayo_super_random`'s draw.
pub const ALPAMAYO_SUPER_SEED: u64 = 0x2026_1201_0000_05a2;

/// MiMo's small model (four layers 512 wide, a vocabulary of 4096, the head its own matrix; queries and keys of 192 with their first 64 channels turned,
/// values of 128 times 0.707, the three products one matrix stored in 2 shards: the first and last layers attend over the whole context, 8 query heads over
/// 2, the rotary's base 1e7; the middle two slide over 8 positions and the query's own, 8 over 4, a sink a head, base 1e4; the first layer's feed-forward a
/// gated MLP of 1024, the others' 8 experts of 256, sigmoid scores with a choice bias (fp32, as released), the best 2 renormalised, no shared expert): the
/// family's case, no release's. Every matrix is bf16: the release's FP8 fused matrices and packed 4-bit experts are forms the loader dequantises to bf16 as
/// it reads them (held to this model's bf16 twin on the host: `dynamic::experts::tests`). No draft layer: the executor does not run the family's.
pub fn mimo_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/mimo_tiny_manifest.json"), out, 0x2026_1128_0000_0061, true, "MiMo model")
}

/// MiMo's small model as the family releases it (the `mimo-released` case): `mimo_random`'s manifest drawn by the same rules from a seed of its own,
/// each matrix its description names scales for then written in the release's stored form, in the release's blocks. Its config has the release's
/// quantization_config (fp8, e4m3, blocks of 128 x 128, the experts stored as MXFP4 in runs of 32, the first layer's `o` left out). The products are
/// FP8 with fp32 scales a block under `X.weight_scale_inv` (`formats::fp8_encode`), the fused q-k-v matrix a grid of scales a shard, one after
/// another: the whole-context layers' 2 shards of 1,088 rows hold 2 x 9 rows of scales where one grid over the matrix would be 17, and the sliding
/// layers' 2 of 1,408 hold the whole matrix's 22. Every expert's matrix is 4-bit codes two a byte under `X.weight` (U8) with a byte's scale a run of
/// 32 under `X.weight_scale` (`formats::mxfp4_encode`). The weights are so the nearest codes to the draw's, not its bits: the case's reference reads
/// the stored forms by the description (`model::described_source`), as its loader does.
///
/// The seed is one of 80 tried, of the 7 whose routers are past `kindcheck::NEAR` from a tie on every row the fixture holds (the least gap between
/// the last expert chosen and the first left out, over the largest score, `reference::ffn::margin`: 1.47e-2 here), the one of them whose rows the
/// storage roundings move least with its routers free (`the_released_cases_draw_is_far_from_a_tie_on_the_rows_it_holds`; a choice taken the other
/// way on a row the fixture does not hold still reaches the long prompt's last row through the attention: 2.1e-4 of KL on another of the 7). The
/// case is held on its routers' choices all the same (`Case::on_choices`), as a case with free routers must be: the draw first recorded had a gap of
/// 2.8e-3 on one such row (the first block of experts, the eleventh decode token: scores of 0.6747 and 0.6728), which an RTX 4080 SUPER's bf16
/// arithmetic took the other way, that row 3.0e-2 of KL from the reference and every other row within the bound. The rounding of the FP8 values to
/// bf16 was not what moved it (on the reference: KL 7e-7 at most, no choice apart on those rows).
pub fn mimo_released_random(out: &Path) -> Result<()> {
    mimo_released_draw(out, MIMO_RELEASED_SEED)
}

/// The seed of `mimo_released_random`'s draw.
pub const MIMO_RELEASED_SEED: u64 = 0x2026_1128_0000_0095;

/// `mimo_released_random` drawn from `seed` (not 0).
pub fn mimo_released_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/mimo_tiny_manifest.json"), out, seed, true, "MiMo model")?;
    let path = out.join("config.json");
    let mut cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(&path))?).map_err(|e| Error(e.to_string()))?;
    cfg["quantization_config"] = json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "store_dtype": "mxfp4",
        "mxfp4_block_size": 32, "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj"]});
    let d = crate::runtime::describe::describe(&cfg)?;
    let st = d.stored();
    let ck = glyd_gpu::safetensors::Checkpoint::open(out).map_err(|e| Error(e.to_string()))?;
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for name in ck.names() {
        let (t, bytes) = (ck.get(name).map(|x| x.1.clone()).ok_or_else(|| Error(format!("no tensor {name}")))?, io(ck.read(name))?);
        let dtype = match t.dtype.as_str() {
            "BF16" => "BF16",
            "F32" => "F32",
            other => return err(format!("{name}: {other}, where MiMo's small model holds bf16 and fp32")),
        };
        let (Some(scales), "BF16", &[rows, cols]) = (st.scales.get(name), dtype, &t.shape[..]) else {
            tensors.push((name.to_string(), dtype, t.shape.clone(), bytes));
            continue;
        };
        let v: Vec<f32> = bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect();
        let (r, c) = (rows as usize, cols as usize);
        if scales.ends_with("_scale_inv") {
            let shards = st.shards.get(name).copied().unwrap_or(1);
            let each = r / shards;
            let (mut q, mut grids) = (Vec::with_capacity(r * c), Vec::new());
            for part in v.chunks_exact(each * c) {
                let (codes, s) = crate::formats::fp8_encode(part, each, c, [128, 128]);
                q.extend(codes);
                grids.extend(s.iter().flat_map(|x| x.to_le_bytes()));
            }
            tensors.push((name.to_string(), "F8_E4M3", t.shape.clone(), q));
            tensors.push((scales.clone(), "F32", vec![(shards * each.div_ceil(128)) as u64, cols.div_ceil(128)], grids));
        } else {
            let (codes, s) = crate::formats::mxfp4_encode(&v, r, c)?;
            tensors.push((name.to_string(), "U8", vec![rows, cols / 2], codes));
            tensors.push((scales.clone(), "U8", vec![rows, cols / 32], s));
        }
    }
    drop(ck);
    io(std::fs::write(&path, cfg.to_string()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: as released, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// MiniMax's small model (four layers 256 wide, a vocabulary of 4096, the head its own matrix; every norm times (1 + its weight); 32 query heads over 2 of
/// 128 with their first 64 channels turned, base 1e7; three of the layers sparse by the block-max indexer, 2 index heads of 64 (an index head a key-value
/// head) and a key a token, blocks of 8 positions of which 3 are kept, the query's own among them, so that a query past position 23 picks (the fixture's
/// decode steps, and its long prompt from its 25th token on; `kindcheck`'s prompt from its 25th row and its steps), and one layer attending to
/// everything; the first layer's feed-forward a dense MLP of 512, the others' 8 experts of 128, the best one by sigmoid scores with a choice bias (fp32),
/// its score divided by itself and times 2, beside a shared expert; every MLP the gpt-oss SwiGLU at 1.702 and a limit of 7): the family's case, no
/// release's. Every matrix is bf16: the release's FP8 products, NVFP4 experts and fp32 routers are `minimax-released`'s. Its head is drawn at half a head's
/// width (the manifest's `head`), and its norms' weights about 0 (`norm_plus`).
///
/// The seed is the best of 120 tried (0x2026_1128_0000_0400 and the 119 after it), one of the 3 whose routers and index heads are all past
/// `kindcheck::NEAR` from a tie on every row the fixture holds (the least gap between the expert chosen and the first left out, over the largest score:
/// 1.78e-2; between the last block kept by its score and the first left out: 1.82e-2; `minimaxs_draw_is_far_from_a_tie_on_the_rows_its_fixture_holds`).
/// A token takes one expert, not two: with the index query and key in bf16, as the release's readers hold them, no seed of 420 tried at two experts a
/// token was past the threshold on every row held (8.7e-3 at the most), its routers' gaps the nearest. On the rows the fixture
/// does not hold, the long prompt's 125 that pick among them, some choice is always near a tie (of the 828 picks the case's tokens make, 46 are), and one
/// taken the other way there reaches the rows held through the attention: the case is held on its routers' choices and its index heads' picks
/// (`Case::on_choices`), a list of picks a key-value head (`ref_indexed_blocks`).
pub fn minimax_random(out: &Path) -> Result<()> {
    minimax_draw(out, MINIMAX_SEED)
}

/// The seed of `minimax_random`'s draw.
pub const MINIMAX_SEED: u64 = 0x2026_1128_0000_0411;

/// `minimax_random` drawn from `seed` (not 0).
pub fn minimax_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/minimax_tiny_manifest.json"), out, seed, true, "MiniMax model")
}

/// MiniMax M3's `quantization_config` as its release gives it, for a model of the config `cfg`'s layers: its products FP8 with a byte's power-of-two
/// scale a run of 32 (mxfp8, blocks of [1, 32]), its routed experts NVFP4 (nvfp4-pack-quantized, runs of 16), and left out the sparse layers' routers,
/// the head, the embedding and the image path's modules.
pub fn minimax_quant(cfg: &Value) -> Value {
    let t = &cfg["text_config"];
    let layers = t["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
    let sparse = |l: usize| t["moe_layer_freq"].as_array().is_none_or(|f| f.get(l).and_then(Value::as_u64).is_some_and(|x| x != 0));
    let mut ignored: Vec<String> = (0..layers).filter(|&l| sparse(l)).map(|l| format!("language_model.model.layers.{l}.block_sparse_moe.gate")).collect();
    ignored.extend(["lm_head", "model.embed_tokens", "multi_modal_projector", "patch_merge_mlp", "vision_tower"].map(String::from));
    json!({"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32], "group_size": 16, "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized", "ignored_layers": ignored})
}

/// MiniMax's small model as the family releases it (the `minimax-released` case): `minimax_random`'s manifest drawn by the same rules from a seed of its
/// own, each matrix its description names scales for then written in the release's stored form, under the release's names, its config the release's
/// `quantization_config` (`minimax_quant`). Every product (the attention's q, k, v and o, the indexer's two, the dense MLP's and the shared expert's
/// three) is FP8 with a byte's power-of-two scale a run of 32 columns of a row under `X.weight_scale_inv` (`formats::mxfp8_encode`); every routed
/// expert's matrix NVFP4: its codes `X.weight_packed`, an E4M3 scale a run of 16 `X.weight_scale`, the scales' own scale `X.weight_global_scale` (a
/// power of two here, so every weight is one bf16 holds: `formats::nvfp4_encode`) and the activations' `X.input_global_scale` beside them, which no
/// reader of the weights takes; the routers fp32 (`gate.weight`), as the choice biases are. The weights are so the nearest codes to the draw's, not its
/// bits: the case's reference reads the stored forms by the description (`model::described_source`), as its loader does (the routers widened from the
/// draw's bf16, so that the loader's bf16 of them, `experts::router_bf16`, is the reference's fp32 exactly).
///
/// The case is held on its routers' choices and its index heads' picks, as `minimax` is (`Case::on_choices`), and its seed is the one of 200 tried
/// whose routers and index heads are past `kindcheck::NEAR` from a tie on every row the fixture holds, if barely: its least gaps there are 1.005e-2 and
/// 1.29e-2 (`minimax_releaseds_draw_is_far_from_a_tie_on_the_rows_it_holds`).
pub fn minimax_released_random(out: &Path) -> Result<()> {
    minimax_released_draw(out, MINIMAX_RELEASED_SEED)
}

/// The seed of `minimax_released_random`'s draw.
pub const MINIMAX_RELEASED_SEED: u64 = 0x2026_1128_0000_05be;

/// `minimax_released_random` drawn from `seed` (not 0).
pub fn minimax_released_draw(out: &Path, seed: u64) -> Result<()> {
    minimax_draw(out, seed)?;
    let path = out.join("config.json");
    let mut cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(&path))?).map_err(|e| Error(e.to_string()))?;
    cfg["quantization_config"] = minimax_quant(&cfg);
    let d = crate::runtime::describe::describe(&cfg)?;
    let st = d.stored();
    let ck = glyd_gpu::safetensors::Checkpoint::open(out).map_err(|e| Error(e.to_string()))?;
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    for name in ck.names() {
        let (t, bytes) = (ck.get(name).map(|x| x.1.clone()).ok_or_else(|| Error(format!("no tensor {name}")))?, io(ck.read(name))?);
        let dtype = match t.dtype.as_str() {
            "BF16" => "BF16",
            "F32" => "F32",
            other => return err(format!("{name}: {other}, where MiniMax's small model holds bf16 and fp32")),
        };
        let v: Vec<f32> = bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect();
        let packed = name.strip_suffix(".weight").map(|s| format!("{s}.weight_packed"));
        match (dtype, &t.shape[..], packed.filter(|p| st.scales.contains_key(p))) {
            // (a routed expert's matrix: NVFP4 under the release's four names)
            ("BF16", &[rows, cols], Some(p)) => {
                let stem = &p[..p.len() - ".weight_packed".len()];
                let (codes, scales, global) = crate::formats::nvfp4_encode(&v, rows as usize, cols as usize)?;
                tensors.push((p.clone(), "U8", vec![rows, cols / 2], codes));
                tensors.push((st.scales[&p].clone(), "F8_E4M3", vec![rows, cols / 16], scales));
                tensors.push((format!("{stem}.weight_global_scale"), "F32", vec![], f32s(&[global])));
                tensors.push((format!("{stem}.input_global_scale"), "F32", vec![], f32s(&[1.0])));
            }
            // (a product: FP8 with a byte's power of two a run of 32)
            ("BF16", &[rows, cols], None) if st.scales.contains_key(name) => {
                let (codes, scales) = crate::formats::mxfp8_encode(&v, rows as usize, cols as usize)?;
                tensors.push((name.to_string(), "F8_E4M3", t.shape.clone(), codes));
                tensors.push((st.scales[name].clone(), "U8", vec![rows, cols.div_ceil(32)], scales));
            }
            // (a router: fp32, the draw's bf16 widened)
            ("BF16", _, None) if name.ends_with(".block_sparse_moe.gate.weight") => tensors.push((name.to_string(), "F32", t.shape.clone(), f32s(&v))),
            _ => tensors.push((name.to_string(), dtype, t.shape.clone(), bytes)),
        }
    }
    drop(ck);
    io(std::fs::write(&path, cfg.to_string()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: as released, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// Ling's small model (six layers in groups of three: two of the Kimi delta attention, two heads of 128 with each of q, k and v through its own convolution
/// of 4 taps, the bounded decay a key channel, and a latent attention closing each group, its queries one product, its rotary on the 64 shared key
/// channels, each head's output gated by one value; the first layer's feed-forward a dense MLP, the others 16 experts in 4 groups of which the best 2 are
/// kept, 4 a token by a sigmoid router with a choice bias, beside a shared MLP; a SwiGLU limit on the activated gate on the last three layers' experts
/// and, another, on the last two's shared MLP; 256 wide, the head its own, a vocabulary of 4096): the family's case, no release's. Its head is drawn at
/// half a head's width (the manifest's `head`): at a whole one the case's noise floor against fp32 (`ling_noise_floor`) was KL mean 7.6e-6 and max 2.0e-5,
/// within a tenth of the kind's bound (1.0e-5 and 2.5e-5) by a quarter of it; at half it is 7.5e-7 and 1.9e-6.
pub fn ling_random(out: &Path) -> Result<()> {
    ling_draw(out, LING_SEED)
}

/// The seed of `ling_random`'s draw.
pub const LING_SEED: u64 = 0x2026_1128_0000_0061;

/// Ling's layout with a looped run (the ling-looped case; a made-up model, no release's): Ling's small model (`ling_random`'s) with its layers 1 to 3 (a
/// delta attention, the latent attention that closes the first group, the next group's first delta attention) run twice over the same weights, keys and
/// values a pass and each delta attention's states a pass, the same experts, the final norm between the passes (`kinds::Looped`), as its manifest says by
/// a key of Glyd's own (tests/fixtures/ling_looped_tiny_manifest.json, `describe::TEST_LOOPED_KEY`, which a development build alone reads). Its tensors
/// are Ling's small model's (tests/fixtures/ling_tiny_manifest.json), each once, drawn by its rules on a seed of its own (`LING_LOOPED_SEED`).
pub fn ling_looped_random(out: &Path) -> Result<()> {
    let mut m: Value = serde_json::from_str(include_str!("../tests/fixtures/ling_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let looped: Value = serde_json::from_str(include_str!("../tests/fixtures/ling_looped_tiny_manifest.json"))
        .map_err(|e| Error(format!("ling_looped_tiny_manifest.json: {e}")))?;
    m["config"] = looped.get("config").cloned().ok_or_else(|| Error("ling_looped_tiny_manifest.json: no config".into()))?;
    manifest_random(&m.to_string(), out, LING_LOOPED_SEED, true, "Ling model with a looped run")
}

/// The seed of `ling_looped_random`'s draw.
pub const LING_LOOPED_SEED: u64 = 0x2026_1207_0000_0552;

/// `ling_random` drawn from `seed` (not 0).
pub fn ling_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/ling_tiny_manifest.json"), out, seed, true, "Ling model")
}

/// Mistral Large's small model (eight layers, each a latent attention of two heads whose queries are one product, scaled by their position, over latents of
/// 64 and a shared key part of 64 turned by YaRN's frequencies times learned factors; layers 3 and 7 with no positions, their keys the latent's alone;
/// layer 7 attending to layer 3's latents; an indexer of four heads of 128 on the layer's input keeping 8 tokens, its queries scaled by position too,
/// layers 2, 5 and 6 taking the picks of the layer before; the first layer's feed-forward a dense MLP, the others 16 softmax-routed experts of which 4 a
/// token beside a shared MLP; 256 wide, the head its own and soft-capped at 30, a vocabulary of 4096): the family's case, no release's. The scales by
/// position are drawn about s = 0 and b = 1 (transformers' initial values), a fifth of one apart, so that each head's factor moves with its position and
/// a few change sign; the learned factors about 0, a fifth apart. Its head is drawn at half a head's width (the manifest's `head`): at a whole one the
/// case's noise floor against fp32 (`mistral_noise_floor`) was KL mean 1.05e-5 and max 1.68e-5, past a tenth of the kind's bound (1.0e-5 and 2.5e-5); at
/// half it is 8.3e-7 and 1.3e-6, and 7.0e-7 to 8.4e-7 on two other seeds.
pub fn mistral_random(out: &Path) -> Result<()> {
    mistral_draw(out, MISTRAL_SEED)
}

/// The seed of `mistral_random`'s draw.
pub const MISTRAL_SEED: u64 = 0x2026_1128_0000_0071;

/// `mistral_random` drawn from `seed` (not 0).
pub fn mistral_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/mistral_tiny_manifest.json"), out, seed, true, "Mistral Large model")
}

/// Beam's small model (six layers 256 wide, a vocabulary of 4096, a head of its own soft-capped at 30; 4 query and 2 key-value heads of 128, the queries
/// and keys normed a head, the output gated a channel with a bias a head; layers 0, 1, 3 and 4 windowed to 8 positions with the rotary, layers 2 and 5 over
/// the whole context with no positions, their queries scaled by position; each part between two norms and added by the residual of two factors of its
/// depth; the first three layers a dense MLP, the others 8 sigmoid-routed experts in 2 groups of which one is kept, 2 a token, with no shared expert): the
/// family's case, no release's. Its head is drawn at half a head's width (the manifest's `head`). The seed is the one of 64 tried (0x2026_1130_0000_0700
/// and the 63 after it) whose routers' least gap on the rows its fixture holds is the largest, 3.46e-2 (seven others past 1.3e-2:
/// `beams_draw_is_far_from_a_tie_on_the_rows_it_holds`).
pub fn beam_random(out: &Path) -> Result<()> {
    beam_draw(out, BEAM_SEED)
}

/// The seed of `beam_random`'s draw.
pub const BEAM_SEED: u64 = 0x2026_1130_0000_0717;

/// `beam_random` drawn from `seed` (not 0).
pub fn beam_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/beam_tiny_manifest.json"), out, seed, true, "Beam model")
}

/// A.X-K2's small model (four layers 256 wide, a vocabulary of 4096, a head of its own; each layer a latent attention of two heads whose queries of 128
/// and gate of 64 a head are one product of the normed and the raw query latent of 64, over latents of 64 and a shared key part of 64 turned by YaRN's
/// frequencies; an indexer of four heads of 128 on the query latent keeping 8 tokens, its channels turned in halves; the norm before every attention and
/// before the experts gated at rank 16; the first layer's feed-forward a dense MLP, the others 16 sigmoid-routed experts in 4 groups of which 2 are
/// kept and the others left at a rank of 0, 4 a token, beside a shared MLP): the family's case, no release's. Its head is drawn at half a head's width
/// (the manifest's `head`), as the other latent families' cases'. Its indexers pick on the long prompt alone (48 of its 150 tokens; the other rows keep
/// every token). The seed is the one of 64 tried (0x2026_1130_0000_0600 and the 63 after it) whose routers' least gap on the rows its fixture holds is
/// past `kindcheck::NEAR` (1.24e-2) with the largest least gap of its four indexers' picks (4.1e-3: no draw's was past NEAR; the others' 8.4e-4 to
/// 4.5e-3, their routers' 8.8e-4 to 1.2e-2): `axk2s_draw_is_the_farthest_from_a_tie_of_those_tried`.
pub fn axk2_random(out: &Path) -> Result<()> {
    axk2_draw(out, AXK2_SEED)
}

/// The seed of `axk2_random`'s draw.
pub const AXK2_SEED: u64 = 0x2026_1130_0000_0633;

/// `axk2_random` drawn from `seed` (not 0).
pub fn axk2_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/axk2_tiny_manifest.json"), out, seed, true, "A.X-K2 model")
}

/// Mistral Large's `quantization_config` as its release gives it: FP8 with fp32 scales a block of 128 x 128, every product but the modules it leaves out
/// (the image path, the head, the key-value latent's two products, the indexer's key product and head weights).
pub fn mistral_quant() -> Value {
    json!({"activation_scheme": "dynamic", "quant_method": "fp8", "weight_block_size": [128, 128], "modules_to_not_convert": ["model.vision_tower",
        "model.multi_modal_projector", "lm_head", "kv_b_proj", "indexer.wk", "indexer.weights_proj", "kv_a_proj_with_mqa"]})
}

/// Mistral Large's small model as the family releases it (the `mistral-released` case): `mistral_random`'s manifest drawn by the same rules from a seed
/// of its own, its config the release's `quantization_config` (`mistral_quant`), each matrix its description names scales for then written as released:
/// E4M3 codes with fp32 scales a block of 128 x 128 under Mistral's name, `X.qscale_weight` (`formats::fp8_encode`): the queries' and output products,
/// the indexer's query product, the dense MLP's, every expert's and the shared MLP's. The weights are so the nearest codes to the draw's, not its bits:
/// the case's reference reads the stored form by the description (`model::described_source`), as its loader does (held as released at penguin, the
/// indexer's query product a small tensor's codes with its scales).
///
/// The case is held on its routers' choices and its indexers' picks, as `mistral` is (`Case::on_choices`): with 16 experts, 4 a token, no draw of 56
/// tried is past `kindcheck::NEAR` from a tie on every row the fixture holds, and the seed is the one of them whose least router gap there is the
/// largest, 3.0e-3 (`mistral_releaseds_draw_is_the_farthest_from_a_tie_of_those_tried`).
pub fn mistral_released_random(out: &Path) -> Result<()> {
    mistral_released_draw(out, MISTRAL_RELEASED_SEED)
}

/// The seed of `mistral_released_random`'s draw.
pub const MISTRAL_RELEASED_SEED: u64 = 0x2026_1128_0000_052b;

/// `mistral_released_random` drawn from `seed` (not 0).
pub fn mistral_released_draw(out: &Path, seed: u64) -> Result<()> {
    mistral_draw(out, seed)?;
    fp8_released(out, mistral_quant(), &[], "Mistral Large's small model")
}

/// The random model in `out` (a manifest's draw, every tensor bf16 or fp32) written as a release in FP8 with fp32 scales a block of 128 x 128 stores
/// it: its config given `quant`, its `quantization_config`; each matrix its description then names scales for its E4M3 codes (`formats::fp8_encode`)
/// and its scales under the name the description gives them; each tensor whose name ends with one of `fp32` as fp32 (the draw's bf16 widened); every
/// other tensor as it is. A stack of experts its description names scales for ([experts, rows, cols]) is written an expert at a time, the scales
/// [experts, ceil(rows / 128), ceil(cols / 128)].
fn fp8_released(out: &Path, quant: Value, fp32: &[&str], what: &str) -> Result<()> {
    let path = out.join("config.json");
    let mut cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(&path))?).map_err(|e| Error(e.to_string()))?;
    cfg["quantization_config"] = quant;
    let d = crate::runtime::describe::describe(&cfg)?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(out).map_err(|e| Error(e.to_string()))?;
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for name in ck.names() {
        let (t, bytes) = (ck.get(name).map(|x| x.1.clone()).ok_or_else(|| Error(format!("no tensor {name}")))?, io(ck.read(name))?);
        let dtype = match t.dtype.as_str() {
            "BF16" => "BF16",
            "F32" => "F32",
            other => return err(format!("{name}: {other}, where {what} holds bf16 and fp32")),
        };
        let v = || -> Vec<f32> { bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect() };
        match (d.scales.get(name), dtype, &t.shape[..]) {
            (Some(scales), "BF16", &[rows, cols]) => {
                let (codes, s) = crate::formats::fp8_encode(&v(), rows as usize, cols as usize, [128, 128]);
                tensors.push((name.to_string(), "F8_E4M3", t.shape.clone(), codes));
                tensors.push((scales.clone(), "F32", vec![rows.div_ceil(128), cols.div_ceil(128)], s.iter().flat_map(|x| x.to_le_bytes()).collect()));
            }
            // (a stack of experts: each expert's matrix its own codes and its own grid of scales, one after another)
            (Some(scales), "BF16", &[experts, rows, cols]) => {
                let (v, each) = (v(), (rows * cols) as usize);
                let (mut codes, mut grid) = (Vec::with_capacity(v.len()), Vec::new());
                for w in v.chunks_exact(each) {
                    let (q, s) = crate::formats::fp8_encode(w, rows as usize, cols as usize, [128, 128]);
                    codes.extend(q);
                    grid.extend(s.iter().flat_map(|x| x.to_le_bytes()));
                }
                tensors.push((name.to_string(), "F8_E4M3", t.shape.clone(), codes));
                tensors.push((scales.clone(), "F32", vec![experts, rows.div_ceil(128), cols.div_ceil(128)], grid));
            }
            (None, "BF16", _) if fp32.iter().any(|f| name.ends_with(f)) => {
                tensors.push((name.to_string(), "F32", t.shape.clone(), v().iter().flat_map(|x| x.to_le_bytes()).collect()))
            }
            _ => tensors.push((name.to_string(), dtype, t.shape.clone(), bytes)),
        }
    }
    drop(ck);
    io(std::fs::write(&path, cfg.to_string()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: as released, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// Ling's `quantization_config` as its release gives it, for a model of the config `cfg`'s layers: FP8 with fp32 scales a block of 128 x 128, every
/// product of a layer but the modules it leaves out: the delta attention's beta (`b_proj`), each latent attention's head gate (`g_proj`), each sparse
/// layer's router, the head, the embedding and the image path's modules.
pub fn ling_quant(cfg: &Value) -> Value {
    let (layers, group) = (cfg["num_hidden_layers"].as_u64().unwrap_or(0) as usize, cfg["layer_group_size"].as_u64().unwrap_or(1).max(1) as usize);
    let dense = cfg["first_k_dense_replace"].as_u64().unwrap_or(0) as usize;
    let mut keep = vec!["model.visual".to_string(), "linear_proj".into(), "lm_head".into(), "model.word_embeddings".into()];
    for l in 0..layers {
        let latent = (l + 1) % group == 0 || l >= layers / group * group;
        keep.push(format!("model.layers.{l}.attention.{}", if latent { "g_proj" } else { "b_proj" }));
        if l >= dense {
            keep.push(format!("model.layers.{l}.mlp.gate"));
        }
    }
    json!({"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128], "modules_to_not_convert": keep})
}

/// Ling's small model as the family releases it (the `ling-released` case): `ling_random`'s manifest drawn by the same rules from a seed of its own, its
/// config the release's `quantization_config` (`ling_quant`), each matrix its description names scales for then E4M3 codes with fp32 scales a block of
/// 128 x 128 under `X.weight_scale_inv` (`formats::fp8_encode`): the delta attention's q, k, v, decay, gate and output products, the latent attention's
/// queries', key-value latent's, kv_b and output products, the dense MLP's, every expert's and the shared MLP's; the delta attention's A_log and dt_bias
/// and the routers' choice biases fp32, as released. The weights are so the nearest codes to the draw's, not its bits: the case's reference reads the
/// stored form by the description (`model::described_source`), as its loader does (held as released at penguin: each product as the library's FP8,
/// kv_b a small tensor's codes with its scales, every expert and the shared MLP FP8 as released). No draft layer: the release's runs without drafting.
///
/// The case is held on its routers' choices, as `ling` is (`Case::on_choices`): with 16 experts, 4 a token, no draw of 60 tried is past
/// `kindcheck::NEAR` from a tie on every row the fixture holds, and the seed is the one of them whose least router gap there is the largest, 5.2e-3
/// (`ling_releaseds_draw_is_the_farthest_from_a_tie_of_those_tried`).
pub fn ling_released_random(out: &Path) -> Result<()> {
    ling_released_draw(out, LING_RELEASED_SEED)
}

/// The seed of `ling_released_random`'s draw.
pub const LING_RELEASED_SEED: u64 = 0x2026_1128_0000_0539;

/// `ling_released_random` drawn from `seed` (not 0).
pub fn ling_released_draw(out: &Path, seed: u64) -> Result<()> {
    ling_draw(out, seed)?;
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(out.join("config.json")))?).map_err(|e| Error(e.to_string()))?;
    fp8_released(out, ling_quant(&cfg), &[".attention.A_log", ".attention.dt_bias", ".mlp.gate.expert_bias"], "Ling's small model")
}

/// Hunyuan's small model of the Hy4 Flash layout (tests/fixtures/hunyuan_tiny_manifest.json: four layers of the latent attention from latents of 128
/// and 64, heads of 64 + 64 and values of 64, a sink a head and each channel of the heads' output gated by a product of the block's input; the first and
/// third its 2 heads over the tokens its indexer of groups picks (2 heads of 128, groups of 4: the best 2 closed before the query's own and its own up to
/// it), the second and fourth 4 heads in a window of 16 tokens; each sort its own rotary on the 64 shared key channels in interleaved pairs, of which
/// the indexer's queries and groups turn their trailing 64; on four residual streams that do not mix (a magnitude of 2), each block's output normed
/// before the streams take it; the first layer's feed-forward a dense MLP, the others' 8 experts in a latent of 128, 2 a token by a sigmoid router with a
/// choice bias, beside a shared MLP, the experts' SwiGLU held to 1 on the gate; before the second and third layers' attention the n-gram memory, of
/// bigrams and trigrams, 2 tables an order of 1,009 to 1,049 rows of 32, through a compressed vocabulary of the first 3,968 tokens onto ids below 2,976,
/// the same on both layers as the release's (a token past it is its own id: four of the long prompt's), its pad token one of the prompt's (418); the
/// hyper-head and the logits in fp32; 256 wide, the head its own, a vocabulary of 4096): the family's case, no release's. The streams' projections, the
/// hyper-head's, the sinks, the indexer's group products, position term and norm, and the choice biases are stored fp32, the memory's compressed
/// vocabulary int32 and its other tensors bf16, as released.
///
/// The case is held on its routers' and its indexers' choices (`Case::on_choices`). Its seed is one of 512 tried with the memory, of the 16 whose
/// routers are past `kindcheck::NEAR` from a tie on every row the fixture holds, the one of the 7 of them whose reference with free choices is within a
/// tenth of the bound of itself held (`the_hunyuan_draw_is_far_from_a_tie_on_the_rows_it_holds`) with the widest least gap (1.78e-2; its noise floor
/// KL mean 1.4e-6, max 1.1e-5). Before the memory it was one of 128, of 6 past the threshold (1.20e-2 at the least). Many groups' scores are exactly 0
/// (each head's relu): an exact tie, which both arithmetics break the same way, the earlier group first. With 16 experts and 4 a token no seed of 104
/// tried was past the router threshold (6.7e-3 at the most).
pub fn hunyuan_random(out: &Path) -> Result<()> {
    hunyuan_draw(out, HUNYUAN_SEED)
}

/// The seed of `hunyuan_random`'s draw.
pub const HUNYUAN_SEED: u64 = 0x2026_1128_0000_021a;

/// `hunyuan_random` drawn from `seed` (not 0).
pub fn hunyuan_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/hunyuan_tiny_manifest.json"), out, seed, true, "Hunyuan model")
}

/// Hy4's first release's small model (`hy_v4`: `hunyuan_random`'s layers without the sliding layers, the n-gram memory, the experts' latent and the
/// norms after a block; every layer the latent attention of 2 heads with a sink a head on four streams that do not mix, layers 0 and 1 with an
/// indexer of a key a token, 2 heads of 128 whose trailing 64 channels turn, the best 12 tokens kept, layers 2 and 3 taking layer 1's picks; a dense
/// MLP in layer 0, 8 sigmoid-routed experts of 128 beside a shared one in the others): the family's case, no release's. Its norms' epsilon is 1e-6,
/// where the family's readers norm the indexer's keys alike, so the fixed tokens' 36 and 150 positions go past the 12 the indexer keeps. Its seed
/// is `HY4_SEED`.
pub fn hy4_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/hy4_tiny_manifest.json"), out, HY4_SEED, true, "Hy4 model")
}

/// The seed of `hy4_random`'s draw.
pub const HY4_SEED: u64 = 0x2026_1203_0000_0401;

/// Mistral Large's small vision-language model (the `mistral-vl` case): `mistral_random`'s text model under the wrapper (`mistral_large4`) beside a small
/// Pixtral tower of its layout as the release names it (two layers 640 wide of five heads of 128, an MLP of 1,024, patches of 14 in blocks of 2 x 2,
/// the projector's merging product and two products with no bias), its image token and two marks past the text's: the family's case, no release's.
/// Its q and k are drawn at random, so their pairs' order is the release's by construction.
pub fn mistral_vl_random(out: &Path) -> Result<()> {
    let mut m: Value = serde_json::from_str(include_str!("../tests/fixtures/mistral_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let mut text: Value = match &m["config"] {
        Value::String(t) => serde_json::from_str(t).map_err(|e| Error(e.to_string()))?,
        c => c.clone(),
    };
    let d = text["hidden_size"].as_u64().unwrap_or(256);
    if let Some(o) = text.as_object_mut() {
        o.remove("architectures");
    }
    let (vh, vi, layers, patch, merge) = (640u64, 1024u64, 2, 14u64, 2u64);
    let config = json!({"architectures": ["MistralLarge4ForConditionalGeneration"], "model_type": "mistral_large4", "text_config": text,
        "image_token_index": 4090, "spatial_merge_size": merge, "projector_hidden_act": "gelu", "multimodal_projector_bias": false,
        "vision_feature_layer": -1, "tie_word_embeddings": false,
        "vision_config": {"model_type": "pixtral", "hidden_size": vh, "intermediate_size": vi, "num_hidden_layers": layers, "num_attention_heads": 5,
            "head_dim": 128, "hidden_act": "silu", "patch_size": patch, "image_size": 224, "num_channels": 3, "attention_dropout": 0.0,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"}}});
    let mut tensors: Vec<Value> = m["tensors"].as_array().cloned().unwrap_or_default();
    let t = |n: String, shape: Vec<u64>| json!([n, "BF16", shape]);
    tensors.push(t("vision_encoder.patch_conv.weight".into(), vec![vh, 3, patch, patch]));
    tensors.push(t("vision_encoder.ln_pre.weight".into(), vec![vh]));
    for l in 0..layers {
        let p = format!("vision_encoder.transformer.layers.{l}");
        for n in ["attention_norm", "ffn_norm"] {
            tensors.push(t(format!("{p}.{n}.weight"), vec![vh]));
        }
        for n in ["wq", "wk", "wv", "wo"] {
            tensors.push(t(format!("{p}.attention.{n}.weight"), vec![vh, vh]));
        }
        tensors.push(t(format!("{p}.feed_forward.w1.weight"), vec![vi, vh]));
        tensors.push(t(format!("{p}.feed_forward.w3.weight"), vec![vi, vh]));
        tensors.push(t(format!("{p}.feed_forward.w2.weight"), vec![vh, vi]));
    }
    tensors.push(t("pre_mm_projector_norm.weight".into(), vec![vh]));
    tensors.push(t("patch_merger.merging_layer.weight".into(), vec![vh, vh * merge * merge]));
    tensors.push(t("vision_language_adapter.w_in.weight".into(), vec![d, vh]));
    tensors.push(t("vision_language_adapter.w_out.weight".into(), vec![d, d]));
    m["config"] = Value::String(serde_json::to_string_pretty(&config).map_err(|e| Error(e.to_string()))?);
    m["tensors"] = Value::Array(tensors);
    manifest_random(&m.to_string(), out, MISTRAL_SEED, true, "Mistral Large vision-language model")
}

/// Nemotron 3.5 Embed's small model (`logitsmodel retrieval-vl`, not a case of the logits checks): Mistral 3's wrapper saved as its base model
/// (`Mistral3Model`: no name begins with `model.`) over a dense text model that reads both ways (four layers 512 wide, 4 query and 2 key-value heads of
/// 128, the release's YaRN rotary, a vocabulary of 4096, the head the embedding), beside a small Pixtral tower by transformers' names (two layers 640 wide
/// of ten heads of 64, wider than a patch's 588 values as the release's is, an MLP of 1,280, patches of 14 in blocks of 2 x 2) and the projector into the
/// text's width.
pub fn retrieval_vl_random(out: &Path) -> Result<()> {
    let (d, inter, layers, vocab, heads, kv, head) = (512u64, 1024u64, 4, 4096u64, 4u64, 2u64, 128u64);
    let text = json!({"architectures": ["Ministral3Model"], "model_type": "ministral3", "hidden_size": d, "intermediate_size": inter,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": head, "hidden_act": "silu", "is_causal": false,
        "pooling": "avg", "rms_norm_eps": 1e-5, "vocab_size": vocab, "max_position_embeddings": 262_144, "tie_word_embeddings": true,
        "sliding_window": null, "attention_dropout": 0.0,
        "rope_parameters": {"apply_yarn_scaling": false, "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0,
            "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384, "rope_theta": 1_000_000.0, "rope_type": "yarn", "type": "yarn"}});
    let vision = json!({"model_type": "pixtral", "hidden_size": 640, "intermediate_size": 1280, "num_hidden_layers": 2, "num_attention_heads": 10,
        "head_dim": 64, "hidden_act": "silu", "patch_size": 14, "image_size": 1540, "num_channels": 3, "attention_dropout": 0.0,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}});
    let config = json!({"architectures": ["Mistral3Model"], "model_type": "mistral3", "dtype": "bfloat16", "image_token_index": 4090, "is_causal": false,
        "pooling": "avg", "multimodal_projector_bias": false, "projector_hidden_act": "gelu", "spatial_merge_size": 2, "vision_feature_layer": -1,
        "tie_word_embeddings": true, "rope_theta": 1_000_000.0, "text_config": text, "vision_config": vision});
    let t = |n: String, shape: Vec<u64>| json!([n, "BF16", shape]);
    let mut tensors = vec![t("language_model.embed_tokens.weight".into(), vec![vocab, d]), t("language_model.norm.weight".into(), vec![d])];
    for l in 0..layers {
        let p = format!("language_model.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            tensors.push(t(format!("{p}.{n}.weight"), vec![d]));
        }
        for (n, shape) in [
            ("self_attn.q_proj", vec![heads * head, d]),
            ("self_attn.k_proj", vec![kv * head, d]),
            ("self_attn.v_proj", vec![kv * head, d]),
            ("self_attn.o_proj", vec![d, heads * head]),
            ("mlp.gate_proj", vec![inter, d]),
            ("mlp.up_proj", vec![inter, d]),
            ("mlp.down_proj", vec![d, inter]),
        ] {
            tensors.push(t(format!("{p}.{n}.weight"), shape));
        }
    }
    let m = json!({"config": config.to_string(), "tensors": tensors});
    manifest_random(&m.to_string(), out, RETRIEVAL_VL_SEED, true, "retrieval model")?;
    with_tower(out, &config, RETRIEVAL_VL_SEED ^ 1)
}

/// The seed of `retrieval_vl_random`'s draw.
pub const RETRIEVAL_VL_SEED: u64 = 0x2026_1007_0000_0035;

/// Nemotron 3.5's small vision-language model (the `nemotron-vl` case): `kcheck_nh::random`'s text model (four layers "M*ME", 2,688 wide) under the
/// omni wrapper beside a small RADIO tower of the release's layout and names (patches of 16 in blocks of 2 x 2, a table of 32 x 32 rows resized and cut
/// to the image, ten rows before the patches, two layers 256 wide of four heads of 64 and an MLP of 512, the tower's final LayerNorm, the projector's RMS
/// norm and two products into the text's width with relu2 between); its image token and two marks past the text's: the family's case, no release's.
pub fn nemotron_vl_random(out: &Path) -> Result<()> {
    let (vh, layers, patch, side, prefix, ph) = (256u64, 2, 16u64, 32u64, 10u64, 512u64);
    let text: Value = json!({"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 4,
        "hybrid_override_pattern": "M*ME", "vocab_size": 4096, "layer_norm_epsilon": 1e-5, "max_position_embeddings": 8192, "mamba_num_heads": 64,
        "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "n_routed_experts": 16, "num_experts_per_tok": 6, "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "moe_latent_size": null,
        "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "n_shared_experts": 1, "mlp_hidden_act": "relu2",
        "tie_word_embeddings": false, "eos_token_id": 2});
    let d = 2688u64;
    let config = json!({"architectures": ["NemotronH_Omni_Reasoning_V3"], "model_type": "nemotron_h_omni", "llm_config": text, "tie_word_embeddings": false,
        "eos_token_id": 2, "downsample_ratio": 0.5, "img_context_token": "<image>", "img_context_token_id": 4090, "patch_size": patch,
        "projector_hidden_size": ph, "ps_version": "v2", "sound_config": null, "vit_hidden_size": vh, "vision_final_layernorm": true,
        "norm_mean": [0.48145466, 0.4578275, 0.40821073], "norm_std": [0.26862954, 0.26130258, 0.27577711],
        "vision_config": {"model_type": "radio", "hidden_size": vh, "num_hidden_layers": layers, "num_attention_heads": 4, "mlp_ratio": 2.0,
            "hidden_act": "gelu", "layer_norm_eps": 1e-6, "qkv_bias": true, "patch_size": patch, "max_img_size": side * patch, "num_cls_tokens": 3,
            "num_registers": 7, "num_channels": 3, "use_swiglu_ffn": false, "min_num_patches": 256, "max_num_patches": 1024}});
    let at = "vision_model.radio_model.model";
    let mut tower: Vec<(String, Vec<u64>)> = vec![
        (format!("{at}.patch_generator.embedder.weight"), vec![vh, 3 * patch * patch]),
        (format!("{at}.patch_generator.pos_embed"), vec![1, side * side, vh]),
        (format!("{at}.patch_generator.cls_token.token"), vec![prefix, vh]),
    ];
    for l in 0..layers {
        let p = format!("{at}.blocks.{l}");
        for (n, shape) in [
            ("norm1.weight", vec![vh]),
            ("norm1.bias", vec![vh]),
            ("attn.qkv.weight", vec![3 * vh, vh]),
            ("attn.qkv.bias", vec![3 * vh]),
            ("attn.proj.weight", vec![vh, vh]),
            ("attn.proj.bias", vec![vh]),
            ("norm2.weight", vec![vh]),
            ("norm2.bias", vec![vh]),
            ("mlp.fc1.weight", vec![2 * vh, vh]),
            ("mlp.fc1.bias", vec![2 * vh]),
            ("mlp.fc2.weight", vec![vh, 2 * vh]),
            ("mlp.fc2.bias", vec![vh]),
        ] {
            tower.push((format!("{p}.{n}"), shape));
        }
    }
    tower.extend([
        ("vision_projector.vision_final_layernorm.weight".to_string(), vec![vh]),
        ("vision_projector.vision_final_layernorm.bias".to_string(), vec![vh]),
        ("mlp1.0.weight".to_string(), vec![4 * vh]),
        ("mlp1.1.weight".to_string(), vec![ph, 4 * vh]),
        ("mlp1.3.weight".to_string(), vec![d, ph]),
    ]);
    let text = serde_json::to_string_pretty(&config).map_err(|e| Error(e.to_string()))?;
    crate::kcheck_nh::random_vl(out, &text, &tower)
}

/// Hy4's vision-language layout's small model (`hy_v4_vl`, tencent/Hy4's wrapper): `hy4_random`'s text model under the wrapper's `text_config`, its
/// rotary the release's M-RoPE (sections 12, 10, 10 interleaved over its 32 angles), its tensors drawn as they were; after them a small vision tower of
/// the release's kind under `vit.` (patches of 16 pixels in blocks of 2 x 2, the patch stage a product with a bias and a table of 4 x 4 rows after the
/// dropped one resized by (size + 0.1) / 4, two layers 384 wide of 4 heads of 96 and an MLP of 512 over the whole image with no rotary, the merger's
/// RMS norm, its 2 x 2 and 1 x 1 convolutions into the text's 256 and its line end); its image's tokens 4090 (start), 4092 (pad), 4091 (end).
pub fn hy4_vl_random(out: &Path) -> Result<()> {
    let mut m: Value = serde_json::from_str(include_str!("../tests/fixtures/hy4_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let mut text: Value = match &m["config"] {
        Value::String(t) => serde_json::from_str(t).map_err(|e| Error(e.to_string()))?,
        c => c.clone(),
    };
    let d = text["hidden_size"].as_u64().unwrap_or(256);
    text["rope_parameters"] = json!({"rope_theta": 10000000, "rope_type": "default", "mrope_section": [12, 10, 10], "mrope_interleaved": true});
    if let Some(o) = text.as_object_mut() {
        o.remove("architectures");
    }
    let (vh, vi, layers, patch, merge) = (384u64, 512u64, 2, 16u64, 2u64);
    let config = json!({"architectures": ["HYV4VLForConditionalGeneration"], "model_type": "hy_v4_vl", "text_config": text,
        "image_start_token_id": 4090, "image_end_token_id": 4091, "image_token_id": 4092, "image_newline_token_id": 4093,
        "video_start_token_id": 4094, "video_end_token_id": 4095, "video_token_id": 4089,
        "vision_config": {"model_type": "hy_v4_vl", "hidden_size": vh, "intermediate_size": vi, "num_hidden_layers": layers, "num_attention_heads": 4,
            "num_key_value_heads": 4, "hidden_act": "gelu", "patch_size": patch, "spatial_merge_size": merge, "temporal_patch_size": 1, "num_channels": 3,
            "max_image_size": 64, "out_hidden_size": d, "text_hidden_size": d, "rms_norm_eps": 1e-05, "interpolate_mode": "bilinear",
            "add_patchemb_bias": true, "perceive_pre_norm": true, "perceive_post_norm": false, "remove_prenorm": true,
            "projector_type": "rmsnorm_mlp_adapter", "spatial_patch_size": 1, "cat_extra_token": 0, "learnable_mlp_pooling_size": 0,
            "rope_2d_percent": 1.0, "rope_2d_theta": 10000.0, "vision_full_attention": false}});
    let side = 64 / patch;
    let mut tensors: Vec<Value> = m["tensors"].as_array().cloned().unwrap_or_default();
    let t = |n: String, shape: Vec<u64>| json!([n, "BF16", shape]);
    tensors.push(t("vit.embeddings.patch_embedding.weight".into(), vec![vh, 3, patch, patch]));
    tensors.push(t("vit.embeddings.patch_embedding.bias".into(), vec![vh]));
    tensors.push(t("vit.embeddings.position_embedding.weight".into(), vec![side * side + 1, vh]));
    for l in 0..layers {
        let p = format!("vit.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            tensors.push(t(format!("{p}.{n}.weight"), vec![vh]));
            tensors.push(t(format!("{p}.{n}.bias"), vec![vh]));
        }
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.push(t(format!("{p}.self_attn.{n}.weight"), vec![vh, vh]));
            tensors.push(t(format!("{p}.self_attn.{n}.bias"), vec![vh]));
        }
        tensors.push(t(format!("{p}.mlp.dense_h_to_4h.weight"), vec![vi, vh]));
        tensors.push(t(format!("{p}.mlp.dense_h_to_4h.bias"), vec![vi]));
        tensors.push(t(format!("{p}.mlp.dense_4h_to_h.weight"), vec![vh, vi]));
        tensors.push(t(format!("{p}.mlp.dense_4h_to_h.bias"), vec![vh]));
    }
    tensors.push(t("vit.perceive.norm.weight".into(), vec![vh]));
    tensors.push(t("vit.perceive.proj.0.weight".into(), vec![d, vh, merge, merge]));
    tensors.push(t("vit.perceive.proj.0.bias".into(), vec![d]));
    tensors.push(t("vit.perceive.proj.2.weight".into(), vec![d, d, 1, 1]));
    tensors.push(t("vit.perceive.proj.2.bias".into(), vec![d]));
    tensors.push(t("vit.perceive.image_newline".into(), vec![d]));
    m["config"] = Value::String(serde_json::to_string_pretty(&config).map_err(|e| Error(e.to_string()))?);
    m["tensors"] = Value::Array(tensors);
    manifest_random(&m.to_string(), out, HY4_SEED, true, "Hy4 vision-language model")
}

/// AliceAI's small model (four layers 256 wide, a vocabulary of 4096, a head of its own; the first, second and fourth layers the Kimi delta attention,
/// two heads of 128 with each of q, k and v through its own convolution of 4 taps, the forget gate with no lower bound and both gates two products of
/// rank 128; the third a gated full attention of two heads of 256 over one key-value head, the rotary on a quarter of a head; every layer's
/// feed-forward 8 sigmoid-routed experts of 128 with a choice bias, 2 a token, beside a gated shared expert of 128; each block's input the depth mix
/// over groups of two layers, normed by one plus its weight; the first layer's attention with no mix of its own): the family's case, no release's.
/// Its head is drawn at half a head's width (the manifest's `head`), as the other cases held on choices'. The seed is the one of 256 tried
/// (0x2026_1130_0000_0a00 and the 255 after it) whose four routers' least gap on the rows its fixture holds is the widest, 1.46e-2: one other was
/// past `kindcheck::NEAR` (1.31e-2), the rest 1.1e-2 and under (`alices_draw_is_far_from_a_tie_on_the_rows_it_holds`). With eight layers no draw of
/// 96 was past it (5.4e-3 at the most).
pub fn alice_random(out: &Path) -> Result<()> {
    alice_draw(out, ALICE_SEED)
}

/// The seed of `alice_random`'s draw.
pub const ALICE_SEED: u64 = 0x2026_1130_0000_0a7d;

/// `alice_random` drawn from `seed` (not 0).
pub fn alice_draw(out: &Path, seed: u64) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/alice_tiny_manifest.json"), out, seed, false, "AliceAI model")
}

/// A small Qwen3.5-family text model (Qwen3_5ForCausalLM: three Gated DeltaNet layers and a gated full-attention one, 1024 wide, a vocabulary of 4096): the layout of Qwen3.8-27B and the releases of its family at 0.8B's widths.
/// Drawn by `manifest_random`'s rules, then the final norm's (1 + w) times `QWEN35_HEAD` (`head_scaled`): its head's logits that much smaller, which every row's
/// KL from a last-place difference goes as a power of. As first drawn, the GPU against itself (each prompt served alone against all 64 at once, its sums in another
/// order: `usercheck --ref --floor`) moved rows by KL 3.8e-5 at most (A10, 2026-11-26), past a tenth of the kind's bound (2.5e-5), and one row of 320 held to the
/// CPU reference was past the bound itself (2.6e-4, every operation of its sequence within its kind's bound: `kindcheck --sequence`); at 0.6, 0.7 and 0.75 the
/// floor was 6.2e-6, 1.1e-5 and 1.3e-5 at most, the worst row 4.7e-5, 7.8e-5 and 9.9e-5, kestrel's 2.8e-3, 4.7e-3 and 5.9e-3 (its threshold 1.5e-2). 0.7 kept
/// that floor a fifth of the bound and the levels' rows nearest their thresholds, and was the draw until 2026-12-05. Since then the reference's own noise
/// floor counts the Gated DeltaNet's rounding points (`LinearRounding::Stored`), and at 0.7 it was past a tenth of the bound (KL mean 1.02e-5 and max
/// 3.07e-5 against 1.0e-5 and 2.5e-5, `every_case_held_to_a_reference_is_well_conditioned`); at 0.65 its max was at the line (7.99e-6 and 2.48e-5), at
/// 0.6 it is 6.10e-6 and 1.81e-5, at 0.55 4.68e-6 and 1.40e-5. Other seeds at 0.7 gave 8.65e-6 to 1.45e-5 in the mean: the scale, not the seed, sets
/// it. 0.6 is the draw: the largest scale of those tried with both figures under three quarters of the tenth.
pub fn qwen35_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/qwen35_tiny_manifest.json"), out, 0x2026_1120_0000_0007, false, "Qwen3.5-family")?;
    head_scaled(out, "model.norm.weight", QWEN35_HEAD)
}

/// The Qwen3.5 layout's random model with its draft head (`kinds::MtpInput::Joined`): the `qwen35` case's, its tensors that case's to the bit (the same seed, the
/// same tensors first), and one MTP layer (a full attention and its MLP), its front and its final norm, each tensor at the shape its description says, drawn
/// after the model's by the same rules, the head's final norm scaled as the model's (`QWEN35_HEAD`: both read the one LM head).
pub fn qwen35_mtp_random(out: &Path) -> Result<()> {
    let m = with_head(include_str!("../tests/fixtures/qwen35_tiny_manifest.json"), |c| c["mtp_num_hidden_layers"] = 1.into())?;
    manifest_random(&m, out, 0x2026_1120_0000_0007, false, "Qwen3.5-family with its draft head")?;
    head_scaled(out, "model.norm.weight", QWEN35_HEAD)?;
    head_scaled(out, "mtp.norm.weight", QWEN35_HEAD)
}

/// The scale of `qwen35_random`'s final norm's (1 + w).
pub const QWEN35_HEAD: f32 = 0.6;

/// The scale of `minicpm_random`'s final norm's (1 + w): `qwen35_random`'s until 2026-12-05, kept when that draw's changed (this case's floor is
/// within a tenth of its bound at it, KL mean 9.08e-6 and max 1.95e-5 against 1.0e-5 and 2.5e-5).
pub const MINICPM_HEAD: f32 = 0.7;

/// The scale of `qwen35_wide_random`'s final norm's (1 + w).
pub const QWEN35_WIDE_HEAD: f32 = 0.85;

/// The checkpoint in `dir` with its (1 + w) norm `name`'s weights w made (1 + w) `f` - 1, rounded to bf16: the head's logits `f` times theirs.
fn head_scaled(dir: &Path, name: &str, f: f32) -> Result<()> {
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let mut names: Vec<String> = ck.names().map(str::to_string).collect();
    names.sort();
    let mut t: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    for n in &names {
        let (_, info) = ck.get(n).ok_or_else(|| Error(format!("{}: no tensor {n}", dir.display())))?;
        let mut raw = io(ck.read(n))?;
        if n == name {
            if info.dtype != "BF16" {
                return err(format!("{n}: {}, not bf16", info.dtype));
            }
            raw = raw
                .chunks_exact(2)
                .flat_map(|c| {
                    let w = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    let b = ((1.0 + w) * f - 1.0).to_bits();
                    (((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes()
                })
                .collect();
        }
        t.push((n.clone(), info.dtype.clone(), info.shape.clone(), raw));
    }
    if !names.iter().any(|n| n == name) {
        return err(format!("{}: no tensor {name}", dir.display()));
    }
    drop(ck);
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = t.iter().map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".to_string())], &refs)
}

/// A small model of the Qwen3.5 layout with experts (`Qwen3_5MoeForCausalLM`; tests/fixtures/qwen35moe_tiny_config.json: the family's config keys at 1024 wide and four layers, three
/// Gated DeltaNet and a gated full-attention one, each followed by 32 experts of which a token takes 10 and the gated shared expert): every tensor of its description at its
/// shape, its values by `manifest_random`'s rules for each kind of tensor.
pub fn qwen35moe_random(out: &Path) -> Result<()> {
    qwen35moe_draw(include_str!("../tests/fixtures/qwen35moe_tiny_config.json"), out, 1.0)
}

/// The Qwen3.5 layout with experts at its release's width (tests/fixtures/qwen35_configs.json's Qwen3.5-35B-A3B: 2,048 wide, experts of 512 neurons, 8 a token, the
/// shared expert of 512, its attention's and linear attention's heads, its kinds of layer in their order; a cut of fewer layers than its run of kinds up to the first full
/// attention, that run's last ones), `layers` layers of `experts` experts each, with the small case's vocabulary and rotation: drawn as `qwen35moe_random` draws its model. A model whose experts exceed a GPU's memory, for the expert cache's checks
/// (`logitsmodel qwen35moe DIR --real --layers L --experts E`; `storecheck`). `widths`: another release's config.json of the layout (or a recorded header whose
/// `config` is one: `--widths FILE`) whose widths and kinds of layer are taken in place of Qwen3.5-35B-A3B's.
pub fn qwen35moe_random_real(out: &Path, layers: usize, experts: usize, widths: Option<&str>) -> Result<()> {
    let js = |t: &str| serde_json::from_str::<Value>(t).map_err(|e| Error(e.to_string()));
    let mut c = js(include_str!("../tests/fixtures/qwen35moe_tiny_config.json"))?;
    let all = js(include_str!("../tests/fixtures/qwen35_configs.json"))?;
    // (a recorded header holds the config.json's text as its `config`)
    let given = widths.map(js).transpose()?.map(|v| match v.get("config").and_then(Value::as_str) {
        Some(t) => js(t),
        None => Ok(v),
    });
    let given = given.transpose()?;
    let rel = match &given {
        Some(v) => v.get("text_config").unwrap_or(v),
        None => all
            .get("Qwen/Qwen3.5-35B-A3B")
            .map(|v| v.get("text_config").unwrap_or(v))
            .ok_or_else(|| Error("no Qwen3.5-35B-A3B config in the fixtures".into()))?,
    };
    for k in [
        "hidden_size",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_experts_per_tok",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
    ] {
        c[k] = rel.get(k).cloned().ok_or_else(|| Error(format!("the release's config has no {k}")))?;
    }
    let kinds = rel["layer_types"].as_array().filter(|k| !k.is_empty()).ok_or_else(|| Error("the release's config has no layer_types".into()))?;
    (c["num_hidden_layers"], c["num_experts"]) = (json!(layers.max(1)), json!(experts.max(1)));
    // (a cut shorter than the release's run of kinds up to its first full attention takes that run's last layers, so that a cut of two holds both kinds of attention)
    let run = kinds.iter().position(|k| k == "full_attention").map_or(1, |p| p + 1);
    let skip = run.saturating_sub(layers.max(1));
    c["layer_types"] = Value::Array((0..layers.max(1)).map(|l| kinds[(l + skip) % kinds.len()].clone()).collect());
    // (its head at half the small case's scale, the logits' RMS about 0.5 as GLM-5.3's and Kimi-K3's random models draw them: at the small case's (RMS 1) a cut of two
    // layers moved its rows with no choice apart by KL mean 1.04e-5 against itself with its experts' sums in another order, past a tenth of the kind's bound;
    // `storecheck --floor`)
    qwen35moe_draw(&c.to_string(), out, 0.5)
}

/// `qwen35moe_random`'s model (with `real` (layers, experts): `qwen35moe_random_real`'s) with each layer's experts written as two stacked tensors
/// (`mlp.experts.gate_up_proj` [experts, 2 inter, in], `mlp.experts.down_proj` [experts, out, inter]), the form Qwen3.8-2.4T-A95B is released in: the same weights
/// to the bit (`stacked::restack`), as `logitsmodel qwen35moe DIR --stacked [--real --layers L --experts E]` makes it (the case `qwen35moe-st`: the stacked form
/// of the case's own model).
pub fn qwen35moe_stacked(out: &Path, real: Option<(usize, usize, Option<String>)>) -> Result<()> {
    let at = out.join("per-expert");
    match real {
        None => qwen35moe_random(&at)?,
        Some((layers, experts, widths)) => qwen35moe_random_real(&at, layers, experts, widths.as_deref())?,
    }
    let (named, _) = crate::runtime::describe::describe_dir(&at)?;
    let held = crate::runtime::describe::describe_stacked(&crate::runtime::config::ModelConfig::load(&at)?)?;
    crate::stacked::restack(&at, out, &named, &held)?;
    std::fs::remove_dir_all(&at).map_err(|e| Error(format!("{}: {e}", at.display())))
}

/// The Qwen3.5 layout with experts as Qwen3.8-2.4T-A95B has it, scaled down (the qwen38moe case): `qwen35moe_random`'s config with the release's ratios of
/// heads, 8 linear-attention value heads to a key head (2 key heads and 16 value heads, of 128 as released) and 16 query heads to a key-value head (16 heads
/// of 256 and 1), its 10 experts a token with the gated shared expert; drawn as `qwen35moe_random` draws its model.
pub fn qwen38moe_random(out: &Path) -> Result<()> {
    let mut c: Value = serde_json::from_str(include_str!("../tests/fixtures/qwen35moe_tiny_config.json")).map_err(|e| Error(e.to_string()))?;
    for (k, v) in [("linear_num_key_heads", 2), ("linear_num_value_heads", 16), ("num_attention_heads", 16), ("num_key_value_heads", 1)] {
        c[k] = v.into();
    }
    qwen35moe_draw(&c.to_string(), out, 1.0)
}

/// `qwen35moe_random`'s draw of the model of config `text`, its LM head `head` times the manifest's rule.
fn qwen35moe_draw(text: &str, out: &Path, head: f64) -> Result<()> {
    let d = crate::runtime::describe::describe(&serde_json::from_str(text).map_err(|e| Error(e.to_string()))?)?;
    let tensors = d
        .names()
        .into_iter()
        .map(|n| d.shapes.get(&n).map(|s| json!([n, "BF16", s])).ok_or_else(|| Error(format!("the description has no shape for {n}"))))
        .collect::<Result<Vec<Value>>>()?;
    manifest_random(
        &json!({"config": text, "tensors": tensors, "head": head}).to_string(),
        out,
        0x2026_1124_0000_0333,
        false,
        "Qwen3.5-family mixture of experts",
    )
}

/// A case that is another case's model in another stored form (the same weights): that case. `qwen35moe-st`: the Qwen3.5 layout with experts, each layer's
/// experts stacked in two tensors as Qwen3.8-2.4T-A95B is released (`qwen35moe_stacked`).
pub fn case_of_form(case: &str) -> &str {
    match case {
        "qwen35moe-st" => "qwen35moe",
        other => other,
    }
}

/// GLM-5.3's layout as a small random model (tests/fixtures/glm_moe_dsa_toy_config.json, `glm_moe_dsa`: four layers 256 wide of the latent attention, two heads
/// of 64 + 64 rotated channels, its indexer of 4 heads of 128 keeping 8 tokens and turning the first 64 of each key and query, its own in the first two layers
/// and shared in the last two; a dense MLP, then 16 experts of which a token takes 4 and the shared one): every tensor of its description at its shape, drawn as
/// GLM-5.3-Flash's random case is (`glm::random`): each matrix U(+-sqrt(3 / its columns)), the embedding U(-1, 1), the head at half the matrices' scale, the
/// norms' weights about 1, the indexer's key norm's bias and the choice bias small (the choice bias fp32, as released), bf16 else.
pub fn glm_dsa_random(out: &Path) -> Result<()> {
    glm_dsa_draw(out, GLM_DSA_SEED, false, false)
}

/// The seed of `glm_dsa_random`'s draw.
pub const GLM_DSA_SEED: u64 = 0x2026_1125_0000_0053;

/// GLM-5.3's layout as the release holds it, in FP8 (the glm-dsa-f8 case): `glm_dsa_random`'s config with the release's latent attention a head (heads of
/// 192 + 64 rotated channels, values of 256, the key-value latent of 512) in a model 512 wide with a query latent of 256, so that the scales of every
/// FP8 product span several blocks of 128 both ways and kv_b_proj's rows of a head cross its blocks; its quantization_config the release's (fp8, e4m3,
/// blocks of 128 x 128, the head left out). Every matrix the description names FP8 (`Described::scales`: the attention's q_a, q_b, kv_a, kv_b and o, the
/// indexer's wq_b and wk, the dense MLP's, the experts' and the shared expert's) is E4M3 with its fp32 block scales (`X.weight_scale_inv`), each block's
/// scale its largest magnitude over 448 and each value the E4M3 nearest it over that scale (`glm::random`'s FP8 experts); the rest as `glm_dsa_random`'s.
pub fn glm_dsa_f8_random(out: &Path) -> Result<()> {
    glm_dsa_draw(out, GLM_DSA_SEED, true, false)
}

/// GLM-5.3's layout with its draft head, as the release has it (the draftcheck cases `glm-dsa` and `glm-dsa-f8`): `glm_dsa_random`'s model (`fp8`:
/// `glm_dsa_f8_random`'s) to the bit, and one MTP layer after its layers (`num_nextn_predict_layers` 1: a latent attention with an indexer of its own and
/// the experts, on a plain residual, the head's two norms, eh_proj and its final norm), every tensor of the head drawn after the model's by the same rules.
pub fn glm_dsa_mtp_random(out: &Path, fp8: bool) -> Result<()> {
    glm_dsa_draw(out, GLM_DSA_SEED, fp8, true)
}

/// `glm_dsa_random` (`fp8`: `glm_dsa_f8_random`; `mtp`: with its draft head, `glm_dsa_mtp_random`) drawn from `seed` (not 0).
pub fn glm_dsa_draw(out: &Path, seed: u64, fp8: bool, mtp: bool) -> Result<()> {
    glm_dsa_drawn(out, seed, fp8, mtp, false)
}

/// `glm_dsa_random`'s model with near ties its indexers' head weights decide (`logitsmodel glm-dsa DIR --ties`): every tensor drawn as that model's, then in
/// each indexer of its own the second head's queries made the first's (the second query rows of `wq_b` the first's), its head weights the first's times
/// -(1 - 2^-6) (each rounded to bf16), the third's a 64th of their draw and the fourth's 0. The first two heads' scores then cancel but for a 64th (c = w0 + w1),
/// which the third's, of its own size, competes with: a pick decided by c, which bf16 head weights move by some tenth of it (each rounded by up to 2^-9 of
/// itself) and fp32 ones by some 2^-18. The case for an indexer's head weights in fp32 (kernels/mla.cu `small_linear_f32`; `kindcheck glm-dsa --dir DIR`).
pub fn glm_dsa_ties(out: &Path) -> Result<()> {
    glm_dsa_drawn(out, GLM_DSA_SEED, false, false, true)
}

/// The GLM layout with a looped run (the glm-looped case; a made-up model, no release's): GLM-5.3's small config (`glm_dsa_random`'s) with its layers 1
/// and 2 run twice over the same weights, keys and values a pass, the final norm between the passes (`kinds::Looped`), as its manifest says by a key of
/// Glyd's own (tests/fixtures/glm_looped_tiny_manifest.json, `describe::TEST_LOOPED_KEY`, which a development build alone reads). Its tensors are the
/// layout's with no loop, each once, drawn by `glm_dsa_random`'s rules on a seed of its own (`GLM_LOOPED_SEED`).
pub fn glm_looped_random(out: &Path) -> Result<()> {
    let m: Value = serde_json::from_str(include_str!("../tests/fixtures/glm_looped_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let cfg: Value = serde_json::from_str(m["config"].as_str().ok_or_else(|| Error("glm_looped_tiny_manifest.json: no config".into()))?)
        .map_err(|e| Error(format!("glm_looped_tiny_manifest.json: {e}")))?;
    glm_drawn(cfg, out, GLM_LOOPED_SEED, false, false, "the GLM layout with a looped run")
}

/// The seed of `glm_looped_random`'s draw.
pub const GLM_LOOPED_SEED: u64 = 0x2026_1202_0000_0552;

fn glm_dsa_drawn(out: &Path, seed: u64, fp8: bool, mtp: bool, ties: bool) -> Result<()> {
    let mut cfg: Value = serde_json::from_str(include_str!("../tests/fixtures/glm_moe_dsa_toy_config.json")).map_err(|e| Error(e.to_string()))?;
    if mtp {
        cfg["num_nextn_predict_layers"] = json!(1);
    }
    if fp8 {
        let wide = [
            ("hidden_size", 512),
            ("q_lora_rank", 256),
            ("kv_lora_rank", 512),
            ("qk_nope_head_dim", 192),
            ("head_dim", 192),
            ("qk_head_dim", 256),
            ("v_head_dim", 256),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 4),
        ];
        for (k, v) in wide {
            cfg[k] = json!(v);
        }
        cfg["quantization_config"] = json!({"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128], "modules_to_not_convert": ["lm_head", "model.embed_tokens"]});
    }
    glm_drawn(cfg, out, seed, fp8, ties, if fp8 { "GLM-5.3's layout in FP8 as released" } else { "GLM-5.3's layout" })
}

/// A random model of the GLM layout's config `cfg` (`glm_dsa_random`'s rules; `fp8`: its matrices E4M3 with their block scales; `ties`: its indexers'
/// head weights near ties, `ties_of_head_weights`), drawn from `seed` (not 0) into `out`; `what` names it in the line it prints.
fn glm_drawn(cfg: Value, out: &Path, seed: u64, fp8: bool, ties: bool, what: &str) -> Result<()> {
    let text = serde_json::to_string_pretty(&cfg).map_err(|e| Error(e.to_string()))?;
    let d = crate::runtime::describe::describe(&cfg)?;
    if seed == 0 {
        return err("a seed of 0 draws nothing but zeros");
    }
    if fp8 && d.scales.is_empty() {
        return err("GLM-5.3's description in FP8 names no FP8 matrix");
    }
    let mut r = seed;
    let mut uni = move |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    let bf = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    };
    // (E4M3: a value rounded to it, then its byte)
    let code: std::collections::HashMap<u32, u8> =
        (0..=255u8).filter(|b| !glyd_gpu::fp8::E4M3[*b as usize].is_nan()).map(|b| (glyd_gpu::fp8::E4M3[b as usize].to_bits(), b)).collect();
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    // (an FP8 matrix's scales are drawn with it; a draft head's tensors after the model's, so that the model is the one without a head to the bit)
    let scales: std::collections::BTreeSet<&String> = d.scales.values().collect();
    let head: std::collections::BTreeSet<String> = d.mtp.iter().flat_map(|(b, o)| b.iter().flatten().chain(o)).flat_map(|(_, s)| s.names()).collect();
    let (model, own): (Vec<String>, Vec<String>) = d.names().into_iter().filter(|n| !scales.contains(n)).partition(|n| !head.contains(n));
    for name in model.into_iter().chain(own) {
        let shape = d.shapes.get(&name).cloned().ok_or_else(|| Error(format!("GLM-5.3's description has no shape for {name}")))?;
        let n: usize = shape.iter().product();
        let a = (3.0 / *shape.last().unwrap_or(&1) as f32).sqrt();
        let (lo, hi) = if name.ends_with("e_score_correction_bias") {
            (0.0, 0.1)
        } else if name.ends_with("k_norm.bias") {
            (-0.1, 0.1)
        } else if name.ends_with("norm.weight") || name.ends_with("layernorm.weight") {
            (0.9, 1.1)
        } else if name == d.embed {
            (-1.0, 1.0)
        } else if d.head.as_ref() == Some(&name) {
            (-0.5 * a, 0.5 * a)
        } else {
            (-a, a)
        };
        if let (Some(sn), &[rows, cols]) = (d.scales.get(&name), &shape[..]) {
            let w: Vec<f32> = (0..n).map(|_| uni(lo, hi)).collect();
            let (gr, gc) = (rows.div_ceil(128), cols.div_ceil(128));
            let mut sc = vec![0f32; gr * gc];
            for (i, x) in w.iter().enumerate() {
                let b = &mut sc[(i / cols) / 128 * gc + (i % cols) / 128];
                *b = b.max(x.abs() / 448.0);
            }
            let q: Vec<u8> =
                w.iter().enumerate().map(|(i, x)| code[&crate::cpu_fp4::e4m3_round(x / sc[(i / cols) / 128 * gc + (i % cols) / 128]).to_bits()]).collect();
            tensors.push((name.clone(), "F8_E4M3", vec![rows as u64, cols as u64], q));
            tensors.push((sn.clone(), "F32", vec![gr as u64, gc as u64], sc.iter().flat_map(|x| x.to_le_bytes()).collect()));
            continue;
        }
        let (dtype, bytes): (&str, Vec<u8>) = if name.ends_with("e_score_correction_bias") {
            ("F32", (0..n).flat_map(|_| uni(lo, hi).to_le_bytes()).collect())
        } else {
            ("BF16", (0..n).flat_map(|_| bf(uni(lo, hi)).to_le_bytes()).collect())
        };
        tensors.push((name, dtype, shape.iter().map(|&x| x as u64).collect(), bytes));
    }
    if ties {
        ties_of_head_weights(&mut tensors)?;
    }
    io(std::fs::create_dir_all(out))?;
    io(std::fs::write(out.join("config.json"), text))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: a random model of {what}, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// `glm_dsa_ties`' edit of a drawn model's indexers (bf16 tensors, `glm_dsa_drawn`'s list): in each `wq_b` the second head's rows the first's, in each
/// `weights_proj` the second row the first's times -(1 - 2^-6), the third a 64th of its own and the fourth 0.
fn ties_of_head_weights(tensors: &mut [(String, &str, Vec<u64>, Vec<u8>)]) -> Result<()> {
    let bf = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    let to = |x: f32| ((crate::runtime::reference::bf16(x).to_bits() >> 16) as u16).to_le_bytes();
    let mut edited = 0;
    for (name, dtype, shape, bytes) in tensors.iter_mut() {
        let (wq, weights) = (name.ends_with("indexer.wq_b.weight"), name.ends_with("indexer.weights_proj.weight"));
        if !(wq || weights) {
            continue;
        }
        let (rows, cols) = match &shape[..] {
            &[r, c] if *dtype == "BF16" => (r as usize, c as usize),
            _ => return err(format!("{name}: a bf16 matrix to make ties in, not {dtype} {shape:?}")),
        };
        let row = cols * 2;
        if wq {
            // (heads of rows / 4 rows: the toy's four heads)
            let head = rows / 4 * row;
            let (first, rest) = bytes.split_at_mut(head);
            rest[..head].copy_from_slice(first);
        } else {
            if rows != 4 {
                return err(format!("{name}: {rows} head weights, where the ties are made in four"));
            }
            for c in 0..cols {
                let w0 = bf(&bytes[c * 2..]);
                let w2 = bf(&bytes[2 * row + c * 2..]);
                bytes[row + c * 2..][..2].copy_from_slice(&to(-w0 * (1.0 - 1.0 / 64.0)));
                bytes[2 * row + c * 2..][..2].copy_from_slice(&to(w2 / 64.0));
                bytes[3 * row + c * 2..][..2].copy_from_slice(&[0, 0]);
            }
        }
        edited += 1;
    }
    if edited == 0 || edited % 2 != 0 {
        return err(format!("{edited} indexer matrices to make ties in, where each indexer of its own has two"));
    }
    Ok(())
}

/// MiniCPM-V's small model, its text model alone, in the release's layout (MiniCPM-OCR's wrapper, `minicpm_ocr`): `qwen35_random`'s text model (three Gated
/// DeltaNet layers and a gated full attention, 1,024 wide, the head the embedding) under `model.language_model.`, beside a tensor of the vision tower and one
/// of the merger, which the description leaves (its config names no image token, so no tower is read: MiniCPM-OCR's is the 4.6 class's, `minicpm_ocr`
/// below for its images); the final norm's (1 + w) times `MINICPM_HEAD`. The family's case, no release's.
pub fn minicpm_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/minicpm_tiny_manifest.json"), out, MINICPM_SEED, false, "MiniCPM-V model")?;
    head_scaled(out, "model.language_model.norm.weight", MINICPM_HEAD)
}

/// The seed of `minicpm_random`'s draw.
pub const MINICPM_SEED: u64 = 0x2026_1201_0000_0047;

/// MiniCPM-V 4.7's small model for its images (`logitsmodel minicpm-v`, not a case of the logits checks): `minicpm_random`'s text model under the
/// 4.7 wrapper (canvas M-RoPE, the image's marks at ids past the tokens of a servable model's tokenizer, its newline the tokenizer's), then a small
/// vision tower of the kind after its text tensors: patches of 14 pixels, a table of 70 x 70 places, three plain layers 128 wide, the window merge
/// after the second, the merger into the text's width.
pub fn minicpm_v_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/minicpm_v_tiny_manifest.json"), out, MINICPM_SEED, false, "MiniCPM-V model")?;
    head_scaled(out, "model.language_model.norm.weight", MINICPM_HEAD)
}

/// MiniCPM-OCR's small model for its images (`logitsmodel minicpm-ocr`, not a case of the logits checks): `minicpm_v_random`'s text model and tower
/// under the OCR wrapper (`minicpm_ocr`: the 4.6 class, the "4x" mode, so the window merge's tensors are in the checkpoint and left by name; the
/// image's tokens at their places in the sequence on the text's plain rotary; no marks in the config, the tokenizer's), drawn from a seed of its own.
pub fn minicpm_ocr_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/minicpm_ocr_tiny_manifest.json"), out, MINICPM_OCR_SEED, false, "MiniCPM-OCR model")?;
    head_scaled(out, "model.language_model.norm.weight", MINICPM_HEAD)
}

/// The seed of `minicpm_ocr_random`'s draw.
pub const MINICPM_OCR_SEED: u64 = 0x2026_1218_0000_0174;

/// GLM-5.3's small model for its images (`logitsmodel glm-vl`, not a case of the logits checks): `glm::random`'s text model (the toy's shape, bf16)
/// under the release's wrapper with a vision tower of GLM-5.3's kind after its text tensors: patches of 14 pixels two frames deep, two layers 128 wide
/// (two heads of 64, an MLP of 256 clamped at 10), the 2 x 2 convolution into the text's 256 and the merger of 512; the image's marks and token at ids
/// of the toy's vocabulary. The tower's weights U(+-sqrt(3 / columns)), its norms' 0.9 to 1.1 and its biases +-0.1, from a seed of its own.
pub fn glm_vl_random(out: &Path) -> Result<()> {
    crate::glm::random(out, false, None)?;
    let path = out.join("config.json");
    let mut c: Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(e.to_string()))?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(256);
    c["vision_config"] = json!({"attention_bias": true, "attention_dropout": 0.0, "depth": 2, "hidden_act": "silu", "hidden_size": 128, "image_size": 448,
        "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 256, "model_type": "glm5_next_vision", "num_heads": 2, "out_hidden_size": d,
        "patch_size": 14, "projection_intermediate_size": 512, "rms_norm_eps": 1e-05, "spatial_merge_size": 2, "swiglu_limit": 10.0,
        "temporal_patch_size": 2});
    for (k, v) in [
        ("image_token_id", 2040),
        ("video_token_id", 2041),
        ("image_start_token_id", 2042),
        ("image_end_token_id", 2043),
        ("video_start_token_id", 2044),
        ("video_end_token_id", 2045),
    ] {
        c[k] = json!(v);
    }
    with_tower(out, &c, GLM_VL_SEED)
}

/// The small model in `out` (a text model as its case draws it) given the config `c`, which describes a vision tower beside it: the tower's tensors (and
/// its projector's) drawn after the text's from `seed`, weights U(+-sqrt(3 / columns)), norms' 0.9 to 1.1 and biases +-0.1, and the config written.
fn with_tower(out: &Path, c: &Value, seed: u64) -> Result<()> {
    let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
    let text = serde_json::to_string_pretty(c).map_err(|e| Error(e.to_string()))?;
    let d = crate::runtime::describe::describe(c)?;
    let roles = d.vision.as_ref().ok_or_else(|| Error("the small model's config describes no tower".into()))?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(out).map_err(|e| Error(e.to_string()))?;
    let mut tensors: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    for n in ck.names().map(str::to_string).collect::<Vec<_>>() {
        let (_, t) = ck.get(&n).ok_or_else(|| Error(format!("no tensor {n}")))?;
        let (dtype, shape) = (t.dtype.clone(), t.shape.clone());
        tensors.push((n.clone(), dtype, shape, ck.read(&n).map_err(|e| Error(e.to_string()))?));
    }
    drop(ck);
    let mut r = seed;
    let mut uni = |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    // (the one matrix a release stores wider than bf16: MiniMax-M3.1's patches')
    let wide = d.tower.as_ref().is_some_and(|t| matches!(t.embed, crate::runtime::kinds::PatchEmbed::LinearNorm { .. }));
    for (role, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
        let crate::runtime::describe::Source::Tensor(name) = src else { return err(format!("{src:?}: not one tensor")) };
        let shape = d.shapes.get(name).ok_or_else(|| Error(format!("{name}: no shape")))?;
        let n: usize = shape.iter().product();
        let cols = shape.iter().skip(1).product::<usize>().max(1);
        let (lo, hi) = if name.ends_with("norm.weight")
            || name.ends_with("layrnorm.weight")
            || name.ends_with("norm0.weight")
            || name.ends_with("norm1.weight")
            || name.ends_with("norm2.weight")
            || name.ends_with("layernorm.weight")
            || name.ends_with("layer_norm.weight")
            || name.ends_with("layer_norm1.weight")
            || name.ends_with("layer_norm2.weight")
            || name.contains(".connector.ln_")
            || name.ends_with(".neck.1.weight")
            || name.ends_with(".neck.3.weight")
            || (name.contains(".backbone.") && name.contains(".ln_") && name.ends_with(".weight"))
            || (name.starts_with("vision_model.") && name.contains("ln_") && name.ends_with(".weight"))
            || (name.starts_with("vision_encoder.") && (name.contains(".norm_") || name.contains(".ln_q.")) && name.ends_with(".weight"))
            || name.ends_with("q_norm.weight")
            || name.ends_with("k_norm.weight")
        {
            (0.9, 1.1)
        } else if name.ends_with(".bias") || name.ends_with("in_proj_bias") || name.ends_with(".router_bias") {
            (-0.1, 0.1)
        } else if name.ends_with(".gamma") {
            // (a layer scale)
            (0.2, 0.6)
        } else {
            let a = (3.0 / cols as f32).sqrt();
            (-a, a)
        };
        let shape: Vec<u64> = shape.iter().map(|&x| x as u64).collect();
        if wide && role == "patch" {
            let w: Vec<u8> = (0..n).flat_map(|_| uni(lo, hi).to_le_bytes()).collect();
            tensors.push((name.clone(), "F32".into(), shape, w));
            continue;
        }
        let w: Vec<u16> = (0..n)
            .map(|_| {
                let b = uni(lo, hi).to_bits();
                ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
            })
            .collect();
        tensors.push((name.clone(), "BF16".into(), shape, crate::weights::as_bytes(&w).to_vec()));
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, t, s, b)| (n.as_str(), t.as_str(), s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    io(std::fs::write(out.join("config.json"), text))
}

/// The seed of `glm_vl_random`'s tower.
pub const GLM_VL_SEED: u64 = 0x2026_1218_0000_0175;

/// The Qwen-VL tower of a small model whose text is `out` wide (`with_tower`): two blocks 128 wide (two heads of 64, an MLP of 256), patches of 16 pixels two
/// frames deep in blocks of 2 x 2, a position table of 48 a side.
fn small_vl_tower(kind: &str, out: usize) -> Value {
    json!({"model_type": kind, "deepstack_visual_indexes": [], "depth": 2, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 128, "in_channels": 3,
        "initializer_range": 0.02, "intermediate_size": 256, "num_heads": 2, "num_position_embeddings": 2304, "out_hidden_size": out, "patch_size": 16,
        "spatial_merge_size": 2, "temporal_patch_size": 2})
}

/// The config.json of the model in `dir`.
fn config_of(dir: &Path) -> Result<Value> {
    let p = dir.join("config.json");
    let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// Ling 3's small model for its images (`logitsmodel ling-vl`, not a case of the logits checks): `ling_random`'s text model under the release's wrapper
/// (`bailing_moe_v3_vl`) with its tower, the Qwen-VL one whose merger is a LayerNorm alone (`disable_merger_proj`), and the projector beside it
/// (`linear_proj`, the text's 256 wide); the image's marks and token at ids of the vocabulary.
pub fn ling_vl_random(out: &Path) -> Result<()> {
    ling_random(out)?;
    let mut text = config_of(out)?;
    let d = text["hidden_size"].as_u64().unwrap_or(256);
    if let Some(m) = text.as_object_mut() {
        m.remove("architectures");
    }
    // (`out_hidden_size` is the merger's row in the release's config, which its code does not read)
    let mut tower = small_vl_tower("qwen3_moe_vit", 4 * 128);
    tower["disable_merger_proj"] = json!(true);
    let c = json!({"architectures": ["BailingMoeV3VLForConditionalGeneration"], "model_type": "bailing_moe_v3_vl", "dtype": "bfloat16",
        "tie_word_embeddings": false, "image_token_id": 4000, "video_token_id": 4001, "vision_start_token_id": 4002, "vision_end_token_id": 4003,
        "video_start_token_id": 4004, "video_end_token_id": 4005, "text_config": text, "vision_config": tower});
    debug_assert_eq!(d, 256);
    with_tower(out, &c, LING_VL_SEED)
}

/// The seed of `ling_vl_random`'s tower.
pub const LING_VL_SEED: u64 = 0x2026_1223_0000_0061;

/// Intern-S2-Mobius's small model for its images (`logitsmodel intern-vl`, not a case of the logits checks): `intern_random`'s text model with the
/// Qwen-VL tower the release has beside it, its merger into the text's 1,024.
pub fn intern_vl_random(out: &Path) -> Result<()> {
    intern_random(out)?;
    let mut c = config_of(out)?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(1024) as usize;
    c["vision_config"] = small_vl_tower("interns2_mobius", d);
    with_tower(out, &c, INTERN_VL_SEED)
}

/// The seed of `intern_vl_random`'s tower.
pub const INTERN_VL_SEED: u64 = 0x2026_1223_0000_0152;

/// Granite Docling's small model for its pages (`logitsmodel docling-vl`, not a case of the logits checks): `granite_docling_random`'s text model with a
/// small tower of the release's kind, its connector's two routes and its router: tiles of 64 pixels in patches of 16, four plain layers 128 wide, rows of
/// a tile's 2 x 2 blocks by the coarse route and of its 4 x 4 patches by the fine one, a tap after each of the first three layers.
pub fn docling_vl_random(out: &Path) -> Result<()> {
    granite_docling_random(out)?;
    let mut c = config_of(out)?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(512);
    c["density_router_hidden_size"] = json!(16);
    c["vision_config"] = json!({"model_type": "granite_docling_vision", "deepstack_visual_indexes": [0, 1, 2], "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 128, "image_size": 64, "intermediate_size": 256, "layer_norm_eps": 1e-6, "num_attention_heads": 2, "num_channels": 3,
        "num_hidden_layers": 4, "out_hidden_size": d, "patch_size": 16, "scale_factor": 2, "use_fine_route": true});
    with_tower(out, &c, DOCLING_VL_SEED)
}

/// Cosmos3-Edge's small model for its images (`logitsmodel cosmos-vl`, not a case of the logits checks): `cosmos_random`'s text model with a small tower
/// of the release's kind and its projector: patches of 16 pixels in blocks of 2 x 2, the learned table of 16 x 16 places, two layers 128 wide whose MLP's
/// 304 neurons are no multiple of the products' step, as the release's 4,304 are none, and 256 neurons into the text's width. One file holds it.
pub fn cosmos_vl_random(out: &Path) -> Result<()> {
    cosmos_random(out)?;
    let mut c = config_of(out)?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(512);
    c["vision_config"] = json!({"model_type": "cosmos3_edge_vision", "hidden_act": "gelu_pytorch_tanh", "hidden_size": 128, "intermediate_size": 304,
        "layer_norm_eps": 1e-6, "num_attention_heads": 2, "num_channels": 3, "num_hidden_layers": 2, "num_patches": 256, "patch_size": 16,
        "spatial_merge_size": 2});
    c["projector_hidden_size"] = json!(256);
    // (the release's ids, 18 to 21, are among the tokens the small servable models' byte tokenizer has)
    for (id, at) in [("image_token_id", 4000), ("video_token_id", 4001), ("vision_start_token_id", 4002), ("vision_end_token_id", 4003)] {
        c[id] = json!(at);
    }
    c["projector_config"] = json!({"model_type": "cosmos3_edge_projector", "input_hidden_size": 128, "merger_intermediate_size": 256,
        "out_hidden_size": d, "spatial_merge_size": 2, "use_postshuffle_norm": false});
    with_tower(out, &c, COSMOS_VL_SEED)?;
    // (the text model's own shard and the index that names it: every tensor is in the one file now)
    let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", out.display())));
    io(std::fs::remove_file(out.join("model.safetensors.index.json")))?;
    io(std::fs::remove_dir_all(out.join("transformer")))
}

/// Inkling 2's small model for its images (`logitsmodel inkling2-vl`, not a case of the logits checks): `inkling2_mini_random`'s text model with a small
/// tower of the release's kind: patches of 20 pixels in squares of 2 x 2, the learned table of 32 x 32 places, the class row, two layers 128 wide of
/// heads of 64 with their layer scales, and 256 neurons with no bias into the text's width.
pub fn inkling2_vl_random(out: &Path) -> Result<()> {
    inkling2_mini_random(out)?;
    let mut c = config_of(out)?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(256);
    c["image_token_id"] = json!(4090);
    c["vision_config"] = json!({"model_type": "inkling2_vision", "text_hidden_size": d, "temporal_patch_size": 2, "native_patch_size": 20,
        "adapter_merge_size": 2, "projection_hidden_dim": 256, "projector_bias": false, "hidden_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 2, "mlp_ratio": 2.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-5});
    with_tower(out, &c, INKLING2_VL_SEED)
}

/// Step 5's small model for its images (`logitsmodel step5-vl`, not a case of the logits checks): `step5_random`'s text model with a small tower of the
/// release's kind: an overview of 224 pixels and crops of 112, patches of 14, two layers 128 wide of heads of 64 with their layer scales, and the two
/// convolutions into 256 and 512 channels before the product into the text's width.
pub fn step5_vl_random(out: &Path) -> Result<()> {
    step5_random(out)?;
    let mut c = config_of(out)?;
    c["image_token_id"] = json!(4001);
    (c["image_token_len"], c["patch_token_len"]) = (json!(16), json!(4));
    c["vision_config"] = json!({"model_type": "perception_encoder", "image_size": 224, "patch_size": 14, "width": 128, "layers": 2, "heads": 2,
        "mlp_ratio": 2.0, "pool_type": "none", "output_dim": null, "use_cls_token": false, "ls_init_value": 0.1, "use_ln_post": false,
        "hidden_act": "quick_gelu"});
    with_tower(out, &c, STEP5_VL_SEED)
}

/// dots3.note's small model for its images (`logitsmodel dots-vl`, not a case of the logits checks): `dots3_random`'s text model with a small tower of the
/// release's kind: patches of 14, four layers 128 wide of two heads of 64, the first two with an MLP of 256, the others of 4 and 8 routed experts of 192
/// neurons (no whole number of the products' steps, as the release's 2,112 is none), two a patch, and the adapter into the text's width.
pub fn dots_vl_random(out: &Path) -> Result<()> {
    dots3_random(out)?;
    let mut c = config_of(out)?;
    let d = c["hidden_size"].as_u64().unwrap_or(256);
    c["image_token_id"] = json!(4090);
    c["vision_config"] = json!({"embed_dim": 128, "hidden_size": d, "intermediate_size": 256, "moe_intermediate_size": 192, "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_channels": 3, "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 1, "rms_norm_eps": 1e-5,
        "use_bias": false, "use_qk_norm": true, "is_causal": false, "post_norm": true, "pre_pixel_shuffle": true, "pyramid_num_routed": [-1, -1, 4, 8],
        "capacity_factor": 2, "router_scoring_func": "sigmoid", "router_scale": 1.0, "adapter_type": "patch_merger", "adapter_in_dim": 128,
        "adapter_out_dim": d, "adapter_merge_size": 2});
    with_tower(out, &c, DOTS_VL_SEED)
}

/// Kimi-K3's small model for its images (`logitsmodel kimi-vl`, not a case of the logits checks): `kimi_ref::random`'s text model with a small tower of the
/// release's kind: patches of 14 in blocks of 2 x 2, a learned table of 16 x 16 places, two layers 128 wide of two heads of 128 (their products 256 wide,
/// not the tower's 128, as the release's 1,536 beside 1,024), no bias, and the projector's 512 neurons into the text's width with a norm after it.
pub fn kimi_vl_random(out: &Path) -> Result<()> {
    crate::kimi_ref::random(out, 1, true, 8)?;
    let mut c = config_of(out)?;
    let d = c["text_config"]["hidden_size"].as_u64().unwrap_or(256);
    c["media_placeholder_token_id"] = json!(4090);
    c["vision_config"] = json!({"activation_func": "gelu_pytorch_tanh", "attn_bias": false, "init_pos_emb_height": 16, "init_pos_emb_time": 4,
        "init_pos_emb_width": 16, "linear_bias": false, "merge_kernel_size": [2, 2], "merge_type": "sd2_tpool", "mlp_type": "mlp2",
        "mm_hidden_size": 128, "mm_projector_type": "patchmergerv2", "norm_type": "rmsnorm", "patch_embed_proj_bias": false, "patch_size": 14,
        "pos_emb_interpolation_mode": "bilinear", "pos_emb_type": "divided_fixed", "projector_hidden_act": "gelu", "projector_ln_eps": 1e-5,
        "qkv_hidden_size": 256, "text_hidden_size": d, "vt_hidden_size": 128, "vt_intermediate_size": 256, "vt_num_attention_heads": 2,
        "vt_num_hidden_layers": 2});
    with_tower(out, &c, KIMI_VL_SEED)
}

/// MiniMax-M3.1's small model for its images (`logitsmodel minimax-vl`, not a case of the logits checks): `minimax_random`'s text model with a small tower of
/// the release's kind: patches of 14 two frames deep in blocks of 2 x 2, their matrix stored in f32 as the release's is, two layers 1,280 wide of 16
/// heads of 80 (the release's: wider than a patch's 1,176 values, 13 frequencies an axis and two channels of a head not turned) with an MLP of 1,280, and
/// the two MLPs of 256 neurons into the text's width.
pub fn minimax_vl_random(out: &Path) -> Result<()> {
    minimax_random(out)?;
    let mut c = config_of(out)?;
    let frames = json!({"image_token_compression_method": "patch_merge", "spatial_merge_size": 2, "temporal_patch_size": 2});
    c["image_token_index"] = json!(4090);
    (c["projector_hidden_size"], c["projector_hidden_act"], c["multimodal_projector_bias"]) = (json!(256), json!("gelu"), json!(true));
    (c["process_image_mode"], c["vision_feature_layer"], c["vision_feature_select_strategy"]) = (json!("dynamic_res"), json!(-1), json!("full"));
    c["img_token_compression_config"] = frames.clone();
    c["vision_config"] = json!({"hidden_size": 1280, "num_attention_heads": 16, "num_hidden_layers": 2, "intermediate_size": 1280, "patch_size": 14,
        "position_embedding_type": "rope", "rope_mode": "3d", "rope_theta": 10000.0, "attention_dropout": 0.0, "hidden_act": "gelu",
        "layer_norm_eps": 1e-5, "model_type": "clip_vision_model", "num_channels": 3, "img_token_compression_config": frames});
    with_tower(out, &c, MINIMAX_VL_SEED)
}

/// The config of Unlimited OCR's small model for its images (`unlimited_vl_random`): the small text model's of the first release, or of the second (`second`),
/// with the releases' towers in small: one of two layers 128 wide of two heads, the first over windows and the second over the whole square, brought down to
/// 128 channels; and one of two layers 128 wide of two heads after it. The squares are the releases', 1,024 pixels and 640.
pub fn unlimited_vl_config(second: bool) -> Value {
    let manifest = match second {
        true => include_str!("../tests/fixtures/unlimited_ocr_2_tiny_manifest.json"),
        false => include_str!("../tests/fixtures/unlimited_ocr_tiny_manifest.json"),
    };
    let text = |v: &Value| v.as_str().map(str::to_string).unwrap_or_default();
    let mut c: Value = serde_json::from_str::<Value>(manifest).and_then(|m| serde_json::from_str(&text(&m["config"]))).unwrap_or(Value::Null);
    if !second {
        c["image_token_id"] = json!(4000);
    }
    c["projector_config"]["input_dim"] = json!(256);
    c["vision_config"]["width"] = json!({
        "clip-l-14-224": {"heads": 2, "image_size": 224, "layers": 2, "patch_size": 14, "width": 128},
        "sam_vit_b": {"downsample_channels": [128, 128], "global_attn_indexes": [1], "heads": 2, "layers": 2, "width": 128}});
    c
}

/// Unlimited OCR's small model for its images (`logitsmodel unlimited-vl`, not a case of the logits checks): `unlimited_ocr_random`'s text model with the
/// small towers of `unlimited_vl_config`.
pub fn unlimited_vl_random(out: &Path) -> Result<()> {
    unlimited_ocr_random(out)?;
    with_tower(out, &unlimited_vl_config(false), UNLIMITED_VL_SEED)
}

/// Unlimited OCR's second release's small model for its images (`logitsmodel unlimited2-vl`, not a case of the logits checks): `unlimited_ocr_2_random`'s text
/// model with the small towers of `unlimited_vl_config`, each image of a prompt a page behind its marker.
pub fn unlimited2_vl_random(out: &Path) -> Result<()> {
    unlimited_ocr_2_random(out)?;
    with_tower(out, &unlimited_vl_config(true), UNLIMITED2_VL_SEED)
}

/// The seed of `unlimited2_vl_random`'s tower.
pub const UNLIMITED2_VL_SEED: u64 = 0x2026_1223_0000_1026;

/// The seed of `unlimited_vl_random`'s tower.
pub const UNLIMITED_VL_SEED: u64 = 0x2026_1223_0000_0640;

/// The seed of `kimi_vl_random`'s tower.
pub const KIMI_VL_SEED: u64 = 0x2026_1223_0000_0163;

/// The seed of `minimax_vl_random`'s tower.
pub const MINIMAX_VL_SEED: u64 = 0x2026_1223_0000_0200;

/// The seed of `dots_vl_random`'s tower.
pub const DOTS_VL_SEED: u64 = 0x2026_1223_0000_0355;

/// The seed of `step5_vl_random`'s tower.
pub const STEP5_VL_SEED: u64 = 0x2026_1223_0000_0005;

/// The seed of `inkling2_vl_random`'s tower.
pub const INKLING2_VL_SEED: u64 = 0x2026_1223_0000_0020;

/// The seed of `cosmos_vl_random`'s tower.
pub const COSMOS_VL_SEED: u64 = 0x2026_1223_0000_0071;

/// The seed of `docling_vl_random`'s tower.
pub const DOCLING_VL_SEED: u64 = 0x2026_1223_0000_0726;

/// Intern-S2-Mobius's small model, its text model under its wrapper (`interns2_mobius`, the release's: its vision tower drawn in `intern_vl_random` alone):
/// the Qwen3.5 layout with experts, 1,024 wide, three Gated DeltaNet layers (16 key heads and 32 value heads, as the release has them) and a gated full
/// attention, each layer with its own gated shared expert of 128; its routers and routed experts two banks of 64 experts of 128 (`num_blocks` 2), 8 a
/// token by the softmax over the experts, layer l reading bank l mod 2, so that each bank is read by two layers, the later one by its holder's block
/// (`Moe::experts_from`). The family's case, no release's: the release's banks of 2,560 experts take the selection past 1,024 (kernels/moe.cu
/// `moe_select80`), which moecheck's case of 2,560 holds to the CPU reference on the GPU; 64 keep the small model small.
pub fn intern_random(out: &Path) -> Result<()> {
    manifest_random(include_str!("../tests/fixtures/intern_tiny_manifest.json"), out, INTERN_SEED, false, "Intern-S2 model")
}

/// The seed of `intern_random`'s draw.
pub const INTERN_SEED: u64 = 0x2026_1201_0000_0152;

/// The Qwen3.5 family's layout in the shape its larger checkpoints have and `qwen35_random` lacks (Qwen3_5ForConditionalGeneration: the text model under `text_config`, its
/// tensors under `model.language_model.`): three Gated DeltaNet layers and a gated full-attention one, twice; three value heads to a key head in the linear attention and
/// six query heads to a key-value head; a head of its own (no tied embedding); an MTP layer and a part of a vision tower in the checkpoint, which the engine counts or leaves.
/// Drawn by `manifest_random`'s rules, then, since 2026-12-05, the final norm's (1 + w) times `QWEN35_WIDE_HEAD` (`head_scaled`, as `qwen35_random`'s):
/// as first drawn its noise floor, with the Gated DeltaNet's rounding points counted, was past a tenth of its bound in the mean (KL mean 1.01e-5 and
/// max 1.48e-5 against 1.0e-5 and 2.5e-5); at 0.9 it is 6.81e-6 and 1.01e-5, at 0.85 5.46e-6 and 7.85e-6, at 0.8 4.48e-6 and 6.07e-6; two other seeds
/// unscaled gave 1.17e-5 and 1.41e-5. 0.85 is the draw.
pub fn qwen35_wide_random(out: &Path) -> Result<()> {
    manifest_random(
        include_str!("../tests/fixtures/qwen35_wide_tiny_manifest.json"),
        out,
        0x2026_1125_0000_0038,
        false,
        "Qwen3.5-family model of the wide shape",
    )?;
    head_scaled(out, "model.language_model.norm.weight", QWEN35_WIDE_HEAD)
}

/// A random model of a manifest's tensors (names and shapes from a real checkpoint's header, cut down), their values from a fixed seed by the rules of tools/qwen4x_ref.py for each kind of tensor.
/// Every drawn tensor is stored in bf16, the embedding too (the manifest's dtype is read for its int64 tensors alone), so no tensor is held wider than a release holds its matrices.
/// `dense_norms`: the norms' weights are the scales themselves (0.5 to 1.5) and not the (1 + w) of the other families (-0.5 to 0.5).
fn manifest_random(manifest: &str, out: &Path, seed: u64, dense_norms: bool, what: &str) -> Result<()> {
    let m: Value = serde_json::from_str(manifest).map_err(|e| Error(e.to_string()))?;
    let mut r = seed;
    let mut u01 = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        ((r >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut gauss = {
        let mut spare: Option<f64> = None;
        move |u: &mut dyn FnMut() -> f64| -> f64 {
            if let Some(x) = spare.take() {
                return x;
            }
            let (a, b) = (u(), u());
            let rad = (-2.0 * a.ln()).sqrt();
            spare = Some(rad * (std::f64::consts::TAU * b).sin());
            rad * (std::f64::consts::TAU * b).cos()
        }
    };
    let bf = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    };
    // (rows x cols weights on the six-bit grid, a code of 31 in every run of 32 along a row: the tool's `grid`)
    let grid = |rows: usize, cols: usize, u: &mut dyn FnMut() -> f64, g: &mut dyn FnMut(&mut dyn FnMut() -> f64) -> f64| -> Vec<f32> {
        let std = 1.0 / (cols as f64).sqrt();
        let scale = 2f64.powf((3.0 * std / 31.0).log2().ceil());
        let mut v = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            for c in 0..cols {
                let k = if c % 32 == 0 {
                    if u() < 0.5 {
                        -31.0
                    } else {
                        31.0
                    }
                } else {
                    (g(u) * std / scale).round().clamp(-31.0, 31.0)
                };
                v.push((k * scale) as f32);
            }
        }
        v
    };
    let on_grid = m["experts"] != OFF_GRID;
    // (the Gated DeltaNet's dt_bias about N(`dt_bias`, 1), and the LM head's scale times `head`, an embedding's that is the head too: the manifest's, else 0 and 1)
    let (dt_bias, head) = (m["dt_bias"].as_f64().unwrap_or(0.0), m["head"].as_f64().unwrap_or(1.0));
    // (a head of its own: `lm_head.weight`, under a wrapper's prefix too, MiniMax's `language_model.`; Inkling's `model.llm.unembed.weight`)
    let is_head = |n: &str| n == "lm_head.weight" || n.ends_with(".lm_head.weight") || n == "model.llm.unembed.weight";
    let tied = !m["tensors"].as_array().is_some_and(|t| t.iter().any(|e| e[0].as_str().is_some_and(is_head)));
    // (the norms' weights about `norm_plus` where the manifest says: 0 for norms that are times (1 + w), MiniMax's; else the rule by the name and the kind)
    let norm_plus = m["norm_plus"].as_f64();
    // (a looped run's message gates' matrices times `gates` where the manifest says, Inkling 2 Mini's `controllers.`: else as any matrix)
    let gates = m["gates"].as_f64().unwrap_or(1.0);
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for e in m["tensors"].as_array().ok_or_else(|| Error("manifest".into()))? {
        let name = e[0].as_str().unwrap_or_default().to_string();
        let shape: Vec<u64> = e[2].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        let n: usize = shape.iter().product::<u64>() as usize;
        if e[1] == "I64" {
            let vals: Vec<i64> = e[3].as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
            tensors.push((name, "I64", shape, vals.iter().flat_map(|x| x.to_le_bytes()).collect()));
            continue;
        }
        if e[1] == "I32" {
            // (a compressed vocabulary, Hunyuan's n-gram memory's: each token an id below three quarters of the map's length, from the token alone (not the
            // seed's draws), so that every layer's map is the same, as the release's are)
            if !name.ends_with("engram_layer.lookup_table") {
                return err(format!("no rule for {name}, int32"));
            }
            let ids = (0..n as u64).map(|t| ((t.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % (n as u64 * 3 / 4).max(1)) as i32);
            tensors.push((name, "I32", shape, ids.flat_map(|x| x.to_le_bytes()).collect()));
            continue;
        }
        let cols = *shape.last().unwrap_or(&1) as usize;
        // (Granite Vision's tower of tiles, its window projectors and its newline row, by its release's names)
        // (and MiniCPM-V 4.7's tower of slices, its window merge and its merger)
        let tiles = [
            "model.vision_tower.vision_model.",
            "model.layerwise_projectors.",
            "model.spatial_projectors.",
            "model.vision_tower.embeddings.",
            "model.vision_tower.encoder.",
            "model.vision_tower.vit_merger.",
            "model.vision_tower.post_layernorm.",
            "model.merger.mlp.",
        ]
        .iter()
        .any(|p| name.starts_with(p))
            || name == "model.image_newline";
        // (a layer's norms an index each, LongCat-Flash's `input_layernorm.0.weight`, are norms too)
        let indexed_norm = ["_layernorm.0.weight", "_layernorm.1.weight"].iter().any(|k| name.ends_with(k));
        // (the Qwen-VL tower's, under `model.visual.` (North's): its blocks' LayerNorms' weights about 1 and every bias a tenth, as the tiles' tower's;
        // its patch product stored as a 3-D convolution, each about its inputs' count's root. Its matrices are any matrix's)
        let visual = name.starts_with("model.visual.") && shape.len() != 2;
        // (Muse Glimmer's tower of windowed layers, under `model.vision_tower.`, Hy4's, under `vit.`, and Mistral Large's Pixtral tower, under
        // `vision_encoder.`: its norms' weights about 1 and every bias a tenth, as the tiles' tower's; a convolution's weight [rows, inputs...] about its
        // inputs' count's root; its matrices are any matrix's)
        let windowed = name.starts_with("model.vision_tower.layers.")
            || name.starts_with("model.vision_tower.ln_")
            || name.starts_with("vit.")
            || name.starts_with("vision_encoder.");
        let vals: Vec<f32> = if (visual && (name.ends_with("norm1.weight") || name.ends_with("norm2.weight") || name.ends_with("norm.weight")))
            || (windowed && shape.len() == 1 && name.ends_with(".weight"))
        {
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if (visual || windowed) && name.ends_with(".bias") {
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if windowed && (shape.len() == 4 || name.ends_with("image_newline")) {
            // (and Hy4's merger's line end: a row of the text's width about 1 / its root, as its class begins it)
            let inputs = if shape.len() == 4 { shape[1..].iter().product::<u64>() as usize } else { n };
            (0..n).map(|_| (gauss(&mut u01) / (inputs as f64).sqrt()) as f32).collect()
        } else if visual && shape.len() == 5 {
            let inputs = shape[1..].iter().product::<u64>() as usize;
            (0..n).map(|_| (gauss(&mut u01) / (inputs as f64).sqrt()) as f32).collect()
        } else if name.contains(".dash_router.") && name.ends_with("_norm.weight") {
            // (DASH's router's norms are times one plus their weight, trained about 0: a tenth either way)
            (0..n).map(|_| ((u01() - 0.5) * 0.2) as f32).collect()
        } else if name.ends_with(".sparse_indexer_k_norm.weight") {
            // (Step5's indexer's key's LayerNorm: its weight the scale itself, about 1, where the class begins it; the other norms of the family are times
            // one plus theirs)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.ends_with(".dash_router.head_cls") {
            // (and the vector that weighs a block's keys: about 1 a channel, so that a key's logit, its normed values' sum over the width's root, is about 1
            // and a block's summary is no mean)
            (0..n).map(|_| gauss(&mut u01) as f32).collect()
        } else if name.ends_with("norm.weight")
            || name.ends_with("layernorm.weight")
            || indexed_norm
            // (an attention's q and k norms as diffusers names them, Cosmos3-Nano's)
            || [".self_attn.norm_q.weight", ".self_attn.norm_k.weight"].iter().any(|k| name.ends_with(k))
            || ["hc_norm", "norm_key", "norm_query", "norm_conv", "pre_fc_norm", "lookup_per_head_norms"].iter().any(|k| name.contains(k))
        {
            let plus = norm_plus.unwrap_or(if name.contains(".linear_attn.norm.") || name.contains(".linear_attn.o_norm.") || dense_norms { 1.0 } else { 0.0 });
            (0..n).map(|_| (u01() - 0.5 + plus) as f32).collect()
        } else if name.ends_with("res_norm_weight") {
            // (a depth mix's norm weight, AliceAI's: a factor a channel of the query that scores the sources, about 1, where the class begins it)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.ends_with("A_log") || name.ends_with(".a_log_bias") {
            (0..n).map(|_| (u01() * 15.0 + 1.0).ln() as f32).collect()
        } else if name.ends_with("dt_bias") {
            (0..n).map(|_| (gauss(&mut u01) + dt_bias) as f32).collect()
        } else if name.contains("conv1d") || name.ends_with(".conv.conv.weight") || name.ends_with(".conv.spatial_conv.weight") {
            // (a convolution's taps a channel: a linear attention's, Mamba-2's, the gated short convolution's, a vision tower's over its grid)
            (0..n).map(|_| (gauss(&mut u01) * 0.4) as f32).collect()
        } else if name.ends_with("_residual.scale") {
            // (a residual gate's parameter a channel, Ergo's: about 0, where its class begins it, its sigmoid from about a tenth to nine tenths)
            (0..n).map(|_| gauss(&mut u01) as f32).collect()
        } else if name.ends_with("output_norm.scale") {
            // (each expert's output norm's weight, a row an expert, and the shared expert's: about 1, where its class begins them)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.ends_with(".feed_forward.router_bias") {
            // (Ergo's choice bias beside sigmoid scores: a tenth of their range, as `e_score_correction_bias`)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if name.ends_with(".feed_forward.gate_kernel")
            || name.ends_with(".feed_forward.shared_up_proj")
            || name.ends_with(".feed_forward.shared_down_proj")
        {
            // (a matrix stored [in, out], Ergo's: its first dimension the inputs a sum reads)
            (0..n).map(|_| (gauss(&mut u01) / (shape[0] as f64).sqrt()) as f32).collect()
        } else if shape.len() == 3 && (name.ends_with(".feed_forward.up_proj") || name.ends_with(".feed_forward.down_proj")) {
            // (and its experts' stacks, each expert's matrix stored [in, out])
            (0..n).map(|_| (gauss(&mut u01) / (shape[1] as f64).sqrt()) as f32).collect()
        } else if on_grid && shape.len() == 3 && (name.contains("experts.gate_up_proj") || name.contains("experts.down_proj")) {
            // (experts stacked in one tensor; a shared expert's matrix under `shared_experts.`, Cohere's, is a matrix of its own)
            (0..shape[0]).flat_map(|_| grid(shape[1] as usize, shape[2] as usize, &mut u01, &mut gauss)).collect()
        } else if on_grid && name.contains("shared_expert.") {
            grid(shape[0] as usize, shape[1] as usize, &mut u01, &mut gauss)
        } else if name.ends_with(".sinks")
            || name.ends_with(".attention_sink_bias")
            || name.ends_with(".learnable_sink_param")
            || name.ends_with(".softmax_offset")
        {
            // (a sink a head: a logit beside the keys' scores, about theirs in size)
            (0..n).map(|_| gauss(&mut u01) as f32).collect()
        } else if name.ends_with(".hc_base") || name.ends_with(".hc_head_base") {
            // (streams that do not mix, Hunyuan's: a weight's bias a stream beside its projection of the normed streams, which is about 1 in size)
            (0..n).map(|_| (u01() - 0.5) as f32).collect()
        } else if name.ends_with(".hc_scale") || name.ends_with(".hc_head_scale") {
            // (and the projection's scales, about 1)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.ends_with(".act_fn.alpha_p") || name.ends_with(".act_fn.alpha_n") {
            // (an xIELU's two learned numbers, Apertus's: about the class's first ones, softplus^-1 of 0.8 and of 0.8 - beta, a fifth either way)
            let at = if name.ends_with("alpha_p") { (0.8f64.exp() - 1.0).ln() } else { (0.3f64.exp() - 1.0).ln() };
            (0..n).map(|_| (at + gauss(&mut u01) * 0.2) as f32).collect()
        } else if name.ends_with(".act_fn.beta") || name.ends_with(".act_fn.eps") {
            // (and its two fixed ones, the class's: 0.5 and -1e-6)
            vec![if name.ends_with("beta") { 0.5 } else { -1e-6 }; n]
        } else if name.ends_with(".value_res_lambda") {
            // (a value residual's number a layer, Ricursive's: about 0, where the class begins it, its sigmoid from a quarter to three quarters)
            (0..n).map(|_| gauss(&mut u01) as f32).collect()
        } else if name.ends_with(".router.e_score_correction_bias") {
            // (a choice bias beside the softmax of a router's logits, LongCat-Flash's: a tenth of the scores' size, about 1 / the experts scored, so that
            // the scores still choose and the bias changes some choices)
            (0..n).map(|_| (gauss(&mut u01) * 0.01) as f32).collect()
        } else if name.ends_with(".expert_bias") || name.ends_with("e_score_correction_bias") || name.ends_with(".moe.router_bias") {
            // (a router's choice bias an expert: beside sigmoid scores, a tenth of their range: small enough that the scores still choose and large enough
            // to change some choices)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if name.ends_with("ssmax_scaling.s") || name.ends_with("lerope.alpha") {
            // (a query head's scale by the logarithm of its position, and a rotary angle's learned factor's logarithm: about 0, where transformers
            // begins them, far enough from it that each changes what it scales)
            (0..n).map(|_| (gauss(&mut u01) * 0.2) as f32).collect()
        } else if name.ends_with("ssmax_scaling.b") {
            // (the scale's bias a head: about 1, the first token's factor)
            (0..n).map(|_| (1.0 + gauss(&mut u01) * 0.2) as f32).collect()
        } else if name.ends_with(".gate_bias") {
            // (an output gate's bias a head, Beam's: about the gate's own values in size, so that it moves each head's gate without closing it)
            (0..n).map(|_| (gauss(&mut u01) * 0.5) as f32).collect()
        } else if tiles && (name.ends_with(".layer_norm1.weight") || name.ends_with(".layer_norm2.weight") || name.ends_with(".LayerNorm.weight")) {
            // (a tower of tiles' and its window projectors' LayerNorms' weights that no rule above names: about 1, where their classes begin them)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if tiles && name.ends_with(".bias") {
            // (and every bias of theirs, a LayerNorm's or a product's: a tenth of what it is added to)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if tiles && (shape.len() != 2 || name == "model.image_newline") {
            // (the patch product stored as a convolution [rows, channels, patch, patch]; a window's queries and places [1, rows, width]; the newline
            // row: each about its inputs' count's root, as the release's class begins the last three)
            let inputs = if shape.len() == 4 { shape[1..].iter().product::<u64>() as usize } else { cols };
            (0..n).map(|_| (gauss(&mut u01) / (inputs as f64).sqrt()) as f32).collect()
        } else if name.ends_with("_norm.bias") {
            // (a LayerNorm's bias: a tenth of its normed values)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if name.contains(".multi_modal_projector.linear_") && name.ends_with(".bias") {
            // (a vision projector's products' biases: a tenth of their products)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if name.contains(".engram_layer.") && name.ends_with(".bias") {
            // (the n-gram memory's keys' and value's biases: a fifth of their products, which are about 1, before the norms)
            (0..n).map(|_| (gauss(&mut u01) * 0.2) as f32).collect()
        } else if name.ends_with(".unified_pre_gamma") {
            // (the memory's value's weight after its norm, 0.25 to 0.75: its add a part of the streams, which are about 1)
            (0..n).map(|_| (u01() * 0.5 + 0.25) as f32).collect()
        } else if name.contains(".unified_per_hc_scales.") {
            // (each stream's scale beside its gate, which is 0 to 1: -0.3 to 0.3)
            (0..n).map(|_| ((u01() - 0.5) * 0.6) as f32).collect()
        } else if name.ends_with(".attn_alpha") || name.ends_with(".mlp_alpha") {
            // (the normalized residual's rate a channel, Dory's: its step |rate s| a tenth to a half at the manifest's s, 0.05 / 0.02)
            (0..n).map(|_| (u01() * 0.18 + 0.02) as f32).collect()
        } else if name.ends_with(".mixer.sqk") || name.ends_with(".mixer.s_gate") {
            // (the queries' and the gate's scales a channel, Dory's: about the initializer's range, 0.02, where the class begins them, so that a query's factor is
            // about its head's width and the gate's about the hidden width's square root)
            (0..n).map(|_| (0.02 * (u01() + 0.5)) as f32).collect()
        } else if name.ends_with(".mixer.suv_gate") || name.ends_with(".mixer.suv_up") {
            // (the MLP's gate's and up's scales a channel: about 1, where the class begins them)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name == "lm_head.logit_scale" {
            // (the logits' scale a vocabulary entry: one to three times the initializer's range, a factor of 1 to 3)
            (0..n).map(|_| (0.02 * (1.0 + 2.0 * u01())) as f32).collect()
        } else if name.ends_with("sconv.weight") {
            // (a short convolution's taps with its residual, Inkling's: a quarter of its input's size each, so that the residual leads and the taps move it)
            (0..n).map(|_| (gauss(&mut u01) * 0.25) as f32).collect()
        } else if name.ends_with(".rel_logits_proj.proj") {
            // (the relative logits' bank by distance: a quarter each, so that a bias, a sum over the 16 values of a head's mix (each about 1), is about 1)
            (0..n).map(|_| (gauss(&mut u01) * 0.25) as f32).collect()
        } else if name.ends_with("sconv.static_w") {
            // (Inkling 2's dynamic convolutions' static taps, the token's own first: a quarter each, as the static convolutions' taps)
            (0..n).map(|_| (gauss(&mut u01) * 0.25) as f32).collect()
        } else if name.ends_with("sconv.weight_proj") {
            // (and their taps' product of the input: each token's taps about a quarter too, beside the static ones)
            (0..n).map(|_| (gauss(&mut u01) * 0.25 / (cols as f64).sqrt()) as f32).collect()
        } else if name.ends_with("_l2_clip.scale") {
            // (Inkling 2's clips' learned scales a head and channel: about 1, where the class begins them)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.contains(".attn_res.") {
            // (Inkling 2's block attention residuals' queries: about 1 a channel, so that a source's score, its normed values' sum over the width's root,
            // is about 1 and the mix is no mean)
            (0..n).map(|_| gauss(&mut u01) as f32).collect()
        } else if name.ends_with(".global_scale") {
            // (a learned scalar, an MLP's output's or a router's weights': about 1, where the class begins it)
            (0..n).map(|_| (u01() + 0.5) as f32).collect()
        } else if name.ends_with(".mlp.gate.bias") {
            // (Inkling's choice bias beside sigmoid scores: a tenth of their range, as `e_score_correction_bias`)
            (0..n).map(|_| (gauss(&mut u01) * 0.1) as f32).collect()
        } else if name.contains("ngram_embedding") || name.contains("embed_tokens") || name.contains("word_embeddings") || name.contains("tok_embeddings") {
            // (an embedding that is the head too, as Qwen3.5's tied one is, is as wide as a head's rows: else its logits are tens apart and the softmax a point)
            let std = if tied && name.contains("embed_tokens") { head / (cols as f64).sqrt() } else { 1.0 };
            (0..n).map(|_| (gauss(&mut u01) * std) as f32).collect()
        } else if shape.len() == 3 && name.contains(".moe.") && name.ends_with("_proj.weight") {
            // (Step5's routed experts, three stacks a layer [experts, rows, cols]: each expert's matrix as a matrix of its own is drawn)
            (0..n).map(|_| (gauss(&mut u01) / (cols as f64).sqrt()) as f32).collect()
        } else if shape.len() == 2 || name.contains("experts.") {
            let part = if is_head(&name) || name == "output.weight" {
                head
            } else if name.contains(".controllers.") {
                gates
            } else {
                1.0
            };
            let s = part / (cols as f64).sqrt();
            (0..n).map(|_| (gauss(&mut u01) * s) as f32).collect()
        } else {
            return err(format!("no rule for {name} {shape:?}"));
        };
        // (bf16; a router's choice bias fp32 where the manifest says the release holds it so, and Hunyuan's streams' projections, hyper-head, sinks and its
        // indexer's group products, position term and norm. The
        // other manifests' fp32 tensors are drawn as bf16, as they always were: their models' fixtures are of those bytes)
        let hunyuan_f32 =
            name.contains(".hc_pre.") || name.starts_with("model.hc_head.") || name.ends_with(".learnable_sink_param") || name.contains(".compressed_indexer.");
        // (and LongCat-Flash's router, fp32 as its release holds it; Inkling's choice bias and router's scalar too)
        let inkling_f32 = name.ends_with(".mlp.gate.bias") || name.ends_with(".mlp.gate.global_scale") || name.contains(".attn_res.");
        // (and Ergo's: its embedding, its norms' weights, its gates' parameters, its choice biases and its experts' output norms' weights, by its release's names)
        let ergo_f32 = name == "tok_embeddings.weight"
            || name == "norm.weight"
            || (name.starts_with("layers.")
                && (name.ends_with("_norm.weight")
                    || name.ends_with("_residual.scale")
                    || name.ends_with(".router_bias")
                    || name.ends_with("output_norm.scale")));
        if e[1] == "F32" && (name.ends_with("e_score_correction_bias") || hunyuan_f32 || name.ends_with(".router.classifier.weight") || inkling_f32 || ergo_f32)
        {
            tensors.push((name, "F32", shape, vals.iter().flat_map(|&x| x.to_le_bytes()).collect()));
            continue;
        }
        tensors.push((name, "BF16", shape, vals.iter().flat_map(|&x| bf(x).to_le_bytes()).collect()));
    }
    io(std::fs::create_dir_all(out))?;
    io(std::fs::write(out.join("config.json"), m["config"].as_str().unwrap_or_default()))?;
    if dense_norms {
        // (a tokenizer: a word-level one over the vocabulary's ids, which the 12-bit KV tables' calibration reads the corpus through)
        let vocab: serde_json::Map<String, Value> = (0..4096).map(|i| (format!("t{i}"), json!(i))).collect();
        let tok = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"}});
        io(std::fs::write(out.join("tokenizer.json"), tok.to_string()))?;
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
    match m["shard"].as_str() {
        None => crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?,
        // (the release's layout where the manifest gives one: its one shard in a folder, which the root index names for every tensor, Cosmos3-Edge's)
        Some(shard) => {
            let path = out.join(shard);
            io(std::fs::create_dir_all(path.parent().unwrap_or(out)))?;
            crate::pack::write_safetensors(&path, &[("format", "pt".to_string())], &refs)?;
            let total: usize = tensors.iter().map(|t| t.3.len()).sum();
            let map: serde_json::Map<String, Value> = tensors.iter().map(|t| (t.0.clone(), json!(shard))).collect();
            io(std::fs::write(out.join("model.safetensors.index.json"), json!({"metadata": {"total_size": total}, "weight_map": map}).to_string()))?;
        }
    }
    println!("{}: a random {what}, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// A small DeepSeek-V4.1 (tests/fixtures/deepseek_v41_tiny_config.json: six layers at DeepSeek-V4's kernels' widths, ratios 0, 2, 2, 1, 1, 1 sharing their
/// compressors, indexers and candidate blocks, Engram of orders 2 to 4 before layers 1 and 4, lagged mHC over four streams, one DSpark layer; the release's
/// norm eps of 1e-20 and its formats): every tensor of its description at its shape, at random from a fixed seed, stored as the release stores it. The values: the
/// matrices about U(-a, a), a = sqrt(3 / cols); the norms' weights about 1; the mixing projections small. The formats (DeepSeek-V4.1-Flash's headers): the
/// matrices its config names FP8 E4M3 with an E8M0 scale a block of 32 x 32 (each block's scale its largest magnitude over 448 rounded up to a power of two;
/// the Engram tables a scale a row's run of 32), the routed experts FP4 (two E2M1 codes a byte, the low first, an E8M0 scale a run of 32 near sqrt(3 / cols) / 6,
/// one exponent either way: `dsv4_ref::random`'s draw), the mixers, sinks and choice biases fp32, the rest bf16; and the compressed vocabulary Engram hashes
/// (`engram_token_map.json`: a token's id mod its size).
pub fn deepseek_v41_random(out: &Path) -> Result<()> {
    deepseek_v41_draw(out, DEEPSEEK_V41_SEED)
}

/// The seed of `deepseek_v41_random`'s draw.
pub const DEEPSEEK_V41_SEED: u64 = 0x2026_1124_0000_0041;

/// `deepseek_v41_random` drawn from `seed` (not 0).
pub fn deepseek_v41_draw(out: &Path, seed: u64) -> Result<()> {
    let text = include_str!("../tests/fixtures/deepseek_v41_tiny_config.json");
    let cfg: Value = serde_json::from_str(text).map_err(|e| Error(e.to_string()))?;
    let d = crate::runtime::describe::describe(&cfg)?;
    let mut r = seed;
    let mut uni = move |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    let bf = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    };
    let scale_names: std::collections::BTreeSet<&String> = d.scales.values().collect();
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for name in d.names() {
        // (a quantized matrix's scales are written with it)
        if scale_names.contains(&name) {
            continue;
        }
        let shape = d.shapes.get(&name).cloned().ok_or_else(|| Error(format!("DeepSeek-V4.1's description has no shape for {name}")))?;
        let n: usize = shape.iter().product();
        let cols = *shape.last().unwrap_or(&1);
        let (lo, hi) = if name.contains("hc_") && name.ends_with("_fn") {
            (-0.02, 0.02)
        } else if name.contains("hc_") && name.ends_with("_scale") {
            (0.5, 1.5)
        } else if name.contains("hc_") || name.ends_with("attn_sink") || name.ends_with("gate.bias") {
            (-0.5, 0.5)
        } else if name.contains("norm") || name.ends_with("q_weight") || name.ends_with("k_weight") {
            (0.9, 1.1)
        } else if name == d.embed || name.ends_with("engram.embed.weight") {
            (-1.0, 1.0)
        } else {
            let a = (3.0 / cols as f32).sqrt();
            (-a, a)
        };
        let dims: Vec<u64> = shape.iter().map(|&x| x as u64).collect();
        match d.scales.get(&name) {
            // (the routed experts as released: FP4)
            Some(sn) if name.contains(".experts.") => {
                let rows = shape[0];
                let q: Vec<u8> = (0..rows * cols / 2).map(|_| uni(0.0, 256.0) as u8).collect();
                let e0 = (((3.0 / cols as f32).sqrt() / 3.0).log2().round() as i32 + 126) as f32;
                let s: Vec<u8> = (0..rows * cols / 32).map(|_| (e0 + uni(-1.0, 1.0).round()) as u8).collect();
                tensors.push((name.clone(), "I8", vec![rows as u64, cols as u64 / 2], q));
                tensors.push((sn.clone(), "F8_E8M0", vec![rows as u64, cols as u64 / 32], s));
            }
            // (an FP8 matrix as released: E4M3 with E8M0 block scales)
            Some(sn) => {
                let rows = shape[0];
                let (br, bc) = if name.ends_with("engram.embed.weight") { (1, 32) } else { (32, 32) };
                let w: Vec<f32> = (0..n).map(|_| uni(lo, hi)).collect();
                let (gr, gc) = (rows.div_ceil(br), cols.div_ceil(bc));
                let (mut q, mut sc) = (vec![0u8; n], vec![0u8; gr * gc]);
                for bi in 0..gr {
                    for bj in 0..gc {
                        let at = || (bi * br..((bi + 1) * br).min(rows)).flat_map(move |i| (bj * bc..((bj + 1) * bc).min(cols)).map(move |j| i * cols + j));
                        let amax = at().fold(0f32, |m, k| m.max(w[k].abs()));
                        let s = crate::cpu_fp4::pow2_scale(amax.max(1e-4), 1.0 / 448.0);
                        sc[bi * gc + bj] = (s.to_bits() >> 23) as u8;
                        for k in at() {
                            q[k] = crate::dsv4_ref::e4m3_byte(crate::cpu_fp4::e4m3_round((w[k] / s).clamp(-448.0, 448.0)));
                        }
                    }
                }
                tensors.push((name.clone(), "F8_E4M3", dims, q));
                tensors.push((sn.clone(), "F8_E8M0", vec![gr as u64, gc as u64], sc));
            }
            None => {
                let vals: Vec<f32> = (0..n).map(|_| uni(lo, hi)).collect();
                let f32s = name.contains("hc_") || name.ends_with("attn_sink") || name.ends_with("gate.bias");
                let bytes = if f32s { vals.iter().flat_map(|x| x.to_le_bytes()).collect() } else { vals.iter().flat_map(|&x| bf(x).to_le_bytes()).collect() };
                tensors.push((name, if f32s { "F32" } else { "BF16" }, dims, bytes));
            }
        }
    }
    io(std::fs::create_dir_all(out))?;
    io(std::fs::write(out.join("config.json"), text))?;
    let (vocab, map) = (d.desc.vocab, cfg["text_config"]["engram_compressed_vocab_size"].as_u64().unwrap_or(1) as usize);
    io(std::fs::write(out.join("engram_token_map.json"), serde_json::to_string(&(0..vocab).map(|t| t % map).collect::<Vec<_>>()).unwrap_or_default()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: a random DeepSeek-V4.1, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// ERNIE 5.5's small model (tests/fixtures/ernie_tiny_manifest.json: three layers 512 wide on four residual streams; the first and the last the compressed
/// attention of 4 heads of 512 over a window of 16 and every closed window of 128, in 2 output groups; the second a latent attention of 4 heads (64 + 64,
/// values of 64, latents of 128 and 64) over its window of 16 and the 32 tokens before it its indexer keeps (4 heads of 64, a key a token, its rotary in
/// halves), a sink a head; each attention's heads mixed at a rank of one and its output gated by its query latent; a dense SiTU MLP of 1,024 on the first
/// layer, and on the others 8 experts of 128 in a latent of 256, two of them a token by two routers whose sigmoid scores add, a choice bias and a scale an
/// expert, beside a shared expert; the streams' norm with its epsilon outside the root; the logits corrected in four parts; a vocabulary of 4096): the
/// family's case, no release's, its tensors at the manifest's shapes and in the release's types. No drafter: the executor does not read its targets after
/// their layers. The values, by the tensor's part: the matrices about N(0, 1 / cols), the embedding N(0, 1), the head's at the manifest's `head`; the
/// norms' weights about 1 and a LayerNorm's bias about 0; the streams' mixing matrices small, their biases and scales about the scores' size and 1; the
/// sinks about the scores' size; the choice bias a tenth of the scores' range; the scale an expert about 1; the heads' mix's factors about a half; the
/// correction's ranges at about one and two logits either side of 0 and its factors about a fifth.
pub fn ernie_random(out: &Path) -> Result<()> {
    ernie_draw(out, ERNIE_SEED)
}

/// The seed of `ernie_random`'s draw.
pub const ERNIE_SEED: u64 = 0x2026_1128_0000_005b;

/// ERNIE 5.5's small model (`ernie_random`'s) as its GGUF files hold it (`gguf_arch`'s `ernie5_5` row): each layer's heads' mix held as the one matrix
/// I + V U^T the converter computes (`gguf_arch::whole_head_mix`, f32), the file's form the description runs (`Comp::mix_whole`, `Mla::mix_whole`).
pub fn ernie_gguf_random(out: &Path) -> Result<()> {
    ernie_random(out)?;
    merged_form(out, "head_mix_whole", &|all| {
        let mut v = Vec::new();
        for (n, t) in all {
            if let Some(p) = n.strip_suffix("vha_postmix_U") {
                let Some(x) = all.get(&format!("{p}vha_postmix_V")) else { continue };
                let (h, r) = (t.1[0] as usize, t.1[1] as usize);
                v.push((format!("{p}vha_mix"), "F32", vec![h as u64, h as u64], crate::gguf_arch::whole_head_mix(&t.2, &x.2, h, r)));
            } else if !n.ends_with("vha_postmix_V") {
                v.push(kept(n, t));
            }
        }
        v
    })
}

/// `ernie_random` drawn from `seed` (not 0).
pub fn ernie_draw(out: &Path, seed: u64) -> Result<()> {
    let m: Value = serde_json::from_str(include_str!("../tests/fixtures/ernie_tiny_manifest.json")).map_err(|e| Error(e.to_string()))?;
    let head = m["head"].as_f64().unwrap_or(1.0) as f32;
    let mut r = seed;
    let mut uni = move |a: f32, b: f32| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        a + (b - a) * ((r >> 40) as f32 / (1u64 << 24) as f32)
    };
    let bf = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    };
    let mut tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for e in m["tensors"].as_array().ok_or_else(|| Error("the ERNIE manifest has no tensors".into()))? {
        let name = e[0].as_str().unwrap_or_default().to_string();
        let dtype = if e[1] == "F32" { "F32" } else { "BF16" };
        let shape: Vec<u64> = e[2].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
        let n: usize = shape.iter().product::<u64>() as usize;
        let cols = *shape.last().unwrap_or(&1) as f32;
        let a = (3.0 / cols).sqrt();
        let vals: Vec<f32> = if name.ends_with("multimax_ranges") {
            (0..n).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 } * (1.0 + (i / 2) as f32 + uni(0.0, 0.5))).collect()
        } else {
            let (lo, hi) = if name.ends_with("mapping_proj.weight") || name.ends_with("hc_head_fn") {
                (-0.02, 0.02)
            } else if name.contains("alpha_") || name.ends_with("hc_head_scale") || name.ends_with("routed_scaling_factor_param") {
                (0.5, 1.5)
            } else if name.ends_with("hyper_connection.bias")
                || name.ends_with("hc_head_base")
                || name.ends_with("attn_sink")
                || name.ends_with("softmax_offset")
                || name.ends_with("vha_postmix_U")
                || name.ends_with("vha_postmix_V")
                || name.ends_with("compressor.ape")
            {
                (-0.5, 0.5)
            } else if name.ends_with("multimax_ts") {
                (-0.2, 0.2)
            } else if name.ends_with("e_score_correction_bias") || name.ends_with("norm.bias") {
                (-0.1, 0.1)
            } else if name.contains("norm") {
                (0.9, 1.1)
            } else if name.ends_with("embed_tokens.weight") {
                (-1.7, 1.7)
            } else if name == "lm_head.weight" {
                (-a * head, a * head)
            } else {
                (-a, a)
            };
            (0..n).map(|_| uni(lo, hi)).collect()
        };
        let bytes = if dtype == "F32" { vals.iter().flat_map(|x| x.to_le_bytes()).collect() } else { vals.iter().flat_map(|&x| bf(x).to_le_bytes()).collect() };
        tensors.push((name, dtype, shape, bytes));
    }
    io(std::fs::create_dir_all(out))?;
    io(std::fs::write(out.join("config.json"), m["config"].as_str().unwrap_or_default()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "pt".to_string())], &refs)?;
    println!("{}: a random ERNIE 5.5 model, {} tensors, {:.0} MB", out.display(), tensors.len(), tensors.iter().map(|t| t.3.len()).sum::<usize>() as f64 / 1e6);
    Ok(())
}

/// ERNIE 5.5's layout on the executor (src/dynamic/ernie.rs), packed at the level (penguin: lossless).
fn ernie_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::ernie::load(dir, &dyn_opts(level_layout(level)?)))
}

fn qwen35_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::qwen35::load(dir, &dyn_opts(level_layout(level)?)))
}

/// A plain dense model on the executor (src/dynamic/dense.rs): its description lowered from the config, packed here at the level (penguin: the GPU's lossless layout).
fn dense_engine(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::dense::load(dir, &dyn_opts(level_layout(level)?)))
}

/// Every case: a model of the family's layout with its layer kinds, at random (a fixed seed) and small: only models released in the last six months are tested, and those that are recent are larger than a 16 GB card holds.
pub fn cases() -> Vec<Case> {
    vec![
        Case {
            id: "dense",
            family: "the plain dense kind (a pre-norm decoder of one attention and one gated MLP a layer, on the executor)",
            weights: Weights::Random(dense_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "domynedge",
            family: "Domyn Edge (the plain dense kind with a norm after each block, a head width and a rotary of the layer's own, on the executor)",
            weights: Weights::Random(domynedge_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "granite-swa",
            family: "Granite Swash, dense (the plain dense kind with a scaled embedding, residual and logits, and a sink a head, on the executor)",
            weights: Weights::Random(granite_swa_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "granite-moe",
            family: "Granite Swash with experts (the dense layout's attention and multipliers, softmax-routed experts stacked as stored beside a shared MLP of one gate and up matrix)",
            weights: Weights::Random(granite_moe_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by the softmax of their logits: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "granite",
            family: "Granite, dense (Llama's layers with a scaled embedding, residual, scores and logits, on the executor)",
            weights: Weights::Random(granite_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "granite-speech",
            family: "Granite Speech's text model (the dense Granite layout with the yarn rotary under the release's names, on the executor)",
            weights: Weights::Random(granite_speech_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "granite-docling",
            family: "Granite Docling's text model (the dense Granite layout, its head the embedding, under the release's names, on the executor)",
            weights: Weights::Random(granite_docling_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "granite-vision",
            family: "Granite Vision's text model (the dense Granite layout, its head the embedding, under the release's names, on the executor)",
            weights: Weights::Random(granite_vision_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "mellum",
            family: "Mellum 2 (Llama-style attention with a rotary a layer type, scaled on some, and a mixture of experts a layer, on the executor)",
            weights: Weights::Random(mellum_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "dense-generic",
            family: "the plain dense kind's case with its config's type names taken out: no builder takes it, its description read from its files (runtime/generic/), on the executor",
            weights: Weights::Random(dense_generic_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "mellum-generic",
            family: "Mellum 2's case with its config's type names taken out: no builder takes it, its description read from its files (runtime/generic/), on the executor",
            weights: Weights::Random(mellum_generic_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "lfm3",
            family: "LFM (the gated short convolution and attention gated a head, each between two norms, on the executor)",
            weights: Weights::Random(lfm3_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "lfm3-vl",
            family: "LFM3-VL (its text model alone under the wrapper's names, the vision tower left, on the executor)",
            weights: Weights::Random(lfm3_vl_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "muse-glimmer",
            family: "Muse Glimmer (Gemma's four norms times (1 + w) at two eps, a normed embedding, an output gate a channel, a capped head, on the executor)",
            weights: Weights::Random(muse_glimmer_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "flint",
            family: "Flint (Qwen3-style attention with a sink a head, windowed or with no positions, sigmoid-routed experts with no choice bias beside a shared expert)",
            weights: Weights::Random(flint_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "apertus",
            family: "Apertus 1.5 (Llama-style attention with queries and keys normed, the MLP's xIELU of learned numbers, a head of the vocabulary's first rows)",
            weights: Weights::Random(apertus_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (no router and no indexer: no choice to keep from a tie)
            on_choices: None,
            also: None,
        },
        Case {
            id: "ricursive",
            family: "Ricursive (attention between two norms with a gate a channel and a value residual, windowed with the rotary or whole with no positions, an MLP held to a limit)",
            weights: Weights::Random(ricursive_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (no router and no indexer: no choice to keep from a tie)
            on_choices: None,
            also: None,
        },
        Case {
            id: "unlimited-ocr",
            family: "Unlimited OCR (plain attention over a window that keeps the prompt, a dense MLP then softmax-routed experts beside shared ones)",
            weights: Weights::Random(unlimited_ocr_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 4 experts of 16 by the softmax of their logits: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "unlimited-ocr-2",
            family: "Unlimited OCR, its second release (DASH sparse attention: a router that reads the best remote blocks by their entmax prior, each with a bias, beside a local window)",
            weights: Weights::Random(unlimited_ocr_2_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 4 experts of 16 by the softmax of their logits, and its attentions' routers their blocks: near ties that a bf16 engine
            // takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "step5",
            family: "Step5 (sliding layers with their own heads beside full layers whose indexer keeps closed regions of keys by their summaries' scores, a gate a head, sigmoid-routed experts stacked a layer beside a shared one)",
            weights: Weights::Random(step5_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 4 experts of 16 by sigmoid scores: near ties that a bf16 engine takes either way. Its index heads keep every region
            // at the case's lengths: the engine's masks hold every key there)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "step5-sparse",
            family: "Step5 past the positions where its indexer keeps every key (each key-value head's index heads keep the 2 best closed regions of 4 positions by their summaries' weighted scores, and the query's own)",
            weights: Weights::Random(step5_sparse_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers' near ties as `step5`'s, and its index groups' choices among closed regions: a pick list a key-value head, each judged on
            // the engine's own index queries, weights and summaries)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "step5-released",
            family: "Step5 as released (a sparse layer's routed experts three stacks in FP8 with an fp32 scale a block of each expert's matrix, held as released beside a bf16 shared expert; another's bf16)",
            weights: Weights::Random(step5_released_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 4 experts of 16 by sigmoid scores: near ties that an engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "kolibri",
            family: "Kolibri-1 (Qwen3-style attention windowed or with no positions, each part between two norms, experts chosen by their logits plus a choice bias beside a shared expert)",
            weights: Weights::Random(kolibri_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by their logits plus a bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "cohere2-moe",
            family: "Command A+ (Cohere2 MoE: parallel blocks, the rotary's pairs interleaved, experts by the softmax of the chosen logits beside an averaged shared expert)",
            weights: Weights::Random(cohere2_moe_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by their logits: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "north",
            family: "North's text model (Cohere2's parallel blocks on LayerNorms with no bias, M-RoPE turned as a text's one position on windowed layers, no positions on full ones)",
            weights: Weights::Random(north_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "mimo",
            family: "MiMo (heads of 192 with values of 128 times a factor, a fused product in shards, sinks, sigmoid-routed experts with a choice bias)",
            weights: Weights::Random(mimo_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "mimo-released",
            family: "MiMo as released (fused products FP8 with a grid of scales a shard, experts packed 4-bit codes: read by the description's scales)",
            weights: Weights::Random(mimo_released_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores, its indexers 2 groups: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "minimax",
            family: "MiniMax (norms times 1 + w, attention sparse by the block-max indexer, a pick list a key-value head, the gpt-oss SwiGLU, a shared expert)",
            weights: Weights::Random(minimax_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 1 expert of 8 by sigmoid scores and its index heads the best blocks of those a query sees: near ties, which a bf16 engine
            // takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "minimax-released",
            family: "MiniMax as released (products FP8 with a byte's scale a run of 32, experts NVFP4, routers fp32: read by the description's scales)",
            weights: Weights::Random(minimax_released_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (as minimax's: its routers' and index heads' choices are near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "cosmos",
            family: "Cosmos3-Edge's text model (an MLP of relu(x)^2 with no gate, M-RoPE turned as a text's one position, shards in a folder, on the executor)",
            weights: Weights::Random(cosmos_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "cosmos-nano",
            family: "Cosmos3-Nano's text model (Qwen3-VL's layers under the unified checkpoint's names, shards in a folder, on the executor)",
            weights: Weights::Random(cosmos_nano_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "alpamayo-edge",
            family: "Alpamayo 2 Edge's text model (Cosmos3-Edge's layout under the policy's names, on the executor)",
            weights: Weights::Random(alpamayo_edge_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "alpamayo-super",
            family: "Alpamayo 2 Super's text model (Qwen3-VL's layers with their q and k norms under the policy's names, on the executor)",
            weights: Weights::Random(alpamayo_super_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "ergo",
            family: "Ergo (sliding and full attention of one stored qkv, each part between two norms added by its gate a channel; relu(x)^2 experts each normed by its own weight, beside a shared expert normed so)",
            weights: Weights::Random(ergo_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores and a choice bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "ergo-gguf",
            family: "Ergo as its GGUF files hold it (the ergo case's model with each residual gate folded into the norm after its block, as llama.cpp's converter folds it)",
            weights: Weights::Random(ergo_gguf_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "ling",
            family: "Ling (groups of the Kimi delta attention closed by a latent attention gated a head, on plain residuals; grouped experts with limits on the activated gate)",
            weights: Weights::Random(ling_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "ling-looped",
            family: "Ling's layout with a looped run (Ling's small layout, its layers 1 to 3 run twice over the same weights: keys, values and the delta attention's states a pass, the same experts, the final norm between the passes; a made-up model)",
            weights: Weights::Random(ling_looped_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "ling-released",
            family: "Ling as released (its products FP8 with fp32 scales a block of 128, held as released; A_log, dt_bias and the choice biases fp32)",
            weights: Weights::Random(ling_released_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "mistral",
            family: "Mistral Large (latent attention scaled by position, learned rotary frequencies, latents shared across layers, an indexer on the layer's input; a capped head)",
            weights: Weights::Random(mistral_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "mistral-released",
            family: "Mistral Large as released (its products FP8 with fp32 scales a block of 128 under Mistral's name: held as released by the description's scales)",
            weights: Weights::Random(mistral_released_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "nanbeige",
            family: "Nanbeige (looped depth: its Llama layers run twice over the same weights, keys and values a pass, the final norm between the passes)",
            weights: Weights::Random(nanbeige_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (no router and no indexer: no choice to keep from a tie)
            on_choices: None,
            also: None,
        },
        Case {
            id: "dory",
            family: "Nemotron-Labs Dory (nGPT: weightless L2 norms, the normalized residual, queries and the gate scaled a channel, the MLP's sums scaled; its middle layers run twice from the entry's norm, keys and values a pass)",
            weights: Weights::Random(dory_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (no router and no indexer: no choice to keep from a tie)
            on_choices: None,
            also: None,
        },
        Case {
            id: "inkling",
            family: "Inkling (relative logits, a log-scaled temperature, short convolutions with their residual on the keys, values and outputs, experts beside shared ones the router weighs among them)",
            weights: Weights::Random(inkling_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores plus a choice bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "inkling2",
            family: "Inkling 2 (queries, keys and relative states clipped to an L2 length, dynamic short convolutions on the full layers' keys and values, a sink a token, an output gate, three inputs on the full layers, residuals mixed by attention over groups of layers, capped SwiGLU experts, a capped head)",
            weights: Weights::Random(inkling2_random),
            engine: inkling2_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores plus a choice bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "inkling2-mini",
            family: "Inkling 2 Mini (Inkling 2's layers with the middle ones run three times: each later pass from the run's entry, a message of the pass before into every query, key, value and feed-forward input through a gate)",
            weights: Weights::Random(inkling2_mini_random),
            engine: inkling2_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores plus a choice bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "alice",
            family: "AliceAI (the Kimi delta attention with no bound on its forget gate, closed by a gated full attention, on the blocks' depth mix; sigmoid-routed experts beside a gated shared expert)",
            weights: Weights::Random(alice_random),
            engine: alice_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores plus a choice bias: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "beam",
            family: "Beam (sliding layers with the rotary and full layers whose queries scale with position, a gate with a bias a head, a residual of two factors of its depth, grouped experts, a capped head)",
            weights: Weights::Random(beam_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 inside the best group: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "axk2",
            family: "A.X-K2 (gated RMS norms, the latent attention's queries and gate one product of the normed and raw query latents, an indexer turning in halves, experts in groups whose others rank 0)",
            weights: Weights::Random(axk2_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 4 experts of 16 and its indexers 8 tokens: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "dots3",
            family: "dots3.note (two sorts of latent attention, indexed or sliding with latents of 1,024, their latents scaled, the shared key part normed, a gate a head; sigmoid-routed experts beside a shared one)",
            weights: Weights::Random(dots3_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 and its indexers 48 tokens: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "longcat",
            family: "LongCat-Flash (two latent attentions and two MLPs a layer, their latents scaled after their norms; experts on the first MLP's normed input added last, among them experts that are the identity)",
            weights: Weights::Random(longcat_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 3 experts of 12 by a softmax: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "hy4",
            family: "Hy4's first release (Hunyuan's latent attention on streams that do not mix, its indexer a key a token whose trailing channels turn; layers that take the picks of the last layer with an indexer)",
            weights: Weights::Random(hy4_random),
            engine: hunyuan_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores, and its indexers the best 12 tokens: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "longcat-lite",
            family: "LongCat-Flash-Lite (LongCat-Flash's layers after a hashed n-gram embedding averaged with the word embedding: a table an order and a split, each row projected)",
            weights: Weights::Random(longcat_lite_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 3 experts of 12 by a softmax: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "hunyuan",
            family: "Hunyuan (the latent attention with sinks, in a window or over its indexer's groups, on streams that do not mix; an n-gram memory; experts in a latent)",
            weights: Weights::Random(hunyuan_random),
            engine: hunyuan_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by sigmoid scores, its indexers 2 groups: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen35",
            family: "Qwen3.5 family (Gated DeltaNet and gated attention: Qwen3.8-27B's layout)",
            weights: Weights::Random(qwen35_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "qwen35-wide",
            family: "Qwen3.5 family, the wide shape (three value heads to a key head, a head of its own, the text model of a checkpoint with a vision tower)",
            weights: Weights::Random(qwen35_wide_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "minicpm",
            family: "MiniCPM-V's text model (the Qwen3.5 layout under its wrapper's names, its vision tower and merger left)",
            weights: Weights::Random(minicpm_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "qwen35moe",
            family: "Qwen3.5 family with experts (Gated DeltaNet, gated attention, softmax-routed experts with a gated shared expert)",
            weights: Weights::Random(qwen35moe_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen38moe",
            family: "Qwen3.8-2.4T-A95B's layout (the Qwen3.5 layout with experts at the release's ratios of heads: 8 linear-attention value heads to a key head, 16 query heads to a key-value head; 10 experts a token and the gated shared expert)",
            weights: Weights::Random(qwen38moe_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "intern",
            family: "Intern-S2 (the Qwen3.5 layout with experts, its routers and routed experts banks several layers read, each layer its own gated shared expert)",
            weights: Weights::Random(intern_random),
            engine: qwen35_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 8 experts of 64 by the softmax: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "muse",
            family: "Muse Spark (sliding and full attention, mixture of experts)",
            weights: Weights::Random(crate::muse_ref::random),
            engine: muse_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "kimi",
            family: "Kimi-K3 (delta attention, latent attention, mixture of experts)",
            weights: Weights::Random(|d| crate::kimi_ref::random(d, 1, true, 8)),
            engine: kimi_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "kimi-dsa",
            family: "Kimi-K3 family with the newer config's sparse attention (latent attention over the tokens its indexer picks, a key a token, RMS-normed)",
            weights: Weights::Random(crate::kimi_ref::random_dsa),
            engine: kimi_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "kimi-k31",
            family: "Kimi-K3.1-Pro's layout as released (Kimi-K3's under the kimi_k31 wrapper; its sparse attention's keys LayerNorm-ed with a bias, index heads of 128)",
            weights: Weights::Random(crate::kimi_ref::random_k31),
            engine: kimi_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "glm-dsa",
            family: "GLM-5.3's layout (glm_moe_dsa: the latent attention with its rotary on every layer, indexers of their own and shared, the plain residual, a dense MLP and experts)",
            weights: Weights::Random(glm_dsa_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "glm-dsa-f8",
            family: "GLM-5.3's layout as released in FP8 (the attention's, the indexer's, the dense MLP's and the experts' matrices E4M3 with fp32 block scales, held as released)",
            weights: Weights::Random(glm_dsa_f8_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "glm-looped",
            family: "the GLM layout with a looped run (GLM-5.3's small layout, its layers 1 and 2 run twice over the same weights: keys and values a pass, the same experts, the final norm between the passes; a made-up model)",
            weights: Weights::Random(glm_looped_random),
            engine: glm_dsa_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "deepseek-v4",
            family: "DeepSeek-V4 (four residual streams, compressed attention, mixture of experts)",
            weights: Weights::Random(|d| crate::dsv4_ref::random(d, None)),
            // (held in three parts, `dsv4_also` has the second and third: the engine and the reference both WITHOUT the release's simulated quantizations, on the
            // engine's choices at the kind's bound; the quantizing operations bit for bit on the reference's own input; and the whole model with them, printed)
            engine: dsv4_engine,
            cpu: Some(dsv4_cpu),
            vocab: 4096,
            on_choices: Some(dsv4_drive),
            also: Some(dsv4_also),
        },
        Case {
            id: "gemma4",
            family: "Gemma 4 (sliding and global attention, K = V, soft-capped head)",
            weights: Weights::Random(gemma4_random),
            engine: gemma4_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "embeddinggemma2",
            family: "EmbeddingGemma 2 (Gemma 4's layers, a two-sided sliding window, per-layer inputs of the projection alone)",
            weights: Weights::Random(embeddinggemma2_random),
            engine: embeddinggemma2_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: Some(embeddinggemma2_also),
        },
        Case {
            id: "modernbert",
            family: "ModernBERT (an encoder: LayerNorms, a two-sided sliding window, q, k and v rows of one matrix, a GELU gate by erf)",
            weights: Weights::Random(modernbert_random),
            engine: dense_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (no router and no indexer: no choice to keep from a tie)
            on_choices: None,
            also: Some(modernbert_also),
        },
        Case {
            id: "gemma4-kv",
            family: "Gemma 4 E2B/E4B layers (KV sharing across layers, the double-wide MLP)",
            weights: Weights::Random(gemma4_kv_random),
            engine: gemma4_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "qwen4x",
            family: "Qwen3.8-Flash-Next (Gated DeltaNet, indexed attention, hyper-connections, per-layer embeddings, mixture of experts)",
            weights: Weights::Random(qwen4x_random),
            engine: qwen4x_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen4",
            family: "Qwen4 (the preview's layers under the release's class: two value heads a key head, eight query heads a key-value head, an n-gram table padded to 512 rows)",
            weights: Weights::Random(qwen4_random),
            engine: qwen4x_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen4x-cb",
            family:
                "Qwen3.8-Flash-Next family through the expert cache (hidden 2,560, two-bit codebook experts of 640 neurons from a pack, 3 places of 8 a layer)",
            weights: Weights::Random(qwen4x_cb_random),
            engine: qwen4x_cb_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        // (Ibis's three modes, each as `glyd run qwen3.8-flash-next:MODE` loads its published pack: `MODE_CASES`)
        Case {
            id: "qwen4x-precise",
            family: "Ibis's precise mode (Qwen3.8-Flash-Next family through the expert cache: the precise-v2 pack's experts, three-bit and two-bit trellis rows; the rest at six bits)",
            weights: Weights::Random(|d| qwen4x_mode_random(d, crate::qwen4x::PackMode::Precise)),
            engine: |d, l| qwen4x_mode_engine(d, l, crate::qwen4x::PackMode::Precise),
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen4x-best",
            family: "Ibis's best mode (Qwen3.8-Flash-Next family through the expert cache: the best-v2 pack's experts, three-bit and four-bit trellis rows; the rest at six bits)",
            weights: Weights::Random(|d| qwen4x_mode_random(d, crate::qwen4x::PackMode::Best)),
            engine: |d, l| qwen4x_mode_engine(d, l, crate::qwen4x::PackMode::Best),
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen4x-fast",
            family: "Ibis's fast mode (Qwen3.8-Flash-Next family through the expert cache: the fast pack's experts, two-bit trellis rows; the rest at four bits, the attention blocks' own and the LM head at five)",
            weights: Weights::Random(|d| qwen4x_mode_random(d, crate::qwen4x::PackMode::Fast)),
            engine: |d, l| qwen4x_mode_engine(d, l, crate::qwen4x::PackMode::Fast),
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "qwen4x-s2",
            family:
                "Qwen3.8-Flash-Next family with other counts (2 streams, index heads of 64 over pools of 2, no n-gram embedding, experts off the six-bit grid)",
            weights: Weights::Random(qwen4x_s2_random),
            engine: qwen4x_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "nemotron-h",
            family: "Nemotron-H (Mamba-2, attention, mixture of experts)",
            weights: Weights::Random(|d| crate::kcheck_nh::random(d, 0, 16)),
            engine: nemotron_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: None,
            also: None,
        },
        Case {
            id: "nemotron-puzzle",
            family: "Nemotron-H puzzle under the omni wrapper (each mixture-of-experts layer its own count of experts, width and count a token, in a latent)",
            weights: Weights::Random(crate::kcheck_nh::random_puzzle),
            engine: nemotron_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (held on its routers' choices, as a case with free routers must be: on the fixture's 186 tokens the reference's routers leave eleven
            // choices within 1e-3 of the next expert, the least 2.3e-5 (the layer of 24 experts, the long prompt's token 110: scores of 0.772204 and
            // 0.772183), which a bf16 engine takes either way. On an L4 one row was 1.9e-3 of KL from the reference and the others within the
            // bound; an RTX 4080 SUPER took ten choices the other way, the last decode row 8.3e-3 from the reference's own choices and 9.8e-6
            // from the reference taking the engine's (the layer of 24: expert 20 for 8, their scores 1.2e-4 apart), every one the reference
            // router's own choice on the engine's input. The floor test's storage roundings move none of them on the rows it holds)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "deepseek-v41",
            family: "DeepSeek-V4.1 (CSA2's shared compressed attention, lagged mHC, Engram, mixture of experts)",
            weights: Weights::Random(deepseek_v41_random),
            // (held in three parts as deepseek-v4 is, `dsv41_also` has the second and third: the compressed attention's executor and the kinds' reference both
            // WITHOUT the release's simulated quantizations, on the engine's own routers' and indexers' choices at the kind's bound; the quantizing operations of
            // its release's form (FP8 blocks of 32) bit for bit on the reference's own input; and the whole model with them against the reference simulating them,
            // printed)
            engine: dsv4_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: Some(dsv41_also),
        },
        Case {
            id: "ernie",
            family: "ERNIE 5.5 (compressed and latent attention on four residual streams normed with the epsilon outside the root, heads mixed and gated by the query latent, sinks and a window beside the picks, two routers' experts in a latent, the logits corrected)",
            weights: Weights::Random(ernie_random),
            engine: ernie_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            // (its routers take 2 experts of 8 by the sum of two sigmoid scores: near ties that a bf16 engine takes either way)
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "ernie-gguf",
            family: "ERNIE 5.5 as its GGUF files hold it (the ernie case's model with each layer's heads' mix held whole, I + V U^T, as llama.cpp's converter stores it)",
            weights: Weights::Random(ernie_gguf_random),
            engine: ernie_engine,
            cpu: Some(described_cpu),
            vocab: 4096,
            on_choices: Some(ref_drive),
            also: None,
        },
        Case {
            id: "glm",
            family: "GLM-5.3 (delta attention, sparse attention, mixture of experts)",
            weights: Weights::Random(|d| crate::glm::random(d, false, None)),
            engine: glm_engine,
            cpu: Some(described_cpu),
            vocab: 2048,
            // (its indexers keep 2 pools of up to 6 and its routers 4 experts of 16, each weighing about 0.6: near ties that rounding alone takes the other
            // way, `tests::glm_reference_with_its_residual_rounded`)
            on_choices: Some(ref_drive),
            also: None,
        },
    ]
}

pub fn find_case(id: &str) -> Result<Case> {
    cases().into_iter().find(|c| c.id == id).ok_or_else(|| Error(format!("no case {id}: {}", cases().iter().map(|c| c.id).collect::<Vec<_>>().join(", "))))
}

/// The directory a case's model is in: the Hub's cache for a real checkpoint, else a random model made under `scratch`.
fn model_dir(c: &Case, scratch: &Path) -> Result<PathBuf> {
    match &c.weights {
        Weights::Hub(id) => {
            if let Ok(s) = glyd_gpu::save::Source::find(id) {
                return Ok(s.dir);
            }
            // (not in the cache: downloaded into it, as the Hub's files are for a run; the persistent volume of the GPU runner keeps them for the next)
            let ui = std::cell::RefCell::new(crate::ui::Ui::new());
            let (hub, remote, wanted) = crate::store::hub_plan_as(id, &ui, true).map_err(|r| Error(r.to_string()))?;
            crate::store::download(&hub, &remote, &wanted, id, &ui).map_err(|r| Error(r.to_string()))?;
            glyd_gpu::save::Source::find(id).map(|s| s.dir).map_err(|e| Error(format!("{id}: {e}")))
        }
        Weights::Random(make) => {
            let dir = scratch.join(c.id);
            if !dir.join("config.json").exists() {
                make(&dir)?;
            }
            Ok(dir)
        }
    }
}

/// The key of this GPU's pins (a fixture's `gpu`, its file `CASE.KEY[.LEVEL].json.gz`): the kernel set it runs and the SMs it launches them on
/// (`fold::kernel_set`: sm89-geforce-80sm on an RTX 4080 SUPER, sm89-l4-58sm on an L4), all that makes the engine's bits on a GPU.
pub fn pin_key() -> Result<String> {
    let d = crate::dev::Dev::new(0)?;
    Ok(crate::fold::kernel_set(d.cc, &d.name, d.sms))
}

/// A fixture's file name in a directory: CASE.json.gz for a reference's, CASE.KEY.json.gz for a pin of the kernel set KEY (`pin_key`) at penguin and
/// CASE.KEY.LEVEL.json.gz at another level.
pub fn fixture_name(case: &str, key: Option<&str>, level: &str) -> String {
    match key {
        None => format!("{case}.json.gz"),
        Some(k) if level == "penguin" => format!("{case}.{k}.json.gz"),
        Some(k) => format!("{case}.{k}.{level}.json.gz"),
    }
}

/// A case's fixtures: CASE.json.gz (a reference's) and CASE.*.json.gz (an engine's own bits on a kernel set, `pin_key`).
fn fixture_files(dir: &Path, id: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = io(std::fs::read_dir(dir))
        .map_err(|e| Error(format!("{}: {}", dir.display(), e.msg)))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_string();
            n.ends_with(".json.gz") && (n == format!("{id}.json.gz") || n.starts_with(&format!("{id}.")))
        })
        .collect();
    v.sort();
    if v.is_empty() {
        return err(format!("{}: no fixture of {id}", dir.display()));
    }
    Ok(v)
}

/// Where the random models are made: --scratch DIR (the caller's own, kept), else a directory of this run alone (the process and the time in its name, 0700 where the system has modes), removed
/// when the run ends: a path another user could have made first, or one a stale run left, is never read back as a model.
struct Scratch {
    dir: PathBuf,
    own: bool,
}

impl Scratch {
    fn new(a: &crate::args::Args) -> Result<Scratch> {
        if let Some(d) = a.flag("scratch") {
            return Ok(Scratch { dir: PathBuf::from(d), own: false });
        }
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("glyd-logits-{}-{nanos}", std::process::id()));
        io(std::fs::create_dir(&dir))?; // (an error where it exists)
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            io(std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)))?;
        }
        Ok(Scratch { dir, own: true })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.own {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }
}

fn fixtures_dir(a: &crate::args::Args) -> PathBuf {
    // (the source tree's, found when the command runs: no folder is written into the program, #259)
    a.flag("fixtures").map(PathBuf::from).unwrap_or_else(|| crate::packcheck::source_dir().join("tests/logits"))
}

/// `logitscheck [CASE...] [--fixtures DIR] [--scratch DIR] [--cpu-ref | --cpu-backend] [--level L]`: each case's engine (or CPU reference, or the CPU backend through its
/// step: `cpu_backend_held`) against its fixture at each level the fixture bounds. Exit 1 where one is not within,
/// and where a case had no fixture this GPU can be held to (every one of them another kernel set's bits, `pin_key`): a case with nothing compared is not one within its bounds.
/// A line says what held it (`Held`): PASS a reference's bound kept, PIN the engine's own recorded bits unchanged. The last lines count them apart ("N held to a
/// reference, M pinned, K not held") and name the cases pinned only (no reference of another implementation: GLM-5.3's case today) and not held.
pub fn check(a: &crate::args::Args) -> Result<()> {
    let fixtures = fixtures_dir(a);
    let want: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    let mut all = cases();
    if !want.is_empty() {
        all.retain(|c| want.contains(&c.id));
        if all.len() != want.len() {
            return err(format!("cases: {}", cases().iter().map(|c| c.id).collect::<Vec<_>>().join(", ")));
        }
    }
    if a.has("list-cases") {
        for c in &all {
            println!("{:12} {}", c.id, c.family);
        }
        return Ok(());
    }
    let (cpu, only_level) = (a.has("cpu-ref"), a.flag("level"));
    let backend = a.has("cpu-backend");
    let scratch = Scratch::new(a)?;
    let (mut failed, mut ran) = (Vec::new(), 0usize);
    let mut tally = Tally::default();
    let t_all = std::time::Instant::now();
    let gpu = pin_key().ok();
    for c in &all {
        let dir = model_dir(c, &scratch.dir)?;
        let (mut others, mut waiting) = (Vec::new(), false);
        let (refs_before, pins_before) = (tally.refs, tally.pins);
        for path in fixture_files(&fixtures, c.id)? {
            let fx = Fixture::read(&path)?;
            if (cpu || backend) && fx.gpu.is_some() {
                continue; // (an engine's own bits: not what a CPU reference makes)
            }
            // (--cpu-backend: the CPU backend through its step, a long prompt in chunks of 64, against the reference's fixture: its own rows to the bit)
            if backend {
                let (ok, line) = cpu_backend_held(c.id, &dir, &fx, 64)?;
                (ran, tally.refs) = (ran + 1, tally.refs + 1);
                println!("{line}");
                if !ok {
                    failed.push(format!("{} on the CPU backend", c.id));
                }
                continue;
            }
            if let (Some(want), Some(have)) = (&fx.gpu, &gpu) {
                if want != have && !cpu {
                    println!(
                        "SKIP {:12} {}: the bits of the kernel set {want}, this GPU's is {have}",
                        c.id,
                        path.file_name().unwrap_or_default().to_string_lossy()
                    );
                    others.push(want.clone());
                    continue;
                }
            }
            let levels: Vec<&LevelBound> = fx.bounds.iter().filter(|b| only_level.is_none_or(|l| l == b.level) && (!cpu || b.level == "penguin")).collect();
            for lb in levels {
                let t0 = std::time::Instant::now();
                let mut run = if cpu {
                    match c.cpu {
                        Some(f) => f(&dir)?,
                        None => continue,
                    }
                } else {
                    match (c.engine)(&dir, &lb.level) {
                        // (a family whose CPU reference stands before its engine: its fixture is the reference's, checked with --cpu-ref)
                        Err(e) if e.msg.contains(NOT_ON_EXECUTOR) => {
                            println!("SKIP {:12} {}: {}", c.id, lb.level, e.msg);
                            waiting = true;
                            continue;
                        }
                        r => r?,
                    }
                };
                let load = t0.elapsed().as_secs_f64();
                let got = drive(run.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
                let v = compare(&fx, &lb.bound, &got);
                ran += 1;
                // (under --cpu-ref the reference runs against its own fixture: a reference's line)
                let held = fx.held();
                tally.add(held);
                // (a case that asks: the verdict is the engine's on its own routers' choices; the line below still has its rows against the reference's own)
                let chosen = if let (Some(forced), false, None, false) = (c.on_choices, cpu, &fx.gpu, lb.bound == Bound::Bits) {
                    run.choices(true)?;
                    let traced = drive(run.as_mut(), &fx.prompt, &fx.decode, &fx.long);
                    let h = match run.choices(false)? {
                        Some(ch) => held_on_choices("the engine", &dir, &fx, &lb.bound, &traced?, &ch, &forced(&dir, &fx, None, None)?, forced)?,
                        None => return err(format!("{}: its engine gives no view of its routers' choices", c.id)),
                    };
                    Some(h.routing && h.logits)
                } else {
                    None
                };
                // (the lossless level: the experts the engine holds are the checkpoint's, bit for bit)
                let experts = if lb.level == "penguin" && !cpu { experts_line(&dir, run.as_mut())? } else { None };
                // (what the case holds beside its rows, on the reference's fixture on a GPU: its lines come before the case's)
                let also = match (c.also, cpu, &fx.gpu) {
                    (Some(f), false, None) => f(&dir, &fx, lb)?,
                    _ => true,
                };
                let ok = chosen.unwrap_or(v.ok) && experts.as_ref().is_none_or(|e| e.0) && also;
                let bound = format!("{}; {}", bound_words(&lb.bound), held.tag());
                let name = path.file_name().unwrap_or_default().to_string_lossy().replace(".json.gz", "");
                println!(
                    "{} {:20} {:8} {:3} rows: bits-equal {}, KL mean {:.2e} max {:.2e}, best token {}/{} with a lead, largest logit difference {:.4}  [{bound}{}] ({load:.1} s to load, {:.1} s)",
                    if ok { held.passed() } else { "FAIL" },
                    name,
                    lb.level,
                    v.rows,
                    v.identical,
                    v.mean_kl,
                    v.max_kl,
                    v.top1.0,
                    v.top1.1,
                    v.max_dlogit,
                    match chosen {
                        Some(h) => format!(
                            "; these figures are against the reference's own choices ({}), the verdict is on the engine's choices ({}): the lines above",
                            if v.ok { "within the bound" } else { "PAST the bound" },
                            if h { "on its own router inputs its choices apart the reference router's or near ties, its logits within the bound" } else { "not held" }
                        ),
                        None => String::new(),
                    },
                    t0.elapsed().as_secs_f64()
                );
                for n in v.notes.iter().take(6) {
                    println!("       {n}");
                }
                if let Some((good, line)) = &experts {
                    println!("       {}{line}", if *good { "" } else { "FAIL " });
                }
                if !ok {
                    failed.push(format!("{name} at {}", lb.level));
                }
            }
        }
        // (a case no reference held: pinned only; its engine not built; or nothing compared, every fixture it has being another kernel set's bits)
        others.sort();
        others.dedup();
        let (refs, pins) = (tally.refs - refs_before, tally.pins - pins_before);
        let how = format!(
            "no pin of this kernel set ({}) recorded: logitsrecord {} --from engine --bound bits --out {} on a GPU of it",
            gpu.as_deref().unwrap_or("unknown"),
            c.id,
            fixtures.display()
        );
        match tally.case(c.id, refs, pins, waiting, &others) {
            Some(line) if line.starts_with("FAIL") => println!("{line}; {how}"),
            Some(line) => println!("{line}"),
            // (held to a reference, its pins all another kernel set's: said, and counted apart)
            None if pins == 0 && !others.is_empty() && !cpu => {
                println!("     {:12} {how}", c.id);
                tally.unpinned.push(c.id.to_string());
            }
            None => {}
        }
    }
    failed.extend(tally.failed());
    println!("{ran} comparisons in {:.1} s against {}: {}", t_all.elapsed().as_secs_f64(), fixtures.display(), tally.summary());
    if failed.is_empty() {
        println!("every comparison made is kept: a reference's bound, or a pin's bits unchanged (a pin does not show the logits are right)");
        Ok(())
    } else {
        println!("OFF: {}", failed.join(", "));
        drop(scratch); // (the process exits next: the private directory is removed first)
        std::process::exit(1);
    }
}

// ---- the description path against the CPU reference on its own choices, layer by layer (R3b, #137; R3d, #140)

/// The cases `paritycheck` takes: (case, the description path). (R3b retired Qwen3.5's, Gemma 4's and Nemotron-H's hand-written engines on their parity
/// records, #410 and the R3b pull requests; R3d Ibis's, the last, once the executor served its model.)
type ParityCase = (&'static str, fn(&Path, &str) -> Result<Box<dyn Run>>);

fn parity_cases() -> Vec<ParityCase> {
    vec![("qwen4x", qwen4x_desc), ("qwen4x-s2", qwen4x_desc)]
}

/// The experts of the random Qwen3.8-Flash-Next at a level: a lossy level's codes, lossless at penguin.
fn qwen4x_experts(level: &str) -> Result<Layout> {
    Ok(crate::dynamic::qwen4x::experts_at(level_layout(level)?))
}

/// The description executor (src/dynamic/qwen4x.rs) on the random model: the other matrices lossless, the experts at the level.
fn qwen4x_desc(dir: &Path, level: &str) -> Result<Box<dyn Run>> {
    boxed(crate::dynamic::qwen4x::load_level(dir, &dyn_opts(Some(Layout::Tiered)), qwen4x_experts(level)?))
}

/// `paritycheck [CASE...] [--level L] [--scratch DIR]`: each case of Qwen3.8-Flash-Next (qwen4x, qwen4x-s2) on the description executor: the same random
/// model, prompt and decode tokens as the case's fixture, at each level the fixtures bound, held to the CPU reference of the layer kinds (the case's
/// fixture). Required of the executor:
///   1. wherever its router's choice is not the reference's own, the reference's router on the executor's own input row for that token and layer
///      takes the executor's choice, or one less than `NEAR` from it by its ranks on that input (`held_on_choices`: why the same input);
///   2. its logits are within the kind's bound for the lossless level of the reference taking its choices, every row. The bound is the case's
///      fixture's, which must be the one the Qwen3.5 layout's fixture holds (tests/logits/qwen35.json.gz): a family has no bound of its own;
///   3. its best token is the reference's own on every row where the reference's lead clears `CLEAR_LEAD`; a row below it is printed, not required.
///
/// Printed beside them and not required: each row's KL against the reference's own choices (never left out); its residual after each layer against the
/// reference's; and what the executor's first choice apart leaves in the rows after it, by the kind of state that carries it (`carry_lines`). Exit 1
/// where a requirement fails. With `--choice ROW:LAYER` no engine runs: the reference alone takes the nearest other choice in that row's pass and layer,
/// and the same lines say what it leaves (any machine, no GPU). (Ibis's own engine ran beside it here until it was deleted: its record is
/// tests/fixtures/qwen4x_ibis_rows.json.gz, which `runtime::describe_tests` holds the reference to.)
pub fn parity(a: &crate::args::Args) -> Result<()> {
    let want: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    let pairs: Vec<ParityCase> = parity_cases().into_iter().filter(|p| want.is_empty() || want.contains(&p.0)).collect();
    if !want.is_empty() && pairs.len() != want.len() {
        return err(format!("cases: {}", parity_cases().iter().map(|p| p.0).collect::<Vec<_>>().join(", ")));
    }
    let (fixtures, scratch, only_level) = (fixtures_dir(a), Scratch::new(a)?, a.flag("level"));
    let kind_bound = |level: &str| -> Result<Bound> {
        let f = Fixture::read(&fixtures.join("qwen35.json.gz"))?;
        f.bounds.into_iter().find(|b| b.level == level).map(|b| b.bound).ok_or_else(|| Error(format!("the Qwen3.5 layout's fixture bounds no level {level}")))
    };
    // (--choice ROW:LAYER: no engine; the reference alone with the nearest other choice in that row's pass and layer)
    let choice = match a.flag("choice") {
        Some(c) => {
            let parse = |x: &str| x.parse::<usize>().map_err(|_| Error(format!("--choice {c}: ROW:LAYER")));
            let (row, layer) = c.split_once(':').ok_or_else(|| Error(format!("--choice {c}: ROW:LAYER")))?;
            Some((parse(row)?, parse(layer)?))
        }
        None => None,
    };
    let mut failed = Vec::new();
    for (id, desc) in pairs {
        let c = find_case(id)?;
        let dir = model_dir(&c, &scratch.dir)?;
        let files = fixture_files(&fixtures, id)?;
        let all = files.iter().map(|p| Fixture::read(p)).collect::<Result<Vec<_>>>()?;
        // (the CPU reference's rows: what the executor is held to)
        let Some(cf) = all.iter().find(|f| f.gpu.is_none()) else { return err(format!("{id}: no fixture of the CPU reference in {}", fixtures.display())) };
        if let Some((row, layer)) = choice {
            let own = ref_drive(&dir, cf, None, None)?;
            let d = other_choice(cf, &own, row, layer)?;
            println!(
                "{id}: the reference's choice in row {row}'s pass, layer {layer}: {:?}, the nearest other {:?} for {:?}, margin {:.2e}",
                own.routed[layer][d.token].own, d.engine, d.reference, d.margin
            );
            carry_lines(&dir, cf, &own, &d)?;
            continue;
        }
        let mut levels: Vec<String> = Vec::new();
        for b in all.iter().flat_map(|f| &f.bounds) {
            if !levels.contains(&b.level) && only_level.is_none_or(|l| l == b.level) {
                levels.push(b.level.clone());
            }
        }
        // (the bound: the lossless level's, the case's fixture's and the kind's the same)
        let Some(bound) = cf.bounds.iter().find(|b| b.level == "penguin").map(|b| b.bound.clone()) else {
            return err(format!("{id}: its reference fixture bounds no penguin level"));
        };
        let kind = kind_bound("penguin")?;
        let bound_ok = bound == kind;
        println!(
            "{id}: the bound {bound:?}{}",
            if bound_ok { ", the Qwen3.5 layout's fixture's".to_string() } else { format!(": NOT the Qwen3.5 layout's fixture's {kind:?}") }
        );
        let own = ref_drive(&dir, cf, None, None)?;
        let same = own.rows.iter().zip(&cf.rows).filter(|(l, r)| hash_of(l) == r.hash).count();
        let drift = own.rows.iter().zip(&cf.rows).map(|(l, r)| kl_of(r, l)).fold(0f64, f64::max);
        println!("     the reference run here against its fixture: {same}/{} rows the same bits, KL at most {drift:.2e}", cf.rows.len());
        let cpu_layers = cpu_layers(&dir, &cf.prompt)?;
        let arg = |v: &[f32]| v.iter().enumerate().fold(0, |b, (j, &x)| if x > v[b] { j } else { b });
        // (an engine's rows, its rows again with its routers' choices read (those passes eager) and the choices, its layers after the prompt)
        type Ran = (Vec<Vec<f32>>, Vec<Vec<f32>>, Option<Routing>, Option<Vec<Vec<f32>>>);
        let ran = |r: &mut dyn Run| -> Result<Ran> {
            let rows = drive(r, &cf.prompt, &cf.decode, &cf.long)?;
            let layers = r.layers(&cf.prompt)?;
            r.choices(true)?;
            let traced = drive(r, &cf.prompt, &cf.decode, &cf.long);
            let choices = r.choices(false)?;
            Ok((rows, traced?, choices, layers))
        };
        for level in levels {
            let mut ok = bound_ok;
            let mut why: Vec<String> = if bound_ok { Vec::new() } else { vec!["the fixture's bound is not the kind's".into()] };
            let mut new = desc(&dir, &level)?;
            let (new_rows, new_traced, new_choices, new_layers) = ran(new.as_mut())?;
            if level == "penguin" {
                if let Some((good, line)) = experts_line(&dir, new.as_mut())? {
                    println!("     {line}");
                    if !good {
                        ok = false;
                        why.push("the lossless level's experts on the GPU are not the checkpoint's".into());
                    }
                }
            }
            drop(new);
            if let Some(nl) = &new_layers {
                layer_lines(nl, &cpu_layers);
            }
            // (the executor against the reference's own rows: never left out)
            {
                let v = compare(cf, &bound, &new_rows);
                println!(
                    "     the executor against the reference's own rows: bits-equal {}/{}, KL mean {:.2e} max {:.2e}, best token {}/{} with a lead ({})",
                    v.identical,
                    v.rows,
                    v.mean_kl,
                    v.max_kl,
                    v.top1.0,
                    v.top1.1,
                    if v.ok { "within the bound" } else { "PAST the bound" }
                );
            }
            // 3. the best token where the reference's lead is clear; every row's lead, best tokens and KL
            let mut unclear = Vec::new();
            for (i, r) in cf.rows.iter().enumerate() {
                let lead = if r.logits.len() > 1 { r.logits[0] - r.logits[1] } else { f32::INFINITY };
                let n = arg(&new_rows[i]) as u32;
                println!("       row {i:2}: the reference's best {} by {lead:.4}; the executor's {n} KL {:.2e}", r.ids[0], kl_of(r, &new_rows[i]));
                if n != r.ids[0] {
                    if lead > CLEAR_LEAD {
                        ok = false;
                        why.push(format!("row {i}: the best token is {n}, the reference's {} leads by {lead:.4}", r.ids[0]));
                    } else {
                        unclear.push(format!("row {i} ({n} for {}, lead {lead:.4})", r.ids[0]));
                    }
                }
            }
            if !unclear.is_empty() {
                println!("     the executor's best token is not the reference's where its lead is {CLEAR_LEAD} or less (not required): {}", unclear.join(", "));
            }
            // 1. and 2. on the engine's own choices
            let traced_same = new_rows.iter().zip(&new_traced).filter(|(x, y)| x == y).count();
            println!("     the executor's rows with its choices read (every pass eager): {traced_same}/{} the same bits as without", new_rows.len());
            match &new_choices {
                Some(ch) => {
                    let h = held_on_choices("the executor", &dir, cf, &bound, &new_traced, ch, &own, ref_drive)?;
                    if !h.routing {
                        ok = false;
                        why.push("on its own input a router's choice differs from the reference router's by more than a near tie".into());
                    }
                    if !h.logits {
                        ok = false;
                        why.push("the logits are past the bound of the reference taking the executor's choices".into());
                    }
                    // (what the first choice apart leaves in the rows after it: a measurement, which decides nothing)
                    if let Some(Err(e)) = h.apart.first().map(|d| carry_lines(&dir, cf, &own, d)) {
                        println!("     what the first choice apart leaves was not measured: {}", e.msg);
                    }
                }
                None => {
                    ok = false;
                    why.push("the executor gave no view of its routers' choices".into());
                }
            }
            println!(
                "{} {id:12} {level:8} {} rows{}",
                if ok { "PASS" } else { "FAIL" },
                new_rows.len(),
                if ok { ": the routers' choices, the logits on them and the clear best tokens hold".to_string() } else { format!(": {}", why.join("; ")) }
            );
            if !ok {
                failed.push(format!("{id} at {level}"));
            }
        }
    }
    if failed.is_empty() {
        println!("the description executor is within the kinds' reference on every case");
        Ok(())
    } else {
        println!("OFF: {}", failed.join(", "));
        drop(scratch);
        std::process::exit(1);
    }
}

/// The nearest other choice to the reference's own in the pass of fixture row `row` (its last token) and mixture-of-experts layer `layer`: the best
/// expert the router left out for the last one it took, as an engine's choice apart there (`Apart`, its margin the choice's own).
fn other_choice(fx: &Fixture, own: &RefRun, row: usize, layer: usize) -> Result<Apart> {
    let (p, d) = (fx.prompt.len(), fx.decode.len());
    if row > d || p == 0 {
        return err(format!("row {row}: the prompt's row 0 or a decode step's, 1 to {d}"));
    }
    let token = p + row - 1;
    let r = own
        .routed
        .get(layer)
        .and_then(|l| l.get(token))
        .ok_or_else(|| Error(format!("layer {layer}: the model has {} mixture-of-experts layers", own.routed.len())))?;
    let by = |a: &usize, b: &usize| r.rank[*b].total_cmp(&r.rank[*a]).then(a.cmp(b));
    let mut left: Vec<usize> = (0..r.rank.len()).filter(|e| !r.own.contains(e)).collect();
    left.sort_by(by);
    let mut took = r.own.clone();
    took.sort_by(by);
    let (Some(&inn), Some(&out)) = (left.first(), took.last()) else { return err(format!("layer {layer}: its router leaves no expert out")) };
    Ok(Apart { token, layer, reference: vec![out], engine: vec![inn], margin: r.gap })
}

/// What one choice of an engine that is not the reference's own (`d`) leaves behind it, on the reference alone: the reference run again taking that
/// one choice and its own everywhere else, each row's KL from its own run from the choice's row on (that row, then the rows that read the states its
/// pass wrote). And which states carry it: the same again with the states after that pass taken from the reference's own run for every kind of block
/// but one (the linear attentions' states and convolutions; the attentions' keys, values and index keys; the n-gram embedding's history), so the rows
/// after it differ by that one kind's states alone.
fn carry_lines(dir: &Path, fx: &Fixture, own: &RefRun, d: &Apart) -> Result<()> {
    use crate::runtime::kinds::{Body, Ffn, Mixer};
    type Model = crate::runtime::reference::model::RefModel;
    let (p, n) = (fx.prompt.len(), fx.prompt.len() + fx.decode.len());
    if d.token >= n {
        println!("     the first choice apart is in the long prompt's pass, which no later row reads");
        return Ok(());
    }
    let first: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
    // (the choice to take at that token: the reference's own experts there, with the engine's in the place of the ones it did not take)
    let mut choice: Vec<usize> = own.routed[d.layer][d.token].own.iter().copied().filter(|e| !d.reference.contains(e)).collect();
    choice.extend(&d.engine);
    let start = |flip: bool| -> Result<Model> {
        let mut m = ref_model(dir)?;
        let moe: Vec<usize> = (0..m.layers.len()).filter(|&b| matches!(m.layers[b].block.body, Body::Ffn(Ffn::Moe(_)))).collect();
        let Some(&b) = moe.get(d.layer) else { return err(format!("{} mixture-of-experts blocks, and a choice in layer {}", moe.len(), d.layer)) };
        if flip {
            m.layers[b].take = (0..=d.token).map(|t| if t == d.token { choice.clone() } else { Vec::new() }).collect();
        }
        Ok(m)
    };
    // (tokens `at` of the first sequence through `m`: the rows of the passes from the prompt's last on)
    let go = |m: &mut Model, at: std::ops::Range<usize>, rows: &mut Vec<Vec<f32>>| -> Result<()> {
        for i in at {
            let l = m.forward(&[first[i]], i as u32)?.pop().ok_or_else(|| Error("a token without logits".into()))?;
            if i + 1 >= p {
                rows.push(l);
            }
        }
        Ok(())
    };
    let from = row_of_token(fx, d.token).0;
    let kl = |rows: &[Vec<f32>]| -> Result<String> {
        let mut v = Vec::new();
        for (i, r) in rows.iter().enumerate().skip(from) {
            v.push(format!("row {i} {:.2e}", kl_of(&Row::from_logits(&own.rows[i])?, r)));
        }
        Ok(v.join(", "))
    };
    let (mut m, mut rows) = (start(true)?, Vec::new());
    go(&mut m, 0..n, &mut rows)?;
    println!(
        "     the reference taking that one choice ({}, layer {}: {:?} for {:?}) and its own everywhere else, each row's KL from its own run: {}",
        row_of_token(fx, d.token).1,
        d.layer,
        d.engine,
        d.reference,
        kl(&rows)?
    );
    let kinds: [(&str, &dyn Fn(&Body) -> bool); 3] = [
        ("the linear attentions' states and convolutions", &|b| matches!(b, Body::Mixer(Mixer::Linear(_)))),
        ("the attentions' keys, values and index keys", &|b| matches!(b, Body::Mixer(m) if !matches!(m, Mixer::Linear(_)))),
        ("the n-gram embedding's history", &|b| matches!(b, Body::Ngram(_))),
    ];
    for (what, which) in kinds {
        let (mut lender, mut m, mut rows, mut none) = (start(false)?, start(true)?, Vec::new(), Vec::new());
        go(&mut lender, 0..d.token + 1, &mut none)?;
        go(&mut m, 0..d.token + 1, &mut rows)?;
        let mut held = 0usize;
        for (a, b) in m.layers.iter_mut().zip(lender.layers.iter_mut()) {
            if which(&a.block.body) {
                held += 1;
            } else {
                std::mem::swap(&mut a.seqs, &mut b.seqs);
            }
        }
        go(&mut m, d.token + 1..n, &mut rows)?;
        println!("       with only {what} ({held} blocks) from that pass, every other state the reference's own: {}", kl(&rows)?);
    }
    Ok(())
}

/// The CPU f32 reference's residual after each layer of a prompt of the model in `dir` (from its description).
fn cpu_layers(dir: &Path, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    use crate::runtime::reference::model::{described_source, RefModel};
    let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(dir.join("config.json")))?).map_err(|e| Error(format!("config.json: {e}")))?;
    let desc = described_from(&cfg, dir)?;
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let mut m = RefModel::load(&desc, &described_source(&ck, &desc))?;
    m.record = Some(Vec::new());
    m.forward(tokens, 0)?;
    Ok(m.record.take().unwrap_or_default())
}

/// The executor's residual after each layer of a prompt against the CPU reference's: per layer the largest difference over the largest magnitude of the
/// reference's, and the values with the same bits.
fn layer_lines(new: &[Vec<f32>], cpu: &[Vec<f32>]) {
    if cpu.len() != new.len() {
        println!("     layers: the reference traced {}, the executor {}", cpu.len(), new.len());
    }
    for (l, (n, c)) in new.iter().zip(cpu).enumerate().filter(|(_, (n, c))| n.len() == c.len()) {
        let scale = c.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        let d = n.iter().zip(c).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
        let same = n.iter().zip(c).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        println!("     layer {l}: against the CPU reference apart by {d:.2e}, {same}/{} values the same bits", n.len());
    }
}

/// The per-level KL thresholds of a lossy level from the lossless one (mean, max over rows), per family's random model: Qwen3.5's and
/// Nemotron-H's are the bounds the qwen35 fixture holds for the engine against transformers in bf16 (tests/logits/qwen35.json.gz, about
/// twice a measured run); Gemma 4's random model moved more under every rounding, kestrel too (its levels have shipped since v0.30), so
/// its thresholds are about twice its own first measured run (RTX 4080 SUPER, 2026-11-21: mean/max KL kestrel 2.15e-2/1.03e-1, linnet
/// 3.70e-2/1.01e-1, wren 9.55e-2/2.27e-1; Nemotron-H's wren 8.5e-4/6.2e-3, its experts alone four-bit). (Measured on the draw before
/// `gemma4_shaped_random`'s, whose scores and head are well conditioned: they hold this one as upper bounds.)
pub const LEVEL_KL: [(&str, f64, f64); 3] = [("kestrel", 0.006, 0.015), ("linnet", 0.025, 0.05), ("wren", 0.09, 0.14)];
pub const LEVEL_KL_GEMMA4: [(&str, f64, f64); 3] = [("kestrel", 0.045, 0.21), ("linnet", 0.075, 0.21), ("wren", 0.19, 0.46)];
/// The puzzle Nemotron-H's (`nemotron-puzzle`): the shared thresholds at linnet and wren, its own at kestrel. Its routers are free here, and a lossy
/// level takes some of their near ties another way than penguin does (the reference leaves eleven choices of the fixture's tokens within 1e-3 of the
/// next expert): such a row is 3e-3 to 2e-2 of KL from penguin's whatever the level, where the level's own rounding is 2e-4 to 8e-4 a row at
/// kestrel. Measured on an RTX 4080 SUPER, 2026-12-03 (mean/max): kestrel 3.08e-3/1.36e-2 (four rows of the 14 with a choice apart: 1.36e-2, 8.5e-3,
/// 1.36e-2, 3.2e-3), linnet 3.77e-3/1.35e-2, wren 6.41e-3/1.93e-2. The shared kestrel thresholds (6e-3, 1.5e-2) leave that run a tenth of its max
/// and are under the row wren's run had (1.93e-2), which another GPU's kestrel may have as well: kestrel's are about twice the measured mean and
/// twice the largest such row seen at any level.
pub const LEVEL_KL_PUZZLE: [(&str, f64, f64); 3] = [("kestrel", 0.0065, 0.04), ("linnet", 0.025, 0.05), ("wren", 0.09, 0.14)];

/// The block levels' thresholds of a case (`levelcheck`, `level_bound`).
fn level_kl(case: &str) -> &'static [(&'static str, f64, f64)] {
    match case {
        c if c.starts_with("gemma4") => &LEVEL_KL_GEMMA4,
        "nemotron-puzzle" => &LEVEL_KL_PUZZLE,
        _ => &LEVEL_KL,
    }
}

/// The kind's lossless bound against the CPU reference of the layer kinds, the one every described case's fixture holds at penguin
/// (`tests::the_kinds_bound_is_every_described_fixtures`): KL mean 1e-4, max 2.5e-4 (`BESIDE_KL`), the best token the reference's at 85% of the rows
/// where its lead clears `CLEAR_LEAD`. `logitscheck` holds each case's engine to it on the case's fixture, `usercheck --ref` each row a scheduler served.
pub const KIND_BOUND: Bound = Bound::Kl { mean: BESIDE_KL.0, max: BESIDE_KL.1, top1: 0.85 };

/// How many of their grid's floor (`grid_floor`, the rows' mean) the rows of a lossless level may be from the reference's, where that is wider than the
/// kind's bound (`grid_bound`): the KL's mean, and its largest. The kind's bound was set on the random models, whose heads are drawn small (logits of an
/// RMS about 0.5). A release's largest logits are 8 to 32; the engine writes its logits in bf16, as the release's readers in bf16 do, and a bf16 there is
/// 1/16 or 1/8 from the next: a row of f32 logits rounded to bf16 and nothing else is KL 8e-5 to 3.3e-4 from itself in the mean (1.1e-3 at a row), past
/// the kind's bound with no engine in it. What bf16 activations between the layers add grows with the logits' size as the floor does. Measured on
/// granite-4.2-3b at penguin, 128 rows of tokens by a rule and 256 of a text (benchmarks/gpu/rtx4080s-lossless-bound-2026-12-06), in floors: the engine
/// 2.3 to 3.4 in the mean and 14 to 17 at its worst row, from transformers in float32 and from the reference alike; transformers in bf16 from itself
/// in float32, with its two attentions, 2.4 to 4.5 and 14 to 37. The mean's factor is about twice the worst reader's; the largest row's, which is one
/// row's chance (Aion 1.0's engine: 3.3 and 54), nearly three times, and under what would widen a random model's bound (the fixtures' largest floor is
/// 2.1e-6). LFM3-1.7B is past both (6.4 to 30 and about 200) and no reader of it in bf16 was run: it fails this bound too, and that is open.
pub const GRID_TIMES: (f64, f64) = (8.0, 100.0);

/// A reference's row against itself written as an engine writes logits, each the nearest bf16: `kl_of`'s KL (its largest logits, the rest as one bin whose
/// sum is left as it is). The floor of any row of bf16 logits against this one, whatever computed it: it grows with the square of the logits' size.
pub fn grid_floor(want: &Row) -> f64 {
    let lq: Vec<f64> = want.logits.iter().map(|&l| crate::runtime::reference::bf16(l) as f64 - want.lse).collect();
    let lp: Vec<f64> = want.logits.iter().map(|&l| l as f64 - want.lse).collect();
    let rest = (1.0 - lp.iter().map(|x| x.exp()).sum::<f64>()).max(0.0);
    let z = (lq.iter().map(|x| x.exp()).sum::<f64>() + rest).ln();
    let kl: f64 = lp.iter().zip(&lq).map(|(p, q)| p.exp() * (p - (q - z))).sum::<f64>() + rest * z;
    kl.max(0.0)
}

/// The bound a lossless level's rows are held to against the reference's rows `want` (`usercheck --ref`), and those rows' grid floor (`grid_floor`, their
/// mean): the kind's bound `kind`, or where it is wider `GRID_TIMES` of the floor (the KL's mean and its largest; the best token's share as it is). The
/// random models' rows keep the kind's bound (`tests::the_grid_bound_is_the_kinds_on_the_fixtures`).
pub fn grid_bound(kind: &Bound, want: &[Row]) -> (Bound, f64) {
    let floor = want.iter().map(grid_floor).sum::<f64>() / want.len().max(1) as f64;
    match kind {
        Bound::Kl { mean, max, top1 } => (Bound::Kl { mean: mean.max(GRID_TIMES.0 * floor), max: max.max(GRID_TIMES.1 * floor), top1: *top1 }, floor),
        Bound::Bits => (Bound::Bits, floor),
    }
}

/// The bound `usercheck --ref` holds the rows of a level to: the lossless level's, the kind's (`KIND_BOUND`; `grid_bound` of it, on the rows of a model
/// whose logits are large); a lossy level's, its threshold from the
/// lossless level (`LEVEL_KL`; Gemma 4's `LEVEL_KL_GEMMA4`, as `levelcheck` takes them): KL mean and max, with no floor of the best token (the levels
/// record none). An Ibis mode's case at its own level is held to the kind's bound, as at penguin: its model is on that level's grid (`qwen4x_mode_random`).
pub fn level_bound(case: &str, level: &str) -> Result<Bound> {
    if level == "penguin" || MODE_CASES.iter().any(|&(m, id)| id == case && mode_level(m) == level) {
        return Ok(KIND_BOUND);
    }
    level_kl(case)
        .iter()
        .find(|x| x.0 == level)
        .map(|&(_, mean, max)| Bound::Kl { mean, max, top1: 0.0 })
        .ok_or_else(|| Error(format!("{level}: no bound of the level (penguin, kestrel, linnet or wren)")))
}

/// A bound in words, as `logitscheck` prints it.
fn bound_words(b: &Bound) -> String {
    match b {
        Bound::Bits => "bits".to_string(),
        Bound::Kl { mean, max, top1 } => format!("KL mean <= {mean:.1e}, max <= {max:.1e}, top-1 >= {:.0}%", top1 * 100.0),
    }
}

/// The logits case whose loader names the model in `dir`, by its config's family (`support::Family`): `usercheck --ref --dir DIR` with no case.
pub fn case_of_dir(dir: &Path) -> Result<&'static str> {
    use crate::support::Family as F;
    let text = io(std::fs::read_to_string(dir.join("config.json"))).map_err(|e| Error(format!("{}: {}", dir.display(), e.msg)))?;
    Ok(match crate::runtime::config::family_of(&text) {
        Some(F::Qwen3) => "dense",
        // (every family the description is the whole of loads by the dense loader, as this case's does)
        Some(F::Layers) => "domynedge",
        Some(F::Qwen35) => "qwen35",
        Some(F::NemotronH) => "nemotron",
        Some(F::Gemma4) => "gemma4",
        Some(F::Kimi) => "kimi",
        Some(F::Glm) => "glm",
        Some(F::GlmDsa) => "glm-dsa",
        // (the latent attention's loader, GLM-5.3's: `glm::load_plain`)
        Some(F::MistralLarge) => "mistral",
        // (AliceAI is in Ling's row with a loader of its own layout, `dynamic::alice`)
        Some(F::Ling) if text.contains("\"alice_ai\"") => "alice",
        Some(F::Ling) => "ling",
        Some(F::DeepSeekV4) => "deepseek-v4",
        Some(F::DeepSeekV41) => "deepseek-v41",
        Some(F::Muse) => "muse",
        Some(F::FlashNext) => "qwen4x",
        Some(F::Qwen4) => "qwen4",
        Some(F::Ernie) => "ernie",
        Some(F::Hunyuan) => "hunyuan",
        // (the latent attention's loader, GLM-5.3's, a layer its five blocks: `glm::load_plain`)
        Some(F::LongCat) => "longcat",
        None => return err(format!("{}: no family the engine runs", dir.display())),
    })
}

/// The hummingbird level's KL thresholds from the lossless one (mean, max over rows), per mixture-of-experts family's random model: the
/// model's routed experts coded at 3 and 2 bits by use (src/hb_pack.rs) from a corpus pass over made-up documents (src/hb_usage.rs,
/// `synthetic`), every other matrix as released. Each is twice its family's first measured run, to two figures, as Gemma 4's above
/// (A10, 2026-11-25, the same figures in two runs: mean/max KL DeepSeek-V4 9.32e-2/1.30e-1, Muse Spark 2.10e-2/2.69e-2, Kimi-K3
/// 1.46e-2/2.92e-2, its first run once the corpus pass counted its layers; GLM-5.3-Flash 2.90e-2/4.79e-2, its first run once its
/// directory loaded, by the executor's loader). Kimi-K3's was measured on the draw before `kimi_ref::random_with`'s well-conditioned one,
/// which it holds as an upper bound (an A10, 2026-11-25: 6.17e-3/9.87e-3). Qwen4's (an L4, 2026-12-08: 2.42e-4/5.62e-4; its small model's routed
/// experts are a small part of each layer's output beside its shared expert and gated residuals). Granite's is a dense model's level (src/hb_dense.rs:
/// every attention and MLP product at 2 and 3 bits from a corpus pass's statistics, the embedding and the head at kestrel; an L4, 2026-12-10:
/// 9.17e-5/1.21e-4; its random model's logits are mostly its head's, each block's output added at 0.22).
pub const LEVEL_KL_HB: [(&str, f64, f64); 14] = [
    ("deepseek-v4", 0.19, 0.26),
    ("muse", 0.042, 0.054),
    ("kimi", 0.029, 0.058),
    ("glm", 0.058, 0.096),
    ("qwen4", 0.00048, 0.0011),
    ("granite", 0.00018, 0.00024),
    // (the described layers' families with experts, their experts' directory on the dense loader (#429), first measured on an L4: twice each)
    ("flint", 0.0049, 0.013),
    ("mellum", 0.027, 0.054),
    ("cohere2-moe", 0.00043, 0.0007),
    ("kolibri", 0.019, 0.034),
    ("beam", 0.00094, 0.0042),
    ("mimo", 0.011, 0.033),
    ("minimax", 0.0051, 0.034),
    // (Granite Swash's experts stacked a layer, held at the block levels too: `LEVEL_BLOCK_CASES`)
    ("granite-moe", 0.000068, 0.00018),
];

/// The mixture-of-experts families that run at hummingbird (src/support.rs) and whose hummingbird directory this tree does not make or
/// load on a random model, with what stops it: none now. The check runs each and holds it to that: one that runs after all fails the
/// check with its figures, to be given a threshold in `LEVEL_KL_HB` and taken out of here.
pub const LEVEL_HB_OPEN: [(&str, &str); 0] = [];

/// The families held at the block levels of every weight (kestrel, linnet, wren: `LEVEL_KL`); `LEVEL_KL_HB`'s are held at hummingbird. Among them the
/// families whose experts a release stacks in one tensor a layer, at the levels a save of them a pack an expert gives (`pack::walk`): Granite Swash's
/// stacks as stored, Ergo's turned (each expert's output normed by its own weight), Inkling's interleaved (beside the experts every token takes), and
/// Intern-S2's banks several layers read.
const LEVEL_BLOCK_CASES: [&str; 8] = ["qwen35", "gemma4", "nemotron-h", "nemotron-puzzle", "granite-moe", "ergo", "inkling", "intern"];

/// A mixture-of-experts case's model in `dir` with every matrix as `dir` holds it: the release's lossless, or a hummingbird directory's
/// experts in their codes. (GLM-5.3-Flash's logits case runs its experts at a block level; here they are lossless, as kindcheck loads them.)
fn moe_as_held(id: &str, dir: &Path) -> Result<Box<dyn Run>> {
    match id {
        "glm" => boxed(crate::dynamic::glm::load(dir, &dyn_opts(Some(Layout::Tiered)), Layout::Tiered)),
        // (with the release's quantizations simulated, as the product runs it and as these thresholds were measured: its case's own engine is without them)
        "deepseek-v4" => dsv4_engine_sim(dir, "penguin"),
        _ => (find_case(id)?.engine)(dir, "penguin"),
    }
}

/// The model in `dir` at the hummingbird level in `out`, as its two commands make it (`calibrate-experts --synthetic --inputs`, then
/// `pack --layout hummingbird --usage`): each expert's use counted on this GPU over made-up documents and its inputs kept, its rows coded from
/// the counts by GPTQ from the inputs (as `glyd run MODEL:hummingbird` makes a release's).
fn hummingbird_dir(dir: &Path, out: &Path) -> Result<()> {
    if out.join("glyd.json").exists() {
        return Ok(());
    }
    let (model, usage) = (dir.to_string_lossy(), out.with_extension("usage.json"));
    let inputs = crate::hb_usage::inputs_dir(&usage);
    crate::hb_usage::keep_start(&inputs)?;
    let pass = crate::hb_usage::run_with(&model, &usage, 512, &[0], &[], 256, true, crate::hb_usage::At::default());
    crate::hb_usage::keep_stop()?;
    pass?;
    let made = crate::hb_pack::run(&model, out, std::thread::available_parallelism().map_or(8, |n| n.get()), &usage);
    let _ = std::fs::remove_dir_all(&inputs);
    made
}

/// `levelcheck [CASE...] [--level L] [--scratch DIR]`: each family on its random model at penguin and at each lossy level it runs, the
/// same tokens as its R7 fixture, and the KL of the lossy level's rows from penguin's against the level's threshold: Qwen3.5, Gemma 4, the
/// state-space case and the families of experts stacked a layer (Granite Swash, Ergo, Inkling, Intern-S2: `LEVEL_BLOCK_CASES`) at kestrel,
/// linnet and wren (`LEVEL_KL`, `LEVEL_KL_GEMMA4` for Gemma 4, `LEVEL_KL_PUZZLE` for the puzzle Nemotron-H); DeepSeek-V4, Muse Spark, Kimi-K3 and
/// GLM-5.3-Flash and Qwen4 at hummingbird, the described layers' families with experts (Flint, Mellum, Command A+, Bienenelfe, Beam, MiMo, MiniMax) at their
/// experts' hummingbird (Granite Swash's too, beside its block levels), and Granite's dense model at its dense hummingbird (`LEVEL_KL_HB`, the directory made here). Exit 1 where one is past its threshold, or does not load: a
/// level that does not run is not one within its threshold. A family of `LEVEL_HB_OPEN` (none now) is printed as not held, with what
/// stops it, and fails the day it runs without a threshold.
pub fn level_check(a: &crate::args::Args) -> Result<()> {
    let want: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    // (a case of both lists, Granite Swash's experts stacked a layer, is held at the block levels and at hummingbird, once)
    let mut all: Vec<&str> = Vec::new();
    for c in LEVEL_BLOCK_CASES.iter().copied().chain(LEVEL_KL_HB.iter().map(|x| x.0)).chain(LEVEL_HB_OPEN.iter().map(|x| x.0)) {
        if !all.contains(&c) {
            all.push(c);
        }
    }
    let ids: Vec<&str> = all.iter().copied().filter(|c| want.is_empty() || want.contains(c)).collect();
    if !want.is_empty() && ids.len() != want.len() {
        return err(format!("cases: {}", all.join(", ")));
    }
    let (fixtures, scratch, only_level) = (fixtures_dir(a), Scratch::new(a)?, a.flag("level"));
    let (mut failed, mut not_held) = (Vec::new(), Vec::new());
    for id in ids {
        let open = LEVEL_HB_OPEN.iter().find(|x| x.0 == id).map(|x| x.1);
        let hb = LEVEL_KL_HB.iter().find(|x| x.0 == id).map(|x| (x.1, x.2)).or(open.map(|_| (f64::NAN, f64::NAN)));
        let mut levels: Vec<(&str, f64, f64)> = if hb.is_none() || LEVEL_BLOCK_CASES.contains(&id) { level_kl(id).to_vec() } else { Vec::new() };
        if let Some((mean, max)) = hb {
            levels.push(("hummingbird", mean, max));
        }
        let levels: Vec<(&str, f64, f64)> = levels.into_iter().filter(|l| only_level.is_none_or(|o| o == l.0)).collect();
        if levels.is_empty() {
            continue;
        }
        let c = find_case(id)?;
        let dir = model_dir(&c, &scratch.dir)?;
        let fx = Fixture::read(&fixture_files(&fixtures, id)?[0])?;
        let engine = c.engine;
        let lossless = if hb.is_some() { moe_as_held(id, &dir) } else { engine(&dir, "penguin") };
        let mut base = match lossless {
            Ok(r) => r,
            Err(e) => {
                println!("FAIL {id:12} penguin, the base, does not load: {}", e.msg);
                failed.push(format!("{id} at penguin"));
                continue;
            }
        };
        let base_rows = drive(base.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
        drop(base);
        for (level, mean_bound, max_bound) in levels {
            let lossy = if level == "hummingbird" {
                let out = scratch.dir.join(format!("{id}-hummingbird"));
                hummingbird_dir(&dir, &out).and_then(|()| moe_as_held(id, &out))
            } else {
                engine(&dir, level)
            };
            let mut run = match (lossy, open) {
                (Ok(r), _) => r,
                (Err(e), Some(why)) => {
                    println!("OPEN {id:12} {level:8} not held: {why}. It said: {}", e.msg.chars().take(200).collect::<String>());
                    not_held.push(format!("{id} at {level}"));
                    continue;
                }
                (Err(e), None) => {
                    println!("FAIL {id:12} {level:8} does not load: {}", e.msg);
                    failed.push(format!("{id} at {level}"));
                    continue;
                }
            };
            let rows = drive(run.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
            let kls: Vec<f64> = base_rows.iter().zip(&rows).map(|(b, r)| Row::from_logits(b).map(|b| kl_of(&b, r))).collect::<Result<_>>()?;
            let (mean, max) = (kls.iter().sum::<f64>() / kls.len() as f64, kls.iter().cloned().fold(0f64, f64::max));
            if open.is_some() {
                println!(
                    "FAIL {id:12} {level:8} {:3} rows: KL from penguin mean {mean:.2e}, max {max:.2e}: it runs now, so it takes a threshold in LEVEL_KL_HB and leaves LEVEL_HB_OPEN",
                    kls.len()
                );
                failed.push(format!("{id} at {level}"));
                continue;
            }
            let ok = mean <= mean_bound && max <= max_bound;
            println!(
                "{} {id:12} {level:8} {:3} rows: KL from penguin mean {mean:.2e} (at most {mean_bound:.1e}), max {max:.2e} (at most {max_bound:.1e})",
                if ok { "PASS" } else { "FAIL" },
                kls.len()
            );
            if !ok {
                failed.push(format!("{id} at {level}"));
            }
        }
    }
    if failed.is_empty() {
        let open = if not_held.is_empty() { String::new() } else { format!("; not held: {}", not_held.join(", ")) };
        println!("every lossy level held is within its KL threshold{open}");
        Ok(())
    } else {
        println!("OFF: {}", failed.join(", "));
        drop(scratch);
        std::process::exit(1);
    }
}

/// `logitsmodel CASE DIR [--servable] [--real [--layers L] [--experts E] [--widths FILE]] [--stacked]`: the case's random model made in DIR (`--real`: the Qwen3.5 layout with experts at its release's width, another release's with `--widths`; `--stacked`: its experts stacked, `qwen35moe_stacked`) (a model to run the other checks on: `kvtest DIR`, `run DIR`); `qwen4x-rel` the
/// family's release's form (`qwen4x_release_random`); `CASE+q4` with its tables on the host stored at 4 bits.
pub fn make_model(a: &crate::args::Args) -> Result<()> {
    let id = a.need(1, "CASE")?;
    let (base, q4) = q4_case(id);
    let dir = Path::new(a.need(2, "DIR")?);
    // (a case of the logits checks by its own maker; another random model `random_model` makes, the release's form among them; + q4: its tables at 4 bits)
    let (real, stacked) = (a.has("real"), a.has("stacked"));
    match find_case(base).map(|c| c.weights) {
        Ok(Weights::Hub(h)) => return err(format!("{id}: a real model ({h}), not a random one")),
        // (`--real --layers L --experts E`: the Qwen3.5 layout with experts at its release's width, `qwen35moe_random_real`; `--stacked`: its experts stacked as
        // Qwen3.8-2.4T-A95B holds them, `qwen35moe_stacked`)
        Ok(Weights::Random(_)) if real || stacked => match base {
            "qwen35moe" => {
                // (`--widths FILE`: another release's config.json, or its recorded header, whose widths `--real` takes)
                let widths = a.flag("widths").map(|f| std::fs::read_to_string(f).map_err(|e| Error(format!("--widths {f}: {e}")))).transpose()?;
                let r = real.then(|| Ok::<_, Error>((a.num("layers", 8usize)?, a.num("experts", 256usize)?, widths))).transpose()?;
                match (stacked, r) {
                    (true, r) => qwen35moe_stacked(dir, r)?,
                    (false, Some((l, e, w))) => qwen35moe_random_real(dir, l, e, w.as_deref())?,
                    (false, None) => unreachable!("--real or --stacked"),
                }
            }
            id => return err(format!("--real and --stacked: the qwen35moe case's (not {id})")),
        },
        // (`--ties`: the glm-dsa case's model with near ties its indexers' head weights decide, `glm_dsa_ties`)
        Ok(Weights::Random(_)) if a.has("ties") => match base {
            "glm-dsa" => glm_dsa_ties(dir)?,
            id => return err(format!("--ties: the glm-dsa case's (not {id})")),
        },
        Ok(Weights::Random(make)) => make(dir)?,
        Err(_) => random_model_of(base, dir)?,
    }
    if q4 {
        tables_at_4_bits(dir, &|_| true)?;
    }
    // (`--sidecar`: a codes pack's case with a sidecar `pack/hot/` over its pack, `codes_sidecar`)
    if a.has("sidecar") {
        codes_sidecar(dir)?;
    }
    // (`--servable`: the files a server needs besides the weights, for a client to talk to it: a tokenizer, the chat template and the end token; the
    // family's chat template where one is made: Qwen's for the Qwen3.5 layout's and Qwen3.8-Flash-Next's cases (Qwen3.8-2.4T-A95B's own for its
    // layout's), GLM-5.3-Flash's for its case and GLM-5.3's own for its layout's, Kimi-K3's own (src/chat.rs `KIMI_CHAT`) for its cases,
    // DeepSeek-V4.1's release's own (tests/fixtures/chat_deepseek_v41.jinja, its chat_template.jinja) for its case)
    if a.has("servable") {
        let template = match base {
            "qwen35" | "qwen35-wide" | "qwen35moe" | "qwen4x" | "qwen4x-s2" | "qwen4x-cb" | "qwen4x-rel" => include_str!("../tests/fixtures/chat_qwen38_tools.jinja"),
            "qwen4" => include_str!("../tests/fixtures/chat_qwen4.jinja"),
            "qwen38moe" => include_str!("../tests/fixtures/chat_qwen38_moe.jinja"),
            "glm" => include_str!("../tests/fixtures/chat_glm53_tools.jinja"),
            "glm-dsa" | "glm-dsa-f8" => include_str!("../tests/fixtures/chat_glm_moe_dsa.jinja"),
            "kimi" | "kimi-dsa" | "kimi-k31" => crate::chat::KIMI_CHAT,
            "deepseek-v41" => include_str!("../tests/fixtures/chat_deepseek_v41.jinja"),
            // (cases of the described layers' row, served for a completion through the run path at penguin: no template of the family's is made, each
            // message's text on a line)
            "granite" | "unlimited-ocr" | "unlimited-ocr-2" | "mellum" | "cohere2-moe" | "dense" => SERVED_PLAIN,
            // (the small models that read images: the release's own chat template, the image's tokens at the config's ids and the image processor's
            // settings of the small tower)
            "lfm3-vl" | "granite-vision" | "minicpm-v" | "minicpm-ocr" | "glm-vl" | "ling-vl" | "intern-vl" | "docling-vl" | "cosmos-vl" | "inkling2-vl" | "step5-vl" | "dots-vl" | "kimi-vl" | "minimax-vl" | "unlimited-vl" | "unlimited2-vl" | "north" | "muse" | "muse-glimmer" | "hy4-vl" | "mistral-vl" | "nemotron-vl"
            | "retrieval-vl" => {
                return write_seeing_files(dir, base)
            }
            id => {
                return err(format!(
                    "--servable: only the cases whose family's chat template is made (qwen35, qwen35-wide, qwen35moe, qwen38moe, qwen4x, qwen4x-s2, qwen4x-cb, qwen4x-rel, glm, glm-dsa, glm-dsa-f8, kimi, kimi-dsa, kimi-k31, deepseek-v41, lfm3-vl, granite-vision, minicpm-v, minicpm-ocr, glm-vl, ling-vl, intern-vl, docling-vl, cosmos-vl, inkling2-vl, step5-vl, dots-vl, kimi-vl, minimax-vl, unlimited-vl, unlimited2-vl, north, muse, muse-glimmer, hy4-vl, mistral-vl, nemotron-vl, retrieval-vl), and granite, unlimited-ocr, unlimited-ocr-2, mellum, cohere2-moe and dense with a plain one; not {id}"
                ))
            }
        };
        write_serving_files(dir, template)?;
    }
    Ok(())
}

/// A small model that reads images (`lfm3-vl`, `granite-vision`, `minicpm-v`, `minicpm-ocr`, `north`, `muse`, `muse-glimmer`, `hy4-vl`) made servable: the release's own chat template (tests/fixtures), a tokenizer whose
/// image token, and the marks around it, are the tokens config.json names by id, and `processor_config.json` with the image processor's settings of
/// the small tower (LFM3-VL's and North's: the release's bounds and steps with the tower's patches; Granite Vision's: the tile processor's with the
/// config's grids and tile; Muse Spark's and Muse Glimmer's: the release's processor with at most 256 tokens an image, and its feature extractor of audio beside, its
/// clips' token the config's and their two marks tokens of their own). With them `serve` reads an image part of a chat (and a clip, Muse Spark's), and
/// `towercheck` an image file.
pub fn write_seeing_files(dir: &Path, case: &str) -> Result<()> {
    let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", dir.display())));
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(format!("{}: {e}", dir.join("config.json").display())))?;
    let c: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", dir.join("config.json").display())))?;
    let id = |k: &str| c.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| Error(format!("{case}: config.json has no {k}")));
    let tower = |k: &str| c.get("vision_config").and_then(|v| v.get(k)).cloned().ok_or_else(|| Error(format!("{case}: vision_config has no {k}")));
    let halves = json!([0.5, 0.5, 0.5]);
    // (Granite Docling's places of a page's tiles, 16 rows of 16)
    let places: Vec<String> = (0..256).map(|i| format!("<row_{}_col_{}>", i / 16 + 1, i % 16 + 1)).collect();
    let whole = || -> Result<Value> {
        Ok(json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "image_mean": halves, "image_std": halves,
            "merge_size": tower("spatial_merge_size")?, "patch_size": tower("patch_size")?, "temporal_patch_size": tower("temporal_patch_size")?,
            "resample": 3, "rescale_factor": 1.0 / 255.0, "size": {"longest_edge": 16_777_216, "shortest_edge": 65536}}))
    };
    let (template, marks, processor) = match case {
        // (Muse Spark's: the release's template writes an image part as its token alone, the processor puts the image's tokens between its two marks;
        // a clip's likewise, `<|audio|>` the config's audio token; the template's turns' marks tokens of their own too)
        // (Muse Glimmer's: its own template, which writes an image part as Muse Spark's does; the same processor; no audio)
        "muse" | "muse-glimmer" => (
            if case == "muse" { include_str!("../tests/fixtures/chat_muse_spark.jinja") } else { include_str!("../tests/fixtures/chat_muse_glimmer.jinja") },
            {
                let mut m = vec![("<|start|>", 4080), ("<|message|>", 4081), ("<|eom|>", 4082), ("<|eot|>", 4083), ("<|video|>", 4085)];
                if case == "muse" {
                    m.extend([("<|soft_audio_start|>", 4086), ("<|soft_audio_end|>", 4087), ("<|audio|>", id("audio_token_id")?)]);
                }
                m.extend([("<|image_start|>", 4090), ("<|image_end|>", 4091), ("<|patch|>", id("image_token_id")?)]);
                m
            },
            json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "image_mean": halves, "image_std": halves,
                "image_processor_type": "MuseGlimmerImageProcessor", "max_image_tokens": 256, "merge_size": tower("merge_size")?,
                "patch_size": tower("patch_size")?, "resample": 1, "rescale_factor": 1.0 / 255.0, "temporal_patch_size": tower("patch_temporal")?}),
        ),
        // (North's: the release's template writes an image part as its marks and its pad; its turns' marks tokens of their own too)
        "north" => (
            include_str!("../tests/fixtures/chat_north.jinja"),
            vec![
                ("<|START_OF_TURN_TOKEN|>", 4000),
                ("<|END_OF_TURN_TOKEN|>", 4001),
                ("<|USER_TOKEN|>", 4002),
                ("<|CHATBOT_TOKEN|>", 4003),
                ("<|SYSTEM_TOKEN|>", 4004),
                ("<|VISION_START|>", id("vision_start_token_id")?),
                ("<|VISION_END|>", id("vision_end_token_id")?),
                ("<|IMAGE_PAD|>", id("image_token_id")?),
                ("<|VIDEO_PAD|>", id("video_token_id")?),
            ],
            whole()?,
        ),
        // (Hy4's: a plain template (the release's writes an image as its three marks after "Picture N: ", which the server's place gives without the
        // label), the release's processor with its bicubic resize whatever its file says)
        "hy4-vl" => (
            SERVED_PLAIN,
            vec![
                ("<\u{ff5c}hy_image\u{2581}start:opensource\u{ff5c}>", id("image_start_token_id")?),
                ("<\u{ff5c}hy_image\u{2581}end:opensource\u{ff5c}>", id("image_end_token_id")?),
                ("<\u{ff5c}hy_image\u{2581}pad:opensource\u{ff5c}>", id("image_token_id")?),
            ],
            json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "image_mean": halves, "image_std": halves,
                "image_processor_type": "HYV4VLImageProcessor", "merge_size": tower("spatial_merge_size")?, "patch_size": tower("patch_size")?,
                "temporal_patch_size": tower("temporal_patch_size")?, "resample": 1, "rescale_factor": 1.0 / 255.0,
                "size": {"longest_edge": 4_194_304, "shortest_edge": 4096}}),
        ),
        // (Nemotron 3.5's: a plain template (the release's writes an image part as `<image>`, the server's place for one), the release's processor's
        // settings with a least and most count of patches of the small tower; the marks around an image's tokens tokens of their own)
        "nemotron-vl" => (
            SERVED_PLAIN,
            vec![("<image>", id("img_context_token_id")?), ("<img>", 4091), ("</img>", 4092)],
            json!({"downsample_ratio": 0.5, "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor", "max_model_len": 16384,
                "min_num_patches": tower("min_num_patches")?, "max_num_patches": tower("max_num_patches")?,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073], "norm_std": [0.26862954, 0.26130258, 0.27577711],
                "patch_size": tower("patch_size")?, "rescale_factor": 1.0 / 255.0}),
        ),
        // (Mistral Large's: a plain template (the release's writes an image part as `[IMG]`, the server's place for one), Pixtral's processor with the
        // release's settings but a longest side of 224; the break and end marks tokens of their own)
        "mistral-vl" => (
            SERVED_PLAIN,
            vec![("[IMG]", id("image_token_index")?), ("[IMG_BREAK]", 4091), ("[IMG_END]", 4092)],
            json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "do_pad": true,
                "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                "image_processor_type": "PixtralImageProcessor", "patch_size": tower("patch_size")?, "resample": 3, "rescale_factor": 1.0 / 255.0,
                "size": {"longest_edge": 224}}),
        ),
        // (Nemotron 3.5 Embed's: the release's template, each image's `[IMG]` before the texts; Pixtral's processor in the release's form with a longest
        // side of 224; sentence-transformers' files, the mean over the prompt too and the normalisation, and the release's two prompts)
        "retrieval-vl" => {
            let marks = vec![("[IMG]", id("image_token_index")?), ("[IMG_BREAK]", 4091), ("[IMG_END]", 4092)];
            write_serving_files_at(dir, include_str!("../tests/fixtures/embed_nemotron.jinja"), &marks)?;
            let text = |k: &str| c.get("text_config").and_then(|t| t.get(k)).cloned().ok_or_else(|| Error(format!("{case}: text_config has no {k}")));
            let module =
                |i: usize, path: &str, ty: &str| json!({"idx": i, "name": i.to_string(), "path": path, "type": format!("sentence_transformers.models.{ty}")});
            io(std::fs::create_dir_all(dir.join("1_Pooling")))?;
            for (name, v) in [
                (
                    "processor_config.json",
                    json!({"image_break_token": "[IMG_BREAK]", "image_end_token": "[IMG_END]", "image_token": "[IMG]", "patch_size": tower("patch_size")?,
                        "processor_class": "PixtralProcessor", "spatial_merge_size": c["spatial_merge_size"],
                        "image_processor": {"data_format": "channels_first", "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                            "do_resize": true, "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                            "image_processor_type": "PixtralImageProcessor", "patch_size": tower("patch_size")?, "resample": 3,
                            "rescale_factor": 1.0 / 255.0, "size": {"longest_edge": 224}}}),
                ),
                ("modules.json", json!([module(0, "", "Transformer"), module(1, "1_Pooling", "Pooling"), module(2, "2_Normalize", "Normalize")])),
                ("1_Pooling/config.json", json!({"embedding_dimension": text("hidden_size")?, "pooling_mode": "mean", "include_prompt": true})),
                ("config_sentence_transformers.json", json!({"prompts": {"query": "query: ", "document": "passage: "}, "default_prompt_name": null})),
            ] {
                io(std::fs::write(dir.join(name), v.to_string()))?;
            }
            return Ok(());
        }
        // (GLM-5.3's: the release's template, which writes an image part as its two marks around `<|image|>`; the release's processor settings)
        "glm-vl" => (
            include_str!("../tests/fixtures/chat_glm53_tools.jinja"),
            vec![
                ("<|begin_of_image|>", id("image_start_token_id")?),
                ("<|end_of_image|>", id("image_end_token_id")?),
                ("<|image|>", id("image_token_id")?),
                ("<|begin_of_video|>", id("video_start_token_id")?),
                ("<|end_of_video|>", id("video_end_token_id")?),
                ("<|video|>", id("video_token_id")?),
            ],
            json!({"do_rescale": true, "patch_expand_factor": 1, "merge_size": tower("spatial_merge_size")?, "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711], "temporal_patch_size": tower("temporal_patch_size")?, "patch_size": tower("patch_size")?,
                "min_image_tokens": 16, "max_image_tokens": 8000, "image_processor_type": "Glm5NextImageProcessor"}),
        ),
        // (Ling 3's: the release's template and its processor's settings, which size an image by `min_pixels` and `max_pixels`)
        "ling-vl" => (
            include_str!("../tests/fixtures/chat_ling3.jinja"),
            vec![
                ("<|image_pad|>", id("image_token_id")?),
                ("<|video_pad|>", id("video_token_id")?),
                ("<|vision_start|>", id("vision_start_token_id")?),
                ("<|vision_end|>", id("vision_end_token_id")?),
                ("<|video_start|>", id("video_start_token_id")?),
                ("<|video_end|>", id("video_end_token_id")?),
                ("<role>", 4010),
                ("</role>", 4011),
                ("<|role_end|>", 4012),
            ],
            json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711], "image_processor_type": "BailingMM2ImageProcessor",
                "merge_size": tower("spatial_merge_size")?, "patch_size": tower("patch_size")?, "temporal_patch_size": tower("temporal_patch_size")?,
                "resample": 3, "rescale_factor": 1.0 / 255.0, "min_pixels": 4096, "max_pixels": 4_194_304}),
        ),
        // (Intern-S2-Mobius's: the release's template and its processor's settings)
        "intern-vl" => (
            include_str!("../tests/fixtures/chat_intern_s2_mobius.jinja"),
            vec![
                ("<|image_pad|>", id("image_token_id")?),
                ("<|video_pad|>", id("video_token_id")?),
                ("<|vision_start|>", id("vision_start_token_id")?),
                ("<|vision_end|>", id("vision_end_token_id")?),
                ("<|im_start|>", 4010),
                ("<|im_end|>", 4011),
            ],
            whole()?,
        ),
        // (Cosmos3-Edge's: the release's template and its processor's settings, which name no count of frames)
        "cosmos-vl" => (
            include_str!("../tests/fixtures/chat_cosmos3.jinja"),
            vec![
                ("<|image_pad|>", id("image_token_id")?),
                ("<|video_pad|>", id("video_token_id")?),
                ("<|vision_start|>", id("vision_start_token_id")?),
                ("<|vision_end|>", id("vision_end_token_id")?),
                ("<|im_start|>", 4010),
                ("<|im_end|>", 4011),
            ],
            json!({"do_resize": true, "image_mean": halves, "image_std": halves, "image_processor_type": "Cosmos3EdgeImageProcessor",
                "merge_size": tower("spatial_merge_size")?, "patch_size": tower("patch_size")?,
                "size": {"longest_edge": 16_777_216, "shortest_edge": 65536}}),
        ),
        // (Inkling 2's: the release's template, which writes an image part as a turn of its own, and its processor's settings)
        "inkling2-vl" => (
            include_str!("../tests/fixtures/chat_inkling2.jinja"),
            vec![
                ("<|message_user|>", 4000),
                ("<|message_model|>", 4001),
                ("<|message_system|>", 4002),
                ("<|message_tool|>", 4003),
                ("<|content_text|>", 4004),
                ("<|content_image|>", 4005),
                ("<|content_model_end_sampling|>", 4006),
                ("<|content_thinking|>", 4008),
                ("<|end_message|>", 4010),
                ("<|unused_200054|>", id("image_token_id")?),
            ],
            json!({"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "image_mean": halves, "image_std": halves,
                "image_processor_type": "Inkling2ImageProcessor", "rescale_factor": 1.0 / 255.0, "size": {"height": 40, "width": 40}}),
        ),
        // (Step 5's: the release's template; its releases have no processor's settings of their own, the reader takes none)
        "step5-vl" => (
            include_str!("../tests/fixtures/chat_step5.jinja"),
            vec![
                ("<im_patch>", id("image_token_id")?),
                ("<im_start>", 4002),
                ("<im_end>", 4003),
                ("<patch_start>", 4004),
                ("<patch_end>", 4005),
                ("<patch_newline>", 4006),
                ("<|im_start|>", 4010),
                ("<|im_end|>", 4011),
            ],
            json!({}),
        ),
        // (dots3.note's: the release's template and its processor's settings, which its file keeps under `vision_config`)
        "dots-vl" => (
            include_str!("../tests/fixtures/chat_dots3_note.jinja"),
            vec![
                ("<|imgpad|>", id("image_token_id")?),
                ("<|img|>", 4091),
                ("<|endofimg|>", 4092),
                ("<|system|>", 4010),
                ("<|endofsystem|>", 4011),
                ("<|user|>", 4012),
                ("<|endofuser|>", 4013),
                ("<|assistant|>", 4014),
                ("<|endofassistant|>", 4015),
            ],
            json!({"vision_config": {"min_pixels": 3136, "max_pixels": 1_016_064, "patch_size": tower("patch_size")?, "temporal_patch_size": 1,
                "merge_size": tower("spatial_merge_size")?, "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711], "image_processor_type": "Qwen2VLImageProcessor", "pre_pixel_shuffle": true}}),
        ),
        // (Kimi-K3's: the engine's own template of the release's encoder, its marks tokens as the release's tokenizer has them, and the settings of the
        // release's processor whole but the patch's)
        "kimi-vl" => (
            crate::chat::KIMI_CHAT,
            vec![
                ("<|open|>", 4010),
                ("<|close|>", 4011),
                ("<|sep|>", 4012),
                ("<|end_of_msg|>", 4013),
                ("<|media_begin|>", 4014),
                ("<|media_content|>", 4015),
                ("<|media_end|>", 4016),
                ("<|media_pad|>", id("media_placeholder_token_id")?),
            ],
            json!({"media_proc_cfg": {"in_patch_limit": 65536, "patch_size": tower("patch_size")?, "image_mean": halves, "image_std": halves,
                "merge_kernel_size": 2, "fixed_output_tokens": null, "patch_limit_on_one_side": 512,
                "transparent_bg_config": {"pattern": "chessboard", "chessboard_square_size": 8, "chessboard_square_on_top_left": true,
                    "chessboard_white_value": 255, "chessboard_gray_value": 180},
                "transparent_bg_fill_stage": "after_resize"}}),
        ),
        // (Unlimited OCR's: the messages' texts alone, as its readers write them; its processor's settings are no file's)
        "unlimited-vl" => (crate::chat::OCR_CHAT, vec![("<image>", id("image_token_id")?)], json!({})),
        // (the second release's too, its image's token and the marker of a page its sparse attention's config names)
        "unlimited2-vl" => {
            let sparse = |k: &str| {
                let t = c["sparse_attention_config"][k].as_u64().ok_or_else(|| Error(format!("{}: no {k} in its sparse_attention_config", dir.display())))?;
                Ok::<usize, Error>(t as usize)
            };
            (crate::chat::OCR_CHAT, vec![("<image>", sparse("image_token_id")?), ("<PAGE>", sparse("page_token_id")?)], json!({}))
        }
        // (MiniMax-M3.1's: its turns' form, and the release's processor's settings, which name no class of processor)
        "minimax-vl" => (
            MINIMAX_TURNS,
            vec![
                ("]~!b[", 4010),
                ("]~b]", 4011),
                ("[e~[", 4012),
                ("]<]start of image[>[", 4013),
                ("]<]end of image[>[", 4014),
                ("]<]image[>[", id("image_token_index")?),
            ],
            json!({"process_image_mode": "dynamic_res", "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711], "size": [672, 672], "patch_size": tower("patch_size")?,
                "img_token_compression_config": c["img_token_compression_config"], "add_start_end_special_tokens": true}),
        ),
        // (Granite Docling's: the release's template and its page processor's settings, a tile the small tower's; each place of a tile, the marks around
        // it and two newlines a token each, as the release's tokenizer has them)
        "docling-vl" => {
            let side = tower("image_size")?;
            let mut marks: Vec<(&str, usize)> = places.iter().enumerate().map(|(i, p)| (p.as_str(), 3800 + i)).collect();
            marks.extend([("<fake_token_around_image>", 4060), ("<global-img>", 4061), ("\n\n", 4062), ("<|start_of_role|>", 4063)]);
            marks.extend([("<|end_of_role|>", 4064), ("<|end_of_text|>", 4065), ("<image>", id("image_token_id")?)]);
            (
                include_str!("../tests/fixtures/chat_granite_docling.jinja"),
                marks,
                json!({"crop_to_patches": true, "dense_max_aspect": 2.5, "dense_max_patches": 54, "dense_max_scale": 0.75, "dense_min_aspect": 1.2,
                    "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true, "fine_route": false,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                    "image_processor_type": "GraniteDoclingImageProcessor", "max_patches": 32, "min_patches": 1, "resample": 3,
                    "rescale_factor": 1.0 / 255.0, "size": {"height": side, "width": side}}),
            )
        }
        "lfm3-vl" => (
            include_str!("../tests/fixtures/chat_lfm3_vl.jinja"),
            vec![("<|vision_start|>", id("vision_start_token_id")?), ("<|vision_end|>", id("vision_end_token_id")?), ("<|image|>", id("image_token_id")?)],
            whole()?,
        ),
        "granite-vision" => {
            let side = tower("image_size")?;
            let grids = c.get("image_grid_pinpoints").cloned().ok_or_else(|| Error(format!("{case}: config.json has no image_grid_pinpoints")))?;
            (
                include_str!("../tests/fixtures/chat_granite_vision.jinja"),
                vec![("<|start_of_role|>", 4000), ("<|end_of_role|>", 4001), ("<|end_of_text|>", 4002), ("<image>", id("image_token_index")?)],
                json!({"crop_size": {"height": side, "width": side}, "do_center_crop": false, "do_convert_rgb": true, "do_normalize": true, "do_pad": true,
                    "do_rescale": true, "do_resize": true, "image_grid_pinpoints": grids, "image_mean": halves, "image_processor_type": "LlavaNextImageProcessor",
                    "image_std": halves, "resample": 3, "rescale_factor": 1.0 / 255.0, "size": {"height": side, "width": side}}),
            )
        }
        // (MiniCPM-V 4.7's: the release's own preprocessor_config.json beside an empty processor_config.json, as the release has them; the image's
        // number's marks past the config's)
        "minicpm-v" => {
            let marks = vec![
                ("<|image_pad|>", id("image_token_id")?),
                ("<|video_pad|>", id("video_token_id")?),
                ("<image>", id("image_start_id")?),
                ("</image>", id("image_end_id")?),
                ("<slice>", id("slice_start_id")?),
                ("</slice>", id("slice_end_id")?),
                ("<image_id>", 4006),
                ("</image_id>", 4007),
            ];
            write_serving_files_at(dir, include_str!("../tests/fixtures/chat_minicpm_v.jinja"), &marks)?;
            io(std::fs::write(dir.join("processor_config.json"), "{}"))?;
            let pre = json!({"max_slice_nums": 9, "image_mean": halves, "image_std": halves, "mrope_mode": "canvas"});
            return io(std::fs::write(dir.join("preprocessor_config.json"), pre.to_string()));
        }
        // (MiniCPM-OCR's: the release's preprocessor_config.json (the "4x" mode, the OCR processor) beside an empty processor_config.json; the marks of
        // an image of slices tokens of the tokenizer at ids of their own, as the release's config names none; the template MiniCPM-V's, which writes an
        // image part as the OCR release's does)
        "minicpm-ocr" => {
            let marks = vec![
                ("<|image_pad|>", id("image_token_id")?),
                ("<|video_pad|>", id("video_token_id")?),
                ("<image>", 4002),
                ("</image>", 4003),
                ("<slice>", 4004),
                ("</slice>", 4005),
                ("<image_id>", 4006),
                ("</image_id>", 4007),
            ];
            write_serving_files_at(dir, include_str!("../tests/fixtures/chat_minicpm_v.jinja"), &marks)?;
            io(std::fs::write(dir.join("processor_config.json"), "{}"))?;
            let pre = json!({"downsample_mode": "4x", "image_mean": halves, "image_processor_type": "MiniCPMOcrImageProcessor", "image_std": halves,
                "max_slice_nums": 9, "patch_size": tower("patch_size")?, "scale_resolution": 448, "slice_mode": true, "use_image_id": true});
            return io(std::fs::write(dir.join("preprocessor_config.json"), pre.to_string()));
        }
        other => return err(format!("{other}: not a small model that reads images")),
    };
    write_serving_files_at(dir, template, &marks)?;
    let mut pc = json!({"image_processor": processor, "processor_class": "ImageTextProcessor"});
    // (Muse Spark's feature extractor, the release's: the raw waveform at 24 kHz, 1,920 samples a token, zeros padded on the right)
    if case == "muse" {
        pc["feature_extractor"] = json!({"feature_extractor_type": "MuseSparkFeatureExtractor", "feature_size": 1, "padding_side": "right", "padding_value": 0.0,
            "return_attention_mask": true, "samples_per_token": 1920, "sampling_rate": 24000});
    }
    io(std::fs::write(dir.join("processor_config.json"), pc.to_string()))
}

/// MiniMax-M3.1's turns as its release's template writes them, without its system prompt's text, its thinking and its tools: what a small model's chat needs.
const MINIMAX_TURNS: &str = "]~!b[{% for m in messages %}]~b]{{ 'ai' if m['role'] == 'assistant' else m['role'] }}\n{{ m['content'] }}[e~[\n{% endfor %}{% if add_generation_prompt %}]~b]ai\n{% endif %}";

/// The chat template `logitsmodel --servable` writes for a case whose family's own is not made: each message's text on a line.
const SERVED_PLAIN: &str = "{% for message in messages %}{{ message['content'] }}\n{% endfor %}";

/// A sidecar `hot/` beside the experts of the codes pack in `dir/pack` (`cb_random::write_side`, as a release's pack has its hottest experts again in other
/// formats: `CbPack::with_side`): every layer's odd-numbered experts drawn again at random as three-bit codebook rows, which the expert cache's places hold in
/// place of the pack's where the server takes the sidecar (`PackMode::side`, `--side`), and not with `--no-side`.
pub fn codes_sidecar(dir: &Path) -> Result<()> {
    use crate::cb_random::{write_side, CodesExpert, Rng};
    let c = crate::runtime::config::ModelConfig::load(dir)?;
    let (hidden, inter, nl) = (c.num("hidden_size").unwrap_or(0), c.num("moe_intermediate_size").unwrap_or(0), c.layers().unwrap_or(0));
    let pack = crate::cb_pack::CbPack::open_dims(&dir.join("pack"), hidden, inter)?;
    let mut rng = Rng(0x2026_1126_0000_0dc5);
    let layers: Vec<(usize, Vec<(usize, CodesExpert)>)> = (0..=nl)
        .filter_map(|l| pack.kept(l).map(|k| (l, k.to_vec())))
        .map(|(l, kept)| {
            (l, kept.into_iter().filter(|e| e % 2 == 1).map(|e| (e, CodesExpert::random(hidden, inter, (Fmt::Cb3, Fmt::Cb3), &mut rng))).collect())
        })
        .collect();
    if layers.is_empty() {
        return err(format!("--sidecar: {} has no codes pack of experts", dir.display()));
    }
    write_side(&dir.join("pack").join("hot"), hidden, inter, &layers)
}

/// The tokens of a servable random model: Qwen's own special ones in the places the random config's end token (id 2) wants them, then every printable ASCII character and the new line and tab, one each. A text with
/// another character is the unknown token's. A reply of such a model is random characters, and a grammar can spell JSON and a tool call in them.
fn tiny_tokens() -> Vec<(String, bool)> {
    let mut t: Vec<(String, bool)> = [
        ("<unk>", false),
        ("<|im_start|>", true),
        ("<|im_end|>", true),
        ("<|endoftext|>", true),
        ("<think>", false),
        ("</think>", false),
        ("<tool_call>", false),
        ("</tool_call>", false),
    ]
    .iter()
    .map(|(n, s)| (n.to_string(), *s))
    .collect();
    t.push(("\n".into(), false));
    t.push(("\t".into(), false));
    t.extend((32u8..127).map(|b| ((b as char).to_string(), false)));
    t
}

/// A random model's directory made servable: `tokenizer.json` (a character-level one over `tiny_tokens`), `tokenizer_config.json` with `template` as its chat template and `<|im_end|>` as its end token, and
/// `generation_config.json` (the end token's id).
pub fn write_serving_files(dir: &Path, template: &str) -> Result<()> {
    write_serving_files_with(dir, template, &[])
}

/// `write_serving_files` with `extra` special tokens after the others (a model that reads images: its image's markers and place).
pub fn write_serving_files_with(dir: &Path, template: &str, extra: &[&str]) -> Result<()> {
    let first = tiny_tokens().len();
    let at: Vec<(&str, usize)> = extra.iter().enumerate().map(|(i, t)| (*t, first + i)).collect();
    write_serving_files_at(dir, template, &at)
}

/// `write_serving_files` with `extra` special tokens, each at the id given beside it (past the others': a model whose config.json names its image
/// token by id).
pub fn write_serving_files_at(dir: &Path, template: &str, extra: &[(&str, usize)]) -> Result<()> {
    let io = |r: std::io::Result<()>| r.map_err(|e| Error(format!("{}: {e}", dir.display())));
    let mut tokens: Vec<(usize, String, bool)> = tiny_tokens().into_iter().enumerate().map(|(i, (n, s))| (i, n, s)).collect();
    if let Some((t, i)) = extra.iter().find(|(_, i)| *i < tokens.len()) {
        return err(format!("the token {t} at {i}, which is one of the {} tokens every servable random model has", tokens.len()));
    }
    tokens.extend(extra.iter().map(|(t, i)| (*i, t.to_string(), true)));
    let vocab: serde_json::Map<String, Value> = tokens.iter().map(|(i, n, _)| (n.clone(), json!(i))).collect();
    let added: Vec<Value> = tokens
        .iter()
        // (special tokens as `<|...|>`, Mistral's as `[IMG]` and MiniMax's as `]~b]`; two newlines where a model's text has them as one token)
        .filter(|(i, n, _)| *i > 0 && (n.starts_with(['<', '[', ']']) || n == "\n\n") && n.len() > 1)
        .map(|(i, n, special)| json!({"id": i, "content": n, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special}))
        .collect();
    let tok = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "[\\s\\S]"}, "behavior": "Isolated", "invert": false}, "post_processor": null, "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}});
    io(std::fs::write(dir.join("tokenizer.json"), tok.to_string()))?;
    let config = json!({"chat_template": template, "eos_token": "<|im_end|>", "bos_token": null, "unk_token": "<unk>", "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 4096});
    io(std::fs::write(dir.join("tokenizer_config.json"), config.to_string()))?;
    io(std::fs::write(dir.join("generation_config.json"), json!({"eos_token_id": 2, "do_sample": true, "temperature": 0.7, "top_p": 0.9}).to_string()))
}

/// `logitsbound FIXTURE LEVEL=BOUND...`: the fixture's bounds replaced (bits, or kl:MEAN:MAX:TOP1), from what a run measured.
pub fn set_bounds(a: &crate::args::Args) -> Result<()> {
    let path = PathBuf::from(a.need(1, "FIXTURE")?);
    let mut fx = Fixture::read(&path)?;
    let mut bounds = Vec::new();
    for item in a.pos.iter().skip(2) {
        let (level, b) = item.split_once('=').ok_or_else(|| Error(format!("{item}: LEVEL=BOUND")))?;
        level_layout(level)?;
        bounds.push(LevelBound { level: level.into(), bound: parse_bound(b)? });
    }
    if bounds.is_empty() {
        return err("LEVEL=BOUND (bits, or kl:MEAN:MAX:TOP1)");
    }
    fx.bounds = bounds;
    fx.write(&path)
}

fn parse_bound(s: &str) -> Result<Bound> {
    let p: Vec<&str> = s.split(':').collect();
    match p.as_slice() {
        ["bits"] => Ok(Bound::Bits),
        ["kl", m, x, t] => {
            let f = |v: &str| v.parse::<f64>().map_err(|_| Error(format!("bound {s}: {v} is not a number")));
            Ok(Bound::Kl { mean: f(m)?, max: f(x)?, top1: f(t)? })
        }
        _ => err(format!("bound {s}: bits or kl:MEAN:MAX:TOP1")),
    }
}

fn git_sha() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short=10", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

/// `logitsrecord CASE --from cpu|engine --out FILE|DIR [--level L] [--bound bits|kl:MEAN:MAX:TOP1] [--note TEXT] [--scratch DIR]`: a fixture from the CPU reference of src/*_ref.rs, or from this engine
/// (a release's own, where the family has no reference: say so in --note). The levels the fixture bounds: --bound gives the first's (the lossless one), `--levels kestrel=kl:1e-3:5e-3:0.9,...` more.
/// The engine's is a pin of this GPU's kernel set (`pin_key`); --out DIR names the file `fixture_name` (CASE.KEY.json.gz, CASE.KEY.LEVEL.json.gz past penguin).
/// A case's random model is drawn anew for the record, in --scratch DIR too (its case's folder made again), never taken from an earlier draw.
pub fn record(a: &crate::args::Args) -> Result<()> {
    let c = find_case(a.need(1, "CASE")?)?;
    let from = a.flag("from").unwrap_or("engine");
    let scratch = Scratch::new(a)?;
    let dir = model_dir(&c, &scratch.dir)?;
    // (a random model drawn anew where the scratch directory is one given, which may hold an earlier draw of the case: a fixture is of the weights the case's
    // generator draws now, its seed as it is today, not of a draw left there by a run before a seed changed)
    if let (Weights::Random(make), false) = (&c.weights, scratch.own) {
        io(std::fs::remove_dir_all(&dir))?;
        make(&dir)?;
    }
    let (prompt, decode, long) = match a.flag("tokens") {
        Some(f) => {
            let v: Value = serde_json::from_str(&io(std::fs::read_to_string(f))?).map_err(|e| Error(format!("{f}: {e}")))?;
            let t = |k: &str| v[k].as_array().map(|x| x.iter().filter_map(|n| n.as_u64().map(|n| n as u32)).collect::<Vec<_>>()).unwrap_or_default();
            (t("prompt"), t("decode"), t("long"))
        }
        None if c.vocab > 0 => standard_tokens(c.vocab),
        None => return err(format!("{}: a Hub model's tokens come from --tokens FILE (tools/logits_ref_hf.py)", c.id)),
    };
    let mut run = match from {
        "cpu" => (c.cpu.ok_or_else(|| Error(format!("{} has no CPU reference", c.id)))?)(&dir)?,
        "engine" => (c.engine)(&dir, a.flag("level").unwrap_or("penguin"))?,
        o => return err(format!("--from {o}: cpu or engine")),
    };
    let t0 = std::time::Instant::now();
    let got = drive(run.as_mut(), &prompt, &decode, &long)?;
    let rows = got.iter().map(|l| Row::from_logits(l)).collect::<Result<Vec<_>>>()?;
    let level = if from == "cpu" { "penguin" } else { a.flag("level").unwrap_or("penguin") };
    let mut bounds = vec![LevelBound { level: level.into(), bound: parse_bound(a.flag("bound").unwrap_or("bits"))? }];
    if let Some(l) = a.flag("levels") {
        for item in l.split(',').filter(|s| !s.is_empty()) {
            let (level, b) = item.split_once('=').ok_or_else(|| Error(format!("--levels {item}: LEVEL=BOUND")))?;
            level_layout(level)?;
            bounds.push(LevelBound { level: level.into(), bound: parse_bound(b)? });
        }
    }
    let mut provenance = BTreeMap::new();
    provenance.insert(
        "source".into(),
        match from {
            // (the reference's own words: the description's on the layer kinds' reference, or a hand-written one's file; `CpuRef::source`)
            "cpu" => format!("{}, fp32 inside, on this case's random model (seed fixed in the generator)", run.describe()),
            _ => format!(
                "glyd-engine {} at {} ({}, level {}): the engine's own output, no reference of another implementation",
                env!("CARGO_PKG_VERSION"),
                git_sha(),
                run.describe(),
                a.flag("level").unwrap_or("penguin")
            ),
        },
    );
    provenance.insert("recorded".into(), a.flag("date").unwrap_or("").to_string());
    provenance.insert("note".into(), a.flag("note").unwrap_or("").to_string());
    provenance.insert(
        "tokens".into(),
        if a.flag("tokens").is_some() { "from the reference tool".into() } else { "the fixed list of src/logits.rs token_list".into() },
    );
    let model = match &c.weights {
        Weights::Hub(id) => id.to_string(),
        Weights::Random(_) => format!("random {} model, made by the generator of this case", c.id),
    };
    let gpu = if from == "engine" { Some(pin_key()?) } else { None };
    let fx = Fixture { case: c.id.into(), family: c.family.into(), model, provenance, gpu, bounds, prompt, decode, long, rows };
    let out = PathBuf::from(a.flag("out").ok_or_else(|| Error("--out FILE".into()))?);
    let out = if out.is_dir() { out.join(fixture_name(c.id, fx.gpu.as_deref(), level)) } else { out };
    fx.write(&out)?;
    println!(
        "{}: {} rows from {from} in {:.1} s, {} bytes",
        out.display(),
        fx.rows.len(),
        t0.elapsed().as_secs_f64(),
        std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    /// The two cases read from their files (`dense-generic`, `mellum-generic`: their configs' type names taken out, no builder taking them) are their
    /// builders' cases to the bit on the CPU reference of the layer kinds: the same weights, described by structure (`runtime::generic`), make the same
    /// logits as the `llama` builder's and Mellum's descriptions of them, on a prompt and steps.
    #[test]
    fn the_cases_read_from_their_files_are_their_builders_cases_to_the_bit() {
        let tokens = token_list(12, 4096, 0);
        for (case, read) in [("dense", "dense-generic"), ("mellum", "mellum-generic")] {
            let logits = |id: &str| -> Vec<Vec<u32>> {
                let dir = std::env::temp_dir().join(format!("glyd-generic-bits-{id}-{}", std::process::id()));
                random_model(id, &dir).unwrap();
                let mut m = ref_model(&dir).unwrap();
                let rows = tokens.iter().enumerate().map(|(p, &t)| m.forward(&[t], p as u32).unwrap().pop().unwrap()).collect::<Vec<_>>();
                let _ = std::fs::remove_dir_all(&dir);
                rows.into_iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
            };
            assert_eq!(logits(case), logits(read), "{read}");
        }
    }

    /// The two families whose GGUF files hold the converter's merged form (`ergo-gguf`, `ernie-gguf`: the release cases' random models rewritten as the
    /// files hold them) against their releases' fixtures, both recorded from the CPU reference of their descriptions on the same draw: the same tokens
    /// likeliest on every row, and the logits of the tokens both list within 5e-3 and the log-sum-exp within 2e-4. ERNIE 5.5's are equal (the mix held
    /// whole differs from the release's by f32 rounding of one matrix, which the bf16 roundings after it absorb on this model); Ergo's differ by up to
    /// 4.5e-3 on logits up to 2.2: its release's reader rounds each block's normed output times the norm's weight to bf16 and then multiplies by the
    /// gate's b, the file's form rounds the normed output times the folded weight (w b), so the bf16 rounding falls on another value (2^-9 relative a
    /// channel at most). That is the bound of the file's form against the release, of these models.
    #[test]
    fn the_merged_forms_are_their_releases_within_their_bound() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        for (release, merged) in [("ergo", "ergo-gguf"), ("ernie", "ernie-gguf")] {
            let (a, b) = (Fixture::read(&dir.join(format!("{release}.json.gz"))).unwrap(), Fixture::read(&dir.join(format!("{merged}.json.gz"))).unwrap());
            assert_eq!((a.prompt.clone(), a.rows.len()), (b.prompt.clone(), b.rows.len()), "{merged}");
            let (mut worst, mut lse) = (0f32, 0f64);
            for (x, y) in a.rows.iter().zip(&b.rows) {
                assert_eq!(x.ids[0], y.ids[0], "{merged}: the likeliest token");
                for (i, v) in x.ids.iter().zip(&x.logits) {
                    if let Some(j) = y.ids.iter().position(|t| t == i) {
                        worst = worst.max((v - y.logits[j]).abs());
                    }
                }
                lse = lse.max((x.lse - y.lse).abs());
            }
            assert!(worst <= 5e-3 && lse <= 2e-4, "{merged}: logits within {worst}, log-sum-exp within {lse}");
        }
    }

    /// A fixture's provenance is its CPU reference's own words, not a list of case ids: every case on the description's reference says so (the two Gemma 4
    /// cases too, which such a list had left out, so that gemma4-kv's fixture named a src/gemma4kv_ref.rs that never was), and a hand-written reference
    /// names its file, which is in the tree. (The references load on the first reset: nothing is read here.)
    #[test]
    fn a_cpu_references_provenance_is_its_own() {
        let described = "the model's description (src/runtime/describe.rs) on the CPU reference of the layer kinds (src/runtime/reference)";
        let mut on_description = Vec::new();
        for c in cases() {
            let Some(cpu) = c.cpu else { continue };
            let source = cpu(Path::new("no-such-model")).unwrap().describe();
            match source.strip_prefix("the CPU reference of ") {
                Some(file) => assert!(Path::new(env!("CARGO_MANIFEST_DIR")).join(file).is_file(), "{}: {source}", c.id),
                None => {
                    assert_eq!(source, described, "{}", c.id);
                    on_description.push(c.id);
                }
            }
        }
        for id in ["gemma4", "gemma4-kv", "dense", "qwen35", "nemotron-h"] {
            assert!(on_description.contains(&id), "{id}: {on_description:?}");
        }
        let kv = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/gemma4-kv.json.gz")).unwrap();
        assert!(kv.provenance["source"].starts_with(described), "{}", kv.provenance["source"]);
    }

    /// The storage roundings every engine makes and the CPU reference of the layer kinds does not, where the description keeps the value in f32:
    /// each block's norms' outputs and the final norm's rounded once (an engine holds its activations in bf16), and the embedding's scale its bf16.
    fn stored(d: &mut crate::runtime::describe::Described) {
        use crate::runtime::kinds::{Norm, Rounding};
        let once = |n: &mut Norm| {
            if n.rounding == Rounding::F32 {
                n.rounding = Rounding::Once;
            }
        };
        for b in d.desc.blocks.iter_mut() {
            once(&mut b.norm_in);
            if let Some(n) = b.norm_out.as_mut() {
                once(n);
            }
        }
        once(&mut d.desc.final_norm);
        d.desc.embed.scale = crate::runtime::reference::bf16(d.desc.embed.scale);
        // (and a draft head's: its front's norms, its blocks', its final mixer's)
        for h in d.desc.mtp.iter_mut() {
            (once(&mut h.norm_embed), once(&mut h.norm_hidden), once(&mut h.final_norm));
            for b in h.blocks.iter_mut() {
                once(&mut b.norm_in);
                if let Some(n) = b.norm_out.as_mut() {
                    once(n);
                }
            }
        }
    }

    /// The random checkpoint stores what its manifest lists as bf16 in bf16, the tied embedding first (a release stores it so), whatever the draw's scale: the
    /// `qwen35` case's floor (`NOISE_FLOOR_OPEN`) is not that of a tensor held wider than a release holds it. Read back from the file's header, on a manifest cut
    /// down to an embedding, a norm and two matrices; a tensor the manifest lists as int64 is stored as listed.
    #[test]
    fn the_random_checkpoint_stores_a_manifests_bf16_tensors_in_bf16() {
        let tensors = json!([
            ["model.embed_tokens.weight", "BF16", [64, 32]],
            ["model.layers.0.input_layernorm.weight", "BF16", [32]],
            ["model.layers.0.mlp.gate_proj.weight", "BF16", [48, 32]],
            ["model.layers.0.self_attn.q_proj.weight", "BF16", [32, 32]],
            ["model.layers.0.ngram_embedding.ids", "I64", [3], [1, 2, 3]],
        ]);
        let dir = std::env::temp_dir().join(format!("glyd-bf16-writer-{}", std::process::id()));
        manifest_random(&json!({"config": "{}", "tensors": tensors}).to_string(), &dir, 0x2026_1125_0000_0777, false, "bf16 writer").unwrap();
        let file = glyd_gpu::safetensors::File::open(&dir.join("model.safetensors")).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        for e in tensors.as_array().unwrap() {
            let (name, listed) = (e[0].as_str().unwrap(), e[1].as_str().unwrap());
            let held = file.get(name).unwrap_or_else(|| panic!("{name}: not written"));
            assert_eq!(held.dtype, listed, "{name}");
            assert_eq!(held.shape, e[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>(), "{name}");
        }
        assert_eq!(file.get("model.embed_tokens.weight").unwrap().bytes, 64 * 32 * 2, "the embedding two bytes a value");
    }

    /// `ref_model_with` reading each matrix the checkpoint holds quantized with scales its description names (`formats::Stored::quantized`) as the
    /// bf16 nearest each value: what a loader of the engine holds of a matrix it dequantises (`formats::Stored::words`, `glyd_gpu::fp8::dequant`),
    /// where the reference computes with the unrounded product of an FP8 code and its fp32 scale. A code times a power of two is a bf16 already.
    fn ref_model_held(d: &Path, edit: fn(&mut crate::runtime::describe::Described)) -> Result<crate::runtime::reference::model::RefModel> {
        let cfg: Value = serde_json::from_str(&io(std::fs::read_to_string(d.join("config.json")))?).map_err(|e| Error(format!("config.json: {e}")))?;
        let mut desc = described_from(&cfg, d)?;
        edit(&mut desc);
        let ck = io(glyd_gpu::safetensors::Checkpoint::open(d))?;
        let st = desc.stored();
        let held = |n: &str| -> Option<(Vec<usize>, Vec<f32>)> {
            let (shape, v) = st.tensor(&ck, n)?;
            if !st.quantized(&ck, n) {
                return Some((shape, v));
            }
            Some((shape, v.iter().map(|&x| f32::from_bits((crate::weights::bf16_bits(x) as u32) << 16)).collect()))
        };
        let mut m = crate::runtime::reference::model::RefModel::load(&desc, &held)?;
        put_token_map(&mut m, d)?;
        Ok(m)
    }

    /// A case's noise floor: the CPU reference of the layer kinds against itself with the storage roundings an engine makes and it does not, on the
    /// fixture's tokens, as `compare` measures an engine against `bound`: `stored`'s (the norms' outputs, the embedding's scale) and each quantized
    /// matrix's values as a loader holds them dequantised (`ref_model_held`). Where the case is held on its routers' choices (`Case::on_choices`),
    /// the rounded run takes the reference's own.
    fn noise_floor(dir: &Path, fx: &Fixture, on_choices: bool, bound: &Bound) -> Result<Verdict> {
        noise_floor_by(dir, fx, on_choices, bound, &|d| ref_model_held(d, stored))
    }

    /// The floor of the reference with `edit`'s description in the place of `stored`'s roundings (`ModelDesc::f32_arithmetic`: the floor against
    /// fp32), its matrices as the reference reads them.
    fn noise_floor_with(dir: &Path, fx: &Fixture, on_choices: bool, bound: &Bound, edit: fn(&mut crate::runtime::describe::Described)) -> Result<Verdict> {
        noise_floor_by(dir, fx, on_choices, bound, &|d| ref_model_with(d, edit))
    }

    /// The reference against the reference `load` makes of the same directory.
    fn noise_floor_by(
        dir: &Path,
        fx: &Fixture,
        on_choices: bool,
        bound: &Bound,
        load: &dyn Fn(&Path) -> Result<crate::runtime::reference::model::RefModel>,
    ) -> Result<Verdict> {
        let base = ref_drive(dir, fx, None, None)?;
        let take: Option<Choices> = on_choices.then(|| base.routed.iter().map(|l| l.iter().map(|r| r.ids.clone()).collect()).collect());
        // (and its indexers' picks, where it has any)
        let picks: Option<Picks> = on_choices.then(|| {
            base.picked
                .iter()
                .map(|l| {
                    l.iter()
                        .map(|r| PickRow { pos: 0, picks: r.picks.clone(), q: Vec::new(), w: Vec::new(), keys: Default::default(), inside: None, window: 0 })
                        .collect()
                })
                .collect()
        });
        let rounded = ref_drive_by(dir, fx, take.as_ref(), picks.as_ref(), load)?;
        let own = Fixture { rows: base.rows.iter().map(|r| Row::from_logits(r)).collect::<Result<_>>()?, ..fx.clone() };
        Ok(compare(&own, bound, &rounded.rows))
    }

    /// The judges of an engine's picks (`pick_on`, kindcheck's and `picks_apart`) beside a window of the row's last positions (ERNIE's latent layers): a
    /// row's candidates are its positions before the window alone, and its traced picks are among them, so a row at position 0, one inside its first
    /// window and one that sees no more candidates than its indexer keeps take every candidate and are 0 from the reference's choice, as a row past them
    /// that picks the reference's own is; a pick of another set is its margin, a finite one. Judged as the rows were before the window was known (every
    /// position a candidate), the row at position 0 was NaN from the reference's choice, as the GPU's kindcheck had it.
    #[test]
    fn picks_beside_a_window_are_judged_among_the_positions_before_it() {
        use crate::runtime::kinds::{IndexForm, Indexer};
        let ix = Indexer {
            heads: 2,
            head_dim: 4,
            top_k: 3,
            block: 1,
            shared: false,
            form: IndexForm::LAYER_KEYS,
            rope: 0,
            rope_style: None,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
        };
        let keys: Vec<Vec<f32>> = (0..13).map(|t| (0..4).map(|c| (((t * 7 + c * 3) % 11) as f32 - 5.0) * 0.25).collect()).collect();
        let keys = std::rc::Rc::new(keys);
        let (q, w) = (vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.25, 0.5, 1.0], vec![1.0, 0.5]);
        let row = |pos: usize, picks: Vec<usize>, window: usize| PickRow { pos, picks, q: q.clone(), w: w.clone(), keys: keys.clone(), inside: None, window };
        // (a window of 4: position 0 and 2 see no candidate, 5 sees two (fewer than the 3 kept), 12 nine)
        for (pos, n) in [(0usize, 0usize), (2, 0), (5, 2), (12, 9)] {
            let probe = row(pos, Vec::new(), 4);
            let (k, seen) = probe.candidates(ix.block);
            assert_eq!((k.len(), seen), (n, (0..n).collect::<Vec<usize>>()), "position {pos}");
            let own = pick_on(&ix, &probe, &w).own;
            assert_eq!(own.len(), n.min(ix.top_k), "position {pos}");
            let r = row(pos, own.clone(), 4);
            let on = pick_on(&ix, &r, &r.w);
            assert_eq!(on.margin_between(&r.picks), 0.0, "position {pos}: the reference's own picks are 0 from its choice");
            // (the reference's run on the same rows: nothing apart)
            let picked = vec![vec![on.clone()]];
            assert!(picks_apart(&picked, &vec![vec![r]], std::slice::from_ref(&ix)).is_empty(), "position {pos}");
        }
        // (past the window, another set: its margin from the reference's choice, finite, and the judges name it)
        let best = pick_on(&ix, &row(12, Vec::new(), 4), &w);
        let out = (0..9).find(|e| !best.own.contains(e)).unwrap();
        let mut other: Vec<usize> = best.own[1..].iter().copied().chain([out]).collect();
        other.sort_unstable();
        assert_ne!(other, best.own);
        let m = best.margin_between(&other);
        assert!(m.is_finite() && m > 0.0, "{m}");
        let apart = picks_apart(&[vec![best.clone()]], &vec![vec![row(12, other.clone(), 4)]], std::slice::from_ref(&ix));
        assert!(apart.len() == 1 && apart[0].margin.is_finite() && apart[0].margin > 0.0, "{:?}", apart.first().map(|a| a.margin));
        // (judged with every position a candidate, as before: the row at 0 that picks none of its window is NaN from the reference's choice)
        let blind = row(0, Vec::new(), 0);
        assert!(pick_on(&ix, &blind, &w).margin_between(&blind.picks).is_nan());
    }

    /// Command A+'s case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last token, each
    /// decode token, the long prompt's last) each of its three blocks of experts' gap between the last expert chosen and the first left out is past
    /// `kindcheck::NEAR` of the largest logit; and on those choices the reference with the storage roundings (`noise_floor`) is within a tenth of the bound
    /// of the reference without them. The seed is the one of 48 tried (0x2026_1129_0000_0200 and the 47 after it) whose least gap on those rows is past it,
    /// 2.05e-2; the others' were 2.9e-5 to 1.8e-2.
    #[test]
    fn cohere2_moes_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/cohere2-moe.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-cohere2-moe-margin-{}", std::process::id()));
        cohere2_moe_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!(base.routed.len(), 3);
        let mut least = f32::INFINITY;
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([r.len() - 1]) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", r[i].gap);
                least = least.min(r[i].gap);
            }
        }
        println!(
            "cohere2-moe: the least gap on a row it holds {least:.2e}; on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!(floor.ok, "{:?}", floor.notes);
    }

    /// Flint's case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last token, each
    /// decode token, the long prompt's last) each of its three blocks of experts' gap between the last expert chosen and the first left out is past
    /// `kindcheck::NEAR` of the largest score; and on those choices the reference with the storage roundings (`noise_floor`) is within a tenth of the
    /// bound of the reference without them. The seed is the one of 48 tried (0x2026_1129_0000_0100 and the 47 after it) whose least gap on those rows is
    /// past it, 1.36e-2; the others' were 1.6e-4 to 8.6e-3.
    #[test]
    fn flints_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/flint.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-flint-margin-{}", std::process::id()));
        flint_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!(base.routed.len(), 3);
        let mut least = f32::INFINITY;
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([r.len() - 1]) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", r[i].gap);
                least = least.min(r[i].gap);
            }
        }
        println!(
            "flint: the least gap on a row it holds {least:.2e}; on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!(floor.ok, "{:?}", floor.notes);
    }

    /// Kolibri-1's case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last token, each
    /// decode token, the long prompt's last) each of its four blocks of experts' gap between the last expert chosen and the first left out (by the logits
    /// plus the choice bias) is past `kindcheck::NEAR` of the largest rank; and on those choices the reference with the storage roundings (`noise_floor`)
    /// is within a tenth of the bound of the reference without them. The seed is the one of 48 tried (0x2026_1130_0000_0100 and the 47 after it) whose
    /// least gap on those rows is the largest, 1.71e-2 (five others past it, 1.01e-2 to 1.25e-2; the rest 9.7e-5 to 9.6e-3), chosen again once the reference of
    /// its attention took its readers' rounding points (the draw before, 0x..116, was the largest under the f32 function, 1.96e-2, and 7.8e-3 under these).
    #[test]
    fn kolibris_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/kolibri.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-kolibri-margin-{}", std::process::id()));
        kolibri_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!(base.routed.len(), 4);
        let mut least = f32::INFINITY;
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([r.len() - 1]) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", r[i].gap);
                least = least.min(r[i].gap);
            }
        }
        println!(
            "kolibri: the least gap on a row it holds {least:.2e}; on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!(floor.ok, "{:?}", floor.notes);
    }

    /// ERNIE's case is held on its routers' and its indexer's choices, and its draw does not lean on that: on every row its fixture holds (the prompt's
    /// last token, each decode token, the long prompt's last), each of its two blocks of experts' gap between the last expert chosen and the first left
    /// out, and its latent layer's indexer's between the last token picked and the first left out (a choice on the long prompt's last row alone: 32 of
    /// the 134 tokens before its window of 16; the other rows keep every token), is past `kindcheck::NEAR` of the largest score; and on those choices,
    /// the reference with the storage roundings (`noise_floor`: the norms' outputs rounded once) is within a tenth of the bound of the reference without
    /// them. The seed is the one of 16 tried (0x2026_1128_0000_0055 to 0x..64) whose least gap of either is the largest, 1.07e-2; the others' were 0 to
    /// 8.5e-3.
    #[test]
    fn ernies_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/ernie.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-ernie-margin-{}", std::process::id()));
        ernie_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (2, 1));
        let mut least = (f32::INFINITY, f32::INFINITY);
        for (k, rows) in base
            .routed
            .iter()
            .map(|r| r.iter().map(|x| x.gap).collect::<Vec<f32>>())
            .chain(base.picked.iter().map(|p| p.iter().map(|x| x.gap).collect()))
            .enumerate()
        {
            assert_eq!(rows.len(), held + fx.long.len(), "choice {k}");
            for i in (fx.prompt.len() - 1..held).chain([rows.len() - 1]) {
                assert!(rows[i] > crate::dynamic::kindcheck::NEAR, "choice {k}, token {i}: a gap of {:.2e}", rows[i]);
                if k < 2 {
                    least.0 = least.0.min(rows[i]);
                } else {
                    least.1 = least.1.min(rows[i]);
                }
            }
        }
        println!(
            "ernie: the least gap on a row it holds {:.2e} (routers), {:.2e} (indexer); on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            least.0, least.1, floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!(floor.ok, "{:?}", floor.notes);
    }

    /// AliceAI's case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last token, each
    /// decode token, the long prompt's last), each of its four routers' gap between the last expert chosen and the first left out is past
    /// `kindcheck::NEAR` of its largest rank; and with the routers free, the reference with the storage roundings (`noise_floor`) is within a tenth of
    /// the bound of the reference without them.
    #[test]
    fn alices_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/alice.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-alice-margin-{}", std::process::id()));
        alice_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let free = noise_floor(&dir, &fx, false, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (4, 0));
        let mut least = f32::INFINITY;
        for (l, rows) in base.routed.iter().enumerate() {
            assert_eq!(rows.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([rows.len() - 1]) {
                assert!(rows[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", rows[i].gap);
                least = least.min(rows[i].gap);
            }
        }
        println!(
            "alice: the least gap on a row it holds {least:.2e}; with free choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            free.mean_kl, free.max_kl, free.top1.0, free.top1.1
        );
        assert!(free.ok, "{:?}", free.notes);
    }

    /// MiMo's released case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last
    /// token, each decode token, the long prompt's last), each of its three routers' gap between the last expert chosen and the first left out is
    /// past `kindcheck::NEAR` of its largest score; and with the routers free, the reference with the storage roundings (`noise_floor`: the norms'
    /// outputs, and the FP8 values as the loader holds them dequantised) is within a tenth of the bound of the reference without them. The draw
    /// first recorded had a gap of 2.8e-3 on one such row, which a GPU took the other way: one row 3.0e-2 of KL apart.
    /// Hunyuan's case is held on its routers' and indexers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last
    /// token, each decode token, the long prompt's last), each of its three routers' gap between the last expert chosen and the first left out is past
    /// `kindcheck::NEAR` of its largest score; and with the choices free, the reference with the storage roundings (`noise_floor`: the norms' outputs) is
    /// within a tenth of the bound of the reference without them. Both of its indexers pick on rows the fixture holds.
    #[test]
    fn the_hunyuan_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/hunyuan.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-hunyuan-margin-{}", std::process::id()));
        hunyuan_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let free = noise_floor(&dir, &fx, false, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (3, 2));
        let mut least = f32::INFINITY;
        for (l, rows) in base.routed.iter().enumerate() {
            assert_eq!(rows.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([rows.len() - 1]) {
                assert!(rows[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", rows[i].gap);
                least = least.min(rows[i].gap);
            }
        }
        // (the indexers pick on the rows held: their queries' closed groups are more than the 2 kept, so the picks are a choice)
        for (l, rows) in base.picked.iter().enumerate() {
            assert_eq!(rows.len(), held + fx.long.len(), "indexer {l}");
            assert!(rows[fx.prompt.len() - 1..held].iter().all(|r| r.score.len() > 2), "indexer {l}");
        }
        println!(
            "hunyuan: the least gap on a row it holds {least:.2e}; with free choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            free.mean_kl, free.max_kl, free.top1.0, free.top1.1
        );
        assert!(free.ok, "{:?}", free.notes);
    }

    #[test]
    fn the_released_cases_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/mimo-released.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-released-margin-{}", std::process::id()));
        mimo_released_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let free = noise_floor(&dir, &fx, false, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!(base.routed.len(), 3);
        let mut least = f32::INFINITY;
        for (l, rows) in base.routed.iter().enumerate() {
            assert_eq!(rows.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([rows.len() - 1]) {
                assert!(rows[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", rows[i].gap);
                least = least.min(rows[i].gap);
            }
        }
        println!(
            "mimo-released: the least gap on a row it holds {least:.2e}; with free routers, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            free.mean_kl, free.max_kl, free.top1.0, free.top1.1
        );
        assert!(free.ok, "{:?}", free.notes);
    }

    /// MiniMax's case is held on its routers' choices and its index heads' picks, and its draw does not lean on that for the rows its fixture holds: on
    /// each of them (the prompt's last token, each decode token, the long prompt's last) each of its three routers' gap between the last expert chosen
    /// and the first left out, and each of its six index heads' gap between the last block kept by its score and the first left out (three sparse
    /// layers, an index head a key-value head; a row that sees no more blocks than are kept has none), is past `kindcheck::NEAR` of its largest score. A
    /// choice on a row the fixture does not hold can still be near a tie (the long prompt's rows before its last: hundreds of picks), which is what the
    /// case is held on its choices for. And the case picks: the fixture's decode tokens and its long prompt's last are past the blocks kept.
    #[test]
    fn minimaxs_draw_is_far_from_a_tie_on_the_rows_its_fixture_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/minimax.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-minimax-margin-{}", std::process::id()));
        minimax_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        // (the reference taking its own choices and picks back is itself: the lists a head are given and taken in the order they are recorded)
        let take: Choices = base.routed.iter().map(|l| l.iter().map(|r| r.ids.clone()).collect()).collect();
        let own_picks = || -> Picks {
            let row = |r: &crate::runtime::reference::mla::Picked| PickRow {
                pos: 0,
                picks: r.picks.clone(),
                q: Vec::new(),
                w: Vec::new(),
                keys: Default::default(),
                inside: None,
                window: 0,
            };
            base.picked.iter().map(|l| l.iter().map(row).collect()).collect()
        };
        let again = ref_drive(&dir, &fx, Some(&take), Some(&own_picks())).unwrap();
        // (and taking another head's picks for the first index head moves the rows: the picks given are the ones attended to)
        let mut swapped = own_picks();
        swapped.swap(0, 1);
        let other = ref_drive(&dir, &fx, Some(&take), Some(&swapped)).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(again.rows, base.rows);
        assert_ne!(other.rows, base.rows);
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len(), base.indexers.len()), (3, 6, 6));
        let (mut router, mut pick, mut picked) = (f32::INFINITY, f32::INFINITY, 0);
        let rows = |len: usize| (fx.prompt.len() - 1..held).chain([len - 1]);
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in rows(r.len()) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a router's gap of {:.2e}", r[i].gap);
                router = router.min(r[i].gap);
            }
        }
        for (l, r) in base.picked.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "index head {l}");
            for i in rows(r.len()) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "index head {l}, token {i}: a gap of {:.2e}", r[i].gap);
                // (a row that picks: fewer entries attended to than it sees)
                if r[i].gap.is_finite() {
                    (pick, picked) = (pick.min(r[i].gap), picked + 1);
                    assert!(r[i].own.len() <= 3 * 8 && r[i].own.len() > 2 * 8, "index head {l}, token {i}: {} entries kept", r[i].own.len());
                }
            }
        }
        // (every decode token and the long prompt's last pick, on each of the six heads; the prompt's last token, at position 23, sees the three blocks kept)
        assert_eq!(picked, 6 * (fx.decode.len() + 1));
        let all = base.picked.iter().flatten().filter(|r| r.gap.is_finite()).count();
        let near = base.picked.iter().flatten().filter(|r| r.gap < crate::dynamic::kindcheck::NEAR).count();
        println!("minimax: on the rows its fixture holds, the least router gap {router:.2e} and the least index head's {pick:.2e} ({picked} picks); on all its rows {all} picks, {near} of them nearer a tie than {:e}", crate::dynamic::kindcheck::NEAR);
    }

    /// MiniMax's released case is held on its routers' choices and its index heads' picks, as `minimax` is, and its draw does not lean on that for the
    /// rows its fixture holds: on each of them each of its three routers' gap between the expert chosen and the first left out, and each of its six index
    /// heads' gap between the last block kept by its score and the first left out (a row that sees no more blocks than are kept has none), is past
    /// `kindcheck::NEAR` of its largest score. Its seed is the one of 200 tried (0x2026_1128_0000_0500 and the 199 after it) that is: the release's stored
    /// forms (its experts' NVFP4 above all) move the scores the bf16 draw's seed was chosen by, and its least gaps on those rows, 1.005e-2 and 1.29e-2,
    /// are near the threshold. And the case picks: every decode token and the long prompt's last are past the blocks kept.
    #[test]
    fn minimax_releaseds_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/minimax-released.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-minimax-released-margin-{}", std::process::id()));
        minimax_released_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (3, 6));
        let rows = |len: usize| (fx.prompt.len() - 1..held).chain([len - 1]);
        let (mut router, mut pick, mut picked) = (f32::INFINITY, f32::INFINITY, 0);
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in rows(r.len()) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a router's gap of {:.2e}", r[i].gap);
                router = router.min(r[i].gap);
            }
        }
        for (l, r) in base.picked.iter().enumerate() {
            for i in rows(r.len()) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "index head {l}, token {i}: a gap of {:.2e}", r[i].gap);
                if r[i].gap.is_finite() {
                    (pick, picked) = (pick.min(r[i].gap), picked + 1);
                }
            }
        }
        assert_eq!(picked, 6 * (fx.decode.len() + 1));
        println!("minimax-released: on the rows its fixture holds, the least router gap {router:.3e} and the least index head's {pick:.3e} ({picked} picks)");
    }

    /// Beam's case is held on its routers' choices, and its draw does not lean on that: on every row its fixture holds (the prompt's last token, each
    /// decode token, the long prompt's last) each of its three blocks of experts' gap between the last expert chosen and the first left out is past
    /// `kindcheck::NEAR` of the largest rank (the least 3.46e-2); and on those choices the reference with the storage roundings (`noise_floor`) is
    /// within a tenth of the bound of the reference without them.
    #[test]
    fn beams_draw_is_far_from_a_tie_on_the_rows_it_holds() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/beam.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-beam-margin-{}", std::process::id()));
        beam_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (3, 0));
        let mut least = f32::INFINITY;
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([r.len() - 1]) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", r[i].gap);
                least = least.min(r[i].gap);
            }
        }
        println!(
            "beam: the least gap on a row it holds {least:.2e}; on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!(least > 3.0e-2 && floor.ok, "{least:.3e} {:?}", floor.notes);
    }

    /// A.X-K2's case is held on its routers' choices and its indexers' picks. On every row its fixture holds (the prompt's last token, each decode token,
    /// the long prompt's last) each of its three blocks of experts' gap between the last expert chosen and the first left out is past `kindcheck::NEAR`
    /// of the largest rank; its four indexers pick on the long prompt's last row alone (48 of 150 tokens), where no draw of the 64 tried was past NEAR from
    /// a tie: the seed is the draw whose routers are past it with the largest least gap of the picks, 4.1e-3. On those choices the reference with the
    /// storage roundings (`noise_floor`) is within a tenth of the bound of the reference without them.
    #[test]
    fn axk2s_draw_is_the_farthest_from_a_tie_of_those_tried() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/axk2.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-axk2-margin-{}", std::process::id()));
        axk2_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        let tenth = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };
        let floor = noise_floor(&dir, &fx, true, &tenth).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!((base.routed.len(), base.picked.len()), (3, 4));
        let (mut routers, mut picks) = (f32::INFINITY, f32::INFINITY);
        for (l, r) in base.routed.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "block {l}");
            for i in (fx.prompt.len() - 1..held).chain([r.len() - 1]) {
                assert!(r[i].gap > crate::dynamic::kindcheck::NEAR, "block {l}, token {i}: a gap of {:.2e}", r[i].gap);
                routers = routers.min(r[i].gap);
            }
        }
        for (l, r) in base.picked.iter().enumerate() {
            assert_eq!(r.len(), held + fx.long.len(), "indexer {l}");
            // (the short sequence keeps every token; the long prompt's last row picks 48 of the 150 it sees)
            assert!(r[..held].iter().all(|x| x.gap == f32::INFINITY), "indexer {l}");
            let last = &r[r.len() - 1];
            assert_eq!((last.own.len(), last.score.len()), (48, 150), "indexer {l}");
            picks = picks.min(last.gap);
        }
        println!(
            "axk2: the least gap on a row it holds {routers:.2e} (routers), {picks:.2e} (indexers); on its choices, noise floor KL mean {:.2e} max {:.2e}, best token {}/{}",
            floor.mean_kl, floor.max_kl, floor.top1.0, floor.top1.1
        );
        assert!((4.0e-3..crate::dynamic::kindcheck::NEAR).contains(&picks), "{picks:.3e}");
        assert!(floor.ok, "{:?}", floor.notes);
    }

    /// The least gap of a released case's routers on the rows its fixture holds (the prompt's last token, each decode token, the long prompt's last):
    /// between the last expert chosen and the first left out, over the largest score, on the reference's own run of its draw (`make`), each of its
    /// `blocks` blocks of experts choosing on every row.
    fn least_router_gap(case: &str, make: fn(&Path) -> Result<()>, blocks: usize) -> f32 {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/logits/{case}.json.gz"))).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-{case}-margin-{}", std::process::id()));
        make(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let held = fx.prompt.len() + fx.decode.len();
        assert_eq!(base.routed.len(), blocks, "{case}");
        let mut gap = f32::INFINITY;
        for (l, rows) in base.routed.iter().enumerate() {
            assert_eq!(rows.len(), held + fx.long.len(), "{case}: block {l}");
            for i in (fx.prompt.len() - 1..held).chain([rows.len() - 1]) {
                gap = gap.min(rows[i].gap);
            }
        }
        println!("{case}: the least router gap on a row its fixture holds {gap:.3e}");
        gap
    }

    /// Mistral Large's released case is held on its routers' choices and its indexers' picks, and no draw of it is past `kindcheck::NEAR` from a tie on
    /// every row its fixture holds: with 16 experts, 4 a token, of 56 draws tried (0x2026_1128_0000_0500 and after) the least router gap of the rows held
    /// was 3.0e-3 at the most (as no draw of Hunyuan's at 16 and 4 was past it, `hunyuan_random`). The seed is the draw of those whose least gap is the
    /// largest. The case's noise floor on its choices is a tenth of the bound or less (`every_case_held_to_a_reference_is_well_conditioned`).
    #[test]
    fn mistral_releaseds_draw_is_the_farthest_from_a_tie_of_those_tried() {
        let gap = least_router_gap("mistral-released", mistral_released_random, 7);
        assert!((3.0e-3..crate::dynamic::kindcheck::NEAR).contains(&gap), "{gap:.3e}");
    }

    /// Ling's released case is held on its routers' choices, and no draw of it is past `kindcheck::NEAR` from a tie on every row its fixture holds: with
    /// 16 experts in 4 groups, 4 a token, of 60 draws tried (0x2026_1128_0000_0500 and after) the least router gap of the rows held was 5.2e-3 at the
    /// most. The seed is the draw of those whose least gap is the largest. The case's noise floor on its choices is a tenth of the bound or less
    /// (`every_case_held_to_a_reference_is_well_conditioned`).
    #[test]
    fn ling_releaseds_draw_is_the_farthest_from_a_tie_of_those_tried() {
        let gap = least_router_gap("ling-released", ling_released_random, 5);
        assert!((5.2e-3..crate::dynamic::kindcheck::NEAR).contains(&gap), "{gap:.3e}");
    }

    /// A block-max indexer's pick that is not the reference's own is judged by the reference's scoring of the blocks on the engine's own index query and keys
    /// as traced (`picked::trace_kept`): the engine's pick where that scoring takes it is no pick apart (margin 0), another is as far from it as those
    /// scores say, and a trace without the query is judged by the reference's own scores, as before.
    #[test]
    fn a_block_max_pick_is_judged_on_the_engines_own_query_and_keys() {
        use crate::runtime::kinds::{IndexForm, Indexer};
        use crate::runtime::reference::attention::{max_choices, KvCache};
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/minimax.json.gz")).unwrap();
        let dir = std::env::temp_dir().join(format!("glyd-minimax-judge-{}", std::process::id()));
        minimax_random(&dir).unwrap();
        let base = ref_drive(&dir, &fx, None, None).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let ix = base.indexers[0].clone();
        let IndexForm::Max { local, .. } = ix.form else { panic!("{:?}", ix.form) };
        let (dim, b, pos) = (ix.head_dim, ix.block, 40usize);
        let mut seed = 0x2026_1129u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let q: Vec<f32> = (0..dim).map(|_| draw()).collect();
        let keys: Vec<Vec<f32>> = (0..=pos).map(|_| (0..dim).map(|_| draw()).collect()).collect();
        let c = KvCache { pos: (0..=pos as u32).collect(), ikey: keys.clone(), ..Default::default() };
        let one = Indexer { heads: 1, ..ix.clone() };
        let best = max_choices(&one, local, &c, &(0..=pos).collect::<Vec<usize>>(), &q, pos as u32).unwrap().pop().unwrap();
        // (another choice: the first block the scoring kept by its score for one it left out)
        let own_block = pos / b;
        let kept: Vec<usize> = best.own.iter().map(|t| t / b).filter(|&j| j != own_block).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let out = (0..own_block).find(|j| !kept.contains(j)).unwrap();
        let blocks: Vec<usize> = kept[1..].iter().copied().chain([out, own_block]).collect();
        let other: Vec<usize> = (0..=pos).filter(|t| blocks.contains(&(t / b))).collect();
        assert_ne!(other, best.own);
        let row = |picks: &Vec<usize>, q: &Vec<f32>| PickRow {
            pos,
            picks: picks.clone(),
            q: q.clone(),
            w: Vec::new(),
            keys: std::rc::Rc::new(keys.clone()),
            inside: None,
            window: 0,
        };
        let rec = |own: &Vec<usize>| crate::runtime::reference::mla::Picked { picks: own.clone(), own: own.clone(), ..best.clone() };
        // (the engine took what the scoring takes on its inputs, the reference another: no pick apart on the engine's inputs)
        let v = picks_apart(&[vec![rec(&other)]], &vec![vec![row(&best.own, &q)]], std::slice::from_ref(&ix));
        assert_eq!((v.len(), v[0].margin), (1, 0.0));
        // (the engine took the other: as far from the scoring's choice as its scores say)
        let v = picks_apart(&[vec![rec(&best.own)]], &vec![vec![row(&other, &q)]], std::slice::from_ref(&ix));
        assert_eq!(v[0].margin, best.margin_between(&other));
        assert!(v[0].margin > 0.0);
        // (no traced query: the reference's own scores)
        let v = picks_apart(&[vec![rec(&best.own)]], &vec![vec![row(&other, &Vec::new())]], std::slice::from_ref(&ix));
        assert_eq!(v[0].margin, v[0].own_margin);
    }

    /// The family's draft head (`qwen4x_mtp_random`: the `qwen4x` case's model with one MTP layer) is well conditioned for the bound the family is held to
    /// (the `qwen4x` fixture's): on the reference's own streams of the fixture's prompt and decode tokens, a row a position (the streams there and the token
    /// after it), the head with `stored`'s roundings (its norms' outputs rounded once) against the head without them, on the head's own routers' choices, is
    /// within a tenth of the bound; and the head is no copy of the model's next-token answer (its best token is not the model's at every row).
    #[cfg(feature = "dev")]
    #[test]
    fn the_draft_heads_case_is_well_conditioned() {
        let dir = std::env::temp_dir().join(format!("glyd-floor-qwen4x-mtp-{}", std::process::id()));
        qwen4x_mtp_random(&dir).unwrap();
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/qwen4x.json.gz")).unwrap();
        let tenth = match fx.bounds[0].bound {
            Bound::Kl { mean, max, top1 } => Bound::Kl { mean: mean / 10.0, max: max / 10.0, top1 },
            Bound::Bits => panic!("a reference fixture of bits"),
        };
        let toks: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
        let st = ref_streams(&dir, &toks).unwrap();
        let rows: Vec<HeadRow> =
            (0..toks.len() - 1).map(|i| HeadRow { pos: i as u32, token: toks[i + 1], streams: st[i].clone(), take: None, picks: None }).collect();
        let HeadRef { logits: base, routes, .. } = ref_head(&dir, &rows, |_| {}).unwrap();
        let taken: Vec<HeadRow> = rows.iter().zip(&routes).map(|(r, (own, _))| HeadRow { take: Some(own.clone()), ..r.clone() }).collect();
        let rounded = ref_head(&dir, &taken, stored).unwrap().logits;
        // (the model itself: its own next-token rows on the same tokens)
        let model = described_rows(&dir, &toks).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let own = Fixture { rows: base.iter().map(|r| Row::from_logits(r)).collect::<Result<_>>().unwrap(), ..fx.clone() };
        let v = compare(&own, &tenth, &rounded);
        let Bound::Kl { mean, max, .. } = tenth else { unreachable!() };
        println!(
            "qwen4x-mtp head noise floor: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4} over {} rows; a tenth of the bound: mean {mean:.1e}, max {max:.1e}",
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1,
            v.max_dlogit,
            base.len()
        );
        assert!(v.ok, "{:?}", v.notes);
        let best = |r: &[f32]| (0..r.len()).fold(0, |b, t| if r[t] > r[b] { t } else { b });
        let same = base.iter().zip(&model[1..]).filter(|(h, m)| best(h) == best(m)).count();
        assert!(same < base.len(), "the head's best token is the model's next at every row");
    }

    /// The DSpark drafters' cases (`draft_model`: deepseek-v4's two draft layers and a block of 8, deepseek-v41's release-shaped one) hold every tensor their
    /// descriptions read (`describe_dir`), and the CPU reference drafts a block on each: on the reference's own taps of a prompt of 20, the block after it of
    /// the drafter's size, its logits finite, the Markov head moving them, its blocks of experts each choosing for every row.
    #[cfg(feature = "dev")]
    #[test]
    fn the_dspark_drafters_cases_draft_on_the_reference() {
        for case in ["deepseek-v4", "deepseek-v41"] {
            let dir = std::env::temp_dir().join(format!("glyd-dspark-{case}-{}", std::process::id()));
            draft_model(case, &dir).unwrap();
            let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let ds = d.desc.mtp[0].dspark.clone().unwrap();
            let toks: Vec<u32> = (0..20u32).map(|i| 3 + (i * 7919) % (d.desc.vocab as u32 - 3)).collect();
            let taps = ref_taps(&dir, &toks).unwrap();
            let (embed, head, mut r) = ref_dspark(&dir).unwrap();
            std::fs::remove_dir_all(&dir).ok();
            assert_eq!((taps.len(), taps[0].len()), (20, ds.targets.len() * d.desc.hidden), "{case}");
            for b in r.blocks.iter_mut().filter(|b| matches!(b.block.body, crate::runtime::kinds::Body::Ffn(_))) {
                b.routed = Some(Vec::new());
            }
            let out = r.draft(&taps[..19], toks[19], &embed, &head).unwrap();
            assert_eq!(out.tokens.len(), ds.block, "{case}");
            assert!(out.logits.iter().flatten().all(|x| x.is_finite()), "{case}");
            assert!(out.logits.iter().zip(&out.base).all(|(l, b)| l != b), "{case}: the Markov head moves no draft's logits");
            assert!(r.blocks.iter().filter_map(|b| b.routed.as_ref()).all(|x| x.len() == ds.block), "{case}");
            println!("{case}: the reference's block after a prompt of 20: drafts {:?}, confidence {:?}", out.tokens, out.confidence);
        }
    }

    /// GLM-5.3's draft head (`glm_dsa_mtp_random`: the glm-dsa and glm-dsa-f8 cases' models with one MTP layer, DeepSeek-V3's joined head) is well conditioned
    /// for the bound the family is held to (each case's fixture's): on the reference's own final normed states of the fixture's prompt and decode tokens, a
    /// row a position (the state there and the token after it), the head with its description's rounding points (its norms' `Twice`) against every one in
    /// fp32 (`ModelDesc::f32_arithmetic`), the fp32 run on the rounded run's experts and indexer picks, is within a tenth of the bound; and the head is no
    /// copy of the model's next-token answer.
    #[cfg(feature = "dev")]
    #[test]
    fn the_glm_draft_heads_case_is_well_conditioned() {
        for (case, fp8) in [("glm-dsa", false), ("glm-dsa-f8", true)] {
            let dir = std::env::temp_dir().join(format!("glyd-floor-{case}-mtp-{}", std::process::id()));
            glm_dsa_mtp_random(&dir, fp8).unwrap();
            let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/logits/{case}.json.gz"))).unwrap();
            let tenth = match fx.bounds[0].bound {
                Bound::Kl { mean, max, top1 } => Bound::Kl { mean: mean / 10.0, max: max / 10.0, top1 },
                Bound::Bits => panic!("a reference fixture of bits"),
            };
            let toks: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
            let st = ref_streams(&dir, &toks).unwrap();
            let rows: Vec<HeadRow> =
                (0..toks.len() - 1).map(|i| HeadRow { pos: i as u32, token: toks[i + 1], streams: st[i].clone(), take: None, picks: None }).collect();
            let base = ref_head(&dir, &rows, |_| {}).unwrap();
            let taken: Vec<HeadRow> = rows
                .iter()
                .zip(base.routes.iter().zip(&base.picks))
                .map(|(r, ((experts, _), (picks, _)))| HeadRow { take: Some(experts.clone()), picks: Some(picks.clone()), ..r.clone() })
                .collect();
            let f32s = ref_head(&dir, &taken, |d| d.desc.f32_arithmetic()).unwrap().logits;
            let model = described_rows(&dir, &toks).unwrap();
            std::fs::remove_dir_all(&dir).ok();
            let own = Fixture { rows: base.logits.iter().map(|r| Row::from_logits(r)).collect::<Result<_>>().unwrap(), ..fx.clone() };
            let v = compare(&own, &tenth, &f32s);
            println!(
                "{case} draft head noise floor: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4} over {} rows (the indexer leaves positions out at {} of {})",
                v.mean_kl,
                v.max_kl,
                v.top1.0,
                v.top1.1,
                v.max_dlogit,
                base.logits.len(),
                base.picks.iter().enumerate().filter(|(i, (p, _))| p.len() <= *i).count(),
                rows.len()
            );
            assert!(v.ok, "{case}: {:?}", v.notes);
            let best = |r: &[f32]| (0..r.len()).fold(0, |b, t| if r[t] > r[b] { t } else { b });
            let same = base.logits.iter().zip(&model[1..]).filter(|(h, m)| best(h) == best(m)).count();
            assert!(same < base.logits.len(), "{case}: the head's best token is the model's next at every row");
        }
    }

    /// The model's rows on the CPU reference of the kinds over `tokens` from position 0, a row a token.
    #[cfg(feature = "dev")]
    fn described_rows(dir: &Path, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        ref_model(dir)?.forward(tokens, 0)
    }

    /// The cases past a tenth of their bound today, each with why: printed, not held to the line (one near it may read either side of it on another
    /// machine's libm). Its draw is its family's owner's to fix, never its bound.
    /// (qwen35's, 1.04e-5 in KL mean against 1.0e-5, left with its draw of 2026-11-26: `qwen35_random`'s head, 3.1e-6.)
    /// (qwen35's and qwen35-wide's, 1.02e-5 and 1.01e-5 once the floor counted the Gated DeltaNet's rounding points, 2026-12-05, left with new draws
    /// the same day: `QWEN35_HEAD` 0.6, 6.10e-6, and `QWEN35_WIDE_HEAD` 0.85, 5.46e-6.)
    const NOISE_FLOOR_OPEN: [(&str, &str); 0] = [];

    /// The second Unlimited OCR release's case reads what DASH is: on its fixed tokens (a prompt of 24, then 12 steps, the sequence's prompt said at
    /// the first step), every layer's router reads remote blocks from the ninth token on (blocks of 4 positions, the last 8 positions the window),
    /// 3 at most, and never a key the model wrote but through the window; in every layer some row leaves a remote block out and some row's blocks
    /// take biases that are not 0, among them a block read at the floor (a prior of 0).
    #[cfg(feature = "dev")]
    #[test]
    fn the_dash_case_reads_remote_blocks_with_their_biases() {
        use crate::runtime::kinds::{Body, Mixer};
        let dir = std::env::temp_dir().join(format!("glyd-dash-case-{}", std::process::id()));
        unlimited_ocr_2_random(&dir).unwrap();
        let mut m = ref_model(&dir).unwrap();
        let (prompt, decode, _) = standard_tokens(4096);
        let attns: Vec<usize> = (0..m.layers.len()).filter(|&b| matches!(m.layers[b].block.body, Body::Mixer(Mixer::Attention(_)))).collect();
        assert_eq!(attns.len(), 4);
        let (mut left_out, mut biased, mut floored) = (vec![0; 4], vec![0; 4], vec![0; 4]);
        for (pos, &t) in prompt.iter().chain(&decode).enumerate() {
            if pos == prompt.len() {
                m.prompt_is(Some(pos as u32));
            }
            m.forward(&[t], pos as u32).unwrap();
            for (i, &b) in attns.iter().enumerate() {
                let read = m.layers[b].kv_cache(0).unwrap().dash.as_ref().unwrap_or_else(|| panic!("layer {i} at {pos}: no router's record"));
                let remote = (pos / 4).saturating_sub(1).min(prompt.len() / 4);
                assert_eq!(read.blocks.len(), remote.min(3), "layer {i} at {pos}");
                assert!(read.picks.iter().all(|&j| j < prompt.len() || pos - j < 8) && read.picks.ends_with(&[pos]), "layer {i} at {pos}: {:?}", read.picks);
                // (the window's positions, and before them every key of the blocks read that is behind the window and the prompt's)
                let behind = |j: usize| j + 8 <= pos && j < prompt.len();
                let want: Vec<usize> = (0..=pos).filter(|&j| pos - j < 8 || (behind(j) && read.blocks.iter().any(|r| r.0 == j / 4))).collect();
                assert_eq!(read.picks, want, "layer {i} at {pos}");
                left_out[i] += usize::from(remote > read.blocks.len());
                biased[i] += usize::from(read.bias.iter().any(|&x| x != 0.0));
                floored[i] += usize::from(read.blocks.iter().any(|r| r.1 == 0.0));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
        println!("rows that leave a block out {left_out:?}, with biases {biased:?}, with a block at the floor {floored:?}");
        assert!(left_out.iter().all(|&n| n >= 16) && biased.iter().all(|&n| n >= 16) && floored.iter().all(|&n| n >= 1), "{left_out:?} {biased:?} {floored:?}");
    }

    /// Step5's small model with its index heads keeping 2 regions and not the case's 255 (an edit of its description: the case's own keep every key
    /// at its lengths, which is what its engine is held to) reads what the indexer is: on the fixed tokens (a prompt of 24, then 12 steps), in each of its two full layers each
    /// key-value head's group of index heads keeps the query's own region of 4 positions and, of the regions closed before it, the 2 it scores best:
    /// every key while 2 at most are closed (the first 12 tokens), and from the thirteenth on a choice that leaves regions out, a whole region at a
    /// time. The groups of a layer do not all choose alike, and neither do the two layers. The sliding layers have no indexer.
    #[cfg(feature = "dev")]
    #[test]
    fn the_step5_case_keeps_closed_regions_by_their_scores() {
        use crate::runtime::kinds::{Body, Mixer};
        let dir = std::env::temp_dir().join(format!("glyd-step5-case-{}", std::process::id()));
        step5_random(&dir).unwrap();
        let mut m = ref_model_with(&dir, |d| {
            for b in d.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                    a.indexer.iter_mut().for_each(|ix| ix.top_k = 2 * ix.block);
                }
            }
        })
        .unwrap();
        let (prompt, decode, _) = standard_tokens(4096);
        let attns: Vec<usize> = (0..m.layers.len()).filter(|&b| matches!(m.layers[b].block.body, Body::Mixer(Mixer::Attention(_)))).collect();
        let full: Vec<usize> =
            attns.iter().copied().filter(|&b| matches!(&m.layers[b].block.body, Body::Mixer(Mixer::Attention(a)) if a.indexer.is_some())).collect();
        assert_eq!((attns.len(), &full[..]), (4, &[attns[1], attns[3]][..]));
        for &b in &full {
            m.layers[b].seqs.insert(
                0,
                crate::runtime::reference::SeqState::Attention(crate::runtime::reference::attention::KvCache {
                    picked: Some(vec![Vec::new(); 4]),
                    ..Default::default()
                }),
            );
        }
        let (mut apart, mut regions) = (vec![0; 2], vec![std::collections::BTreeSet::new(), std::collections::BTreeSet::new()]);
        for (pos, &t) in prompt.iter().chain(&decode).enumerate() {
            m.forward(&[t], pos as u32).unwrap();
            let mut rows = Vec::new();
            for (i, &b) in full.iter().enumerate() {
                let c = m.layers[b].kv_cache(0).unwrap();
                let each: Vec<Vec<usize>> = c.picked.as_ref().unwrap().iter().map(|h| h[pos].own.clone()).collect();
                assert_eq!((c.ikey.len(), c.igate.len(), each.len()), (pos + 1, pos + 1, 4), "layer {i} at {pos}");
                for (g, own) in each.iter().enumerate() {
                    // (the query's own region, and 2 closed ones at most, each whole)
                    let closed: std::collections::BTreeSet<usize> = own.iter().map(|j| j / 4).filter(|&r| r < pos / 4).collect();
                    let want: Vec<usize> = (0..=pos).filter(|&j| j / 4 == pos / 4 || closed.contains(&(j / 4))).collect();
                    assert_eq!((own, closed.len()), (&want, (pos / 4).min(2)), "layer {i}, key-value head {g} at {pos}");
                    regions[i].extend(closed);
                }
                apart[i] += usize::from(each.iter().any(|x| *x != each[0]));
                rows.push(each);
            }
            assert_eq!(rows[0].iter().all(|x| x.len() == pos + 1), pos < 12, "at {pos}");
            apart.push(usize::from(rows[0] != rows[1]));
        }
        std::fs::remove_dir_all(&dir).ok();
        let layers_apart: usize = apart.split_off(2).iter().sum();
        println!("rows whose groups choose apart {apart:?}, rows where the two layers choose apart {layers_apart}, regions kept {regions:?}");
        assert!(apart.iter().all(|&n| n >= 8) && layers_apart >= 8 && regions.iter().all(|r| r.len() >= 5), "{apart:?} {layers_apart} {regions:?}");
    }

    /// The `step5-sparse` case is Step5 past the positions where its indexer keeps every key (12: the 2 best closed regions of 4 positions and the
    /// query's own). On its fixture's first sequence (a prompt of 24, then 12 steps) each key-value head's group of index heads, in each of the two
    /// full layers, attends to every key through the twelfth token and from the thirteenth leaves whole closed regions out, keeping 2 of them and
    /// its own; the groups do not all choose alike. And its fixture tells that attention from the attention over every key: the reference of the
    /// same draw with its index heads keeping every region (255, `step5`'s) is ten times past the fixture's bound on the fixture's tokens.
    #[cfg(feature = "dev")]
    #[test]
    fn the_step5_sparse_case_leaves_regions_out_and_its_fixture_shows_it() {
        use crate::runtime::kinds::{Body, Mixer};
        let dir = std::env::temp_dir().join(format!("glyd-step5-sparse-{}", std::process::id()));
        step5_sparse_random(&dir).unwrap();
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/step5-sparse.json.gz")).unwrap();
        let own = ref_drive(&dir, &fx, None, None).unwrap();
        // (two full layers of 4 key-value heads: a record a head, of every token of the two sequences, the first's first)
        assert_eq!((own.picked.len(), own.indexers.len()), (8, 8));
        assert!(own.indexers.iter().all(|ix| ix.regions_whole() == Some(12) && (ix.block, ix.top_k) == (4, 4 * STEP5_SPARSE_KEPT)));
        let first = fx.prompt.len() + fx.decode.len();
        let (mut apart, mut left_out) = (0, 0);
        for pos in 0..first {
            let each: Vec<&Vec<usize>> = own.picked.iter().map(|h| &h[pos].own).collect();
            for (h, picks) in each.iter().enumerate() {
                let closed: std::collections::BTreeSet<usize> = picks.iter().map(|j| j / 4).filter(|&r| r < pos / 4).collect();
                let want: Vec<usize> = (0..=pos).filter(|&j| j / 4 == pos / 4 || closed.contains(&(j / 4))).collect();
                assert_eq!((*picks, closed.len()), (&want, (pos / 4).min(STEP5_SPARSE_KEPT)), "head {h} at {pos}");
                assert_eq!(picks.len() == pos + 1, pos < 12, "head {h} at {pos}");
                left_out += pos + 1 - picks.len();
            }
            apart += usize::from(each[..4].iter().any(|x| *x != each[0])) + usize::from(each[4..].iter().any(|x| *x != each[4]));
        }
        // (the long prompt's last token: 37 closed regions, 2 kept)
        assert!(own.picked.iter().all(|h| h.len() == first + fx.long.len() && h[first + 149].own.len() == 2 * 4 + 2));
        assert!(apart >= 8 && left_out > 0, "rows whose groups choose apart {apart}, keys left out {left_out}");
        // (the same draw attending to every key: not the fixture's logits)
        let bound = &fx.bounds.iter().find(|b| b.level == "penguin").unwrap().bound;
        let sparse = compare(&fx, bound, &own.rows);
        assert_eq!(sparse.identical, sparse.rows);
        let every = ref_drive_with(&dir, &fx, None, None, |d| {
            for b in d.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                    a.indexer.iter_mut().for_each(|ix| ix.top_k = 255 * ix.block);
                }
            }
        })
        .unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let v = compare(&fx, bound, &every.rows);
        println!("the attention over every key against the fixture: KL mean {:.2e} max {:.2e}", v.mean_kl, v.max_kl);
        // (ten times the bound and more: KL mean 1.8e-3 and max 3.8e-3 on this draw, against 1e-4 and 2.5e-4)
        assert!(!v.ok && v.mean_kl > 10.0 * 1e-4 && v.max_kl > 10.0 * 2.5e-4, "KL mean {:.2e} max {:.2e}", v.mean_kl, v.max_kl);
    }

    /// Every case a CPU reference holds is well conditioned for its bound: its noise floor (`noise_floor`) is at most a tenth of its reference
    /// fixture's bound, in KL mean and max, the best token kept where the bound asks it. A random case whose draw cannot tell a fault from rounding
    /// (Gemma 4's were 3e-4 to 1.1e-3 against a bound of 1e-4, Muse's 1.2e-4 from its scores' scale) fails here, and its draw is fixed, not its
    /// bound (`NOISE_FLOOR_OPEN`).
    ///
    /// A case with routers is measured on its reference's own expert choices where it is held on its routers' choices (`Case::on_choices`), which
    /// is how a case with free routers must be held: a choice flips where the router's gap between the last expert chosen and the first left out is
    /// below the change the input's rounding (about 2^-9 of it) makes in the router's scores, and both scale with the router's weights, so no
    /// router draw clears it short of one that takes the same experts for every token (Muse, before it was held on choices: 187 of 744 choices
    /// apart under these roundings, a floor of 2.2e-3; qwen35moe 18, one row 1.9e-4).
    ///
    /// The roundings are `stored`'s and those of a quantized matrix's values as an engine's loader holds them dequantised (`ref_model_held`: an FP8
    /// code times its fp32 scale, which the reference keeps unrounded, as the bf16 nearest it).
    ///
    /// Each case's reference is its description's on the layer kinds (DeepSeek-V4's case is held to src/dsv4_ref.rs, without its simulated
    /// quantizations: that reference's floor is `deepseek_v4_noise_floor`). Where a description already rounds every norm (Kimi-K3's, GLM-5.3-Flash's) and
    /// scales no embedding, `stored` moves nothing: its floor is 0 and says nothing of its draw (theirs are the reference in fp32 against all its
    /// rounding points, `noise_floor_against_fp32`, `glm_noise_floor`). Not here: nemotron-h (an older family).
    #[cfg(feature = "dev")]
    #[test]
    fn every_case_held_to_a_reference_is_well_conditioned() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        // (GLYD_FLOOR_CASE=ID measures one case alone: what a draw being chosen is tried by, in a minute and not the suite's hour)
        let only = std::env::var("GLYD_FLOOR_CASE").ok();
        let all: Vec<Case> = cases().into_iter().filter(|c| c.cpu.is_some() && c.id != "nemotron-h" && only.as_deref().is_none_or(|o| o == c.id)).collect();
        // (eight cases at once: every case at once held each one's model and its two runs in memory together, near 5 GiB by the fifty-eighth case, half of a
        // CI runner's room on the project's machine beside the suite's other tests)
        let floors: Vec<(&str, Result<(Verdict, Bound)>)> = all
            .chunks(8)
            .flat_map(|part| {
                std::thread::scope(|s| {
                    let fixtures = &fixtures;
                    let runs: Vec<_> = part
                        .iter()
                        .map(|c| {
                            s.spawn(move || {
                                let dir = std::env::temp_dir().join(format!("glyd-floor-{}-{}", c.id, std::process::id()));
                                let r = (|| {
                                    let Weights::Random(make) = &c.weights else { return err("a Hub model") };
                                    make(&dir)?;
                                    let fx = Fixture::read(&fixtures.join(format!("{}.json.gz", c.id)))?;
                                    let tenth = match fx.bounds[0].bound {
                                        Bound::Kl { mean, max, top1 } => Bound::Kl { mean: mean / 10.0, max: max / 10.0, top1 },
                                        Bound::Bits => return err("a reference fixture of bits"),
                                    };
                                    Ok((noise_floor(&dir, &fx, c.on_choices.is_some(), &tenth)?, tenth))
                                })();
                                std::fs::remove_dir_all(&dir).ok();
                                (c.id, r)
                            })
                        })
                        .collect();
                    runs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
                })
            })
            .collect();
        let mut wrong = Vec::new();
        for (id, r) in &floors {
            let (v, tenth) = r.as_ref().unwrap_or_else(|e| panic!("{id}: {}", e.msg));
            let Bound::Kl { mean, max, .. } = tenth else { unreachable!() };
            let open = NOISE_FLOOR_OPEN.iter().find(|o| o.0 == *id);
            println!(
                "{} {id:12} noise floor: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; a tenth of its bound: mean {mean:.1e}, max {max:.1e}{}",
                if v.ok { "PASS" } else if open.is_some() { "OPEN" } else { "FAIL" },
                v.mean_kl,
                v.max_kl,
                v.top1.0,
                v.top1.1,
                v.max_dlogit,
                match open {
                    Some(o) if v.ok => format!(" (open, {}: within it here, off the list once it is on every machine)", o.1),
                    Some(o) => format!(" (open: {}, its draw its owner's to fix)", o.1),
                    None => String::new(),
                }
            );
            if !v.ok && open.is_none() {
                wrong.push(*id);
            }
        }
        assert!(wrong.is_empty(), "past a tenth of the bound: {wrong:?} (a draw to fix, not a bound)");
    }

    /// Muse Spark's two CPU references on the same draw and the same expert choices (the description's, which its case holds the engine to, and
    /// src/muse_ref.rs's): the same function term by term (router, gated residuals, attention, experts, head); muse_ref.rs rounds to bf16 at every
    /// bf16 operation of the release's eager arithmetic (its residual gates and routers are fp32 modules), the description's where its kinds say, so
    /// they part by those roundings alone: on the Mac, 2026-11-26, KL mean 7.0e-6 and 1.2e-5 at most, within a tenth of the kind's bound, every best
    /// token (8.6e-6 and 1.3e-5 on 2026-11-25, with muse_ref.rs's gates rounded to bf16; on their own choices 2.3e-3 then: router flips). A minute:
    /// cargo test --profile ci -p glyd-engine --lib -- --ignored muse_references.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn muse_references_agree_on_the_same_choices() {
        let v = references_on_the_same_choices(
            "muse",
            crate::muse_ref::random,
            |_| {},
            &TENTH,
            |dir, take| {
                let mut m = crate::muse_ref::RefMuse::load(dir).unwrap();
                *m.take.borrow_mut() = take;
                Box::new(move |t| m.step(t))
            },
        );
        assert!(v.ok, "{:?}", v.notes);
    }

    /// A tenth of the kind's bound: how far two references of one function may part on the same choices by their roundings alone.
    const TENTH: Bound = Bound::Kl { mean: 1e-5, max: 2.5e-5, top1: 0.85 };

    /// Kimi-K3's hand-written reference (src/kimi_ref.rs) with its bf16 roundings off against the description's in fp32 (`ModelDesc::f32_arithmetic`),
    /// on the same draw and expert choices: the same function term by term (the depth mix, the delta attention and its gated norm, the latent attention,
    /// the latent block of experts with its norm, the situ activation, the head), their logits apart by fp32's roundings alone (KL mean at most 1e-9: a
    /// value of one operation off by 1e-3 of itself moves them by more). A minute: cargo test --profile ci -p glyd-engine --lib -- --ignored
    /// kimi_references_compute.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn kimi_references_compute_the_same_function() {
        crate::kimi_ref::PLAIN.with(|p| p.set(true));
        let same = Bound::Kl { mean: 1e-9, max: 1e-8, top1: 1.0 };
        let v = references_on_the_same_choices("kimi", |d| crate::kimi_ref::random(d, 1, true, 8), |d| d.desc.f32_arithmetic(), &same, kimi_hand);
        crate::kimi_ref::PLAIN.with(|p| p.set(false));
        assert!(v.ok, "{:?}", v.notes);
    }

    /// Kimi-K3's two CPU references with their roundings on the same draw and the same expert choices, as Muse Spark's: the description's, which its
    /// case holds the engine to, and src/kimi_ref.rs's, which rounds to bf16 wherever the release holds a bf16 tensor (every product's output, the depth
    /// mix and its partial sum, the delta attention's convolutions and output, the situ activations, the experts' sum) where the kinds' reference keeps
    /// fp32 between the points its description names. The same function (`kimi_references_compute_the_same_function`), so they part by those roundings
    /// alone: on the Mac, 2026-11-25, KL mean 1.08e-5 and 3.7e-5 at most, three times the description's floor (as Muse Spark's two are), spread
    /// over every class of the hand-written one's roundings (none alone moves it by more than a third; the largest, the partial sum's, given to the
    /// description too, moved it not at all: 1.13e-5). Held to the kind's bound, as an engine that rounds as the release does is. A minute: cargo test
    /// --profile ci -p glyd-engine --lib -- --ignored kimi_references_agree.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn kimi_references_agree_on_the_same_choices() {
        let kind = Bound::Kl { mean: 1e-4, max: 2.5e-4, top1: 0.85 };
        let v = references_on_the_same_choices("kimi", |d| crate::kimi_ref::random(d, 1, true, 8), |_| {}, &kind, kimi_hand);
        assert!(v.ok, "{:?}", v.notes);
    }

    /// src/kimi_ref.rs's reference on a directory, taking the experts given.
    fn kimi_hand(dir: &Path, take: Vec<VecDeque<Vec<usize>>>) -> Box<dyn FnMut(u32) -> Vec<f32>> {
        let mut m = crate::kimi_ref::RefKimi::load(dir).unwrap();
        *m.take.borrow_mut() = take;
        Box::new(move |t| m.step(t))
    }

    /// A hand-written CPU reference's rows on `fx`'s tokens as `drive` runs an engine (the prompt and each decode token; then, from a fresh load, the long
    /// prompt), taking `take`'s experts (each mixture-of-experts block's, in `ref_drive`'s order) in the place of its routers' own: `load` makes one with
    /// the experts of a sequence's tokens and gives its step.
    fn hand_rows(fx: &Fixture, take: &Choices, load: &dyn Fn(Vec<VecDeque<Vec<usize>>>) -> Box<dyn FnMut(u32) -> Vec<f32>>) -> Vec<Vec<f32>> {
        let first: Vec<u32> = fx.prompt.iter().chain(&fx.decode).copied().collect();
        let (mut rows, mut at) = (Vec::new(), 0usize);
        for (tokens, from) in [(&first, fx.prompt.len() - 1), (&fx.long, fx.long.len() - 1)] {
            let mut step = load(take.iter().map(|l| l[at..at + tokens.len()].iter().cloned().collect()).collect());
            for (i, &t) in tokens.iter().enumerate() {
                let l = step(t);
                if i >= from {
                    rows.push(l);
                }
            }
            at += tokens.len();
        }
        rows
    }

    /// A case's hand-written CPU reference (`hand`, taking the expert choices given in the place of its routers') against its description's (`edit`ed:
    /// another rounding point, say) on its draw, on the description's own choices: the verdict at `bound`, its figures and each row's KL printed.
    fn references_on_the_same_choices(
        case: &str,
        make: fn(&Path) -> Result<()>,
        edit: fn(&mut crate::runtime::describe::Described),
        bound: &Bound,
        hand: fn(&Path, Vec<VecDeque<Vec<usize>>>) -> Box<dyn FnMut(u32) -> Vec<f32>>,
    ) -> Verdict {
        // (a directory of this test's own: two tests of one case run in one process at once, and each removes its directory)
        let dir = std::env::temp_dir().join(format!("glyd-{case}-refs-{}-{:?}", std::process::id(), std::thread::current().id()));
        make(&dir).unwrap();
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/logits/{case}.json.gz"))).unwrap();
        let desc = ref_drive_with(&dir, &fx, None, None, edit).unwrap();
        let take: Choices = desc.routed.iter().map(|l| l.iter().map(|r| r.ids.clone()).collect()).collect();
        let rows = hand_rows(&fx, &take, &|t| hand(&dir, t));
        let _ = std::fs::remove_dir_all(&dir);
        let own = Fixture { rows: desc.rows.iter().map(|r| Row::from_logits(r).unwrap()).collect(), ..fx.clone() };
        let v = compare(&own, bound, &rows);
        println!(
            "{case}: the description's reference against the hand-written one on its choices: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; rows {}",
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1,
            v.max_dlogit,
            own.rows.iter().zip(&rows).map(|(w, g)| format!("{:.1e}", kl_of(w, g))).collect::<Vec<_>>().join(" ")
        );
        v
    }

    /// The noise floor of Kimi-K3's two cases against fp32: the CPU reference of the layer kinds with the rounding points its description names as the
    /// release's (KimiRMSNorm's `Twice` at every norm) against itself with every one of them in fp32 (`ModelDesc::f32_arithmetic`), on the same choices,
    /// as `glm_noise_floor` measures GLM-5.3-Flash's: at most a tenth of the kind's bound (KL mean 1e-5, max 2.5e-5, every best token with a lead), on
    /// each case's draw and three others of its shape (`kimi_ref::random_seeded`), so that the draw is well conditioned and not a lucky one. Kimi's
    /// description rounds every norm and scales no embedding, so the floor test's `stored` moves nothing; this is its draws' floor (why they are drawn
    /// as they are: `kimi_ref::random_with`). Minutes: cargo test --profile ci -p glyd-engine --lib -- --ignored noise_floor_against_fp32.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn noise_floor_against_fp32() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let mut wrong = Vec::new();
        type Draw = fn(&Path, u64) -> Result<()>;
        let draws: [(&str, Draw); 3] = [
            ("kimi", |d, s| crate::kimi_ref::random_seeded(d, false, s)),
            ("kimi-dsa", |d, s| crate::kimi_ref::random_seeded(d, true, s)),
            ("kimi-k31", crate::kimi_ref::random_k31_seeded),
        ];
        for (id, draw) in draws {
            let fx = Fixture::read(&fixtures.join(format!("{id}.json.gz"))).unwrap();
            for k in 0..4u64 {
                let dir = std::env::temp_dir().join(format!("glyd-fp32floor-{id}-{k}-{}", std::process::id()));
                draw(&dir, crate::kimi_ref::RANDOM_SEED ^ (k << 32)).unwrap();
                let v = noise_floor_with(&dir, &fx, true, &TENTH, |d| d.desc.f32_arithmetic()).unwrap_or_else(|e| panic!("{id}: {}", e.msg));
                let _ = std::fs::remove_dir_all(&dir);
                println!(
                    "{} {id:9} seed {k}{}: the noise floor against fp32 KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}",
                    if v.ok { "PASS" } else { "FAIL" },
                    if k == 0 { " (the case's draw)" } else { "" },
                    v.mean_kl,
                    v.max_kl,
                    v.top1.0,
                    v.top1.1,
                    v.max_dlogit
                );
                if !v.ok {
                    wrong.push(format!("{id} seed {k}"));
                }
            }
        }
        assert!(wrong.is_empty(), "past a tenth of the kind's bound: {wrong:?}");
    }

    /// DeepSeek-V4.1's noise floor against fp32, on the reference its case is held to (the layer kinds'): the reference with the rounding points its description
    /// names as the release's (each RMSNorm's output and the streams' collapse and update rounded once: model.py's `.to(dtype)`) against itself with every one in
    /// fp32 (`ModelDesc::f32_arithmetic`), the fp32 run on the rounded run's experts and indexer picks: at most a tenth of the kind's bound (KL mean 1e-5, max
    /// 2.5e-5, every best token with a lead), on the case's draw and three others of its shape (`deepseek_v41_draw`), so that the draw is well conditioned and not
    /// a lucky one. Minutes: cargo test --profile ci -p glyd-engine --lib -- --ignored deepseek_v41_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn deepseek_v41_noise_floor() {
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/deepseek-v41.json.gz")).unwrap();
        let mut wrong = Vec::new();
        for k in 0..4u64 {
            let dir = std::env::temp_dir().join(format!("glyd-fp32floor-v41-{k}-{}", std::process::id()));
            deepseek_v41_draw(&dir, DEEPSEEK_V41_SEED ^ (k << 32)).unwrap();
            let v = noise_floor_with(&dir, &fx, true, &TENTH, |d| d.desc.f32_arithmetic()).unwrap_or_else(|e| panic!("{}", e.msg));
            let base = ref_drive(&dir, &fx, None, None).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let near = base.routed.iter().flatten().map(|r| r.gap).fold(f32::INFINITY, f32::min);
            let near_pick = base.picked.iter().flatten().map(|r| r.gap).fold(f32::INFINITY, f32::min);
            println!(
                "{} deepseek-v41 seed {k}{}: the noise floor against fp32 KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; the nearest router choice {near:.1e}, indexer {near_pick:.1e}",
                if v.ok { "PASS" } else { "FAIL" },
                if k == 0 { " (the case's draw)" } else { "" },
                v.mean_kl,
                v.max_kl,
                v.top1.0,
                v.top1.1,
                v.max_dlogit
            );
            if !v.ok {
                wrong.push(format!("seed {k}"));
            }
        }
        assert!(wrong.is_empty(), "past a tenth of the kind's bound: {wrong:?}");
    }

    /// DeepSeek-V4's noise floor on the reference its case is held to (src/dsv4_ref.rs): the reference with the release's bf16 rounding points against itself
    /// with every one of them in fp32 (`dsv4_ref::PLAIN`), on the same expert choices and indexer picks, without its simulated quantizations (the case's held
    /// part: at most a tenth of the kind's bound, as the other cases' floors) and with them (`dsv4_also`'s third part, printed there and not held: it is past the
    /// bound). On the Mac, 2026-11-25: without them KL mean 7.42e-6, max 1.06e-5 (three more draws, 7.0e-6 to 8.3e-6 and 9.3e-6 to 1.2e-5 at most), with them
    /// 7.75e-4 and 1.04e-3. A rounding before a quantizer moves a value near a grid point's edge to the next one (an E4M3 step is 6 to 12% of the value, FP4's
    /// more), and such values are a fixed share of every activation whatever its scale. The draw's experts were 1.8 times the other matrices' scale before
    /// (`dsv4_ref::random`): the floor without the quantizations was 1.11e-5 and 1.76e-5 (four draws 1.08e-5 to 1.26e-5, one max at 2.62e-5), past a tenth
    /// of the bound whatever the draw. A minute: cargo test --profile ci -p glyd-engine --lib -- --ignored deepseek_v4_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn deepseek_v4_noise_floor() {
        let dir = std::env::temp_dir().join(format!("glyd-dsv4floor-{}", std::process::id()));
        crate::dsv4_ref::random(&dir, None).unwrap();
        let fx = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits/deepseek-v4.json.gz")).unwrap();
        let floor = |sim: bool| -> Verdict {
            let base = dsv4_drive_with(&dir, &fx, None, None, sim).unwrap();
            let take: Choices = base.routed.iter().map(|l| l.iter().map(|r| r.ids.clone()).collect()).collect();
            let picks: Picks = base
                .picked
                .iter()
                .map(|l| {
                    l.iter()
                        .map(|r| PickRow { pos: 0, picks: r.picks.clone(), q: Vec::new(), w: Vec::new(), keys: Default::default(), inside: None, window: 0 })
                        .collect()
                })
                .collect();
            crate::dsv4_ref::PLAIN.with(|p| p.set(true));
            let plain = dsv4_drive_with(&dir, &fx, Some(&take), Some(&picks), sim);
            crate::dsv4_ref::PLAIN.with(|p| p.set(false));
            let plain = plain.unwrap();
            let own = Fixture { rows: base.rows.iter().map(|r| Row::from_logits(r).unwrap()).collect(), ..fx.clone() };
            let v = compare(&own, &TENTH, &plain.rows);
            let near = base.routed.iter().flatten().map(|r| r.gap).fold(f32::INFINITY, f32::min);
            let near_pick = base.picked.iter().flatten().map(|r| r.gap).fold(f32::INFINITY, f32::min);
            println!(
                "deepseek-v4: the noise floor of src/dsv4_ref.rs against fp32, {}: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; rows {}; the nearest router choice {near:.1e}, indexer {near_pick:.1e}",
                if sim { "its quantizations simulated" } else { "without its simulated quantizations" },
                v.mean_kl,
                v.max_kl,
                v.top1.0,
                v.top1.1,
                v.max_dlogit,
                own.rows.iter().zip(&plain.rows).map(|(w, g)| format!("{:.1e}", kl_of(w, g))).collect::<Vec<_>>().join(" ")
            );
            v
        };
        let (with, without) = (floor(true), floor(false));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(without.ok, "without the simulation, past a tenth of the kind's bound: {:?}", without.notes);
        assert!(with.mean_kl > 1e-4, "with the simulation, within the kind's bound: `dsv4_also` is to hold it then ({:.2e})", with.mean_kl);
    }

    /// Each Gemma 4 random case is well conditioned for the kind's bound, and its fixture is what the CPU reference makes. For each case: its attention
    /// scores' scale (each layer's queries against the prompt's keys, before the rope), and the CPU reference against itself with storage roundings the
    /// engine makes and the reference does not (each norm's output and the embedding's scale bf16), within the kind's bound; the draw the plain case
    /// had before (the q and k norms' weights in [0.5, 1.5], the embedding in [-1, 1]) is past it. Then the reference against the case's fixture, at its
    /// bound. A minute on an optimized build: cargo test --profile ci -p glyd-engine --lib -- --ignored gemma4_reference_and_its_draws.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn gemma4_reference_and_its_draws() {
        use crate::runtime::describe::Described;
        use crate::runtime::kinds::{Body, Mixer};
        use crate::runtime::reference::{dot, norm::norm};
        let kind = Bound::Kl { mean: 1e-4, max: 2.5e-4, top1: 0.85 };
        let (prompt, decode, long) = standard_tokens(4096);
        let rows_of = |dir: &Path, edit: fn(&mut Described)| drive(described_cpu_with(dir, edit).unwrap().as_mut(), &prompt, &decode, &long).unwrap();
        let as_fx = |rows: &[Vec<f32>]| Fixture {
            rows: rows.iter().map(|r| Row::from_logits(r).unwrap()).collect(),
            prompt: prompt.clone(),
            decode: decode.clone(),
            long: long.clone(),
            ..fixture(vec![vec![0.0; 2]])
        };
        // (each attention layer's scores over the prompt, before the rope: their RMS and the largest)
        let scores = |dir: &Path| -> String {
            let mut m = ref_model(dir).unwrap();
            m.record = Some(Vec::new());
            m.forward(&prompt, 0).unwrap();
            let rec = m.record.take().unwrap();
            let d = m.desc.hidden;
            let x0: Vec<f32> = prompt.iter().flat_map(|&t| m.embed_row(t as usize).into_iter().map(|x| x * m.desc.embed.scale).collect::<Vec<_>>()).collect();
            let (mut out, mut keys) = (Vec::new(), BTreeMap::new());
            for l in 0..rec.len() {
                let la = &m.layers[2 * l];
                let Body::Mixer(Mixer::Attention(a)) = &la.block.body else { continue };
                let (x, hd) = (if l == 0 { &x0 } else { &rec[l - 1] }, a.head_dim);
                let heads = |role: &str, w: &str, n: &Option<crate::runtime::kinds::Norm>, xt: &[f32]| -> Vec<f32> {
                    la.p.prod(role, &la.norm_in(xt)).unwrap().chunks(hd).flat_map(|c| norm(n.as_ref().unwrap(), c, la.p.opt(w), None)).collect()
                };
                let qs: Vec<Vec<f32>> = x.chunks(d).map(|xt| heads("q", "q_norm", &a.q_norm, xt)).collect();
                // (a layer that shares an earlier one's keys: that layer's)
                if a.kv_from.is_none() {
                    keys.insert(2 * l, x.chunks(d).map(|xt| heads("k", "k_norm", &a.k_norm, xt)).collect::<Vec<_>>());
                }
                let ks = &keys[&a.kv_from.unwrap_or(2 * l)];
                let (mut s2, mut n, mut big) = (0f64, 0usize, 0f32);
                for i in 0..qs.len() {
                    for k in &ks[..=i] {
                        for h in 0..a.heads {
                            let s = dot(&qs[i][h * hd..][..hd], &k[h / (a.heads / a.kv_heads) * hd..][..hd]);
                            (s2, n, big) = (s2 + (s as f64).powi(2), n + 1, big.max(s.abs()));
                        }
                    }
                }
                out.push(format!("layer {l} (heads of {hd}) RMS {:.2}, largest {:.1}", (s2 / n as f64).sqrt(), big));
            }
            out.join("; ")
        };
        let conditioned = |what: &str, dir: &Path| -> Verdict {
            let v = compare(&as_fx(&rows_of(dir, |_| {})), &kind, &rows_of(dir, stored));
            println!("{what}: the scores {}", scores(dir));
            println!(
                "{what}: the reference against itself with the storage roundings: KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}",
                v.mean_kl, v.max_kl, v.top1.0, v.top1.1, v.max_dlogit
            );
            v
        };
        let tmp = |tag: &str| std::env::temp_dir().join(format!("glyd-g4draw-{tag}-{}", std::process::id()));
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        for (case, make) in [("gemma4", gemma4_random as fn(&Path) -> Result<()>), ("gemma4-kv", gemma4_kv_random)] {
            let dir = tmp(case);
            make(&dir).unwrap();
            let v = conditioned(case, &dir);
            let fx = Fixture::read(&fixtures.join(format!("{case}.json.gz"))).unwrap();
            let r = compare(&fx, &fx.bounds[0].bound, &drive(described_cpu(&dir).unwrap().as_mut(), &fx.prompt, &fx.decode, &fx.long).unwrap());
            std::fs::remove_dir_all(&dir).ok();
            println!("{case}: the reference against {case}.json.gz: bits-equal {}/{}, KL mean {:.2e} max {:.2e}", r.identical, r.rows, r.mean_kl, r.max_kl);
            assert!(v.ok, "{case}: {:?}", v.notes);
            assert!(r.ok && fx.gpu.is_none(), "{case}: {:?}", r.notes);
        }
        let dir = tmp("before");
        gemma4_drawn(&dir, GEMMA4_RANDOM_CONFIG, 0x2026_1120_0000_0004, (0.5, 1.5), Some(1.0), (0.5, 1.5)).unwrap();
        let v = conditioned("gemma4 drawn as before", &dir);
        std::fs::remove_dir_all(&dir).ok();
        assert!(!v.ok, "the earlier draw is within the bound");
    }

    /// GLM-5.3-Flash's random case on its CPU reference with the residual rounded to bf16 before each block (the executor holds its streams bf16),
    /// against the reference as it is: how far that rounding alone moves the case's logits, for the case's model and five of other seeds, the
    /// indexer as drawn and keeping every key; each row with the nearest choice (an indexer's picks, a router's experts) of the tokens it ran.
    /// Minutes on an unoptimized build: cargo test -- --ignored glm_reference_with. What it showed (2026-11-25): KL mean 5.3e-3 (max 2.6e-2) for
    /// the case's model and 4.1e-4 to 7.0e-3 for the others; with every key kept 1.2e-5 for two seeds and 2.1e-4 to 7.0e-3 for four, whose rows
    /// moved where a router's choice at or before them was within 2e-3 of another. Rounding alone takes such choices the other way, so the case's
    /// engine is held to this reference on the engine's own choices, not on the reference's.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn glm_reference_with_its_residual_rounded() {
        use crate::runtime::kinds::{Body, Mixer};
        use crate::runtime::reference::{bf16, model::checkpoint_tensor, model::RefModel};
        fn step(m: &mut RefModel, pos: &mut u32, t: u32, round: bool, near: &mut f32) -> Vec<f32> {
            let l = m.forward_seen(&[t], *pos, &mut |x| x.iter_mut().filter(|_| round).for_each(|v| *v = bf16(*v))).unwrap().pop().unwrap();
            *pos += 1;
            *near = m.layers.iter().fold(*near, |a, l| a.min(l.margin));
            l
        }
        let (prompt, decode, long) = standard_tokens(2048);
        for k in 0..6u64 {
            let dir = std::env::temp_dir().join(format!("glyd-glmref-{k}-{}", std::process::id()));
            crate::glm::random_seeded(&dir, false, None, crate::glm::RANDOM_SEED ^ (k << 32)).unwrap();
            let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            for every in [false, true] {
                let mut d = crate::runtime::describe::describe(&cfg).unwrap();
                for b in d.desc.blocks.iter_mut() {
                    if let (true, Body::Mixer(Mixer::Mla(m))) = (every, &mut b.body) {
                        m.indexer.iter_mut().for_each(|ix| ix.top_k = 1 << 20);
                    }
                }
                // (as `drive`: the prompt, each decode token, then from a fresh model the long prompt; each pass's last logits and its nearest choice)
                let run = |round: bool| -> Vec<(Vec<f32>, f32)> {
                    let load = || RefModel::load(&d, &|n: &str| checkpoint_tensor(&ck, n)).unwrap();
                    let (mut m, mut pos, mut near, mut out) = (load(), 0u32, f32::INFINITY, Vec::new());
                    let mut last = Vec::new();
                    for &t in &prompt {
                        last = step(&mut m, &mut pos, t, round, &mut near);
                    }
                    out.push((last, std::mem::replace(&mut near, f32::INFINITY)));
                    for &t in &decode {
                        let l = step(&mut m, &mut pos, t, round, &mut near);
                        out.push((l, std::mem::replace(&mut near, f32::INFINITY)));
                    }
                    (m, pos) = (load(), 0);
                    let mut last = Vec::new();
                    for &t in &long {
                        last = step(&mut m, &mut pos, t, round, &mut near);
                    }
                    out.push((last, near));
                    out
                };
                let (a, b) = (run(false), run(true));
                let kls: Vec<f64> = a.iter().zip(&b).map(|((w, _), (g, _))| kl_of(&Row::from_logits(w).unwrap(), g)).collect();
                let best = |r: &[f32]| (0..r.len()).max_by(|&i, &j| r[i].total_cmp(&r[j])).unwrap();
                let same = a.iter().zip(&b).filter(|((w, _), (g, _))| best(w) == best(g)).count();
                let rows: Vec<String> = kls.iter().zip(&a).map(|(k, (_, n))| format!("{k:.1e}[{n:.0e}]")).collect();
                println!(
                    "glm seed {k}, the indexer {}: KL mean {:.2e} max {:.2e}, best token the same at {same}/{}; rows KL[nearest choice]: {}",
                    if every { "keeping every key" } else { "as drawn" },
                    kls.iter().sum::<f64>() / kls.len() as f64,
                    kls.iter().cloned().fold(0f64, f64::max),
                    a.len(),
                    rows.join(" ")
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// GLM-5.3-Flash's noise floor: the CPU reference against itself with the rounding points the release's bf16 modeling has and the engine keeps
    /// (the description's: the streams' `Twice`, the RMS norms' `Twice`) and with every one of them in fp32 (`ModelDesc::f32_arithmetic`), on the same
    /// choices (the rounded run's experts and picks taken by the other), for the case's model and five of other seeds. Each must be at most a tenth of the
    /// lossless bound (KL mean 1e-5 against 1e-4): the draw is calibrated by the reference alone, never by an engine's output, so the bound stays a fixed
    /// test of an engine and a fault must move the logits well past the rounding noise to pass (`glm::random`). Seconds on an optimized build: cargo test
    /// --profile ci -- --ignored glm_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn glm_noise_floor() {
        let mut worst = 0f64;
        for k in 0..6u64 {
            let dir = std::env::temp_dir().join(format!("glyd-glmfloor-{k}-{}", std::process::id()));
            crate::glm::random_seeded(&dir, false, None, crate::glm::RANDOM_SEED ^ (k << 32)).unwrap();
            worst = worst.max(rounded_against_f32(&dir, &format!("glm seed {k}")));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(worst <= 1e-5, "a noise floor of KL {worst:.2e}, past a tenth of the bound");
    }

    /// GLM-5.3's layout (the glm-dsa and glm-dsa-f8 cases): its noise floor as `glm_noise_floor` measures GLM-5.3-Flash's (the rounding points its description
    /// gives, the RMS norms' `Twice`, against every one in fp32, on the same experts and picks), on the case's model and two of other seeds, in bf16 and in
    /// FP8 as released, each at most a tenth of the lossless bound. cargo test --profile ci -- --ignored glm_dsa_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn glm_dsa_noise_floor() {
        let mut worst = 0f64;
        // (and the same draws in FP8 as released, the glm-dsa-f8 case's)
        for (k, fp8) in (0..3u64).flat_map(|k| [(k, false), (k, true)]) {
            let dir = std::env::temp_dir().join(format!("glyd-glmdsafloor-{k}-{fp8}-{}", std::process::id()));
            glm_dsa_draw(&dir, GLM_DSA_SEED ^ (k << 32), fp8, false).unwrap();
            worst = worst.max(rounded_against_f32(&dir, &format!("glm-dsa{} seed {k}", if fp8 { "-f8" } else { "" })));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(worst <= 1e-5, "a noise floor of KL {worst:.2e}, past a tenth of the bound");
    }

    /// Ling's layout (the ling case): its noise floor as `glm_dsa_noise_floor` measures GLM-5.3's (the rounding points its description gives, the RMS
    /// norms' `Twice`, against every one in fp32, on the same experts), on the case's model and two of other seeds, each at most a tenth of the lossless
    /// bound. Its description rounds every norm, so `every_case_held_to_a_reference_is_well_conditioned`'s floor of it is 0 and says nothing of its draw:
    /// this one does. cargo test --profile ci -- --ignored ling_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn ling_noise_floor() {
        let mut worst = 0f64;
        for k in 0..3u64 {
            let dir = std::env::temp_dir().join(format!("glyd-lingfloor-{k}-{}", std::process::id()));
            ling_draw(&dir, LING_SEED ^ (k << 32)).unwrap();
            worst = worst.max(rounded_against_f32(&dir, &format!("ling seed {k}")));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(worst <= 1e-5, "a noise floor of KL {worst:.2e}, past a tenth of the bound");
    }

    /// Mistral Large's layout (the mistral case): its noise floor as `ling_noise_floor` measures Ling's (the rounding points its description gives, the
    /// RMS norms' and the capped head's `Twice`, against every one in fp32, on the same experts and picks), on the case's model and two of other seeds, each
    /// at most a tenth of the lossless bound. cargo test --profile ci -- --ignored mistral_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn mistral_noise_floor() {
        let mut worst = 0f64;
        for k in 0..3u64 {
            let dir = std::env::temp_dir().join(format!("glyd-mistralfloor-{k}-{}", std::process::id()));
            mistral_draw(&dir, MISTRAL_SEED ^ (k << 32)).unwrap();
            worst = worst.max(rounded_against_f32(&dir, &format!("mistral seed {k}")));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(worst <= 1e-5, "a noise floor of KL {worst:.2e}, past a tenth of the bound");
    }

    /// LongCat-Flash's layout (the longcat case): its noise floor as `ling_noise_floor` measures Ling's (the rounding points its description gives, the
    /// RMS norms' `Twice`, against every one in fp32, on the same experts, the identity ones among them), on the case's model and two of other seeds,
    /// each at most a tenth of the lossless bound. Its description rounds every norm, so `every_case_held_to_a_reference_is_well_conditioned`'s floor of
    /// it is 0 and says nothing of its draw: this one does. cargo test --profile ci -- --ignored longcat_noise_floor.
    #[cfg(feature = "dev")]
    #[test]
    #[ignore]
    fn longcat_noise_floor() {
        let mut worst = 0f64;
        for k in 0..3u64 {
            let dir = std::env::temp_dir().join(format!("glyd-longcatfloor-{k}-{}", std::process::id()));
            longcat_draw(&dir, LONGCAT_SEED ^ (k << 32)).unwrap();
            worst = worst.max(rounded_against_f32(&dir, &format!("longcat seed {k}")));
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(worst <= 1e-5, "a noise floor of KL {worst:.2e}, past a tenth of the bound");
    }

    /// The CPU reference of the model in `dir` with its description's rounding points against itself with every one in fp32 (`ModelDesc::f32_arithmetic`),
    /// the f32 run taking the rounded run's experts and indexer picks, on the standard tokens (each sequence a token at a time from a fresh model): the KL
    /// mean over the rows, printed with its max (as `what`).
    #[cfg(feature = "dev")]
    fn rounded_against_f32(dir: &Path, what: &str) -> f64 {
        use crate::runtime::kinds::{Body, Ffn, Mixer};
        use crate::runtime::reference::{mla::LatentCache, model::checkpoint_tensor, model::RefModel, SeqState};
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let (prompt, decode, long) = standard_tokens(crate::runtime::describe::describe(&cfg).unwrap().desc.vocab);
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
        // (each sequence a token at a time from a fresh model: its rows, and every block's choices in the order taken)
        let run = |rounded: bool, take: Option<&Vec<Vec<Vec<usize>>>>| -> (Vec<Vec<f32>>, Vec<Vec<Vec<usize>>>) {
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            if !rounded {
                d.desc.f32_arithmetic();
            }
            let (mut rows, mut chose) = (Vec::new(), Vec::new());
            for (i, seq) in [[prompt.clone(), decode.clone()].concat(), long.clone()].iter().enumerate() {
                let mut m = RefModel::load(&d, &|n: &str| checkpoint_tensor(&ck, n)).unwrap();
                let at = chose.first().map_or(0, |c: &Vec<Vec<usize>>| c.len());
                chose.resize_with(m.layers.len(), Vec::new);
                for (b, l) in m.layers.iter_mut().enumerate() {
                    let given: std::collections::VecDeque<Vec<usize>> = take.map(|t| t[b][at..at + seq.len()].iter().cloned().collect()).unwrap_or_default();
                    match &l.block.body {
                        Body::Ffn(Ffn::Moe(_)) => (l.take, l.routed) = (given, Some(Vec::new())),
                        Body::Mixer(Mixer::Mla(_)) => {
                            l.seqs.insert(0, SeqState::Mla(LatentCache { take: given, picked: Some(Vec::new()), ..Default::default() }));
                        }
                        _ => {}
                    }
                }
                for (t, &tok) in seq.iter().enumerate() {
                    let r = m.forward(&[tok], t as u32).unwrap().pop().unwrap();
                    if (i == 0 && t + 1 >= prompt.len()) || (i == 1 && t + 1 == seq.len()) {
                        rows.push(r);
                    }
                }
                for (b, l) in m.layers.iter_mut().enumerate() {
                    let got: Vec<Vec<usize>> = match (&l.block.body, l.seqs.get_mut(&0)) {
                        (Body::Ffn(Ffn::Moe(_)), _) => l.routed.take().unwrap_or_default().into_iter().map(|r| r.ids).collect(),
                        (_, Some(SeqState::Mla(c))) => c.picked.take().unwrap_or_default().into_iter().map(|p| p.picks).collect(),
                        _ => vec![Vec::new(); seq.len()],
                    };
                    // (a layer whose indexer is shared records no choice of its own: it takes the one before it, whatever is given)
                    chose[b].extend(if got.len() == seq.len() { got } else { vec![Vec::new(); seq.len()] });
                }
            }
            (rows, chose)
        };
        let (a, choices) = run(true, None);
        let (b, _) = run(false, Some(&choices));
        let kls: Vec<f64> = a.iter().zip(&b).map(|(w, g)| kl_of(&Row::from_logits(w).unwrap(), g)).collect();
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let rms = (a.iter().flatten().map(|&x| (x as f64).powi(2)).sum::<f64>() / a.iter().map(Vec::len).sum::<usize>() as f64).sqrt();
        println!(
            "{what}: the noise floor KL mean {mean:.2e} max {:.2e} over {} rows (the logits' RMS {rms:.2})",
            kls.iter().cloned().fold(0f64, f64::max),
            kls.len()
        );
        mean
    }

    /// The reference taking an engine's picks (`ref_drive` with `Picks`) on the glm case's model: its own picks taken give its own rows bit for bit;
    /// another choice of one query is attended to (the record keeps the indexer's own) and moves the rows from that token's on; picks of another
    /// count of layers are refused.
    #[cfg(feature = "dev")]
    #[test]
    fn the_reference_takes_an_engines_picks() {
        let dir = std::env::temp_dir().join(format!("glyd-glmpicks-{}", std::process::id()));
        crate::glm::random(&dir, false, None).unwrap();
        let (prompt, decode, long) = standard_tokens(2048);
        let fx = Fixture {
            case: "glm".into(),
            family: String::new(),
            model: String::new(),
            provenance: BTreeMap::new(),
            gpu: None,
            bounds: Vec::new(),
            prompt,
            decode,
            long,
            rows: Vec::new(),
        };
        let own = ref_drive(&dir, &fx, None, None).unwrap();
        let as_engine = |f: &dyn Fn(usize, usize, &crate::runtime::reference::mla::Picked) -> Vec<usize>| -> Picks {
            own.picked
                .iter()
                .enumerate()
                .map(|(l, v)| {
                    v.iter()
                        .enumerate()
                        .map(|(t, r)| PickRow { pos: 0, picks: f(l, t, r), q: Vec::new(), w: Vec::new(), keys: Default::default(), inside: None, window: 0 })
                        .collect()
                })
                .collect()
        };
        assert_eq!(own.indexers.len(), 2);
        let same = ref_drive(&dir, &fx, None, Some(&as_engine(&|_, _, r| r.own.clone()))).unwrap();
        assert_eq!(same.rows, own.rows, "its own picks taken");
        // (the first query of the prompt that chose: its weakest pool kept swapped for the best left out)
        let (l, t) = (0..2).flat_map(|l| (0..24).map(move |t| (l, t))).find(|&(l, t)| !own.picked[l][t].score.is_empty()).unwrap();
        let r = &own.picked[l][t];
        let (b, sc) = (r.block, &r.score);
        let mut kept: Vec<usize> = (0..sc.len()).filter(|&j| r.own.contains(&(j * b))).collect();
        let low = *kept.iter().min_by(|&&x, &&y| sc[x].total_cmp(&sc[y])).unwrap();
        let best = (0..sc.len()).filter(|j| !kept.contains(j)).max_by(|&x, &y| sc[x].total_cmp(&sc[y])).unwrap();
        kept.retain(|&j| j != low);
        kept.push(best);
        kept.sort_unstable();
        let mut other: Vec<usize> = kept.iter().flat_map(|&j| j * b..j * b + b).collect();
        other.extend(r.own.iter().copied().filter(|&e| e >= sc.len() * b));
        let moved = ref_drive(&dir, &fx, None, Some(&as_engine(&|ll, tt, x| if (ll, tt) == (l, t) { other.clone() } else { x.own.clone() }))).unwrap();
        assert_eq!((&moved.picked[l][t].picks, &moved.picked[l][t].own), (&other, &r.own));
        assert_ne!(moved.rows[0], own.rows[0], "the prompt's row after another choice");
        assert_eq!(moved.rows[14 - 1], own.rows[14 - 1], "the long prompt, from a reset, its own");
        assert!(ref_drive(&dir, &fx, None, Some(&Vec::new())).is_err(), "picks of no layer");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An engine's picks apart from the reference's own, each judged by the reference's indexer on the engine's own inputs: a choice that is the
    /// reference's there has margin 0 (whatever the reference's own inputs gave), a near tie there its small margin, a choice no score there explains
    /// a margin past `NEAR`; the margin on the reference's own inputs is kept beside it.
    #[test]
    fn picks_apart_are_judged_on_the_engines_inputs() {
        use crate::runtime::kinds::{IndexForm, Indexer};
        use crate::runtime::reference::mla::{choose, Picked};
        let ix = Indexer {
            heads: 2,
            head_dim: 4,
            top_k: 2,
            block: 1,
            shared: false,
            form: IndexForm::LAYER_KEYS,
            rope: 0,
            q_in: None,
            pos_scale: false,
            rope_tail: false,
            key_eps_other: None,
            rope_style: None,
        };
        // (a key a token, scores rising with its first channel: tokens 3 and 4 the best two of 0..=4, token 2 near token 3 where `near`)
        let row = |near: bool, picks: Vec<usize>| {
            let s = [0.1f32, 0.2, if near { 0.6999 } else { 0.3 }, 0.7, 0.9];
            let keys: Vec<Vec<f32>> = s.iter().map(|&x| vec![x, 0.0, 0.0, 0.0]).collect();
            PickRow { pos: 4, picks, q: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], w: vec![1.0, 1.0], keys: std::rc::Rc::new(keys), inside: None, window: 0 }
        };
        let seen: Vec<usize> = (0..5).collect();
        let own = |keys: &[Vec<f32>]| choose(&ix, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &[1.0, 1.0], keys, &seen);
        // (the reference's own inputs: token 2 well below token 3; its own choice 3 and 4)
        let refk: Vec<Vec<f32>> = [0.1f32, 0.2, 0.3, 0.7, 0.9].iter().map(|&x| vec![x, 0.0, 0.0, 0.0]).collect();
        let r: Picked = own(&refk);
        assert_eq!(r.own, vec![3, 4]);
        let cases = [(row(true, vec![3, 4]), None), (row(true, vec![2, 4]), Some(false)), (row(false, vec![2, 4]), Some(true))];
        for (e, far) in cases {
            let taken = Picked { picks: e.picks.clone(), ..r.clone() };
            let got = picks_apart(&[vec![taken]], &vec![vec![e]], std::slice::from_ref(&ix));
            match far {
                None => assert!(got.is_empty(), "the reference's own choice"),
                Some(far) => {
                    assert_eq!((got.len(), got[0].reference.clone(), got[0].engine.clone()), (1, vec![3], vec![2]));
                    assert!(got[0].own_margin > 0.3, "{}", got[0].own_margin);
                    assert_eq!(got[0].margin >= crate::dynamic::kindcheck::NEAR, far, "{}", got[0].margin);
                }
            }
        }
    }

    /// The CPU's candidates usercheck holds the step's to: the largest first, equal logits by the smaller token, as a draw's candidates are ordered (`sampler::emu::top`).
    #[test]
    fn host_top_orders_by_logit_then_token() {
        let row = [0.5f32, 2.0, -1.0, 2.0, 7.0, f32::NEG_INFINITY, 0.5, 2.0];
        assert_eq!(host_top(&row, 5), vec![(4, 7.0), (1, 2.0), (3, 2.0), (7, 2.0), (0, 0.5)]);
        assert_eq!(host_top(&row, 64).len(), row.len());
        assert_eq!(host_top(&row, 64).last(), Some(&(5, f32::NEG_INFINITY)));
    }

    /// A step that refuses a chunk past its `chunk` tokens or not at the slot's place, as the executor's does, and makes its candidates from its rows' logits.
    struct ChunkedStep {
        chunk: usize,
        held: Vec<usize>,
        rows: usize,
    }

    impl crate::sched::ModelStep for ChunkedStep {
        fn window(&self) -> usize {
            1024
        }
        fn chunk(&self) -> usize {
            self.chunk
        }
        fn pages(&self) -> usize {
            0
        }
        fn slots(&self) -> Option<usize> {
            Some(self.held.len())
        }
        fn eos(&self) -> Vec<i64> {
            Vec::new()
        }
        fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<crate::sched::Sample>> {
            let s = pages[0] as usize;
            if tokens.len() > self.chunk || start != self.held[s] {
                return err(format!("a chunk of {} tokens after {start}, where a chunk holds {} and the slot {}", tokens.len(), self.chunk, self.held[s]));
            }
            self.held[s] += tokens.len();
            self.rows = 1;
            Ok(last.then_some(crate::sched::Sample { token: 7, logit: 0.0, logprob: None }))
        }
        fn decode(&mut self, rows: &[crate::sched::Row]) -> Result<Vec<crate::sched::Sample>> {
            self.rows = rows.len();
            Ok(rows.iter().map(|_| crate::sched::Sample { token: 7, logit: 0.0, logprob: None }).collect())
        }
        fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
            Ok(logits(128, row as u32))
        }
        fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
            (row < self.rows).then(|| host_top(&logits(128, row as u32), crate::kern::TOPK))
        }
        fn release(&mut self, pages: &[i32]) -> Result<()> {
            pages.iter().for_each(|&p| self.held[p as usize] = 0);
            Ok(())
        }
    }

    /// usercheck's candidates' check runs each prompt in the step's chunks (a 92-token prompt where a chunk holds 64 was one pass, which the executor refuses).
    #[test]
    fn the_candidates_check_runs_prompts_in_chunks() {
        let mut step = ChunkedStep { chunk: 64, held: vec![0; 4], rows: 0 };
        let prompts: Vec<Vec<u32>> = [5usize, 64, 92, 200].iter().map(|&n| (0..n as u32).collect()).collect();
        assert_eq!(cands_check(&mut step, &prompts).unwrap(), (8, 0));
        assert!(step.held.iter().all(|&h| h == 0), "the slots given back");
    }

    fn logits(n: usize, seed: u32) -> Vec<f32> {
        (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 4000) as f32 / 250.0 - 8.0).collect()
    }

    fn fixture(rows: Vec<Vec<f32>>) -> Fixture {
        Fixture {
            case: "t".into(),
            family: "t".into(),
            model: "t".into(),
            provenance: BTreeMap::new(),
            gpu: None,
            bounds: vec![LevelBound { level: "penguin".into(), bound: Bound::Bits }],
            prompt: vec![1, 2],
            decode: vec![3; rows.len() - 1],
            long: vec![],
            rows: rows.iter().map(|r| Row::from_logits(r).unwrap()).collect(),
        }
    }

    /// logitscheck counts apart what a reference held and what a pin held. A case with pins alone is said to be pinned only; one with nothing compared is a failure
    /// where its fixtures are all another GPU generation's bits, and is named where its engine is not built: none of the three reads as a case within its bounds.
    #[test]
    fn a_case_no_reference_held_is_said_and_one_with_nothing_compared_fails() {
        let fx = |gpu: Option<&str>| Fixture { gpu: gpu.map(str::to_string), ..fixture(vec![logits(100, 1), logits(100, 2)]) };
        assert_eq!((fx(None).held(), fx(Some("sm89")).held()), (Held::Reference, Held::Pin));
        assert_eq!((Held::Reference.passed(), Held::Pin.passed()), ("PASS", "PIN "));
        let mut t = Tally::default();
        // a case a reference held, with a pin beside it: nothing to say
        for h in [Held::Reference, Held::Reference, Held::Pin] {
            t.add(h);
        }
        assert!(t.case("qwen35", 2, 1, false, &[]).is_none());
        // a case with pins alone
        t.add(Held::Pin);
        let line = t.case("gemma4", 0, 1, false, &[]).unwrap();
        assert!(line.starts_with("PIN  gemma4") && line.contains("pinned only") && !line.contains("within"), "{line}");
        // a case whose fixtures are another kernel set's bits, one whose engine is not built, one with no fixture at this level
        let line = t.case("glm", 0, 0, false, &["sm89-geforce-80sm".to_string()]).unwrap();
        assert!(line.starts_with("FAIL glm") && line.contains("nothing compared") && line.contains("sm89-geforce-80sm, another kernel set"), "{line}");
        assert!(t.case("a-later-family", 0, 0, true, &[]).is_none() && t.case("dense", 0, 0, false, &[]).is_none());
        assert_eq!(t.failed(), vec!["glm: nothing compared (its fixtures are the bits of sm89-geforce-80sm)".to_string()]);
        assert_eq!(
            t.summary(),
            "2 held to a reference, 2 pinned, 2 not held; pinned only (no reference): gemma4; not held: glm; not held, no engine yet: a-later-family"
        );
        // (a case a reference held whose pins are all another kernel set's: named, not counted as held or failed)
        t.unpinned.push("dense".into());
        assert!(t.summary().ends_with("; held to a reference, no pin of this kernel set: dense"), "{}", t.summary());
        assert_eq!(Tally::default().summary(), "0 held to a reference, 0 pinned, 0 not held");
    }

    #[test]
    fn a_row_is_its_largest_and_a_tie_is_the_smaller_token() {
        let r = Row::from_logits(&[1.0, 5.0, 5.0, 2.0]).unwrap();
        assert_eq!(r.ids, vec![1, 2, 3, 0]);
        assert!(Row::from_logits(&[1.0, f32::NAN]).is_err());
    }

    #[test]
    fn a_fixture_reads_back_the_same_bits_through_its_file() {
        let rows = vec![logits(5000, 1), logits(5000, 2)];
        let fx = fixture(rows.clone());
        let path = std::env::temp_dir().join(format!("glyd-logits-test-{}.json.gz", std::process::id()));
        fx.write(&path).unwrap();
        let back = Fixture::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        for (x, y) in back.rows.iter().zip(&fx.rows) {
            assert_eq!((&x.ids, &x.logits, x.hash), (&y.ids, &y.logits, y.hash));
            assert!((x.lse - y.lse).abs() < 1e-9);
        }
        assert!(compare(&back, &Bound::Bits, &rows).ok);
    }

    /// A pin is found by its kernel set (`fold::kernel_set`, `pin_key`): every pin of tests/logits is the file `fixture_name` gives its case, `gpu` and level, and
    /// the Hummingbird digests of tests/packs are `packcheck::hb_digest`'s. The two sm89 cards of the M2 gate have their own: the RTX 4080 SUPER's (the CI runner's,
    /// its first 13 rows the ones recorded on 2026-11-20 under the name sm89, the long prompt's row recorded again on 2026-11-26 after the attention kind's prompt
    /// kernels: the first and last hashes below; its qwen35 pin and Hummingbird digest recorded on 2026-11-26) and the L4's; the A10's as recorded on 2026-11-25.
    /// Both cards' pins of nemotron-h at kestrel recorded again on 2026-12-24, when the products of a few rows became the engine's own by shape (src/skinny.rs).
    /// The RTX 4080 SUPER's qwen35 pin recorded again on 2026-12-05 on that case's new draw (`QWEN35_HEAD`); the L4's pin of the case was of the draw
    /// before it and is gone until an L4 records the new one (`logitsrecord qwen35 --from engine --bound bits --out tests/logits` there): an L4 holds
    /// qwen35 to its reference alone till then.
    #[test]
    fn a_pin_is_found_by_its_kernel_set() {
        use crate::fold::kernel_set;
        let (rtx, l4, a10) =
            (kernel_set((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 80), kernel_set((8, 9), "NVIDIA L4", 58), kernel_set((8, 6), "NVIDIA A10", 72));
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let mut by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            let fx = Fixture::read(&p).unwrap();
            let Some(key) = &fx.gpu else { continue };
            assert_eq!(fx.bounds.len(), 1, "{}", p.display());
            let level = &fx.bounds[0].level;
            assert_eq!(p.file_name().unwrap().to_string_lossy(), fixture_name(&fx.case, Some(key), level));
            by_key.entry(key.clone()).or_default().push(format!("{}@{level}", fx.case));
            if *key == rtx {
                let want = match (fx.case.as_str(), level.as_str()) {
                    ("dense", "penguin") => ("c10bf3a7802bd57f", "26899fdc2b62608f"),
                    ("nemotron-h", "penguin") => ("6d103e0f42360970", "12d93c41a0347be4"),
                    ("nemotron-h", "kestrel") => ("13fa3fd340737af0", "85c7ba60847f1c90"),
                    ("qwen35", "penguin") => ("1dc07bb64d5a584a", "b3e49a58f57f4984"),
                    other => panic!("{other:?}: a pin of the RTX 4080 SUPER not named here"),
                };
                let hash = |r: &Row| format!("{:016x}", r.hash);
                assert_eq!((hash(&fx.rows[0]), hash(fx.rows.last().unwrap())), (want.0.to_string(), want.1.to_string()), "{}", p.display());
            }
        }
        for v in by_key.values_mut() {
            v.sort();
        }
        assert_eq!(by_key[&rtx], ["dense@penguin", "nemotron-h@kestrel", "nemotron-h@penguin", "qwen35@penguin"]);
        assert_eq!(by_key[&l4], ["dense@penguin", "nemotron-h@kestrel", "nemotron-h@penguin"]);
        assert_eq!(by_key[&a10], ["gemma4@penguin"]);
        assert_eq!(fixture_name("nemotron-h", Some(&l4), "kestrel"), "nemotron-h.sm89-l4-58sm.kestrel.json.gz");
        assert_eq!(fixture_name("qwen35", None, "penguin"), "qwen35.json.gz");
        for key in [&rtx, &l4, &a10] {
            let d = crate::packcheck::hb_digest(key);
            assert_eq!(Fixture::read(&d).unwrap().gpu.as_deref(), Some(key.as_str()), "{}", d.display());
        }
    }

    /// A row of logits the size of a release's (granite-4.2-3b's largest are 12 to 20), written as bf16 by an engine that makes no other difference, is
    /// past the kind's bound against itself: the bound was set on the random models' small logits. Its grid floor is the bf16 step's square over 24, about
    /// (1.6e-4 where the logits are 8 to 16, 6.5e-4 from 16 to 32), four times itself with every logit a power of two higher, and what `kl_of` gives of the rounded row; the
    /// bound `usercheck --ref` holds a lossless level to is `GRID_TIMES` of it there, which that row keeps and a fault of half a logit on a share of the
    /// row does not; and rows of small logits keep the kind's bound.
    #[test]
    fn a_lossless_levels_bound_is_in_grid_floors_where_the_logits_are_large() {
        use crate::runtime::reference::bf16;
        // (a row of 4,000 logits: 40 of them level within 3 of the largest, the rest 6 to 12 under it)
        let row = |top: f32, k: u64| -> Vec<f32> {
            let mut s = 0x2026_1206_0000_0000u64 + k;
            let mut next = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 40) as f32 / (1u64 << 24) as f32
            };
            (0..4000).map(|i| if i % 100 == 0 { top - 3.0 * next() } else { top - 6.0 - 6.0 * next() }).collect()
        };
        let (mut floors, mut rounded, mut wants) = (Vec::new(), Vec::new(), Vec::new());
        for (top, lo, hi) in [(15.5f32, 0.8e-4, 2.4e-4), (20.0, 3.5e-4, 1.0e-3)] {
            let rows: Vec<Vec<f32>> = (0..32).map(|k| row(top, k)).collect();
            let want: Vec<Row> = rows.iter().map(|r| Row::from_logits(r).unwrap()).collect();
            let got: Vec<Vec<f32>> = rows.iter().map(|r| r.iter().map(|&x| bf16(x)).collect()).collect();
            let (b, floor) = grid_bound(&KIND_BOUND, &want);
            assert!(floor > lo && floor < hi, "logits to {top}: a floor of {floor:.2e}");
            // (the floor is the rounded row's KL as the check takes it)
            let v = compare_rows(&want, &b, &got);
            assert!((v.mean_kl / floor - 1.0).abs() < 0.05, "{:.3e} against the floor {floor:.3e}", v.mean_kl);
            assert_eq!(b, Bound::Kl { mean: GRID_TIMES.0 * floor, max: GRID_TIMES.1 * floor, top1: 0.85 });
            // (the rounded row: past the kind's bound, within the floor's; rounded and every fourth logit a half up besides: past both)
            assert!(v.ok && !compare_rows(&want, &KIND_BOUND, &got).ok, "logits to {top}: KL mean {:.2e} max {:.2e}", v.mean_kl, v.max_kl);
            let far: Vec<Vec<f32>> = got.iter().map(|r| r.iter().enumerate().map(|(i, &x)| if i % 4 == 0 { x + 0.5 } else { x }).collect()).collect();
            let w = compare_rows(&want, &b, &far);
            assert!(!w.ok && w.mean_kl > b_mean(&b), "logits to {top}: a fault within the bound, KL mean {:.2e}", w.mean_kl);
            floors.push(floor);
            rounded.push(got);
            wants.push(want);
        }
        // (a row that is bf16 already has no floor; every logit 15.5 more, the same softmax where a bf16 is twice as far from the next: four times the floor)
        let exact: Vec<Row> = rounded[0].iter().map(|r| Row::from_logits(r).unwrap()).collect();
        assert_eq!(grid_bound(&KIND_BOUND, &exact), (KIND_BOUND, 0.0));
        let up: Vec<Row> = (0..32).map(|k| Row::from_logits(&row(31.0, k)).unwrap()).collect();
        let (hb, hf) = grid_bound(&KIND_BOUND, &up);
        assert!((hf / floors[0] / 4.0 - 1.0).abs() < 0.25, "{hf:.3e} of {:.3e}", floors[0]);
        // (logits of an RMS about 0.5, as the random models': the kind's bound)
        let small: Vec<Row> = (0..32).map(|k| Row::from_logits(&row(15.5, k).iter().map(|x| (x - 9.0) / 8.0).collect::<Vec<f32>>()).unwrap()).collect();
        let (sb, sf) = grid_bound(&KIND_BOUND, &small);
        assert!(sb == KIND_BOUND && sf < 1.9e-6 && hb != KIND_BOUND, "{sf:.3e}");
        assert_eq!(grid_bound(&Bound::Bits, &wants[1]).0, Bound::Bits);
        fn b_mean(b: &Bound) -> f64 {
            match b {
                Bound::Kl { mean, .. } => *mean,
                Bound::Bits => 0.0,
            }
        }
    }

    /// A release whose vocabulary's rows do not pack (Aion 1.0's 200,029; the executor's logits are 200,064 wide, the last 35 masked): `usercheck --ref`'s
    /// prompts are of the description's vocabulary. Drawn from the executor's width they are other prompts than the file `--ref --record` wrote (the
    /// run was refused: "its 16 prompts are not this run's 16"), and they can hold an entry past the vocabulary.
    #[test]
    fn the_reference_checks_prompts_are_of_the_descriptions_vocabulary() {
        let h = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Aion-1.0-Instruct-2.3B.json");
        let h: Value = serde_json::from_str(&std::fs::read_to_string(h).unwrap()).unwrap();
        let cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let vocab = crate::runtime::describe::describe(&cfg).unwrap().desc.vocab;
        let (wide, masked) = crate::dynamic::lower::packed_vocab(vocab, None).unwrap();
        assert_eq!((vocab, wide, masked), (200_029, 200_064, Some((200_029, 200_064))));
        let d = std::env::temp_dir().join(format!("glyd-ref-vocab-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), h["config"].as_str().unwrap()).unwrap();
        assert_eq!(ref_vocab(&d).unwrap(), 200_029);
        std::fs::remove_dir_all(&d).unwrap();
        let (own, padded) = (ref_prompts(16, 100, vocab as u32), ref_prompts(16, 100, wide as u32));
        assert!(own != padded && own.iter().flatten().all(|&t| (t as usize) < vocab));
        // (over prompts enough, the executor's width draws entries that are no token: 3 + x mod (width - 3) reaches them)
        assert!(ref_prompts(64, 4096, wide as u32).iter().flatten().any(|&t| t as usize >= vocab));
    }

    /// The random models' rows keep the kind's bound under `grid_bound`: every fixture of a CPU reference has a grid floor under the kind's mean over
    /// `GRID_TIMES`' first and its max over the second (their heads are drawn small), so `usercheck --ref` holds a random model to what it held it to before.
    #[test]
    fn the_grid_bound_is_the_kinds_on_the_fixtures() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let (mut seen, mut worst) = (0, (0f64, String::new()));
        for e in std::fs::read_dir(&dir).unwrap() {
            let fx = Fixture::read(&e.unwrap().path()).unwrap();
            if fx.gpu.is_some() || fx.provenance.get("source").is_some_and(|s| s.starts_with("transformers")) {
                continue;
            }
            let (b, floor) = grid_bound(&KIND_BOUND, &fx.rows);
            assert_eq!(b, KIND_BOUND, "{}: a grid floor of {floor:.2e}", fx.case);
            if floor > worst.0 {
                worst = (floor, fx.case.clone());
            }
            seen += 1;
        }
        let room = (BESIDE_KL.0 / GRID_TIMES.0).min(BESIDE_KL.1 / GRID_TIMES.1);
        assert!(seen >= 15 && worst.0 < room, "{seen} fixtures, the largest floor {:.2e} ({})", worst.0, worst.1);
    }

    /// The kind's bound `usercheck --ref` holds a lossless level to is the one every fixture of a CPU reference of another implementation holds at
    /// penguin but the plain dense kind's and Qwen3.5's (transformers in bf16: their own, tighter); a lossy level's is the level's threshold from the
    /// lossless one, which the Qwen3.5 layout's fixtures hold too (with a floor of the best token those record for their random models alone).
    #[test]
    fn the_kinds_bound_is_every_described_fixtures() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let mut seen = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let fx = Fixture::read(&e.unwrap().path()).unwrap();
            if fx.gpu.is_some() || fx.provenance.get("source").is_some_and(|s| s.starts_with("transformers")) {
                continue;
            }
            let penguin = fx.bounds.iter().find(|b| b.level == "penguin").unwrap_or_else(|| panic!("{}: no penguin bound", fx.case));
            assert_eq!(penguin.bound, KIND_BOUND, "{}", fx.case);
            seen += 1;
            for b in fx.bounds.iter().filter(|b| b.level != "penguin") {
                let (Bound::Kl { mean, max, .. }, Bound::Kl { mean: m, max: x, .. }) = (&b.bound, level_bound(&fx.case, &b.level).unwrap()) else {
                    panic!("a KL bound")
                };
                assert_eq!((*mean, *max), (m, x), "{} at {}", fx.case, b.level);
            }
        }
        assert!(seen >= 15, "{seen} fixtures of a reference");
        assert_eq!(level_bound("dense", "penguin").unwrap(), KIND_BOUND);
        assert_eq!(level_bound("gemma4", "wren").unwrap(), Bound::Kl { mean: 0.19, max: 0.46, top1: 0.0 });
        assert_eq!(level_bound("nemotron", "kestrel").unwrap(), Bound::Kl { mean: 0.006, max: 0.015, top1: 0.0 });
        assert_eq!(level_bound("nemotron-puzzle", "kestrel").unwrap(), Bound::Kl { mean: 0.0065, max: 0.04, top1: 0.0 });
        assert_eq!(level_bound("nemotron-puzzle", "wren").unwrap(), level_bound("nemotron", "wren").unwrap());
        assert!(level_bound("dense", "hummingbird").is_err());
    }

    /// A step that is the CPU reference: a model of its own for each slot, run a token at a time at each row's place (the prompt's chunk a token at a
    /// time), its rows the reference's logits and its tokens their largest, each row's choices of experts the routers' own (by block, as a description's
    /// executor names its layers), with no router input.
    struct RefStep {
        m: Vec<crate::runtime::reference::model::RefModel>,
        out: Vec<Vec<f32>>,
        seen: std::collections::HashMap<(usize, usize), Vec<crate::dynamic::RowRoute>>,
        /// The blocks whose indexers' picks each row's history keeps, as the executor keeps them (`Dyn::trace_row_picked`): each block, and its executor
        /// layer's `PickLayer` (`picking`; none: no picks kept).
        picking: Vec<(usize, PickLayer)>,
    }

    impl RefStep {
        fn new(dir: &Path, slots: usize) -> RefStep {
            RefStep { m: (0..slots).map(|_| ref_model(dir).unwrap()).collect(), out: Vec::new(), seen: Default::default(), picking: Vec::new() }
        }
        /// Each row's indexers' picks kept too, by the layers of the model lowered for the executor here (`pick_layers` of `split::lowered_of`): a row's
        /// record the whole pools its query's own pick holds and the pools' scores (NaN where the indexer kept every entry and scored none), as the executor's.
        fn picking(mut self, dir: &Path) -> RefStep {
            let d = crate::dynamic::split::lowered_of(&crate::runtime::config::ModelConfig::load(dir).unwrap(), 4096).unwrap();
            let (layers, indexed, held) = (pick_layers(&d), ref_indexed_blocks(&self.m[0]), ref_held_picks(&self.m[0]));
            assert_eq!(layers.len(), held.len(), "the executor's layers that keep their picks against the description's blocks with an indexer of their own");
            self.picking = held.iter().map(|&k| indexed[k].0).zip(layers).collect();
            self
        }
        fn run(&mut self, slot: usize, pos: usize, token: u32) -> crate::sched::Sample {
            use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind};
            use crate::runtime::reference::{comp::CompState, mla::LatentCache, SeqState};
            let m = &mut self.m[slot];
            let blocks = ref_moe_blocks(m);
            blocks.iter().for_each(|&b| m.layers[b].routed = Some(Vec::new()));
            // (each indexer's state of the sequence keeps its queries' choices, as `ref_pass`'s)
            for &(b, _) in &self.picking {
                let comp = matches!(m.layers[b].block.body, crate::runtime::kinds::Body::Mixer(crate::runtime::kinds::Mixer::Compressed(_)));
                match m.layers[b]
                    .seqs
                    .entry(0)
                    .or_insert_with(|| if comp { SeqState::Comp(CompState::default()) } else { SeqState::Mla(LatentCache::default()) })
                {
                    SeqState::Mla(c) => c.picked = Some(Vec::new()),
                    SeqState::Comp(c) => c.picked = Some(Vec::new()),
                    _ => panic!("block {b}: no indexer's state"),
                }
            }
            let l = m.forward(&[token], pos as u32).unwrap().pop().unwrap();
            let route = |b: usize, r: crate::runtime::reference::ffn::Routed| {
                std::rc::Rc::new(Choice {
                    layer: b,
                    kind: ChoiceKind::Route,
                    chosen: r.own.iter().map(|&e| e as i64).collect(),
                    from: ChoiceFrom::Scores(Vec::new()),
                })
            };
            let mut routes: Vec<crate::dynamic::RowRoute> = blocks.iter().map(|&b| route(b, m.layers[b].routed.take().unwrap().remove(0))).collect();
            for &(b, pl) in &self.picking {
                let r = match m.layers[b].seqs.get_mut(&0) {
                    Some(SeqState::Mla(c)) => c.picked.take().and_then(|mut v| v.pop()),
                    Some(SeqState::Comp(c)) => c.picked.take().and_then(|mut v| v.pop()),
                    _ => None,
                }
                .unwrap_or_else(|| panic!("block {b}: no pick of position {pos}"));
                let score = if r.score.is_empty() { vec![f32::NAN; pl.whole(pos).0] } else { r.score.clone() };
                let chosen = pl.pools(pos, &r.own).into_iter().map(|q| q as i64).collect();
                routes.push(std::rc::Rc::new(Choice { layer: pl.layer, kind: ChoiceKind::Pick, chosen, from: ChoiceFrom::Scores(score) }));
            }
            self.seen.insert((slot, pos), routes);
            let best = Row::from_logits(&l).unwrap();
            self.out.push(l);
            crate::sched::Sample { token: best.ids[0], logit: best.logits[0], logprob: None }
        }
    }

    impl crate::sched::ModelStep for RefStep {
        fn window(&self) -> usize {
            1024
        }
        fn chunk(&self) -> usize {
            64
        }
        fn pages(&self) -> usize {
            0
        }
        fn slots(&self) -> Option<usize> {
            Some(self.m.len())
        }
        fn eos(&self) -> Vec<i64> {
            Vec::new()
        }
        fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
            self.m[slot as usize].prompt_is(Some(n as u32));
            Ok(())
        }
        fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<crate::sched::Sample>> {
            let mut sample = None;
            for (i, &t) in tokens.iter().enumerate() {
                self.out.clear();
                sample = Some(self.run(pages[0] as usize, start + i, t));
            }
            Ok(sample.filter(|_| last))
        }
        fn decode(&mut self, rows: &[crate::sched::Row]) -> Result<Vec<crate::sched::Sample>> {
            self.out.clear();
            Ok(rows.iter().map(|r| self.run(r.pages[0] as usize, r.pos, r.token)).collect())
        }
        fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
            self.out.get(row).cloned().ok_or_else(|| Error(format!("no row {row}")))
        }
        fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
            self.out.get(row).map(|l| host_top(l, crate::kern::TOPK))
        }
        fn release(&mut self, _pages: &[i32]) -> Result<()> {
            Ok(())
        }
        fn row_choices(&self, slot: i32, pos: usize) -> Option<Vec<crate::dynamic::RowRoute>> {
            self.seen.get(&(slot as usize, pos)).cloned()
        }
    }

    /// usercheck --ref's holding, on a step that is the reference itself: four prompts asked at once through the scheduler share its decode steps, and
    /// every row it served is the reference's run of that sequence alone (a model loaded once, each sequence from a fresh state), bit for bit, on the
    /// step's own choices of experts. One logit of one row moved past the kind's bound fails, named by its sequence and row; one moved within it holds;
    /// an expert chosen that the reference's router does not take, with no input row to judge it on, fails; a position whose choices were not seen fails.
    #[test]
    fn rows_served_at_once_are_held_to_the_reference_row_by_row() {
        let d = Made::new("qwen4x", "served");
        assert_eq!(case_of_dir(&d.0).unwrap(), "qwen4x");
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| token_list(3 + 4 * k, 2048, 7 * k)).collect();
        let reply = crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: 4,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let mut step = RefStep::new(&d.0, 4);
        let (served, fails) = served_at_once(&mut step, 4, &prompts, &reply, true, true, None).unwrap();
        assert!(fails.is_empty(), "{fails:?}");
        assert!(served.iter().zip(&prompts).all(|(s, p)| s.prompt == *p && s.tokens.len() == 4 && s.rows.len() == 4));
        let mut m = ref_model(&d.0).unwrap();
        let moe = ref_moe_blocks(&m);
        assert!(!moe.is_empty());
        let held = |m: &mut crate::runtime::reference::model::RefModel, s: &[Served]| held_to_ref(m, s, &moe, &[], true, &KIND_BOUND, None).unwrap();
        let h = held(&mut m, &served);
        assert!(
            h.fails.is_empty() && h.v.ok && h.v.identical == 16 && h.v.rows == 16 && h.passes == prompts.iter().map(|p| p.len() + 3).sum::<usize>(),
            "{:?}",
            h.fails
        );
        // (one logit of sequence 2's row 3: the reference's second token raised past its first moves the row past the bound; raised by a hair, within it)
        let moved = |by: f32| {
            let mut s: Vec<Served> = served.iter().map(|x| Served { prompt: x.prompt.clone(), tokens: x.tokens.clone(), rows: x.rows.clone() }).collect();
            let r = Row::from_logits(&s[2].rows[3].0).unwrap();
            s[2].rows[3].0[r.ids[1] as usize] += by;
            s
        };
        let lead = {
            let r = Row::from_logits(&served[2].rows[3].0).unwrap();
            r.logits[0] - r.logits[1]
        };
        let past = held(&mut m, &moved(lead + 1.0));
        assert!(!past.v.ok && past.fails.iter().any(|f| f.starts_with("sequence 2, row 3: KL")), "{:?}", past.fails);
        assert_eq!(past.worst, (2, 3));
        let within = held(&mut m, &moved(1e-3));
        assert!(within.fails.is_empty() && within.v.max_kl > 0.0, "{:?}", within.fails);
        // (an expert the reference's router does not take at sequence 1's first position, with no input row: a router that differs; a position not seen)
        let other = |f: &dyn Fn(&mut Hist)| {
            let mut s: Vec<Served> = served.iter().map(|x| Served { prompt: x.prompt.clone(), tokens: x.tokens.clone(), rows: x.rows.clone() }).collect();
            let last = s[1].rows.len() - 1;
            f(s[1].rows[last].1.as_mut().unwrap());
            s
        };
        let swapped = other(&|h: &mut Hist| {
            let c = (*h[0][0]).clone();
            let crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(k)) = &m.layers[moe[0]].block.body else { panic!("a block of experts") };
            let spare = (0..k.experts as i64).find(|e| !c.chosen.contains(e)).unwrap();
            let chosen = std::iter::once(spare).chain(c.chosen[1..].iter().copied()).collect();
            h[0][0] = std::rc::Rc::new(crate::dynamic::Choice { chosen, ..c });
        });
        let f = held(&mut m, &swapped);
        assert!(f.fails.iter().any(|x| x.contains("not near ties")), "{:?}", f.fails);
        let unseen = held(&mut m, &other(&|h: &mut Hist| h[1].clear()));
        assert!(unseen.fails.iter().any(|x| x.contains("not seen")) && !unseen.fails.iter().any(|x| x.contains("not near ties")), "{:?}", unseen.fails);
    }

    /// usercheck --ref on the engine's own indexers' picks as well as its experts' choices, on a step that is the reference itself and keeps each row's picks
    /// in its history as the executor does (`RefStep::picking`: the whole pools, by the layers of the model lowered for the executor, with their scores):
    /// GLM-5.3-Flash's layout (pools of 4 tokens and the open pool's after them) and GLM-5.3's (a token a pool; its last two layers' indexers shared). The
    /// reference takes the picks and every row is its own run's, bit for bit, none apart. A pick that is not the best by the scores (sequence 3's pool its
    /// indexer ranks highest, at the position where that is furthest from the last, swapped for the last) fails as an indexer that differs, whatever the
    /// logits after it, which the reference taking it would hold; and a position whose picks were not seen fails.
    #[test]
    fn rows_served_at_once_are_held_on_the_engines_picks() {
        use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind};
        let reply = crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: 4,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        for case in ["glm", "glm-dsa"] {
            let d = Made::new(case, "picks");
            let prompts: Vec<Vec<u32>> = (0..4).map(|k| token_list(14 + 6 * k, 2048, 5 * k + 1)).collect();
            let mut step = RefStep::new(&d.0, 4).picking(&d.0);
            let picks: Vec<PickLayer> = step.picking.iter().map(|x| x.1).collect();
            assert!(!picks.is_empty(), "{case}: indexers of their own");
            let (served, fails) = served_at_once(&mut step, 4, &prompts, &reply, true, true, None).unwrap();
            assert!(fails.is_empty(), "{case}: {fails:?}");
            let mut m = ref_model(&d.0).unwrap();
            let moe = ref_moe_blocks(&m);
            let held = |m: &mut crate::runtime::reference::model::RefModel, s: &[Served]| held_to_ref(m, s, &moe, &picks, true, &KIND_BOUND, None).unwrap();
            let rows: usize = served.iter().map(|s| s.rows.len()).sum();
            let h = held(&mut m, &served);
            assert!(h.fails.is_empty() && h.v.ok && h.v.identical == rows && rows == 16, "{case}: {:?}", h.fails);
            let copy = || served.iter().map(|x| Served { prompt: x.prompt.clone(), tokens: x.tokens.clone(), rows: x.rows.clone() }).collect::<Vec<Served>>();
            // (sequence 3's pick furthest from its scores' last pool: its best kept pool swapped for that one)
            let mut wrong = copy();
            let last = wrong[3].rows.len() - 1;
            let hist = wrong[3].rows[last].1.as_mut().unwrap();
            let mut best: Option<(f32, usize, usize, Vec<i64>)> = None;
            for (pos, cs) in hist.iter().enumerate() {
                for (i, c) in cs.iter().enumerate().filter(|(_, c)| c.kind == ChoiceKind::Pick) {
                    let ChoiceFrom::Scores(sc) = &c.from else { continue };
                    let out: Vec<usize> = (0..sc.len()).filter(|q| !c.chosen.contains(&(*q as i64))).collect();
                    let (Some(&top), Some(&low)) =
                        (c.chosen.iter().max_by(|a, b| sc[**a as usize].total_cmp(&sc[**b as usize])), out.iter().min_by(|a, b| sc[**a].total_cmp(&sc[**b])))
                    else {
                        continue;
                    };
                    let gap = (sc[top as usize] - sc[low]) / sc.iter().fold(0f32, |m, x| m.max(x.abs()));
                    if gap.is_finite() && best.as_ref().is_none_or(|b| gap > b.0) {
                        let mut v: Vec<i64> = c.chosen.iter().copied().filter(|&q| q != top).chain([low as i64]).collect();
                        v.sort_unstable();
                        best = Some((gap, pos, i, v));
                    }
                }
            }
            let (gap, pos, i, chosen) = best.unwrap_or_else(|| panic!("{case}: no pick among more pools than it keeps"));
            assert!(gap >= crate::dynamic::kindcheck::NEAR, "{case}: the swap is {gap:.2e} from the pick by its scores");
            let c = (*hist[pos][i]).clone();
            hist[pos][i] = std::rc::Rc::new(Choice { chosen, ..c });
            let f = held(&mut m, &wrong);
            assert!(f.fails.iter().any(|x| x.contains("picks apart do not follow the engine's own scores")), "{case}: {:?}", f.fails);
            // (a position of sequence 2 whose picks were not seen)
            let mut unseen = copy();
            let last = unseen[2].rows.len() - 1;
            unseen[2].rows[last].1.as_mut().unwrap()[1].retain(|c| c.kind != ChoiceKind::Pick);
            let u = held(&mut m, &unseen);
            assert!(u.fails.iter().any(|x| x.contains("picks at") && x.contains("not seen")), "{case}: {:?}", u.fails);
        }
    }

    /// A reference model cleared and run again (`ref_pass`) is a fresh load's run: after other sequences on it, a sequence's every row and every routing
    /// is the bits of the same sequence on a model just loaded (`ref_drive`).
    #[test]
    fn a_reference_cleared_is_a_fresh_one() {
        let d = Made::new("qwen4x", "cleared");
        let mut m = ref_model(&d.0).unwrap();
        for k in 0..3 {
            let seq = token_list(5 + 3 * k, 2048, 11 * k);
            let again = ref_pass(&mut m, &seq, 0, None, None).unwrap();
            let fx = Fixture { prompt: seq[..1].to_vec(), decode: seq[1..].to_vec(), long: Vec::new(), rows: Vec::new(), ..short("qwen4x", 1, 0) };
            let fresh = ref_drive(&d.0, &fx, None, None).unwrap();
            assert!(again.rows == fresh.rows && again.rows.len() == seq.len(), "sequence {k}");
            let own = |r: &RefRun| r.routed.iter().map(|l| l.iter().map(|x| x.ids.clone()).collect::<Vec<_>>()).collect::<Vec<_>>();
            assert_eq!(own(&again), own(&fresh), "sequence {k}");
        }
    }

    /// The reference holds a checkpoint's bf16 weights as stored (`reference::Held`), the tied head once: its rows are the bits of the same model held in f32
    /// (each weight widened where the product reads it, the same terms in the same order), in half the bytes.
    #[test]
    fn a_reference_held_as_stored_is_the_same_bits() {
        let d = Made::new("qwen35", "held");
        let (mut half, mut wide) = (ref_model(&d.0).unwrap(), ref_model(&d.0).unwrap());
        wide.widen();
        assert!(half.head.is_none(), "a tied head is the embedding's, held once");
        let (h, w) = (half.bytes(), wide.bytes());
        assert!(2 * h < w + w / 10 && h as u64 == ref_bytes(&d.0).unwrap(), "{h} bytes held as stored, {w} in f32, {} estimated", ref_bytes(&d.0).unwrap());
        let tokens = token_list(9, 4096, 3);
        let bits = |m: &mut crate::runtime::reference::model::RefModel| -> Vec<Vec<u32>> {
            m.forward(&tokens, 0).unwrap().iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
        };
        assert_eq!(bits(&mut half), bits(&mut wide));
    }

    /// The reference's rows recorded (`usercheck --ref --record`, `users_record`) and a run held to them (`--ref-from`): the file names the case, the level, the
    /// prompts `usercheck --ref` asks and the weights' digest; a step that is the reference itself, served through the scheduler with the file's tokens given
    /// in the place of its own (`Sched::forcing`), makes every recorded row to the bit, and the rows judged from the file are the rows judged in place (the
    /// same `RefHeld`). Tokens given that are not the step's own choices are the ones it is fed. A file of another level, case, version, prompts, length or
    /// weights is stale in words, and a byte of one weight changed changes the digest.
    #[test]
    fn rows_recorded_on_a_computer_hold_a_run_given_their_tokens() {
        let d = Made::new("gemma4", "record");
        let file = d.0.join("rows.ref.json.gz");
        users_record("gemma4", &d.0, "penguin", 4, 3, 12, &file).unwrap();
        let f = RefFile::read(&file).unwrap();
        let prompts = ref_prompts(4, 12, 4096);
        let digest = weights_digest(&d.0).unwrap();
        assert!(f.stale("gemma4", "penguin", &digest, &prompts, 3).is_empty() && f.version == REF_VERSION && f.seqs.len() == 4);
        let reply = crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: 3,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let given: Vec<Vec<u32>> = f.seqs.iter().map(|s| s.1.clone()).collect();
        let mut step = RefStep::new(&d.0, 4);
        let (served, fails) = served_at_once(&mut step, 4, &prompts, &reply, false, false, Some(&given)).unwrap();
        assert!(fails.is_empty(), "{fails:?}");
        let (mut want, mut at) = (Vec::new(), Vec::new());
        for (i, (sv, s)) in served.iter().zip(&f.seqs).enumerate() {
            assert_eq!(sv.tokens, s.1, "sequence {i}: the tokens given");
            for (j, (r, w)) in sv.rows.iter().zip(&s.2).enumerate() {
                assert_eq!(hash_of(&r.0), w.hash, "sequence {i}, row {j}: the recorded row's bits");
                want.push(w.clone());
                at.push((i, j));
            }
        }
        let from_file = judge_ref_rows(&served, &want, &at, &KIND_BOUND, None);
        let mut m = ref_model(&d.0).unwrap();
        let in_place = held_to_ref(&mut m, &served, &[], &[], false, &KIND_BOUND, None).unwrap();
        assert!(from_file.fails.is_empty() && from_file.v.ok && from_file.v.identical == 12);
        assert_eq!(
            (from_file.v.max_kl, from_file.v.mean_kl, from_file.worst, from_file.v.identical),
            (in_place.v.max_kl, in_place.v.mean_kl, in_place.worst, in_place.v.identical)
        );
        // (tokens given that the step would not choose: fed all the same)
        let other: Vec<Vec<u32>> = given.iter().map(|t| t.iter().map(|&x| (x + 1) % 4096).collect()).collect();
        let (served, _) = served_at_once(&mut RefStep::new(&d.0, 4), 4, &prompts, &reply, false, false, Some(&other)).unwrap();
        assert!(served.iter().zip(&other).all(|(s, o)| s.tokens == *o));
        // (stale files, in words)
        for (what, words) in [
            ("level", f.stale("gemma4", "kestrel", &digest, &prompts, 3)),
            ("case", f.stale("qwen35", "penguin", &digest, &prompts, 3)),
            ("weights", f.stale("gemma4", "penguin", "00", &prompts, 3)),
            ("prompts", f.stale("gemma4", "penguin", &digest, &ref_prompts(4, 16, 4096), 3)),
            ("tokens", f.stale("gemma4", "penguin", &digest, &prompts, 5)),
            ("version", RefFile { version: REF_VERSION + 1, ..RefFile::read(&file).unwrap() }.stale("gemma4", "penguin", &digest, &prompts, 3)),
        ] {
            assert_eq!(words.len(), 1, "{what}: {words:?}");
        }
        let bad = d.0.with_extension("bad");
        let _ = std::fs::remove_dir_all(&bad);
        std::fs::create_dir_all(&bad).unwrap();
        for n in ["config.json", "model.safetensors"] {
            std::fs::copy(d.0.join(n), bad.join(n)).unwrap();
        }
        let mut b = std::fs::read(bad.join("model.safetensors")).unwrap();
        let at = b.len() - 2;
        b[at] ^= 1;
        std::fs::write(bad.join("model.safetensors"), b).unwrap();
        let other = weights_digest(&bad).unwrap();
        std::fs::remove_dir_all(&bad).unwrap();
        assert_ne!(other, digest);
        assert!(f.stale("gemma4", "penguin", &other, &prompts, 3)[0].contains("sha256"));
    }

    /// The CPU reference is the same bits on every computer: its functions (`reference::Libm`, the `libm` crate's) over a sweep of each, and its rows of three
    /// random cases (the plain dense kind, the Qwen3.5 layout, Gemma 4: attention, the delta rule, gated MLPs, the soft-capped head) on three prompts each, hashed
    /// and held to the hashes a Mac (aarch64, Apple's libm beside) made, 2026-11-26. The AWS x86 machine's run of this test is the proof that a file of the
    /// reference's rows recorded on one computer holds a run on another (`usercheck --ref --record`, `--ref-from`). Each system's own libm (the standard
    /// library's `f32::exp`) differs between the two on most of such a sweep.
    #[test]
    fn the_reference_is_the_same_bits_on_every_computer() {
        use crate::runtime::reference::Libm;
        let sweep = |f: &dyn Fn(f32) -> f32| -> u64 {
            let v: Vec<f32> = (0..200_000u32).map(|i| f((i as f64 / 200_000.0 * 40.0 - 20.0) as f32 + i as f32 * 1e-9)).collect();
            hash_of(&v)
        };
        let funcs: [(&str, &dyn Fn(f32) -> f32); 7] = [
            ("exp", &|x| x.lexp()),
            ("tanh", &|x| x.ltanh()),
            ("ln", &|x| (x.abs() + 1e-3).lln()),
            ("ln_1p", &|x| x.abs().lln_1p()),
            ("sin", &|x| (x * 100.0).lsin()),
            ("cos", &|x| (x * 100.0).lcos()),
            ("powf", &|x| 10000f32.lpowf(-x.abs() / 20.0)),
        ];
        let got: Vec<(String, u64)> = funcs
            .iter()
            .map(|(n, f)| (n.to_string(), sweep(*f)))
            .chain(["dense", "qwen35", "gemma4"].iter().map(|case| {
                let d = Made::new(case, "bits");
                let mut m = ref_model(&d.0).unwrap();
                let rows: Vec<f32> = (0..3).flat_map(|k| ref_greedy(&mut m, &user_prompt(k, 3 + 5 * k, 4096), 3).unwrap().1.concat()).collect();
                (case.to_string(), hash_of(&rows))
            }))
            .collect();
        println!("{got:x?}");
        let want: [(&str, u64); 10] = [
            ("exp", 0xad03_2cf2_d1bc_9b88),
            ("tanh", 0x1959_77fd_243c_5821),
            ("ln", 0xb475_1248_dca8_99e1),
            ("ln_1p", 0xf7b8_7ec9_4994_8f87),
            ("sin", 0x5711_5a0d_0c52_44ad),
            ("cos", 0x70c1_6b13_6f7c_373b),
            ("powf", 0x71b8_385c_743f_d916),
            // (the dense kind's since 2026-12-04: the reference of its attention rounds where its readers in bf16 do; the Qwen3.5 layout's since
            // 2026-12-05: so does the reference of its Gated DeltaNet, and its case's draw is that day's, `QWEN35_HEAD` 0.6)
            ("dense", 0xe762_52be_e332_9938),
            ("qwen35", 0xda16_52d0_d72e_17d7),
            // (Gemma 4's since 2026-12-03: the reference takes the embedding's factor in bf16, as the model does)
            ("gemma4", 0xcfee_5ba0_5909_0f81),
        ];
        assert_eq!(got, want.iter().map(|(n, h)| (n.to_string(), *h)).collect::<Vec<_>>());
    }

    /// Every case with a CPU reference (the case table's `cpu`, so a new case is held without an edit here) is still what its reference fixture holds, as
    /// `logitscheck --cpu-ref` judges it, on this computer: a fixture the layer kinds' reference recorded (its provenance source that reference's own words, as
    /// `logitsrecord --from cpu` writes them) every row to the bit, since that reference is the same bits on every computer
    /// (`the_reference_is_the_same_bits_on_every_computer`); any other within its lossless level's bound: transformers' rows, and a hand-written reference's
    /// (src/dsv4_ref.rs takes the system's exp and the like: on an x86 machine one row of its Mac-recorded fixture is 7.8e-6 of KL apart). A case with a CPU
    /// reference and no reference fixture fails. Run by the gate on the Mac's fixtures on an x86 machine, it is the proof that each fixture holds there; a
    /// change of the reference's arithmetic fails it until the fixtures it moves are recorded again (a last place moved through the releases' bf16 rounding
    /// points can flip a near tie of a router and so a row by 1e-3 of KL, as the `libm` functions did to four fixtures, unseen, 2026-11-26). Seconds a case,
    /// a few cases at once.
    #[test]
    #[ignore]
    fn every_reference_holds_its_fixture() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let held: Vec<Case> = cases().into_iter().filter(|c| c.cpu.is_some()).collect();
        assert!(!held.is_empty(), "no case with a CPU reference");
        // (a few cases at once: every case at once held each one's model and rows in memory together, 9 GiB by the fiftieth family, which is a CI runner's whole room)
        const AT_ONCE: usize = 16;
        let lines: Vec<(bool, String)> = held
            .chunks(AT_ONCE)
            .flat_map(|part| {
                std::thread::scope(|s| {
                    let jobs: Vec<_> = part
                        .iter()
                        .map(|c| {
                            let fixtures = &fixtures;
                            s.spawn(move || -> Vec<(bool, String)> {
                                let Weights::Random(make) = &c.weights else {
                                    return vec![(true, format!("{}: a Hub model, not held here (no download in a test)", c.id))];
                                };
                                let dir = std::env::temp_dir().join(format!("glyd-refheld-{}-{}", c.id, std::process::id()));
                                let out = (|| -> Result<Vec<(bool, String)>> {
                                    make(&dir)?;
                                    let mut v = Vec::new();
                                    for path in fixture_files(fixtures, c.id)? {
                                        let fx = Fixture::read(&path)?;
                                        let Some(lb) = fx.bounds.iter().find(|b| fx.gpu.is_none() && b.level == "penguin") else { continue };
                                        let mut run = (c.cpu.expect("a CPU reference"))(&dir)?;
                                        let got = drive(run.as_mut(), &fx.prompt, &fx.decode, &fx.long)?;
                                        let own = run.describe() == KINDS_REF && fx.provenance.get("source").is_some_and(|s| s.starts_with(KINDS_REF));
                                        let verdict = compare(&fx, &lb.bound, &got);
                                        let ok = if own { verdict.identical == verdict.rows } else { verdict.ok };
                                        v.push((
                                            ok,
                                            format!(
                                                "{} {:12} {} rows: bits-equal {}, KL mean {:.2e} max {:.2e} [{}]",
                                                if ok { "PASS" } else { "FAIL" },
                                                c.id,
                                                verdict.rows,
                                                verdict.identical,
                                                verdict.mean_kl,
                                                verdict.max_kl,
                                                if own {
                                                    "the layer kinds' reference's own rows: every one to the bit".to_string()
                                                } else {
                                                    bound_words(&lb.bound)
                                                }
                                            ),
                                        ));
                                    }
                                    if v.is_empty() {
                                        v.push((false, format!("FAIL {:12} has a CPU reference and no reference fixture in {}", c.id, fixtures.display())));
                                    }
                                    Ok(v)
                                })();
                                let _ = std::fs::remove_dir_all(&dir);
                                out.unwrap_or_else(|e| vec![(false, format!("FAIL {:12} {}", c.id, e.msg))])
                            })
                        })
                        .collect();
                    jobs.into_iter().flat_map(|j| j.join().expect("a case's thread")).collect::<Vec<_>>()
                })
            })
            .collect();
        lines.iter().for_each(|(_, l)| println!("{l}"));
        let bad: Vec<&String> = lines.iter().filter(|(ok, _)| !ok).map(|(_, l)| l).collect();
        assert!(
            bad.is_empty(),
            "fixtures the CPU reference no longer makes (record them again: logitsrecord CASE --from cpu, the commit says which rows moved and why): {bad:#?}"
        );
    }

    /// The CPU backend's rows of `ids`' random models through its step against their reference fixtures (`cpu_backend_held`): a case at a time, its model
    /// made in a directory of its own and removed after.
    fn cpu_backend_lines(ids: &[&str], chunk: usize) -> Vec<(bool, String)> {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let one = |c: &Case| -> Vec<(bool, String)> {
            let Weights::Random(make) = &c.weights else { return vec![(true, format!("SKIP {:12} a Hub model (no download in a test)", c.id))] };
            let dir = std::env::temp_dir().join(format!("glyd-cpubackend-{}-{}", c.id, std::process::id()));
            let out = (|| -> Result<Vec<(bool, String)>> {
                make(&dir)?;
                let fx = Fixture::read(&fixtures.join(fixture_name(c.id, None, "penguin")))?;
                Ok(vec![cpu_backend_held(c.id, &dir, &fx, chunk)?])
            })();
            let _ = std::fs::remove_dir_all(&dir);
            out.unwrap_or_else(|e| vec![(false, format!("FAIL {:12} {}", c.id, e.msg))])
        };
        // (four cases at once: the gate runs this beside `every_reference_holds_its_fixture`, sixteen at once, on a runner whose memory is shared)
        let all: Vec<Case> = cases().into_iter().filter(|c| ids.is_empty() || ids.contains(&c.id)).collect();
        all.chunks(4)
            .flat_map(|part| {
                std::thread::scope(|s| {
                    let jobs: Vec<_> = part.iter().map(|c| s.spawn(move || one(c))).collect();
                    jobs.into_iter().flat_map(|j| j.join().expect("a case's thread")).collect::<Vec<_>>()
                })
            })
            .collect()
    }

    /// The CPU backend (src/runtime/cpu.rs) is the layer kinds' reference, through the step the scheduler drives: on five cases' random models (the plain
    /// dense kind, LFM's short convolutions, the Qwen3.5 layout's Gated DeltaNet, Gemma 4's windows and soft-capped head, Mellum's experts), the prompt in
    /// one pass, each decode token a row, and after the slot is given back a prompt of 150 in chunks of 64 give every row of a fixture the reference recorded
    /// to the bit, and the dense kind's rows the reference's a token at a time to the bit, its transformers fixture within its bound.
    /// `every_case_holds_its_fixture_on_the_cpu_backend` runs every case.
    #[test]
    fn the_cpu_backend_is_the_reference_to_the_bit() {
        let lines = cpu_backend_lines(&["dense", "lfm3", "qwen35", "gemma4", "mellum"], 64);
        assert_eq!(lines.len(), 5, "{lines:#?}");
        let bad: Vec<&String> = lines.iter().filter(|(ok, _)| !ok).map(|(_, l)| l).collect();
        assert!(bad.is_empty(), "{bad:#?}");
        // (the reference's own fixtures to the bit: 1 + 12 + 1 rows each)
        assert_eq!(lines.iter().filter(|(_, l)| l.contains("bits-equal 14") && l.contains("every one to the bit")).count(), 4, "{lines:#?}");
        // (the dense kind's fixture is transformers': the backend is held to the kinds' reference run beside it, every row to the bit)
        assert!(lines.iter().any(|(_, l)| l.contains("dense") && l.contains("14 of 14 rows to the bit") && l.contains("within its bound")), "{lines:#?}");
    }

    /// The CPU backend's users (`serve --users N`): on four cases' random models (the plain dense kind, LFM's short convolutions, the Qwen3.5 layout's
    /// Gated DeltaNet, Gemma 4's windows), four sequences of four prompts in four slots, their prompts and decode steps interleaved in one step's rows,
    /// one slot let go and taken again by a fifth prompt halfway: every sequence's logits the bits of the same prompt run alone in slot 0.
    #[test]
    fn the_cpu_backends_users_are_each_alone() {
        use crate::sched::{ModelStep, Row};
        let run = |id: &str| -> Result<()> {
            let c = cases().into_iter().find(|c| c.id == id).ok_or_else(|| Error(format!("{id}: no case")))?;
            let Weights::Random(make) = &c.weights else { return err(format!("{id}: not a random model")) };
            let dir = std::env::temp_dir().join(format!("glyd-cpuusers-{id}-{}", std::process::id()));
            let out = (|| -> Result<()> {
                make(&dir)?;
                let cfg = crate::runtime::config::ModelConfig::load(&dir)?;
                let mut m = crate::runtime::cpu::CpuModel::load(&dir, &cfg, 256)?;
                let v = m.vocab() as u32;
                let prompts: Vec<Vec<u32>> = (0..5u32).map(|i| (0..7 + 3 * i).map(|t| (t * 7 + i * 13 + 1) % v).collect()).collect();
                const STEPS: usize = 6;
                // (each prompt alone in slot 0: its prompt's last logits, then a row a decode step, its tokens the greedy ones)
                let alone = |m: &mut crate::runtime::cpu::CpuModel, p: &[u32]| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
                    m.release(&[0])?;
                    m.prompt_len(0, p.len())?;
                    let mut s = m.prefill(&[0], 0, p, true)?.ok_or_else(|| Error("no sample".into()))?;
                    let (mut rows, mut toks) = (vec![m.logits(0)?], Vec::new());
                    for k in 0..STEPS {
                        toks.push(s.token);
                        s = m.decode(&[Row::new(s.token, p.len() + k, &[0])])?[0];
                        rows.push(m.logits(0)?);
                    }
                    Ok((rows, toks))
                };
                m.set_users(1);
                let want: Vec<(Vec<Vec<f32>>, Vec<u32>)> = prompts.iter().map(|p| alone(&mut m, p)).collect::<Result<_>>()?;
                m.set_users(4);
                // (slots 0 to 3 take prompts 0 to 3; after the third step slot 2 is let go and prompt 4 takes it)
                let mut at: Vec<usize> = vec![0, 1, 2, 3];
                let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 5];
                let mut next: Vec<u32> = vec![0; 4];
                let mut steps: Vec<usize> = vec![0; 4];
                let start = |m: &mut crate::runtime::cpu::CpuModel, slot: usize, p: usize, got: &mut Vec<Vec<Vec<f32>>>| -> Result<u32> {
                    let pages = [slot as i32];
                    m.prompt_len(slot as i32, prompts[p].len())?;
                    let s = m.prefill(&pages, 0, &prompts[p], true)?.ok_or_else(|| Error("no sample".into()))?;
                    got[p].push(m.logits(0)?);
                    Ok(s.token)
                };
                for slot in 0..4 {
                    next[slot] = start(&mut m, slot, at[slot], &mut got)?;
                }
                for round in 0..2 * STEPS {
                    if round == 3 {
                        m.release(&[2])?;
                        at[2] = 4;
                        steps[2] = 0;
                        next[2] = start(&mut m, 2, 4, &mut got)?;
                    }
                    let live: Vec<usize> = (0..4).filter(|&s| steps[s] < STEPS).collect();
                    if live.is_empty() {
                        break;
                    }
                    let pages: Vec<[i32; 1]> = live.iter().map(|&s| [s as i32]).collect();
                    let rows: Vec<Row> = live.iter().zip(&pages).map(|(&s, pg)| Row::new(next[s], prompts[at[s]].len() + steps[s], pg)).collect();
                    let samples = m.decode(&rows)?;
                    for (i, &s) in live.iter().enumerate() {
                        got[at[s]].push(m.logits(i)?);
                        next[s] = samples[i].token;
                        steps[s] += 1;
                    }
                }
                // (prompt 2 was cut off after three steps: its rows so far)
                for (p, (w, _)) in want.iter().enumerate() {
                    let g = &got[p];
                    if g.is_empty() || g.len() > w.len() {
                        return err(format!("{id}: prompt {p}: {} rows of {}", g.len(), w.len()));
                    }
                    for (k, (a, b)) in g.iter().zip(w).enumerate() {
                        if a.iter().map(|x| x.to_bits()).ne(b.iter().map(|x| x.to_bits())) {
                            return err(format!("{id}: prompt {p}, row {k}: not the bits of the prompt alone"));
                        }
                    }
                }
                if got.iter().map(Vec::len).collect::<Vec<_>>() != [STEPS + 1, STEPS + 1, 4, STEPS + 1, STEPS + 1] {
                    return err(format!("{id}: rows {:?}", got.iter().map(Vec::len).collect::<Vec<_>>()));
                }
                Ok(())
            })();
            let _ = std::fs::remove_dir_all(&dir);
            out
        };
        let bad: Vec<String> = ["dense", "lfm3", "qwen35", "gemma4"].iter().filter_map(|id| run(id).err().map(|e| e.msg)).collect();
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// The CPU backend at the lossy levels (kestrel, linnet, wren): three cases' random models (the plain dense kind, LFM's short convolutions, Gemma 4's
    /// windows and soft-capped head) packed at each level by the packer the GPU's packs come from, the packs decoded as the backend loads them, every row
    /// within the level's bound from the penguin fixture (`level_bound`, the bound the GPU's rows at the level are held to), and a level's rows not the
    /// penguin fixture's to the bit (the packs were decoded, not the release read).
    #[test]
    fn the_cpu_backend_runs_the_lossy_levels() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let ids = ["dense", "lfm3", "gemma4"];
        let lines: Vec<(bool, String)> = std::thread::scope(|s| {
            let jobs: Vec<_> = cases()
                .into_iter()
                .filter(|c| ids.contains(&c.id))
                .map(|c| {
                    let fixtures = &fixtures;
                    s.spawn(move || -> Vec<(bool, String)> {
                        let Weights::Random(make) = &c.weights else { return vec![(false, format!("FAIL {}: not a random model", c.id))] };
                        let dir = std::env::temp_dir().join(format!("glyd-cpulevels-{}-{}", c.id, std::process::id()));
                        let out = (|| -> Result<Vec<(bool, String)>> {
                            make(&dir)?;
                            let fx = Fixture::read(&fixtures.join(fixture_name(c.id, None, "penguin")))?;
                            ["kestrel", "linnet", "wren"].iter().map(|l| cpu_backend_level(c.id, &dir, &fx, l, 64)).collect()
                        })();
                        let _ = std::fs::remove_dir_all(&dir);
                        out.unwrap_or_else(|e| vec![(false, format!("FAIL {:12} {}", c.id, e.msg))])
                    })
                })
                .collect();
            jobs.into_iter().flat_map(|j| j.join().expect("a case's thread")).collect()
        });
        lines.iter().for_each(|(_, l)| println!("{l}"));
        assert_eq!(lines.len(), 9, "{lines:#?}");
        let bad: Vec<&String> = lines.iter().filter(|(ok, _)| !ok).map(|(_, l)| l).collect();
        assert!(bad.is_empty(), "{bad:#?}");
        // (each level moved the rows: its packs, not the release's weights)
        assert!(lines.iter().all(|(_, l)| !l.contains("KL mean 0.00e0 max 0.00e0")), "{lines:#?}");
    }

    /// Every case with a random model on the CPU backend through its step, against its reference fixture: the layer kinds' reference's own rows to the bit, a
    /// hand-written reference's or transformers' within the fixture's bound. Seconds a case in a release build (`logitscheck --cpu-backend` prints the same).
    #[test]
    #[ignore]
    fn every_case_holds_its_fixture_on_the_cpu_backend() {
        let lines = cpu_backend_lines(&[], 64);
        lines.iter().for_each(|(_, l)| println!("{l}"));
        let bad: Vec<&String> = lines.iter().filter(|(ok, _)| !ok).map(|(_, l)| l).collect();
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// The draw's floor (`draw_floor`): rows the same bits measure nothing; rows apart within a tenth of the bound hold, past it they fail; a sequence's rows after
    /// its tokens part are not judged, and a floor with fewer than half the rows judged fails.
    #[test]
    fn the_draws_floor_is_judged_at_a_tenth_of_the_bound() {
        let row = |seed: u32| logits(512, seed);
        let served = |rows: Vec<Vec<f32>>, tokens: Vec<u32>| Served { prompt: vec![1], tokens, rows: rows.into_iter().map(|r| (r, None)).collect() };
        let base: Vec<Served> = (0..4u32).map(|i| served((0..3u32).map(|j| row(10 * i + j)).collect(), vec![1, 2, 3])).collect();
        let copy =
            |s: &[Served]| -> Vec<Served> { s.iter().map(|x| Served { prompt: x.prompt.clone(), tokens: x.tokens.clone(), rows: x.rows.clone() }).collect() };
        let (ok, kl) = draw_floor(&base, &copy(&base), &KIND_BOUND).unwrap();
        assert!(ok && kl.iter().flatten().all(|k| *k == Some(0.0)));
        let nudged = |by: f32, s: &[Served]| -> Vec<Served> {
            let mut v = copy(s);
            v.iter_mut().flat_map(|x| x.rows.iter_mut()).for_each(|r| r.0.iter_mut().enumerate().for_each(|(i, x)| *x += by * (i % 3) as f32));
            v
        };
        let (ok, _) = draw_floor(&base, &nudged(1e-3, &base), &KIND_BOUND).unwrap();
        assert!(ok, "a nudge far within a tenth");
        let (ok, _) = draw_floor(&base, &nudged(5e-2, &base), &KIND_BOUND).unwrap();
        assert!(!ok, "a move past a tenth of the bound");
        // (the tokens part at row 0 in every sequence: one row each judged, a third of them)
        let mut parted = nudged(1e-3, &base);
        parted.iter_mut().for_each(|x| x.tokens[0] = 9);
        let (ok, kl) = draw_floor(&base, &parted, &KIND_BOUND).unwrap();
        assert!(!ok && kl.iter().all(|r| r[0].is_some() && r[1].is_none()), "{kl:?}");
        // (traced choices: the same experts from router inputs a last bit apart are the same choices, and judged; other experts are a choice apart, not judged)
        use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind};
        let hist = |chosen: Vec<i64>, x: u16| -> Option<Hist> {
            Some(vec![vec![std::rc::Rc::new(Choice { layer: 3, kind: ChoiceKind::Route, chosen, from: ChoiceFrom::Router(vec![x; 4]) })]])
        };
        let traced = |s: &[Served], chosen: &dyn Fn(usize) -> Vec<i64>, x: u16| -> Vec<Served> {
            let mut v = copy(s);
            v.iter_mut().enumerate().for_each(|(i, q)| q.rows.iter_mut().for_each(|r| r.1 = hist(chosen(i), x)));
            v
        };
        let a = traced(&base, &|_| vec![1, 5], 0x3f80);
        let (ok, kl) = draw_floor(&a, &traced(&nudged(1e-3, &base), &|_| vec![5, 1], 0x3f81), &KIND_BOUND).unwrap();
        assert!(ok && kl.iter().flatten().all(Option::is_some), "{kl:?}");
        let (ok, kl) = draw_floor(&a, &traced(&nudged(1e-3, &base), &|i| if i == 0 { vec![1, 6] } else { vec![1, 5] }, 0x3f80), &KIND_BOUND).unwrap();
        assert!(ok && kl[0].iter().all(Option::is_none) && kl[1..].iter().flatten().all(Option::is_some), "{kl:?}");
        let (ok, _) = draw_floor(&a, &traced(&nudged(1e-3, &base), &|_| vec![2, 5], 0x3f80), &KIND_BOUND).unwrap();
        assert!(!ok, "no row judged: every choice apart");
    }

    #[test]
    fn the_same_logits_pass_and_one_wrong_logit_fails_bits_and_a_wrong_best_token_fails_kl() {
        let rows = vec![logits(5000, 1), logits(5000, 2), logits(5000, 3)];
        let fx = fixture(rows.clone());
        assert!(compare(&fx, &Bound::Bits, &rows).ok);
        // a kernel bug that moves one logit far down the vocabulary: the hash sees it
        let mut bug = rows.clone();
        let low = bug[1].iter().enumerate().fold((0, f32::INFINITY), |m, (i, &x)| if x < m.1 { (i, x) } else { m }).0;
        bug[1][low] += 0.5;
        let v = compare(&fx, &Bound::Bits, &bug);
        assert!(!v.ok && v.identical == 2, "{:?}", v.notes);
        // the best token swapped with another by a bug: the KL and the greedy check see it
        let kl = Bound::Kl { mean: 1e-3, max: 1e-3, top1: 1.0 };
        let mut bug = rows.clone();
        let best = fx.rows[2].ids[0] as usize;
        bug[2][best] -= 3.0;
        let v = compare(&fx, &kl, &bug);
        assert!(!v.ok && v.max_kl > 1e-3, "{:?}", v);
        // rounding-sized noise stays within
        let noisy: Vec<Vec<f32>> = rows.iter().map(|r| r.iter().enumerate().map(|(i, &x)| x + if i % 2 == 0 { 0.004 } else { -0.004 }).collect()).collect();
        let v = compare(&fx, &kl, &noisy);
        assert!(v.ok, "{:?}", v);
    }

    /// A random model of a case in a directory of this test's, removed when the guard goes.
    struct Made(PathBuf);
    impl Made {
        fn new(case: &str, tag: &str) -> Made {
            let d = std::env::temp_dir().join(format!("glyd-logits-test-{tag}-{case}-{}", std::process::id()));
            random_model(case, &d).unwrap();
            Made(d)
        }
    }
    impl Drop for Made {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A case's fixture with `prompt` prompt tokens, `decode` decode tokens and no long prompt: a short run of its tokens.
    fn short(case: &str, prompt: usize, decode: usize) -> Fixture {
        let f = Fixture::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/logits/{case}.json.gz"))).unwrap();
        Fixture { prompt: f.prompt[..prompt].to_vec(), decode: f.decode[..decode].to_vec(), long: Vec::new(), rows: Vec::new(), ..f }
    }

    /// An engine's calls (`dynamic::Routes`) become each layer's tokens in the order run, each token's experts beside its router's input row
    /// (widened from bf16), whatever the calls' sizes; a call whose input is not a whole number of rows is refused.
    #[test]
    fn an_engine_s_calls_are_each_token_s_choice_and_router_input() {
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let calls = vec![
            (1, 2, vec![3, 1, 0, 2], vec![bf(1.0), bf(2.0), bf(3.0), bf(4.0)]),
            (0, 2, vec![5, 4], vec![bf(-1.0), bf(0.5)]),
            (1, 2, vec![2, 3], vec![bf(8.0), bf(-8.0)]),
        ];
        let r = choices_of(calls).unwrap();
        assert_eq!(r.choices, vec![vec![vec![5, 4]], vec![vec![3, 1], vec![0, 2], vec![2, 3]]]);
        assert_eq!(r.inputs, vec![vec![vec![-1.0, 0.5]], vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![8.0, -8.0]]]);
        assert!(choices_of(vec![(0, 2, vec![1, 2, 3, 4], vec![bf(1.0); 3])]).is_err());
        assert!(choices_of(vec![(0, 2, vec![1, -1], vec![bf(1.0); 2])]).is_err());
    }

    /// The reference of the experts kind taking choices: its own choices give its own rows, bit for bit, and none apart; the nearest other choice
    /// at one token of one layer leaves the rows before that token's as they were, moves that row, and is the first choice apart, by that
    /// choice's own margin. And what it leaves in the rows after it is carried by states (`carry_lines` runs).
    #[test]
    fn the_reference_takes_an_engine_s_choices() {
        let (m, fx) = (Made::new("qwen4x", "choices"), short("qwen4x", 6, 3));
        let own = ref_drive(&m.0, &fx, None, None).unwrap();
        assert_eq!((own.rows.len(), own.routed.len(), own.routed[0].len()), (4, 8, 9));
        let choices: Choices = own.routed.iter().map(|l| l.iter().map(|r| r.own.clone()).collect()).collect();
        // (the engine's order within a token is not the router's: the same experts are the same choice)
        let turned: Choices = choices.iter().map(|l| l.iter().map(|c| c.iter().rev().copied().collect()).collect()).collect();
        let same = ref_drive(&m.0, &fx, Some(&turned), None).unwrap();
        assert!(same.rows == own.rows && apart(&same, &turned).is_empty());
        let d = other_choice(&fx, &own, 2, 3).unwrap();
        assert_eq!(d.token, 7);
        let mut other = choices.clone();
        other[3][7] = choices[3][7].iter().map(|&e| if e == d.reference[0] { d.engine[0] } else { e }).collect();
        let moved = ref_drive(&m.0, &fx, Some(&other), None).unwrap();
        assert!(moved.rows[..2] == own.rows[..2] && moved.rows[2] != own.rows[2]);
        let got = apart(&moved, &other);
        assert_eq!((got[0].token, got[0].layer, &got[0].reference, &got[0].engine), (7, 3, &d.reference, &d.engine));
        assert_eq!(got[0].margin, own.routed[3][7].gap);
        assert!(got[0].margin > 0.0 && got.iter().all(|g| (g.token, g.layer) >= (7, 3)));
        // (a choice of another size is refused)
        other[3][7].pop();
        assert!(ref_drive(&m.0, &fx, Some(&other), None).is_err());
        carry_lines(&m.0, &fx, &own, &d).unwrap();
    }

    /// Intern-S2's readers on an engine's own routers' choices (`held_on_choices`, the GPU job's logits check), the reference standing in as the engine: its
    /// own choices but one, at a decode token of the first layer that reads a bank (the third block of experts, which reads the first's), each router's
    /// input a row of its token's embedding, and the engine's rows the reference's on those choices. The choice apart is judged by the bank's router (a
    /// reader holds none: `Moe::experts_block`), where it was refused for a reader's missing router before; the rows are the reference's on its choices.
    #[test]
    fn a_banks_readers_choices_are_judged_by_the_banks_router() {
        let (m, fx) = (Made::new("intern", "bank"), short("intern", 6, 3));
        let own = ref_drive(&m.0, &fx, None, None).unwrap();
        assert_eq!(own.routed.len(), 4, "four layers of experts, two of them a bank's readers");
        let mut choices: Choices = own.routed.iter().map(|l| l.iter().map(|r| r.own.clone()).collect()).collect();
        let d = other_choice(&fx, &own, 2, 2).unwrap();
        choices[2][d.token] = choices[2][d.token].iter().map(|&e| if e == d.reference[0] { d.engine[0] } else { e }).collect();
        let rm = ref_model(&m.0).unwrap();
        let tokens: Vec<u32> = fx.prompt.iter().chain(&fx.decode).chain(&fx.long).copied().collect();
        let inputs = choices.iter().map(|l| (0..l.len()).map(|t| rm.embed_row(tokens[t] as usize)).collect()).collect();
        let routing = Routing { choices, inputs, picks: Vec::new() };
        let rows = ref_drive(&m.0, &fx, Some(&routing.choices), None).unwrap().rows;
        let fx = Fixture { rows: own.rows.iter().map(|r| Row::from_logits(r)).collect::<Result<Vec<_>>>().unwrap(), ..fx };
        let held =
            held_on_choices("the reference standing in", &m.0, &fx, &KIND_BOUND, &rows, &routing, &own, ref_drive).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(held.apart.iter().any(|a| (a.layer, a.token) == (2, d.token)), "the reader's choice apart is judged");
        assert!(held.logits, "the engine's rows are the reference's on its choices");
    }

    /// The glm-looped case's experts as an engine holds them, through the GPU job's check of the lossless level (`experts_line`, `experts_apart`), the
    /// reference standing in as the engine: its layers 1 and 2 run twice over the same weights, so of the five blocks of experts the layers run (layers 1, 2,
    /// 1, 2 and 3) three own their experts (`RefModel::experts_owner`: a later pass's are its first pass's) and an engine holds three. Three blocks of the
    /// checkpoint's words are the checkpoint's (the line the GPU job failed on, where five were counted against the three held); a word changed is counted;
    /// a block a pass is refused in words. The routers a check judges a choice by (`Routers::of`, of the lowered layers) come a layer that runs, a later
    /// pass's its first pass's block's.
    #[test]
    fn a_looped_runs_experts_are_held_once_and_judged_by_their_first_pass() {
        struct Holds(Vec<(Vec<u16>, Vec<u16>)>);
        impl Run for Holds {
            fn describe(&self) -> String {
                "the reference standing in".into()
            }
            fn reset(&mut self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _: &[u32]) -> Result<()> {
                Ok(())
            }
            fn step(&mut self, _: u32) -> Result<()> {
                Ok(())
            }
            fn logits(&mut self) -> Result<Vec<f32>> {
                Ok(Vec::new())
            }
            fn held_experts(&mut self) -> Result<Option<Vec<(Vec<u16>, Vec<u16>)>>> {
                Ok(Some(self.0.clone()))
            }
        }
        let m = Made::new("glm-looped", "held");
        let rm = ref_model(&m.0).unwrap();
        // (the blocks of experts as the layers run, and the layers that own their experts: layer 1's and 2's first passes, and layer 3)
        let moe = ref_moe_blocks(&rm);
        let owners: Vec<usize> = moe.iter().map(|&b| rm.experts_owner(b).unwrap()).collect();
        assert_eq!((moe.len(), owners.clone()), (5, vec![moe[0], moe[1], moe[0], moe[1], moe[4]]), "layers 1, 2, 1, 2 and 3");
        assert_eq!(moe.iter().map(|&b| rm.block_of(b)).collect::<Vec<_>>(), [3, 5, 3, 5, 7]);
        let words = |b: usize, role: &str| rm.layers[b].p.vec(role).unwrap().iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let own = [moe[0], moe[1], moe[4]];
        let held: Vec<(Vec<u16>, Vec<u16>)> = own.iter().map(|&b| (words(b, "experts_gate_up"), words(b, "experts_down"))).collect();
        let (ok, line) = experts_line(&m.0, &mut Holds(held.clone())).unwrap().unwrap();
        assert!(ok && line.contains(": 3 blocks, 0 of"), "{line}");
        let mut off = held.clone();
        off[2].1[7] ^= 1;
        let (ok, line) = experts_line(&m.0, &mut Holds(off)).unwrap().unwrap();
        assert!(!ok && line.contains(": 3 blocks, 1 of"), "{line}");
        let a_pass: Vec<(Vec<u16>, Vec<u16>)> = owners.iter().map(|o| held[own.iter().position(|x| x == o).unwrap()].clone()).collect();
        let e = experts_line(&m.0, &mut Holds(a_pass)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("5 mixture-of-experts blocks on the GPU, 3 in the description"), "{e}");
        // (the routers, keyed by the lowered layers with experts: layer 0's is a dense MLP; then layers 1 and 2, again, and layer 3)
        let (d, _) = crate::runtime::describe::describe_dir(&m.0).unwrap();
        let low = crate::dynamic::lower::latent_moe(&d, vec![2], 4096, &crate::dynamic::Stage::whole(4)).unwrap();
        let r = Routers::of(&m.0, &low.layers).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(r.0.keys().copied().collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
        for (l, &o) in r.0.keys().zip(&owners) {
            assert_eq!(r.0[l].1.vec("router").unwrap(), rm.layers[o].p.vec("router").unwrap(), "layer {l}");
        }
    }

    /// The glm-looped case on an engine's own routers' choices (`held_on_choices`), the reference standing in as the engine: its own choices and picks but
    /// one choice, at a decode token of the second pass of layer 1 (the third block of experts as the layers run), each router's input a row of its
    /// token's embedding. The choices a check takes are a layer that runs, as the engine traces them: the one apart is judged by the router of the layer that
    /// owns its experts (the first pass's), and the rows are the reference's on those choices.
    #[test]
    fn a_later_passes_choice_is_judged_by_its_first_passes_router() {
        let (m, fx) = (Made::new("glm-looped", "pass"), short("glm-looped", 6, 3));
        let own = ref_drive(&m.0, &fx, None, None).unwrap();
        assert_eq!((own.routed.len(), own.picked.len()), (5, 3), "five blocks of experts and three indexers of their own, as the layers run");
        let mut choices: Choices = own.routed.iter().map(|l| l.iter().map(|r| r.own.clone()).collect()).collect();
        let d = other_choice(&fx, &own, 2, 2).unwrap();
        choices[2][d.token] = choices[2][d.token].iter().map(|&e| if e == d.reference[0] { d.engine[0] } else { e }).collect();
        let rm = ref_model(&m.0).unwrap();
        let tokens: Vec<u32> = fx.prompt.iter().chain(&fx.decode).chain(&fx.long).copied().collect();
        let inputs = choices.iter().map(|l| (0..l.len()).map(|t| rm.embed_row(tokens[t] as usize)).collect()).collect();
        let row = |r: &crate::runtime::reference::mla::Picked| PickRow {
            pos: 0,
            picks: r.picks.clone(),
            q: Vec::new(),
            w: Vec::new(),
            keys: Default::default(),
            inside: None,
            window: 0,
        };
        let picks: Picks = own.picked.iter().map(|l| l.iter().map(row).collect()).collect();
        let routing = Routing { choices, inputs, picks };
        let rows = ref_drive(&m.0, &fx, Some(&routing.choices), Some(&routing.picks)).unwrap().rows;
        let fx = Fixture { rows: own.rows.iter().map(|r| Row::from_logits(r)).collect::<Result<Vec<_>>>().unwrap(), ..fx };
        let held =
            held_on_choices("the reference standing in", &m.0, &fx, &KIND_BOUND, &rows, &routing, &own, ref_drive).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(held.apart.iter().any(|a| (a.layer, a.token) == (2, d.token)), "the later pass's choice apart is judged");
        assert!(held.logits, "the engine's rows are the reference's on its choices");
    }

    /// The reference on a fixture's tokens with the delta rule in its chunked form (`reference::linear::chunked`): the prompts a pass each, cut in
    /// chunks as the upstream prompt kernels cut them, the decode tokens on the recurrence (`form` None: every pass on the recurrence).
    fn chunked_rows(dir: &Path, fx: &Fixture, form: Option<crate::runtime::reference::linear::chunked::Rounded>) -> Vec<Vec<f32>> {
        use crate::runtime::kinds::{Body, Mixer};
        use crate::runtime::reference::linear::chunked;
        use crate::runtime::reference::model::RefModel;
        use crate::runtime::reference::SeqState;
        let pass = |m: &mut RefModel, tokens: &[u32], at: usize, form| -> Vec<f32> {
            chunked::FORM.set(form);
            let l = m.forward(tokens, at as u32);
            chunked::FORM.set(None);
            for b in &mut m.layers {
                if let Body::Mixer(Mixer::Linear(lin)) = &b.block.body {
                    for st in b.seqs.values_mut() {
                        if let SeqState::Linear(s) = st {
                            chunked::end(lin, s);
                        }
                    }
                }
            }
            l.unwrap().pop().unwrap()
        };
        let mut m = ref_model(dir).unwrap();
        let mut rows = vec![pass(&mut m, &fx.prompt, 0, form)];
        for (i, &t) in fx.decode.iter().enumerate() {
            rows.push(pass(&mut m, &[t], fx.prompt.len() + i, None));
        }
        let mut m = ref_model(dir).unwrap();
        rows.push(pass(&mut m, &fx.long, 0, form));
        rows
    }

    /// The delta rule's two forms on the family's random cases, each whole fixture's tokens: the chunked form in fp32 gives the recurrence's logits
    /// within the kind's bound for the lossless level (the Qwen3.5 layout's fixture's; it is the same sums in another order), and a prompt in one
    /// pass is the prompt a token a pass, bit for bit. Printed, and held to nothing: how far the upstream chunk kernels' roundings to bf16 move
    /// the logits from the fp32 recurrence (the matrix A, the rows u and w and the chunk's first state; then every value those kernels keep in bf16).
    #[test]
    fn the_delta_rule_s_chunked_form_on_the_family_s_random_cases() {
        use crate::runtime::reference::linear::chunked::Rounded;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let kind = Fixture::read(&fixtures.join("qwen35.json.gz")).unwrap().bounds.into_iter().find(|b| b.level == "penguin").unwrap().bound;
        for case in ["qwen4x", "qwen4x-s2"] {
            let m = Made::new(case, "chunked");
            let fx = Fixture::read(&fixtures.join(format!("{case}.json.gz"))).unwrap();
            let own = ref_drive(&m.0, &fx, None, None).unwrap().rows;
            let recurrence = Fixture { rows: own.iter().map(|l| Row::from_logits(l).unwrap()).collect(), ..fx.clone() };
            assert!(chunked_rows(&m.0, &fx, None) == own, "{case}: a prompt in one pass is not the prompt a token a pass");
            for (what, form) in [
                ("fp32", Rounded::None),
                ("A, u, w and the chunk's first state rounded to bf16", Rounded::Four),
                ("every value the upstream chunk kernels keep in bf16 rounded", Rounded::Stored),
            ] {
                let rows = chunked_rows(&m.0, &fx, Some(form));
                let v = compare(&recurrence, &kind, &rows);
                let each: Vec<String> = recurrence.rows.iter().zip(&rows).map(|(r, g)| format!("{:.1e}", kl_of(r, g))).collect();
                println!(
                    "{case}: the chunked form, {what}, from the fp32 recurrence: KL mean {:.2e} max {:.2e}, best token {}/{} with a lead; rows {}",
                    v.mean_kl,
                    v.max_kl,
                    v.top1.0,
                    v.top1.1,
                    each.join(" ")
                );
                assert!(form != Rounded::None || v.ok, "{case}: the chunked form in fp32 is past the kind's bound of the recurrence: {:?}", v.notes);
            }
        }
    }

    /// The Qwen3.5 layout with experts is held at every level to the bound the Qwen3.5 layout's fixture gives that level (the dense layout's): a family has no
    /// bound of its own, and its lossy levels' were set from that fixture before any run of the case at them.
    #[test]
    fn the_qwen35_layout_with_experts_has_the_layouts_bounds() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let (moe, dense) = (Fixture::read(&dir.join("qwen35moe.json.gz")).unwrap(), Fixture::read(&dir.join("qwen35.json.gz")).unwrap());
        let levels = |f: &Fixture| f.bounds.iter().map(|b| (b.level.clone(), format!("{:?}", b.bound))).collect::<Vec<_>>();
        assert_eq!(levels(&moe), levels(&dense));
        assert_eq!(moe.bounds.iter().map(|b| b.level.as_str()).collect::<Vec<_>>(), ["penguin", "kestrel", "linnet", "wren"]);
    }

    /// Each of Ibis's modes (precise, best, fast: `MODE_CASES`) has its logits case, held by its fixture to the CPU reference of the layer kinds at the kind's
    /// bound at penguin and at the mode's own level (kestrel, kestrel, wren), on the engine's choices; and the case's random model is what the mode serves:
    /// the pack's experts in the formats of the mode's newest published pack, in turn over a layer's experts, and every matrix of the model's own (the shared
    /// expert's aside: the codes block holds it as int8 rows) packed at the layout the mode holds it at (the attention blocks' own and the LM head at fast's
    /// second, five bits) decoding to the stored matrix bit for bit, so that the reference reads the weights the mode multiplies by.
    #[test]
    fn each_mode_of_ibis_is_held_to_a_reference_at_its_level() {
        use crate::dynamic::qwen4x::Form;
        use glyd_gpu::pack;
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        let back = |l: Layout, w: &[u16], rows: usize, cols: usize| -> Vec<u16> {
            let mut out = vec![0u16; w.len()];
            let ok = match l {
                Layout::Int6 => pack::pack_int6(w, rows, cols).is_some_and(|p| pack::unpack_int6(&p, &mut out)),
                Layout::Int5 => pack::pack_int5(w, rows, cols).is_some_and(|p| pack::unpack_int5(&p, &mut out)),
                Layout::Int4 => pack::pack_int4(w, rows, cols).is_some_and(|p| pack::unpack_int4(&p, &mut out)),
                other => panic!("{other:?}"),
            };
            assert!(ok, "{l:?} {rows} x {cols}");
            out
        };
        assert_eq!(MODE_CASES.map(|(m, _)| mode_level(m)), ["kestrel", "kestrel", "wren"]);
        for (mode, id) in MODE_CASES {
            let c = find_case(id).unwrap();
            assert!(c.cpu.is_some() && c.on_choices.is_some(), "{id}");
            let fx = Fixture::read(&fixtures.join(fixture_name(id, None, "penguin"))).unwrap();
            let levels: Vec<(&str, Bound)> = fx.bounds.iter().map(|b| (b.level.as_str(), b.bound.clone())).collect();
            assert_eq!(levels, [("penguin", KIND_BOUND), (mode_level(mode), KIND_BOUND)], "{id}");
            assert!(fx.gpu.is_none() && fx.provenance.get("source").is_some_and(|s| s.starts_with(KINDS_REF)), "{id}");
            assert_eq!(level_bound(id, mode_level(mode)).unwrap(), KIND_BOUND, "{id}: `usercheck --ref` at its level");
            let dir = std::env::temp_dir().join(format!("glyd-mode-{id}-{}", std::process::id()));
            let Weights::Random(make) = c.weights else { panic!("{id}: a Hub model") };
            make(&dir).unwrap();
            let form = codes_form(mode.folders()[0]).unwrap();
            let codes = crate::cb_pack::CbPack::open_dims(&dir.join("pack"), 2560, 640).unwrap();
            for l in 0..2 {
                let fmts: Vec<(Fmt, Fmt)> = codes.map_layer(l).unwrap().descs.iter().map(|d| (d.up, d.down)).collect();
                assert_eq!(fmts, (0..8).map(|e| form[e % form.len()]).collect::<Vec<_>>(), "{id}: layer {l}'s experts");
            }
            let f = Form::of_mode(mode, &dir.join("pack"));
            let m = crate::runtime::config::ModelConfig::load(&dir).unwrap();
            let hi = crate::runtime::describe::describe_dir_of(&dir, &m).unwrap().0.attention_and_head();
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            let mut held: BTreeMap<String, usize> = BTreeMap::new();
            for (name, t) in ck.files.iter().flat_map(|f| f.tensors.iter()) {
                let (rows, cols) = match t.shape[..] {
                    [r, c] if t.dtype == "BF16" && r % 64 == 0 && c % 32 == 0 && !name.contains(".shared_expert.") => (r as usize, c as usize),
                    _ => continue,
                };
                let mut w = vec![0u16; rows * cols];
                ck.read_bf16(name, &mut w).unwrap();
                let at = if hi.contains(name) { f.hi.unwrap_or(f.layout) } else { f.layout };
                assert!(back(at, &w, rows, cols) == w, "{id}: {name} is not on {at:?}'s grid");
                *held.entry(format!("{at:?}")).or_default() += 1;
            }
            let want: Vec<String> = [Some(f.layout), f.hi].iter().flatten().map(|l| format!("{l:?}")).collect();
            assert!(want.iter().all(|l| held.get(l).is_some_and(|&n| n >= 2)) && held.len() == want.len(), "{id}: {held:?}");
            let _ = std::fs::remove_dir_all(&dir);
        }
        // (a matrix off the grid is not held: a bf16 one drawn at random does not decode to itself at six bits)
        let off: Vec<u16> = (0..64 * 32).map(|i| ((((i * 2654435761usize) >> 7) % 2000) as f32 * 1e-4 - 0.1).to_bits()).map(|b| (b >> 16) as u16).collect();
        assert!(back(Layout::Int6, &off, 64, 32) != off);
    }

    #[test]
    fn every_case_has_a_reference_fixture_or_an_engine_s_own_and_each_reads() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/logits");
        for c in cases() {
            let files = fixture_files(&dir, c.id).unwrap();
            for f in files {
                let fx = Fixture::read(&f).unwrap();
                assert_eq!(fx.case, c.id, "{}", f.display());
                assert!(!fx.provenance.get("source").map_or(true, |s| s.is_empty()), "{}: no provenance", f.display());
                assert!(!fx.bounds.is_empty());
                for lb in &fx.bounds {
                    level_layout(&lb.level).unwrap();
                    // (a fixture of an engine's own bits is Bits at the level it was made at and carries the GPU it was made on)
                    assert!(fx.gpu.is_none() || fx.bounds.len() == 1 && lb.bound == Bound::Bits, "{}", f.display());
                }
                assert!(
                    fx.rows.iter().all(|r| r.ids.len() == TOPK.min(r.ids.len()) && r.ids.len() >= 2 && r.logits.windows(2).all(|w| w[0] >= w[1])),
                    "{}",
                    f.display()
                );
                assert!(fx.prompt.len() >= 8 && !fx.decode.is_empty() && fx.long.len() > 64, "{}: tokens", f.display());
            }
        }
    }

    #[test]
    fn kl_is_zero_for_the_same_row_and_grows_with_a_shift_of_the_mass() {
        let l = logits(2000, 7);
        let r = Row::from_logits(&l).unwrap();
        assert!(kl_of(&r, &l) < 1e-12);
        let mut shifted = l.clone();
        for &i in &r.ids[..8] {
            shifted[i as usize] -= 1.0;
        }
        assert!(kl_of(&r, &shifted) > 1e-3);
    }

    /// A row beside others against the row alone: held bit for bit where every expert is on the GPU, at the kind's bound where the host computes experts. One
    /// last place apart passes the bound and fails the bits; a best token taken the other way at a clear lead fails both, at a near tie only the bits; a logit
    /// that is not a number fails both; and the words say which held and why.
    #[test]
    fn a_row_beside_others_is_held_bit_for_bit_or_at_the_kinds_bound_where_the_host_computes_experts() {
        let mut alone = logits(2000, 3);
        alone[7] = 40.0;
        alone[8] = 30.0;
        let mut ulp = alone.clone();
        ulp[100] = f32::from_bits(ulp[100].to_bits() + 1);
        let b = Beside::of(&[(&alone[..], &ulp[..])]);
        assert!((b.differ, b.rows, b.clear, b.top_same) == (1, 1, 1, 1) && b.kl_max < 1e-9 && b.bound());
        assert!(!b.held(false) && b.held(true));
        assert!(b.words(true).contains("experts computed on the host: bits not held, the kind's bound held") && !b.words(false).contains("host"));
        assert!(Beside::of(&[(&alone[..], &alone[..])]).held(false));
        // (the best token another at a lead of 10: past the bound, and the best token at a clear lead)
        let mut other = alone.clone();
        other[8] = 50.0;
        let b = Beside::of(&[(&alone[..], &other[..])]);
        assert!(!b.held(true) && b.top_same == 0 && b.words(true).contains("the kind's bound NOT held"));
        // (a near tie, 1e-3 apart, taken the other way by a last place: the best token is not asked there, and the KL is within the bound)
        let mut tie = alone.clone();
        tie[8] = 40.0 - 1e-3;
        let mut flipped = tie.clone();
        (flipped[7], flipped[8]) = (tie[8], tie[7]);
        let b = Beside::of(&[(&tie[..], &flipped[..])]);
        assert!(b.clear == 0 && b.top_all == 0 && b.kl_max < BESIDE_KL.1 && b.held(true) && !b.held(false));
        // (KL past the bound with the best token the same, a lead of 1 kept; and a logit that is not a number)
        let mut spread = logits(2000, 3);
        spread[7] = 9.0;
        let mut far = spread.clone();
        for x in far.iter_mut().skip(200).take(400) {
            *x += 0.5;
        }
        let b = Beside::of(&[(&spread[..], &far[..])]);
        assert!(b.top_same == 1 && b.clear == 1 && b.kl_max > BESIDE_KL.1 && !b.held(true), "{}", b.words(true));
        let mut nan = alone.clone();
        nan[5] = f32::NAN;
        let b = Beside::of(&[(&alone[..], &nan[..])]);
        assert!(!b.finite && !b.held(true) && !b.held(false));
    }

    /// The causal rule for rows where the host computes experts: the first discrete choice the two runs made apart in the row's history decides. None apart:
    /// the row is held to the kind's bound; the first apart a near tie on each run's own input: reported, whatever comes after it in the history; not a near
    /// tie: failed, whatever the logits; no history seen and past the bound: failed. An indexer's pick is measured by its pools' scores, a router's by its
    /// input through the description's router.
    #[test]
    fn the_first_choice_apart_in_a_rows_history_decides() {
        use crate::dynamic::{Choice, ChoiceFrom, ChoiceKind, RowRoute};
        use crate::runtime::kinds::{Act, Mlp, Moe, Router, RouterScore};
        let m = Moe {
            router: Router {
                score: RouterScore::Softmax,
                logit_scale: 1.0,
                bias: false,
                groups: None,
                top_k: 1,
                renorm: true,
                scale: 1.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
            },
            experts: 2,
            expert: Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None },
            shared: None,
            shared_gate: false,
            shared_average: false,
            experts_from: None,
            latent: None,
            zero_experts: 0,
            input_of: None,
            sink: 0,
            out_norm: None,
            conv: None,
        };
        // (a router of 2 experts on inputs of 2: the logits are the input's two values)
        let mut p = crate::runtime::reference::Params::new();
        p.put("router", &[2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let routers = Routers([(5usize, (m, p))].into_iter().collect());
        let bf = |a: f32, b: f32| vec![crate::weights::bf16_bits(a), crate::weights::bf16_bits(b)];
        let route =
            |e: i64, x: Vec<u16>| -> RowRoute { std::rc::Rc::new(Choice { layer: 5, kind: ChoiceKind::Route, chosen: vec![e], from: ChoiceFrom::Router(x) }) };
        let pick =
            |q: i64, s: Vec<f32>| -> RowRoute { std::rc::Rc::new(Choice { layer: 5, kind: ChoiceKind::Pick, chosen: vec![q], from: ChoiceFrom::Scores(s) }) };
        // (expert 0 against 1: a near tie at 1.0 / 0.996 either way; 0.0 / 1.0 is none. Pool 0 against 1: 1.0 / 0.999 a near tie, 1.0 / 0.5 none)
        let (same, tie_a, tie_b, far_b) = (route(0, bf(1.0, 0.996)), route(0, bf(1.0, 0.996)), route(1, bf(0.996, 1.0)), route(1, bf(0.0, 1.0)));
        let (pick_a, pick_tie, pick_far) = (pick(0, vec![1.0, 0.999]), pick(1, vec![0.999, 1.0]), pick(1, vec![0.5, 1.0]));
        let h = |v: Vec<Vec<RowRoute>>| Some(v);
        let mut alone = logits(64, 9);
        alone[3] = 20.0;
        let mut off = alone.clone();
        off[3] = 10.0;
        let rows = [
            Judged { alone: &alone, beside: &alone, choices: (h(vec![vec![same.clone()]]), h(vec![vec![same.clone()]])) },
            Judged {
                alone: &alone,
                beside: &off,
                choices: (h(vec![vec![same.clone()], vec![tie_a.clone()]]), h(vec![vec![same.clone()], vec![tie_b.clone()]])),
            },
            Judged { alone: &alone, beside: &off, choices: (h(vec![vec![same.clone()]]), h(vec![vec![same.clone()]])) },
            Judged { alone: &alone, beside: &alone, choices: (h(vec![vec![tie_a.clone()]]), h(vec![vec![far_b.clone()]])) },
            Judged { alone: &alone, beside: &off, choices: (None, None) },
            Judged { alone: &alone, beside: &off, choices: (h(vec![vec![pick_a.clone(), tie_a.clone()]]), h(vec![vec![pick_tie.clone(), far_b.clone()]])) },
            Judged {
                alone: &alone,
                beside: &off,
                choices: (h(vec![vec![pick_a.clone()], vec![tie_a.clone()]]), h(vec![vec![pick_far.clone()], vec![tie_b.clone()]])),
            },
        ];
        let j = Judge::of(&rows, Some(&routers)).unwrap();
        assert_eq!((j.held, j.reported, j.failed), (1, 2, 4), "{:?}", j.notes);
        let said = |i: usize, w: &str| j.notes.iter().any(|n| n.starts_with(&format!("row {i}: {w}")));
        assert!(
            said(1, "reported") && said(5, "reported") && said(2, "FAILED, past the kind's bound with no choice apart") && said(4, "FAILED"),
            "{:?}",
            j.notes
        );
        assert!(said(3, "FAILED, the first choice apart is not a near tie") && said(6, "FAILED, the first choice apart is not a near tie"), "{:?}", j.notes);
        assert!(j
            .notes
            .iter()
            .any(|n| n.starts_with("row 1:") && n.contains("position 1, layer 5, the router's experts: the first run chose [0], the second [1]")));
        assert!(j.notes.iter().any(|n| n.starts_with("row 5:") && n.contains("position 0, layer 5, the indexer's pools")));
        let j = Judge::of(&rows[..2], Some(&routers)).unwrap();
        assert!(j.ok() && (j.held, j.reported, j.failed) == (1, 1, 0) && j.words().contains("1 reported: a near tie taken the other way"));
    }

    /// Replies beside others against alone, row for row while their tokens are the same: the row where a token first differs is compared and said, with alone's
    /// lead there, and none after it.
    #[test]
    fn replies_beside_others_are_compared_row_for_row_until_a_token_parts() {
        let row = |seed: u32, best: usize, lead: f32| {
            let mut l = logits(64, seed);
            l[best] = 30.0;
            l[(best + 1) % 64] = 30.0 - lead;
            l
        };
        let seen = |l: Vec<f32>| (l, None);
        let alone: Vec<Seen> = vec![
            (vec![3, 4, 5], vec![seen(row(1, 3, 1.0)), seen(row(2, 4, 1.0)), seen(row(3, 5, 1.0))]),
            (vec![9, 9], vec![seen(row(4, 9, 1e-3)), seen(row(5, 9, 1.0))]),
        ];
        let mut beside = alone.clone();
        // (reply 1 takes the near tie's other token at its first row; its second row is on other tokens and far from alone's)
        beside[1].0[0] = 10;
        beside[1].1[1] = seen(row(6, 20, 1.0));
        let (rows, parted) = replies_beside(&alone, &beside);
        assert_eq!(rows.len(), 4);
        assert_eq!(parted, vec![(1, 0, lead_of(&alone[1].1[0].0))]);
        let j = Judge::of(&rows, None).unwrap();
        assert!(parted[0].2 < CLEAR_LEAD && j.ok() && (j.held, j.reported, j.failed) == (4, 0, 0), "{}", j.words());
    }
}

/// The case's model in `dir` on the description executor.
pub(crate) fn load_dyn(case: &str, dir: &Path, o: &DynOpts, level: &str) -> Result<Dyn> {
    Ok(match case_of_form(q4_case(case).0) {
        "gemma4" | "gemma4-kv" => {
            let c = crate::gemma4::ConfigG4::load(dir)?;
            Dyn::new(dir, &crate::runtime::config::ModelConfig::load(dir)?, crate::dynamic::gemma4::lowered(dir, &c)?, None, o)?
        }
        "embeddinggemma2" => crate::dynamic::gemma4::load_of(dir, &crate::runtime::config::ModelConfig::load(dir)?, None, o)?,
        "qwen35" | "qwen35-wide" | "qwen35moe" | "qwen38moe" | "minicpm" | "intern" => crate::dynamic::qwen35::load(dir, o)?,
        "dense" | "domynedge" | "granite-swa" | "granite-moe" | "granite" | "granite-speech" | "granite-docling" | "mellum" | "lfm3" | "lfm3-vl" | "muse-glimmer" | "flint" | "cohere2-moe" | "north" | "kolibri" | "apertus" | "ricursive" | "beam" | "nanbeige" | "dory" | "modernbert" | "inkling" | "mimo"
        | "mimo-released" | "minimax"
        | "minimax-released" | "cosmos" | "cosmos-nano" | "alpamayo-edge" | "alpamayo-super" => {
            crate::dynamic::dense::load(dir, o)?
        }
        "muse" => crate::dynamic::muse::load(dir, o)?,
        "kimi" | "kimi-dsa" | "kimi-k31" => crate::dynamic::kimi::load(dir, o)?,
        "glm-dsa" | "glm-dsa-f8" | "glm-looped" | "ling" | "ling-looped" | "ling-released" | "mistral" | "mistral-released" | "axk2" | "longcat" | "longcat-lite" | "dots3" => {
            crate::dynamic::glm::load_plain(dir, o)?
        }
        "alice" => crate::dynamic::alice::load(dir, o)?,
        "inkling2" | "inkling2-mini" => crate::dynamic::inkling2::load(dir, o)?,
        "hunyuan" | "hy4" => crate::dynamic::hunyuan::load(dir, o)?,
        // (its experts at a lossy level, as its logits case: kestrel where penguin is asked)
        "glm" => crate::dynamic::glm::load(dir, &DynOpts { layout: Some(Layout::Tiered), ..o.clone() }, level_layout(level)?.unwrap_or(Layout::Int6))?,
        // (its experts at the level asked: the lossless one where none is)
        "nemotron" | "nemotron-puzzle" => crate::dynamic::nemotron::load(dir, o, level_layout(level)?.unwrap_or(Layout::Tiered))?,
        // (DeepSeek-V4 and V4.1: one loader of the compressed attention's lowering)
        "deepseek-v4" | "deepseek-v41" => crate::dynamic::deepseek_v4::load(dir, o)?,
        "qwen4x" | "qwen4x-s2" | "qwen4" => crate::dynamic::qwen4x::load(dir, o)?,
        "qwen4x-cb" | "qwen4x-rel" => qwen4x_cb_load(dir, o)?,
        "ernie" | "ernie-gguf" => crate::dynamic::ernie::load(dir, o)?,
        // (a family a description is the whole of, by its model's config: the dense loader runs every one, so a new case of one needs no line here)
        _ if crate::runtime::config::ModelConfig::load(dir).ok().and_then(|c| c.family()) == Some(crate::support::Family::Layers) => {
            crate::dynamic::dense::load(dir, o)?
        }
        other => {
            return err(format!(
                "{other}: gemma4, gemma4-kv, qwen35, qwen35-wide, qwen35moe, dense, muse, kimi, kimi-dsa, glm, glm-dsa, glm-dsa-f8, nemotron, nemotron-puzzle, deepseek-v4, deepseek-v41, qwen4x, qwen4x-s2, qwen4x-cb, qwen4x-rel, qwen4, ernie or a family of described layers"
            ))
        }
    })
}

/// The case's random model, made in a directory of its own and loaded.
pub(crate) fn random_dyn(case: &str, level: &str, tag: &str) -> Result<Dyn> {
    random_dyn_at(case, level, level_layout(level)?, tag, None)
}

/// `random_dyn` with its packs in `layout` (None: the GPU's choice) and a context of `ctx` tokens (None: the cases' 1,024).
pub(crate) fn random_dyn_at(case: &str, level: &str, layout: Option<Layout>, tag: &str, ctx: Option<usize>) -> Result<Dyn> {
    random_dyn_routed(case, level, layout, tag, ctx).map(|x| x.0)
}

/// `random_dyn_at`, and where the engine computes experts on the host (`host_experts`) its routers (`Routers`), read before the model's directory goes.
pub(crate) fn random_dyn_routed(case: &str, level: &str, layout: Option<Layout>, tag: &str, ctx: Option<usize>) -> Result<(Dyn, Option<Routers>)> {
    random_dyn_with(case, level, tag, &DynOpts { ctx: ctx.unwrap_or(1024), ..dyn_opts(layout) })
}

/// `random_dyn_routed` loaded with the options `o` (a plan's context, chunk and layout: `users_check --ctx plan`).
fn random_dyn_with(case: &str, level: &str, tag: &str, o: &DynOpts) -> Result<(Dyn, Option<Routers>)> {
    let dir = std::env::temp_dir().join(format!("glyd-{tag}-{case}-{}", std::process::id()));
    let o = o.clone();
    let e: Result<(Dyn, Option<Routers>)> = (|| {
        random_model(case, &dir)?;
        let e = load_dyn(case, &dir, &o, level)?;
        let r = routers_of(&dir, &e)?;
        Ok((e, r))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    e
}

/// The routers of the model in `dir` where `e` computes experts on the host (`Routers`), else none. Routers that cannot be read are said, and none are
/// given: a row past the bound then fails, as one whose choices no one saw.
fn routers_of(dir: &Path, e: &Dyn) -> Result<Option<Routers>> {
    if !host_experts(e) {
        return Ok(None);
    }
    match Routers::load(dir, e) {
        Ok(r) => Ok(Some(r)),
        Err(x) => {
            println!("the routers of {} could not be read ({}): a row past the kind's bound fails, its choices unjudged", dir.display(), x.msg);
            Ok(None)
        }
    }
}

/// The case's random model written to `dir` (`CASE+q4`: with its tables read by rows on the host stored at 4 bits, `tables_at_4_bits`).
pub(crate) fn random_model(case: &str, dir: &Path) -> Result<()> {
    let (case, q4) = q4_case(case);
    random_model_of(case, dir)?;
    if q4 {
        tables_at_4_bits(dir, &|_| true)?;
    }
    Ok(())
}

fn random_model_of(case: &str, dir: &Path) -> Result<()> {
    match case {
        "gemma4" => gemma4_random(dir),
        "gemma4-kv" => gemma4_kv_random(dir),
        "qwen35" => qwen35_random(dir),
        "qwen35-wide" => qwen35_wide_random(dir),
        "minicpm" => minicpm_random(dir),
        "minicpm-v" => minicpm_v_random(dir),
        "minicpm-ocr" => minicpm_ocr_random(dir),
        "glm-vl" => glm_vl_random(dir),
        "ling-vl" => ling_vl_random(dir),
        "intern-vl" => intern_vl_random(dir),
        "docling-vl" => docling_vl_random(dir),
        "cosmos-vl" => cosmos_vl_random(dir),
        "inkling2-vl" => inkling2_vl_random(dir),
        "step5-vl" => step5_vl_random(dir),
        "dots-vl" => dots_vl_random(dir),
        "kimi-vl" => kimi_vl_random(dir),
        "minimax-vl" => minimax_vl_random(dir),
        "unlimited-vl" => unlimited_vl_random(dir),
        "unlimited2-vl" => unlimited2_vl_random(dir),
        "qwen35moe" => qwen35moe_random(dir),
        "qwen35moe-st" => qwen35moe_stacked(dir, None),
        "dense" => dense_random(dir),
        "domynedge" => domynedge_random(dir),
        "granite-swa" => granite_swa_random(dir),
        "granite-moe" => granite_moe_random(dir),
        "granite" => granite_random(dir),
        "granite-speech" => granite_speech_random(dir),
        "granite-docling" => granite_docling_random(dir),
        "mellum" => mellum_random(dir),
        "dense-generic" => dense_generic_random(dir),
        "mellum-generic" => mellum_generic_random(dir),
        "lfm3" => lfm3_random(dir),
        "muse-glimmer" => muse_glimmer_random(dir),
        "flint" => flint_random(dir),
        "cohere2-moe" => cohere2_moe_random(dir),
        "north" => north_random(dir),
        "kolibri" => kolibri_random(dir),
        "apertus" => apertus_random(dir),
        "ricursive" => ricursive_random(dir),
        "mimo" => mimo_random(dir),
        "mimo-released" => mimo_released_random(dir),
        "minimax" => minimax_random(dir),
        "minimax-released" => minimax_released_random(dir),
        "cosmos" => cosmos_random(dir),
        "alpamayo-edge" => alpamayo_edge_random(dir),
        "alpamayo-super" => alpamayo_super_random(dir),
        "ling" => ling_random(dir),
        "ling-released" => ling_released_random(dir),
        "mistral" => mistral_random(dir),
        "mistral-vl" => mistral_vl_random(dir),
        "mistral-released" => mistral_released_random(dir),
        "alice" => alice_random(dir),
        "axk2" => axk2_random(dir),
        "dots3" => dots3_random(dir),
        "longcat" => longcat_random(dir),
        "longcat-lite" => longcat_lite_random(dir),
        "beam" => beam_random(dir),
        "nanbeige" => nanbeige_random(dir),
        "dory" => dory_random(dir),
        "modernbert" => modernbert_random(dir),
        "inkling" => inkling_random(dir),
        "inkling2" => inkling2_random(dir),
        "inkling2-mini" => inkling2_mini_random(dir),
        "hunyuan" => hunyuan_random(dir),
        "hy4" => hy4_random(dir),
        "hy4-vl" => hy4_vl_random(dir),
        "nemotron-vl" => nemotron_vl_random(dir),
        "retrieval-vl" => retrieval_vl_random(dir),
        "muse" => crate::muse_ref::random(dir),
        "kimi" => crate::kimi_ref::random(dir, 1, true, 8),
        "kimi-dsa" => crate::kimi_ref::random_dsa(dir),
        "glm" => crate::glm::random(dir, false, None),
        "glm-dsa" => glm_dsa_random(dir),
        "glm-dsa-f8" => glm_dsa_f8_random(dir),
        "nemotron" => crate::kcheck_nh::random(dir, 0, 16),
        "nemotron-puzzle" => crate::kcheck_nh::random_puzzle(dir),
        "deepseek-v4" => crate::dsv4_ref::random(dir, None),
        "deepseek-v41" => deepseek_v41_random(dir),
        "qwen4x" => qwen4x_random(dir),
        "qwen4x-s2" => qwen4x_s2_random(dir),
        "qwen4x-cb" => qwen4x_cb_random(dir),
        "qwen4x-rel" => qwen4x_release_random(dir),
        "ernie" => ernie_random(dir),
        // (any other case of the table by its own random model: a new case needs no line here)
        other => match cases().into_iter().find(|c| c.id == other).map(|c| c.weights) {
            Some(Weights::Random(make)) => make(dir),
            _ => err(format!(
                "{other}: gemma4, gemma4-kv, qwen35, qwen35-wide, qwen35moe, dense, muse, kimi, kimi-dsa, glm, glm-dsa, glm-dsa-f8, nemotron, nemotron-puzzle, deepseek-v4, deepseek-v41, qwen4x, qwen4x-s2, qwen4x-cb, qwen4x-rel, ernie or another random case of `cases` (each + q4: its tables on the host at 4 bits)"
            )),
        },
    }
}

/// The draft heads' cases' random models with their heads (`draftcheck`'s): the case's model to the bit and its MTP layer or DSpark drafter.
fn draft_model(case: &str, dir: &Path) -> Result<()> {
    match case {
        "qwen4x" => qwen4x_mtp_random(dir),
        "glm-dsa" => glm_dsa_mtp_random(dir, false),
        "glm-dsa-f8" => glm_dsa_mtp_random(dir, true),
        "deepseek-v4" => deepseek_v4_dspark_random(dir),
        "deepseek-v41" => deepseek_v41_random(dir),
        "qwen35" => qwen35_mtp_random(dir),
        other => err(format!("{other}: the draft heads' cases are qwen4x, glm-dsa, glm-dsa-f8, deepseek-v4, deepseek-v41 and qwen35")),
    }
}

/// The model of a draft head's case in `dir` drafting with its head `k` tokens a round, by its family's loader.
fn load_drafting_dyn(case: &str, dir: &Path, o: &DynOpts, k: usize) -> Result<Dyn> {
    match case {
        "qwen4x" => crate::dynamic::qwen4x::load_drafting(dir, o, crate::dynamic::qwen4x::experts_at(o.layout), k),
        "glm-dsa" | "glm-dsa-f8" => crate::dynamic::glm::load_plain_drafting(dir, o, k),
        "deepseek-v4" | "deepseek-v41" => crate::dynamic::deepseek_v4::load_drafting(dir, o, k, None),
        "qwen35" => crate::dynamic::qwen35::load_drafting(dir, o, k),
        other => err(format!("{other}: the draft heads' cases are qwen4x, glm-dsa, glm-dsa-f8, deepseek-v4, deepseek-v41 and qwen35")),
    }
}

/// `usercheck CASE --draft K [--users N] [--tokens T]`: the case's model with its draft head (`draft_model`) drafting K tokens a round, its greedy replies held to
/// the model's own alone (its engine without the head), token for token: each reply alone (`Gen::reply`, drafted), then through the scheduler (a drafted model
/// serves one sequence at a time, each of its decode steps a drafting round: `ModelStep::draft`), one prompt at a time and all of them asked at once.
fn users_drafted(case: &str, level: &str, users: usize, tokens: usize, k: usize) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let dir = std::env::temp_dir().join(format!("glyd-usercheck-draft-{case}-{}", std::process::id()));
    let o = DynOpts { ctx: 1024, ..dyn_opts(level_layout(level)?) };
    let r: Result<(Vec<Vec<u32>>, Dyn, Vec<Vec<u32>>)> = (|| {
        draft_model(case, &dir)?;
        let vocab = crate::runtime::describe::describe_dir(&dir)?.0.desc.vocab as u32;
        let prompts: Vec<Vec<u32>> = (0..users).map(|u| (0..5 + 29 * u as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect()).collect();
        let reply = Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: tokens,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        // (the model's own replies, its engine without the head)
        let mut plain = load_dyn(case, &dir, &o, level)?;
        let want = prompts.iter().map(|p| plain.reply(p, &reply, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?;
        drop(plain);
        Ok((want, load_drafting_dyn(case, &dir, &o, k)?, prompts))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let (want, mut e, prompts) = r?;
    let reply = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    println!(
        "{case} at {level}: drafting {k} tokens a round with its draft head, {users} prompts of {:?} tokens, {tokens} tokens each",
        prompts.iter().map(Vec::len).collect::<Vec<_>>()
    );
    let mut fails = 0usize;
    for (i, p) in prompts.iter().enumerate() {
        let got = e.reply(p, &reply, &mut |_| true)?.0;
        let ok = got == want[i];
        fails += !ok as usize;
        println!(
            "{} drafted reply {i} alone: {}",
            if ok { "PASS" } else { "FAIL" },
            if ok { "the model's own, token for token".into() } else { format!("{got:?} against {:?}", want[i]) }
        );
    }
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step of the drafted model")) };
    let mut s = Sched::new(step, slots).keeping(false);
    let mut ask = |ps: &[Vec<u32>]| -> Result<Vec<Vec<u32>>> {
        let mut rx = Vec::new();
        for p in ps {
            let (tx, r) = std::sync::mpsc::channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply.clone(),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx.push(r);
        }
        while !s.idle() {
            s.tick()?;
        }
        rx.iter()
            .map(|r| {
                let mut out = Vec::new();
                loop {
                    match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                        Ev::Token(t) => out.push(t),
                        Ev::Lp(_) | Ev::Progress(_) => {}
                        Ev::End(Ok(Finish::Length)) => return Ok(out),
                        Ev::End(f) => return err(format!("a sequence ended {f:?} before its {tokens} tokens")),
                    }
                }
            })
            .collect()
    };
    for (i, p) in prompts.iter().enumerate() {
        let got = ask(std::slice::from_ref(p))?.remove(0);
        let ok = got == want[i];
        fails += !ok as usize;
        println!(
            "{} through the scheduler, drafted, reply {i} alone: {}",
            if ok { "PASS" } else { "FAIL" },
            if ok { "the model's own, token for token".into() } else { format!("{got:?} against {:?}", want[i]) }
        );
    }
    let together = ask(&prompts)?;
    let same = together.iter().zip(&want).filter(|(a, b)| a == b).count();
    fails += prompts.len() - same;
    println!(
        "{} through the scheduler, drafted, {} prompts at once ({slots} sequence at a time): {same} of {} replies the model's own, token for token",
        if same == prompts.len() { "PASS" } else { "FAIL" },
        prompts.len(),
        prompts.len()
    );
    if fails > 0 {
        return err(format!("usercheck {case} --draft {k}: {fails} replies not the model's own"));
    }
    println!("PASS usercheck {case} --draft {k}");
    Ok(())
}

/// The random models `usercheck all --lookup` takes, a case of each family's layout (src/draft.rs).
pub const LOOKUP_CASES: &[&str] = &[
    "gemma4",
    "qwen35",
    "qwen35-wide",
    "qwen35moe",
    "minicpm",
    "dense",
    "domynedge",
    "granite-swa",
    "granite-moe",
    "granite",
    "mellum",
    "lfm3",
    "muse-glimmer",
    "flint",
    "cohere2-moe",
    "north",
    "kolibri",
    "apertus",
    "ricursive",
    "mimo",
    "minimax",
    "cosmos",
    "alpamayo-edge",
    "ling",
    "mistral",
    "alice",
    "axk2",
    "dots3",
    "longcat",
    "longcat-lite",
    "beam",
    "nanbeige",
    "dory",
    "inkling",
    "inkling2",
    "hunyuan",
    "hy4",
    "muse",
    "kimi",
    "kimi-dsa",
    "glm",
    "glm-dsa",
    "nemotron",
    "deepseek-v4",
    "qwen4x",
    "ernie",
];

/// `usercheck CASE --lookup [--users N] [--tokens T]` (CASE `all`: every case of `LOOKUP_CASES`): the case's random model drafted by prompt lookup (src/draft.rs,
/// `Dyn::set_lookup`), its greedy replies held to the model's own undrafted ones token for token: each prompt through the scheduler alone (each decode step a
/// round of drafts where the lookup finds any, matches of one token on), then all at once (held with GLYD_ENGINE_BATCH_PREFILL=0, else counted). Where drafts ride in
/// the rows of a step of several (`ModelStep::rides`) the replies at once are held to those of the same prompts at once with no drafts. The prompts repeat themselves, so that the lookup finds matches; the rounds, the drafts and those kept are printed. A model prompt lookup does not draft is said with why (`Dyn::lookup_refusal`), and passes:
/// it runs undrafted. Then a sampled reply (temperature 0.8, top-k 40) through the drafted scheduler, which must end at its length.
///
/// With `dir` (`--dir DIR`): the model in DIR at `level` in place of the random one, each prompt a stretch of the bench's passage and its first words again, which a
/// model goes on copying for a while and then leaves for its own words.
///
/// With `model` (`--draft-model`): the drafter a draft model (src/dynamic/draft_model.rs) of the case's random model loaded again at four bits (wren, its
/// level where the case has no wren: then its drafts are mostly kept), so that its drafts are the model's own tokens often and not always.
fn users_looked_up(case: &str, level: &str, users: usize, tokens: usize, model: bool, dir: Option<&Path>) -> Result<()> {
    if case == "all" {
        let mut failed = Vec::new();
        for c in LOOKUP_CASES {
            if let Err(e) = users_looked_up(c, level, users, tokens, model, None) {
                println!("FAIL {c}: {}", e.msg);
                failed.push(*c);
            }
        }
        return if failed.is_empty() { Ok(()) } else { err(format!("usercheck --lookup: {} failed: {failed:?}", failed.len())) };
    }
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    // (the tokens between two boundaries where states are kept)
    const BOUNDARY: usize = 64;
    let o = DynOpts { ctx: 2048, ..dyn_opts(level_layout(level)?) };
    let load = |chunk: usize| -> Result<Dyn> {
        match dir {
            Some(d) => load_dyn(case, d, &DynOpts { chunk, ..o }, level),
            None => Ok(random_dyn_with(case, level, "lookupcheck", &DynOpts { chunk, ..o })?.0),
        }
    };
    let mut e = load(o.chunk)?;
    // (the prompts are of lengths that one pass holds together (`sched::PROMPTS_TOGETHER`), where there are such: at once they are all read before a row decodes. One that is read
    // in the next pass is beside the rows of the others, as many as they drafted, and such a pass's rows are not their own passes' to the bit, whatever drafts)
    let length = |u: usize, by: usize| if dir.is_some() { 52 + by * u } else { 3 * (7 + by * u) + 3 };
    let words = |by: usize| (0..users).map(|u| length(u, by)).sum::<usize>();
    let by = (1..=if dir.is_some() { 9 } else { 5 }).rev().find(|&by| words(by) <= crate::sched::PROMPTS_TOGETHER).unwrap_or(1);
    let one_pass = words(by) <= crate::sched::PROMPTS_TOGETHER;
    if crate::dynamic::rides(e.desc()) {
        // (a pass that holds every prompt whole)
        let words = words(by);
        drop(e);
        e = load((words + users).next_power_of_two().max(o.chunk))?;
    }
    if let Some(why) = e.lookup_refusal() {
        println!("NOT DRAFTED {case} at {level}: {why}");
        return Ok(());
    }
    let vocab = e.desc().vocab as u32;
    // (each prompt a stretch of tokens said three times, then its first few again: a lookup finds the rest)
    let text = dir.map(|d| crate::tok::Tok::load(d)?.encode(crate::bench::PASSAGE)).transpose()?;
    let prompts: Vec<Vec<u32>> = (0..users)
        .map(|u| {
            if let Some(t) = &text {
                let part: Vec<u32> = (0..length(u, by) - 12).map(|i| t[(31 * u + i) % t.len()]).collect();
                return part.iter().chain(&part[..12]).copied().collect();
            }
            let part: Vec<u32> = (0..(7 + by * u) as u32).map(|i| 3 + (i * 7919 + u as u32 * 104_729) % (vocab - 3)).collect();
            part.iter().chain(&part).chain(&part).chain(&part[..3]).copied().collect()
        })
        .collect();
    let greedy = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    // (the model's own replies, undrafted)
    let want = prompts.iter().map(|p| e.reply(p, &greedy, &mut |_| true).map(|r| r.0)).collect::<Result<Vec<_>>>()?;
    // (matches of one token too: rounds at most steps, most of their drafts not kept, some kept, so that both ways of a round are run; or a draft model)
    let how = if model { "a draft model" } else { "prompt lookup" };
    if model {
        let d = match random_dyn_with(case, "wren", "draftcheck", &DynOpts { ctx: 1024, ..dyn_opts(level_layout("wren")?) }) {
            Ok((d, _)) => d,
            Err(x) => {
                println!("  {case}: no draft model at wren ({}): the model at {level} again", x.msg);
                random_dyn_with(case, level, "draftcheck", &o)?.0
            }
        };
        let dm = crate::dynamic::DraftModel::new(d, "the random model", vocab as usize, crate::dynamic::VERIFY_ROWS).map_err(Error)?;
        e.set_drafter(Some(Box::new(dm))).map_err(Error)?;
    } else {
        e.set_lookup(Some(crate::draft::PromptLookup { min: 1, max: 32 })).map_err(Error)?;
    }
    let (own_bits, states) = (e.rows_exact(), e.can_mark());
    let exact = own_bits && one_pass;
    if states {
        e.ask_state_every(BOUNDARY);
    }
    let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let rides = crate::sched::ModelStep::rides(&step).is_some();
    let mut s = Sched::new(step, slots).keeping(false);
    // (`wait`: the steps run between one prompt's coming and the next one's; 0, all at once. `salt`: the scope their blocks and states are named in)
    let ask = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, ps: &[Vec<u32>], reply: &Reply, wait: usize, salt: u64| -> Result<Vec<Vec<u32>>> {
        let mut rx = Vec::new();
        for p in ps {
            let (tx, r) = std::sync::mpsc::channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply.clone(),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx.push(r);
            for _ in 0..wait {
                s.tick()?;
            }
        }
        while !s.idle() {
            s.tick()?;
        }
        rx.iter()
            .map(|r| {
                let mut out = Vec::new();
                loop {
                    match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                        Ev::Token(t) => out.push(t),
                        Ev::Lp(_) | Ev::Progress(_) => {}
                        Ev::End(Ok(Finish::Length)) => return Ok(out),
                        Ev::End(f) => return err(format!("a sequence ended {f:?} before its {} tokens", reply.max_new)),
                    }
                }
            })
            .collect()
    };
    let mut ask_after = |ps: &[Vec<u32>], reply: &Reply, wait: usize| ask(&mut s, ps, reply, wait, 0);
    let mut fails = 0usize;
    for (i, p) in prompts.iter().enumerate() {
        let got = ask_after(std::slice::from_ref(p), &greedy, 0)?.remove(0);
        let ok = got == want[i];
        fails += !ok as usize;
        println!(
            "{} {case}: drafted by {how}, reply {i} alone: {}",
            if ok { "PASS" } else { "FAIL" },
            if ok { "the model's own, token for token".into() } else { format!("{got:?} against {:?}", want[i]) }
        );
    }
    // (at once: every reply the model's own where prompts run one a pass (GLYD_ENGINE_BATCH_PREFILL=0); with prompts together a reply may part from it at a
    // near tie whatever drafts (`users_check`), so counted)
    let one_a_pass = std::env::var_os("GLYD_ENGINE_BATCH_PREFILL").is_some_and(|v| v == "0");
    let undrafted = Reply { params: crate::sampler::Params { temperature: 0.0, no_draft: true, ..Default::default() }, ..greedy.clone() };
    let plain = ask_after(&prompts, &undrafted, 0)?;
    let together = ask_after(&prompts, &greedy, 0)?;
    let same = together.iter().zip(&want).filter(|(a, b)| a == b).count();
    if one_a_pass {
        fails += prompts.len() - same;
    }
    if rides {
        // (the prompts are read by one pass in both runs, and a step of 16 rows or fewer gives each row the bits of its own; experts' products take a step's rows
        // together, so there a reply may part at a near tie, as it may beside others with no drafts, and as any may where the prompts are too many for one pass)
        let own = together.iter().zip(&plain).filter(|(a, b)| a == b).count();
        if exact {
            fails += prompts.len() - own;
        }
        let held = match own == prompts.len() {
            true => "PASS",
            false if exact => "FAIL",
            false => "COUNTED",
        };
        println!("{held} {case}: {} prompts at once, their drafts in one pass: {own} of {} replies those at once with no drafts", prompts.len(), prompts.len());
        // (each prompt read beside the drafted rows of those before it: such a pass's rows are not their own passes' to the last bit, with drafts or without, so
        // both are counted against the model's own replies)
        let of = |got: Vec<Vec<u32>>| got.iter().zip(&want).filter(|(a, b)| a == b).count();
        let (bare, drafted) = (of(ask_after(&prompts, &undrafted, 5)?), of(ask_after(&prompts, &greedy, 5)?));
        println!(
            "COUNTED {case}: {} prompts one after another, beside those before them: {drafted} replies the model's own with drafts, {bare} with none",
            prompts.len()
        );
    }
    println!(
        "{} {case}: {} prompts at once{}: {same} of {} replies the model's own",
        if same == prompts.len() {
            "PASS"
        } else if one_a_pass {
            "FAIL"
        } else {
            "COUNTED"
        },
        prompts.len(),
        if one_a_pass { ", one a pass" } else { ", prompts together" },
        prompts.len()
    );
    let sampled = Reply { params: crate::sampler::Params { temperature: 0.8, top_k: 40, seed: 7, ..Default::default() }, ..greedy.clone() };
    let n = ask_after(&prompts[..1], &sampled, 0)?.remove(0).len();
    println!("PASS {case}: a sampled reply through the drafted scheduler, {n} tokens");
    let rode = s.stats.drafts;
    if rides {
        // (guessed from the replies with no drafts, one token in five another: rounds that keep all of their drafts, some and none, which a random model's own text seldom gives)
        s.knowing(prompts.iter().zip(&plain).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
        let got = ask(&mut s, &prompts, &greedy, 0, 0)?;
        s.knowing(Vec::new());
        let own = got.iter().zip(&plain).filter(|(a, b)| a == b).count();
        let (drafted, kept) = (s.stats.drafts[1] - rode[1], s.stats.drafts[2] - rode[2]);
        let ok = own == prompts.len() && kept > 0 && kept < drafted;
        fails += (exact && !ok) as usize;
        println!(
            "{} {case}: the same at once, guessed from those replies with one token in five another: {own} of {} replies the same, {kept} of {drafted} drafts kept",
            match (ok, exact) {
                (true, _) => "PASS",
                (false, true) => "FAIL",
                (false, false) => "COUNTED",
            },
            prompts.len()
        );
    }
    drop(s);
    if rides && states {
        let exact = own_bits;
        // (the states kept at boundaries: with drafts, those after a guessed row that is not the step's last too, which are to be the bytes the run without them keeps.
        // Prompts that end before the first boundary, read by one pass in both runs, so that every row after it is its own pass's; four of them, two boundaries each: the pool of
        // such copies holds both runs', `snaps::count`)
        let few: Vec<Vec<u32>> = prompts.iter().filter(|p| p.len() < BOUNDARY).take(4).cloned().collect();
        // (one scheduler for both: it holds the slots of the replies it keeps; each run names its blocks in a scope of its own, so neither finds the other's)
        let mut kept = Vec::new();
        let Some((slots, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, slots).keeping(true);
        for (salt, reply) in [(1u64, &undrafted), (2, &greedy)] {
            let got = ask(&mut s, &few, &Reply { max_new: 2 * BOUNDARY, ..reply.clone() }, 0, salt)?;
            // (the second run guesses from the first's replies, so that states are kept after drafts that were the model's own and gone back to after those that were not)
            s.knowing(few.iter().zip(&got).map(|(p, r)| p.iter().chain(r).copied().collect()).collect());
            kept.push(got);
        }
        let [_, guessed, right] = s.stats.drafts;
        drop(s);
        let read = |salt: u64, replies: Vec<Vec<u32>>| -> Result<Vec<_>> {
            let of = |(p, r): (&Vec<u32>, Vec<u32>)| {
                let all: Vec<u32> = p.iter().chain(&r).copied().collect();
                let keys = crate::kv::block_names(crate::kv::block_root(salt), &all);
                Ok((e.kept_states(&keys, BOUNDARY)?, r))
            };
            few.iter().zip(replies).map(of).collect()
        };
        let kept = kept.into_iter().zip(1..).map(|(r, salt)| read(salt, r)).collect::<Result<Vec<_>>>()?;
        let (mut held, mut same) = (0, 0);
        for ((a, ra), (b, rb)) in kept[0].iter().zip(&kept[1]).filter(|(a, b)| a.1 == b.1 || !exact) {
            for (x, y) in a.iter().zip(b).filter_map(|(x, y)| x.as_ref().zip(y.as_ref())) {
                (held, same) = (held + 1, same + (x == y && ra == rb) as usize);
            }
        }
        let ok = held > 0 && same == held && right > 0;
        if exact {
            fails += !ok as usize;
        }
        let word = if ok {
            "PASS"
        } else if exact {
            "FAIL"
        } else {
            "COUNTED"
        };
        println!(
            "{word} {case}: the states kept at {held} boundaries of {} replies, {same} of them those kept with no drafts, byte for byte ({right} of {guessed} drafts kept)",
            few.len()
        );
    }
    let own = e.lookup_stats();
    let (rounds, drafted, kept) = (own.0 + rode[0], own.1 + rode[1], own.2 + rode[2]);
    println!("  {case}: {rounds} rounds of drafts by {how}, {drafted} tokens drafted, {kept} kept");
    let flag = if model { "--draft-model" } else { "--lookup" };
    if fails > 0 {
        return err(format!("usercheck {case} {flag}: {fails} replies not the model's own"));
    }
    if rounds == 0 {
        return err(format!("usercheck {case} {flag}: no round was drafted"));
    }
    println!("PASS usercheck {case} {flag}");
    Ok(())
}

/// The plan `serve` makes of the case's random model at `level` on this GPU for `users` sequences, its draft model off (`plan::planned`): the plan the load takes,
/// its context, prompt chunk, layout, sequences and their bytes; or why it gives none (a refusal is the planner's word that it would not load).
/// The plan `serve DIR --users N` makes of the dynamic route's model in `dir` on this machine (src/cli.rs `dynamic_plan`, what `serve` loads), with the run's flags:
/// `usercheck --dir DIR --ctx plan`'s.
/// The plan `serve DIR --users N` makes of the model in `dir` on this machine (the dynamic route's: it spreads the model) and the GPU it loads its first
/// layers on, which the check loads it on and reads the memory of.
fn planned_dir(dir: &Path, users: usize) -> Result<(crate::plan::LoadPlan, i32)> {
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let family = crate::dynamic::split::family(&text).ok_or_else(|| Error(format!("{}: not a model of the dynamic route", dir.display())))?;
    let words = ["serve".to_string(), dir.display().to_string(), "--users".into(), users.to_string()];
    let lp = crate::cli::dynamic_plan(&crate::args::Args::from(words), &crate::cli::short_name(&dir.display().to_string()), family, dir, false)
        .map(|p| p.3)
        .map_err(|r| Error(format!("the planner: {} ({})", r.what, r.fix)))?;
    let gpu = lp.first_gpu(None);
    Ok((lp, gpu))
}

/// The plan `serve` makes of the random `case` model at `level` for `users` on this machine, and the GPU it loads on (`LoadPlan::first_gpu`: the one with the
/// most free memory where one holds it, as `run` and `serve` load it), which the check loads it on and reads the memory of (it took GPU 0 for both, and a plan
/// of GPU 1 on a machine of two was loaded there, read 0 MiB taken on GPU 0 and launched GPU 0's kernels: 2026-11-26).
fn planned_for(case: &str, level: &str, users: usize) -> Result<(crate::plan::LoadPlan, i32)> {
    let dir = std::env::temp_dir().join(format!("glyd-planned-{case}-{}", std::process::id()));
    let got = (|| -> Result<(crate::plan::LoadPlan, i32)> {
        random_model(case, &dir)?;
        let words = ["serve".to_string(), format!("{}:{level}", dir.display()), "--users".into(), users.to_string(), "--no-draft".into()];
        let f = crate::plan::planned(&crate::args::Args::from(words)).map_err(|r| Error(format!("the planner: {}", r.what)))?;
        if let Some(r) = f.refusal {
            return err(format!("the planner refuses the random {case} model at {level} for {users} users: {}", r.what));
        }
        let c = f.plan.chosen.ok_or_else(|| Error(format!("the planner chose no plan for the random {case} model")))?;
        c.load
            .filter(|l| l.context > 0)
            .map(|l| {
                let gpu = l.first_gpu(c.placement.as_ref());
                (l, gpu)
            })
            .ok_or_else(|| Error(format!("the planner has no plan of the loader for the random {case} model (an estimate alone): {}", f.plan.notes.join("; "))))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    got
}

/// `wrapsave DIR` (development, #614): a save of the Qwen3.5 layout's text model (a glyd-v7 directory `pack` made of a random `qwen35` model, its names the
/// causal model's, `model.layers.*`) given the config of a release with a vision tower, whose wrapper names the text model `model.language_model.*`: the form
/// glyd 0.29's packer published glyd/Qwen3.8-27B-kestrel in. Its config.json is rewritten in place; the save's tensors are as they were.
pub fn wrap_save(a: &crate::args::Args) -> Result<()> {
    let dir = Path::new(a.need(1, "DIR")?);
    if !crate::qwen35::saved_causal(dir) {
        return err(format!("{}: not a save whose glyd.json names the causal model's tensors (model.layers.*)", dir.display()));
    }
    let path = dir.join("config.json");
    let mut text: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?).map_err(|e| Error(e.to_string()))?;
    let t = text.as_object_mut().ok_or_else(|| Error("config.json: not an object".into()))?;
    if t.get("model_type").and_then(|v| v.as_str()) != Some("qwen3_5_text") {
        return err(format!("{}: not the Qwen3.5 layout's text model (model_type qwen3_5_text)", path.display()));
    }
    t.remove("architectures");
    let tie = t.get("tie_word_embeddings").cloned().unwrap_or(false.into());
    let wrapped = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": text,
        "vision_config": {"model_type": "qwen3_5", "depth": 2, "hidden_size": 64},
        "tie_word_embeddings": tie,
    });
    std::fs::write(&path, serde_json::to_string_pretty(&wrapped).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    println!("{}: config.json the release's with its vision tower; the save names the causal model", dir.display());
    Ok(())
}

/// `splitcheck CASE [--dir DIR] [--split CUT,..] [--devices GPU,..] [--level L | --layout mma12] [--tokens T] [--mode M] [--tables] [--decoded]` (development): the case's random model
/// (`--dir`: the model `logitsmodel` made in DIR, kept)
/// on the dynamic route as `run` opens it (`split::open`: its family's loader, any family of that route; the expert cache's case, `qwen4x-cb`, its pack in an
/// expert cache a stage, its misses as `--mode` says: `split_open`), once on one GPU and once with its layers cut into stages (by default before the layer a stage
/// may begin at nearest its middle,
/// both stages on GPU 0 or on the two `--devices` names: the hand-over through host memory checked on a machine with one GPU). A prompt of 24 tokens and one
/// past two chunks (150), each then T greedy steps fed the one-GPU run's tokens: every pass's logits the same bits both ways; and each prompt's greedy reply
/// through the scheduler with the log-probabilities a server sends (the token's and its 5 likeliest): every one the same bits both ways. `--tables`: the one-GPU run with its
/// tables read by rows on the GPU (src/dynamic/tables.rs `force`), the other with them where its description holds them (on the host: refused where none
/// is), on one GPU unless `--split` cuts it: the rows copied up are the GPU's rows. `--decoded` (a case whose tables are at 4 bits: `CASE+q4`, `qwen4x-rel`):
/// the one-GPU run on the same model with those tables as the bf16 rows they decode to (`tables_decoded`), on one GPU unless `--split` cuts the other: the
/// rows decoded as they are gathered are the bf16 table's. The long prompt's chunks are queued through the stages (`Split::pass`, #197): a cut run holds more
/// than one job in flight at once, unless a development build's GLYD_SPLIT_QUEUE=0 holds them one at a time. `--users N` (#614): N prompts of 5 to 208 tokens
/// at once through the scheduler on the stages, each sequence's rows its own jobs, each greedy reply the one-GPU run's reply alone, token for token.
pub fn split_check(a: &crate::args::Args) -> Result<()> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let tokens: usize = a.num("tokens", 12usize)?;
    let mode =
        a.flag("mode").map_or(Some(crate::offload::Mode::Cpu), crate::offload::Mode::parse).ok_or_else(|| Error("--mode: copy, cpu, split or auto".into()))?;
    // (`--dir DIR`: a model made before, kept after)
    let given = a.flag("dir").map(std::path::PathBuf::from);
    let dir = given.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("glyd-splitcheck-{}-{}", case.replace('+', "-"), std::process::id())));
    let bf16 = std::env::temp_dir().join(format!("glyd-splitcheck-{}-{}.decoded", case.replace('+', "-"), std::process::id()));
    let decoded = a.has("decoded");
    if given.is_some() && decoded {
        return err("--dir and --decoded: the one-GPU run of --decoded is a random model made here");
    }
    let r = (|| -> Result<()> {
        if given.is_none() {
            random_model(case, &dir)?;
        }
        // (--decoded: the same model again, its tables at 4 bits written as the bf16 rows they decode to, for the one-GPU run)
        if decoded {
            random_model(case, &bf16)?;
            if tables_decoded(&bf16)? == 0 {
                return err(format!("{case}: its checkpoint holds no table at 4 bits (--decoded compares it with its bf16 rows)"));
            }
        }
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(e.to_string()))?;
        if crate::dynamic::split::family(&text).is_none() && !crate::dynamic::split::dense_layers(&crate::runtime::config::ModelConfig::parse(&text)?) {
            return err(format!("{case}: its family is not on the dynamic route, nor of the dense lowering's layers (`run` cuts no layers of it)"));
        }
        let config = |k: &str| crate::dynamic::split::config_num(&text, k).unwrap_or(0);
        let (nl, vocab) = (config("num_hidden_layers"), config("vocab_size"));
        let tables = a.has("tables");
        let hosted = crate::dynamic::tables::host_names(&crate::runtime::config::ModelConfig::parse(&text)?).len();
        if tables && hosted == 0 {
            return err(format!("{case}: its description holds no table on the host (--tables compares the two places)"));
        }
        // (no cut asked: before the middle layer, on the two GPUs `--devices` names, else both on GPU 0; with --tables or --decoded, none)
        let (cuts, devices) = match crate::dynamic::split::split_args(a)? {
            (c, d) if c.is_empty() && (tables || decoded) => (c, d[..1].to_vec()),
            // (the layer a stage may begin at nearest the middle: `stage_starts`, a layer that takes the picks or a part of one before it is none)
            (c, d) if c.is_empty() => {
                let starts = crate::plan::sizing::stage_starts(&crate::runtime::config::ModelConfig::parse(&text)?, nl);
                let cut = (1..nl).filter(|&l| starts.get(l).copied().unwrap_or(true)).min_by_key(|&l| l.abs_diff(nl / 2)).unwrap_or(nl / 2);
                (vec![cut], if d.len() == 2 { d } else { vec![0, 0] })
            }
            x => x,
        };
        // (penguin's packs in the smallest layout, or the 12-bit one with --layout mma12, as an HBM GPU's plan holds them)
        let o = dyn_opts(a.layout()?.or(level_layout(level)?).or(Some(Layout::Tiered)));
        let (short, _, long) = standard_tokens(vocab);
        let prompts = [short, long];
        // (each pass's logits, a prompt after the other in one sequence each, the steps fed `feed` where given, else the run's own greedy tokens; then each prompt's
        // greedy reply through the scheduler, with the log-probabilities a server sends: the token's and its 5 likeliest's)
        type Served = Vec<(Vec<u32>, Vec<crate::sampler::Lp>)>;
        let run = |dir: &Path, cuts: &[usize], devices: &[i32], feed: Option<&[u32]>| -> Result<(Vec<Vec<f32>>, Vec<u32>, Served)> {
            let mut e = split_open(case, mode, dir, &o, cuts, devices)?;
            let (mut rows, mut fed) = (Vec::new(), Vec::new());
            for prompt in &prompts {
                e.reset()?;
                let mut s = e.prefill(prompt)?;
                rows.push(e.logits()?);
                for _ in 0..tokens {
                    let t = feed.map_or(s.token, |f| f[fed.len()]);
                    fed.push(t);
                    s = e.step(t)?;
                    rows.push(e.logits()?);
                }
            }
            let served = prompts.iter().map(|p| crate::dynamic::split::served(&mut e, p, tokens, Some(5))).collect::<Result<Served>>()?;
            Ok((rows, fed, served))
        };
        crate::dynamic::tables::force(tables.then_some(crate::runtime::kinds::TableAt::Gpu));
        let one = run(if decoded { &bf16 } else { &dir }, &[], &devices[..1], None);
        crate::dynamic::tables::force(None);
        let (one, fed, one_lp) = one?;
        let (staged, _, staged_lp) = run(&dir, &cuts, &devices, Some(&fed))?;
        let differ: Vec<usize> = (0..one.len()).filter(|&i| one[i].iter().map(|x| x.to_bits()).ne(staged[i].iter().map(|x| x.to_bits()))).collect();
        // (a served token's log-probabilities to the bit: the token, its log-probability, and each of the likeliest tokens and theirs)
        let bits = |l: &crate::sampler::Lp| (l.token, l.logprob.to_bits(), l.top.iter().map(|&(t, x)| (t, x.to_bits())).collect::<Vec<_>>());
        let lps: usize = one_lp.iter().map(|(_, l)| l.len()).sum();
        let lp_differ = one_lp
            .iter()
            .zip(&staged_lp)
            .map(
                |((ta, la), (tb, lb))| {
                    if ta != tb || la.len() != lb.len() {
                        la.len().max(lb.len())
                    } else {
                        la.iter().zip(lb).filter(|(x, y)| bits(x) != bits(y)).count()
                    }
                },
            )
            .sum::<usize>();
        println!(
            "{case} at {level}{}{}{}: {nl} layers, cut before {cuts:?} on GPUs {devices:?}; {} passes (prompts of {} and {}, {tokens} steps after each), {} with logits that differ from the one-GPU run's; \
             {lps} served tokens' log-probabilities (the token's and its 5 likeliest, through the scheduler), {lp_differ} not the one-GPU run's bits",
            if cached(case) { format!(", the expert cache's misses by {}", mode.name()) } else { String::new() },
            if tables { format!(", its tables read by rows ({hosted} tensors) on the GPU in the one-GPU run and on the host in the other") } else { String::new() },
            if decoded { ", its tables at 4 bits in the other run and the bf16 rows they decode to in the one-GPU run" } else { "" },
            one.len(),
            prompts[0].len(),
            prompts[1].len(),
            differ.len()
        );
        if !differ.is_empty() {
            return err(format!("{case}: the passes {differ:?} differ between one GPU and the stages"));
        }
        if lp_differ > 0 || lps == 0 {
            return err(format!("{case}: {lp_differ} of {lps} served tokens' log-probabilities differ between one GPU and the stages"));
        }
        // (the stages' queue: the long prompt's chunks in flight at once, more than one, where there are stages and the queue is not held to one)
        let flight = crate::dynamic::split::IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed);
        let held = crate::tune!("GLYD_SPLIT_QUEUE").as_deref() == Some("0");
        println!("{case}: up to {flight} jobs in flight at once through the stages{}", if held { " (GLYD_SPLIT_QUEUE=0: one at a time)" } else { "" });
        if !cuts.is_empty() && !held && flight < 2 {
            return err(format!("{case}: the long prompt's chunks went through the stages one at a time (up to {flight} in flight)"));
        }
        let users: usize = a.num("users", 1usize)?;
        if users > 1 {
            let prompts: Vec<Vec<u32>> =
                (0..users).map(|k| (0..5 + 29 * (k % 8)).map(|i| 3 + ((i * 7919 + k * 104_729) % (vocab.max(4) - 3)) as u32).collect()).collect();
            let alone: Vec<Vec<u32>> = {
                let mut e = split_open(case, mode, &dir, &o, &[], &devices[..1])?;
                prompts.iter().map(|p| crate::dynamic::split::served(&mut e, p, tokens, None).map(|x| x.0)).collect::<Result<_>>()?
            };
            let mut e = split_open(case, mode, &dir, &o, &cuts, &devices)?;
            // (stages whose last drafts with a head of the model run one sequence at a time: its rounds are one sequence's)
            if matches!(&e, crate::dynamic::split::Run::Split(s) if s.drafting()) {
                println!("{case}: its last stage drafts with a head of the model, so its stages hold one sequence; --users {users} is not checked");
                return Ok(());
            }
            let (held, together) = crate::dynamic::split::served_many(&mut e, &prompts, tokens, users)?;
            let same = alone.iter().zip(&together).filter(|(x, y)| x == y).count();
            println!(
                "{} {case}: {users} prompts at once through the scheduler on the stages ({held} sequences held at once): {same} of {users} replies the one-GPU reply alone, token for token",
                if same == users && held == users { "PASS" } else { "FAIL" }
            );
            if held != users {
                return err(format!("{case}: the stages held {held} sequences, where {users} were asked for"));
            }
            if same < users {
                let first = (0..users).find(|&i| alone[i] != together[i]).unwrap_or(0);
                return err(format!(
                    "{case}: {} of {users} replies differ; prompt {first}: alone {:?}, at once {:?}",
                    users - same,
                    alone[first],
                    together[first]
                ));
            }
        }
        Ok(())
    })();
    if given.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&bf16);
    r
}

/// Whether the case's experts are a codes pack's in the expert cache (`qwen4x-cb`, the release's form `qwen4x-rel`).
fn cached(case: &str) -> bool {
    matches!(q4_case(case).0, "qwen4x-cb" | "qwen4x-rel")
}

/// The case's random model as `splitcheck` opens it: on the dynamic route by its family's loader (`split::open`), or for the expert cache's case (`qwen4x-cb`)
/// its pack in an expert cache a stage (`dynamic::qwen4x::open_cached`, the case's places a layer each), its misses served as `mode` says (the host computes
/// them in `cpu`, the case's own; `copy` copies each into a place first); on one GPU where `cuts` is empty.
fn split_open(case: &str, mode: crate::offload::Mode, dir: &Path, o: &DynOpts, cuts: &[usize], devices: &[i32]) -> Result<crate::dynamic::split::Run> {
    if cached(case) {
        let mut k = qwen4x_cb_caching(dir);
        k.offload.mode = mode;
        return crate::dynamic::qwen4x::open_cached(dir, o, &k, cuts, devices);
    }
    crate::dynamic::split::open(dir, o, cuts, devices)
}

/// `twomodels [A B] [--level L] [--tokens T]` (R16: two models in one process): two cases' random models (gemma4 and qwen35 unless named) loaded on this GPU in this process, each with a scheduler
/// in a runtime context of its own. Each of three prompts is replied to by each model alone (`reply`: the reference), then by both at once, their schedulers' rounds one after the other on
/// this thread, so that a step of one model runs between two steps of the other. Every reply is its reference, token for token, and each context counts its own model's prompt tokens and
/// not the other's.
pub fn two_models_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::runtime::context::Context;
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::Arc;
    let (ca, cb) = (a.pos.get(1).map_or("gemma4", String::as_str), a.pos.get(2).map_or("qwen35", String::as_str));
    let level = a.flag("level").unwrap_or("penguin");
    let tokens: usize = a.num("tokens", 16usize)?;
    let (mut ea, mut eb) = (random_dyn(ca, level, "twomodels-a")?, random_dyn(cb, level, "twomodels-b")?);
    let reply = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let prompts = |vocab: u32, seed: u32| -> Vec<Vec<u32>> {
        (0..3u32).map(|k| (0..7 + 23 * k).map(|i| 3 + (i * 7919 + (k + seed) * 104_729) % (vocab - 3)).collect()).collect()
    };
    let (pa, pb) = (prompts(ea.desc().vocab as u32, 1), prompts(eb.desc().vocab as u32, 5));
    let alone = |e: &mut Dyn, ps: &[Vec<u32>]| -> Result<Vec<Vec<u32>>> { ps.iter().map(|p| e.reply(p, &reply, &mut |_| true).map(|r| r.0)).collect() };
    let (ra, rb) = (alone(&mut ea, &pa)?, alone(&mut eb, &pb)?);
    let (Some((_, sa)), Some((_, sb))) = (ea.as_step(1)?, eb.as_step(1)?) else { return err(format!("{ca} or {cb}: no scheduler's step")) };
    let (rt_a, rt_b) = (Context::new(), Context::new());
    let before = Context::process().sched[0].load(Relaxed);
    let (mut sa, mut sb) = (Sched::new(sa, 1).in_context(rt_a.clone()), Sched::new(sb, 1).in_context(rt_b.clone()));
    let submit = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, p: &[u32]| {
        let (tx, rx) = std::sync::mpsc::channel();
        s.submit(Submit {
            prompt: p.to_vec(),
            reply: reply.clone(),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            salt: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        rx
    };
    let collect = |r: &std::sync::mpsc::Receiver<Ev>| -> Result<Vec<u32>> {
        let mut out = Vec::new();
        loop {
            match r.recv().map_err(|_| Error("a scheduler dropped a sequence".into()))? {
                Ev::Token(t) => out.push(t),
                Ev::Lp(_) | Ev::Progress(_) => {}
                Ev::End(Ok(Finish::Length)) => return Ok(out),
                Ev::End(f) => return err(format!("a sequence ended {f:?} before its {tokens} tokens")),
            }
        }
    };
    let (mut fails, mut rounds) = (0, [0usize; 2]);
    for k in 0..3 {
        let (xa, xb) = (submit(&mut sa, &pa[k]), submit(&mut sb, &pb[k]));
        // (a round of one model, then a round of the other, until both are done)
        while !sa.idle() || !sb.idle() {
            if !sa.idle() {
                sa.tick()?;
                rounds[0] += 1;
            }
            if !sb.idle() {
                sb.tick()?;
                rounds[1] += 1;
            }
        }
        for (name, got, want) in [(ca, collect(&xa)?, &ra[k]), (cb, collect(&xb)?, &rb[k])] {
            let same = got == *want;
            fails += !same as usize;
            println!(
                "{} {name}, prompt {k} beside the other model: {}",
                if same { "PASS" } else { "FAIL" },
                if same { "the reply alone, token for token".into() } else { format!("{got:?} against {want:?}") }
            );
        }
    }
    // each context counts its own model's prompts
    let total = |ps: &[Vec<u32>]| ps.iter().map(Vec::len).sum::<usize>() as u64;
    let (na, nb) = (rt_a.sched[0].load(Relaxed), rt_b.sched[0].load(Relaxed));
    let own = na == total(&pa) && nb == total(&pb) && Context::process().sched[0].load(Relaxed) == before;
    println!(
        "{} the contexts' figures: {na} prompt tokens of {ca} ({} sent), {nb} of {cb} ({} sent); rounds {} and {}",
        if own { "PASS" } else { "FAIL" },
        total(&pa),
        total(&pb),
        rounds[0],
        rounds[1]
    );
    fails += !own as usize;
    if fails > 0 {
        return err(format!("twomodels {ca} {cb}: {fails} failed"));
    }
    println!("twomodels {ca} {cb}: PASS");
    Ok(())
}

/// One logits row against the reference's: the logits that differ, the largest difference, KL(reference || this) of their softmaxes, and whether the largest logit is the same token's.
/// A KL that is not a number (a logit that is not one) stays one.
fn row_diff(want: &[f32], got: &[f32]) -> (usize, f32, f64, bool) {
    let differ = want.iter().zip(got).filter(|(a, b)| a.to_bits() != b.to_bits()).count() + want.len().abs_diff(got.len());
    let max = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let (lw, lg) = (lse_of(want), lse_of(got));
    let kl: f64 = want.iter().zip(got).map(|(&a, &b)| ((a as f64 - lw).exp()) * ((a as f64 - lw) - (b as f64 - lg))).sum();
    let top = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0);
    (differ, max, if kl.is_nan() { kl } else { kl.max(0.0) }, top(want) == top(got))
}

/// A row's lead: its largest logit less its second.
fn lead_of(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in l {
        if x > a {
            (a, b) = (x, a);
        } else if x > b {
            b = x;
        }
    }
    a - b
}

/// The kind's lossless bound (the experts kind's fixtures': KL mean, max) a row run beside others is held to against the row alone where the engine computes
/// experts on the host (`host_experts`), its best token the same wherever the alone row's lead clears `CLEAR_LEAD`.
pub const BESIDE_KL: (f64, f64) = (1e-4, 2.5e-4);

/// Whether the engine's blocks of experts have the host compute pairs of a call: an expert cache whose mode gives the host its misses (cpu, split, auto; the
/// codebook cache's misses). The host and the GPU sum a pair in different orders, and which share of a call the host takes turns on what shares the call and on
/// the places' state, so a row's last bits turn on the rows beside it and on the calls before it. There the batch checks (`usercheck` with prompts one a pass,
/// `keepcheck`, `roundcheck`) hold a row beside others to the row alone at the kind's lossless bound (`Beside::held`), not bit for bit; everywhere else (every
/// expert on the GPU, copy mode, resident) bit for bit (the rule since 2026-11-25).
pub(crate) fn host_experts(e: &Dyn) -> bool {
    e.stores().iter().any(|s| s.wants_cpu())
}

/// Rows run beside others (or after other calls, or in other passes) against the same rows alone, as (alone, beside) pairs of whole rows of logits: the logits
/// that differ, the largest difference, the KL (alone || beside) over the whole vocabulary at most and on average, the rows whose alone lead clears `CLEAR_LEAD`
/// and those of them whose best token is the same, and whether every logit is a number.
#[derive(Clone, Debug, Default)]
pub(crate) struct Beside {
    pub rows: usize,
    pub logits: usize,
    pub differ: usize,
    pub max: f32,
    pub kl_max: f64,
    pub kl_mean: f64,
    pub clear: usize,
    pub top_same: usize,
    /// The rows whose best token is the same, of all of them.
    pub top_all: usize,
    pub finite: bool,
}

impl Beside {
    pub(crate) fn of(pairs: &[(&[f32], &[f32])]) -> Beside {
        let mut b = Beside { rows: pairs.len(), finite: true, ..Default::default() };
        let mut sum = 0f64;
        for (w, g) in pairs {
            let (differ, max, kl, top) = row_diff(w, g);
            b.logits += w.len();
            b.differ += differ;
            b.max = b.max.max(max);
            b.finite &= kl.is_finite() && g.iter().all(|x| x.is_finite());
            b.kl_max = if kl.is_nan() { kl } else { b.kl_max.max(kl) };
            sum += kl;
            b.top_all += top as usize;
            if lead_of(w) > CLEAR_LEAD {
                b.clear += 1;
                b.top_same += top as usize;
            }
        }
        b.kl_mean = sum / pairs.len().max(1) as f64;
        b
    }

    /// Within the kind's lossless bound (`BESIDE_KL`), the best token the same at every clear lead.
    pub(crate) fn bound(&self) -> bool {
        self.finite && self.kl_max <= BESIDE_KL.1 && self.kl_mean <= BESIDE_KL.0 && self.top_same == self.clear
    }

    /// Held as the engine allows: bit for bit, or the kind's bound where it computes experts on the host (`host_experts`).
    pub(crate) fn held(&self, host: bool) -> bool {
        if host {
            self.bound()
        } else {
            self.finite && self.differ == 0
        }
    }

    /// What it found, in words: the logits that differ and the largest difference, the KL, the best tokens; where `host`, why the bits are not held and whether the
    /// kind's bound is.
    pub(crate) fn words(&self, host: bool) -> String {
        let mut s = format!(
            "{} of {} logits differ, the largest by {:e}, KL at most {:e} (mean {:e}), the largest logit the same token's in {} of {} (where the lead clears {CLEAR_LEAD}: {} of {})",
            self.differ, self.logits, self.max, self.kl_max, self.kl_mean, self.top_all, self.rows, self.top_same, self.clear
        );
        if !self.finite {
            s += "; a logit is not a number";
        }
        if host {
            s += &format!(
                "; experts computed on the host: bits not held, the kind's bound {} (KL mean <= {:e}, max <= {:e}, the best token the same where the lead clears {CLEAR_LEAD})",
                if self.bound() { "held" } else { "NOT held" },
                BESIDE_KL.0,
                BESIDE_KL.1
            );
        }
        s
    }
}

/// Each mixture-of-experts layer's router as the description reads it (its matrix, hash table and choice bias, f32, from the checkpoint), by the executor's layer
/// number: what a check measures a choice of experts by on an engine's own router input (`ffn::route_of`). Loaded only where the engine computes experts on the
/// host, for the batch checks' choices apart (`Judge`).
pub(crate) struct Routers(BTreeMap<usize, (crate::runtime::kinds::Moe, crate::runtime::reference::Params)>);

impl Routers {
    /// The routers of the model in `dir`, keyed by the layers of `e`'s description whose operations hold a block of experts (in order, the description's
    /// mixture-of-experts blocks in order).
    pub(crate) fn load(dir: &Path, e: &Dyn) -> Result<Routers> {
        Routers::of(dir, &e.desc().layers)
    }

    /// `load` of an engine whose description's layers are `lowered`: each of its layers with a block of experts, in order, the description's blocks of
    /// experts as the layers run (`Described::order`: a looped run's again for each later pass, as its lowering lists its layers), each one's router the
    /// roles of the block that owns its experts (`kinds::experts_owner`: a bank's holder, a looped run's first pass).
    pub(crate) fn of(dir: &Path, lowered: &[Vec<crate::dynamic::Op>]) -> Result<Routers> {
        use crate::runtime::kinds::{Body, Ffn};
        use crate::runtime::reference::{model, Params};
        let (desc, label) = crate::runtime::describe::describe_dir(dir)?;
        let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
        let src = |n: &str| model::checkpoint_tensor(&ck, n);
        let layers: Vec<usize> =
            lowered.iter().enumerate().filter(|(_, ops)| ops.iter().any(|op| matches!(op, crate::dynamic::Op::Moe(_)))).map(|x| x.0).collect();
        let order = desc.order();
        let mut blocks = Vec::new();
        for (at, &(b, _)) in order.iter().enumerate() {
            let Body::Ffn(Ffn::Moe(m)) = &desc.desc.blocks[b].body else { continue };
            let owner = crate::runtime::kinds::experts_owner(&order, &desc.desc.blocks, at).map(|o| order[o].0);
            let roles = owner.and_then(|o| desc.blocks.get(o)).ok_or_else(|| Error(format!("{label}: block {b}: no block owns its experts")))?;
            let mut p = Params::new();
            for (role, src_of) in
                roles.iter().filter(|(r, _)| matches!(r.as_str(), "router" | "router_bias" | "router_a" | "router_b" | "hash" | "choice_bias"))
            {
                let (shape, v) = model::load(&src, role, src_of).map_err(|e| e.context(&label))?;
                p.put(role, &shape, v);
            }
            blocks.push((m.clone(), p));
        }
        if blocks.len() != layers.len() {
            return err(format!("{label}: {} blocks of experts in the description, {} layers of the executor's with experts", blocks.len(), layers.len()));
        }
        Ok(Routers(layers.into_iter().zip(blocks).collect()))
    }

    /// How far apart choices `own` and `other` of one token are on the router input `x` of layer `layer` (`ffn::margin_between` on its ranks, unsigned); a
    /// hash-routed layer's choice is the token's, never a tie (infinite).
    fn margin(&self, layer: usize, x: &[f32], own: &[usize], other: &[usize]) -> Result<f32> {
        let (m, p) = self.0.get(&layer).ok_or_else(|| Error(format!("layer {layer}: no router of a block of experts")))?;
        if m.router.hash {
            return Ok(f32::INFINITY);
        }
        let r = crate::runtime::reference::ffn::route_of(m, p, x, 0, None)?;
        Ok(crate::runtime::reference::ffn::margin_between(&r.rank, own, other).abs())
    }
}

/// A sequence's history of discrete choices as a check takes it from a step (`ModelStep::row_choices`), position by position from its first token: each
/// position's choices (an indexer's picks, a router's experts, a layer each), empty where none was seen.
pub(crate) type Hist = Vec<Vec<crate::dynamic::RowRoute>>;

/// The first discrete choice two runs of one sequence made apart (`first_apart`), in causal order: its position, layer and kind, what each run chose there,
/// and how far apart the two are on each run's own input (`Routers::margin` for a router's experts, the pools' scores for an indexer's pick: below
/// `kindcheck::NEAR`, a near tie).
#[derive(Clone, Debug)]
pub(crate) struct FirstApart {
    pub pos: usize,
    pub layer: usize,
    pub kind: crate::dynamic::ChoiceKind,
    pub first: Vec<i64>,
    pub second: Vec<i64>,
    pub margins: (f32, f32),
    /// At its position, each router's input on the two runs (its layer, the difference's RMS over the first run's), every routed layer up to its own: how far
    /// the runs had drifted apart where they first chose apart.
    pub drift: Vec<(usize, f32)>,
}

impl FirstApart {
    fn near(&self) -> bool {
        self.margins.0 < crate::dynamic::kindcheck::NEAR && self.margins.1 < crate::dynamic::kindcheck::NEAR
    }

    fn words(&self) -> String {
        format!(
            "position {}, layer {}, {}: the first run chose {:?}, the second {:?}; margin {:.2e} on the first run's own input, {:.2e} on the second's",
            self.pos,
            self.layer,
            match self.kind {
                crate::dynamic::ChoiceKind::Pick => "the indexer's pools",
                crate::dynamic::ChoiceKind::Route => "the router's experts",
            },
            self.first,
            self.second,
            self.margins.0,
            self.margins.1
        ) + &if self.drift.is_empty() {
            String::new()
        } else {
            format!(
                "; the routers' inputs there apart by layer (the difference's RMS over the first run's): {}",
                self.drift.iter().map(|(l, d)| format!("{l} {d:.1e}")).collect::<Vec<_>>().join(", ")
            )
        }
    }
}

/// The first choice two runs' histories of one sequence hold apart: over the positions both saw, the earliest position, then the earliest layer, an
/// indexer's pick before the layer's experts; with the positions before it that one of the two runs did not see. A router's choice is measured by
/// `routers` (none: not measured, NaN, never a near tie), an indexer's by its pools' scores (`ffn::margin_between` on them).
fn first_apart(routers: Option<&Routers>, a: &Hist, b: &Hist) -> Result<(Option<FirstApart>, usize)> {
    use crate::dynamic::{ChoiceFrom, ChoiceKind};
    use crate::runtime::reference::ffn::margin_between;
    let mut unseen = 0;
    let ids = |v: &[i64]| v.iter().map(|&e| e as usize).collect::<Vec<usize>>();
    for (pos, (ca, cb)) in a.iter().zip(b).enumerate() {
        if ca.is_empty() || cb.is_empty() {
            unseen += 1;
            continue;
        }
        let mut keys: Vec<(usize, ChoiceKind)> = ca.iter().chain(cb).map(|c| (c.layer, c.kind)).collect();
        (keys.sort_unstable(), keys.dedup());
        for (layer, kind) in keys {
            let find = |h: &[crate::dynamic::RowRoute]| h.iter().find(|c| c.layer == layer && c.kind == kind).cloned();
            let (Some(x), Some(y)) = (find(ca), find(cb)) else {
                unseen += 1;
                continue;
            };
            let (mut u, mut v) = (x.chosen.clone(), y.chosen.clone());
            (u.sort_unstable(), v.sort_unstable());
            if u == v {
                continue;
            }
            let (sa, sb) = (ids(&x.chosen), ids(&y.chosen));
            let on = |c: &crate::dynamic::Choice, own: &[usize], other: &[usize]| -> Result<f32> {
                Ok(match (&c.from, kind) {
                    (ChoiceFrom::Router(input), ChoiceKind::Route) => match routers {
                        Some(r) => r.margin(layer, &input.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<f32>>(), own, other)?,
                        None => f32::NAN,
                    },
                    (ChoiceFrom::Scores(s), ChoiceKind::Pick) => margin_between(s, own, other).abs(),
                    _ => f32::NAN,
                })
            };
            let margins = (on(&x, &sa, &sb)?, on(&y, &sb, &sa)?);
            // (each router's input at this position on both runs, up to this layer: the drift that moved the choice)
            let bf = |h: &u16| f32::from_bits((*h as u32) << 16) as f64;
            let drift = ca
                .iter()
                .filter(|c| c.kind == ChoiceKind::Route && c.layer <= layer)
                .filter_map(|c| match (&c.from, cb.iter().find(|d| d.layer == c.layer && d.kind == ChoiceKind::Route).map(|d| &d.from)) {
                    (ChoiceFrom::Router(p), Some(ChoiceFrom::Router(q))) if p.len() == q.len() => {
                        let (d, m) = p.iter().zip(q).fold((0f64, 0f64), |(d, m), (u, v)| (d + (bf(u) - bf(v)).powi(2), m + bf(u).powi(2)));
                        Some((c.layer, (d / m.max(1e-300)).sqrt() as f32))
                    }
                    _ => None,
                })
                .collect();
            return Ok((Some(FirstApart { pos, layer, kind, first: x.chosen.clone(), second: y.chosen.clone(), margins, drift }), unseen));
        }
    }
    Ok((None, unseen))
}

/// One row run beside others and the same row alone, as a host-experts check holds them (`Judge`): the alone row's logits and the beside row's, and each run's
/// history of the row's sequence up to the row (None: not seen).
pub(crate) struct Judged<'a> {
    pub alone: &'a [f32],
    pub beside: &'a [f32],
    pub choices: (Option<Hist>, Option<Hist>),
}

/// Rows beside others held to the rows alone where the engine computes experts on the host (the coordinator's causal rule, 2026-11-25), row by row, by the
/// first discrete choice the two runs made apart in the history of the row's sequence up to the row (`first_apart`: experts' routes and indexers' picks,
/// every layer and position, in causal order):
///   - none apart: held to the kind's bound (KL at most `BESIDE_KL`'s max, the best token the same where the alone row's lead clears `CLEAR_LEAD`), always;
///     the held rows' KL mean within the bound's mean too;
///   - the first apart a near tie on each run's own input (below `NEAR`): reported, not failed, with that choice (position, layer, kind, both margins); every
///     later row of the sequence sees the same first choice, and is reported too;
///   - the first apart not a near tie: failed (a fault, not a tie); and a row past the bound whose history shows none apart: failed.
#[derive(Debug, Default)]
pub(crate) struct Judge {
    pub held: usize,
    pub reported: usize,
    pub failed: usize,
    held_kl: f64,
    /// The bound the rows with no choice apart are held to (KL mean, max): the kind's (`BESIDE_KL`), or a tenth of it for a draw's own floor.
    bound: (f64, f64),
    /// Every row's figures, held or not (the line's words).
    pub all: Beside,
    /// A line for each row reported or failed.
    pub notes: Vec<String>,
}

impl Judge {
    /// The rows judged at the kind's bound: `routers` measure a router's choice apart (None: such a choice is never a near tie).
    pub(crate) fn of(rows: &[Judged], routers: Option<&Routers>) -> Result<Judge> {
        Judge::of_at(rows, routers, BESIDE_KL)
    }

    /// `of` with the rows that show no choice apart held to `bound` (KL mean, max).
    pub(crate) fn of_at(rows: &[Judged], routers: Option<&Routers>, bound: (f64, f64)) -> Result<Judge> {
        let pairs: Vec<(&[f32], &[f32])> = rows.iter().map(|r| (r.alone, r.beside)).collect();
        let mut j = Judge { all: Beside::of(&pairs), bound, ..Default::default() };
        for (i, r) in rows.iter().enumerate() {
            let b = Beside::of(&[(r.alone, r.beside)]);
            let within = b.finite && b.kl_max <= bound.1 && b.top_same == b.clear;
            let (first, unseen) = match &r.choices {
                (Some(a), Some(c)) => first_apart(routers, a, c)?,
                _ => (None, usize::MAX),
            };
            let figures = format!("KL {:.3e}, the largest difference {:.3e}, the best token the same: {}", b.kl_max, b.max, b.top_all == 1);
            let seen = match unseen {
                0 => String::new(),
                usize::MAX => " (no history of choices seen)".to_string(),
                n => format!(" ({n} choices before it not seen in both runs)"),
            };
            match first {
                Some(f) if f.near() && b.finite => {
                    j.reported += 1;
                    j.notes.push(format!("row {i}: reported, a near tie taken the other way first at {}{seen}; {figures}", f.words()));
                }
                Some(f) => {
                    j.failed += 1;
                    j.notes.push(format!("row {i}: FAILED, the first choice apart is not a near tie: {}{seen}; {figures}", f.words()));
                }
                None if within => {
                    j.held += 1;
                    j.held_kl += b.kl_max;
                }
                None => {
                    j.failed += 1;
                    let past = if bound == BESIDE_KL { "the kind's bound" } else { "a tenth of the kind's bound" };
                    j.notes.push(format!("row {i}: FAILED, past {past} with no choice apart in its history{seen}; {figures}"));
                }
            }
        }
        Ok(j)
    }

    /// Whether the rows hold: none failed, and the held rows' KL mean within the bound's.
    pub(crate) fn ok(&self) -> bool {
        self.failed == 0 && self.held_kl / self.held.max(1) as f64 <= self.bound.0
    }

    /// The counts in words, and the held rows' KL mean.
    pub(crate) fn words(&self) -> String {
        format!(
            "{}: bits not held; {} rows held to {} (KL mean {:.3e}, at most {:e}; max at most {:e}; the best token where the lead clears {CLEAR_LEAD}), {} reported: a near tie taken the other way, {} failed",
            if self.bound == BESIDE_KL { "experts computed on the host" } else { "the experts' sums in another order" },
            self.held,
            if self.bound == BESIDE_KL { "the kind's bound" } else { "a tenth of the kind's bound" },
            self.held_kl / self.held.max(1) as f64,
            self.bound.0,
            self.bound.1,
            self.reported,
            self.failed
        )
    }

    /// The line, PASS or FAIL as `ok` says (`ok()`, and what else the check holds), and its notes printed.
    pub(crate) fn print(&self, what: &str, ok: bool) {
        self.print_as(if ok { "PASS" } else { "FAIL" }, what)
    }

    /// The line headed `head` (PASS, FAIL, or INFO where the figures are printed and not judged), and its notes.
    pub(crate) fn print_as(&self, head: &str, what: &str) {
        println!("{head} {what}: {}; {}", self.all.words(false), self.words());
        for n in &self.notes {
            println!("  {n}");
        }
    }
}

/// A reply as a check sees it: its tokens, and for each the row of logits it was chosen from with the history of discrete choices up to that row (None: not
/// seen).
pub(crate) type Seen = (Vec<u32>, Vec<(Vec<f32>, Option<Hist>)>);

/// Replies run beside others against the same replies alone (`Seen`): each reply's rows compared while its tokens are the alone reply's, the row where a token
/// first differs too (its inputs are the same), none after it (the tokens fed differ). The rows compared (`Judged`), and each reply that parts from alone: its
/// number, the token where, and the alone row's lead there.
pub(crate) fn replies_beside<'a>(alone: &'a [Seen], beside: &'a [Seen]) -> (Vec<Judged<'a>>, Vec<(usize, usize, f32)>) {
    let (mut rows, mut parted): (Vec<Judged>, Vec<(usize, usize, f32)>) = (Vec::new(), Vec::new());
    for (i, ((ta, ra), (tb, rb))) in alone.iter().zip(beside).enumerate() {
        for (j, (a, b)) in ra.iter().zip(rb).enumerate() {
            rows.push(Judged { alone: &a.0, beside: &b.0, choices: (a.1.clone(), b.1.clone()) });
            if ta.get(j) != tb.get(j) {
                parted.push((i, j, lead_of(&a.0)));
                break;
            }
        }
    }
    (rows, parted)
}

/// Room in a step's slot for its sequence's first `upto` tokens, as the scheduler asks for it before a pass.
fn room(s: &mut dyn crate::sched::ModelStep, slot: i32, upto: usize) -> Result<()> {
    if s.grow(slot, upto)? {
        Ok(())
    } else {
        err(format!("no room for {upto} tokens in sequence {slot}"))
    }
}

/// Tokens `t` into a step's slot from position `start` on, alone, `by` tokens a pass; the logits after them where `last`. Room is asked for before every pass, for the tokens
/// the sequence holds after it, as the scheduler asks: a sliding layer's blocks are the window behind the newest token, so room for a whole long prompt at once is not room
/// for its first chunks.
fn fill_from(s: &mut dyn crate::sched::ModelStep, slot: i32, start: usize, t: &[u32], by: usize, last: bool) -> Result<Option<Vec<f32>>> {
    let n = t.len().div_ceil(by);
    for (i, part) in t.chunks(by).enumerate() {
        room(s, slot, start + i * by + part.len() + (i + 1 == n) as usize)?;
        s.prefill(&[slot], start + i * by, part, last && i + 1 == n)?;
    }
    if last {
        s.logits(0).map(Some)
    } else {
        Ok(None)
    }
}

/// `fill_from` from a sequence's first token with its full blocks named after every pass, as the scheduler names them (`keys`: the names of `t`'s full blocks).
fn fill_named(s: &mut dyn crate::sched::ModelStep, slot: i32, t: &[u32], by: usize, keys: &[u128]) -> Result<()> {
    let mut at = 0;
    for part in t.chunks(by) {
        room(s, slot, at + part.len())?;
        s.prefill(&[slot], at, part, false)?;
        let (lo, hi) = (at / crate::kv::PAGE, (at + part.len()) / crate::kv::PAGE);
        s.name(slot, lo, &keys[lo..hi])?;
        at += part.len();
    }
    Ok(())
}

/// A prompt alone in a step's slot from its first token (`fill_from`).
fn fill(s: &mut dyn crate::sched::ModelStep, slot: i32, t: &[u32], by: usize, last: bool) -> Result<Option<Vec<f32>>> {
    fill_from(s, slot, 0, t, by, last)
}

/// A row's history of discrete choices, where the step keeps them (`Hist`).
type Ch = Option<Hist>;

/// The history of the sequence in `slot` up to and with position `upto`, as the step keeps it now (`ModelStep::row_choices`, while it traces them): None where
/// it keeps none.
fn hist(s: &dyn crate::sched::ModelStep, slot: i32, upto: usize) -> Ch {
    let h: Vec<Option<Vec<crate::dynamic::RowRoute>>> = (0..=upto).map(|p| s.row_choices(slot, p)).collect();
    h.iter().any(Option::is_some).then(|| h.into_iter().map(Option::unwrap_or_default).collect())
}

/// `fill_from` to the logits after `t`, with the history of discrete choices up to its last row (where the step traces them, `ModelStep::trace_choices`).
fn fill_last(s: &mut dyn crate::sched::ModelStep, slot: i32, start: usize, t: &[u32], by: usize) -> Result<(Vec<f32>, Ch)> {
    let l = fill_from(s, slot, start, t, by, true)?.ok_or_else(|| Error("no logits after the last chunk".into()))?;
    Ok((l, hist(s, slot, start + t.len() - 1)))
}

/// `roundcheck CASE [--level L] [--tokens T] [--users N] [--dir MODEL --ctx N --chunk N [--random-tokens]] [--kl BOUND]` (gemma4, qwen35, muse, kimi, glm; R4a's round that is one step): what a sequence's logits are by
/// what its step holds beside it. The case's random model (or the model in MODEL, a real one) as a scheduler's step, and one sequence whose tokens are given, not sampled, so that every way
/// runs the same tokens: its row alone in a step (the reference: a reply alone), with other sequences' rows (decode steps of 2 to 64 rows), and with another sequence's prompt chunk in the
/// same step (`ModelStep::round`), the step 8, 16, 32, 64 rows and on to a chunk's. For each size:
///   - the row's logits against the reference's: the logits that differ (their bits), the largest difference, the KL, whether the largest logit is the same token's;
///   - the row's logits with another prompt of the same length beside it: what a row computes may turn on how many rows its step has (a product's kernel is picked by them), never on what
///     the other sequence holds, so with no mixture of experts (`rows_exact`) not one bit may differ (a row that read another sequence's keys or state would);
///   - the prompt's side: the logits after its last chunk run beside the row, against the same chunks alone; and, as a yardstick of what the kernels' choice by rows alone does on this model,
///     the same prompt alone in chunks of that size against alone in whole chunks.
///   - prompts of different lengths in one pass (`prefill_many`, prompts that come in together): each prompt's logits after its last token and after the step that follows it, against
///     the prompt alone (every bit where the pass is 16 rows or fewer); and the first prompt beside other prompts of the same lengths: with no mixture of experts not a bit may differ.
///
/// Required: in a step of 16 rows or fewer every logit is the reference's, bit for bit (what the kernels give at those sizes on every family); the other sequence's content changes nothing
/// on a model with no mixture of experts; and every KL within --kl where one is given (a real model: a random model's logits are near ties that last bits move far). With
/// GLYD_ENGINE_BATCH_PREFILL=0 (every reply to be the reply alone) only the decode steps are run, and not a bit may differ at any size. Where the engine computes experts on the
/// host (`host_experts`: which pairs the host takes turns on the call and the places' state, and the host sums a pair in another order than the GPU), what is required bit for
/// bit is held at the kind's lossless bound instead (`Beside`), and the line says why.
pub fn round_check(a: &crate::args::Args) -> Result<()> {
    // (--exact: with exact replies on, every comparison to the bit, `exact::rows`)
    if a.has("exact") {
        return exact::rows(a);
    }
    use crate::conv::Gen;
    use crate::sched::{ModelStep, PrefillJob, Row};
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let steps: usize = a.num("tokens", 8usize)?;
    let bound: Option<f64> = a.flag("kl").map(|b| b.parse().map_err(|_| Error(format!("--kl {b}: a number")))).transpose()?;
    let (mut e, routers): (Dyn, Option<Routers>) = match a.flag("dir") {
        Some(dir) => {
            let o = DynOpts { ctx: a.num("ctx", 4096usize)?, chunk: a.num("chunk", 512usize)?, graph: true, device: 0, layout: level_layout(level)? };
            let e = load_dyn(case, Path::new(dir), &o, level)?;
            let r = routers_of(Path::new(dir), &e)?;
            (e, r)
        }
        None => random_dyn_routed(case, level, level_layout(level)?, "roundcheck", None)?,
    };
    let (vocab, exact, host) = (e.desc().vocab as u32, e.rows_exact(), host_experts(&e));
    // (a real model's sequence is a text's tokens, the tokens given after the prompt the text's own next ones: what a reply looks like; the bench's passage, begun again where it ends)
    let text: Option<Vec<u32>> = match a.flag("dir").filter(|_| !a.has("random-tokens")) {
        Some(dir) => {
            let mut t = crate::tok::Tok::load(Path::new(dir))?.encode(crate::bench::PASSAGE)?;
            // (the model's first token before the text, where its config names one: a text as the model was trained to read it)
            let cfg: Option<Value> = std::fs::read_to_string(Path::new(dir).join("config.json")).ok().and_then(|c| serde_json::from_str(&c).ok());
            if let Some(bos) = cfg.as_ref().and_then(|c| c["bos_token_id"].as_u64().or(c["text_config"]["bos_token_id"].as_u64())) {
                t.insert(0, bos as u32);
            }
            if t.len() < 64 {
                return err(format!("the passage is {} tokens of this model's", t.len()));
            }
            Some(t)
        }
        None => None,
    };
    let Some((k, s)) = e.as_step(a.num("users", 64usize)?)? else { return err(format!("{case}: no scheduler's step")) };
    if k < 2 {
        return err(format!("{case}: {k} sequences"));
    }
    // (GLYD_ENGINE_BATCH_PREFILL=0: the round is two passes and every reply is to be the reply alone, so only the steps of rows that decode are run, and at every size not a bit may differ)
    let strict = !s.one_step();
    let (chunk, window) = (s.chunk(), s.window());
    // (where the engine computes experts on the host, the routers' choices of every row kept by sequence and place: each compared row's in each run, taken right after
    // the run (`row_choices`), judge a row past the kind's bound)
    s.trace_choices(host);
    let chosen = |s: &dyn ModelStep, slot: i32, from: usize, n: usize| -> Vec<Ch> { (from..from + n).map(|p| hist(s, slot, p)).collect() };
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    let passage = |n: usize, from: usize| -> Option<Vec<u32>> { text.as_ref().map(|t| (0..n).map(|i| t[(from + i) % t.len()]).collect()) };
    let (pa, fa) = (passage(40, 0).unwrap_or_else(|| toks(40, 1)), passage(steps, 40).unwrap_or_else(|| toks(steps, 2)));
    // the reference: the sequence alone, a row a step
    fill(s, 0, &pa, chunk, false)?;
    let mut reference = Vec::new();
    for (t, &f) in fa.iter().enumerate() {
        room(s, 0, pa.len() + t + 2)?;
        s.decode(&[Row::new(f, pa.len() + t, &[0])])?;
        reference.push(s.logits(0)?);
    }
    let ref_ch = chosen(s, 0, pa.len(), steps);
    s.release(&[0])?;
    let margin = reference
        .iter()
        .map(|l| {
            let mut v = l.clone();
            v.sort_by(|a, b| b.total_cmp(a));
            v[0] - v[1]
        })
        .fold(f32::INFINITY, f32::min);
    println!(
        "{case} at {level}: {steps} steps of a sequence after {} prompt tokens ({}); no mixture of experts: {exact}; experts computed on the host: {host}; a chunk {chunk}, a sequence {window}",
        pa.len(),
        if text.is_some() { "a text's tokens, the bench's passage" } else { "tokens by a rule, not a text's" }
    );
    println!(
        "the reference (the row alone): its two largest logits are {margin:e} apart at the closest step{}",
        text.as_ref().map_or(String::new(), |t| format!("; the text is {} tokens", t.len()))
    );
    let mut fails = 0;
    // (`held`: not one logit may differ, or where the engine computes experts on the host each row held to the kind's bound or reported for a near tie taken the other
    // way (`Judge`, by the rows' choices `ch`, each pair's); else counted)
    let mut report = |what: &str, held: bool, pairs: &[(&[f32], &[f32])], ch: &[(Ch, Ch)]| -> Result<()> {
        if host && held {
            let rows: Vec<Judged> =
                pairs.iter().enumerate().map(|(i, (w, g))| Judged { alone: w, beside: g, choices: ch.get(i).cloned().unwrap_or((None, None)) }).collect();
            let j = Judge::of(&rows, routers.as_ref())?;
            let bad = !j.ok() || bound.is_some_and(|k| j.all.kl_max > k);
            fails += bad as usize;
            j.print(what, !bad);
            return Ok(());
        }
        let b = Beside::of(pairs);
        let bad = (held && !b.held(host)) || bound.is_some_and(|k| b.kl_max > k) || !b.finite;
        fails += bad as usize;
        println!(
            "{} {what}: {}",
            if bad {
                "FAIL"
            } else if held || bound.is_some() {
                "PASS"
            } else {
                "    "
            },
            b.words(false)
        );
        Ok(())
    };
    // (each pair's choices: the reference's and another run's, row for row)
    let paired = |a: &[Ch], b: &[Ch]| -> Vec<(Ch, Ch)> { a.iter().cloned().zip(b.iter().cloned()).collect() };
    // with other sequences' rows: decode steps of 2, 8, 16, 32 and 64 rows
    for n in [2usize, 8, 16, 32, 48, 63, 64].into_iter().filter(|&n| n <= k) {
        fill(s, 0, &pa, chunk, false)?;
        let others: Vec<(Vec<u32>, Vec<u32>)> = (1..n).map(|j| (toks(9 + j % 5, 50 + j as u32), toks(steps, 100 + j as u32))).collect();
        for (j, (p, _)) in others.iter().enumerate() {
            fill(s, j as i32 + 1, p, chunk, false)?;
        }
        let slots: Vec<[i32; 1]> = (0..n as i32).map(|j| [j]).collect();
        let mut got = Vec::new();
        for t in 0..steps {
            let mut rows = vec![Row::new(fa[t], pa.len() + t, &slots[0])];
            room(s, 0, pa.len() + t + 2)?;
            for (j, (p, f)) in others.iter().enumerate() {
                room(s, j as i32 + 1, p.len() + t + 2)?;
                rows.push(Row::new(f[t], p.len() + t, &slots[j + 1]));
            }
            s.decode(&rows)?;
            got.push(s.logits(0)?);
        }
        let got_ch = chosen(s, 0, pa.len(), steps);
        s.release(&slots.concat())?;
        let pairs: Vec<(&[f32], &[f32])> = reference.iter().zip(&got).map(|(w, g)| (&w[..], &g[..])).collect();
        report(&format!("{n} rows a step, the row with {} other sequences' rows, against alone", n - 1), n <= 16 || strict, &pairs, &paired(&ref_ch, &got_ch))?;
    }
    if strict {
        s.trace_choices(false);
        sizes_done(case, fails)?;
        return Ok(());
    }
    // with another sequence's prompt chunk in the step
    // (62 and 63: either side of the 64 rows at which a product's kernel changes)
    let mut sizes: Vec<usize> = [7, 15, 31, 47, 62, 63, 127, 255, 511, 1023].into_iter().filter(|&c| c < chunk && c < window).collect();
    if sizes.last().is_none_or(|&c| c != chunk - 1) && chunk - 1 < window {
        sizes.push(chunk - 1);
    }
    for c in sizes {
        // (as many steps as the other sequence's room holds chunks; a real model's other prompt is the text from its first token, as a prompt is, for as many whole chunks as the text has,
        // and tokens by a rule where it has not two)
        let n = steps.min((window - 1) / c);
        let (px, of_text) = match &text {
            Some(t) if t.len() >= 2 * c => (t[..n.min(t.len() / c) * c].to_vec(), true),
            _ => (toks(n * c, 5 + c as u32), false),
        };
        let n = px.len() / c;
        let rows = c + 1;
        // the row beside a prompt's chunks, and the prompt's logits after its last; the row's choices and the prompt's last row's
        let beside = |s: &mut dyn ModelStep, prompt: &[u32]| -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<Ch>, Ch)> {
            fill(s, 0, &pa, chunk, false)?;
            let (mut got, mut after) = (Vec::new(), Vec::new());
            for t in 0..n {
                room(s, 0, pa.len() + t + 2)?;
                room(s, 1, (t + 1) * c + (t + 1 == n) as usize)?;
                let last = t + 1 == n;
                s.round(&[Row::new(fa[t], pa.len() + t, &[0])], &[PrefillJob { pages: &[1], start: t * c, tokens: &prompt[t * c..(t + 1) * c], last }])?;
                got.push(s.logits(0)?);
                if last {
                    after = s.logits(1)?;
                }
            }
            let (ch, last) = (chosen(s, 0, pa.len(), n), hist(s, 1, n * c - 1));
            s.release(&[0, 1])?;
            Ok((got, after, ch, last))
        };
        let py = toks(n * c, 1005 + c as u32);
        let (gx, after, gx_ch, after_ch) = beside(s, &px)?;
        let (gy, _, _, _) = beside(s, &py)?;
        let pairs: Vec<(&[f32], &[f32])> = reference.iter().zip(&gx).map(|(w, g)| (&w[..], &g[..])).collect();
        report(&format!("{rows} rows a step, the row with a prompt's chunk of {c}, against alone"), rows <= 16, &pairs, &paired(&ref_ch, &gx_ch))?;
        let kind = if of_text { "the text's" } else { "tokens by a rule" };
        let pairs: Vec<(&[f32], &[f32])> = gx.iter().zip(&gy).map(|(w, g)| (&w[..], &g[..])).collect();
        report(&format!("{rows} rows a step, the row with another prompt of {c} beside it, against the first"), exact, &pairs, &[])?;
        // the prompt's side: the same chunks alone, and whole chunks alone
        let alone = fill(s, 1, &px, c, true)?.expect("the last chunk's logits");
        let alone_ch = hist(s, 1, px.len() - 1);
        s.release(&[1])?;
        report(
            &format!("{rows} rows a step, a prompt of {} ({kind}) in chunks of {c} beside the row, against the chunks alone", px.len()),
            rows <= 16,
            &[(&alone[..], &after[..])],
            &[(alone_ch, after_ch)],
        )?;
        let whole = fill(s, 1, &px, chunk, true)?.expect("the last chunk's logits");
        s.release(&[1])?;
        report(&format!("(yardstick) that prompt alone in chunks of {c}, against alone in chunks of {chunk}"), false, &[(&whole[..], &alone[..])], &[])?;
    }
    // prompts of different lengths in one pass (`prefill_many`: prompts that come in together), each prompt's logits after its last token and after the step that follows it
    // (its state and cache as the pass left them), against the prompt alone; the first prompt beside other prompts of the same lengths, against beside the first ones
    // (each with its two rows' choices: the prompt's last row's, the step's)
    type Two = (Vec<f32>, Vec<f32>, [Ch; 2]);
    let alone_then_step = |s: &mut dyn ModelStep, p: &[u32]| -> Result<Two> {
        let after = fill(s, 0, p, chunk, true)?.expect("the prompt's logits");
        room(s, 0, p.len() + 2)?;
        s.decode(&[Row::new(fa[0], p.len(), &[0])])?;
        let next = s.logits(0)?;
        let ch = [hist(s, 0, p.len() - 1), hist(s, 0, p.len())];
        s.release(&[0])?;
        Ok((after, next, ch))
    };
    let together = |s: &mut dyn ModelStep, ps: &[Vec<u32>]| -> Result<Vec<Two>> {
        let slots: Vec<[i32; 1]> = (0..ps.len() as i32).map(|j| [j]).collect();
        for (p, sl) in ps.iter().zip(&slots) {
            room(s, sl[0], p.len() + 2)?;
        }
        let jobs: Vec<PrefillJob> = ps.iter().zip(&slots).map(|(p, sl)| PrefillJob { pages: sl, start: 0, tokens: p, last: true }).collect();
        s.prefill_many(&jobs)?;
        let after: Vec<Vec<f32>> = (0..ps.len()).map(|j| s.logits(j)).collect::<Result<_>>()?;
        let mut out = Vec::new();
        for ((p, sl), a) in ps.iter().zip(&slots).zip(after) {
            s.decode(&[Row::new(fa[0], p.len(), sl)])?;
            let ch = [hist(s, sl[0], p.len() - 1), hist(s, sl[0], p.len())];
            out.push((a, s.logits(0)?, ch));
        }
        s.release(&slots.concat())?;
        Ok(out)
    };
    // (15 rows in all: the products' kernels of a pass alone, so every bit is required; then 56 rows, which a pass of 64 holds, and 74: another kernel's sums, counted.
    // A set this step cannot run is said, not passed over: a run that left one out did not hold it)
    for set in [&[7usize, 5, 3][..], &[23, 9, 19, 5], &[37, 9, 23, 5]] {
        let lens: Vec<usize> = set.iter().copied().take(k.min(s.prefill_rows())).filter(|&l| l + 2 < window).collect();
        if lens.len() < 2 || lens.iter().sum::<usize>() > chunk {
            println!(
                "SKIP prompts of {set:?} in one pass: {} of them fit ({k} sequences, {} prompts a pass, a sequence of {window}), and a pass holds {chunk} rows",
                lens.len(),
                s.prefill_rows()
            );
            continue;
        }
        let rows: usize = lens.iter().sum();
        let ps: Vec<Vec<u32>> = lens.iter().enumerate().map(|(j, &l)| toks(l, 3000 + j as u32)).collect();
        let alone: Vec<Two> = ps.iter().map(|p| alone_then_step(s, p)).collect::<Result<_>>()?;
        let got = together(s, &ps)?;
        let pairs: Vec<(&[f32], &[f32])> = alone.iter().zip(&got).flat_map(|(w, g)| [(&w.0[..], &g.0[..]), (&w.1[..], &g.1[..])]).collect();
        let ch: Vec<(Ch, Ch)> = alone.iter().zip(&got).flat_map(|(w, g)| [(w.2[0].clone(), g.2[0].clone()), (w.2[1].clone(), g.2[1].clone())]).collect();
        report(
            &format!("prompts of {lens:?} in one pass ({rows} rows), each one's logits after it and after its next step, against alone"),
            rows <= crate::dynamic::EXACT_ROWS,
            &pairs,
            &ch,
        )?;
        let others: Vec<Vec<u32>> = std::iter::once(ps[0].clone()).chain(lens[1..].iter().enumerate().map(|(j, &l)| toks(l, 4000 + j as u32))).collect();
        let beside = together(s, &others)?;
        report(
            &format!("prompts of {lens:?} in one pass, the first beside other prompts of those lengths, against beside the first ones"),
            exact,
            &[(&got[0].0[..], &beside[0].0[..]), (&got[0].1[..], &beside[0].1[..])],
            &[],
        )?;
    }
    s.trace_choices(false);
    sizes_done(case, fails)
}

/// roundcheck's last line: its failures, or that it passed.
fn sizes_done(case: &str, fails: usize) -> Result<()> {
    if fails > 0 {
        return err(format!("roundcheck {case}: {fails} failed"));
    }
    println!("roundcheck {case}: PASS");
    Ok(())
}

/// `keepcheck CASE [--level L] [--dir MODEL --ctx N --chunk N] [--kv12]` (gemma4, qwen35, muse, kimi, glm; R4c's first step; `--kv12`: the pools in 12-bit pages): a finished sequence kept in its slot and gone on with, as a
/// conversation's next turn does (`ModelStep::resume` and `mark`, src/dynamic/rows.rs), on the case's random model, or the model in MODEL (a real one). Every comparison is of logits, bit for bit, against a second slot that ran the same tokens
/// in the same passes and was never resumed (where the engine computes experts on the host, at the kind's lossless bound: `host_experts`, `Beside`):
///   - the whole of a sequence (a prompt, then tokens a step at a time) gone on with a further chunk: every family;
///   - the sequence asked to go on from inside the tokens it wrote a step at a time: from there where the model has no recurrent state; from its prompt's end, which was
///     marked, where it has recurrent states (their copy put back; a latent cache is paged as any keys are); refused, the slot left empty, where its states are not kept at a
///     mark (DeepSeek-V4's compressed entries);
///   - a long sequence (9 chunks and 24 steps) cut back by 10 tokens and to its third chunk's end, or gone on from a mark at its third chunk's end: kept, or refused where the
///     sliding layers' blocks behind the place were given back, and where kept the bits too;
///   - a start shared with an empty slot (`share`): the full blocks of what the two have in common, or a recurrent model's mark with its states copied, or nothing where
///     the states are not kept at a mark; the sharer and the sequence it shared from both go on as sequences that shared nothing do, and the sharer too after the other has ended;
///   - through the scheduler: a conversation's second turn (the first's prompt and reply and more) goes on from all the first left, another's second turn that leaves the reply
///     out goes on from the prompt's end where the model can, and a conversation that begins as another does shares its start; the prompt tokens found are counted, and each
///     reply is, token for token, what the same passes give by hand (where the engine computes experts on the host, a token apart only where the row's lead is a near tie).
pub fn keep_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, ModelStep, Reply, Row, Sched, Submit};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    if a.has("kv-host") {
        return keep_host_check(a);
    }
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let (mut e, routers): (Dyn, Option<Routers>) = match a.flag("dir") {
        Some(dir) => {
            let o = DynOpts { ctx: a.num("ctx", 4096usize)?, chunk: a.num("chunk", 256usize)?, graph: true, device: 0, layout: level_layout(level)? };
            let e = load_dyn(case, Path::new(dir), &o, level)?;
            let r = routers_of(Path::new(dir), &e)?;
            (e, r)
        }
        None => random_dyn_routed(case, level, level_layout(level)?, "keepcheck", None)?,
    };
    // (--kv12: the pools in 12-bit lossless pages, of tables made on prompts of the model's tokens, as a server's that takes them)
    if a.has("kv12") {
        let v = e.desc().vocab as u32;
        let prompts: Vec<Vec<u32>> = (0..4u32).map(|k| (0..320u32).map(|i| 3 + (i * 7919 + k * 104_729) % (v - 3)).collect()).collect();
        let t = crate::dynamic::kv12::calibrate(&mut e, &prompts, "keepcheck")?;
        e.set_kv12(Some(t));
    }
    let twelve = Gen::held(&e).is_some_and(|h| h.kv_type == crate::plan::kv_format_of(true));
    let (vocab, cuts, marks, window, host) = (e.desc().vocab as u32, e.cuts(), e.can_mark(), e.least_window(), host_experts(&e));
    // (a model with recurrent states keeps them at boundaries (src/dynamic/snaps.rs); this check's prompts are short, so at boundaries 32 tokens apart, or as far apart as the
    // largest blocks: DeepSeek-V4's compressed entries' are found by name whole)
    if !cuts && marks {
        let unit = e.whole_start();
        e.ask_state_every(if unit % 32 == 0 { unit } else { 2 * unit });
    }
    // (a model whose attention's window keeps the prompt: nothing of it is kept or found, said in words; there is nothing to check)
    if crate::dynamic::keeps_prompt(e.desc()) {
        return err(format!("keepcheck {case}: {}", crate::runtime::kinds::Attn::PROMPT_KEPT_NOT_KEPT));
    }
    let Some((k, s)) = e.as_step(3)? else { return err(format!("{case}: no scheduler's step")) };
    if k < 3 || !s.keeps() {
        return err(format!("{case}: {k} sequences, a step that keeps: {}", s.keeps()));
    }
    // (where the engine computes experts on the host, the routers' choices of every row kept by sequence and place: each compared row's, taken right after its run
    // (`fill_last`), judge a row past the kind's bound)
    s.trace_choices(host);
    let chunk = s.chunk();
    // (the boundaries the step keeps recurrent states at, where the scheduler ends a prompt's pieces: 0 none)
    let every = s.snap_every();
    // a prompt's pieces from `start` as the scheduler runs them: a chunk's tokens at most, none across a boundary
    fn pieces(t: &[u32], start: usize, chunk: usize, every: usize) -> Vec<&[u32]> {
        let (mut out, mut at) = (Vec::new(), start);
        while at < t.len() {
            let mut n = (t.len() - at).min(chunk);
            if every > 0 {
                n = n.min((at / every + 1) * every - at);
            }
            out.push(&t[at..at + n]);
            at += n;
        }
        out
    }
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    // tokens a step at a time, each a row alone
    fn steps(s: &mut dyn ModelStep, slot: i32, start: usize, t: &[u32]) -> Result<()> {
        for (i, &tok) in t.iter().enumerate() {
            room(s, slot, start + i + 2)?;
            s.decode(&[Row::new(tok, start + i, &[slot])])?;
        }
        Ok(())
    }
    // (0 or 1: whether the logits are not the other slot's: bit for bit, or where the engine computes experts on the host the row held to the kind's bound or reported
    // for a near tie taken the other way (`Judge`, by the two runs' choices of the row))
    let same = |what: &str, want: &(Vec<f32>, Ch), got: &(Vec<f32>, Ch)| -> Result<usize> {
        let what = format!("{what}: against a sequence that ran the same tokens on its own");
        if host {
            let j = Judge::of(&[Judged { alone: &want.0, beside: &got.0, choices: (want.1.clone(), got.1.clone()) }], routers.as_ref())?;
            let ok = j.ok();
            j.print(&what, ok);
            return Ok((!ok) as usize);
        }
        let b = Beside::of(&[(&want.0[..], &got.0[..])]);
        let ok = b.held(false);
        println!("{} {what}, {}", if ok { "PASS" } else { "FAIL" }, b.words(false));
        Ok((!ok) as usize)
    };
    // a slot that should hold nothing: a prompt begins in it as in another empty one
    let empty = |s: &mut dyn ModelStep, slot: i32, other: i32, what: &str, t: &[u32]| -> Result<usize> {
        let got = fill_last(s, slot, 0, t, chunk)?;
        let want = fill_last(s, other, 0, t, chunk)?;
        same(what, &want, &got)
    };
    let mut fails = 0;
    println!(
        "{case} at {level}: a chunk {chunk}; a kept sequence can be cut back anywhere: {cuts}; its states are kept at a mark: {marks}; experts computed on the host: {host}"
    );
    let (p, g, tail, alt) = (toks(40, 1), toks(24, 2), toks(20, 3), toks(30, 4));
    let n = p.len() + g.len();
    // the whole of it
    fill(s, 0, &p, chunk, false)?;
    steps(s, 0, p.len(), &g)?;
    let kept = s.resume(0, n)?;
    if kept != n {
        println!("FAIL the whole of a sequence of {n} tokens: {kept} kept");
        fails += 1;
    } else {
        let got = fill_last(s, 0, n, &tail, chunk)?;
        fill(s, 1, &p, chunk, false)?;
        steps(s, 1, p.len(), &g)?;
        let want = fill_last(s, 1, n, &tail, chunk)?;
        fails += same(&format!("the whole of a sequence of {n} tokens, then {} more", tail.len()), &want, &got)?;
    }
    s.release(&[0, 1])?;
    // inside the steps: from there, from the prompt's end (marked), or not at all
    let cut = p.len() + 10;
    fill(s, 0, &p, chunk, false)?;
    s.mark(0, p.len())?;
    steps(s, 0, p.len(), &g)?;
    let kept = s.resume(0, cut)?;
    let should = if cuts {
        cut
    } else if marks {
        p.len()
    } else {
        0
    };
    if kept != should {
        println!("FAIL a sequence of {n} tokens asked to go on within {cut}: {kept} kept, where {should} should be");
        fails += 1;
    } else if kept > 0 {
        let got = fill_last(s, 0, kept, &alt, chunk)?;
        fill(s, 1, &p, chunk, false)?;
        steps(s, 1, p.len(), &g[..kept - p.len()])?;
        let want = fill_last(s, 1, kept, &alt, chunk)?;
        let place = if kept == cut { "there".to_string() } else { format!("its prompt's end, {kept}, where its states were kept") };
        fails += same(&format!("a sequence of {n} tokens asked to go on within {cut}: from {place}, then {} others", alt.len()), &want, &got)?;
    } else {
        // refused, and nothing of it changed: it goes on from its end as one that was never asked
        let whole = s.resume(0, n)?;
        let got = fill_last(s, 0, n, &tail, chunk)?;
        fill(s, 1, &p, chunk, false)?;
        steps(s, 1, p.len(), &g)?;
        let want = fill_last(s, 1, n, &tail, chunk)?;
        let what = format!("a sequence of {n} tokens asked to go on within {cut}: refused (its states are what they are after the last token, and not kept at a mark) and as it was ({whole} held); from its end, {} more", tail.len());
        fails += same(&what, &want, &got)? | (whole != n) as usize;
    }
    s.release(&[0, 1])?;
    // a long sequence: 9 chunks, then 24 steps
    let long = toks(9 * chunk, 7);
    let all = long.len() + g.len();
    if (cuts || marks) && all + alt.len() < s.window() {
        // (the place asked for, where it should go on from, the steps a sequence that stops there took, and whether it must be kept: a cut by fewer tokens than a chunk always is)
        let cases: Vec<(usize, usize, usize, bool)> = if cuts {
            vec![(long.len() + 14, long.len() + 14, 14, true), (3 * chunk, 3 * chunk, 0, false)]
        } else {
            vec![(3 * chunk + 5, 3 * chunk, 0, false)]
        };
        for (ask, to, by_hand, must) in cases {
            fill(s, 0, &long[..3 * chunk], chunk, false)?;
            s.mark(0, 3 * chunk)?;
            fill_from(s, 0, 3 * chunk, &long[3 * chunk..], chunk, false)?;
            steps(s, 0, long.len(), &g)?;
            let kept = s.resume(0, ask)?;
            if kept == to {
                let got = fill_last(s, 0, to, &alt, chunk)?;
                fill(s, 1, &long[..to.min(long.len())], chunk, false)?;
                steps(s, 1, long.len(), &g[..by_hand])?;
                let want = fill_last(s, 1, to, &alt, chunk)?;
                fails += same(&format!("a sequence of {all} tokens asked to go on within {ask}: from {to}, then {} others", alt.len()), &want, &got)?;
            } else if kept == 0 && !must {
                // refused, and nothing of it changed: it goes on from its end
                let whole = s.resume(0, all)?;
                let got = fill_last(s, 0, all, &alt, chunk)?;
                fill(s, 1, &long, chunk, false)?;
                steps(s, 1, long.len(), &g)?;
                let want = fill_last(s, 1, all, &alt, chunk)?;
                let what = format!(
                    "a sequence of {all} tokens asked to go on within {ask}: refused (the sliding layers' blocks behind it were given back) and as it was ({whole} held); from its end, {} more",
                    alt.len()
                );
                fails += same(&what, &want, &got)? | (whole != all) as usize;
            } else {
                println!("FAIL a sequence of {all} tokens asked to go on within {ask}: {kept} kept");
                fails += 1;
            }
            s.release(&[0, 1])?;
        }
    }
    // a start shared with an empty slot: of a sequence of a prompt (marked at its end) and 24 steps, what a request that has its first 50 tokens can have (none where the mark
    // is inside a block of rings in 12-bit pages, which `share` does not copy: the prompt runs whole)
    {
        let should = if cuts {
            cut / 16 * 16
        } else if marks && !(twelve && p.len() % 16 != 0) {
            p.len()
        } else {
            0
        };
        let begin = |s: &mut dyn ModelStep| -> Result<usize> {
            fill(s, 0, &p, chunk, false)?;
            s.mark(0, p.len())?;
            steps(s, 0, p.len(), &g)?;
            s.share(0, 1, cut)
        };
        let got = begin(s)?;
        if got != should {
            println!("FAIL a start of {cut} tokens shared from a sequence of {n}: {got} shared, where {should} should be");
            fails += 1;
        } else if got == 0 {
            // nothing shared: the slot it was asked for holds nothing still, and the sequence asked is as it was
            fails +=
                empty(s, 1, 2, "a start is not shared (its states are not kept at a mark); the slot it was asked for is empty still: a prompt in it", &alt)?;
            s.release(&[1, 2])?;
            let source = fill_last(s, 0, n, &tail, chunk)?;
            fill(s, 1, &p, chunk, false)?;
            steps(s, 1, p.len(), &g)?;
            let alone = fill_last(s, 1, n, &tail, chunk)?;
            fails += same(&format!("the sequence the start was asked of, gone on with {} more", tail.len()), &alone, &source)?;
        } else {
            // the sharer goes on, then the sequence it shared from; each against a slot that ran the same tokens and shared nothing
            let sharer = fill_last(s, 1, got, &alt, chunk)?;
            let source = fill_last(s, 0, n, &tail, chunk)?;
            fill(s, 2, &p, chunk, false)?;
            steps(s, 2, p.len(), &g[..got - p.len()])?;
            let want = fill_last(s, 2, got, &alt, chunk)?;
            fails += same(&format!("a start of {cut} tokens shared from a sequence of {n}: {got} of them, then {} others", alt.len()), &want, &sharer)?;
            s.release(&[2])?;
            fill(s, 2, &p, chunk, false)?;
            steps(s, 2, p.len(), &g)?;
            let alone = fill_last(s, 2, n, &tail, chunk)?;
            fails += same(&format!("the sequence the start was shared from, gone on with {} more", tail.len()), &alone, &source)?;
            s.release(&[0, 1, 2])?;
            // the sequence it shared from ends first: what the two held together stays the sharer's
            let again = begin(s)?;
            s.release(&[0])?;
            let after = fill_last(s, 1, again, &alt, chunk)?;
            fails += same("the same start, after the sequence it was shared from has ended", &want, &after)?;
        }
        s.release(&[0, 1, 2])?;
        // of a long sequence: layers whose attention slides keep a window and a chunk behind the sequence's end and give back the blocks before, so a step at the start
        // reads blocks it no longer holds, and nothing is shared; a model whose layers all read the whole sequence shares it as before
        if cuts && all + alt.len() < s.window() {
            fill(s, 0, &long, chunk, false)?;
            let got = s.share(0, 1, cut)?;
            let m = cut / 16 * 16;
            let held = window.is_none_or(|w| long.len().saturating_sub(w + chunk) / 16 <= m.saturating_sub(w) / 16);
            let should = if held { m } else { 0 };
            if got != should {
                println!("FAIL a start of {cut} tokens shared from a sequence of {}: {got} shared, where {should} should be", long.len());
                fails += 1;
            } else if got == 0 {
                let what = format!("a start of {cut} tokens is not shared from a sequence of {} (its sliding layers gave back the blocks a step there reads); a prompt in the slot asked for", long.len());
                fails += empty(s, 1, 2, &what, &alt)?;
            } else {
                let sharer = fill_last(s, 1, got, &alt, chunk)?;
                fill(s, 2, &long[..got], chunk, false)?;
                let want = fill_last(s, 2, got, &alt, chunk)?;
                fails += same(
                    &format!("a start of {cut} tokens shared from a sequence of {}: {got} of them, then {} others", long.len(), alt.len()),
                    &want,
                    &sharer,
                )?;
            }
            s.release(&[0, 1, 2])?;
            // a sequence that shared a start holds its sliding layers' blocks from the window before that start on, and none earlier: asked to go on from before the
            // start's end (the place is the start of a block both hold) it is refused where a step there reads earlier blocks, and is as it was; else it goes on from there
            let at = 3 * chunk;
            fill(s, 0, &long[..at + 16], chunk, false)?;
            let got = s.share(0, 1, at + 8)?;
            fill_from(s, 1, got, &alt, chunk, false)?;
            let (ask, to, whole) = (at - 4, at - 16, got + alt.len());
            let reads = |u: usize| window.map_or(0, |w| u.saturating_sub(w) / 16);
            let should = if reads(to) < reads(at) { 0 } else { to };
            let kept = s.resume(1, ask)?;
            if got != at || kept != should {
                println!(
                    "FAIL a sequence that shared a start of {at} tokens ({got} shared), asked to go on within {ask}: {kept} kept, where {should} should be"
                );
                fails += 1;
            } else if kept == 0 {
                let held = s.resume(1, whole)?;
                let sharer = fill_last(s, 1, whole, &tail, chunk)?;
                fill(s, 2, &long[..at], chunk, false)?;
                fill_from(s, 2, at, &alt, chunk, false)?;
                let want = fill_last(s, 2, whole, &tail, chunk)?;
                let what = format!(
                    "a sequence that shared a start of {at} tokens, asked to go on within {ask}: refused (it holds its sliding layers' blocks from the window before that start, none earlier) and as it was ({held} held); from its end, {} more",
                    tail.len()
                );
                fails += same(&what, &want, &sharer)? | (held != whole) as usize;
            } else {
                let sharer = fill_last(s, 1, to, &tail, chunk)?;
                fill(s, 2, &long[..at], chunk, false)?;
                let cut = s.resume(2, to)?;
                let want = fill_last(s, 2, to, &tail, chunk)?;
                let what = format!(
                    "a sequence that shared a start of {at} tokens, asked to go on within {ask}: from {to}, the start of the block both hold, then {} others",
                    tail.len()
                );
                fails += same(&what, &want, &sharer)? | (cut != to) as usize;
            }
            s.release(&[0, 1, 2])?;
        }
    }
    // blocks found by name (a step that finds them so): tokens a sequence ran are had again whoever holds their blocks, or no one
    if s.shares_starts() {
        // (a scope of this check's own: what is named here stays in the pools, and the conversations below, in the scope of requests with no salt, are not to find it)
        let root = crate::kv::block_root(0x6b65_6570_6368_6563);
        let both: Vec<u32> = [&p[..], &g[..]].concat();
        let keys = crate::kv::block_names(root, &both);
        // a prompt and steps, its blocks named, and the slot emptied: three blocks of it found
        fill(s, 0, &p, chunk, false)?;
        steps(s, 0, p.len(), &g)?;
        s.name(0, 0, &keys)?;
        s.release(&[0])?;
        let got = s.adopt(1, &keys[..3])?;
        if s.snap_every() > 0 {
            // (a recurrent model's start is found at a boundary whose states were kept, and this one ended at none: the sequence named its blocks at its end alone)
            let ok = got == 0;
            fails += !ok as usize;
            println!(
                "{} a start of 48 tokens whose states were kept at no boundary, looked for by name after the sequence that ran it has ended: {got} found (it should 0)",
                if ok { "PASS" } else { "FAIL" }
            );
        } else if got != 48 {
            println!("FAIL a start of 48 tokens looked for by name after the sequence that ran it has ended: {got} found");
            fails += 1;
        } else {
            let finder = fill_last(s, 1, got, &alt, chunk)?;
            fill(s, 2, &p, chunk, false)?;
            steps(s, 2, p.len(), &g[..got - p.len()])?;
            let want = fill_last(s, 2, got, &alt, chunk)?;
            fails += same(&format!("a start of 48 tokens found by name after the sequence that ran it has ended, then {} others", alt.len()), &want, &finder)?;
        }
        s.release(&[0, 1, 2])?;
        // a long sequence, named as it grows: a start of six chunks is found though the sequence no longer holds all a step there reads (its sliding layers gave blocks
        // back as it grew: they wait by their names); and the sequence is unharmed
        if all + alt.len() < s.window() {
            let keys = crate::kv::block_names(root, &long);
            // (a recurrent model's start is found at a boundary)
            let at = (6 * chunk).next_multiple_of(every.max(1));
            fill_named(s, 0, &long, chunk, &keys)?;
            let got = s.adopt(1, &keys[..at / 16])?;
            if got != at {
                println!("FAIL a start of {at} tokens looked for by name while the sequence that ran it holds {}: {got} found", long.len());
                fails += 1;
            } else {
                let finder = fill_last(s, 1, at, &alt, chunk)?;
                fill(s, 2, &long[..at], chunk, false)?;
                let want = fill_last(s, 2, at, &alt, chunk)?;
                let what = format!(
                    "a start of {at} tokens found by name while the sequence that ran it holds {} (it gave back blocks a step there reads; they wait by their names), then {} others",
                    long.len(),
                    alt.len()
                );
                fails += same(&what, &want, &finder)?;
                s.release(&[1, 2])?;
                let source = fill_last(s, 0, long.len(), &tail, chunk)?;
                fill(s, 2, &long, chunk, false)?;
                let alone = fill_last(s, 2, long.len(), &tail, chunk)?;
                fails += same(&format!("the sequence that ran it, gone on with {} more", tail.len()), &alone, &source)?;
            }
            s.release(&[0, 1, 2])?;
        }
    }
    // through the scheduler: a conversation's second turn (the prompt, the reply and more), and another's that leaves the reply out
    let reply = Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: 16,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let q = toks(40, 11);
    // (the other conversation is kept no longer than a chunk past the start the two share, so that sliding layers hold it still, and longer than twice the start, so that
    // it is not gone on in)
    let (xs, xa_more, yb_more) = (toks(50, 21), toks(40, 22), toks(40, 23));
    let (xa, yb): (Vec<u32>, Vec<u32>) = ([&xs[..], &xa_more[..]].concat(), [&xs[..], &yb_more[..]].concat());
    let (r1, p2, r2, hit, q2, rq, hit_q, rx, ry, hit_y) = {
        // (the step lent for the scheduler's time alone)
        let lent: &mut dyn ModelStep = &mut *s;
        let mut sched = Sched::new(lent, 2);
        let ask = |sched: &mut Sched<&mut dyn ModelStep>, prompt: &[u32]| -> Result<Vec<u32>> {
            let (tx, rx) = std::sync::mpsc::channel();
            sched.submit(Submit {
                prompt: prompt.to_vec(),
                reply: reply.clone(),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            while !sched.idle() {
                sched.tick()?;
            }
            let mut out = Vec::new();
            loop {
                match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => out.push(t),
                    Ev::Lp(_) | Ev::Progress(_) => {}
                    Ev::End(Ok(Finish::Length)) => return Ok(out),
                    Ev::End(f) => return err(format!("a sequence ended {f:?}")),
                }
            }
        };
        let r1 = ask(&mut sched, &p)?;
        let p2: Vec<u32> = [&p[..], &r1[..], &toks(12, 9)[..]].concat();
        let r2 = ask(&mut sched, &p2)?;
        let hit = sched.stats.hit as usize;
        ask(&mut sched, &q)?;
        let q2: Vec<u32> = [&q[..], &toks(20, 12)[..]].concat();
        let rq = ask(&mut sched, &q2)?;
        let hit_q = sched.stats.hit as usize - hit;
        // a third conversation, then one that begins as it does (50 tokens of the 105 it left): a slot of its own, the start shared
        let rx = ask(&mut sched, &xa)?;
        let before = sched.stats.hit as usize;
        let ry = ask(&mut sched, &yb)?;
        (r1, p2, r2, hit, q2, rq, hit_q, rx, ry, sched.stats.hit as usize - before)
    };
    s.release(&[0, 1, 2])?;
    // the same passes by hand, each token the step's own choice (the tokens given are the scheduler's, so one that differs does not move the ones after it): the chunks one after
    // another from `start`, the last one's sample, then the reply's tokens a step at a time. Where the engine computes experts on the host the scheduler's passes and these
    // are not the same calls of the expert cache (its places' state differs), so a token may differ where the row's lead is a near tie: such a token is taken as the
    // scheduler's (`Picks`), and one past `CLEAR_LEAD` is not
    struct Picks {
        tokens: Vec<u32>,
        leads: Vec<f32>,
    }
    let replay_in = |s: &mut dyn ModelStep, slot: i32, start: usize, chunks: &[&[u32]], reply: &[u32]| -> Result<Picks> {
        let (mut at, mut first) = (start, None);
        for (i, c) in chunks.iter().enumerate() {
            room(s, slot, at + c.len() + 1)?;
            first = s.prefill(&[slot], at, c, i + 1 == chunks.len())?;
            at += c.len();
        }
        let mut out = Picks { tokens: vec![first.ok_or_else(|| Error("no sample after a chunk".into()))?.token], leads: Vec::new() };
        if host {
            out.leads.push(lead_of(&s.logits(0)?));
        }
        for (i, &t) in reply[..reply.len() - 1].iter().enumerate() {
            room(s, slot, at + i + 2)?;
            out.tokens.push(s.decode(&[Row::new(t, at + i, &[slot])])?[0].token);
            if host {
                out.leads.push(lead_of(&s.logits(0)?));
            }
        }
        Ok(out)
    };
    // (whether the scheduler's reply is the passes' by hand: token for token, or where the engine computes experts on the host every token apart a near tie of the row's;
    // and in words)
    let as_by_hand = |by_hand: &Picks, r: &[u32]| -> bool {
        by_hand.tokens.len() == r.len()
            && by_hand.tokens.iter().zip(r).enumerate().all(|(j, (a, b))| a == b || (host && by_hand.leads.get(j).is_some_and(|&l| l <= CLEAR_LEAD)))
    };
    let told = |by_hand: &Picks, r: &[u32]| -> String {
        let apart = by_hand.tokens.iter().zip(r).filter(|(a, b)| a != b).count();
        if by_hand.tokens == r {
            "is the same passes' by hand, token for token".to_string()
        } else if as_by_hand(by_hand, r) {
            format!(
                "is the same passes' by hand but at {apart} tokens, each where the row's lead is {CLEAR_LEAD} or less (experts computed on the host: bits not held, a near tie taken either way)"
            )
        } else {
            format!("{r:?} against {:?} by hand", by_hand.tokens)
        }
    };
    let replay = |s: &mut dyn ModelStep, start: usize, chunks: &[&[u32]], reply: &[u32]| replay_in(s, 0, start, chunks, reply);
    // (the first turn left the prompt and its reply but the last token in the slot)
    let held = p.len() + r1.len() - 1;
    let first = as_by_hand(&replay(s, 0, &pieces(&p, 0, chunk, every), &r1)?, &r1);
    let second = replay(s, held, &pieces(&p2, held, chunk, every), &r2)?;
    s.release(&[0])?;
    let ok = hit == held && first && as_by_hand(&second, &r2);
    fails += !ok as usize;
    println!(
        "{} a conversation's second turn through the scheduler: it went on from {hit} of its {} prompt tokens (the slot held {held}); its reply {}{}",
        if ok { "PASS" } else { "FAIL" },
        p2.len(),
        told(&second, &r2),
        if first { "" } else { " (the first turn's is not)" }
    );
    // the turn that leaves the reply out: from the prompt's end where the model can (two passes by hand: the prompt, the rest), else from its first token (one)
    let should = if cuts || marks { q.len() } else { 0 };
    let by_hand = if hit_q > 0 {
        replay(s, 0, &[pieces(&q, 0, chunk, every), pieces(&q2, q.len(), chunk, every)].concat(), &rq)?
    } else {
        replay(s, 0, &pieces(&q2, 0, chunk, every), &rq)?
    };
    s.release(&[0])?;
    let ok = hit_q == should && as_by_hand(&by_hand, &rq);
    fails += !ok as usize;
    println!(
        "{} a second turn that leaves the reply out: it went on from {hit_q} of its {} prompt tokens (it should from {should}); its reply {}",
        if ok { "PASS" } else { "FAIL" },
        q2.len(),
        told(&by_hand, &rq)
    );
    // the conversation that begins as another does: the start's full blocks shared where the model has no state; a recurrent model's states kept at the newest boundary
    // within it (the other's mark is past what the two share); with no states kept (DeepSeek-V4): from its first token there. By hand: the other conversation as the
    // scheduler ran it, the start shared, the rest (a recurrent model: its own pieces from its first token, which give the states the other's kept); or the prompt whole.
    let should = if cuts {
        xs.len() / 16 * 16
    } else if every > 0 {
        xs.len() / every * every
    } else {
        0
    };
    let none = || Picks { tokens: Vec::new(), leads: Vec::new() };
    let by_hand = if hit_y > 0 && !cuts {
        let first = as_by_hand(&replay(s, 0, &pieces(&xa, 0, chunk, every), &rx)?, &rx);
        let y = replay_in(s, 1, 0, &pieces(&yb, 0, chunk, every), &ry)?;
        if first {
            y
        } else {
            none()
        }
    } else if hit_y > 0 {
        let chunks = pieces(&xa, 0, chunk, every);
        let first = as_by_hand(&replay(s, 0, &chunks, &rx)?, &rx);
        let got = s.share(0, 1, xs.len())?;
        let y = replay_in(s, 1, got, &[&yb[got..]], &ry)?;
        if first && got == hit_y {
            y
        } else {
            none()
        }
    } else {
        replay(s, 0, &pieces(&yb, 0, chunk, every), &ry)?
    };
    s.release(&[0, 1])?;
    let ok = hit_y == should && as_by_hand(&by_hand, &ry);
    fails += !ok as usize;
    println!(
        "{} a conversation that begins as another does, through the scheduler: {hit_y} of its {} prompt tokens shared (it should {should}); its reply {}",
        if ok { "PASS" } else { "FAIL" },
        yb.len(),
        told(&by_hand, &ry)
    );
    s.trace_choices(false);
    if fails > 0 {
        return err(format!("keepcheck {case}: {fails} failed"));
    }
    println!("keepcheck {case}: PASS");
    Ok(())
}

/// `keepcheck CASE --kv-host [--level L] [--kv12]` (#569: the host tier of KV pages on the description executor), run with a small KV budget (GLYD_ENGINE_PAGES)
/// so that other conversations need the blocks a finished one holds. Through the scheduler with the tier on (`Sched::host_tier`): a conversation's first turn; then
/// two others, in another scope, long enough that the first's kept slot is emptied for room and its named blocks are taken for theirs, each copied to the host
/// first; then the first's second turn (its prompt, its reply and more), whose start is found on the host and copied back. Held:
///   - the tier is on for the case, the first's blocks went to the host and came back for the second turn (/stats `kv_host`: stored, returned), and the second turn
///     found the start a sequence that never lost a block finds by name: its whole blocks (the largest blocks a group has: DeepSeek-V4's compressed entries'), or,
///     where the model has recurrent states, its prompt's end (a boundary whose states were kept, which went to the host with the block that ends there);
///   - both replies are, token for token, the same passes' by hand in a slot that never lost a block: the first turn's (its prompt's end marked, as the scheduler
///     marks it), the slot cut back to the start found, then the second turn's pieces. The blocks came back bit for bit, or a token would part. (Where the engine
///     computes experts on the host, a token apart only where the row's lead is a near tie: `keepcheck`'s rule.)
///   - before that, the second turn is asked twice with the copy back made to fail: each time its request ends with the error, and no block is found by a name whose
///     bytes did not come.
///   - before all that, for a model with recurrent states, a conversation's blocks are copied back by hand so that the block its states end in comes into the place it left: its
///     second turn is the one of a slot that never lost a block, its tokens and its rows of logits to the bit, the one from states made zeros on purpose is not, and
///     the one copied back over those is again.
pub fn keep_host_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, ModelStep, Reply, Row, Sched, Submit};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
    use std::sync::Arc;
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let mut e: Dyn = match a.flag("dir") {
        Some(dir) => {
            let o = DynOpts { ctx: a.num("ctx", 4096usize)?, chunk: a.num("chunk", 256usize)?, graph: true, device: 0, layout: level_layout(level)? };
            load_dyn(case, Path::new(dir), &o, level)?
        }
        None => random_dyn_routed(case, level, level_layout(level)?, "keepcheck", None)?.0,
    };
    if a.has("kv12") {
        let v = e.desc().vocab as u32;
        let prompts: Vec<Vec<u32>> = (0..4u32).map(|k| (0..320u32).map(|i| 3 + (i * 7919 + k * 104_729) % (v - 3)).collect()).collect();
        let t = crate::dynamic::kv12::calibrate(&mut e, &prompts, "keepcheck")?;
        e.set_kv12(Some(t));
    }
    let twelve = Gen::held(&e).is_some_and(|h| h.kv_type == crate::plan::kv_format_of(true));
    let (vocab, cuts, marks, host, unit) = (e.desc().vocab as u32, e.cuts(), e.can_mark(), host_experts(&e), e.whole_start());
    // (a model with recurrent states keeps them at boundaries: 32 tokens apart, or as far apart as the largest blocks, as `keepcheck` asks)
    if !cuts && marks {
        e.ask_state_every(if unit % 32 == 0 { unit } else { 2 * unit });
    }
    let Some((k, s)) = e.as_step(3)? else { return err(format!("{case}: no scheduler's step")) };
    if k < 3 || !s.keeps() || !s.shares_starts() {
        return err(format!(
            "{case}: {k} sequences; the host tier needs a step that keeps finished sequences ({}) and finds blocks by name ({})",
            s.keeps(),
            s.shares_starts()
        ));
    }
    let (chunk, every, window) = (s.chunk(), s.snap_every(), s.window());
    let toks = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 7919 + seed * 104_729) % (vocab - 3)).collect() };
    // (a prompt a whole number of the largest blocks and of the boundaries; its reply's first 16 tokens fill a block of their own)
    let step = unit.max(every).max(16);
    let (p, reply_n) = (toks(64usize.next_multiple_of(step), 1), 20);
    let held = p.len() + reply_n - 1;
    let found_want = if cuts { held / unit * unit } else { p.len() };
    // (the others: long enough that one of them needs nearly every block of a group, a short reply each)
    let other = window.saturating_sub(48).max(2 * step);
    println!(
        "{case} at {level}{}: a chunk {chunk}, a sequence of {window} tokens at most (GLYD_ENGINE_PAGES={}); boundaries every {every}; a prompt of {}, others of {other}; experts computed on the host: {host}",
        if twelve { ", keys and values in 12-bit pages" } else { "" },
        std::env::var("GLYD_ENGINE_PAGES").unwrap_or_else(|_| "not set".into()),
        p.len()
    );
    let reply = |n: usize| Reply {
        params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
        max_new: n,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    let ask = |sched: &mut Sched<&mut dyn ModelStep>, prompt: &[u32], n: usize, salt: u64| -> Result<(Vec<u32>, usize)> {
        let (tx, rx) = std::sync::mpsc::channel();
        let cached = Arc::new(AtomicU32::new(0));
        sched.submit(Submit {
            prompt: prompt.to_vec(),
            reply: reply(n),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            salt,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        while !sched.idle() {
            sched.tick()?;
        }
        let mut out = Vec::new();
        loop {
            match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                Ev::Token(t) => out.push(t),
                Ev::Lp(_) | Ev::Progress(_) => {}
                Ev::End(Ok(Finish::Length)) => return Ok((out, cached.load(Relaxed) as usize)),
                Ev::End(f) => return err(format!("a sequence ended {f:?}")),
            }
        }
    };
    let kv_host = |sched: &Sched<&mut dyn ModelStep>| -> serde_json::Value {
        serde_json::from_str::<serde_json::Value>(&crate::sched::stats_json_of(sched.context())).map_or(serde_json::Value::Null, |v| v["kv_host"].clone())
    };
    let mut fails = 0;
    let as_by_hand = |by_hand: &(Vec<u32>, Vec<f32>), r: &[u32]| -> bool {
        by_hand.0.len() == r.len()
            && by_hand.0.iter().zip(r).enumerate().all(|(j, (a, b))| a == b || (host && by_hand.1.get(j).is_some_and(|&l| l <= CLEAR_LEAD)))
    };
    if cuts {
        println!("SKIPPED a conversation's states back from the host with the block they end in, into the place it left: this model's layers keep no states by block");
    } else {
        // The case put together by hand, for no conversation through the scheduler was seen to come to it: the block a conversation's states end in comes back into the
        // very place it left, where the pool of states, kept by name and block, still lists what it held.
        let q = toks(p.len(), 5);
        let q2: Vec<u32> = [&q[..], &toks(32, 6)[..]].concat();
        let names = crate::kv::block_names(crate::kv::block_root(9), &q);
        let end = names.len() - 1;
        // (the second turn in slot 0 from the end of the first, and twelve tokens of its own choice, with each row's lead and the hash of its logits' bits: a random
        // model may choose the same tokens from states that are wrong, and its rows are other rows; the slot emptied)
        type Turn = ((Vec<u32>, Vec<f32>), Vec<u64>);
        let go = |s: &mut dyn ModelStep| -> Result<Turn> {
            let (mut at, mut last, mut leads, mut rows) = (q.len(), None, Vec::new(), Vec::new());
            for c in pieces(&q2, q.len(), chunk, every) {
                room(s, 0, at + c.len() + 1)?;
                last = s.prefill(&[0], at, c, at + c.len() == q2.len())?;
                at += c.len();
            }
            let mut out = vec![last.ok_or_else(|| Error("no sample after a chunk".into()))?.token];
            loop {
                let row = s.logits(0)?;
                leads.push(lead_of(&row));
                rows.push(hash_of(&row));
                if out.len() == 12 {
                    break;
                }
                room(s, 0, at + out.len() + 1)?;
                out.push(s.decode(&[Row::new(out[out.len() - 1], at + out.len() - 1, &[0])])?[0].token);
            }
            s.release(&[0])?;
            Ok(((out, leads), rows))
        };
        // (the first turn, its blocks named and copied to the host, and the second in the slot that never lost them)
        s.host_spill(true);
        let mut at = 0;
        for c in pieces(&q, 0, chunk, every) {
            room(s, 0, at + c.len() + 1)?;
            s.prefill(&[0], at, c, at + c.len() == q.len())?;
            at += c.len();
        }
        s.name(0, 0, &names)?;
        let was = s.block_named(names[end]);
        s.host_save(&names)?;
        let blocks: Vec<_> = s.host_spilled().into_iter().map(|(k, b)| (k, Arc::new(b))).collect();
        let hand = go(s)?;
        // (pushed out: one slot takes every block and gives them back; a second then holds those that would be given before the place left. Copied back, and gone on with)
        let back = |s: &mut dyn ModelStep| -> Result<(bool, Turn)> {
            room(s, 1, window)?;
            let left = names.iter().all(|&n| s.block_named(n).is_none());
            s.release(&[1])?;
            drop(s.host_spilled());
            let mut before = 0;
            while s.block_next(end) != was && before + 16 < window {
                before += 16;
                room(s, 2, before)?;
            }
            let got = s.adopt_host(0, &names, &blocks);
            s.release(&[2])?;
            let same = left && was.is_some() && got? == Some(q.len()) && s.block_named(names[end]) == was;
            Ok((same, go(s)?))
        };
        let plain = back(s);
        // (then with states made zeros on purpose, which the comparison must see; and once more, over those zeros)
        let rest = match &plain {
            Ok(_) => {
                crate::dynamic::fail_copy_back(crate::dynamic::Fault::SpoiledStates);
                Some((back(s)?, back(s)?))
            }
            Err(_) => None,
        };
        s.host_spill(false);
        let (ok, said) = match (&plain, &rest) {
            (Ok(a), Some((zeros, over))) => {
                // (experts computed on the host round a pass as they are shared out: held to its tokens alone there)
                let as_hand = |t: &Turn| as_by_hand(&hand.0, &t.0 .0) && (host || hand.1 == t.1);
                let (first, seen, then) = (as_hand(&a.1), !as_hand(&zeros.1), as_hand(&over.1));
                let same = a.0 && zeros.0 && over.0;
                let apart = |t: &Turn| hand.1.iter().zip(&t.1).filter(|(a, b)| a != b).count();
                let word = |t: &Turn| {
                    let tokens = if hand.0 .0 == t.0 .0 { "the same tokens" } else { "NOT the same tokens" };
                    format!("{tokens}, {} of {} rows of logits not the same to the bit", apart(t), hand.1.len())
                };
                (
                    first && seen && then && same,
                    format!(
                        "in the place it left all three times: {same}; the second turn against the same passes in a slot that never lost a block: {}; from states made zeros on purpose: {}{}; copied back again over those: {}",
                        word(&a.1),
                        word(&zeros.1),
                        if seen { ", as it must be" } else { ": this comparison does not see wrong states" },
                        word(&over.1)
                    ),
                )
            }
            (Err(e), _) => (false, format!("the copy back ended with an error: {}", e.msg)),
            (Ok(_), None) => (false, "not run to its end".to_string()),
        };
        fails += !ok as usize;
        println!(
            "{} a conversation's states back from the host with the block they end in ({:?}), into the place it left: {said}",
            if ok { "PASS" } else { "FAIL" },
            was
        );
    }
    let (r1, r2, p2, found, stored, returned) = {
        let lent: &mut dyn ModelStep = &mut *s;
        let mut sched = Sched::new(lent, 2).host_tier(1 << 30);
        if let (false, why) = sched.host_tier_state() {
            return err(format!("keepcheck {case} --kv-host: the host tier is off: {}", why.unwrap_or("not asked for")));
        }
        let (r1, _) = ask(&mut sched, &p, reply_n, 7)?;
        for j in 0..2 {
            ask(&mut sched, &toks(other, 20 + j), 8, 8)?;
        }
        let stored = kv_host(&sched)["stored"].as_u64().unwrap_or(0);
        // (prompts priced at 1,000 tokens a second, as the scheduler's own test prices them: the copy back pays, whatever this GPU's rates)
        (sched.stats.pass_tokens, sched.stats.pass_ns) = (1000, 1_000_000_000);
        let p2: Vec<u32> = [&p[..], &r1[..], &toks(12, 9)[..]].concat();
        // (first asked twice with the copy back made to fail, before the bytes are copied and after: the request ends with the error, as a server ends it, and no
        // block the copy took is found by the name it was for, or the turn asked again would go on from another conversation's keys and values)
        let names = crate::kv::block_names(crate::kv::block_root(7), &p2);
        for at in [crate::dynamic::Fault::BeforeCopy, crate::dynamic::Fault::AfterCopy] {
            let before = sched.held_by_name(&names);
            crate::dynamic::fail_copy_back(at);
            let failed = match ask(&mut sched, &p2, 12, 7) {
                Ok(_) => false,
                Err(e) => {
                    let ours = e.msg.contains("a check's failure");
                    sched.fail(&e);
                    ours
                }
            };
            let after = sched.held_by_name(&names);
            let ok = failed && after == before && after < found_want;
            fails += !ok as usize;
            println!(
                "{} a copy back that fails ({at:?}): {}, and the names find {after} tokens on the GPU, as before it ({before})",
                if ok { "PASS" } else { "FAIL" },
                if failed { "its request ended with the error" } else { "it did not fail" }
            );
        }
        let (r2, found) = ask(&mut sched, &p2, 12, 7)?;
        let h = kv_host(&sched);
        println!("  /stats kv_host after the second turn: {h}");
        (r1, r2, p2, found, stored, h["returned"].as_u64().unwrap_or(0))
    };
    s.release(&[0, 1, 2])?;
    let ok = stored > 0 && returned > 0 && found == found_want;
    fails += !ok as usize;
    println!(
        "{} the first conversation's blocks left the GPU for the others' ({stored} blocks stored on the host) and its second turn found {found} of its {} prompt tokens (it should {found_want}), {returned} blocks copied back",
        if ok { "PASS" } else { "FAIL" },
        p2.len()
    );
    // the same passes by hand in a slot that never lost a block: the first turn (its prompt's end marked, as the scheduler marks it), the slot cut back to the start
    // found, the second turn's pieces from there. Each token the step's own choice; where the engine computes experts on the host, a near tie may part (`keepcheck`'s rule)
    fn pieces(t: &[u32], start: usize, chunk: usize, every: usize) -> Vec<&[u32]> {
        let (mut out, mut at) = (Vec::new(), start);
        while at < t.len() {
            let mut n = (t.len() - at).min(chunk);
            if every > 0 {
                n = n.min((at / every + 1) * every - at);
            }
            out.push(&t[at..at + n]);
            at += n;
        }
        out
    }
    let replay = |s: &mut dyn ModelStep, start: usize, chunks: &[&[u32]], reply: &[u32], mark: bool| -> Result<(Vec<u32>, Vec<f32>)> {
        let (mut at, mut first) = (start, None);
        for (i, c) in chunks.iter().enumerate() {
            room(s, 0, at + c.len() + 1)?;
            first = s.prefill(&[0], at, c, i + 1 == chunks.len())?;
            at += c.len();
        }
        if mark {
            s.mark(0, at)?;
        }
        let (mut tokens, mut leads) = (vec![first.ok_or_else(|| Error("no sample after a chunk".into()))?.token], Vec::new());
        if host {
            leads.push(lead_of(&s.logits(0)?));
        }
        for (i, &t) in reply[..reply.len() - 1].iter().enumerate() {
            room(s, 0, at + i + 2)?;
            tokens.push(s.decode(&[Row::new(t, at + i, &[0])])?[0].token);
            if host {
                leads.push(lead_of(&s.logits(0)?));
            }
        }
        Ok((tokens, leads))
    };
    let first = replay(s, 0, &pieces(&p, 0, chunk, every), &r1, true)?;
    // (a turn that found nothing, or a slot that cannot be gone on in from there, runs from an empty slot)
    let cut = if found > 0 { s.resume(0, found)? } else { 0 };
    if cut == 0 {
        s.release(&[0])?;
    }
    let second = replay(s, cut, &pieces(&p2, cut, chunk, every), &r2, false)?;
    s.release(&[0])?;
    let ok = as_by_hand(&first, &r1) && as_by_hand(&second, &r2) && cut == found;
    fails += !ok as usize;
    println!(
        "{} the two turns' replies against the same passes by hand in a slot that never lost a block (cut back to {cut} of {held}): the first {}, the second {}",
        if ok { "PASS" } else { "FAIL" },
        if first.0 == r1 { "token for token".to_string() } else { format!("{r1:?} against {:?}", first.0) },
        if second.0 == r2 { "token for token".to_string() } else { format!("{r2:?} against {:?}", second.0) }
    );
    if fails > 0 {
        return err(format!("keepcheck {case} --kv-host: {fails} failed"));
    }
    println!("keepcheck {case} --kv-host: PASS");
    Ok(())
}

/// `samplecheck CASE [--users N] [--tokens T] [--level L] [--vocab V] [--split CUT --devices A,B | --tp A,B]` (development, R4a #138: sampling on the GPU; `sample_routes` for --split and --tp): the case's random model served by the scheduler to N requests at
/// once whose draws differ (greedy and drawn with nothing on the row; a JSON schema's grammar greedy and drawn; the repetition, presence and frequency penalties; a bias; an allowed list;
/// a least length; a flat top-p, a min-p alone, a top-k of 200, with log-probabilities), the rows their draws see made on the GPU (`sampler::Proc`) and drawn from the GPU's view of
/// them (`sampler::View`): every request's tokens and log-probabilities against the host's draws from the whole rows of the same steps (GLYD_ENGINE_HOST_SAMPLING's), a grammar's
/// document against its schema, no row read on the host at once or alone, and each request at once against its run alone: token for token, and its log-probabilities to the bit,
/// where a step's rows are each their own pass's bits (prompts one a pass,
/// GLYD_ENGINE_BATCH_PREFILL=0, as `usercheck` holds them, and 16 users or fewer: the rows a pass keeps the bits of; more are counted here), else counted (a prompt run beside others
/// rounds its rows' values otherwise, #528, and a drawn token may then differ). Then the host's time a step both ways, on this model and for 8 and 64 rows of a vocabulary of V (262,144 by default: the rows of
/// requests with the penalties, a bias and a top-k, half of them an allowed list of half the tokens) read and drawn on the host, or made on the GPU and drawn from their candidates.
pub fn sample_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sampler::{Lp, Params};
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("penguin");
    let users: usize = a.num("users", 8usize)?;
    let tokens: usize = a.num("tokens", 24usize)?;
    let (mut e, _) = random_dyn_routed(case, level, None, "samplecheck", None)?;
    let v = e.desc().vocab;
    // (the end tokens: the model's, else its last token, which every request then takes as a stop token)
    let ends: Vec<u32> = e.desc().eos.iter().filter(|&&t| t >= 0 && (t as usize) < v).map(|&t| t as u32).collect();
    let (ends, stop) = if ends.is_empty() { (vec![v as u32 - 1], vec![v as u32 - 1]) } else { (ends, Vec::new()) };
    // (a vocabulary for the grammar: the 256 bytes, then words of their own, the end tokens special)
    let mut bytes: Vec<Vec<u8>> = (0..v).map(|t| if t < 256 { vec![t as u8] } else { format!("w{t}").into_bytes() }).collect();
    for &t in &ends {
        bytes[t as usize] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
    }
    let g = crate::constrain::Grammars::new(bytes.clone(), &ends, v).map_err(Error)?;
    let schema = r#"{"type":"object","properties":{"city":{"enum":["Paris","Rome","Oslo"]},"days":{"type":"integer","minimum":1,"maximum":9},"sunny":{"type":"boolean"}},"required":["city","days","sunny"],"additionalProperties":false}"#;
    let c = g.compile(&crate::constrain::Spec::JsonSchema(schema.into())).map_err(Error)?;
    let allowed: Vec<u32> = (0..v as u32).step_by(5).chain(ends.iter().copied()).collect();
    let d = Params::default();
    let kinds: Vec<(&str, Params, Option<usize>)> = vec![
        ("greedy", Params { temperature: 0.0, ..d.clone() }, None),
        ("top-k 20", Params { temperature: 0.9, top_k: 20, seed: 1, ..d.clone() }, None),
        ("a JSON schema, greedy, log-probabilities", Params { temperature: 0.0, constraint: Some(c.clone()), ..d.clone() }, Some(3)),
        (
            "a JSON schema, top-p 0.95, repetition 1.1",
            Params { temperature: 0.8, top_p: 0.95, repetition_penalty: 1.1, constraint: Some(c.clone()), seed: 2, ..d.clone() },
            None,
        ),
        (
            "repetition 1.3, presence 0.5, top-p 0.9",
            Params { temperature: 1.0, top_p: 0.9, repetition_penalty: 1.3, presence_penalty: 0.5, seed: 3, ..d.clone() },
            None,
        ),
        (
            "a bias, frequency 0.4, greedy, log-probabilities",
            Params { temperature: 0.0, logit_bias: vec![(5, 4.0), (100, -100.0), (v as u32 - 9, 2.5)], frequency_penalty: 0.4, ..d.clone() },
            Some(2),
        ),
        ("an allowed list, min-p 0.1", Params { temperature: 1.0, min_p: 0.1, allowed: allowed.clone(), seed: 4, ..d.clone() }, None),
        ("a least length, repetition 1.05, the whole row", Params { temperature: 1.0, min_tokens: 10, repetition_penalty: 1.05, seed: 5, ..d.clone() }, None),
        ("a flat top-p 0.999, log-probabilities", Params { temperature: 1.2, top_p: 0.999, seed: 6, ..d.clone() }, Some(4)),
        ("min-p 0.05", Params { temperature: 1.0, min_p: 0.05, seed: 7, ..d.clone() }, None),
        ("top-k 200, top-p 0.9", Params { temperature: 0.9, top_k: 200, top_p: 0.9, seed: 8, ..d.clone() }, None),
        (
            "a JSON schema, top-k 200, presence 0.4, min-p 0.02",
            Params { temperature: 1.0, top_k: 200, min_p: 0.02, presence_penalty: 0.4, constraint: Some(c.clone()), seed: 9, ..d.clone() },
            None,
        ),
        (
            "top-p 0.95, frequency 0.3, a bias, log-probabilities",
            Params { temperature: 0.8, top_p: 0.95, frequency_penalty: 0.3, logit_bias: vec![(7, 1.5)], seed: 10, ..d.clone() },
            Some(2),
        ),
    ];
    let prompts: Vec<Vec<u32>> =
        (0..users).map(|k| (0..(5 + 7 * (k % 9)) as u32).map(|i| 3 + (i * 7919 + k as u32 * 104_729) % (v as u32 - 3)).collect()).collect();
    let reply = |u: usize| Reply {
        params: kinds[u % kinds.len()].1.clone(),
        max_new: tokens,
        ignore_eos: false,
        logprobs: kinds[u % kinds.len()].2,
        stop_ids: stop.clone(),
        progress: false,
        adapter: 0,
    };
    type Got = (Vec<u32>, Vec<Lp>, Finish);
    // the requests `which` through the scheduler at once: each one's tokens, log-probabilities and end, with the scheduler's figures
    let run = |e: &mut Dyn, which: &[usize]| -> Result<(Vec<Got>, crate::sched::Stats)> {
        let Some((k, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, k).keeping(false);
        let rxs: Vec<_> = which
            .iter()
            .map(|&u| {
                let (tx, rx) = std::sync::mpsc::channel();
                s.submit(Submit {
                    prompt: prompts[u].clone(),
                    reply: reply(u),
                    out: tx,
                    abort: Default::default(),
                    resumed: Default::default(),
                    cached: Default::default(),
                    created: Default::default(),
                    salt: 0,
                    pin: 0,
                    priority: 0,
                    key: 0,
                    images: Vec::new(),
                });
                rx
            })
            .collect();
        while !s.idle() {
            s.tick()?;
        }
        let got = rxs
            .iter()
            .map(|r| {
                let (mut toks, mut lps) = (Vec::new(), Vec::new());
                loop {
                    match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                        Ev::Token(t) => toks.push(t),
                        Ev::Lp(l) => lps.push(l),
                        Ev::Progress(_) => {}
                        Ev::End(f) => return f.map(|f| (toks, lps, f)).map_err(|e| Error(e.msg)),
                    }
                }
            })
            .collect::<Result<Vec<Got>>>()?;
        Ok((got, s.stats))
    };
    let all: Vec<usize> = (0..users).collect();
    e.host_sampling = false;
    let (gpu, st_gpu) = run(&mut e, &all)?;
    e.host_sampling = true;
    let (host, st_host) = run(&mut e, &all)?;
    e.host_sampling = false;
    let mut fails = 0;
    let strict = !crate::dynamic::batch_prefill() && users <= 16;
    let (mut like_alone, mut read_alone) = (0, 0);
    // (a served token's log-probabilities to the bit: the token, its log-probability, and each of the likeliest tokens and theirs)
    let bits = |l: &Lp| (l.token, l.logprob.to_bits(), l.top.iter().map(|&(t, x)| (t, x.to_bits())).collect::<Vec<_>>());
    let lp_off = |a: &Lp, b: &Lp| {
        let tops = a.top.iter().zip(&b.top).map(|(x, y)| if x.0 == y.0 { (x.1 - y.1).abs() } else { f64::INFINITY }).fold(0f64, f64::max);
        if a.token != b.token || a.top.len() != b.top.len() {
            f64::INFINITY
        } else {
            (a.logprob - b.logprob).abs().max(tops)
        }
    };
    for u in 0..users {
        let (alone, st_alone) = run(&mut e, &[u])?;
        let (name, g_, h_, a_) = (kinds[u % kinds.len()].0, &gpu[u], &host[u], &alone[0]);
        let worst = g_.1.iter().zip(&h_.1).map(|(x, y)| lp_off(x, y)).fold(0f64, f64::max);
        let mut why = Vec::new();
        like_alone += (g_.0 == a_.0) as usize;
        read_alone += st_alone.row_reads;
        if g_.0 != a_.0 && strict {
            why.push(format!("at once {:?} against alone {:?}", g_.0, a_.0));
        }
        // (a row's log-probabilities are its own whatever shares its step: where the tokens are the same, the same bits)
        if strict && g_.0 == a_.0 && g_.1.iter().map(bits).ne(a_.1.iter().map(bits)) {
            let apart = g_.1.iter().zip(&a_.1).map(|(x, y)| lp_off(x, y)).fold(0f64, f64::max);
            why.push(format!("log-probabilities at once not the bits alone ({apart:.2e} apart at most)"));
        }
        if st_alone.row_reads > 0 {
            why.push(format!("alone, {} of its draws read the row", st_alone.row_reads));
        }
        if g_.0 != h_.0 {
            why.push(format!("on the GPU {:?} against the host's {:?}", g_.0, h_.0));
        }
        if g_.1.len() != h_.1.len() || worst >= 1e-5 {
            why.push(format!("log-probabilities {} against {} of the host's, {worst:.2e} apart at most", g_.1.len(), h_.1.len()));
        }
        // (a grammar's reply that ended: its text is a document of the schema)
        if kinds[u % kinds.len()].1.constraint.is_some() && g_.2 == Finish::Stop {
            let text: Vec<u8> = g_.0.iter().flat_map(|&t| bytes[t as usize].clone()).collect();
            let ok = serde_json::from_slice::<serde_json::Value>(&text).ok().is_some_and(|j| {
                j["city"].as_str().is_some_and(|c| ["Paris", "Rome", "Oslo"].contains(&c))
                    && j["days"].as_i64().is_some_and(|d| (1..=9).contains(&d))
                    && j["sunny"].is_boolean()
                    && j.as_object().is_some_and(|o| o.len() == 3)
            });
            if !ok {
                why.push(format!("the grammar's text {:?} is no document of its schema", String::from_utf8_lossy(&text)));
            }
        }
        fails += !why.is_empty() as usize;
        println!(
            "{} request {u} ({name}; {} tokens, {:?}{}; alone {} rows read): {}",
            if why.is_empty() { "PASS" } else { "FAIL" },
            g_.0.len(),
            g_.2,
            if g_.1.is_empty() { String::new() } else { format!(", log-probabilities {worst:.1e} from the host's") },
            st_alone.row_reads,
            match (why.is_empty(), g_.0 == a_.0) {
                (true, true) => "at once the host's draws and the run alone".to_string(),
                (true, false) => "at once the host's draws; alone another reply (a step's rows rounded otherwise: counted)".to_string(),
                _ => why.join("; "),
            }
        );
    }
    println!(
        "{like_alone} of {users} replies at once the reply alone ({}); the requests alone read {read_alone} rows",
        if strict {
            "prompts one a pass and 16 users or fewer: each required"
        } else {
            "a prompt beside others or a step of more than 16 rows rounds the rows' values: counted"
        }
    );
    let per = |st: &crate::sched::Stats| (st.before_ns + st.after_ns) as f64 / 1e3 / st.steps.max(1) as f64;
    println!(
        "{users} requests at once on the random {case} model (a vocabulary of {v}): rows read {} with the rows made on the GPU, {} on the host; the host's time a step {:.1} us and {:.1} us ({} and {} steps)",
        st_gpu.row_reads,
        st_host.row_reads,
        per(&st_gpu),
        per(&st_host),
        st_gpu.steps,
        st_host.steps
    );
    if st_host.row_reads == 0 {
        println!("FAIL the host's run read no row (GLYD_ENGINE_HOST_SAMPLING's draws were not the host's)");
        fails += 1;
    }
    if st_gpu.row_reads > 0 {
        println!("FAIL {} rows read on the host with the rows made on the GPU (none is to be)", st_gpu.row_reads);
        fails += 1;
    }
    // (--split CUT [--devices A,B] or --tp A,B: the same requests on the model cut into stages or across GPUs, each against one GPU's reply alone, to the bit)
    let (cuts, devices) = crate::dynamic::split::split_args(a)?;
    let tp = crate::dynamic::split::tp_args(a)?;
    if !cuts.is_empty() || tp.is_some() {
        fails +=
            sample_routes(case, level, &prompts, &|u| reply(u), &kinds.iter().map(|k| k.0.to_string()).collect::<Vec<_>>(), &cuts, &devices, tp.as_deref())?;
    }
    // the host's time a step for rows of a vocabulary's size (--vocab 0: none)
    let tv: usize = a.num("vocab", 262_144usize)?;
    for rows in [8usize, 64].into_iter().filter(|_| tv > 0) {
        let (host_ms, gpu_ms) = time_rows(&e, rows, tv)?;
        println!(
            "the host's time a step for {rows} rows of {tv} (the penalties over a prompt of 2,000, a bias, a top-k of 40; every other one an allowed list of half the tokens): {host_ms:.3} ms reading the rows and drawing on the host, {gpu_ms:.3} ms with the rows made on the GPU ({:.3} ms less)",
            host_ms - gpu_ms
        );
    }
    if fails > 0 {
        return err(format!("{fails} checks failed"));
    }
    println!("PASS samplecheck {case}: {users} requests, no row read on the host");
    Ok(())
}

/// `promptlpcheck CASE [--tokens N] [--top K]` (development, #576: a prompt's log-probabilities against the CPU reference): the case's random model on the
/// executor at the lossless level, one request through the scheduler that asks for its prompt's log-probabilities (`Params::prompt_logprobs`, the path
/// `prompt_logprobs` takes on the server) with the scheduler recording the row each is read from. Held: one `Lp` for each of the prompt's tokens after the
/// first, of that token; each within 1e-5 of the log-probabilities of the engine's own row (what `samplecheck` holds the GPU's to the host's by); the rows
/// against the case's CPU f32 reference fed the same tokens (the first as its prompt, the rest a step each, as the scheduler reads them), within the kind's
/// bound (`KIND_BOUND`, as `logitscheck` holds a row); and the same request again, its prompt then in the cache, the same log-probabilities to the bit, so
/// that a text's sum is the same on a second run. Printed beside them: how far each token's log-probability is from the reference's own, the largest and the mean.
pub fn prompt_lp_check(a: &crate::args::Args) -> Result<()> {
    use crate::conv::Gen;
    use crate::sampler::{logprobs_of, Lp, Params};
    use crate::sched::{Ev, Reply, Sched, Submit};
    let case = a.need(1, "CASE")?;
    let (n, k): (usize, usize) = (a.num("tokens", 48usize)?, a.num("top", 5usize)?);
    if n < 2 {
        return err("promptlpcheck: --tokens of 2 at least (the first token has no log-probability)");
    }
    let Some(cpu) = find_case(case)?.cpu else { return err(format!("{case}: no CPU reference")) };
    let dir = std::env::temp_dir().join(format!("glyd-promptlpcheck-{case}-{}", std::process::id()));
    let ran: Result<usize> = (|| {
        random_model(case, &dir)?;
        let mut e = load_dyn(case, &dir, &dyn_opts(None), "penguin")?;
        let p = token_list(n, e.desc().vocab, 0);
        let Some((users, step)) = e.as_step(1)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, users).recording_rows(true);
        // one request for `p` with its prompt's log-probabilities: they, and the rows the scheduler read (the last is the reply's one token's)
        let ask = |s: &mut Sched<_>| -> Result<(Vec<Lp>, Vec<Vec<f32>>)> {
            let (tx, rx) = std::sync::mpsc::channel();
            s.rows = Some(Vec::new());
            s.submit(Submit {
                prompt: p.clone(),
                reply: Reply {
                    params: Params { temperature: 0.0, prompt_logprobs: Some(k), ..Params::default() },
                    max_new: 1,
                    ignore_eos: true,
                    logprobs: None,
                    stop_ids: Vec::new(),
                    progress: false,
                    adapter: 0,
                },
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            while !s.idle() {
                s.tick()?;
            }
            let mut lps = Vec::new();
            loop {
                match rx.recv().map_err(|_| Error("the scheduler dropped the sequence".into()))? {
                    Ev::Lp(l) => lps.push(l),
                    Ev::Token(_) | Ev::Progress(_) => {}
                    Ev::End(f) => {
                        f.map_err(|e| Error(e.msg))?;
                        break;
                    }
                }
            }
            Ok((lps, s.rows.take().unwrap_or_default().into_iter().map(|r| r.1).collect()))
        };
        let (lps, rows) = ask(&mut s)?;
        let (again, _) = ask(&mut s)?;
        let mut fails = 0;
        if lps.len() != n - 1 || rows.len() != n {
            return err(format!("{case}: {} log-probabilities and {} rows for a prompt of {n} tokens ({} and {n} are to be)", lps.len(), rows.len(), n - 1));
        }
        if let Some(j) = (0..n - 1).find(|&j| lps[j].token != p[j + 1] || lps[j].top.len() != k) {
            println!(
                "FAIL place {}: the log-probability is token {}'s with {} likeliest, where the prompt's is {} and {k} were asked",
                j + 1,
                lps[j].token,
                lps[j].top.len(),
                p[j + 1]
            );
            fails += 1;
        }
        // each against the engine's own row
        let off = |x: &Lp, y: &Lp| {
            let tops = x.top.iter().zip(&y.top).map(|(u, v)| if u.0 == v.0 { (u.1 - v.1).abs() } else { f64::INFINITY }).fold(0f64, f64::max);
            (x.logprob - y.logprob).abs().max(tops)
        };
        let own = (0..n - 1).map(|j| off(&lps[j], &logprobs_of(&rows[j], p[j + 1], k, None))).fold(0f64, f64::max);
        let ok = own < 1e-5;
        fails += !ok as usize;
        println!(
            "{} {} log-probabilities of the prompt's tokens, each with its {k} likeliest: {own:.2e} at most from the engine's own rows' (1e-5)",
            if ok { "PASS" } else { "FAIL" },
            n - 1
        );
        // the rows against the CPU reference's, and each token's log-probability beside the reference's own
        let mut r = cpu(&dir)?;
        r.reset()?;
        r.prefill(&p[..1])?;
        let mut want = vec![r.logits()?];
        for &t in &p[1..n - 1] {
            r.step(t)?;
            want.push(r.logits()?);
        }
        let apart: Vec<f64> = (0..n - 1).map(|j| (lps[j].logprob - logprobs_of(&want[j], p[j + 1], 0, None).logprob).abs()).collect();
        let want_rows = want.iter().map(|w| Row::from_logits(w)).collect::<Result<Vec<Row>>>()?;
        let v = compare_rows(&want_rows, &KIND_BOUND, &rows[..n - 1]);
        fails += !v.ok as usize;
        println!(
            "{} the rows they are read from against {} ({}): KL mean {:.3e}, max {:.3e}; the best token the reference's at {} of {} places with a clear lead; the prompt's tokens' log-probabilities {:.3e} from the reference's at most, {:.3e} on average",
            if v.ok { "PASS" } else { "FAIL" },
            r.describe(),
            bound_words(&KIND_BOUND),
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1,
            apart.iter().cloned().fold(0f64, f64::max),
            apart.iter().sum::<f64>() / apart.len() as f64
        );
        v.notes.iter().for_each(|x| println!("  {x}"));
        // the same text again, its prompt in the cache: read whole again, the same bits, the same sum
        let bits =
            |l: &[Lp]| l.iter().map(|x| (x.token, x.logprob.to_bits(), x.top.iter().map(|&(t, y)| (t, y.to_bits())).collect::<Vec<_>>())).collect::<Vec<_>>();
        let sum = |l: &[Lp]| l.iter().map(|x| x.logprob).sum::<f64>();
        let ok = bits(&lps) == bits(&again);
        fails += !ok as usize;
        println!(
            "{} a second run of the same text: {} log-probabilities, their sum {:.6} against the first's {:.6}",
            if ok { "PASS" } else { "FAIL" },
            again.len(),
            sum(&again),
            sum(&lps)
        );
        Ok(fails)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let fails = ran?;
    if fails > 0 {
        return err(format!("{fails} checks failed"));
    }
    println!("promptlpcheck {case}: PASS");
    Ok(())
}

/// `samplecheck`'s routes: the case's random model opened on one GPU and cut into stages (`cuts` on `devices`) or across the GPUs `tp` (`split::open`, `open_tp`), each request
/// (`reply(u)` to `prompts[u]`) through the scheduler of each, one at a time (a stage or a group holds one sequence): on the stages or across GPUs, the tokens and
/// log-probabilities one GPU's of the request alone, to the bit, and no row read on the host (the last stage, the group's first GPU, make the candidates and answer the draws
/// as one GPU does). The checks failed.
#[allow(clippy::too_many_arguments)]
fn sample_routes(
    case: &str,
    level: &str,
    prompts: &[Vec<u32>],
    reply: &dyn Fn(usize) -> crate::sched::Reply,
    names: &[String],
    cuts: &[usize],
    devices: &[i32],
    tp: Option<&[i32]>,
) -> Result<usize> {
    use crate::conv::Gen;
    use crate::sampler::Lp;
    use crate::sched::{Ev, Sched, Submit};
    let dir = std::env::temp_dir().join(format!("glyd-samplecheck-routes-{case}-{}", std::process::id()));
    let r = (|| -> Result<usize> {
        random_model(case, &dir)?;
        let o = dyn_opts(level_layout(level)?.or(Some(Layout::Tiered)));
        // each request alone through a step's scheduler: its tokens and log-probabilities, the rows its draws read
        let serve = |e: &mut crate::dynamic::split::Run, u: usize| -> Result<(Vec<u32>, Vec<Lp>, u64)> {
            let Some((k, step)) = e.as_step(1)? else { return err("no scheduler's step") };
            let mut s = Sched::new(step, k).keeping(false);
            let (tx, rx) = std::sync::mpsc::channel();
            s.submit(Submit {
                prompt: prompts[u].clone(),
                reply: reply(u),
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            while !s.idle() {
                s.tick()?;
            }
            let (mut toks, mut lps) = (Vec::new(), Vec::new());
            loop {
                match rx.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => toks.push(t),
                    Ev::Lp(l) => lps.push(l),
                    Ev::Progress(_) => {}
                    Ev::End(f) => {
                        f.map_err(|e| Error(e.msg))?;
                        return Ok((toks, lps, s.stats.row_reads));
                    }
                }
            }
        };
        let mut one = crate::dynamic::split::open(&dir, &o, &[], &devices[..1])?;
        let want: Vec<(Vec<u32>, Vec<Lp>, u64)> = (0..prompts.len()).map(|u| serve(&mut one, u)).collect::<Result<_>>()?;
        drop(one);
        let (mut other, route) = match tp {
            Some(d) => (crate::dynamic::split::open_tp(&dir, &o, d)?, format!("across GPUs {d:?}")),
            None => (crate::dynamic::split::open(&dir, &o, cuts, devices)?, format!("cut before {cuts:?} on GPUs {devices:?}")),
        };
        let bits = |l: &Lp| (l.token, l.logprob.to_bits(), l.top.iter().map(|&(t, x)| (t, x.to_bits())).collect::<Vec<_>>());
        let (mut fails, mut reads) = (0, 0);
        for (u, w) in want.iter().enumerate() {
            let got = serve(&mut other, u)?;
            reads += got.2;
            let same = got.0 == w.0 && got.1.iter().map(bits).eq(w.1.iter().map(bits));
            let ok = same && got.2 == 0;
            fails += !ok as usize;
            println!(
                "{} {case} {route}, request {u} ({}; {} tokens, {} log-probabilities): {}; {} rows read on the host (one GPU's {})",
                if ok { "PASS" } else { "FAIL" },
                names[u % names.len()],
                got.0.len(),
                got.1.len(),
                if same { "one GPU's reply alone, to the bit".to_string() } else { format!("{:?} against one GPU's {:?}", got.0, w.0) },
                got.2,
                w.2
            );
        }
        println!("{case} {route}: {} requests, {fails} not one GPU's, {reads} rows read on the host", want.len());
        Ok(fails)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    r
}

/// `samplecheck`'s time: for `rows` requests of a vocabulary of `v` on `e`'s GPU, each with the repetition, presence and frequency penalties over a prompt of 2,000 tokens, a bias and a
/// top-k of 40 (every other one an allowed list of half the tokens too, as a grammar's mask), the host's time a step (ms, the mean of 20 after 3): every row read from the GPU and drawn
/// on the host (`Sampler::sample`, as a step's rows are read with GLYD_ENGINE_HOST_SAMPLING=1), and the rows made on the GPU (`ProcGpu`, the model's candidates first as a step's) and
/// drawn from their candidates. The same random logits every step; the same tokens both ways.
fn time_rows(e: &Dyn, rows: usize, v: usize) -> Result<(f64, f64)> {
    use crate::dev::Buf;
    use crate::sampler::{Params, Sampler};
    let dev = &e.dev;
    let kern = &crate::kern::Kern::load(dev)?;
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let bits: Vec<u16> = (0..rows * v).map(|_| ((((rnd() % 2000) as f32 / 100.0) - 10.0).to_bits() >> 16) as u16).collect();
    let logits = Buf::new(2 * rows * v)?;
    logits.write(0, &bits)?;
    let samplers = || -> Vec<Sampler> {
        (0..rows)
            .map(|r| {
                let prompt: Vec<u32> = (0..2000u32).map(|i| (i * 7919 + r as u32 * 104_729) % v as u32).collect();
                let p = Params {
                    temperature: 0.8,
                    top_k: 40,
                    repetition_penalty: 1.1,
                    presence_penalty: 0.3,
                    frequency_penalty: 0.2,
                    logit_bias: vec![(7, 3.0), (v as u32 / 2, -100.0)],
                    allowed: if r % 2 == 1 { (0..v as u32).step_by(2).collect() } else { Vec::new() },
                    seed: r as u64,
                    ..Params::default()
                };
                Sampler::new(p, &prompt)
            })
            .collect()
    };
    let (steps, warm) = (20usize, 3usize);
    // the host's: each row read and drawn
    let (mut host_s, mut host_toks) = (samplers(), Vec::new());
    let mut host_t = 0.0;
    for step in 0..steps + warm {
        let t = std::time::Instant::now();
        dev.sync()?;
        let mut toks = Vec::new();
        for (r, s) in host_s.iter_mut().enumerate() {
            let mut w = vec![0u16; v];
            logits.read(2 * r * v, &mut w)?;
            let row: Vec<f32> = w.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect();
            toks.push(s.sample(&row));
        }
        if step >= warm {
            host_t += t.elapsed().as_secs_f64();
        }
        host_toks.push(toks);
    }
    // the GPU's: the rows made there, their candidates read, drawn from them
    let (tok, val) = (Buf::zeroed(4 * rows * crate::kern::TOPK)?, Buf::zeroed(4 * rows * crate::kern::TOPK)?);
    let mut host = vec![0u8; 8 * rows * crate::kern::TOPK];
    let mut g = crate::kern::ProcGpu::new(v);
    let (mut gpu_s, mut gpu_t) = (samplers(), 0.0);
    for (step, want) in host_toks.iter().enumerate() {
        let t = std::time::Instant::now();
        let res: Vec<crate::sampler::Resolved> =
            gpu_s.iter_mut().map(|s| s.proc().map(|p| p.resolve(v))).collect::<Option<_>>().ok_or_else(|| Error("a request with no changes".into()))?;
        let list: Vec<(usize, &crate::sampler::Resolved)> = res.iter().enumerate().collect();
        // SAFETY: `rows` rows of v bf16 logits and TOPK candidates' room for each; the stream is synchronized before the candidates are read and before the next step's queue
        unsafe {
            kern.topk_rows(dev.stream, logits.ptr, v as i32, rows as u32, tok.ptr, val.ptr)?;
            g.queue(kern, dev, &list, logits.ptr, tok.ptr, val.ptr)?;
            crate::dev::copy_d2h_async(host.as_mut_ptr() as *mut _, tok.ptr, 4 * rows * crate::kern::TOPK, dev.stream)?;
            crate::dev::copy_d2h_async(host.as_mut_ptr().add(4 * rows * crate::kern::TOPK) as *mut _, val.ptr, 4 * rows * crate::kern::TOPK, dev.stream)?;
        }
        dev.sync()?;
        let mut toks = Vec::new();
        for (r, s) in gpu_s.iter_mut().enumerate() {
            // SAFETY: the candidates were copied above, the stream synchronized since
            let cands = unsafe { crate::kern::read_candidates(host.as_ptr(), 0, 4 * rows * crate::kern::TOPK, r) };
            toks.push(s.sample_view(&mut CandsOnly(cands)).ok_or_else(|| Error("a draw from the candidates was not shown".into()))?);
        }
        if step >= warm {
            gpu_t += t.elapsed().as_secs_f64();
        }
        if &toks != want {
            return err(format!("step {step}: the tokens drawn from the GPU's candidates {toks:?}, the host's {want:?}"));
        }
    }
    Ok((host_t * 1e3 / steps as f64, gpu_t * 1e3 / steps as f64))
}

/// A row's candidates alone as a GPU's view of it: all a draw of a top-k within them takes (`time_rows`).
struct CandsOnly(Vec<(u32, f32)>);

impl crate::sampler::View for CandsOnly {
    fn cands(&mut self) -> Option<Vec<(u32, f32)>> {
        Some(self.0.clone())
    }
    fn bins(&mut self, _: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        None
    }
    fn tokens(&mut self, _: &crate::sampler::Query, _: usize) -> Option<Vec<(u32, f32)>> {
        None
    }
    fn logit(&mut self, _: u32) -> Option<f32> {
        None
    }
}

/// Replies' tokens and their sample logits' bits (each reply's in turn, its length first) as one SHA-256, in hex.
fn replies_digest(tokens: &[Vec<u32>], logits: &[Vec<u32>]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for v in tokens.iter().chain(logits) {
        h.update((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| h.update(x.to_le_bytes()));
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// `usercheck CASE [--level L] [--users N] [--tokens T] [--dir DIR [--places N [--mode M] [--device-plan] | --ctx plan]] | --ctx C] [--prompt-tokens P] [--stagger D] [--pack P [--precise]]` (gemma4, qwen35, muse, kimi, glm, qwen4x, qwen4x-s2): the case's random model on the
/// description executor (or the model in DIR, with `--places` its experts in the expert cache, with `--ctx plan` as `serve --users N` plans and loads it (a model larger than the GPU: its experts in the expert cache, every user's keys, values and states first), with `--pack` Ibis's from its pack of codebook experts; with `--ctx` a context of C tokens; with `--prompt-tokens` prompts of P (k + 1) / N tokens), each of N prompts replied to alone as `run` replies (the reference), then by the scheduler (src/dynamic/rows.rs) alone, then all at once. Alone through
/// the scheduler every reply is the reference, token for token; at once too where GLYD_ENGINE_BATCH_PREFILL=0 (prompts one a pass, decode steps of the rows that decode: 16 or fewer here, whose bits
/// are each row's own pass's). With prompts run together the replies that differ are counted, not refused (a step of more than 16 rows is another kernel's; a random model's near ties turn on its last
/// bits: `roundcheck` measures the logits); their tokens and sample logits are printed as one digest, which runs held to the same bits compare (GLYD_TABLES=gpu against
/// host). The round is one step of the rows that decode and the prompts' chunks unless GLYD_ENGINE_ONE_STEP=0, and some step must then have held both.
/// Then the prompts at once twice more, with no graph at all (every pass eager) and with every graph on and every pass that is no whole graph's in pieces
/// (src/dynamic/pieces.rs): the replies the same token for token and each sample's logit to the bit, and where pieces can run, some pass replayed them. Where
/// steps are launched ahead (not with GLYD_ENGINE_OVERLAP=0), the prompts at once launched ahead and not: the same tokens and logits. With `--places` every run (each reference, alone,
/// at once, each side of each comparison) begins from the expert cache's cold state with its planner's times held (`ExpertStore::cold`, `hold_costs`), so two runs of the
/// same calls find the same experts in places and plan alike, in every mode. Where the engine computes experts on the host (`host_experts`: a cache whose mode gives the
/// host pairs, the codebook cache), at once is not alone's calls (the host's share of a call turns on what shares it and on the places' state, and the host sums a pair in
/// another order than the GPU): with prompts one a pass the replies at once are held to alone row for row at the kind's lossless bound (`replies_beside`), not bit for bit.
/// With --stagger D the prompts then come D scheduler rounds apart, as a server's requests do: with prompts one a pass every reply is the reply alone, and with no mixture of
/// experts each reply is the same when every other prompt's tokens are changed (a row's sums may turn on its passes' row counts, never on the other rows' content).
///
/// With a page budget too small for all of them at once (GLYD_ENGINE_PAGES, R4d) the prompts are run at once three more times: sequences sent back for room swapped to the host wherever they can be,
/// swapped where that costs less than their recompute (the default), and run again from their tokens only; each run's replies against the references, its sequences sent back and swapped, and each
/// request's first token and the mean time between its tokens. Swapped sequences go on with the cache they had, bit for bit, and with prompts one a pass those run again from their tokens read
/// what they wrote a step each, as it was first made (`ModelStep::replays`): with prompts one a pass every reply in all three runs must be the reference. With prompts together a sequence run
/// again reads what it wrote in its prompt pass, whose kernels round otherwise, and its reply may part from the reference at a near tie (#1075): counted. So with a development build's
/// GLYD_ENGINE_RESIZE=A,B (the KV cache made a quarter at round A and whole at round B, every sequence that runs sent back and run again from its tokens): a reply alone that was sent back
/// must be the reference with prompts one a pass, and is counted with prompts together.
///
/// With `--draft K` (the draft heads' cases: qwen4x, glm-dsa, glm-dsa-f8, deepseek-v4, deepseek-v41): `users_drafted`. With `--ref --dir DIR`: the rows held to
/// the CPU reference, `users_ref`.
pub fn users_check(a: &crate::args::Args) -> Result<()> {
    // (--exact: with exact replies on, every reply held to the reply alone to the bit, `exact::users`)
    if a.has("exact") {
        return exact::users(a);
    }
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, Reply, Sched, Submit, SwapMode};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    // (--ref: the model in DIR (a directory, or a Hub id in the cache) held to the CPU reference row by row, `users_ref`; its case by its family where none is given;
    // --ref-from FILE: to the reference's rows recorded in FILE, `usercheck --ref --record FILE`)
    let refd = a.has("ref") || a.has("ref-from");
    let found;
    let a = match (refd, a.flag("dir")) {
        (true, Some(d)) => {
            found = a.with(&["dir"], glyd_gpu::save::Source::find(d).map_err(|e| Error(e.to_string()))?.dir.display().to_string());
            &found
        }
        (true, None) => return err("usercheck --ref: the model is --dir DIR (a directory or a Hub id in the cache)"),
        _ => a,
    };
    let case = match (a.pos.get(1), a.flag("dir")) {
        (None, Some(d)) if refd => case_of_dir(Path::new(d))?,
        _ => a.need(1, "CASE")?,
    };
    let level = a.flag("level").unwrap_or("penguin");
    let users: usize = a.num("users", 4usize)?;
    let tokens: usize = a.num("tokens", if refd { 5 } else { 24 })?;
    // (--ref --record FILE: the reference's rows written to FILE on this computer, no GPU: `users_record`)
    if let (true, Some(file)) = (refd, a.flag("record")) {
        let dir = Path::new(a.flag("dir").unwrap_or_default());
        return users_record(case, dir, level, users, tokens, a.num("prompt-tokens", 32usize)?, Path::new(file));
    }
    if let Some(k) = a.flag("draft") {
        let k = k.parse().map_err(|_| Error(format!("--draft {k}: not a number")))?;
        return users_drafted(case, level, users, tokens, k);
    }
    if a.has("lookup") || a.has("draft-model") {
        return users_looked_up(case, level, users, a.num("tokens", 48usize)?, a.has("draft-model"), a.flag("dir").map(Path::new));
    }
    // (--ctx plan: the random model at the context the planner gives it on this GPU, each prompt filling it to within half a chunk with its reply: the long-context check;
    // with --kv12 the plan made for 12-bit pages wherever the planner makes one (GLYD_KV=lossless asks for them, and GLYD_KV12_ALWAYS takes their plan also where a
    // server's would be bf16's, `sizing::twelve_always`), so the pages are held to the bytes planned for them)
    let kv12 = a.has("kv12");
    if kv12 && a.flag("ctx") == Some("plan") {
        std::env::set_var("GLYD_KV", "lossless");
        std::env::set_var("GLYD_KV12_ALWAYS", "1");
    }
    // (--ctx plan: the plan `serve` makes of the random model for these users on this GPU, which the load takes (its context, chunk, layout, sequences and their bytes:
    // `take_plan`); the GPU's memory the load and the step's sequences take is held to the plan's figure, and the users to the plan's)
    // (with --dir DIR, the plan `serve DIR --users N` makes of that model on this machine, which the load takes too: its experts in the expert cache where the GPU
    // does not hold them, every user's keys, values and states first and the places what is left)
    // (the GPU the plan loads on: the check's model is loaded there and its memory read there, whichever GPU that is)
    let (plan, gpu) = match (a.flag("ctx") == Some("plan"), a.flag("dir")) {
        (true, Some(d)) => planned_dir(Path::new(d), users).map(|(p, g)| (Some(p), g))?,
        (true, None) => planned_for(case, level, users).map(|(p, g)| (Some(p), g))?,
        _ => (None, 0),
    };
    // (whether the plan is of the pages this run holds. The planner plans no 12-bit pages where the description has no ring in pools they take (heads of 64, the
    // compressed attention's entries: `rows::twelve_bit_rings`): there --kv12 runs them at the bf16 plan's context in pools of what the GPU has free, and its
    // memory is not held to that plan, which is of other pages)
    let own_plan = plan.as_ref().is_some_and(|lp| !kv12 || lp.kv_format() == "12-bit");
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    if let Some(lp) = &plan {
        println!(
            "{} at the planner's plan for this GPU{}: {} tokens of context for each of {} users ({:.1} MiB of keys, values and states planned in {}{}), prompts of up to {} and {tokens} made",
            a.flag("dir").map_or(format!("the random {case} model"), |d| format!("the model in {d}")),
            if kv12 { " with GLYD_KV=lossless" } else { "" },
            lp.context,
            lp.users,
            mib(lp.kv),
            lp.kv_format(),
            if own_plan { "" } else { ": the planner plans no 12-bit pages for this route; the check runs them in pools of what the GPU has free" },
            lp.context.saturating_sub(tokens + 32)
        );
        println!("  the plan: {} (GPU {gpu})", lp.text());
    }
    // (the free memory of the plan's GPU before the load, its context made: what the load and the sequences take of it is the plan's at most)
    let free_before = match &plan {
        Some(_) => Some(crate::dev::Dev::new(gpu)?.mem_info()?.0 as u64),
        None => None,
    };
    let planned = plan.as_ref().map(|p| p.context);
    let long: Option<usize> = match (a.flag("prompt-tokens"), planned) {
        (Some(v), _) => Some(v.parse().map_err(|_| Error(format!("--prompt-tokens {v}: not a number")))?),
        // (--ref: prompts of up to 32 tokens, each row's tokens run again on the CPU)
        (None, _) if refd => Some(32),
        (None, Some(c)) => Some(c.saturating_sub(tokens + 32).max(1)),
        (None, None) => None,
    };
    let len = |k: usize| long.map_or(5 + 29 * k, |p| (p * (k + 1) / users).max(1));
    // (--layout mma|mma12: penguin's packs in that layout, where the GPU's choice is another)
    let layout = a.layout()?.or(level_layout(level)?);
    let places = a.num("places", 0usize)?;
    let mode = match a.flag("mode") {
        Some(m) => crate::offload::Mode::parse(m).ok_or_else(|| Error(format!("--mode {m}: copy, cpu, split or auto")))?,
        None => crate::offload::Mode::Copy,
    };
    let (mut e, routers): (Dyn, Option<Routers>) = match (a.flag("dir"), places) {
        // (`--dir DIR --ctx plan`: the model in DIR as `serve` loads it, by its plan (src/dynamic/split.rs `open_plan`: the plan's places, sequences and their bytes;
        // `--mode` the misses', copy by default): its GPU memory held to the plan below, its users to the plan's)
        (Some(d), _) if plan.is_some() => {
            let lp = plan.as_ref().expect("a plan");
            let offload = crate::offload::Offload { mode, device: a.has("device-plan"), ..Default::default() };
            match crate::dynamic::split::open_plan(Path::new(d), &crate::runtime::config::ModelConfig::load(Path::new(d))?, lp, offload)? {
                crate::dynamic::split::Run::One(e) => {
                    // (the planner's times held where they start, so that two runs from one state plan alike: each run below starts from the cold cache, `Sched::cold`)
                    e.stores().iter().for_each(|st| st.hold_costs());
                    println!(
                        "{d}: as `serve` loads it by its plan, {}, mode {}",
                        lp.experts.map_or("every expert on the GPU".to_string(), |c| format!(
                            "its experts in the expert cache, {} places a layer of {}",
                            c.slots, c.experts
                        )),
                        mode.name()
                    );
                    let r = routers_of(Path::new(d), &e)?;
                    (e, r)
                }
                _ => return err("the plan cuts the model over GPUs or across them: --dir with --ctx plan checks a plan on one GPU"),
            }
        }
        // (`--places N`: the model in DIR with its experts in the expert cache, N places a layer and every expert in the computer's memory (src/offload.rs; `--mode`, copy by default, `--device-plan`: the
        // decode calls planned on the GPU, src/devplan.rs): a model larger than the GPU, its replies alone against its replies at once)
        (Some(d), places) if places > 0 => {
            let o = DynOpts { ctx: (len(users - 1) + tokens + 64).next_multiple_of(256), chunk: 256, graph: true, device: 0, layout };
            let offload = crate::offload::Offload { mode, device: a.has("device-plan"), ..Default::default() };
            let caching = crate::hbg_store::HbCaching { places, ram: None, offload, dense: 0 };
            match crate::dynamic::split::open_cached(Path::new(d), &o, &[], &[0], vec![caching])? {
                crate::dynamic::split::Run::One(e) => {
                    // (the planner's times held where they start, so that two runs from one state plan alike: each run below starts from the cold cache, `Sched::cold`)
                    e.stores().iter().for_each(|st| st.hold_costs());
                    let planned: usize = e.stores().iter().map(|st| st.device_layers()).sum();
                    println!(
                        "{d}: its experts in the expert cache, {places} places a layer, mode {}{}{}",
                        mode.name(),
                        if a.has("device-plan") { format!(", the decode calls of {planned} layers planned on the GPU") } else { String::new() },
                        if e.has_graph() { ", the decode step one graph" } else { "" }
                    );
                    let r = routers_of(Path::new(d), &e)?;
                    (e, r)
                }
                _ => return err("the model on one GPU was asked for"),
            }
        }
        // (--ref: the model in DIR on one GPU at the level, as `run` opens it: by its description's loader on the dynamic route, else by its family's)
        (Some(d), _) if refd => {
            let o = DynOpts { ctx: (len(users - 1) + tokens + 64).next_multiple_of(256), chunk: 256, graph: true, device: 0, layout };
            let dir = Path::new(d);
            if crate::dynamic::split::family(&io(std::fs::read_to_string(dir.join("config.json")))?).is_none() {
                (load_dyn(case, dir, &o, level)?, None)
            } else {
                match crate::dynamic::split::open(dir, &o, &[], &[0])? {
                    crate::dynamic::split::Run::One(e) => (e, None),
                    _ => return err("the model on one GPU was asked for"),
                }
            }
        }
        (Some(d), _) => {
            let o = DynOpts { ctx: (len(users - 1) + tokens + 64).next_multiple_of(256), chunk: 256, graph: true, device: 0, layout };
            // (--pack P [--precise]: Ibis's experts from its pack of codebook rows in the expert cache)
            let e = match a.flag("pack") {
                Some(p) if case == "qwen4x" => crate::dynamic::qwen4x::load_pack(Path::new(d), Path::new(p), a.has("precise"), users, &o)?,
                Some(_) => return err("--pack: the qwen4x case's pack of experts"),
                None => load_dyn(case, Path::new(d), &o, level)?,
            };
            let r = routers_of(Path::new(d), &e)?;
            (e, r)
        }
        // (--ctx plan: as the plan says, its sequences' bytes the plan's)
        (None, _) if plan.is_some() => {
            let lp = plan.as_ref().expect("a plan");
            let (mut e, r) =
                random_dyn_with(case, level, "usercheck", &DynOpts { ctx: lp.context, chunk: lp.chunk, graph: true, device: gpu, layout: Some(lp.layout) })?;
            if own_plan {
                e.take_plan(lp.users, lp.kv);
            }
            (e, r)
        }
        // (--ctx N: the random model with a context of N tokens, for a long prompt's check: --prompt-tokens)
        (None, _) => random_dyn_routed(
            case,
            level,
            layout,
            "usercheck",
            a.flag("ctx").map(|v| v.parse().map_err(|_| Error(format!("--ctx {v}: not a number")))).transpose()?,
        )?,
    };
    println!("{case} at {level}: layout {:?}", e.layout);
    // (--ref: the prompts are of the description's vocabulary, as the reference's and a recorded file's are, not of the executor's logits' width)
    let vocab = match (refd, a.flag("ref-dir").or(a.flag("dir"))) {
        (true, Some(d)) => ref_vocab(Path::new(d))?,
        _ => e.desc().vocab as u32,
    };
    let prompts: Vec<Vec<u32>> = (0..users).map(|k| user_prompt(k, len(k), vocab)).collect();
    // (--temperature T: every reply drawn, at T and a top-p of 0.95, which the steps make themselves where they are launched ahead: `ModelStep::draw_rows`)
    let temperature: f32 = a.num("temperature", 0.0f32)?;
    let reply = Reply {
        params: crate::sampler::Params { temperature, top_p: if temperature > 0.0 { 0.95 } else { 1.0 }, seed: 7, ..Default::default() },
        max_new: tokens,
        ignore_eos: true,
        logprobs: None,
        stop_ids: Vec::new(),
        progress: false,
        adapter: 0,
    };
    if refd {
        let from = a.flag("ref-dir").or(a.flag("dir")).map(PathBuf::from).unwrap_or_default();
        return users_ref(&mut e, case, level, &from, &prompts, &reply, a.has("floor"), a.flag("ref-from").map(Path::new));
    }
    // (each reply from the expert cache's cold state, as every run below: the same calls then find the same experts in places)
    let reference: Vec<Vec<u32>> =
        prompts.iter().map(|p| crate::sched::ModelStep::cold(&mut e).and_then(|()| e.reply(p, &reply, &mut |_| true).map(|r| r.0))).collect::<Result<_>>()?;
    // (--kv12: the scheduler's cache in 12-bit lossless pages, of tables made on these prompts; with GLYD_KV12_POOL's small pools the newest sequence is paused where the
    // raw slabs run short, and no page is made void)
    if kv12 {
        let t = crate::dynamic::kv12::calibrate(&mut e, &prompts, "usercheck")?;
        e.set_kv12(Some(t));
    }
    // (what a server says of its keys and values, /v1/glyd/info's `precision.kv`, is read from the engine at load, before the pools are made: the format asked for, which the pools then hold)
    let kv_said = crate::conv::Gen::held(&e).map_or("", |h| h.kv_type);
    let (batchable, exact, host) = (e.batchable(), e.rows_exact(), host_experts(&e));
    // (the one-row steps that replayed their sequence's graph so far: the replies above, which are no scheduler's; the check below counts the scheduler's alone)
    let ones_before = e.one_replays.get();
    // (GLYD_ENGINE_PLACES: the expert cache's places the scheduler makes another number, where the engine has such places: held below)
    let places_made = e.expert_cache_bytes();
    e.time_steps()?;
    let Some((k, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let chunk = crate::sched::ModelStep::chunk(step);
    // (whether a sequence sent back and run again from its tokens reads what it wrote a step each, as it was first made: with prompts one a pass, #1075)
    let again_by_steps = crate::sched::ModelStep::replays(step);
    // (--ctx plan: the GPU memory the load and the step's sequences took, against the plan's (its weights, sequences and work: `planned_gpu_used_bytes`), and the users it holds)
    let held_to_plan = |when: &str| -> Result<bool> {
        let (Some(lp), Some(before)) = (&plan, free_before) else { return Ok(true) };
        if !own_plan {
            println!("  (GPU memory {when} is not held to the plan: the plan is of bf16 pages, this run's are 12-bit)");
            return Ok(true);
        }
        // (a look at the plan's GPU: this thread's context, the engine's, stays current)
        let used = before.saturating_sub(crate::dev::Dev::probe(gpu)?.free);
        let planned = lp.gpu_total() - lp.reserve;
        let ok = used <= planned;
        println!(
            "{} GPU memory {when}: {:.1} MiB taken, the plan {:.1} MiB ({:.1} of weights, {:.1} of keys, values and states, {:.1} of work)",
            if ok { "PASS" } else { "FAIL" },
            mib(used),
            mib(planned),
            mib(lp.weights_on_gpu()),
            mib(lp.kv),
            mib(lp.work)
        );
        Ok(ok)
    };
    let mut plan_fails = !held_to_plan("after the load and the step's sequences")? as usize;
    if let Some(lp) = plan.as_ref().filter(|lp| k < lp.users.min(users)) {
        println!("FAIL the step holds {k} sequences, where the plan gives {} of the {users} asked", lp.users);
        plan_fails += 1;
    }
    if let Some(lp) = plan.as_ref().filter(|lp| lp.users < users) {
        println!("FAIL the plan holds {} of the {users} users asked", lp.users);
        plan_fails += 1;
    }
    // (no finished sequence kept: the same prompts come again below, and each is to run from its first token, in passes with the others; where the engine computes experts
    // on the host, every row a token is chosen from recorded too, for the kind's bound)
    let mut s = Sched::new(step, k).keeping(false).recording(true).recording_rows(host);
    // (the prompts `gap` scheduler rounds apart: 0, all of them before the first round; from the expert cache's cold state, its planner's times held, so that every run
    // begins from one state and the same calls find the same experts in places)
    let ask = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, ps: &[Vec<u32>], gap: usize| -> Result<Vec<Vec<u32>>> {
        s.cold()?;
        if let Some(c) = s.chosen.as_mut() {
            c.clear();
        }
        if let Some(r) = s.rows.as_mut() {
            r.clear();
        }
        let mut rx = Vec::new();
        for p in ps {
            let (tx, r) = std::sync::mpsc::channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply.clone(),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            rx.push(r);
            for _ in 0..gap {
                if s.idle() {
                    break;
                }
                s.tick()?;
            }
        }
        while !s.idle() {
            s.tick()?;
        }
        rx.iter()
            .map(|r| {
                let mut out = Vec::new();
                loop {
                    match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                        Ev::Token(t) => out.push(t),
                        Ev::Lp(_) | Ev::Progress(_) => {}
                        Ev::End(Ok(Finish::Length)) => return Ok(out),
                        Ev::End(f) => return err(format!("a sequence ended {f:?} before its {tokens} tokens")),
                    }
                }
            })
            .collect()
    };
    // (the last run's sample logits, each sequence's in the order the prompts were given (its id rises with the submits), as bits)
    let seen = |s: &Sched<&mut dyn crate::sched::ModelStep>| -> Vec<Vec<u32>> {
        let mut by: std::collections::BTreeMap<u64, Vec<u32>> = Default::default();
        for &(id, _, l) in s.chosen.iter().flatten() {
            by.entry(id).or_default().push(l.to_bits());
        }
        by.into_values().collect()
    };
    // (the last run's rows of logits each token was chosen from, each sequence's in the order the prompts were given: recorded where the engine computes experts on the host)
    type RowsOf = Vec<(Vec<f32>, Option<Hist>)>;
    let seen_rows = |s: &Sched<&mut dyn crate::sched::ModelStep>| -> Vec<RowsOf> {
        let mut by: std::collections::BTreeMap<u64, RowsOf> = Default::default();
        for (id, l, c) in s.rows.iter().flatten() {
            by.entry(*id).or_default().push((l.clone(), c.clone()));
        }
        by.into_values().collect()
    };
    // (where the engine computes experts on the host, replies beside others against alone row for row at the kind's bound (`replies_beside`): its line, and whether held;
    // each reply's rows must be as many as its tokens)
    let rows_held = |what: &str, alone: &[Seen], beside: &[Seen]| -> Result<bool> {
        let whole = |r: &[Seen]| r.len() == prompts.len() && r.iter().all(|(t, l)| t.len() == l.len());
        if !whole(alone) || !whole(beside) {
            println!("FAIL {what}: the rows of logits the tokens were chosen from were not recorded for every token");
            return Ok(false);
        }
        let (rows, parted) = replies_beside(alone, beside);
        let j = Judge::of(&rows, routers.as_ref())?;
        let ok = j.ok();
        j.print(&format!("{what}, row for row while the tokens are the same ({} rows)", rows.len()), ok);
        for (i, j, lead) in parted {
            println!(
                "  reply {i} parts from alone at its token {j}, where alone's lead is {lead:e}: {}",
                if lead > CLEAR_LEAD { "a clear lead" } else { "a near tie (the rest of the reply runs on other tokens: not compared)" }
            );
        }
        Ok(ok)
    };
    let mut fails = plan_fails;
    if kv_said != crate::plan::kv_format_of(kv12) {
        println!(
            "FAIL the engine says its keys and values are in {kv_said}, as the info reports them, where this run holds them in {}",
            crate::plan::kv_format_of(kv12)
        );
        fails += 1;
    }
    let mut alone_logits = Vec::new();
    let mut alone_rows: Vec<Seen> = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let back = s.stats.preempted;
        let got = ask(&mut s, std::slice::from_ref(p), 0)?.remove(0);
        alone_logits.push(seen(&s).pop().unwrap_or_default());
        alone_rows.push((got.clone(), seen_rows(&s).pop().unwrap_or_default()));
        let same = got == reference[i];
        // (sent back and run again from its tokens (GLYD_ENGINE_RESIZE) where it does not read what it wrote a step each: what it wrote ran again in its prompt
        // pass, whose kernels round otherwise, so its reply may part from the reference at a near tie (#1075): counted, not refused)
        let counted = !same && !again_by_steps && s.stats.preempted > back;
        fails += !(same || counted) as usize;
        println!(
            "{} alone {i} ({} prompt tokens): {}",
            if same {
                "PASS"
            } else if counted {
                "    "
            } else {
                "FAIL"
            },
            p.len(),
            match (same, counted) {
                (true, _) => "the reply alone, token for token".into(),
                (false, true) => format!(
                    "sent back and run again from its tokens, what it wrote read in its prompt pass (prompts together: counted, not refused): parts from the reply \
                     alone at its token {} of {}",
                    got.iter().zip(&reference[i]).take_while(|(a, b)| a == b).count(),
                    got.len()
                ),
                (false, false) => format!("{got:?} against {:?}", reference[i]),
            }
        );
    }
    let together = ask(&mut s, &prompts, 0)?;
    let together_logits = seen(&s);
    let same = together.iter().zip(&reference).filter(|(a, b)| a == b).count();
    let same_logits = together_logits.iter().zip(&alone_logits).filter(|(a, b)| a == b).count();
    let together_rows: Vec<Seen> = together.iter().cloned().zip(seen_rows(&s)).collect();
    // (with a page budget too small for all of them at once (GLYD_ENGINE_PAGES), sequences give their blocks back and run again from their tokens, the generated ones as a prompt: the
    // replies are then counted, not required to be the same)
    let squeezed = std::env::var_os("GLYD_ENGINE_PAGES").is_some();
    let one_a_pass = !crate::dynamic::batch_prefill();
    let strict = one_a_pass && !squeezed;
    let steps: Vec<u64> = s.context().sched[18..27].iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect();
    // (and the steps that held a prompt's chunk beside their rows that decode, which no graph of rows takes: `Dyn::pass` replays one for rows that decode alone)
    let mixed = s.context().sched[28].load(std::sync::atomic::Ordering::Relaxed);
    let resumed = s.context().sched[2].load(std::sync::atomic::Ordering::Relaxed);
    // (and of them those swapped to the host and copied back, whose copies' pages land in the pools' counts while others step)
    let swapped = s.context().sched[29].load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "at once: {same} of {} replies the reply alone (prompts {}); {k} sequences, rows in one pass: {batchable}; decode steps by rows {steps:?}; sequences sent back for room {resumed} \
         ({swapped} swapped)",
        prompts.len(),
        if strict { "one a pass" } else { "together" }
    );
    if squeezed && resumed == 0 {
        println!("FAIL a page budget of GLYD_ENGINE_PAGES sent no sequence back");
        fails += 1;
    }
    if squeezed {
        // (R4d: the prompts at once again, swapped wherever they can be, by cost, and recomputed only; each request's first token and the time between its tokens, as the request
        // sees them come)
        let timed = |s: &mut Sched<&mut dyn crate::sched::ModelStep>, ps: &[Vec<u32>]| -> Result<(Vec<Vec<u32>>, Vec<f64>, Vec<f64>, f64)> {
            let t0 = std::time::Instant::now();
            let mut seen = Vec::new();
            for p in ps {
                let (tx, rx) = std::sync::mpsc::channel();
                s.submit(Submit {
                    prompt: p.clone(),
                    reply: reply.clone(),
                    out: tx,
                    abort: Arc::new(AtomicBool::new(false)),
                    resumed: Default::default(),
                    cached: Default::default(),
                    created: Default::default(),
                    salt: 0,
                    pin: 0,
                    priority: 0,
                    key: 0,
                    images: Vec::new(),
                });
                let at = std::time::Instant::now();
                seen.push(std::thread::spawn(move || {
                    let (mut out, mut when) = (Vec::new(), Vec::new());
                    loop {
                        match rx.recv() {
                            Ok(Ev::Token(t)) => {
                                out.push(t);
                                when.push(at.elapsed().as_secs_f64() * 1e3);
                            }
                            Ok(Ev::Lp(_) | Ev::Progress(_)) => {}
                            Ok(Ev::End(f)) => return (out, when, f.map_err(|e| e.msg)),
                            Err(_) => return (out, when, Err("the scheduler dropped it".into())),
                        }
                    }
                }));
            }
            while !s.idle() {
                s.tick()?;
            }
            let wall = t0.elapsed().as_secs_f64();
            let (mut got, mut first, mut gap) = (Vec::new(), Vec::new(), Vec::new());
            for h in seen {
                let (out, when, f) = h.join().map_err(|_| Error("a request's thread panicked".into()))?;
                if f != Ok(Finish::Length) {
                    return err(format!("a sequence ended {f:?} after {} of its {tokens} tokens", out.len()));
                }
                first.push(when[0]);
                gap.push(if when.len() > 1 { (when[when.len() - 1] - when[0]) / (when.len() - 1) as f64 } else { 0.0 });
                got.push(out);
            }
            Ok((got, first, gap, wall))
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let most = |v: &[f64]| v.iter().cloned().fold(0f64, f64::max);
        let mut times = Vec::new();
        for (mode, name) in [(SwapMode::Always, "swap always"), (SwapMode::ByCost, "swap by cost"), (SwapMode::Never, "recompute only")] {
            s.set_swapping(mode);
            let (back, swapped) = (s.stats.preempted, s.stats.swapped);
            // (the pauses of this mode's sequences sent back for room, each to its next token)
            let (paused, paused_ns) = (s.stats.paused, s.stats.paused_ns);
            s.stats.paused_most_ns = 0;
            if let Some(r) = s.rows.as_mut() {
                r.clear();
            }
            let (got, first, gap, wall) = timed(&mut s, &prompts)?;
            let got_rows: Vec<Seen> = got.iter().cloned().zip(seen_rows(&s)).collect();
            let (back, swapped) = (s.stats.preempted - back, s.stats.swapped - swapped);
            let (paused, paused_ns) = (s.stats.paused - paused, s.stats.paused_ns - paused_ns);
            let same = got.iter().zip(&reference).filter(|(a, b)| a == b).count();
            println!(
                "{name}: {same} of {} replies the reply alone; {back} sequences sent back for room, {swapped} of them swapped; first token {:.1} ms on average ({:.1} at most), {:.2} ms between tokens on average ({:.2} at most); {:.3} s in all; paused to the next token: {paused}, {:.2} ms on average, {:.2} ms the longest",
                prompts.len(),
                mean(&first),
                most(&first),
                mean(&gap),
                most(&gap),
                wall,
                if paused > 0 { paused_ns as f64 / paused as f64 / 1e6 } else { 0.0 },
                s.stats.paused_most_ns as f64 / 1e6
            );
            if back == 0 {
                println!("FAIL {name}: a page budget of GLYD_ENGINE_PAGES sent no sequence back");
                fails += 1;
            }
            if mode == SwapMode::Always && swapped == 0 {
                println!("FAIL swap always: no sequence was swapped");
                fails += 1;
            }
            // (swapped, a sequence goes on from the cache it had; run again from its tokens with prompts one a pass, it reads what it wrote a step each, as it was
            // first made (`ModelStep::replays`, #1075): with prompts one a pass every reply is the reference either way. With prompts together what it wrote runs
            // again in its prompt pass, whose kernels round it otherwise: counted)
            if mode == SwapMode::Always
                && one_a_pass
                && host
                && !rows_held("swap always: replies against alone with prompts one a pass", &alone_rows, &got_rows)?
            {
                fails += 1;
            }
            if one_a_pass && !host && same < prompts.len() {
                println!("FAIL {name}: replies differ from alone with prompts one a pass");
                fails += 1;
            }
            times.push((name, mean(&first), mean(&gap), wall));
        }
        let (sw, re) = (times[1], times[2]);
        println!(
            "swap by cost against recompute only: first token {:.1} against {:.1} ms ({:+.1}%), between tokens {:.2} against {:.2} ms ({:+.1}%), in all {:.3} against {:.3} s",
            sw.1,
            re.1,
            100.0 * (sw.1 / re.1 - 1.0),
            sw.2,
            re.2,
            100.0 * (sw.2 / re.2 - 1.0),
            sw.3,
            re.3
        );
    }
    if kv12 {
        let back = s.stats.taken_back;
        println!("12-bit pages: {back} steps taken back for void pages, {} sequences ended for want of room, {resumed} sent back for room", s.stats.ended_lost);
        // (R4b's deterministic capacity: small pools (GLYD_KV12_POOL), values that do not compress (GLYD_KV12_SHIFT): the newest sequence is paused where the raw slabs
        // run short, no page is made void and no request fails)
        if std::env::var_os("GLYD_KV12_POOL").is_some() && (back > 0 || s.stats.ended_lost > 0) {
            println!("FAIL small pools (GLYD_KV12_POOL): a step taken back for a void page, or a request ended, where the newest sequence is to be paused");
            fails += 1;
        }
        // (and the pools did run short: with no sequence sent back for room the run shows nothing of what a short pool does)
        if std::env::var_os("GLYD_KV12_POOL").is_some() && resumed == 0 {
            println!("FAIL small pools (GLYD_KV12_POOL): no sequence was sent back for room, so the pools never ran short and the run does not show what they do then");
            fails += 1;
        }
    }
    println!("  at once against alone, logit for logit: {same_logits} of {} replies' every sample logit the same bits", prompts.len());
    // (the replies at once and their sample logits as one digest, which two runs held to the same bits compare: the tables an embedding kind reads by rows on the GPU
    // against on the host (GLYD_TABLES), whose rows are the same bits)
    println!("  at once, the replies' tokens and sample logits: digest {}", replies_digest(&together, &together_logits));
    // (what made them: two runs held to the same bits, one with the experts' step products and one without, compare nothing where neither took the one launch)
    println!("  calls that took a layer's experts in one launch so far: {} (a graph's counted once, as it is captured)", crate::experts_core::taken());
    // (where the engine computes experts on the host (an expert cache whose mode gives the host pairs, `host_experts`): which of a call's misses the host computes, and which are
    // copied or promoted, turns on the call's pairs and the places' state, and the host sums a pair in another order than the GPU, so a row's last bits turn on the rows beside
    // it: at once is held to alone at the kind's bound, row for row; runs of the same calls are held to the bit)
    if strict && host && !rows_held("replies at once against alone with prompts one a pass", &alone_rows, &together_rows)? {
        fails += 1;
    }
    if strict && !host && same < prompts.len() {
        println!("FAIL replies at once differ from alone with prompts one a pass");
        fails += 1;
    }
    if strict && !host && same == prompts.len() && same_logits < prompts.len() {
        println!("FAIL replies at once take other logits than alone with prompts one a pass");
        fails += 1;
    }
    // (--stagger D: the prompts D scheduler rounds apart, as requests reach a server, each joining while those before it decode (GLYD_ENGINE_STEP_TOKENS cuts a prompt
    // mid-way in the rounds that hold rows beside it); the replies against alone, then each against the same arrivals with every other prompt's tokens changed, their
    // lengths kept: a row's sums turn on how many rows its passes hold, never on what the others hold, so with no mixture of experts every reply is the same)
    if let Some(d) = a.flag("stagger") {
        let d: usize = d.parse().map_err(|_| Error(format!("--stagger {d}: a number of rounds")))?;
        let got = ask(&mut s, &prompts, d)?;
        let alone = got.iter().zip(&reference).filter(|(a, b)| a == b).count();
        let got_rows: Vec<Seen> = got.iter().cloned().zip(seen_rows(&s)).collect();
        let mut beside = 0;
        for i in 0..prompts.len() {
            let others: Vec<Vec<u32>> = prompts
                .iter()
                .enumerate()
                .map(|(j, p)| if j == i { p.clone() } else { p.iter().map(|&t| 3 + (t * 31 + 17) % (vocab - 3)).collect() })
                .collect();
            beside += (ask(&mut s, &others, d)?[i] == got[i]) as usize;
        }
        println!(
            "staggered {d} rounds apart: {alone} of {n} replies the reply alone, {beside} of {n} the same beside other prompts' tokens",
            n = prompts.len()
        );
        if strict && host && !rows_held("staggered replies against alone with prompts one a pass", &alone_rows, &got_rows)? {
            fails += 1;
        }
        if strict && !host && alone < prompts.len() {
            println!("FAIL staggered replies differ from alone with prompts one a pass");
            fails += 1;
        }
        if exact && !squeezed && beside < prompts.len() {
            println!("FAIL a staggered reply changed with what the other prompts hold");
            fails += 1;
        }
    }
    // (decode steps of several rows where the replies' decoding can meet: the scheduler runs the prompts' chunks in the order they came (a step's `chunk` tokens, the
    // oldest prompt first: `Sched`'s picks), so a sequence decodes its tokens, one a pass, while the next prompt's passes run, all of them: where every next prompt takes
    // more passes than the tokens made (prompts that fill a long planned context, `--ctx plan`), no two of them decode together. On an A10, 8 users of qwen35 at its
    // planned 32,768 tokens (prompts of 4,089 to 32,712, each 4,089 past the one before) decoded one row a step, bf16 and 12-bit pages alike)
    let meet = (1..users).any(|k| len(k).div_ceil(chunk.max(1)) + 1 < tokens);
    if batchable && k > 1 && !meet {
        println!("decode steps of several rows: not asked (each prompt after the first takes more passes than the {tokens} tokens made)");
    }
    if batchable && k > 1 && meet && steps[2..].iter().all(|&x| x == 0) {
        println!("FAIL no decode step had more than one row");
        fails += 1;
    }
    // (a round that is one step, unless GLYD_ENGINE_ONE_STEP=0 or the prompts go one a pass: the longest prompt joins after the first three are decoding, so some step holds both)
    if std::env::var_os("GLYD_ENGINE_ONE_STEP").is_none_or(|v| v != "0") && !strict && !squeezed {
        let both = s.context().sched[28].load(std::sync::atomic::Ordering::Relaxed);
        // (prompts that fit one step's chunk together can all run before any row decodes: a step that holds both is not asked of them)
        let fit_one = prompts.iter().map(Vec::len).sum::<usize>() <= chunk;
        println!(
            "steps of rows that decode and a prompt's chunk together: {both}{}",
            if fit_one { " (the prompts fit one step's chunk together: not asked)" } else { "" }
        );
        if batchable && k > 1 && both == 0 && !fit_one {
            println!("FAIL no step held both rows that decode and a prompt's chunk");
            fails += 1;
        }
    }
    // (--ctx plan: and after every run of the scheduler, what the step's graphs and swaps took too)
    fails += !held_to_plan("after the runs")? as usize;
    // (the sampler's candidates the step makes on the GPU (src/dynamic/rows.rs `Cands`), against its rows' logits)
    let swapped = s.stats.swapped;
    // (and how long the sequences sent back for room waited, to their next token: a regression in a preempted request's pause shows here)
    let pauses = (s.stats.paused, s.stats.paused_ns, s.stats.paused_most_ns);
    // (the scheduler's decode steps of one row in every run above)
    let one_steps = s.context().sched[19].load(std::sync::atomic::Ordering::Relaxed);
    // (GLYD_ENGINE_PLACES=A,B, a development build's: the expert cache's places made a quarter as many at round A and as many as loaded at round B, between
    // steps, no sequence sent back, in the runs above, whose replies are held above (#247): both were, where the engine has places made another number)
    if let Some(v) = crate::tune!("GLYD_ENGINE_PLACES") {
        let p = s.context().pressure();
        let mib = |b: u64| b >> 20;
        println!(
            "the expert cache's places made another number (GLYD_ENGINE_PLACES={v}): {} of {} MiB on the GPU now, the least {} MiB; {} sequences sent back",
            mib(p.expert_bytes),
            mib(p.expert_full),
            mib(p.expert_least),
            p.sent_back
        );
        match places_made {
            Some((_, full))
                if p.expert_full == full && p.expert_bytes == full && p.expert_least > 0 && p.expert_least < full && p.expert_whole_at.is_some() => {}
            Some((_, full)) => {
                println!("FAIL the expert cache's places were not made fewer and as many as loaded again ({} MiB as loaded)", mib(full));
                fails += 1;
            }
            None => {
                println!("FAIL GLYD_ENGINE_PLACES: this engine has no expert cache's places made another number");
                fails += 1;
            }
        }
    }
    s.stop_rows();
    drop(s);
    // (every step above, a graph's replay, pieces, a prompt's chunk beside rows that decode and a step launched ahead alike, has a time on the GPU above zero and at most
    // the host's since it began (rows.rs `Gaps`), which GLYD_ENGINE_STEP_PROF=1 and GLYD_PROF=1 report)
    let [timed, untimed] = e.steps_read();
    println!("{} the GPU's time of each step: measured of {timed}, not of {untimed}", if timed > 0 && untimed == 0 { "PASS" } else { "FAIL" });
    fails += (timed == 0 || untimed > 0) as usize;
    // (decode steps of several rows replay a CUDA graph of their padded rows where the description takes one (src/dynamic/rows.rs `rows_bucket`), every kind's (`capturable`),
    // up to the ladder's top (`rows_top`: the head's rows, or the expert cache's plan on the GPU's, 64, each row count its own); with prompts one a pass, a description with experts decodes a
    // sequence a step. A step of one row replays its sequence's own graph)
    let (replays, late, eager, top, ones) =
        (e.rows_replays.get(), e.rows_late.get(), e.rows_eager.get(), e.rows_graph_top(), e.one_replays.get() - ones_before);
    let ahead = crate::sched::ModelStep::overlaps(&e);
    if crate::sched::overlap_asked() {
        println!("steps launched before the step before lands: {}", if ahead { "yes" } else { "no, this model's steps land first" });
        if temperature > 0.0 {
            let own = crate::sched::ModelStep::draws_rows(&e);
            println!("tokens drawn by the steps themselves: {}", if own { "yes" } else { "no, on the host as each lands" });
        }
    }
    let graphs = e.rows_graphs() && !(one_a_pass && !e.rows_exact());
    // (where the engine computes experts on the host the runs above recorded every row's logits and traced the routers' choices, for the kind's bound (`recording_rows`), and a
    // traced pass runs eager (`Dyn::tracing`): no step of theirs replays a graph, so the run of graphs on below is the one counted)
    let traced = host;
    let by: Vec<String> = e.rows_replays_by_size().iter().map(|(r, n)| format!("{r}:{n}")).collect();
    println!(
        "decode steps of several rows replayed from a CUDA graph: {replays}, run eager: {eager} (graphs up to {top} rows; replays by the graph's rows {}), graphs captured \
         in a request's step: {late}{}; decode steps of one row replayed from their sequence's graph: {ones} of {one_steps}{}",
        by.join(" "),
        if graphs || k < 2 { "" } else { " (this description's steps of several rows run eager)" },
        if traced { " (runs that traced the routers' choices, every pass eager: the run of graphs on below is counted)" } else { "" }
    );
    // (a step of several rows that decode and nothing else: more of them than steps that held a prompt's chunk beside; else every one may have held one, as where each
    // prompt runs while the one before decodes, prompts that fill a long planned context)
    let alone_rows = steps[2..].iter().sum::<u64>() > mixed;
    if graphs && batchable && k > 1 && steps[2..].iter().any(|&x| x > 0) && !alone_rows {
        println!("decode steps of several rows alone: not asked (no more of them than the {mixed} steps that held a prompt's chunk beside)");
    }
    if !traced && graphs && batchable && k > 1 && alone_rows && replays == 0 {
        println!("FAIL no decode step of several rows replayed a graph");
        fails += 1;
    }
    // (every step of several rows that decode within the ladder replays its graph: where the users fit it, none runs eager)
    if !traced && graphs && k <= top && eager > 0 {
        println!("FAIL {eager} decode steps of several rows ran eager, where the graphs of up to {top} rows hold them");
        fails += 1;
    }
    // (a graph that could not be captured turns the description's graphs of several rows off: not a pass)
    if e.rows_lost.get() > 0 {
        println!("FAIL {} graphs of decode steps of several rows could not be captured (such steps then ran eager)", e.rows_lost.get());
        fails += 1;
    }
    if !traced && e.graphs_taken() && steps[1] > 0 && ones == 0 {
        println!("FAIL no decode step of one row replayed its sequence's graph");
        fails += 1;
    }
    // (every size captured before the first request (rows.rs `capture_rows`): no step waits on a capture)
    if late > 0 {
        println!("FAIL {late} graphs of decode steps were captured in a request's step, not before the first");
        fails += 1;
    }
    // (graphs against eager: the prompts at once twice more, first with no graph at all (every pass eager: no one-row step's graph, no decode steps' graph, no pieces), then
    // with every graph on and every pass that is no whole graph's in pieces (src/dynamic/pieces.rs), each size captured the first time it is met: the same kernels on the
    // same rows in the same order, so the replies are the same token for token, and where pieces can run, passes replayed them. Not where sequences are sent back for room,
    // which turns on timings)
    let pieces_on = e.pieces_for_check(true, true);
    // (a run of the prompts at once, its replies and its sample logits: launched ahead or not where the step can be, `overlapping`; its scheduler's decode steps of one row
    // in `run_ones`, its sequences sent back for room added to `run_backs`)
    let (run_ones, run_backs) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
    let run = |e: &mut Dyn, ahead: bool| -> Result<(Vec<Vec<u32>>, Vec<Vec<u32>>)> {
        let Some((_, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
        let mut s = Sched::new(step, k).keeping(false).recording(true).overlapping(ahead);
        let got = ask(&mut s, &prompts, 0)?;
        run_ones.set(s.context().sched[19].load(std::sync::atomic::Ordering::Relaxed));
        run_backs.set(run_backs.get() + s.context().sched[2].load(std::sync::atomic::Ordering::Relaxed));
        Ok((got, seen(&s)))
    };
    let same = |a: &(Vec<Vec<u32>>, Vec<Vec<u32>>), b: &(Vec<Vec<u32>>, Vec<Vec<u32>>)| {
        (a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count(), a.1.iter().zip(&b.1).filter(|(x, y)| x == y).count())
    };
    if !squeezed && std::env::var_os("GLYD_KV12_POOL").is_none() && (pieces_on || e.graphs_taken()) {
        let eager = run(&mut e, ahead)?;
        e.pieces_for_check(true, false);
        let (before, rows_before, eager_before, ones_on_before) = (e.piece_replays.get(), e.rows_replays.get(), e.rows_eager.get(), e.one_replays.get());
        let on = run(&mut e, ahead)?;
        let (played, rows_played) = (e.piece_replays.get() - before, e.rows_replays.get() - rows_before);
        let (eager_on, ones_on, one_steps_on) = (e.rows_eager.get() - eager_before, e.one_replays.get() - ones_on_before, run_ones.get());
        e.pieces_for_check(false, false);
        let (same_t, same_l) = same(&on, &eager);
        // (pieces are of a full pass's rows, a step's chunk's: prompts that fit one chunk together make one pass of prompt tokens at most, which need take none (one-token
        // prompts are rows that decode: their pass is the decode steps' graph))
        let no_full = prompts.iter().map(Vec::len).sum::<usize>() <= chunk;
        let ok = same_t == prompts.len() && same_l == prompts.len() && (played > 0 || !pieces_on || no_full);
        println!(
            "{} graphs on against off: {same_t} of {} replies at once the eager passes', token for token, {same_l} logit for logit; {played} passes replayed their pieces, \
             {rows_played} decode steps their graph{}",
            if ok { "PASS" } else { "FAIL" },
            prompts.len(),
            if pieces_on && no_full {
                " (the prompts fit one step's chunk together: no pass need replay pieces)"
            } else if pieces_on {
                ""
            } else if !e.stores().is_empty() {
                " (no pieces with an expert cache: a prompt's chunk plans its calls on the host)"
            } else {
                " (no pieces here)"
            }
        );
        fails += !ok as usize;
        // (runs that traced the routers' choices: the run of graphs on held to what the checks above hold an untraced run to)
        if traced {
            println!(
                "  the run of graphs on: {rows_played} decode steps of several rows replayed their graph, {eager_on} ran eager; {ones_on} of its {one_steps_on} decode steps of \
                 one row replayed their sequence's graph"
            );
            if graphs && batchable && k > 1 && rows_played == 0 {
                println!("FAIL no decode step of several rows replayed a graph in the run of graphs on");
                fails += 1;
            }
            if graphs && k <= top && eager_on > 0 {
                println!("FAIL {eager_on} decode steps of several rows ran eager in the run of graphs on, where the graphs of up to {top} rows hold them");
                fails += 1;
            }
            if e.graphs_taken() && one_steps_on > 0 && ones_on == 0 {
                println!("FAIL no decode step of one row replayed its sequence's graph in the run of graphs on");
                fails += 1;
            }
        }
    }
    // (launched ahead against not: the same steps, each landed before the next is launched in the second run. Where sequences are sent back for room they are not the same steps:
    // a step in flight holds its rows' next blocks, so another step finds too few, and what is read again is read beside other rows: counted then, as such replies are above)
    if ahead && !squeezed {
        run_backs.set(0);
        let (on, off) = (run(&mut e, true)?, run(&mut e, false)?);
        let (same_t, same_l) = same(&on, &off);
        let ok = (same_t == prompts.len() && same_l == prompts.len()) || run_backs.get() > 0;
        println!(
            "{} launched ahead against not: {same_t} of {} replies at once token for token, {same_l} logit for logit{}",
            match (ok, run_backs.get()) {
                (true, 0) => "PASS",
                (true, _) => "COUNTED",
                (false, _) => "FAIL",
            },
            prompts.len(),
            match run_backs.get() {
                0 => String::new(),
                n => format!("; {n} times in the two runs a sequence was sent back for room, so not the same steps"),
            }
        );
        fails += !ok as usize;
    }
    if squeezed {
        // (the bytes over the link, each way)
        let (out, back) = e.swap_moved();
        println!("swaps: {swapped} sequences, {:.1} MiB copied out and {:.1} MiB back", out as f64 / (1 << 20) as f64, back as f64 / (1 << 20) as f64);
        let (n, ns, most) = pauses;
        println!(
            "pauses of the sequences sent back for room, to their next token: {n}, {:.2} ms on average, {:.2} ms the longest",
            if n > 0 { ns as f64 / n as f64 / 1e6 } else { 0.0 },
            most as f64 / 1e6
        );
    }
    let Some((_, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    let (rows, bad) = cands_check(step, &prompts)?;
    println!("{} the step's candidates of {rows} rows against their logits' {} largest", if bad == 0 { "PASS" } else { "FAIL" }, crate::kern::TOPK);
    fails += bad;
    if fails > 0 {
        return err(format!("{case}: {fails} failed"));
    }
    println!("{case}: PASS");
    Ok(())
}

/// `usercheck [CASE] --dir DIR --ref [--level L] [--users N] [--tokens T] [--prompt-tokens P] [--ref-dir R] [--floor] [--ctx plan]` (or `--ref-from FILE` in the
/// place of `--ref`): the model in DIR (a directory in the Hub's format, or a Hub id in the cache; CASE, where not given, by its family: `case_of_dir`) on the
/// GPU at the level, its N prompts (of up to P tokens, 32 by default: `ref_prompts`) all asked before the scheduler's first round, so that its rows share the
/// decode steps, each continued T tokens (5: the prompt's last position and 4 decode steps), the tokens the CPU reference of the layer kinds chose
/// (`runtime::reference`: the model's description, `describe`, on the same weights, or on R's; `ref_greedy`, its largest logit) given in the place of the
/// engine's own (`Sched::forcing`, a check's teacher forcing, as `logitscheck`'s fixed tokens): every row of logits of every sequence is the engine's at the
/// reference's row's inputs, and is held to it:
///   - at the lossless level, at the kind's bound (`KIND_BOUND`, `logitscheck`'s rule: `compare_rows`), or at `GRID_TIMES` of the reference's rows' own
///     grid floor where that is wider (`grid_bound`: a release, whose logits are large; the line before the rows says which), on the run's own choices: where the description routes
///     to experts or has indexers of their own the passes trace each row's choices (eager), the reference runs again taking them (`held_to_ref`), and at each
///     router's choice apart from the reference's own its router (fp32) is run on the engine's own input row there: the engine's choice, or one within
///     `kindcheck::NEAR` of it by its ranks, or the row fails (`held_on_choices`' rule); at each indexer's pick apart, the reference's choice may not be
///     better than the engine's by `NEAR` or more on the engine's own scores of the pools, or the row fails. A row whose choices were not seen fails;
///   - at a lossy level, at its threshold from the lossless one (`level_bound`), the reference on its own choices, as `levelcheck` holds a level.
/// The reference's tokens and rows are made here, or read from FILE (`--ref-from`: recorded on any computer by `usercheck --ref --record FILE`, `users_record`;
/// the same bits, so the same verdict to the digit; a file of other weights, level, case, prompts, length or reference version FAILS in words). Every row is
/// held, none sampled: the last line says how many, the worst row's KL and where. `--floor`: the draw's own floor beside each sequence (`draw_floor`). An
/// indexer whose picks the engine's histories do not hold (one that picks a list a head, Ibis's), and every indexer at a lossy level: the reference makes its
/// own picks, and a line says so.
#[allow(clippy::too_many_arguments)]
fn users_ref(
    e: &mut Dyn,
    case: &str,
    level: &str,
    from: &Path,
    prompts: &[Vec<u32>],
    reply: &crate::sched::Reply,
    floor: bool,
    file: Option<&Path>,
) -> Result<()> {
    use crate::conv::Gen;
    let bound = level_bound(case, level)?;
    let users = prompts.len();
    // (the executor's layers that route to experts, in order: the description's blocks of experts, in order; at the lossless level the reference takes
    // their choices, which the passes then trace)
    let moe: Vec<usize> =
        e.desc().layers.iter().enumerate().filter(|(_, ops)| ops.iter().any(|op| matches!(op, crate::dynamic::Op::Moe(_)))).map(|x| x.0).collect();
    // (and the layers whose indexers pick for themselves and keep each row's picks, in order: the description's blocks of those kinds, in order)
    let picks = pick_layers(e.desc());
    let taking = level == "penguin" && (!moe.is_empty() || !picks.is_empty());
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // (the reference's tokens and rows: read from the file, or made here; the reference itself kept where it is to take the engine's choices)
    let (f, mut model) = match file {
        Some(path) => {
            let f = RefFile::read(path)?;
            let mut stale = f.stale(case, level, &weights_digest(from)?, prompts, reply.max_new);
            stale.extend(recordable(from, level)?);
            if !stale.is_empty() {
                println!(
                    "FAIL usercheck --ref {case} at {level}: 0 rows held to {} (recorded on {}, of {}): {}",
                    path.display(),
                    f.machine,
                    f.model,
                    stale.join("; ")
                );
                return err(format!("usercheck --ref-from {}: a file that does not hold this run's rows: {}", path.display(), stale.join("; ")));
            }
            println!(
                "the reference's rows from {} (recorded on {}, the reference's version {}, weights sha256 {})",
                path.display(),
                f.machine,
                f.version,
                f.weights
            );
            (f, None)
        }
        None => {
            // (the reference holds the weights its description reads as `Held` does, a tied head once: past this computer's free memory, nothing is held)
            let need = ref_bytes(from)?;
            match crate::offload::host_memory() {
                Some(free) if need > free => {
                    println!(
                        "FAIL usercheck --ref {case} at {level}: 0 rows held: the CPU reference holds the weights in {:.1} GiB (bf16 as stored, f32 otherwise), and this computer has {:.1} GiB free: record the reference's rows on a computer that holds them (usercheck --ref --record FILE) and hold the rows to the file (--ref-from FILE)",
                        gib(need),
                        gib(free)
                    );
                    return err(format!("usercheck --ref: the reference's {:.1} GiB of weights do not fit the {:.1} GiB free", gib(need), gib(free)));
                }
                free => println!(
                    "the CPU reference will hold {:.1} GiB of weights, bf16 as stored ({} free)",
                    gib(need),
                    free.map_or("unknown".to_string(), |f| format!("{:.1} GiB", gib(f)))
                ),
            }
            let t0 = std::time::Instant::now();
            let mut m = ref_model(from)?;
            let loaded = t0.elapsed().as_secs_f64();
            let seqs = ref_rows(&mut m, prompts, reply.max_new)?;
            let passes: usize = prompts.iter().map(|p| p.len() + reply.max_new - 1).sum();
            let ran = t0.elapsed().as_secs_f64() - loaded;
            println!(
                "the reference ({}, {:.2} GiB of weights held): {loaded:.1} s to load, {ran:.1} s for {passes} token passes ({:.1} ms a pass)",
                from.display(),
                gib(m.bytes() as u64),
                1e3 * ran / passes.max(1) as f64
            );
            let f = RefFile {
                case: case.to_string(),
                level: level.to_string(),
                model: from.display().to_string(),
                weights: String::new(),
                version: REF_VERSION,
                prompt_tokens: 0,
                machine: this_machine(),
                seqs,
            };
            (f, Some(m))
        }
    };
    // (the model's routers, for the floor's words on a choice the two runs make apart: none where they cannot be read)
    let routers = if floor && !moe.is_empty() { Routers::load(from, e).ok() } else { None };
    let Some((k, step)) = e.as_step(users)? else { return err(format!("{case}: no scheduler's step")) };
    if k < users {
        return err(format!("the step holds {k} sequences at once, where {users} are asked: they would not all be served at once"));
    }
    let given: Vec<Vec<u32>> = f.seqs.iter().map(|s| s.1.clone()).collect();
    // (the lossless level: the kind's bound, or the rows' own grid floor times `GRID_TIMES` where a release's logits make that the wider one)
    let bound = if level == "penguin" {
        let (b, floor) = grid_bound(&bound, &f.seqs.iter().flat_map(|s| s.2.iter().cloned()).collect::<Vec<Row>>());
        println!(
            "the reference's rows written as bf16 logits are KL mean {floor:.2e} from themselves (the grid's floor): the rows are held to {}{}",
            bound_words(&b),
            if b == bound { " (the kind's bound)".to_string() } else { format!(", the floor's mean times {} and {}", GRID_TIMES.0, GRID_TIMES.1) }
        );
        b
    } else {
        bound
    };
    let (served, mut fails) = served_at_once(step, k, prompts, reply, taking, true, Some(&given))?;
    let floors = floor_beside(
        floor,
        step,
        k,
        prompts,
        reply,
        (taking, !moe.is_empty() || !picks.is_empty()),
        Some(&given),
        &served,
        &bound,
        routers.as_ref(),
        &mut fails,
    )?;
    // (the engine's own best token against the token given: where it is the reference's at every row, the engine would have chosen the same tokens)
    let own: usize =
        served.iter().zip(&given).map(|(s, g)| s.rows.iter().zip(g).filter(|(r, &t)| Row::from_logits(&r.0).is_ok_and(|x| x.ids[0] == t)).count()).sum();
    let rows: usize = given.iter().map(Vec::len).sum();
    println!("the reference's tokens given in the place of the engine's: the engine's own best token is the reference's at {own} of {rows} rows");
    let h = match (taking, model.as_mut()) {
        // (on the engine's own choices: the reference again, taking them)
        (true, Some(m)) => {
            let h = held_to_ref(m, &served, &moe, &picks, taking, &bound, floors.as_deref())?;
            println!(
                "the reference again, taking the engine's {}: {} token passes",
                match (moe.is_empty(), picks.is_empty()) {
                    (false, false) => "choices of experts and its indexers' picks",
                    (false, true) => "choices of experts",
                    _ => "indexers' picks",
                },
                h.passes
            );
            h
        }
        (true, None) => return err("a file's rows are not held on the engine's own choices (`recordable`)"),
        (false, _) => {
            let (mut want, mut at) = (Vec::new(), Vec::new());
            for (i, s) in f.seqs.iter().enumerate() {
                for (j, r) in s.2.iter().enumerate() {
                    want.push(r.clone());
                    at.push((i, j));
                }
            }
            if choices_in(from)?.1 {
                println!("the description has indexers of their own: the reference makes its own picks (it does not take the engine's), so a pick taken the other way at a near tie is not told apart from a fault");
            }
            judge_ref_rows(&served, &want, &at, &bound, floors.as_deref())
        }
    };
    fails.extend(h.fails.iter().cloned());
    let how = match (file, taking) {
        (Some(_), _) => "the reference on its own choices, its rows from a file",
        (None, true) => "on the engine's own choices",
        (None, false) => "the reference on its own choices",
    };
    ref_verdict(case, level, &served, &h, floors.as_deref(), &bound, how, fails)
}

/// `usercheck --ref --floor`: every prompt served again alone (`forced`: on the same tokens given), a row a step: the draw's own floor (`draw_floor`) of the
/// rows `served` at once; a floor past a tenth of `bound` added to `fails`. None without `floor`. A model with experts (`routed`) has its routers' choices
/// traced in both runs, so that a row after a choice the two runs made apart is not judged: where the rows `served` were not traced (a lossy level's, run
/// as a server's), the prompts are served at once again, traced, for the floor.
#[allow(clippy::too_many_arguments)]
fn floor_beside(
    floor: bool,
    step: &mut dyn crate::sched::ModelStep,
    k: usize,
    prompts: &[Vec<u32>],
    reply: &crate::sched::Reply,
    (taking, routed): (bool, bool),
    forced: Option<&[Vec<u32>]>,
    served: &[Served],
    bound: &Bound,
    routers: Option<&Routers>,
    fails: &mut Vec<String>,
) -> Result<Option<Vec<Vec<Option<f64>>>>> {
    if !floor {
        return Ok(None);
    }
    let fresh;
    let base: &[Served] = if routed && !taking {
        fresh = served_at_once(step, k, prompts, reply, true, false, forced)?.0;
        &fresh
    } else {
        served
    };
    let alone: Vec<Served> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let f = forced.map(|f| vec![f[i].clone()]);
            served_at_once(step, k, std::slice::from_ref(p), reply, routed, false, f.as_deref()).map(|(mut s, _)| s.remove(0))
        })
        .collect::<Result<_>>()?;
    let (ok, kl) = draw_floor(&alone, base, bound)?;
    // (where the two runs part at a choice: the first one, its position, layer and kind, and how near a tie it is on each run's own input (`first_apart`;
    // a router's by `routers`, the model's own, where they could be read): what the rows after it are not judged for)
    let mut parted = 0;
    for (i, (a, b)) in alone.iter().zip(base).enumerate() {
        let (Some(Some(ha)), Some(Some(hb))) = (a.rows.last().map(|r| r.1.as_ref()), b.rows.last().map(|r| r.1.as_ref())) else { continue };
        if let (Some(f), _) = first_apart(routers, ha, hb)? {
            parted += 1;
            if parted <= 6 {
                println!("  sequence {i} parts at a choice alone and at once, {}: {}", if f.near() { "a near tie" } else { "NOT a near tie" }, f.words());
            }
        }
    }
    if parted > 6 {
        println!("  ({parted} sequences part at a choice; the first six above)");
    }
    if !ok {
        fails.push("the draw's floor is past a tenth of the bound: the rows cannot tell a fault from the GPU's own rounding".to_string());
    }
    Ok(Some(kl))
}

/// `usercheck --ref`'s last lines, in place or from a file: the worst row's sequence (its prompt and tokens, for `kindcheck CASE --sequence --tokens`), its
/// floor where one was measured, and the verdict, PASS or FAIL as `fails` says.
#[allow(clippy::too_many_arguments)]
fn ref_verdict(
    case: &str,
    level: &str,
    served: &[Served],
    h: &RefHeld,
    floors: Option<&[Vec<Option<f64>>]>,
    bound: &Bound,
    choices: &str,
    fails: Vec<String>,
) -> Result<()> {
    let w = &served[h.worst.0];
    let csv = |t: &[u32]| t.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    println!("the worst row's sequence {}: its prompt {} and the tokens the engine chose {}", h.worst.0, csv(&w.prompt), csv(&w.tokens));
    if let Some(f) = floors.and_then(|f| f[h.worst.0].get(h.worst.1).copied().flatten()) {
        println!("the worst row (sequence {}, row {}): KL {:.3e} against the reference, {f:.3e} against itself served alone", h.worst.0, h.worst.1, h.v.max_kl);
    }
    let line = format!(
        "usercheck --ref {case} at {level}: {} of {} rows held to the CPU reference ({} sequences served at once, {} rows each), the worst KL {:.3e} (sequence {}, row {}), KL mean {:.3e}, the best token {}/{} where the reference's lead clears {CLEAR_LEAD} [{}; {choices}]",
        h.v.rows,
        h.v.rows,
        served.len(),
        served.first().map_or(0, |s| s.rows.len()),
        h.v.max_kl,
        h.worst.0,
        h.worst.1,
        h.v.mean_kl,
        h.v.top1.0,
        h.v.top1.1,
        bound_words(bound),
    );
    if fails.is_empty() {
        println!("PASS {line}");
        Ok(())
    } else {
        println!("FAIL {line}: {}", fails.join("; "));
        err(format!("usercheck --ref: {}", fails.join("; ")))
    }
}

/// The k-th prompt of `usercheck`: `n` tokens, the i-th 3 + (7919 i + 104729 k) mod (vocab - 3).
fn user_prompt(k: usize, n: usize, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 3 + (i * 7919 + k as u32 * 104_729) % (vocab - 3)).collect()
}

/// The vocabulary `usercheck --ref` draws the prompts of the model in `dir` from: its description's, which the reference runs and a recorded file's
/// prompts were drawn from (`users_record`). The executor's is wider where the vocabulary's rows do not pack (`dynamic::lower::packed_vocab`: the next 64,
/// the entries past the vocabulary masked): prompts drawn from that width are not a recorded file's (Aion 1.0's 200,029 against 200,064: "its 16 prompts
/// are not this run's"), and one may hold an entry that is no token.
fn ref_vocab(dir: &Path) -> Result<u32> {
    Ok(crate::runtime::describe::describe_dir(dir)?.0.desc.vocab as u32)
}

/// The prompts `usercheck --ref` asks of `users` users with prompts of up to `p` tokens: the k-th (p (k + 1) / users) tokens long, one at least.
fn ref_prompts(users: usize, p: usize, vocab: u32) -> Vec<Vec<u32>> {
    (0..users).map(|k| user_prompt(k, (p * (k + 1) / users).max(1), vocab)).collect()
}

/// The version of the CPU reference's arithmetic a file of its rows names (`usercheck --ref --record`): raised whenever a kind's arithmetic changes, so that a
/// file of an earlier reference is stale. 1: bf16 weights held as stored, transcendental functions of the `libm` crate (the same bits on every computer).
pub const REF_VERSION: u32 = 1;

/// The format of a file of the reference's rows.
const REF_ROWS: &str = "glyd usercheck reference rows";

/// The sha256 of what the CPU reference reads of the model in `dir`: its config.json, then each tensor its description reads, by name in order (the name, its
/// stored type, its shape and its bytes): a file of the reference's rows names the weights they were made of, and a run on other weights finds it stale. Each
/// tensor is hashed on a thread of its own, the digests then hashed in order.
pub(crate) fn weights_digest(dir: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let names: Vec<String> = d.names().into_iter().collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(names.len().max(1));
    let parts: Vec<Result<Vec<(String, Vec<u8>)>>> = std::thread::scope(|sc| {
        let ck = &ck;
        names
            .chunks(names.len().div_ceil(threads).max(1))
            .map(|ns| {
                sc.spawn(move || {
                    ns.iter()
                        .map(|n| {
                            let (_, t) = ck.get(n).ok_or_else(|| Error(format!("{}: no tensor {n}", dir.display())))?;
                            let mut h = Sha256::new();
                            h.update(format!("{n} {} {:?}\n", t.dtype, t.shape).as_bytes());
                            h.update(io(ck.read(n))?);
                            Ok((n.clone(), h.finalize().to_vec()))
                        })
                        .collect()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|j| j.join().unwrap_or_else(|_| err("a digest's thread failed")))
            .collect()
    });
    let mut h = Sha256::new();
    h.update(io(std::fs::read(dir.join("config.json")))?);
    for p in parts {
        for (_, x) in p? {
            h.update(x);
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// A file of the CPU reference's rows (`usercheck --ref --record`): what it was made of (the case, the level its rows are held at, the model's directory name
/// and its weights' digest, the reference's version, the prompts' rule) and, for each prompt, the tokens the reference chose (its largest logit, the smaller
/// token at a tie) and the rows they were chosen from as a verdict reads them (`Row`: the 64 largest logits, the log-sum-exp and the row's hash, all that
/// `compare_rows` reads of the row it holds another to: the same verdict to the digit as the rows in place, in a fraction of their bytes).
struct RefFile {
    case: String,
    level: String,
    model: String,
    weights: String,
    version: u32,
    prompt_tokens: usize,
    machine: String,
    seqs: Vec<(Vec<u32>, Vec<u32>, Vec<Row>)>,
}

impl RefFile {
    /// Why the file does not hold a run of `case` at `level` on weights of the digest `weights`, of these `prompts` and `tokens` each: each thing that differs,
    /// in words (none: it holds the run's rows).
    fn stale(&self, case: &str, level: &str, weights: &str, prompts: &[Vec<u32>], tokens: usize) -> Vec<String> {
        let mine: Vec<Vec<u32>> = self.seqs.iter().map(|s| s.0.clone()).collect();
        [
            (self.version != REF_VERSION).then(|| format!("it is of the reference's version {}, this one's is {REF_VERSION}", self.version)),
            (self.weights != weights).then(|| format!("its weights' sha256 {} is not this model's {weights}", self.weights)),
            (self.case != case).then(|| format!("it is of the case {}, this run's {case}", self.case)),
            (self.level != level).then(|| format!("it holds rows at {}, this run's are at {level}", self.level)),
            (mine != prompts).then(|| format!("its {} prompts are not this run's {} (--users, --prompt-tokens)", mine.len(), prompts.len())),
            self.seqs.iter().any(|s| s.1.len() != tokens || s.2.len() != tokens).then(|| format!("its sequences are not of {tokens} tokens (--tokens)")),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn write(&self, path: &Path) -> Result<()> {
        let v = json!({
            "format": REF_ROWS, "reference": self.version, "case": self.case, "level": self.level, "model": self.model, "weights": self.weights,
            "users": self.seqs.len(), "tokens": self.seqs.first().map_or(0, |s| s.1.len()), "prompt_tokens": self.prompt_tokens, "machine": self.machine,
            "sequences": self.seqs.iter().map(|(p, t, r)| json!({"prompt": p, "tokens": t, "rows": r.iter().map(row_json).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        });
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        io(z.write_all(v.to_string().as_bytes()))?;
        io(std::fs::write(path, io(z.finish())?))
    }

    fn read(path: &Path) -> Result<RefFile> {
        let raw = io(std::fs::read(path)).map_err(|e| Error(format!("{}: {}", path.display(), e.msg)))?;
        let mut text = String::new();
        io(flate2::read::GzDecoder::new(&raw[..]).read_to_string(&mut text)).map_err(|e| Error(format!("{}: not a gzip file: {}", path.display(), e.msg)))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let bad = |w: &str| Error(format!("{}: a file of the reference's rows: {w}", path.display()));
        if v["format"] != REF_ROWS {
            return Err(bad("no such format"));
        }
        let st = |k: &str| v[k].as_str().map(str::to_string).ok_or_else(|| bad(k));
        let toks = |x: &Value, k: &str| -> Result<Vec<u32>> {
            x[k].as_array().ok_or_else(|| bad(k))?.iter().map(|t| t.as_u64().map(|n| n as u32).ok_or_else(|| bad(k))).collect()
        };
        let seqs = v["sequences"]
            .as_array()
            .ok_or_else(|| bad("sequences"))?
            .iter()
            .map(|q| {
                let rows = q["rows"].as_array().ok_or_else(|| bad("rows"))?.iter().map(row_of_json).collect::<Result<Vec<Row>>>()?;
                Ok((toks(q, "prompt")?, toks(q, "tokens")?, rows))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RefFile {
            case: st("case")?,
            level: st("level")?,
            model: st("model")?,
            weights: st("weights")?,
            version: v["reference"].as_u64().ok_or_else(|| bad("reference"))? as u32,
            prompt_tokens: v["prompt_tokens"].as_u64().ok_or_else(|| bad("prompt_tokens"))? as usize,
            machine: st("machine")?,
            seqs,
        })
    }
}

/// This computer, as a file of the reference's rows names where it was made: its system, architecture and threads.
fn this_machine() -> String {
    format!("{} {} ({} threads)", std::env::consts::OS, std::env::consts::ARCH, std::thread::available_parallelism().map_or(0, |n| n.get()))
}

/// Whether the model in `dir` has blocks of experts, and indexers of their own (a latent attention's, a compressed attention's): the discrete choices a row's
/// history holds.
fn choices_in(dir: &Path) -> Result<(bool, bool)> {
    use crate::runtime::kinds::{Body, Ffn, Mixer};
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let experts = d.desc.blocks.iter().any(|b| matches!(b.body, Body::Ffn(Ffn::Moe(_))));
    let picks = d.desc.blocks.iter().any(|b| {
        matches!(&b.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.as_ref().is_some_and(|i| !i.shared))
            || matches!(&b.body, Body::Mixer(Mixer::Compressed(c)) if c.indexer.is_some())
    });
    Ok((experts, picks))
}

/// Whether the reference's rows of the model in `dir` at `level` can be recorded before a run: at the lossless level a model with experts or indexers of its own
/// is held on the engine's own choices of them (`held_to_ref`), which a file made before the run cannot take. The words why not.
fn recordable(dir: &Path, level: &str) -> Result<Option<String>> {
    let (experts, picks) = choices_in(dir)?;
    Ok((level == "penguin" && (experts || picks)).then(|| {
        format!(
            "at penguin its rows are held on the engine's own choices of {} (the reference takes them), which a file recorded before the run cannot take: hold it to the reference in place (usercheck --ref)",
            if experts { "experts" } else { "the indexers' picks" }
        )
    }))
}

/// `usercheck [CASE] --dir DIR --ref --record FILE [--level L] [--users N] [--tokens T] [--prompt-tokens P]`: the CPU reference's rows of the model in DIR for the
/// prompts `usercheck --ref` asks (`ref_prompts`), each continued T tokens by the reference's own choices (its largest logit), written to FILE (`RefFile`) on
/// this computer; no GPU is used. The reference's sums are in a fixed order and its functions are the `libm` crate's, so another computer records the same bits
/// (`tests::the_reference_is_the_same_bits_on_every_computer`). `usercheck --ref-from FILE` holds a run on a GPU to it.
fn users_record(case: &str, dir: &Path, level: &str, users: usize, tokens: usize, p: usize, file: &Path) -> Result<()> {
    level_bound(case, level)?;
    if let Some(why) = recordable(dir, level)? {
        println!("FAIL usercheck --ref --record {case} at {level}: nothing recorded: {why}");
        return err(format!("usercheck --ref --record: {why}"));
    }
    let need = ref_bytes(dir)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if let Some(free) = crate::offload::host_memory().filter(|&f| need > f) {
        println!("FAIL usercheck --ref --record {case} at {level}: nothing recorded: the CPU reference holds the weights in {:.1} GiB, and this computer has {:.1} GiB free", gib(need), gib(free));
        return err(format!("usercheck --ref --record: the reference's {:.1} GiB of weights do not fit the {:.1} GiB free", gib(need), gib(free)));
    }
    let t0 = std::time::Instant::now();
    let weights = weights_digest(dir)?;
    let hashed = t0.elapsed().as_secs_f64();
    let mut m = ref_model(dir)?;
    let loaded = t0.elapsed().as_secs_f64();
    let prompts = ref_prompts(users, p, m.desc.vocab as u32);
    let seqs = ref_rows(&mut m, &prompts, tokens)?;
    let passes: usize = prompts.iter().map(|q| q.len() + tokens - 1).sum();
    let model = std::fs::canonicalize(dir).unwrap_or(dir.to_path_buf()).file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    let f = RefFile { case: case.to_string(), level: level.to_string(), model, weights, version: REF_VERSION, prompt_tokens: p, machine: this_machine(), seqs };
    f.write(file)?;
    let ran = t0.elapsed().as_secs_f64() - loaded;
    println!(
        "PASS usercheck --ref --record {case} at {level}: {} rows of {users} sequences ({tokens} each) recorded to {} on {} (the reference's version {REF_VERSION}, {:.2} GiB of weights held, sha256 {}: {hashed:.1} s to hash, {:.1} s to load, {ran:.1} s for {passes} token passes, {:.1} ms a pass)",
        users * tokens,
        file.display(),
        f.machine,
        gib(m.bytes() as u64),
        f.weights,
        loaded - hashed,
        1e3 * ran / passes.max(1) as f64
    );
    Ok(())
}

/// Each prompt continued `n` tokens by the reference's own choices (`ref_greedy`), with the rows they were chosen from as a verdict reads them (`Row`).
fn ref_rows(m: &mut crate::runtime::reference::model::RefModel, prompts: &[Vec<u32>], n: usize) -> Result<Vec<(Vec<u32>, Vec<u32>, Vec<Row>)>> {
    prompts
        .iter()
        .map(|p| {
            let (toks, rows) = ref_greedy(m, p, n)?;
            Ok((p.clone(), toks, rows.iter().map(|r| Row::from_logits(r)).collect::<Result<Vec<Row>>>()?))
        })
        .collect()
}

/// The reference's own continuation of `prompt` (from a cleared state, as `ref_pass` runs it): `n` tokens, each its row's largest logit (the smaller token at a
/// tie), and the rows they were chosen from (the prompt's last position's, then each token's but the last).
fn ref_greedy(m: &mut crate::runtime::reference::model::RefModel, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let mut rows = ref_pass(m, prompt, prompt.len().saturating_sub(1), None, None)?.rows;
    let mut toks = Vec::with_capacity(n);
    while toks.len() < n {
        let last = rows.last().ok_or_else(|| Error("a prompt without rows".into()))?;
        toks.push(Row::from_logits(last)?.ids[0]);
        if toks.len() < n {
            let at = (prompt.len() + toks.len() - 1) as u32;
            rows.push(m.forward(&[toks[toks.len() - 1]], at)?.pop().ok_or_else(|| Error("a token without logits".into()))?);
        }
    }
    Ok((toks, rows))
}

/// The bytes the CPU reference will hold for the model in `dir` (`runtime::reference::Held`): each tensor its description reads, 2 bytes a value where the
/// checkpoint stores it bf16 and it has `HALF_FROM` values or more, else 4; a tied head is the embedding's, held once. Read from the checkpoint's header.
pub(crate) fn ref_bytes(dir: &Path) -> Result<u64> {
    let d = crate::runtime::describe::describe_dir(dir)?.0;
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let held = |n: &str| {
        ck.get(n).map_or(0, |(_, t)| {
            let k = t.shape.iter().product::<u64>();
            k * if t.dtype == "BF16" && k >= crate::runtime::reference::HALF_FROM as u64 { 2 } else { 4 }
        })
    };
    Ok(d.names().iter().map(|n| held(n)).sum())
}

/// One sequence as the scheduler served it: its prompt, its tokens, and the rows of logits they were chosen from, each with the sequence's history of
/// choices up to it where the step traced them (`Sched::recording_rows`).
pub(crate) struct Served {
    pub prompt: Vec<u32>,
    pub tokens: Vec<u32>,
    pub rows: Vec<(Vec<f32>, Option<Hist>)>,
}

/// `prompts` all asked of a scheduler on `step` (of `k` sequences) before its first round, each replied to as `reply` says: each sequence as served, in the
/// order of the prompts, and what fails already (no decode step held more than one row: the rows were not served at once). The routers' choices are
/// traced where `taking` (a traced pass runs eager), else the passes run as a server's.
pub(crate) fn served_at_once(
    step: &mut dyn crate::sched::ModelStep,
    k: usize,
    prompts: &[Vec<u32>],
    reply: &crate::sched::Reply,
    taking: bool,
    say: bool,
    forced: Option<&[Vec<u32>]>,
) -> Result<(Vec<Served>, Vec<String>)> {
    use crate::sched::{Ev, Finish, Sched, Submit};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let mut s = Sched::new(step, k).keeping(false).recording_rows(true).tracing_choices(taking);
    if let Some(f) = forced {
        s = s.forcing(f.to_vec());
    }
    let t0 = std::time::Instant::now();
    let rx: Vec<_> = prompts
        .iter()
        .map(|p| {
            let (tx, r) = std::sync::mpsc::channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: reply.clone(),
                out: tx,
                abort: std::sync::Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                salt: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            r
        })
        .collect();
    while !s.idle() {
        s.tick()?;
    }
    let took = t0.elapsed().as_secs_f64();
    let tokens: Vec<Vec<u32>> = rx
        .iter()
        .map(|r| {
            let mut out = Vec::new();
            loop {
                match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                    Ev::Token(t) => out.push(t),
                    Ev::Lp(_) | Ev::Progress(_) => {}
                    Ev::End(Ok(Finish::Length)) => return Ok(out),
                    Ev::End(f) => return err(format!("a sequence ended {f:?} before its {} tokens", reply.max_new)),
                }
            }
        })
        .collect::<Result<_>>()?;
    // (each sequence's rows in the order its tokens were chosen, the sequences in the order of the prompts: an id rises with the submits)
    let mut by: BTreeMap<u64, Vec<(Vec<f32>, Option<Hist>)>> = BTreeMap::new();
    for (id, l, c) in s.rows.take().into_iter().flatten() {
        by.entry(id).or_default().push((l, c));
    }
    let fig = |i: usize| s.context().sched[i].load(Relaxed);
    let (steps, rows, by_rows) = (fig(3), fig(4), (18..27).map(fig).collect::<Vec<u64>>());
    say.then(|| println!(
        "{} prompts of {} to {} tokens asked at once, {} tokens each, in {:.0} ms: {steps} decode steps of {rows} rows ({:.1} a step; steps by rows {by_rows:?}){}",
        prompts.len(),
        prompts.iter().map(Vec::len).min().unwrap_or(0),
        prompts.iter().map(Vec::len).max().unwrap_or(0),
        reply.max_new,
        took * 1e3,
        rows as f64 / steps.max(1) as f64,
        if taking { "; the routers' choices traced, every pass eager" } else { "" }
    ));
    if by.len() != prompts.len() || by.values().zip(&tokens).any(|(r, t)| r.len() != t.len()) {
        return err(format!("rows of {} sequences recorded for {}, or not one a token chosen", by.len(), prompts.len()));
    }
    let fails = if prompts.len() > 1 && rows <= steps {
        vec!["no decode step held more than one row: the rows were not served at once".to_string()]
    } else {
        Vec::new()
    };
    Ok((prompts.iter().zip(tokens).zip(by.into_values()).map(|((p, t), r)| Served { prompt: p.clone(), tokens: t, rows: r }).collect(), fails))
}

/// An executor layer whose indexer picks for itself and keeps each row's pick in the row's history (`dynamic::Choice` of the kind `Pick`,
/// `Dyn::trace_row_picked`: the whole pools it picked), and how those pools are the entries its query reads (kernels/mla.cu `idx_pick`): a pool is
/// `ratio` tokens where `expand` (a latent attention's pools; its tokens where `ratio` is 1), else one entry (a compressed attention's); the open pool's
/// tokens follow the pools where `tail`; the query's own pool is kept whatever it scores where `own`; and the window of the row's last `window` tokens
/// follows them, read whatever is picked (none of the pick's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PickLayer {
    pub layer: usize,
    pub ratio: usize,
    pub expand: bool,
    pub tail: bool,
    pub own: bool,
    pub window: usize,
}

impl PickLayer {
    fn of(layer: usize, x: &crate::dynamic::IdxPick, window: usize) -> PickLayer {
        PickLayer { layer, ratio: x.ratio.max(1), expand: x.expand, tail: x.tail, own: x.own, window }
    }

    /// The whole pools the query at `pos` picks among (`idx_pick`'s), and the open pool's tokens after its picks, the window's left out.
    fn whole(&self, pos: usize) -> (usize, usize) {
        let front = pos + 1 - self.window.min(pos + 1);
        let (whole, open) = if self.own { (pos / self.ratio, pos % self.ratio + 1) } else { (front / self.ratio, front % self.ratio) };
        (whole, if self.tail { open } else { 0 })
    }

    /// The entries the query at `pos` reads for its pools `chosen` (the reference's choice of that query, which reads the window after them itself): each
    /// pool's, in order, then the open pool's tokens.
    fn entries(&self, pos: usize, chosen: &[i64]) -> Vec<usize> {
        let (ex, (whole, open)) = (if self.expand { self.ratio } else { 1 }, self.whole(pos));
        let mut v: Vec<usize> = chosen.iter().map(|&q| q as usize).flat_map(|q| q * ex..(q + 1) * ex).collect();
        v.extend(whole * ex..whole * ex + open);
        v
    }

    /// The pools of the query at `pos` that `entries` (another choice of that query, the reference's) holds: those of its whole pools it reads an entry of.
    fn pools(&self, pos: usize, entries: &[usize]) -> Vec<usize> {
        let (ex, (whole, _)) = (if self.expand { self.ratio } else { 1 }, self.whole(pos));
        let mut v: Vec<usize> = entries.iter().map(|&e| e / ex).filter(|&q| q < whole).collect();
        (v.sort_unstable(), v.dedup());
        v
    }
}

/// The executor's layers whose indexers keep each row's pick in its history, in order (`PickLayer`): each latent attention's own indexer (`Op::Mla`'s) and each
/// compressed attention's pick of its compressor's entries (`Op::IdxPick` of `IdxKeys::Entries`). The reference's blocks of those two kinds with an indexer of their
/// own are in the same order (`ref_indexed_blocks`); an indexer that picks a list a head, or Ibis's, keeps none (its reference makes its own picks).
pub(crate) fn pick_layers(d: &crate::dynamic::ModelDesc) -> Vec<PickLayer> {
    use crate::dynamic::{IdxKeys, Op};
    d.layers
        .iter()
        .enumerate()
        .filter_map(|(l, ops)| {
            ops.iter().find_map(|op| match op {
                Op::Mla(a) => a.indexer.as_ref().map(|ix| PickLayer::of(l, &ix.pick, a.parts.window)),
                Op::IdxPick(x) if matches!(x.keys, IdxKeys::Entries(_)) => Some(PickLayer::of(l, x, 0)),
                _ => None,
            })
        })
        .collect()
}

/// The reference's indexed blocks (`ref_indexed_blocks`, by place) whose picks an executor's row histories hold (`pick_layers`): a latent attention's own
/// indexer and a compressed attention's, in order.
fn ref_held_picks(m: &crate::runtime::reference::model::RefModel) -> Vec<usize> {
    use crate::runtime::kinds::{Body, Mixer};
    let indexed = ref_indexed_blocks(m);
    (0..indexed.len()).filter(|&k| matches!(m.layers[indexed[k].0].block.body, Body::Mixer(Mixer::Mla(_) | Mixer::Compressed(_)))).collect()
}

/// What `held_to_ref` found: the rows against the reference's (`compare_rows`: every row of every sequence, in order), the worst row (sequence, row), the
/// token passes the reference ran, and what fails.
pub(crate) struct RefHeld {
    pub v: Verdict,
    pub worst: (usize, usize),
    pub passes: usize,
    pub fails: Vec<String>,
}

/// Each sequence `served` held to the reference `m`, row by row, within `bound`: the reference runs the sequence's prompt and the tokens the engine chose, a
/// token at a time from a fresh state (`ref_pass`), and its rows from the prompt's last position on are compared with the engine's, all of them together
/// (`compare_rows`: `logitscheck`'s rule). Where `taking` the reference takes the engine's choices (each row's history): its routers' experts (`moe`: the
/// engine's layers of the description's blocks of experts, in order) and its indexers' picks (`picks`: the engine's layers whose indexers keep them,
/// `pick_layers`, in the order of the reference's blocks of those kinds, `ref_held_picks`). A position whose choice was not seen fails. So does each
/// router's choice apart from the reference's own whose margin by the reference's router on the engine's own input row is `kindcheck::NEAR` or more
/// (`held_on_choices`' rule), and each indexer's pick apart from the reference's own where the reference's choice is better by `NEAR` or more on the
/// engine's own scores of the pools (the indexer on the engine's own input, the scores the row's history holds: `ffn::margin_between` on them): a pick that does
/// not follow its own scores is a fault and not a tie, whatever the logits after it, which the reference taking it holds. How far apart the two are by the
/// reference's scores on its own input is printed, as information (`mla::Picked::margin_between`): that input carries the earlier layers' roundings. An
/// indexer whose picks the histories do not hold (one that picks a list a head, Ibis's) makes its own picks, and a line says so. A line a sequence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn held_to_ref(
    m: &mut crate::runtime::reference::model::RefModel,
    served: &[Served],
    moe: &[usize],
    picks: &[PickLayer],
    taking: bool,
    bound: &Bound,
    floors: Option<&[Vec<Option<f64>>]>,
) -> Result<RefHeld> {
    use crate::dynamic::kindcheck::NEAR;
    use crate::dynamic::{ChoiceFrom, ChoiceKind};
    use crate::runtime::kinds::{Body, Ffn};
    use crate::runtime::reference::ffn::{margin_between, route_of};
    let blocks = ref_moe_blocks(m);
    if taking && blocks.len() != moe.len() {
        return err(format!("{} blocks of experts in the description, {} layers of the executor's with experts", blocks.len(), moe.len()));
    }
    // (the reference's indexed blocks, and those of them whose picks the histories hold: the engine's layers `picks`, in order)
    let (indexed, held) = (ref_indexed_blocks(m), ref_held_picks(m));
    if taking && held.len() != picks.len() {
        return err(format!(
            "{} blocks with an indexer of their own in the description, {} layers of the executor's that keep their picks",
            held.len(),
            picks.len()
        ));
    }
    let (mut want, mut at): (Vec<Row>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
    let (mut passes, mut unseen, mut apart_n, mut far) = (0usize, 0usize, 0usize, Vec::new());
    let (mut picks_unseen, mut picks_apart, mut picks_near, mut picks_far) = (0usize, 0usize, 0usize, Vec::new());
    for (i, sv) in served.iter().enumerate() {
        let fed: Vec<u32> = sv.prompt.iter().chain(&sv.tokens[..sv.tokens.len().saturating_sub(1)]).copied().collect();
        // (the engine's choices, each block's at each position fed: the history of the sequence's last row)
        let hist = sv.rows.last().and_then(|r| r.1.clone()).unwrap_or_default();
        let found = |pos: usize, layer: usize, kind: ChoiceKind| hist.get(pos).and_then(|cs| cs.iter().find(|c| c.layer == layer && c.kind == kind).cloned());
        let chosen = |pos: usize, layer: usize| found(pos, layer, ChoiceKind::Route);
        let take: Option<Choices> = taking.then(|| {
            moe.iter()
                .map(|&l| {
                    (0..fed.len())
                        .map(|pos| match chosen(pos, l) {
                            Some(c) => c.chosen.iter().map(|&x| x as usize).collect(),
                            None => {
                                unseen += 1;
                                Vec::new()
                            }
                        })
                        .collect()
                })
                .collect()
        });
        // (the engine's picks, each held indexer's at each position fed, as the entries its query read (None: not seen); an indexer whose picks are not
        // held, none: the reference's own)
        let engine_picks: Vec<Vec<Option<Vec<usize>>>> = if taking {
            held.iter()
                .zip(picks)
                .map(|(_, pl)| (0..fed.len()).map(|pos| found(pos, pl.layer, ChoiceKind::Pick).map(|c| pl.entries(pos, &c.chosen))).collect())
                .collect()
        } else {
            Vec::new()
        };
        picks_unseen += engine_picks.iter().flatten().filter(|e| e.is_none()).count();
        let given: Option<Vec<Vec<Vec<usize>>>> = taking.then(|| {
            (0..indexed.len())
                .map(|k| match held.iter().position(|&h| h == k) {
                    Some(j) => engine_picks[j].iter().map(|e| e.clone().unwrap_or_default()).collect(),
                    None => Vec::new(),
                })
                .collect()
        });
        let run = ref_pass(m, &fed, sv.prompt.len().saturating_sub(1), take.as_deref(), given.as_deref())?;
        passes += fed.len();
        // (each choice apart from the reference's own: the reference's router on the engine's own input row there; a position not seen is counted above)
        for d in take.as_ref().map(|t| apart(&run, t)).unwrap_or_default().into_iter().filter(|d| !d.engine.is_empty()) {
            apart_n += 1;
            let (b, engine) = (blocks[d.layer], take.as_ref().map(|t| t[d.layer][d.token].clone()).unwrap_or_default());
            let Body::Ffn(Ffn::Moe(kind)) = &m.layers[b].block.body else { return err(format!("block {b} is not a mixture of experts")) };
            let margin = match chosen(d.token, moe[d.layer]).map(|c| c.from.clone()) {
                Some(ChoiceFrom::Router(x)) => {
                    let x: Vec<f32> = x.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                    // (the owner's router: `RefModel::experts_owner`)
                    let owner = m.experts_owner(b).ok_or_else(|| Error(format!("block {b}: no layer owns its experts")))?;
                    let r = route_of(kind, &m.layers[owner].p, &x, fed[d.token], None)?;
                    margin_between(&r.rank, &r.own, &engine)
                }
                _ => f32::NAN,
            };
            if margin.is_nan() || margin >= NEAR {
                far.push(format!(
                    "sequence {i}, position {}, block of experts {}: the engine took {:?} where the reference takes {:?}, margin {margin:.2e} on the engine's input: a router that differs",
                    d.token, d.layer, d.engine, d.reference
                ));
            }
        }
        // (each pick apart from the reference's own (the reference's after the engine's earlier choices): how far the reference's choice is above the engine's by
        // the engine's own scores the row's history holds (the indexer on the engine's own input: a pick that does not follow them is a fault, as a router's
        // choice is that the reference's router does not take on the engine's input), and by the reference's scores of the pools on its own input (information:
        // that input carries the earlier layers' roundings, which move a pool's score past `NEAR` of the largest; GLM-5.3's random model 5e-2, an L4, 2026-12-10))
        for (j, (&k, pl)) in held.iter().zip(picks).enumerate() {
            let Some(engine) = engine_picks.get(j) else { break };
            for (pos, r) in run.picked.get(k).map_or(&[][..], Vec::as_slice).iter().enumerate() {
                let Some(Some(e)) = engine.get(pos) else { continue };
                if r.own == *e {
                    continue;
                }
                picks_apart += 1;
                let theirs = match found(pos, pl.layer, ChoiceKind::Pick).map(|c| c.from.clone()) {
                    Some(ChoiceFrom::Scores(s)) => {
                        let (mine, other) = (pl.pools(pos, e), pl.pools(pos, &r.own));
                        if mine.iter().chain(&other).all(|&q| q < s.len()) {
                            margin_between(&s, &other, &mine)
                        } else {
                            f32::NAN
                        }
                    }
                    _ => f32::NAN,
                };
                let ours = r.margin_between(e);
                picks_near += (ours.abs() < NEAR) as usize;
                if theirs.is_nan() || theirs >= NEAR {
                    let only = |a: &[usize], b: &[usize]| pl.pools(pos, &a.iter().copied().filter(|x| !b.contains(x)).collect::<Vec<usize>>());
                    picks_far.push(format!(
                        "sequence {i}, position {pos}, indexer {j} (layer {}): the engine took pools {:?} where the reference takes {:?}, the reference's {theirs:.2e} above the engine's by the engine's own scores ({ours:.2e} by the reference's on its own input, information): an indexer that differs",
                        pl.layer,
                        only(e, &r.own),
                        only(&r.own, e)
                    ));
                }
            }
        }
        if run.rows.len() != sv.rows.len() {
            return err(format!("sequence {i}: {} rows of the reference, {} of the engine", run.rows.len(), sv.rows.len()));
        }
        for (j, r) in run.rows.iter().enumerate() {
            want.push(Row::from_logits(r)?);
            at.push((i, j));
        }
    }
    let mut fails = Vec::new();
    if taking {
        println!(
            "on the engine's own choices: {apart_n} of them apart from the reference's own, {} with a router that differs on the engine's own input; {unseen} not seen",
            far.len()
        );
        far.iter().take(8).for_each(|f| println!("  {f}"));
        if !far.is_empty() {
            fails.push(format!("{} choices apart are not near ties on the engine's own input", far.len()));
        }
        if unseen > 0 {
            fails.push(format!(
                "the engine's choices at {unseen} positions of blocks of experts were not seen: those rows are not held on the run's own choices"
            ));
        }
        if !held.is_empty() {
            println!(
                "on the engine's own picks: {picks_apart} of them apart from the reference's own, {} the reference's choice better by {NEAR:e} or more on the engine's own scores; {picks_unseen} not seen ({picks_near} within {NEAR:e} by the reference's scores on its own input, information)",
                picks_far.len()
            );
            picks_far.iter().take(8).for_each(|f| println!("  {f}"));
            if !picks_far.is_empty() {
                fails.push(format!("{} picks apart do not follow the engine's own scores", picks_far.len()));
            }
            if picks_unseen > 0 {
                fails.push(format!(
                    "the engine's picks at {picks_unseen} positions of indexers were not seen: those rows are not held on the run's own choices"
                ));
            }
        }
    }
    if indexed.len() > held.len() || (!taking && !indexed.is_empty()) {
        println!("the description has indexers whose picks the engine's histories do not hold (or the reference runs on its own choices): the reference makes their picks itself, so a pick taken the other way at a near tie is not told apart from a fault");
    }
    let mut h = judge_ref_rows(served, &want, &at, bound, floors);
    fails.append(&mut h.fails);
    Ok(RefHeld { passes, fails, ..h })
}

/// The rows `served` (each sequence's, in order) held to the reference's `want` (a row each, at `at`: sequence and row) within `bound` by `logitscheck`'s rule
/// (`compare_rows`), a line a sequence (its rows' KL, its best tokens, its near ties, and its floor where `floors` has one), the worst row and what fails (the
/// bound's notes, then the first six rows past it, in the sequence's words). In place (`held_to_ref`) or from a recorded file (`usercheck --ref-from`), the
/// same lines.
fn judge_ref_rows(served: &[Served], want: &[Row], at: &[(usize, usize)], bound: &Bound, floors: Option<&[Vec<Option<f64>>]>) -> RefHeld {
    let got: Vec<Vec<f32>> = at.iter().map(|&(i, j)| served[i].rows[j].0.clone()).collect();
    let v = compare_rows(want, bound, &got);
    // (each sequence's line: its rows' KL and best tokens, and the near ties where the best tokens differ, named)
    let kls: Vec<f64> = want.iter().zip(&got).map(|(w, g)| kl_of(w, g)).collect();
    let best = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).map_or(0, |x| x.0 as u32);
    let clear = |n: usize| want[n].logits.len() > 1 && want[n].logits[0] - want[n].logits[1] > CLEAR_LEAD;
    for (i, sv) in served.iter().enumerate() {
        let ix: Vec<usize> = (0..at.len()).filter(|&n| at[n].0 == i).collect();
        let (mean, max) = (ix.iter().map(|&n| kls[n]).sum::<f64>() / ix.len().max(1) as f64, ix.iter().map(|&n| kls[n]).fold(0f64, f64::max));
        let (leads, same) = (ix.iter().filter(|&&n| clear(n)).count(), ix.iter().filter(|&&n| clear(n) && best(&got[n]) == want[n].ids[0]).count());
        let ties: Vec<String> = ix
            .iter()
            .filter(|&&n| !clear(n) && best(&got[n]) != want[n].ids[0])
            .map(|&n| {
                format!(
                    "row {} (lead {:.2e}: the engine's best token {}, the reference's {})",
                    at[n].1,
                    want[n].logits[0] - want[n].logits[1],
                    best(&got[n]),
                    want[n].ids[0]
                )
            })
            .collect();
        // (the draw's floor beside it, where --floor measured one: the rows' largest KL against the same prompt served alone)
        let floor = floors.map(|f| {
            let k: Vec<f64> = f[i].iter().flatten().copied().collect();
            format!("; floor max {:.2e} ({} rows)", k.iter().copied().fold(0f64, f64::max), k.len())
        });
        println!(
            "  sequence {i:2}: {} prompt tokens, {} rows: KL mean {mean:.2e} max {max:.2e}{}, the best token {same}/{leads} where the lead clears {CLEAR_LEAD}{}",
            sv.prompt.len(),
            ix.len(),
            floor.unwrap_or_default(),
            if ties.is_empty() { String::new() } else { format!("; near ties, not counted: {}", ties.join(", ")) }
        );
    }
    let mut fails = Vec::new();
    if !v.ok {
        // (the bound's own notes first, then each row's in the sequence's words: the first six)
        let (rows, other): (Vec<&String>, Vec<&String>) = v.notes.iter().partition(|n| n.starts_with("row "));
        let named = |n: &String| match n.split_once(": ").and_then(|(r, rest)| Some((r.strip_prefix("row ")?.parse::<usize>().ok()?, rest))) {
            Some((k, rest)) => format!("sequence {}, row {}: {rest}", at[k].0, at[k].1),
            None => n.clone(),
        };
        fails.extend(other.into_iter().chain(rows.iter().rev().take(6).copied()).map(named));
    }
    let worst = (0..kls.len()).max_by(|&a, &b| kls[a].total_cmp(&kls[b])).map_or((0, 0), |n| at[n]);
    RefHeld { v, worst, passes: 0, fails }
}

/// Whether two histories of a row hold the same choices: each position's, each layer's and kind's experts or picks as a set (what they were chosen from, the
/// router's input row or the pools' scores, may differ in its last bits between two runs that choose alike).
fn same_choices(a: &Option<Hist>, b: &Option<Hist>) -> bool {
    let key = |h: &[crate::dynamic::RowRoute]| -> Vec<(usize, bool, Vec<i64>)> {
        let mut v: Vec<(usize, bool, Vec<i64>)> = h
            .iter()
            .map(|c| {
                let mut x = c.chosen.clone();
                x.sort_unstable();
                (c.layer, c.kind == crate::dynamic::ChoiceKind::Pick, x)
            })
            .collect();
        v.sort();
        v
    };
    match (a, b) {
        (Some(x), Some(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| key(p) == key(q)),
        (x, y) => x.is_none() && y.is_none(),
    }
}

/// The draw's own floor (`usercheck --ref --floor`): each sequence served at once (`at_once`) against the same prompt served again alone (`alone`: a row a
/// step, every product and attention at other row counts, so its sums in another order, the same arithmetic): the GPU against itself. A sequence's rows are
/// compared while the two runs' inputs are the same (its rows up to the one where their tokens first differ, that one too: `replies_beside`) and, where the
/// routers' choices were traced, while their histories are the same (a choice apart moves a row by more than arithmetic: not judged). The rows judged are held
/// by the verdict's own rule (`compare_rows`: the same KL, the alone row as the one wanted) within a tenth of `bound`, the best token's share too, and at least
/// half the rows must be judged. A run whose every row is the same bits measured nothing, and says so. Whether it holds, and each row's KL against itself
/// (None: not judged).
pub(crate) fn draw_floor(alone: &[Served], at_once: &[Served], bound: &Bound) -> Result<(bool, Vec<Vec<Option<f64>>>)> {
    let Bound::Kl { mean, max, top1 } = *bound else { return err("a floor of a KL bound") };
    let tenth = Bound::Kl { mean: mean / 10.0, max: max / 10.0, top1 };
    let mut kl: Vec<Vec<Option<f64>>> = at_once.iter().map(|s| vec![None; s.rows.len()]).collect();
    let (mut want, mut got, mut at, mut moved, mut parted, mut apart) = (Vec::new(), Vec::new(), Vec::new(), 0usize, 0usize, 0usize);
    for (i, (a, b)) in alone.iter().zip(at_once).enumerate() {
        for (j, (ra, rb)) in a.rows.iter().zip(&b.rows).enumerate() {
            if !same_choices(&ra.1, &rb.1) {
                apart += a.rows.len().min(b.rows.len()) - j;
                break;
            }
            moved += ra.0.iter().zip(&rb.0).any(|(x, y)| x.to_bits() != y.to_bits()) as usize;
            let w = Row::from_logits(&ra.0)?;
            kl[i][j] = Some(kl_of(&w, &rb.0));
            (want.push(w), got.push(rb.0.clone()), at.push((i, j)));
            if a.tokens.get(j) != b.tokens.get(j) {
                parted += 1;
                break;
            }
        }
    }
    let rows: usize = at_once.iter().map(|s| s.rows.len()).sum();
    let tag = format!(
        "the draw's floor (each prompt served again alone, a row a step: the GPU against itself, its sums in another order): {} of {rows} rows judged ({parted} sequences part at a token apart, {apart} rows after a choice apart not judged)",
        want.len()
    );
    let half = 2 * want.len() >= rows;
    if want.is_empty() {
        println!("FAIL {tag}: no row judged");
        return Ok((false, kl));
    }
    if moved == 0 && half {
        println!("PASS {tag}: no bit moved, not measured");
        return Ok((true, kl));
    }
    let v = compare_rows(&want, &tenth, &got);
    let ok = v.ok && half;
    let worst = (0..want.len()).max_by(|&x, &y| kl_of(&want[x], &got[x]).total_cmp(&kl_of(&want[y], &got[y]))).map_or((0, 0), |n| at[n]);
    println!(
        "{} {tag}: KL mean {:.3e} max {:.3e} (sequence {}, row {}), the best token {}/{} where the lead clears {CLEAR_LEAD}, {moved} rows not the same bits [a tenth of the bound: {}]",
        if ok { "PASS" } else { "FAIL" },
        v.mean_kl,
        v.max_kl,
        worst.0,
        worst.1,
        v.top1.0,
        v.top1.1,
        bound_words(&tenth)
    );
    if !half {
        println!("  (fewer than half the rows judged: a draw whose rows mostly part at a choice, a router's or an indexer's near tie taken the other way, judges nothing)");
    } else if !ok {
        println!("  (a draw past a tenth of the bound against itself in another order judges no path that is not the GPU's bit for bit: its draw is to be fixed, not the bound)");
    }
    Ok((ok, kl))
}

/// A row's `k` largest logits, largest first, equal ones by the smaller token: the GPU's top-k (kern/mod.rs `topk_rows`) as the CPU makes it.
pub fn host_top(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

/// `ModelStep::top` against the CPU's `host_top` of `ModelStep::logits`: after each prompt's last chunk (its slot's alone, row 0) and after one decode step of
/// every sequence (each row); empty slots taken and given back. The rows looked at, and those whose candidates differ.
fn cands_check(step: &mut dyn crate::sched::ModelStep, prompts: &[Vec<u32>]) -> Result<(usize, usize)> {
    let k = step.slots().unwrap_or(1).min(prompts.len());
    let (mut rows, mut bad) = (0, 0);
    // (none where the top-k kernel does not take the vocabulary, or GLYD_ENGINE_HOST_SAMPLING=1 asks for the row on the host)
    let host = crate::tune!("GLYD_ENGINE_HOST_SAMPLING").is_some();
    let mut check = |step: &mut dyn crate::sched::ModelStep, row: usize, what: &str| -> Result<()> {
        let logits = step.logits(row)?;
        let takes = !host && logits.len().is_multiple_of(8) && logits.len() >= crate::kern::TOPK;
        let want = takes.then(|| host_top(&logits, crate::kern::TOPK));
        let got = step.top(row);
        rows += 1;
        if got != want {
            bad += 1;
            let head = |c: Option<Vec<(u32, f32)>>| c.map(|c| c[..4.min(c.len())].to_vec());
            println!("FAIL candidates {what}: {:?} against {:?}", head(got), head(want));
        }
        Ok(())
    };
    let mut next = Vec::new();
    // (a sequence's room grown before each of its passes, as the scheduler grows it (`Sched::ensure_pages`): a sliding group holds the blocks the next pass reads and
    // writes, and a pass's rows are never written past the blocks their sequence holds. Where the step has no room for a pass (the 12-bit pages' raw slabs all taken,
    // where the scheduler pauses the newest sequence), that sequence is given up and the check takes no more: it runs on the sequences before it)
    'prompts: for (j, p) in prompts.iter().take(k).enumerate() {
        if !step.grow(j as i32, p.len() + 2)? {
            break;
        }
        // (in the step's chunks, as the scheduler runs a prompt: a pass holds `chunk` tokens at most)
        let (mut s, chunk) = (None, step.chunk().max(1));
        for (i, c) in p.chunks(chunk).enumerate() {
            if !step.grow(j as i32, i * chunk + c.len())? {
                step.release(&[j as i32])?;
                break 'prompts;
            }
            s = step.prefill(&[j as i32], i * chunk, c, (i + 1) * chunk >= p.len())?;
        }
        let s = s.ok_or_else(|| Error("a prompt's last chunk gave no sample".into()))?;
        check(step, 0, &format!("after prompt {j}"))?;
        next.push(s.token);
    }
    // (a decode row for each sequence whose room grows for it, likewise)
    let mut ready = Vec::new();
    for j in 0..next.len() {
        if step.grow(j as i32, prompts[j].len() + 1)? {
            ready.push(j);
        }
    }
    let pages: Vec<[i32; 1]> = ready.iter().map(|&j| [j as i32]).collect();
    let decode: Vec<crate::sched::Row> = ready.iter().zip(&pages).map(|(&j, page)| crate::sched::Row::new(next[j], prompts[j].len(), page)).collect();
    if !decode.is_empty() {
        step.decode(&decode)?;
        for r in 0..decode.len() {
            check(step, r, &format!("decode row {r} of {}", decode.len()))?;
        }
    }
    step.release(&(0..next.len() as i32).collect::<Vec<_>>())?;
    Ok((rows, bad))
}
