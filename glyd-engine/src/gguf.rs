//! GGUF files, read in place: the header, the key-value metadata, the tensor table and the data (memory-mapped), and what the engine's loaders need of them, so that a model given as a `.gguf` file
//! (or a Hub repo that holds one) runs where its types are ones the engine has.
//!
//! The parser (`Gguf::parse`) works on bytes, checks every count and offset it takes from them against the bytes there are (so a corrupt or hostile file is an error, never a panic or a huge
//! allocation), and keeps a tensor of a type it does not know (its size unknown) so that a file with one is still listed. `File::open` maps a file and parses it.
//!
//! What a GGUF Qwen3 becomes is a Hugging Face directory in the cache (`$GLYD_CACHE/gguf/<name>-<key>/`: config.json from the metadata, the tokenizer and chat template from the vocabulary, merges
//! and template there, generation_config.json, and model.safetensors holding the tensors under their Hugging Face names), which the engine then packs as it packs any checkpoint. Nothing is
//! converted silently: BF16 tensors are copied as they are; F32 and F16 ones become bf16 only where every value is exactly a bf16 value (llama.cpp keeps a BF16 model's norms in F32: those are).
//!
//! A quantized file (Q4_K_M, Q8_0 ...: tensors of the types `gguf_quant` decodes, each tensor by its own type) is read the same way: every quantized tensor is decoded to the values llama.cpp
//! computes from it and stored as bf16, rounded to the nearest (a matrix the file keeps in F16 or F32 too). The weights are then the file's quantized ones, as lossy as the file is, held at
//! 16 bits: said when the file is read, kept in the directory's `gguf-source.json` (`quantized_of`) and repeated wherever a command would call the weights the release's. A type not decoded (the
//! ternary types, NVFP4, one this does not know) is refused, naming the types the file holds.

use crate::args::Args;
use crate::ffi::{err, Error, Result};
use crate::gguf_arch::{self, Out, Values};
use crate::gguf_quant;
use crate::gguf_served::{self, WEIGHTS};
use crate::hub::{self, Hub};
use crate::mapped::Mapping;
use crate::ui::{Done, Refusal, Ui};
use glyd_gpu::json::{self, Value as J};
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The file's first bytes.
pub const MAGIC: &[u8; 4] = b"GGUF";

/// Metadata arrays are not read past this many elements (a vocabulary is about 10^5).
const MAX_ARRAY: u64 = 1 << 26;
/// Dimensions a tensor may have (ggml's limit is 4).
const MAX_DIMS: u32 = 8;

/// ggml's tensor types: id, name, elements in a block, bytes in a block. (31 to 33 were the online-repacked Q4_0 types, since removed from ggml.)
const TYPES: &[(u32, &str, u64, u64)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
];

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const BF16: u32 = 30;

/// The name of ggml type `t`, its elements a block and its bytes a block; None for a type this does not know.
pub fn type_info(t: u32) -> Option<(&'static str, u64, u64)> {
    TYPES.iter().find(|x| x.0 == t).map(|&(_, n, b, s)| (n, b, s))
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U(u) => Some(u),
            Value::I(i) => u64::try_from(i).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F(f) => Some(f),
            Value::U(u) => Some(u as f64),
            Value::I(i) => Some(i as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// A tensor of the file's table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// ggml's `ne`: the elements along each dimension, the fastest-varying (a matrix's columns, its inputs) first.
    pub dims: Vec<u64>,
    /// The ggml type's id (`type_info`).
    pub ty: u32,
    /// Where its bytes start, from the start of the data (a multiple of the alignment).
    pub offset: u64,
    /// What its bytes take, where the type is known.
    pub bytes: Option<u64>,
    /// The part of a split file it is in (0: the file itself).
    pub part: usize,
}

impl Tensor {
    /// The shape as row-major (and Hugging Face) lists it: the slowest-varying dimension first.
    pub fn shape(&self) -> Vec<u64> {
        self.dims.iter().rev().copied().collect()
    }
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
    /// The type's name, or `type N` for one this does not know.
    pub fn type_name(&self) -> String {
        type_info(self.ty).map_or_else(|| format!("type {}", self.ty), |t| t.0.to_string())
    }
}

/// A GGUF file's header: its metadata and its tensor table.
#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub meta: Vec<(String, Value)>,
    pub tensors: Vec<Tensor>,
    /// `general.alignment`, else 32.
    pub alignment: u64,
    /// Where the data starts in the file.
    pub data_offset: u64,
    pub file_len: u64,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn left(&self) -> u64 {
        (self.b.len() - self.p) as u64
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| Error("the file ends inside its header".into()))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        let n = usize::try_from(n).ok().filter(|&n| n as u64 <= self.left()).ok_or_else(|| Error(format!("a string of {n} bytes, past the file's header")))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    /// A value of metadata type `ty`; `depth` the arrays it is inside.
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U(u8::from_le_bytes(self.arr()?) as u64),
            1 => Value::I(i8::from_le_bytes(self.arr()?) as i64),
            2 => Value::U(u16::from_le_bytes(self.arr()?) as u64),
            3 => Value::I(i16::from_le_bytes(self.arr()?) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(i32::from_le_bytes(self.arr()?) as i64),
            6 => Value::F(f32::from_le_bytes(self.arr()?) as f64),
            7 => match self.take(1)?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return err(format!("a boolean of {b}")),
            },
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= 4 {
                    return err("arrays nested past 4 deep");
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // (every element takes at least this: a string its length, an array its header)
                let least: u64 = match et {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4 | 5 | 6 => 4,
                    10 | 11 | 12 | 8 => 8,
                    9 => 12,
                    t => return err(format!("an array of metadata type {t}")),
                };
                if n > MAX_ARRAY || n > self.left() / least {
                    return err(format!("an array of {n} elements, past the file's header"));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(i64::from_le_bytes(self.arr()?)),
            12 => Value::F(f64::from_le_bytes(self.arr()?)),
            t => return err(format!("metadata of type {t}")),
        })
    }
}

fn align_up(x: u64, a: u64) -> Option<u64> {
    x.checked_add(a - 1).map(|y| y / a * a)
}

impl Gguf {
    /// The header of `bytes`, a whole file.
    pub fn parse(bytes: &[u8]) -> Result<Gguf> {
        Gguf::parse_header(bytes, bytes.len() as u64)
    }

    /// The header read from `bytes`, the start of a file of `file_len` bytes (the tensors are checked against that length: a header fetched alone gives the model's sizes, `bytes` need hold
    /// no more than the header and the padding up to the data).
    pub fn parse_header(bytes: &[u8], file_len: u64) -> Result<Gguf> {
        let mut r = Rd { b: bytes, p: 0 };
        if r.take(4).ok() != Some(&MAGIC[..]) {
            return err("not a GGUF file");
        }
        let version = r.u32()?;
        if version == 1 {
            return err("GGUF version 1 (the file is older than any llama.cpp has read for a year)");
        }
        if version.swap_bytes() == 3 || version.swap_bytes() == 2 {
            return err("a big-endian GGUF file");
        }
        if !matches!(version, 2 | 3) {
            return err(format!("GGUF version {version}: this reads 2 and 3"));
        }
        let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
        // (a key-value pair takes at least 12 bytes, a tensor's entry 24)
        if n_kv > r.left() / 12 || n_tensors > r.left() / 24 {
            return err(format!("{n_tensors} tensors and {n_kv} metadata entries, more than the header's bytes hold"));
        }
        let mut meta: Vec<(String, Value)> = Vec::with_capacity(n_kv as usize);
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let v = r.value(ty, 0).map_err(|e| Error(format!("{key}: {e}")))?;
            meta.push((key, v));
        }
        let alignment = match meta.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => v.as_u64().filter(|a| a.is_power_of_two() && *a <= 1 << 20).ok_or_else(|| Error("general.alignment: not a power of two".into()))?,
            None => 32,
        };
        let mut tensors: Vec<Tensor> = Vec::with_capacity(n_tensors as usize);
        let mut seen = std::collections::HashSet::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()?;
            if nd == 0 || nd > MAX_DIMS {
                return err(format!("{name}: {nd} dimensions"));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let (ty, offset) = (r.u32()?, r.u64()?);
            // (a dimension of 0 would make the product 0 whatever the others say, and leave them unbounded: llama.cpp reads no such tensor either)
            if dims.contains(&0) {
                return err(format!("{name}: a dimension of 0 ({dims:?})"));
            }
            let elements = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| Error(format!("{name}: more elements than 2^64")))?;
            let bytes = match type_info(ty) {
                Some((tn, block, size)) => {
                    if dims[0] % block != 0 {
                        return err(format!("{name}: {} elements in a row, not a multiple of {tn}'s block of {block}", dims[0]));
                    }
                    Some((elements / block).checked_mul(size).ok_or_else(|| Error(format!("{name}: more bytes than 2^64")))?)
                }
                None => None,
            };
            if !seen.insert(name.clone()) {
                return err(format!("{name}: twice in the tensor table"));
            }
            if offset % alignment != 0 {
                return err(format!("{name}: its data at {offset}, not a multiple of the alignment {alignment}"));
            }
            tensors.push(Tensor { name, dims, ty, offset, bytes, part: 0 });
        }
        // (a part of a split that holds the metadata alone ends where its header does, with no padding to the alignment)
        let data_offset = match align_up(r.p as u64, alignment) {
            Some(d) if d <= file_len => d,
            _ if tensors.is_empty() && r.p as u64 <= file_len => r.p as u64,
            _ => return err("the file ends before its data"),
        };
        let data = file_len - data_offset;
        // (each tensor within the data, and all of them together no more than it: llama.cpp lays them one after another; a tensor of a type this does
        // not know has no size, and is held to the elements its data could hold at a bit each)
        let mut total: u64 = 0;
        for t in &tensors {
            match t.bytes {
                Some(b) => {
                    if t.offset.checked_add(b).is_none_or(|e| e > data) {
                        return err(format!("{}: {b} bytes at {}, past the file's {data} bytes of data", t.name, t.offset));
                    }
                    total = total.saturating_add(b);
                    if total > data {
                        return err(format!("{}: the tensors' data together past the file's {data} bytes of data", t.name));
                    }
                }
                None if t.elements() > data.saturating_mul(8) => {
                    return err(format!("{}: {} elements, more than the file's {data} bytes of data hold", t.name, t.elements()));
                }
                None => {}
            }
        }
        Ok(Gguf { version, meta, tensors, alignment, data_offset, file_len })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }
    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }
    pub fn f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The tensors' types and how many of each, in the order they first appear.
    pub fn types(&self) -> Vec<(String, usize)> {
        let mut v: Vec<(String, usize)> = Vec::new();
        for t in &self.tensors {
            let n = t.type_name();
            match v.iter_mut().find(|(k, _)| *k == n) {
                Some(e) => e.1 += 1,
                None => v.push((n, 1)),
            }
        }
        v
    }

    /// What the metadata says the model is.
    pub fn description(&self) -> Result<Description> {
        let arch = self.str("general.architecture").ok_or_else(|| Error("no general.architecture".into()))?.to_string();
        let k = |s: &str| self.u64(&format!("{arch}.{s}"));
        let tokens = self.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len() as u64);
        let embedding = self.tensor("token_embd.weight").and_then(|t| t.dims.get(1).copied());
        let hidden = k("embedding_length");
        let heads = k("attention.head_count");
        // (head_count_kv is a list in models whose layers differ: not read as one number)
        let kv_heads = k("attention.head_count_kv");
        Ok(Description {
            name: self.str("general.name").map(str::to_string),
            context: k("context_length"),
            layers: k("block_count"),
            ffn: k("feed_forward_length"),
            head_dim: k("attention.key_length").or_else(|| hidden?.checked_div(heads?)),
            eps: self.f64(&format!("{arch}.attention.layer_norm_rms_epsilon")),
            rope_theta: self.f64(&format!("{arch}.rope.freq_base")),
            rope_scaling: self.str(&format!("{arch}.rope.scaling.type")).filter(|s| *s != "none").map(str::to_string),
            experts: k("expert_count"),
            vocab: tokens,
            tokenizer: self.str("tokenizer.ggml.model").map(str::to_string),
            tokenizer_pre: self.str("tokenizer.ggml.pre").map(str::to_string),
            chat_template: self.str("tokenizer.chat_template").is_some(),
            file_type: self.u64("general.file_type"),
            hidden: hidden.or(embedding),
            heads,
            kv_heads,
            arch,
        })
    }
}

/// The model the metadata describes, in the fields the engine's configs have. A field the file does not give is None.
#[derive(Clone, Debug, PartialEq)]
pub struct Description {
    /// `general.architecture` ("qwen3", "llama", "gemma3" ...).
    pub arch: String,
    pub name: Option<String>,
    pub context: Option<u64>,
    pub hidden: Option<u64>,
    pub layers: Option<u64>,
    pub heads: Option<u64>,
    pub kv_heads: Option<u64>,
    pub head_dim: Option<u64>,
    pub ffn: Option<u64>,
    pub eps: Option<f64>,
    pub rope_theta: Option<f64>,
    /// The rope scaling's kind, where the model has one.
    pub rope_scaling: Option<String>,
    pub experts: Option<u64>,
    /// The vocabulary's size where the file lists the tokens.
    pub vocab: Option<u64>,
    /// `tokenizer.ggml.model` ("gpt2" is byte-level BPE) and `tokenizer.ggml.pre` (the pre-tokenizer's name).
    pub tokenizer: Option<String>,
    pub tokenizer_pre: Option<String>,
    pub chat_template: bool,
    /// llama.cpp's file type (`general.file_type`: 32 is BF16, 1 F16, 7 Q8_0 ...).
    pub file_type: Option<u64>,
}

/// One file of a model, mapped.
struct Part {
    path: PathBuf,
    map: Mapping,
    data_offset: u64,
    file_len: u64,
}

impl Part {
    fn bytes(&self) -> &[u8] {
        // SAFETY: a read-only mapping of `len` bytes, alive as long as the part is.
        unsafe { std::slice::from_raw_parts(self.map.ptr as *const u8, self.map.len) }
    }
}

/// `NAME-00002-of-00005.gguf`: the part's name without its numbers, its number (from 1) and the parts there are.
pub fn split_of(name: &str) -> Option<(&str, u32, u32)> {
    let (head, of) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (prefix, n) = head.rsplit_once('-')?;
    let digits = |s: &str| (s.len() == 5 && s.bytes().all(|c| c.is_ascii_digit())).then(|| s.parse::<u32>().ok()).flatten();
    let (n, m) = (digits(n)?, digits(of)?);
    (n >= 1 && n <= m).then_some((prefix, n, m))
}

/// The name of part `n` of `m` of the split `prefix`.
pub fn split_name(prefix: &str, n: u32, m: u32) -> String {
    format!("{prefix}-{n:05}-of-{m:05}.gguf")
}

/// The headers of a model's files (`label` names each in an error), in the order of its parts, as one: the first file's metadata and the tensors of all, each saying which file it is in. A split's
/// parts must say they are its parts (llama.cpp writes `split.no`, from 0, and `split.count` in each part's metadata, and the model's tensors' number in the first's).
pub fn merge(headers: Vec<(String, Gguf)>) -> Result<Gguf> {
    let n = headers.len();
    let mut merged: Option<Gguf> = None;
    for (i, (label, g)) in headers.into_iter().enumerate() {
        if n > 1 {
            if let Some(c) = g.u64("split.count").filter(|&c| c != n as u64) {
                return err(format!("{label}: split.count is {c}, and its name says {n} parts"));
            }
            if let Some(no) = g.u64("split.no").filter(|&no| no != i as u64) {
                return err(format!("{label}: it is part {} of the split by its metadata (split.no {no}), and part {} by its name", no + 1, i + 1));
            }
        }
        match merged.as_mut() {
            None => merged = Some(g),
            Some(m) => {
                for mut t in g.tensors {
                    t.part = i;
                    if m.tensor(&t.name).is_some() {
                        return err(format!("{label}: {} is in two parts of the split", t.name));
                    }
                    m.tensors.push(t);
                }
            }
        }
    }
    let gguf = merged.ok_or_else(|| Error("no file".into()))?;
    if let Some(c) = gguf.u64("split.tensors.count").filter(|&c| c != gguf.tensors.len() as u64) {
        return err(format!("split.tensors.count is {c}, and the parts have {} tensors", gguf.tensors.len()));
    }
    Ok(gguf)
}

/// A model's file or files, mapped and parsed: `gguf` has the first file's metadata and the tensors of all the files (each says which file it is in), and the tensors' bytes are read in place.
pub struct File {
    /// The first file's path.
    pub path: PathBuf,
    pub gguf: Gguf,
    parts: Vec<Part>,
}

impl File {
    /// The model at `path`: a file, or any one file of a split (`NAME-00002-of-00005.gguf`), whose others are found beside it and must all be there.
    pub fn open(path: &Path) -> Result<File> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let dir = path.parent().unwrap_or(Path::new("."));
        let paths: Vec<PathBuf> = match split_of(&name) {
            Some((prefix, _, m)) => {
                let mut paths: Vec<PathBuf> = (1..=m).map(|n| dir.join(split_name(prefix, n, m))).collect();
                // (the last part under the name its repo keeps it by for every quantization)
                if let Some(last) = paths.last_mut().filter(|p| !p.is_file()) {
                    let names = ggufs_in(dir);
                    if let Some(x) = shared_part(&names.iter().map(String::as_str).collect::<Vec<_>>(), &split_name(prefix, 1, m)) {
                        *last = dir.join(x);
                    }
                }
                paths
            }
            None => vec![path.to_path_buf()],
        };
        let mut parts = Vec::new();
        let mut headers = Vec::new();
        for (i, p) in paths.iter().enumerate() {
            if !p.is_file() {
                return err(format!(
                    "{}: {}",
                    p.display(),
                    if paths.len() > 1 { format!("part {} of {} of a split GGUF is not there", i + 1, paths.len()) } else { "no such file".into() }
                ));
            }
            let map = Mapping::open(p)?;
            // SAFETY: as in `Part::bytes`.
            let bytes = unsafe { std::slice::from_raw_parts(map.ptr as *const u8, map.len) };
            let g = Gguf::parse(bytes).map_err(|e| Error(format!("{}: {e}", p.display())))?;
            parts.push(Part { path: p.clone(), map, data_offset: g.data_offset, file_len: g.file_len });
            headers.push((p.display().to_string(), g));
        }
        let gguf = merge(headers)?;
        Ok(File { path: paths[0].clone(), gguf, parts })
    }

    /// The files' headers (up to their data): what names the model's contents.
    fn header_bytes(&self) -> Vec<u8> {
        self.parts.iter().flat_map(|p| p.file_len.to_le_bytes().into_iter().chain(p.bytes()[..p.data_offset as usize].iter().copied())).collect()
    }

    /// The files' lengths added, and each file's length and modification time as text.
    pub(crate) fn stamp(&self) -> (u64, String) {
        let one = |p: &Part| {
            let t = std::fs::metadata(&p.path)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("{}:{t}", p.file_len)
        };
        (self.parts.iter().map(|p| p.file_len).sum(), self.parts.iter().map(one).collect::<Vec<_>>().join(","))
    }

    /// Its files.
    pub(crate) fn paths(&self) -> Vec<PathBuf> {
        self.parts.iter().map(|p| p.path.clone()).collect()
    }

    /// The file tensor `t` is in, and where its bytes begin there.
    pub(crate) fn place(&self, t: &Tensor) -> (&Path, u64) {
        let p = &self.parts[t.part];
        (&p.path, p.data_offset + t.offset)
    }

    /// Tensor `t`'s bytes, in the mapping; an error for a type whose size is not known.
    pub fn data(&self, t: &Tensor) -> Result<&[u8]> {
        let n = t.bytes.ok_or_else(|| Error(format!("{}: {}, a type this does not know", t.name, t.type_name())))?;
        let p = &self.parts[t.part];
        let start = (p.data_offset + t.offset) as usize;
        Ok(&p.bytes()[start..start + n as usize])
    }
}

// ---- a header on record -----------------------------------------------------------------------------------------------------------------------

/// The longest list and the longest text a recorded header holds whole; a longer one (a vocabulary, its merges and scores) is recorded by its length and
/// its digest alone. A list with a value for each layer is held whole: a row reads it.
const RECORD_LIST: usize = 128;
const RECORD_TEXT: usize = 24 << 10;

fn record_value(v: &Value) -> serde_json::Value {
    use serde_json::json;
    match v {
        Value::U(u) => json!({ "u": u }),
        Value::I(i) => json!({ "i": i }),
        Value::F(f) => json!({ "f": f }),
        Value::Bool(b) => json!(b),
        Value::Str(s) if s.len() <= RECORD_TEXT => json!(s),
        Value::Str(s) => json!({ "text": s.len(), "sha256": hex(&Sha256::digest(s.as_bytes())) }),
        Value::Array(a) if a.len() <= RECORD_LIST => json!({ "a": a.iter().map(record_value).collect::<Vec<_>>() }),
        Value::Array(a) => {
            let mut h = Sha256::new();
            for x in a {
                h.update(serde_json::to_string(&record_value(x)).unwrap_or_default());
                h.update(b"\n");
            }
            json!({ "list": a.len(), "sha256": hex(&h.finalize()) })
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn recorded_value(v: &serde_json::Value) -> Option<Option<Value>> {
    use serde_json::Value as V;
    Some(Some(match v {
        V::Bool(b) => Value::Bool(*b),
        V::String(s) => Value::Str(s.clone()),
        V::Object(o) => match o.iter().next()? {
            (k, x) if k == "u" => Value::U(x.as_u64()?),
            (k, x) if k == "i" => Value::I(x.as_i64()?),
            (k, x) if k == "f" => Value::F(x.as_f64()?),
            (k, x) if k == "a" => Value::Array(x.as_array()?.iter().map(|e| recorded_value(e).flatten()).collect::<Option<Vec<_>>>()?),
            // (a long list or text: on record by its length and digest, not here)
            (k, _) if k == "list" || k == "text" || k == "sha256" => return Some(None),
            _ => return None,
        },
        _ => return None,
    }))
}

impl Gguf {
    /// The header on record (tests/fixtures/gguf/NAME.json; `glyd-engine intake FILE.gguf --record DIR` writes it): every metadata key in the file's
    /// order with its value (a list of more than 64 values or a text of more than 24 KB by its length and its digest: a vocabulary is not a fixture),
    /// the tensor table (name, ggml's dimensions, type, offset), and the values of the tensors its row's config is read from (`gguf_arch::values_read`:
    /// a table of rotary frequencies, where `data` gives them). No weights. `file`: the name it is recorded under.
    pub fn record(&self, file: &str, data: gguf_arch::Data) -> serde_json::Value {
        // (the values a row's config is read from: a rotary's table of frequencies the converter makes, a number a pair)
        let values: serde_json::Map<String, serde_json::Value> = gguf_arch::row_for(self)
            .map(|row| gguf_arch::values_read(row))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|name| Some((name.to_string(), serde_json::json!(data(self.tensor(name)?)?))))
            .collect();
        serde_json::json!({
            "gguf": file, "version": self.version, "alignment": self.alignment, "data_offset": self.data_offset, "bytes": self.file_len,
            "meta": self.meta.iter().map(|(k, v)| serde_json::json!([k, record_value(v)])).collect::<Vec<_>>(),
            "tensors": self.tensors.iter().map(|t| serde_json::json!([t.name, t.dims, t.ty, t.offset])).collect::<Vec<_>>(),
            "values": values,
        })
    }

    /// The values a record holds of the tensor `name` (`record`'s `values`: the few a row's config is read from).
    pub fn recorded_values(v: &serde_json::Value, name: &str) -> Option<Vec<f32>> {
        v["values"][name].as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect()
    }

    /// The header a record holds (`record`), held as a file's is (`parse_header`'s checks of the table against the file's length); the lists and texts
    /// recorded by their digest are not in it.
    pub fn from_record(v: &serde_json::Value) -> Result<Gguf> {
        let bad = |what: &str| Error(format!("not a recorded GGUF header: {what}"));
        let n = |k: &str| v[k].as_u64().ok_or_else(|| bad(k));
        let mut meta = Vec::new();
        for e in v["meta"].as_array().ok_or_else(|| bad("meta"))? {
            let k = e[0].as_str().ok_or_else(|| bad("a key"))?;
            if let Some(x) = recorded_value(&e[1]).ok_or_else(|| bad(k))? {
                meta.push((k.to_string(), x));
            }
        }
        let (alignment, data_offset, file_len) = (n("alignment")?, n("data_offset")?, n("bytes")?);
        let data = file_len.checked_sub(data_offset).ok_or_else(|| bad("data_offset"))?;
        let mut tensors = Vec::new();
        for e in v["tensors"].as_array().ok_or_else(|| bad("tensors"))? {
            let name = e[0].as_str().ok_or_else(|| bad("a tensor's name"))?.to_string();
            let dims = e[1].as_array().and_then(|d| d.iter().map(serde_json::Value::as_u64).collect::<Option<Vec<u64>>>()).ok_or_else(|| bad(&name))?;
            let (ty, offset) = (e[2].as_u64().and_then(|t| u32::try_from(t).ok()).ok_or_else(|| bad(&name))?, e[3].as_u64().ok_or_else(|| bad(&name))?);
            if dims.is_empty() || dims.len() > MAX_DIMS as usize {
                return err(format!("{name}: {} dimensions", dims.len()));
            }
            // (a dimension of 0 would make the product 0 whatever the others say, and leave them unbounded: llama.cpp reads no such tensor either)
            if dims.contains(&0) {
                return err(format!("{name}: a dimension of 0 ({dims:?})"));
            }
            let elements = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| Error(format!("{name}: more elements than 2^64")))?;
            let bytes = type_info(ty).and_then(|(_, block, size)| (elements / block).checked_mul(size));
            if bytes.is_some_and(|b| offset.checked_add(b).is_none_or(|end| end > data)) {
                return err(format!("{name}: past the file's {data} bytes of data"));
            }
            tensors.push(Tensor { name, dims, ty, offset, bytes, part: 0 });
        }
        Ok(Gguf { version: n("version")? as u32, meta, tensors, alignment, data_offset, file_len })
    }
}

// ---- what the file is in the engine's terms (src/gguf_arch.rs) -------------------------------------------------------------------------------------

/// A tensor's values as f32 from its bytes `b` of ggml type `ty` (BF16, F16, F32), else None.
pub(crate) fn floats(ty: u32, b: &[u8]) -> Option<Vec<f32>> {
    match ty {
        BF16 => Some(b.chunks_exact(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect()),
        F16 => Some(b.chunks_exact(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect()),
        F32 => Some(b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()),
        _ => None,
    }
}

/// What a GGUF is in the engine's terms: its family's row, the config.json its metadata makes, that config's description and the release's tensors the
/// file's are (held to the description: the same names, at its shapes). `data` gives a tensor's values where a key needs them. A family the engine does
/// not read from GGUF, a rope scaling its row does not read, a config the description builder refuses, or tensors that are not the description's are
/// refused, before anything is written.
pub fn read(g: &Gguf, data: gguf_arch::Data) -> Done<(&'static gguf_arch::Row, serde_json::Value, Vec<gguf_arch::Out>)> {
    let arch = g.str("general.architecture").ok_or_else(|| Refusal::new("the GGUF's metadata has no general.architecture", ""))?;
    let row = gguf_arch::row_for(g)?;
    if let Some(s) = g.str(&format!("{arch}.rope.scaling.type")).filter(|s| *s != "none") {
        if !gguf_arch::keys_of(row).iter().any(|(_, k, _)| k.scales()) {
            return Err(Refusal::unsupported(format!("rope scaling ({s}): not supported yet for GGUF architecture {arch}"), ""));
        }
    }
    let cfg = gguf_arch::config(g, row, data)?;
    // (no more layers than the file has tensors: a description is not built over a count the file gives and does not hold)
    let layers = gguf_arch::cfg_u(&cfg, "num_hidden_layers").unwrap_or(0);
    if layers > g.tensors.len() as u64 {
        return Err(Refusal::new(format!("{layers} layers in the GGUF's metadata, and {} tensors in the file", g.tensors.len()), ""));
    }
    let d = crate::runtime::describe::describe(&cfg).map_err(|e| {
        if gguf_arch::is_generic(row) {
            // (an architecture no row names, whose standard keys make a config no family's description takes: the keys it left said)
            let keys = gguf_arch::unread_keys(g, row);
            let left = if keys.is_empty() { String::new() } else { format!("; the metadata keys nothing reads: {}", keys.join(", ")) };
            Refusal::unsupported(
                format!("GGUF architecture {arch}: no family the engine runs has this GGUF form (the config made of its standard keys: {}){left}", e.msg),
                "Run the model's Hugging Face checkpoint (safetensors) instead",
            )
        } else {
            Refusal::unsupported(format!("the config made of the GGUF ({}): {}", row.family, e.msg), "")
        }
    })?;
    let mut outs = gguf_arch::plan(g, row, &cfg, &d)?;
    gguf_arch::hold(&mut outs, &d)?;
    Ok((row, cfg, outs))
}

/// The config.json of a GGUF whose header alone is at hand: what the metadata says, in the keys the release's config.json has (`read`). An architecture the
/// engine does not read from GGUF is refused.
pub fn config_json(g: &Gguf, d: &Description) -> Done<String> {
    gguf_arch::row(&d.arch)?;
    let (_, cfg, _) = read(g, &|_| None)?;
    Ok(pretty(&cfg))
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default() + "\n"
}

/// The file's sampling defaults (`general.sampling.*`: what its converter wrote of the release's generation_config.json, and what llama.cpp samples a
/// request with that names none) as generation_config.json's keys, each read by `sampler::generation_defaults` as a release's are: the temperature,
/// top-k, top-p, min-p and the repetition penalty under their Hugging Face names, the others (the tokens the penalty looks back over, XTC, Mirostat, the
/// samplers' order) under the request's names. And, in words, each key of the group that is not taken: one this reading does not know, a value of
/// another type, an order with a name that is no sampler here.
pub fn sampling(g: &Gguf) -> (Vec<(String, J)>, Vec<String>) {
    const KEYS: [(&str, &str, bool); 11] = [
        ("temp", "temperature", false),
        ("top_k", "top_k", true),
        ("top_p", "top_p", false),
        ("min_p", "min_p", false),
        ("penalty_repeat", "repetition_penalty", false),
        ("penalty_last_n", "repeat_last_n", true),
        ("xtc_probability", "xtc_probability", false),
        ("xtc_threshold", "xtc_threshold", false),
        ("mirostat", "mirostat", true),
        ("mirostat_tau", "mirostat_tau", false),
        ("mirostat_eta", "mirostat_eta", false),
    ];
    let (mut taken, mut not) = (Vec::new(), Vec::new());
    for (key, v) in g.meta.iter().filter_map(|(k, v)| k.strip_prefix("general.sampling.").map(|k| (k, v))) {
        if key == "sequence" {
            match v.as_str().map(|t| (t, crate::sampler::order_of(t))) {
                Some((t, Ok(_))) => taken.push(("samplers".to_string(), J::String(t.to_string()))),
                Some((t, Err(e))) => not.push(format!("general.sampling.sequence {t:?} is not taken ({e})")),
                None => not.push("general.sampling.sequence is not text, and is not taken".to_string()),
            }
            continue;
        }
        let Some(&(_, name, whole)) = KEYS.iter().find(|k| k.0 == key) else {
            not.push(format!("general.sampling.{key} is a sampling default this engine has no sampler for, and is not taken"));
            continue;
        };
        let number = match *v {
            Value::I(i) if whole => Some(i.to_string()),
            Value::U(u) if whole => Some(u.to_string()),
            // (a 32-bit float is written as its own shortest digits: 0.1, not 0.10000000149011612)
            Value::F(f) if !whole && f.is_finite() => Some(if f64::from(f as f32) == f { format!("{:?}", f as f32) } else { format!("{f:?}") }),
            _ => None,
        };
        match number {
            Some(n) => taken.push((name.to_string(), J::Number(n))),
            None => not.push(format!("general.sampling.{key} is not {}, and is not taken", if whole { "a whole number" } else { "a number" })),
        }
    }
    (taken, not)
}

/// What a command says of the file's sampling defaults: one line of those taken (a request's own values and the operator's flags come before them),
/// and a line for each that is not.
pub fn sampling_said(g: &Gguf) -> Vec<String> {
    let (taken, not) = sampling(g);
    let mut out = Vec::new();
    if !taken.is_empty() {
        let list: Vec<String> = taken
            .iter()
            .map(|(k, v)| match v {
                J::Number(n) | J::String(n) => format!("{k} {n}"),
                _ => k.clone(),
            })
            .collect();
        out.push(format!("glyd: the file's sampling defaults are the model's here: {} (a request's own values come first)", list.join(", ")));
    }
    out.extend(not.into_iter().map(|n| format!("glyd: {n}")));
    out
}

/// generation_config.json: the end-of-sequence ids the metadata gives (`eos`, and `eot` and `eom`, the ends of a turn and of a message that calls a tool,
/// where it has them; each once), and the file's sampling defaults (`sampling`).
pub fn generation_json(g: &Gguf) -> String {
    let mut ends: Vec<u64> = Vec::new();
    for k in ["eos_token_id", "eot_token_id", "eom_token_id"] {
        ends.extend(g.u64(&format!("tokenizer.ggml.{k}")).filter(|i| !ends.contains(i)));
    }
    let ids: Vec<J> = ends.into_iter().map(|i| J::Number(i.to_string())).collect();
    let mut o = vec![("eos_token_id".to_string(), J::Array(ids))];
    o.extend(sampling(g).0);
    json::to_python(&J::Object(o), 2)
}

/// tokenizer.json and tokenizer_config.json from the vocabulary of `g` (src/gguf_tok.rs).
pub fn tokenizer_files(g: &Gguf) -> Done<(String, String)> {
    crate::gguf_tok::files(g)
}

// ---- the weights as a safetensors file ------------------------------------------------------------------------------------------------------------

/// A half-precision float as an f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) as u32) << 31, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    f32::from_bits(match (e, m) {
        (0, 0) => s,
        (0, _) => {
            // a subnormal: normalised
            let (mut e, mut m) = (113u32, m);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, _) => s | 0x7f80_0000 | (m << 13),
        _ => s | ((e + 112) << 23) | (m << 13),
    })
}

/// The tensors' types `keep` takes, with how many tensors of each, in the order they first appear.
fn types_where(g: &Gguf, keep: impl Fn(u32) -> bool) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = Vec::new();
    for t in g.tensors.iter().filter(|t| keep(t.ty)) {
        let n = t.type_name();
        match v.iter_mut().find(|(k, _)| *k == n) {
            Some(e) => e.1 += 1,
            None => v.push((n, 1)),
        }
    }
    v
}

fn listed(types: &[(String, usize)]) -> String {
    types.iter().map(|(t, n)| format!("{t} ({n} tensors)")).collect::<Vec<_>>().join(", ")
}

/// The tensors of `g` this does not read: of a type that is not BF16, F16, F32 or one decoded (`gguf_quant`), or of a type it does not know.
fn unsupported_types(g: &Gguf) -> Vec<(String, usize)> {
    types_where(g, |t| !matches!(t, F32 | F16 | BF16) && gguf_quant::block(t).is_none())
}

/// The quantized types of `g` that are decoded, as text (`Q4_K (133 tensors), Q6_K (17 tensors)`); None for a file that has none (a 16-bit one).
pub fn quantized(g: &Gguf) -> Option<String> {
    let q = types_where(g, |t| gguf_quant::block(t).is_some());
    (!q.is_empty()).then(|| listed(&q))
}

/// What a command says of a quantized file `file` whose quantized types are `types` (`quantized`), before it reads or plans it.
fn quantized_said(file: &str, types: &str) -> String {
    format!(
        "glyd: {file} holds quantized weights: {types}. Each is decoded to the values llama.cpp computes from it (rounded to the nearest bf16), so the model is as lossy as the file is, not the release's \
         weights; the memory it takes goes by the level it runs at, not by the file's size"
    )
}

/// The same of a file whose blocks may be held as they are (`gguf_held::may`): the plan says which are, once it is made.
fn as_lossy_said(file: &str, types: &str) -> String {
    format!("glyd: {file} holds quantized weights: {types}. The model is as lossy as the file is, not the release's weights")
}

/// The quantized types of the GGUF file a directory was made from (`materialize` and `plan_dir` write them to its `gguf-source.json`); None for
/// another directory or one made from a 16-bit file. `dir` may carry a level's tag (`DIR:kestrel`).
pub fn quantized_of(dir: &str) -> Option<String> {
    let p = Path::new(dir);
    let p = if p.is_dir() { p } else { Path::new(split_level(dir).0) };
    let v = json::parse(&std::fs::read_to_string(p.join(SOURCE)).ok()?).ok()?;
    v.get("quantized").and_then(J::as_str).map(str::to_string)
}

/// The file a directory made of a GGUF keeps of where it came from.
pub(crate) const SOURCE: &str = "gguf-source.json";

/// What the converter merged in the GGUF file a directory was made from, in words (`gguf_arch::Row::merged`: the file is read as the converter wrote it,
/// not as the release); None for another directory. `dir` may carry a level's tag.
pub fn merged_of(dir: &str) -> Option<String> {
    let p = Path::new(dir);
    let p = if p.is_dir() { p } else { Path::new(split_level(dir).0) };
    let v = json::parse(&std::fs::read_to_string(p.join(SOURCE)).ok()?).ok()?;
    v.get("merged").and_then(J::as_str).map(str::to_string)
}

/// What every command says of a GGUF file in a converter's merged form (`gguf_arch::Row::merged`, `what`): the weights are the file's, in that form,
/// not the release's.
pub fn merged_words(what: &str) -> String {
    format!("the GGUF file is the converter's merged form, not the release's weights: {what}")
}

/// What a command says of the file `file` in a converter's merged form, before it reads or plans it.
fn merged_said(file: &str, what: &str) -> String {
    format!("glyd: {file}: {}. Glyd runs the model as the file holds it.", merged_words(what))
}

fn quantized_refusal(file: &str, types: &[(String, usize)]) -> Refusal {
    Refusal::unsupported(
        format!("{file}: the GGUF holds {}, which the engine does not decode (it decodes {})", listed(types), gguf_quant::NAMES),
        "Run a Q4_K_M, Q5_K_M, Q6_K or Q8_0 file of the model, its BF16 GGUF, or the model's Hugging Face checkpoint",
    )
}

/// A value as the release has it: the converter's change `how` undone.
pub(crate) fn undone(how: Values, v: f32, name: &str) -> Done<f32> {
    Ok(match how {
        Values::Stored => v,
        Values::LessOne => v - 1.0,
        Values::LogNeg => {
            if !(v < 0.0 && v.is_finite()) {
                return Err(Refusal::unsupported(format!("{name}: {v:e}, where the converter stores a decay as -exp(A_log) (negative)"), ""));
            }
            (-(v as f64)).ln() as f32
        }
        Values::Log => {
            if !(v > 0.0 && v.is_finite()) {
                return Err(Refusal::unsupported(format!("{name}: {v:e}, where the converter stores a decay as exp(A_log) (positive)"), ""));
            }
            (v as f64).ln() as f32
        }
        Values::LogInv => {
            if !(v > 0.0 && v.is_finite()) {
                return Err(Refusal::unsupported(format!("{name}: {v:e}, where the converter stores a frequency's divisor as exp(-alpha) (positive)"), ""));
            }
            let a = (0.0 - (v as f64).ln()) as f32;
            // (the release's own, a bf16 value: the nearest one, where its exponential is the stored value within an ulp of the converter's)
            let b = f32::from_bits((crate::hb_codec::bf16(a) as u32) << 16);
            let made = (-(b as f64)).exp() as f32;
            if (made.to_bits() as i64 - v.to_bits() as i64).abs() <= 1 {
                b
            } else {
                a
            }
        }
    })
}

/// A stored tensor's values whole, as f32: a 16-bit or f32 tensor's, a quantized one's decoded from its blocks.
fn values_of(f: &File, t: &Tensor) -> Done<Vec<f32>> {
    #[cfg(test)]
    tests::DECODED.with(|d| d.set(d.get() + t.elements()));
    let data = f.data(t)?;
    let bad = |what: &str| Refusal::new(format!("{}: {} tensor {} {what}", f.path.display(), t.type_name(), t.name), "");
    if gguf_quant::block(t.ty).is_some() {
        let mut v = Vec::with_capacity(t.elements() as usize);
        if !gguf_quant::dequantize(t.ty, data, &mut v) {
            return Err(bad("is not whole blocks"));
        }
        return Ok(v);
    }
    floats(t.ty, data).ok_or_else(|| bad("is of a type not read"))
}

/// `rows_in` for a release's tensor the file stores as parts of its heads (`Out::join`): each row of the release's from its part's own row, in the part's own columns of it (`Op::Block`: zeros in the
/// others); a part stored turned is read whole (decoded where quantized) and down its columns.
fn joined_rows(f: &File, o: &Out, rows: Range<u64>, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    let per: u64 = o.join.iter().map(|p| p.rows).sum();
    let heads = if per == 0 { 0 } else { o.rows / per };
    let mut parts = Vec::with_capacity(o.join.len());
    for p in &o.join {
        let t = &f.gguf.tensors[p.src];
        if Some(t.elements()) != heads.checked_mul(p.rows).and_then(|x| x.checked_mul(p.cols)) || p.col.checked_add(p.cols).is_none_or(|e| e > o.cols) {
            return Err(Refusal::new(format!("{}: {} values, where {heads} heads of {} rows of {} are", t.name, t.elements(), p.rows, p.cols), ""));
        }
        parts.push(if p.turned { values_of(f, t)? } else { Vec::new() });
    }
    let (mut row, mut own): (Vec<f32>, Vec<f32>) = (Vec::with_capacity(o.cols as usize), Vec::with_capacity(o.cols as usize));
    for i in rows {
        let (k, first, step) = o.joined(i).ok_or_else(|| Refusal::new(format!("{}: row {i} is in none of its parts", o.name), ""))?;
        let p = &o.join[k];
        if p.turned {
            own.clear();
            own.extend((0..p.cols).map(|j| parts[k][(first + j * step) as usize]));
        } else if !stored_row(f, &f.gguf.tensors[p.src], first / p.cols, p.cols, &mut own)? {
            return Err(Refusal::new(format!("{}: {} has no row {} of {}", o.name, f.gguf.tensors[p.src].name, first / p.cols, p.cols), ""));
        }
        row.clear();
        row.resize(o.cols as usize, 0.0);
        row[p.col as usize..(p.col + p.cols) as usize].copy_from_slice(&own);
        each(&row, None)?;
    }
    Ok(())
}

/// `rows_of` for a tensor of a quantized type: each row decoded from its blocks (a row is whole blocks: the parser holds a tensor's first dimension to
/// its type's block; a quantized vector, which llama.cpp does not write, is refused).
fn quantized_rows(f: &File, o: &Out, rows: Range<u64>, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    let t = &f.gguf.tensors[o.src];
    let data = f.data(t)?;
    let cols = o.wide as usize;
    let bad = |what: &str| Refusal::new(format!("{}: {} tensor {} {what}", f.path.display(), t.type_name(), t.name), "");
    let (values, size) = gguf_quant::block(t.ty).ok_or_else(|| bad("is of a type not decoded"))?;
    if cols % values != 0 {
        return Err(bad("has rows that are not whole blocks"));
    }
    let (mut stored, mut vals): (Vec<f32>, Vec<f32>) = (Vec::with_capacity(cols), Vec::with_capacity(cols));
    for i in rows {
        let r = o.row(i) as usize;
        let blocks = data.get(r * (cols / values) * size..(r + 1) * (cols / values) * size).ok_or_else(|| bad("is shorter than its rows"))?;
        stored.clear();
        gguf_quant::dequantize(t.ty, blocks, &mut stored);
        vals.clear();
        for j in 0..o.cols {
            vals.push(undone(o.values, stored[o.col(j) as usize], &t.name)?);
        }
        each(&vals, None)?;
    }
    Ok(())
}

/// `rows_of` for a release's tensor the file stores turned (`Out::turn`) or spreads over tensors (`Out::gather`): each stored tensor's values whole
/// (decoded where quantized; a row at a time where it is not turned), then each row of the release's from them.
fn gathered_rows(f: &File, o: &Out, rows: Range<u64>, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    if o.batch > 1 {
        return turned_stack_rows(f, o, rows, each);
    }
    let mut row: Vec<f32> = Vec::with_capacity(o.cols as usize);
    let Some(flip) = o.turn else {
        let mut stored = Vec::with_capacity(o.cols as usize);
        for i in rows {
            let (s, r) = o.gather[i as usize];
            let t = &f.gguf.tensors[s];
            if !stored_row(f, t, r, o.cols, &mut stored)? {
                return Err(Refusal::new(format!("{}: {} values, which do not hold {}'s rows of {}", t.name, t.elements(), o.name, o.cols), ""));
            }
            row.clear();
            for x in &stored {
                row.push(undone(o.values, *x, &o.name)?);
            }
            each(&row, None)?;
        }
        return Ok(());
    };
    // (a turned tensor is the release's rows by its columns)
    let t = &f.gguf.tensors[o.src];
    let v = values_of(f, t)?;
    if v.len() as u64 != o.rows * o.cols {
        return Err(Refusal::new(format!("{}: {} values, which do not hold {}'s rows of {}", t.name, v.len(), o.name, o.cols), ""));
    }
    for i in rows {
        let r = if flip { o.rows - 1 - i } else { i };
        row.clear();
        for j in 0..o.cols {
            row.push(undone(o.values, v[(j * o.rows + r) as usize], &o.name)?);
        }
        each(&row, None)?;
    }
    Ok(())
}

/// Row `r` of `cols` values of the stored tensor `t`, as f32, into `out`: false where the tensor has no such row, or no rows of so many values.
fn stored_row(f: &File, t: &Tensor, r: u64, cols: u64, out: &mut Vec<f32>) -> Done<bool> {
    out.clear();
    let (values, size) = match gguf_quant::block(t.ty) {
        Some((v, b)) => (v as u64, b as u64),
        None => (1, if t.ty == F32 { 4 } else { 2 }),
    };
    if cols % values != 0 || r.checked_add(1).and_then(|n| n.checked_mul(cols)).is_none_or(|n| n > t.elements()) {
        return Ok(false);
    }
    #[cfg(test)]
    tests::DECODED.with(|d| d.set(d.get() + cols));
    let n = (cols / values * size) as usize;
    let Some(b) = f.data(t)?.get(r as usize * n..(r as usize + 1) * n) else { return Ok(false) };
    if !gguf_quant::dequantize(t.ty, b, out) {
        let Some(v) = floats(t.ty, b) else { return Ok(false) };
        *out = v;
    }
    Ok(true)
}

/// `rows_of` for a stack of matrices the file stores each turned (`Out::batch`: an expert's [out, in] where the release's is [in, out]): a matrix at a
/// time, its stored values decoded alone, then each of its rows from its stored columns.
fn turned_stack_rows(f: &File, o: &Out, rows: Range<u64>, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    let t = &f.gguf.tensors[o.src];
    let bad = |what: String| Refusal::new(format!("{}: {} tensor {} {what}", f.path.display(), t.type_name(), t.name), "");
    let per = if o.batch == 0 || o.rows % o.batch != 0 { 0 } else { o.rows / o.batch };
    let size = per.checked_mul(o.cols).filter(|n| *n > 0 && o.batch.checked_mul(*n) == Some(t.elements()));
    let Some(size) = size else { return Err(bad(format!("does not hold {} matrices of {per} rows of {}", o.batch, o.cols))) };
    let data = f.data(t)?;
    // (a matrix's bytes: its elements over the type's block, times the block's bytes)
    let (block, bytes) = match gguf_quant::block(t.ty) {
        Some((v, b)) => (v as u64, b as u64),
        None if matches!(t.ty, F32 | F16 | BF16) => (1, if t.ty == F32 { 4 } else { 2 }),
        None => return Err(bad("is of a type not read".into())),
    };
    if size % block != 0 {
        return Err(bad(format!("has matrices of {size} values, not whole blocks of {block}")));
    }
    let span = (size / block * bytes) as usize;
    let mut row: Vec<f32> = Vec::with_capacity(o.cols as usize);
    for b in 0..o.batch as usize {
        let (first, last) = (rows.start.max(b as u64 * per), rows.end.min((b as u64 + 1) * per));
        if first >= last {
            continue;
        }
        let part = data.get(b * span..(b + 1) * span).ok_or_else(|| bad("is shorter than its matrices".into()))?;
        let mut v = Vec::with_capacity(size as usize);
        if !(gguf_quant::dequantize(t.ty, part, &mut v) || floats(t.ty, part).map(|x| v = x).is_some()) {
            return Err(bad("is of a type not read".into()));
        }
        for i in first - b as u64 * per..last - b as u64 * per {
            row.clear();
            for j in 0..o.cols {
                row.push(undone(o.values, v[(j * per + i) as usize], &o.name)?);
            }
            each(&row, None)?;
        }
    }
    Ok(())
}

/// The release's tensor `o` of the file `f` whole, a row at a time: `rows_in`.
pub(crate) fn rows_of(f: &File, o: &Out, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    rows_in(f, o, 0..o.rows, each)
}

/// Rows `rows` of the release's tensor `o` of the file `f`, one at a time: `each(row, values)` with its values (as f32, the converter's changes undone), or for a BF16
/// tensor stored as released, its bytes (`raw`).
pub(crate) fn rows_in(f: &File, o: &Out, rows: Range<u64>, each: &mut dyn FnMut(&[f32], Option<&[u8]>) -> Done<()>) -> Done<()> {
    if !o.join.is_empty() {
        return joined_rows(f, o, rows, each);
    }
    if o.turn.is_some() || !o.gather.is_empty() {
        return gathered_rows(f, o, rows, each);
    }
    let t = &f.gguf.tensors[o.src];
    if gguf_quant::block(t.ty).is_some() {
        return quantized_rows(f, o, rows, each);
    }
    let data = f.data(t)?;
    let width = if t.ty == F32 { 4 } else { 2 };
    let cols = o.wide as usize;
    let raw = t.ty == BF16 && o.values == Values::Stored;
    let mut vals: Vec<f32> = Vec::with_capacity(cols);
    let mut bytes: Vec<u8> = Vec::with_capacity(cols * 2);
    for i in rows {
        let start = o.row(i) as usize * cols * width;
        let row = &data[start..start + cols * width];
        if raw {
            bytes.clear();
            if o.contiguous_cols() {
                bytes.extend_from_slice(row);
            } else {
                for j in 0..o.cols {
                    let c = o.col(j) as usize * 2;
                    bytes.extend_from_slice(&row[c..c + 2]);
                }
            }
            each(&[], Some(&bytes))?;
            continue;
        }
        vals.clear();
        for j in 0..o.cols {
            let c = o.col(j) as usize * width;
            let x = &row[c..c + width];
            let v = match t.ty {
                F32 => f32::from_le_bytes([x[0], x[1], x[2], x[3]]),
                F16 => f16_to_f32(u16::from_le_bytes([x[0], x[1]])),
                _ => f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16),
            };
            vals.push(undone(o.values, v, &t.name)?);
        }
        each(&vals, None)?;
    }
    Ok(())
}

/// Whether `o` is written in bf16: a BF16 tensor stored as released, or one every value of which is a bf16 value (an F32 norm of a BF16 release, a norm
/// stored as 1 + w); else in f32 where it is a vector (the decay's logarithm, a norm the release keeps in f32) or a tensor the converter stores in f32
/// whatever the file's type (`kept_wide`: a router). Another matrix of values past bf16 is refused: the engine does not round a 16-bit GGUF's weights.
/// `lossy`: the file is a quantized one, whose matrices are rounded to bf16 (a quantized tensor's decoded values, and a matrix it keeps in F16 or F32).
pub(crate) fn in_bf16(f: &File, o: &Out, lossy: bool) -> Done<bool> {
    let t = &f.gguf.tensors[o.src];
    // (a tensor joined from parts or rows of several is stored as released where every one is BF16)
    if o.values == Values::Stored && o.sources().iter().all(|&s| f.gguf.tensors[s].ty == BF16) {
        return Ok(true);
    }
    if matches!(o.values, Values::LogNeg | Values::Log) {
        return Ok(false);
    }
    let wide = o.shape.len() <= 1 || kept_wide(&t.name, t.dims.len());
    if gguf_quant::block(t.ty).is_some() {
        return Ok(!wide);
    }
    let mut first: Option<f32> = None;
    rows_of(f, o, &mut |vals, _| {
        if first.is_none() {
            first = vals.iter().copied().find(|v| v.to_bits() & 0xffff != 0 && !v.is_nan());
        }
        Ok(())
    })?;
    match first {
        None => Ok(true),
        Some(_) if wide => Ok(false),
        Some(_) if lossy => Ok(true),
        Some(v) => Err(Refusal::unsupported(
            format!(
                "{}: {} tensor {} is not exactly bf16 (its value {v:e} has more than 8 bits of significand), and the engine does not round a GGUF's weights",
                f.path.display(),
                t.type_name(),
                t.name
            ),
            "Run the BF16 GGUF of the model (or the model's Hugging Face checkpoint)",
        )),
    }
}

/// Whether llama.cpp's converter stores the tensor `name` of `dims` dimensions in f32 whatever the file's type (a vector, a norm, a router, a convolution, a
/// name not ending in `.weight`): such a tensor's f32 values may be the release's own f32 ones (a router a release keeps in f32), which are kept so.
fn kept_wide(name: &str, dims: usize) -> bool {
    dims <= 1
        || name.ends_with("_norm.weight")
        || !name.ends_with(".weight")
        || name.contains(".ffn_gate_inp")
        || name.contains(".ssm_conv1d")
        // (the residual streams' mixes, which the releases keep in f32; ERNIE 5.5's heads' mix held whole, which its converter computes in f32)
        || name.contains("hc_")
        || name.contains(".attn_vha")
        // (Inkling 2's depth mix's queries and its loop's cross-pass queries, which its release keeps in f32)
        || name.ends_with("_res_query.weight")
        || name.ends_with(".loop_msg_query.weight")
}

/// The bf16 value nearest `v`, ties to the even one (a bf16 value is itself; a finite value past the largest bf16 is the largest).
pub(crate) fn bf16_nearest(v: f32) -> u16 {
    let b = v.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16;
    if v.is_nan() || (v.is_finite() && r & 0x7fff == 0x7f80) {
        (b >> 16) as u16
    } else {
        r as u16
    }
}

/// What a run reads of a GGUF file before its weights are decoded (`taken`).
pub(crate) struct Taken {
    row: &'static gguf_arch::Row,
    config: String,
    pub(crate) outs: Vec<Out>,
    tokenizer: String,
    tokenizer_config: String,
}

/// The file `f`, named `file` in a refusal, as the engine takes it, or the refusal a run gives for it: its architecture, its tensors' types, a family the
/// engine runs, its tokenizer. (A model the engine does not run is refused here, not once its weights are decoded, which is minutes and tens of gigabytes.)
fn taken(f: &File, file: &str) -> Done<Taken> {
    let g = &f.gguf;
    let row = gguf_arch::row_for(g)?;
    let q = unsupported_types(g);
    if !q.is_empty() {
        return Err(quantized_refusal(file, &q));
    }
    let (_, cfg, outs) = read(g, &|t| floats(t.ty, f.data(t).ok()?))?;
    let config = pretty(&cfg);
    crate::support::family(&config, file)?;
    let (tokenizer, tokenizer_config) = crate::gguf_tok::files(g)?;
    Ok(Taken { row, config, outs, tokenizer, tokenizer_config })
}

/// Whether the directory `dir` was made of a GGUF file (`materialize`, `plan_dir`).
pub(crate) fn is_made(dir: &Path) -> bool {
    dir.join(SOURCE).is_file()
}

/// What names the directory made of the file `f`, whose release's tensors are `outs`, beside the file's own name.
pub(crate) fn key_of(f: &File, outs: &[Out]) -> String {
    let mut h = Sha256::new();
    // (the reading's version with the header: a directory made by an earlier reading of the same file is made again)
    h.update(gguf_arch::VERSION.as_bytes());
    h.update(f.header_bytes());
    // (a directory made of such a file before its draft layer was read lacks it: made again, and no other file's)
    if outs.iter().any(|o| o.name.starts_with("mtp.")) {
        h.update(b"mtp");
    }
    h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// The release's tensors of the file `f`, and whether it is a quantized one.
pub(crate) fn outs_of(f: &File) -> Done<(Vec<Out>, bool)> {
    let (_, _, outs) = read(&f.gguf, &|t| floats(t.ty, f.data(t).ok()?))?;
    Ok((outs, quantized(&f.gguf).is_some()))
}

/// Why a run refuses the GGUF file at `path`, in its own words (`taken`); None for a file it takes. Nothing is written.
pub fn refused(path: &Path) -> Option<String> {
    let name = path.file_name().map(|n| shown_name(&n.to_string_lossy())).unwrap_or_default();
    File::open(path).map_err(Refusal::from).and_then(|f| taken(&f, &name)).err().map(|r| r.what)
}

/// A file's name as lines and folders say it: a blob of Ollama's store (`sha256-` and 64 digits) by its first twelve, another file's as it is.
fn shown_name(name: &str) -> String {
    match name.strip_prefix("sha256-") {
        Some(hex) if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => name[..19].to_string(),
        _ => name.to_string(),
    }
}

/// The Hugging Face directory of the GGUF file at `path`, made under `root` where it is not there (named by the file's name and a key of its header, so that a changed file is a new
/// directory): config.json, generation_config.json, tokenizer.json, tokenizer_config.json and model.safetensors. A model of another architecture, or a quantized one, is refused before
/// anything is written.
pub fn materialize(path: &Path, root: &Path, log: &dyn Fn(&str)) -> Done<PathBuf> {
    materialize_for(path, root, false, log)
}

/// `materialize`, `own`: of a file whose blocks may be held as they are.
fn materialize_for(path: &Path, root: &Path, own: bool, log: &dyn Fn(&str)) -> Done<PathBuf> {
    let f = File::open(path)?;
    let g = &f.gguf;
    let first = f.path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    // (a split's name is its parts' without their numbers)
    let recorded_file = split_of(&first).map_or(first.clone(), |(prefix, _, m)| format!("{prefix}.gguf ({m} parts)"));
    let first = shown_name(&first);
    let file = split_of(&first).map_or(first.clone(), |(prefix, _, m)| format!("{prefix}.gguf ({m} parts)"));
    let Taken { row, config, outs, tokenizer, tokenizer_config } = taken(&f, &file)?;
    let lossy = quantized(g);
    sampling_said(g).iter().for_each(|l| log(l));
    let key = key_of(&f, &outs);
    let stem = split_of(&first).map_or(first.strip_suffix(".gguf").unwrap_or(&first), |(prefix, _, _)| prefix);
    let stem: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' }).collect();
    let dir = root.join(format!("{stem}-{key}"));
    // (the directory is the file's own while its length and modification time are the ones it was made from: the key is the header's, which a rewrite of the weights in place leaves as it was)
    let (size, stamp) = f.stamp();
    let mut source = vec![("file".into(), J::String(recorded_file)), ("size".into(), J::Number(size.to_string())), ("files".into(), J::String(stamp))];
    if let Some(types) = &lossy {
        source.push(("quantized".into(), J::String(types.clone())));
        log(&if own { as_lossy_said(&file, types) } else { quantized_said(&file, types) });
    }
    // (a converter's merged form: kept, and said, as a quantized file's types are)
    if !row.merged.is_empty() {
        source.push(("merged".into(), J::String(row.merged.into())));
        log(&merged_said(&file, row.merged));
    }
    // (the Hub repo of a file in the Hub's cache, kept beside: `glyd rm REPO` and `glyd ls` know the copy by it once the repo's files are gone. It is not
    // part of what makes the copy the file's own: a copy made before it was kept is the file's still, and is given it)
    let repo = crate::models::repo_of_path(path);
    // (and where the file is, which another process that opens the directory reads the weights from: its folder in full, its own name as it is, which is a link in the Hub's cache and says which part of a
    // split it is)
    let folder = f.path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let at = folder.canonicalize().ok().zip(f.path.file_name()).map_or_else(|| f.path.clone(), |(d, n)| d.join(n)).to_string_lossy().into_owned();
    let place = std::iter::once(("at".to_string(), J::String(at))).chain(repo.iter().map(|r| ("repo".into(), J::String(r.clone()))));
    let recorded = json::to_python(&J::Object(source.iter().cloned().chain(place).collect()), 2);
    let source = json::to_python(&J::Object(source), 2);
    let bare = |t: &str| match json::parse(t) {
        Ok(J::Object(o)) => Some(o.into_iter().filter(|(k, _)| k != "repo" && k != "at").collect::<Vec<_>>()),
        _ => None,
    };
    if dir.join(WEIGHTS).exists() && dir.join("config.json").exists() {
        if let Some(t) = std::fs::read_to_string(dir.join(SOURCE)).ok().filter(|t| bare(t).is_some() && bare(t) == bare(&source)) {
            if t != recorded && (repo.is_some() || json::parse(&t).ok().is_none_or(|v| v.get("repo").is_none())) {
                let _ = std::fs::write(dir.join(SOURCE), &recorded);
            }
            // (a copy made before its license files were kept has them from now: #243)
            crate::license::keep(&release_dir(path), &dir);
            crate::records::made_in(root);
            gguf_served::serve(f, outs, lossy.is_some(), &dir.join(WEIGHTS))?;
            return Ok(dir);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", root.display()), "");
    std::fs::create_dir_all(root).map_err(io)?;
    crate::store::clear_unfinished(root);
    let tmp = root.join(format!(".tmp-{}-{stem}-{key}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(io)?;
    log(&format!(
        "glyd: {file}'s weights are {} as they are loaded, and no copy of them is written",
        if lossy.is_some() && !own { "decoded" } else { "read from it" }
    ));
    // (what is read back within an ulp and not bit for bit, said)
    for (how, stored) in [(Values::LogNeg, "-exp(A_log)"), (Values::Log, "exp(A_log)")] {
        let near: Vec<&str> = outs.iter().filter(|o| o.values == how).map(|o| o.name.as_str()).collect();
        if let Some(n) = near.first() {
            log(&format!(
                "glyd: {} tensors ({n}{}) are stored by llama.cpp's converter as {stored}: read back as their logarithm, within an ulp of the release's",
                near.len(),
                if near.len() > 1 { ", ..." } else { "" }
            ));
        }
    }
    let generation = generation_json(g);
    let made = || -> Done<()> {
        for (name, text) in
            [("config.json", &config), ("generation_config.json", &generation), ("tokenizer.json", &tokenizer), ("tokenizer_config.json", &tokenizer_config)]
        {
            std::fs::write(tmp.join(name), text).map_err(io)?;
        }
        std::fs::write(tmp.join(SOURCE), &recorded).map_err(io)?;
        // (the release's LICENSE, use policy and NOTICE go with the copy, and out with it: #243)
        crate::license::keep(&release_dir(path), &tmp);
        gguf_served::serve(f, outs, lossy.is_some(), &tmp.join(WEIGHTS))
    };
    if let Err(e) = made() {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    if std::fs::rename(&tmp, &dir).is_err() {
        // (another run made it first)
        let _ = std::fs::remove_dir_all(&tmp);
        if !dir.join(WEIGHTS).exists() {
            return Err(Refusal::new(format!("{}: cannot be made", dir.display()), ""));
        }
    }
    // (it was read by the name it had while it was made)
    crate::records::made_in(root);
    gguf_served::moved(&tmp, &dir)?;
    Ok(dir)
}

/// Where the release of the GGUF file at `path` keeps its license files: the top of its snapshot in the Hub's cache (a quantization's parts may be in a
/// folder of it), else the file's own folder.
fn release_dir(path: &Path) -> PathBuf {
    let top = path.ancestors().find(|a| a.parent().and_then(Path::file_name).is_some_and(|n| n == "snapshots"));
    top.or_else(|| path.parent()).unwrap_or(Path::new(".")).to_path_buf()
}

// ---- a model given as a GGUF ----------------------------------------------------------------------------------------------------------------------

fn base(n: &str) -> &str {
    n.rsplit('/').next().unwrap_or(n)
}

/// The names of the parts of the split whose first part is `first` (all of them, `first` the first), or the one file `first`: an error naming the parts that are missing.
fn parts_of<'a>(names: &[&'a str], first: &'a str) -> Done<Vec<&'a str>> {
    let Some((prefix, _, m)) = split_of(base(first)) else { return Ok(vec![first]) };
    let dir = &first[..first.len() - base(first).len()];
    let mut out = Vec::new();
    for n in 1..=m {
        let want = format!("{dir}{}", split_name(prefix, n, m));
        match names.iter().find(|x| **x == want) {
            Some(x) => out.push(*x),
            None if n == m => match shared_part(names, first) {
                Some(x) => out.push(x),
                None => return Err(missing_part(first, n, m, &want)),
            },
            None => return Err(missing_part(first, n, m, &want)),
        }
    }
    Ok(out)
}

fn missing_part(first: &str, n: u32, m: u32, want: &str) -> Refusal {
    Refusal::new(format!("part {n} of {m} of the split GGUF {first} is missing ({want})"), "Download every part of the split, into one directory")
}

/// The last part of the split whose first part is `first`, where a repo keeps it once for all its quantizations: an n-gram table under a name of its own
/// (`ngram/MODEL-ngram-Q8_0.gguf`), MODEL what the split's name begins with. The BF16 one for a 16-bit file, else the Q8_0 one, else the first there is.
fn shared_part<'a>(names: &[&'a str], first: &str) -> Option<&'a str> {
    let model = base(first).to_ascii_lowercase();
    let tables: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| {
            let low = base(n).to_ascii_lowercase();
            low.ends_with(".gguf") && split_of(base(n)).is_none() && low.split_once("-ngram-").is_some_and(|(m, _)| model.starts_with(&format!("{m}-")))
        })
        .collect();
    let want = if matches!(quant_of(first).as_deref(), Some("bf16" | "f16" | "f32")) { "bf16" } else { "q8_0" };
    tables.iter().find(|n| quant_of(n).as_deref() == Some(want)).or(tables.first()).copied()
}

/// Whether the GGUF file `name` is something beside a model and no model: a picture reader (`mmproj`), a draft head (`mtp-`, `dflash-`), an importance
/// matrix, or the n-gram table the quantizations of a model share (`shared_part`).
pub(crate) fn beside_a_model(name: &str) -> bool {
    let low = base(name).to_ascii_lowercase();
    ["mmproj", "mtp-", "dflash-", "imatrix"].iter().any(|p| low.starts_with(p)) || (low.contains("-ngram-") && split_of(base(name)).is_none())
}

/// The quantization a GGUF file's name ends with, lowercased (`m-Q4_K_M.gguf`, a split's `m-Q4_K_M-00001-of-00002.gguf`: `q4_k_m`; `m.BF16.gguf`: `bf16`): the
/// words after a `-`, `.` or `_` that are a quantization's name (`is_quant`). None for a name that ends with none.
pub fn quant_of(file: &str) -> Option<String> {
    let stem = base(file);
    let stem = split_of(stem).map_or(stem.strip_suffix(".gguf").or_else(|| stem.strip_suffix(".GGUF")).unwrap_or(stem), |(prefix, _, _)| prefix);
    let low = stem.to_ascii_lowercase();
    low.char_indices().filter(|(_, c)| matches!(c, '-' | '.' | '_')).map(|(i, _)| &low[i + 1..]).find(|q| is_quant(q)).map(str::to_string)
}

/// The name by which `glyd pull REPO:NAME` takes the GGUF file `file` of `repo`: what follows the model's own name in the file's (`UD-Q4_K_XL`), else its quantization. None for a file
/// whose name ends with none.
pub(crate) fn tag_of(file: &str, repo: &str) -> Option<String> {
    let q = quant_of(file)?;
    let stem = base(file);
    let stem = split_of(stem).map_or(stem.strip_suffix(".gguf").unwrap_or(stem), |(prefix, _, _)| prefix);
    let model = base(repo);
    let model = ["-GGUF", "-gguf", ".GGUF", "_GGUF"].iter().find_map(|x| model.strip_suffix(x)).unwrap_or(model);
    let after = stem.get(model.len()..).filter(|_| stem.get(..model.len()).is_some_and(|b| b.eq_ignore_ascii_case(model)));
    let long = after.and_then(|a| a.strip_prefix(['-', '.', '_'])).filter(|a| is_of(file, a) && split_quant(&format!("{repo}:{a}")).1.is_some());
    long.or(stem.get(stem.len() - q.len()..)).map(str::to_string)
}

/// Whether the GGUF file `file` is the one asked for by `want` (any case): its quantization (`Q3_K_XXS`), or that with the words before it in the file's name
/// (`UD-IQ3_XXS`, `GSQ-RCO-Q3_K_XXS`).
pub(crate) fn is_of(file: &str, want: &str) -> bool {
    let want = want.to_ascii_lowercase();
    let Some(q) = quant_of(file) else { return false };
    let name = base(file).to_ascii_lowercase();
    let stem = name.strip_suffix(".gguf").unwrap_or(&name);
    let stem = split_of(&name).map_or(stem, |(prefix, _, _)| prefix);
    q == want || (want.ends_with(&q) && stem.strip_suffix(&want).is_some_and(|before| before.ends_with(['-', '.', '_'])))
}

/// Whether `q` (lowercase) is a quantization's name as llama.cpp's files carry one: bf16, f16, f32, or q or iq, a digit, and letters, digits and `_`.
fn is_quant(q: &str) -> bool {
    let rest = q.strip_prefix("iq").or_else(|| q.strip_prefix('q'));
    matches!(q, "bf16" | "f16" | "f32")
        || rest.is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()) && r.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
}

/// The quantizations a model's file is looked for by where none is asked for, the first there is: the 16-bit ones (the release's weights, where every
/// value is a bf16 value), then the quantized ones from the nearest to the release to the farthest (each is held as bf16 once decoded, so a smaller
/// file saves a download and no memory).
const ORDER: [&str; 41] = [
    "bf16", "f32", "f16", "q8_k_xl", "q8_k_l", "q8_0", "q6_k_xl", "q6_k_l", "q6_k_m", "q6_k", "q5_k_xl", "q5_k_l", "q5_k_m", "q5_k_s", "q5_1", "q5_0",
    "q4_k_xl", "q4_k_m", "q4_k_s", "q4_k", "q4_1", "q4_0", "iq4_nl", "iq4_xs", "q3_k_xl", "q3_k_l", "q3_k_m", "iq3_m", "q3_k_s", "iq3_s", "iq3_xs", "iq3_xxs",
    "q3_k_xxs", "q2_k_xl", "q2_k", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s",
];

/// Which of the GGUF files `names` (a directory's or a repo's) to run: the one whose name ends with the quantization `want` (`Q4_K_M`, any case) where
/// one is asked for; else the BF16 one, else F32, else F16, else the quantized one nearest the release (`ORDER`; as the names say: the file's own header
/// decides what it is), else the only one; a split model is its first part (`parts_of` has the rest). An error, with the names said, where there is none.
fn choose<'a>(names: &[&'a str], want: Option<&str>) -> Done<&'a str> {
    let ggufs: Vec<&str> = names.iter().copied().filter(|n| n.ends_with(".gguf")).collect();
    // one candidate for a model: its file, or its split's first part (a model in one file before the same in parts)
    let mut cands: Vec<&str> = ggufs.iter().copied().filter(|n| !beside_a_model(n) && split_of(base(n)).is_none_or(|(_, k, _)| k == 1)).collect();
    cands.sort_by_key(|n| split_of(base(n)).is_some());
    let asked = want.map(str::to_ascii_lowercase);
    let wanted: Vec<&str> = asked.as_deref().map_or_else(|| ORDER.to_vec(), |w| vec![w]);
    for want in wanted {
        if let Some(n) = cands.iter().find(|n| is_of(n, want)) {
            parts_of(&ggufs, n)?;
            return Ok(n);
        }
    }
    let shown: Vec<&str> = cands.iter().copied().take(8).collect();
    if let Some(w) = want {
        return Err(Refusal::new(
            format!("none of the GGUF files here is {w} ({})", shown.join(", ")),
            "Name one of these by its quantization (MODEL:Q4_K_M), or the file itself",
        ));
    }
    if let [only] = cands[..] {
        parts_of(&ggufs, only)?;
        return Ok(only);
    }
    Err(Refusal::unsupported(
        format!("none of the GGUF files here is one the engine picks by its name ({})", shown.join(", ")),
        "Name the file itself, or run the model's Hugging Face checkpoint",
    ))
}

/// `MODEL:QUANT`'s model and its quantization (`ORG/NAME-GGUF:Q4_K_M`, a directory the same: llama.cpp's and Ollama's way to name one file of several),
/// apart; a model with none is itself.
pub(crate) fn split_quant(model: &str) -> (&str, Option<&str>) {
    match model.rsplit_once(':') {
        // (the words a repo puts before it too, `UD-Q4_K_XL`: a name, never a path's end)
        Some((m, q)) if !m.is_empty() && !q.contains(['/', '\\']) && quant_of(&format!("-{q}")).is_some() => (m, Some(q)),
        _ => (model, None),
    }
}

/// The `.gguf` files of `dir` and of its folders (as their paths from `dir`).
pub(crate) fn ggufs_in(dir: &Path) -> Vec<String> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(name) = e.file_name().into_string() else { continue };
        if name.ends_with(".gguf") {
            v.push(name);
        } else if e.path().is_dir() {
            for f in std::fs::read_dir(e.path()).into_iter().flatten().flatten() {
                if let Some(f) = f.file_name().to_str().filter(|f| f.ends_with(".gguf")) {
                    v.push(format!("{name}/{f}"));
                }
            }
        }
    }
    v.sort();
    v
}

/// `model:level`'s model and its `:level` (an ASCII-lowercase word after the last colon), apart.
pub(crate) fn split_level(model: &str) -> (&str, &str) {
    match model.rfind(':') {
        Some(i) if !model[i + 1..].is_empty() && model[i + 1..].bytes().all(|c| c.is_ascii_lowercase()) && !model[..i].ends_with(':') => {
            (&model[..i], &model[i..])
        }
        _ => (model, ""),
    }
}

/// A planning command's directory for a GGUF's headers (what `fit`, `supports`, `preflight` and `costs` read of a model: its config.json and generation_config.json), made under `root` where it is
/// not there: the same refusals as a run's (the architecture, the types not decoded), and no weights, so that nothing is read of the data. `label` names the model in a refusal.
pub fn plan_dir(g: &Gguf, label: &str, root: &Path, data: gguf_arch::Data) -> Done<PathBuf> {
    plan_dir_of(g, label, None, root, data)
}

/// The file of a planning directory that names the Hub repo its GGUF file is of (`plan_dir_of`): what `glyd rm REPO` finds the directory by.
pub const PLAN_REPO: &str = "plan-repo.txt";

/// The planning directories under `root` (`gguf-plan`) that `plan_dir_of` made of repo `repo`'s files: by the repo each records, and for one made before they
/// recorded it by its name, which begins with the repo's (`ORG_NAME_` for a file the Hub listed).
pub fn plans_of(root: &Path, repo: &str) -> Vec<PathBuf> {
    let stem = |s: &str| -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' }).collect() };
    let begins = format!("{}_", stem(repo));
    let mut out: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()) && !e.file_name().to_string_lossy().starts_with('.'))
        .filter(|e| match std::fs::read_to_string(e.path().join(PLAN_REPO)) {
            Ok(r) => r.trim() == repo,
            Err(_) => e.file_name().to_string_lossy().starts_with(&begins),
        })
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// `plan_dir` of a file of the Hub repo `repo` (None: a file of this computer's, or a directory's): the repo is recorded in the directory (`PLAN_REPO`).
pub fn plan_dir_of(g: &Gguf, label: &str, repo: Option<&str>, root: &Path, data: gguf_arch::Data) -> Done<PathBuf> {
    let row = gguf_arch::row_for(g)?;
    let q = unsupported_types(g);
    if !q.is_empty() {
        return Err(quantized_refusal(label, &q));
    }
    let (_, cfg, outs) = read(g, data)?;
    let (config, generation) = (pretty(&cfg), generation_json(g));
    // (a quantized file's directory says so, as a run's does: `quantized_of`; it is not a 16-bit file's of the same model)
    // (and a converter's merged form's, `merged_of`)
    let mut said: Vec<(String, J)> = quantized(g).map(|types| ("quantized".to_string(), J::String(types))).into_iter().collect();
    if !row.merged.is_empty() {
        said.push(("merged".into(), J::String(row.merged.into())));
    }
    let source =
        (!said.is_empty()).then(|| json::to_python(&J::Object([("file".to_string(), J::String(label.to_string()))].into_iter().chain(said).collect()), 2));
    let mut h = Sha256::new();
    h.update(&config);
    h.update(&generation);
    h.update(source.as_deref().unwrap_or(""));
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let stem: String =
        label.strip_suffix(".gguf").unwrap_or(label).chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' }).collect();
    let dir = root.join(format!("{stem}-{key}"));
    if !dir.join("config.json").exists() {
        let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", dir.display()), "");
        let tmp = root.join(format!(".tmp-{}-{stem}-{key}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(io)?;
        std::fs::write(tmp.join("generation_config.json"), &generation).map_err(io)?;
        std::fs::write(tmp.join("config.json"), &config).map_err(io)?;
        if let Some(source) = &source {
            std::fs::write(tmp.join(SOURCE), source).map_err(io)?;
        }
        // the file's tensors by their headers, as the planner reads them (src/sizes.rs: the Hugging Face names the engine loads, the bytes the file holds)
        let mut table = crate::sizes::Table::from_gguf(&outs);
        crate::dynamic::tables::as_stored(&mut table, &config, &|n| outs.iter().find(|o| o.name == n).and_then(|o| gguf_served::stored_bytes(g, o)));
        table.write(&tmp.join(crate::sizes::GGUF_TENSORS));
        if std::fs::rename(&tmp, &dir).is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
    // (said of a directory made before, too: the next `fit` of the repo records it)
    if let Some(repo) = repo.filter(|_| !dir.join(PLAN_REPO).exists()) {
        let _ = std::fs::write(dir.join(PLAN_REPO), repo);
    }
    Ok(dir)
}

/// The headers of the GGUF files `parts` of a repo, read by ranges (nothing of the data is downloaded but what the first part's first bytes hold past its
/// header): each file's first bytes, doubled until its header parses; and the first part's bytes read.
fn hub_headers(hub: &Hub, remote: &hub::Remote, parts: &[hub::Entry]) -> Done<(Gguf, Vec<u8>)> {
    let mut headers = Vec::new();
    let mut first = Vec::new();
    for (i, e) in parts.iter().enumerate() {
        let mut n = 4u64 << 20;
        let g = loop {
            let bytes = hub.prefix(remote, e, n).map_err(Refusal::from)?;
            match Gguf::parse_header(&bytes, e.size) {
                Ok(g) => {
                    if i == 0 {
                        first = bytes;
                    }
                    break g;
                }
                // (a header the bytes do not reach the end of fails where they end)
                Err(_) if (bytes.len() as u64) < e.size && n < 1 << 30 => n *= 4,
                Err(err) => return Err(Refusal::new(format!("{}: {err}", e.path), "")),
            }
        };
        headers.push((e.path.clone(), g));
    }
    Ok((merge(headers)?, first))
}

/// MODEL as the engine's commands take it, made a Hugging Face directory where it is a GGUF: a `.gguf` file (or a part of a split), a directory that holds `.gguf` files and no config.json, or a Hub
/// repo (in the local cache, else on the Hub) that has `.gguf` files and no safetensors; a directory or a repo may name one of its files by its quantization (`MODEL:Q4_K_M`; `choose` says which
/// is taken where none is named). Some(the directory, with MODEL's `:level` kept), or None where MODEL is not one of these. `plan`: for a
/// planning command (`plan_dir`): the directory has the config alone, and a repo that is not downloaded is read by its files' headers, not downloaded.
pub fn resolve(model: &str, log: &dyn Fn(&str), plan: bool) -> Done<Option<String>> {
    resolve_in(model, log, plan, false, &crate::store::cache_root(), &hub::hub_cache(), &Hub::from_env, hub::offline())
}

/// `resolve` for the command `a`, whose GGUF's blocks are held as they are where it may (`gguf_held::may`) and they can be.
pub fn resolve_for(a: &Args, model: &str, log: &dyn Fn(&str), plan: bool) -> Done<Option<String>> {
    let own = crate::gguf_held::may(a, false);
    resolve_in(model, log, plan, own, &crate::store::cache_root(), &hub::hub_cache(), &Hub::from_env, hub::offline())
}

/// What a run of the GGUF file `file` takes of the disk, for `glyd fit`: the bytes `need` still to download, against those `free` where downloads go.
fn disk_said(file: &str, need: u64, free: Option<u64>) -> String {
    let gb = |n: u64| format!("{:.1} GB", n as f64 / 1e9);
    let after = "a run writes no copy of its weights but the packed one of its level, where that level keeps one";
    match (need, free) {
        (0, _) => format!("glyd: {file} is downloaded already; {after}"),
        (n, Some(f)) if f < n => format!("glyd: {file} is {} to download, and the disk has {} free: not enough. After it {after}", gb(n), gb(f)),
        (n, Some(f)) => format!("glyd: {file} is {} to download, of {} free on the disk; after it {after}", gb(n), gb(f)),
        (n, None) => format!("glyd: {file} is {} to download; after it {after}", gb(n)),
    }
}

/// The snapshot of `repo` in the Hub's cache `cache` that its `refs/main` names (`Hub::pin` writes it once a download is whole), where there is one.
fn pinned(cache: &Path, repo: &str) -> Option<PathBuf> {
    let folder = hub::repo_folder(cache, repo);
    let rev = std::fs::read_to_string(folder.join("refs").join("main")).ok()?;
    let rev = rev.trim();
    let dir = folder.join("snapshots").join(rev);
    (!rev.is_empty() && rev.bytes().all(|b| b.is_ascii_hexdigit()) && dir.is_dir()).then_some(dir)
}

/// `resolve` with the engine's cache `cache`, the Hub's cache `hub_cache` and the Hub `hub` (the environment's, or a test's: made only where it is asked);
/// `offline`: nothing is asked of the network. `own`: the file's blocks may be held as they are, where the model names no level.
#[allow(clippy::too_many_arguments)]
fn resolve_in(
    model: &str,
    log: &dyn Fn(&str),
    plan: bool,
    own: bool,
    cache: &Path,
    hub_cache: &Path,
    hub: &dyn Fn() -> Hub,
    offline: bool,
) -> Done<Option<String>> {
    // (a model of Ollama's store, by its name there: the file its manifest names, read where it is)
    let blob = if crate::others::is_ollama(model) { Some(crate::others::ollama_model(model)?) } else { None };
    let (path, level) = blob.as_ref().map_or_else(|| split_level(model), |(p, level)| (p.as_str(), *level));
    if blob.is_some() {
        log(&format!("glyd: {model} is read from Ollama's folder ({}), which stays as it is", crate::os::tilde(Path::new(path))));
    }
    let own = own && level.is_empty();
    let (path, want) = if Path::new(path).exists() { (path, None) } else { split_quant(path) };
    let made = |p: &Path, repo: Option<&str>| -> Done<Option<String>> {
        let dir = if plan {
            let f = File::open(p)?;
            let label = f.path.file_name().map_or_else(|| "model".into(), |n| shown_name(&n.to_string_lossy()));
            let dir = plan_dir_of(&f.gguf, &label, repo, &cache.join("gguf-plan"), &|t| floats(t.ty, f.data(t).ok()?))?;
            if let Some(types) = quantized(&f.gguf) {
                log(&if own { as_lossy_said(&label, &types) } else { quantized_said(&label, &types) });
            }
            sampling_said(&f.gguf).iter().for_each(|l| log(l));
            dir
        } else {
            materialize_for(p, &cache.join("gguf"), own, log)?
        };
        // (its blocks as they are, where no level is named: noted for the directory, which the planner and the loader read by. The directory of a run that names one is read as any other)
        crate::gguf_held::forget(&dir);
        if own {
            let f = File::open(p)?;
            let (g, (_, _, outs)) = (f.gguf.clone(), read(&f.gguf, &|t| floats(t.ty, f.data(t).ok()?))?);
            crate::gguf_held::note(&dir, Some(f), &g, &outs);
        }
        Ok(Some(format!("{}{level}", dir.display())))
    };
    let p = Path::new(path);
    if p.is_file() && (blob.is_some() || path.to_ascii_lowercase().ends_with(".gguf")) {
        return made(p, None);
    }
    if p.is_dir() {
        if p.join("config.json").exists() {
            return Ok(None);
        }
        let names = ggufs_in(p);
        if names.is_empty() {
            return Ok(None);
        }
        let pick = choose(&names.iter().map(String::as_str).collect::<Vec<_>>(), want)?;
        return made(&p.join(pick), None);
    }
    if !crate::store::looks_like_repo(path) {
        return Ok(None);
    }
    // a repo in the Hub cache (a GGUF-only one has no config.json in its snapshot): its snapshot is the one `refs/main` names, which a download of its files
    // pins (a download that did not left the repo unfound offline: #1019)
    let here = pinned(hub_cache, path);
    if here.as_ref().is_some_and(|d| d.join("config.json").exists()) {
        return Ok(None);
    }
    let names = here.as_deref().map(ggufs_in).unwrap_or_default();
    let from_here = || -> Done<Option<String>> {
        let all: Vec<&str> = names.iter().map(String::as_str).collect();
        let pick = choose(&all, want)?;
        let more = parts_of(&all, pick).map_or(0, |p| p.len() - 1);
        log(&format!("glyd: {path} is GGUF files: {pick}{} downloaded already", if more > 0 { format!(" and its {more} parts") } else { String::new() }));
        made(&here.as_deref().unwrap_or(Path::new("")).join(pick), Some(path))
    };
    if !names.is_empty() {
        // (a file of the quantization named is here, or nothing is to be asked of the network: what is here is what is read, with no word to the Hub. Where
        // no quantization is named the Hub's listing says which file a run takes, as for a repo with one file of several here)
        let named = want.is_some() && choose(&names.iter().map(String::as_str).collect::<Vec<_>>(), want).is_ok();
        if offline || named {
            return from_here();
        }
    }
    if offline {
        return Ok(None);
    }
    // not downloaded: the Hub's listing says whether it is GGUF files (a Hub that does not answer is the usual path's to report, or where files are here, what
    // is here is what is read)
    if plan && hub::look::has_no_gguf(path) {
        return Ok(None);
    }
    let hub = hub();
    let Ok(remote) = hub.list(path, "main") else { return if names.is_empty() { Ok(None) } else { from_here() } };
    let has = |ext: &str| remote.files.iter().any(|e| e.path.ends_with(ext));
    if has(".safetensors") || !has(".gguf") {
        return Ok(None);
    }
    let names: Vec<&str> = remote.files.iter().map(|e| e.path.as_str()).collect();
    let pick = choose(&names, want)?;
    let wanted: Vec<hub::Entry> = parts_of(&names, pick)?.iter().filter_map(|n| remote.files.iter().find(|e| e.path == *n).cloned()).collect();
    if plan {
        let (g, bytes) = hub_headers(&hub, &remote, &wanted)?;
        let label = format!("{path}/{}", base(pick));
        // (a tensor's values where the first part's bytes read hold them: a small one the converter writes first, a rotary's table of frequencies)
        let data = |t: &Tensor| -> Option<Vec<f32>> {
            let start = g.data_offset.checked_add(t.offset)?;
            let end = start.checked_add(t.bytes?)?;
            if t.part != 0 {
                return None;
            }
            if end <= bytes.len() as u64 {
                return floats(t.ty, &bytes[start as usize..end as usize]);
            }
            // (one further on: asked for alone, where it is small)
            (end - start <= 1 << 20).then(|| hub.range(&remote, &wanted[0], start, end).ok()).flatten().and_then(|b| floats(t.ty, &b))
        };
        let dir = plan_dir_of(&g, &label, Some(path), &cache.join("gguf-plan"), &data)?;
        if let Some(types) = quantized(&g) {
            log(&if own { as_lossy_said(&label, &types) } else { quantized_said(&label, &types) });
        }
        sampling_said(&g).iter().for_each(|l| log(l));
        let free = hub::disk_free(&crate::store::existing_ancestor(hub_cache));
        log(&disk_said(base(pick), hub.missing(&remote, &wanted), free));
        crate::gguf_held::forget(&dir);
        if own {
            crate::gguf_held::note(&dir, None, &g, &read(&g, &data)?.2);
        }
        return Ok(Some(format!("{}{level}", dir.display())));
    }
    // (what is to come down: none where the file is in the Hub's cache already, which a second pull or run finds)
    let parts = if wanted.len() > 1 { format!(" and its {} parts", wanted.len() - 1) } else { String::new() };
    match hub.missing(&remote, &wanted) {
        0 => log(&format!("glyd: {path} is GGUF files: {pick}{parts} downloaded already")),
        need => log(&format!("glyd: {path} is GGUF files: downloading {pick}{parts} ({:.1} GB)", need as f64 / 1e9)),
    }
    // (the repo's model card and license files with the parts: #243)
    let wanted: Vec<hub::Entry> = wanted.into_iter().chain(hub::card_files(&remote)).collect();
    let last = std::cell::Cell::new(std::time::Instant::now());
    let snap = hub
        .fetch(&remote, &wanted, &|done, total| {
            if last.get().elapsed().as_secs() >= 5 {
                last.set(std::time::Instant::now());
                log(&format!("glyd: {pick}: {:.1} of {:.1} GB", done as f64 / 1e9, total as f64 / 1e9));
            }
        })
        .map_err(|e| match e {
            hub::HubError::Denied(_) => crate::store::refused(&hub, path, Some(&remote)),
            e => Refusal::from(e),
        })?;
    // (the snapshot is the repo's by name from here on: `Hub::pin`, which a lookup with no network finds it by)
    hub.pin(&remote).map_err(Refusal::from)?;
    log(&crate::license::line(path, &remote.license, &hub.address()));
    made(&snap.join(pick), Some(path))
}

/// `glyd pull MODEL` of a GGUF (see `resolve`; a repo by either name, `ORG/NAME-GGUF:Q4_K_M` or `ORG/NAME-GGUF`): what `glyd run` does with it before it
/// loads, the same file chosen, downloaded with its parts and the repo's card and license files, and decoded into the same 16-bit directory. Some(the
/// line that says what was made, as lossy as the file where it is quantized) where MODEL is a GGUF, None for another model; Err: the run's refusal.
pub fn pull(model: &str, log: &dyn Fn(&str)) -> Done<Option<String>> {
    pull_in(model, log, &crate::store::cache_root(), &hub::hub_cache(), &Hub::from_env, hub::offline())
}

/// `pull` with the engine's cache `cache`, the Hub's cache `hub_cache` and the Hub `hub`; `offline`: nothing is asked of the network.
fn pull_in(model: &str, log: &dyn Fn(&str), cache: &Path, hub_cache: &Path, hub: &dyn Fn() -> Hub, offline: bool) -> Done<Option<String>> {
    let Some(dir) = resolve_in(model, log, false, false, cache, hub_cache, hub, offline)? else { return Ok(None) };
    let dir = Path::new(split_level(&dir).0);
    let file = json::parse(&std::fs::read_to_string(dir.join(SOURCE)).unwrap_or_default())
        .ok()
        .and_then(|v| v.get("file").and_then(J::as_str).map(str::to_string))
        .unwrap_or_else(|| "its GGUF file".into());
    let (name, at) = (split_level(model).0, crate::os::tilde(dir));
    Ok(Some(match quantized_of(&dir.to_string_lossy()) {
        Some(types) => format!("Pulled {name}: {file} ({types}), which glyd run and glyd serve read where it is: as lossy as the file, and no copy of its weights is made ({at} has the model's small files)"),
        None => format!("Pulled {name}: {file}, which glyd run and glyd serve read where it is: no copy of its weights is made ({at} has the model's small files)"),
    }))
}

/// `glyd-engine run|serve|prepare|verify|fit|supports|preflight|costs MODEL` with MODEL a GGUF (see `resolve`): MODEL replaced by its directory (a planning command's has the config alone). Some(exit
/// status) where it is refused, the reason said.
pub fn resolve_args(a: &mut Args) -> Option<i32> {
    let plan = match a.pos.first().map(String::as_str) {
        Some("run" | "serve" | "prepare" | "verify") => false,
        Some("fit" | "supports" | "preflight" | "costs") => true,
        _ => return None,
    };
    let model = a.pos.get(1)?.clone();
    match resolve_for(a, &model, &|s| eprintln!("{s}"), plan) {
        Ok(Some(dir)) => {
            // (fit and serve name the model as it was given, not by the cache's folder)
            if plan {
                crate::plan::note_given_name(&model);
            }
            crate::plan::note_folder(&dir, &model);
            a.pos[1] = dir;
            None
        }
        Ok(None) => None,
        Err(r) => {
            Ui::new().refuse(&r);
            Some(r.code)
        }
    }
}

#[cfg(any(test, feature = "dev"))]
pub mod made;

#[cfg(test)]
pub(crate) mod tests {
    use super::made::{sized_model, Build, TEMPLATE};
    use super::*;

    fn bf16s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    /// A one-layer Qwen3 of hidden 4 (2 heads of 2, one kv head), a vocabulary of the 256 bytes (as the GPT-2 byte-to-unicode map spells them), `<|im_start|>`, `<|im_end|>` and `<think>`.
    pub(crate) fn tiny_qwen3(weights: u32, norm: u32) -> Vec<u8> {
        tiny_parts(weights, norm, 1).remove(0)
    }

    thread_local! {
        // (the values of stored rows and of whole stored tensors that this thread decoded)
        pub(crate) static DECODED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// A Qwen3 whose embedding is stored at Q8_0.
    pub(crate) fn tiny_q8() -> Vec<u8> {
        tiny_model(1, 256, &|name, x| match name == "token_embd.weight" {
            true => (gguf_quant::Q8_0, crate::gguf_held::blocks(gguf_quant::Q8_0, x.len(), &mut (name.len() as u64 * 977))),
            false => (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        })
        .remove(0)
    }

    /// `tiny_qwen3` as the `parts` files of a split: the metadata in the first (which holds no tensors where there are more files), the tensors dealt out to the others.
    fn tiny_parts(weights: u32, norm: u32, parts: usize) -> Vec<Vec<u8>> {
        let ty_bytes = |ty: u32, x: &[f32]| -> Vec<u8> {
            match ty {
                BF16 => bf16s(x),
                F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => unreachable!(),
            }
        };
        tiny_model(parts, 4, &|name, x| {
            let ty = if name.contains("norm") { norm } else { weights };
            (ty, ty_bytes(ty, x))
        })
    }

    /// `tiny_parts` of `hidden` channels, each tensor stored as `stored(its name, its values)` says: its type and its bytes.
    fn tiny_model(parts: usize, hidden: u64, stored: &dyn Fn(&str, &[f32]) -> (u32, Vec<u8>)) -> Vec<Vec<u8>> {
        sized_model(parts, hidden, [2, 1, 2, 8, 0, 128], TEMPLATE, stored)
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-gguf-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_header_is_read_with_its_metadata_and_tensors() {
        let mut b = Build::new();
        b.s("general.architecture", "llama").u32("llama.block_count", 7).f32("x.f", 0.5).ints("x.list", &[-1, 2, 3]).strings("x.names", &["a", "bc"]);
        b.tensor("a.weight", &[64, 3], 1, &[0; 64 * 3 * 2]);
        b.tensor("b.weight", &[32], 2, &[7; 18]);
        let bytes = b.bytes();
        let g = Gguf::parse(&bytes).unwrap();
        assert_eq!((g.version, g.alignment), (3, 32));
        assert_eq!(g.str("general.architecture"), Some("llama"));
        assert_eq!(g.u64("llama.block_count"), Some(7));
        assert_eq!(g.f64("x.f"), Some(0.5));
        assert_eq!(g.get("x.list"), Some(&Value::Array(vec![Value::I(-1), Value::I(2), Value::I(3)])));
        assert_eq!(g.get("x.names").and_then(Value::as_array).map(|a| a.len()), Some(2));
        assert_eq!(g.tensors.len(), 2);
        let a = g.tensor("a.weight").unwrap();
        // (ne is fastest first: 3 rows of 64)
        assert_eq!((a.shape(), a.bytes, a.type_name(), a.offset), (vec![3, 64], Some(384), "F16".to_string(), 0));
        let q = g.tensor("b.weight").unwrap();
        assert_eq!((q.bytes, q.type_name(), q.offset), (Some(18), "Q4_0".to_string(), 384));
        assert_eq!(g.types(), vec![("F16".to_string(), 1), ("Q4_0".to_string(), 1)]);
        assert_eq!(g.data_offset % 32, 0);
        assert_eq!(g.data_offset + 384 + 18, bytes.len() as u64);
    }

    /// A header's record (`Gguf::record`) gives the header back: every key that is not a long list or text with its value, and the tensor table; a
    /// long list is on record by its length and digest and is not in the header read back; a record whose table passes its file's length is refused.
    #[test]
    fn a_recorded_header_is_the_header() {
        let mut b = Build::new();
        b.s("general.architecture", "qwen3").u32("qwen3.block_count", 2).f32("qwen3.rope.freq_base", 1e6).ints("qwen3.some.list", &[3, -1, 2]);
        let long: Vec<String> = (0..RECORD_LIST + 1).map(|i| format!("t{i}")).collect();
        b.strings("tokenizer.ggml.tokens", &long.iter().map(String::as_str).collect::<Vec<_>>());
        b.tensor("token_embd.weight", &[4, 3], BF16, &[0; 24]).tensor("output_norm.weight", &[4], F32, &[0; 16]);
        let g = Gguf::parse(&b.bytes()).unwrap();
        let v = g.record("tiny.gguf", &|_| None);
        let text = serde_json::to_string(&v).unwrap();
        let back = Gguf::from_record(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(back.tensors, g.tensors);
        assert_eq!((back.version, back.alignment, back.data_offset, back.file_len), (g.version, g.alignment, g.data_offset, g.file_len));
        let kept: Vec<(String, Value)> = g.meta.iter().filter(|(k, _)| k != "tokenizer.ggml.tokens").cloned().collect();
        assert_eq!(back.meta, kept);
        let listed = v["meta"].as_array().unwrap().iter().find(|e| e[0] == "tokenizer.ggml.tokens").unwrap();
        assert_eq!(listed[1]["list"], RECORD_LIST + 1);
        assert_eq!(listed[1]["sha256"].as_str().map(str::len), Some(64));
        let mut short = v.clone();
        short["bytes"] = serde_json::json!(g.data_offset + 8);
        assert!(Gguf::from_record(&short).unwrap_err().msg.contains("past the file's"));
        assert!(Gguf::from_record(&serde_json::json!({"meta": []})).is_err());
    }

    #[test]
    fn a_file_of_metadata_alone_may_end_with_its_header() {
        let mut b = Build::new();
        b.s("general.architecture", "llama").u32("split.no", 0);
        let bytes = b.bytes();
        // (the header ends off the alignment, and no padding follows it)
        let header = 24 + b.meta.len() + b.infos.len();
        assert!(header % 32 != 0 && header < bytes.len());
        let g = Gguf::parse(&bytes[..header]).unwrap();
        assert_eq!((g.tensors.len(), g.data_offset, g.u64("split.no")), (0, header as u64, Some(0)));
        // with a tensor the data must be there
        let mut t = Build::new();
        t.tensor("a", &[2], 0, &[0; 8]);
        let bytes = t.bytes();
        assert!(Gguf::parse(&bytes[..bytes.len() - 8 - 1]).is_err());
    }

    #[test]
    fn an_alignment_the_file_names_is_kept() {
        let mut b = Build::new();
        b.alignment = 64;
        b.u32("general.alignment", 64);
        b.tensor("a", &[2], 0, &[0; 8]).tensor("b", &[2], 0, &[0; 8]);
        let g = Gguf::parse(&b.bytes()).unwrap();
        assert_eq!((g.alignment, g.tensor("b").unwrap().offset, g.data_offset % 64), (64, 64, 0));
    }

    #[test]
    fn a_tensor_of_a_type_not_known_is_listed_and_not_read() {
        let mut b = Build::new();
        b.tensor("a", &[2], 99, &[0; 8]);
        let bytes = b.bytes();
        let g = Gguf::parse(&bytes).unwrap();
        assert_eq!((g.tensors[0].bytes, g.tensors[0].type_name()), (None, "type 99".to_string()));
        assert_eq!(unsupported_types(&g), vec![("type 99".to_string(), 1)]);
    }

    #[test]
    fn what_cannot_be_read_is_an_error() {
        let mut b = Build::new();
        b.s("general.architecture", "llama").strings("t", &["a", "b"]);
        b.tensor("a", &[64], 0, &[0; 256]);
        let good = b.bytes();
        assert!(Gguf::parse(&good).is_ok());
        // every cut of the file inside its header (and the data short) is an error, none a panic
        let data = Gguf::parse(&good).unwrap().data_offset as usize;
        for n in 0..data + 255 {
            assert!(Gguf::parse(&good[..n]).is_err(), "{n}");
        }
        let with = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut v = good.clone();
            f(&mut v);
            Gguf::parse(&v).unwrap_err().to_string()
        };
        assert!(with(&|v| v[0] = b'X').contains("not a GGUF"));
        assert!(with(&|v| v[4..8].copy_from_slice(&1u32.to_le_bytes())).contains("version 1"));
        assert!(with(&|v| v[4..8].copy_from_slice(&3u32.to_be_bytes())).contains("big-endian"));
        assert!(with(&|v| v[4..8].copy_from_slice(&9u32.to_le_bytes())).contains("version 9"));
        // counts past what the bytes could hold
        assert!(with(&|v| v[8..16].copy_from_slice(&u64::MAX.to_le_bytes())).contains("more than the header's bytes"));
        assert!(with(&|v| v[16..24].copy_from_slice(&u64::MAX.to_le_bytes())).contains("more than the header's bytes"));
        // a string, or an array, longer than the file
        let mut c = Build::new();
        c.kv("k", 8, u64::MAX.to_le_bytes().to_vec());
        assert!(Gguf::parse(&c.bytes()).unwrap_err().to_string().contains("string"));
        let mut c = Build::new();
        let mut arr = 4u32.to_le_bytes().to_vec();
        arr.extend(u64::MAX.to_le_bytes());
        c.kv("k", 9, arr);
        assert!(Gguf::parse(&c.bytes()).unwrap_err().to_string().contains("array"));
        // a tensor past the data, one off the alignment, a row that is not whole blocks, two of a name
        let mut c = Build::new();
        c.tensor("a", &[64], 0, &[0; 256]);
        let mut bytes = c.bytes();
        bytes.truncate(bytes.len() - 4);
        assert!(Gguf::parse(&bytes).unwrap_err().to_string().contains("past the file's"));
        let mut c = Build::new();
        c.tensor("a", &[31], 2, &[0; 18]);
        assert!(Gguf::parse(&c.bytes()).unwrap_err().to_string().contains("not a multiple of Q4_0's block of 32"));
        let mut c = Build::new();
        c.tensor("a", &[2], 0, &[0; 8]).tensor("a", &[2], 0, &[0; 8]);
        assert!(Gguf::parse(&c.bytes()).unwrap_err().to_string().contains("twice"));
        let mut c = Build::new();
        c.tensor("a", &[2], 0, &[0; 8]).tensor("b", &[2], 0, &[0; 8]);
        // (the second tensor's offset, 32, made 33: its entry ends with the offset)
        let mut bytes = c.bytes();
        let end = Gguf::parse(&bytes).unwrap().data_offset as usize;
        let at = (0..end - 8).rev().find(|&i| bytes[i..i + 8] == 32u64.to_le_bytes()).unwrap();
        bytes[at] = 33;
        assert!(Gguf::parse(&bytes).unwrap_err().to_string().contains("alignment"));
    }

    #[test]
    fn a_header_alone_is_checked_against_the_files_length() {
        let mut b = Build::new();
        b.tensor("a", &[64], 0, &[0; 256]);
        let bytes = b.bytes();
        let data = Gguf::parse(&bytes).unwrap().data_offset as usize;
        assert_eq!(Gguf::parse_header(&bytes[..data], bytes.len() as u64).unwrap().tensors[0].bytes, Some(256));
        assert!(Gguf::parse_header(&bytes[..data], bytes.len() as u64 - 1).is_err());
    }

    #[test]
    fn every_type_of_the_table_has_a_size_that_divides_its_block() {
        for &(id, name, block, size) in TYPES {
            assert!(block >= 1 && size >= 1, "{name}");
            assert_eq!(type_info(id), Some((name, block, size)));
        }
        assert_eq!(type_info(30), Some(("BF16", 1, 2)));
        assert_eq!(type_info(12), Some(("Q4_K", 256, 144)));
        assert_eq!(type_info(31), None);
    }

    #[test]
    fn half_floats_become_f32() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0000, 0.0),
            (0x7bff, 65504.0),
            (0x0001, 2f32.powi(-24)),
            (0x0400, 2f32.powi(-14)),
            (0x03ff, 1023.0 * 2f32.powi(-24)),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn tensors_are_named_as_hugging_face_names_them() {
        let g = Gguf::parse(&tiny_qwen3(BF16, F32)).unwrap();
        let (_, _, outs) = read(&g, &|_| None).unwrap();
        let name = |gguf: &str| outs.iter().find(|o| g.tensors[o.src].name == gguf).map(|o| o.name.as_str());
        assert_eq!(name("token_embd.weight"), Some("model.embed_tokens.weight"));
        assert_eq!(name("blk.0.attn_q_norm.weight"), Some("model.layers.0.self_attn.q_norm.weight"));
        assert_eq!(name("blk.0.ffn_down.weight"), Some("model.layers.0.mlp.down_proj.weight"));
        assert_eq!(name("blk.0.attn_output.weight"), Some("model.layers.0.self_attn.o_proj.weight"));
        assert_eq!(name("output_norm.weight"), Some("model.norm.weight"));
    }

    /// A Qwen3 GGUF becomes a directory the engine's own readers read: the config, the tokenizer, the chat template and the weights, each as it is in the file.
    #[test]
    fn a_qwen3_gguf_becomes_a_checkpoint_directory() {
        let dir = temp("qwen3");
        let file = dir.join("tiny-BF16.gguf");
        std::fs::write(&file, tiny_qwen3(BF16, F32)).unwrap();
        let g = File::open(&file).unwrap();
        let d = g.gguf.description().unwrap();
        assert_eq!(
            (d.arch.as_str(), d.layers, d.heads, d.kv_heads, d.head_dim, d.ffn, d.context, d.hidden),
            ("qwen3", Some(1), Some(2), Some(1), Some(2), Some(8), Some(128), Some(4))
        );
        drop(g);
        let out = materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        let c = crate::weights::Config::load(&out).unwrap();
        assert_eq!(
            (c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim, c.inter, c.vocab, c.max_pos, c.tie, c.eos.clone()),
            (4, 1, 2, 1, 2, 8, 261, 128, true, vec![259])
        );
        assert_eq!((c.rope_theta, c.eps), (1_000_000.0, 1e-6));
        // the weights, under Hugging Face's names, in bf16 as the file has them (the norms were F32 holding bf16 values)
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        let mut norm = [0u16; 4];
        ck.read_bf16("model.norm.weight", &mut norm).unwrap();
        assert_eq!(norm.map(|b| f32::from_bits((b as u32) << 16)), [1.0, 2.0, 0.5, 4.0]);
        let mut q = [0u16; 16];
        ck.read_bf16("model.layers.0.self_attn.q_proj.weight", &mut q).unwrap();
        assert_eq!(q.map(|b| f32::from_bits((b as u32) << 16)), core::array::from_fn(|i| (i as f32 + 1.0) * 0.25));
        assert_eq!(ck.get("model.embed_tokens.weight").unwrap().1.shape, vec![261, 4]);
        assert!(ck.get("lm_head.weight").is_none());
        // the tokenizer and the chat template
        let tok = crate::tok::Tok::load(&out).unwrap();
        // ("he" and "hel" are the file's merges "h e" and "he l")
        assert_eq!(tok.encode("hel").unwrap(), vec![257]);
        let ids = tok.encode("<|im_start|>hel").unwrap();
        assert_eq!(ids, vec![258, 257]);
        assert_eq!(tok.decode(&ids).unwrap(), "<|im_start|>hel");
        let chat = crate::chat::Chat::load(&out).unwrap().unwrap();
        assert_eq!(chat.render(&[crate::chat::Message::new("user", "hi")], false, None).unwrap(), "<|im_start|>user\nhi<|im_end|>\n");
        // a second call finds the directory
        assert_eq!(materialize(&file, &dir.join("cache"), &|_| {}).unwrap(), out);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #917: a copy of a file of the Hub's cache records the file's repo in its `gguf-source.json`, so that `glyd rm REPO` and `glyd ls` know it once the
    /// repo's files are gone; a copy made before (no repo in its record) is still the file's own, kept and given its repo, not decoded again. A file
    /// elsewhere records none.
    #[test]
    fn a_copy_records_the_hub_repo_of_its_file() {
        let dir = temp("repo-record");
        let snap = dir.join("hub/models--nvidia--Tiny-GGUF/snapshots/0123abcd");
        std::fs::create_dir_all(&snap).unwrap();
        let file = snap.join("tiny-BF16.gguf");
        std::fs::write(&file, tiny_qwen3(BF16, F32)).unwrap();
        let out = materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        let record = |d: &Path| json::parse(&std::fs::read_to_string(d.join(SOURCE)).unwrap()).unwrap();
        assert_eq!(record(&out).get("repo").and_then(J::as_str), Some("nvidia/Tiny-GGUF"));
        assert_eq!(record(&out).get("file").and_then(J::as_str), Some("tiny-BF16.gguf"));
        // (a copy made by an earlier glyd: its record without the repo)
        let old: Vec<(String, J)> = match record(&out) {
            J::Object(o) => o.into_iter().filter(|(k, _)| k != "repo").collect(),
            _ => unreachable!(),
        };
        std::fs::write(out.join(SOURCE), json::to_python(&J::Object(old), 2)).unwrap();
        std::fs::write(out.join("marker"), b"kept").unwrap();
        assert_eq!(materialize(&file, &dir.join("cache"), &|_| {}).unwrap(), out);
        assert!(out.join("marker").exists(), "the earlier copy is kept, not decoded again");
        assert_eq!(record(&out).get("repo").and_then(J::as_str), Some("nvidia/Tiny-GGUF"));
        // a file that is not in the Hub's cache
        let mine = dir.join("mine/tiny-BF16.gguf");
        std::fs::create_dir_all(mine.parent().unwrap()).unwrap();
        std::fs::copy(&file, &mine).unwrap();
        let out = materialize(&mine, &dir.join("cache2"), &|_| {}).unwrap();
        assert_eq!(record(&out).get("repo"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #243: a decoded copy keeps its release's LICENSE, use policy and NOTICE files: those at the top of the file's snapshot in the Hub's cache (a
    /// quantization's file may be in a folder of it), or beside a file elsewhere; a copy made before they were kept is given them at its next use, and is
    /// not decoded again. The model card is not one of them.
    #[test]
    fn a_decoded_copy_keeps_the_releases_license_files() {
        let dir = temp("license");
        let snap = dir.join("hub/models--org--Tiny-GGUF/snapshots/0123abcd");
        std::fs::create_dir_all(snap.join("BF16")).unwrap();
        std::fs::write(snap.join("LICENSE"), "the terms").unwrap();
        std::fs::write(snap.join("NOTICE.txt"), "notices").unwrap();
        std::fs::write(snap.join("README.md"), "---\nlicense: other\n---\n").unwrap();
        let file = snap.join("BF16/tiny-BF16.gguf");
        std::fs::write(&file, tiny_qwen3(BF16, F32)).unwrap();
        let out = materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        assert_eq!(std::fs::read_to_string(out.join("LICENSE")).unwrap(), "the terms");
        assert!(out.join("NOTICE.txt").exists() && !out.join("README.md").exists());
        // (a copy made before: given them, kept as it is)
        std::fs::remove_file(out.join("LICENSE")).unwrap();
        std::fs::write(out.join("marker"), "kept").unwrap();
        assert_eq!(materialize(&file, &dir.join("cache"), &|_| {}).unwrap(), out);
        assert!(out.join("LICENSE").exists() && out.join("marker").exists());
        // a file that is not in the Hub's cache: the license files beside it
        let mine = dir.join("mine/tiny-BF16.gguf");
        std::fs::create_dir_all(mine.parent().unwrap()).unwrap();
        std::fs::copy(&file, &mine).unwrap();
        std::fs::write(dir.join("mine/USE_POLICY.md"), "the policy").unwrap();
        let out = materialize(&mine, &dir.join("cache2"), &|_| {}).unwrap();
        assert!(out.join("USE_POLICY.md").exists() && !out.join("LICENSE").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_f32_weight_that_is_not_a_bf16_value_is_refused_and_nothing_is_left() {
        let dir = temp("f32");
        let file = dir.join("tiny-F32.gguf");
        // (F32 weights: 0.1 has more than 8 bits of significand)
        let mut bytes = tiny_qwen3(F32, F32);
        let g = Gguf::parse(&bytes).unwrap();
        let at = (g.data_offset + g.tensor("blk.0.attn_q.weight").unwrap().offset) as usize;
        bytes[at..at + 4].copy_from_slice(&0.1f32.to_le_bytes());
        std::fs::write(&file, bytes).unwrap();
        let e = materialize(&file, &dir.join("cache"), &|_| {}).unwrap_err().to_string();
        assert!(e.contains("F32 tensor blk.0.attn_q.weight is not exactly bf16"), "{e}");
        assert_eq!(std::fs::read_dir(dir.join("cache")).unwrap().count(), 0);
        // the same file with bf16 values in its F32 weights is read
        std::fs::write(&file, tiny_qwen3(F32, F32)).unwrap();
        assert!(materialize(&file, &dir.join("cache"), &|_| {}).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_files_part_of_the_disk_is_said() {
        let said = |need, free| disk_said("m.gguf", need, free);
        assert!(said(42_680_000_000, Some(83_000_000_000))
            .starts_with("glyd: m.gguf is 42.7 GB to download, of 83.0 GB free on the disk; after it a run writes no copy"));
        assert!(said(42_680_000_000, Some(42_000_000_000)).contains("42.0 GB free: not enough"));
        assert!(said(42_680_000_000, None).starts_with("glyd: m.gguf is 42.7 GB to download; after"));
        assert!(said(0, Some(1)).starts_with("glyd: m.gguf is downloaded already; a run"));
    }

    #[test]
    fn a_gguf_of_types_not_decoded_is_refused_naming_them() {
        let dir = temp("quant");
        let file = dir.join("tiny-TQ2_0.gguf");
        let mut b = Build::new();
        b.s("general.architecture", "qwen3");
        b.tensor("token_embd.weight", &[32, 2], 8, &[0; 68]).tensor("blk.0.attn_norm.weight", &[4], 0, &[0; 16]).tensor(
            "blk.0.attn_q.weight",
            &[256],
            35,
            &[0; 66],
        );
        b.tensor("blk.0.attn_k.weight", &[256], 35, &[0; 66]).tensor("blk.0.attn_v.weight", &[256], 34, &[0; 54]).tensor("x", &[4], 77, &[0; 4]);
        std::fs::write(&file, b.bytes()).unwrap();
        let e = materialize(&file, &dir.join("cache"), &|_| {}).unwrap_err();
        assert_eq!(e.code, crate::ui::CANNOT);
        let e = e.to_string();
        // (the Q8_0 tensor is one it decodes: not in the list)
        assert!(
            e.contains("TQ2_0 (2 tensors), TQ1_0 (1 tensors), type 77 (1 tensors), which the engine does not decode") && e.contains(gguf_quant::NAMES),
            "{e}"
        );
        assert!(!dir.join("cache").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A release's tensor of heads that the file stores as parts each filling its own columns (`Op::Block`), worked by hand: two heads, each of two query
    /// rows that read the first three columns and one gate row that reads the last two. Stored: the queries [4, 3] and the gate [2, 2], each head's rows
    /// in turn. The release's rows are each head's query rows then its gate row, every part's values in its own columns and zeros in the others. A part
    /// that would run past the release's columns is refused.
    #[test]
    fn parts_that_each_fill_their_own_columns_are_joined_with_zeros_between() {
        let dir = temp("blocks");
        let q: Vec<f32> = (1..=12).map(|x| x as f32).collect();
        let gate = [-1.0f32, -2.0, -3.0, -4.0];
        let mut b = Build::new();
        b.s("general.architecture", "x").tensor("q", &[3, 4], BF16, &bf16s(&q)).tensor("gate", &[2, 2], BF16, &bf16s(&gate));
        let file = dir.join("blocks.gguf");
        std::fs::write(&file, b.bytes()).unwrap();
        let f = File::open(&file).unwrap();
        let piece = |src: usize, rows: u64, col: u64, cols: u64| gguf_arch::Piece { src, rows, turned: false, col, cols };
        let rows = |o: &Out| -> Done<Vec<Vec<f32>>> {
            let mut got = Vec::new();
            rows_of(&f, o, &mut |r, _| {
                got.push(r.to_vec());
                Ok(())
            })?;
            Ok(got)
        };
        let o = Out::of_parts("w".into(), vec![piece(0, 2, 0, 3), piece(1, 1, 3, 2)], 6, 5);
        let want: Vec<Vec<f32>> = [
            [1.0, 2.0, 3.0, 0.0, 0.0],
            [4.0, 5.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, -2.0],
            [7.0, 8.0, 9.0, 0.0, 0.0],
            [10.0, 11.0, 12.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -3.0, -4.0],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        assert_eq!(rows(&o).unwrap(), want);
        // (the gate first in the columns, the queries after it: the same rows, each part's values moved to its own columns)
        let o = Out::of_parts("w".into(), vec![piece(0, 2, 2, 3), piece(1, 1, 0, 2)], 6, 5);
        let got = rows(&o).unwrap();
        assert_eq!((&got[0], &got[2], &got[5]), (&vec![0.0, 0.0, 1.0, 2.0, 3.0], &vec![-1.0, -2.0, 0.0, 0.0, 0.0], &vec![-3.0, -4.0, 0.0, 0.0, 0.0]));
        // (the gate's columns past the release's five)
        let o = Out::of_parts("w".into(), vec![piece(0, 2, 0, 3), piece(1, 1, 4, 2)], 6, 5);
        assert!(rows(&o).unwrap_err().what.contains("gate"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The IQ types decoded are quantized types like the others: a file of them is said to be quantized, naming them, and none of its tensors is refused.
    #[test]
    fn a_gguf_of_iq_types_is_said_quantized() {
        let mut b = Build::new();
        b.s("general.architecture", "qwen3");
        b.tensor("blk.0.attn_q.weight", &[256], 23, &[0; 136]).tensor("blk.0.attn_k.weight", &[32], 20, &[0; 18]);
        b.tensor("blk.0.attn_v.weight", &[256], 18, &[0; 98]).tensor("blk.0.attn_output.weight", &[256], 21, &[0; 110]);
        b.tensor("blk.0.ffn_gate.weight", &[256], 16, &[0; 66]).tensor("blk.0.ffn_up.weight", &[256], 17, &[0; 74]);
        b.tensor("blk.0.ffn_down.weight", &[256], 22, &[0; 82]).tensor("blk.1.ffn_gate.weight", &[256], 19, &[0; 50]);
        b.tensor("blk.1.ffn_up.weight", &[256], 29, &[0; 56]);
        let g = Gguf::parse(&b.bytes()).unwrap();
        assert_eq!(
            quantized(&g).as_deref(),
            Some(
                "IQ4_XS (1 tensors), IQ4_NL (1 tensors), IQ3_XXS (1 tensors), IQ3_S (1 tensors), IQ2_XXS (1 tensors), IQ2_XS (1 tensors), IQ2_S (1 tensors), \
                 IQ1_S (1 tensors), IQ1_M (1 tensors)"
            )
        );
        assert!(unsupported_types(&g).is_empty());
    }

    /// Bytes for a test's quantized blocks: a fixed sequence, the half floats in them (the two bytes at each of `halves` in a block of `size`) made finite.
    fn block_bytes(seed: u64, blocks: usize, size: usize, halves: &[usize]) -> Vec<u8> {
        let mut x = seed;
        let mut b: Vec<u8> = (0..blocks * size)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 56) as u8
            })
            .collect();
        for block in b.chunks_exact_mut(size) {
            for &at in halves {
                block[at + 1] = block[at + 1] & 0x80 | 0x38 | block[at + 1] & 3;
            }
        }
        b
    }

    /// A quantized file, a type a tensor (#177): every quantized tensor of the directory it becomes is the values `gguf_quant` decodes from its blocks,
    /// rounded to bf16, at the release's names and shapes; the tensors the file keeps in F32 are as they were; and the file's types are said, kept in the directory and found again by `quantized_of`.
    #[test]
    fn a_quantized_gguf_becomes_a_checkpoint_of_its_decoded_values() {
        use crate::gguf_quant as q;
        let dir = temp("quantized");
        let file = dir.join("tiny-Q4_K_M.gguf");
        // (name, type, where a block's half floats are)
        let kinds: [(&str, u32, &[usize]); 6] = [
            ("token_embd.weight", q::Q4_K, &[0, 2]),
            ("blk.0.attn_q.weight", q::Q6_K, &[208]),
            ("blk.0.attn_k.weight", q::Q5_K, &[0, 2]),
            ("blk.0.attn_v.weight", q::Q8_0, &[0]),
            ("blk.0.ffn_gate.weight", q::Q4_0, &[0]),
            ("blk.0.ffn_up.weight", q::Q5_1, &[0, 2]),
        ];
        let bytes = tiny_model(1, 256, &|name, x| match kinds.iter().find(|k| k.0 == name) {
            Some(&(_, ty, halves)) => {
                let (values, size) = q::block(ty).unwrap();
                (ty, block_bytes(ty as u64, x.len() / values, size, halves))
            }
            None => (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
        })
        .remove(0);
        std::fs::write(&file, &bytes).unwrap();
        let said = std::cell::RefCell::new(Vec::new());
        let out = materialize(&file, &dir.join("cache"), &|l| said.borrow_mut().push(l.to_string())).unwrap();
        let types = "Q4_K (1 tensors), Q6_K (1 tensors), Q5_K (1 tensors), Q8_0 (1 tensors), Q4_0 (1 tensors), Q5_1 (1 tensors)";
        assert!(
            said.borrow()[0].contains(types)
                && said.borrow()[0].contains("as lossy as the file")
                && said.borrow()[1].contains("tiny-Q4_K_M.gguf's weights are decoded as they are loaded"),
            "{said:?}"
        );
        assert_eq!(quantized_of(&out.to_string_lossy()).as_deref(), Some(types));
        assert_eq!(quantized_of(&format!("{}:kestrel", out.display())).as_deref(), Some(types));
        let g = Gguf::parse(&bytes).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        let hf = [
            ("token_embd.weight", "model.embed_tokens.weight", vec![261, 256]),
            ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", vec![4, 256]),
            ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", vec![2, 256]),
            ("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight", vec![2, 256]),
            ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight", vec![8, 256]),
            ("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight", vec![8, 256]),
        ];
        for (name, hf, shape) in hf {
            let t = g.tensor(name).unwrap();
            let at = (g.data_offset + t.offset) as usize;
            let mut want = Vec::new();
            assert!(q::dequantize(t.ty, &bytes[at..at + t.bytes.unwrap() as usize], &mut want), "{name}");
            assert_eq!(ck.get(hf).unwrap().1.shape, shape, "{hf}");
            let mut got = vec![0u16; want.len()];
            ck.read_bf16(hf, &mut got).unwrap();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // (the nearest bf16: no other is nearer, and the value is not cut toward zero)
                let (v, w) = (f32::from_bits((*g as u32) << 16) as f64, *w as f64);
                let step = f32::from_bits(((*g as u32) << 16) + 0x10000) as f64 - v;
                assert!((v - w).abs() <= step.abs() / 2.0, "{hf}: value {i} is {v:e}, the file's {w:e}");
            }
            assert!(want.iter().any(|w| w.to_bits() & 0xffff != 0), "{name}: nothing to round");
        }
        // a vector the file keeps in F32 is the file's
        let mut norm = [0u16; 256];
        ck.read_bf16("model.norm.weight", &mut norm).unwrap();
        assert_eq!(norm[..4].iter().map(|b| f32::from_bits((*b as u32) << 16)).collect::<Vec<_>>(), [1.0, 2.0, 0.5, 4.0]);
        // a second call finds the directory, and says what the file is again
        assert_eq!(materialize(&file, &dir.join("cache"), &|l| said.borrow_mut().push(l.to_string())).unwrap(), out);
        assert!(said.borrow().last().unwrap().contains("holds quantized weights"));
        // a planning directory of the same file says it too, and is not a 16-bit file's of the same model
        let plan = plan_dir(&g, "tiny-Q4_K_M.gguf", &dir.join("plan"), &|_| None).unwrap();
        assert_eq!(quantized_of(&plan.to_string_lossy()).as_deref(), Some(types));
        let (text, j) = crate::quality::fit_block(&plan.to_string_lossy(), &["penguin"]);
        assert!(text.contains("penguin") && text.contains("as lossy as the file, not the release's weights") && j["penguin"]["lossless"] == false, "{text}");
        let plain = Gguf::parse(&tiny_model(1, 256, &|_, x| (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect())).remove(0)).unwrap();
        let plain = plan_dir(&plain, "tiny-Q4_K_M.gguf", &dir.join("plan"), &|_| None).unwrap();
        assert!(plain != plan && quantized_of(&plain.to_string_lossy()).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_nearest_bf16_is_the_nearest() {
        let f = |b: u32| bf16_nearest(f32::from_bits(b));
        assert_eq!((f(0x3f80_0000), f(0x3f80_7fff), f(0x3f80_8001), f(0xbf80_8001)), (0x3f80, 0x3f80, 0x3f81, 0xbf81));
        // (a tie goes to the even one; a carry goes into the exponent)
        assert_eq!((f(0x3f80_8000), f(0x3f81_8000), f(0x3fff_ffff)), (0x3f80, 0x3f82, 0x4000));
        // (the largest finite value stays finite; an infinity and a NaN are themselves)
        assert_eq!((f(0x7f7f_ffff), f(0x7f80_0000), f(0x7fc0_0001), f(0)), (0x7f7f, 0x7f80, 0x7fc0, 0));
    }

    /// R3a (#136): a GGUF maps to the same description as a Hugging Face checkpoint. The config.json its metadata makes describes (the description builder of
    /// src/runtime/describe.rs, as a Hub download's does), and the tensors that description reads are the GGUF's own under their Hugging Face names, all of them.
    #[test]
    fn a_gguf_has_the_description_of_its_hugging_face_twin() {
        let g = Gguf::parse(&tiny_qwen3(BF16, F32)).unwrap();
        let config: serde_json::Value = serde_json::from_str(&config_json(&g, &g.description().unwrap()).unwrap()).unwrap();
        let d = crate::runtime::describe::describe(&config).unwrap_or_else(|e| panic!("{}", e.msg));
        let (_, _, outs) = read(&g, &|_| None).unwrap();
        let mapped: std::collections::BTreeSet<String> = outs.iter().map(|o| o.name.clone()).collect();
        assert_eq!((d.names(), outs.len()), (mapped, g.tensors.len()));
        assert_eq!(d.desc.blocks.len(), 2 * config["num_hidden_layers"].as_u64().unwrap() as usize);
    }

    #[test]
    fn another_architecture_is_described_and_refused_by_name() {
        let mut b = Build::new();
        b.s("general.architecture", "gemma3").u32("gemma3.block_count", 26).tensor("token_embd.weight", &[8, 4], 0, &[0; 128]);
        let g = Gguf::parse(&b.bytes()).unwrap();
        let d = g.description().unwrap();
        assert_eq!((d.arch.as_str(), d.layers), ("gemma3", Some(26)));
        assert!(config_json(&g, &d).unwrap_err().to_string().contains("GGUF architecture gemma3"));
    }

    #[test]
    fn the_file_to_run_is_the_unquantized_one() {
        let choose = |names: &[&'static str]| super::choose(names, None);
        assert_eq!(choose(&["m-Q4_K_M.gguf", "m-BF16.gguf", "m-F16.gguf", "README.md"]).unwrap(), "m-BF16.gguf");
        assert_eq!(choose(&["m-Q4_K_M.gguf", "m-F16.gguf", "m-F32.gguf"]).unwrap(), "m-F32.gguf");
        assert_eq!(choose(&["only.gguf"]).unwrap(), "only.gguf");
        assert_eq!(choose(&["mmproj-F16.gguf", "m-BF16.gguf"]).unwrap(), "m-BF16.gguf");
        // with no 16-bit file, the quantized one nearest the release; one named by its quantization is that one
        assert_eq!(choose(&["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-IQ4_XS.gguf"]).unwrap(), "m-Q8_0.gguf");
        assert_eq!(choose(&["m-Q4_0.gguf", "m.Q4_K_M.gguf", "m-Q4_K_S.gguf"]).unwrap(), "m.Q4_K_M.gguf");
        assert_eq!(super::choose(&["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-BF16.gguf"], Some("q4_k_m")).unwrap(), "m-Q4_K_M.gguf");
        assert_eq!(super::choose(&["m-QAD-Q4_0.gguf", "m-Q4_K_M.gguf"], Some("Q4_0")).unwrap(), "m-QAD-Q4_0.gguf");
        let e = super::choose(&["m-Q4_K_M.gguf", "m-Q8_0.gguf"], Some("Q6_K")).unwrap_err().to_string();
        assert!(e.contains("none of the GGUF files here is Q6_K (m-Q4_K_M.gguf, m-Q8_0.gguf)"), "{e}");
        assert_eq!(choose(&["m-IQ4_XS.gguf", "m-NVFP4.gguf", "m-Q3_K_M.gguf"]).unwrap(), "m-IQ4_XS.gguf");
        assert_eq!(choose(&["m-UD-IQ3_XXS-00001-of-00002.gguf", "m-UD-IQ3_XXS-00002-of-00002.gguf", "m-IQ3_M.gguf"]).unwrap(), "m-IQ3_M.gguf");
        assert_eq!(choose(&["m-UD-IQ1_S.gguf", "m-UD-IQ1_M.gguf", "m-IQ2_XXS.gguf"]).unwrap(), "m-IQ2_XXS.gguf");
        let e = choose(&["m-TQ2_0.gguf", "m-NVFP4.gguf"]).unwrap_err().to_string();
        assert!(e.contains("m-TQ2_0.gguf, m-NVFP4.gguf") && e.contains("picks by its name"), "{e}");
        assert_eq!(
            ["m-Q4_K_M.gguf", "a/m.BF16.gguf", "m-Q5_K_M-00001-of-00002.gguf", "Qwen3-8B-q8_0.gguf", "m-IQ4_XS.gguf", "model.gguf", "m-8b.gguf"].map(quant_of),
            [Some("q4_k_m"), Some("bf16"), Some("q5_k_m"), Some("q8_0"), Some("iq4_xs"), None, None].map(|q| q.map(String::from))
        );
        assert_eq!(split_quant("org/m-GGUF:Q4_K_M"), ("org/m-GGUF", Some("Q4_K_M")));
        assert_eq!(
            (split_quant("org/m-GGUF"), split_quant("qwen3:8b"), split_quant("m:kestrel")),
            (("org/m-GGUF", None), ("qwen3:8b", None), ("m:kestrel", None))
        );
        // the words a repo puts before a quantization name the file too
        assert_eq!(split_quant("org/m-GGUF:UD-Q4_K_XL"), ("org/m-GGUF", Some("UD-Q4_K_XL")));
        assert_eq!((split_quant("m:some-8b"), split_quant("dir:a/m-Q4_0")), (("m:some-8b", None), ("dir:a/m-Q4_0", None)));
        let names = ["m-UD-Q4_K_M.gguf", "m-Q4_K_M.gguf", "m-UD-Q4_K_XL.gguf", "INT4/m-INT4-Q4_K.gguf"];
        let named = |w: &'static str| super::choose(&names, Some(w)).unwrap();
        assert_eq!((named("UD-Q4_K_M"), named("ud-q4_k_xl"), named("Q4_K_XL")), ("m-UD-Q4_K_M.gguf", "m-UD-Q4_K_XL.gguf", "m-UD-Q4_K_XL.gguf"));
        assert_eq!(named("INT4-Q4_K"), "INT4/m-INT4-Q4_K.gguf");
        assert!(super::choose(&["m-Q4_K_M.gguf"], Some("UD-Q4_K_M")).is_err());
        assert!(super::choose(&["mud-Q4_K_M.gguf"], Some("UD-Q4_K_M")).is_err());
        // a draft head, a picture reader or an importance matrix beside a model is not the model
        assert_eq!(choose(&["MTP/mtp-m-BF16.gguf", "dflash-m-BF16.gguf", "imatrix-BF16.gguf", "m-UD-Q4_K_XL.gguf"]).unwrap(), "m-UD-Q4_K_XL.gguf");
        assert_eq!(choose(&["dflash-m-INT4-Q4_K.gguf", "m-INT4-Q4_K.gguf"]).unwrap(), "m-INT4-Q4_K.gguf");
        // a split's last part kept once for all the quantizations
        let table = ["m-A-Q3_K-00001-of-00002.gguf", "ngram/m-ngram-BF16.gguf", "ngram/m-ngram-Q8_0.gguf", "ngram/other-ngram-Q8_0.gguf"];
        assert_eq!(choose(&table).unwrap(), table[0]);
        assert_eq!(parts_of(&table, table[0]).unwrap(), vec![table[0], table[2]]);
        assert_eq!(parts_of(&["m-BF16-00001-of-00002.gguf", table[1], table[2]], "m-BF16-00001-of-00002.gguf").unwrap()[1], table[1]);
        assert!(parts_of(&["m-Q3_K-00001-of-00003.gguf", table[2]], "m-Q3_K-00001-of-00003.gguf").is_err());
        assert!(parts_of(&["m-Q3_K-00001-of-00002.gguf", table[3]], "m-Q3_K-00001-of-00002.gguf").is_err());
        // a split is its first part, and every part must be there
        let split = ["BF16/m-BF16-00002-of-00002.gguf", "BF16/m-BF16-00001-of-00002.gguf", "m-Q4_K_M.gguf"];
        assert_eq!(choose(&split).unwrap(), "BF16/m-BF16-00001-of-00002.gguf");
        assert_eq!(parts_of(&split, "BF16/m-BF16-00001-of-00002.gguf").unwrap(), vec!["BF16/m-BF16-00001-of-00002.gguf", "BF16/m-BF16-00002-of-00002.gguf"]);
        let e = choose(&["BF16/m-BF16-00001-of-00003.gguf", "BF16/m-BF16-00003-of-00003.gguf"]).unwrap_err().to_string();
        assert!(e.contains("part 2 of 3 of the split GGUF") && e.contains("is missing"), "{e}");
        // (a model in one file before the same in parts)
        assert_eq!(choose(&["m-BF16-00001-of-00002.gguf", "m-BF16-00002-of-00002.gguf", "x-BF16.gguf"]).unwrap(), "x-BF16.gguf");
        assert_eq!(split_of("a-b-00002-of-00004.gguf"), Some(("a-b", 2, 4)));
        assert_eq!(split_of("a-00005-of-00004.gguf"), None);
        assert_eq!(split_of("a-of-b.gguf"), None);
        assert_eq!(split_of("model-0001-of-0004.gguf"), None);
        assert_eq!(split_name("a-b", 2, 4), "a-b-00002-of-00004.gguf");
    }

    /// A real GGUF of a Qwen3 against the model's own checkpoint: `GLYD_TEST_GGUF` a BF16 GGUF file, `GLYD_TEST_CKPT` the Hugging Face directory it was made from (`cargo test gguf_against_the_checkpoint
    /// -- --ignored`). Every tensor's bytes are the checkpoint's; the config is the checkpoint's; the tokenizer encodes and decodes as the checkpoint's does; the chat template renders as its.
    #[test]
    #[ignore = "needs GLYD_TEST_GGUF and GLYD_TEST_CKPT"]
    fn gguf_against_the_checkpoint() {
        let (Some(gguf), Some(ckpt)) = (std::env::var_os("GLYD_TEST_GGUF"), std::env::var_os("GLYD_TEST_CKPT")) else {
            panic!("set GLYD_TEST_GGUF and GLYD_TEST_CKPT")
        };
        let (ckpt, root) = (PathBuf::from(ckpt), temp("real"));
        let out = materialize(Path::new(&gguf), &root, &|m| eprintln!("{m}")).unwrap();
        let (a, b) = (glyd_gpu::safetensors::Checkpoint::open(&out).unwrap(), glyd_gpu::safetensors::Checkpoint::open(&ckpt).unwrap());
        let mut names: Vec<&str> = a.names().collect();
        names.sort();
        let mut want: Vec<&str> = b.names().collect();
        // (a tied model's checkpoint may carry lm_head.weight as a copy)
        want.retain(|n| *n != "lm_head.weight" || a.get(n).is_some());
        want.sort();
        assert_eq!(names, want);
        for n in &names {
            let ((_, x), (_, y)) = (a.get(n).unwrap(), b.get(n).unwrap());
            assert_eq!((&x.dtype, &x.shape), (&y.dtype, &y.shape), "{n}");
            assert!(a.read(n).unwrap() == b.read(n).unwrap(), "{n}: the bytes differ");
        }
        eprintln!("{} tensors, every byte the checkpoint's", names.len());
        let (c, d) = (crate::weights::Config::load(&out).unwrap(), crate::weights::Config::load(&ckpt).unwrap());
        let shape = |c: &crate::weights::Config| {
            format!("{:?}", (c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim, c.inter, c.vocab, c.eps, c.rope_theta, c.max_pos, c.tie))
        };
        assert_eq!(shape(&c), shape(&d));
        let (t, u) = (crate::tok::Tok::load(&out).unwrap(), crate::tok::Tok::load(&ckpt).unwrap());
        let texts = [
            "Hello, world!",
            "  leading and trailing  ",
            "The quick brown fox jumps over the lazy dog. It's 3.14159 and 1,000,000!",
            "fn main() {\n    println!(\"hi\");\n}\n\n\n",
            "日本語のテキスト、中文,한국어 and emoji 🎉🚀",
            "e\u{301} vs é, tabs\t\tand\r\nCRLF",
            "<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think>",
            "1234567890 ab12cd34",
        ];
        for text in texts {
            let ids = u.encode(text).unwrap();
            assert_eq!(t.encode(text).unwrap(), ids, "{text:?}");
            assert_eq!(t.decode(&ids).unwrap(), u.decode(&ids).unwrap(), "{text:?}");
        }
        assert_eq!(t.added_ids(), u.added_ids());
        let (x, y) = (crate::chat::Chat::load(&out).unwrap().unwrap(), crate::chat::Chat::load(&ckpt).unwrap().unwrap());
        let conv = [
            crate::chat::Message::new("system", "Be brief."),
            crate::chat::Message::new("user", "Hi"),
            crate::chat::Message::new("assistant", "Hello."),
            crate::chat::Message::new("user", "Bye"),
        ];
        for think in [None, Some(false)] {
            assert_eq!(x.render(&conv, true, think).unwrap(), y.render(&conv, true, think).unwrap());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The headers of real GGUF files (`GLYD_TEST_GGUF_HEADERS`: a directory of `NAME.head`, the file's first bytes, with `NAME.size`, its length): each parses and is described.
    #[test]
    #[ignore = "needs GLYD_TEST_GGUF_HEADERS"]
    fn real_headers_parse_and_are_described() {
        let dir = PathBuf::from(std::env::var_os("GLYD_TEST_GGUF_HEADERS").expect("set GLYD_TEST_GGUF_HEADERS"));
        let mut heads: Vec<PathBuf> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "head")).collect();
        heads.sort();
        assert!(!heads.is_empty());
        for p in &heads {
            let len: u64 = std::fs::read_to_string(p.with_extension("size")).unwrap().trim().parse().unwrap();
            let g = Gguf::parse_header(&std::fs::read(p).unwrap(), len).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let d = g.description().unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let types: Vec<String> = g.types().iter().map(|(t, n)| format!("{t}x{n}")).collect();
            eprintln!(
                "{:<70} v{} {:<10} layers {:?} hidden {:?} heads {:?}/{:?} experts {:?} vocab {:?} {:?}/{:?} tensors {} [{}]",
                p.file_stem().unwrap().to_string_lossy().chars().take(70).collect::<String>(),
                g.version,
                d.arch,
                d.layers,
                d.hidden,
                d.heads,
                d.kv_heads,
                d.experts,
                d.vocab,
                d.tokenizer,
                d.tokenizer_pre,
                g.tensors.len(),
                types.join(" ")
            );
            assert!(d.layers.is_some() && d.hidden.is_some() && d.context.is_some(), "{}", p.display());
        }
    }

    /// What of real files is held at their own size (the same headers): the matrices' bytes in bf16, in the file and on the GPU, and each tensor decoded.
    #[test]
    #[ignore = "needs GLYD_TEST_GGUF_HEADERS"]
    fn what_of_real_headers_is_held() {
        let dir = PathBuf::from(std::env::var_os("GLYD_TEST_GGUF_HEADERS").expect("set GLYD_TEST_GGUF_HEADERS"));
        for p in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "head")) {
            let len: u64 = std::fs::read_to_string(p.with_extension("size")).unwrap().trim().parse().unwrap();
            let bytes = std::fs::read(&p).unwrap();
            let mut g = Gguf::parse_header(&bytes, len).unwrap();
            // (a file's second part: `NAME.head2`, `NAME.size2`)
            if let Ok(more) = std::fs::read(p.with_extension("head2")) {
                let len = std::fs::read_to_string(p.with_extension("size2")).unwrap().trim().parse().unwrap();
                g = merge(vec![("1".into(), g), ("2".into(), Gguf::parse_header(&more, len).unwrap())]).unwrap();
            }
            // (a small tensor's values past the bytes at hand: ones, which no matrix's size depends on)
            let data = |t: &Tensor| -> Option<Vec<f32>> {
                let start = (g.data_offset + t.offset) as usize;
                let own = bytes.get(start..start + t.bytes? as usize).filter(|_| t.part == 0).and_then(|b| floats(t.ty, b));
                own.or_else(|| Some(vec![1.0; t.dims.iter().product::<u64>() as usize]))
            };
            let outs = read(&g, &data).unwrap_or_else(|e| panic!("{}: {e}", p.display())).2;
            eprintln!("{}\n{}", p.display(), crate::gguf_held::report(&g, &outs));
            // (and the matrices the loader packs of it: each held that the plan counts so, at the plan's bytes)
            let tmp = temp("held-headers");
            let made = plan_dir(&g, "held.gguf", &tmp, &data).unwrap();
            assert!(crate::gguf_held::note(&made, None, &g, &outs));
            let held = crate::gguf_held::of(&made).unwrap();
            eprintln!("{}", held.account(false).lines().join("\n"));
            let c = crate::runtime::config::ModelConfig::load(&made).unwrap();
            let d = crate::runtime::describe::describe_config(&c).unwrap();
            let low = crate::dynamic::split::lowered_described(&d, c.layers().unwrap(), 4096).unwrap();
            let table = crate::sizes::Table::from_dir(&made).unwrap();
            let items = crate::dynamic::packed_mats(&low, &table);
            let (mut bytes, mut decoded) = (0, Vec::new());
            for it in &items {
                match held.item_bytes(&it.members, it.rows, it.cols) {
                    Some(b) => bytes += b,
                    None => decoded.push(format!("{} ({} x {})", it.members.join(" + "), it.rows, it.cols)),
                }
            }
            let own = held.table(&table, &items, false);
            let changed: Vec<_> = table.rows.iter().zip(&own.rows).filter(|(a, b)| a != b).map(|x| x.1).collect();
            assert_eq!(changed.iter().map(|r| r.bytes).sum::<u64>(), bytes, "{}", p.display());
            eprintln!("  the loader's {} matrices but the experts: {bytes} bytes held; decoded: {decoded:?}\n", items.len());
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn counts_past_what_the_file_holds_are_refused_before_anything_is_built_over_them() {
        // a small header that says 4 billion layers, or 4 billion experts: refused at once, naming the key (it made the description build every
        // layer's names first: minutes and gigabytes from a file of a few hundred bytes)
        let header = |layers: u32, experts: Option<u32>| {
            let mut b = Build::new();
            b.s("general.architecture", "qwen3")
                .u32("qwen3.context_length", 128)
                .u32("qwen3.embedding_length", 4)
                .u32("qwen3.block_count", layers)
                .u32("qwen3.feed_forward_length", 8)
                .u32("qwen3.attention.head_count", 2)
                .u32("qwen3.attention.head_count_kv", 1)
                .u32("qwen3.attention.key_length", 2)
                .f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
                .strings("tokenizer.ggml.tokens", &["a", "b"]);
            if let Some(e) = experts {
                b.u32("qwen3.expert_count", e);
            }
            b.tensor("token_embd.weight", &[4, 2], F32, &[0; 32]);
            Gguf::parse(&b.bytes()).unwrap()
        };
        let refused = |g: &Gguf| {
            let t = std::time::Instant::now();
            let e = read(g, &|_| None).map(|_| ()).unwrap_err().what;
            assert!(t.elapsed().as_secs() < 2, "{e}");
            e
        };
        let e = refused(&header(4_000_000_000, None));
        assert!(e.contains("num_hidden_layers 4000000000") && e.contains("more layers than the file's 1 tensors"), "{e}");
        let e = refused(&header(1, Some(4_000_000_000)));
        assert!(e.contains("num_experts 4000000000") && e.contains("more experts than the file's tensors' 8 elements"), "{e}");
        // a dimension of 0, which leaves the others unbounded; the tensors' data together past the file's; a tensor of a type not known past a bit an element
        let mut b = Build::new();
        b.tensor("a", &[0, 1 << 40], F32, &[]);
        assert!(Gguf::parse(&b.bytes()).unwrap_err().to_string().contains("a dimension of 0"));
        let mut b = Build::new();
        b.tensor("a", &[8], F32, &[0; 32]).tensor("b", &[8], F32, &[]);
        let mut bytes = b.bytes();
        let at = (0..bytes.len() - 8).rev().find(|&i| bytes[i..i + 8] == 32u64.to_le_bytes()).unwrap();
        bytes[at..at + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(Gguf::parse(&bytes).unwrap_err().to_string().contains("b: the tensors' data together past"), "{}", Gguf::parse(&bytes).unwrap_err());
        let mut b = Build::new();
        b.tensor("a", &[1 << 20, 1 << 20], 99, &[0; 32]);
        assert!(Gguf::parse(&b.bytes()).unwrap_err().to_string().contains("more than the file's 32 bytes of data hold"));
    }

    #[test]
    fn hostile_metadata_and_tables_are_errors_or_nothing() {
        // a head count of 0 with no key length: no head dimension, not a division by zero
        let mut b = Build::new();
        b.s("general.architecture", "llama").u32("llama.embedding_length", 64).u32("llama.attention.head_count", 0);
        assert_eq!(Gguf::parse(&b.bytes()).unwrap().description().unwrap().head_dim, None);
        // many tensors of the same name: refused at the second, in time linear in their number
        let mut c = Build::new();
        for _ in 0..20_000 {
            c.tensor("same", &[1], 0, &[0; 4]);
        }
        let t = std::time::Instant::now();
        assert!(Gguf::parse(&c.bytes()).unwrap_err().to_string().contains("twice"));
        assert!(t.elapsed().as_secs() < 5);
        let mut d = Build::new();
        for i in 0..20_000 {
            d.tensor(&format!("t{i}"), &[1], 0, &[0; 4]);
        }
        let t = std::time::Instant::now();
        assert_eq!(Gguf::parse(&d.bytes()).unwrap().tensors.len(), 20_000);
        assert!(t.elapsed().as_secs() < 5);
    }

    /// The directory made from a file is made again where the file changed under its header (same length and key, other weights).
    #[test]
    fn a_file_changed_in_place_is_read_again() {
        let dir = temp("again");
        let file = dir.join("tiny-BF16.gguf");
        let bytes = tiny_qwen3(BF16, F32);
        std::fs::write(&file, &bytes).unwrap();
        let first = materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        let weights = |d: &Path| glyd_gpu::safetensors::Checkpoint::open(d).unwrap().read("model.layers.0.self_attn.q_proj.weight").unwrap();
        let before = weights(&first);
        let g = Gguf::parse(&bytes).unwrap();
        let mut changed = bytes.clone();
        let at = (g.data_offset + g.tensor("blk.0.attn_q.weight").unwrap().offset) as usize;
        changed[at..at + 2].copy_from_slice(&[0x80, 0x3f]);
        // (written over as it lies: Windows cuts no file short that is mapped)
        let mut t = std::fs::File::options().write(true).open(&file).unwrap();
        std::io::Write::write_all(&mut t, &changed).unwrap();
        // (a later modification time)
        t.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5)).unwrap();
        let second = materialize(&file, &dir.join("cache"), &|_| {}).unwrap();
        assert_eq!(second, first);
        assert_ne!(weights(&second), before);
        assert_eq!(&weights(&second)[..2], &[0x80, 0x3f]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file with bytes of its header changed at random is read or refused, whatever it holds: never a panic, and what is read is checked against the bytes there are.
    #[test]
    fn a_header_with_random_bytes_changed_never_panics() {
        let good = tiny_qwen3(BF16, F32);
        let header = Gguf::parse(&good).unwrap().data_offset as usize;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..20_000 {
            let mut v = good.clone();
            for _ in 0..1 + next() % 4 {
                let at = (next() % header as u64) as usize;
                v[at] = next() as u8;
            }
            if let Ok(g) = Gguf::parse(&v) {
                let _ = g.description();
                for t in &g.tensors {
                    assert!(t.bytes.is_none_or(|b| g.data_offset + t.offset + b <= v.len() as u64));
                }
            }
        }
    }

    /// A model in several files is one model: the metadata of the first, the tensors of all, in whatever order the parts are named.
    #[test]
    fn a_split_gguf_becomes_the_same_checkpoint_as_one_file() {
        let dir = temp("split");
        let whole = dir.join("one").join("tiny-BF16.gguf");
        std::fs::create_dir_all(whole.parent().unwrap()).unwrap();
        std::fs::write(&whole, tiny_qwen3(BF16, F32)).unwrap();
        let parts = tiny_parts(BF16, F32, 3);
        assert_eq!(parts.len(), 3);
        // (the first part has the metadata and no tensors)
        assert_eq!(Gguf::parse(&parts[0]).unwrap().tensors.len(), 0);
        let split_dir = dir.join("three");
        std::fs::create_dir_all(&split_dir).unwrap();
        for (i, b) in parts.iter().enumerate() {
            std::fs::write(split_dir.join(split_name("tiny-BF16", i as u32 + 1, 3)), b).unwrap();
        }
        let f = File::open(&split_dir.join(split_name("tiny-BF16", 2, 3))).unwrap();
        assert_eq!((f.gguf.tensors.len(), f.gguf.str("general.name")), (13, Some("Tiny")));
        assert!(f.gguf.tensors.iter().any(|t| t.part == 2) && f.gguf.tensors.iter().any(|t| t.part == 1));
        let cache = dir.join("cache");
        let (one, three) =
            (materialize(&whole, &cache, &|_| {}).unwrap(), materialize(&split_dir.join(split_name("tiny-BF16", 1, 3)), &cache, &|_| {}).unwrap());
        assert!(three.file_name().unwrap().to_string_lossy().starts_with("tiny-BF16-"));
        for name in ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"] {
            assert!(std::fs::read(one.join(name)).unwrap() == std::fs::read(three.join(name)).unwrap(), "{name}");
        }
        // a part missing, a part that says it is another, a count that is not the parts'
        std::fs::remove_file(split_dir.join(split_name("tiny-BF16", 3, 3))).unwrap();
        let e = File::open(&split_dir.join(split_name("tiny-BF16", 1, 3))).err().unwrap().to_string();
        assert!(e.contains("part 3 of 3 of a split GGUF is not there"), "{e}");
        let bad = dir.join("bad");
        std::fs::create_dir_all(&bad).unwrap();
        let put = |i: u32, bytes: &[u8]| std::fs::write(bad.join(split_name("t", i, 3)), bytes).unwrap();
        put(1, &parts[0]);
        put(2, &parts[2]);
        put(3, &parts[2]);
        let e = File::open(&bad.join(split_name("t", 1, 3))).err().unwrap().to_string();
        assert!(e.contains("part 3 of the split by its metadata (split.no 2), and part 2 by its name"), "{e}");
        put(2, &parts[1]);
        put(3, &parts[1]);
        let e = File::open(&bad.join(split_name("t", 1, 3))).err().unwrap().to_string();
        assert!(e.contains("part 2 of the split by its metadata (split.no 1), and part 3 by its name"), "{e}");
        put(3, &tiny_parts(BF16, F32, 4)[3]);
        let e = File::open(&bad.join(split_name("t", 1, 3))).err().unwrap().to_string();
        assert!(e.contains("split.count is 4"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A model whose matrices are blocks of a real file's types (two a product), held at the file's own size (src/gguf_held.rs): each matrix the loader
    /// packs is, decoded, the decoded directory's bf16 words, and takes the bytes the plan counts; a matrix of a type no kernel reads leaves those it may be
    /// stacked with decoded; and a level that is not lossless packs the decoded words.
    #[test]
    fn a_model_held_at_the_files_size_is_the_decoded_one_and_what_the_plan_counts() {
        use crate::gguf_quant as q;
        use crate::weights::{pack_item_as, pack_item_map, Item, Layout};
        let dir = temp("held");
        // (four heads of 64 channels, a feed-forward of 512, 320 tokens: every matrix of 256 rows and columns or more)
        let file = |ffn_gate: u32, ffn_up: u32| {
            sized_model(1, 256, [4, 4, 64, 512, 59, 128], TEMPLATE, &|name, x| {
                let ty = match name {
                    n if n.contains("norm") => return (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
                    "token_embd.weight" | "blk.0.attn_v.weight" => q::Q6_K,
                    "blk.0.ffn_gate.weight" => ffn_gate,
                    "blk.0.ffn_up.weight" => ffn_up,
                    "blk.0.ffn_down.weight" => q::IQ4_XS,
                    _ => q::Q4_K,
                };
                // (a type with no kernel: blocks of zero bytes)
                if ty == q::Q5_1 {
                    let (values, size) = q::block(ty).unwrap();
                    return (ty, vec![0; x.len() / values * size]);
                }
                (ty, crate::gguf_held::blocks(ty, x.len(), &mut (name.len() as u64 * 977)))
            })
            .remove(0)
        };
        for (name, gate, up, whole) in
            [("held", q::Q4_0, q::Q8_0, true), ("iq", q::IQ3_XXS, q::IQ3_S, true), ("k", q::Q5_K, q::Q3_K, true), ("part", q::Q4_K, q::Q5_1, false)]
        {
            let path = dir.join(format!("{name}.gguf"));
            std::fs::write(&path, file(gate, up)).unwrap();
            let made = materialize(&path, &dir.join("cache"), &|_| {}).unwrap_or_else(|r| panic!("{}", r.what));
            let f = File::open(&path).unwrap();
            let (g, (_, _, outs)) = (f.gguf.clone(), read(&f.gguf, &|t| floats(t.ty, f.data(t).ok()?)).unwrap());
            let c = crate::runtime::config::ModelConfig::load(&made).unwrap();
            let before = crate::weights::Config::load(&made).unwrap();
            assert!(crate::gguf_held::note(&made, Some(f), &g, &outs), "some of it is held");
            let held = crate::gguf_held::of(&made).unwrap();
            // (what is said: every type held with its memory, and the one no kernel reads with the matrix it is stacked with)
            let (lines, a) = (held.account(false).lines(), held.account(false));
            assert!(lines[0].starts_with("Held as the file has it: ") && lines[0].contains("Q6_K (2 matrices, "), "{lines:?}");
            assert_eq!((lines.len(), a.unpacked.is_empty()), (if whole { 1 } else { 3 }, whole), "{lines:?}");
            assert!(
                whole
                    || lines[1].contains("Q5_1 (1 matrix), a type that no product here reads yet")
                        && lines[2].contains("Q4_K (1 matrix), stacked in one product"),
                "{lines:?}"
            );
            assert!(a.held.values().all(|s| s.memory >= s.file && s.memory * 16 <= s.file * 17) && a.unpacked.values().all(|s| s.memory > s.file), "{a:?}");
            assert_eq!(a.json()["held"].as_array().unwrap().len(), a.held.len());
            let sizes = crate::plan::sizing::dense_held(made.to_str().unwrap(), &c).unwrap();
            let d = crate::runtime::describe::describe_config(&c).unwrap();
            let low = crate::dynamic::split::lowered_described(&d, 1, 128).unwrap();
            let ck = glyd_gpu::safetensors::Checkpoint::open(&made).unwrap();
            let (mut bytes, mut n) = (0, 0);
            for p in crate::pack::described(&d, &low).unwrap().0 {
                let it = Item { members: p.parts.iter().map(|x| x.0.clone()).collect(), rows: p.rows(), cols: p.cols };
                let stacked = it.members[0].contains(".gate_proj.");
                let got = pack_item_as(&ck, &it, Layout::Tiered, &Default::default()).unwrap();
                let words = |b: u32| matches!(got.words, crate::ffi::Words::Tiered { tiers, .. } if tiers[0] >> 24 == b);
                assert_eq!(words(crate::fold::GGUF_TAG), whole || !stacked, "{:?}", it.members);
                if words(crate::fold::GGUF_TAG) {
                    let own = (got.data.len() + got.b1.len() + got.b2.len()) as u64;
                    assert_eq!(held.item_bytes(&it.members, it.rows, it.cols), Some(own), "{:?}", it.members);
                    (bytes, n) = (bytes + own, n + 1);
                    let mut w = vec![0u16; it.rows * it.cols];
                    assert!(crate::gguf_held::unpack(&got.data, &got.b1, it.rows, it.cols, &mut w));
                    let want = crate::weights::item_words(&ck, &it).unwrap();
                    assert!(w.into_iter().map(crate::gguf_held::plain).eq(want.into_iter().map(crate::gguf_held::plain)), "{:?}", it.members);
                }
                let (a, b) = (pack_item_as(&ck, &it, Layout::Int6, &Default::default()).unwrap(), pack_item_map(&ck, &it, Layout::Int6, &|_| {}).unwrap());
                assert!(a.data == b.data && a.b1 == b.b1);
            }
            assert!(n > 0 && sizes.all.1 == bytes && sizes.layers[0].1 < bytes);
            // (the plan's weights: the same bytes in the place of the lossless layout's)
            let (bits, with) = (crate::plan::sizing::weights(&before, Layout::Tiered), crate::weights::Config { held: Some(sizes.clone()), ..before.clone() });
            assert!(crate::plan::sizing::weights(&with, Layout::Tiered) < bits);
            assert_eq!(crate::plan::sizing::weights(&with, Layout::Int6), crate::plan::sizing::weights(&before, Layout::Int6));
            // (and the dynamic route's table: each tensor held at its own bytes, the others as they were)
            let table = crate::sizes::Table::from_dir(&made).unwrap();
            let own = held.table(&table, &crate::dynamic::packed_mats(&low, &table), true);
            assert!(table.rows.iter().zip(&own.rows).all(|(a, b)| a.name == b.name && (a == b || (b.bytes < a.bytes && b.dtype.contains('Q')))));
            // (as many as the packs' in all)
            assert_eq!(table.rows.iter().zip(&own.rows).filter(|(a, b)| a != b).map(|(_, b)| b.bytes).sum::<u64>(), bytes);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A quantized file that is named with no level is planned as the file has it: `fit` counts it at the file's own size, says what is held and what is unpacked, and names no level in the command that runs the
    /// plan. One that is named with a level, penguin too, is unpacked as at that level; so is one for a GPU of another maker, a cluster, `--lossy` and a server that takes new weights.
    #[test]
    fn a_file_named_with_no_level_is_planned_as_it_is() {
        let args = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        let on = |more: &[&str]| crate::gguf_held::may(&args(&[&["fit", "m.gguf", "--machine", "rtx4090"], more].concat()), false);
        assert!(on(&[]) && !on(&["--lossy"]) && !on(&["--cluster"]) && !on(&["--weights-dir", "w"]));
        assert!(!crate::gguf_held::may(&args(&["fit", "m.gguf", "--machine", "rtx4090"]), true));
        assert!(!crate::gguf_held::may(&args(&["fit", "m.gguf", "--machine", "rx7900xtx"]), false));
        let dir = temp("as-it-is");
        let file = dir.join("small-Q4_K_M.gguf");
        // (two heads of 128 channels, which a plan takes)
        let model = sized_model(1, 256, [2, 2, 128, 512, 59, 65536], TEMPLATE, &|name, x| match name.contains("norm") {
            true => (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            false => (gguf_quant::Q4_K, crate::gguf_held::blocks(gguf_quant::Q4_K, x.len(), &mut (name.len() as u64 * 977))),
        });
        std::fs::write(&file, &model[0]).unwrap();
        let never = || -> Hub { panic!("nothing is asked of the Hub") };
        let fit_with = |level: &str, own: bool, more: &[&str]| {
            let (name, said) = (format!("{}{level}", file.display()), std::cell::RefCell::new(Vec::new()));
            let made =
                resolve_in(&name, &|l| said.borrow_mut().push(l.to_string()), true, own, &dir.join("cache"), &dir.join("hub"), &never, true).unwrap().unwrap();
            let f = crate::plan::fit_report(&args(&[&["fit", &made, "--machine"], more].concat())).unwrap_or_else(|r| panic!("{}", r.what));
            (f, said.into_inner().join("\n"))
        };
        let fit = |level: &str, own: bool| fit_with(level, own, &["rtx4090"]);
        let (own, said) = fit("", true);
        assert!(said.contains("holds quantized weights: Q4_K") && said.contains("as lossy as the file") && !said.contains("decoded"), "{said}");
        assert!(own.text.contains("This GGUF runs as the file has it:\n  Held as the file has it: Q4_K (") && !own.text.contains("Unpacked"), "{}", own.text);
        assert!(
            own.text.contains(":kestrel, which rounds the file's values once more") && own.json["gguf"]["faster"].as_str().unwrap().ends_with(":kestrel"),
            "{}",
            own.text
        );
        let held = own.json["gguf"]["held"].as_array().unwrap_or_else(|| panic!("{}", own.text));
        assert!(held.len() == 1 && held[0]["type"] == "Q4_K" && own.json["gguf"]["unpacked"].as_array().unwrap().is_empty(), "{:?}", own.json["gguf"]);
        // (the longest context that is tried, not the 8,192 tokens of the family's row, which the unpacked file has)
        assert_eq!(own.json["context"].as_u64(), Some(32768), "{}", own.text);
        // (which takes no user's place: a shorter one where the longest does not hold all that are asked for)
        let (many, _) = fit_with("", true, &["rtx4090", "--users", "1024"]);
        let context = many.json["context"].as_u64().unwrap();
        assert!((8192..32768).contains(&context) && !many.text.contains("of the 1024 users"), "{}", many.text);
        // (on the GPU whose products of a few rows read these blocks: no other form is the faster one, and the figure is the packs' pace)
        let (l4, _) = fit_with("", true, &["l4"]);
        assert!(!l4.text.contains("Faster, and close") && l4.json["gguf"]["faster"].is_null(), "{}", l4.text);
        let speed = |level: &str| fit_with(level, true, &["l4"]).0.json["tokens_per_second"].as_f64().unwrap();
        assert!(speed("") > speed(":kestrel"), "{}", l4.text);
        let serve = own.json["launch"]["serve"].as_str().unwrap();
        assert!(!serve.contains(":penguin") && serve.contains(" --context "), "{serve}");
        for (level, may) in [(":penguin", true), ("", false)] {
            let (f, said) = fit(level, may);
            assert!(f.json["gguf"].is_null() && said.contains("Each is decoded"), "{level}: {}", f.text);
            assert!(f.json["launch"]["serve"].as_str().unwrap().contains(":penguin"), "{}", f.text);
            assert!(f.json["weights_bytes"].as_u64() > own.json["weights_bytes"].as_u64(), "{} and {}", f.json["weights_bytes"], own.json["weights_bytes"]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a planning command reads of a GGUF is its config and nothing of the data; a quantized one, or another architecture, is refused as a run refuses it.
    #[test]
    fn a_planning_directory_has_the_config_alone() {
        let dir = temp("plan");
        let g = Gguf::parse(&tiny_qwen3(BF16, F32)).unwrap();
        let out = plan_dir(&g, "tiny-BF16.gguf", &dir, &|_| None).unwrap();
        let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["config.json", "generation_config.json", "glyd-tensors.json"]);
        let c = crate::weights::Config::load(&out).unwrap();
        assert_eq!((c.layers, c.hidden, c.vocab, c.eos.clone()), (1, 4, 261, vec![259]));
        assert_eq!(plan_dir(&g, "tiny-BF16.gguf", &dir, &|_| None).unwrap(), out);
        // the same config as a run's directory has
        let file = dir.join("tiny-BF16.gguf");
        std::fs::write(&file, tiny_qwen3(BF16, F32)).unwrap();
        let run = materialize(&file, &dir.join("run"), &|_| {}).unwrap();
        assert_eq!(std::fs::read(run.join("config.json")).unwrap(), std::fs::read(out.join("config.json")).unwrap());
        // the planner's table of the file's headers is the bytes the run loads (P2b: the tensors of the directory the file becomes, by their Hugging Face names)
        let (planned, loaded) = (crate::sizes::Table::from_dir(&out).unwrap(), crate::sizes::Table::from_dir(&run).unwrap());
        let sum = |t: &crate::sizes::Table, keep: &dyn Fn(&str) -> bool| t.rows.iter().filter(|r| keep(&r.name)).map(|r| r.bytes).sum::<u64>();
        let weights = |n: &str| n.starts_with("model.") || n == "lm_head.weight";
        assert!(sum(&planned, &weights) > 0 && (sum(&planned, &weights) as f64 / sum(&loaded, &weights) as f64 - 1.0).abs() < 0.01);
        // refusals, with nothing made
        let before = std::fs::read_dir(&dir).unwrap().count();
        let mut q = Build::new();
        q.s("general.architecture", "qwen3").tensor("blk.0.attn_q.weight", &[256], 35, &[0; 66]);
        let e = plan_dir(&Gguf::parse(&q.bytes()).unwrap(), "q.gguf", &dir, &|_| None).unwrap_err();
        assert!(e.code == crate::ui::CANNOT && e.to_string().contains("TQ2_0 (1 tensors)"), "{e}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The architectures of the families whose GGUF the engine does not read (the keys and tensors their GGUFs have, as the files' headers show) are described,
    /// and refused by family with the reason, by a run and by a planning command alike, before anything is made.
    #[test]
    fn families_not_read_from_gguf_are_described_and_refused_with_the_reason() {
        let dir = temp("recent");
        for (archs, family, why) in gguf_arch::REFUSED {
            for arch in *archs {
                let mut b = Build::new();
                b.s("general.architecture", arch)
                    .u32(&format!("{arch}.block_count"), 65)
                    .u32(&format!("{arch}.context_length"), 262144)
                    .u32(&format!("{arch}.embedding_length"), 5120)
                    .u32(&format!("{arch}.attention.head_count"), 24)
                    .u32(&format!("{arch}.attention.head_count_kv"), 4)
                    .u32(&format!("{arch}.expert_count"), 128)
                    .s("tokenizer.ggml.model", "gpt2")
                    .s("tokenizer.ggml.pre", "qwen35")
                    .tensor("token_embd.weight", &[4, 3], BF16, &[0; 24])
                    .tensor("blk.0.ssm_a", &[4], F32, &[0; 16]);
                let g = Gguf::parse(&b.bytes()).unwrap();
                let d = g.description().unwrap();
                assert_eq!(
                    (d.arch.as_str(), d.layers, d.hidden, d.heads, d.kv_heads, d.experts, d.context),
                    (*arch, Some(65), Some(5120), Some(24), Some(4), Some(128), Some(262144))
                );
                let e = plan_dir(&g, "m.gguf", &dir, &|_| None).unwrap_err();
                let text = e.to_string();
                assert!(e.code == crate::ui::CANNOT && text.contains(&format!("GGUF architecture {arch} ({family})")) && text.contains(why), "{arch}: {text}");
                let file = dir.join(format!("{arch}.gguf"));
                std::fs::write(&file, b.bytes()).unwrap();
                assert_eq!(materialize(&file, &dir.join("run"), &|_| {}).unwrap_err().to_string(), text);
            }
        }
        assert!(!dir.join("run").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tokenizers of real GGUFs against the models' own (`GLYD_TEST_TOKENIZERS`: a directory of `NAME.head` and `NAME.size` as for `real_headers_parse_and_are_described`, with the model's
    /// `NAME.tokenizer.json`): the same token ids and the same text back, for a battery of texts, with the special tokens.
    #[test]
    #[ignore = "needs GLYD_TEST_TOKENIZERS"]
    fn tokenizers_against_the_models_own() {
        let dir = PathBuf::from(std::env::var_os("GLYD_TEST_TOKENIZERS").expect("set GLYD_TEST_TOKENIZERS"));
        let only = std::env::var("GLYD_TEST_ONLY").ok();
        let mut heads: Vec<PathBuf> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "head")).collect();
        heads.sort();
        let texts = [
            "Hello, world!",
            "  leading and trailing  ",
            " Hello",
            "The quick brown fox jumps over the lazy dog. It's 3.14159 and 1,000,000!",
            "fn main() {\n    println!(\"hi\");\n}\n\n\n",
            "def f(x):\n\treturn x**2  # square\n",
            "日本語のテキスト、中文,한국어 and emoji 🎉🚀 and Ünïcödé",
            "e\u{301} vs é, tabs\t\tand\r\nCRLF",
            "1234567890 ab12cd34 0.5e-3",
            "<s>[INST] hi [/INST]</s> <|im_start|>user\nhi<|im_end|>\n<think>\n\n</think> <start_of_turn>user",
            "a  b   c    d",
            "x\n\n\ny \n z",
            "",
            "\u{a0}non-breaking\u{200b}zero",
            "I'M YOU'RE we've THEY'LL",
        ];
        let mut bad: Vec<String> = Vec::new();
        for p in &heads {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            if only.as_ref().is_some_and(|o| *o != name) {
                continue;
            }
            // (TinyLlama's GGUF has every score 0: its merges' order is not in the file)
            if name == "tinyllama" {
                continue;
            }
            let len: u64 = std::fs::read_to_string(p.with_extension("size")).unwrap().trim().parse().unwrap();
            let g = Gguf::parse_header(&std::fs::read(p).unwrap(), len).unwrap();
            let out = temp(&format!("tok-{name}"));
            let (tj, tc) = crate::gguf_tok::files(&g).unwrap_or_else(|e| panic!("{name}: {e}"));
            std::fs::write(out.join("tokenizer.json"), tj).unwrap();
            std::fs::write(out.join("tokenizer_config.json"), tc).unwrap();
            let theirs = dir.join(format!("{name}.tokenizer.json"));
            let ref_dir = temp(&format!("ref-{name}"));
            std::fs::copy(&theirs, ref_dir.join("tokenizer.json")).unwrap();
            let (mine, want) = (crate::tok::Tok::load(&out).unwrap(), crate::tok::Tok::load(&ref_dir).unwrap());
            let mut wrong = 0;
            let bos = g.u64("tokenizer.ggml.bos_token_id").map(|b| b as u32);
            for text in texts {
                // (what a GGUF does not say: the added tokens' lstrip and rstrip; whether a
                // tokenizer that does not add the beginning-of-sequence token in its tokenizer.json has the file's say-so)
                if name == "phi4" && text.contains("<|im_start|>") {
                    continue;
                }
                for special in [true, false] {
                    let (mut a, mut b) = (mine.encode_with(text, special).unwrap(), want.encode_with(text, special).unwrap());
                    for v in [&mut a, &mut b] {
                        if special && v.first().copied() == bos && bos.is_some() {
                            v.remove(0);
                        }
                    }
                    if a != b {
                        wrong += 1;
                        if std::env::var_os("GLYD_TEST_VERBOSE").is_some() {
                            eprintln!("  {name}: {text:?} special={special}\n     mine {a:?}\n     want {b:?}");
                        }
                        if wrong <= 3 {
                            bad.push(format!("{name}: {text:?} special={special}\n   mine {a:?}\n   want {b:?}"));
                        }
                    } else if mine.decode(&a).unwrap() != want.decode(&b).unwrap() {
                        wrong += 1;
                        bad.push(format!("{name}: {text:?} decodes {:?}, wanted {:?}", mine.decode(&a).unwrap(), want.decode(&b).unwrap()));
                    }
                }
            }
            eprintln!("{name}: {} texts x 2, {wrong} different", texts.len());
            let _ = std::fs::remove_dir_all(&out);
            let _ = std::fs::remove_dir_all(&ref_dir);
        }
        assert!(bad.is_empty(), "\n{}", bad.join("\n"));
    }

    fn tokenizer_of(build: &Build) -> (crate::tok::Tok, PathBuf) {
        let g = Gguf::parse(&build.bytes()).unwrap();
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = temp(&format!("toks-{}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let (tj, tc) = crate::gguf_tok::files(&g).unwrap_or_else(|e| panic!("{e}"));
        std::fs::write(dir.join("tokenizer.json"), tj).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), tc).unwrap();
        (crate::tok::Tok::load(&dir).unwrap(), dir)
    }

    /// SentencePiece merges come out as transformers' converter makes them: by the merged piece's score, the pieces' lengths, the ties in the order of the pieces' ids.
    #[test]
    fn sentencepiece_merges_are_derived_from_the_scores() {
        let pieces = ["<unk>", "<s>", "</s>", "▁", "a", "b", "▁a", "ab", "▁ab"];
        let scores = [0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0];
        let m = |l: &str, r: &str| (l.to_string(), r.to_string());
        // ("▁ab" splits two ways, at one score: the longer left piece first)
        assert_eq!(crate::gguf_tok::spm_merges(&pieces, &scores), vec![m("▁", "a"), m("a", "b"), m("▁a", "b"), m("▁", "ab")]);
        // a higher score first, whatever the ids
        let scores = [0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -6.0, -5.0, -4.0];
        assert_eq!(crate::gguf_tok::spm_merges(&pieces, &scores), vec![m("▁a", "b"), m("▁", "ab"), m("a", "b"), m("▁", "a")]);
        // scores that were not kept (all 0): the order of the pieces' ids
        assert_eq!(crate::gguf_tok::spm_merges(&pieces, &[0.0; 9]), vec![m("▁", "a"), m("a", "b"), m("▁", "ab"), m("▁a", "b")]);
    }

    /// A SentencePiece GGUF becomes a tokenizer that puts a ▁ before the text, falls back to bytes, adds the beginning-of-sequence token and reads the text back.
    #[test]
    fn a_sentencepiece_gguf_becomes_a_tokenizer() {
        let mut pieces: Vec<String> = ["<unk>", "<s>", "</s>", "▁", "a", "b", "▁a", "ab", "▁ab"].map(String::from).to_vec();
        pieces.extend((0..=255).map(|b| format!("<0x{b:02X}>")));
        let v: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let mut scores = vec![0.0f32, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0];
        scores.extend(std::iter::repeat_n(0.0, 256));
        let mut types = vec![2i32, 3, 3, 1, 1, 1, 1, 1, 1];
        types.extend(std::iter::repeat_n(6, 256));
        let mut b = Build::new();
        b.s("general.architecture", "llama").s("tokenizer.ggml.model", "llama").strings("tokenizer.ggml.tokens", &v).ints("tokenizer.ggml.token_type", &types);
        let mut sc = 6u32.to_le_bytes().to_vec();
        sc.extend((scores.len() as u64).to_le_bytes());
        for x in &scores {
            sc.extend(x.to_le_bytes());
        }
        b.kv("tokenizer.ggml.scores", 9, sc)
            .u32("tokenizer.ggml.bos_token_id", 1)
            .u32("tokenizer.ggml.eos_token_id", 2)
            .u32("tokenizer.ggml.unknown_token_id", 0);
        let (tok, dir) = tokenizer_of(&b);
        assert_eq!(tok.encode("ab ab").unwrap(), vec![1, 8, 8]);
        assert_eq!(tok.encode_with("ab ab", false).unwrap(), vec![8, 8]);
        // (a byte no piece has is its byte's piece: "é" is the bytes 0xC3 0xA9)
        assert_eq!(tok.encode_with("a\u{e9}", false).unwrap(), vec![6, 9 + 0xC3, 9 + 0xA9]);
        assert_eq!(tok.decode(&tok.encode_with("ab \u{e9}a", false).unwrap()).unwrap(), "ab \u{e9}a");
        // (the text after a special token takes no ▁ of its own)
        assert_eq!(tok.encode_with("</s>ab", true).unwrap(), vec![1, 2, 7]);
        let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap();
        assert!(cfg.contains("\"bos_token\": \"<s>\"") && cfg.contains("\"unk_token\": \"<unk>\""), "{cfg}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Gemma 4's vocabulary kind (`gemma4`): the pieces with the merges the file lists (its scores say nothing), a space written as ▁ and none before the
    /// text, the bytes no piece has as byte pieces, a beginning token whatever the file says, and the tokens its converter writes as user-defined ones
    /// special again, as the release has them (their text is not the reply's). A merge that is not two pieces is refused by its place.
    #[test]
    fn a_gemma4_gguf_becomes_a_tokenizer() {
        let mut pieces: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab", "▁ab", "\n", "\n\n", "<|channel>"].map(String::from).to_vec();
        let first = pieces.len();
        pieces.extend((0..=255).map(|b| format!("<0x{b:02X}>")));
        let v: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let mut types = vec![3i32, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 4];
        types.extend(std::iter::repeat_n(6, 256));
        let build = |merges: &[&str], bos: Option<bool>, eos: bool| {
            let mut b = Build::new();
            b.s("general.architecture", "gemma4").s("tokenizer.ggml.model", "gemma4").strings("tokenizer.ggml.tokens", &v);
            b.ints("tokenizer.ggml.token_type", &types).strings("tokenizer.ggml.merges", merges);
            b.u32("tokenizer.ggml.bos_token_id", 2).u32("tokenizer.ggml.eos_token_id", 1).u32("tokenizer.ggml.unknown_token_id", 3);
            if let Some(bos) = bos {
                b.kv("tokenizer.ggml.add_bos_token", 7, vec![bos as u8]);
            }
            b.kv("tokenizer.ggml.add_eos_token", 7, vec![eos as u8]);
            b
        };
        let (tok, dir) = tokenizer_of(&build(&["a b", "▁ ab", "\n \n"], Some(false), false));
        assert_eq!(tok.encode("ab ab").unwrap(), vec![2, 7, 8]);
        assert_eq!(tok.encode_with("a\n\n b", false).unwrap(), vec![5, 10, 4, 6]);
        assert_eq!(tok.encode_with("a\u{e9}", false).unwrap(), vec![5, first as u32 + 0xC3, first as u32 + 0xA9]);
        assert_eq!(tok.decode(&tok.encode_with(" ab \u{e9}a", false).unwrap()).unwrap(), " ab \u{e9}a");
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
        let added = j["added_tokens"].as_array().unwrap();
        assert!(added.len() == 5 && added.iter().all(|t| t["special"] == true) && added[4]["content"] == "<|channel>", "{added:?}");
        let _ = std::fs::remove_dir_all(&dir);
        // (a file that says true, one that says false, as some do by mistake, and one without the key: a raw text begins with the start token in all three)
        for bos in [Some(true), Some(false), None] {
            let (tok, dir) = tokenizer_of(&build(&["a b"], bos, false));
            assert_eq!(tok.encode("ab").unwrap(), vec![2, 7], "add_bos_token {bos:?}");
            assert_eq!(tok.encode_with("ab", false).unwrap(), vec![7], "add_bos_token {bos:?}");
            let _ = std::fs::remove_dir_all(&dir);
        }
        // (an encoder's file asks for the end token too)
        let (tok, dir) = tokenizer_of(&build(&["a b"], Some(false), true));
        assert_eq!(tok.encode("ab").unwrap(), vec![2, 7, 1]);
        let _ = std::fs::remove_dir_all(&dir);
        for bad in ["ab", "a ", ""] {
            let e = crate::gguf_tok::files(&Gguf::parse(&build(&["a b", bad], Some(false), false).bytes()).unwrap()).unwrap_err();
            assert!(e.to_string().contains("tokenizer.ggml.merges[1]"), "{bad:?}: {e}");
        }
    }

    /// mmBERT's tokenizer from its GGUF (`gpt2` by its kind, `mmbert` by its pre-tokenizer): SentencePiece's pieces merged by the file's own list within each
    /// word, a ▁ before the text and after a special token in it whatever the file's `prepend_scheme` says, a pair of texts with one beginning token and an
    /// end token after each, and the masked token's mark taking the space before it.
    #[test]
    fn an_mmbert_gguf_becomes_a_tokenizer() {
        let mut pieces: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "▁", "a", "b", "ab", "▁ab", "\n", "▁a"].map(String::from).to_vec();
        let first = pieces.len();
        pieces.extend((0..=255).map(|b| format!("<0x{b:02X}>")));
        let v: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let mut types = vec![3i32, 3, 3, 3, 3, 1, 1, 1, 1, 1, 4, 1];
        types.extend(std::iter::repeat_n(6, 256));
        let mut b = Build::new();
        b.s("general.architecture", "modern-bert").s("tokenizer.ggml.model", "gpt2").s("tokenizer.ggml.pre", "mmbert");
        b.strings("tokenizer.ggml.tokens", &v).ints("tokenizer.ggml.token_type", &types);
        b.strings("tokenizer.ggml.merges", &["a b", "▁ ab", "▁ a"]).s("tokenizer.ggml.metaspace.prepend_scheme", "first");
        b.u32("tokenizer.ggml.bos_token_id", 2).u32("tokenizer.ggml.eos_token_id", 1).u32("tokenizer.ggml.unknown_token_id", 3);
        b.kv("tokenizer.ggml.add_bos_token", 7, vec![1]).kv("tokenizer.ggml.add_eos_token", 7, vec![1]);
        let (tok, dir) = tokenizer_of(&b);
        assert_eq!(tok.encode("ab ab").unwrap(), vec![2, 9, 9, 1]);
        assert_eq!(tok.encode_with("ab\nab", false).unwrap(), vec![9, 10, 9]);
        assert_eq!(tok.encode_with("a <mask>a", false).unwrap(), vec![11, 4, 11]);
        assert_eq!(tok.encode_with("a\u{e9}", false).unwrap(), vec![11, first as u32 + 0xC3, first as u32 + 0xA9]);
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
        let pair: Vec<&str> =
            j["post_processor"]["pair"].as_array().unwrap().iter().map(|x| x.as_object().unwrap().values().next().unwrap()["id"].as_str().unwrap()).collect();
        assert_eq!(pair, ["<bos>", "A", "<eos>", "B", "<eos>"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A byte-level BPE vocabulary whose control tokens come first, as Dory's GGUF has it (its recorded header: `pixtral`, its first 1,000 tokens control ones,
    /// `<|im_start|>` 10 and `<|im_end|>` 11), keeps its control tokens' ids: its chat template's marks are read as 10 and 11, as the release's tokenizer reads
    /// them. Before, they came out as 130082 and 130083 from the file (the added tokens given ids after the vocabulary, which left them out), and the model's
    /// chats from its GGUF were wrong.
    #[test]
    fn control_tokens_that_come_first_keep_their_ids() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gguf/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.json");
        let mut g = Gguf::from_record(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap();
        assert_eq!((g.str("tokenizer.ggml.model"), g.str("tokenizer.ggml.pre")), (Some("gpt2"), Some("pixtral")));
        // (the record keeps the lists by their digests: a vocabulary of the file's form in their place, its first 1,000 tokens control ones, then the 256 bytes
        // as byte-level BPE writes them and a word)
        let mut pieces: Vec<String> = (0..1000).map(|i| format!("<SPECIAL_{i}>")).collect();
        for (i, t) in [(0, "<unk>"), (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"), (10, "<|im_start|>"), (11, "<|im_end|>")] {
            pieces[i] = t.to_string();
        }
        let byte = |b: u8| -> char {
            let shown = |c: u8| (b'!'..=b'~').contains(&c) || (0xA1..=0xAC).contains(&c) || (0xAE..=0xFF).contains(&c);
            if shown(b) {
                b as char
            } else {
                char::from_u32(256 + (0..b).filter(|c| !shown(*c)).count() as u32).unwrap()
            }
        };
        pieces.extend((0..=255u8).map(|b| byte(b).to_string()));
        pieces.extend(["us", "er", "user"].map(String::from));
        let types: Vec<Value> = (0..pieces.len()).map(|i| Value::I(if i < 1000 { 3 } else { 1 })).collect();
        g.meta
            .retain(|(k, _)| !k.starts_with("tokenizer.ggml.tokens") && !k.starts_with("tokenizer.ggml.token_type") && !k.starts_with("tokenizer.ggml.merges"));
        g.meta.push(("tokenizer.ggml.tokens".into(), Value::Array(pieces.iter().map(|p| Value::Str(p.clone())).collect())));
        g.meta.push(("tokenizer.ggml.token_type".into(), Value::Array(types)));
        g.meta.push(("tokenizer.ggml.merges".into(), Value::Array(["u s", "e r", "us er"].map(|m| Value::Str(m.into())).to_vec())));
        let dir = temp("tok-first");
        let (tj, tc) = crate::gguf_tok::files(&g).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tj).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), tc).unwrap();
        let tok = crate::tok::Tok::load(&dir).unwrap();
        let ids = tok.encode_with("<|im_start|>user\nhi<|im_end|>", true).unwrap();
        // (the marks their ids, the word between them its own, after the 1,000 control tokens and the 256 bytes)
        assert_eq!((ids.first(), ids.get(1), ids.last()), (Some(&10), Some(&1258), Some(&11)), "{ids:?}");
        assert_eq!(tok.encode_with("</s>[INST]", true).unwrap(), vec![2, 3]);
        assert_eq!(tok.decode(&[1258]).unwrap(), "user");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every pre-tokenizer the table names makes a tokenizer the engine loads (the expressions compile), and one it does not have is refused by name, as is a kind of tokenizer.
    #[test]
    fn the_pre_tokenizers_load_and_the_others_are_refused_by_name() {
        for (names, _, _, _) in crate::gguf_pre::PRE {
            for name in *names {
                let mut b = Build::new();
                b.s("general.architecture", "llama")
                    .s("tokenizer.ggml.model", "gpt2")
                    .s("tokenizer.ggml.pre", name)
                    .strings("tokenizer.ggml.tokens", &["a", "b", "ab"])
                    .strings("tokenizer.ggml.merges", &["a b"]);
                let (tok, dir) = tokenizer_of(&b);
                assert_eq!(tok.encode_with("ab", false).unwrap(), vec![2], "{name}");
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
        let refused = |model: &str, pre: &str| {
            let mut b = Build::new();
            b.s("general.architecture", "llama")
                .s("tokenizer.ggml.model", model)
                .strings("tokenizer.ggml.tokens", &["a"])
                .strings("tokenizer.ggml.merges", &[]);
            if !pre.is_empty() {
                b.s("tokenizer.ggml.pre", pre);
            }
            crate::gguf_tok::files(&Gguf::parse(&b.bytes()).unwrap()).unwrap_err()
        };
        let e = refused("gpt2", "kimi-k2");
        assert!(e.code == crate::ui::CANNOT && e.to_string().contains("pre-tokenizer \"kimi-k2\""), "{e}");
        assert!(refused("bert", "").to_string().contains("tokenizer is \"bert\""));
        assert!(refused("llama", "").to_string().contains("no scores"));
    }

    #[test]
    fn a_level_after_the_model_is_kept_apart() {
        assert_eq!(split_level("m.gguf:kestrel"), ("m.gguf", ":kestrel"));
        assert_eq!(split_level("org/name"), ("org/name", ""));
        assert_eq!(split_level("/a:b/m.gguf"), ("/a:b/m.gguf", ""));
    }

    #[test]
    fn a_directory_or_name_that_is_not_a_gguf_is_left_alone() {
        let dir = temp("plain");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("m.gguf"), "x").unwrap();
        // (a checkpoint directory with a GGUF beside its safetensors is the checkpoint)
        assert_eq!(resolve(dir.to_str().unwrap(), &|_| {}, false).unwrap(), None);
        assert_eq!(resolve("not/a/repo/at/all", &|_| {}, false).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #1019: a GGUF repo that was pulled once is found with no network, under both forms of its name, by `pull`, by `run` and `serve` (`resolve`) and by `fit`
    /// (a planning command's directory): its download pins the repo's snapshot (`refs/main`, as `Hub::pin` writes it), which is what a lookup by name reads, and
    /// nothing is asked of the Hub where a file of the quantization named is there or nothing may be asked. Before, the download pinned nothing, and offline
    /// `pull ORG/NAME-GGUF:Q4_K_M` said "not a Hugging Face name" and `pull ORG/NAME-GGUF` said the repo was not on this computer. The Hub here refuses every connection.
    #[test]
    fn a_pulled_gguf_repo_is_found_offline_under_both_names() {
        use crate::gguf_quant as q;
        let dir = temp("offline");
        let quantized = tiny_model(1, 256, &|name, x| {
            if name == "blk.0.attn_v.weight" {
                let (values, size) = q::block(q::Q8_0).unwrap();
                (q::Q8_0, block_bytes(1, x.len() / values, size, &[0]))
            } else {
                (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        })
        .remove(0);
        let files = vec![
            ("tiny-Q8_0.gguf".to_string(), quantized),
            ("README.md".to_string(), b"---\nlicense: apache-2.0\n---\n".to_vec()),
            ("LICENSE".to_string(), b"the terms".to_vec()),
        ];
        let (m, _, hub_dir) = crate::hub::tests::mock_with(files);
        let hub = || Hub::new(&format!("http://127.0.0.1:{}", m.port), None, hub_dir.clone(), 1024, 4);
        // (a Hub whose every connection is refused: nothing listens on port 1; and one that must not be made at all)
        let refused = || Hub::new("http://127.0.0.1:1", None, hub_dir.clone(), 1024, 4);
        let never = || -> Hub { panic!("the Hub was asked where nothing may be asked of the network") };
        let cache = dir.join("cache");
        let said = std::cell::RefCell::new(Vec::<String>::new());
        let log = |l: &str| said.borrow_mut().push(l.to_string());
        let main = hub_dir.join("models--org--model").join("refs").join("main");
        assert!(!main.exists());
        let line = pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &hub, false).unwrap_or_else(|r| panic!("{}", r.what)).unwrap();
        assert_eq!(std::fs::read_to_string(&main).unwrap(), "c".repeat(40), "the download pins the snapshot it made");
        let asked = m.log.lock().unwrap().len();
        // offline, `pull` by either name says the same as it did: the file that is here, decoded already
        assert_eq!(pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &never, true).unwrap().unwrap(), line);
        let bare = pull_in("org/model", &log, &cache, &hub_dir, &never, true).unwrap().unwrap();
        let here = "tiny-Q8_0.gguf (Q8_0 (1 tensors)), which glyd run and glyd serve read where it is: as lossy as the file, and no copy";
        assert!(bare.starts_with(&format!("Pulled org/model: {here}")), "{bare}");
        // `run` and `serve` read the file through its directory, `fit` and the planning commands the headers' directory alone
        for name in ["org/model:Q8_0", "org/model"] {
            let copy = resolve_in(name, &log, false, false, &cache, &hub_dir, &never, true).unwrap().expect("a GGUF repo");
            assert!(Path::new(&copy).join("model.safetensors").exists() && copy.contains("gguf"), "{name}: {copy}");
            let planned = resolve_in(name, &log, true, false, &cache, &hub_dir, &never, true).unwrap().expect("a GGUF repo");
            assert!(Path::new(&planned).join("config.json").exists() && !Path::new(&planned).join("model.safetensors").exists(), "{name}: {planned}");
            // (the same where the network is not asked for and does not answer: a file of the quantization named is read with no word to the Hub, and with no
            // quantization named the Hub's listing is asked, and what is here is read where it gives none)
            let live = resolve_in(name, &log, false, false, &cache, &hub_dir, &refused, false);
            assert_eq!(live.unwrap().as_deref(), Some(copy.as_str()), "{name}");
        }
        // a quantization that is not here is said so, in words, and nothing is downloaded
        let e = pull_in("org/model:Q4_K_M", &log, &cache, &hub_dir, &never, true).unwrap_err();
        assert!(e.what.contains("none of the GGUF files here is Q4_K_M"), "{}", e.what);
        // a network that does not answer, with no `--offline`: what is here is what is read, and a name that is not a GGUF repo is not one
        assert_eq!(pull_in("org/model", &log, &cache, &hub_dir, &refused, false).unwrap().unwrap(), bare);
        assert_eq!(resolve_in("org/other", &log, false, false, &cache, &hub_dir, &never, true).unwrap(), None);
        assert_eq!(m.log.lock().unwrap().len(), asked, "the Hub was not asked");
        // a repo downloaded by a glyd that pinned nothing is not found offline, and one pull with the network pins it
        std::fs::remove_file(&main).unwrap();
        assert_eq!(resolve_in("org/model:Q8_0", &log, false, false, &cache, &hub_dir, &never, true).unwrap(), None);
        assert_eq!(pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &hub, false).unwrap().unwrap(), line);
        assert_eq!(std::fs::read_to_string(&main).unwrap(), "c".repeat(40));
        assert_eq!(pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &never, true).unwrap().unwrap(), line);
        let _ = std::fs::remove_dir_all(&hub_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #1008: `glyd pull` of a repo of GGUF files does what `glyd run` does with it, under either of its names: `ORG/NAME-GGUF:QUANT` downloads that file
    /// with the repo's card and license files (nothing else) and decodes it into the directory a run reads, which records its repo, the license and how
    /// lossy it is said; `ORG/NAME-GGUF` takes the file a run takes (the 16-bit one first). A quantization the repo does not have is refused in words
    /// before anything is downloaded, and a repo of safetensors is not one (`pull` downloads it as it does any). Before, `pull` refused both names.
    #[test]
    fn pull_of_a_gguf_repo_downloads_and_decodes_what_run_does() {
        use crate::gguf_quant as q;
        let dir = temp("pull");
        let quantized = tiny_model(1, 256, &|name, x| {
            if name == "blk.0.attn_v.weight" {
                let (values, size) = q::block(q::Q8_0).unwrap();
                (q::Q8_0, block_bytes(1, x.len() / values, size, &[0]))
            } else {
                (F32, x.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        })
        .remove(0);
        let files = vec![
            ("tiny-Q8_0.gguf".to_string(), quantized),
            ("tiny-BF16.gguf".to_string(), tiny_qwen3(BF16, F32)),
            ("README.md".to_string(), b"---\nlicense: apache-2.0\n---\n".to_vec()),
            ("LICENSE".to_string(), b"the terms".to_vec()),
            ("parser.py".to_string(), b"print()".to_vec()),
        ];
        let (m, _, hub_dir) = crate::hub::tests::mock_with(files);
        *m.about.lock().unwrap() = r#","cardData":{"license":"apache-2.0"}"#.to_string();
        let hub = || Hub::new(&format!("http://127.0.0.1:{}", m.port), None, hub_dir.clone(), 1024, 4);
        let cache = dir.join("cache");
        let said = std::cell::RefCell::new(Vec::<String>::new());
        let log = |l: &str| said.borrow_mut().push(l.to_string());
        let stored = || -> Vec<String> { m.log.lock().unwrap().iter().filter_map(|(p, ..)| p.strip_prefix("/store/").map(str::to_string)).collect() };
        // `ORG/NAME-GGUF:QUANT`: that file, decoded
        let line = pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &hub, false).unwrap_or_else(|r| panic!("{}", r.what)).unwrap();
        let mut got = stored();
        got.sort();
        got.dedup();
        assert_eq!(got, ["LICENSE", "README.md", "tiny-Q8_0.gguf"]);
        let here = "tiny-Q8_0.gguf (Q8_0 (1 tensors)), which glyd run and glyd serve read where it is: as lossy as the file, and no copy";
        assert!(line.starts_with(&format!("Pulled org/model:Q8_0: {here}")), "{line}");
        let license = format!("License: apache-2.0. Model card: http://127.0.0.1:{}/org/model", m.port);
        assert!(said.borrow().contains(&license), "{said:?}");
        assert!(said.borrow().iter().any(|l| l.contains("holds quantized weights: Q8_0 (1 tensors)") && l.contains("as lossy as the")), "{said:?}");
        let copies = |c: &Path| -> Vec<PathBuf> { std::fs::read_dir(c.join("gguf")).unwrap().flatten().map(|e| e.path()).collect() };
        let [copy] = &copies(&cache)[..] else { panic!("{:?}", copies(&cache)) };
        assert_eq!(quantized_of(&copy.to_string_lossy()).as_deref(), Some("Q8_0 (1 tensors)"));
        let record = json::parse(&std::fs::read_to_string(copy.join(SOURCE)).unwrap()).unwrap();
        assert_eq!(record.get("repo").and_then(J::as_str), Some("org/model"));
        assert!(copy.join("model.safetensors").exists() && copy.join("LICENSE").exists());
        // the same again: nothing more is downloaded, the copy is the same, and the Hub is not asked: the repo's snapshot is pinned (#1019)
        let (n, asked) = (stored().len(), m.log.lock().unwrap().len());
        assert_eq!(pull_in("org/model:Q8_0", &log, &cache, &hub_dir, &hub, false).unwrap().unwrap(), line);
        assert_eq!((stored().len(), m.log.lock().unwrap().len()), (n, asked));
        assert!(said.borrow().iter().any(|l| l.ends_with("is GGUF files: tiny-Q8_0.gguf downloaded already")), "{said:?}");
        // `ORG/NAME-GGUF`: the file a run takes, the 16-bit one
        let line = pull_in("org/model", &log, &cache, &hub_dir, &hub, false).unwrap().unwrap();
        assert!(
            line.starts_with("Pulled org/model: tiny-BF16.gguf, which glyd run and glyd serve read where it is: no copy") && !line.contains("lossy"),
            "{line}"
        );
        assert!(stored().iter().any(|p| p == "tiny-BF16.gguf") && !stored().iter().any(|p| p == "parser.py"));
        assert_eq!(copies(&cache).len(), 2);
        // a quantization the repo does not have: refused, nothing downloaded
        let n = stored().len();
        let e = pull_in("org/model:Q4_K_M", &log, &cache, &hub_dir, &hub, false).unwrap_err();
        assert!(e.what.contains("none of the GGUF files here is Q4_K_M") && e.fix.contains("MODEL:Q4_K_M"), "{}", e.what);
        assert_eq!(stored().len(), n);
        let _ = std::fs::remove_dir_all(&hub_dir);
        // a repo of safetensors: not a GGUF's to pull
        let (m, _, hub_dir) = crate::hub::tests::mock_with(vec![("config.json".to_string(), b"{}".to_vec()), ("model.safetensors".to_string(), vec![0; 64])]);
        let hub = || Hub::new(&format!("http://127.0.0.1:{}", m.port), None, hub_dir.clone(), 1024, 4);
        assert_eq!(pull_in("org/model", &log, &cache, &hub_dir, &hub, false).unwrap(), None);
        assert!(!m.log.lock().unwrap().iter().any(|(p, ..)| p.starts_with("/store/")));
        let _ = std::fs::remove_dir_all(&hub_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A blob of Ollama's store has no `.gguf` in its name: a folder and a line say its first digits, and the copy's record its whole name (glyd rm finds it by that).
    #[test]
    fn a_blob_is_decoded_under_a_short_name() {
        let d = std::env::temp_dir().join(format!("glyd-gguf-blob-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let name = format!("sha256-{}", "0123456789abcdef".repeat(4));
        std::fs::write(d.join(&name), tiny_qwen3(BF16, F32)).unwrap();
        let made = materialize(&d.join(&name), &d.join("gguf"), &|_| {}).unwrap();
        let folder = made.file_name().unwrap().to_string_lossy().into_owned();
        assert!(folder.starts_with("sha256-0123456789ab-") && folder.len() < 40, "{folder}");
        assert!(std::fs::read_to_string(made.join("gguf-source.json")).unwrap().contains(&name));
        assert_eq!(refused(&d.join(&name)), None);
        let _ = std::fs::remove_dir_all(&d);
    }
}
