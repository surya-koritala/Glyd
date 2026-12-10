//! Quantized safetensors checkpoints, read as released: a model whose config.json says its matrices are stored by AWQ, by GPTQ, by ModelOpt as NVFP4 or
//! by compressed-tensors as packed integers is decoded, a matrix at a time, to the values the format's readers compute from the same tensors, and held as
//! bf16 (rounded to the nearest). What it becomes is a Hugging Face directory in the cache (`$GLYD_CACHE/quantized/...`: the checkpoint's config.json
//! without its `quantization_config`, its tokenizer and other small files, and model.safetensors holding every matrix as `X.weight`), which the engine
//! then loads as it loads any 16-bit checkpoint. Nothing here runs on the GPU, and nothing runs from the packed codes: memory and speed are a 16-bit
//! model's.
//!
//! The weights are then the checkpoint's quantized ones, as lossy as the checkpoint is: said when it is read, kept in the directory's
//! `quantized-source.json` (`of`) and repeated wherever a command would call the weights the release's.
//!
//! The four stored forms (N a matrix's outputs, K its inputs, G its groups; a word is 32 bits, little-endian, `pack` = 32 / bits codes a word):
//!
//! | form | tensors beside a module `X` | weight [n, k] |
//! |------|-----------------------------|---------------|
//! | AWQ (AutoAWQ's GEMM layout, 4 bits) | `X.qweight` I32 [K, N/8], `X.qzeros` I32 [G, N/8], `X.scales` [G, N] | `(q - z[g, n]) * s[g, n]`, g = k / (K/G) |
//! | GPTQ (AutoGPTQ, GPTQModel; 2, 4 or 8 bits) | `X.qweight` I32 [K/pack, N], `X.qzeros` I32 [G, N/pack], `X.scales` [G, N], `X.g_idx` I32 [K] | `(q - (z[g, n] + 1)) * s[g, n]`; `gptq_v2` stores z itself; g = g_idx[k], or k / group_size |
//! | ModelOpt NVFP4 | `X.weight` U8 [N, K/2], `X.weight_scale` F8_E4M3 [N, K/16], `X.weight_scale_2` F32 | `e2m1(code) * (e4m3(scale) * scale_2)` |
//! | ModelOpt NVFP4, a stack of experts | `X` U8 [E, N, K/2], `X_weight_scale` F8_E4M3 [E, N, K/16], `X_weight_scale_2` F32 [E] or [E, P] | expert e's rows in P equal parts, part p's as above by `scale_2[e, p]` |
//! | compressed-tensors `pack-quantized` (2, 4 or 8 bits) | `X.weight_packed` I32 [N, K/pack], `X.weight_scale` [N, G], `X.weight_zero_point` I32 [N/pack, G], `X.weight_shape`, `X.weight_g_idx` | `((u - 2^(bits-1)) - zp[n, g]) * s[n, g]` |
//! | MLX affine (mlx-lm; 1 to 6 or 8 bits, groups of 32, 64 or 128) | `X.weight` U32 [N, K * bits / 32], `X.scales` [N, G], `X.biases` [N, G] | `s[n, g] * q + b[n, g]` |
//!
//! AWQ packs a word's eight codes along N out of order: the codes at a word's nibbles 0 to 7 are the columns 0, 2, 4, 6, 1, 3, 5, 7 of its eight, so
//! column j of a word is at nibble `[0, 4, 1, 5, 2, 6, 3, 7][j]`; its zero points are packed the same way. GPTQ packs code k of a column at bits
//! `(k % pack) * bits` of word k / pack, and a group's zero points along N the same way; compressed-tensors packs along K and stores every code, and
//! every zero point, plus 2^(bits-1). An integer code less its zero point times an fp16 scale is exact in f32; an NVFP4 weight is the f32 product its
//! readers compute, in their order. A stack of experts (Muse Spark's NVFP4 release: a layer's routed experts as one tensor a matrix, `gate_up_proj` and
//! `down_proj`, beside them their scales by the parameter's name and `_weight_scale`, `_weight_scale_2`, `_input_scale`) is the stack of bf16 values
//! under its own name, an expert at a time; where an expert's own scale is two numbers (the gate's rows and the up's of `gate_up_proj`), each part of its
//! rows takes its own (vLLM's reader takes the gate's for both, warning where they differ). The activations' scales (`input_scale`) are not read: the
//! engine runs activations in bf16, as a weight-only reading of NVFP4 does.
//!
//! MLX's affine form is mlx-lm's: config.json's `quantization` block (`group_size`, `bits`, `mode`, mlx-lm writing it as `quantization_config` too) names
//! the default, and a module's own path in the block its own (`{"bits": 8, "group_size": 64}`, or false where the module is left in 16 bits: its mixed
//! recipes). A row's codes are one little-endian bit stream: code i at bits `i * bits` to `(i + 1) * bits` of the row's bytes, whatever the width (a 4-bit
//! word holds eight codes from its low bits up; three 3-bit or 6-bit words hold 32 or 16 codes across their bytes). A weight is `scale * q + bias` in
//! f32, rounded to bf16 once. The embedding and the head are stored so too, and are decoded as the other matrices are. Its checkpoint's names are the
//! release's (mlx-lm saves a text model under transformers' names).
//!
//! Refused, by name: AWQ at other than 4 bits, in another layout than GEMM or without zero points; GPTQ at 3 bits or in the Marlin layout;
//! compressed-tensors' other integer forms, quantized activations, sparsity and transforms; MLX's other modes (mxfp4, mxfp8, nvfp4), its experts
//! stacked as mlx-lm's switch layers and mlx-vlm's names of a vision-language release (`language_model.model.`), which are not mapped to the release's;
//! and any tensor left over that is not a float one.

use crate::args::Args;
use crate::gguf::{bf16_nearest, f16_to_f32, split_level};
use crate::hub::{self, Hub};
use crate::ui::{Done, Refusal, Ui};
use glyd_gpu::json::{self, Value as J};
use glyd_gpu::safetensors::Checkpoint;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The reading's version: a directory made by an earlier one is made again (`materialize`'s key).
pub const VERSION: &str = "quantized-1";

/// The file a directory made of a quantized checkpoint keeps of where it came from.
const SOURCE: &str = "quantized-source.json";

/// E2M1's values, the low three bits the magnitude and the fourth the sign.
const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The nibble of a word AWQ keeps the column `j` of its eight at.
const AWQ_NIBBLE: [u32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

type Res<T> = std::result::Result<T, String>;

// ---- the four decoders: tensors' values in, the matrix [n, k] (row-major, as Hugging Face stores a linear's weight) out ---------------------------------

/// An AWQ matrix (AutoAWQ's GEMM layout, 4 bits): `qweight` [k, n / 8], `qzeros` [groups, n / 8], `scales` [groups, n]; row k's group is k / (k_all / groups).
pub fn awq(qweight: &[u32], qzeros: &[u32], scales: &[f32], k: usize, n: usize, groups: usize) -> Res<Vec<f32>> {
    if n == 0 || k == 0 || groups == 0 || n % 8 != 0 || k % groups != 0 {
        return Err(format!("an AWQ matrix of {k} inputs in {groups} groups and {n} outputs (the outputs are packed eight a word, the groups are equal)"));
    }
    let (words, size) = (n / 8, k / groups);
    if qweight.len() != k * words || qzeros.len() != groups * words || scales.len() != groups * n {
        return Err(format!(
            "an AWQ matrix of {k} x {n} in {groups} groups: {} words of codes, {} of zero points, {} scales",
            qweight.len(),
            qzeros.len(),
            scales.len()
        ));
    }
    let mut out = vec![0f32; n * k];
    for w in 0..words {
        for row in 0..k {
            let g = row / size;
            let (q, z) = (qweight[row * words + w], qzeros[g * words + w]);
            for (j, nibble) in AWQ_NIBBLE.iter().enumerate() {
                let col = w * 8 + j;
                let code = ((q >> (nibble * 4)) & 15) as i32 - ((z >> (nibble * 4)) & 15) as i32;
                out[col * k + row] = code as f32 * scales[g * n + col];
            }
        }
    }
    Ok(out)
}

/// A GPTQ matrix's tensors: `qweight` [ceil(k / pack), n], `qzeros` [groups, ceil(n / pack)], `scales` [groups, n], `g_idx` [k] where the checkpoint has
/// one (else row k's group is k / `group_size`), and `zero_offset`: 1 for the first format (the stored zero point is one less than the one subtracted), 0
/// for `gptq_v2`.
pub struct Gptq<'a> {
    pub qweight: &'a [u32],
    pub qzeros: &'a [u32],
    pub scales: &'a [f32],
    pub g_idx: Option<&'a [i64]>,
    pub bits: u32,
    pub k: usize,
    pub n: usize,
    pub groups: usize,
    pub group_size: usize,
    pub zero_offset: i32,
}

pub fn gptq(t: &Gptq) -> Res<Vec<f32>> {
    let (k, n, groups, bits) = (t.k, t.n, t.groups, t.bits);
    if !matches!(bits, 2 | 4 | 8) || k == 0 || n == 0 || groups == 0 {
        return Err(format!("a GPTQ matrix of {k} x {n} at {bits} bits in {groups} groups"));
    }
    let pack = (32 / bits) as usize;
    let (rows, zwords, mask) = (k.div_ceil(pack), n.div_ceil(pack), (1u32 << bits) - 1);
    if t.qweight.len() != rows * n || t.qzeros.len() != groups * zwords || t.scales.len() != groups * n {
        return Err(format!(
            "a GPTQ matrix of {k} x {n} at {bits} bits in {groups} groups: {} words of codes, {} of zero points, {} scales",
            t.qweight.len(),
            t.qzeros.len(),
            t.scales.len()
        ));
    }
    let group: Vec<usize> = match t.g_idx {
        Some(g) if g.len() != k => return Err(format!("a GPTQ matrix of {k} inputs with a g_idx of {}", g.len())),
        Some(g) => match g.iter().find(|&&x| x < 0 || x as usize >= groups) {
            Some(x) => return Err(format!("a GPTQ matrix of {groups} groups whose g_idx names group {x}")),
            None => g.iter().map(|&x| x as usize).collect(),
        },
        None if t.group_size == 0 || k.div_ceil(t.group_size) != groups => {
            return Err(format!("a GPTQ matrix of {k} inputs in groups of {}, with {groups} groups of scales and no g_idx", t.group_size))
        }
        None => (0..k).map(|i| i / t.group_size).collect(),
    };
    // (a group's zero point, as subtracted: the stored one plus the format's offset, kept to the code's bits, so that a zero point of 0, stored by the
    // first format as all ones, is read as 0)
    let zero = |g: usize, col: usize| (((t.qzeros[g * zwords + col / pack] >> ((col % pack) as u32 * bits)) & mask) as i32 + t.zero_offset) & mask as i32;
    let mut out = vec![0f32; n * k];
    let mut zeros = vec![0i32; groups];
    for col in 0..n {
        for (g, z) in zeros.iter_mut().enumerate() {
            *z = zero(g, col);
        }
        let row = &mut out[col * k..(col + 1) * k];
        for (i, v) in row.iter_mut().enumerate() {
            let g = group[i];
            let q = ((t.qweight[(i / pack) * n + col] >> ((i % pack) as u32 * bits)) & mask) as i32;
            *v = (q - zeros[g]) as f32 * t.scales[g * n + col];
        }
    }
    Ok(out)
}

/// A ModelOpt NVFP4 matrix [rows, cols]: two E2M1 codes a byte (the even column in the low four bits), an E4M3 scale a run of 16 of a row, and the one
/// fp32 number `global` (`weight_scale_2`, the matrix's largest magnitude over 6 x 448) every run's scale is multiplied by: the code's value times its
/// run's scale, which is exact in f32, times `global`, rounded once, as the format's dequantising kernels compute it.
pub fn modelopt_nvfp4(codes: &[u8], scales: &[u8], global: f32, rows: usize, cols: usize) -> Res<Vec<f32>> {
    if cols == 0 || cols % 16 != 0 || codes.len() != rows * cols / 2 || scales.len() != rows * cols / 16 {
        return Err(format!("an NVFP4 matrix of {rows} x {cols}: {} bytes of codes and {} scales", codes.len(), scales.len()));
    }
    if !global.is_finite() {
        return Err(format!("an NVFP4 matrix whose scales' own scale is {global}"));
    }
    if let Some(i) = scales.iter().position(|&b| b & 0x7F == 0x7F) {
        return Err(format!("an NVFP4 matrix whose run {i}'s scale is not a number (E4M3 {:#04x})", scales[i]));
    }
    Ok((0..rows * cols)
        .map(|i| {
            let b = codes[i / 2];
            E2M1[(if i % 2 == 0 { b & 15 } else { b >> 4 }) as usize] * glyd_gpu::fp8::e4m3(scales[i / 16]) * global
        })
        .collect())
}

/// A compressed-tensors `pack-quantized` matrix's tensors: `packed` [n, ceil(k / pack)], `scale` [n, groups], `zero` [ceil(n / pack), groups] where the
/// scheme is not symmetric, `g_idx` [k] where the checkpoint has one (else column k's group is k / (k_all / groups)).
pub struct Packed<'a> {
    pub packed: &'a [u32],
    pub scale: &'a [f32],
    pub zero: Option<&'a [u32]>,
    pub g_idx: Option<&'a [i64]>,
    pub bits: u32,
    pub n: usize,
    pub k: usize,
    pub groups: usize,
}

pub fn packed(t: &Packed) -> Res<Vec<f32>> {
    let (k, n, groups, bits) = (t.k, t.n, t.groups, t.bits);
    if !matches!(bits, 2 | 4 | 8) || k == 0 || n == 0 || groups == 0 {
        return Err(format!("a packed matrix of {n} x {k} at {bits} bits in {groups} groups"));
    }
    let pack = (32 / bits) as usize;
    let (words, zrows, mask, offset) = (k.div_ceil(pack), n.div_ceil(pack), (1u32 << bits) - 1, 1i32 << (bits - 1));
    if t.packed.len() != n * words || t.scale.len() != n * groups || t.zero.is_some_and(|z| z.len() != zrows * groups) {
        return Err(format!(
            "a packed matrix of {n} x {k} at {bits} bits in {groups} groups: {} words of codes, {} scales{}",
            t.packed.len(),
            t.scale.len(),
            t.zero.map_or(String::new(), |z| format!(", {} words of zero points", z.len()))
        ));
    }
    let group: Vec<usize> = match t.g_idx {
        Some(g) if g.len() != k => return Err(format!("a packed matrix of {k} inputs with a g_idx of {}", g.len())),
        Some(g) => match g.iter().find(|&&x| x < 0 || x as usize >= groups) {
            Some(x) => return Err(format!("a packed matrix of {groups} groups whose g_idx names group {x}")),
            None => g.iter().map(|&x| x as usize).collect(),
        },
        None if k % groups != 0 => return Err(format!("a packed matrix of {k} inputs in {groups} groups of scales, which are not equal, and no g_idx")),
        None => (0..k).map(|i| i / (k / groups)).collect(),
    };
    let mut out = vec![0f32; n * k];
    let mut zeros = vec![0i32; groups];
    for row in 0..n {
        if let Some(z) = t.zero {
            for (g, v) in zeros.iter_mut().enumerate() {
                *v = ((z[(row / pack) * groups + g] >> ((row % pack) as u32 * bits)) & mask) as i32 - offset;
            }
        }
        for (i, v) in out[row * k..(row + 1) * k].iter_mut().enumerate() {
            let g = group[i];
            let q = ((t.packed[row * words + i / pack] >> ((i % pack) as u32 * bits)) & mask) as i32 - offset;
            *v = (q - zeros[g]) as f32 * t.scale[row * groups + g];
        }
    }
    Ok(out)
}

/// The bits of a code MLX's affine form takes (`mlx.core.quantize`): 1 to 6, and 8.
pub const MLX_BITS: [u32; 7] = [1, 2, 3, 4, 5, 6, 8];

/// An MLX affine matrix: `codes` the weight's bytes, [n, k * bits / 8] (its 32-bit words' bytes in order), `scales` and `biases` [n, k / group]; row n's
/// code i is bits `i * bits` to `(i + 1) * bits` of the row's bytes read as one little-endian stream, and its weight `scale * q + bias` of its group.
pub fn mlx_affine(codes: &[u8], scales: &[f32], biases: &[f32], bits: u32, group: usize, n: usize, k: usize) -> Res<Vec<f32>> {
    if !MLX_BITS.contains(&bits) || n == 0 || k == 0 || group == 0 || k % group != 0 || (k * bits as usize) % 32 != 0 {
        return Err(format!("an MLX matrix of {n} x {k} at {bits} bits in groups of {group} (its rows are whole 32-bit words of codes, its groups equal)"));
    }
    let (row, groups, mask) = (k * bits as usize / 8, k / group, (1u32 << bits) - 1);
    if codes.len() != n * row || scales.len() != n * groups || biases.len() != n * groups {
        return Err(format!(
            "an MLX matrix of {n} x {k} at {bits} bits in groups of {group}: {} bytes of codes, {} scales, {} biases",
            codes.len(),
            scales.len(),
            biases.len()
        ));
    }
    let mut out = vec![0f32; n * k];
    for (r, (w, c)) in out.chunks_exact_mut(k).zip(codes.chunks_exact(row)).enumerate() {
        for (i, v) in w.iter_mut().enumerate() {
            let (at, shift) = ((i * bits as usize) / 8, (i * bits as usize) % 8);
            // (a code of at most 8 bits starting at bit `shift` of its first byte ends within the next one)
            let two = c[at] as u32 | (*c.get(at + 1).unwrap_or(&0) as u32) << 8;
            let q = (two >> shift) & mask;
            let g = r * groups + i / group;
            *v = scales[g] * q as f32 + biases[g];
        }
    }
    Ok(out)
}

// ---- what a config says of its checkpoint's stored form ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Awq,
    /// `v2`: the `gptq_v2` format, whose stored zero point is the one subtracted.
    Gptq {
        v2: bool,
    },
    Nvfp4,
    Packed,
    /// MLX's affine form (mlx-lm's): a module's bits and group its own where the config's block names it (`Overrides`), else these.
    Mlx,
}

/// A checkpoint's stored form, of its config: the method, the bits of a code and the inputs of a group (GPTQ's, where a matrix has no g_idx; 0 where
/// the config names none, or one group a matrix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheme {
    pub method: Method,
    pub bits: u32,
    pub group_size: usize,
}

impl Scheme {
    /// The form in words (`AWQ INT4`).
    pub fn name(&self) -> String {
        match self.method {
            Method::Awq => format!("AWQ INT{}", self.bits),
            Method::Gptq { .. } => format!("GPTQ INT{}", self.bits),
            Method::Nvfp4 => "ModelOpt NVFP4".to_string(),
            Method::Packed => format!("compressed-tensors pack-quantized INT{}", self.bits),
            Method::Mlx => format!("MLX affine INT{} (groups of {})", self.bits, self.group_size),
        }
    }
}

const BF16_FIX: &str = "Run the model's bf16 release, or a quantization of it in a form the engine decodes (AWQ or GPTQ at 4 bits, a quantized GGUF)";

fn refused(label: &str, what: impl std::fmt::Display) -> Refusal {
    Refusal::unsupported(format!("{label}: {what}"), BF16_FIX)
}

/// MLX's own block of a config.json (mlx-lm's `quantization`, at the top or in its text model's), where it is one: a group size and bits.
fn mlx_block(config: &J) -> Option<&J> {
    let is = |q: &J| q.get("group_size").and_then(J::as_i64).is_some() && q.get("bits").and_then(J::as_i64).is_some();
    config.get("quantization").filter(|q| is(q)).or_else(|| config.get("text_config").and_then(|t| t.get("quantization")).filter(|q| is(q)))
}

/// The modules an MLX block names with their own setting: (bits, group) for one stored so, None for one left in 16 bits (`false`).
pub type Overrides = BTreeMap<String, Option<(u32, usize)>>;

/// The modules MLX's block in `config` names with their own setting (none for a config of another form).
fn mlx_overrides(config: &J) -> Overrides {
    let Some(J::Object(o)) = mlx_block(config) else { return Overrides::new() };
    o.iter()
        .filter(|(k, _)| !matches!(k.as_str(), "group_size" | "bits" | "mode"))
        .filter_map(|(k, v)| match v {
            J::Bool(false) => Some((k.clone(), None)),
            J::Object(_) => {
                let n = |key: &str| v.get(key).and_then(J::as_i64).filter(|x| *x > 0);
                Some((k.clone(), Some((n("bits")? as u32, n("group_size")? as usize))))
            }
            _ => None,
        })
        .collect()
}

/// MLX's mode in words where it is not the affine one this module decodes, of the block or of a module's own setting: None where every one is affine.
fn mlx_mode_refused(q: &J) -> Option<String> {
    let mode = |v: &J| v.get("mode").and_then(J::as_str).map(str::to_ascii_lowercase).filter(|m| m != "affine");
    if let Some(m) = mode(q) {
        return Some(format!("MLX's {m} mode, where the engine decodes MLX's affine mode (integer codes with a scale and a bias a group)"));
    }
    let J::Object(o) = q else { return None };
    o.iter().find_map(|(k, v)| mode(v).map(|m| format!("MLX's {m} mode for {k}, where the engine decodes MLX's affine mode")))
}

/// The `quantization_config` of a config.json: its own, or its text model's; None where it has none.
fn quantization(config: &J) -> Option<&J> {
    fn has(v: &J) -> Option<&J> {
        v.get("quantization_config").filter(|q| q.as_object().is_some())
    }
    has(config).or_else(|| config.get("text_config").and_then(has))
}

/// The stored form a config.json (and, for ModelOpt's older releases, the hf_quant_config.json beside it) names, where it is one of this module's:
/// None for a checkpoint that is not quantized or is of another method (which the engine's other readers load or refuse); a refusal, naming what is
/// not read, for a variant of these four the decoders do not cover.
pub fn scheme_of(config: &J, hf_quant: Option<&J>, label: &str) -> Done<Option<Scheme>> {
    let legacy = hf_quant.and_then(|h| h.get("quantization")).filter(|_| {
        hf_quant.and_then(|h| h.get("producer")).and_then(|p| p.get("name")).and_then(J::as_str).is_some_and(|n| n.eq_ignore_ascii_case("modelopt"))
    });
    // (MLX's own block: mlx-lm writes it as `quantization`, and again as a `quantization_config` that names no method)
    if let Some(q) = mlx_block(config) {
        if let Some(why) = mlx_mode_refused(q) {
            return Err(refused(label, why));
        }
        let (bits, group) = (q.get("bits").and_then(J::as_i64).unwrap_or(0), q.get("group_size").and_then(J::as_i64).unwrap_or(0));
        let named = mlx_overrides(config).into_iter().filter_map(|(m, x)| x.map(|(b, g)| (m, b, g)));
        for (m, b, g) in std::iter::once(("the block".to_string(), bits as u32, group as usize)).chain(named) {
            if !MLX_BITS.contains(&b) || g == 0 {
                return Err(refused(label, format!("MLX's affine mode at {b} bits in groups of {g} for {m}, where its codes are 1 to 6 or 8 bits")));
            }
        }
        return Ok(Some(Scheme { method: Method::Mlx, bits: bits as u32, group_size: group as usize }));
    }
    let Some(q) = quantization(config).or(legacy) else { return Ok(None) };
    let word = |k: &str| q.get(k).and_then(J::as_str).map(str::to_ascii_lowercase);
    let int = |keys: &[&str]| keys.iter().find_map(|k| q.get(k)).and_then(J::as_i64);
    let method = word("quant_method").unwrap_or_else(|| if legacy.is_some() { "modelopt".into() } else { String::new() });
    match method.as_str() {
        "awq" => {
            let bits = int(&["bits", "w_bit"]).unwrap_or(4);
            // (AutoAWQ names the layout `version`, GPTQModel `format`)
            let layout = word("version").or_else(|| word("format")).unwrap_or_else(|| "gemm".into());
            if bits != 4 {
                return Err(refused(label, format!("AWQ at {bits} bits, where the engine decodes AWQ at 4")));
            }
            if layout != "gemm" {
                return Err(refused(label, format!("AWQ in the {layout} layout, where the engine decodes the GEMM layout (qweight packed along the outputs)")));
            }
            if q.get("zero_point").and_then(J::as_bool) == Some(false) {
                return Err(refused(label, "AWQ without zero points (zero_point false), whose codes' reading the format's readers do not agree on"));
            }
            Ok(Some(Scheme { method: Method::Awq, bits: 4, group_size: int(&["group_size", "q_group_size"]).filter(|g| *g > 0).unwrap_or(0) as usize }))
        }
        "gptq" => {
            let bits = int(&["bits"]).unwrap_or(4);
            let format = word("checkpoint_format").or_else(|| word("format")).unwrap_or_else(|| "gptq".into());
            if q.get("is_marlin_format").and_then(J::as_bool) == Some(true) || !matches!(format.as_str(), "gptq" | "gptq_v2") {
                let format = if format == "gptq" { "marlin".into() } else { format };
                return Err(refused(label, format!("GPTQ in the {format} layout, where the engine decodes the gptq and gptq_v2 formats")));
            }
            if !matches!(bits, 2 | 4 | 8) {
                return Err(refused(label, format!("GPTQ at {bits} bits, where the engine decodes GPTQ at 2, 4 and 8 (a word holds a whole number of codes)")));
            }
            Ok(Some(Scheme {
                method: Method::Gptq { v2: format == "gptq_v2" },
                bits: bits as u32,
                group_size: int(&["group_size"]).filter(|g| *g > 0).unwrap_or(0) as usize,
            }))
        }
        "modelopt" => {
            let algo = q.get("quant_algo").and_then(J::as_str).unwrap_or("").to_ascii_uppercase();
            // (ModelOpt's other algorithms, FP8 and the mixed ones, are the engine's other readers' to load or refuse)
            Ok(matches!(algo.as_str(), "NVFP4" | "W4A16_NVFP4").then_some(Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 }))
        }
        "compressed-tensors" => {
            let groups: Vec<&J> = q.get("config_groups").and_then(J::as_object).map(|g| g.iter().map(|(_, v)| v).collect()).unwrap_or_default();
            let top = word("format").unwrap_or_default();
            let format_of = |g: &J| g.get("format").and_then(J::as_str).map_or(top.clone(), str::to_ascii_lowercase);
            let is_int = |g: &J| g.get("weights").and_then(|w| w.get("type")).and_then(J::as_str).is_none_or(|t| t.eq_ignore_ascii_case("int"));
            // (the float forms, MXFP4, NVFP4 and FP8, are the engine's other readers' to load or refuse)
            if groups.is_empty() || !groups.iter().all(|g| is_int(g)) {
                return Ok(None);
            }
            if let Some(f) = groups.iter().map(|g| format_of(g)).find(|f| f != "pack-quantized") {
                return Err(refused(
                    label,
                    format!("compressed-tensors' {f} form of integer weights, where the engine decodes its pack-quantized form (codes packed in 32-bit words)"),
                ));
            }
            let set = |k: &str| q.get(k).is_some_and(|v| !matches!(v, J::Null) && v.as_object().is_none_or(|o| !o.is_empty()));
            for (key, what) in [("sparsity_config", "sparsity"), ("transform_config", "transforms of the weights")] {
                // (a dense sparsity_config says there is none)
                let dense = key == "sparsity_config" && q.get(key).and_then(|s| s.get("format")).and_then(J::as_str).is_some_and(|f| f == "dense");
                if set(key) && !dense {
                    return Err(refused(label, format!("compressed-tensors with {what} ({key}), which the engine does not read")));
                }
            }
            if groups.iter().any(|g| g.get("input_activations").is_some_and(|a| !matches!(a, J::Null))) {
                return Err(refused(label, "compressed-tensors with quantized activations (input_activations), where the engine runs activations in bf16"));
            }
            let bits: Vec<i64> = groups.iter().filter_map(|g| g.get("weights")?.get("num_bits")?.as_i64()).collect();
            let Some(&b) = bits.first().filter(|b| bits.iter().all(|x| x == *b) && bits.len() == groups.len()) else {
                return Err(refused(label, "compressed-tensors groups of different bits, where the engine decodes a checkpoint of one"));
            };
            if !matches!(b, 2 | 4 | 8) {
                return Err(refused(label, format!("compressed-tensors integer weights at {b} bits, where the engine decodes 2, 4 and 8")));
            }
            Ok(Some(Scheme { method: Method::Packed, bits: b as u32, group_size: 0 }))
        }
        _ => Ok(None),
    }
}

// ---- a checkpoint's tensors and the release's tensors they stand for ------------------------------------------------------------------------------------

/// A checkpoint's tensors by name: dtype and shape (its files' headers).
pub type Tensors = BTreeMap<String, (String, Vec<u64>)>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum From {
    /// The checkpoint's tensor of the same name.
    Copy,
    /// The matrix of module `X` (the name without `.weight`), decoded; a GPTQ one with its bits and inputs.
    Awq,
    Gptq {
        bits: u32,
        k: usize,
    },
    Nvfp4,
    /// A stack of experts (`X` U8 [E, N, K/2]), each expert's rows in `parts` equal parts, each part with its own scale of the scales.
    Nvfp4Stack {
        parts: usize,
    },
    Packed,
    /// An MLX affine matrix of its own bits and group.
    Mlx {
        bits: u32,
        group: usize,
    },
}

/// One tensor of the directory made: its name, its shape and where its values come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Out {
    pub name: String,
    pub shape: Vec<u64>,
    pub from: From,
}

/// The suffixes of the tensors a quantized module's matrix is stored in, by method (the first is the codes').
fn suffixes(m: Method) -> &'static [&'static str] {
    match m {
        Method::Awq | Method::Gptq { .. } => &["qweight", "qzeros", "scales", "g_idx"],
        Method::Nvfp4 => &["weight", "weight_scale", "weight_scale_2", "input_scale"],
        Method::Packed => &["weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx"],
        Method::Mlx => &["weight", "scales", "biases"],
    }
}

/// The tensors of the directory made of a checkpoint of `s` whose tensors are `t`: a matrix `X.weight` for every quantized module, every other tensor as
/// it is. None where no tensor is stored as the method stores a matrix (a ModelOpt release with names of its own: the engine's other readers'). A
/// refusal where a module's tensors are not the format's, or a tensor is left over that is no float or integer one.
pub fn outs(s: &Scheme, t: &Tensors, label: &str) -> Done<Option<Vec<Out>>> {
    outs_with(s, t, label, &Overrides::new())
}

/// `outs`, the modules an MLX block names with their own setting `own` (`mlx_overrides`).
pub fn outs_with(s: &Scheme, t: &Tensors, label: &str, own: &Overrides) -> Done<Option<Vec<Out>>> {
    let sfx = suffixes(s.method);
    // (mlx-vlm's names of a vision-language release: its text model under `language_model.model.`, which no description reads)
    if s.method == Method::Mlx {
        if let Some(n) = t.keys().find(|n| n.starts_with("language_model.model.")) {
            return Err(refused(
                label,
                format!("{n}: mlx-vlm's names of a vision-language release (language_model.model.), which are not mapped to the release's names yet"),
            ));
        }
    }
    let dims = |name: &str| t.get(name).map(|(d, shape)| (d.as_str(), shape.as_slice()));
    let bad = |x: &str, what: String| refused(label, format!("{x}: {what}"));
    let mut out = Vec::new();
    let mut used: Vec<String> = Vec::new();
    for (name, (dtype, shape)) in t {
        let Some(x) = name.strip_suffix(sfx[0]).and_then(|x| x.strip_suffix('.')) else { continue };
        let beside = |i: usize| format!("{x}.{}", sfx[i]);
        let (shape, from) = match s.method {
            Method::Awq => {
                let (Some(("I32", [g, zw])), Some((_, [sg, n]))) = (dims(&beside(1)), dims(&beside(2))) else {
                    return Err(bad(x, "an AWQ module without its qzeros (I32) and scales, each of two dimensions".to_string()));
                };
                let [k, w] = shape[..] else { return Err(bad(x, format!("an AWQ qweight of shape {shape:?}"))) };
                if dtype != "I32" || w * 8 != *n || zw != &w || g != sg || *g == 0 || k % g != 0 {
                    return Err(bad(
                        x,
                        format!("AWQ tensors of shapes {shape:?} ({dtype}), [{g}, {zw}] and [{sg}, {n}], which are not one matrix's in the GEMM layout"),
                    ));
                }
                (vec![*n, k], From::Awq)
            }
            Method::Gptq { .. } => {
                let (Some(("I32", [g, _])), Some((_, [sg, n]))) = (dims(&beside(1)), dims(&beside(2))) else {
                    return Err(bad(x, "a GPTQ module without its qzeros (I32) and scales, each of two dimensions".to_string()));
                };
                let [rows, qn] = shape[..] else { return Err(bad(x, format!("a GPTQ qweight of shape {shape:?}"))) };
                if dtype != "I32" || qn != *n || g != sg || rows == 0 {
                    return Err(bad(
                        x,
                        format!("GPTQ tensors of shapes {shape:?} ({dtype}), {g} groups of zero points and [{sg}, {n}], which are not one matrix's"),
                    ));
                }
                // (a module's own bits, where the config's `dynamic` gives it others: the bits its g_idx's length and its words' rows say)
                let (bits, k) = match dims(&beside(3)) {
                    Some((_, [k])) => {
                        let fits = |b: u32| k.div_ceil(32 / b as u64) == rows;
                        match [s.bits, 4, 8, 2].into_iter().find(|b| fits(*b)) {
                            Some(b) => (b, *k),
                            None => {
                                return Err(bad(x, format!("a GPTQ qweight of {rows} rows of words for {k} inputs, which is 2, 4 or 8 bits a code of none")))
                            }
                        }
                    }
                    Some((_, shape)) => return Err(bad(x, format!("a GPTQ g_idx of shape {shape:?}"))),
                    None => (s.bits, rows * (32 / s.bits as u64)),
                };
                (vec![*n, k], From::Gptq { bits, k: k as usize })
            }
            Method::Nvfp4 => {
                // (a module whose `weight` is not codes is not a quantized one)
                let (true, Some(("F8_E4M3", [sn, runs])), Some(_)) = (dtype == "U8", dims(&beside(1)), dims(&beside(2))) else { continue };
                let [n, half] = shape[..] else { return Err(bad(x, format!("NVFP4 codes of shape {shape:?}"))) };
                if *sn != n || runs * 8 != half {
                    return Err(bad(x, format!("NVFP4 codes of shape {shape:?} with scales of [{sn}, {runs}], where a run is 16 of a row")));
                }
                (vec![n, half * 2], From::Nvfp4)
            }
            Method::Packed => {
                let Some((_, [sn, _])) = dims(&beside(1)) else { return Err(bad(x, "a packed module without its weight_scale of two dimensions".to_string())) };
                let [n, words] = shape[..] else { return Err(bad(x, format!("packed codes of shape {shape:?}"))) };
                if dtype != "I32" || *sn != n {
                    return Err(bad(x, format!("packed codes of shape {shape:?} ({dtype}) with scales of {sn} rows")));
                }
                // (the inputs are weight_shape's, read with the values; a matrix's words are whole where its inputs are a multiple of a word's codes)
                (vec![n, words * (32 / s.bits as u64)], From::Packed)
            }
            Method::Mlx => {
                // (a module whose weight is not 32-bit words beside its scales is not a quantized one: a norm's, a float matrix the recipe left)
                let (true, Some((_, sshape))) = (dtype == "U32", dims(&beside(1))) else { continue };
                let (bits, group) = match own.get(x) {
                    Some(Some(setting)) => *setting,
                    Some(None) => return Err(bad(x, "codes of a module the config's quantization block leaves in 16 bits (false)".to_string())),
                    None => (s.bits, s.group_size),
                };
                let Some((_, bshape)) = dims(&beside(2)) else {
                    return Err(bad(x, "an MLX affine module without its biases (the affine mode keeps a scale and a bias a group)".to_string()));
                };
                let [n, words] = shape[..] else {
                    return Err(bad(
                        x,
                        format!("MLX codes of shape {shape:?}: experts stacked as mlx-lm's switch layers are not mapped to the release's names yet"),
                    ));
                };
                let k = words * 32 / bits as u64;
                if (words * 32) % bits as u64 != 0 || k % group as u64 != 0 || sshape != [n, k / group as u64] || bshape != sshape {
                    return Err(bad(
                        x,
                        format!(
                            "MLX codes of shape {shape:?} with scales of {sshape:?} and biases of {bshape:?}, which are not one matrix's at {bits} bits in \
                             groups of {group}"
                        ),
                    ));
                }
                (vec![n, k], From::Mlx { bits, group })
            }
        };
        used.extend((0..sfx.len()).map(beside).filter(|n| t.contains_key(n)));
        out.push(Out { name: format!("{x}.weight"), shape, from });
    }
    // (ModelOpt's stacks of experts: the parameter's codes beside its scales by its name, `X_weight_scale` and `X_weight_scale_2`)
    if s.method == Method::Nvfp4 {
        for (name, (dtype, shape)) in t {
            let beside = |sfx: &str| format!("{name}_{sfx}");
            let (true, Some(("F8_E4M3", sc)), Some(("F32", g))) = (dtype == "U8", dims(&beside("weight_scale")), dims(&beside("weight_scale_2"))) else {
                continue;
            };
            let [e, n, half] = shape[..] else { return Err(bad(name, format!("NVFP4 codes of a stack of shape {shape:?}"))) };
            let parts = match g {
                [ge] if *ge == e => 1,
                [ge, p] if *ge == e && *p > 0 && n % p == 0 => *p as usize,
                other => return Err(bad(name, format!("a stack of {e} experts whose scales' own scale is of shape {other:?}"))),
            };
            if sc != [e, n, half / 8] || half % 8 != 0 {
                return Err(bad(name, format!("NVFP4 codes of a stack of shape {shape:?} with scales of {sc:?}, where a run is 16 of a row")));
            }
            used.extend(["weight_scale", "weight_scale_2", "input_scale"].iter().map(|x| beside(x)).filter(|n| t.contains_key(n)));
            used.push(name.clone());
            out.push(Out { name: name.clone(), shape: vec![e, n, half * 2], from: From::Nvfp4Stack { parts } });
        }
    }
    if out.is_empty() {
        return Ok(None);
    }
    for (name, (dtype, shape)) in t {
        if used.contains(name) {
            continue;
        }
        let stray = ["qweight", "qzeros", "weight_packed", "weight_scale", "weight_scale_2", "weight_zero_point", "weight_global_scale"]
            .iter()
            .chain(if s.method == Method::Mlx { &["scales", "biases"][..] } else { &[] })
            .any(|s| name.strip_suffix(s).is_some_and(|x| x.ends_with('.')))
            || (s.method == Method::Mlx && dtype == "U32");
        if stray || !matches!(dtype.as_str(), "BF16" | "F16" | "F32" | "F64" | "I64" | "I32" | "I16" | "I8" | "U8" | "BOOL") {
            return Err(refused(
                label,
                format!("the tensor {name} ({dtype}) is of another stored form than {}, which the engine does not decode here", s.name()),
            ));
        }
        if out.iter().any(|o| o.name == *name) {
            return Err(refused(label, format!("the tensor {name} beside the same module's quantized matrix")));
        }
        out.push(Out { name: name.clone(), shape: shape.clone(), from: From::Copy });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Some(out))
}

/// The config.json of the 16-bit directory an MLX checkpoint whose config is `config` is decoded into (`config_made`: without its quantization block);
/// None for a config that is not an MLX checkpoint's, or one refused. The fixture configs of the recorded MLX releases are held as it (src/addfamily.rs).
pub fn mlx_made_config(config: &serde_json::Value) -> Option<serde_json::Value> {
    let c = json::parse(&config.to_string()).ok()?;
    let s = scheme_of(&c, None, "config.json").ok()??;
    (s.method == Method::Mlx).then(|| serde_json::from_str(&config_made(&c)).ok()).flatten()
}

/// The 16-bit directory a checkpoint whose config is `config` and whose tensors are `t` is decoded into: its config (`config_made`: no quantization) and
/// its tensors (`outs`: every decoded matrix `X.weight` in bf16, every other tensor as it is), where the config names one of this module's stored forms;
/// None for another checkpoint, and for one refused. What a recorded header of such a checkpoint is held to by the descriptions' tests: what the engine
/// loads.
pub fn decoded(config: &serde_json::Value, t: &Tensors) -> Option<(serde_json::Value, Tensors)> {
    let c = json::parse(&config.to_string()).ok()?;
    let s = scheme_of(&c, None, "config.json").ok()??;
    let o = outs_with(&s, t, "config.json", &mlx_overrides(&c)).ok()??;
    let made = serde_json::from_str(&config_made(&c)).ok()?;
    Some((made, o.into_iter().map(|o| (o.name.clone(), if o.from == From::Copy { t[&o.name].clone() } else { ("BF16".to_string(), o.shape) })).collect()))
}

/// What a command says the checkpoint holds (`AWQ INT4 (168 matrices)`).
fn held(s: &Scheme, outs: &[Out]) -> String {
    format!("{} ({} matrices)", s.name(), outs.iter().filter(|o| o.from != From::Copy).count())
}

/// What a command says of a quantized checkpoint `label` that holds `types` (`held`), before it reads or plans it.
fn said(label: &str, types: &str) -> String {
    format!(
        "glyd: {label} holds quantized weights: {types}. Each matrix is decoded to the values its format's readers compute from its codes, scales and zero points (MLX's: biases) and held as bf16 \
         (rounded to the nearest), so the model is as lossy as the checkpoint is, not the release's weights, and takes a 16-bit model's memory at the level it runs at"
    )
}

/// What the quantized checkpoint a directory was made from holds (`materialize` and `plan_dir` write it to its `quantized-source.json`); None for another
/// directory. `dir` may carry a level's tag (`DIR:kestrel`).
pub fn of(dir: &str) -> Option<String> {
    let p = Path::new(dir);
    let p = if p.is_dir() { p } else { Path::new(split_level(dir).0) };
    let v = json::parse(&std::fs::read_to_string(p.join(SOURCE)).ok()?).ok()?;
    v.get("quantized").and_then(J::as_str).map(str::to_string)
}

/// What a directory made of a quantized file or checkpoint holds, and what it was: a quantized GGUF file's types (`gguf::quantized_of`) or a quantized
/// checkpoint's form (`of`). None for another directory.
pub fn lossy_source(dir: &str) -> Option<(String, &'static str)> {
    crate::gguf::quantized_of(dir).map(|q| (q, "GGUF file")).or_else(|| of(dir).map(|q| (q, "checkpoint")))
}

/// What `/v1/glyd/info`'s `precision.weights`, a run's first lines and `fit`'s quality line say of a level whose weights are those of a quantized
/// `kind` (`lossy_source`) that holds `q`.
pub fn lossy_words(q: &str, kind: &str) -> String {
    if kind == "GGUF file" {
        format!("the weights of a quantized GGUF file ({q}), each tensor decoded to llama.cpp's values and held as bf16: as lossy as the file, not the release's weights")
    } else {
        format!(
            "the weights of a quantized checkpoint ({q}), each matrix decoded to the values its format's readers compute and held as bf16: as lossy as the checkpoint, not the release's weights"
        )
    }
}

// ---- the values -----------------------------------------------------------------------------------------------------------------------------------------

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A float tensor's values as f32 (F64's rounded), None for another dtype.
fn floats(dtype: &str, b: &[u8]) -> Option<Vec<f32>> {
    Some(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F64" => b.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect(),
        _ => return None,
    })
}

/// An integer tensor's values (a g_idx, a weight_shape), None for another dtype.
fn ints(dtype: &str, b: &[u8]) -> Option<Vec<i64>> {
    Some(match dtype {
        "I32" => b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect(),
        "I64" => b.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect(),
        _ => return None,
    })
}

/// The matrix `o` (not a copied tensor) of the checkpoint `ck` of `s`, decoded: its values, [n, k].
pub fn decode(ck: &Checkpoint, s: &Scheme, o: &Out, label: &str) -> Done<Vec<f32>> {
    let x = o.name.strip_suffix(".weight").unwrap_or(&o.name);
    let bad = |what: String| refused(label, format!("{x}: {what}"));
    let sfx = suffixes(s.method);
    let read = |i: usize| ck.read(&format!("{x}.{}", sfx[i])).map_err(|e| Refusal::new(format!("{label}: {e}"), ""));
    let dtype = |i: usize| ck.get(&format!("{x}.{}", sfx[i])).map(|(_, t)| (t.dtype.clone(), t.shape.clone()));
    let scales = |i: usize| -> Done<Vec<f32>> {
        let (d, _) = dtype(i).ok_or_else(|| bad(format!("no {}", sfx[i])))?;
        floats(&d, &read(i)?).ok_or_else(|| bad(format!("scales stored as {d}")))
    };
    let g_idx = |i: usize| -> Done<Option<Vec<i64>>> {
        let Some((d, _)) = dtype(i) else { return Ok(None) };
        ints(&d, &read(i)?).map(Some).ok_or_else(|| bad(format!("a g_idx stored as {d}")))
    };
    let (n, k) = (o.shape[0] as usize, o.shape[1] as usize);
    match (&o.from, s.method) {
        (From::Awq, _) => {
            let groups = dtype(2).map_or(0, |(_, shape)| shape[0] as usize);
            awq(&words(&read(0)?), &words(&read(1)?), &scales(2)?, k, n, groups).map_err(bad)
        }
        (From::Gptq { bits, k }, Method::Gptq { v2 }) => {
            let groups = dtype(2).map_or(0, |(_, shape)| shape[0] as usize);
            let (qweight, qzeros, sc, idx) = (words(&read(0)?), words(&read(1)?), scales(2)?, g_idx(3)?);
            // (the config's group, where it is this matrix's; else one group a matrix, or equal groups of the size the scales' count says)
            let size = match s.group_size {
                g if g > 0 && k.div_ceil(g) == groups => g,
                _ if groups > 0 && k % groups == 0 => k / groups,
                g => g,
            };
            let t = Gptq {
                qweight: &qweight,
                qzeros: &qzeros,
                scales: &sc,
                g_idx: idx.as_deref(),
                bits: *bits,
                k: *k,
                n,
                groups,
                group_size: size,
                zero_offset: if v2 { 0 } else { 1 },
            };
            gptq(&t).map_err(bad)
        }
        (From::Nvfp4Stack { .. }, _) => {
            let experts = o.shape[0] as usize;
            let mut out = Vec::with_capacity(o.shape.iter().product::<u64>() as usize);
            for e in 0..experts {
                out.extend(decode_expert(ck, o, e, label)?);
            }
            Ok(out)
        }
        (From::Nvfp4, _) => {
            let g = read(2)?;
            let (Some((d, _)), 4) = (dtype(2), g.len()) else { return Err(bad("a weight_scale_2 that is not one fp32 number".to_string())) };
            if d != "F32" {
                return Err(bad(format!("a weight_scale_2 stored as {d}")));
            }
            modelopt_nvfp4(&read(0)?, &read(1)?, f32::from_le_bytes([g[0], g[1], g[2], g[3]]), n, k).map_err(bad)
        }
        (From::Packed, _) => {
            let groups = dtype(1).map_or(0, |(_, shape)| shape[1] as usize);
            // (the matrix's own shape, where the checkpoint keeps it: its inputs are those, of the words' codes)
            let k = match dtype(3) {
                Some((d, _)) => match ints(&d, &read(3)?).as_deref() {
                    Some(&[sn, sk]) if sn == n as i64 && sk > 0 && (sk as usize).div_ceil(32 / s.bits as usize) * (32 / s.bits as usize) == k => sk as usize,
                    other => return Err(bad(format!("a weight_shape of {other:?} for {n} rows of {k} codes"))),
                },
                None => k,
            };
            if k != o.shape[1] as usize {
                return Err(bad(format!(
                    "{k} inputs, which do not fill its words (the engine reads a packed matrix whose inputs are a multiple of {})",
                    32 / s.bits
                )));
            }
            let zero = match dtype(2) {
                Some((d, _)) if d == "I32" => Some(words(&read(2)?)),
                Some((d, _)) => return Err(bad(format!("zero points stored as {d}"))),
                None => None,
            };
            let (codes, sc, idx) = (words(&read(0)?), scales(1)?, g_idx(4)?);
            packed(&Packed { packed: &codes, scale: &sc, zero: zero.as_deref(), g_idx: idx.as_deref(), bits: s.bits, n, k, groups }).map_err(bad)
        }
        (From::Mlx { bits, group }, _) => mlx_affine(&read(0)?, &scales(1)?, &scales(2)?, *bits, *group, n, k).map_err(bad),
        _ => Err(bad("not a quantized matrix".to_string())),
    }
}

/// Expert `e` of the stack `o` (`From::Nvfp4Stack`) of the checkpoint `ck`, decoded: its values [N, K], each part of its rows by its own scale of the scales.
/// Its codes and scales are read from the file alone (a stack is too large to be read whole).
pub fn decode_expert(ck: &Checkpoint, o: &Out, e: usize, label: &str) -> Done<Vec<f32>> {
    let From::Nvfp4Stack { parts } = o.from else { return Err(refused(label, format!("{}: not a stack of NVFP4 experts", o.name))) };
    let bad = |what: String| refused(label, format!("{}: {what}", o.name));
    let (experts, n, k) = (o.shape[0] as usize, o.shape[1] as usize, o.shape[2] as usize);
    // (bytes [from, from + len) of tensor `name`, from its file)
    let part = |name: &str, from: u64, len: u64| -> Done<Vec<u8>> {
        let (f, t) = ck.get(name).ok_or_else(|| bad(format!("no {name}")))?;
        if from + len > t.bytes {
            return Err(bad(format!("{name}: {len} bytes from {from}, past its {}", t.bytes)));
        }
        let piece = glyd_gpu::safetensors::TensorInfo { dtype: t.dtype.clone(), shape: vec![len], offset: t.offset + from, bytes: len };
        f.read(&piece).map_err(|err| Refusal::new(format!("{label}: {err}"), ""))
    };
    if e >= experts || parts == 0 || n % parts != 0 {
        return Err(bad(format!("expert {e} of {experts} in {parts} parts of {n} rows")));
    }
    let (codes, runs) = ((n * k / 2) as u64, (n * k / 16) as u64);
    let c = part(&o.name, e as u64 * codes, codes)?;
    let sc = part(&format!("{}_weight_scale", o.name), e as u64 * runs, runs)?;
    let g = part(&format!("{}_weight_scale_2", o.name), (e * parts * 4) as u64, (parts * 4) as u64)?;
    let rows = n / parts;
    let mut out = Vec::with_capacity(n * k);
    for p in 0..parts {
        let global = f32::from_le_bytes([g[4 * p], g[4 * p + 1], g[4 * p + 2], g[4 * p + 3]]);
        let (c0, s0) = (p * rows * k / 2, p * rows * k / 16);
        out.extend(modelopt_nvfp4(&c[c0..c0 + rows * k / 2], &sc[s0..s0 + rows * k / 16], global, rows, k).map_err(|w| bad(format!("expert {e}: {w}")))?);
    }
    Ok(out)
}

// ---- the directory made -----------------------------------------------------------------------------------------------------------------------------------

/// A checkpoint's tensors by its files' headers.
fn tensors_of(ck: &Checkpoint) -> Tensors {
    ck.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), (t.dtype.clone(), t.shape.clone())))).collect()
}

/// The config.json of the directory made: the checkpoint's without its `quantization_config` (its text model's too), its dtype bfloat16.
fn config_made(config: &J) -> String {
    fn strip(v: &J, depth: usize) -> J {
        let J::Object(o) = v else { return v.clone() };
        J::Object(
            o.iter()
                .filter(|(k, _)| k != "quantization_config" && k != "quantization")
                .map(|(k, v)| match k.as_str() {
                    "torch_dtype" | "dtype" if v.as_str().is_some() => (k.clone(), J::String("bfloat16".into())),
                    "text_config" if depth == 0 => (k.clone(), strip(v, 1)),
                    _ => (k.clone(), v.clone()),
                })
                .collect(),
        )
    }
    json::to_python(&strip(config, 0), 2) + "\n"
}

/// What the bytes of a tensor copied are written as: BF16 as it is; a float matrix rounded to bf16; a float vector in bf16 where every value is a
/// bf16 value, else in f32; an integer tensor as it is.
fn copied(dtype: &str, dims: usize, bytes: Vec<u8>) -> (&'static str, Vec<u8>) {
    let as_static = |d: &str| ["BF16", "F16", "F32", "F64", "I64", "I32", "I16", "I8", "U8", "BOOL"].into_iter().find(|s| *s == d).unwrap_or("U8");
    if dtype == "BF16" {
        return ("BF16", bytes);
    }
    let Some(v) = floats(dtype, &bytes) else { return (as_static(dtype), bytes) };
    if dims >= 2 || v.iter().all(|x| x.to_bits() & 0xffff == 0) {
        ("BF16", v.iter().flat_map(|x| bf16_nearest(*x).to_le_bytes()).collect())
    } else {
        ("F32", v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

/// The small files of a checkpoint's directory the directory made keeps: every file but the weights, the config and the quantization's own files.
fn kept(name: &str, size: u64) -> bool {
    const NOT: [&str; 4] = ["config.json", "quantize_config.json", "quant_config.json", "hf_quant_config.json"];
    const WEIGHTS: [&str; 8] = [".safetensors", ".bin", ".gguf", ".pt", ".pth", ".onnx", ".h5", ".msgpack"];
    !name.starts_with('.')
        && !NOT.contains(&name)
        && !glyd_gpu::safetensors::INDEX_NAMES.contains(&name)
        && !WEIGHTS.iter().any(|w| name.ends_with(w))
        && name != SOURCE
        && size <= 64 << 20
}

/// A checkpoint in `dir` whose config names one of this module's stored forms: its config, its scheme, its tensors and the directory's tensors.
struct Read {
    config: J,
    text: String,
    scheme: Scheme,
    ck: Checkpoint,
    outs: Vec<Out>,
}

fn read_dir(dir: &Path, label: &str) -> Done<Option<Read>> {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return Ok(None) };
    let Ok(config) = json::parse(&text) else { return Ok(None) };
    let hf = std::fs::read_to_string(dir.join("hf_quant_config.json")).ok().and_then(|t| json::parse(&t).ok());
    // (a directory this module made is a 16-bit checkpoint: its config has no quantization)
    let Some(scheme) = scheme_of(&config, hf.as_ref(), label)? else { return Ok(None) };
    let Ok(ck) = Checkpoint::open(dir) else { return Ok(None) };
    Ok(outs_with(&scheme, &tensors_of(&ck), label, &mlx_overrides(&config))?.map(|outs| Read { config, text, scheme, ck, outs }))
}

fn sanitized(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '.') { c } else { '_' }).collect()
}

/// The directory's name under the cache: a Hub repo's as the Hub's cache names it (`models--ORG--NAME/KEY`, so that the model is served by its repo's
/// name), another directory's by its last name.
fn made_name(label: &str, dir: &Path, key: &str) -> PathBuf {
    if crate::store::looks_like_repo(label) && !Path::new(label).exists() {
        return Path::new(&format!("models--{}", label.replace('/', "--"))).join(key);
    }
    let last = dir.file_name().map_or_else(|| "model".to_string(), |n| n.to_string_lossy().into_owned());
    PathBuf::from(format!("{}-{key}", sanitized(&last)))
}

/// The 16-bit Hugging Face directory of the quantized checkpoint in `dir` (called `label`), made under `root` where it is not there, or None where the
/// checkpoint is not one of this module's stored forms: its config without the quantization, its small files, and model.safetensors with every matrix
/// decoded. A form not decoded is refused before anything is written.
pub fn materialize(dir: &Path, label: &str, root: &Path, log: &dyn Fn(&str)) -> Done<Option<PathBuf>> {
    let Some(r) = read_dir(dir, label)? else { return Ok(None) };
    let types = held(&r.scheme, &r.outs);
    log(&said(label, &types));
    let stamp: Vec<String> =
        r.ck.files
            .iter()
            .map(|f| {
                let m = std::fs::metadata(&f.path).ok();
                let secs = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                format!("{}:{}:{secs}", f.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()), m.map_or(0, |m| m.len()))
            })
            .collect();
    let mut h = Sha256::new();
    h.update(VERSION.as_bytes());
    h.update(r.text.as_bytes());
    h.update(stamp.join(",").as_bytes());
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let out = root.join(made_name(label, dir, &key));
    let source = json::to_python(
        &J::Object(vec![
            ("model".into(), J::String(label.to_string())),
            ("method".into(), J::String(r.scheme.name())),
            ("quantized".into(), J::String(types)),
            ("files".into(), J::String(stamp.join(","))),
        ]),
        2,
    );
    if out.join("model.safetensors").exists() && std::fs::read_to_string(out.join(SOURCE)).is_ok_and(|t| t == source) {
        return Ok(Some(out));
    }
    let _ = std::fs::remove_dir_all(&out);
    let parent = out.parent().unwrap_or(root);
    let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", root.display()), "");
    std::fs::create_dir_all(parent).map_err(io)?;
    let bytes: u64 = r.outs.iter().map(|o| o.shape.iter().product::<u64>() * 2).sum();
    if let Some(free) = hub::disk_free(parent).filter(|f| *f < bytes) {
        return Err(Refusal::new(
            format!("{label}: its weights decoded take {:.1} GB, and {} has {:.1} GB free", bytes as f64 / 1e9, parent.display(), free as f64 / 1e9),
            "Free some disk space (glyd ls lists what is kept), or set GLYD_CACHE to a disk with more",
        ));
    }
    let tmp = parent.join(format!(".tmp-{}-{key}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(io)?;
    log(&format!("glyd: decoding {label} as a 16-bit checkpoint ({:.1} GB of bf16 weights) in {}", bytes as f64 / 1e9, crate::os::tilde(&out)));
    let made = (|| -> Done<()> {
        std::fs::write(tmp.join("config.json"), config_made(&r.config)).map_err(io)?;
        for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
            let (name, meta) = (e.file_name().to_string_lossy().into_owned(), std::fs::metadata(e.path()));
            if meta.is_ok_and(|m| m.is_file() && kept(&name, m.len())) {
                std::fs::copy(e.path(), tmp.join(&name)).map_err(io)?;
            }
        }
        std::fs::write(tmp.join(SOURCE), &source).map_err(io)?;
        write_safetensors(&r, &tmp.join("model.safetensors"), label)
    })();
    if let Err(e) = made {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    if std::fs::rename(&tmp, &out).is_err() {
        // (another run made it first)
        let _ = std::fs::remove_dir_all(&tmp);
        if !out.join("model.safetensors").exists() {
            return Err(Refusal::new(format!("{}: cannot be made", out.display()), ""));
        }
    }
    Ok(Some(out))
}

/// Writes the directory's tensors to `out` as one safetensors file, in the order of their names: a decoded matrix in bf16, a copied tensor as `copied`
/// has it. A tensor is read, decoded and written at a time.
fn write_safetensors(r: &Read, out: &Path, label: &str) -> Done<()> {
    let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", out.display()), "");
    let get = |name: &str| r.ck.read(name).map_err(|e| Refusal::new(format!("{label}: {e}"), ""));
    // (a copied vector's dtype is its values': read here, where the header is made, and again where it is written)
    let mut entries = vec![("__metadata__".to_string(), J::Object(vec![("format".into(), J::String("pt".into()))]))];
    let mut pos = 0u64;
    for o in &r.outs {
        let n: u64 = o.shape.iter().product();
        let (dtype, bytes) = match (&o.from, r.ck.get(&o.name)) {
            (From::Copy, Some((_, t))) if t.dtype == "BF16" || (o.shape.len() >= 2 && floats(&t.dtype, &[]).is_some()) => ("BF16", n * 2),
            (From::Copy, Some((_, t))) => {
                let (d, b) = copied(&t.dtype, o.shape.len(), get(&o.name)?);
                (d, b.len() as u64)
            }
            _ => ("BF16", n * 2),
        };
        entries.push((
            o.name.clone(),
            J::Object(vec![
                ("dtype".into(), J::String(dtype.into())),
                ("shape".into(), J::Array(o.shape.iter().map(|d| J::Number(d.to_string())).collect())),
                ("data_offsets".into(), J::Array(vec![J::Number(pos.to_string()), J::Number((pos + bytes).to_string())])),
            ]),
        ));
        pos += bytes;
    }
    let mut header = json::to_compact(&J::Object(entries)).into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(out).map_err(io)?);
    w.write_all(&(header.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(&header).map_err(io)?;
    for o in &r.outs {
        // (a stack of experts an expert at a time)
        if let From::Nvfp4Stack { .. } = o.from {
            for e in 0..o.shape[0] as usize {
                let bytes: Vec<u8> = decode_expert(&r.ck, o, e, label)?.iter().flat_map(|v| bf16_nearest(*v).to_le_bytes()).collect();
                w.write_all(&bytes).map_err(io)?;
            }
            continue;
        }
        let bytes = match (&o.from, r.ck.get(&o.name)) {
            (From::Copy, Some((_, t))) => copied(&t.dtype.clone(), o.shape.len(), get(&o.name)?).1,
            _ => decode(&r.ck, &r.scheme, o, label)?.iter().flat_map(|v| bf16_nearest(*v).to_le_bytes()).collect(),
        };
        w.write_all(&bytes).map_err(io)?;
    }
    w.flush().map_err(io)
}

/// A planning command's directory for a quantized checkpoint (what `fit`, `supports`, `preflight` and `costs` read of a model: its config.json, its
/// generation_config.json and its tensors by their headers), made under `root` where it is not there: the same refusals as a run's, and no weights, so
/// that nothing is read of the data. None where the checkpoint is not one of this module's stored forms.
pub fn plan_dir(
    config_text: &str,
    hf_quant: Option<&str>,
    generation: Option<&str>,
    tensors: &Tensors,
    label: &str,
    root: &Path,
    log: &dyn Fn(&str),
) -> Done<Option<PathBuf>> {
    let Ok(config) = json::parse(config_text) else { return Ok(None) };
    let hf = hf_quant.and_then(|t| json::parse(t).ok());
    let Some(scheme) = scheme_of(&config, hf.as_ref(), label)? else { return Ok(None) };
    let Some(outs) = outs_with(&scheme, tensors, label, &mlx_overrides(&config))? else { return Ok(None) };
    let types = held(&scheme, &outs);
    log(&said(label, &types));
    let source = json::to_python(&J::Object(vec![("model".into(), J::String(label.to_string())), ("quantized".into(), J::String(types))]), 2);
    let made = config_made(&config);
    let table = crate::sizes::Table {
        rows: outs
            .iter()
            .map(|o| crate::sizes::Row { name: o.name.clone(), dtype: "BF16".to_string(), shape: o.shape.clone(), bytes: o.shape.iter().product::<u64>() * 2 })
            .collect(),
    };
    let mut h = Sha256::new();
    h.update(VERSION.as_bytes());
    h.update(made.as_bytes());
    h.update(generation.unwrap_or("").as_bytes());
    h.update(source.as_bytes());
    h.update(table.total_bytes().to_le_bytes());
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let dir = root.join(made_name(label, Path::new(label), &key));
    if !dir.join("config.json").exists() {
        let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", dir.display()), "");
        let parent = dir.parent().unwrap_or(root);
        let tmp = parent.join(format!(".tmp-{}-{key}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(io)?;
        if let Some(g) = generation {
            std::fs::write(tmp.join("generation_config.json"), g).map_err(io)?;
        }
        std::fs::write(tmp.join("config.json"), &made).map_err(io)?;
        std::fs::write(tmp.join(SOURCE), &source).map_err(io)?;
        table.write(&tmp.join(crate::sizes::GGUF_TENSORS));
        if std::fs::rename(&tmp, &dir).is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
    Ok(Some(dir))
}

// ---- a model given as a quantized checkpoint ---------------------------------------------------------------------------------------------------------------

/// MODEL as the engine's commands take it, made a 16-bit Hugging Face directory where it is a quantized checkpoint of one of this module's stored forms:
/// a directory, or a Hub repo (in the local cache, else on the Hub, which is downloaded for a run). Some(the directory, with MODEL's `:level` kept), or
/// None where MODEL is not one of these. `plan`: for a planning command (`plan_dir`): the directory has the config and the tensors' table alone, and a
/// repo that is not downloaded is read by its files' headers.
pub fn resolve(model: &str, log: &dyn Fn(&str), plan: bool) -> Done<Option<String>> {
    let (path, level) = split_level(model);
    let cache = crate::store::cache_root();
    let local = |dir: &Path, label: &str| -> Done<Option<String>> {
        let made = if plan {
            let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return Ok(None) };
            // (a config that names no quantization is not read further)
            if json::parse(&text).ok().is_none_or(|c| quantization(&c).is_none() && mlx_block(&c).is_none()) && !dir.join("hf_quant_config.json").exists() {
                return Ok(None);
            }
            let Ok(ck) = Checkpoint::open(dir) else { return Ok(None) };
            let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
            plan_dir(
                &text,
                read("hf_quant_config.json").as_deref(),
                read("generation_config.json").as_deref(),
                &tensors_of(&ck),
                label,
                &cache.join("quantized-plan"),
                log,
            )?
        } else {
            materialize(dir, label, &cache.join("quantized"), log)?
        };
        Ok(made.map(|d| format!("{}{level}", d.display())))
    };
    let p = Path::new(path);
    if p.is_dir() {
        return local(p, path);
    }
    if p.exists() || !crate::store::looks_like_repo(path) {
        return Ok(None);
    }
    if let Ok(s) = glyd_gpu::save::Source::find(path) {
        if s.dir.join("config.json").exists() && glyd_gpu::safetensors::holds_checkpoint(&s.dir) {
            return local(&s.dir, path);
        }
    }
    if hub::offline() {
        return Ok(None);
    }
    // not downloaded: the Hub's listing and the repo's config say whether it is one of these (a Hub that does not answer is the usual path's to report)
    let hub = Hub::from_env();
    let Ok(remote) = hub.list(path, "main") else { return Ok(None) };
    // (a quantized checkpoint's codes are integers or bytes: a repo the Hub counts none of is not one)
    if !remote.dtypes.is_empty() && !remote.dtypes.iter().any(|(d, n)| matches!(d.as_str(), "I32" | "U8" | "U32") && *n > 0) {
        return Ok(None);
    }
    let has = |f: &str| remote.files.iter().any(|e| e.path == f);
    if !has("config.json") || !remote.files.iter().any(|e| e.path.ends_with(".safetensors")) {
        return Ok(None);
    }
    let Ok(text) = hub.text(path, &remote.commit, "config.json") else { return Ok(None) };
    let fetch = |f: &str| has(f).then(|| hub.text(path, &remote.commit, f).ok()).flatten();
    let hf = fetch("hf_quant_config.json");
    let Ok(config) = json::parse(&text) else { return Ok(None) };
    if scheme_of(&config, hf.as_deref().and_then(|t| json::parse(t).ok()).as_ref(), path)?.is_none() {
        return Ok(None);
    }
    if plan {
        let Ok(table) = crate::sizes::Table::from_hub(&hub, &remote) else { return Ok(None) };
        let tensors: Tensors = table.rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let dir = plan_dir(&text, hf.as_deref(), fetch("generation_config.json").as_deref(), &tensors, path, &cache.join("quantized-plan"), log)?;
        return Ok(dir.map(|d| format!("{}{level}", d.display())));
    }
    let wanted = hub::wanted(&remote);
    let need = hub.missing(&remote, &wanted);
    if need > 0 {
        log(&format!("glyd: {path} is a quantized checkpoint: downloading it ({:.1} GB)", need as f64 / 1e9));
    }
    let last = std::cell::Cell::new(std::time::Instant::now());
    let snap = hub
        .fetch(&remote, &wanted, &|done, total| {
            if last.get().elapsed().as_secs() >= 5 {
                last.set(std::time::Instant::now());
                log(&format!("glyd: {path}: {:.1} of {:.1} GB", done as f64 / 1e9, total as f64 / 1e9));
            }
        })
        .map_err(|e| match e {
            hub::HubError::Denied(_) => crate::store::refused(&hub, path, Some(&remote)),
            e => Refusal::from(e),
        })?;
    // (the snapshot named by its revision once every file is in, so that a later run, offline too, finds it)
    hub.pin(&remote).map_err(Refusal::from)?;
    if need > 0 {
        log(&crate::license::line(path, &remote.license, hub.endpoint()));
    }
    local(&snap, path)
}

/// `glyd-engine run|serve|prepare|verify|fit|supports|preflight|costs MODEL` with MODEL a quantized checkpoint (see `resolve`): MODEL replaced by its
/// 16-bit directory (a planning command's has the config and the tensors' table alone). Some(exit status) where it is refused, the reason said.
pub fn resolve_args(a: &mut Args) -> Option<i32> {
    let plan = match a.pos.first().map(String::as_str) {
        Some("run" | "serve" | "prepare" | "verify") => false,
        Some("fit" | "supports" | "preflight" | "costs") => true,
        _ => return None,
    };
    let model = a.pos.get(1)?.clone();
    match resolve(&model, &|s| eprintln!("{s}"), plan) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator of numbers (the same every run).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as u32
        }
        /// A scale an fp16 holds exactly: a multiple of 1/64 from 1/64 to 2.
        fn scale(&mut self) -> f32 {
            (self.next(128) + 1) as f32 / 64.0
        }
    }

    /// Codes packed `bits` a code into 32-bit words, code i at bits (i % pack) * bits of word i / pack (GPTQ's and compressed-tensors' packing).
    fn pack_words(codes: &[u32], bits: u32) -> Vec<u32> {
        let pack = (32 / bits) as usize;
        let mut out = vec![0u32; codes.len().div_ceil(pack)];
        for (i, c) in codes.iter().enumerate() {
            out[i / pack] |= (c & ((1 << bits) - 1)) << ((i % pack) as u32 * bits);
        }
        out
    }

    /// AWQ, by AutoAWQ's packing written out (a word's nibble i holds the column [0, 2, 4, 6, 1, 3, 5, 7][i] of its eight, the qweight's rows the
    /// inputs, the zero points packed the same way): each weight is (code - its group's zero point) x its group's scale, with zero points from 0 to 15.
    #[test]
    fn awq_is_autoawqs_packing_read_back() {
        const ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let (k, n, size) = (64, 16, 16);
        let groups = k / size;
        let mut r = Rng(7);
        let q: Vec<Vec<u32>> = (0..k).map(|_| (0..n).map(|_| r.next(16)).collect()).collect();
        let z: Vec<Vec<u32>> = (0..groups).map(|g| (0..n).map(|c| if g == 0 && c < 2 { [0, 15][c] } else { r.next(16) }).collect()).collect();
        let s: Vec<Vec<f32>> = (0..groups).map(|_| (0..n).map(|_| r.scale()).collect()).collect();
        let pack = |rows: &[Vec<u32>]| -> Vec<u32> {
            rows.iter().flat_map(|row| (0..n / 8).map(move |w| (0..8).fold(0u32, |acc, i| acc | row[w * 8 + ORDER[i]] << (i * 4)))).collect()
        };
        let got = awq(&pack(&q), &pack(&z), &s.concat(), k, n, groups).unwrap();
        for col in 0..n {
            for row in 0..k {
                let g = row / size;
                assert_eq!(got[col * k + row], (q[row][col] as f32 - z[g][col] as f32) * s[g][col], "[{col}, {row}]");
            }
        }
        assert!(awq(&pack(&q), &pack(&z), &s.concat(), k, n, 3).is_err());
    }

    /// GPTQ at 4 bits, with a g_idx that is no run of groups (act-order) and every zero point 0 to 15: the first format stores each zero point less
    /// one (0 as all ones), gptq_v2 stores it as it is; the codes packed along the inputs, the zero points along the outputs. And at 2 and 8 bits, no g_idx.
    #[test]
    fn gptq_reads_its_permuted_groups_and_both_formats_zero_points() {
        for (bits, with_idx) in [(4u32, true), (2, false), (8, false), (4, false)] {
            let (k, n, size) = (64usize, 12usize, 16usize);
            let groups = k / size;
            let max = 1u32 << bits;
            let mut r = Rng(bits as u64 * 31 + with_idx as u64);
            let q: Vec<Vec<u32>> = (0..k).map(|_| (0..n).map(|_| r.next(max)).collect()).collect();
            let z: Vec<Vec<u32>> = (0..groups).map(|g| (0..n).map(|c| if g == 1 && c == 3 { 0 } else { r.next(max) }).collect()).collect();
            let s: Vec<Vec<f32>> = (0..groups).map(|_| (0..n).map(|_| r.scale()).collect()).collect();
            // (act-order: input i is in the group (i * 5 + 3) % groups, each group's inputs scattered over the matrix)
            let g_idx: Vec<i64> = (0..k).map(|i| if with_idx { ((i * 5 + 3) % groups) as i64 } else { (i / size) as i64 }).collect();
            let mut qweight = vec![0u32; k.div_ceil((32 / bits) as usize) * n];
            for col in 0..n {
                let column: Vec<u32> = (0..k).map(|i| q[i][col]).collect();
                for (w, word) in pack_words(&column, bits).into_iter().enumerate() {
                    qweight[w * n + col] = word;
                }
            }
            for (v2, stored) in [(false, 1u32), (true, 0)] {
                let qzeros: Vec<u32> = z.iter().flat_map(|row| pack_words(&row.iter().map(|v| v.wrapping_sub(stored)).collect::<Vec<_>>(), bits)).collect();
                let sc = s.concat();
                let t = Gptq {
                    qweight: &qweight,
                    qzeros: &qzeros,
                    scales: &sc,
                    g_idx: with_idx.then_some(g_idx.as_slice()),
                    bits,
                    k,
                    n,
                    groups,
                    group_size: size,
                    zero_offset: if v2 { 0 } else { 1 },
                };
                let got = gptq(&t).unwrap();
                for col in 0..n {
                    for i in 0..k {
                        let g = g_idx[i] as usize;
                        assert_eq!(got[col * k + i], (q[i][col] as f32 - z[g][col] as f32) * s[g][col], "{bits} bits, v2 {v2}, [{col}, {i}]");
                    }
                }
            }
        }
    }

    /// compressed-tensors' pack-quantized form: signed codes and zero points stored plus 2^(bits-1), the codes packed along the inputs of a row, the zero
    /// points along the outputs; a weight_g_idx that permutes the groups; and the symmetric scheme, with no zero points.
    #[test]
    fn packed_reads_compressed_tensors_offsets_zero_points_and_g_idx() {
        for (bits, asym, with_idx) in [(4u32, true, true), (4, false, false), (8, true, false), (2, false, true)] {
            let (n, k, groups) = (10usize, 64usize, 4usize);
            let (half, max) = (1i32 << (bits - 1), 1u32 << bits);
            let mut r = Rng(bits as u64 * 7 + asym as u64 * 3 + with_idx as u64);
            let q: Vec<Vec<i32>> = (0..n).map(|_| (0..k).map(|_| r.next(max) as i32 - half).collect()).collect();
            let zp: Vec<Vec<i32>> = (0..n).map(|_| (0..groups).map(|_| if asym { r.next(max) as i32 - half } else { 0 }).collect()).collect();
            let s: Vec<Vec<f32>> = (0..n).map(|_| (0..groups).map(|_| r.scale()).collect()).collect();
            let g_idx: Vec<i64> = (0..k).map(|i| if with_idx { ((i * 3 + 1) % groups) as i64 } else { (i / (k / groups)) as i64 }).collect();
            let codes: Vec<u32> = q.iter().flat_map(|row| pack_words(&row.iter().map(|v| (v + half) as u32).collect::<Vec<_>>(), bits)).collect();
            let rows = n.div_ceil((32 / bits) as usize);
            let mut zero = vec![0u32; rows * groups];
            for g in 0..groups {
                let column: Vec<u32> = (0..n).map(|row| (zp[row][g] + half) as u32).collect();
                for (w, word) in pack_words(&column, bits).into_iter().enumerate() {
                    zero[w * groups + g] = word;
                }
            }
            let sc = s.concat();
            let t =
                Packed { packed: &codes, scale: &sc, zero: asym.then_some(zero.as_slice()), g_idx: with_idx.then_some(g_idx.as_slice()), bits, n, k, groups };
            let got = packed(&t).unwrap();
            for row in 0..n {
                for i in 0..k {
                    let g = g_idx[i] as usize;
                    assert_eq!(got[row * k + i], (q[row][i] - zp[row][g]) as f32 * s[row][g], "{bits} bits [{row}, {i}]");
                }
            }
        }
    }

    /// ModelOpt NVFP4: E2M1 codes, the even column in the low four bits, times the run of 16's E4M3 scale (0x38 is 1, 0x40 is 2, 0x30 is 0.5) times
    /// weight_scale_2. A scale that is not a number is refused.
    #[test]
    fn nvfp4_is_code_times_run_scale_times_the_global_one() {
        let codes: Vec<u8> = (0..32u8).map(|j| j % 16 | ((15 - j % 16) << 4)).collect();
        let scales = [0x38u8, 0x40, 0x30, 0x38];
        let got = modelopt_nvfp4(&codes, &scales, 0.75, 2, 32).unwrap();
        const VALUE: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let run = [1.0f32, 2.0, 0.5, 1.0];
        for (i, v) in got.iter().enumerate() {
            let code = if i % 2 == 0 { (i / 2 % 16) as u8 } else { 15 - (i / 2 % 16) as u8 };
            assert_eq!(*v, VALUE[code as usize] * run[i / 16] * 0.75, "{i}");
        }
        assert!(modelopt_nvfp4(&codes, &[0x38, 0x7f, 0x38, 0x38], 1.0, 2, 32).is_err());
    }

    fn cfg(q: &str) -> J {
        json::parse(&format!(r#"{{"model_type": "llama", "quantization_config": {q}}}"#)).unwrap()
    }

    /// The stored form a config names: AWQ as AutoAWQ and GPTQModel write it, GPTQ's two formats, compressed-tensors' integer groups, ModelOpt's NVFP4
    /// (its config's, or its older hf_quant_config.json's); refused by name the variants not decoded; None for another method (FP8, MXFP4).
    #[test]
    fn the_config_names_the_form_or_a_refusal() {
        let ok = |q: &str| scheme_of(&cfg(q), None, "m").unwrap_or_else(|r| panic!("{q}: {}", r.what));
        let no = |q: &str| scheme_of(&cfg(q), None, "m").unwrap_err().what;
        // (GPTQModel's AWQ, as a release writes it)
        let gptqmodel_awq = r#"{"bits": 4, "checkpoint_format": "gemm", "desc_act": false, "format": "gemm", "group_size": 128, "quant_method": "awq", "version": "gemm", "zero_point": true}"#;
        assert_eq!(ok(gptqmodel_awq), Some(Scheme { method: Method::Awq, bits: 4, group_size: 128 }));
        assert_eq!(ok(r#"{"quant_method": "awq", "bits": 4, "group_size": 128, "version": "GEMM", "zero_point": true}"#).unwrap().name(), "AWQ INT4");
        assert!(no(r#"{"quant_method": "awq", "bits": 4, "version": "gemv"}"#).contains("gemv layout"));
        assert!(no(r#"{"quant_method": "awq", "bits": 8}"#).contains("AWQ at 8 bits"));
        assert!(no(r#"{"quant_method": "awq", "bits": 4, "zero_point": false}"#).contains("zero_point false"));
        assert_eq!(
            ok(r#"{"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": true}"#),
            Some(Scheme { method: Method::Gptq { v2: false }, bits: 4, group_size: 128 })
        );
        assert_eq!(
            ok(r#"{"quant_method": "gptq", "bits": 8, "group_size": -1, "checkpoint_format": "gptq_v2"}"#),
            Some(Scheme { method: Method::Gptq { v2: true }, bits: 8, group_size: 0 })
        );
        assert!(no(r#"{"quant_method": "gptq", "bits": 3}"#).contains("GPTQ at 3 bits"));
        assert!(no(r#"{"quant_method": "gptq", "bits": 4, "is_marlin_format": true}"#).contains("marlin layout"));
        let ct = |weights: &str, extra: &str| {
            format!(
                r#"{{"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {{"group_0": {{"targets": ["Linear"], "input_activations": null, "weights": {weights}}}}}{extra}}}"#
            )
        };
        let int4 = r#"{"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": false}"#;
        assert_eq!(ok(&ct(int4, r#", "sparsity_config": {}, "transform_config": {}"#)), Some(Scheme { method: Method::Packed, bits: 4, group_size: 0 }));
        assert!(no(&ct(int4, r#", "sparsity_config": {"format": "sparse-24-bitmask"}"#)).contains("sparsity"));
        assert!(no(&ct(r#"{"num_bits": 3, "type": "int"}"#, "")).contains("at 3 bits"));
        assert!(no(&ct(int4, "").replace("pack-quantized", "int-quantized")).contains("int-quantized form"));
        assert!(no(&ct(int4, "").replace(r#""input_activations": null"#, r#""input_activations": {"num_bits": 8}"#)).contains("quantized activations"));
        assert_eq!(ok(&ct(r#"{"num_bits": 4, "type": "float", "group_size": 32}"#, "").replace("pack-quantized", "mxfp4-pack-quantized")), None);
        assert_eq!(ok(r#"{"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}"#).unwrap().method, Method::Nvfp4);
        assert_eq!(ok(r#"{"quant_method": "modelopt", "quant_algo": "FP8"}"#), None);
        assert_eq!(ok(r#"{"quant_method": "fp8", "weight_block_size": [128, 128]}"#), None);
        let legacy = json::parse(r#"{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}}"#).unwrap();
        let plain = json::parse(r#"{"model_type": "llama"}"#).unwrap();
        assert_eq!(scheme_of(&plain, Some(&legacy), "m").unwrap().map(|s| s.method), Some(Method::Nvfp4));
        assert_eq!(scheme_of(&plain, None, "m").unwrap(), None);
    }

    /// A checkpoint's tensors as the directory made holds them: each AWQ module's three tensors one matrix `X.weight` [outputs, inputs], every other
    /// tensor as it is; a module without its zero points, or a tensor of a quantized form left over, refused.
    #[test]
    fn a_module_becomes_one_matrix_and_the_rest_is_kept() {
        let s = Scheme { method: Method::Awq, bits: 4, group_size: 128 };
        let mut t: Tensors = BTreeMap::new();
        let mut put = |name: &str, d: &str, shape: &[u64]| t.insert(name.to_string(), (d.to_string(), shape.to_vec()));
        put("l.q.qweight", "I32", &[256, 32]);
        put("l.q.qzeros", "I32", &[2, 32]);
        put("l.q.scales", "F16", &[2, 256]);
        put("l.norm.weight", "BF16", &[256]);
        put("lm_head.weight", "BF16", &[64, 256]);
        let o = outs(&s, &t, "m").unwrap().unwrap();
        let named: Vec<(&str, &[u64], bool)> = o.iter().map(|o| (o.name.as_str(), o.shape.as_slice(), o.from == From::Copy)).collect();
        assert_eq!(named, [("l.norm.weight", &[256u64][..], true), ("l.q.weight", &[256, 256][..], false), ("lm_head.weight", &[64, 256][..], true)]);
        assert_eq!(held(&s, &o), "AWQ INT4 (1 matrices)");
        let mut bad = t.clone();
        bad.remove("l.q.qzeros");
        assert!(outs(&s, &bad, "m").unwrap_err().what.contains("without its qzeros"));
        let mut stray = t.clone();
        stray.insert("l.k.weight_packed".into(), ("I32".into(), vec![4, 4]));
        assert!(outs(&s, &stray, "m").unwrap_err().what.contains("l.k.weight_packed"));
        // (a GPTQ module's bits are its own where its g_idx and its words' rows say so)
        let g = Scheme { method: Method::Gptq { v2: false }, bits: 4, group_size: 128 };
        let mut t: Tensors = BTreeMap::new();
        for (name, d, shape) in
            [("a.qweight", "I32", vec![64u64, 96]), ("a.qzeros", "I32", vec![2, 24]), ("a.scales", "F16", vec![2, 96]), ("a.g_idx", "I32", vec![256])]
        {
            t.insert(name.into(), (d.into(), shape));
        }
        assert_eq!(outs(&g, &t, "m").unwrap().unwrap()[0].from, From::Gptq { bits: 8, k: 256 });
    }

    /// A safetensors file of `tensors` (name, dtype, shape, bytes).
    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        let mut pos = 0usize;
        let mut entries = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            entries.push((
                name.to_string(),
                J::Object(vec![
                    ("dtype".into(), J::String(dtype.to_string())),
                    ("shape".into(), J::Array(shape.iter().map(|d| J::Number(d.to_string())).collect())),
                    ("data_offsets".into(), J::Array(vec![J::Number(pos.to_string()), J::Number((pos + bytes.len()).to_string())])),
                ]),
            ));
            pos += bytes.len();
        }
        let header = json::to_compact(&J::Object(entries)).into_bytes();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for (.., bytes) in tensors {
            out.extend(bytes);
        }
        std::fs::write(path, out).unwrap();
    }

    /// An AWQ checkpoint in a directory, made a 16-bit one: the config without its quantization_config and in bf16, the tokenizer kept, each matrix the
    /// decoded values rounded to bf16 and every other tensor as it was; the directory says what it was made of (`of`, `lossy_source`, `lossy_words`),
    /// and a second call finds it made.
    #[test]
    fn an_awq_directory_is_made_a_16_bit_one() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let (k, n) = (16usize, 8usize);
        let mut r = Rng(3);
        let qweight: Vec<u32> = (0..k).map(|_| r.next(u32::MAX)).collect();
        let qzeros = vec![0x8888_8888u32];
        let scales: Vec<u16> = (0..n).map(|i| 0x3c00 + (i as u16) * 0x40).collect();
        let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let norm: Vec<u8> = (0..n).flat_map(|i| (1.0f32 + i as f32 / 8.0).to_le_bytes()).collect();
        write_st(
            &src.join("model.safetensors"),
            &[
                ("m.norm.weight", "F32", vec![n as u64], norm),
                ("m.p.qweight", "I32", vec![k as u64, 1], le32(&qweight)),
                ("m.p.qzeros", "I32", vec![1, 1], le32(&qzeros)),
                ("m.p.scales", "F16", vec![1, n as u64], scales.iter().flat_map(|x| x.to_le_bytes()).collect()),
            ],
        );
        let config = r#"{"model_type": "llama", "torch_dtype": "float16", "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 16, "version": "gemm", "zero_point": true}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        let said = std::cell::RefCell::new(Vec::new());
        let log = |s: &str| said.borrow_mut().push(s.to_string());
        let made = materialize(&src, "src", &root.join("cache"), &log).unwrap().unwrap();
        assert!(said.borrow()[0].contains("AWQ INT4 (1 matrices)") && said.borrow()[0].contains("as lossy as the checkpoint"), "{:?}", said.borrow());
        let c = json::parse(&std::fs::read_to_string(made.join("config.json")).unwrap()).unwrap();
        assert!(c.get("quantization_config").is_none() && c.get("torch_dtype").and_then(J::as_str) == Some("bfloat16"));
        assert!(made.join("tokenizer.json").exists());
        let ck = Checkpoint::open(&made).unwrap();
        let w = ck.read("m.p.weight").unwrap();
        let want = awq(&qweight, &qzeros, &scales.iter().map(|h| f16_to_f32(*h)).collect::<Vec<_>>(), k, n, 1).unwrap();
        let got: Vec<u16> = w.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, want.iter().map(|v| bf16_nearest(*v)).collect::<Vec<_>>());
        assert_eq!(ck.get("m.p.weight").unwrap().1.shape, vec![n as u64, k as u64]);
        // (a vector whose every value bf16 holds is kept as bf16)
        assert_eq!(ck.get("m.norm.weight").unwrap().1.dtype, "BF16");
        let dir = made.to_string_lossy().into_owned();
        assert_eq!(of(&dir).as_deref(), Some("AWQ INT4 (1 matrices)"));
        assert_eq!(of(&format!("{dir}:kestrel")).as_deref(), Some("AWQ INT4 (1 matrices)"));
        let (q, kind) = lossy_source(&dir).unwrap();
        assert!(lossy_words(&q, kind).contains("as lossy as the checkpoint, not the release's weights"));
        assert_eq!(materialize(&src, "src", &root.join("cache"), &log).unwrap().unwrap(), made);
        assert!(lossy_source(&src.to_string_lossy()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A stack of experts in ModelOpt's NVFP4 (Muse Spark's NVFP4 release's form: `X` U8 [E, N, K/2], `X_weight_scale`, `X_weight_scale_2` [E, 2] and
    /// `X_input_scale` beside it) is made the stack `X` in bf16 [E, N, K]: each expert's first half of rows by its first scale of the scales and its
    /// second half by its second, the activations' scale not kept; another tensor kept as it is. A stack whose scales are not a run of 16 of a row, or
    /// whose scales' scale is not one or a few numbers an expert, is refused.
    #[test]
    fn a_stack_of_nvfp4_experts_is_made_a_bf16_stack() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-stack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let (e, n, k) = (2usize, 4usize, 32usize);
        let mut r = Rng(11);
        let codes: Vec<u8> = (0..e * n * k / 2).map(|_| r.next(256) as u8).collect();
        // (E4M3 scales of 1, 2, 0.5 and 1.5, the runs in turn)
        let scales: Vec<u8> = (0..e * n * k / 16).map(|i| [0x38u8, 0x40, 0x30, 0x3c][i % 4]).collect();
        let globals = [0.25f32, 0.5, 2.0, 0.125];
        let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        write_st(
            &src.join("model.safetensors"),
            &[
                ("m.experts.gate_up_proj", "U8", vec![e as u64, n as u64, (k / 2) as u64], codes.clone()),
                ("m.experts.gate_up_proj_input_scale", "F32", vec![e as u64, 2], le(&[1.0, 1.0, 1.0, 1.0])),
                ("m.experts.gate_up_proj_weight_scale", "F8_E4M3", vec![e as u64, n as u64, (k / 16) as u64], scales.clone()),
                ("m.experts.gate_up_proj_weight_scale_2", "F32", vec![e as u64, 2], le(&globals)),
                ("m.norm.weight", "BF16", vec![n as u64], vec![0x80, 0x3f].repeat(n)),
            ],
        );
        let config = r#"{"model_type": "muse_spark", "dtype": "bfloat16", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        let made = materialize(&src, "src", &root.join("cache"), &|_| {}).unwrap().unwrap();
        let ck = Checkpoint::open(&made).unwrap();
        let names: Vec<&str> = ck.names().collect();
        assert_eq!(names, ["m.experts.gate_up_proj", "m.norm.weight"]);
        assert_eq!(
            (ck.get("m.experts.gate_up_proj").unwrap().1.dtype.as_str(), &ck.get("m.experts.gate_up_proj").unwrap().1.shape),
            ("BF16", &vec![2u64, 4, 32])
        );
        let got: Vec<u16> = ck.read("m.experts.gate_up_proj").unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let mut want = Vec::new();
        for x in 0..e {
            for p in 0..2 {
                let (c0, s0, rows) = ((x * n + p * 2) * k / 2, (x * n + p * 2) * k / 16, 2);
                want.extend(modelopt_nvfp4(&codes[c0..c0 + rows * k / 2], &scales[s0..s0 + rows * k / 16], globals[2 * x + p], rows, k).unwrap());
            }
        }
        assert_eq!(got, want.iter().map(|v| bf16_nearest(*v)).collect::<Vec<_>>());
        assert_eq!(of(&made.to_string_lossy()).as_deref(), Some("ModelOpt NVFP4 (1 matrices)"));
        // (a stack's scales of another shape, or its scales' scale three numbers for four rows: refused)
        let s = Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 };
        let mut t: Tensors = BTreeMap::new();
        t.insert("x".into(), ("U8".into(), vec![2, 4, 16]));
        t.insert("x_weight_scale".into(), ("F8_E4M3".into(), vec![2, 4, 4]));
        t.insert("x_weight_scale_2".into(), ("F32".into(), vec![2]));
        assert!(outs(&s, &t, "m").unwrap_err().what.contains("where a run is 16 of a row"));
        t.insert("x_weight_scale".into(), ("F8_E4M3".into(), vec![2, 4, 2]));
        t.insert("x_weight_scale_2".into(), ("F32".into(), vec![2, 3]));
        assert!(outs(&s, &t, "m").unwrap_err().what.contains("scales' own scale is of shape [2, 3]"));
        t.insert("x_weight_scale_2".into(), ("F32".into(), vec![2]));
        assert_eq!(outs(&s, &t, "m").unwrap().unwrap()[0], Out { name: "x".into(), shape: vec![2, 4, 32], from: From::Nvfp4Stack { parts: 1 } });
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Muse Spark's NVFP4 release (its recorded header, tests/fixtures/quantized: `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`'s files) is read as its bf16 release: ModelOpt's
    /// NVFP4 by its config; its 120 stacks of routed experts (layers 1 to 60, `gate_up_proj` with the gate's and the up's rows each by a global scale of
    /// its own, and `down_proj`) made bf16 stacks; its other tensors (the first and last layers' experts, every attention, the routers, the towers) kept.
    /// The tensors made are the bf16 release's (its recorded header), name for name and shape for shape, and the config made describes as the bf16
    /// release's does: the description, its roles and its shapes the same.
    #[test]
    fn muse_sparks_nvfp4_release_is_its_bf16_release() {
        let header = |path: &str| -> serde_json::Value {
            let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(path);
            serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
        };
        // (the NVFP4 release's header is kept apart from the headers every one of which describes as it is: its description refuses it as released,
        // and this reading makes the copy that describes)
        let (nv, bf) = (header("quantized/Muse-Spark-Open-816B-A42B-NVFP4.json"), header("headers/Muse-Spark-Open-816B-A42B.json"));
        let table = |h: &serde_json::Value| crate::sizes::Table::expand(&crate::sizes::groups_of(h).unwrap());
        let config = json::parse(nv["config"].as_str().unwrap()).unwrap();
        let s = scheme_of(&config, None, "m").unwrap().unwrap();
        assert_eq!(s, Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 });
        let t: Tensors = table(&nv).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let o = outs(&s, &t, "m").unwrap().unwrap();
        let stacks: Vec<&Out> = o.iter().filter(|o| o.from != From::Copy).collect();
        assert_eq!(stacks.len(), 120);
        assert!(stacks.iter().all(|x| x.from == From::Nvfp4Stack { parts: if x.name.ends_with("gate_up_proj") { 2 } else { 1 } }), "{stacks:?}");
        let made: BTreeMap<&str, &[u64]> = o.iter().map(|x| (x.name.as_str(), x.shape.as_slice())).collect();
        let released = table(&bf);
        let want: BTreeMap<&str, &[u64]> = released.rows.iter().map(|r| (r.name.as_str(), r.shape.as_slice())).collect();
        assert_eq!(made, want);
        let made_config: serde_json::Value = serde_json::from_str(&config_made(&config)).unwrap();
        let bf_config: serde_json::Value = serde_json::from_str(bf["config"].as_str().unwrap()).unwrap();
        let (a, b) = (crate::runtime::describe::describe(&made_config).unwrap(), crate::runtime::describe::describe(&bf_config).unwrap());
        assert_eq!(format!("{:?}", (&a.desc, &a.blocks, &a.shapes, &a.tower)), format!("{:?}", (&b.desc, &b.blocks, &b.shapes, &b.tower)));
        // (the config as released is refused by the description in words that say how it is read)
        let e = crate::runtime::describe::describe(&serde_json::from_str(nv["config"].as_str().unwrap()).unwrap()).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("quantized as modelopt NVFP4") && e.contains("decode ModelOpt's NVFP4 release to bf16 first"), "{e}");
    }

    /// MLX's affine form against matrices worked by hand. 4 bits: a row's word 0xCDEF3210 is the codes 0, 1, 2, 3, 15, 14, 13, 12 from its low bits up;
    /// with groups of four, scales 0.5 and 2 and biases -1 and 3, the weights are -1, -0.5, 0, 0.5 and 33, 31, 29, 27. 3 bits: the bytes D1 58 1F
    /// hold the codes 1, 2, 3, 4, 5, 6, 7, 0 (code 2 is the top two bits of the first byte and the low bit of the second, code 5 the top bit of the
    /// second and the low two of the third), the rest of the row's 96 bits zeros. 6 bits: the bytes 3F F0 FF hold 63, 0, 63, 63 (code 1 the top two
    /// bits of the first byte and the low four of the second). 8 bits: a byte a code.
    #[test]
    fn mlx_affine_is_the_hand_computed_matrix() {
        let row4 = 0xCDEF_3210u32.to_le_bytes();
        let w = mlx_affine(&row4, &[0.5, 2.0], &[-1.0, 3.0], 4, 4, 1, 8).unwrap();
        assert_eq!(w, [-1.0, -0.5, 0.0, 0.5, 33.0, 31.0, 29.0, 27.0]);
        let mut row3 = vec![0u8; 12];
        row3[..3].copy_from_slice(&[0xD1, 0x58, 0x1F]);
        let w = mlx_affine(&row3, &[1.0], &[0.0], 3, 32, 1, 32).unwrap();
        assert_eq!(&w[..9], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0]);
        assert!(w[8..].iter().all(|x| *x == 0.0));
        let mut row6 = vec![0u8; 12];
        row6[..3].copy_from_slice(&[0x3F, 0xF0, 0xFF]);
        let w = mlx_affine(&row6, &[1.0], &[-1.0], 6, 16, 1, 16).unwrap();
        assert_eq!(&w[..5], &[62.0, -1.0, 62.0, 62.0, -1.0]);
        // (two rows of 8-bit codes, each its own group's scale and bias)
        let w = mlx_affine(&[1, 2, 3, 4, 250, 0, 7, 9], &[1.0, 0.25], &[0.0, -2.0], 8, 4, 2, 4).unwrap();
        assert_eq!(w, [1.0, 2.0, 3.0, 4.0, 60.5, -2.0, -0.25, 0.25]);
        assert!(mlx_affine(&row4, &[0.5, 2.0], &[-1.0, 3.0], 7, 4, 1, 8).is_err(), "7 bits");
        assert!(mlx_affine(&row4, &[0.5], &[-1.0], 4, 4, 1, 8).unwrap_err().contains("1 scales"), "two groups, one scale");
    }

    /// MLX's block in a config: the default and a module's own setting (its mixed recipes), the block read at the top or in the text model's config
    /// (mlx-lm writes it as `quantization` and `quantization_config` both); refused by name another mode (the block's or a module's) and bits the affine
    /// mode has not.
    #[test]
    fn an_mlx_block_names_the_form_and_its_modules() {
        let mlx = |q: &str| json::parse(&format!(r#"{{"model_type": "llama", "quantization": {q}, "quantization_config": {q}}}"#)).unwrap();
        let s = scheme_of(&mlx(r#"{"group_size": 64, "bits": 4, "mode": "affine"}"#), None, "m").unwrap().unwrap();
        assert_eq!((s, s.name()), (Scheme { method: Method::Mlx, bits: 4, group_size: 64 }, "MLX affine INT4 (groups of 64)".to_string()));
        // (no mode said: affine, as mlx-lm reads it; the text model's block)
        let nested = json::parse(r#"{"model_type": "w", "text_config": {"quantization": {"group_size": 32, "bits": 8}}}"#).unwrap();
        assert_eq!(scheme_of(&nested, None, "m").unwrap().map(|s| (s.bits, s.group_size)), Some((8, 32)));
        let mixed = mlx(r#"{"group_size": 64, "bits": 4, "mode": "affine", "model.embed_tokens": {"bits": 8, "group_size": 64}, "lm_head": false}"#);
        assert_eq!(scheme_of(&mixed, None, "m").unwrap().map(|s| s.bits), Some(4));
        assert_eq!(mlx_overrides(&mixed).into_iter().collect::<Vec<_>>(), [("lm_head".to_string(), None), ("model.embed_tokens".to_string(), Some((8, 64)))]);
        let no = |q: &str| scheme_of(&mlx(q), None, "m").unwrap_err().what;
        assert!(no(r#"{"group_size": 32, "bits": 4, "mode": "mxfp4"}"#).contains("MLX's mxfp4 mode"));
        assert!(no(r#"{"group_size": 64, "bits": 4, "model.layers.0.mlp.down_proj": {"group_size": 16, "bits": 4, "mode": "nvfp4"}}"#)
            .contains("nvfp4 mode for model.layers.0"));
        assert!(no(r#"{"group_size": 64, "bits": 7}"#).contains("7 bits"));
        assert!(no(r#"{"group_size": 64, "bits": 4, "a.b": {"group_size": 64, "bits": 7}}"#).contains("7 bits in groups of 64 for a.b"));
        // (a config with no block: the other forms' reading, as before)
        assert_eq!(scheme_of(&json::parse(r#"{"model_type": "llama"}"#).unwrap(), None, "m").unwrap(), None);
    }

    /// An MLX checkpoint's tensors as the directory made holds them: each module's codes, scales and biases one matrix `X.weight` [outputs, inputs] at
    /// the module's own bits where the block names them, its norms as they are; refused in words a module without biases, codes whose scales are not one
    /// matrix's, experts stacked as mlx-lm's switch layers, mlx-vlm's names, a module the block leaves in 16 bits stored in codes, and stray scales.
    #[test]
    fn mlx_modules_become_one_matrix_each() {
        let s = Scheme { method: Method::Mlx, bits: 4, group_size: 64 };
        let mut t: Tensors = BTreeMap::new();
        let mut put = |name: &str, d: &str, shape: &[u64]| t.insert(name.to_string(), (d.to_string(), shape.to_vec()));
        put("model.embed_tokens.weight", "U32", &[1000, 128]);
        put("model.embed_tokens.scales", "BF16", &[1000, 8]);
        put("model.embed_tokens.biases", "BF16", &[1000, 8]);
        put("model.layers.0.mlp.down_proj.weight", "U32", &[512, 96]);
        put("model.layers.0.mlp.down_proj.scales", "BF16", &[512, 12]);
        put("model.layers.0.mlp.down_proj.biases", "BF16", &[512, 12]);
        put("model.norm.weight", "BF16", &[512]);
        let own: Overrides = [("model.embed_tokens".to_string(), Some((8, 64)))].into_iter().collect();
        let o = outs_with(&s, &t, "m", &own).unwrap().unwrap();
        let named: Vec<(&str, &[u64], &From)> = o.iter().map(|o| (o.name.as_str(), o.shape.as_slice(), &o.from)).collect();
        assert_eq!(
            named,
            [
                ("model.embed_tokens.weight", &[1000u64, 512][..], &From::Mlx { bits: 8, group: 64 }),
                ("model.layers.0.mlp.down_proj.weight", &[512, 768][..], &From::Mlx { bits: 4, group: 64 }),
                ("model.norm.weight", &[512][..], &From::Copy),
            ]
        );
        assert_eq!(held(&s, &o), "MLX affine INT4 (groups of 64) (2 matrices)");
        // (at the block's 4 bits the embedding's words are 1,024 inputs, which its 8 groups of 64 are not)
        assert!(outs(&s, &t, "m").unwrap_err().what.contains("not one matrix's at 4 bits in groups of 64"));
        let refused = |change: &dyn Fn(&mut Tensors), own: &Overrides, said: &str| {
            let mut x = t.clone();
            change(&mut x);
            let e = outs_with(&s, &x, "m", own).unwrap_err().what;
            assert!(e.contains(said), "{said}: {e}");
        };
        refused(&|x| drop(x.remove("model.layers.0.mlp.down_proj.biases")), &own, "without its biases");
        refused(
            &|x| {
                x.insert("model.layers.0.mlp.switch_mlp.up_proj.weight".into(), ("U32".into(), vec![8, 512, 96]));
                x.insert("model.layers.0.mlp.switch_mlp.up_proj.scales".into(), ("BF16".into(), vec![8, 512, 12]));
                x.insert("model.layers.0.mlp.switch_mlp.up_proj.biases".into(), ("BF16".into(), vec![8, 512, 12]));
            },
            &own,
            "switch layers",
        );
        refused(&|x| drop(x.insert("language_model.model.norm.weight".into(), ("BF16".into(), vec![512]))), &own, "mlx-vlm's names");
        let off: Overrides = [("model.embed_tokens".to_string(), None)].into_iter().collect();
        refused(&|_| {}, &off, "leaves in 16 bits");
        refused(&|x| drop(x.insert("model.layers.1.mlp.up_proj.scales".into(), ("BF16".into(), vec![4, 4]))), &own, "model.layers.1.mlp.up_proj.scales");
    }

    /// An MLX checkpoint in a directory (mixed: the embedding at 8 bits, a projection at the block's 4), made a 16-bit one: the config without its
    /// quantization block, each matrix `scale * q + bias` rounded to bf16, the norm as it was; the directory says what it was made of.
    #[test]
    fn an_mlx_directory_is_made_a_16_bit_one() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-mlx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let mut r = Rng(11);
        let bf = |v: &[f32]| v.iter().flat_map(|x| bf16_nearest(*x).to_le_bytes()).collect::<Vec<u8>>();
        // (the embedding: 4 rows of 64 inputs at 8 bits, one group a row; the projection: 2 rows of 128 inputs at 4 bits, two groups of 64 a row)
        let emb: Vec<u8> = (0..4 * 64).map(|_| r.next(256) as u8).collect();
        let proj: Vec<u8> = (0..2 * 64).map(|_| r.next(256) as u8).collect();
        let (es, eb) = (vec![0.5f32, 0.25, -0.125, 1.0], vec![-1.0f32, 0.5, 2.0, -3.0]);
        let (ps, pb) = (vec![0.0625f32, 2.0, -0.5, 0.75], vec![0.25f32, -1.5, 1.0, 0.0]);
        write_st(
            &src.join("model.safetensors"),
            &[
                ("model.embed_tokens.biases", "BF16", vec![4, 1], bf(&eb)),
                ("model.embed_tokens.scales", "BF16", vec![4, 1], bf(&es)),
                ("model.embed_tokens.weight", "U32", vec![4, 16], emb.clone()),
                ("model.layers.0.self_attn.q_proj.biases", "BF16", vec![2, 2], bf(&pb)),
                ("model.layers.0.self_attn.q_proj.scales", "BF16", vec![2, 2], bf(&ps)),
                ("model.layers.0.self_attn.q_proj.weight", "U32", vec![2, 16], proj.clone()),
                ("model.norm.weight", "BF16", vec![4], bf(&[1.0, 0.5, 0.25, 2.0])),
            ],
        );
        let q = r#"{"group_size": 64, "bits": 4, "mode": "affine", "model.embed_tokens": {"group_size": 64, "bits": 8}}"#;
        let config = format!(r#"{{"model_type": "llama", "torch_dtype": "bfloat16", "quantization": {q}, "quantization_config": {q}}}"#);
        std::fs::write(src.join("config.json"), config).unwrap();
        let said = std::cell::RefCell::new(Vec::new());
        let log = |s: &str| said.borrow_mut().push(s.to_string());
        let made = materialize(&src, "src", &root.join("cache"), &log).unwrap().unwrap();
        assert!(said.borrow()[0].contains("MLX affine INT4 (groups of 64) (2 matrices)") && said.borrow()[0].contains("as lossy as the checkpoint"));
        let c = json::parse(&std::fs::read_to_string(made.join("config.json")).unwrap()).unwrap();
        assert!(c.get("quantization").is_none() && c.get("quantization_config").is_none());
        let ck = Checkpoint::open(&made).unwrap();
        let read = |name: &str| ck.read(name).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>();
        let rounded = |v: Vec<f32>| v.iter().map(|x| bf16_nearest(*x)).collect::<Vec<u16>>();
        // (each weight worked out here: byte a code at 8 bits; at 4, a byte's low nibble first)
        let e: Vec<f32> = (0..4 * 64).map(|i| es[i / 64] * emb[i] as f32 + eb[i / 64]).collect();
        assert_eq!(read("model.embed_tokens.weight"), rounded(e));
        let p: Vec<f32> = (0..2 * 128)
            .map(|i| {
                let (row, col) = (i / 128, i % 128);
                let byte = proj[row * 64 + col / 2];
                let code = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
                let g = row * 2 + col / 64;
                ps[g] * code as f32 + pb[g]
            })
            .collect();
        assert_eq!(read("model.layers.0.self_attn.q_proj.weight"), rounded(p));
        assert_eq!(ck.get("model.layers.0.self_attn.q_proj.weight").unwrap().1.shape, vec![2, 128]);
        assert_eq!(read("model.norm.weight"), rounded(vec![1.0, 0.5, 0.25, 2.0]));
        let (q, kind) = lossy_source(&made.to_string_lossy()).unwrap();
        assert!(q.contains("MLX affine INT4") && lossy_words(&q, kind).contains("as lossy as the checkpoint, not the release's weights"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// MiniCPM5-2B's MLX release at 4 bits (its recorded header, tests/fixtures/headers): every module of the plain dense kind, the embedding and the
    /// head among them, one matrix of the release's shape, its 42 layers' norms as they are; the directory made holds the tensors the dense kind's
    /// description reads, every one, under the release's names; `fit`'s directory sizes it as a 16-bit model.
    #[test]
    fn minicpm5s_mlx_release_decodes_to_the_releases_matrices() {
        let h: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/headers/MiniCPM5-2B-mlx-4Bit.json")).unwrap();
        let config: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let t: Tensors = table.rows.iter().map(|r| (r.name.clone(), (r.dtype.clone(), r.shape.clone()))).collect();
        let c = json::parse(h["config"].as_str().unwrap()).unwrap();
        let s = scheme_of(&c, None, "m").unwrap().unwrap();
        assert_eq!(s, Scheme { method: Method::Mlx, bits: 4, group_size: 64 });
        let o = outs_with(&s, &t, "m", &mlx_overrides(&c)).unwrap().unwrap();
        let shape = |n: &str| o.iter().find(|x| x.name == n).map(|x| (x.shape.clone(), x.from.clone()));
        let q4 = From::Mlx { bits: 4, group: 64 };
        assert_eq!(shape("model.embed_tokens.weight"), Some((vec![130560, 2048], q4.clone())));
        assert_eq!(shape("lm_head.weight"), Some((vec![130560, 2048], q4.clone())));
        assert_eq!(shape("model.layers.41.mlp.down_proj.weight"), Some((vec![2048, 6144], q4.clone())));
        assert_eq!(shape("model.layers.0.self_attn.k_proj.weight"), Some((vec![256, 2048], q4.clone())));
        assert_eq!(shape("model.norm.weight"), Some((vec![2048], From::Copy)));
        assert_eq!((o.len(), held(&s, &o)), (42 * 9 + 3, "MLX affine INT4 (groups of 64) (296 matrices)".to_string()));
        let (made, t16) = decoded(&config, &t).unwrap();
        let have: std::collections::BTreeSet<String> = t16.into_keys().collect();
        let d = crate::runtime::describe::describe(&made).unwrap_or_else(|e| panic!("{}", e.msg));
        d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        // (fit's directory: the config without the block, the tensors as bf16, said lossy)
        let root = std::env::temp_dir().join(format!("glyd-mlx-plan-{}", std::process::id()));
        let said = std::cell::RefCell::new(Vec::new());
        let dir = plan_dir(h["config"].as_str().unwrap(), None, None, &t, "mlx-community/MiniCPM5-2B-mlx-4Bit", &root, &|x: &str| {
            said.borrow_mut().push(x.to_string())
        })
        .unwrap()
        .unwrap();
        let made = json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        assert!(made.get("quantization").is_none() && made.get("quantization_config").is_none());
        assert!(said.borrow()[0].contains("MLX affine INT4") && said.borrow()[0].contains("as lossy as the checkpoint"), "{:?}", said.borrow());
        assert_eq!(of(&dir.to_string_lossy()).as_deref(), Some("MLX affine INT4 (groups of 64) (296 matrices)"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
