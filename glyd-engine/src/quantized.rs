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
//! | GPTQ (AutoGPTQ, GPTQModel; 2, 4 or 8 bits) | `X.qweight` I32 [K/pack, N], `X.qzeros` I32 [G, N/pack], `X.scales` [G, N], `X.g_idx` I32 [K] | `(q - (z[g, n] + 1)) * s[g, n]`; `gptq_v2` stores z itself, and so does a symmetric matrix whose stored zero point is already 2^(bits-1); g = g_idx[k], or k / group_size |
//! | ModelOpt NVFP4 | `X.weight` U8 [N, K/2], `X.weight_scale` F8_E4M3 [N, K/16], `X.weight_scale_2` F32 | `e2m1(code) * (e4m3(scale) * scale_2)` |
//! | ModelOpt NVFP4, a stack of experts | `X` U8 [E, N, K/2], `X_weight_scale` F8_E4M3 [E, N, K/16], `X_weight_scale_2` F32 [E] or [E, P] | expert e's rows in P equal parts, part p's as above by `scale_2[e, p]` |
//! | ModelOpt NVFP4, a stack of experts with an amax (Inkling 2 Mini) | `X` U8 [E, N, K/2], `X_scale` F8_E4M3 [E, N, K/16], `X_amax` F32 [E], `X_outer_scale_denominator` F32 [1] | `e2m1(code) * e4m3(scale) * (amax[e] / denominator)` |
//! | MXFP8, a stack of experts (Inkling 2 Mini's last layers, in the same checkpoint) | `X` F8_E4M3 [E, N, K], `X_scale` U8 [E, N, K/32] | `e4m3(q) * 2^(scale - 127)` |
//! | compressed-tensors `pack-quantized` (2, 4 or 8 bits) | `X.weight_packed` I32 [N, K/pack], `X.weight_scale` [N, G], `X.weight_zero_point` I32 [N/pack, G], `X.weight_shape`, `X.weight_g_idx` | `((u - 2^(bits-1)) - zp[n, g]) * s[n, g]` |
//! | compressed-tensors FP8 (`float-quantized`) or 8-bit integers (`int-quantized`) | `X.weight` F8_E4M3 or I8 [N, K], `X.weight_scale` [] / [N, 1] / [N, G] / [N/B, K/B], `X.weight_zero_point` | `(q - zp) * s` of the element's tensor, channel, group or block |
//! | compressed-tensors MXFP8 (`mxfp8-quantized`) | `X.weight` F8_E4M3 [N, K], `X.weight_scale` U8 [N, K/32] | `e4m3(q) * 2^(s - 127)` |
//! | ModelOpt FP8 (`quant_algo` FP8) | `X.weight` F8_E4M3 [N, K], `X.weight_scale` F32 [], `X.input_scale`, ModelOpt's own `X.weight_quantizer._amax` and the rest | `e4m3(q) * s`, as compressed-tensors' FP8 of a scale a tensor |
//! | compressed-tensors NVFP4 (`nvfp4-pack-quantized`) | `X.weight_packed` U8 [N, K/2], `X.weight_scale` F8_E4M3 [N, K/16], `X.weight_global_scale` F32 | `e2m1(code) * e4m3(s) / global` (`formats::nvfp4`) |
//! | compressed-tensors MXFP4 (`mxfp4-pack-quantized`) | `X.weight_packed` U8 [N, K/2], `X.weight_scale` U8 [N, K/32] | `e2m1(code) * 2^(s - 127)` (`formats::mxfp4`) |
//! | MLX affine (mlx-lm; 1 to 6 or 8 bits, groups of 32, 64 or 128) | `X.weight` U32 [N, K * bits / 32], `X.scales` [N, G], `X.biases` [N, G] | `s[n, g] * q + b[n, g]` |
//! | bitsandbytes 4-bit (NF4 or FP4, blocks of B, double quantization) | `X.weight` U8 [N K / 2, 1], `X.weight.absmax` (F32, or U8 codes), `X.weight.quant_map` F32 [16], `X.weight.nested_absmax`, `X.weight.nested_quant_map` F32 [256], `X.weight.quant_state.bitsandbytes__nf4` | `quant_map[code] * absmax[j / B]` |
//! | bitsandbytes 8-bit (LLM.int8) | `X.weight` I8 [N, K], `X.SCB` F32 [N], `X.weight_format` | `q * SCB[n] / 127` |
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
//! bitsandbytes' 4-bit form is what transformers saves of a model loaded with `load_in_4bit` (unsloth's `-bnb-4bit` releases): a matrix flattened in
//! row order, two codes a byte, element 2b in the byte's HIGH four bits and 2b + 1 in its low ones (the other way round from MXFP4's), each code an index
//! into the 16 values of `quant_map` (NF4's normal-float levels, or FP4's), times the absolute maximum of its block of B elements (64). With double
//! quantization the block maxima are themselves bytes: an index into the 256 values of `nested_quant_map`, times `nested_absmax` of its run of 256
//! (the product rounded to f32 alone), plus `nested_offset`. The matrix's shape, B, the run and the offset are not in the file's header: they are in
//! the JSON of `X.weight.quant_state.bitsandbytes__nf4` (a U8 tensor), which is read where the tensors are listed (`bnb_shapes`), so that the codes are
//! seen as [N, K / 2] by everything after. Each product is in f32, a subnormal one flushed to zero as bitsandbytes' kernels do, then rounded to bf16
//! once. The 8-bit form (`load_in_8bit`) keeps the matrix as I8 with a scale a row: `q * SCB[n]`, times 1/127 as f32 (transformers' order). The
//! modules a config leaves in 16 bits (`llm_int8_skip_modules`: the head, routers, towers) are float tensors and kept as they are.
//!
//! Refused, by name: AWQ at other than 4 bits, in another layout than GEMM or without zero points; GPTQ at 3 bits or in the Marlin layout;
//! compressed-tensors' other forms (integers other than 8 bits unpacked, blocks that are not square), sparsity and transforms (its quantized
//! activations are not applied: the weights are decoded and the activations run in bf16, as a weight-only reading does); MLX's other modes (mxfp4, mxfp8, nvfp4)
//! (an MLX checkpoint is read under its release's names, `mlx_layout`: mlx-vlm's names and mlx-lm's switch layers included); bitsandbytes' 4-bit codes stored in another type than bytes (`bnb_4bit_quant_storage`) or a module whose quant_state is not read; and any tensor
//! left over that is not a float one.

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
pub const VERSION: &str = "quantized-2";

/// The file a directory made of a quantized checkpoint keeps of where it came from.
const SOURCE: &str = "quantized-source.json";

/// The file a directory that stands for a quantized checkpoint read as stored keeps of it (`stand_in`): where the checkpoint is, its files as they were, and
/// the bytes its weights hold when they are held as stored.
const NATIVE: &str = crate::records::NATIVE;

/// That file's text in `dir`, where Glyd made the directory in its cache; None for any other.
fn native_record(dir: &Path) -> Option<J> {
    json::parse(&crate::records::read(dir, &["quantized-native", "quantized-plan"], NATIVE)?).ok()
}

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
/// for `gptq_v2`. `sym`: the config calls its scheme symmetric, whose zero point is 2^(bits-1) whatever the format: a stored 2^(bits-1) is that point
/// itself (tools that name no format write it so), a stored one less is the first format's.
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
    pub sym: bool,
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
    let half = 1i32 << (bits - 1);
    let zero = |g: usize, col: usize| {
        let stored = ((t.qzeros[g * zwords + col / pack] >> ((col % pack) as u32 * bits)) & mask) as i32;
        if t.sym && stored == half {
            half
        } else {
            (stored + t.zero_offset) & mask as i32
        }
    };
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

/// An MLX affine matrix [rows, cols] as its file stores it (`mlx_affine` says how it reads): its codes' bytes, and its scales' and biases' in the float
/// type `dtype` (BF16, F16 or F32).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Affine {
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub group: usize,
    pub dtype: String,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
}

impl Affine {
    /// Whether its buffers are its shape's, in a layout the Metal kernels read: 32 codes whole words of one group.
    pub fn is_valid(&self) -> bool {
        let width = match self.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => return false,
        };
        let runs = |b: &[u8]| Some(b.len()) == self.rows.checked_mul(self.cols / self.group).and_then(|n| n.checked_mul(width));
        MLX_BITS.contains(&self.bits)
            && self.group > 0
            && self.group % 32 == 0
            && self.rows > 0
            && self.cols > 0
            && self.cols % self.group == 0
            && Some(self.codes.len()) == self.rows.checked_mul(self.cols / 32 * self.bits as usize * 4)
            && runs(&self.scales)
            && runs(&self.biases)
    }

    /// Its weights in f32 (`mlx_affine`).
    pub fn decoded(&self) -> Res<Vec<f32>> {
        let f = |b: &[u8]| floats(&self.dtype, b).ok_or_else(|| format!("scales stored as {}", self.dtype));
        mlx_affine(&self.codes, &f(&self.scales)?, &f(&self.biases)?, self.bits, self.group, self.rows, self.cols)
    }

    /// Matrices of one layout end to end, their rows one after another (a layer's experts); None where they are not of one layout.
    pub fn stacked(parts: Vec<Affine>) -> Option<Affine> {
        let mut it = parts.into_iter();
        let mut a = it.next()?;
        for p in it {
            if (p.cols, p.bits, p.group, &p.dtype) != (a.cols, a.bits, a.group, &a.dtype) {
                return None;
            }
            a.rows += p.rows;
            a.codes.extend(p.codes);
            a.scales.extend(p.scales);
            a.biases.extend(p.biases);
        }
        Some(a)
    }
}

/// `a * b` in f32, a subnormal product flushed to a zero of its sign, as bitsandbytes' dequantising kernels compute it (CUDA's `__fmul_rn` under
/// flush-to-zero).
fn mul_ftz(a: f32, b: f32) -> f32 {
    let p = a * b;
    if p.is_subnormal() {
        0.0f32.copysign(p)
    } else {
        p
    }
}

/// bitsandbytes' double quantization of a 4-bit matrix's block maxima: block i's maximum is `code2[q[i]] * nested[i / run]` (rounded to f32 alone)
/// plus `offset`, `code2` the 256 values of `nested_quant_map`, `nested` the f32 `nested_absmax` a run of `run` blocks.
pub fn bnb_absmax(q: &[u8], code2: &[f32], nested: &[f32], run: usize, offset: f32) -> Res<Vec<f32>> {
    if code2.len() != 256 || run == 0 || nested.len() != q.len().div_ceil(run) {
        return Err(format!(
            "bitsandbytes block maxima: {} codes in runs of {run}, {} maxima of the runs and a table of {} values (256)",
            q.len(),
            nested.len(),
            code2.len()
        ));
    }
    Ok(q.iter().enumerate().map(|(i, &c)| mul_ftz(code2[c as usize], nested[i / run]) + offset).collect())
}

/// A bitsandbytes 4-bit matrix [n, k] (NF4 or FP4): its elements in row order two a byte, element 2b in the byte's high four bits and 2b + 1 in its
/// low ones, each `code[c] * absmax[j / block]`, `code` the 16 values of the checkpoint's `quant_map` and `absmax` a block's maximum (decoded already,
/// `bnb_absmax`, where the checkpoint quantizes them too).
pub fn bnb4(codes: &[u8], absmax: &[f32], code: &[f32], block: usize, n: usize, k: usize) -> Res<Vec<f32>> {
    let len = n * k;
    if code.len() != 16 || block == 0 || len == 0 || len % 2 != 0 || codes.len() != len / 2 || absmax.len() != len.div_ceil(block) {
        return Err(format!(
            "a bitsandbytes 4-bit matrix of {n} x {k} in blocks of {block}: {} bytes of codes, {} block maxima and a table of {} values (16)",
            codes.len(),
            absmax.len(),
            code.len()
        ));
    }
    Ok((0..len)
        .map(|j| {
            let b = codes[j / 2];
            mul_ftz(code[(if j % 2 == 0 { b >> 4 } else { b & 15 }) as usize], absmax[j / block])
        })
        .collect())
}

/// A bitsandbytes 8-bit matrix [n, k] (LLM.int8's, a scale a row): `q * scb[row]`, then times 1/127 as f32, in transformers' order
/// (`dequantize_bnb_weight`); `q` the I8 codes' bytes.
pub fn bnb8(q: &[u8], scb: &[f32], n: usize, k: usize) -> Res<Vec<f32>> {
    if n == 0 || k == 0 || q.len() != n * k || scb.len() != n {
        return Err(format!("a bitsandbytes 8-bit matrix of {n} x {k}: {} codes and {} row scales", q.len(), scb.len()));
    }
    const INV127: f32 = 7.874015718698502e-3;
    Ok(q.iter().enumerate().map(|(i, &c)| (c as i8 as f32 * scb[i / k]) * INV127).collect())
}

/// What a bitsandbytes 4-bit matrix's quant_state (the JSON in `X.weight.quant_state.bitsandbytes__nf4`) says: its shape, its blocks, its type and,
/// where its block maxima are quantized too, their run and offset.
#[derive(Clone, Debug, PartialEq)]
pub struct BnbState {
    pub shape: Vec<u64>,
    pub block: usize,
    pub quant_type: String,
    pub nested: Option<(usize, f32)>,
}

impl BnbState {
    pub fn parse(bytes: &[u8]) -> Res<BnbState> {
        let text = std::str::from_utf8(bytes).map_err(|_| "a quant_state that is not text".to_string())?;
        let v = json::parse(text.trim_end_matches('\0')).map_err(|e| format!("a quant_state that is not JSON ({e})"))?;
        let shape = v.get("shape").and_then(J::as_u64s).filter(|s| !s.is_empty() && s.iter().all(|d| *d > 0));
        let block = v.get("blocksize").and_then(J::as_i64).filter(|b| *b > 0);
        let (Some(shape), Some(block)) = (shape, block) else { return Err(format!("a quant_state with no shape or no blocksize: {text}")) };
        let quant_type = v.get("quant_type").and_then(J::as_str).unwrap_or("").to_ascii_lowercase();
        // (the offset is an f32 written as Python writes the f64 of it: read as that f64, then the f32 it is)
        let offset = v.get("nested_offset").and_then(|x| if let J::Number(s) = x { s.parse::<f64>().ok() } else { None });
        let nested = match (v.get("nested_blocksize").and_then(J::as_i64), offset) {
            (Some(r), Some(o)) if r > 0 => Some((r as usize, o as f32)),
            (None, None) => None,
            _ => return Err(format!("a quant_state whose nested blocks are half said: {text}")),
        };
        Ok(BnbState { shape, block: block as usize, quant_type, nested })
    }
}

/// The suffixes of a bitsandbytes 4-bit matrix's quant_state, by its type.
const BNB_STATES: [&str; 2] = ["weight.quant_state.bitsandbytes__nf4", "weight.quant_state.bitsandbytes__fp4"];

/// The shapes of the matrices a bitsandbytes 4-bit checkpoint stores flat, of the checkpoint's tensors `names` and `state` (the bytes of a tensor, by
/// name; None where it cannot be read): `X.weight` -> [N, K / 2], its codes seen at the matrix's rows (two codes a byte, a row's bytes in order), as
/// each module's quant_state says. Every tensor list a quantized checkpoint is read from goes through this (the checkpoint's own, and the Hub's by
/// ranges: `sizes::Table::from_hub`), so that the stored form's matrices have their shapes before anything plans them. Empty for another checkpoint.
pub fn bnb_shapes<'a>(names: impl Iterator<Item = &'a str>, state: &dyn Fn(&str) -> Option<Vec<u8>>) -> BTreeMap<String, Vec<u64>> {
    let mut out = BTreeMap::new();
    for name in names {
        let Some(x) = BNB_STATES.iter().find_map(|s| name.strip_suffix(s)) else { continue };
        let Some(s) = state(name).and_then(|b| BnbState::parse(&b).ok()) else { continue };
        if let [n, k] = s.shape[..] {
            if k % 2 == 0 {
                out.insert(format!("{x}weight"), vec![n, k / 2]);
            }
        }
    }
    out
}

// ---- what a config says of its checkpoint's stored form ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Awq,
    /// `v2`: the `gptq_v2` format, whose stored zero point is the one subtracted. `sym`: a symmetric scheme (`Gptq::sym`).
    Gptq {
        v2: bool,
        sym: bool,
    },
    Nvfp4,
    Packed,
    /// MLX's affine form (mlx-lm's): a module's bits and group its own where the config's block names it (`Overrides`), else these.
    Mlx,
    /// bitsandbytes' 4-bit form: NF4 (`nf4`) or FP4, its blocks and double quantization each matrix's quant_state's.
    Bnb4 {
        nf4: bool,
    },
    /// bitsandbytes' 8-bit form (LLM.int8).
    Bnb8,
    /// compressed-tensors' other forms, a module's own by its tensors (`forms`, of `CT_*`, the config's groups'): FP8 (a scale a tensor, a channel, a
    /// group or a block), MXFP8, NVFP4, MXFP4, 8-bit integers, and packed integers of `Scheme::bits` beside them.
    Ct {
        forms: u8,
    },
    /// ModelOpt's FP8 (`quant_algo` FP8): each matrix in E4M3 with one fp32 scale (`X.weight_scale`), its activations' static scale beside it
    /// (`X.input_scale`, not applied) and ModelOpt's own state of the quantizers (`X.weight_quantizer._amax` and the like, not read): decoded as
    /// compressed-tensors' FP8 of a scale a tensor is (`From::CtScaled`), the same `e4m3(q) * s` (#990: Cosmos3-Edge's FP8 release).
    ModelOptFp8,
}

/// compressed-tensors' forms, as `Method::Ct` holds them: packed integers, 8-bit integers, FP8, MXFP8, NVFP4, MXFP4.
pub const CT_PACK: u8 = 1;
pub const CT_INT8: u8 = 2;
pub const CT_FP8: u8 = 4;
pub const CT_MXFP8: u8 = 8;
pub const CT_NVFP4: u8 = 16;
pub const CT_MXFP4: u8 = 32;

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
            Method::ModelOptFp8 => "ModelOpt FP8".to_string(),
            Method::Packed => format!("compressed-tensors pack-quantized INT{}", self.bits),
            Method::Mlx => format!("MLX affine INT{} (groups of {})", self.bits, self.group_size),
            Method::Bnb4 { nf4 } => format!("bitsandbytes {}", if nf4 { "NF4" } else { "FP4" }),
            Method::Bnb8 => "bitsandbytes INT8".to_string(),
            Method::Ct { forms } => {
                let pack = format!("INT{}", self.bits);
                let names = [(CT_NVFP4, "NVFP4"), (CT_MXFP4, "MXFP4"), (CT_MXFP8, "MXFP8"), (CT_FP8, "FP8"), (CT_INT8, "INT8"), (CT_PACK, pack.as_str())];
                let named: Vec<&str> = names.iter().filter(|(f, _)| forms & f != 0).map(|(_, n)| *n).collect();
                format!("compressed-tensors {}", named.join(" + "))
            }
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

/// The model types of the text models whose MLX readers store a norm the release keeps as an offset from one (`1 + w`) as the sum itself: mlx-lm's
/// and mlx-vlm's readers of the Qwen3.5 layout and of Qwen3-Next add the one when they convert, where the others add it as they run.
const MLX_ONE_PLUS: [&str; 5] = ["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_next"];

/// The norms of those text models that are such offsets (the input, post-attention, final, query and key norms; a gated linear attention's own norm
/// is not one), by the end of their names.
const MLX_ONE_PLUS_NORMS: [&str; 5] =
    [".input_layernorm.weight", ".post_attention_layernorm.weight", "language_model.norm.weight", ".q_norm.weight", ".k_norm.weight"];

/// A tensor of an MLX checkpoint under the name its release gives it (`mlx_layout`): the stored tensor's name, the part of it it is (`(e, n)`: the
/// e-th of n equal parts of its bytes, an expert of a stack) and its shape as the release holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxName {
    pub from: String,
    pub part: Option<(u64, u64)>,
    pub shape: Vec<u64>,
}

/// An MLX checkpoint as its release names it (`mlx_layout`).
#[derive(Clone, Debug, Default)]
pub struct MlxLayout {
    /// Each tensor read, by the release's name.
    pub names: BTreeMap<String, MlxName>,
    /// The norms stored as `1 + w` where the release keeps `w` (`MLX_ONE_PLUS`), by the release's names.
    pub plus_one: Vec<String>,
    /// The parts of an mlx-vlm checkpoint left unread (its towers and projectors, by the first part of their names).
    pub towers: Vec<String>,
    /// The convolutions of a tower that is read, stored with their channels last (`mlx_tower`), by the release's names: their stored shapes.
    pub turned: BTreeMap<String, Vec<u64>>,
}

/// An MLX checkpoint's tensors `t` (its config `config`) under the names of its release, by the rules mlx-lm and mlx-vlm convert by, read backwards:
/// mlx-vlm's text model `language_model.model.X` is the release's `model.language_model.X` and its head `language_model.lm_head` the release's
/// `lm_head` (transformers' wrapper of a vision-language model), its vision tower and projector (every tensor not under `language_model.`) the release's
/// where each is one tensor of the tower its config describes (`mlx_tower`), else left unread, all of them; a
/// stack of experts `P.switch_mlp.M.{weight,scales,biases}` [E, ...] is the release's experts one by one, `P.experts.{e}.M.*`, each the e-th part of
/// the stack's bytes (as mlx-lm stacks them from transformers' names); a depthwise convolution `conv1d.weight` [C, K, 1] (MLX's channels last) is
/// [C, 1, K], the same bytes; and a Qwen3.5-layout text model's offset norms are said (`plus_one`: `MLX_ONE_PLUS`). Every other name is the release's.
/// A stack's count of experts is held before anything is made of it (`mlx_experts`): refused, naming the tensor, where it is not the config's count,
/// is more than `MLX_MOST_EXPERTS`, or the stack's shape is not one of whole experts.
pub fn mlx_layout(config: &J, t: &Tensors) -> Result<MlxLayout, String> {
    let vlm = t.keys().any(|n| n.starts_with("language_model.model."));
    let text = config.get("text_config").and_then(|c| c.get("model_type")).or_else(|| config.get("model_type")).and_then(J::as_str).unwrap_or("");
    let mut l = MlxLayout::default();
    let mut beside: Vec<&String> = Vec::new();
    for (name, (_, shape)) in t {
        let n = match (vlm, name.strip_prefix("language_model.")) {
            (false, _) => name.clone(),
            (true, Some(r)) => r.strip_prefix("model.").map_or_else(|| r.to_string(), |m| format!("model.language_model.{m}")),
            (true, None) => {
                beside.push(name);
                continue;
            }
        };
        if let (Some((at, m)), [e, rest @ ..]) = (n.split_once(".switch_mlp."), &shape[..]) {
            if rest.len() == 2 {
                mlx_experts(config, name, *e, rest, &t[name].0)?;
                for x in 0..*e {
                    l.names.insert(format!("{at}.experts.{x}.{m}"), MlxName { from: name.clone(), part: Some((x, *e)), shape: rest.to_vec() });
                }
                continue;
            }
        }
        let shape = match &shape[..] {
            [c, k, 1] if n.ends_with("conv1d.weight") && *k > 1 => vec![*c, 1, *k],
            _ => shape.clone(),
        };
        if MLX_ONE_PLUS.contains(&text) && (MLX_ONE_PLUS_NORMS.iter().any(|s| n.ends_with(s)) || n == "model.norm.weight") {
            l.plus_one.push(n.clone());
        }
        l.names.insert(n, MlxName { from: name.clone(), part: None, shape });
    }
    match mlx_tower(&l.config(config), &beside, t) {
        Some(tower) => {
            for (n, from, shape) in tower {
                let stored = &t[from].1;
                if *stored != shape {
                    l.turned.insert(n.clone(), stored.clone());
                }
                l.names.insert(n, MlxName { from: from.clone(), part: None, shape });
            }
        }
        None => {
            for name in beside {
                let first = name.split('.').next().unwrap_or("").to_string();
                if !l.towers.contains(&first) {
                    l.towers.push(first);
                }
            }
        }
    }
    Ok(l)
}

/// The tensors `beside` the text model of an mlx-vlm checkpoint `t` (its config `config`) as its release's vision tower and projector: each one's name in the
/// release, its stored name and its shape in the release. mlx-vlm drops the first parts of a name (`merger.X` of `model.merger.X`, `vit_merger.X` of
/// `model.vision_tower.vit_merger.X`) and stores a convolution with its channels last. None where the config describes no vision tower, where the two do not
/// have the same tensors one for one by that rule, or where a convolution's shape does not say which way it lies: nothing of a tower is guessed.
fn mlx_tower<'a>(config: &J, beside: &[&'a String], t: &Tensors) -> Option<Vec<(String, &'a String, Vec<u64>)>> {
    use crate::runtime::describe::Source;
    if beside.is_empty() {
        return None;
    }
    let c = crate::runtime::config::ModelConfig::parse(&config_made(config)).ok()?;
    let roles = crate::runtime::describe::describe_config(&c).ok()?.vision?;
    let mut wanted = std::collections::BTreeSet::new();
    for (_, s) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
        let Source::Tensor(n) = s else { return None };
        wanted.insert(n.as_str());
    }
    let mut out = Vec::new();
    for from in beside {
        let mut of = wanted.iter().filter(|w| w.strip_suffix(from.as_str()).is_some_and(|first| first.is_empty() || first.ends_with('.')));
        let (Some(n), None) = (of.next(), of.next()) else { return None };
        let (dtype, shape) = &t[*from];
        let first = channels_first(shape).filter(|x| x == shape || floats(dtype, &[]).is_some())?;
        out.push((n.to_string(), *from, first));
    }
    let named: std::collections::BTreeSet<&str> = out.iter().map(|o| o.0.as_str()).collect();
    (named.len() == out.len() && named == wanted).then_some(out)
}

/// The shape a release gives a tower's tensor stored at `shape`: a convolution's (four dimensions or five: its outputs, its inputs, for five its frames, and a
/// square) with its inputs second, whether it is stored so or with them last; None where its numbers fit both. Any other tensor's is its own.
fn channels_first(shape: &[u64]) -> Option<Vec<u64>> {
    let n = shape.len();
    if !(4..=5).contains(&n) {
        return Some(shape.to_vec());
    }
    match (shape[n - 3] == shape[n - 2], shape[n - 2] == shape[n - 1]) {
        (false, true) => Some(shape.to_vec()),
        (true, false) => Some([&shape[..1], &shape[n - 1..], &shape[1..n - 1]].concat()),
        _ => None,
    }
}

/// The values of a convolution stored at `stored`, its channels last, `size` bytes each, with its channels second.
fn turned(bytes: &[u8], stored: &[u64], size: usize) -> Vec<u8> {
    let (inputs, outputs) = (*stored.last().unwrap_or(&1) as usize, stored.first().copied().unwrap_or(1) as usize);
    let cells = bytes.len() / (size * inputs * outputs).max(1);
    let mut out = Vec::with_capacity(bytes.len());
    for o in 0..outputs {
        for i in 0..inputs {
            for x in 0..cells {
                let at = ((o * cells + x) * inputs + i) * size;
                out.extend_from_slice(&bytes[at..at + size]);
            }
        }
    }
    out
}

/// The most experts a stack of switch layers may hold where the config does not say its count: more than any release has (the largest
/// have a few hundred a layer), so that a header's number cannot make the engine name billions of tensors.
pub const MLX_MOST_EXPERTS: u64 = 4096;

/// A stack `name` of `e` experts, each of shape `rest`, stored as `dtype`, held before its experts are named: `e` is the config's count of experts
/// where the config (or its text model's) gives one (`num_experts`, `num_local_experts`, `n_routed_experts`, `moe_num_experts`), and at most
/// `MLX_MOST_EXPERTS` in any case; every dimension is more than zero; and its bytes, e x the rest's elements x the element's size, are a number
/// (checked arithmetic). The bytes against the file's are held where the checkpoint is read (`MlxLayout::remap`).
fn mlx_experts(config: &J, name: &str, e: u64, rest: &[u64], dtype: &str) -> Result<(), String> {
    let said = ["num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"]
        .iter()
        .find_map(|k| config.get("text_config").and_then(|t| t.get(k)).or_else(|| config.get(k)).and_then(J::as_i64));
    if let Some(n) = said {
        if n != e as i64 {
            return Err(format!("{name}: a stack of {e} experts, where the config says {n}"));
        }
    }
    if e == 0 || e > MLX_MOST_EXPERTS {
        return Err(format!("{name}: a stack of {e} experts, where a stack holds 1 to {MLX_MOST_EXPERTS}"));
    }
    let size: u64 = match dtype {
        "U32" | "F32" | "I32" => 4,
        "BF16" | "F16" => 2,
        _ => return Err(format!("{name}: a stack stored as {dtype}, where MLX stores codes as U32 and scales and biases as floats")),
    };
    let bytes = rest.iter().try_fold(e.checked_mul(size), |b, d| if *d == 0 { None } else { b?.checked_mul(*d).map(Some) }).flatten();
    if bytes.is_none() {
        return Err(format!("{name}: a stack of {e} experts of shape {rest:?}, which is no stack of whole experts"));
    }
    Ok(())
}

impl MlxLayout {
    /// The tensors under the release's names (`t` the checkpoint's).
    fn tensors(&self, t: &Tensors) -> Tensors {
        self.names.iter().filter_map(|(n, m)| Some((n.clone(), (t.get(&m.from)?.0.clone(), m.shape.clone())))).collect()
    }

    /// The modules the block names with their own setting (`own`, by the checkpoint's names) by the release's: a stack's setting each expert's. A
    /// block's name is a module's stored path, or its path in the text model where the checkpoint keeps the text model inside a wrapper (`model.X`
    /// for `model.language_model.X` or `language_model.model.X`: GLM-5.3's MLX conversion names `model.layers.0.mlp.down_proj` for its tensor
    /// `model.language_model.layers.0.mlp.down_proj`); a stack's name `P.switch_mlp.M` names each expert's `P.experts.{e}.M` where the checkpoint
    /// holds them one by one (GLM-5.3's again).
    fn overrides(&self, own: &Overrides) -> Overrides {
        let mut by: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
        for (n, m) in &self.names {
            by.entry(m.from.as_str()).or_default().push(n);
        }
        let mut out = Overrides::new();
        for (module, setting) in own {
            let mut stored = vec![format!("{module}.weight")];
            if let Some(r) = module.strip_prefix("model.") {
                stored.extend([format!("model.language_model.{r}.weight"), format!("language_model.model.{r}.weight")]);
            }
            for n in stored.iter().filter_map(|x| by.get(x.as_str())).flatten() {
                out.insert(n.strip_suffix(".weight").unwrap_or(n).to_string(), *setting);
            }
            // (a stack's setting where the checkpoint holds its experts one by one: `P.switch_mlp.M` names each `P.experts.{e}.M`)
            for x in &stored {
                let Some((at, m)) = x.split_once(".switch_mlp.") else { continue };
                let (from, sfx) = (format!("{at}.experts."), format!(".{m}"));
                for (f, names) in by.range(from.as_str()..).take_while(|(f, _)| f.starts_with(&from)) {
                    let e = f[from.len()..].strip_suffix(&sfx);
                    if e.is_some_and(|e| !e.is_empty() && e.bytes().all(|b| b.is_ascii_digit())) {
                        for n in names {
                            out.insert(n.strip_suffix(".weight").unwrap_or(n).to_string(), *setting);
                        }
                    }
                }
            }
        }
        out
    }

    /// The config of the directory made: without the towers' configs where the towers are left unread (the text model is described alone), and
    /// without the generation config mlx-vlm copies into it (`generation_config`, and its keys at the top: the sampling defaults, the end tokens),
    /// which is the repository's generation_config.json.
    fn config(&self, config: &J) -> J {
        let J::Object(o) = config else { return config.clone() };
        let copied: Vec<String> = match config.get("generation_config") {
            Some(J::Object(g)) => g.iter().map(|(k, _)| k.clone()).chain(["generation_config".to_string()]).collect(),
            _ => Vec::new(),
        };
        let towers = !self.towers.is_empty();
        J::Object(o.iter().filter(|(k, _)| !copied.contains(k) && !(towers && matches!(k.as_str(), "vision_config" | "audio_config"))).cloned().collect())
    }

    /// The checkpoint `ck` seen under the release's names (`Checkpoint::remap`).
    fn remap(&self, ck: &mut Checkpoint) -> std::io::Result<()> {
        let mut by: BTreeMap<&str, Vec<(&String, &MlxName)>> = BTreeMap::new();
        for (n, m) in &self.names {
            by.entry(m.from.as_str()).or_default().push((n, m));
        }
        // (a stack's bytes, held to the file's: the experts times each one's elements times the element's size, exactly)
        for (n, m) in &self.names {
            if let (Some((_, of)), Some((_, t))) = (m.part, ck.get(&m.from)) {
                let size = match t.dtype.as_str() {
                    "U32" | "F32" | "I32" => Some(4u64),
                    "BF16" | "F16" => Some(2),
                    _ => None,
                };
                let want = m.shape.iter().try_fold(of, |b, d| b.checked_mul(*d)).and_then(|x| x.checked_mul(size?));
                if want != Some(t.bytes) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("{n}: {} holds {} bytes ({}), which are not {of} experts of shape {:?}", m.from, t.bytes, t.dtype, m.shape),
                    ));
                }
            }
        }
        ck.remap(&|name, t| {
            by.get(name)
                .map(|v| {
                    v.iter()
                        .map(|(n, m)| {
                            let (offset, bytes) = match m.part {
                                Some((e, of)) => (t.offset + e * (t.bytes / of), t.bytes / of),
                                None => (t.offset, t.bytes),
                            };
                            ((*n).clone(), glyd_gpu::safetensors::TensorInfo { dtype: t.dtype.clone(), shape: m.shape.clone(), offset, bytes })
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
    }
}

/// The checkpoint of `s` whose config is `config` and whose tensors are `t`, as the directory made reads it: an MLX checkpoint under its release's
/// names (`mlx_layout`), with its config, its tensors, its modules' own settings and its layout; another as it is.
fn viewed(s: &Scheme, config: &J, t: &Tensors, label: &str) -> Done<(J, Tensors, Overrides, Option<MlxLayout>)> {
    if s.method != Method::Mlx {
        return Ok((config.clone(), t.clone(), Overrides::new(), None));
    }
    let l = mlx_layout(config, t).map_err(|e| refused(label, e))?;
    Ok((l.config(config), l.tensors(t), l.overrides(&mlx_overrides(config)), Some(l)))
}

/// `outs_with` of a checkpoint as `viewed` reads it, an MLX offset norm (`MlxLayout::plus_one`) made `From::LessOne`, and a tower's
/// convolution stored with its channels last (`MlxLayout::turned`) `From::Turned`.
fn outs_viewed(s: &Scheme, t: &Tensors, label: &str, own: &Overrides, l: Option<&MlxLayout>) -> Done<Option<Vec<Out>>> {
    let Some(mut o) = outs_with(s, t, label, own)? else { return Ok(None) };
    for x in o.iter_mut() {
        if x.from == From::Copy && l.is_some_and(|l| l.plus_one.contains(&x.name)) {
            x.from = From::LessOne;
        }
        if let (From::Copy, Some(stored)) = (&x.from, l.and_then(|l| l.turned.get(&x.name))) {
            x.from = From::Turned(stored.clone());
        }
    }
    Ok(Some(o))
}

/// What a command says of the parts of an MLX checkpoint `label` left unread (`MlxLayout::towers`), where there are some.
fn towers_said(label: &str, l: Option<&MlxLayout>) -> Option<String> {
    let t = l.filter(|l| !l.towers.is_empty())?;
    Some(format!(
        "glyd: {label} is mlx-vlm's conversion of a vision-language release: its text model is read under the release's names, and its {} ({}) are \
         not read (they are held in MLX's own layout), so the model takes text only",
        if t.towers.len() == 1 { "tower" } else { "towers and projectors" },
        t.towers.join(", ")
    ))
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
    let modelopt = hf_quant.and_then(|h| h.get("producer")).and_then(|p| p.get("name")).and_then(J::as_str).is_some_and(|n| n.eq_ignore_ascii_case("modelopt"));
    // (ModelOpt's hf_quant_config.json: its older form's `quantization` block, or the block itself at its top (ModelOpt 0.44's, `quant_algo` there:
    // Cosmos3-Edge's FP8 release, whose config.json names no quantization))
    let legacy = hf_quant.filter(|_| modelopt).and_then(|h| h.get("quantization").or_else(|| h.get("quant_algo").map(|_| h)));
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
        "bitsandbytes" => {
            // (transformers writes each switch twice, the second as `_load_in_4bit`)
            let on = |k: &str| [k.to_string(), format!("_{k}")].iter().any(|k| q.get(k).and_then(J::as_bool) == Some(true));
            if on("load_in_8bit") {
                return Ok(Some(Scheme { method: Method::Bnb8, bits: 8, group_size: 0 }));
            }
            if !on("load_in_4bit") {
                return Err(refused(label, "bitsandbytes with neither load_in_4bit nor load_in_8bit, which says no stored form"));
            }
            let storage = word("bnb_4bit_quant_storage").unwrap_or_else(|| "uint8".into());
            if storage != "uint8" {
                return Err(refused(label, format!("bitsandbytes' 4-bit codes stored as {storage}, where the engine decodes them stored as bytes (uint8)")));
            }
            // (transformers' default type is fp4; each matrix's quant_state says its own, which the decoding holds to this)
            match word("bnb_4bit_quant_type").unwrap_or_else(|| "fp4".into()).as_str() {
                "nf4" => Ok(Some(Scheme { method: Method::Bnb4 { nf4: true }, bits: 4, group_size: 0 })),
                "fp4" => Ok(Some(Scheme { method: Method::Bnb4 { nf4: false }, bits: 4, group_size: 0 })),
                t => Err(refused(label, format!("bitsandbytes' 4-bit type {t}, where the engine decodes nf4 and fp4"))),
            }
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
                method: Method::Gptq { v2: format == "gptq_v2", sym: q.get("sym").and_then(J::as_bool) == Some(true) },
                bits: bits as u32,
                group_size: int(&["group_size"]).filter(|g| *g > 0).unwrap_or(0) as usize,
            }))
        }
        "modelopt" => {
            let algo = q.get("quant_algo").and_then(J::as_str).unwrap_or("").to_ascii_uppercase();
            // (a release that names each module's own algorithm: NVFP4 where some are MXFP8, which `outs` tells apart by their tensors)
            let mixed = || {
                let of = q
                    .get("quantized_layers")
                    .and_then(J::as_object)?
                    .iter()
                    .map(|(_, m)| m.get("quant_algo").and_then(J::as_str))
                    .collect::<Option<Vec<_>>>()?;
                let nvfp4 = |a: &&str| matches!(*a, "NVFP4" | "W4A16_NVFP4");
                (of.iter().any(nvfp4) && of.iter().all(|a| nvfp4(a) || *a == "MXFP8")).then_some(Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 })
            };
            // (FP8 is a scale a tensor, which `outs` holds each matrix to; ModelOpt's other algorithms, FP8 a channel or a block and other mixes, are
            // the engine's other readers' to load or refuse)
            Ok(match algo.as_str() {
                "NVFP4" | "W4A16_NVFP4" => Some(Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 }),
                "FP8" => Some(Scheme { method: Method::ModelOptFp8, bits: 8, group_size: 0 }),
                "MIXED_PRECISION" => mixed(),
                _ => None,
            })
        }
        "compressed-tensors" => {
            let groups: Vec<&J> = q.get("config_groups").and_then(J::as_object).map(|g| g.iter().map(|(_, v)| v).collect()).unwrap_or_default();
            if groups.is_empty() {
                return Ok(None);
            }
            let top = word("format").unwrap_or_default();
            let set = |k: &str| q.get(k).is_some_and(|v| !matches!(v, J::Null) && v.as_object().is_none_or(|o| !o.is_empty()));
            for (key, what) in [("sparsity_config", "sparsity"), ("transform_config", "transforms of the weights")] {
                // (a dense sparsity_config says there is none)
                let dense = key == "sparsity_config" && q.get(key).and_then(|s| s.get("format")).and_then(J::as_str).is_some_and(|f| f == "dense");
                if set(key) && !dense {
                    return Err(refused(label, format!("compressed-tensors with {what} ({key}), which the engine does not read")));
                }
            }
            // (each group's form, by its format, its weights' type and bits; the activations' quantization, where a group has one, is the serving engine's
            // arithmetic, not the weights': the engine runs activations in bf16, as a weight-only reading of the checkpoint does)
            let (mut forms, mut int_bits, mut block) = (0u8, None, 0usize);
            for g in &groups {
                // (the block strategy's square block, which the scales' shape alone does not say where the matrix is not a multiple of it)
                if let Some(bs) = g.get("weights").and_then(|w| w.get("block_structure")).and_then(J::as_u64s) {
                    match bs[..] {
                        [a, b] if a == b && a > 0 => block = a as usize,
                        _ => return Err(refused(label, format!("compressed-tensors blocks of {bs:?}, where the engine decodes square blocks"))),
                    }
                }
                let f = g.get("format").and_then(J::as_str).map_or(top.clone(), str::to_ascii_lowercase);
                let w = g.get("weights");
                let typ = w.and_then(|w| w.get("type")).and_then(J::as_str).unwrap_or("int").to_ascii_lowercase();
                let bits = w.and_then(|w| w.get("num_bits")).and_then(J::as_i64).unwrap_or(0);
                forms |= match (typ.as_str(), bits, f.as_str()) {
                    ("int", 2 | 4 | 8, "pack-quantized") => {
                        if int_bits.is_some_and(|b| b != bits) {
                            return Err(refused(
                                label,
                                "compressed-tensors packed integer groups of different bits, where the engine decodes a checkpoint of one",
                            ));
                        }
                        int_bits = Some(bits);
                        CT_PACK
                    }
                    ("int", b, "pack-quantized") => {
                        return Err(refused(label, format!("compressed-tensors integer weights at {b} bits, where the engine decodes 2, 4 and 8")))
                    }
                    ("int", 8, "int-quantized" | "naive-quantized") => CT_INT8,
                    ("float", 8, "float-quantized" | "naive-quantized") => CT_FP8,
                    ("float", 8, "mxfp8-quantized") => CT_MXFP8,
                    ("float", 4, "nvfp4-pack-quantized") => CT_NVFP4,
                    ("float", 4, "mxfp4-pack-quantized") => CT_MXFP4,
                    (t, b, f) => {
                        return Err(refused(
                            label,
                            format!(
                                "compressed-tensors' {f} form of {t} weights at {b} bits, where the engine decodes packed integers (2, 4, 8 bits), 8-bit \
                                 integers, FP8, MXFP8, NVFP4 and MXFP4"
                            ),
                        ))
                    }
                };
            }
            if forms == CT_PACK {
                return Ok(Some(Scheme { method: Method::Packed, bits: int_bits.unwrap_or(4) as u32, group_size: 0 }));
            }
            // (a float form a family's description reads as released, Kimi-K3's MXFP4 experts: that reader's, which keeps them as stored)
            if forms & (CT_FP8 | CT_MXFP8 | CT_NVFP4 | CT_MXFP4) != 0 {
                let raw: Option<serde_json::Value> = serde_json::from_str(&json::to_compact(config)).ok();
                if raw.is_some_and(|c| crate::runtime::describe::describe(&c).is_ok()) {
                    return Ok(None);
                }
            }
            Ok(Some(Scheme { method: Method::Ct { forms }, bits: int_bits.unwrap_or(8) as u32, group_size: block }))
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
    /// A stack of experts in NVFP4 whose scales' scale is an expert's amax over the stack's denominator, and one in MXFP8 (Inkling 2 Mini's).
    Nvfp4Amax,
    Mxfp8Stack,
    Packed,
    /// A norm an MLX checkpoint stores as `1 + w` where the release keeps `w` (`MlxLayout::plus_one`): the stored values less one, in bf16 as the release has
    /// them (exact for every stored bf16 value from a half up).
    LessOne,
    /// A float convolution an MLX checkpoint stores with its channels last, at this shape (`MlxLayout::turned`): the same values, its channels second.
    Turned(Vec<u64>),
    /// An MLX affine matrix of its own bits and group.
    Mlx {
        bits: u32,
        group: usize,
    },
    /// A bitsandbytes 4-bit matrix (its quant_state the one of `BNB_STATES` beside it), and an 8-bit one.
    Bnb4,
    Bnb8,
    /// compressed-tensors' NVFP4 (`X.weight_packed` U8, E4M3 scales a run of 16, `X.weight_global_scale`), MXFP4 (E8M0 scales a run of 32), MXFP8
    /// (`X.weight` F8_E4M3, E8M0 scales a run of 32), and FP8 or 8-bit integers with a float scale a tensor, a channel, a group or a block
    /// (`CtScaled`).
    CtNvfp4,
    CtMxfp4,
    CtMxfp8,
    CtScaled,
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
        Method::Nvfp4 => &["weight", "weight_scale", "weight_scale_2", "input_scale", "weight_scale_inv"],
        Method::Packed => &["weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx"],
        Method::Mlx => &["weight", "scales", "biases"],
        Method::Bnb4 { .. } => {
            &["weight", "weight.absmax", "weight.quant_map", "weight.nested_absmax", "weight.nested_quant_map", BNB_STATES[0], BNB_STATES[1]]
        }
        Method::Bnb8 => &["weight", "SCB", "weight_format"],
        Method::Ct { .. } => &[
            "weight",
            "weight_packed",
            "weight_scale",
            "weight_global_scale",
            "weight_zero_point",
            "weight_shape",
            "weight_g_idx",
            "input_scale",
            "input_global_scale",
            "input_zero_point",
        ],
        // (compressed-tensors' at the same places, then ModelOpt's state of a module's quantizers)
        Method::ModelOptFp8 => &[
            "weight",
            "weight_packed",
            "weight_scale",
            "weight_global_scale",
            "weight_zero_point",
            "weight_shape",
            "weight_g_idx",
            "input_scale",
            "input_global_scale",
            "input_zero_point",
            "weight_quantizer._amax",
            "weight_quantizer._scale",
            "input_quantizer._amax",
            "input_quantizer._scale",
        ],
    }
}

/// Where element (r, c) of an [n, k] matrix finds its scale, of a scale tensor of `shape`: a tensor's one ([] or [1]), a channel's ([n] or [n, 1]), a
/// group's ([n, k / g]) or, `block` given (the config's square `block_structure`), a block's ([ceil(n / b), ceil(k / b)], the last ones short): the
/// scales' rows and columns, and the rows and columns each covers. None for another shape.
fn scale_grid(n: u64, k: u64, shape: &[u64], block: u64) -> Option<[u64; 4]> {
    let (sr, sc) = match shape {
        [] | [1] => (1, 1),
        [x] if *x == n => (n, 1),
        [a, b] => (*a, *b),
        _ => return None,
    };
    let blocks = block > 0 && sr != n && n.div_ceil(block) == sr && k.div_ceil(block) == sc;
    let rows = match sr {
        1 => n,
        _ if sr == n => 1,
        _ if blocks => block,
        _ => return None,
    };
    let cols = match sc {
        1 => k,
        _ if blocks => block,
        _ if k % sc == 0 => k / sc,
        _ => return None,
    };
    Some([sr, sc, rows, cols])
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
    let dims = |name: &str| t.get(name).map(|(d, shape)| (d.as_str(), shape.as_slice()));
    let bad = |x: &str, what: String| refused(label, format!("{x}: {what}"));
    let mut out = Vec::new();
    let mut used: Vec<String> = Vec::new();
    for (name, (dtype, shape)) in t {
        // (compressed-tensors' other forms keep a module's codes as `X.weight` or, packed, `X.weight_packed`)
        let x = match s.method {
            Method::Ct { .. } => name.strip_suffix(".weight_packed").or_else(|| name.strip_suffix(".weight")),
            // (a scale a tensor beside each matrix's E4M3 values: a module whose weight is not stored so is not a quantized one)
            Method::ModelOptFp8 => name.strip_suffix(".weight").filter(|_| dtype == "F8_E4M3"),
            _ => name.strip_suffix(sfx[0]).and_then(|x| x.strip_suffix('.')),
        };
        let Some(x) = x else { continue };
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
                // (MXFP8 beside NVFP4: a module of values of eight bits, each run of 32 of a row times its scale, `weight_scale_inv`)
                if let (true, Some(("U8", scales)), [n, k]) = (dtype == "F8_E4M3", dims(&beside(4)), &shape[..]) {
                    if scales != [*n, k / 32] || k % 32 != 0 {
                        return Err(bad(x, format!("MXFP8 values of shape {shape:?} with scales of {scales:?}, where a scale is a run of 32 of a row")));
                    }
                    used.extend((0..sfx.len()).map(beside).filter(|n| t.contains_key(n)));
                    out.push(Out { name: format!("{x}.weight"), shape: vec![*n, *k], from: From::CtMxfp8 });
                    continue;
                }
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
                        format!("MLX codes of shape {shape:?}, which are not one matrix's (a stack of experts is read as mlx-lm's switch layers name it)"),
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
            Method::Bnb4 { nf4 } => {
                // (a module whose weight is not bytes beside a quant_state is not a quantized one: a norm's, a module llm_int8_skip_modules leaves)
                let Some(state) = [5, 6].into_iter().find(|i| t.contains_key(&beside(*i))) else { continue };
                if dtype != "U8" {
                    continue;
                }
                if (state == 5) != nf4 {
                    return Err(bad(x, format!("a matrix stored as {} in a checkpoint whose config says {}", ["nf4", "fp4"][state - 5], s.name())));
                }
                let (Some(("F32", [16])), Some((ad, [blocks]))) = (dims(&beside(2)), dims(&beside(1))) else {
                    return Err(bad(x, "a bitsandbytes 4-bit module without its quant_map (F32 [16]) and its block maxima (absmax)".to_string()));
                };
                if ad == "U8" && (dims(&beside(3)).is_none() || dims(&beside(4)).is_none()) {
                    return Err(bad(x, "block maxima quantized (U8) without their nested_absmax and nested_quant_map".to_string()));
                }
                // (the codes seen at the matrix's rows, [N, K / 2], as its quant_state says: `bnb_shapes`; stored flat, [N K / 2, 1], where it was not read)
                let [n, half] = shape[..] else { return Err(bad(x, format!("bitsandbytes codes of shape {shape:?}"))) };
                if half == 1 || *blocks == 0 {
                    return Err(bad(x, format!("bitsandbytes codes stored flat ({shape:?}) whose matrix's shape, in its quant_state, was not read")));
                }
                (vec![n, half * 2], From::Bnb4)
            }
            Method::Bnb8 => {
                let (true, Some((_, [sn]))) = (dtype == "I8", dims(&beside(1))) else { continue };
                let [n, k] = shape[..] else { return Err(bad(x, format!("bitsandbytes 8-bit codes of shape {shape:?}"))) };
                if *sn != n {
                    return Err(bad(x, format!("bitsandbytes 8-bit codes of shape {shape:?} with {sn} row scales (SCB)")));
                }
                (vec![n, k], From::Bnb8)
            }
            Method::ModelOptFp8 => {
                let (Some((sd, sshape)), [n, k]) = (dims(&beside(2)), &shape[..]) else {
                    return Err(bad(x, format!("FP8 values of shape {shape:?} without their weight_scale beside them")));
                };
                if !matches!(sd, "F32" | "BF16" | "F16") || !matches!(sshape, [] | [1]) {
                    return Err(bad(x, format!("FP8 values of shape {shape:?} with scales of {sd} {sshape:?}, where ModelOpt's FP8 is a scale a tensor")));
                }
                (vec![*n, *k], From::CtScaled)
            }
            Method::Ct { .. } => {
                // (a module with no weight_scale beside its weight is not a quantized one: a norm's, a module the config leaves out)
                let Some((sd, sshape)) = dims(&beside(2)) else { continue };
                let packed = name.ends_with(".weight_packed");
                match (packed, dtype.as_str(), sd, &shape[..]) {
                    (true, "U8", "F8_E4M3", [n, half]) => {
                        if sshape != [*n, half / 8] || half % 8 != 0 || dims(&beside(3)).is_none() {
                            return Err(bad(x, format!("NVFP4 codes of shape {shape:?} with scales of {sshape:?} and no weight_global_scale beside them, or not a run of 16 of a row")));
                        }
                        (vec![*n, half * 2], From::CtNvfp4)
                    }
                    (true, "U8", "U8", [n, half]) => {
                        if sshape != [*n, half / 16] || half % 16 != 0 {
                            return Err(bad(x, format!("MXFP4 codes of shape {shape:?} with scales of {sshape:?}, where a scale is a run of 32 of a row")));
                        }
                        (vec![*n, half * 2], From::CtMxfp4)
                    }
                    (true, "I32", _, [n, words]) => {
                        if !matches!(sshape, [sn, _] if sn == n) {
                            return Err(bad(x, format!("packed codes of shape {shape:?} with scales of {sshape:?}")));
                        }
                        (vec![*n, words * (32 / s.bits as u64)], From::Packed)
                    }
                    (false, "F8_E4M3", "U8", [n, k]) => {
                        if sshape != [*n, k / 32] || k % 32 != 0 {
                            return Err(bad(x, format!("MXFP8 values of shape {shape:?} with scales of {sshape:?}, where a scale is a run of 32 of a row")));
                        }
                        (vec![*n, *k], From::CtMxfp8)
                    }
                    (false, "F8_E4M3" | "I8", "F32" | "BF16" | "F16", [n, k]) => {
                        if scale_grid(*n, *k, sshape, s.group_size as u64).is_none() {
                            return Err(bad(
                                x,
                                format!("{dtype} values of shape {shape:?} with scales of {sshape:?}, a scale of no tensor, channel, group or block"),
                            ));
                        }
                        (vec![*n, *k], From::CtScaled)
                    }
                    _ => {
                        return Err(bad(
                            x,
                            format!(
                                "{name} ({dtype}, {shape:?}) beside scales of {sd} {sshape:?}, which is none of compressed-tensors' forms the engine decodes"
                            ),
                        ))
                    }
                }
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
        // (Inkling 2 Mini's stacks, as its release holds a layer's experts, two forms in one checkpoint, each stack known by its tensors: `X` U8
        // [E, R, C / 2] beside `X_scale` (E4M3, a run of 16 of a row), `X_amax` F32 [E] and `X_outer_scale_denominator` F32 [1], NVFP4 whose runs'
        // scales are times an expert's amax over the denominator; and `X` F8_E4M3 [E, R, C] beside `X_scale` (E8M0 bytes, a run of 32 of a row), MXFP8)
        for (name, (dtype, shape)) in t {
            let beside = |sfx: &str| format!("{name}_{sfx}");
            let [e, r, c] = shape[..] else { continue };
            let (made, from) = match (dtype.as_str(), dims(&beside("scale")), dims(&beside("amax")), dims(&beside("outer_scale_denominator"))) {
                ("U8", Some(("F8_E4M3", sc)), Some(("F32", amax)), Some(("F32", den))) => {
                    if sc != [e, r, c / 8] || c % 8 != 0 || amax != [e] || !matches!(den, [] | [1]) {
                        return Err(bad(
                            name,
                            format!("NVFP4 codes of a stack of shape {shape:?} with scales of {sc:?}, amax of {amax:?} and a denominator of {den:?}, which are not one stack's"),
                        ));
                    }
                    (vec![e, r, c * 2], From::Nvfp4Amax)
                }
                ("F8_E4M3", Some(("U8", sc)), None, None) => {
                    if sc != [e, r, c / 32] || c % 32 != 0 {
                        return Err(bad(
                            name,
                            format!("MXFP8 values of a stack of shape {shape:?} with scales of {sc:?}, where a scale is a run of 32 of a row"),
                        ));
                    }
                    (vec![e, r, c], From::Mxfp8Stack)
                }
                _ => continue,
            };
            used.extend(["scale", "amax", "outer_scale_denominator"].iter().map(|x| beside(x)).filter(|n| t.contains_key(n)));
            used.push(name.clone());
            out.push(Out { name: name.clone(), shape: made, from });
        }
    }
    if out.is_empty() {
        return Ok(None);
    }
    for (name, (dtype, shape)) in t {
        if used.contains(name) {
            continue;
        }
        // (compressed-tensors' scales of a quantized KV cache, its kv_cache_scheme: the engine's cache is its own, in bf16)
        if matches!(s.method, Method::Ct { .. } | Method::Packed | Method::ModelOptFp8)
            && [".k_scale", ".v_scale", ".q_scale"].iter().any(|x| name.ends_with(x))
        {
            continue;
        }
        // (ModelOpt's state of the quantizers of a module it left in 16 bits, or of an attention's products: not weights)
        if s.method == Method::ModelOptFp8 && name.contains("_quantizer.") {
            continue;
        }
        let stray = ["qweight", "qzeros", "weight_packed", "weight_scale", "weight_scale_2", "weight_zero_point", "weight_global_scale"]
            .iter()
            .chain(match s.method {
                Method::Mlx => &["scales", "biases"][..],
                Method::Bnb4 { .. } | Method::Bnb8 => {
                    &["absmax", "quant_map", "nested_absmax", "nested_quant_map", "bitsandbytes__nf4", "bitsandbytes__fp4", "SCB", "weight_format"][..]
                }
                Method::Ct { .. } | Method::ModelOptFp8 => &["input_scale", "input_global_scale", "input_zero_point"][..],
                _ => &[],
            })
            .any(|s| name.strip_suffix(s).is_some_and(|x| x.ends_with('.')))
            || (s.method == Method::Mlx && dtype == "U32")
            // (a matrix's codes left with none of their form's tensors beside them)
            || (matches!(s.method, Method::Bnb4 { .. }) && dtype == "U8" && name.ends_with(".weight"))
            || (s.method == Method::Bnb8 && dtype == "I8" && name.ends_with(".weight"));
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

/// The config.json of the 16-bit directory a quantized checkpoint whose config is `config` is decoded into (`config_made`: without its quantization);
/// None for a config that names none of this module's stored forms, or one refused. The fixture configs of the recorded quantized releases (MLX's,
/// bitsandbytes') are held as it (src/addfamily.rs); an MLX config's tower is kept here, where no tensors say it is left.
pub fn made_config(config: &serde_json::Value) -> Option<serde_json::Value> {
    let c = json::parse(&config.to_string()).ok()?;
    let s = scheme_of(&c, None, "config.json").ok()??;
    // (an MLX config without the generation config mlx-vlm copies in: `MlxLayout::config`, with no tensors to say a tower is left)
    let c = if s.method == Method::Mlx { MlxLayout::default().config(&c) } else { c };
    serde_json::from_str(&config_made(&c)).ok()
}

/// The 16-bit directory a checkpoint whose config is `config` and whose tensors are `t` is decoded into: its config (`config_made`: no quantization) and
/// its tensors (`outs`: every decoded matrix `X.weight` in bf16, every other tensor as it is), where the config names one of this module's stored forms;
/// None for another checkpoint, and for one refused. What a recorded header of such a checkpoint is held to by the descriptions' tests: what the engine
/// loads.
pub fn decoded(config: &serde_json::Value, t: &Tensors) -> Option<(serde_json::Value, Tensors)> {
    decoded_with(config, None, t)
}

/// `decoded` of a recorded header (`sizes::header_record`: its config.json, and its hf_quant_config.json where the release has one, which names
/// ModelOpt's form where its config.json does not).
pub fn decoded_record(record: &serde_json::Value, t: &Tensors) -> Option<(serde_json::Value, Tensors)> {
    let config: serde_json::Value = serde_json::from_str(record["config"].as_str()?).ok()?;
    let hf: Option<serde_json::Value> = record["hf_quant_config"].as_str().and_then(|h| serde_json::from_str(h).ok());
    decoded_with(&config, hf.as_ref(), t)
}

/// `decoded`, ModelOpt's hf_quant_config.json beside the config where there is one (`hf_quant`).
pub fn decoded_with(config: &serde_json::Value, hf_quant: Option<&serde_json::Value>, t: &Tensors) -> Option<(serde_json::Value, Tensors)> {
    let c = json::parse(&config.to_string()).ok()?;
    let hf = hf_quant.and_then(|h| json::parse(&h.to_string()).ok());
    let s = scheme_of(&c, hf.as_ref(), "config.json").ok()??;
    let (c, t, own, l) = viewed(&s, &c, t, "config.json").ok()?;
    let o = outs_viewed(&s, &t, "config.json", &own, l.as_ref()).ok()??;
    let made = serde_json::from_str(&config_made(&c)).ok()?;
    let dtype = |o: Out| match o.from {
        From::Copy => t[&o.name].clone(),
        _ => ("BF16".to_string(), o.shape),
    };
    Some((made, o.into_iter().map(|o| (o.name.clone(), dtype(o))).collect()))
}

/// What a command says the checkpoint holds (`AWQ INT4 (168 matrices)`).
fn held(s: &Scheme, outs: &[Out]) -> String {
    format!("{} ({} matrices)", s.name(), outs.iter().filter(|o| !matches!(o.from, From::Copy | From::LessOne | From::Turned(_))).count())
}

/// What the form `s` stores for each matrix, in words: the parts its readers compute a weight from (`said`).
fn stored(s: &Scheme) -> &'static str {
    match s.method {
        Method::Awq | Method::Gptq { .. } => "its codes, scales and zero points",
        Method::Mlx => "its codes, scales and biases",
        Method::Bnb4 { .. } => "its 4-bit codes and the block maxima that scale them",
        Method::Bnb8 => "its 8-bit codes and each row's scale",
        Method::Packed | Method::Ct { .. } => "its codes and scales (and zero points where it has them)",
        Method::Nvfp4 | Method::ModelOptFp8 => "its codes and scales",
    }
}

/// What a command says of a quantized checkpoint `label` of the form `scheme` that holds `types` (`held`), before it reads or plans it: `unpacked`, the bytes
/// of the 16-bit weights it is made into (`table_of`), which a run plans with, not the file's own.
fn said(label: &str, scheme: &Scheme, types: &str, unpacked: u64) -> String {
    format!(
        "glyd: {label} holds quantized weights: {types}. They are unpacked first and need {} as 16-bit weights: each matrix is decoded to the values its \
         format's readers compute from {} and held as bf16 (rounded to the nearest), so the model is as lossy as the checkpoint is, not the release's weights, \
         and the memory it takes goes by the level it runs at, not by its files' size",
        crate::ui::gib(unpacked),
        stored(scheme)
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
/// `native`: held as its files store them (`native_held`).
pub fn lossy_words(q: &str, kind: &str, native: bool) -> String {
    if native {
        format!(
            "the weights of a quantized checkpoint ({q}), held and multiplied as its files store them: as lossy as the checkpoint, not the release's weights"
        )
    } else if kind == "GGUF file" {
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
    // (compressed-tensors' packed integers read by their own names beside its other forms)
    let sfx = suffixes(if o.from == From::Packed { Method::Packed } else { s.method });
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
        (From::Gptq { bits, k }, Method::Gptq { v2, sym }) => {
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
                sym,
            };
            gptq(&t).map_err(bad)
        }
        (From::Nvfp4Stack { .. } | From::Nvfp4Amax | From::Mxfp8Stack, _) => {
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
        (From::Bnb4, _) => {
            let i = if dtype(5).is_some() { 5 } else { 6 };
            let st = BnbState::parse(&read(i)?).map_err(bad)?;
            if st.shape != [n as u64, k as u64] {
                return Err(bad(format!("a quant_state of shape {:?} for a matrix of [{n}, {k}]", st.shape)));
            }
            let code = scales(2)?;
            let absmax = match (dtype(1), st.nested) {
                (Some((d, _)), Some((run, offset))) if d == "U8" => bnb_absmax(&read(1)?, &scales(4)?, &scales(3)?, run, offset).map_err(bad)?,
                (Some((d, _)), None) if d != "U8" => scales(1)?,
                (d, nested) => return Err(bad(format!("block maxima of {:?} with a quant_state whose nested blocks are {nested:?}", d.map(|d| d.0)))),
            };
            bnb4(&read(0)?, &absmax, &code, st.block, n, k).map_err(bad)
        }
        (From::Bnb8, _) => bnb8(&read(0)?, &scales(1)?, n, k).map_err(bad),
        (From::CtNvfp4, _) => {
            let g = scales(3)?;
            let [global] = g[..] else { return Err(bad(format!("a weight_global_scale of {} numbers, where it is one", g.len()))) };
            crate::formats::nvfp4(&read(1)?, &read(2)?, global, n, k).map_err(|e| bad(e.msg))
        }
        (From::CtMxfp4, _) => crate::formats::mxfp4(&read(1)?, &read(2)?, n, k).map_err(|e| bad(e.msg)),
        (From::CtMxfp8, _) => {
            let (q, sc) = (read(0)?, read(if s.method == Method::Nvfp4 { 4 } else { 2 })?);
            if q.len() != n * k || sc.len() * 32 != n * k {
                return Err(bad(format!("{} values and {} scales for an MXFP8 matrix of {n} x {k}", q.len(), sc.len())));
            }
            if let Some(i) = sc.iter().position(|&e| e == 255) {
                return Err(bad(format!("run {i}'s scale is not a number (E8M0 0xff)")));
            }
            Ok(q.iter().enumerate().map(|(i, &b)| glyd_gpu::fp8::e4m3(b) * crate::formats::e8m0(sc[i / 32])).collect())
        }
        (From::CtScaled, _) => {
            let (d, shape) = dtype(2).ok_or_else(|| bad("no weight_scale".to_string()))?;
            let [sr, sc, br, bc] =
                scale_grid(n as u64, k as u64, &shape, s.group_size as u64).ok_or_else(|| bad(format!("scales of shape {shape:?}")))?.map(|v| v as usize);
            let sv = floats(&d, &read(2)?).ok_or_else(|| bad(format!("scales stored as {d}")))?;
            if sv.len() != sr * sc {
                return Err(bad(format!("{} scales for a grid of {sr} x {sc}", sv.len())));
            }
            // (an asymmetric integer scheme's zero points, one a scale: subtracted from the code before the scale, as compressed-tensors does)
            let zero = match dtype(4) {
                Some((zd, _)) => {
                    let z = read(4)?;
                    let z: Vec<f32> = match zd.as_str() {
                        "I8" => z.iter().map(|&b| b as i8 as f32).collect(),
                        _ => ints(&zd, &z).ok_or_else(|| bad(format!("zero points stored as {zd}")))?.into_iter().map(|v| v as f32).collect(),
                    };
                    if z.len() != sv.len() {
                        return Err(bad(format!("{} zero points for {} scales", z.len(), sv.len())));
                    }
                    Some(z)
                }
                None => None,
            };
            let (wd, _) = dtype(0).ok_or_else(|| bad("no weight".to_string()))?;
            let q = read(0)?;
            if q.len() != n * k {
                return Err(bad(format!("{} values for a matrix of {n} x {k}", q.len())));
            }
            let value = |b: u8| if wd == "I8" { b as i8 as f32 } else { glyd_gpu::fp8::e4m3(b) };
            Ok(q.iter()
                .enumerate()
                .map(|(i, &b)| {
                    let at = (i / k / br) * sc + (i % k) / bc;
                    (value(b) - zero.as_ref().map_or(0.0, |z| z[at])) * sv[at]
                })
                .collect())
        }
        _ => Err(bad("not a quantized matrix".to_string())),
    }
}

/// Expert `e` of the stack `o` (`From::Nvfp4Stack`) of the checkpoint `ck`, decoded: its values [N, K], each part of its rows by its own scale of the scales.
/// Its codes and scales are read from the file alone (a stack is too large to be read whole).
pub fn decode_expert(ck: &Checkpoint, o: &Out, e: usize, label: &str) -> Done<Vec<f32>> {
    let parts = match o.from {
        From::Nvfp4Stack { parts } => parts,
        From::Nvfp4Amax | From::Mxfp8Stack => 1,
        _ => return Err(refused(label, format!("{}: not a stack of NVFP4 experts", o.name))),
    };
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
    let f32_at = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if o.from == From::Mxfp8Stack {
        let (vals, runs) = ((n * k) as u64, (n * k / 32) as u64);
        let (q, sc) = (part(&o.name, e as u64 * vals, vals)?, part(&format!("{}_scale", o.name), e as u64 * runs, runs)?);
        if let Some(i) = sc.iter().position(|&b| b == 255) {
            return Err(bad(format!("expert {e}: run {i}'s scale is not a number (E8M0 0xff)")));
        }
        return Ok(q.iter().enumerate().map(|(i, &b)| glyd_gpu::fp8::e4m3(b) * crate::formats::e8m0(sc[i / 32])).collect());
    }
    let (codes, runs) = ((n * k / 2) as u64, (n * k / 16) as u64);
    if o.from == From::Nvfp4Amax {
        let (c, sc) = (part(&o.name, e as u64 * codes, codes)?, part(&format!("{}_scale", o.name), e as u64 * runs, runs)?);
        let (amax, den) = (f32_at(&part(&format!("{}_amax", o.name), e as u64 * 4, 4)?), f32_at(&part(&format!("{}_outer_scale_denominator", o.name), 0, 4)?));
        if !amax.is_finite() || amax < 0.0 || !den.is_finite() || den <= 0.0 {
            return Err(bad(format!("expert {e}: an amax of {amax} over a denominator of {den}")));
        }
        // (the scales' scale is amax / denominator in f32, as the release's readers take it)
        return modelopt_nvfp4(&c, &sc, amax / den, n, k).map_err(|w| bad(format!("expert {e}: {w}")));
    }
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

/// A checkpoint's tensors by its files' headers, a bitsandbytes 4-bit matrix's codes at its matrix's rows (`bnb_shapes`: its quant_state read).
fn tensors_of(ck: &Checkpoint) -> Tensors {
    let mut t: Tensors = ck.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), (t.dtype.clone(), t.shape.clone())))).collect();
    for (name, shape) in bnb_shapes(t.keys().map(String::as_str), &|n| ck.read(n).ok()) {
        if let Some(e) = t.get_mut(&name) {
            e.1 = shape;
        }
    }
    t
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

/// What the bytes of the tensor `o`, stored as `dtype`, are written as (`copied`), a convolution stored with its channels last turned.
fn laid(o: &Out, dtype: &str, bytes: Vec<u8>) -> (&'static str, Vec<u8>) {
    let (d, b) = copied(dtype, o.shape.len(), bytes);
    match &o.from {
        From::Turned(stored) => (d, turned(&b, stored, 2)),
        _ => (d, b),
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
        && !crate::records::is_one(name)
        && size <= 64 << 20
}

/// A checkpoint in `dir` whose config names one of this module's stored forms: its config, its scheme, its tensors and the directory's tensors.
struct Read {
    config: J,
    text: String,
    scheme: Scheme,
    ck: Checkpoint,
    outs: Vec<Out>,
    layout: Option<MlxLayout>,
}

fn read_dir(dir: &Path, label: &str) -> Done<Option<Read>> {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return Ok(None) };
    let Ok(config) = json::parse(&text) else { return Ok(None) };
    let hf = std::fs::read_to_string(dir.join("hf_quant_config.json")).ok().and_then(|t| json::parse(&t).ok());
    // (a directory this module made is a 16-bit checkpoint: its config has no quantization)
    let Some(scheme) = scheme_of(&config, hf.as_ref(), label)? else { return Ok(None) };
    let Ok(mut ck) = Checkpoint::open(dir) else { return Ok(None) };
    let (config, _, own, layout) = viewed(&scheme, &config, &tensors_of(&ck), label)?;
    if let Some(l) = &layout {
        l.remap(&mut ck).map_err(|e| refused(label, e))?;
    }
    Ok(outs_viewed(&scheme, &tensors_of(&ck), label, &own, layout.as_ref())?.map(|outs| Read { config, text, scheme, ck, outs, layout }))
}

/// Why the quantized checkpoint in `dir` (called `label`) is not decoded; None for one that is, and for a directory of another kind. Only headers are read.
pub fn refused_dir(dir: &Path, label: &str) -> Option<Refusal> {
    read_dir(dir, label).err()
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

/// A checkpoint's weight files as they are: each one's name, bytes and time of its last change.
fn stamp_of(ck: &Checkpoint) -> String {
    let one = |f: &glyd_gpu::safetensors::File| {
        let m = std::fs::metadata(&f.path).ok();
        let secs = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        format!("{}:{}:{secs}", f.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()), m.map_or(0, |m| m.len()))
    };
    ck.files.iter().map(one).collect::<Vec<_>>().join(",")
}

/// The 16-bit Hugging Face directory of the quantized checkpoint in `dir` (called `label`), made under `root` where it is not there, or None where the
/// checkpoint is not one of this module's stored forms: its config without the quantization, its small files, and model.safetensors with every matrix
/// decoded. A form not decoded is refused before anything is written.
pub fn materialize(dir: &Path, label: &str, root: &Path, log: &dyn Fn(&str)) -> Done<Option<PathBuf>> {
    let Some(r) = read_dir(dir, label)? else { return Ok(None) };
    let types = held(&r.scheme, &r.outs);
    log(&said(label, &r.scheme, &types, table_of(&r.outs).total_bytes()));
    if let Some(t) = towers_said(label, r.layout.as_ref()) {
        log(&t);
    }
    let stamp = stamp_of(&r.ck);
    let mut h = Sha256::new();
    h.update(VERSION.as_bytes());
    h.update(r.text.as_bytes());
    h.update(stamp.as_bytes());
    // (a copy whose offset norms an earlier release wrote in fp32 is made again; every other copy stays)
    if r.outs.iter().any(|o| o.from == From::LessOne) {
        h.update(b"offset norms in bf16");
    }
    // (and a symmetric GPTQ copy, whose zero points an earlier release may have read one step off)
    if r.scheme.method == (Method::Gptq { v2: false, sym: true }) {
        h.update(b"symmetric zero points");
    }
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let out = root.join(made_name(label, dir, &key));
    let source = json::to_python(
        &J::Object(vec![
            ("model".into(), J::String(label.to_string())),
            ("method".into(), J::String(r.scheme.name())),
            ("quantized".into(), J::String(types)),
            ("files".into(), J::String(stamp)),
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
    crate::store::clear_unfinished(parent);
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

/// The bytes a value of an MLX scale stored as `dtype` takes, of the types the Metal kernels read.
fn scale_width(dtype: &str) -> Option<u64> {
    match dtype {
        "BF16" | "F16" => Some(2),
        "F32" => Some(4),
        _ => None,
    }
}

/// Whether the Metal kernels multiply by the matrix `o` as its file stores it (`Affine::is_valid`'s layout: whole words of one group every 32 codes, its
/// scales and biases of one float type), of a checkpoint whose tensors are `t`: its bits, its group and its scales' type.
fn as_stored(o: &Out, t: &Tensors) -> Option<(u32, usize, String)> {
    let From::Mlx { bits, group } = o.from else { return None };
    let x = o.name.strip_suffix(".weight").unwrap_or(&o.name);
    let dtype = |s: &str| t.get(&format!("{x}.{s}")).map(|(d, _)| d.clone());
    let d = dtype("scales").filter(|d| scale_width(d).is_some() && dtype("biases").as_ref() == Some(d))?;
    let k = *o.shape.get(1)? as usize;
    (MLX_BITS.contains(&bits) && group > 0 && group % 32 == 0 && k % group == 0).then_some((bits, group, d))
}

/// The bytes the matrices of `outs` that a run of the described model `d` holds take on the GPU as their files store them (`as_stored`; another matrix as
/// the 16-bit copy has it): the embedding, the head where it is its own and every block's, and of a vision tower that is read the
/// part a plan counts beside the text's weights (`sizes::classify`: a projector under a name of its own; the rest is a picture's, `plan::metal_shape`).
fn held_as_stored(outs: &[Out], t: &Tensors, d: &crate::runtime::describe::Described) -> u64 {
    let layers = d.desc.blocks.len();
    let eyes = d.vision.iter().flat_map(|v| v.own.iter().chain(v.blocks.iter().flatten())).flat_map(|(_, s)| s.names());
    let beside = eyes.filter(|n| crate::sizes::classify(n, layers) != crate::sizes::Part::Vision);
    let read: std::collections::BTreeSet<String> =
        d.blocks.iter().flatten().flat_map(|(_, s)| s.names()).chain([d.embed.clone()]).chain(d.head.clone()).chain(beside).collect();
    outs.iter()
        .filter(|o| o.shape.len() >= 2 && read.contains(&o.name))
        .map(|o| match as_stored(o, t) {
            Some((bits, group, dtype)) => o.shape[0] * (o.shape[1] / 8 * bits as u64 + 2 * (o.shape[1] / group as u64) * scale_width(&dtype).unwrap_or(4)),
            None => 2 * o.shape.iter().product::<u64>(),
        })
        .sum()
}

/// A checkpoint in MLX's affine layout read as its files store it, for a backend that multiplies by the codes themselves (the Metal backend's `AfMat`):
/// its tensors by the release's names, a matrix's codes, scales and biases (`affine`), or any tensor's values as the 16-bit copy would hold them (`tensor`).
pub struct Native {
    r: Read,
    at: BTreeMap<String, usize>,
    tensors: Tensors,
    label: String,
    failed: std::cell::RefCell<Option<String>>,
}

impl Native {
    /// The checkpoint in `dir` (called `label`); None where it is not in MLX's affine layout.
    pub fn read(dir: &Path, label: &str) -> Done<Option<Native>> {
        let Some(r) = read_dir(dir, label)?.filter(|r| r.scheme.method == Method::Mlx) else { return Ok(None) };
        let at = r.outs.iter().enumerate().map(|(i, o)| (o.name.clone(), i)).collect();
        let tensors = tensors_of(&r.ck);
        Ok(Some(Native { r, at, tensors, label: label.to_string(), failed: Default::default() }))
    }

    /// The checkpoint the directory `dir` stands for (`stand_in`), None where `dir` stands for none; refused where its files are gone or are no longer the
    /// ones the directory was made of.
    pub fn open(dir: &Path) -> Done<Option<Native>> {
        let Some(v) = native_record(dir) else { return Ok(None) };
        let get = |k: &str| v.get(k).and_then(J::as_str).map(str::to_string);
        let (Some(at), Some(label), Some(files)) = (get("dir"), get("model"), get("files")) else {
            return Err(Refusal::new(
                format!("{}: a planning directory: it names no checkpoint to load", dir.display()),
                "Name the model itself: glyd run MODEL",
            ));
        };
        let gone = |what: &str| Refusal::new(format!("{label}: its checkpoint in {at} {what}"), "Name the model again: glyd run MODEL");
        let from = crate::records::place(&at).ok_or_else(|| gone("is not a whole path on this computer"))?;
        let n = Native::read(&from, &label)?.ok_or_else(|| gone("is not there"))?;
        match stamp_of(&n.r.ck) == files {
            true => Ok(Some(n)),
            false => Err(gone("has changed since the model was named")),
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Its tensors' names, as its release names them.
    pub fn names(&self) -> std::collections::BTreeSet<String> {
        self.at.keys().cloned().collect()
    }

    /// The matrix `name` as the files store it; None where it is not one the kernels read so (`as_stored`).
    pub fn affine(&self, name: &str) -> crate::ffi::Result<Option<Affine>> {
        let Some(o) = self.at.get(name).map(|&i| &self.r.outs[i]) else { return Ok(None) };
        let Some((bits, group, dtype)) = as_stored(o, &self.tensors) else { return Ok(None) };
        let x = name.strip_suffix(".weight").unwrap_or(name);
        let read = |s: &str| self.r.ck.read(&format!("{x}.{s}")).map_err(|e| crate::ffi::Error(format!("{}: {x}.{s}: {e}", self.label)));
        let (codes, scales, biases) = (read("weight")?, read("scales")?, read("biases")?);
        let a = Affine { rows: o.shape[0] as usize, cols: o.shape[1] as usize, bits, group, dtype, codes, scales, biases };
        match a.is_valid() {
            true => Ok(Some(a)),
            false => crate::ffi::err(format!("{}: {name}: its codes, scales or biases are not its shape's", self.label)),
        }
    }

    /// Tensor `name`'s shape and values as the 16-bit copy would hold them (`write_safetensors`); None where there is none, or where it cannot be read, which
    /// `failure` says.
    pub fn tensor(&self, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        let o = &self.r.outs[*self.at.get(name)?];
        match self.values(o) {
            Ok(v) => Some((o.shape.iter().map(|&d| d as usize).collect(), v)),
            Err(e) => {
                self.failed.borrow_mut().get_or_insert(e.what);
                None
            }
        }
    }

    /// Why a tensor asked for could not be read, where one could not.
    pub fn failure(&self) -> Option<String> {
        self.failed.borrow().clone()
    }

    fn values(&self, o: &Out) -> Done<Vec<f32>> {
        let ck = &self.r.ck;
        if !matches!(o.from, From::Copy | From::LessOne | From::Turned(_)) {
            let v = decode(ck, &self.r.scheme, o, &self.label)?;
            return Ok(v.into_iter().map(|x| f32::from_bits((bf16_nearest(x) as u32) << 16)).collect());
        }
        let bytes = ck.read(&o.name).map_err(|e| Refusal::new(format!("{}: {}: {e}", self.label, o.name), ""))?;
        let stored = ck.get(&o.name).map_or_else(String::new, |(_, t)| t.dtype.clone());
        let v = match o.from {
            From::LessOne => floats(&stored, &bytes).map(|v| v.into_iter().map(|x| f32::from_bits((bf16_nearest(x - 1.0) as u32) << 16)).collect()),
            _ => {
                let (d, b) = laid(o, &stored, bytes);
                floats(d, &b)
            }
        };
        v.ok_or_else(|| refused(&self.label, format!("{}: values stored as {stored}", o.name)))
    }
}

/// The bytes the weights take as stored of the checkpoint the directory `dir` stands for (`stand_in`, `plan_dir`); None for another directory.
pub fn native_held(dir: &Path) -> Option<u64> {
    native_record(dir)?.get("held")?.as_u64()
}

/// The weight files of the checkpoint the directory `dir` stands for; none for another directory.
pub fn native_files(dir: &Path) -> Vec<PathBuf> {
    let v = native_record(dir);
    let at = v.as_ref().and_then(|v| v.get("dir")?.as_str()).and_then(crate::records::place);
    let (Some(at), Some(files)) = (at, v.as_ref().and_then(|v| v.get("files")?.as_str())) else {
        return Vec::new();
    };
    // (files of that folder, by their names)
    let name = |f: &&str| glyd_gpu::safetensors::shard_path(f).is_some();
    files.split(',').filter_map(|f| f.rsplitn(3, ':').nth(2)).filter(name).map(|f| at.join(f)).collect()
}

/// Whether this command's model runs on this computer's Apple GPU, whose kernels multiply by an MLX checkpoint's own codes: at the lossless level (none
/// other is asked), on this computer alone. `level`: MODEL's own (`:kestrel`).
fn on_metal(a: &Args, level: &str) -> bool {
    matches!(level, "" | ":penguin")
        && matches!(crate::plan::device_asked(a), Ok(None | Some(crate::plan::RunsOn::Metal)))
        && !["workers", "cluster", "machine", "level", "lossy"].iter().any(|f| a.has(f))
        && crate::runtime::metal::probe().is_some()
}

/// The description of the model whose made config is `made` (`config_made`) and whose tensors are `outs`, where the Metal backend runs it from the checkpoint's
/// own codes (`takes::runs_as_stored`).
fn metal_runs(made: &str, outs: &[Out]) -> Option<crate::runtime::describe::Described> {
    let c = crate::runtime::config::ModelConfig::parse(made).ok()?;
    crate::runtime::metal::runs(&c).ok()?;
    let names = outs.iter().map(|o| o.name.clone()).collect();
    crate::runtime::describe::describe_config_in(&c, Some(&names)).ok().filter(crate::runtime::metal::takes::runs_as_stored)
}

/// What a command says of an MLX checkpoint `label` it runs as stored: what it holds (`types`) and the bytes its weights take.
fn said_native(label: &str, types: &str, held: u64) -> String {
    format!(
        "glyd: {label} holds quantized weights: {types}. This Mac's GPU multiplies by its codes, scales and biases as its files store them: {} of weights, and no \
         16-bit copy is made; the model is as lossy as the checkpoint is, not the release's weights",
        crate::ui::gib(held)
    )
}

/// The tensors of the 16-bit copy `outs` describe, as `fit` reads them from a directory without weights.
fn table_of(outs: &[Out]) -> crate::sizes::Table {
    let row =
        |o: &Out| crate::sizes::Row { name: o.name.clone(), dtype: "BF16".to_string(), shape: o.shape.clone(), bytes: o.shape.iter().product::<u64>() * 2 };
    crate::sizes::Table { rows: outs.iter().map(row).collect() }
}

/// The directory that stands for the MLX checkpoint in `dir` (called `label`) on a Mac whose GPU reads its matrices as stored, made under `root` where it is
/// not there: its config without the quantization and its small files, as a 16-bit copy has them, and where the checkpoint is (`Native::open`) in place of a
/// copy of its weights. None where the checkpoint is in another form, or is of a model the Metal backend does not run.
pub(crate) fn stand_in(dir: &Path, label: &str, root: &Path, log: &dyn Fn(&str)) -> Done<Option<PathBuf>> {
    let Some(n) = Native::read(dir, label)? else { return Ok(None) };
    let made = config_made(&n.r.config);
    let Some(d) = metal_runs(&made, &n.r.outs) else { return Ok(None) };
    let (types, held, stamp) = (held(&n.r.scheme, &n.r.outs), held_as_stored(&n.r.outs, &n.tensors, &d), stamp_of(&n.r.ck));
    log(&said_native(label, &types, held));
    if let Some(t) = towers_said(label, n.r.layout.as_ref()) {
        log(&t);
    }
    let at = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let text = |fields: Vec<(&str, J)>| json::to_python(&J::Object(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect()), 2);
    let s = |v: &str| J::String(v.to_string());
    let native = text(vec![("model", s(label)), ("dir", s(&at.to_string_lossy())), ("files", s(&stamp)), ("held", J::Number(held.to_string()))]);
    let mut h = Sha256::new();
    for part in [VERSION, "as stored", &n.r.text, &native] {
        h.update(part.as_bytes());
    }
    let key: String = h.finalize().iter().take(6).map(|b| format!("{b:02x}")).collect();
    let out = root.join(made_name(label, dir, &key));
    if std::fs::read_to_string(out.join(NATIVE)).is_ok_and(|t| t == native) {
        crate::records::made_in(root);
        return Ok(Some(out));
    }
    let io = |e: std::io::Error| Refusal::new(format!("{}: {e}", out.display()), "");
    let parent = out.parent().unwrap_or(root);
    let tmp = parent.join(format!(".tmp-{}-{key}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(io)?;
    std::fs::write(tmp.join("config.json"), &made).map_err(io)?;
    for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
        let (name, meta) = (e.file_name().to_string_lossy().into_owned(), std::fs::metadata(e.path()));
        if meta.is_ok_and(|m| m.is_file() && kept(&name, m.len())) {
            std::fs::copy(e.path(), tmp.join(&name)).map_err(io)?;
        }
    }
    std::fs::write(tmp.join(SOURCE), text(vec![("model", s(label)), ("method", s(&n.r.scheme.name())), ("quantized", s(&types))])).map_err(io)?;
    table_of(&n.r.outs).write(&tmp.join(crate::sizes::GGUF_TENSORS));
    std::fs::write(tmp.join(NATIVE), &native).map_err(io)?;
    crate::records::made_in(root);
    let _ = std::fs::remove_dir_all(&out);
    if std::fs::rename(&tmp, &out).is_err() {
        // (another run made it first)
        let _ = std::fs::remove_dir_all(&tmp);
        if !out.join(NATIVE).exists() {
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
        if matches!(o.from, From::Nvfp4Stack { .. } | From::Nvfp4Amax | From::Mxfp8Stack) {
            for e in 0..o.shape[0] as usize {
                let bytes: Vec<u8> = decode_expert(&r.ck, o, e, label)?.iter().flat_map(|v| bf16_nearest(*v).to_le_bytes()).collect();
                w.write_all(&bytes).map_err(io)?;
            }
            continue;
        }
        let bytes = match (&o.from, r.ck.get(&o.name)) {
            (From::Copy | From::Turned(_), Some((_, t))) => laid(o, &t.dtype.clone(), get(&o.name)?).1,
            (From::LessOne, Some((_, t))) => {
                let v = floats(&t.dtype, &get(&o.name)?).ok_or_else(|| refused(label, format!("{}: a norm stored as {}", o.name, t.dtype)))?;
                v.iter().flat_map(|x| bf16_nearest(x - 1.0).to_le_bytes()).collect()
            }
            _ => decode(&r.ck, &r.scheme, o, label)?.iter().flat_map(|v| bf16_nearest(*v).to_le_bytes()).collect(),
        };
        w.write_all(&bytes).map_err(io)?;
    }
    w.flush().map_err(io)
}

/// A planning command's directory for a quantized checkpoint (what `fit`, `supports`, `preflight` and `costs` read of a model: its config.json, its
/// generation_config.json and its tensors by their headers), made under `root` where it is not there: the same refusals as a run's, and no weights, so
/// that nothing is read of the data. None where the checkpoint is not one of this module's stored forms. `native`: for this Mac's GPU, which holds an MLX
/// checkpoint's matrices as stored where it runs the model: the bytes they take are kept beside the table (`native_held`).
#[allow(clippy::too_many_arguments)]
pub fn plan_dir(
    config_text: &str,
    hf_quant: Option<&str>,
    generation: Option<&str>,
    tensors: &Tensors,
    label: &str,
    root: &Path,
    native: bool,
    log: &dyn Fn(&str),
) -> Done<Option<PathBuf>> {
    let Ok(config) = json::parse(config_text) else { return Ok(None) };
    let hf = hf_quant.and_then(|t| json::parse(t).ok());
    let Some(scheme) = scheme_of(&config, hf.as_ref(), label)? else { return Ok(None) };
    let (config, tensors, own, layout) = viewed(&scheme, &config, tensors, label)?;
    let Some(outs) = outs_viewed(&scheme, &tensors, label, &own, layout.as_ref())? else { return Ok(None) };
    let types = held(&scheme, &outs);
    let made = config_made(&config);
    let native = match native && scheme.method == Method::Mlx {
        true => metal_runs(&made, &outs).map(|d| held_as_stored(&outs, &tensors, &d)),
        false => None,
    };
    log(&native.map_or_else(|| said(label, &scheme, &types, table_of(&outs).total_bytes()), |b| said_native(label, &types, b)));
    if let Some(t) = towers_said(label, layout.as_ref()) {
        log(&t);
    }
    let source = json::to_python(&J::Object(vec![("model".into(), J::String(label.to_string())), ("quantized".into(), J::String(types))]), 2);
    let table = table_of(&outs);
    let mut h = Sha256::new();
    h.update(VERSION.as_bytes());
    h.update(made.as_bytes());
    h.update(generation.unwrap_or("").as_bytes());
    h.update(source.as_bytes());
    h.update(table.total_bytes().to_le_bytes());
    if let Some(b) = native {
        h.update(b"as stored");
        h.update(b.to_le_bytes());
    }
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
        if let Some(b) = native {
            std::fs::write(tmp.join(NATIVE), format!("{{\"held\": {b}}}\n")).map_err(io)?;
            crate::records::made_in(root);
        }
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
    resolve_in(model, log, plan, false, &|_, _| Ok(()), &crate::store::cache_root(), &Hub::from_env)
}

/// `resolve` for the arguments `a` of a command that runs or plans MODEL here: on a Mac whose GPU runs it (`on_metal`), an MLX checkpoint is read as its
/// files store it, and the directory stands for it (`stand_in`) in place of a 16-bit copy.
pub fn resolve_for(a: &Args, model: &str, log: &dyn Fn(&str), plan: bool) -> Done<Option<String>> {
    let native = on_metal(a, split_level(model).1);
    resolve_in(model, log, plan, native, &|_, _| Ok(()), &crate::store::cache_root(), &Hub::from_env)
}

/// Notes that the directory `made` is of the release `label` (its configs, its tensors by their headers, and its files where they are here), whose FP4 matrices
/// this run asks to hold as released, and says what comes of it (src/fp4_held.rs).
fn as_released(made: &Path, config: &str, hf_quant: Option<&str>, tensors: &Tensors, release: Option<Checkpoint>, label: &str, log: &dyn Fn(&str)) -> Done<()> {
    let Ok(config) = json::parse(config) else { return Ok(()) };
    let hf = hf_quant.and_then(|t| json::parse(t).ok());
    let Some(scheme) = scheme_of(&config, hf.as_ref(), label)? else { return Ok(()) };
    let Some(outs) = outs_with(&scheme, tensors, label, &Overrides::default())? else { return Ok(()) };
    if let Some(line) = crate::fp4_held::note(made, release, &|n| tensors.contains_key(n), &outs, &config, hf.as_ref()) {
        log(&line);
    }
    Ok(())
}

/// One of this module's stored forms on the Hub.
pub(crate) struct OnTheHub<S> {
    remote: hub::Remote<S>,
    config: String,
    hf_quant: Option<String>,
}

/// Whether the numbers of `remote`'s files are of types that a quantized checkpoint has: its codes are integers or bytes, and a repo the Hub counts none of is not one. (Where it counts
/// nothing its config.json says it.)
fn may_be_quantized<S>(remote: &hub::Remote<S>) -> bool {
    remote.dtypes.is_empty() || remote.dtypes.iter().any(|(d, n)| matches!(d.as_str(), "I32" | "U8" | "U32" | "I8" | "F8_E4M3") && *n > 0)
}

/// `repo` on the Hub, where its listing and its config.json say that it is one of these forms.
pub(crate) fn on_the_hub<S: hub::Answers>(hub: &Hub<S>, repo: &str) -> Done<Option<OnTheHub<S>>> {
    let Ok(remote) = hub.list(repo, "main") else { return Ok(None) };
    if !may_be_quantized(&remote) {
        return Ok(None);
    }
    let has = |f: &str| remote.files.iter().any(|e| e.path == f);
    if !has("config.json") || !remote.files.iter().any(|e| e.path.ends_with(".safetensors")) {
        return Ok(None);
    }
    let Ok(config) = hub.text(repo, &remote.commit, "config.json") else { return Ok(None) };
    let hf_quant = has("hf_quant_config.json").then(|| hub.text(repo, &remote.commit, "hf_quant_config.json").ok()).flatten();
    let Ok(parsed) = json::parse(&config) else { return Ok(None) };
    if scheme_of(&parsed, hf_quant.as_deref().and_then(|t| json::parse(t).ok()).as_ref(), repo)?.is_none() {
        return Ok(None);
    }
    Ok(Some(OnTheHub { remote, config, hf_quant }))
}

/// The directory that a plan of `it` is made from (`plan_dir`): its tensors by its files' headers, and nothing downloaded.
fn planned<S: hub::Answers>(hub: &Hub<S>, it: &OnTheHub<S>, repo: &str, native: bool, cache: &Path, log: &dyn Fn(&str)) -> Done<Option<PathBuf>> {
    let Ok(table) = crate::sizes::Table::from_hub(hub, &it.remote) else { return Ok(None) };
    let tensors: Tensors = table.rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
    let generation = it.remote.files.iter().any(|e| e.path == "generation_config.json");
    let generation = generation.then(|| hub.text(repo, &it.remote.commit, "generation_config.json").ok()).flatten();
    let dir = plan_dir(&it.config, it.hf_quant.as_deref(), generation.as_deref(), &tensors, repo, &cache.join("quantized-plan"), native, log)?;
    if let Some(made) = dir.as_ref().filter(|_| crate::fp4_held::asked()) {
        as_released(made, &it.config, it.hf_quant.as_deref(), &tensors, None, repo, log)?;
    }
    Ok(dir)
}

/// `resolve_for` with the engine's cache `cache` and the Hub `hub` (the environment's, or a test's), `native` said, and `check` asked of a repo's config.json
/// (its text, and the repo's name) before its checkpoint is downloaded.
fn resolve_in(
    model: &str,
    log: &dyn Fn(&str),
    plan: bool,
    native: bool,
    check: &dyn Fn(&str, &str) -> Done<()>,
    cache: &Path,
    hub: &dyn Fn() -> Hub,
) -> Done<Option<String>> {
    let (path, level) = split_level(model);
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
                native,
                log,
            )?
        } else {
            match native {
                true => stand_in(dir, label, &cache.join("quantized-native"), log)?,
                false => None,
            }
            .map_or_else(|| materialize(dir, label, &cache.join("quantized"), log), |d| Ok(Some(d)))?
        };
        if let Some(made) = made.as_ref().filter(|_| crate::fp4_held::asked()) {
            let (read, ck) = (|f: &str| std::fs::read_to_string(dir.join(f)).ok(), Checkpoint::open(dir));
            if let (Some(text), Ok(ck)) = (read("config.json"), ck) {
                as_released(made, &text, read("hf_quant_config.json").as_deref(), &tensors_of(&ck), Some(ck), label, log)?;
            }
        }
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
    // (at a look at what runs here, by what the Hub said within the day)
    if plan && hub::look::at_one() {
        let hub = Hub::for_a_look();
        let Some(it) = on_the_hub(&hub, path)? else { return Ok(None) };
        return Ok(planned(&hub, &it, path, native, cache, log)?.map(|d| format!("{}{level}", d.display())));
    }
    // not downloaded: the Hub's listing and the repo's config say whether it is one of these (a Hub that does not answer is the usual path's to report)
    let hub = hub();
    let Some(it) = on_the_hub(&hub, path)? else { return Ok(None) };
    if plan {
        return Ok(planned(&hub, &it, path, native, cache, log)?.map(|d| format!("{}{level}", d.display())));
    }
    let OnTheHub { remote, config: text, .. } = it;
    check(&text, path)?;
    // (the shards in folders a root index names, where it names any, that hold a tensor the description reads, as the download of a release takes
    // them (src/store.rs `folder_shards`): Cosmos3-Edge-FP8's text model in `transformer/`, which `wanted` alone, the files at the top, left out)
    let wanted = match hub.folder_index(&remote) {
        Ok(Some(index)) => hub::wanted_reading(&remote, &crate::store::folder_shards(&remote, &index, Some(&text)).unwrap_or_default()),
        _ => hub::wanted(&remote),
    };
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

/// `glyd pull REPO` of a quantized checkpoint (see `resolve`): the repo downloaded and decoded into its 16-bit directory, so that a run starts from it.
/// Some(the line that says what was made, as lossy as the checkpoint) where REPO is one, None for another model, which `pull` downloads as it does any;
/// Err: a refusal before anything is downloaded (a stored form the engine does not decode, or a model it does not run).
pub fn pull(repo: &str, log: &dyn Fn(&str)) -> Done<Option<String>> {
    pull_in(repo, log, &crate::store::cache_root(), &Hub::from_env)
}

/// `pull` with the engine's cache `cache` and the Hub `hub`.
fn pull_in(repo: &str, log: &dyn Fn(&str), cache: &Path, hub: &dyn Fn() -> Hub) -> Done<Option<String>> {
    // (the model the decoded directory is, held to what the engine runs before a byte of the weights comes down)
    let check = |text: &str, name: &str| -> Done<()> {
        let config = json::parse(text).map_err(|e| Refusal::new(format!("{name}: config.json: {e}"), ""))?;
        if let Some(line) = crate::cli::worth_fetching(repo, name, &*crate::cli::model_config_of(&config_made(&config), name)?)? {
            log(&format!("glyd: {line}"));
        }
        Ok(())
    };
    let native = on_metal(&Args { pos: Vec::new(), flags: Vec::new() }, split_level(repo).1);
    let Some(dir) = resolve_in(repo, log, false, native, &check, cache, hub)? else { return Ok(None) };
    let at = Path::new(split_level(&dir).0);
    if let Some(held) = native_held(at) {
        return Ok(Some(format!(
            "Pulled {repo}: its quantized weights ({}, {}), which glyd run and glyd serve read as stored on this Mac's GPU: as lossy as the checkpoint",
            of(&at.to_string_lossy()).unwrap_or_default(),
            crate::ui::gib(held)
        )));
    }
    Ok(Some(format!(
        "Pulled {repo}: its quantized weights ({}) decoded into {} ({:.1} GB of bf16 weights), which glyd run and glyd serve read: as lossy as the checkpoint",
        of(&at.to_string_lossy()).unwrap_or_default(),
        crate::os::tilde(at),
        std::fs::metadata(at.join("model.safetensors")).map_or(0.0, |m| m.len() as f64 / 1e9)
    )))
}

/// `glyd-engine run|serve|prepare|verify|fit|supports|preflight|costs MODEL` with MODEL a quantized checkpoint (see `resolve`): MODEL replaced by its
/// 16-bit directory (a planning command's has the config and the tensors' table alone), and `--draft DIR` too where the draft model's folder holds one. Some(exit status) where it
/// is refused, the reason said.
pub fn resolve_args(a: &mut Args) -> Option<i32> {
    let plan = match a.pos.first().map(String::as_str) {
        Some("run" | "serve" | "prepare" | "verify") => false,
        Some("fit" | "supports" | "preflight" | "costs") => true,
        _ => return None,
    };
    resolve_model(a, plan).or_else(|| resolve_draft(a, plan))
}

/// `resolve_args` of the draft model's folder.
fn resolve_draft(a: &mut Args, plan: bool) -> Option<i32> {
    let named = a.flag("draft").filter(|d| Path::new(d).is_dir())?.to_string();
    if let Err(e) = crate::runtime::drafter::mask_in_the_model(Path::new(&named)) {
        let r = Refusal::unsupported(e.msg, "Run without it: --no-draft");
        Ui::new().refuse(&r);
        return Some(r.code);
    }
    match resolve(&named, &|s: &str| eprintln!("{s}"), plan) {
        Ok(Some(dir)) => {
            crate::plan::note_folder(&dir, &named);
            a.flags.iter_mut().filter(|(k, _)| k == "draft").for_each(|(_, v)| *v = Some(dir.clone()));
            None
        }
        Ok(None) => None,
        Err(r) => {
            Ui::new().refuse(&r);
            Some(r.code)
        }
    }
}

/// `resolve_args` of MODEL.
fn resolve_model(a: &mut Args, plan: bool) -> Option<i32> {
    let model = a.pos.get(1)?.clone();
    // (`run`, `serve` and `fit`: the commands that load on a Mac's GPU, or plan for it)
    let on_gpu = matches!(a.pos[0].as_str(), "run" | "serve" | "fit");
    let log = |s: &str| eprintln!("{s}");
    match if on_gpu { resolve_for(a, &model, &log, plan) } else { resolve(&model, &log, plan) } {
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

/// Whether a release's tensor is none of its text model's (`model.language_model.`, `lm_head`).
#[cfg(feature = "dev")]
fn beside_text(name: &str) -> bool {
    !name.starts_with("model.language_model.") && !name.starts_with("lm_head.")
}

/// The release in `dir` as mlx-vlm converts it, in `out`: its names (`mlx_layout`), its convolutions' channels last, the norms of `MLX_ONE_PLUS` with their one, and
/// the text model's products at 4 bits in groups of 64, each scale a power of two, so that a code's value is one of 16 bits. The tower's tensors `keep` takes
/// alone. False where the release does not name its text model `model.language_model`: mlx-vlm's names of it are not known here.
/// What the checks of an MLX checkpoint's images run on (`logitsmodel CASE DIR --servable --mlx OUT`): no release is converted by it.
#[cfg(feature = "dev")]
pub(crate) fn mlx_form(dir: &Path, out: &Path, keep: &dyn Fn(&str) -> bool) -> crate::ffi::Result<bool> {
    use crate::ffi::Error;
    let io = |e: std::io::Error| Error(format!("{}: {e}", dir.display()));
    let ck = Checkpoint::open(dir).map_err(io)?;
    if !ck.names().any(|n| n.starts_with("model.language_model.layers.")) {
        return Ok(false);
    }
    let mut c: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(io)?).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    let text = c["text_config"]["model_type"].as_str().or(c["model_type"].as_str()).unwrap_or("").to_string();
    let mut files: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
    for n in ck.names() {
        let Some((_, t)) = ck.get(n) else { continue };
        let bytes = ck.read(n).map_err(io)?;
        let other = || Error(format!("{n}: stored as {}, where the form holds floats", t.dtype));
        let dtype = ["BF16", "F32", "F16"].into_iter().find(|d| *d == t.dtype).ok_or_else(other)?;
        if beside_text(n) {
            if !keep(n) {
                continue;
            }
            let from = n.find("vit_merger.").map_or_else(|| n.strip_prefix("model.").unwrap_or(n), |at| &n[at..]);
            let (shape, size) = (&t.shape, if dtype == "F32" { 4 } else { 2 });
            let last = shape.len() >= 4;
            let (mut stored, mut b) = (shape.clone(), bytes);
            if last {
                let (outputs, inputs) = (shape[0] as usize, shape[1] as usize);
                let cells = b.len() / size / outputs / inputs;
                let at = |o: usize, x: usize, i: usize| ((o * inputs + i) * cells + x) * size;
                b = (0..outputs * cells * inputs).flat_map(|k| b[at(k / inputs / cells, k / inputs % cells, k % inputs)..][..size].to_vec()).collect();
                stored = [&shape[..1], &shape[2..], &shape[1..2]].concat();
            }
            files.push((from.to_string(), dtype, stored, b));
            continue;
        }
        let to = n.strip_prefix("model.language_model.").map_or_else(|| format!("language_model.{n}"), |r| format!("language_model.model.{r}"));
        let v = floats(dtype, &bytes).ok_or_else(other)?;
        let one = MLX_ONE_PLUS.contains(&text.as_str()) && MLX_ONE_PLUS_NORMS.iter().any(|s| n.ends_with(s));
        match &t.shape[..] {
            [rows, cols] if n.ends_with("_proj.weight") && cols % 64 == 0 => {
                let (rows, cols) = (*rows as usize, *cols as usize);
                let (mut codes, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
                for g in v.chunks(64) {
                    let most = g.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
                    let s = (most / 7.0).log2().ceil().exp2();
                    scales.extend(bf16_nearest(s).to_le_bytes());
                    biases.extend(bf16_nearest(-8.0 * s).to_le_bytes());
                    codes.extend(g.chunks(2).map(|p| {
                        let q = |x: f32| ((x / s).round() + 8.0).clamp(0.0, 15.0) as u8;
                        q(p[0]) | q(p[1]) << 4
                    }));
                }
                let x = to.trim_end_matches(".weight");
                let (rows, groups) = (rows as u64, cols as u64 / 64);
                files.push((format!("{x}.scales"), "BF16", vec![rows, groups], scales));
                files.push((format!("{x}.biases"), "BF16", vec![rows, groups], biases));
                files.push((to, "U32", vec![rows, cols as u64 / 8], codes));
            }
            [c, 1, k] if n.ends_with("conv1d.weight") => files.push((to, dtype, vec![*c, *k, 1], bytes)),
            shape if one => files.push((to, "F32", shape.to_vec(), v.iter().flat_map(|x| (x + 1.0).to_le_bytes()).collect())),
            shape => files.push((to, dtype, shape.to_vec(), bytes)),
        }
    }
    std::fs::create_dir_all(out).map_err(io)?;
    let list: Vec<_> = files.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join("model.safetensors"), &[("format", "mlx".to_string())], &list)?;
    c["quantization"] = serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
    c["quantization_config"] = c["quantization"].clone();
    std::fs::write(out.join("config.json"), c.to_string()).map_err(io)?;
    for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if kept(&name, 0) {
            std::fs::copy(e.path(), out.join(&name)).map_err(io)?;
        }
    }
    Ok(true)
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
                    sym: false,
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

    /// A symmetric scheme's zero point is 2^(bits-1): stored one less by the first format, and as it is by tools whose config names no format. Both are
    /// read as that point; without `sym` the first format's rule alone holds.
    #[test]
    fn a_symmetric_gptq_reads_both_ways_its_zero_point_is_stored() {
        for bits in [2u32, 4, 8] {
            let (half, max, n) = (1u32 << (bits - 1), 1u32 << bits, (32 / bits) as usize);
            let codes: Vec<u32> = (0..n as u32).map(|i| i * 3 % max).collect();
            let qweight = vec![pack_words(&codes, bits)[0]; n];
            let read = |stored: u32, sym: bool| {
                let qzeros = pack_words(&vec![stored; n], bits);
                gptq(&Gptq {
                    qweight: &qweight,
                    qzeros: &qzeros,
                    scales: &vec![0.5; n],
                    g_idx: None,
                    bits,
                    k: n,
                    n,
                    groups: 1,
                    group_size: n,
                    zero_offset: 1,
                    sym,
                })
                .unwrap()
            };
            let want: Vec<f32> = (0..n).flat_map(|_| codes.iter().map(|&q| (q as f32 - half as f32) * 0.5)).collect();
            assert_eq!(read(half - 1, true), want, "{bits} bits, the first format's");
            assert_eq!(read(half, true), want, "{bits} bits, the point itself");
            assert_ne!(read(half, false), want, "{bits} bits, not said to be symmetric");
        }
        let c = json::parse(r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true}}"#).unwrap();
        assert_eq!(scheme_of(&c, None, "m").unwrap_or_else(|r| panic!("{}", r.what)).unwrap().method, Method::Gptq { v2: false, sym: true });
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
    /// and FP8 (its config's, or its hf_quant_config.json's, the older form's `quantization` block or ModelOpt 0.44's flat one); refused by name the
    /// variants not decoded; None for another method (a block's FP8, MXFP4), and for ModelOpt's FP8 a channel.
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
            Some(Scheme { method: Method::Gptq { v2: false, sym: false }, bits: 4, group_size: 128 })
        );
        assert_eq!(
            ok(r#"{"quant_method": "gptq", "bits": 8, "group_size": -1, "checkpoint_format": "gptq_v2"}"#),
            Some(Scheme { method: Method::Gptq { v2: true, sym: false }, bits: 8, group_size: 0 })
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
        // (quantized activations are the serving engine's arithmetic: the weights are decoded, the activations run in bf16)
        assert_eq!(
            ok(&ct(int4, "").replace(r#""input_activations": null"#, r#""input_activations": {"num_bits": 8}"#)),
            Some(Scheme { method: Method::Packed, bits: 4, group_size: 0 })
        );
        let mxfp4 = ok(&ct(r#"{"num_bits": 4, "type": "float", "group_size": 32}"#, "").replace("pack-quantized", "mxfp4-pack-quantized")).unwrap();
        assert_eq!((mxfp4.method, mxfp4.name()), (Method::Ct { forms: CT_MXFP4 }, "compressed-tensors MXFP4".to_string()));
        assert_eq!(ok(r#"{"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}"#).unwrap().method, Method::Nvfp4);
        // (#990: ModelOpt's FP8, a scale a tensor, decoded; its other FP8 algorithms the other readers')
        assert_eq!(
            ok(r#"{"quant_method": "modelopt", "quant_algo": "FP8"}"#).map(|s| (s.method, s.name())),
            Some((Method::ModelOptFp8, "ModelOpt FP8".into()))
        );
        assert_eq!(ok(r#"{"quant_method": "modelopt", "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}"#), None);
        // (a release that names each module's own: NVFP4 and MXFP8 are read; a mix with another form, or one that names none, is not this module's)
        let mixed =
            |of: &str| ok(&format!(r#"{{"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {{{of}}}}}"#)).map(|s| s.method);
        let (a, b, c) = (r#""a": {"quant_algo": "W4A16_NVFP4"}"#, r#""b": {"quant_algo": "MXFP8"}"#, r#""c": {"quant_algo": "FP8"}"#);
        assert_eq!(mixed(&format!("{a}, {b}")), Some(Method::Nvfp4));
        assert_eq!([mixed(&format!("{a}, {c}")), mixed(b), mixed("")], [None, None, None]);
        assert_eq!(ok(r#"{"quant_method": "fp8", "weight_block_size": [128, 128]}"#), None);
        let legacy = json::parse(r#"{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}}"#).unwrap();
        let plain = json::parse(r#"{"model_type": "llama"}"#).unwrap();
        assert_eq!(scheme_of(&plain, Some(&legacy), "m").unwrap().map(|s| s.method), Some(Method::Nvfp4));
        assert_eq!(scheme_of(&plain, None, "m").unwrap(), None);
        // (ModelOpt 0.44's hf_quant_config.json: the block at its top, beside the config.json of the bf16 release; another producer's is not read)
        let flat =
            json::parse(r#"{"producer": {"name": "modelopt", "version": "0.44.0"}, "quant_method": "modelopt", "quant_algo": "FP8", "quant_type": "FP8_FP8"}"#)
                .unwrap();
        assert_eq!(scheme_of(&plain, Some(&flat), "m").unwrap().map(|s| s.method), Some(Method::ModelOptFp8));
        let other = json::parse(r#"{"producer": {"name": "other"}, "quant_method": "modelopt", "quant_algo": "FP8"}"#).unwrap();
        assert_eq!(scheme_of(&plain, Some(&other), "m").unwrap(), None);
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
        let g = Scheme { method: Method::Gptq { v2: false, sym: false }, bits: 4, group_size: 128 };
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
        assert!(lossy_words(&q, kind, false).contains("as lossy as the checkpoint, not the release's weights"));
        assert_eq!(materialize(&src, "src", &root.join("cache"), &log).unwrap().unwrap(), made);
        assert!(lossy_source(&src.to_string_lossy()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A release that names each module's own algorithm (`MIXED_PRECISION`): its NVFP4 matrices and its MXFP8 ones (a scale, a power of two, a run of 32 of a row) are both made bf16 ones, the
    /// activations' scale not kept; MXFP8 values whose scales are of another run are refused.
    #[test]
    fn a_release_of_nvfp4_and_mxfp8_matrices_is_made_bf16() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-mixed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let (n, k) = (4usize, 64usize);
        let mut r = Rng(5);
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next(256) as u8).collect();
        let runs: Vec<u8> = (0..n * k / 16).map(|i| [0x38u8, 0x40, 0x30, 0x3c][i % 4]).collect();
        // (every finite value of the eight bits, and scales of 1/8 to 4)
        let values: Vec<u8> = (0..n * k).map(|i| (i % 0x7F) as u8 | ((i / 0x7F % 2) as u8) << 7).collect();
        let powers: Vec<u8> = (0..n * k / 32).map(|i| 124 + (i % 6) as u8).collect();
        write_st(
            &src.join("model.safetensors"),
            &[
                ("m.a.input_scale", "F32", vec![], 1f32.to_le_bytes().to_vec()),
                ("m.a.weight", "U8", vec![n as u64, (k / 2) as u64], codes.clone()),
                ("m.a.weight_scale", "F8_E4M3", vec![n as u64, (k / 16) as u64], runs.clone()),
                ("m.a.weight_scale_2", "F32", vec![1], 0.25f32.to_le_bytes().to_vec()),
                ("m.b.weight", "F8_E4M3", vec![n as u64, k as u64], values.clone()),
                ("m.b.weight_scale_inv", "U8", vec![n as u64, (k / 32) as u64], powers.clone()),
                ("m.norm.weight", "BF16", vec![n as u64], vec![0x80, 0x3f].repeat(n)),
            ],
        );
        let config = r#"{"model_type": "muse_glimmer", "dtype": "bfloat16", "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"m.a": {"quant_algo": "W4A16_NVFP4", "group_size": 16}, "m.b": {"quant_algo": "MXFP8", "group_size": 32}}}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        let made = materialize(&src, "src", &root.join("cache"), &|_| {}).unwrap().unwrap();
        let ck = Checkpoint::open(&made).unwrap();
        assert_eq!(ck.names().collect::<Vec<&str>>(), ["m.a.weight", "m.b.weight", "m.norm.weight"]);
        let read = |name: &str| -> Vec<u16> { ck.read(name).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
        let a = modelopt_nvfp4(&codes, &runs, 0.25, n, k).unwrap();
        assert_eq!(read("m.a.weight"), a.iter().map(|v| bf16_nearest(*v)).collect::<Vec<_>>());
        let b = values.iter().enumerate().map(|(i, &v)| glyd_gpu::fp8::e4m3(v) * 2f32.powi(powers[i / 32] as i32 - 127));
        assert_eq!(read("m.b.weight"), b.map(bf16_nearest).collect::<Vec<_>>());
        let s = Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 };
        let mut t: Tensors = BTreeMap::new();
        t.insert("b.weight".into(), ("F8_E4M3".into(), vec![4, 64]));
        t.insert("b.weight_scale_inv".into(), ("U8".into(), vec![4, 4]));
        assert!(outs(&s, &t, "m").unwrap_err().what.contains("where a scale is a run of 32 of a row"));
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

    /// Inkling 2 Mini's two stored forms of a layer's experts in one checkpoint, against stacks worked by hand. NVFP4 whose scales' scale is an
    /// expert's amax over the stack's denominator: expert 0's bytes 0x22 (code 2, 1.0, in both halves) with run scales of 1 (E4M3 0x38) and an amax of
    /// 6 over 3 are 2.0; expert 1's bytes 0xF1 (the even column's code 1, 0.5; the odd one's 15, -6) with run scales of 2 (0x40) and an amax of 1.5
    /// over 3 are 0.5 and -6. MXFP8: E4M3 1.0 (0x38) with a run's scale of 2^2 (E8M0 129) is 4; -0.5 (0xB0) with 2^-1 (126) is -0.25. Each stack is
    /// made a bf16 stack of the release's shape, its scales, amax and denominator not kept.
    #[test]
    fn inkling2_minis_stacked_nvfp4_and_mxfp8_are_the_hand_computed_stacks() {
        let root = std::env::temp_dir().join(format!("glyd-inkling-stacks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (nv, mx) = ("m.layers.0.mlp.experts.w13_weight", "m.layers.1.mlp.experts.w2_weight");
        write_st(
            &src.join("model.safetensors"),
            &[
                (nv, "U8", vec![2, 2, 16], [vec![0x22; 32], vec![0xF1; 32]].concat()),
                (&format!("{nv}_amax"), "F32", vec![2], le(&[6.0, 1.5])),
                (&format!("{nv}_outer_scale_denominator"), "F32", vec![1], le(&[3.0])),
                (&format!("{nv}_scale"), "F8_E4M3", vec![2, 2, 2], [vec![0x38; 4], vec![0x40; 4]].concat()),
                (mx, "F8_E4M3", vec![2, 2, 32], [vec![0x38; 64], vec![0xB0; 64]].concat()),
                (&format!("{mx}_scale"), "U8", vec![2, 2, 1], vec![129, 129, 126, 126]),
                ("m.norm.weight", "BF16", vec![2], vec![0x80, 0x3f, 0x80, 0x3f]),
            ],
        );
        std::fs::write(
            src.join("config.json"),
            r#"{"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}"#,
        )
        .unwrap();
        let made = materialize(&src, "src", &root.join("cache"), &|_| {}).unwrap().unwrap();
        let ck = Checkpoint::open(&made).unwrap();
        assert_eq!(ck.names().collect::<Vec<_>>(), [nv, mx, "m.norm.weight"]);
        let got =
            |n: &str| -> Vec<f32> { ck.read(n).unwrap().chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
        assert_eq!(ck.get(nv).unwrap().1.shape, vec![2, 2, 32]);
        let expert1: Vec<f32> = (0..64).map(|i| if i % 2 == 0 { 0.5 } else { -6.0 }).collect();
        assert_eq!(got(nv), [vec![2.0; 64], expert1].concat());
        assert_eq!(got(mx), [vec![4.0; 64], vec![-0.25; 64]].concat());
        assert_eq!(of(&made.to_string_lossy()).as_deref(), Some("ModelOpt NVFP4 (2 matrices)"));
        // (a stack's amax of another count than its experts: refused)
        let s = Scheme { method: Method::Nvfp4, bits: 4, group_size: 16 };
        let mut t: Tensors = BTreeMap::new();
        t.insert("x".into(), ("U8".into(), vec![2, 2, 16]));
        t.insert("x_scale".into(), ("F8_E4M3".into(), vec![2, 2, 2]));
        t.insert("x_amax".into(), ("F32".into(), vec![3]));
        t.insert("x_outer_scale_denominator".into(), ("F32".into(), vec![1]));
        assert!(outs(&s, &t, "m").unwrap_err().what.contains("not one stack's"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Inkling 2 Mini's release (its recorded header, tests/fixtures/headers: `thinkingmachines/Inkling-2-Mini`, 2026-11-17): ModelOpt's NVFP4 by its
    /// config; its experts in two stored forms, NVFP4 stacks with an amax an expert on layers 0 to 19 and MXFP8 stacks on 20 to 23, each made a bf16
    /// stack (`w13_weight` [128, 2304, 2304], `w2_weight` [128, 2304, 1152]); the directory made describes as the family's description reads it, every
    /// tensor it holds read or left by name.
    #[test]
    fn inkling2_minis_release_decodes_to_bf16_stacks() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Inkling-2-Mini.json");
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let t: Tensors = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let c = json::parse(h["config"].as_str().unwrap()).unwrap();
        let s = scheme_of(&c, None, "m").unwrap().unwrap();
        assert_eq!(s.method, Method::Nvfp4);
        let o = outs(&s, &t, "m").unwrap().unwrap();
        let stacks: Vec<&Out> = o.iter().filter(|x| x.from != From::Copy).collect();
        let (nv, mx) = (stacks.iter().filter(|x| x.from == From::Nvfp4Amax).count(), stacks.iter().filter(|x| x.from == From::Mxfp8Stack).count());
        assert_eq!((nv, mx), (40, 8));
        for x in &stacks {
            let want: &[u64] = if x.name.ends_with("w13_weight") { &[128, 2304, 2304] } else { &[128, 2304, 1152] };
            assert_eq!(x.shape, want, "{}", x.name);
        }
        let (made, t16) = decoded(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap(), &t).unwrap();
        let have: std::collections::BTreeSet<String> = t16.into_keys().collect();
        let d = crate::runtime::describe::describe_held(&made, &have).unwrap_or_else(|e| panic!("{}", e.msg));
        d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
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
    /// matrix's, codes of three dimensions that are no stack of switch layers, a module the block leaves in 16 bits stored in codes, and stray scales.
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
                x.insert("model.layers.0.mlp.experts.up_proj.weight".into(), ("U32".into(), vec![8, 512, 96]));
                x.insert("model.layers.0.mlp.experts.up_proj.scales".into(), ("BF16".into(), vec![8, 512, 12]));
                x.insert("model.layers.0.mlp.experts.up_proj.biases".into(), ("BF16".into(), vec![8, 512, 12]));
            },
            &own,
            "not one matrix's (a stack of experts is read as mlx-lm's switch layers name it)",
        );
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
        assert!(q.contains("MLX affine INT4") && lossy_words(&q, kind, false).contains("as lossy as the checkpoint, not the release's weights"));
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
        let dir = plan_dir(h["config"].as_str().unwrap(), None, None, &t, "mlx-community/MiniCPM5-2B-mlx-4Bit", &root, false, &|x: &str| {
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

    /// A 4-bit MLX checkpoint of a model with a kind of layer that no check has run from its own codes is unpacked first, on a Mac's GPU too, and planned at
    /// the bytes of its 16-bit weights, not of its file (two recorded headers, one with its embedding, head and states' matrices left in 16 bits): the plan's
    /// weights are those of the matrices it reads, more than they take as stored by what the coded ones save there (a third of their 16-bit bytes at the
    /// least, as 8-bit codes with their scales save 15 of 32), and the line that says so gives the 16-bit file's bytes.
    #[test]
    fn a_4_bit_file_that_is_unpacked_first_is_planned_at_its_16_bit_bytes() {
        let root = std::env::temp_dir().join(format!("glyd-mlx-unpacked-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (name, header) in [
            ("MiniCPM-V-4.7-1B-4bit", include_str!("../tests/fixtures/headers/MiniCPM-V-4.7-1B-4bit.json")),
            ("LFM3-1.7B-OptiQ-4bit", include_str!("../tests/fixtures/headers/LFM3-1.7B-OptiQ-4bit.json")),
        ] {
            let h: serde_json::Value = serde_json::from_str(header).unwrap();
            let config = h["config"].as_str().unwrap();
            let t: Tensors =
                crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
            let said = std::cell::RefCell::new(String::new());
            let dir = plan_dir(config, None, None, &t, name, &root, true, &|x: &str| said.borrow_mut().push_str(x)).unwrap().unwrap();
            assert_eq!(native_held(&dir), None, "{name}: no check has run it from its own codes");
            let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
            let d = crate::runtime::describe::describe_config(&c).unwrap();
            let sh = crate::plan::shape_of(&dir.to_string_lossy(), &c).unwrap();
            let on = crate::plan::metal_shape(&sh, &c, Some(&dir));
            let (weights, _) = crate::plan::cpu_bytes(&on, 1024);
            let c = json::parse(config).unwrap();
            let s = scheme_of(&c, None, name).unwrap().unwrap();
            let (_, tensors, own, layout) = viewed(&s, &c, &t, name).unwrap();
            let outs = outs_viewed(&s, &tensors, name, &own, layout.as_ref()).unwrap().unwrap();
            // (its vision tower is planned beside its weights, with a picture's room: `metal_shape`; its projector, of a name of its own, among them)
            let of_eyes = |n: &String| crate::sizes::classify(n, d.desc.blocks.len()) == crate::sizes::Part::Vision;
            let (tower, read): (std::collections::BTreeSet<String>, std::collections::BTreeSet<String>) = d.names().into_iter().partition(of_eyes);
            let table = table_of(&outs);
            let eyes: u64 = table.rows.iter().filter(|r| tower.contains(&r.name)).map(|r| r.bytes).sum();
            assert_eq!(eyes > 0, name.starts_with("MiniCPM-V"), "{name}: {eyes} bytes of a tower");
            assert!(on.own.unwrap() >= crate::plan::METAL_OWN + eyes, "{name}: {:?} planned beside its weights, {eyes} of its tower", on.own);
            let unpacked: u64 = table.rows.iter().filter(|r| read.contains(&r.name)).map(|r| r.bytes).sum();
            let stored = held_as_stored(&outs, &tensors, &d);
            let coded: u64 =
                outs.iter().filter(|o| read.contains(&o.name) && as_stored(o, &tensors).is_some()).map(|o| 2 * o.shape.iter().product::<u64>()).sum();
            println!("{name}: planned at {weights} bytes, {unpacked} unpacked, {stored} as stored; {coded} unpacked of the coded matrices alone");
            assert!(weights.abs_diff(unpacked) * 100 < unpacked, "{name}: planned at {weights} bytes, {unpacked} as 16-bit weights");
            assert!(coded > 0 && weights > stored + coded / 3, "{name}: planned at {weights} bytes, {stored} as the file stores them, {coded} of them coded");
            let need = format!("They are unpacked first and need {} as 16-bit weights", crate::ui::gib(table.total_bytes()));
            assert!(said.borrow().contains(&need), "{}", said.borrow());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// compressed-tensors' other forms against matrices worked by hand, each a module of one checkpoint (its groups of several forms): FP8 E4M3 values
    /// 1, 2, 0.5, -1 (0x38, 0x40, 0x30, 0xB8) with a scale a row of 0.5 and 4 are 0.5, 1, 2, -4; MXFP8 values of 1 with a run's scale of 2^1 and
    /// 2^-1 (E8M0 128, 126) are 2 and 0.5; 8-bit integers 10, -10, 3, 0 in groups of two with scales 0.5 and 0.25 and zero points 2 and -2 are 4, -6,
    /// 1.25, 0.5; FP8 in blocks of 2 over a 3 x 3 matrix (the last block short) take their block's scale; NVFP4 and MXFP4 as the format's readers
    /// decode them (`formats::nvfp4`, `formats::mxfp4`). The scales of a quantized KV cache and the activations' scales are not kept.
    #[test]
    fn compressed_tensors_other_forms_are_the_hand_computed_matrices() {
        let root = std::env::temp_dir().join(format!("glyd-ct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut r = Rng(9);
        let nv_codes: Vec<u8> = (0..2 * 16).map(|_| r.next(256) as u8).collect();
        let nv_scales: Vec<u8> = vec![0x38, 0x40, 0x30, 0x3c];
        let mx_codes: Vec<u8> = (0..2 * 16).map(|_| r.next(256) as u8).collect();
        let mx_scales: Vec<u8> = vec![127, 129];
        let blocks: Vec<u8> = vec![0x38; 9];
        let tensors: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = vec![
            ("m.a.weight", "F8_E4M3", vec![2, 2], vec![0x38, 0x40, 0x30, 0xB8]),
            ("m.a.weight_scale", "BF16", vec![2, 1], vec![0x00, 0x3f, 0x80, 0x40]),
            ("m.a.input_scale", "F32", vec![1], le(&[0.25])),
            ("m.b.weight", "F8_E4M3", vec![2, 32], vec![0x38; 64]),
            ("m.b.weight_scale", "U8", vec![2, 1], vec![128, 126]),
            ("m.c.weight", "I8", vec![1, 4], vec![10, 246, 3, 0]),
            ("m.c.weight_scale", "F32", vec![1, 2], le(&[0.5, 0.25])),
            ("m.c.weight_zero_point", "I8", vec![1, 2], vec![2, 254]),
            ("m.d.weight", "F8_E4M3", vec![3, 3], blocks),
            ("m.d.weight_scale", "F32", vec![2, 2], le(&[1.0, 2.0, 4.0, 8.0])),
            ("m.e.weight_packed", "U8", vec![2, 16], nv_codes.clone()),
            ("m.e.weight_scale", "F8_E4M3", vec![2, 2], nv_scales.clone()),
            ("m.e.weight_global_scale", "F32", vec![1], le(&[4.0])),
            ("m.f.weight_packed", "U8", vec![2, 16], mx_codes.clone()),
            ("m.f.weight_scale", "U8", vec![2, 1], mx_scales.clone()),
            ("m.norm.weight", "BF16", vec![2], vec![0x80, 0x3f, 0x80, 0x3f]),
            ("m.self_attn.k_scale", "F32", vec![], le(&[1.0])),
        ];
        write_st(&src.join("model.safetensors"), &tensors);
        let group = |f: &str, t: &str, bits: u32, extra: &str| {
            format!(r#"{{"format": "{f}", "targets": ["Linear"], "input_activations": null, "weights": {{"num_bits": {bits}, "type": "{t}"{extra}}}}}"#)
        };
        let config = format!(
            r#"{{"model_type": "llama", "torch_dtype": "bfloat16", "quantization_config": {{"quant_method": "compressed-tensors", "kv_cache_scheme": {{"num_bits": 8}},
            "config_groups": {{"g0": {}, "g1": {}, "g2": {}, "g3": {}, "g4": {}}}}}}}"#,
            group("float-quantized", "float", 8, r#", "strategy": "block", "block_structure": [2, 2]"#),
            group("mxfp8-quantized", "float", 8, ""),
            group("int-quantized", "int", 8, ""),
            group("nvfp4-pack-quantized", "float", 4, ""),
            group("mxfp4-pack-quantized", "float", 4, "")
        );
        std::fs::write(src.join("config.json"), &config).unwrap();
        let s = scheme_of(&json::parse(&config).unwrap(), None, "m").unwrap().unwrap();
        assert_eq!(s.name(), "compressed-tensors NVFP4 + MXFP4 + MXFP8 + FP8 + INT8");
        let made = materialize(&src, "src", &root.join("cache"), &|_| {}).unwrap().unwrap();
        let ck = Checkpoint::open(&made).unwrap();
        let names: Vec<&str> = ck.names().collect();
        assert_eq!(names, ["m.a.weight", "m.b.weight", "m.c.weight", "m.d.weight", "m.e.weight", "m.f.weight", "m.norm.weight"]);
        let got =
            |n: &str| -> Vec<f32> { ck.read(n).unwrap().chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
        assert_eq!(got("m.a.weight"), [0.5, 1.0, 2.0, -4.0]);
        assert_eq!(got("m.b.weight"), [vec![2.0; 32], vec![0.5; 32]].concat());
        assert_eq!(got("m.c.weight"), [4.0, -6.0, 1.25, 0.5]);
        assert_eq!(got("m.d.weight"), [1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 4.0, 4.0, 8.0]);
        let round = |v: Vec<f32>| v.into_iter().map(|x| f32::from_bits((bf16_nearest(x) as u32) << 16)).collect::<Vec<f32>>();
        assert_eq!(got("m.e.weight"), round(crate::formats::nvfp4(&nv_codes, &nv_scales, 4.0, 2, 32).unwrap()));
        assert_eq!(got("m.f.weight"), round(crate::formats::mxfp4(&mx_codes, &mx_scales, 2, 32).unwrap()));
        assert_eq!(of(&made.to_string_lossy()).as_deref(), Some("compressed-tensors NVFP4 + MXFP4 + MXFP8 + FP8 + INT8 (6 matrices)"));
        // (a scale grid of no form: three scales for a 2 x 2 matrix)
        assert_eq!(scale_grid(2, 2, &[3], 0), None);
        assert_eq!(scale_grid(200, 300, &[2, 3], 128), Some([2, 3, 128, 128]));
        assert_eq!(scale_grid(200, 300, &[200, 3], 0), Some([200, 3, 1, 100]));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `glyd pull` of a quantized checkpoint on the Hub (the Hub in miniature, `org/model`: an AWQ module of a small Llama-layout model): downloaded
    /// and decoded into its 16-bit directory in the engine's cache, which a run then reads; the same repo of a model the engine does not run is
    /// refused from its config, before its weights are asked for. Before, pull downloaded the checkpoint and left it to the run to decode.
    #[test]
    fn pull_of_a_quantized_repo_downloads_and_decodes_it() {
        let (k, n) = (16usize, 8usize);
        let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let dir = std::env::temp_dir().join(format!("glyd-pull-q-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_st(
            &dir.join("w.safetensors"),
            &[
                ("model.layers.0.mlp.up_proj.qweight", "I32", vec![k as u64, 1], le32(&(0..k as u32).map(|i| i.wrapping_mul(2654435761)).collect::<Vec<_>>())),
                ("model.layers.0.mlp.up_proj.qzeros", "I32", vec![1, 1], le32(&[0x8888_8888])),
                ("model.layers.0.mlp.up_proj.scales", "F16", vec![1, n as u64], vec![0x00, 0x3c].repeat(n)),
                ("model.norm.weight", "BF16", vec![16], vec![0x80, 0x3f].repeat(16)),
            ],
        );
        let weights = std::fs::read(dir.join("w.safetensors")).unwrap();
        let config = |mt: &str| {
            format!(
                r#"{{"model_type": "{mt}", "architectures": ["LlamaForCausalLM"], "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
                "max_position_embeddings": 512, "hidden_act": "silu", "tie_word_embeddings": false, "torch_dtype": "float16",
                "quantization_config": {{"quant_method": "awq", "bits": 4, "group_size": 16, "version": "gemm", "zero_point": true}}}}"#
            )
        };
        for (mt, ok) in [("llama", true), ("no_such_family", false)] {
            let files = vec![
                ("config.json".to_string(), config(mt).into_bytes()),
                ("model.safetensors".to_string(), weights.clone()),
                (".parameters".to_string(), br#"{"I32": 24, "F16": 8, "BF16": 16}"#.to_vec()),
            ];
            let (m, _, hub_dir) = crate::hub::tests::mock_with(files);
            let cache = dir.join(format!("cache-{mt}"));
            let hub = || Hub::new(&format!("http://127.0.0.1:{}", m.port), Some("secret".to_string()), hub_dir.clone(), 1024, 4);
            let got = pull_in("org/model", &|_| {}, &cache, &hub);
            let asked: Vec<String> = m.log.lock().unwrap().iter().map(|(p, ..)| p.clone()).collect();
            let weights_asked = asked.iter().any(|p| p.ends_with("/model.safetensors"));
            if ok {
                let line = got.unwrap_or_else(|r| panic!("{}: {asked:?}", r.what)).unwrap();
                assert!(
                    line.starts_with("Pulled org/model: its quantized weights (AWQ INT4 (1 matrices))") && line.ends_with("as lossy as the checkpoint"),
                    "{line}"
                );
                let made = std::fs::read_dir(cache.join("quantized/models--org--model")).unwrap().flatten().next().unwrap().path();
                assert_eq!(of(&made.to_string_lossy()).as_deref(), Some("AWQ INT4 (1 matrices)"));
                assert!(made.join("model.safetensors").exists() && weights_asked);
            } else {
                assert!(got.as_ref().is_err_and(|r| r.code != 0), "{:?}", got.map_err(|r| r.what));
                assert!(!weights_asked, "the weights were asked for: {asked:?}");
                assert!(!cache.join("quantized").exists());
            }
            let _ = std::fs::remove_dir_all(&hub_dir);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A release of each of compressed-tensors' other forms and of ModelOpt's NVFP4, recorded (tests/fixtures/headers), each against its family's
    /// bf16 release: the form its config names, every matrix it decodes of the release's name and shape, and the description made of the directory
    /// it decodes into the release's own (its blocks, roles and shapes). Aion's NVFP4 (`PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16`,
    /// 2026-11-20), Dory's MXFP8 and NVFP4 (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8` and `-NVFP4`, 2026-10-16), Granite 4.2's MXFP4
    /// (`quark75/granite-4.2-3b-MXFP4A16-GPTQ`, 2026-09-24), Granite Docling's FP8 a channel (`UntrainedExperts/granite-docling-v2-2b-FP8`,
    /// 2026-12-05) and 8-bit integers (`Beling86/granite-docling-v2-2b-W8A8-INT8`, 2026-12-09, its activations quantized too: not applied).
    /// #990: Cosmos3-Edge's FP8 release (its recorded header: ModelOpt 0.44's FP8, a scale a tensor, its form named by its hf_quant_config.json alone) is
    /// planned as the 16-bit directory it decodes into, as lossy as the file: `fit` names the form and its 336 matrices and calls no level lossless, and
    /// its load decodes each matrix (`e4m3(q) * s`, the reading of compressed-tensors' FP8 of a scale a tensor). It was planned as the release's lossless
    /// penguin, and its load refused the first FP8 matrix (no `weight_block_size` for its scales).
    /// The line that says a checkpoint is lossy names the parts its own form stores: bitsandbytes' said "zero points (MLX's: biases)", which it has neither
    /// of (the audit of 2026-12-10).
    #[test]
    fn the_lossy_line_names_what_each_form_stores() {
        let at = |method| said("org/m", &Scheme { method, bits: 4, group_size: 64 }, "the form (3 matrices)", 3 << 30);
        let bnb = at(Method::Bnb4 { nf4: true });
        assert!(bnb.contains("compute from its 4-bit codes and the block maxima that scale them and held as bf16"), "{bnb}");
        assert!(at(Method::Bnb4 { nf4: false }).contains("the block maxima that scale them"));
        assert!(at(Method::Bnb8).contains("compute from its 8-bit codes and each row's scale and held as bf16"));
        assert!(at(Method::Mlx).contains("compute from its codes, scales and biases and held as bf16"));
        assert!(at(Method::Awq).contains("compute from its codes, scales and zero points and held as bf16"));
        assert!(at(Method::Gptq { v2: true, sym: false }).contains("compute from its codes, scales and zero points and held as bf16"));
        assert!(at(Method::Nvfp4).contains("compute from its codes and scales and held as bf16"));
        assert!(at(Method::Packed).contains("zero points where it has them"));
        // (and no form's line names another's parts: only the MLX form has biases, and only AWQ and GPTQ always have zero points)
        for m in [
            Method::Bnb4 { nf4: true },
            Method::Bnb8,
            Method::Nvfp4,
            Method::ModelOptFp8,
            Method::Awq,
            Method::Gptq { v2: false, sym: false },
            Method::Packed,
            Method::Ct { forms: CT_FP8 },
        ] {
            let line = at(m);
            assert!(!line.contains("MLX") && !line.contains("biases"), "{m:?}: {line}");
            assert!(line.starts_with("glyd: org/m holds quantized weights: the form (3 matrices). "), "{line}");
        }
        for m in [Method::Bnb4 { nf4: true }, Method::Bnb8, Method::Nvfp4, Method::ModelOptFp8, Method::Mlx] {
            assert!(!at(m).contains("zero points"), "{m:?}: {}", at(m));
        }
    }

    #[test]
    fn a_modelopt_fp8_release_is_planned_as_lossy_as_its_file() {
        let h: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Cosmos3-Edge-FP8.json")).unwrap())
                .unwrap();
        let t: Tensors = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let (config, hf) = (h["config"].as_str().unwrap(), h["hf_quant_config"].as_str());
        let root = std::env::temp_dir().join(format!("glyd-modelopt-fp8-{}", std::process::id()));
        let said = std::cell::RefCell::new(Vec::<String>::new());
        let log = |l: &str| said.borrow_mut().push(l.to_string());
        // (its config.json alone names no form: what `fit` planned, the release's weights as stored)
        assert_eq!(plan_dir(config, None, None, &t, "nvidia/Cosmos3-Edge-FP8", &root, false, &log).unwrap(), None);
        let dir = plan_dir(config, hf, None, &t, "nvidia/Cosmos3-Edge-FP8", &root, false, &log).unwrap().expect("a form it decodes");
        assert!(said.borrow().iter().any(|l| l.contains("holds quantized weights: ModelOpt FP8 (336 matrices)")), "{:?}", said.borrow());
        let words = ["fit", dir.to_str().unwrap(), "--machine", "l4"].map(String::from);
        let f = crate::plan::fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{}", r.what));
        assert!(f.refusal.is_none() && f.json["level"] == "penguin", "{}", f.text);
        assert_eq!(f.json["quality"]["penguin"]["lossless"], false, "{}", f.text);
        assert!(
            f.text.contains("every weight is the quantized checkpoint's (ModelOpt FP8 (336 matrices)), decoded and held as bf16: as lossy as the checkpoint"),
            "{}",
            f.text
        );
        assert!(!f.text.contains("lossless: every weight is the release's"), "{}", f.text);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_release_of_each_form_decodes_to_its_bf16_release() {
        let header = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers").join(f)).unwrap()).unwrap()
        };
        let table = |h: &serde_json::Value| crate::sizes::Table::expand(&crate::sizes::groups_of(h).unwrap());
        for (q, bf, form, matrices) in [
            ("Aion-1.0-Instruct-2.3B-NVFP4A16.json", "Aion-1.0-Instruct-2.3B.json", "compressed-tensors NVFP4", 196),
            ("NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8.json", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json", "compressed-tensors MXFP8", 288),
            ("NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4.json", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16.json", "ModelOpt NVFP4", 288),
            ("granite-4.2-3b-MXFP4A16-GPTQ.json", "granite-4.2-3b.json", "compressed-tensors MXFP4", 280),
            ("granite-docling-v2-2b-FP8.json", "granite-docling-v2-2b.json", "compressed-tensors FP8", 168),
            ("granite-docling-v2-2b-W8A8-INT8.json", "granite-docling-v2-2b.json", "compressed-tensors INT8", 330),
            // (each module's own form: the text model's 468 in NVFP4, the head and the embedding among them, the tower's 250 in MXFP8)
            ("Muse-Glimmer-1.5-30B-NVFP4.json", "Muse-Glimmer-1.5-30B.json", "ModelOpt NVFP4", 718),
            // (#990: its form named by its hf_quant_config.json alone, the record's; its products of both streams (q, k, v, out, up, down), 12 a layer)
            ("Cosmos3-Edge-FP8.json", "Cosmos3-Edge.json", "ModelOpt FP8", 336),
        ] {
            let (h, b) = (header(q), header(bf));
            let t: Tensors = table(&h).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
            let c = json::parse(h["config"].as_str().unwrap()).unwrap();
            let hf = h["hf_quant_config"].as_str().map(|t| json::parse(t).unwrap());
            let s = scheme_of(&c, hf.as_ref(), q).unwrap_or_else(|r| panic!("{q}: {}", r.what)).unwrap_or_else(|| panic!("{q}: no form"));
            assert_eq!(s.name(), form, "{q}");
            let o = outs(&s, &t, q).unwrap_or_else(|r| panic!("{q}: {}", r.what)).unwrap();
            assert_eq!(o.iter().filter(|x| x.from != From::Copy).count(), matrices, "{q}");
            let released: BTreeMap<String, Vec<u64>> = table(&b).rows.into_iter().map(|r| (r.name, r.shape)).collect();
            for x in o.iter().filter(|x| x.from != From::Copy) {
                assert_eq!(released.get(&x.name), Some(&x.shape), "{q}: {}", x.name);
            }
            let (made, t16) = decoded_record(&h, &t).unwrap();
            let have: std::collections::BTreeSet<String> = t16.into_keys().collect();
            let d = crate::runtime::describe::describe_held(&made, &have).unwrap_or_else(|e| panic!("{q}: {}", e.msg));
            let rel: serde_json::Value = serde_json::from_str(b["config"].as_str().unwrap()).unwrap();
            let r = crate::runtime::describe::describe(&rel).unwrap_or_else(|e| panic!("{bf}: {}", e.msg));
            assert_eq!(format!("{:?}", (&d.desc, &d.blocks, &d.shapes)), format!("{:?}", (&r.desc, &r.blocks, &r.shapes)), "{q}");
        }
    }

    /// A Gemma 4 text model in GPTQ with a head of its own beside the embedding (a published checkpoint's header, 329 matrices, the head one of them; no format
    /// named, the scheme symmetric): it decodes to what its description reads, every tensor, and the head is read, not the embedding in its place.
    #[test]
    fn a_gptq_gemma_with_a_head_of_its_own_decodes_to_what_its_description_reads() {
        let h: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/headers/gemma-4-12B-it-GPTQ-INT4.json")).unwrap();
        let t: Tensors = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let s = scheme_of(&json::parse(h["config"].as_str().unwrap()).unwrap(), None, "m").unwrap_or_else(|r| panic!("{}", r.what)).unwrap();
        assert_eq!(s, Scheme { method: Method::Gptq { v2: false, sym: true }, bits: 4, group_size: 128 });
        let o = outs(&s, &t, "m").unwrap_or_else(|r| panic!("{}", r.what)).unwrap();
        assert_eq!(o.iter().filter(|x| x.from != From::Copy).count(), 329);
        let (made, t16) = decoded_record(&h, &t).unwrap();
        let shape = |n: &str| t16.get(n).map(|x| x.1.clone());
        let d = crate::runtime::describe::describe_held(&made, &t16.keys().cloned().collect()).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(!d.desc.head.tied);
        assert_eq!(d.head.as_deref(), Some("lm_head.weight"));
        assert_eq!((shape("lm_head.weight"), d.shapes.get("lm_head.weight").cloned()), (Some(vec![262144, 3840]), Some(vec![262144, 3840])));
        for n in d.names() {
            assert!(t16.contains_key(&n), "{n}");
        }
    }

    /// NF4's 16 levels, as bitsandbytes' quant_map stores them.
    const NF4: [f32; 16] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ];

    /// bitsandbytes' 4-bit form against a matrix worked by hand. The bytes 0B F7 are the codes 0, 11, 15, 7 (each byte's HIGH four bits first); with
    /// blocks of two, block maxima quantized (codes 3 and 200 into a table where they are 0.75 and 0.25, times 2, plus 0.5: maxima 2 and 1), the
    /// weights are -1 x 2, 0.33791524 x 2, 1 x 1 and 0 x 1. A product too small for an f32's normal range is flushed to zero. The 8-bit form: codes
    /// 127, -127, 64 and 0 with row scales 2 and 0.5 are 2, -2, 0.2519685 (32 / 127) and 0.
    #[test]
    fn bitsandbytes_is_the_hand_computed_matrix() {
        let mut code2 = vec![0f32; 256];
        (code2[3], code2[200]) = (0.75, 0.25);
        let absmax = bnb_absmax(&[3, 200], &code2, &[2.0], 256, 0.5).unwrap();
        assert_eq!(absmax, [2.0, 1.0]);
        let w = bnb4(&[0x0B, 0xF7], &absmax, &NF4, 2, 1, 4).unwrap();
        assert_eq!(w, [-2.0, 0.6758304834365845, 1.0, 0.0]);
        // (the same codes as a 2 x 2 matrix: element order is the rows' in turn)
        assert_eq!(bnb4(&[0x0B, 0xF7], &absmax, &NF4, 2, 2, 2).unwrap(), w);
        let mut tiny = NF4;
        tiny[1] = 1e-30;
        assert_eq!(bnb4(&[0x11], &[1e-10], &tiny, 64, 1, 2).unwrap(), [0.0, 0.0], "a subnormal product is flushed");
        assert!(bnb4(&[0x0B], &absmax, &NF4, 2, 1, 4).unwrap_err().contains("1 bytes of codes"));
        assert!(bnb_absmax(&[3, 200], &code2[..16], &[2.0], 256, 0.5).is_err(), "a nested table of 16");
        let w = bnb8(&[127, 129, 64, 0], &[2.0, 0.5], 2, 2).unwrap();
        for (got, want) in w.iter().zip([2.0f32, -2.0, 0.2519685, 0.0]) {
            assert!((got - want).abs() < 1e-7, "{w:?}");
        }
        assert!(bnb8(&[1, 2, 3], &[1.0], 1, 4).is_err());
    }

    /// The bitsandbytes stored form a config names (transformers' BitsAndBytesConfig as saved): NF4 or FP4, the 8-bit form; refused by name 4-bit codes
    /// stored in another type and a config that says neither size.
    #[test]
    fn a_bitsandbytes_config_names_its_form() {
        let ok = |q: &str| scheme_of(&cfg(q), None, "m").unwrap_or_else(|r| panic!("{q}: {}", r.what)).unwrap();
        let nf4 = r#"{"_load_in_4bit": true, "_load_in_8bit": false, "bnb_4bit_compute_dtype": "bfloat16", "bnb_4bit_quant_storage": "uint8",
            "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": true, "llm_int8_skip_modules": ["model.visual"], "load_in_4bit": true,
            "load_in_8bit": false, "quant_method": "bitsandbytes"}"#;
        assert_eq!((ok(nf4).method, ok(nf4).name()), (Method::Bnb4 { nf4: true }, "bitsandbytes NF4".to_string()));
        assert_eq!(ok(r#"{"quant_method": "bitsandbytes", "load_in_4bit": true}"#).name(), "bitsandbytes FP4");
        assert_eq!(ok(r#"{"quant_method": "bitsandbytes", "load_in_8bit": true, "llm_int8_threshold": 6.0}"#).method, Method::Bnb8);
        let no = |q: &str| scheme_of(&cfg(q), None, "m").unwrap_err().what;
        assert!(no(r#"{"quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_storage": "bfloat16"}"#).contains("stored as bfloat16"));
        assert!(no(r#"{"quant_method": "bitsandbytes"}"#).contains("neither load_in_4bit nor load_in_8bit"));
    }

    /// A bitsandbytes 4-bit matrix's quant_state (its JSON as transformers saves it) gives the matrix's shape, its blocks and its double
    /// quantization; the codes stored flat are seen at the matrix's rows (`bnb_shapes`), and only where the state is read.
    #[test]
    fn a_quant_state_says_the_matrix_and_its_blocks() {
        let blob = br#"{"quant_type": "nf4", "blocksize": 64, "dtype": "bfloat16", "shape": [2048, 9216], "nested_blocksize": 256, "nested_dtype": "float32", "nested_offset": 0.05469508469104767}"#;
        let s = BnbState::parse(blob).unwrap();
        assert_eq!(s, BnbState { shape: vec![2048, 9216], block: 64, quant_type: "nf4".into(), nested: Some((256, 0.054695085)) });
        assert_eq!(BnbState::parse(br#"{"quant_type": "fp4", "blocksize": 64, "shape": [8, 8]}"#).unwrap().nested, None);
        assert!(BnbState::parse(br#"{"quant_type": "nf4", "blocksize": 64}"#).is_err());
        let names = ["a.weight", "a.weight.quant_state.bitsandbytes__nf4", "b.weight", "b.weight.quant_state.bitsandbytes__fp4", "c.weight"];
        let shapes = bnb_shapes(names.into_iter(), &|n| n.starts_with("a.").then(|| blob.to_vec()));
        assert_eq!(shapes.into_iter().collect::<Vec<_>>(), [("a.weight".to_string(), vec![2048, 4608])]);
    }

    /// Cosmos3-Edge's bitsandbytes NF4 release (its recorded header, tests/fixtures/headers: `ubr-physical-ai/Cosmos3-Edge-NF4-bnb`, 2026-09-11, the
    /// shapes its quant_states say read with it): NF4 by its config, its 169 quantized matrices (the six products of each of the 28 layers, and the head) each
    /// one matrix of the release's shape, every tensor the directory made holds under the release's name and at the release's shape
    /// (`nvidia/Cosmos3-Edge`'s recorded header); the description made of it is the release's (its record in tests/fixtures/descriptions.json is the
    /// release's, digest for digest).
    #[test]
    fn cosmos3_edges_nf4_release_decodes_to_the_releases_matrices() {
        let header = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers").join(f)).unwrap()).unwrap()
        };
        let (h, bf) = (header("Cosmos3-Edge-NF4-bnb.json"), header("Cosmos3-Edge.json"));
        let table = |h: &serde_json::Value| crate::sizes::Table::expand(&crate::sizes::groups_of(h).unwrap());
        let t: Tensors = table(&h).rows.into_iter().map(|r| (r.name, (r.dtype, r.shape))).collect();
        let c = json::parse(h["config"].as_str().unwrap()).unwrap();
        let s = scheme_of(&c, None, "m").unwrap().unwrap();
        assert_eq!(s.method, Method::Bnb4 { nf4: true });
        let o = outs(&s, &t, "m").unwrap().unwrap();
        assert_eq!(held(&s, &o), "bitsandbytes NF4 (169 matrices)");
        let released: BTreeMap<String, Vec<u64>> = table(&bf).rows.into_iter().map(|r| (r.name, r.shape)).collect();
        for x in o.iter().filter(|x| !x.name.starts_with("model.visual") && !x.name.starts_with("model.projector")) {
            assert_eq!(released.get(&x.name), Some(&x.shape), "{}", x.name);
        }
        let (made, t16) = decoded(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap(), &t).unwrap();
        let have: std::collections::BTreeSet<String> = t16.into_keys().collect();
        let d = crate::runtime::describe::describe_held(&made, &have).unwrap_or_else(|e| panic!("{}", e.msg));
        d.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        // (its tower's layers under diffusers' names, read as the release's are)
        assert!(d.tower.is_some() && d.names().contains("model.visual.encoder.layers.26.self_attn.to_q.weight"));
    }

    /// A bitsandbytes NF4 checkpoint with double quantization in a directory (the codes stored flat, [N K / 2, 1], its quant_state's JSON beside them;
    /// a module left in bf16 and a norm), made a 16-bit one: the matrix its decoded values rounded to bf16 at [N, K], everything else as it was, no
    /// tensor of the form left; the directory says what it was made of. A module whose quant_state is gone is refused, not copied as bytes.
    #[test]
    fn a_bitsandbytes_directory_is_made_a_16_bit_one() {
        let root = std::env::temp_dir().join(format!("glyd-bnb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let (n, k, block) = (4usize, 64usize, 64usize);
        let mut r = Rng(5);
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next(256) as u8).collect();
        let q: Vec<u8> = (0..n * k / block).map(|_| r.next(256) as u8).collect();
        let code2: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let (nested, offset) = ([0.03125f32], 0.0625f32);
        let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let state = format!(
            r#"{{"quant_type": "nf4", "blocksize": {block}, "dtype": "bfloat16", "shape": [{n}, {k}], "nested_blocksize": 256, "nested_dtype": "float32", "nested_offset": {offset}}}"#
        );
        let x = "m.layers.0.mlp.up_proj.weight";
        let base: Vec<(String, &str, Vec<u64>, Vec<u8>)> = vec![
            ("m.layers.0.norm.weight".into(), "BF16", vec![k as u64], vec![0x80, 0x3f].repeat(k)),
            ("m.visual.proj.weight".into(), "BF16", vec![2, 2], vec![0x80, 0x3f].repeat(4)),
            (x.into(), "U8", vec![(n * k / 2) as u64, 1], codes.clone()),
            (format!("{x}.absmax"), "U8", vec![q.len() as u64], q.clone()),
            (format!("{x}.nested_absmax"), "F32", vec![1], le(&nested)),
            (format!("{x}.nested_quant_map"), "F32", vec![256], le(&code2)),
            (format!("{x}.quant_map"), "F32", vec![16], le(&NF4)),
            (format!("{x}.quant_state.bitsandbytes__nf4"), "U8", vec![state.len() as u64], state.as_bytes().to_vec()),
        ];
        let write = |path: &Path, t: &[(String, &str, Vec<u64>, Vec<u8>)]| {
            write_st(path, &t.iter().map(|(a, b, c, d)| (a.as_str(), *b, c.clone(), d.clone())).collect::<Vec<_>>())
        };
        write(&src.join("model.safetensors"), &base);
        let config = r#"{"model_type": "llama", "torch_dtype": "bfloat16", "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true,
            "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": true, "llm_int8_skip_modules": ["m.visual"]}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        let made = materialize(&src, "src", &root.join("cache"), &|_| {}).unwrap().unwrap();
        let ck = Checkpoint::open(&made).unwrap();
        assert_eq!(ck.names().collect::<Vec<_>>(), ["m.layers.0.mlp.up_proj.weight", "m.layers.0.norm.weight", "m.visual.proj.weight"]);
        assert_eq!(ck.get(x).unwrap().1.shape, vec![n as u64, k as u64]);
        let absmax = bnb_absmax(&q, &code2, &nested, 256, offset).unwrap();
        let want = bnb4(&codes, &absmax, &NF4, block, n, k).unwrap();
        let got: Vec<u16> = ck.read(x).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, want.iter().map(|v| bf16_nearest(*v)).collect::<Vec<_>>());
        assert_eq!(of(&made.to_string_lossy()).as_deref(), Some("bitsandbytes NF4 (1 matrices)"));
        // (a second module whose quant_state is gone: its bytes are not taken for weights)
        let lost = root.join("lost");
        std::fs::create_dir_all(&lost).unwrap();
        std::fs::write(lost.join("config.json"), config).unwrap();
        let y = "m.layers.0.mlp.down_proj.weight";
        let mut all = base.clone();
        all.push((y.into(), "U8", vec![(n * k / 2) as u64, 1], codes));
        all.push((format!("{y}.quant_map"), "F32", vec![16], le(&NF4)));
        write(&lost.join("model.safetensors"), &all);
        let e = materialize(&lost, "lost", &root.join("cache"), &|_| {}).unwrap_err().what;
        assert!(e.contains("is of another stored form than bitsandbytes NF4"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An MLX checkpoint on Apple hardware against MLX itself, on the same checkpoint: GLYD_MLX_MODEL (its directory) is made the 16-bit directory a run
    /// loads and run on the CPU backend, teacher-forced through the tokens of GLYD_MLX_REF (`REF.json`: the ids, the prompt's length; `REF.f32`: MLX's
    /// logits from the prompt's last position on, as mlx-lm or mlx-vlm computed them on the GPU with the checkpoint's own codes). Each position's
    /// largest distance from MLX's logits, over MLX's largest logit, is at most GLYD_MLX_BOUND (default 5e-2), and the greedy token is MLX's wherever
    /// MLX's first two logits are further apart than twice that distance. GLYD_MLX_RELEASE, where it is given: the release's own directory on the
    /// CPU backend through the same tokens, its distance from the checkpoint's said (what the quantization costs; not bounded). Needs the
    /// checkpoints and MLX's logits on disk (skip in the gate). GLYD_MLX_METAL: on a Mac's GPU from the checkpoint's own codes (`mlx_on_metal`).
    #[test]
    #[ignore]
    fn an_mlx_checkpoint_is_mlxs_logits() {
        use crate::runtime::config::ModelConfig;
        use crate::runtime::cpu::CpuModel;
        use crate::sched::{ModelStep, Row, Sample};
        // (a row's largest logit, the first of equals)
        let largest = |l: &[f32]| {
            let (token, logit) = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b });
            Sample { token: token as u32, logit, logprob: None }
        };
        let env = |k: &str| std::env::var(k).ok();
        crate::runtime::reference::set_threads(env("GLYD_MLX_THREADS").and_then(|t| t.parse().ok()).unwrap_or(0));
        let dir = PathBuf::from(env("GLYD_MLX_MODEL").expect("GLYD_MLX_MODEL: an MLX checkpoint's directory"));
        let refp = env("GLYD_MLX_REF").expect("GLYD_MLX_REF: MLX's logits (REF.json, REF.f32)");
        let bound: f32 = env("GLYD_MLX_BOUND").and_then(|b| b.parse().ok()).unwrap_or(5e-2);
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{refp}.json")).unwrap()).unwrap();
        let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let prompt = meta["prompt"].as_u64().unwrap() as usize;
        let raw = std::fs::read(format!("{refp}.f32")).unwrap();
        let mlx: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let vocab = meta["shape"][1].as_u64().unwrap() as usize;
        let root = std::env::temp_dir().join(format!("glyd-mlx-logits-{}", std::process::id()));
        // (GLYD_MLX_METAL: read as stored, no 16-bit copy made)
        let made = match env("GLYD_MLX_METAL") {
            Some(_) => PathBuf::new(),
            None => materialize(&dir, &dir.to_string_lossy(), &root, &|x| println!("{x}")).unwrap().expect("an MLX checkpoint"),
        };
        // (each position's logits from the prompt's last on, the sequence's tokens fed as they are)
        let steps = |d: &Path| -> Vec<Vec<f32>> {
            let c = ModelConfig::load(d).unwrap();
            let t0 = std::time::Instant::now();
            let mut m = CpuModel::load(d, &c, ids.len() + 8).unwrap();
            println!("{}: loaded in {:.1} s", d.display(), t0.elapsed().as_secs_f64());
            m.prefill(&[0], 0, &ids[..prompt], true).unwrap();
            let mut out = vec![m.logits(0).unwrap()];
            for at in prompt..ids.len() - 1 {
                m.decode(&[Row::new(ids[at], at, &[0])]).unwrap();
                out.push(m.logits(0).unwrap());
            }
            out
        };
        let dist = |a: &[f32], b: &[f32]| {
            let top = b.iter().fold(0f32, |m, x| m.max(x.abs()));
            a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / top
        };
        let ours = if env("GLYD_MLX_METAL").is_some() { mlx_on_metal(&dir, &root, &ids, prompt) } else { steps(&made) };
        assert_eq!(ours.len() * vocab, mlx.len(), "positions of MLX's logits");
        let (mut worst, mut same) = (0f32, 0);
        for (i, g) in ours.iter().enumerate() {
            let m = &mlx[i * vocab..(i + 1) * vocab];
            assert_eq!(g.len(), vocab, "the vocabulary");
            let d = dist(g, m);
            let (a, b) = (largest(g), largest(m));
            let second = m.iter().enumerate().filter(|(t, _)| *t as u32 != b.token).fold(f32::NEG_INFINITY, |x, (_, y)| x.max(*y));
            let top = m.iter().fold(0f32, |x, y| x.max(y.abs()));
            println!(
                "position {}: off by {d:.2e} of MLX's largest logit; ours {} ({:.3}), MLX's {} ({:.3}), its second {second:.3}",
                prompt - 1 + i,
                a.token,
                a.logit,
                b.token,
                b.logit
            );
            assert!(d <= bound, "position {}: off by {d:.2e}, over {bound:.0e}", prompt - 1 + i);
            if b.logit - second > 2.0 * d * top {
                assert_eq!(a.token, b.token, "position {}: the greedy token", prompt - 1 + i);
            }
            (worst, same) = (worst.max(d), same + usize::from(a.token == b.token));
        }
        println!("{} positions: largest distance {worst:.2e} of MLX's largest logit (bound {bound:.0e}); greedy token MLX's at {same}", ours.len());
        if let Some(rel) = env("GLYD_MLX_RELEASE") {
            let theirs = steps(Path::new(&rel));
            let (mut worst, mut same) = (0f32, 0);
            for (g, r) in ours.iter().zip(&theirs) {
                (worst, same) = (worst.max(dist(g, r)), same + usize::from(largest(g).token == largest(r).token));
            }
            println!(
                "the release {rel}: the checkpoint's logits at most {worst:.2e} of the release's largest from its; greedy token the release's at {same} of {}",
                ours.len()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `an_mlx_checkpoint_is_mlxs_logits` on this Mac's GPU, the checkpoint in `dir` read as stored (`stand_in`, made under `root`): each position's logits
    /// from the prompt's last on. The bytes the plan counts are held to what Metal says the load took on the GPU: within 5% (#1090).
    #[cfg(target_os = "macos")]
    fn mlx_on_metal(dir: &Path, root: &Path, ids: &[u32], prompt: usize) -> Vec<Vec<f32>> {
        use crate::runtime::metal::{gpu::Gpu, model::MetalModel, probe};
        let on = stand_in(dir, &dir.to_string_lossy(), root, &|x| println!("{x}")).unwrap().expect("an MLX checkpoint the Metal backend runs");
        let c = crate::runtime::config::ModelConfig::load(&on).unwrap();
        let n = Native::open(&on).unwrap().unwrap();
        let gpu = std::sync::Arc::new(Gpu::open().unwrap());
        let (before, t0) = (probe().unwrap().allocated, std::time::Instant::now());
        let (mut m, widths) = MetalModel::load_native(gpu, &on, &n, &c, ids.len() + 8).unwrap();
        let (took, planned) = (probe().unwrap().allocated - before, native_held(&on).unwrap());
        println!(
            "on {}: loaded in {:.1} s; matrices {widths:?}; the plan counts {planned} bytes of weights, the model holds {}, Metal took {took} (scratch too)",
            probe().unwrap().name,
            t0.elapsed().as_secs_f64(),
            m.weights_bytes()
        );
        assert_eq!(planned, m.weights_bytes() as u64);
        assert!((took as f64 / planned as f64 - 1.0).abs() <= 0.05, "the plan's {planned} bytes against the {took} measured");
        let mut out = Vec::new();
        for (i, part) in ids[..prompt].chunks(m.chunk_tokens()).enumerate() {
            out = vec![m.forward_last(0, part, i * m.chunk_tokens()).unwrap()];
        }
        for at in prompt..ids.len() - 1 {
            out.push(m.forward_last(0, &[ids[at]], at).unwrap());
        }
        out
    }

    #[cfg(not(target_os = "macos"))]
    fn mlx_on_metal(_: &Path, _: &Path, _: &[u32], _: usize) -> Vec<Vec<f32>> {
        panic!("GLYD_MLX_METAL: a Mac's")
    }

    /// An MLX checkpoint's names read backwards (`mlx_layout`): mlx-vlm's text model and head under the release's names and its tower left (with its
    /// config, and the generation config mlx-vlm copies in); a stack of switch-layer experts one tensor an expert, each the stack's e-th part, the
    /// block's own setting of the stack each expert's; a depthwise convolution's channels-last shape the release's; the offset norms of the Qwen3.5
    /// layout's text model said (its linear attention's own norm not), and none of another text model's. An mlx-lm text model's names are its own.
    #[test]
    fn mlx_layouts_are_read_under_the_releases_names() {
        let mut t: Tensors = BTreeMap::new();
        let mut put = |name: &str, d: &str, shape: &[u64]| t.insert(name.to_string(), (d.to_string(), shape.to_vec()));
        put("language_model.model.embed_tokens.weight", "BF16", &[100, 64]);
        put("language_model.lm_head.weight", "BF16", &[100, 64]);
        put("language_model.model.norm.weight", "BF16", &[64]);
        put("language_model.model.layers.0.input_layernorm.weight", "BF16", &[64]);
        put("language_model.model.layers.0.linear_attn.norm.weight", "BF16", &[16]);
        put("language_model.model.layers.0.linear_attn.conv1d.weight", "BF16", &[96, 4, 1]);
        put("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", "U32", &[4, 32, 8]);
        put("language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales", "BF16", &[4, 32, 1]);
        put("language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases", "BF16", &[4, 32, 1]);
        put("vision_tower.patch_embed.weight", "BF16", &[8, 3, 2, 2]);
        put("merger.mlp.0.weight", "BF16", &[64, 32]);
        let block = r#"{"group_size": 64, "bits": 4, "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {"group_size": 32, "bits": 8}}"#;
        let config = json::parse(&format!(
            r#"{{"model_type": "minicpmv4_7", "text_config": {{"model_type": "qwen3_5_moe_text"}}, "vision_config": {{"hidden_size": 8}}, "quantization": {block},
                "generation_config": {{"top_k": 20, "eos_token_id": [1]}}, "top_k": 20, "eos_token_id": [1]}}"#
        ))
        .unwrap();
        let l = mlx_layout(&config, &t).unwrap();
        let at = |n: &str| l.names.get(n).map(|m| (m.from.as_str(), m.part, m.shape.clone()));
        assert_eq!(at("model.language_model.embed_tokens.weight"), Some(("language_model.model.embed_tokens.weight", None, vec![100, 64])));
        assert_eq!(at("lm_head.weight"), Some(("language_model.lm_head.weight", None, vec![100, 64])));
        assert_eq!(at("model.language_model.layers.0.linear_attn.conv1d.weight").map(|x| x.2), Some(vec![96, 1, 4]));
        assert_eq!(
            at("model.language_model.layers.0.mlp.experts.3.gate_proj.scales"),
            Some(("language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales", Some((3, 4)), vec![32, 1]))
        );
        assert_eq!(l.names.keys().filter(|n| n.contains(".experts.")).count(), 12);
        assert!(!l.names.keys().any(|n| n.contains("switch_mlp") || n.starts_with("language_model.")));
        assert_eq!(l.towers, ["merger", "vision_tower"]);
        assert_eq!(l.plus_one, ["model.language_model.layers.0.input_layernorm.weight", "model.language_model.norm.weight"]);
        let c = l.config(&config);
        assert!(["vision_config", "generation_config", "top_k", "eos_token_id"].iter().all(|k| c.get(k).is_none()) && c.get("text_config").is_some());
        let own = l.overrides(&mlx_overrides(&config));
        assert_eq!(own.len(), 4);
        assert_eq!(own.get("model.language_model.layers.0.mlp.experts.2.gate_proj"), Some(&Some((8, 32))));
        // (each expert one matrix at the stack's own 8 bits: 8 words of 4 codes, one group of 32 inputs)
        let s = Scheme { method: Method::Mlx, bits: 4, group_size: 64 };
        let o = outs_viewed(&s, &l.tensors(&t), "m", &own, Some(&l)).unwrap().unwrap();
        let of = |n: &str| o.iter().find(|x| x.name == n).map(|x| (x.shape.clone(), x.from.clone()));
        assert_eq!(of("model.language_model.layers.0.mlp.experts.3.gate_proj.weight"), Some((vec![32, 32], From::Mlx { bits: 8, group: 32 })));
        assert_eq!(of("model.language_model.norm.weight"), Some((vec![64], From::LessOne)));
        assert_eq!(of("model.language_model.layers.0.linear_attn.norm.weight"), Some((vec![16], From::Copy)));
        // (another text model's norms are its own; an mlx-lm text model's names are the release's)
        let other = json::parse(r#"{"model_type": "llama"}"#).unwrap();
        let mut plain: Tensors = BTreeMap::new();
        plain.insert("model.layers.0.input_layernorm.weight".into(), ("BF16".into(), vec![64]));
        plain.insert("model.norm.weight".into(), ("BF16".into(), vec![64]));
        let l = mlx_layout(&other, &plain).unwrap();
        assert!(l.plus_one.is_empty() && l.towers.is_empty() && l.names.keys().eq(plain.keys()));
    }

    /// A stack's count of experts is a number of the header's: held before any expert is named. A header that says four billion experts is refused at
    /// once (the count over `MLX_MOST_EXPERTS`), as is a count that is not the config's, a stack with a dimension of zero, and one whose shape
    /// overflows; a stack whose file holds other bytes than its experts' is refused where the checkpoint is read.
    #[test]
    fn a_stack_of_experts_is_held_to_its_config_and_its_bytes() {
        let stack = |e: u64, rest: [u64; 2]| -> Tensors {
            [("model.layers.0.mlp.switch_mlp.up_proj.weight".to_string(), ("U32".to_string(), vec![e, rest[0], rest[1]]))].into_iter().collect()
        };
        let plain = json::parse(r#"{"model_type": "qwen3_5_moe_text"}"#).unwrap();
        let t0 = std::time::Instant::now();
        let e = mlx_layout(&plain, &stack(4_000_000_000, [512, 256])).unwrap_err();
        assert!(t0.elapsed() < std::time::Duration::from_millis(100) && e.contains("4000000000 experts"), "{e}");
        let said = json::parse(r#"{"model_type": "x", "text_config": {"model_type": "qwen3_5_moe_text", "num_experts": 256}}"#).unwrap();
        assert!(mlx_layout(&said, &stack(255, [512, 256])).unwrap_err().contains("the config says 256"));
        assert_eq!(mlx_layout(&said, &stack(256, [512, 256])).unwrap().names.len(), 256);
        assert!(mlx_layout(&plain, &stack(8, [0, 256])).unwrap_err().contains("no stack of whole experts"));
        assert!(mlx_layout(&plain, &stack(4096, [u64::MAX / 2, 4])).unwrap_err().contains("no stack of whole experts"));
        // (the file: a stack whose bytes are two experts' where the layout reads three; the file's own header is held to its bytes on opening)
        let root = std::env::temp_dir().join(format!("glyd-quantized-mlxstack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        write_st(&root.join("model.safetensors"), &[("model.layers.0.mlp.switch_mlp.up_proj.weight", "U32", vec![2u64, 2, 8], vec![0u8; 2 * 2 * 8 * 4])]);
        let mut l = MlxLayout::default();
        for x in 0..3 {
            l.names.insert(
                format!("model.layers.0.mlp.experts.{x}.up_proj.weight"),
                MlxName { from: "model.layers.0.mlp.switch_mlp.up_proj.weight".into(), part: Some((x, 3)), shape: vec![2, 8] },
            );
        }
        let mut ck = Checkpoint::open(&root).unwrap();
        assert!(l.remap(&mut ck).unwrap_err().to_string().contains("not 3 experts"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An MLX directory of mlx-vlm's names with a stack of switch-layer experts at 4 bits, an offset norm and a depthwise convolution, made a 16-bit one
    /// under the release's names: each expert's matrix `scale * q + bias` of its own part of the stack, worked out here; the norm less one in f32 (its
    /// stored `1 + w` exactly less one); the convolution's bytes as stored at the release's shape; the tower not written, its config gone; and the
    /// command said the tower is not read.
    #[test]
    fn an_mlx_vlm_directory_with_switch_layers_is_made_the_releases() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-mlxvlm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let mut r = Rng(17);
        let bf = |v: &[f32]| v.iter().flat_map(|x| bf16_nearest(*x).to_le_bytes()).collect::<Vec<u8>>();
        // (three experts of 2 rows of 64 inputs at 4 bits: a group a row, 32 bytes of codes a row)
        let codes: Vec<u8> = (0..3 * 2 * 32).map(|_| r.next(256) as u8).collect();
        let sc: Vec<f32> = (0..6).map(|i| 0.125 * (i as f32 + 1.0)).collect();
        let bi: Vec<f32> = (0..6).map(|i| -0.5 + 0.25 * i as f32).collect();
        let conv: Vec<f32> = (0..8 * 4).map(|i| i as f32 * 0.0625).collect();
        write_st(
            &src.join("model.safetensors"),
            &[
                ("language_model.lm_head.weight", "BF16", vec![4, 64], bf(&[0.5; 256])),
                ("language_model.model.layers.0.linear_attn.conv1d.weight", "BF16", vec![8, 4, 1], bf(&conv)),
                ("language_model.model.layers.0.mlp.switch_mlp.up_proj.biases", "BF16", vec![3, 2, 1], bf(&bi)),
                ("language_model.model.layers.0.mlp.switch_mlp.up_proj.scales", "BF16", vec![3, 2, 1], bf(&sc)),
                ("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", "U32", vec![3, 2, 8], codes.clone()),
                ("language_model.model.norm.weight", "BF16", vec![4], bf(&[1.75, 0.5, 2.0, 1.0078125])),
                ("vision_tower.blocks.0.weight", "BF16", vec![2], bf(&[1.0, 2.0])),
            ],
        );
        let q = r#"{"group_size": 64, "bits": 4, "mode": "affine"}"#;
        let config = format!(
            r#"{{"model_type": "minicpmv4_7", "text_config": {{"model_type": "qwen3_5_text"}}, "vision_config": {{}}, "quantization": {q}, "quantization_config": {q}}}"#
        );
        std::fs::write(src.join("config.json"), config).unwrap();
        let said = std::cell::RefCell::new(Vec::new());
        let made = materialize(&src, "src", &root.join("cache"), &|s: &str| said.borrow_mut().push(s.to_string())).unwrap().unwrap();
        assert!(said.borrow()[0].contains("MLX affine INT4 (groups of 64) (3 matrices)"), "{:?}", said.borrow());
        assert!(said.borrow()[1].contains("mlx-vlm's conversion") && said.borrow()[1].contains("(vision_tower) are not read"), "{:?}", said.borrow());
        let c = json::parse(&std::fs::read_to_string(made.join("config.json")).unwrap()).unwrap();
        assert!(c.get("vision_config").is_none() && c.get("quantization").is_none());
        let ck = Checkpoint::open(&made).unwrap();
        let mut names: Vec<&str> = ck.names().collect();
        names.sort();
        assert_eq!(
            names,
            [
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
                "model.language_model.layers.0.mlp.experts.1.up_proj.weight",
                "model.language_model.layers.0.mlp.experts.2.up_proj.weight",
                "model.language_model.norm.weight",
            ]
        );
        let halves = |name: &str| ck.read(name).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>();
        for e in 0..3 {
            let want: Vec<u16> = (0..2 * 64)
                .map(|i| {
                    let (row, col) = (i / 64, i % 64);
                    let byte = codes[e * 64 + row * 32 + col / 2];
                    let code = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
                    bf16_nearest(sc[e * 2 + row] * code as f32 + bi[e * 2 + row])
                })
                .collect();
            assert_eq!(halves(&format!("model.language_model.layers.0.mlp.experts.{e}.up_proj.weight")), want, "expert {e}");
        }
        let (_, norm) = ck.get("model.language_model.norm.weight").unwrap();
        assert_eq!(norm.dtype, "BF16", "as the release has them, which every kernel reads");
        let less: Vec<f32> = halves("model.language_model.norm.weight").iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        assert_eq!(less, [0.75, -0.5, 1.0, 0.0078125]);
        assert_eq!(ck.get("model.language_model.layers.0.linear_attn.conv1d.weight").unwrap().1.shape, vec![8, 1, 4]);
        assert_eq!(halves("model.language_model.layers.0.linear_attn.conv1d.weight"), conv.iter().map(|x| bf16_nearest(*x)).collect::<Vec<u16>>());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The small models that read images, as mlx-vlm converts them (`mlx_form`), made 16-bit directories: the tower's tensors are the release's, by name, shape
    /// and byte, its config is kept, and nothing is said of a tower left unread. Without one of its tensors, or with a convolution whose shape fits both ways,
    /// the tower is left whole and said.
    #[cfg(feature = "dev")]
    #[test]
    fn an_mlx_vlm_directory_keeps_the_releases_tower() {
        let root = std::env::temp_dir().join(format!("glyd-quantized-mlxtower-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut ran = Vec::new();
        for case in crate::logits::SEEING {
            let (dir, src) = (root.join(case), root.join(format!("{case}-mlx")));
            crate::logits::seeing(case, &dir).unwrap();
            if !mlx_form(&dir, &src, &|_| true).unwrap() {
                std::fs::remove_dir_all(&dir).unwrap();
                continue;
            }
            let said = std::cell::RefCell::new(String::new());
            let made = materialize(&src, case, &root.join("cache"), &|s: &str| said.borrow_mut().push_str(s)).unwrap().unwrap();
            let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(made.join("config.json")).unwrap()).unwrap();
            if c.get("vision_config").is_none() {
                println!("MLX {case} | {said:?}");
                assert!(said.borrow().contains("not read"), "{case}: a tower left, and not said");
            } else {
                let (a, b) = (Checkpoint::open(&dir).unwrap(), Checkpoint::open(&made).unwrap());
                let mut n = 0;
                for x in a.names().filter(|x| beside_text(x)) {
                    let of = |k: &Checkpoint| (k.get(x).unwrap().1.shape.clone(), k.get(x).unwrap().1.dtype.clone(), k.read(x).unwrap());
                    assert!(of(&a) == of(&b), "{case}: {x}");
                    n += 1;
                }
                assert!(n > 10 && !said.borrow().contains("not read"), "{case}: {n}, {said:?}");
                println!("MLX {case} | {n} tensors of its tower");
                ran.push(case);
            }
            std::fs::remove_dir_all(&dir).unwrap();
            std::fs::remove_dir_all(&src).unwrap();
        }
        assert!(ran.contains(&"minicpm-v") && ran.len() > 3, "{ran:?}");
        let (dir, src) = (root.join("one"), root.join("less"));
        crate::logits::seeing("minicpm-v", &dir).unwrap();
        assert!(mlx_form(&dir, &src, &|n| !n.ends_with("position_embedding.weight")).unwrap());
        let l = read_dir(&src, "less").unwrap().unwrap().layout.unwrap();
        assert!(l.towers.contains(&"vision_tower".to_string()) && l.turned.is_empty(), "{:?}", l.towers);
        assert_eq!(channels_first(&[8, 14, 14, 3]), Some(vec![8, 3, 14, 14]));
        assert_eq!(channels_first(&[8, 3, 14, 14]), Some(vec![8, 3, 14, 14]));
        assert_eq!(channels_first(&[8, 2, 14, 14, 3]), Some(vec![8, 3, 2, 14, 14]));
        assert_eq!((channels_first(&[8, 3, 3, 3]), channels_first(&[8, 1, 2, 3])), (None, None));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// MLX releases at 4 bits (their recorded headers, tests/fixtures/headers). MiniCPM-V 4.7's (mlx-vlm's conversions): the 1B's dense text model and
    /// the 35B-A3B's of 256 experts a layer in switch layers (the routers at 8 bits, as the block names them: each layer's 768 expert matrices, its
    /// router, its shared expert's three and its gate; the 10 full-attention layers' four products; the linear attention's are bf16 as converted)
    /// decode under the release's names to what the description reads, every tensor, the towers' too. GLM-5.3-Flash's (the
    /// text model in transformers' wrapper, its experts one by one, the block naming modules by their path in the text model and a stack as
    /// `switch_mlp`, mixed 4, 5 and 6 bits) likewise.
    #[test]
    fn mlx_releases_decode_to_their_text_models() {
        for (f, matrices, experts) in [
            ("MiniCPM-V-4.7-1B-4bit", 96, 0),
            ("MiniCPM-V-4.7-35B-A3B-4bit", 40 * (3 * 256 + 5) + 10 * 4, 256),
            ("GLM-5.3-Flash-4bit", 37338, 0),
            ("LFM3-1.7B-OptiQ-4bit", 154, 0),
            // (its config carries an empty vision_config)
            ("LFM3-1.7B-MLX-8bit", 154, 0),
            ("Mellum2.1-12B-A2.5B-Thinking-6bit", 5518, 0),
            ("granite-4.2-3b-MLX-w4e8", 282, 0),
            ("Nanbeige4.3-3B-oQ8e", 156, 0),
        ] {
            let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{f}.json"));
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            let config: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
            let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
            let t: Tensors = table.rows.iter().map(|r| (r.name.clone(), (r.dtype.clone(), r.shape.clone()))).collect();
            let c = json::parse(h["config"].as_str().unwrap()).unwrap();
            let s = scheme_of(&c, None, f).unwrap().unwrap();
            let (_, vt, own, l) = viewed(&s, &c, &t, f).unwrap();
            let o = outs_viewed(&s, &vt, f, &own, l.as_ref()).unwrap().unwrap();
            println!("{f}: {}", held(&s, &o));
            assert_eq!(o.iter().filter(|x| matches!(x.from, From::Mlx { .. })).count(), matrices, "{f}");
            if experts > 0 {
                assert_eq!(o.iter().filter(|x| x.name.ends_with(".experts.0.down_proj.weight")).count(), 40, "{f}");
            }
            let (made, t16) = decoded(&config, &t).unwrap();
            // (mlx-vlm's tower is the release's, tensor for tensor, its one convolution turned back; GLM-5.3's conversion keeps its under the release's names)
            let l = l.unwrap();
            assert!(made.get("generation_config").is_none() && l.towers.is_empty(), "{f}");
            let tower = made.get("vision_config").and_then(|v| v.as_object()).is_some_and(|v| !v.is_empty());
            assert_eq!(tower, f.starts_with("MiniCPM-V") || f.starts_with("GLM"), "{f}");
            assert_eq!(l.turned.len(), usize::from(f.starts_with("MiniCPM-V")), "{f}");
            if let Some(release) = f.strip_suffix("-4bit").filter(|_| f.starts_with("MiniCPM-V")) {
                let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{release}.json"));
                let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
                let own = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
                let beside = |n: &str| !n.contains("language_model.") && n != "lm_head.weight";
                let want: BTreeMap<_, _> = own.rows.iter().filter(|r| beside(&r.name)).map(|r| (r.name.clone(), r.shape.clone())).collect();
                let got: BTreeMap<_, _> = t16.iter().filter(|x| beside(x.0)).map(|(n, x)| (n.clone(), x.1.clone())).collect();
                assert!(want.len() > 300 && got == want, "{f}: {} tensors of a tower, the release's {}", got.len(), want.len());
            }
            let have: std::collections::BTreeSet<String> = t16.into_keys().collect();
            let d = crate::runtime::describe::describe_held(&made, &have).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            d.check(&have, true).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
        }
    }
}
