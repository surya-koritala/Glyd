//! R17 (#238, glyd-engine/docs/design/one-kernel-build.md): the GPU library's host side, folded into the engine one family at a time, each
//! piece the same answer as the library's for every input (`foldcheck` compares them on a GPU, the library as the oracle).
//!
//! Folded so far, as `GpuOps` for `ffi::Lib` runs them:
//! - the packed products' way (glyd_gpu_mma_way, glyd_gpu_mma12_way: which kernel, or W decoded for a dense product, takes W [O, K] for M
//!   tokens on a GPU) and the GPU's code those ways are keyed by (glyd_gpu_gpu: compute capability plus a class by name). These are the
//!   measured per-GPU choices between Glyd's fused kernels and cuBLAS (V8a, #255: glyd-engine/docs/design/kernel-libraries.md);
//! - the paged KV cache's sizes (glyd_gpu_kv_leaf_bytes, _extra_bytes, _second_bytes), a page's image (glyd_gpu_kv_image_bytes) and its
//!   decode's workspace (glyd_gpu_kv_decode_workspace).
//!
//! Kernels, from the library's own source (gpu/glyd_gpu_kernels.h) in the engine's fatbin (kernels/fold.cu), launched here as the library's
//! host code launches them (the same grids, splits and workspaces, from the occupancy of the engine's own kernels):
//! - the mma layouts' unpacking and rows by id (glyd_gpu_mma_unpack, _mma_rows and the 12-bit layout's);
//! - the packed products (glyd_gpu_mma_linear, _mma12_linear): the step product to 64 tokens, the prompt kernel in its grid and stream-K
//!   forms, the 12-bit layout's route MID, and Hopper's TMA and wgmma routes;
//! - the experts' plan (glyd_gpu_moe_way) and products (glyd_gpu_mma_moe, _mma12_moe, _mma_moe_placed): the step products, which every
//!   call takes;
//! - the 12-bit KV pages: write, unpack, gather, the decode and prompt attention (and over a bf16 cache), and release, save and load;
//! - the lossless FP8 format: size, pack, unpack and its products (both layouts, the experts').
//!
//! A call the library refuses, a plan a development build's tuning variable asks for, and an AMD build go to the library still (each
//! function here says false and `ffi::Lib` calls it).

use crate::device::{Attr, CudaDevice as D, Device, TensorMap};
use crate::ffi::{err, Error, Kind, Pack, Result, Stream, Words};

/// The routes (glyd_gpu.h's GLYD_GPU_ROUTE_*): W decoded for the caller's dense product; the step product (to 64 tokens); the 12-bit layout's
/// staged product (cp.async, mma.sync); Hopper's TMA and wgmma product; the prompt kernel; DECODE with W decoded ahead beside the products
/// before it; the 12-bit prompt split over SMs set apart (opt-in); the step product with RTX 50's own tile (opt-in).
pub const ROUTE_DECODE: i32 = 0;
pub const ROUTE_GEMM: i32 = 1;
pub const ROUTE_MID: i32 = 2;
pub const ROUTE_WG: i32 = 3;
pub const ROUTE_BIG: i32 = 4;
pub const ROUTE_AHEAD: i32 = 5;
pub const ROUTE_SPLIT: i32 = 6;
pub const ROUTE_GEMM_CC12: i32 = 7;

/// A GPU's class (glyd_gpu.h's GLYD_GPU_*), added to its compute capability (major * 10 + minor) where that does not tell GPUs apart.
pub const GEFORCE: i64 = 1000;
pub const A10: i64 = 2000;
pub const L4: i64 = 3000;
pub const L40S: i64 = 4000;
pub const PCIE: i64 = 5000;
pub const GH200: i64 = 6000;
pub const H100: i64 = 7000;
/// The generations of a GPU's code (`generation`) that a table of measured classes names.
pub const ADA: i64 = 89;
pub const HOPPER: i64 = 90;
/// A flag in a GPU's code: its routes with SPLIT, which the caller runs (opt-in; the engine never sets it).
pub const WITH_SPLIT: i64 = 1 << 20;

/// The library's status for an argument it refuses (cudaErrorInvalidValue), with the library's words for it.
fn invalid(call: &str) -> Error {
    Error::of(Kind::of_status(1), format!("{call}: invalid argument (1)"))
}

/// The decode attention over a bf16 cache reads its keys and values 16 bytes a lane: a cache that does not begin on a 16-byte line is refused before anything is launched.
pub(crate) fn bf16_cache_on_a_line(kc: u64, vc: u64) -> Result<()> {
    for (what, at) in [("keys", kc), ("values", vc)] {
        if at % 16 != 0 {
            return Err(Error::of(Kind::of_status(1), format!("kv_decode_bf16: the cache's {what} begin {} bytes past a 16-byte line; the decode attention reads them 16 bytes at a time, so they must begin on one", at % 16)));
        }
    }
    Ok(())
}

/// Whether `word` is in `name` between characters that are not letters, digits or '_' (Python's `\bword\b` in ASCII).
fn has_word(name: &str, word: &str) -> bool {
    let part = |c: Option<u8>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_');
    let b = name.as_bytes();
    name.match_indices(word).any(|(i, _)| !part(i.checked_sub(1).map(|j| b[j])) && !part(b.get(i + word.len()).copied()))
}

/// The words of a GPU's name that the kernels' choices read, each as `kernel_set` spells it, in `gpu_class`'s order: "GeForce" in it; "A10" as a word (an A10,
/// not an A10G, A100 or A40); "L4" as one (not an L40S or L40); "L40S" as one; "PCIe" in any case (an A100 PCIe, an H100 PCIe); "GH200", "H100" and "NVL" as
/// words. `gpu_class` and the experts' `moe_gpu` read the name through this alone (the library's gpu_class and h100_gpu test the same words).
fn name_words(name: &str) -> [(&'static str, bool); 8] {
    [
        ("geforce", name.contains("GeForce")),
        ("a10", has_word(name, "A10")),
        ("l4", has_word(name, "L4")),
        ("l40s", has_word(name, "L40S")),
        ("pcie", name.to_ascii_lowercase().contains("pcie")),
        ("gh200", has_word(name, "GH200")),
        ("h100", has_word(name, "H100")),
        ("nvl", has_word(name, "NVL")),
    ]
}

/// A GPU's class by its name (glyd_gpu.h), from its words (`name_words`): GeForce, else A10, L4, L40S, PCIe, GH200, H100 but not an H100 NVL; else 0.
pub fn gpu_class(name: &str) -> i64 {
    let [geforce, a10, l4, l40s, pcie, gh200, h100, nvl] = name_words(name).map(|w| w.1);
    if geforce {
        GEFORCE
    } else if a10 {
        A10
    } else if l4 {
        L4
    } else if l40s {
        L40S
    } else if pcie {
        PCIE
    } else if gh200 {
        GH200
    } else if h100 && !nvl {
        H100
    } else {
        0
    }
}

/// The kernel set a GPU runs, and the launches it runs them in, as the engine's own recorded bits are keyed (a pin: `tests/logits/CASE.KEY[.LEVEL].json.gz`,
/// `tests/packs/nemotron-h-hb.KEY.json.gz`): all that the kernels' choices and launches read of the GPU. Its compute capability; each word of its name a choice
/// reads (`name_words`: GeForce Ada's stream-K prompt kernels, an L4's prompts decoded for cuBLAS, an A10's and an L40S's decoded ahead, Hopper's routes, the
/// experts' H100 settings); and its SMs, which the products' blocks and K splits are sized to (`per_sm`), and so the order of their sums. Kernel choice and sum
/// order follow from the layer's shape alone on these, so two GPUs of one key make the same bits and another key's bits are not this GPU's: an RTX 4080 SUPER is
/// sm89-geforce-80sm, an L4 sm89-l4-58sm, an A10 sm86-a10-72sm, an L40 sm89-142sm.
pub fn kernel_set(cc: (i32, i32), name: &str, sms: i32) -> String {
    let mut key = format!("sm{}{}", cc.0, cc.1);
    for (w, _) in name_words(name).into_iter().filter(|w| w.1) {
        key += &format!("-{w}");
    }
    key + &format!("-{sms}sm")
}

/// A GPU's code as the routes take it: its compute capability, major * 10 + minor, plus its class by name.
pub fn gpu_code(cc: (i32, i32), name: &str) -> i64 {
    (cc.0 * 10 + cc.1) as i64 + gpu_class(name)
}

/// The compute capability in a GPU's code, whatever its class by name.
pub(crate) fn generation(code: i64) -> i64 {
    code % 1000
}

/// Whether a GPU of this code and so many processors is a whole Hopper GPU: an H100 PCIe, the one of them that was measured, has 114, and a slice of a GPU has fewer.
pub(crate) fn whole_hopper(code: i64, sms: i64) -> bool {
    generation(code) == HOPPER && sms >= 114
}

/// Whether a GPU of this code and so many processors is a large GeForce card of the Ada generation: from an RTX 4080 SUPER's 80, the one that was measured, on.
pub(crate) fn large_geforce_ada(code: i64, sms: i64) -> bool {
    code == GEFORCE + ADA && sms >= 80
}

/// The processors and the bits of memory bus from which a card of the Ada generation is one of its largest chip: an L40S's, whose times the choices by chip (`by_chip`) are.
const LARGE_ADA_SMS: i64 = 142;
const LARGE_ADA_BUS: i64 = 384;

/// Whether a GPU of this code, so many processors and such a memory bus is a data-centre or workstation card with the largest chip of the Ada generation, by what it is and not by its name: an L40S, an L40, an RTX 6000
/// Ada. (GeForce cards are a class of their own, `large_geforce_ada`.)
pub(crate) fn large_ada(code: i64, sms: i64, bus: i64) -> bool {
    [ADA, L40S + ADA].contains(&code) && sms >= LARGE_ADA_SMS && bus >= LARGE_ADA_BUS
}

/// Whether the current GPU takes the choices of a decode step's few rows that belong to the largest Ada chip, whatever the card is called: a layer's experts in one launch, its shared expert in that launch too and the router's choice by the warp's reductions, all the bits of the launches they replace, and the gated residuals' mix by parts, whose sums are others in their last bits and no further from the release's (`mix_parts::rows_of`). (A development build's GLYD_ENGINE_BY_CHIP=0 leaves a card what its class by name has, for the time and the replies before and after.)
pub(crate) fn by_chip() -> Result<bool> {
    if crate::tune!("GLYD_ENGINE_BY_CHIP").as_deref() == Some("0") || !large_ada(this_gpu()?, sm_count()?, i64::MAX) {
        return Ok(false);
    }
    Ok(large_ada(this_gpu()?, sm_count()?, D::attribute(D::current_device()?, Attr::MemoryBus)?.into()))
}

/// Whether the current context's GPU is one that `class` says yes to, by its code and its processors.
pub(crate) fn here_is(class: impl Fn(i64, i64) -> bool) -> bool {
    this_gpu().and_then(|code| Ok(class(code, sm_count()?))).unwrap_or(false)
}

/// The current context's GPU, and the compute capability whose kernels and launches it takes: its own on NVIDIA's, on AMD's the generation they are built like
/// (`vendor::Side::like`; HIP's own numbers, 9.x to 12.x, are other NVIDIA GPUs'). Every choice in this file reads the GPU's number here alone.
fn current_cc() -> Result<(i32, (i32, i32))> {
    let dev = D::current_device()?;
    Ok((dev, (crate::vendor::here().like)((D::attribute(dev, Attr::CcMajor)?, D::attribute(dev, Attr::CcMinor)?))))
}

/// The current context's GPU's code (glyd_gpu_gpu).
pub fn current_gpu() -> Result<i32> {
    let (dev, cc) = current_cc()?;
    Ok(gpu_code(cc, &D::name(dev)?) as i32)
}

/// The routes' thresholds (the library's RouteMins), read once: from the environment in a development build (GLYD_WG_MIN, GLYD_WG_MAX,
/// GLYD_MID_MIN, GLYD_DEC_MIN, GLYD_SPLIT_MIN, GLYD_SPLIT_MAX, GLYD_SPLIT_SMS), GLYD_SPLIT_MIN alone in a release one, as the library's
/// development and release builds read them.
struct RouteMins {
    wg_min: i64,
    wg_max: i64,
    mid_min: i64,
    /// 0: unset.
    dec_min: i64,
    /// 0: unset, the GPU's; split_min negative: never.
    split_min: i64,
    split_max: i64,
    split_sms: i64,
}

/// A whole number as strtoll reads it in base 10 with nothing but spaces after it, within i64; else None.
fn whole(v: &str) -> Option<i64> {
    v.trim().parse().ok()
}

fn route_mins() -> &'static RouteMins {
    static T: std::sync::OnceLock<RouteMins> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let get = |v: Option<String>, fallback: i64| v.as_deref().and_then(whole).unwrap_or(fallback);
        let split_min = get(std::env::var("GLYD_SPLIT_MIN").ok(), 0);
        RouteMins {
            wg_min: get(crate::tune!("GLYD_WG_MIN"), 17),
            wg_max: get(crate::tune!("GLYD_WG_MAX"), 1024),
            mid_min: get(crate::tune!("GLYD_MID_MIN"), 17),
            dec_min: get(crate::tune!("GLYD_DEC_MIN"), 0),
            split_min,
            split_max: get(crate::tune!("GLYD_SPLIT_MAX"), 0),
            split_sms: get(crate::tune!("GLYD_SPLIT_SMS"), 0),
        }
    })
}

/// C's atoll: spaces, a sign, digits, the rest ignored; 0 where there are no digits.
fn atoll(v: &str) -> i64 {
    let s = v.trim_start();
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let n = digits.bytes().take_while(u8::is_ascii_digit).fold(0i64, |n, d| n.wrapping_mul(10).wrapping_add((d - b'0') as i64));
    if neg {
        n.wrapping_neg()
    } else {
        n
    }
}

/// The tiered layout's steps on Hopper by its TMA kernel (the route WG) to this many tokens: none until measured; GLYD_GPU_HT_MAX (a
/// development build, read at each call) up to 64.
fn tiered_wg_max() -> i64 {
    64.min(crate::tune!("GLYD_GPU_HT_MAX").map_or(0, |v| atoll(&v)))
}

/// A prompt decoded ahead from this many tokens: GeForce Ada's past 512 tiered and 1792 12-bit, an A10's from 512 and 640, an L40S's from
/// 1024 and 2048 (measured on each, gpu/glyd_gpu.cu); else never.
fn ahead_min(twelve: bool, gpu: i64) -> i64 {
    if gpu == L40S + 89 {
        return if twelve { 2048 } else { 1024 };
    }
    match gpu {
        g if g == GEFORCE + 89 => {
            if twelve {
                1793
            } else {
                513
            }
        }
        g if g == A10 + 86 => {
            if twelve {
                640
            } else {
                512
            }
        }
        _ => i64::MAX,
    }
}

/// A prompt decoded for cuBLAS, never fused, from this many tokens: the 12-bit layout from GLYD_DEC_MIN where set, else an A100's from
/// 769; an L4's from 896 tiered and 2560 12-bit (benchmarks/gpu/l4-routes-2026-09-29); else never.
fn dec_from(twelve: bool, gpu: i64, dec_min: i64) -> i64 {
    if twelve && dec_min != 0 {
        return dec_min;
    }
    if gpu == L4 + 89 {
        return if twelve { 2560 } else { 896 };
    }
    if twelve && gpu % 1000 == 80 {
        769
    } else {
        i64::MAX
    }
}

/// The route SPLIT's SMs for the decode (0: not the route): a 12-bit prompt on an A100 SXM from 769 to 4096 tokens (8192 for a matrix whose O
/// and K are both at least 5120), on a GH200 or an H100 SXM from 2048 to 8192 for such a matrix; only for a code with WITH_SPLIT
/// (benchmarks/gpu/option2-2026-09-29).
fn split_sms(twelve: bool, gpu: i64, o: i64, k: i64, m: i64) -> i64 {
    let t = route_mins();
    let code = gpu & !WITH_SPLIT;
    let cc = code % 1000;
    let (a100, hopper, large) = (code == 80, code == GH200 + 90 || code == H100 + 90, o >= 5120 && k >= 5120);
    if !twelve || gpu & WITH_SPLIT == 0 || k % 64 != 0 || t.split_min < 0 || cc < 80 {
        return 0;
    }
    let lo = if t.split_min != 0 {
        t.split_min
    } else if a100 {
        769
    } else if hopper && large {
        2048
    } else {
        i64::MAX
    };
    let hi = if t.split_max != 0 {
        t.split_max
    } else if a100 && !large {
        4096
    } else {
        8192
    };
    if m < lo || m > hi {
        return 0;
    }
    if t.split_sms != 0 {
        return t.split_sms;
    }
    if a100 {
        return if m < 1536 {
            12
        } else if m < 3072 {
            8
        } else {
            4
        };
    }
    if cc == 90 {
        return if m < 6144 { 12 } else { 4 };
    }
    12
}

fn route_for(twelve: bool, gpu: i64, o: i64, k: i64, m: i64) -> i32 {
    let t = route_mins();
    if split_sms(twelve, gpu, o, k, m) != 0 {
        return ROUTE_SPLIT;
    }
    let gpu = gpu & !WITH_SPLIT;
    let cc = gpu % 1000;
    let (a100, hopper, mid, k64) = (cc == 80, cc == 90, matches!(cc, 80 | 86 | 87 | 89), k % 64 == 0);
    if hopper && twelve && k64 && m >= t.wg_min && m <= t.wg_max {
        return ROUTE_WG;
    }
    if hopper && !twelve && k64 && m >= 1 && m <= tiered_wg_max() {
        return ROUTE_WG;
    }
    if mid && twelve && k64 && m >= t.mid_min && m <= if a100 { 128 } else { 64 } {
        return ROUTE_MID;
    }
    let (dec, ahead) = (dec_from(twelve, gpu, t.dec_min), ahead_min(twelve, gpu));
    if dec != i64::MAX && m >= dec {
        return ROUTE_DECODE;
    }
    if m <= 64 {
        return ROUTE_GEMM;
    }
    if ahead != i64::MAX && m >= ahead {
        return ROUTE_AHEAD;
    }
    if k64 && !hopper {
        ROUTE_BIG
    } else {
        ROUTE_DECODE
    }
}

/// The route the library takes W [o, k] for `m` tokens on the GPU of code `gpu`, in the 12-bit layout or the tiered (and block) ones
/// (glyd_gpu_mma_way, glyd_gpu_mma12_way).
pub fn route(gpu: i64, twelve: bool, o: i64, k: i64, m: i64) -> Result<i32> {
    if o < 1 || k < 1 || m < 0 {
        return Err(invalid("way"));
    }
    Ok(route_for(twelve, gpu, o, k, m))
}

/// The paged KV cache's geometry (the library's kvc): a page's tokens, a head-page's channels and its tiles' bytes, the chunks of the escape
/// pool a page's header names, the entries of a chunk, the decode workspace's counters.
const KV_D: i64 = 128;
const KV_TILE: i64 = 3072;
const KV_ND: i64 = 16;
const KV_CH: i64 = 64;
const KV_CNT_BYTES: i64 = 1 << 20;
/// `d` with this set: a tensor held in the keys' tile layout alone (glyd_gpu.h's GLYD_GPU_KV_ONE_STREAM).
const KV_ONE: i64 = 1 << 16;

fn kv_dim(d: i64) -> i64 {
    d & (KV_ONE - 1)
}

fn kv_shape_ok(h: i64, d: i64, a: i64) -> bool {
    let d = kv_dim(d);
    h >= 1 && (d == KV_D || d == 2 * KV_D || d == 4 * KV_D) && h * (d / KV_D) <= 32 && (0..=1023).contains(&a)
}

/// Bytes of a pool's bitmap and owners for `n` chunks or slabs (16-byte rows).
fn pool_head_bytes(n: i64) -> i64 {
    ((n + 31) / 32 + 3) / 4 * 16 + (n + 3) / 4 * 16
}

/// A page's bytes for `h` heads of `d` channels (and KV_ONE: one stream) with an arena of `a` entries (glyd_gpu_kv_leaf_bytes).
pub fn kv_page_bytes(h: i64, d: i64, a: i64) -> Result<i64> {
    if !kv_shape_ok(h, d, a) {
        return Err(invalid("kv_leaf_bytes"));
    }
    let heads = h * (kv_dim(d) / KV_D);
    let header = (16 * heads + 4 * (1 + KV_ND + a) + 127) & !127;
    Ok(header + heads * if d & KV_ONE != 0 { KV_TILE } else { 2 * KV_TILE })
}

/// The escape pool's bytes for `nchunks` chunks (glyd_gpu_kv_extra_bytes).
pub fn kv_escape_bytes(nchunks: i64) -> Result<i64> {
    if !(0..=1 << 30).contains(&nchunks) {
        return Err(invalid("kv_extra_bytes"));
    }
    Ok(pool_head_bytes(nchunks) + nchunks * KV_CH * 4)
}

/// The raw-slab pool's bytes for `nslabs` slabs of pages of `h` head-pages (glyd_gpu_kv_second_bytes).
pub fn kv_raw_bytes(nslabs: i64, h: i64) -> Result<i64> {
    if !(0..=1 << 30).contains(&nslabs) || !(1..=32).contains(&h) {
        return Err(invalid("kv_second_bytes"));
    }
    Ok(pool_head_bytes(nslabs) + nslabs * h * 2048)
}

/// A page's image for `h` heads of `d` channels with an arena of `a` entries (glyd_gpu_kv_image_bytes): the page's bytes, a place for each chunk of the escape
/// pool its header can name, and its raw slab's.
pub fn kv_image_bytes(h: i64, d: i64, a: i64) -> Result<i64> {
    let page = kv_page_bytes(h, d, a).map_err(|_| invalid("kv_image_bytes"))?;
    Ok(page + KV_ND * KV_CH * 4 + h * (kv_dim(d) / KV_D) * 2048)
}

/// The decode attention's workspace for `b` sequences of `h` kv heads of `g` query heads each, heads of `d` channels, split `splits` ways
/// (glyd_gpu_kv_decode_workspace): the counters, then each split's partial outputs and their two sums.
pub fn kv_decode_workspace(b: i64, h: i64, g: i64, d: i64, splits: i64) -> Result<usize> {
    if b < 1 || d & KV_ONE != 0 || !kv_shape_ok(h, d, 0) || !(1..=8).contains(&g) || !(1..=65535).contains(&splits) || b * h > KV_CNT_BYTES / 4 {
        return Err(invalid("kv_decode_workspace"));
    }
    Ok((KV_CNT_BYTES + (kv_ml_floats(b * h * splits * g) + b * h * splits * g * d) * 4) as usize)
}

/// The partials' maxima and sums (two floats each) after the decode workspace's counters, rounded up to 16 bytes: the partial outputs after them are read
/// as float4 (kv_ml_floats in glyd_gpu.cu).
fn kv_ml_floats(partials: i64) -> i64 {
    (partials * 2 + 3) / 4 * 4
}

/// The layouts' numbers in a pack's first tier word's top byte (glyd_gpu.cu).
const TIERED_TAG: u32 = 2;
const TIERED_V1_TAG: u32 = 0xFF;
const COMPACT_TAG: u32 = 3;
const INT6_TAG: u32 = 4;
const INT5_TAG: u32 = 5;
const INT4_TAG: u32 = 6;
const INT3_TAG: u32 = 7;
const INT4H_TAG: u32 = 13;
const FP4_TAG: u32 = 14;
const FP4R_TAG: u32 = 15;
/// A GGUF file's blocks held at their own size (src/gguf_held.rs; gpu/glyd_gpu_kernels.h's Gguf): the engine's own kernels' alone, the library reads none.
pub(crate) const GGUF_TAG: u32 = 16;
/// A release's NVFP4 or MXFP4 matrix as released (src/fp4_held.rs): read by kernels/fp4_blocks.cu alone, by none of the library's.
pub(crate) const FP4B_TAG: u32 = 17;

/// A pack's layout as the library's unpack reads its words (glyd_gpu_mma_unpack: TieredV1's number first, then int6_words ... tiered_words in that
/// order; glyd_gpu_mma12_unpack: nib12), with what the engine's kernel of it takes besides the pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unpacker {
    /// The layout of v0.27 and before (no product reads it; the engine refuses such a pack at load): the library's kernel.
    V1,
    Int6,
    Int5,
    Int4,
    Int4H(u32),
    Fp4,
    Fp4R {
        ks: u32,
        mg: u32,
        sh: u32,
    },
    /// A GGUF file's blocks, the division as Fp4R's.
    Gguf {
        ks: u32,
        mg: u32,
        sh: u32,
    },
    /// A release's FP4 blocks, whose products round their input too (`blocks_linear`, `blocks_moe`): no other kernel reads them.
    Fp4Blocks(crate::fp4_held::Form),
    Int3,
    Compact,
    Tiered,
    /// The 12-bit layout: its high bytes' base in each byte, and the exceptions a step decodes in registers (GLYD_GPU_XMAX).
    Twelve {
        hb4: u32,
        xmax: i32,
    },
}

/// The division by the steps of a row block of K columns as a multiply-high (glyd_gpu.cu fp4r_fmt): (ks, mg, sh) with l = ceil(log2 ks) (1 at least),
/// mg = 2^32 (2^l - ks) / ks + 1, sh = l - 1.
fn by_steps(k: i64) -> (u32, u32, u32) {
    let ks = (k / 16) as u64;
    let mut l = 1u32;
    while (1u64 << l) < ks {
        l += 1;
    }
    (ks as u32, ((((1u64 << l) - ks) << 32) / ks + 1) as u32, l - 1)
}

fn fp4r(k: i64) -> Unpacker {
    let (ks, mg, sh) = by_steps(k);
    Unpacker::Fp4R { ks, mg, sh }
}

fn gguf(k: i64) -> Unpacker {
    let (ks, mg, sh) = by_steps(k);
    Unpacker::Gguf { ks, mg, sh }
}

/// The words of a pack as the library reads them for its unpack; refused where it refuses them (a block layout whose K is not a multiple of 32 or whose
/// buffers are not aligned, an Int4H base outside 1-239, a 12-bit base past 120, a layout number it does not know).
pub fn unpacker(w: &Pack) -> Result<Unpacker> {
    let k = w.cols;
    match w.words {
        Words::Tiered { blocks, tiers, .. } => {
            let (d16, s16) = (w.data % 16 == 0, blocks % 16 == 0);
            let block = |ok: bool, u: Unpacker| if k % 32 != 0 || !ok { Err(invalid("unpack")) } else { Ok(u) };
            match tiers[0] >> 24 {
                TIERED_V1_TAG => Ok(Unpacker::V1),
                INT6_TAG => block(d16 && s16, Unpacker::Int6),
                INT5_TAG => block(d16 && s16, Unpacker::Int5),
                INT4_TAG => block(d16 && s16, Unpacker::Int4),
                INT4H_TAG => block(d16 && s16 && (1..=239).contains(&tiers[1]), Unpacker::Int4H(tiers[1])),
                FP4_TAG => block(d16 && blocks % 8 == 0, Unpacker::Fp4),
                FP4R_TAG => block(d16 && s16 && k / 16 <= 0x7FFF_FFFF, fp4r(k)),
                GGUF_TAG => block(d16 && s16 && k / 16 <= 0x7FFF_FFFF, gguf(k)),
                FP4B_TAG => match crate::fp4_held::Form::of_word(tiers[1]) {
                    Some(form) => block(d16 && s16 && crate::fp4_held::takes(w.rows as usize, k as usize), Unpacker::Fp4Blocks(form)),
                    None => Err(invalid("unpack")),
                },
                INT3_TAG => block(d16 && s16, Unpacker::Int3),
                COMPACT_TAG => Ok(Unpacker::Compact),
                TIERED_TAG => Ok(Unpacker::Tiered),
                _ => Err(invalid("unpack")),
            }
        }
        Words::Twelve { sym, .. } => {
            let xmax = crate::tune!("GLYD_GPU_XMAX").map_or(4, |v| atoll(&v)).clamp(0, 64) as i32;
            if sym[0] <= 120 {
                return Ok(Unpacker::Twelve { hb4: sym[0] * 0x0101_0101, xmax });
            }
            let hb = sym[0] & 0xFF;
            if sym[0] != hb * 0x0101_0101 || hb > 120 || sym[1..] != [0, 0, 0] {
                return Err(invalid("unpack"));
            }
            Ok(Unpacker::Twelve { hb4: sym[0], xmax })
        }
    }
}

/// Whether the engine runs its own kernels for the operations folded so far: a build with kernels, unless a development build's GLYD_ENGINE_FOLD=lib
/// asks for the library's (the old path, for a comparison).
pub fn on() -> bool {
    !cfg!(no_kernels) && crate::tune!("GLYD_ENGINE_FOLD").as_deref() != Some("lib")
}

/// Rows [row0, row0 + rows) of W back to bf16 into `out` [rows, cols] (both multiples of 64) by the engine's kernel of W's layout (`unpacker`), on `cs`: a
/// warp a step, blocks of 256 threads, as glyd_gpu_mma_unpack launches its own (mma_unpack_run, no warps given).
///
/// # Safety
/// As `GpuOps::unpack`; a context with the engine's module is current (a `Dev` opened it).
pub unsafe fn unpack(u: Unpacker, w: &Pack, row0: i64, rows: i64, out: u64, cs: Stream) -> Result<()> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    if row0 % 64 != 0 || rows % 64 != 0 {
        return Err(invalid("unpack"));
    }
    let grid = (rows / 64 * (w.cols / 16) * 32 + 255) / 256;
    if grid < 1 || grid > u32::MAX as i64 {
        return Err(Error::of(Kind::of_status(9), "unpack: invalid configuration argument (9)"));
    }
    let (g, b, k) = ([grid as u32, 1, 1], [256u32, 1, 1], w.cols);
    match (u, w.words) {
        (Unpacker::Tiered, Words::Tiered { blocks, block_base, tiers: t }) => {
            launch!(here::<kt::fold_unpack_tiered>()?, g, b, cs; w.data, blocks, block_base, t[0], t[1], t[2], k, row0, rows, out)
        }
        (Unpacker::Compact, Words::Tiered { blocks, block_base, tiers: t }) => {
            launch!(here::<kt::fold_unpack_compact>()?, g, b, cs; w.data, blocks, block_base, t[0], t[1], t[2], k, row0, rows, out)
        }
        (Unpacker::Int6, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_unpack_int6>()?, g, b, cs; w.data, blocks, k, row0, rows, out),
        (Unpacker::Int5, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_unpack_int5>()?, g, b, cs; w.data, blocks, k, row0, rows, out),
        (Unpacker::Int4, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_unpack_int4>()?, g, b, cs; w.data, blocks, k, row0, rows, out),
        (Unpacker::Int4H(base), Words::Tiered { blocks, .. }) => {
            launch!(here::<kt::fold_unpack_int4h>()?, g, b, cs; w.data, blocks, base, k, row0, rows, out)
        }
        (Unpacker::Fp4, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_unpack_fp4>()?, g, b, cs; w.data, blocks, k, row0, rows, out),
        (Unpacker::Fp4R { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            launch!(here::<kt::fold_unpack_fp4r>()?, g, b, cs; w.data, blocks, ks, mg, sh, k, row0, rows, out)
        }
        (Unpacker::Gguf { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            launch!(here::<kt::fold_unpack_gguf>()?, g, b, cs; w.data, blocks, ks, mg, sh, k, row0, rows, out)
        }
        (Unpacker::Int3, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_unpack_int3>()?, g, b, cs; w.data, blocks, k, row0, rows, out),
        (Unpacker::Twelve { hb4, xmax }, Words::Twelve { exc, exc_base, .. }) => {
            launch!(here::<kt::fold_unpack_twelve>()?, g, b, cs; w.data, exc, exc_base, hb4, xmax, k, row0, rows, out)
        }
        (u, _) => crate::ffi::err(format!("unpack: {u:?} has no kernel of the engine's for these words")),
    }
}

/// Rows `ids` [n] (int64 on the device) of W into `out` [n, cols] bf16 by the engine's kernel of W's layout (`unpacker`), on `cs`: a warp a (row, step),
/// blocks of 256 threads, as glyd_gpu_mma_rows and _mma12_rows launch their own (mma_rows_run). False where the library takes the call: arguments it
/// refuses (the layout of v0.27 and before among them), with its own words for them.
///
/// # Safety
/// As `Lib::rows`; a context with the engine's module is current.
pub unsafe fn rows(w: &Pack, ids: u64, n: i64, out: u64, cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let Ok(u) = unpacker(w) else { return Ok(false) };
    let (k, r) = (w.cols, w.rows);
    if matches!(u, Unpacker::Fp4Blocks(_)) {
        return crate::ffi::err("a release's FP4 blocks have no kernel that reads rows by id");
    }
    if u == Unpacker::V1 || k < 16 || k % 16 != 0 || r < 0 || r % 64 != 0 || n < 0 || ((ids == 0 || out == 0) && n != 0) {
        return Ok(false);
    }
    let warps = n * (k / 16);
    if warps == 0 {
        return Ok(true);
    }
    if (warps + 7) / 8 >= 1 << 31 {
        return Ok(false);
    }
    let (g, b) = ([((warps + 7) / 8) as u32, 1, 1], [256u32, 1, 1]);
    match (u, w.words) {
        (Unpacker::Tiered, Words::Tiered { blocks, block_base, tiers: t }) => {
            launch!(here::<kt::fold_rows_tiered>()?, g, b, cs; w.data, blocks, block_base, t[0], t[1], t[2], k, r, ids, n, out)
        }
        (Unpacker::Compact, Words::Tiered { blocks, block_base, tiers: t }) => {
            launch!(here::<kt::fold_rows_compact>()?, g, b, cs; w.data, blocks, block_base, t[0], t[1], t[2], k, r, ids, n, out)
        }
        (Unpacker::Int6, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_int6>()?, g, b, cs; w.data, blocks, k, r, ids, n, out),
        (Unpacker::Int5, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_int5>()?, g, b, cs; w.data, blocks, k, r, ids, n, out),
        (Unpacker::Int4, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_int4>()?, g, b, cs; w.data, blocks, k, r, ids, n, out),
        (Unpacker::Int4H(base), Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_int4h>()?, g, b, cs; w.data, blocks, base, k, r, ids, n, out),
        (Unpacker::Fp4, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_fp4>()?, g, b, cs; w.data, blocks, k, r, ids, n, out),
        (Unpacker::Fp4R { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            launch!(here::<kt::fold_rows_fp4r>()?, g, b, cs; w.data, blocks, ks, mg, sh, k, r, ids, n, out)
        }
        (Unpacker::Gguf { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            launch!(here::<kt::fold_rows_gguf>()?, g, b, cs; w.data, blocks, ks, mg, sh, k, r, ids, n, out)
        }
        (Unpacker::Int3, Words::Tiered { blocks, .. }) => launch!(here::<kt::fold_rows_int3>()?, g, b, cs; w.data, blocks, k, r, ids, n, out),
        (Unpacker::Twelve { hb4, xmax }, Words::Twelve { exc, exc_base, .. }) => {
            launch!(here::<kt::fold_rows_twelve>()?, g, b, cs; w.data, exc, exc_base, hb4, xmax, k, r, ids, n, out)
        }
        _ => return Ok(false),
    }?;
    Ok(true)
}

/// The plan of `pairs` pairs sorted by their experts' ids (glyd_gpu_moe_way, `GpuOps::moe_way`) by the engine's kernels, as the library launches its own: from
/// GLYD_GPU_ROUTE_MIN pairs (512; a development build reads it, 0 or less: never) one block of up to 32 warps, its counts a warp an expert in 48 KiB of
/// shared memory (at least 8 warps), else the one warp.
///
/// # Safety
/// As `GpuOps::moe_way`; a context with the engine's module is current.
pub unsafe fn moe_way(ids: u64, pairs: i64, experts: i64, plan: u64, cs: Stream) -> Result<()> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let (p, e) = (pairs, experts);
    if p < 0 || p >= (1i64 << 31) - 2 * e || !(1..=12288).contains(&e) {
        return Err(invalid("moe_way"));
    }
    let min_pairs = crate::tune!("GLYD_GPU_ROUTE_MIN").map_or(512, |v| atoll(&v));
    let nw = 32.min((48 * 1024 / 4) / e - 1).min((p + 31) / 32);
    if min_pairs > 0 && p >= min_pairs && nw >= 8 {
        launch!(here::<kt::fold_moe_route_block>()?, [1, 1, 1], [(32 * nw) as u32, 1, 1], smem ((nw * e + e) * 4) as u32, cs; ids, p, e as i32, plan)
    } else {
        launch!(here::<kt::fold_moe_route>()?, [1, 1, 1], [32, 1, 1], smem (e * 4) as u32, cs; ids, p, e as i32, plan)
    }
}

/// A development build's integer tuning variable as the library reads it (TUNING_INT: atoll of the variable, read at each call; a release build: the
/// fallback).
fn tuned(v: Option<String>, fallback: i64) -> i64 {
    v.map_or(fallback, |v| atoll(&v))
}

/// The step product's kernel for a launch (mma_gemm_run's choice): the layout's mma_gemm_kernel for MT tiles of 16 tokens, or the tiered layout's step loop
/// (`true`: W as the A operand, to 8 tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepK {
    Mt(u32),
    Tiered(bool),
}

/// mma_gemm_run's kernel for W of layout `u` (K its columns) and `m` tokens, as the library chooses with no tuning variable set; None where a variable
/// asks for a kernel not folded yet (GLYD_GPU_TMID's tiered_mid_run, the 12-bit layout's GLYD_GPU_PATCH_B and GLYD_GPU_PFD loops).
fn step_plan(u: Unpacker, k: i64, m: i64) -> Option<StepK> {
    if u == Unpacker::Tiered {
        let (mid, mt2) = (tuned(crate::tune!("GLYD_GPU_TMID"), 0), tuned(crate::tune!("GLYD_GPU_TMT2"), 0));
        if mid > 0 && m >= mid && k % 64 == 0 {
            return None;
        }
        if mt2 > 0 && m >= mt2 && m <= 32 {
            return Some(StepK::Mt(2));
        }
        if m <= 16 && tuned(crate::tune!("GLYD_GPU_STEP"), 1) != 0 {
            return Some(StepK::Tiered(m <= 8));
        }
    }
    if matches!(u, Unpacker::Twelve { .. }) && (tuned(crate::tune!("GLYD_GPU_PATCH_B"), 0) != 0 || pfd() > 0) {
        return None;
    }
    Some(StepK::Mt(if m <= 16 {
        1
    } else if m <= 32 {
        2
    } else {
        4
    }))
}

/// GLYD_GPU_PFD (0-16): the steps the 12-bit layout's small-M product asks of L2 ahead, which every step kernel is given (step_opts().pfd).
fn pfd() -> i32 {
    tuned(crate::tune!("GLYD_GPU_PFD"), 0).clamp(0, 16) as i32
}

/// The kernel's name in the engine's module (kernels/fold.cu), its threads and its dynamic shared memory (mma_gemm_mt's and step_launch's).
fn step_kernel(u: Unpacker, p: StepK) -> Option<(&'static str, u32, u32)> {
    const S2_BYTES: u32 = 1040;
    let name = match p {
        StepK::Tiered(true) => "fold_step_tiered_w",
        StepK::Tiered(false) => "fold_step_tiered_x",
        StepK::Mt(mt) => {
            let names: [&'static str; 3] = match u {
                Unpacker::Tiered => ["fold_gemm_tiered_1", "fold_gemm_tiered_2", "fold_gemm_tiered_4"],
                Unpacker::Compact => ["fold_gemm_compact_1", "fold_gemm_compact_2", "fold_gemm_compact_4"],
                Unpacker::Int6 => ["fold_gemm_int6_1", "fold_gemm_int6_2", "fold_gemm_int6_4"],
                Unpacker::Int5 => ["fold_gemm_int5_1", "fold_gemm_int5_2", "fold_gemm_int5_4"],
                Unpacker::Int4 => ["fold_gemm_int4_1", "fold_gemm_int4_2", "fold_gemm_int4_4"],
                Unpacker::Int4H(_) => ["fold_gemm_int4h_1", "fold_gemm_int4h_2", "fold_gemm_int4h_4"],
                Unpacker::Fp4 => ["fold_gemm_fp4_1", "fold_gemm_fp4_2", "fold_gemm_fp4_4"],
                Unpacker::Fp4R { .. } => ["fold_gemm_fp4r_1", "fold_gemm_fp4r_2", "fold_gemm_fp4r_4"],
                Unpacker::Gguf { .. } => ["fold_gemm_gguf_1", "fold_gemm_gguf_2", "fold_gemm_gguf_4"],
                Unpacker::Int3 => ["fold_gemm_int3_1", "fold_gemm_int3_2", "fold_gemm_int3_4"],
                Unpacker::Twelve { .. } => ["fold_gemm_twelve_1", "fold_gemm_twelve_2", "fold_gemm_twelve_4"],
                Unpacker::V1 | Unpacker::Fp4Blocks(_) => return None,
            };
            names[(mt / 2) as usize]
        }
    };
    let table = !matches!(u, Unpacker::Twelve { .. });
    Some(match p {
        StepK::Mt(mt) => (name, 256, 4 * mt * 16 * 65 * 4 + if table { 8 * S2_BYTES } else { 0 }),
        StepK::Tiered(sw) => (name, 128, 4 * if sw { 8 } else { 16 } * 65 * 4 + 4 * S2_BYTES),
    })
}

/// The blocks an SM holds of an engine kernel at `threads` and `smem` in the current context, and the GPU's SMs (the library's per_sm and sm_count),
/// asked once a context.
fn per_sm(name: &'static str, threads: u32, smem: u32) -> Result<(i64, i64)> {
    per_sm_most(name, threads, smem, smem)
}

/// `per_sm` with the kernel's shared memory allowed to `most` bytes first (the FP8 products: their 64 tokens' size, asked at each count's), asked once a
/// context and size. The driver keeps one limit a kernel, so a smaller size that is asked for later leaves it where it is (`raised`): the launches of a larger one go on.
pub(crate) fn per_sm_most(name: &'static str, threads: u32, smem: u32, most: u32) -> Result<(i64, i64)> {
    type Seen = std::sync::Mutex<std::collections::HashMap<(usize, &'static str, u32), (i64, i64)>>;
    static SEEN: std::sync::OnceLock<Seen> = std::sync::OnceLock::new();
    let ctx = D::current()? as usize;
    let seen = SEEN.get_or_init(Default::default);
    if let Some(&v) = seen.lock().unwrap_or_else(|e| e.into_inner()).get(&(ctx, name, smem)) {
        return Ok(v);
    }
    let k = crate::dev::here_named(name)?;
    {
        static ALLOWED: std::sync::Mutex<std::collections::BTreeMap<(usize, &'static str), u32>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
        let mut allowed = ALLOWED.lock().unwrap_or_else(|e| e.into_inner());
        k.allow_smem(raised(&mut allowed, (ctx, name), most.max(smem)))?;
    }
    let v = (k.blocks_per_sm_allowed(threads, smem)?, (D::attribute(D::current_device()?, Attr::Sms)? as i64).max(1));
    seen.lock().unwrap_or_else(|e| e.into_inner()).insert((ctx, name, smem), v);
    Ok(v)
}

/// The limit of `kernel`'s shared memory once `bytes` are asked for: the most that ever were.
fn raised<K: Ord>(limits: &mut std::collections::BTreeMap<K, u32>, kernel: K, bytes: u32) -> u32 {
    let limit = limits.entry(kernel).or_default();
    *limit = bytes.max(*limit);
    *limit
}

/// The current context's GPU's code (`current_gpu`), read once a device.
pub(crate) fn this_gpu() -> Result<i64> {
    static CODES: [std::sync::atomic::AtomicI64; 64] = [const { std::sync::atomic::AtomicI64::new(0) }; 64];
    let dev = D::current_device()?;
    let slot = CODES.get(dev as usize);
    if let Some(c) = slot.map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).filter(|&c| c > 0) {
        return Ok(c - 1);
    }
    let code = current_gpu()? as i64;
    if let Some(c) = slot {
        c.store(code + 1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(code)
}

/// A cut of K that is every unit of rows' own (`even_parts`): the stages a block has at least, what starting a block takes in stages, and the blocks a product is
/// cut in at most past one a unit (they are what its workspace holds: `even_room`).
#[derive(Clone, Copy)]
struct Even {
    least: i64,
    start: i64,
    most: i64,
}

/// The step product's (a stage: a step of 16 columns).
const EVEN_STEP: Even = Even { least: 32, start: 4, most: 1280 };
/// The blocks of one launch of the prompt product whose parts are added up after it, at most (`tile_parts`): what its workspace holds.
const TILE_BLOCKS: i64 = 320;

/// The parts K is cut in for a unit of rows (of `units` in the whole matrix, `stages` a unit) where a product's sums are the matrix's own (`even`), every unit's
/// the same: those the whole matrix takes the least time in on a GPU that runs `cap` blocks of the kernel at once, the blocks past them in waves that follow; of
/// two as fast, the more. Of the matrix's shape and the GPU's model and nothing else: not of the rows of the matrix that this GPU holds, so a slice of the
/// rows across GPUs of one model adds a row's products in the order the whole matrix does on one.
fn even_parts(units: i64, stages: i64, cap: i64, e: Even) -> i64 {
    let units = units.max(1);
    (1..=(stages / e.least).max(1))
        .take_while(|q| *q == 1 || units * q <= e.most)
        .min_by_key(|q| ((units * q + cap - 1) / cap.max(1) * ((stages + q - 1) / q + e.start), -q))
        .unwrap_or(1)
}

/// The parts K is cut in for a unit of rows by the prompt product, of the matrix's shape and the GPU's model as `even_parts`' are: as many as keep a tile of 128 tokens
/// to the blocks the GPU runs at once. Starting a block takes the time of about five stages, so a tile in two waves is slower than one that leaves a part of the GPU
/// idle, and what one tile leaves idle the next one of the launch takes (`tile_rows`).
fn tile_parts(units: i64, stages: i64, cap: i64) -> i64 {
    (cap.min(TILE_BLOCKS) / units.max(1)).clamp(1, (stages / 4).max(1))
}

/// The most parts `even_parts` gives a matrix of `units` on any GPU.
fn even_most(units: i64, stages: i64, e: Even) -> i64 {
    (e.most / units.max(1)).clamp(1, (stages / e.least).max(1))
}

/// A step kernel's launch: its name, a block's threads and dynamic shared memory, the blocks, and the workspace in bytes.
type StepGrid = (&'static str, u32, u32, i64, usize);

/// The step product's blocks and workspace for W [o, k] of layout `u`, `m` tokens, kernel `p` (mma_gemm_mt and step_launch: as many blocks as fit at once,
/// but at least 32 steps a block; their parts and the row blocks' sums, [blocks + o / 64][m][64] floats). `even`: the whole matrix's rows, where its K is cut
/// alike in every row block (`even_parts`; the blocks past those that fit at once wait for a place).
fn step_grid(u: Unpacker, p: StepK, o: i64, k: i64, m: i64, even: Option<i64>) -> Result<Option<StepGrid>> {
    let Some((name, threads, smem)) = step_kernel(u, p) else { return Ok(None) };
    let (per, sms) = per_sm(name, threads, smem)?;
    if let Some(whole) = even {
        let (rb, q) = (o / 64, even_parts(whole / 64, k / 16, per * sms, EVEN_STEP));
        // (a row block in one part has its sums in no workspace)
        let bytes = if q > 1 { ((rb * q + rb) * m * 64 * 4) as usize } else { 0 };
        return Ok(Some((name, threads, smem, (rb * q).max(1), bytes)));
    }
    let (rb, total) = (o / 64, o / 64 * (k / 16));
    let nb = (per * sms).min(total / 32).max(1);
    Ok(Some((name, threads, smem, nb, ((nb + rb) * m * 64 * 4) as usize)))
}

/// The step product's launches for `m` tokens: the tokens of one, and every one's kernel. One launch of them all, or where a block has 64 KiB of shared memory at
/// most (`small`; the kernel for 64 tokens takes 73 with the warps' tables) 32 tokens at a time, the last too by the 32-token kernel where 16 or fewer are left for
/// it: that one adds up a row in the order the launch before does, so a row's bits do not turn on where the product was cut (48 tokens' last 16 are what they are
/// in 64). More than 64 tokens (`step_ok`: a K no prompt kernel takes) are cut in the same way, 64 at a time. None where the engine has no kernel of the layout.
fn step_launches(u: Unpacker, k: i64, m: i64, small: bool) -> Option<(i64, StepK)> {
    let one = m.min(if small { 32 } else { 64 });
    Some((one, step_plan(u, k, one)?))
}

/// `step_launches`, by the kernel for `like` tokens where that is more than there are: a row's bits are then the same at every number of tokens up to `like` (the blocks' shares are a matter of the kernel and the matrix alone).
fn step_launches_like(u: Unpacker, k: i64, m: i64, like: i64, small: bool) -> Option<(i64, StepK)> {
    Some((step_launches(u, k, m, small)?.0, step_launches(u, k, m.max(like), small)?.1))
}

/// The workspace the step product takes for `m` tokens (`step_grid`'s bytes for its first launch, which has the most tokens); None: no kernel of the layout here.
fn step_need(u: Unpacker, o: i64, k: i64, m: i64, even: Option<i64>) -> Result<Option<usize>> {
    let Some((one, p)) = step_launches(u, k, m, crate::dev::smem64()) else { return Ok(None) };
    Ok(step_grid(u, p, o, k, one, even)?.map(|g| g.4))
}

/// The parts K is cut in for every row block of W where the product of `m` tokens is the step product's and all of its row blocks are cut alike, a block a part (`even`: with K cut
/// as the whole matrix's, `even_linear`'s for a decode step's rows; else as `linear` has it). None: another product, or row blocks cut unlike each other.
pub(crate) fn step_parts(w: &Pack, m: i64, even: bool) -> Result<Option<i64>> {
    let (o, k) = (w.rows, w.cols);
    let Ok(u) = unpacker(w) else { return Ok(None) };
    let steps = |even| -> Result<Option<i64>> {
        let Some((one, p)) = step_launches(u, k, m, crate::dev::smem64()) else { return Ok(None) };
        let (Some(grid), rb, ks) = (step_grid(u, p, o, k, one, even)?, o / 64, k / 16) else { return Ok(None) };
        let q = grid.3 / rb;
        Ok((one >= m && q > 0 && q * rb == grid.3 && ks % q == 0).then_some(q))
    };
    if !on() || u == Unpacker::V1 || !(1..=if even { ROW_MOST } else { 64 }).contains(&m) || !step_ok(o, k, m) {
        return Ok(None);
    }
    if even {
        return steps(Some(o));
    }
    let Some(r) = this_route(w.is_twelve(), o, k, m)? else { return Ok(None) };
    if way(u, r, o, k, m) == Some(Way::Step) {
        steps(None)
    } else {
        Ok(None)
    }
}

/// The route the library takes W [o, k] (the 12-bit layout or not) for `m` tokens on this GPU (route_for, as mma_linear_run asks it); None in an AMD build
/// (the library's own path there) or where it refuses the shape.
fn this_route(twelve: bool, o: i64, k: i64, m: i64) -> Result<Option<i32>> {
    if m < 0 {
        return Ok(None);
    }
    Ok(route(this_gpu()?, twelve, o, k, m).ok())
}

/// Whether the step product (mma_gemm_run) takes W [o, k] for `m` tokens: rows a multiple of 64, columns of 16, 0 to 64 tokens; any number of them where K is no
/// multiple of 64, which no prompt kernel takes (64 at a time: `step_launches`).
fn step_ok(o: i64, k: i64, m: i64) -> bool {
    o % 64 == 0 && k % 16 == 0 && m >= 0 && (m <= 64 || k % 64 != 0)
}

/// The engine's product that runs a route (`way`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// `step_linear`
    Step,
    /// `mid12_linear`
    Mid,
    /// `wg_linear`
    Wg,
    /// `prompt_linear`
    Prompt,
}

/// The engine's product for W [o, k] of layout `u`, `m` tokens and route `r`; None: a shape neither the engine nor the library takes.
fn way(u: Unpacker, r: i32, o: i64, k: i64, m: i64) -> Option<Way> {
    let twelve = matches!(u, Unpacker::Twelve { .. });
    match r {
        ROUTE_GEMM => Some(Way::Step),
        ROUTE_MID if twelve => Some(Way::Mid),
        ROUTE_MID | ROUTE_WG if !twelve && u != Unpacker::Tiered && m <= 64 => Some(Way::Step),
        ROUTE_WG => Some(Way::Wg),
        ROUTE_DECODE | ROUTE_AHEAD | ROUTE_SPLIT | ROUTE_BIG if k % 64 == 0 => Some(Way::Prompt),
        // (a prompt's tokens by a matrix of K a multiple of 16 alone)
        ROUTE_DECODE | ROUTE_AHEAD | ROUTE_SPLIT | ROUTE_BIG => Some(Way::Step),
        _ => None,
    }
    .filter(|w| if *w == Way::Step { step_ok(o, k, m) } else { o % 64 == 0 })
}

/// The workspace of layout `u`'s product of W [o, k] for `m` tokens by route `r` (mma_linear_run's need); None: the library's (a route or plan not folded,
/// a call it refuses).
fn product_need(u: Unpacker, r: i32, o: i64, k: i64, m: i64) -> Result<Option<usize>> {
    match way(u, r, o, k, m) {
        Some(Way::Step) => step_need(u, o, k, m, None),
        Some(Way::Mid) => Ok(mid12_runs(o, k, m)?.map(|(_, need)| need)),
        Some(Way::Wg) => wg_need(u, o, k, m),
        Some(Way::Prompt) => Ok(prompt_run(u, o, k, m, None)?.map(|r| r.bytes)),
        None => Ok(None),
    }
}

/// `GpuOps::linear_workspace` by the engine's plans where every layout's product of that size is the engine's (glyd_gpu_mma_linear_workspace: the most of
/// the tiered, compact, Int6, Int5, Int4 and Int3 layouts' workspaces; glyd_gpu_mma12_linear_workspace: the 12-bit layout's); None: the library's.
pub fn linear_workspace(twelve: bool, o: i64, k: i64, m: i64) -> Result<Option<usize>> {
    let Some(r) = this_route(twelve, o, k, m)? else { return Ok(None) };
    let layouts: &[Unpacker] = if twelve {
        &[Unpacker::Twelve { hb4: 0, xmax: 4 }]
    } else {
        &[Unpacker::Tiered, Unpacker::Compact, Unpacker::Int6, Unpacker::Int5, Unpacker::Int4, Unpacker::Int3]
    };
    let mut most = 0;
    for &u in layouts {
        let Some(bytes) = product_need(u, r, o, k, m)? else { return Ok(None) };
        most = most.max(bytes);
    }
    // (a GGUF file's blocks, where this process holds some: a shape no product of theirs takes is none's)
    if !twelve && k % 32 == 0 && crate::gguf_held::any() {
        most = most.max(product_need(gguf(k), r, o, k, m)?.unwrap_or(0));
    }
    // (a release's FP4 blocks, where this process holds some: their product's rounded input)
    if !twelve && crate::fp4_held::any() {
        most = most.max(blocks_room(m, k));
    }
    Ok(Some(most))
}

/// The workspace a product by a release's FP4 blocks takes for `rows` rows of `cols` columns, in either form: the rows rounded, their codes and scales.
fn blocks_room(rows: i64, cols: i64) -> usize {
    use crate::fp4_held::Form;
    rows.max(0) as usize * Form::Nvfp4.row_bytes(cols.max(0) as usize).max(Form::Mxfp4.row_bytes(cols.max(0) as usize))
}

/// The form and the second buffer of a pack of a release's FP4 blocks; None of any other pack.
fn blocks_of(w: &Pack) -> Result<Option<(crate::fp4_held::Form, u64)>> {
    if !crate::fp4_held::is(w) {
        return Ok(None);
    }
    match (unpacker(w)?, w.words) {
        (Unpacker::Fp4Blocks(form), Words::Tiered { blocks, .. }) => Ok(Some((form, blocks))),
        _ => Err(invalid("a product by FP4 blocks")),
    }
}

/// The rows of a launch of the product by FP4 blocks: 8 of the instruction's a tile, one tile or four a block.
const BLOCKS_TILES: [i64; 2] = [8, 32];

/// Rows rounded for a product by a release's FP4 blocks, into `ws`: X's [m, cols] by the matrix's own input scale, or, with `pairs` (the plan, the experts, the row
/// blocks an expert, k, gather), the plan's pairs in its order, each by its expert's. The codes' address and the scales'.
///
/// # Safety
/// As `linear`.
unsafe fn blocks_round(
    form: crate::fp4_held::Form,
    blocks: u64,
    (x, m, cols): (u64, i64, i64),
    pairs: Option<(u64, i64, i64, i64, bool)>,
    (ws, ws_bytes): (u64, usize),
    cs: Stream,
) -> Result<(u64, u64)> {
    use crate::dev::here;
    use crate::fp4_held::Form;
    use crate::kt;
    use crate::launch;
    let need = m as usize * form.row_bytes(cols as usize);
    if ws == 0 || ws % 16 != 0 || ws_bytes < need || x % 4 != 0 {
        return crate::ffi::err(format!("a product by a release's FP4 blocks: {m} rows of {cols} take {need} bytes of workspace, not the {ws_bytes} given"));
    }
    let (codes, scales) = (ws, ws + (m * cols / 2) as u64);
    let (plan, experts, per, k, gather) = pairs.unwrap_or((0, 0, 0, 1, false));
    let grid = [m as u32, 1, 1];
    match form {
        Form::Nvfp4 => {
            launch!(here::<kt::fp4b_round_nv>()?, grid, [128, 1, 1], cs; x, cols, blocks, per, plan, experts as i32, k, gather as i32, codes, scales)?
        }
        Form::Mxfp4 => {
            launch!(here::<kt::fp4b_round_mx>()?, grid, [128, 1, 1], cs; x, cols, blocks, per, plan, experts as i32, k, gather as i32, codes, scales)?
        }
    }
    Ok((codes, scales))
}

/// Y [m, rows] = X [m, cols] W^T of a release's FP4 blocks, X rounded to the release's form first; Y of floats where `wide`. A row's sums are added in one order
/// whatever `m` is and whichever rows are beside it.
///
/// # Safety
/// As `linear`.
unsafe fn blocks_linear(
    w: &Pack,
    (form, blocks): (crate::fp4_held::Form, u64),
    x: u64,
    m: i64,
    (y, wide): (u64, bool),
    ws: (u64, usize),
    cs: Stream,
) -> Result<()> {
    use crate::dev::here;
    use crate::fp4_held::Form;
    use crate::kt;
    use crate::launch;
    if m < 1 {
        return Ok(());
    }
    let (o, k) = (w.rows, w.cols);
    let (codes, scales) = blocks_round(form, blocks, (x, m, k), None, ws, cs)?;
    let few = m <= BLOCKS_TILES[0];
    let tile = BLOCKS_TILES[!few as usize];
    let (grid, block) = ([(o / 64) as u32, ((m + tile - 1) / tile) as u32, 1], [256, 1, 1]);
    macro_rules! run {
        ($k:path) => {
            launch!(here::<$k>()?, grid, block, cs; w.data, blocks, o, k, m, codes, scales, y, wide as i32)
        };
    }
    match (form, few) {
        (Form::Nvfp4, true) => run!(kt::fp4b_linear_nv_1),
        (Form::Nvfp4, false) => run!(kt::fp4b_linear_nv_4),
        (Form::Mxfp4, true) => run!(kt::fp4b_linear_mx_1),
        (Form::Mxfp4, false) => run!(kt::fp4b_linear_mx_4),
    }
}

/// `moe` by a release's FP4 blocks: the pairs' rows rounded by their experts' input scales, then the products, and the weighted sums as every layout's.
///
/// # Safety
/// As `moe`.
#[allow(clippy::too_many_arguments)]
unsafe fn blocks_moe(
    w: &Pack,
    (form, blocks): (crate::fp4_held::Form, u64),
    experts: i64,
    (x, t, k, gather): (u64, i64, i64, bool),
    (plan, act, weights, ids): (u64, i64, u64, u64),
    y: u64,
    (ws, ws_bytes): (u64, usize),
    cs: Stream,
) -> Result<()> {
    use crate::dev::here;
    use crate::fp4_held::Form;
    use crate::kt;
    use crate::launch;
    let (o, kk, p) = (w.rows / experts.max(1), w.cols, t * k);
    let split = if act != 0 { 128 } else { 64 };
    if experts < 1 || w.rows % experts != 0 || o % split != 0 || !(0..=2).contains(&act) || (weights != 0 && (act != 0 || ids == 0)) {
        return crate::ffi::err(format!("the experts' product by a release's FP4 blocks: {experts} experts of {o} by {kk}, activation {act}"));
    }
    if p < 1 {
        return Ok(());
    }
    let sums = if weights != 0 { (p * o * 4) as usize } else { 0 };
    let room = (ws + sums as u64, ws_bytes.saturating_sub(sums));
    let (codes, scales) = blocks_round(form, blocks, (x, p, kk), Some((plan, experts, o / 64, k, gather)), room, cs)?;
    let (grid, block) = ([(o / split) as u32, experts.min(p) as u32, 1], [256, 1, 1]);
    let y32 = if weights != 0 { ws } else { 0 };
    macro_rules! run {
        ($k:path) => {
            launch!(here::<$k>()?, grid, block, cs; w.data, blocks, w.rows, o, kk, plan, experts as i32, codes, scales, weights, y, y32, act as i32)?
        };
    }
    match form {
        Form::Nvfp4 => run!(kt::fp4b_moe_nv),
        Form::Mxfp4 => run!(kt::fp4b_moe_mx),
    }
    if weights != 0 {
        launch!(here::<kt::fold_moe_sum>()?, [((t * o / 4 + 255) / 256) as u32, 1, 1], [256, 1, 1], cs; ws, ids, experts as i32, t, k, o, y)?;
    }
    Ok(())
}

/// `GpuOps::linear` (Y [m, rows] = X [m, cols] W^T, no bias) by the engine's kernels where the route is GEMM and the plan the library's default; false
/// where the library takes it (another route, a variable's plan, words or a workspace it refuses: its own error then).
///
/// # Safety
/// As `GpuOps::linear`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn linear(w: &Pack, x: u64, m: i64, y: u64, ws: u64, ws_bytes: usize, done: u64, cs: Stream) -> Result<bool> {
    linear_to(w, x, m, (y, false, 0), (ws, ws_bytes, done), cs)
}

/// The rows a launch of `linear_wide` takes at most: the step products', whose kernels alone write their sums as they are.
pub const WIDE_ROWS: i64 = 64;

/// `linear` with its sums not rounded, Y [m, rows] of floats (a head's logits, which every reader takes at 32 bits), at most `WIDE_ROWS` rows: the step kernel that `linear` picks
/// for so many, and where it picks a prompt's, which rounds, the step kernel all the same. False where `linear` gives false: the caller widens the rounded product.
///
/// # Safety
/// As `linear`.
pub unsafe fn linear_wide(w: &Pack, x: u64, m: i64, y: u64, ws: (u64, usize, u64), cs: Stream) -> Result<bool> {
    if !on() || m > WIDE_ROWS {
        return Ok(false);
    }
    linear_to(w, x, m, (y, true, 0), ws, cs)
}

/// `linear_wide` by the step kernel for `WIDE_ROWS` rows, however few there are, so that a row's bits are the same at every number of them. Its blocks are no more than those of the kernel for so few, so that a
/// workspace `linear_workspace` asked for them holds its sums. False too where so many rows are not the step product's (the 12-bit layout's own route, whose tile is a matter of their number).
///
/// # Safety
/// As `linear`.
pub unsafe fn linear_wide_alike(w: &Pack, x: u64, m: i64, y: u64, ws: (u64, usize, u64), cs: Stream) -> Result<bool> {
    if !on() || m > WIDE_ROWS {
        return Ok(false);
    }
    linear_to(w, x, m, (y, true, WIDE_ROWS), ws, cs)
}

/// `linear`, Y of floats where `wide`, the step product by the kernel for `like` rows at least.
unsafe fn linear_to(w: &Pack, x: u64, m: i64, (y, wide, like): (u64, bool, i64), (ws, ws_bytes, done): (u64, usize, u64), cs: Stream) -> Result<bool> {
    if let Some(of) = blocks_of(w)? {
        return blocks_linear(w, of, x, m, (y, wide), (ws, ws_bytes), cs).map(|_| true);
    }
    let (o, k) = (w.rows, w.cols);
    let u = match unpacker(w) {
        Ok(Unpacker::V1) | Err(_) => return Ok(false),
        Ok(u) => u,
    };
    let twelve = w.is_twelve();
    let Some(r) = this_route(twelve, o, k, m)? else { return Ok(false) };
    match way(u, r, o, k, m) {
        Some(Way::Step) => step_linear(u, w, x, (m, like), (y, wide), (ws, ws_bytes, done), None, cs),
        Some(Way::Mid | Way::Wg) if like > 0 => Ok(false),
        Some(Way::Mid) => mid12_linear(u, w, x, m, (y, wide), (ws, ws_bytes, done), cs),
        Some(Way::Wg) => wg_linear(u, w, x, m, (y, wide), (ws, ws_bytes, done), cs),
        Some(Way::Prompt) if wide => step_linear(u, w, x, (m, like), (y, wide), (ws, ws_bytes, done), None, cs),
        Some(Way::Prompt) => prompt_linear(u, w, x, m, y, (ws, ws_bytes, done), None, cs),
        // (what the library refuses: its own error)
        None => Ok(false),
    }
}

/// The bytes of an output of a product: a float where `wide`, else bf16.
fn out_bytes(wide: bool) -> i64 {
    if wide {
        4
    } else {
        2
    }
}

/// The step product (mma_gemm_run, the route GEMM: 1 to 64 tokens) by the engine's kernels at the library's default plan, or with K cut alike in every row
/// block of the whole matrix (`even`: its rows; `step_grid`). `wide`: Y of floats, the sums as they are. `like`: the kernel for so many tokens at least (`step_launches_like`).
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
unsafe fn step_linear(
    u: Unpacker,
    w: &Pack,
    x: u64,
    (m, like): (i64, i64),
    (y, wide): (u64, bool),
    (ws, ws_bytes, done): (u64, usize, u64),
    even: Option<i64>,
    cs: Stream,
) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    if !step_ok(o, k, m) {
        return Ok(false);
    }
    let Some((one, p)) = step_launches_like(u, k, m, like, crate::dev::smem64()) else { return Ok(false) };
    let Some(first) = step_grid(u, p, o, k, one, even)? else { return Ok(false) };
    if done == 0 || (first.4 > 0 && (ws == 0 || ws_bytes < first.4)) {
        return Ok(false);
    }
    step_runs(u, w, x, m, (y, wide), (ws, done), (one, p, first), cs)
}

/// `step_linear`'s launches, `one` token count a launch by kernel `p` on the blocks and workspace of `first`.
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
unsafe fn step_runs(
    u: Unpacker,
    w: &Pack,
    x: u64,
    m: i64,
    (y, wide): (u64, bool),
    (ws, done): (u64, u64),
    (one, p, first): (i64, StepK, StepGrid),
    cs: Stream,
) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    // (more than one run in the stream's order, one after the other in the same workspace; their blocks are the first's: of the kernel and W's shape)
    let mut at = 0;
    loop {
        let from = |a: u64, row: i64| if a == 0 { 0 } else { a + (at * row) as u64 };
        let t = (m - at).min(one);
        if !step_launch(u, w, (p, first), from(x, 2 * k), t, (from(y, o * out_bytes(wide)), wide), (ws, done), cs)? {
            return Ok(false);
        }
        at += t;
        if at >= m {
            return Ok(true);
        }
    }
}

/// (a development build's) `linear`'s step product of up to 64 tokens in three quarters of its blocks: the same kernel and as exact, but a row's sum is cut in other parts, so that its last bits are others. Not a candidate
/// for anything: it is the control of a reading of replies, which must not tell this product from the other. False where `linear` is not the step product.
///
/// # Safety
/// As `linear`.
#[cfg(feature = "dev")]
pub unsafe fn linear_in_fewer_blocks(w: &Pack, x: u64, m: i64, y: u64, (ws, ws_bytes, done): (u64, usize, u64), cs: Stream) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    let Some(u) = unpacker(w).ok().filter(|u| *u != Unpacker::V1) else { return Ok(false) };
    let Some(r) = this_route(w.is_twelve(), o, k, m)? else { return Ok(false) };
    if !on() || way(u, r, o, k, m) != Some(Way::Step) {
        return Ok(false);
    }
    let Some((one, p)) = step_launches(u, k, m, crate::dev::smem64()) else { return Ok(false) };
    let Some((name, threads, smem, blocks, bytes)) = step_grid(u, p, o, k, one, None)? else { return Ok(false) };
    if done == 0 || ws == 0 || ws_bytes < bytes {
        return Ok(false);
    }
    step_runs(u, w, x, m, (y, false), (ws, done), (one, p, (name, threads, smem, (blocks * 3 / 4).max(1), bytes)), cs)
}

/// One launch of `step_linear` for `m` tokens: the kernel and its blocks (`step_grid`'s, whose workspace the caller has seen to).
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
unsafe fn step_launch(
    u: Unpacker,
    w: &Pack,
    (p, (_, threads, smem, nb, _)): (StepK, StepGrid),
    x: u64,
    m: i64,
    (y, wide): (u64, bool),
    (ws, done): (u64, u64),
    cs: Stream,
) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let (o, k) = (w.rows, w.cols);
    let (g, b, pf) = ([nb as u32, 1, 1], [threads, 1, 1], pfd());
    macro_rules! mt {
        ($k1:ty, $k2:ty, $k4:ty; $($a:expr),+) => {
            match p {
                StepK::Mt(1) => launch!(here::<$k1>()?, g, b, smem smem, cs; $($a),+, o, k, m, x, wide as i64, y, ws, done, pf),
                StepK::Mt(2) => launch!(here::<$k2>()?, g, b, smem smem, cs; $($a),+, o, k, m, x, wide as i64, y, ws, done, pf),
                _ => launch!(here::<$k4>()?, g, b, smem smem, cs; $($a),+, o, k, m, x, wide as i64, y, ws, done, pf),
            }
        };
    }
    match (u, w.words) {
        (Unpacker::Tiered, Words::Tiered { blocks, block_base, tiers: t }) => match p {
            StepK::Tiered(true) => {
                launch!(here::<kt::fold_step_tiered_w>()?, g, b, smem smem, cs; w.data, blocks, block_base, t[0], t[1], t[2], o, k, m, x, wide as i64, y, ws, done)
            }
            StepK::Tiered(false) => {
                launch!(here::<kt::fold_step_tiered_x>()?, g, b, smem smem, cs; w.data, blocks, block_base, t[0], t[1], t[2], o, k, m, x, wide as i64, y, ws, done)
            }
            _ => mt!(kt::fold_gemm_tiered_1, kt::fold_gemm_tiered_2, kt::fold_gemm_tiered_4; w.data, blocks, block_base, t[0], t[1], t[2]),
        },
        (Unpacker::Compact, Words::Tiered { blocks, block_base, tiers: t }) => {
            mt!(kt::fold_gemm_compact_1, kt::fold_gemm_compact_2, kt::fold_gemm_compact_4; w.data, blocks, block_base, t[0], t[1], t[2])
        }
        (Unpacker::Int6, Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_int6_1, kt::fold_gemm_int6_2, kt::fold_gemm_int6_4; w.data, blocks),
        (Unpacker::Int5, Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_int5_1, kt::fold_gemm_int5_2, kt::fold_gemm_int5_4; w.data, blocks),
        (Unpacker::Int4, Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_int4_1, kt::fold_gemm_int4_2, kt::fold_gemm_int4_4; w.data, blocks),
        (Unpacker::Int4H(base), Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_int4h_1, kt::fold_gemm_int4h_2, kt::fold_gemm_int4h_4; w.data, blocks, base),
        (Unpacker::Fp4, Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_fp4_1, kt::fold_gemm_fp4_2, kt::fold_gemm_fp4_4; w.data, blocks),
        (Unpacker::Fp4R { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            mt!(kt::fold_gemm_fp4r_1, kt::fold_gemm_fp4r_2, kt::fold_gemm_fp4r_4; w.data, blocks, ks, mg, sh)
        }
        (Unpacker::Gguf { ks, mg, sh }, Words::Tiered { blocks, .. }) => {
            mt!(kt::fold_gemm_gguf_1, kt::fold_gemm_gguf_2, kt::fold_gemm_gguf_4; w.data, blocks, ks, mg, sh)
        }
        (Unpacker::Int3, Words::Tiered { blocks, .. }) => mt!(kt::fold_gemm_int3_1, kt::fold_gemm_int3_2, kt::fold_gemm_int3_4; w.data, blocks),
        (Unpacker::Twelve { hb4, xmax }, Words::Twelve { exc, exc_base, .. }) => {
            mt!(kt::fold_gemm_twelve_1, kt::fold_gemm_twelve_2, kt::fold_gemm_twelve_4; w.data, exc, exc_base, hb4, xmax)
        }
        _ => return Ok(false),
    }?;
    Ok(true)
}

/// MoePairs (gpu/glyd_gpu_kernels.h), field for field: the prompt kernel's experts' plan (56 bytes); one matrix's product passes the library's
/// MoePairs{} (`Default`: `skip` 1, the rest zero).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoePairs {
    pub plan: u64,
    pub e: i32,
    pub k: i64,
    pub gather: i32,
    pub act: i32,
    pub w: u64,
    pub wf32: i32,
    pub xahead: i32,
    pub pf: i32,
    pub skip: i32,
}

impl Default for MoePairs {
    fn default() -> Self {
        MoePairs { plan: 0, e: 0, k: 0, gather: 0, act: 0, w: 0, wf32: 0, xahead: 0, pf: 0, skip: 1 }
    }
}

/// The prompt kernel's shape (Big<CW, PW, NB, RBB, CR>): its threads, tokens a block and shared memory (NB stages of X's tile and W's fragments).
fn big_shape(cw: i64, pw: i64, nb: i64, rbb: i64, cr: i64) -> (u32, i64, u32) {
    let tm = cr * cw / rbb;
    ((32 * (cw + pw)) as u32, tm, (nb * (tm * 64 * 2 + rbb * 4 * 4 * 32 * 16)) as u32)
}

/// A layout's name in the prompt kernels' (fold_big_*, fold_sk_*).
fn big_name(u: Unpacker) -> Option<&'static str> {
    Some(match u {
        Unpacker::Compact => "compact",
        Unpacker::Int3 => "int3",
        u => moe_name(u)?,
    })
}

/// The prompt kernel's plan for W [o, k] of layout `u` and `m` tokens on this GPU (mma_gemm_big_any, variant 0: blocks of 128 tokens by two row blocks, of 256 by
/// one past 128 tokens where the last block of 256 is more than half full or past the layout's most, the 12-bit layout's 256 by two on an A100; on GeForce Ada
/// stream-K): its kernel, launch and workspace (mma_gemm_grid_run, mma_gemm_big_run). None: no kernel of the layout.
#[derive(Clone, Copy)]
pub(crate) struct PromptRun {
    name: &'static str,
    grid: [u32; 3],
    threads: u32,
    smem: u32,
    /// A grid's K split: the splits and the stages of each (the stream-K kernel: 0, 0)
    splits: i64,
    per: i64,
    /// stream-K: a unit's stages in several blocks (the counters needed)
    shared: bool,
    bytes: usize,
}

/// The prompt kernel's shape for its variant (1, 2 or 3: prompt_run's; 3 is the wide block, `wide_class`'s and an A100's for the 12-bit layout), on GeForce
/// Ada (stream-K) or not, of the 12-bit layout or not: (CW, PW, NB, RBB, CR, the kernel's tag; stream-K or a grid). `turing`: a block has 64 KiB of shared memory at
/// most: one shape at any variant, 128 tokens by one row block, two stages in 48 KiB.
fn big_plan(variant: i32, ada: bool, twelve: bool, turing: bool) -> (i64, i64, i64, i64, i64, &'static str, bool) {
    match (variant, ada) {
        _ if turing => (2, 4, 2, 1, 64, "v4", false),
        (WIDE, _) => (8, 4, 2, 2, 64, "v3", false),
        (2, false) => (4, 4, 2, 1, 64, "v2", false),
        (_, false) => (4, 4, 3, 2, 64, "v1", false),
        (2, true) => (8, 4, 2, 1, 32, "v2", true),
        (_, true) if twelve => (8, 4, 2, 2, 32, "v1", true),
        _ => (4, 4, 3, 2, 64, "v1", true),
    }
}

/// `big_plan`'s wide block: 256 tokens by 128 matrix rows, twice the work of the block of 256 by 64 (it decodes twice the rows for the tokens it has staged).
const WIDE: i32 = 3;

/// Whether layout `u` may take the wide block on the GPU of code `gpu`, for more than 128 tokens: the classes both blocks were timed on. It keeps the parts K is cut in, so
/// every sum is added in the same order and the bits are the same: a matter of time alone, and a class may join this list without a reply changing. A GeForce card's
/// stream-K blocks were faster (an RTX 4080 SUPER). The layouts of four to six bits, which decode faster, gained nothing by it at most shapes.
fn wide_class(gpu: i64, u: Unpacker) -> bool {
    [L4 + ADA, L40S + ADA].contains(&gpu) && matches!(u, Unpacker::Tiered)
}

/// Whether a product is faster by the wide block, where its blocks run in `wide` waves (a GPU's multiprocessors, each with the blocks it holds at once) and the block of 256
/// tokens by 64 rows would run in `narrow`. A wave takes its time whether or not it is full, and a wide one took 1.6 to 1.8 narrow ones in the median of every table: so at
/// most 8 wide waves for 15 narrow ones, and not where half the blocks leave more of the last wave idle.
///
/// Measured 2026-12-24 on an L40S and an L4, each matrix alone on the GPU, random weights in the tiered layout, 130 to 4,096 tokens, matrices of 2,624 to 34,816 rows: the
/// rule was fitted to both, then held on eight shapes at nine row counts it had not seen, where every product it takes was faster on both. It leaves
/// some that gained: nearly all of 5 wide waves for 9 narrow ones, on both, and most of 4 for 7 on the L4, which were mixed on the L40S. Measure again when the prompt kernels
/// change (`promptbench`), and on shapes not seen before where the rule is made wider.
fn wide_pays(narrow: i64, wide: i64) -> bool {
    15 * wide <= 8 * narrow
}

/// The prompt kernel in a grid at `variant`'s block (`big_plan`; never stream-K), K in `splits` parts of `per` stages.
fn grid_run(tag: &str, (o, m): (i64, i64), variant: i32, twelve: bool, turing: bool, (splits, per): (i64, i64)) -> PromptRun {
    let (cw, pw, nb, rbb, cr, v, _) = big_plan(variant, false, twelve, turing);
    let (threads, tm, smem) = big_shape(cw, pw, nb, rbb, cr);
    let grid = [((m + tm - 1) / tm) as u32, ((o / 64 + rbb - 1) / rbb) as u32, splits as u32];
    let bytes = if splits > 1 { (splits * m * o * 4) as usize } else { 0 };
    PromptRun { name: leaked(format!("fold_big_{tag}_{v}")), grid, threads, smem, splits, per, shared: false, bytes }
}

/// The parts K (`stages` of it) is cut in where a product has `blocks` blocks at one part and the GPU runs `cap` at once: the fewest whose blocks fill `full` of their
/// last wave, else those that fill it most.
fn parts_to_fill(blocks: i64, stages: i64, cap: i64, full: f64) -> i64 {
    let (mut splits, mut best) = (1i64, 0f64);
    for sp in 1..=(stages / 4).max(1) {
        let n = blocks * sp;
        let fill = n as f64 / (((n + cap - 1) / cap) * cap) as f64;
        if fill > best + 1e-9 {
            (best, splits) = (fill, sp);
        }
        if fill >= full {
            break;
        }
    }
    splits
}

/// The wide block of the prompt kernel that layout `u` has a kernel for, whatever the GPU (`wide_class` and `wide_pays` say where it is taken).
#[cfg(feature = "dev")]
fn wide_of(u: Unpacker) -> Option<i32> {
    matches!(u, Unpacker::Tiered).then_some(WIDE)
}

/// The prompt product of W by `m` tokens in one shape of block whatever the GPU's class: the layout's wide one (`wide`) or 256 tokens by 64 rows, K in the parts the
/// latter is cut in on this GPU, so that the two give the same bits. Its launches for `run_block`, and the workspace they take. None: the layout has no wide block, or
/// the GPU has one shape of block alone. For `promptbench`.
#[cfg(feature = "dev")]
pub(crate) fn block_run(w: &Pack, m: i64, wide: bool) -> Result<Option<(PromptRun, usize)>> {
    let (u, cc) = (unpacker(w)?, current_cc()?.1);
    let (Some(tag), Some(v)) = (big_name(u), wide_of(u)) else { return Ok(None) };
    if cc.0 < 8 {
        return Ok(None);
    }
    let (o, stages) = (w.rows, w.cols / 64);
    let narrow = grid_run(tag, (o, m), 2, false, false, (1, stages));
    let (a_block, sms) = per_sm(narrow.name, narrow.threads, narrow.smem)?;
    let splits = parts_to_fill(o / 64 * ((m + 255) / 256), stages, a_block * sms, 0.85);
    let per = (stages + splits - 1) / splits;
    let r = grid_run(tag, (o, m), if wide { v } else { 2 }, false, false, ((stages + per - 1) / per, per));
    per_sm(r.name, r.threads, r.smem)?;
    Ok(Some((r, r.bytes)))
}

/// The launches of a plan of `block_run`'s for W; false where they are refused.
///
/// # Safety
/// As `linear`; `ws` holds the plan's bytes, and W and `m` are the plan's.
#[cfg(feature = "dev")]
pub(crate) unsafe fn run_block(r: PromptRun, w: &Pack, x: u64, m: i64, y: u64, (ws, ws_bytes): (u64, usize), cs: Stream) -> Result<bool> {
    prompt_launch(r, unpacker(w)?, w, x, m, y, (ws, ws_bytes, 0), cs)
}

/// `even`: the whole matrix's rows, where K is cut alike in every unit of rows (`tile_parts`), in tiles of 128 tokens at any `m`.
fn prompt_run(u: Unpacker, o: i64, k: i64, m: i64, even: Option<i64>) -> Result<Option<PromptRun>> {
    let Some(tag) = big_name(u) else { return Ok(None) };
    let twelve = matches!(u, Unpacker::Twelve { .. });
    let (dev, cc) = current_cc()?;
    let ada = cc == (8, 9) && gpu_class(&D::name(dev)?) == GEFORCE;
    let a100 = twelve && cc == (8, 0);
    let most = if a100 {
        640
    } else if twelve {
        4224
    } else {
        1024
    };
    let variant = if even.is_none() && m > 128 && (m % 256 == 0 || m % 256 > 128 || m > most || !(ada || a100)) {
        if a100 {
            WIDE
        } else {
            2
        }
    } else {
        1
    };
    let (cw, pw, nb, rbb, cr, v, sk) = big_plan(variant, ada, twelve, cc.0 < 8);
    let name = leaked(format!("fold_{}_{tag}_{v}", if sk { "sk" } else { "big" }));
    let (threads, tm, smem) = big_shape(cw, pw, nb, rbb, cr);
    let (per_sm_blocks, sms) = per_sm(name, threads, smem)?;
    let stages = k / 16 / 4;
    let row_units = (o / 64 + rbb - 1) / rbb;
    let tiles = (m + tm - 1) / tm;
    let parts = even.map(|whole| tile_parts((whole / 64 + rbb - 1) / rbb, stages, per_sm_blocks * sms));
    if sk {
        let total = tiles * row_units * stages;
        let blocks = match parts {
            Some(q) => tiles * row_units * q,
            None => (per_sm_blocks * sms).min((8 * tiles * row_units).min(total / 4)),
        };
        let blocks = if total > 0 { blocks.max(1) } else { 0 };
        let shared = blocks > 0 && (total % blocks != 0 || total / blocks % stages != 0);
        let bytes = if shared { (2 * blocks * tm * 64 * rbb * 4) as usize } else { 0 };
        return Ok(Some(PromptRun { name, grid: [blocks as u32, 1, 1], threads, smem, splits: 0, per: 0, shared, bytes }));
    }
    // K split so the blocks fill their last wave: the fewest splits that leave under 15% of it idle (25% with eight consumer warps), else the fullest
    let cap = per_sm_blocks * sms;
    let splits = parts.unwrap_or_else(|| parts_to_fill(row_units * tiles, stages, cap, if cw >= 8 { 0.75 } else { 0.85 }));
    let per = (stages + splits - 1) / splits;
    let splits = (stages + per - 1) / per;
    let run = |variant| grid_run(tag, (o, m), variant, twelve, cc.0 < 8, (splits, per));
    let r = run(variant);
    if variant == 2 && wide_blocks() && wide_class(this_gpu()?, u) {
        // (`per_sm` allows the wide block's shared memory before its first launch, as it did the narrow one's above)
        let wide = run(WIDE);
        let waves = |r: &PromptRun, a_block: i64| (r.grid.iter().map(|&n| n as i64).product::<i64>() + a_block * sms - 1) / (a_block * sms);
        if wide_pays(waves(&r, per_sm_blocks), waves(&wide, per_sm(wide.name, wide.threads, wide.smem)?.0)) {
            return Ok(Some(wide));
        }
    }
    Ok(Some(r))
}

/// Whether a product may take the wide block (`wide_class`). GLYD_ENGINE_WIDE_BLOCKS=0 (a development build's) keeps the narrow one, to compare.
fn wide_blocks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::tune!("GLYD_ENGINE_WIDE_BLOCKS").as_deref() != Some("0"))
}

/// A launch of an engine kernel by name with its arguments in `a` (and the prompt kernel's plan last, where given).
///
/// # Safety
/// The arguments are the kernel's, and the buffers they name are live; a context with the engine's module is current.
unsafe fn launch_slots(name: &'static str, grid: [u32; 3], threads: u32, smem: u32, mut a: Slots, plan: Option<MoePairs>, cs: Stream) -> Result<()> {
    let mut plan = plan;
    let mut ptrs = crate::dev::KernelArgs::ptrs(&mut a);
    if let Some(p) = plan.as_mut() {
        ptrs.push(p as *mut MoePairs as *mut std::ffi::c_void);
    }
    crate::dev::here_named(name)?.launch_smem(grid, [threads, 1, 1], smem, cs, &mut ptrs)
}

/// The prompt kernel (mma_gemm_big_any: the routes BIG, DECODE, AHEAD and SPLIT) by the engine's kernels at the library's default plan; false where the library
/// takes it (a call it refuses: its own error then).
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
unsafe fn prompt_linear(u: Unpacker, w: &Pack, x: u64, m: i64, y: u64, (ws, ws_bytes, done): (u64, usize, u64), even: Option<i64>, cs: Stream) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    if o % 64 != 0 || k < 1 || k % 64 != 0 || m < 0 || x % 16 != 0 {
        return Ok(false);
    }
    let Some(r) = prompt_run(u, o, k, m, even)? else { return Ok(false) };
    prompt_launch(r, u, w, x, m, y, (ws, ws_bytes, done), cs)
}

/// The launches of a prompt product by its plan `r`; false where the call is refused (as `prompt_linear`).
///
/// # Safety
/// As `prompt_linear`, whose checks of W's shape and X's address the caller has made; `r` is a plan for this product.
#[allow(clippy::too_many_arguments)]
unsafe fn prompt_launch(r: PromptRun, u: Unpacker, w: &Pack, x: u64, m: i64, y: u64, (ws, ws_bytes, done): (u64, usize, u64), cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let (o, k) = (w.rows, w.cols);
    let Some(lead) = layout_args(u, w, None) else { return Ok(false) };
    if !fits(ws, ws_bytes, r.bytes as i64) || (r.shared && done == 0) {
        return Ok(false);
    }
    if r.per == 0 {
        if r.grid[0] > 0 {
            launch_slots(r.name, r.grid, r.threads, r.smem, lead.i64(o).i64(k).i64(m).p(x).p(0).p(y).p(ws).p(done), None, cs)?;
        }
        return Ok(true);
    }
    let y32 = if r.splits > 1 { ws } else { 0 };
    launch_slots(r.name, r.grid, r.threads, r.smem, lead.i64(o).i64(k).i64(m).i64(r.per).p(x).p(0).p(y).p(y32), Some(MoePairs::default()), cs)?;
    if r.splits > 1 {
        launch!(here::<kt::fold_finish>()?, [((m * o + 255) / 256) as u32, 1, 1], [256, 1, 1], cs; y32, r.splits, 0u64, m, o, y)?;
    }
    Ok(true)
}

/// The rows of one tile of the prompt kernel at its first variant (`big_plan`: 128 on every GPU and layout), the one every launch of `tile_linear` has, whatever its rows.
pub const TILE: i64 = 128;

/// Whether `tile_linear` takes W: the engine's own kernels are on, the layout has a prompt kernel, rows and columns are multiples of 64. A matter of the matrix and
/// the build alone, never of a pass.
pub fn tile_takes(w: &Pack) -> bool {
    let u = match unpacker(w) {
        Ok(Unpacker::V1) | Err(_) => return false,
        Ok(u) => u,
    };
    on() && w.rows % 64 == 0 && w.cols >= 64 && w.cols % 64 == 0 && big_name(u).is_some() && layout_args(u, w, None).is_some()
}

/// The most workspace `tile_linear` and `row_linear` take for a matrix of `whole` rows and `cols` columns, or for some of its rows: a matter of its shape alone, in
/// every layout and on every GPU. Nothing where each launch's blocks hold whole units of rows (one part: no sums to add up after).
pub fn even_room(whole: usize, cols: usize) -> usize {
    let (rb, k) = (whole as i64 / 64, cols as i64);
    let (units, q) = ((rb + 1) / 2, even_most(rb, k / 16, EVEN_STEP));
    let step = if q > 1 { (rb * q + rb) * ROW_MOST * 64 * 4 } else { 0 };
    // (stream-K: two slots a block of a unit's 128 tokens by 128 rows; a grid's parts take half of that, `prompt_run`)
    let tile = if tile_parts(units, k / 64, TILE_BLOCKS) > 1 { 2 * TILE_BLOCKS * TILE * 128 * 4 } else { 0 };
    let blocks = if crate::fp4_held::any() { blocks_room(TILE, k) } else { 0 };
    blocks.max(step.max(tile) as usize)
}

/// The rows of X one launch of `tile_linear` takes for W, of a matrix of `whole` rows: whole tiles of the prompt kernel, as many as its workspace holds the parts of
/// (`TILE_BLOCKS`), or any number where a tile's blocks each hold a sum whole.
fn tile_rows(w: &Pack, whole: usize) -> Result<i64> {
    let Ok(u) = unpacker(w) else { return Ok(TILE) };
    let Some(one) = prompt_run(u, w.rows, w.cols, 1, Some(whole as i64))? else { return Ok(TILE) };
    let blocks: i64 = one.grid.iter().map(|&g| g as i64).product();
    Ok(if one.bytes == 0 { i64::MAX } else { (TILE_BLOCKS / blocks.max(1)).max(1) * TILE })
}

/// Y [m, rows] = X [m, cols] W^T by tiles of the prompt kernel (`prompt_linear`, at most `tile_rows` rows): each row's sums are the same kernel's, in the same split of K,
/// whatever `m` is and wherever the row is in the launch, and the same split for W whole (`whole` its own rows) and for the rows of it a GPU holds (`tile_parts`). False
/// where W is not taken (`tile_takes`) or the workspace does not hold it.
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn tile_linear(w: &Pack, whole: usize, x: u64, m: i64, y: u64, ws: u64, ws_bytes: usize, done: u64, cs: Stream) -> Result<bool> {
    if m < 1 || !tile_takes(w) {
        return Ok(false);
    }
    let Ok(u) = unpacker(w) else { return Ok(false) };
    prompt_linear(u, w, x, m, y, (ws, ws_bytes, done), Some(whole as i64), cs)
}

/// The most rows of a launch of `row_linear`: the step kernels' first tile, 16 tokens.
pub const ROW_MOST: i64 = 16;

/// Y [m, rows] = X [m, cols] W^T for at most `ROW_MOST` rows by the step product, K split as `tile_linear`'s is: alike in every row block of the whole matrix, of `whole` rows.
/// False where the engine has no step kernel for W or the workspace does not hold it. `wide`: as `step_linear`'s.
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row_linear(w: &Pack, whole: usize, x: u64, m: i64, (y, wide): (u64, bool), ws: (u64, usize, u64), cs: Stream) -> Result<bool> {
    if !(1..=ROW_MOST).contains(&m) || !on() {
        return Ok(false);
    }
    if let Some(of) = blocks_of(w)? {
        return blocks_linear(w, of, x, m, (y, wide), (ws.0, ws.1), cs).map(|_| true);
    }
    let Ok(u) = unpacker(w) else { return Ok(false) };
    step_linear(u, w, x, (m, 0), (y, wide), ws, Some(whole as i64), cs)
}

/// Y [m, rows] = X [m, cols] W^T with every sum cut as the whole matrix's (`whole` rows) is on this GPU (`even_parts`): the first `dec` rows, and all of them where W has no prompt
/// kernel, by `row_linear`; the others by `tile_linear`. A matrix the engine has no such kernels for goes to the library's product, whose sums are cut by its own rows
/// and the GPU: refused for a slice of a matrix across GPUs, which would not give the whole matrix's bits.
///
/// # Safety
/// As `linear`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn even_linear(
    lib: &crate::ffi::Lib,
    w: &Pack,
    whole: usize,
    x: u64,
    m: usize,
    dec: usize,
    y: u64,
    (ws, ws_bytes): (u64, usize),
    done: u64,
    s: Stream,
) -> Result<()> {
    let (tiles, dec) = (tile_takes(w), dec.min(m));
    let tile_most = if tiles && dec < m { usize::try_from(tile_rows(w, whole)?).unwrap_or(usize::MAX) } else { TILE as usize };
    let mut at = 0;
    while at < m {
        let prompt = at >= dec && tiles;
        let most = if prompt { tile_most } else { ROW_MOST as usize };
        let n = most.min(if at < dec { dec - at } else { m - at });
        let (xa, ya) = (x + (at * w.cols as usize * 2) as u64, y + (at * w.rows as usize * 2) as u64);
        let took = match prompt {
            true => tile_linear(w, whole, xa, n as i64, ya, ws, ws_bytes, done, s)?,
            false => row_linear(w, whole, xa, n as i64, (ya, false), (ws, ws_bytes, done), s)?,
        };
        if !took && (prompt || whole as i64 != w.rows) {
            return err(format!(
                "exact replies: a product of {} by {} (of a matrix of {whole} rows) was not taken by the engine's kernels ({n} rows, a workspace of {ws_bytes} bytes)",
                w.rows, w.cols
            ));
        }
        if !took {
            crate::gpu_ops::GpuOps::linear(lib, w, xa, n as i64, ya, ws, ws_bytes, done, s)?;
        }
        at += n;
    }
    Ok(())
}

/// An A100's tile of route MID for `mc` tokens (mma12_ws_kernel's four, two row blocks a unit): its kernel, tokens a unit, threads and shared memory.
fn ws12_tile(mc: i64) -> (&'static str, i64, u32, u32) {
    match mc {
        ..=32 => ("fold_ws12_32", 32, 384, 149_248),
        33..=64 => ("fold_ws12_64", 64, 384, 152_192),
        65..=96 => ("fold_ws12_96", 96, 384, 139_904),
        _ => ("fold_ws12_128", 128, 512, 152_192),
    }
}

/// The 12-bit layout's route MID (mma12_mid_any): its launches, 64 tokens each (an A100: 128, mma12_ws_kernel's four tiles), the smallest tile that holds
/// each one's tokens, and the workspace of the largest; None where the GPU has no such kernel (compute capability under 8). Each: (kernel, threads, shared
/// memory, blocks, first token, tokens).
#[allow(clippy::type_complexity)]
fn mid12_runs(o: i64, k: i64, m: i64) -> Result<Option<(Vec<(&'static str, u32, u32, i64, i64, i64)>, usize)>> {
    let (dev, cc) = current_cc()?;
    if cc.0 < 8 || o % 64 != 0 || k < 1 || k % 64 != 0 || m < 0 {
        return Ok(None);
    }
    let (mut runs, mut need) = (Vec::new(), 0usize);
    if cc == (8, 0) {
        for m0 in (0..m).step_by(128) {
            let mc = (m - m0).min(128);
            let (name, tm, threads, smem) = ws12_tile(mc);
            let (per, sms) = per_sm(name, threads, smem)?;
            let units = (o / 64 + 1) / 2 * ((mc + tm - 1) / tm);
            let nb = (per * sms).min(units * (k / 64) / 8).max(1);
            need = need.max(((nb + units) * tm * 64 * 2 * 4) as usize);
            runs.push((name, threads, smem, nb, m0, mc));
        }
        return Ok(Some((runs, need)));
    }
    // four warpgroups where 153 KB a block fit (Mid12<64, 4>), else two
    let wg = if D::attribute(dev, Attr::SmemOptin)? as i64 >= 156_352 { 4 } else { 2 };
    for m0 in (0..m).step_by(64) {
        let mc = (m - m0).min(64);
        let nt = match mc {
            ..=16 => 16,
            17..=32 => 32,
            _ => 64,
        };
        let smem = match (nt, wg) {
            (16, 2) => 70_336,
            (16, _) => 131_776,
            (32, 2) => 78_528,
            (32, _) => 139_968,
            (_, 2) => 94_912,
            _ => 156_352,
        };
        let (name, threads) = (leaked(format!("fold_mid12_{nt}_{wg}")), (128 * wg + 32) as u32);
        let (per, sms) = per_sm(name, threads, smem)?;
        let nb = (per * sms).min((o / 64 + wg - 1) / wg * (k / 64) / 8).max(1);
        need = need.max((2 * nb * nt * 64 * wg * 4) as usize);
        runs.push((name, threads, smem, nb, m0, mc));
    }
    Ok(Some((runs, need)))
}

/// The 12-bit layout's route MID by the engine's kernels (glyd_gpu_mma12_linear on it: mma12_mid_any by staged_run); false where the library takes it.
///
/// # Safety
/// As `linear`.
unsafe fn mid12_linear(u: Unpacker, w: &Pack, x: u64, m: i64, (y, wide): (u64, bool), (ws, ws_bytes, done): (u64, usize, u64), cs: Stream) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    let Words::Twelve { exc, .. } = w.words else { return Ok(false) };
    if x % 16 != 0 || w.data % 16 != 0 || exc % 16 != 0 {
        return Ok(false);
    }
    let Some((runs, need)) = mid12_runs(o, k, m)? else { return Ok(false) };
    if !fits(ws, ws_bytes, need as i64) || done == 0 {
        return Ok(false);
    }
    for (name, threads, smem, nb, m0, mc) in runs {
        let Some(lead) = layout_args(u, w, None) else { return Ok(false) };
        let a = lead.i64(o).i64(k).i64(mc).p(x + (m0 * k * 2) as u64).i64(wide as i64).p(y + (m0 * o * out_bytes(wide)) as u64).p(ws).p(done);
        launch_slots(name, [nb as u32, 1, 1], threads, smem, a, None, cs)?;
    }
    Ok(true)
}

/// Whether this GPU takes Hopper's kernels (compute capability 9.0: the fatbin's sm_90a code; wg_device).
pub(crate) fn hopper_gpu() -> Result<bool> {
    Ok(current_cc()?.1 == (9, 0))
}

/// Hopper's kernels' shapes (Tma12, TmaT, Wgp12, Wm12 in gpu/glyd_gpu_kernels.h, read by a host compiler): threads and shared memory.
fn tma12_smem(nt: i64) -> u32 {
    match nt {
        16 => 148_608,
        32 => 164_992,
        64 => 197_760,
        96 => 202_864,
        112 => 187_488,
        _ => 199_776,
    }
}
fn tmat_smem(nt: i64) -> u32 {
    match nt {
        16 => 181_504,
        32 => 197_888,
        _ => 230_656,
    }
}
const HOP_THREADS: u32 = 288;
const WGP_THREADS: u32 = 384;

/// A Hopper launch: the kernel, its blocks (a cluster's of two for mma12_wgp), shared memory, the tensor map's box rows, and the kernel's own numbers past the map's
/// and the layout's (mma12_wgp: D, ncs).
struct HopRun {
    name: &'static str,
    blocks: i64,
    cluster: u32,
    threads: u32,
    smem: u32,
    box_rows: u32,
    wgp: Option<(i64, i32)>,
    need: usize,
}

/// The TMA kernels' blocks (mma12_tma_run, tiered_tma_run): as many as fit at once, at least 8 stages a block, or a whole number a unit where the units are
/// fewer than the blocks and that idles at most a sixth of them (3 or more a unit).
fn tma_blocks(name: &'static str, smem: u32, o: i64, k: i64, m: i64, nt: i64) -> Result<i64> {
    let (per, sms) = per_sm(name, HOP_THREADS, smem)?;
    let p = (o / 64 + 1) / 2 * ((m + nt - 1) / nt);
    let u = p * (k / 64);
    let mut nb = (per * sms).min(u / 8).max(1);
    let w = nb / p * p;
    if p < nb && u < 32 * nb && 6 * w >= 5 * nb && w / p >= 3 {
        nb = w;
    }
    Ok(nb)
}

/// The 12-bit layout's route WG on Hopper (mma12_wg_any): to 128 tokens mma12_tma in the smallest tile, past it mma12_wgp in clusters of two (tiles of 192
/// tokens where they take no more chunks than 256); None for no tokens.
fn wg12_run(o: i64, k: i64, m: i64) -> Result<Option<HopRun>> {
    if m == 0 {
        return Ok(None);
    }
    if m > 128 {
        let nt = if (m + 191) / 192 == (m + 255) / 256 { 192 } else { 256 };
        let (name, smem, cl, split) = (leaked(format!("fold_wgp12_{nt}")), if nt == 192 { 198_048 } else { 192_848 }, 2i64, 3i64);
        let sms = (D::attribute(D::current_device()?, Attr::Sms)? as i64).max(1);
        type Seen = std::sync::Mutex<std::collections::HashMap<(usize, &'static str), i64>>;
        static MOST: std::sync::OnceLock<Seen> = std::sync::OnceLock::new();
        let ctx = D::current()? as usize;
        let seen = MOST.get_or_init(Default::default);
        let known = seen.lock().unwrap_or_else(|e| e.into_inner()).get(&(ctx, name)).copied();
        let most = match known {
            Some(v) => v,
            None => {
                let v = crate::dev::here_named(name)?.max_clusters((cl * sms) as u32, WGP_THREADS, smem, cl as u32)?;
                seen.lock().unwrap_or_else(|e| e.into_inner()).insert((ctx, name), v);
                v
            }
        };
        let t = ((o / 64 + 1) / 2 + cl - 1) / cl * ((m + nt - 1) / nt);
        let st = k / 64;
        let mut nc = most.min(t * st / 8).max(1);
        if t < nc && 6 * (nc / t * t) >= 5 * nc {
            nc = nc / t * t;
        }
        let (r, d) = (t % nc, t - t % nc);
        let w = if r > 0 { r * split.min(nc / r) } else { 0 };
        let ncs = (r * st).min(if d == 0 {
            nc
        } else if 6 * w >= 5 * nc {
            w
        } else {
            nc.min(split * r)
        });
        let need = if r > 0 { (2 * ncs * cl * nt * 128 * 4) as usize } else { 0 };
        return Ok(Some(HopRun {
            name,
            blocks: cl * nc,
            cluster: cl as u32,
            threads: WGP_THREADS,
            smem,
            box_rows: (nt / cl) as u32,
            wgp: Some((d, ncs as i32)),
            need,
        }));
    }
    let nt = match m {
        ..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        65..=96 => 96,
        97..=112 => 112,
        _ => 128,
    };
    let (name, smem) = (leaked(format!("fold_tma12_{nt}")), tma12_smem(nt));
    let nb = tma_blocks(name, smem, o, k, m, nt)?;
    Ok(Some(HopRun { name, blocks: nb, cluster: 1, threads: HOP_THREADS, smem, box_rows: nt as u32, wgp: None, need: (2 * nb * nt * 128 * 4) as usize }))
}

/// The tiered layout's route WG on Hopper (tiered_wg_any at its default shape: two warpgroups, a block an SM): tiered_tma in the smallest tile of 16, 32 or 64
/// tokens; None for no tokens.
fn wgt_run(o: i64, k: i64, m: i64) -> Result<Option<HopRun>> {
    if m == 0 {
        return Ok(None);
    }
    let nt = match m {
        ..=16 => 16,
        17..=32 => 32,
        _ => 64,
    };
    let (name, smem) = (leaked(format!("fold_tmat_{nt}")), tmat_smem(nt));
    let nb = tma_blocks(name, smem, o, k, m, nt)?;
    Ok(Some(HopRun { name, blocks: nb, cluster: 1, threads: HOP_THREADS, smem, box_rows: nt as u32, wgp: None, need: (2 * nb * nt * 128 * 4) as usize }))
}

/// A Hopper launch: X's tensor map (rows of `x`, `m` of them, `k` columns), then the layout's words, the shape, and the kernel's own arguments in `tail`.
///
/// # Safety
/// As `linear`; `a` holds the arguments after the map, the kernel's.
unsafe fn hop_launch(r: &HopRun, x: u64, k: i64, m: i64, a: Slots, cs: Stream) -> Result<()> {
    let mut map = D::tensor_map(x, (k as u64, m as u64, (k * 2) as u64), (64, r.box_rows))?;
    let mut a = a;
    let mut ptrs = vec![&mut map as *mut TensorMap as *mut std::ffi::c_void];
    ptrs.extend(crate::dev::KernelArgs::ptrs(&mut a));
    let kern = crate::dev::here_named(r.name)?;
    kern.allow_smem(r.smem)?;
    if r.cluster > 1 {
        kern.launch_clusters(r.blocks as u32, r.threads, r.smem, r.cluster, cs, &mut ptrs)
    } else {
        kern.launch_smem([r.blocks as u32, 1, 1], [r.threads, 1, 1], r.smem, cs, &mut ptrs)
    }
}

/// The route WG on Hopper by the engine's kernels: the 12-bit layout's (glyd_gpu_mma12_linear on it), the tiered layout's (tiered_wg_linear: the step product
/// where x is not 16-byte aligned; the workspace the larger); false where the library takes it.
///
/// # Safety
/// As `linear`.
unsafe fn wg_linear(u: Unpacker, w: &Pack, x: u64, m: i64, (y, wide): (u64, bool), (ws, ws_bytes, done): (u64, usize, u64), cs: Stream) -> Result<bool> {
    let (o, k) = (w.rows, w.cols);
    if !hopper_gpu()? || o < 64 || o % 64 != 0 || k < 1 || k % 64 != 0 || m < 0 {
        return Ok(false);
    }
    match (u, w.words) {
        (Unpacker::Twelve { .. }, Words::Twelve { exc, .. }) => {
            if x % 16 != 0 || w.data % 16 != 0 || exc % 16 != 0 {
                return Ok(false);
            }
            let r = wg12_run(o, k, m)?;
            let need = r.as_ref().map_or(0, |r| r.need);
            if !fits(ws, ws_bytes, need as i64) || done == 0 {
                return Ok(false);
            }
            let Some(r) = r else { return Ok(true) };
            let Some(lead) = layout_args(u, w, None) else { return Ok(false) };
            let a = match r.wgp {
                Some((d, ncs)) => lead.i64(o).i64(k).i64(m).i64(d).i32(ncs).p(0).p(y).p(ws).p(done),
                None => lead.i64(o).i64(k).i64(m).i64(wide as i64).p(y).p(ws).p(done),
            };
            hop_launch(&r, x, k, m, a, cs)?;
            Ok(true)
        }
        (Unpacker::Tiered, Words::Tiered { blocks, .. }) => {
            if m > 64 || w.data % 16 != 0 || blocks % 16 != 0 || tuned(crate::tune!("GLYD_GPU_HT_V"), 0) != 0 {
                return Ok(false);
            }
            let r = wgt_run(o, k, m)?;
            let Some(step) = product_need(u, ROUTE_GEMM, o, k, m)? else { return Ok(false) };
            let need = r.as_ref().map_or(0, |r| r.need).max(step);
            if !fits(ws, ws_bytes, need as i64) || done == 0 {
                return Ok(false);
            }
            if x % 16 != 0 {
                return step_linear(u, w, x, (m, 0), (y, wide), (ws, ws_bytes, done), None, cs);
            }
            let Some(r) = r else { return Ok(true) };
            let Some(lead) = layout_args(u, w, None) else { return Ok(false) };
            let bb = tuned(crate::tune!("GLYD_GPU_HT_BB"), 2048).min(2048) as i32;
            hop_launch(&r, x, k, m, lead.i64(o).i64(k).i64(m).i64(wide as i64).p(y).p(ws).p(done).i32(bb), cs)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The workspace of the route WG on Hopper for W [o, k] of layout `u` and `m` tokens (mma12_wg_any's need; tiered_wg_linear's: the larger of its and the step
/// product's); None: the library's.
fn wg_need(u: Unpacker, o: i64, k: i64, m: i64) -> Result<Option<usize>> {
    if !hopper_gpu()? || o < 64 || o % 64 != 0 || k < 1 || k % 64 != 0 || m < 0 {
        return Ok(None);
    }
    match u {
        Unpacker::Twelve { .. } => Ok(Some(wg12_run(o, k, m)?.map_or(0, |r| r.need))),
        Unpacker::Tiered if m <= 64 && tuned(crate::tune!("GLYD_GPU_HT_V"), 0) == 0 => {
            let Some(step) = product_need(u, ROUTE_GEMM, o, k, m)? else { return Ok(None) };
            Ok(Some(wgt_run(o, k, m)?.map_or(0, |r| r.need).max(step)))
        }
        _ => Ok(None),
    }
}

/// kvc::RawPool (gpu/glyd_gpu_kernels.h), field for field: the raw-slab pool as a kernel takes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvRawPool {
    pub bits: u64,
    pub owner: u64,
    pub data: u64,
    pub ns: i32,
    pub plane: i64,
}

/// kvc::AttnParams (gpu/glyd_gpu_kernels.h), field for field: the decode attention's parameters, built as glyd_gpu_kv_decode_from and _decode_bf16 build them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KvAttnParams {
    pub q: u64,
    pub q_stride: i64,
    pub pool: u64,
    pub page_stride: i64,
    pub kbase: u64,
    pub vbase: u64,
    pub bt: u64,
    pub bt_stride: i64,
    pub slen: u64,
    pub ent: u64,
    pub nc: i32,
    pub raw: KvRawPool,
    pub ws_ml: u64,
    pub ws_o: u64,
    pub h: i32,
    pub g: i32,
    pub a: i32,
    pub hdrb: i32,
    pub splits: i32,
    pub hp: i32,
    pub sl2: f32,
    pub ppc_min: i32,
    pub pfloor: i32,
    pub cnt: u64,
    pub out: u64,
    pub out_stride: i64,
    pub first: u64,
    pub round: i32,
    pub kc: u64,
    pub vc: u64,
    pub cap: i32,
    pub led: u64,
}

/// The decode attention's CTA: kvc::NW warps.
const KV_NW: i64 = 4;

/// C's atoi of a development build's variable (TUNING_ENV: none in a release build).
fn atoi(v: Option<String>) -> Option<i32> {
    v.map(|v| atoll(&v) as i32)
}

/// The plan's least pages a CTA (GLYD_KV_PPC_MIN: 4 to 64, else 16), read at each call.
pub(crate) fn kv_ppc_min() -> i32 {
    atoi(crate::tune!("GLYD_KV_PPC_MIN")).filter(|v| (KV_NW as i32..=64).contains(v)).unwrap_or(4 * KV_NW as i32)
}

/// `GpuOps::kv_floor_set`'s floor (0: the GPU's own), the library's g_kv_floor.
static KV_FLOOR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The floor the decode's plan takes (`kv_floor_set`, the library's glyd_gpu_kv_floor_set): 1 to 64; 0 the GPU's own.
pub fn kv_floor_set(floor: i32) -> Result<()> {
    if !(0..=64).contains(&floor) {
        return Err(invalid("kv_floor_set"));
    }
    KV_FLOOR.store(floor, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The plan's CTAs a sequence has at least (kv_floor): GLYD_KV_FLOOR (1 to 64), else `kv_floor_set`'s, else on a GPU of 100 SMs or more 16 where the batch's
/// (sequence, kv head) pairs, 4 to an SM, are fewer than the SMs, else 1. The batch's size is B rounded up to a power of two.
fn kv_floor(b: i64, h: i64, sms: i64) -> i32 {
    let v = atoi(crate::tune!("GLYD_KV_FLOOR")).unwrap_or_else(|| KV_FLOOR.load(std::sync::atomic::Ordering::Relaxed));
    if (1..=64).contains(&v) {
        return v;
    }
    let bb = (b.max(1) as u64).next_power_of_two() as i64;
    if sms >= 100 && bb * h * 4 <= sms {
        16
    } else {
        1
    }
}

/// `kv_floor` of a decode call of `b` sequences and `h` kv heads on the current GPU.
pub(crate) fn decode_floor(b: usize, h: usize) -> Result<i64> {
    Ok(kv_floor(b as i64, h as i64, sm_count()?) as i64)
}

/// The GPU's SMs (the library's sm_count).
pub(crate) fn sm_count() -> Result<i64> {
    Ok((D::attribute(D::current_device()?, Attr::Sms)? as i64).max(1))
}

/// The CTAs a sequence of `pages` pages is split over where the grid has them (glyd_gpu_kernels.h plan_splits): one for every `ppc` pages, or `floor` where it has 4
/// pages (one a warp) for each.
pub(crate) fn kv_shares(pages: i64, ppc: i64, floor: i64) -> i64 {
    ((pages + ppc - 1) / ppc).max(floor.min((pages + KV_NW - 1) / KV_NW)).max(1)
}

/// The most CTAs a (sequence, head) is split over (glyd_gpu_kv_decode_shares, kv_splits): enough for GLYD_KV_WAVES (6) waves of the machine of the kernel that
/// loads a page ahead with the merge in it, at the batch rounded up to a power of two, capped by the longest sequence's pages (ppc_min a CTA, or the floor at 4 a
/// warp).
pub fn kv_decode_splits(b: i64, h: i64, max_pages: i64) -> Result<Option<i64>> {
    if b < 1 || !(1..=32).contains(&h) || max_pages < 1 {
        return Err(invalid("kv_decode_shares"));
    }
    let (ctas, sms) = per_sm("fold_kv_attn_pipe_1", 32 * KV_NW as u32, 0)?;
    Ok(Some(decode_splits_on(b, h, max_pages, sms * ctas, kv_floor(b, h, sms))))
}

/// `kv_decode_splits` on a GPU that runs `at_once` of the kernel's blocks at a time, a sequence's keys cut into `floor` parts at least where it has the pages.
pub(crate) fn decode_splits_on(b: i64, h: i64, max_pages: i64, at_once: i64, floor: i32) -> i64 {
    let waves = atoi(crate::tune!("GLYD_KV_WAVES")).filter(|w| (1..=64).contains(w)).unwrap_or(6) as i64;
    let bb = (b as u64).next_power_of_two() as i64;
    let want = ((at_once * waves + bb * h - 1) / (bb * h)).max(1);
    want.min(kv_shares(max_pages, kv_ppc_min() as i64, floor as i64))
}

/// Whether a development build asks for a decode kernel that is not folded (GLYD_KV_PIPE=1: the next page loaded ahead; GLYD_KV_FUSE=0: the merge a kernel of its own).
fn kv_variant() -> bool {
    crate::tune!("GLYD_KV_PIPE").is_some_and(|v| v.starts_with('1')) || crate::tune!("GLYD_KV_FUSE").is_some_and(|v| v.starts_with('0'))
}

/// The escape pool's entries (esc_of's `ent`) and its chunks, from the pool's base.
fn kv_escape(base: u64, nc: i64) -> (u64, i32) {
    if nc == 0 || base == 0 {
        return (0, 0);
    }
    (base + pool_head_bytes(nc) as u64, nc as i32)
}

/// The raw-slab pool as raw_of makes it, for pages of `hp` head-pages.
fn kv_raw(base: u64, ns: i64, hp: i64) -> KvRawPool {
    if ns == 0 || base == 0 {
        return KvRawPool::default();
    }
    let bits = ((ns + 31) / 32 + 3) / 4 * 16;
    KvRawPool { bits: base, owner: base + bits as u64, data: base + (bits + (ns + 3) / 4 * 16) as u64, ns: ns as i32, plane: hp * 2048 }
}

/// The decode attention over 12-bit pages by the engine's kernel (glyd_gpu_kv_decode_from: `first` 0 and `round` false is glyd_gpu_kv_decode), its
/// parameters as the library builds them. False where the library takes the call (arguments it refuses, with its own words for them; a variant's kernel).
///
/// # Safety
/// As `GpuOps::kv_decode_from`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_decode(
    g: &crate::ffi::KvGeom,
    group: i64,
    (pool, kbase, vbase): (u64, u64, u64),
    (q, q_stride): (u64, i64),
    (block_table, bt_stride, seq_lens, first, round): (u64, i64, u64, u64, bool),
    b: i64,
    splits: i64,
    scale: f64,
    (out, out_stride): (u64, i64),
    (ws, ws_bytes): (u64, usize),
    joined: Joined,
    cs: Stream,
) -> Result<bool> {
    let (h, d, a) = (g.heads, g.dim, g.arena);
    let esc_ok = (0..=1 << 30).contains(&g.nchunks) && (g.nchunks == 0 || (g.escape != 0 && g.escape % 16 == 0));
    let raw_ok = (0..=1 << 30).contains(&g.nslabs) && (g.nslabs == 0 || (g.raw != 0 && g.raw % 16 == 0));
    let Ok(page) = kv_page_bytes(h, d, a) else { return Ok(false) };
    if kv_variant() || d & KV_ONE != 0 || !(0..=65535).contains(&b) || g.page_stride < page || g.page_stride % 16 != 0 || pool % 16 != 0 || !esc_ok || !raw_ok {
        return Ok(false);
    }
    if b == 0 {
        return Ok(true);
    }
    let Ok(need) = kv_decode_workspace(b, h, group, d, splits) else { return Ok(false) };
    let w = h * group * d;
    if (need > 0 && (ws == 0 || ws_bytes < need))
        || q == 0
        || kbase == 0
        || vbase == 0
        || block_table == 0
        || seq_lens == 0
        || out == 0
        || q_stride < w
        || out_stride < w
        || q_stride % 2 != 0
        || q % 4 != 0
    {
        return Ok(false);
    }
    let hp = h * (d / KV_D);
    let (ent, nc) = kv_escape(g.escape, g.nchunks);
    let ws_ml = ws + KV_CNT_BYTES as u64;
    let p = KvAttnParams {
        q,
        q_stride,
        pool,
        page_stride: g.page_stride,
        kbase,
        vbase,
        bt: block_table,
        bt_stride,
        slen: seq_lens,
        ent,
        nc,
        raw: kv_raw(g.raw, g.nslabs, hp),
        ws_ml,
        ws_o: ws_ml + (kv_ml_floats(b * h * splits * group) * 4) as u64,
        h: h as i32,
        g: group as i32,
        a: a as i32,
        hdrb: ((16 * hp + 4 * (1 + KV_ND + a) + 127) & !127) as i32,
        splits: splits as i32,
        hp: hp as i32,
        sl2: (scale * std::f64::consts::LOG2_E) as f32,
        ppc_min: kv_ppc_min(),
        pfloor: kv_floor(b, h, sm_count()?),
        cnt: ws,
        out,
        out_stride,
        first,
        round: round as i32,
        led: joined.led,
        ..KvAttnParams::default()
    };
    kv_attn(p, b, d, splits, joined.tiles, cs)?;
    Ok(true)
}

/// `kv_decode` over a bf16 cache (glyd_gpu_kv_decode_bf16): the same kernel's instance of its own, its parameters as the library builds them.
///
/// # Safety
/// As `GpuOps::kv_decode_bf16`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_decode_bf16(
    (q, q_stride): (u64, i64),
    (kc, vc, block_table, bt_stride, cap): (u64, u64, u64, i64, i64),
    (seq_lens, first, b, splits): (u64, u64, i64, i64),
    (h, group, d): (i64, i64, i64),
    (scale, round): (f64, bool),
    (out, out_stride): (u64, i64),
    (ws, ws_bytes): (u64, usize),
    joined: Joined,
    cs: Stream,
) -> Result<bool> {
    if kv_variant() || d % KV_D != 0 || d < KV_D || d > 4 * KV_D || d == 3 * KV_D || !(0..=65535).contains(&b) {
        return Ok(false);
    }
    if b == 0 {
        return Ok(true);
    }
    let Ok(need) = kv_decode_workspace(b, h, group, d, splits) else { return Ok(false) };
    let w = h * group * d;
    if (need > 0 && (ws == 0 || ws_bytes < need))
        || q == 0
        || kc == 0
        || vc == 0
        || seq_lens == 0
        || out == 0
        || (block_table == 0 && !(1..=i32::MAX as i64).contains(&cap))
        || q_stride < w
        || out_stride < w
        || q_stride % 2 != 0
        || q % 4 != 0
    {
        return Ok(false);
    }
    bf16_cache_on_a_line(kc, vc)?;
    let ws_ml = ws + KV_CNT_BYTES as u64;
    let p = KvAttnParams {
        q,
        q_stride,
        bt: block_table,
        bt_stride,
        slen: seq_lens,
        ws_ml,
        ws_o: ws_ml + (kv_ml_floats(b * h * splits * group) * 4) as u64,
        h: h as i32,
        g: group as i32,
        splits: splits as i32,
        hp: (h * (d / KV_D)) as i32,
        sl2: (scale * std::f64::consts::LOG2_E) as f32,
        ppc_min: kv_ppc_min(),
        pfloor: kv_floor(b, h, sm_count()?),
        cnt: ws,
        out,
        out_stride,
        first,
        round: round as i32,
        kc,
        vc,
        cap: cap.min(i32::MAX as i64) as i32,
        led: joined.led,
        ..KvAttnParams::default()
    };
    kv_attn(p, b, d, splits, joined.tiles, cs)?;
    Ok(true)
}

/// The sequences of a decode attention call that one CTA takes together, their keys and values read once for all of them (AttnParams `led`, made by `kv_joined`; 0: each sequence by itself),
/// and the tiles of 8 query heads a CTA scores against each page (1 or 2), which `kv_joined` made `led` for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Joined {
    pub led: u64,
    pub tiles: usize,
}

/// The tiles of 8 columns the CTAs of a call of `seqs` sequences take, `group` query heads of each to a kv head: two from 256 columns (128 rows of 2 heads, 16 of 16). Measured at five shapes of kv
/// heads on an RTX 4080 SUPER and an L40S: from there two are the faster on both, and below it one, unless a few conversations have all of the rows.
pub fn joined_tiles(group: usize, seqs: usize) -> usize {
    1 + (group * seqs >= 256) as usize
}

/// The sequences of `group` query heads a kv head that a CTA of `tiles` tiles can take.
pub fn joined_most(group: usize, tiles: usize) -> usize {
    (8 * tiles / group.max(1)).max(1)
}

/// Whether a call's partials are merged by a launch of its own, not by the last CTA of a (sequence, kv head) to write its own: that CTA holds its place for as long as the
/// merge takes, alone, which more than 4 query heads of a kv head or a second tile make longer than a launch.
fn merged_apart(group: usize, tiles: usize) -> bool {
    group > 4 || tiles > 1
}

/// The sequences the CTAs of a decode attention call take together (`Joined::led`, int32 [n parts]), by the fold_kv_joined kernel: of `n` rows of the conversations `slot`
/// (int32 each, negative for a padding row), a row's query heads in `parts` sequences whose lengths and first tokens are `lens` and `first`, for one call of them all over `heads` kv heads and
/// `splits` splits, at most `most` sequences together. The kernel takes a block's sequences to have shares of as many pages, so their plan here is the call's own, its floor with it.
///
/// # Safety
/// Live buffers of those sizes; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_joined(
    slot: u64,
    (n, parts, heads): (usize, usize, usize),
    (lens, first): (u64, u64),
    splits: i64,
    most: usize,
    led: u64,
    cs: Stream,
) -> Result<()> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let g = [((n * parts) as u32).div_ceil(256), 1, 1];
    let floor = decode_floor(n * parts, heads)? as i32;
    launch!(here::<kt::fold_kv_joined>()?, g, [256, 1, 1], cs; slot, n as i32, parts as i32, lens, first, splits as i32, kv_ppc_min(), floor, most as i32, led)
}

/// The decode attention's kernels of one call (no page loaded ahead): grid (H, B, splits), 4 warps, by the head's width, the cache's kind, the tiles a CTA scores (`Joined`) and where the partials are
/// merged (`merged_apart`: then the merge's launch after it, a block a (sequence, kv head)).
unsafe fn kv_attn(p: KvAttnParams, b: i64, d: i64, splits: i64, tiles: usize, cs: Stream) -> Result<()> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let (g, blk) = ([p.h as u32, b as u32, splits as u32], [32 * KV_NW as u32, 1, 1]);
    let (kind, group) = ((p.kc != 0, d / KV_D), p.g as usize);
    if !merged_apart(group, tiles) {
        return match kind {
            (false, 1) => launch!(here::<kt::fold_kv_attn_1>()?, g, blk, cs; p),
            (false, 2) => launch!(here::<kt::fold_kv_attn_2>()?, g, blk, cs; p),
            (false, _) => launch!(here::<kt::fold_kv_attn_4>()?, g, blk, cs; p),
            (true, 1) => launch!(here::<kt::fold_kv_attn_bf16_1>()?, g, blk, cs; p),
            (true, 2) => launch!(here::<kt::fold_kv_attn_bf16_2>()?, g, blk, cs; p),
            (true, _) => launch!(here::<kt::fold_kv_attn_bf16_4>()?, g, blk, cs; p),
        };
    }
    if tiles > 1 {
        match kind {
            (false, 1) => launch!(here::<kt::fold_kv_attn_two_1>()?, g, blk, cs; p),
            (false, 2) => launch!(here::<kt::fold_kv_attn_two_2>()?, g, blk, cs; p),
            (false, _) => launch!(here::<kt::fold_kv_attn_two_4>()?, g, blk, cs; p),
            (true, 1) => launch!(here::<kt::fold_kv_attn_bf16_two_1>()?, g, blk, cs; p),
            (true, 2) => launch!(here::<kt::fold_kv_attn_bf16_two_2>()?, g, blk, cs; p),
            (true, _) => launch!(here::<kt::fold_kv_attn_bf16_two_4>()?, g, blk, cs; p),
        }?;
    } else {
        match kind {
            (false, 1) => launch!(here::<kt::fold_kv_attn_own_1>()?, g, blk, cs; p),
            (false, 2) => launch!(here::<kt::fold_kv_attn_own_2>()?, g, blk, cs; p),
            (false, _) => launch!(here::<kt::fold_kv_attn_own_4>()?, g, blk, cs; p),
            (true, 1) => launch!(here::<kt::fold_kv_attn_bf16_own_1>()?, g, blk, cs; p),
            (true, 2) => launch!(here::<kt::fold_kv_attn_bf16_own_2>()?, g, blk, cs; p),
            (true, _) => launch!(here::<kt::fold_kv_attn_bf16_own_4>()?, g, blk, cs; p),
        }?;
    }
    let g = [(b * p.h as i64) as u32, 1, 1];
    match d / KV_D {
        1 => {
            launch!(here::<kt::fold_kv_merge_1>()?, g, [256, 1, 1], cs; p.ws_ml, p.ws_o, p.out, p.out_stride, p.h, p.g, p.splits, p.ppc_min, p.pfloor, p.slen, p.first)
        }
        2 => {
            launch!(here::<kt::fold_kv_merge_2>()?, g, [256, 1, 1], cs; p.ws_ml, p.ws_o, p.out, p.out_stride, p.h, p.g, p.splits, p.ppc_min, p.pfloor, p.slen, p.first)
        }
        _ => {
            launch!(here::<kt::fold_kv_merge_4>()?, g, [256, 1, 1], cs; p.ws_ml, p.ws_o, p.out, p.out_stride, p.h, p.g, p.splits, p.ppc_min, p.pfloor, p.slen, p.first)
        }
    }
}

/// kvc::PrefillParams (gpu/glyd_gpu_kernels.h), field for field: the prompt attention's parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KvPrefillParams {
    pub q: u64,
    pub q_stride: i64,
    pub key: u64,
    pub key_stride: i64,
    pub value: u64,
    pub value_stride: i64,
    pub pool: u64,
    pub page_stride: i64,
    pub kbase: u64,
    pub vbase: u64,
    pub bt: u64,
    pub ent: u64,
    pub nc: i32,
    pub raw: KvRawPool,
    pub sinks: u64,
    pub out: u64,
    pub out_stride: i64,
    pub kc: u64,
    pub vc: u64,
    pub cap: i32,
    pub n: i32,
    pub start: i32,
    pub window: i32,
    pub g: i32,
    pub a: i32,
    pub hdrb: i32,
    pub hp: i32,
    pub round: i32,
    pub sl2: f32,
    pub icap: f32,
    pub capl2: f32,
}

/// The rows and scores' arguments both prompt attentions share, as the library checks them; false where it refuses them.
fn kv_rows_ok(h: i64, g: i64, n: i64, start: i64, window: i64, scale: f64, softcap: f64) -> bool {
    n >= 0
        && start >= 0
        && window >= 0
        && start + n <= i32::MAX as i64
        && g >= 1
        && h * g <= 65535
        && softcap >= 0.0
        && scale.is_finite()
        && softcap.is_finite()
}

/// The scores' three numbers of PrefillParams: scale log2 e, scale / softcap (0: none), softcap log2 e.
fn kv_scores(scale: f64, softcap: f64) -> (f32, f32, f32) {
    let l2 = std::f64::consts::LOG2_E;
    ((scale * l2) as f32, if softcap > 0.0 { (scale / softcap) as f32 } else { 0.0 }, (softcap * l2) as f32)
}

/// glyd_gpu_kv_prefill's and _prefill_bf16's launch: rows of 16 by the CTA's groups (4 for heads of 128 and 256, 2 for 512), a CTA a query head, the shared
/// memory kvc::pf_shared takes (allowed first where past 48 KiB; refused as the library refuses where the GPU has not that much: CUDA_ERROR_NOT_SUPPORTED).
unsafe fn kv_prefill_launch(p: KvPrefillParams, hg: i64, hv: i64, cs: Stream) -> Result<()> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    const PSP: i64 = 33;
    // (kvc::pf_keys: a tile's keys, one page for heads of 512 in the code of a GPU whose blocks have 64 KiB at most)
    let keys = if hv == 4 && current_cc()?.1 .0 < 8 { 16 } else { 32 };
    let groups = if hv == 4 { 2 } else { 4 };
    let shared = (2 * keys * (KV_D * hv + 8) * 2 + if hv > 1 { groups * hv * 16 * PSP * 4 } else { 0 }) as u32;
    let (g, b) = ([((p.n as i64 + 16 * groups - 1) / (16 * groups)) as u32, hg as u32, 1], [(32 * groups * hv) as u32, 1, 1]);
    let allow = |k: &crate::dev::Kernel| {
        if shared > 48 * 1024 && k.allow_smem(shared).is_err() {
            return Err(Error::of(Kind::of_status(801), "kv_prefill: operation not supported (801)"));
        }
        Ok(())
    };
    match hv {
        1 => {
            let k = here::<kt::fold_kv_prefill_1>()?;
            allow(&k)?;
            launch!(k, g, b, smem shared, cs; p)
        }
        2 => {
            let k = here::<kt::fold_kv_prefill_2>()?;
            allow(&k)?;
            launch!(k, g, b, smem shared, cs; p)
        }
        _ => {
            let k = here::<kt::fold_kv_prefill_4>()?;
            allow(&k)?;
            launch!(k, g, b, smem shared, cs; p)
        }
    }
}

/// A prompt chunk's attention over 12-bit pages by the engine's kernel (glyd_gpu_kv_prefill), its parameters as the library builds them; false where the
/// library takes the call (arguments it refuses, with its own words).
///
/// # Safety
/// As `GpuOps::kv_prefill`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_prefill(
    g: &crate::ffi::KvGeom,
    group: i64,
    (pool, kbase, vbase, block_table): (u64, u64, u64, u64),
    (q, q_stride): (u64, i64),
    rows: Option<(u64, i64, u64, i64)>,
    (n, start, window): (i64, i64, i64),
    (scale, round, softcap, sinks): (f64, bool, f64, u64),
    (out, out_stride): (u64, i64),
    cs: Stream,
) -> Result<bool> {
    let (h, d, a) = (g.heads, g.dim, g.arena);
    let (key, key_stride, value, value_stride) = rows.unwrap_or((0, 0, 0, 0));
    let esc_ok = (0..=1 << 30).contains(&g.nchunks) && (g.nchunks == 0 || (g.escape != 0 && g.escape % 16 == 0));
    let raw_ok = (0..=1 << 30).contains(&g.nslabs) && (g.nslabs == 0 || (g.raw != 0 && g.raw % 16 == 0));
    let Ok(page) = kv_page_bytes(h, d, a) else { return Ok(false) };
    if d & KV_ONE != 0
        || g.page_stride < page
        || g.page_stride % 16 != 0
        || pool % 16 != 0
        || !esc_ok
        || !raw_ok
        || !kv_rows_ok(h, group, n, start, window, scale, softcap)
    {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    let w = h * group * d;
    let refused = q == 0
        || out == 0
        || kbase == 0
        || vbase == 0
        || (start > 0 && block_table == 0)
        || (key == 0 && block_table == 0)
        || q_stride < w
        || out_stride < w
        || q_stride % 2 != 0
        || out_stride % 2 != 0
        || q % 4 != 0
        || out % 4 != 0
        || (key != 0
            && (value == 0 || key_stride < h * d || value_stride < h * d || key_stride % 8 != 0 || value_stride % 8 != 0 || key % 16 != 0 || value % 16 != 0));
    if refused {
        return Ok(false);
    }
    let hp = h * (d / KV_D);
    let (ent, nc) = kv_escape(g.escape, g.nchunks);
    let (sl2, icap, capl2) = kv_scores(scale, softcap);
    let p = KvPrefillParams {
        q,
        q_stride,
        key,
        key_stride,
        value,
        value_stride,
        pool,
        page_stride: g.page_stride,
        kbase,
        vbase,
        bt: block_table,
        ent,
        nc,
        raw: kv_raw(g.raw, g.nslabs, hp),
        sinks,
        out,
        out_stride,
        n: n as i32,
        start: start as i32,
        window: window.min(i32::MAX as i64) as i32,
        g: group as i32,
        a: a as i32,
        hdrb: ((16 * hp + 4 * (1 + KV_ND + a) + 127) & !127) as i32,
        hp: hp as i32,
        round: round as i32,
        sl2,
        icap,
        capl2,
        ..KvPrefillParams::default()
    };
    kv_prefill_launch(p, h * group, d / KV_D, cs)?;
    Ok(true)
}

/// `kv_prefill` over a bf16 cache (glyd_gpu_kv_prefill_bf16; no sinks, as the engine calls it).
///
/// # Safety
/// As `GpuOps::kv_prefill_bf16`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_prefill_bf16(
    (q, q_stride): (u64, i64),
    (kc, vc, block_table, cap): (u64, u64, u64, i64),
    (n, start, window): (i64, i64, i64),
    (h, group, d): (i64, i64, i64),
    (scale, round, softcap): (f64, bool, f64),
    (out, out_stride): (u64, i64),
    cs: Stream,
) -> Result<bool> {
    if d % KV_D != 0 || d < KV_D || d > 4 * KV_D || d == 3 * KV_D || h < 1 || !kv_rows_ok(h, group, n, start, window, scale, softcap) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    let w = h * group * d;
    let refused = q == 0
        || out == 0
        || kc == 0
        || vc == 0
        || (block_table == 0 && !(1..=i32::MAX as i64).contains(&cap))
        || q_stride < w
        || out_stride < w
        || q_stride % 2 != 0
        || out_stride % 2 != 0
        || q % 4 != 0
        || out % 4 != 0
        || kc % 16 != 0
        || vc % 16 != 0;
    if refused {
        return Ok(false);
    }
    let (sl2, icap, capl2) = kv_scores(scale, softcap);
    let p = KvPrefillParams {
        q,
        q_stride,
        bt: block_table,
        out,
        out_stride,
        kc,
        vc,
        cap: cap.min(i32::MAX as i64) as i32,
        n: n as i32,
        start: start as i32,
        window: window.min(i32::MAX as i64) as i32,
        g: group as i32,
        hp: (h * (d / KV_D)) as i32,
        round: round as i32,
        sl2,
        icap,
        capl2,
        ..KvPrefillParams::default()
    };
    kv_prefill_launch(p, h * group, d / KV_D, cs)?;
    Ok(true)
}

/// kvc::EscapePool (gpu/glyd_gpu_kernels.h), field for field: the escape pool as the write kernel takes it (esc_of).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvEscapePool {
    pub bits: u64,
    pub owner: u64,
    pub ent: u64,
    pub nc: i32,
}

/// kvc::WriteParams (gpu/glyd_gpu_kernels.h), field for field: the write kernel's parameters, built as glyd_gpu_kv_write builds them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvWriteParams {
    pub key: u64,
    pub value: u64,
    pub key_stride: i64,
    pub value_stride: i64,
    pub slots: u64,
    pub pool: u64,
    pub page_stride: i64,
    pub kbase: u64,
    pub vbase: u64,
    pub status: u64,
    pub esc: KvEscapePool,
    pub raw: KvRawPool,
    pub lost: u64,
    pub nlost: i64,
    pub ring: u32,
    pub layer_tag: u32,
    pub n: i32,
    pub h: i32,
    pub a: i32,
    pub lean: i32,
    pub one: i32,
}

/// The escape pool as esc_of makes it: its bitmap, its owners and its chunks' entries, from the pool's base.
fn kv_escape_pool(base: u64, nc: i64) -> KvEscapePool {
    if nc == 0 || base == 0 {
        return KvEscapePool::default();
    }
    let bits = ((nc + 31) / 32 + 3) / 4 * 16;
    KvEscapePool { bits: base, owner: base + bits as u64, ent: base + pool_head_bytes(nc) as u64, nc: nc as i32 }
}

/// The pool checks the library makes of a KV call (kv_escape_ok, kv_raw_ok, the page's bytes and alignment); false where it refuses them.
fn kv_pools_ok(g: &crate::ffi::KvGeom, pool: u64) -> bool {
    let esc_ok = (0..=1 << 30).contains(&g.nchunks) && (g.nchunks == 0 || (g.escape != 0 && g.escape % 16 == 0));
    let raw_ok = (0..=1 << 30).contains(&g.nslabs) && (g.nslabs == 0 || (g.raw != 0 && g.raw % 16 == 0));
    kv_page_bytes(g.heads, g.dim, g.arena).is_ok_and(|page| g.page_stride >= page && g.page_stride % 16 == 0 && pool % 16 == 0) && esc_ok && raw_ok
}

/// `n` tokens' keys and values into the layer's pool by the engine's write kernel (glyd_gpu_kv_write): a CTA a token, 256 threads; the layer's owner tag,
/// the status rings and the lost blocks' bits as the library passes them, GLYD_KV_LEAN (development builds) as it reads it. False where the library takes it.
///
/// # Safety
/// As `GpuOps::kv_write`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_write(
    g: &crate::ffi::KvGeom,
    (pool, kbase, vbase, layer): (u64, u64, u64, i64),
    (key, key_stride, value, value_stride, slots, n): (u64, i64, u64, i64, u64, i64),
    (status, lost, nlost, ring): (u64, u64, i64, i64),
    cs: Stream,
) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let (h, d) = (g.heads, g.dim);
    if !(0..=i32::MAX as i64).contains(&n) || status == 0 || !kv_pools_ok(g, pool) {
        return Ok(false);
    }
    if !(0..=254).contains(&layer) || nlost < 0 || (nlost > 0 && (lost == 0 || lost % 4 != 0)) || !(1..=1 << 24).contains(&ring) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    let (dm, one) = (kv_dim(d), d & KV_ONE != 0);
    if key == 0 || slots == 0 || kbase == 0 || key_stride < h * dm || key_stride % 2 != 0 || key % 4 != 0 {
        return Ok(false);
    }
    if !one && (value == 0 || vbase == 0 || value_stride < h * dm || value_stride % 2 != 0 || value % 4 != 0) {
        return Ok(false);
    }
    let hp = h * (dm / KV_D);
    let esc = kv_escape_pool(g.escape, g.nchunks);
    let p = KvWriteParams {
        key,
        value,
        key_stride,
        value_stride,
        slots,
        pool,
        page_stride: g.page_stride,
        kbase,
        vbase,
        status,
        esc,
        raw: kv_raw(g.raw, g.nslabs, hp),
        lost: if nlost > 0 { lost } else { 0 },
        nlost,
        ring: ring as u32,
        layer_tag: ((layer + 1) as u32) << 24,
        n: n as i32,
        h: hp as i32,
        a: g.arena as i32,
        lean: !crate::tune!("GLYD_KV_LEAN").is_some_and(|v| v.starts_with('0')) as i32,
        one: one as i32,
    };
    launch!(here::<kt::fold_kv_write>()?, [n as u32, 1, 1], [256, 1, 1], cs; p)?;
    Ok(true)
}

/// Pages `pages` [n] back to bf16 keys and values [n][16][H][D] by the engine's kernel (glyd_gpu_kv_unpack: a warp a (page, head-page), 4 a CTA; one stream:
/// the keys alone, into `out_k`). False where the library takes it.
///
/// # Safety
/// As `GpuOps::kv_unpack`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_unpack(
    g: &crate::ffi::KvGeom,
    (pool, kbase, vbase): (u64, u64, u64),
    pages: u64,
    n: i64,
    (out_k, out_v): (u64, u64),
    cs: Stream,
) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let one = g.dim & KV_ONE != 0;
    let hp = g.heads * (kv_dim(g.dim) / KV_D);
    if n < 0 || n * hp > i32::MAX as i64 || !kv_pools_ok(g, pool) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    if pages == 0 || kbase == 0 || out_k == 0 || (!one && (vbase == 0 || out_v == 0)) {
        return Ok(false);
    }
    let (ent, nc) = kv_escape(g.escape, g.nchunks);
    let raw = kv_raw(g.raw, g.nslabs, hp);
    let (vb, ov) = if one { (kbase, out_k) } else { (vbase, out_v) };
    let grid = [((n * hp + 3) / 4) as u32, 1, 1];
    launch!(here::<kt::fold_kv_unpack>()?, grid, [128, 1, 1], cs; pool, g.page_stride, pages, n as i32, kbase, vb, hp as i32, g.arena as i32, ent, nc, raw, out_k, ov, one as i32)?;
    Ok(true)
}

/// Pages `pages` [n] into the bf16 staging cache `out` [blocks][16][H][2 D], page j into block `dst`[j], by the engine's kernel (glyd_gpu_kv_gather). False
/// where the library takes it.
///
/// # Safety
/// As `GpuOps::kv_gather`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_gather(g: &crate::ffi::KvGeom, (pool, kbase, vbase): (u64, u64, u64), (pages, dst, n): (u64, u64, i64), out: u64, cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let hp = g.heads * (kv_dim(g.dim) / KV_D);
    if g.dim & KV_ONE != 0 || n < 0 || n * hp > i32::MAX as i64 || !kv_pools_ok(g, pool) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    if pages == 0 || dst == 0 || kbase == 0 || vbase == 0 || out == 0 || out % 4 != 0 {
        return Ok(false);
    }
    let (ent, nc) = kv_escape(g.escape, g.nchunks);
    let raw = kv_raw(g.raw, g.nslabs, hp);
    let (grid, blk) = ([((n * hp + 3) / 4) as u32, 1, 1], [128u32, 1, 1]);
    let args = (pool, g.page_stride, pages, dst, n as i32, kbase, vbase, hp as i32, g.arena as i32, ent, nc, raw, out);
    match g.dim / KV_D {
        1 => {
            launch!(here::<kt::fold_kv_gather_1>()?, grid, blk, cs; args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9, args.10, args.11, args.12)
        }
        2 => {
            launch!(here::<kt::fold_kv_gather_2>()?, grid, blk, cs; args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9, args.10, args.11, args.12)
        }
        _ => {
            launch!(here::<kt::fold_kv_gather_4>()?, grid, blk, cs; args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8, args.9, args.10, args.11, args.12)
        }
    }?;
    Ok(true)
}

/// The pages of the blocks `blocks` [n] of the layer's pool cleared by the engine's kernel (glyd_gpu_kv_release: a warp a block, its chunks or its slab back to
/// their pools by owner; no lost blocks' bits, as the engine calls it). False where the library takes it.
///
/// # Safety
/// As `Lib::kv_release`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_release(g: &crate::ffi::KvGeom, pool: u64, nblocks: i64, blocks: u64, n: i64, layer: i64, status: u64, cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    if !(0..=i32::MAX as i64).contains(&n) || nblocks < 0 || status == 0 || !kv_pools_ok(g, pool) || !(0..=254).contains(&layer) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    if blocks == 0 {
        return Ok(false);
    }
    let hp = g.heads * (kv_dim(g.dim) / KV_D);
    let (esc, raw, tag) = (kv_escape_pool(g.escape, g.nchunks), kv_raw(g.raw, g.nslabs, hp), ((layer + 1) as u32) << 24);
    launch!(here::<kt::fold_kv_release>()?, [n as u32, 1, 1], [32, 1, 1], cs; pool, g.page_stride, nblocks, blocks, hp as i32, esc, raw, tag, status, 0u64, 0i64)?;
    Ok(true)
}

/// The pages of the blocks `pages` [n] of the layer's pool into n images at `out` (`kv_image_bytes` apart) by the engine's kernel (glyd_gpu_kv_save: a CTA a
/// page, 128 threads); `moved` [n] (0: none) the bytes written for each. False where the library takes it.
///
/// # Safety
/// As `Lib::kv_save`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_save(g: &crate::ffi::KvGeom, pool: u64, nblocks: i64, pages: u64, n: i64, layer: i64, (out, moved): (u64, u64), cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    if !(0..=i32::MAX as i64).contains(&n) || nblocks < 0 || !kv_pools_ok(g, pool) || !(0..=254).contains(&layer) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    if pages == 0 || out == 0 || out % 16 != 0 || moved % 4 != 0 {
        return Ok(false);
    }
    let hp = g.heads * (kv_dim(g.dim) / KV_D);
    let (pb, ib) = (kv_page_bytes(g.heads, g.dim, g.arena)?, kv_image_bytes(g.heads, g.dim, g.arena)?);
    let (esc, raw, tag) = (kv_escape_pool(g.escape, g.nchunks), kv_raw(g.raw, g.nslabs, hp), ((layer + 1) as u32) << 24);
    launch!(here::<kt::fold_kv_save>()?, [n as u32, 1, 1], [128, 1, 1], cs; pool, g.page_stride, nblocks, pages, pb, ib, hp as i32, esc, raw, tag, out, moved)?;
    Ok(true)
}

/// The images `img` [n] (`kv_save`'s) into the pages of the blocks `dst` [n] of the layer's pool by the engine's kernel (glyd_gpu_kv_load: a CTA a page, 128
/// threads; a page that finds no chunk or slab is void, named in `status`'s ring of `ring` places). False where the library takes it.
///
/// # Safety
/// As `Lib::kv_load`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_load(
    g: &crate::ffi::KvGeom,
    (img, dst, n): (u64, u64, i64),
    pool: u64,
    nblocks: i64,
    layer: i64,
    (status, ring): (u64, i64),
    cs: Stream,
) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    if !(0..=i32::MAX as i64).contains(&n) || nblocks < 0 || status == 0 || !kv_pools_ok(g, pool) {
        return Ok(false);
    }
    if !(0..=254).contains(&layer) || !(1..=1 << 24).contains(&ring) {
        return Ok(false);
    }
    if n == 0 {
        return Ok(true);
    }
    if img == 0 || dst == 0 || img % 16 != 0 {
        return Ok(false);
    }
    let hp = g.heads * (kv_dim(g.dim) / KV_D);
    let (pb, ib) = (kv_page_bytes(g.heads, g.dim, g.arena)?, kv_image_bytes(g.heads, g.dim, g.arena)?);
    let (esc, raw, tag) = (kv_escape_pool(g.escape, g.nchunks), kv_raw(g.raw, g.nslabs, hp), ((layer + 1) as u32) << 24);
    launch!(here::<kt::fold_kv_load>()?, [n as u32, 1, 1], [128, 1, 1], cs; img, dst, pb, ib, pool, g.page_stride, nblocks, hp as i32, esc, raw, tag, status, ring as u32)?;
    Ok(true)
}

/// A kernel's arguments by value, each in an 8-byte slot (a 4-byte one in the slot's low bytes: little-endian), for kernels picked by name at run time (the
/// experts' many instances); `the_experts_arguments_are_the_kernels` holds the order and types to the kernels' own (crate::kt).
#[derive(Default)]
struct Slots(Vec<u64>, String);

impl Slots {
    fn p(mut self, v: u64) -> Self {
        self.0.push(v);
        self.1.push_str("u64, ");
        self
    }
    fn i64(mut self, v: i64) -> Self {
        self.0.push(v as u64);
        self.1.push_str("i64, ");
        self
    }
    fn i32(mut self, v: i32) -> Self {
        self.0.push(v as u32 as u64);
        self.1.push_str("i32, ");
        self
    }
    fn u32(mut self, v: u32) -> Self {
        self.0.push(v as u64);
        self.1.push_str("u32, ");
        self
    }
}

impl crate::dev::KernelArgs for Slots {
    fn ptrs(&mut self) -> Vec<*mut std::ffi::c_void> {
        self.0.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect()
    }
}

/// The experts' layouts the grouped products take, by the name their kernels carry (glyd_gpu_mma_moe reads Int6, Int5, Int4, Int4H, Fp4, Fp4R and the tiered
/// layout's words, glyd_gpu_mma12_moe the 12-bit layout's, glyd_gpu_mma_moe_placed the tiered layout's places).
fn moe_name(u: Unpacker) -> Option<&'static str> {
    Some(match u {
        Unpacker::Tiered => "tiered",
        Unpacker::Int6 => "int6",
        Unpacker::Int5 => "int5",
        Unpacker::Int4 => "int4",
        Unpacker::Int4H(_) => "int4h",
        Unpacker::Fp4 => "fp4",
        Unpacker::Fp4R { .. } => "fp4r",
        Unpacker::Gguf { .. } => "gguf",
        Unpacker::Twelve { .. } => "twelve",
        _ => return None,
    })
}

/// A layout's words, the first arguments of its experts' kernels (`placed`: a tiered stack's places, their steps an expert and their blocks' stride).
fn layout_args(u: Unpacker, w: &Pack, placed: Option<(i64, i64)>) -> Option<Slots> {
    let s = Slots::default().p(w.data);
    Some(match (u, w.words) {
        (Unpacker::Tiered, Words::Tiered { blocks, block_base, tiers: t }) => {
            let s = s.p(blocks).p(block_base).u32(t[0]).u32(t[1]).u32(t[2]);
            match placed {
                Some((per, stride)) => s.i64(per).i64(stride),
                None => s,
            }
        }
        (Unpacker::Compact, Words::Tiered { blocks, block_base, tiers: t }) => s.p(blocks).p(block_base).u32(t[0]).u32(t[1]).u32(t[2]),
        (Unpacker::Int6 | Unpacker::Int5 | Unpacker::Int4 | Unpacker::Fp4 | Unpacker::Int3, Words::Tiered { blocks, .. }) => s.p(blocks),
        (Unpacker::Int4H(base), Words::Tiered { blocks, .. }) => s.p(blocks).u32(base),
        (Unpacker::Fp4R { ks, mg, sh } | Unpacker::Gguf { ks, mg, sh }, Words::Tiered { blocks, .. }) => s.p(blocks).u32(ks).u32(mg).u32(sh),
        (Unpacker::Twelve { hb4, xmax }, Words::Twelve { exc, exc_base, .. }) => s.p(exc).p(exc_base).u32(hb4).i32(xmax),
        _ => return None,
    })
}

/// A kernel name made at run time, kept for the process (the experts' instances: a few hundred names at most).
fn leaked(name: String) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = names.iter().find(|n| **n == name) {
        return n;
    }
    let n: &'static str = Box::leak(name.into_boxed_str());
    names.push(n);
    n
}

/// The GPU's kind as the experts' plans read it: an HBM part (hbm_gpu: compute capability 8.0, 9.0 or 10.0), an H100 (9.0 and "H100" in its name), the A100's
/// architecture (8.0).
fn moe_gpu() -> Result<(bool, bool, bool)> {
    let (dev, (major, minor)) = current_cc()?;
    let hbm = minor == 0 && (8..=10).contains(&major);
    let h100 = (major, minor) == (9, 0) && name_words(&D::name(dev)?).contains(&("h100", true));
    Ok((hbm, h100, (major, minor) == (8, 0)))
}

/// The blocks splitting K for the experts' products (moe_splits): up to the blocks the GPU holds at once (an SM's one, an HBM part's two; GLYD_GPU_MOE_SLOTS),
/// at least 256 columns each.
fn moe_splits(units: i64, k: i64, hbm: bool) -> Result<i64> {
    Ok((moe_slots_of(hbm)? / units).min(k / 256).max(1))
}

/// Whether the step products leave K whole for a layer of `experts` experts of `units` units of rows (`moe_splits`): each sum is then one block's own.
pub(crate) fn moe_whole_k(experts: usize, units: usize, k: usize) -> Result<bool> {
    Ok(moe_splits((units * experts) as i64, k as i64, moe_gpu()?.0)? == 1)
}

/// The blocks the GPU holds at once for the experts' products (`moe_splits`' slots: its SMs, twice on an HBM part; GLYD_GPU_MOE_SLOTS).
fn moe_slots_of(hbm: bool) -> Result<i64> {
    let forced = tuned(crate::tune!("GLYD_GPU_MOE_SLOTS"), 0);
    Ok(if forced != 0 { forced } else { sm_count()? * if hbm { 2 } else { 1 } })
}

/// `moe_slots_of` the GPU current on this thread: what splits the K of its experts' products over blocks, which the host's pairs in the GPU's order replay
/// (`cpu_fp4::GpuOrder`).
pub fn moe_slots() -> Result<i64> {
    moe_slots_of(moe_gpu()?.0)
}

/// The experts' wgmma route from this many tokens a step on Hopper (GLYD_GPU_MOE_WG; an H100's 17, else 0: not).
fn moe_wg_from(_h100: bool) -> i64 {
    // (never by default, as mma_moe_run: the wgmma route adds a row's terms in another order than the step products)
    tuned(crate::tune!("GLYD_GPU_MOE_WG"), 0)
}

/// `GpuOps::moe_workspace` by the library's plan (mma_moe_run's need: the weighted sums' Y32 and the splits' parts, [P][O] floats each); None: the
/// library's (Hopper's wgmma route where a development build's GLYD_GPU_MOE_WG asks for it, a call it refuses).
pub fn moe_workspace(twelve: bool, experts: i64, o: i64, cols: i64, t: i64, k: i64, act: i64, weighted: bool) -> Result<Option<usize>> {
    if !(1..=12288).contains(&experts) || o < 64 || o % 64 != 0 || cols < 16 || cols % 16 != 0 || t < 0 || k < 1 || !(0..=2).contains(&act) {
        return Ok(None);
    }
    if act != 0 && (o % 128 != 0 || weighted) {
        return Ok(None);
    }
    let (hbm, h100, _) = moe_gpu()?;
    let p = t * k;
    let units = if act != 0 { o / 128 } else { o / 64 };
    // (K's split by the layer's shape alone, never the pairs: mma_moe_run's)
    let splits = if p > 0 { moe_splits(units * experts, cols, hbm)? } else { 1 };
    let mut bytes = (weighted as i64 + if splits > 1 { splits } else { 0 }) * p * o * 4;
    // (a release's FP4 blocks, where this process holds some: the pairs' rounded input beside the weighted sums)
    if !twelve && crate::fp4_held::any() {
        bytes = bytes.max(weighted as i64 * p * o * 4 + blocks_room(p, cols) as i64);
    }
    // (the 12-bit layout's wgmma route on Hopper, which GLYD_GPU_MOE_WG asks for: the library's, its tail its own)
    if twelve && moe_wg_from(h100) > 0 && p > 0 && hopper_gpu()? {
        return Ok(None);
    }
    Ok(Some(bytes as usize))
}

/// The prompt kernel's block (MoeP in gpu/glyd_gpu_kernels.h): its threads, its shared memory, the pairs of a tile.
const MOEP_THREADS: u32 = 256;
const MOEP_SHARED: u32 = 16384 + 16384 + 65536;
const MOEP_TILE: i64 = 128;

/// The pairs an expert, on average over the call's experts, from which the experts' products take the prompt kernel (`moe_prompt_tiles`): the first
/// product's (the rows a token's) and the second's. Measured on an RTX 4080 SUPER (benchmarks/gpu/rtx4080s-experts-prompt-kernel-2026-12-06): with
/// the experts drawn evenly the second product is the faster from 55 to 64 pairs an expert and the first from about 80 to 96, on Granite Swash 3B's
/// and Mellum 2.1 12B's shapes; a real router's uneven choices favour the prompt kernel more (its tiles fill).
pub const MOE_PROMPT_FROM: [i64; 2] = [96, 64];

/// A check's choice of the experts' kernel for the process (`moe_prompt_force`): 0 the rule's, 1 the step products always, 2 the prompt kernel wherever it
/// can run.
static MOE_PROMPT_FORCE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The prompt kernel's launches of the process: a check's proof of which kernel a product took.
static MOE_PROMPT_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The prompt kernel's launches so far.
pub fn moe_prompt_launches() -> u64 {
    MOE_PROMPT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The experts' kernel a check asks for (`glyd-engine moecheck --kernels` holds the two to the same bits): None the rule's own, Some(false) the step products
/// for every call, Some(true) the prompt kernel for every call it can take, whatever its pairs.
pub fn moe_prompt_force(prompt: Option<bool>) {
    MOE_PROMPT_FORCE.store(prompt.map_or(0, |p| 1 + p as i32), std::sync::atomic::Ordering::Relaxed);
}

/// Whether a GPU of this code (`gpu_code`) and so many processors takes the experts' prompt kernel by itself: every Ada one, and a whole Hopper GPU.
pub(crate) fn prompt_kernel_on(code: i64, sms: i64) -> bool {
    generation(code) == ADA || whole_hopper(code, sms)
}

/// Whether the experts' products of a call of `p` pairs over `experts` experts take the prompt kernel (mma_moe_prompt_body: 128 pairs of an expert a block, a
/// weight decoded once for them), and its grid's tiles of pairs an expert; None: the step products. Either kernel gives a pair the same bits (the prompt kernel
/// adds each sum's terms in the step products' order), so the choice follows what is faster alone: from `MOE_PROMPT_FROM` pairs an expert on average, on
/// the GPUs where it was measured (`prompt_kernel_on`): Ada's, and whole Hopper ones by an H100 PCIe (the first product of 128 experts of 1856 by 2688: the step products at 48 pairs
/// an expert, this one at 96). A layer whose step products split K over blocks (few experts of few rows) keeps them, as do AMD's build, the 64 KiB mode and
/// an expert cache's places (the caller's).
fn moe_prompt_tiles(experts: i64, p: i64, t: i64, splits: i64, x: u64, first: bool) -> Result<Option<i64>> {
    if crate::dev::smem64() || splits != 1 || x % 16 != 0 || p < 1 {
        return Ok(None);
    }
    let force = MOE_PROMPT_FORCE.load(std::sync::atomic::Ordering::Relaxed);
    // (GLYD_ENGINE_MOE_PROMPT, and _GU and _DN for the first and the second product alone: the pairs an expert; negative: never)
    let from = tuned(crate::tune!("GLYD_ENGINE_MOE_PROMPT"), MOE_PROMPT_FROM[!first as usize]);
    let from = if first { tuned(crate::tune!("GLYD_ENGINE_MOE_PROMPT_GU"), from) } else { tuned(crate::tune!("GLYD_ENGINE_MOE_PROMPT_DN"), from) };
    if force == 1 || (force == 0 && (from < 0 || p < from * experts)) {
        return Ok(None);
    }
    if force == 0 && !here_is(prompt_kernel_on) {
        return Ok(None);
    }
    // (a tile a block along x, and every tiles-th on by the same block while the expert has pairs: twice the average expert's tiles, so that few blocks find
    // no pairs and an expert with many is still spread; GLYD_ENGINE_MOE_PROMPT_X: the number itself)
    let most = (t + MOEP_TILE - 1) / MOEP_TILE;
    let tiles = tuned(crate::tune!("GLYD_ENGINE_MOE_PROMPT_X"), (2 * p / experts.min(p) + MOEP_TILE - 1) / MOEP_TILE);
    Ok(Some(tiles.clamp(1, most.max(1))))
}

/// The pairs an expert, on average over the layer's experts, up to which the step products take an expert's pairs 16 at a time however many tokens the call has. A group of 16 leaves room for two
/// blocks at a time on a processor, where one of 32 or 64 has a processor to itself; an expert with more pairs than a group has its weights read once more for each further group, and somewhere past
/// this count that costs more than the second block brings. (Measured on an L40S and an H100 PCIe at the shapes of three models, with a gate and without one, in the layouts of four to six bits.)
const MOE_SMALL_GROUPS: i64 = 24;

/// The tiles of 16 pairs an expert's group has in the step products (1, 2 or 4) for a call of `t` tokens with `p` pairs over `experts` experts; `first`: the layer's first product. A pair's sums are its
/// own whatever its group holds, so this is a matter of time alone. (GLYD_ENGINE_MOE_SMALL: `MOE_SMALL_GROUPS`. GLYD_ENGINE_MOE_TILES, and _GU and _DN for the first and the second product alone: that
/// many tiles whatever the call.)
fn moe_groups(t: i64, p: i64, experts: i64, first: bool, smem64: bool) -> i64 {
    let asked = tuned(crate::tune!("GLYD_ENGINE_MOE_TILES"), 0);
    let asked = if first { tuned(crate::tune!("GLYD_ENGINE_MOE_TILES_GU"), asked) } else { tuned(crate::tune!("GLYD_ENGINE_MOE_TILES_DN"), asked) };
    match asked {
        n @ (1 | 2) => n,
        4 if !smem64 => 4,
        _ if t <= 16 || p <= tuned(crate::tune!("GLYD_ENGINE_MOE_SMALL"), MOE_SMALL_GROUPS) * experts => 1,
        _ if t <= 32 || smem64 => 2,
        _ => 4,
    }
}

/// `GpuOps::moe` and `moe_placed` (y = the experts' products of the plan's pairs, act 0, 1 SiLU or 2 GELU, weighted sums by `weights` and `ids`) by the
/// engine's kernels where the library's plan takes its step products (mma_moe_kernel) in their default variants, as it does for every call; false where
/// the library takes it (the prompt kernel and the rows kernel, which a development build's GLYD_GPU_MOE_BIG and GLYD_GPU_MOE_ROWS ask for; another
/// tuning variable's variant; arguments it refuses).
///
/// # Safety
/// As `GpuOps::moe`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe(
    w: &Pack,
    placed: Option<i64>,
    experts: i64,
    (x, t, k, gather): (u64, i64, i64, bool),
    (plan, act, weights, ids): (u64, i64, u64, u64),
    y: u64,
    (ws, ws_bytes, done): (u64, usize, u64),
    cs: Stream,
    (whole_o, whole_e): (i64, i64),
) -> Result<bool> {
    if let Some(of) = blocks_of(w)? {
        if placed.is_some() || (whole_o != 0 && whole_o != w.rows / experts.max(1)) || (whole_e != 0 && whole_e != experts) {
            return crate::ffi::err("a release's FP4 blocks are held whole on one GPU, in no expert cache");
        }
        return blocks_moe(w, of, experts, (x, t, k, gather), (plan, act, weights, ids), y, (ws, ws_bytes), cs).map(|_| true);
    }
    let Ok(u) = unpacker(w) else { return Ok(false) };
    let Some(name) = moe_name(u) else { return Ok(false) };
    if placed.is_some_and(|stride| u != Unpacker::Tiered || stride < 0 || stride % 4 != 0) {
        return Ok(false);
    }
    let (o, kk) = (w.rows / experts.max(1), w.cols);
    let twelve = w.is_twelve();
    let Some(need) = moe_workspace(twelve, experts, o, kk, t, k, act, weights != 0)? else { return Ok(false) };
    let p = t * k;
    let units = if act != 0 { o / 128 } else { o / 64 };
    let hits = experts.min(p);
    let (hbm, h100, a100) = moe_gpu()?;
    // (a part of a layer, `whole`: cut as the whole layer's call is, mma_moe_run's wO and wE)
    if whole_o < 0 || (whole_o > 0 && (whole_o < o || whole_o % 64 != 0)) || whole_e < 0 || (whole_e > 0 && whole_e < experts) {
        return Ok(false);
    }
    let (so, se) = (if whole_o > 0 { whole_o } else { o }, if whole_e > 0 { whole_e } else { experts });
    // (K's split by the layer's shape alone, never the pairs the call holds: a pair's sum the same whatever shares its call)
    let splits = if p > 0 { moe_splits(if act != 0 { so / 128 } else { so / 64 } * se, kk, hbm)? } else { 1 };
    if (need > 0 && (ws == 0 || ws_bytes < need)) || (weights != 0 && ids == 0) || (splits > 1 && done == 0) {
        return Ok(false);
    }
    if p == 0 {
        return Ok(true);
    }
    // (the 12-bit layout's wgmma route on Hopper, mma_moe_wg, which a development build's GLYD_GPU_MOE_WG asks for: the library's)
    if twelve && moe_wg_from(h100) > 0 && t >= moe_wg_from(h100) && kk % 64 == 0 && o % if act != 0 { 128 } else { 64 } == 0 && act <= 1 && hopper_gpu()? {
        return Ok(false);
    }
    // the plan's choices as mma_moe_run makes them, the variables at their defaults (and at most 32 tokens a group where a block has 64 KiB of shared memory)
    let mt = moe_groups(t, p, experts, gather, crate::dev::smem64());
    // (the step products for every call, as mma_moe_run: the prompt kernel and the rows kernel where a development build asks for them alone)
    let big_set = tuned(crate::tune!("GLYD_GPU_MOE_BIG"), -1);
    let big = if act != 0 { tuned(crate::tune!("GLYD_GPU_MOE_BIG_GU"), big_set) } else { tuned(crate::tune!("GLYD_GPU_MOE_BIG_DN"), big_set) };
    let lname = if placed.is_some() { "placed" } else { name };
    let per_stride = placed.map(|stride| (o * kk / 1024, stride));
    let Some(lead) = layout_args(u, w, per_stride) else { return Ok(false) };
    let y32 = if weights != 0 { ws } else { 0 };
    if big >= 0 && p >= big * se && kk % 64 == 0 && x % 16 == 0 {
        // (the prompt kernel, mma_moe_big, which a development build's GLYD_GPU_MOE_BIG asks for: the library's)
        return Ok(false);
    }
    let trace = crate::tune!("GLYD_GPU_MOE_TRACE").is_some_and(|v| v != "0");
    let pf = tuned(crate::tune!("GLYD_GPU_PF"), 0).clamp(0, 16);
    let patch_b = tuned(crate::tune!("GLYD_GPU_PATCH_B"), 0) != 0;
    let skip = tuned(crate::tune!("GLYD_GPU_NA"), (h100 || a100) as i64) != 0;
    let stages = tuned(crate::tune!("GLYD_GPU_STAGES"), 0);
    let table = !twelve;
    let depth = tuned(crate::tune!("GLYD_GPU_DEPTH"), if hbm && !matches!(u, Unpacker::Fp4R { .. } | Unpacker::Gguf { .. }) { 2 } else { 1 });
    if pf > 0 || (!table && patch_b) || stages == 4 || stages == 8 {
        return Ok(false);
    }
    let v = (skip as i64 * 2) | if table && mt == 1 && depth == 2 { 8 } else { 0 };
    let rows_set = tuned(crate::tune!("GLYD_GPU_MOE_ROWS"), 1);
    let rows_from = if rows_set >= 2 { rows_set } else { i64::MAX };
    let rows = act == 0 && mt >= 2 && t >= rows_from;
    if rows {
        // (the rows kernel, mma_moe_rows_kernel, which a development build's GLYD_GPU_MOE_ROWS asks for: the library's)
        return Ok(false);
    }
    // (an expert cache's places keep the step products: the prompt kernel was not checked over them)
    if let Some(tiles) = moe_prompt_tiles(experts, p, t, splits, x, gather)?.filter(|_| placed.is_none()) {
        if trace {
            eprintln!("moe-kernel fold prompt T={t} k={k} E={experts} O={o} K={kk} act={act} tiles={tiles}");
        }
        MOE_PROMPT_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let kname = leaked(format!("fold_moep_{lname}_{act}"));
        per_sm(kname, MOEP_THREADS, MOEP_SHARED)?;
        let mut a = lead.i64(o).i64(kk).p(plan).i32(experts as i32).i64(k).i32(gather as i32).p(x).p(0).p(weights).i32(1).p(y).p(y32);
        crate::dev::here_named(kname)?.launch_smem(
            [tiles as u32, (if act != 0 { o / 128 } else { (o / 64 + 1) / 2 }) as u32, hits as u32],
            [MOEP_THREADS, 1, 1],
            MOEP_SHARED,
            cs,
            &mut crate::dev::KernelArgs::ptrs(&mut a),
        )?;
        if weights != 0 {
            use crate::kt;
            use crate::launch;
            launch!(crate::dev::here::<kt::fold_moe_sum>()?, [((t * o / 4 + 255) / 256) as u32, 1, 1], [256, 1, 1], cs; ws, ids, experts as i32, t, k, o, y)?;
        }
        return Ok(true);
    }
    if trace {
        eprintln!("moe-kernel fold step T={t} k={k} E={experts} O={o} K={kk} act={act} splits={splits}");
    }
    let kname = leaked(format!("fold_moe_{lname}_{mt}_{act}_{v}"));
    let shared = (4 * mt * 16 * 65 * 4 + 8 * 1040) as u32;
    per_sm(kname, 256, shared)?;
    let parts = if splits > 1 { ws + if weights != 0 { (p * o * 4) as u64 } else { 0 } } else { 0 };
    let mut a = lead.i64(o).i64(kk).p(plan).i32(experts as i32).i64(k).i32(gather as i32).p(x).p(0).p(weights).i32(1).p(y).p(y32);
    a = a.i64(p).p(parts).p(done).i32(pf as i32);
    crate::dev::here_named(kname)?.launch_smem(
        [units as u32, hits as u32, splits as u32],
        [256, 1, 1],
        shared,
        cs,
        &mut crate::dev::KernelArgs::ptrs(&mut a),
    )?;
    if weights != 0 {
        use crate::kt;
        use crate::launch;
        launch!(crate::dev::here::<kt::fold_moe_sum>()?, [((t * o / 4 + 255) / 256) as u32, 1, 1], [256, 1, 1], cs; ws, ids, experts as i32, t, k, o, y)?;
    }
    Ok(true)
}

/// f8c::F8Pk (gpu/glyd_gpu_kernels.h), field for field: the FP8 pack's matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F8Pk {
    pub w: u64,
    pub ld: i64,
    pub o: i32,
    pub k: i32,
    pub kt: i32,
    pub vec: i32,
    pub plain: i32,
}

/// f8c::F8Un (gpu/glyd_gpu_kernels.h), field for field: the FP8 unpack's pack and output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F8Un {
    pub core: u64,
    pub heads: u64,
    pub var: u64,
    pub out: u64,
    pub ids: u64,
    pub ld: i64,
    pub item: i64,
    pub o: i32,
    pub k: i32,
    pub kt: i32,
    pub per: i32,
    pub e: i32,
    pub vec: i32,
}

/// The FP8 format's patches of a matrix [o, k] (f8_shape: 64 rows by 128 columns, at most i32::MAX of them); None where the library refuses the shape.
fn f8_patches(o: i64, k: i64) -> Option<i64> {
    if o < 1 || k < 1 || o > i32::MAX as i64 - 64 || k > i32::MAX as i64 - 128 {
        return None;
    }
    let n = ((o + 63) / 64) * ((k + 127) / 128);
    (n <= i32::MAX as i64).then_some(n)
}

/// The FP8 format's zero words after the last patch's part of var (f8c::GUARD).
const F8_GUARD: i64 = 8;

/// `GpuOps::f8h_plain`'s choice (the library's g_f8h_plain: -1 the GPU's own).
static F8H_PLAIN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// Layout H's packs plain or coded (glyd_gpu_f8h_plain): Some(true) plain, Some(false) coded, None the GPU's own.
pub fn f8h_plain_set(plain: Option<bool>) {
    F8H_PLAIN.store(plain.map_or(-1, |p| p as i32), std::sync::atomic::Ordering::Relaxed);
}

/// `f8h_plain_set`'s choice as it was given (None: the GPU's own), which the library is told before an FP8 call of its own.
pub(crate) fn f8h_plain_choice() -> Option<bool> {
    match F8H_PLAIN.load(std::sync::atomic::Ordering::Relaxed) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Whether layout H's packs are plain (f8h_plain): GLYD_F8H_PLAIN (development builds), else `f8h_plain_set`'s, else an HBM GPU's own (plain).
fn f8h_plain() -> Result<bool> {
    let set = F8H_PLAIN.load(std::sync::atomic::Ordering::Relaxed);
    let fallback = if set >= 0 { set as i64 } else { moe_gpu()?.0 as i64 };
    Ok(tuned(crate::tune!("GLYD_F8H_PLAIN"), fallback) != 0)
}

/// `GpuOps::f8_size_workspace` (glyd_gpu_f8_size_workspace): 16 bytes for a shape the format takes.
pub fn f8_size_workspace(o: i64, k: i64) -> Result<usize> {
    match f8_patches(o, k) {
        Some(_) => Ok(16),
        None => Err(invalid("f8_size_workspace")),
    }
}

/// The lossless FP8 format's heads of W [o, k] and the var words its pack takes, by the engine's kernels (glyd_gpu_f8_size, layout H's f8h_size: a CTA a
/// patch, then the scan of the heads, its total read back: the stream is waited for). None where the library takes it.
///
/// # Safety
/// As `GpuOps::f8_size`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn f8_size(h: bool, w: u64, ld: i64, o: i64, k: i64, heads: u64, (ws, ws_bytes): (u64, usize), cs: Stream) -> Result<Option<i64>> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let Some(patches) = f8_patches(o, k) else { return Ok(None) };
    if w == 0 || heads == 0 || ld < k || heads % 16 != 0 || ws == 0 || ws % 8 != 0 || ws_bytes < 16 {
        return Ok(None);
    }
    let p = F8Pk {
        w,
        ld,
        o: o as i32,
        k: k as i32,
        kt: ((k + 127) / 128) as i32,
        vec: (w % 16 == 0 && ld % 16 == 0) as i32,
        plain: if h { f8h_plain()? as i32 } else { 0 },
    };
    let grid = [patches as u32, 1, 1];
    if h {
        launch!(here::<kt::fold_f8h_head>()?, grid, [256, 1, 1], cs; p, heads)?;
    } else {
        launch!(here::<kt::fold_f8_head>()?, grid, [256, 1, 1], cs; p, heads)?;
    }
    launch!(here::<kt::fold_f8_scan>()?, [1, 1, 1], [1024, 1, 1], cs; heads, patches, ws)?;
    let mut total = 0u64;
    D::d2h_async(&mut total as *mut u64 as *mut std::ffi::c_void, ws, 8, cs)?;
    D::stream_sync(cs)?;
    if total + F8_GUARD as u64 >= 1 << 32 {
        return Err(invalid("f8_size"));
    }
    Ok(Some(total as i64 + F8_GUARD))
}

/// W's patches into `core` and `var` from the heads `f8_size` made, by the engine's kernel (glyd_gpu_f8_pack, f8h_pack). False where the library takes it.
///
/// # Safety
/// As `GpuOps::f8_pack`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn f8_pack(h: bool, w: u64, ld: i64, o: i64, k: i64, heads: u64, (core, var, var_words): (u64, u64, i64), cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let Some(patches) = f8_patches(o, k) else { return Ok(false) };
    if w == 0 || heads == 0 || core == 0 || var == 0 || ld < k || !(F8_GUARD..1 << 32).contains(&var_words) || heads % 16 != 0 || core % 16 != 0 {
        return Ok(false);
    }
    let p = F8Pk {
        w,
        ld,
        o: o as i32,
        k: k as i32,
        kt: ((k + 127) / 128) as i32,
        vec: (w % 16 == 0 && ld % 16 == 0) as i32,
        plain: if h { f8h_plain()? as i32 } else { 0 },
    };
    let grid = [patches as u32, 1, 1];
    if h {
        launch!(here::<kt::fold_f8h_pack>()?, grid, [256, 1, 1], cs; p, heads, core, var, var_words)?;
    } else {
        launch!(here::<kt::fold_f8_pack>()?, grid, [256, 1, 1], cs; p, heads, core, var, var_words)?;
    }
    Ok(true)
}

/// W back, bit for bit, into `out` [o, k] (rows `ld` bytes apart) by the engine's kernel (glyd_gpu_f8_unpack: a CTA a patch; layout H's f8h_unpack, its CTAs
/// of 128). False where the library takes it.
///
/// # Safety
/// As `GpuOps::f8_unpack`; a context with the engine's module is current.
#[allow(clippy::too_many_arguments)]
pub unsafe fn f8_unpack(h: bool, (core, heads, var): (u64, u64, u64), o: i64, k: i64, (out, ld): (u64, i64), cs: Stream) -> Result<bool> {
    use crate::dev::here;
    use crate::kt;
    use crate::launch;
    let Some(patches) = f8_patches(o, k) else { return Ok(false) };
    if core == 0 || heads == 0 || var == 0 || out == 0 || ld < k || core % 16 != 0 || heads % 16 != 0 {
        return Ok(false);
    }
    let p = F8Un {
        core,
        heads,
        var,
        out,
        ids: 0,
        ld,
        item: o * ld,
        o: o as i32,
        k: k as i32,
        kt: ((k + 127) / 128) as i32,
        per: patches as i32,
        e: 1,
        vec: (out % 16 == 0 && ld % 16 == 0) as i32,
    };
    if h {
        launch!(here::<kt::fold_f8h_unpack>()?, [patches as u32, 1, 1], [128, 1, 1], cs; p)?;
    } else {
        launch!(here::<kt::fold_f8_unpack>()?, [patches as u32, 1, 1], [256, 1, 1], cs; p)?;
    }
    Ok(true)
}

/// f8c::F8Lin (gpu/glyd_gpu_kernels.h), field for field: the FP8 products' parameters, built as glyd_gpu_f8_linear and _f8_moe build them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F8Lin {
    pub core: u64,
    pub heads: u64,
    pub var: u64,
    pub scale: u64,
    pub x: u64,
    pub y: u64,
    pub xq: u64,
    pub sx: u64,
    pub parts: u64,
    pub done: u64,
    pub lds: i64,
    pub ldx: i64,
    pub ldy: i64,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub kt: i32,
    pub rg: i32,
    pub ctas: i32,
    pub xvec: i32,
    pub plan: u64,
    pub order: u64,
    pub e: i32,
    pub gk: i32,
    pub gather: i32,
    pub wide: i32,
}

/// The FP8 product's threads a CTA (f8c::LNT, 8 warps), its shared memory before the X slots (f8_lsmem<2>: three slots of heads, a warp's two of core and two
/// of the variable part; layout H's f8_lsmem<2, true>, its cores of 448 words), and layout H's one-token kernels' (8 warps of L1W words, f8b_lin1's BW).
const F8_LNT: u32 = 256;
const F8_LSMEM: u32 = 4 * (3 * 16 + 8 * (2 * 384 + 2 * 80));
const F8H_LSMEM: u32 = 4 * (3 * 16 + 8 * (2 * 448 + 2 * 80));
const F8H_ONE_CODED: u32 = 8 * (2 * 448 + 2 * 80 + 2 * 64) * 4;
const F8H_ONE_PLAIN: u32 = 8 * (2 * 512 + 2 * 64) * 4;

/// The product's shared memory for `m` tokens (f8_lin_shared at the default plan: the two X slots of m rows of 256 bytes after the rest).
fn f8_shared(m: i64, h: bool) -> u32 {
    (if h { F8H_LSMEM } else { F8_LSMEM }) + 2 * 256 * m as u32
}

/// The 8-token tiles a warp for `m` tokens (f8_lin_ntl).
fn f8_ntl(m: i64) -> u32 {
    match m {
        ..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        _ => 8,
    }
}

/// The product's work for W [n, k]: its row groups of 128 rows times its patches across K (W in f8_lin_ctas), the most CTAs it is split over.
fn f8_work(n: i64, k: i64) -> i64 {
    ((n + 63) / 64 * 4 + 7) / 8 * ((k + 127) / 128)
}

/// The sums of a CTA's first and last row group where the grid splits the work (f8_lin_parts): bytes for `ctas` CTAs and `m` tokens.
fn f8_parts(ctas: i64, m: i64) -> i64 {
    if ctas > 1 {
        ctas * 2 * m * 128 * 4
    } else {
        0
    }
}

/// Layout H's one-token kernel (f8h_one: GLYD_F8H_ONE in a development build, else 3, f8b_lin1, for plain packs and 1, f8h_lin1, for coded ones; 0 none).
fn f8h_one() -> Result<i64> {
    let m = tuned(crate::tune!("GLYD_F8H_ONE"), if f8h_plain()? { 3 } else { 1 });
    Ok(if (0..=4).contains(&m) { m } else { 1 })
}

/// Whether the library's FP8 products are at their default plans, which the engine's kernels are: no development build's variable asks for X as e4m3
/// (GLYD_F8_LIN_A8), a decode ahead (_AHEAD), a spills' pass (_DENSE), three slots (GLYD_F8_SLOTS), 2 CTAs an SM of layout H's one-token kernel
/// (GLYD_F8H_CTAS) or its research kernels (GLYD_F8H_ONE 2 and 4).
fn f8_default() -> Result<bool> {
    Ok(tuned(crate::tune!("GLYD_F8_LIN_A8"), 0) != 1
        && tuned(crate::tune!("GLYD_F8_LIN_AHEAD"), 0) != 1
        && tuned(crate::tune!("GLYD_F8_LIN_DENSE"), 0) != 1
        && tuned(crate::tune!("GLYD_F8_SLOTS"), 2) != 3
        && tuned(crate::tune!("GLYD_F8H_CTAS"), 3) != 2
        && !matches!(f8h_one()?, 2 | 4))
}

/// The FP8 products' kernels in the engine's module (kernels/fold.cu): `which` 0-4 one matrix's for its kind of scales (block, tensor, mx, ds32, channel),
/// 5 the experts', 6 and 7 layout H's one matrix and experts; `ntl` 8-token tiles a warp.
fn f8_name(which: usize, ntl: u32) -> &'static str {
    const TAGS: [&str; 8] = ["block", "tensor", "mx", "ds32", "channel", "moe", "h", "hmoe"];
    leaked(format!("fold_f8_{}_{ntl}", TAGS[which]))
}

/// Layout H's one-token kernel in the engine's module: f8b_lin1 (plain packs) or f8h_lin1, of one matrix or the experts' (`g`).
fn f8h_one_name(plain: bool, g: bool) -> &'static str {
    leaked(format!("fold_f8h_one_{}_{}", if plain { "plain" } else { "coded" }, g as u8))
}

/// One matrix's grid, every kind's and layout's (f8_lin_ctas): a CTA a row group of 128 rows, which adds all of the row group's K in order (the experts'
/// product's rule, `f8_moe_ctas`), so a row's sum is the same whatever shares its call (its rows, the one-token kernel on the same plan, a GPU's slice of
/// the rows) and follows from the matrix's shape alone; GLYD_F8_LIN_GRID's in a development build.
fn f8_lin_ctas(n: i64, k: i64) -> i64 {
    let w = f8_work(n, k);
    let c = tuned(crate::tune!("GLYD_F8_LIN_GRID"), 0);
    if c > 0 {
        return c.min(w);
    }
    (w / ((k + 127) / 128)).max(1)
}

/// The parts a grid of `ctas` keeps for `m` tokens (f8_lin_need): none where each CTA holds whole row groups.
fn f8_lin_need(n: i64, k: i64, m: i64, ctas: i64) -> i64 {
    let rg = f8_work(n, k) / ((k + 127) / 128);
    if rg % ctas.max(1) == 0 {
        0
    } else {
        (f8_parts(ctas, m) + 15) / 16 * 16
    }
}

/// The experts' product's CTAs a slot (f8_moe_ctas): one a row group of 128 rows of a matrix, which adds all of the row group's K in order, so a pair's sum is
/// the same whatever shares its call (its tokens, its slots, the one-token kernel on the same plan) and follows from the matrix's shape alone (the rule of the
/// other experts' products); GLYD_F8_MOE_GRID's in a development build.
fn f8_moe_ctas(n: i64, k: i64) -> i64 {
    let w = f8_work(n, k);
    let c = tuned(crate::tune!("GLYD_F8_MOE_GRID"), 0);
    if c > 0 {
        return c.min(w);
    }
    (w / ((k + 127) / 128)).max(1)
}

/// The experts' product's workspace for `ctas` CTAs a slot (f8_moe_parts): the parts of the row groups the grid splits between CTAs, none where each CTA holds
/// whole row groups.
fn f8_moe_parts(n: i64, k: i64, m: i64, slots: i64, ctas: i64) -> i64 {
    let rg = f8_work(n, k) / ((k + 127) / 128);
    if rg % ctas.max(1) == 0 {
        0
    } else {
        slots * f8_parts(ctas, m)
    }
}

/// `GpuOps::f8_linear_workspace` by the engine's plans (glyd_gpu_f8_linear_workspace: the parts of the grid, none at a CTA a row group); None: the
/// library's (a shape or count it refuses, or a plan a variable asks for).
pub fn f8_linear_workspace(n: i64, k: i64, m: i64) -> Result<Option<usize>> {
    if !(1..=64).contains(&m) || f8_patches(n, k).is_none() || !f8_default()? {
        return Ok(None);
    }
    Ok(Some(f8_lin_need(n, k, m, f8_lin_ctas(n, k)) as usize))
}

/// `GpuOps::f8_moe_workspace` by the engine's plans (glyd_gpu_f8_moe_workspace: the sums of each slot's grid); None: the library's.
pub fn f8_moe_workspace(n: i64, k: i64, m: i64, slots: i64) -> Result<Option<usize>> {
    if !(1..=64).contains(&m) || !(1..=65535).contains(&slots) || f8_patches(n, k).is_none() || !f8_default()? {
        return Ok(None);
    }
    Ok(Some(f8_moe_parts(n, k, m, slots, f8_moe_ctas(n, k)) as usize))
}

/// A launch of an FP8 product's kernel with its parameters, its shared memory allowed to `most` first (the library's cudaFuncSetAttribute at each launch).
///
/// # Safety
/// `p` names live buffers of the product's sizes; a context with the engine's module is current.
unsafe fn f8_launch(name: &'static str, grid: [u32; 3], (smem, most): (u32, u32), mut p: F8Lin, cs: Stream) -> Result<()> {
    let k = crate::dev::here_named(name)?;
    k.allow_smem(most)?;
    k.launch_smem(grid, [F8_LNT, 1, 1], smem, cs, &mut [&mut p as *mut F8Lin as *mut std::ffi::c_void])
}

/// Whether a workspace of `have` bytes at `ws` holds `need` (the library's fits; none needed: any).
fn fits(ws: u64, have: usize, need: i64) -> bool {
    need == 0 || (ws != 0 && have as i64 >= need)
}

/// `GpuOps::f8_linear` (Y [m, n] = X [m, k] W^T, X and Y rows k and n apart) by the engine's kernels at the library's default plan (glyd_gpu_f8_linear, layout H's
/// glyd_gpu_f8h_linear and its one-token kernel); false where the library takes it (arguments it refuses: its own error then; a plan a variable asks for).
///
/// # Safety
/// As `GpuOps::f8_linear`; a context with the engine's module is current.
pub unsafe fn f8_linear(
    h: bool,
    (core, heads, var): (u64, u64, u64),
    (n, k, kind, scale, lds): (i64, i64, i64, u64, i64),
    (x, m, (y, wide)): (u64, i64, (u64, bool)),
    (ws, ws_bytes, done): (u64, usize, u64),
    cs: Stream,
) -> Result<bool> {
    let (ldx, ldy) = (k, n);
    if f8_patches(n, k).is_none()
        || [core, heads, var, scale, x, y].contains(&0)
        || !(1..=64).contains(&m)
        || core % 16 != 0
        || heads % 16 != 0
        || var % 4 != 0
        || x % 2 != 0
        || y % 2 != 0
    {
        return Ok(false);
    }
    let (k128, k32) = ((k + 127) / 128, (k + 31) / 32);
    let scales_ok = if h {
        kind == 0 && lds >= k128 && scale % 4 == 0
    } else {
        match kind {
            0 => lds >= k128 && scale % 4 == 0,
            1 | 4 => scale % 4 == 0,
            2 | 3 => lds >= k32,
            _ => false,
        }
    };
    if !scales_ok || !f8_default()? {
        return Ok(false);
    }
    // (layout H's grid as layout C's: a CTA a row group; the one-token kernel on the same plan, so its sums are the others' to the bit)
    let ctas = f8_lin_ctas(n, k);
    let need = f8_lin_need(n, k, m, ctas);
    if (ctas > 1 && done == 0) || !fits(ws, ws_bytes, need) || (need > 0 && ws % 16 != 0) {
        return Ok(false);
    }
    let p = F8Lin {
        core,
        heads,
        var,
        scale,
        x,
        y,
        parts: ws,
        done,
        lds,
        ldx,
        ldy,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        kt: k128 as i32,
        rg: (((n + 63) / 64 * 4 + 7) / 8) as i32,
        ctas: ctas as i32,
        xvec: (x % 16 == 0 && ldx % 8 == 0) as i32,
        wide: wide as i32,
        ..Default::default()
    };
    if h && m == 1 && f8h_one()? != 0 {
        let plain = f8h_one()? == 3;
        let smem = if plain { F8H_ONE_PLAIN } else { F8H_ONE_CODED };
        f8_launch(f8h_one_name(plain, false), [ctas as u32, 1, 1], (smem, smem), p, cs)?;
        return Ok(true);
    }
    let which = if h { 6 } else { kind as usize };
    f8_launch(f8_name(which, f8_ntl(m)), [ctas as u32, 1, 1], (f8_shared(m, h), f8_shared(64, h)), p, cs)?;
    Ok(true)
}

/// `GpuOps::f8_moe` (each pair of `plan` times its expert's matrix [n, k], block scales ceil(k / 128) a row group's, into its row of Y) by the engine's
/// kernels at the library's default plan (glyd_gpu_f8_moe, layout H's glyd_gpu_f8h_moe and its one-token kernel); false where the library takes it.
///
/// # Safety
/// As `GpuOps::f8_moe`; a context with the engine's module is current.
pub unsafe fn f8_moe(
    h: bool,
    (core, heads, var, experts, n, k, scale): (u64, u64, u64, i64, i64, i64, u64),
    (x, plan, k_, gather): (u64, u64, i64, bool),
    (m, slots, y): (i64, i64, u64),
    (ws, ws_bytes, done): (u64, usize, u64),
    cs: Stream,
) -> Result<bool> {
    let (ldx, ldy, lds) = (k, n, (k + 127) / 128);
    if [core, heads, var, scale, x, y, plan].contains(&0)
        || !(1..=i32::MAX as i64).contains(&experts)
        || n % 64 != 0
        || f8_patches(n, k).is_none()
        || !(1..=64).contains(&m)
        || !(1..=65535).contains(&slots)
        || !(1..=i32::MAX as i64).contains(&k_)
        || core % 16 != 0
        || heads % 16 != 0
        || var % 4 != 0
        || scale % 4 != 0
        || x % 2 != 0
        || y % 2 != 0
        || !f8_default()?
    {
        return Ok(false);
    }
    // (layout H's grid as layout C's: a CTA a row group; the one-token kernel on the same plan, so its sums are the others' to the bit)
    let ctas = f8_moe_ctas(n, k);
    let need = f8_moe_parts(n, k, m, slots, ctas);
    if (ctas > 1 && done == 0) || !fits(ws, ws_bytes, need) || (need > 0 && ws % 16 != 0) {
        return Ok(false);
    }
    let p = F8Lin {
        core,
        heads,
        var,
        scale,
        x,
        y,
        parts: ws,
        done,
        lds,
        ldx,
        ldy,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        kt: lds as i32,
        rg: (((n + 63) / 64 * 4 + 7) / 8) as i32,
        ctas: ctas as i32,
        xvec: (x % 16 == 0 && ldx % 8 == 0) as i32,
        plan,
        e: experts as i32,
        gk: k_ as i32,
        gather: gather as i32,
        ..Default::default()
    };
    if h && m == 1 && f8h_one()? != 0 {
        let plain = f8h_one()? == 3;
        let smem = if plain { F8H_ONE_PLAIN } else { F8H_ONE_CODED };
        f8_launch(f8h_one_name(plain, true), [ctas as u32, slots as u32, 1], (smem, smem), p, cs)?;
        return Ok(true);
    }
    f8_launch(f8_name(if h { 7 } else { 5 }, f8_ntl(m)), [ctas as u32, slots as u32, 1], (f8_shared(m, h), f8_shared(64, h)), p, cs)?;
    Ok(true)
}

/// foldcheck's wait for a check's launches: a fault comes back named by the launches it follows (so the failing kernel, the library's or the engine's,
/// is the one named).
#[cfg(feature = "dev")]
fn synced(dev: &crate::dev::Dev, what: impl FnOnce() -> String) -> Result<()> {
    dev.sync().map_err(|e| crate::ffi::Error { msg: format!("{}: {}", what(), e.msg), kind: e.kind })
}

/// `foldcheck` (R17): each folded piece against the library's on this GPU, the library the oracle: the GPU's code; the way of every GPU code the
/// library knows (with and without SPLIT), both layouts, matrices of every kind of K and size, at token counts on each side of every threshold;
/// the KV cache's sizes and decode workspace over valid and refused shapes; the experts' plan and the unpacking of every layout by the engine's own
/// kernels (`route_check`, `unpack_check`). Every answer the same, refusals included. `only`: of the kernels' checks, those whose line has this word (a
/// memory checker's pass over one family of kernels).
#[cfg(feature = "dev")]
pub fn check(only: Option<&str>) -> Result<()> {
    use crate::gpu_ops::GpuOps;
    let dev = crate::dev::Dev::new(0)?;
    let lib = crate::ffi::Lib::find()?;
    if !lib.loaded() {
        return crate::ffi::err(
            "foldcheck holds the engine's kernels to the library's: it needs the library, which GLYD_GPU_LIB=PATH loads (gpu/build_lib.sh builds it)",
        );
    }
    let mut fails = 0;
    let mut say = |what: &str, n: usize, bad: Vec<String>| {
        println!(
            "{} {what}: {n} compared, {} differ{}",
            if bad.is_empty() { "PASS" } else { "FAIL" },
            bad.len(),
            bad.first().map_or(String::new(), |b| format!(" (first: {b})"))
        );
        fails += !bad.is_empty() as usize;
    };
    let same = |a: &Result<i64>, b: &Result<i64>| match (a, b) {
        (Ok(x), Ok(y)) => x == y,
        (Err(x), Err(y)) => x.kind == y.kind,
        _ => false,
    };
    let (ours, theirs) = (lib.gpu(), lib.oracle_gpu());
    say(
        "the GPU's code",
        1,
        if same(&ours.clone().map(i64::from), &theirs.clone().map(i64::from)) { vec![] } else { vec![format!("{ours:?} against {theirs:?}")] },
    );
    let ccs = [80, 86, 87, 89, 90, 100, 103, 110, 120, 121, 75];
    let classes = [0, GEFORCE, A10, L4, L40S, PCIE, GH200, H100];
    let shapes = [
        (4096, 4096),
        (5120, 5120),
        (5120, 4096),
        (4096, 5120),
        (12288, 4096),
        (151936, 4096),
        (2048, 1000),
        (1000, 2048),
        (64, 16),
        (128, 4160),
        (6144, 25600),
    ];
    let mut ms: Vec<i64> = (0..=140).collect();
    for t in [
        255, 256, 257, 511, 512, 513, 639, 640, 641, 767, 768, 769, 770, 895, 896, 897, 1023, 1024, 1025, 1535, 1536, 1792, 1793, 1794, 2047, 2048, 2049, 2559,
        2560, 2561,
    ] {
        ms.push(t);
    }
    ms.extend([3071, 3072, 4095, 4096, 4097, 6143, 6144, 8191, 8192, 8193, 16384, 1 << 20, 1 << 40]);
    let (mut n, mut bad) = (0, Vec::new());
    for &cc in &ccs {
        for &cl in &classes {
            for split in [0, WITH_SPLIT] {
                for twelve in [false, true] {
                    for &(o, k) in shapes.iter().chain(&[(0, 64), (64, 0)]) {
                        for &m in ms.iter().chain(&[-1]) {
                            let gpu = cc + cl + split;
                            let (a, b) = (route(gpu, twelve, o, k, m).map(i64::from), lib.oracle_route(gpu, twelve, o, k, m).map(i64::from));
                            n += 1;
                            if !same(&a, &b) && bad.len() < 8 {
                                bad.push(format!("gpu {gpu}, 12-bit {twelve}, {o} x {k}, {m} tokens: {a:?} against {b:?}"));
                            }
                        }
                    }
                }
            }
        }
    }
    say("the packed products' ways", n, bad);
    let (hs, ds, aa) = (
        [-1, 0, 1, 2, 4, 8, 16, 31, 32, 33],
        [0, 64, 128, 192, 256, 384, 512, 1024, 128 | KV_ONE, 256 | KV_ONE, 512 | KV_ONE, 576 | KV_ONE],
        [-1, 0, 1, 7, 33, 100, 1023, 1024],
    );
    let (mut n, mut bad) = (0, Vec::new());
    let mut cmp = |what: String, a: Result<i64>, b: Result<i64>| {
        n += 1;
        if !same(&a, &b) && bad.len() < 8 {
            bad.push(format!("{what}: {a:?} against {b:?}"));
        }
    };
    for &h in &hs {
        for &d in &ds {
            for &a in &aa {
                cmp(format!("page of {h} heads of {d}, arena {a}"), kv_page_bytes(h, d, a), lib.oracle_kv_page_bytes(h, d, a));
                cmp(format!("image of a page of {h} heads of {d}, arena {a}"), kv_image_bytes(h, d, a), lib.oracle_kv_image_bytes(h, d, a));
            }
        }
    }
    let counts = [-1, 0, 1, 31, 32, 33, 127, 128, 129, 1000, 65536, 1 << 30, (1 << 30) + 1];
    for &c in &counts {
        cmp(format!("escape pool of {c}"), kv_escape_bytes(c), lib.oracle_kv_escape_bytes(c));
        for &h in &hs {
            cmp(format!("raw pool of {c} slabs of {h}"), kv_raw_bytes(c, h), lib.oracle_kv_raw_bytes(c, h));
        }
    }
    for b in [0, 1, 2, 7, 64, 1000, 32768, 65536, 70000] {
        for &h in &hs {
            for g in [0, 1, 4, 8, 9] {
                for &d in &ds {
                    for s in [0, 1, 3, 64, 65535, 65536] {
                        let (x, y) = (kv_decode_workspace(b, h, g, d, s).map(|v| v as i64), lib.oracle_kv_decode_workspace(b, h, g, d, s).map(|v| v as i64));
                        cmp(format!("decode workspace of {b} x {h} x {g} heads of {d}, {s} splits"), x, y);
                    }
                }
            }
        }
    }
    say("the KV cache's sizes, a page's image and the decode's workspace", n, bad);
    type Check = fn(&crate::dev::Dev, &crate::ffi::Lib) -> Result<(usize, Vec<String>)>;
    let checks: [(&str, Check); 13] = [
        ("the experts' plan (moe_way), the engine's kernels against the library's (one warp and one block, ids out of range among them)", route_check),
        (
            "the 12-bit pages' write, unpack and gather, and the decode and prompt attention over them and over a bf16 cache: the engine's kernels against the library's",
            kv_check,
        ),
        (
            "the 12-bit pages saved into images, loaded into other blocks and released (escape chunks, raw slabs, void images): the engine's kernels against the library's",
            kv_pages_check,
        ),
        ("the lossless FP8 format's size, pack and unpack (both layouts), the engine's kernels against the library's", f8_check),
        ("the FP8 products (each kind of scales, both layouts, 1 to 64 tokens, the experts'), the engine's kernels against the library's", f8_product_check),
        ("layout H's packs plain and coded by the process's choice: the FP8 format and its products under each, against the library's", f8h_plain_check),
        ("the grouped experts' products (the step products: no activation, SiLU, GELU, gathered, weighted), the engine's kernels against the library's", moe_check),
        (
            "the packed products (1 to 1,000 tokens: the step product, and this GPU's routes for a prompt), the engine's kernels against the library's, and their workspace",
            linear_check,
        ),
        (
            "the 12-bit layout's route MID given (1 to 200 tokens: every tile of the route on this GPU), the engine's kernels against the library's, and their workspace",
            mid_check,
        ),
        ("the mma layouts' unpacking and rows by id, the engine's kernels against the library's (every bf16 of each layout, whole and a row block)", unpack_check),
        ("a release's NVFP4 and MXFP4 blocks as released (consumer Blackwell): dense and experts' products against the rounded values' own, on the host", blocks_check),
        ("an embedding's rows for a prompt's tokens, read by id, against the matrix unpacked in blocks (rows of each layout)", lookup_check),
        ("a GGUF file's blocks held at their own size (a row block of each type in turn): unpacked, read by row and multiplied by, against the values the file decodes to", gguf_check),
    ];
    // (a census of the launches: which of kernels/fold.cu's kernels these checks ran on this GPU)
    crate::dev::kprof_start();
    for (what, run) in checks {
        if only.is_some_and(|w| !what.contains(w)) {
            continue;
        }
        println!("foldcheck: starting {what}");
        std::io::Write::flush(&mut std::io::stdout()).ok();
        let (n, bad) = run(&dev, &lib)?;
        say(what, n, bad);
    }
    // a kernel of a route another GPU's class takes (stream-K on GeForce Ada, an A100's tiles, Hopper's TMA and wgmma), or of a shape these checks do not
    // reach on this one, is compared where that GPU runs this command: said here, so a kernel no check launches anywhere is seen
    let ran: std::collections::BTreeSet<String> = crate::dev::kprof_stop().into_iter().map(|k| k.0).collect();
    let all: Vec<&str> = crate::kt::NAMES.iter().filter(|k| k.1 == "fold.cu").map(|k| k.0).collect();
    let idle: Vec<&str> = all.iter().copied().filter(|k| !ran.contains(*k)).collect();
    println!("foldcheck: {} of the {} kernels of kernels/fold.cu launched on this GPU", all.len() - idle.len(), all.len());
    if !idle.is_empty() {
        println!("  not launched here: {}", idle.join(" "));
    }
    if fails > 0 {
        return crate::ffi::err(format!("foldcheck: {fails} failed"));
    }
    println!("foldcheck: PASS");
    Ok(())
}

/// `foldcheck`'s experts' plan: random ids (some outside 0 to E - 1: routed nowhere) for pair counts on both sides of the block kernel's 512 and experts from 8
/// to 12,288, the plan [2 + 2E + P] by the library and by the engine, every int32 compared; refused arguments refused by both. (compared, differences)
#[cfg(feature = "dev")]
fn route_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    for e in [8i64, 64, 128, 512, 1364, 4096, 12288] {
        for p in [0i64, 1, 31, 33, 511, 512, 1856, 8192, 65536] {
            let ids: Vec<i64> = (0..p).map(|_| if next() % 50 == 0 { [-1, e, e + 7][(next() % 3) as usize] } else { (next() % e as u64) as i64 }).collect();
            let idb = Buf::new((p as usize).max(1) * 8)?;
            if p > 0 {
                idb.write(0, &ids)?;
            }
            let words = (2 + 2 * e + p) as usize;
            let (a, b) = (Buf::new(words * 4)?, Buf::new(words * 4)?);
            a.fill_async(0, dev.stream)?;
            b.fill_async(0, dev.stream)?;
            // SAFETY: ids [p] and two plans of 2 + 2e + p int32, live; one stream.
            let ra = unsafe { lib.library_moe_way(idb.ptr, p, e, a.ptr, dev.stream) };
            synced(dev, || format!("the library's moe_way, {e} experts, {p} pairs"))?;
            // SAFETY: as above.
            let rb = unsafe { moe_way(idb.ptr, p, e, b.ptr, dev.stream) };
            synced(dev, || format!("the engine's moe_way, {e} experts, {p} pairs"))?;
            n += 1;
            if let (Err(x), _) | (_, Err(x)) = (&ra, &rb) {
                bad.push(format!("{p} pairs of {e} experts: {x}"));
                continue;
            }
            let (mut va, mut vb) = (vec![0i32; words], vec![0i32; words]);
            a.read(0, &mut va)?;
            b.read(0, &mut vb)?;
            let differ = va.iter().zip(&vb).filter(|(x, y)| x != y).count();
            if differ > 0 && bad.len() < 8 {
                bad.push(format!("{p} pairs of {e} experts: {differ} of {words} words of the plan differ"));
            }
        }
    }
    for (p, e) in [(-1i64, 8i64), (8, 0), (8, 12289), ((1 << 31) - 16, 8)] {
        n += 1;
        // SAFETY: refused before anything is launched.
        let (ra, rb) = unsafe { (lib.library_moe_way(0, p, e, 0, dev.stream), moe_way(0, p, e, 0, dev.stream)) };
        if ra.is_ok() || rb.is_ok() {
            bad.push(format!(
                "{p} pairs of {e} experts: the library {}, the engine {}",
                if ra.is_ok() { "took it" } else { "refused" },
                if rb.is_ok() { "took it" } else { "refused" }
            ));
        }
    }
    Ok((n, bad))
}

/// Random weights of `rows` x `cols` in each of the ten mma layouts, packed by glyd-gpu's packers (None where a packer did not take them), for `foldcheck`.
#[cfg(feature = "dev")]
fn test_packs(rows: usize, cols: usize, next: &mut impl FnMut() -> u64) -> Vec<(&'static str, Option<crate::weights::Packed>)> {
    use crate::weights::Packed;
    use glyd_gpu::pack as gp;
    // bf16 weights about N(0, 0.05): a sum of four uniforms
    let w: Vec<u16> = (0..rows * cols)
        .map(|_| {
            let u: f32 = (0..4).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum();
            ((u * 0.087).to_bits() >> 16) as u16
        })
        .collect();
    let rounded: Vec<u16> = w.iter().map(|&x| gp::round_a(x)).collect();
    let h4: Vec<u16> = (0..rows * cols / 32).map(|_| ((next() >> 40) as u16 & 0x07FF) | ((5 + (next() % 4) as u16) << 11)).collect();
    let w4h: Vec<u16> = (0..rows * cols).map(|i| gp::int4h_value((next() % 16) as u8, h4[i / 32], 110)).collect();
    let q: Vec<u8> = (0..rows * cols / 2).map(|_| next() as u8).collect();
    let (e, er): (Vec<u8>, Vec<u8>) = (0..rows * cols / 32).map(|_| (120 + (next() % 7) as u8, 121 + (next() % 4) as u8)).unzip();
    let tiered = |p: gp::Tiered| Packed {
        data: p.data,
        b1: p.blocks,
        b2: p.block_base.iter().flat_map(|x| x.to_le_bytes()).collect(),
        words: Words::Tiered { blocks: 0, block_base: 0, tiers: p.tiers },
        rows,
        cols,
        from: Default::default(),
    };
    let t12 = gp::pack_twelve(&w, rows, cols);
    let twelve = Packed {
        data: t12.data,
        b1: t12.exc.iter().flat_map(|x| x.to_le_bytes()).collect(),
        b2: t12.exc_base.iter().flat_map(|x| x.to_le_bytes()).collect(),
        words: Words::Twelve { exc: 0, exc_base: 0, sym: t12.sym },
        rows,
        cols,
        from: Default::default(),
    };
    let packs: Vec<(&str, Option<Packed>)> = vec![
        ("tiered", Some(tiered(gp::pack_tiered(&w, rows, cols)))),
        ("compact", gp::pack_compact_checked(&rounded, rows, cols).map(tiered)),
        ("int6", gp::pack_int6(&w, rows, cols).map(tiered)),
        ("int5", gp::pack_int5(&w, rows, cols).map(tiered)),
        ("int4", gp::pack_int4(&w, rows, cols).map(tiered)),
        ("int4h", gp::pack_int4h(&w4h, rows, cols).map(tiered)),
        ("fp4", gp::pack_fp4_checked(&q, &e, rows, cols).map(tiered)),
        ("fp4r", gp::pack_fp4r_checked(&q, &er, rows, cols).map(tiered)),
        ("int3", gp::pack_int3(&w, rows, cols).map(tiered)),
        ("12-bit", Some(twelve)),
    ];
    packs
}

/// `foldcheck`'s packed products: Y [m, o] = X W^T for every layout at 1 to 1,000 tokens, by the library's kernels and by the engine's: to 64 tokens the
/// step product (route GEMM, and the step product of MID and WG), past 64 this GPU's route for a prompt (the prompt kernel on BIG, DECODE, AHEAD and
/// SPLIT, in its grid or stream-K form; the 12-bit layout's route MID); every bf16 compared, and the workspace each asks, at 256 x 1024 and
/// 128 x 4096. A product the engine's kernels do not take on this GPU is the library's and is not compared: the line printed says how many were.
/// (compared, differences)
#[cfg(feature = "dev")]
fn linear_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::weights::upload_packed;
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad, mut folded) = (0, Vec::new(), 0);
    // (1 to 64 tokens: the step product and the route MID; past 64 a prompt's: the prompt kernel by route BIG, DECODE or AHEAD, and the A100's MID to 128)
    let ms = [1i64, 2, 7, 8, 9, 15, 16, 17, 24, 32, 33, 48, 64, 65, 100, 128, 129, 200, 256, 300, 640, 1000];
    for (rows, cols) in [(256usize, 1024usize), (128, 4096)] {
        let x: Vec<u16> = (0..1000 * cols).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits() >> 16) as u16).collect();
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        for twelve in [false, true] {
            for &m in &ms {
                n += 1;
                let (a, b) = (lib.library_linear_workspace(twelve, rows as i64, cols as i64, m, -1), linear_workspace(twelve, rows as i64, cols as i64, m));
                match (&a, &b) {
                    (Ok(x), Ok(Some(y))) if x != y => {
                        bad.push(format!("workspace of {rows} x {cols}, 12-bit {twelve}, {m} tokens: the library's {x} bytes, the engine's {y}"))
                    }
                    (Err(e), _) | (_, Err(e)) => bad.push(format!("workspace of {rows} x {cols}, 12-bit {twelve}, {m} tokens: {e}")),
                    _ => {}
                }
            }
        }
        for (name, p) in test_packs(rows, cols, &mut next) {
            let Some(p) = p else { continue };
            let pb = upload_packed(p)?;
            for &m in &ms {
                let ws_bytes = lib.library_linear_workspace(pb.pack.is_twelve(), rows as i64, cols as i64, m, -1)?.max(16);
                let (ws, da, db) = (Buf::new(ws_bytes)?, Buf::zeroed(4 * rows / 64 + 64)?, Buf::zeroed(4 * rows / 64 + 64)?);
                let (ya, yb) = (Buf::new(m as usize * rows * 2)?, Buf::new(m as usize * rows * 2)?);
                ya.fill_async(0xA5, dev.stream)?;
                yb.fill_async(0x5A, dev.stream)?;
                // SAFETY: the pack, X [1000, cols], the workspace of the library's size (the engine's is the same or the product is the library's), zeroed
                // counters of each, Y [m, rows] each; one stream.
                let (ra, rb) = unsafe {
                    let ra = lib.library_linear(&pb.pack, xb.ptr, m, ya.ptr, ws.ptr, ws_bytes, da.ptr, -1, dev.stream);
                    synced(dev, || format!("the library's step product, {name} {rows} x {cols}, {m} tokens"))?;
                    (ra, linear(&pb.pack, xb.ptr, m, yb.ptr, ws.ptr, ws_bytes, db.ptr, dev.stream))
                };
                synced(dev, || format!("the engine's step product, {name} {rows} x {cols}, {m} tokens"))?;
                n += 1;
                match (&ra, &rb) {
                    (Err(e), _) | (_, Err(e)) => {
                        bad.push(format!("{name} {rows} x {cols}, {m} tokens: {e}"));
                        continue;
                    }
                    (_, Ok(false)) => continue,
                    _ => folded += 1,
                }
                let (mut va, mut vb) = (vec![0u16; m as usize * rows], vec![0u16; m as usize * rows]);
                ya.read(0, &mut va)?;
                yb.read(0, &mut vb)?;
                let differ = va.iter().zip(&vb).filter(|(x, y)| x != y).count();
                if differ > 0 && bad.len() < 12 {
                    bad.push(format!("{name} {rows} x {cols}, {m} tokens: {differ} of {} bf16 differ", va.len()));
                }
            }
        }
    }
    println!("  (the packed products: {folded} products by the engine's kernels, the rest the library's route on this GPU)");
    Ok((n, bad))
}

/// `foldcheck`'s packs of a GGUF file's blocks (src/gguf_held.rs), a row block of each type in turn: every bf16 of the matrix unpacked and of rows read by id is
/// the decoded path's, and Y = X W^T at 1 to 1,000 tokens is the product of those values, computed on the host in f64, within a bf16's rounding and the
/// kernels' fp32 sums (the library has no kernel of the layout to compare with). (compared, differences)
#[cfg(feature = "dev")]
fn gguf_check(dev: &crate::dev::Dev, _: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let of = |w: u16| f32::from_bits((w as u32) << 16) as f64;
    let plain = crate::gguf_held::plain;
    let (mut n, mut bad, mut seed) = (0, Vec::new(), 0x5EEDu64);
    // (a row block of every kind at two widths, then the shapes other products are of, each from another kind on)
    let all = 64 * crate::gguf_held::kinds().len();
    for (at, (rows, cols)) in [(all, 1024usize), (all, 256), (256, 1024), (320, 256), (128, 4096)].into_iter().enumerate() {
        let (p, w) = crate::gguf_held::random(rows, cols, 5 * at, &mut seed);
        let pb = crate::weights::upload_packed(p)?;
        let mut got = vec![0u16; rows * cols];
        let out = Buf::new(rows * cols * 2)?;
        // SAFETY: the pack, all of its rows, and `out` [rows, cols].
        unsafe { unpack(unpacker(&pb.pack)?, &pb.pack, 0, rows as i64, out.ptr, dev.stream)? };
        synced(dev, || format!("a GGUF pack of {rows} x {cols} unpacked"))?;
        out.read(0, &mut got)?;
        let differ = got.iter().zip(&w).filter(|(a, b)| plain(**a) != **b).count();
        if differ > 0 {
            bad.push(format!("{rows} x {cols} unpacked: {differ} of {} bf16 differ", w.len()));
        }
        let ids: Vec<i64> = (0..rows as i64).rev().step_by(3).collect();
        let at = Buf::new(ids.len() * 8)?;
        at.write(0, &ids)?;
        // SAFETY: the pack, `ids` of its rows, and `out`, which holds as many rows.
        let ran = unsafe { self::rows(&pb.pack, at.ptr, ids.len() as i64, out.ptr, dev.stream)? };
        synced(dev, || format!("rows of a GGUF pack of {rows} x {cols}"))?;
        got.truncate(ids.len() * cols);
        out.read(0, &mut got)?;
        let same = ids.iter().zip(got.chunks_exact(cols)).all(|(&r, g)| g.iter().zip(&w[r as usize * cols..]).all(|(a, b)| plain(*a) == *b));
        if !ran || !same {
            bad.push(format!("{rows} x {cols}: rows by id {}", if ran { "differ" } else { "have no kernel here" }));
        }
        n += 2;
        // (inputs a fixed sequence of bf16 in -0.5 to 0.5)
        let x: Vec<u16> = (0..1000 * cols).map(|i| (((i * 7919 % 10007) as f32 / 10007.0 - 0.5).to_bits() >> 16) as u16).collect();
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        for m in [1i64, 2, 7, 16, 17, 33, 64, 65, 128, 300, 1000] {
            n += 1;
            let what = format!("{rows} x {cols}, {m} tokens");
            let need = match this_route(false, rows as i64, cols as i64, m)? {
                Some(r) => product_need(gguf(cols as i64), r, rows as i64, cols as i64, m)?,
                None => None,
            };
            let Some(need) = need.map(|b| b.max(16)) else {
                bad.push(format!("{what}: no product here"));
                continue;
            };
            let (ws, done, y) = (Buf::new(need)?, Buf::zeroed(4 * rows / 64 + 64)?, Buf::new(m as usize * rows * 2)?);
            // SAFETY: the pack, X [1000, cols], the workspace of the product's own size, zeroed counters and Y [m, rows]; one stream.
            let ran = unsafe { linear(&pb.pack, xb.ptr, m, y.ptr, ws.ptr, need, done.ptr, dev.stream)? };
            synced(dev, || format!("a GGUF pack's product, {what}"))?;
            if !ran {
                bad.push(format!("{what}: no product here"));
                continue;
            }
            let mut v = vec![0u16; m as usize * rows];
            y.read(0, &mut v)?;
            // (the first, the middle and the last token: each row of a row block, each type)
            let mut differ = 0;
            for t in [0, m as usize / 2, m as usize - 1] {
                for r in 0..rows {
                    let (sum, size) = x[t * cols..][..cols].iter().zip(&w[r * cols..][..cols]).fold((0f64, 0f64), |(s, a), (x, w)| {
                        let p = of(*x) * of(*w);
                        (s + p, a + p.abs())
                    });
                    // (a value that is no number is a difference too)
                    let near = (of(v[t * rows + r]) - sum).abs() <= sum.abs() / 256.0 + size / 16384.0;
                    differ += !near as usize;
                }
            }
            if differ > 0 && bad.len() < 12 {
                bad.push(format!("{what}: {differ} of {} sums are not the values' product", 3 * rows));
            }
        }
    }
    let (more, worse) = gguf_moe_check(dev)?;
    bad.extend(worse);
    let (few, worse) = gguf_few_check(dev)?;
    bad.extend(worse);
    Ok((n + more + few, bad))
}

/// The workspace that `linear` asks for `m` rows by a matrix of a GGUF file's blocks (`skinnybench --gguf`).
#[cfg(feature = "dev")]
pub(crate) fn gguf_need(rows: usize, cols: usize, m: usize) -> Result<usize> {
    let (o, k, m) = (rows as i64, cols as i64, m as i64);
    let route = this_route(false, o, k, m)?;
    let need = route.map(|r| product_need(gguf(k), r, o, k, m)).transpose()?.flatten();
    need.map_or_else(|| err(format!("no product of {m} rows by a GGUF pack of {rows} x {cols} here")), |b| Ok(b.max(16)))
}

/// `gguf_check`'s products of a few rows (src/skinny.rs `gemv`), by matrices of the types they take: every sum is the file's own values' (not rounded to bf16), made on the host in f64, within a few of fp32's
/// roundings; its bf16 is that sum's; and a row has the bits among others that it has alone. A matrix with a block of another type is not taken. (compared, differences)
#[cfg(feature = "dev")]
fn gguf_few_check(dev: &crate::dev::Dev) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::skinny::{SkinnyKern, MOST_ROWS};
    let of = |w: u16| f32::from_bits((w as u32) << 16) as f64;
    let (skinny, mut n, mut bad, mut seed) = (SkinnyKern::load(dev)?, 0, Vec::new(), 0xFE3Du64);
    let all = crate::gguf_held::kinds();
    let taken: Vec<u32> = all.iter().copied().filter(|k| crate::gguf_held::FEW_ROWS >> (k & 15) & 1 != 0).collect();
    let mut mixes: Vec<Vec<u32>> = taken.iter().map(|&k| vec![k]).collect();
    mixes.push(taken);
    let (other, _) = crate::gguf_held::random_of(128, 256, &[mixes[0][0], 0], &mut seed);
    if SkinnyKern::takes(&crate::weights::upload_packed(other)?.pack) {
        bad.push("a matrix with a block of a type they do not read is taken".into());
    }
    for kinds in &mixes {
        // (columns of one unit, of a few, and of more than the block's warps have a pair of steps each)
        for (rows, cols) in [(64usize, 256usize), (320, 1024), (256, 2560)] {
            let (p, w) = crate::gguf_held::random_of(rows, cols, kinds, &mut seed);
            let pb = crate::weights::upload_packed(p)?;
            if !SkinnyKern::takes(&pb.pack) {
                bad.push(format!("{rows} x {cols} of kinds {kinds:?}: not taken"));
                continue;
            }
            let x: Vec<u16> = (0..MOST_ROWS * cols).map(|i| (((i * 7919 % 10007) as f32 / 10007.0 - 0.5).to_bits() >> 16) as u16).collect();
            let (xb, yb, rb) = (Buf::new(x.len() * 2)?, Buf::new(MOST_ROWS * rows * 4)?, Buf::new(MOST_ROWS * rows * 2)?);
            xb.write(0, &x)?;
            let mut alone = vec![0f32; MOST_ROWS * rows];
            for m in 0..MOST_ROWS {
                // SAFETY: the pack, a row of X [MOST_ROWS, cols] and its place in Y [MOST_ROWS, rows].
                unsafe { skinny.gemv_wide(dev.stream, &pb.pack, xb.ptr + (m * cols * 2) as u64, yb.ptr + (m * rows * 4) as u64, 1)? };
            }
            synced(dev, || format!("a GGUF pack of kinds {kinds:?}, {rows} x {cols}, by single rows"))?;
            yb.read(0, &mut alone)?;
            n += 1;
            let far = (0..MOST_ROWS * rows).filter(|i| {
                let (x, w) = (&x[i / rows * cols..][..cols], &w[i % rows * cols..][..cols]);
                let (sum, size) = x.iter().zip(w).fold((0f64, 0f64), |(s, a), (x, w)| (s + of(*x) * *w as f64, a + (of(*x) * *w as f64).abs()));
                // (a value that is no number is a difference too)
                !((alone[*i] as f64 - sum).abs() <= size * 4e-6)
            });
            let far = far.count();
            if far > 0 {
                bad.push(format!("{rows} x {cols} of kinds {kinds:?}: {far} of {} sums are not the file's values' product", alone.len()));
            }
            for m in [2usize, 7, 8, 9, 16, 17, 33, MOST_ROWS] {
                n += 1;
                // SAFETY: as above, m rows of each.
                unsafe {
                    skinny.gemv_wide(dev.stream, &pb.pack, xb.ptr, yb.ptr, m)?;
                    skinny.gemv(dev.stream, &pb.pack, xb.ptr, rb.ptr, m)?;
                }
                synced(dev, || format!("a GGUF pack of kinds {kinds:?}, {rows} x {cols}, {m} rows"))?;
                let (mut wide, mut words) = (vec![0f32; m * rows], vec![0u16; m * rows]);
                yb.read(0, &mut wide)?;
                rb.read(0, &mut words)?;
                let differ = wide.iter().zip(&alone).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let rounded = wide.iter().zip(&words).filter(|(a, b)| (crate::runtime::reference::bf16(**a).to_bits() >> 16) as u16 != **b).count();
                if differ + rounded > 0 && bad.len() < 12 {
                    bad.push(format!("{rows} x {cols} of kinds {kinds:?}, {m} rows: {differ} sums are not a row's own alone, {rounded} are not rounded once"));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `gguf_check`'s experts: the grouped products of a stack of experts of a file's blocks, every kind among them, against the engine's own of the same values
/// packed in the tiered layout, within a bf16's rounding and the kernels' fp32 sums. (compared, differences)
#[cfg(feature = "dev")]
fn gguf_moe_check(dev: &crate::dev::Dev) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let of = |w: u16| f32::from_bits((w as u32) << 16);
    let (e, o, kk, k) = (8i64, 128i64, 1024usize, 2i64);
    let (mut n, mut bad, mut seed) = (0, Vec::new(), 0x5EEDu64);
    let mut draw = 0x9E37_79B9u64;
    let mut next = move || {
        draw = draw.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        draw >> 33
    };
    let x: Vec<u16> = (0..300 * k as usize * kk).map(|i| (((i * 7919 % 10007) as f32 / 10007.0 - 0.5).to_bits() >> 16) as u16).collect();
    let xb = Buf::new(2 * x.len())?;
    xb.write(0, &x)?;
    let blocks = (e * o) as usize / 64;
    for first in (0..crate::gguf_held::kinds().len()).step_by(blocks) {
        let (p, w) = crate::gguf_held::random(blocks * 64, kk, first, &mut seed);
        let same = crate::weights::pack_words(&w, blocks * 64, kk, crate::weights::Layout::Tiered, "the same values")?;
        let (held, same) = (crate::weights::upload_packed(p)?, crate::weights::upload_packed(same)?);
        for t in [1i64, 4, 17, 33, 64, 300] {
            let ids: Vec<i64> = (0..t * k).map(|_| (next() % e as u64) as i64).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| (next() % 1000) as f32 / 1000.0).collect();
            let (idb, wb, plan) = (Buf::new(8 * ids.len())?, Buf::new(4 * wts.len())?, Buf::new(4 * (2 + 2 * e + t * k) as usize)?);
            idb.write(0, &ids)?;
            wb.write(0, &wts)?;
            // SAFETY: the ids and the plan's room; one stream.
            unsafe { moe_way(idb.ptr, t * k, e, plan.ptr, dev.stream)? };
            for (act, gather, weighted) in [(0i64, true, false), (0, false, false), (0, true, true), (1, true, false), (2, false, false)] {
                n += 1;
                let what = format!("experts from kind {first}, {t} tokens, act {act}, gather {gather}, weighted {weighted}");
                let len = (if weighted { t } else { t * k } * if act != 0 { o / 2 } else { o }) as usize;
                let units = if act != 0 { o / 128 } else { o / 64 } * e.min(t * k);
                let (wp, ip) = if weighted { (wb.ptr, idb.ptr) } else { (0, 0) };
                let mut y = Vec::new();
                for p in [&held.pack, &same.pack] {
                    let Some(need) = moe_workspace(p.is_twelve(), e, o, kk as i64, t, k, act, weighted)?.map(|b| b.max(16)) else { break };
                    let (ws, done, out) = (Buf::zeroed(need)?, Buf::zeroed(4 * units as usize + 64)?, Buf::new(2 * len)?);
                    // SAFETY: the stack, X [300 2, K], the plan, the weights and ids, a workspace of the plan's size, zeroed counters and Y; one stream.
                    let ran =
                        unsafe { moe(p, None, e, (xb.ptr, t, k, gather), (plan.ptr, act, wp, ip), out.ptr, (ws.ptr, need, done.ptr), dev.stream, (0, 0))? };
                    synced(dev, || format!("a GGUF pack's {what}"))?;
                    if !ran {
                        break;
                    }
                    let mut v = vec![0u16; len];
                    out.read(0, &mut v)?;
                    y.push(v);
                }
                let [a, b] = &y[..] else {
                    bad.push(format!("{what}: no product here"));
                    continue;
                };
                // (a value that is no number is a difference too)
                let peak = b.iter().fold(0f32, |m, &v| m.max(of(v).abs()));
                let near = |a: f32, b: f32| (a - b).abs() <= b.abs() / 64.0 + peak / 16384.0;
                let differ = a.iter().zip(b).filter(|(a, b)| !near(of(**a), of(**b))).count();
                if differ > 0 && bad.len() < 12 {
                    bad.push(format!("{what}: {differ} of {len} are not the same values' product"));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s packs of a release's FP4 blocks (src/fp4_held.rs): Y = X W^T at 1 to 300 rows, and the experts' products of a plan's pairs, are the sums of the
/// rounded values made on the host in f64 (`fp4_held::product`), within a bf16's rounding and the instruction's fp32 sums, and a row alone has the bits it has among
/// others. Nothing on a GPU, or in a build, without the instruction. (compared, differences)
#[cfg(feature = "dev")]
fn blocks_check(dev: &crate::dev::Dev, _: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::fp4_held::{product, random, values, Form};
    if let Some(why) = crate::fp4_held::refused(dev.cc, cfg!(fp4_blocks)) {
        println!("foldcheck: FP4 blocks as released: {why}");
        return Ok((0, Vec::new()));
    }
    let of = |w: u16| f32::from_bits((w as u32) << 16);
    let near = |got: f32, (sum, size): (f64, f64)| (got as f64 - sum).abs() <= sum.abs() / 256.0 + size / 1048576.0;
    // (inputs a fixed sequence of bf16 in -0.5 to 0.5)
    let input = |n: usize| -> Vec<u16> { (0..n).map(|i| (((i * 7919 % 10007) as f32 / 10007.0 - 0.5).to_bits() >> 16) as u16).collect() };
    let floats = |x: &[u16]| -> Vec<f32> { x.iter().map(|&v| of(v)).collect() };
    let (mut n, mut bad, mut seed) = (0, Vec::new(), 0x5EEDu64);
    for (form, rows, cols) in [(Form::Nvfp4, 256usize, 1024usize), (Form::Mxfp4, 256, 1024), (Form::Nvfp4, 64, 64), (Form::Mxfp4, 192, 192)] {
        let (p, _, _) = random(form, rows, cols, 1, &mut seed);
        let w = values(form, &p.data, &p.b1, rows, cols).ok_or_else(|| Error::of(Kind::of_status(1), "a pack that is none"))?;
        let b1 = p.b1.clone();
        let pb = crate::weights::upload_packed(p)?;
        let x = input(300 * cols);
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        let mut alone: Vec<u16> = Vec::new();
        for m in [1usize, 7, 8, 9, 33, 300] {
            n += 1;
            let what = format!("{form:?}, {rows} x {cols}, {m} rows");
            let (ws, y) = (Buf::new(blocks_room(m as i64, cols as i64))?, Buf::new(m * rows * 2)?);
            // SAFETY: the pack, X [300, cols], the workspace of the product's own size and Y [m, rows]; one stream.
            unsafe { linear(&pb.pack, xb.ptr, m as i64, y.ptr, ws.ptr, ws.bytes, 0, dev.stream)? };
            synced(dev, || what.clone())?;
            let mut v = vec![0u16; m * rows];
            y.read(0, &mut v)?;
            if m == 1 {
                alone = v.clone();
            }
            let differ: usize = [0, m / 2, m - 1]
                .iter()
                .map(|&t| {
                    let want = product(form, (&w, &b1), cols, 0..rows / 64, &floats(&x[t * cols..][..cols]));
                    v[t * rows..][..rows].iter().zip(want).filter(|(g, w)| !near(of(**g), *w)).count()
                })
                .sum();
            if differ > 0 || v[..rows] != alone[..] {
                bad.push(format!(
                    "{what}: {differ} sums are not the values' product, the first row {}",
                    if v[..rows] == alone[..] { "as alone" } else { "not as alone" }
                ));
            }
        }
        // (the experts': `rows` of each, 5 of them, 2 a token; some pairs routed nowhere)
        let (e, t, k) = (5usize, 40usize, 2usize);
        let o = if rows == 192 { 128 } else { rows };
        let (p, _, _) = random(form, e * o, cols, e, &mut seed);
        let w = values(form, &p.data, &p.b1, e * o, cols).ok_or_else(|| Error::of(Kind::of_status(1), "a pack that is none"))?;
        let b1 = p.b1.clone();
        let pb = crate::weights::upload_packed(p)?;
        let ids: Vec<i64> = (0..t * k).map(|j| if j % 11 == 10 { -1 } else { (j * j % 7 % e) as i64 }).collect();
        let weights: Vec<f32> = (0..t * k).map(|j| 0.25 + (j % 5) as f32 / 8.0).collect();
        let (idb, wb, plan) = (Buf::new(8 * t * k)?, Buf::new(4 * t * k)?, Buf::zeroed((2 + 2 * e + t * k) * 4)?);
        idb.write(0, &ids)?;
        wb.write(0, &weights)?;
        // SAFETY: the ids of t k pairs, the plan of so many pairs and experts.
        unsafe { moe_way(idb.ptr, (t * k) as i64, e as i64, plan.ptr, dev.stream)? };
        synced(dev, || "the experts' plan".to_string())?;
        let mut at = vec![0i32; 2 + 2 * e + t * k];
        plan.read(0, &mut at)?;
        let order = &at[2 + 2 * e..];
        let routed = ids.iter().filter(|&&i| i >= 0).count();
        for (act, gather, weighted) in [(0i64, true, false), (0, false, true), (1, true, false), (2, true, false)] {
            if act != 0 && o % 128 != 0 {
                continue;
            }
            n += 1;
            let what = format!("{form:?}, {e} experts of {o} x {cols}, act {act}, gather {gather}, weighted {weighted}");
            let width = if act != 0 { o / 2 } else { o };
            let out = if weighted { t } else { t * k };
            let room = blocks_room((t * k) as i64, cols as i64) + if weighted { t * k * o * 4 } else { 0 };
            let (ws, y) = (Buf::new(room)?, Buf::zeroed(out * width * 2)?);
            let (wp, ip) = if weighted { (wb.ptr, idb.ptr) } else { (0, 0) };
            // SAFETY: the stack, X of 300 rows (a token's or a pair's), the plan made above, the workspace of the product's own size and Y.
            unsafe {
                let (x, way) = ((xb.ptr, t as i64, k as i64, gather), (plan.ptr, act, wp, ip));
                moe(&pb.pack, None, e as i64, x, way, y.ptr, (ws.ptr, ws.bytes, 0), dev.stream, (0, 0))?
            };
            synced(dev, || what.clone())?;
            let mut v = vec![0u16; out * width];
            y.read(0, &mut v)?;
            let mut want = vec![(0f64, 0f64); out * width];
            for i in 0..routed {
                let j = order[i] as usize;
                let (expert, row) = (ids[j] as usize, if gather { j / k } else { i });
                let sums = product(form, (&w, &b1), cols, expert * o / 64..(expert + 1) * o / 64, &floats(&x[row * cols..][..cols]));
                for c in 0..width {
                    let (to, got) = match (weighted, act) {
                        (true, _) => (j / k * width + c, (sums[c].0 * weights[j] as f64, sums[c].1 * weights[j] as f64)),
                        (_, 0) => (i * width + c, sums[c]),
                        (_, a) => {
                            let (g, u) = (sums[c], sums[c + width]);
                            let by = if a == 1 {
                                g.0 / (1.0 + (-g.0).exp())
                            } else {
                                0.5 * g.0 * (1.0 + (0.7978845608028654 * (g.0 + 0.044715 * g.0.powi(3))).tanh())
                            };
                            (i * width + c, (by * u.0, g.1 * u.1 + (1.0 + g.1) * u.1))
                        }
                    };
                    want[to] = (want[to].0 + got.0, want[to].1 + got.1);
                }
            }
            let differ = v.iter().zip(&want).filter(|(g, w)| !near(of(**g), **w)).count();
            if differ > 0 {
                bad.push(format!("{what}: {differ} of {} values are not the values' product", v.len()));
            }
        }
    }
    Ok((n, bad))
}

/// `kcheck35`'s wide block of the prompt kernel (`wide_class`) against the block of 256 tokens by 64 rows, K in the same parts, in the tiered layout: on matrices whose
/// row blocks fill the last wide one and on those that leave one over, at token counts that fill the last tile and that do not, K in one part and in several: every bf16
/// the same. On any GPU, whether or not its class takes it. (compared, differences)
#[cfg(feature = "dev")]
pub fn wide_check(dev: &crate::dev::Dev) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    if current_cc()?.1 .0 < 8 {
        // (one shape of block there, `big_plan`)
        return Ok((n, bad));
    }
    let ms = [130i64, 256, 257, 300, 512, 640, 1000];
    for (rows, cols) in [(512usize, 1024usize), (576, 1024), (640, 512), (192, 4096)] {
        let x: Vec<u16> = (0..1000 * cols).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits() >> 16) as u16).collect();
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        for (name, p) in test_packs(rows, cols, &mut next) {
            let Some(pb) = p.map(crate::weights::upload_packed).transpose()? else { continue };
            let u = unpacker(&pb.pack)?;
            let (Some(tag), Some(wide)) = (big_name(u), wide_of(u)) else { continue };
            let (o, stages) = (rows as i64, cols as i64 / 64);
            for (&m, splits) in ms.iter().flat_map(|m| [1, 3, 4].map(|q| (m, q))) {
                let per = (stages + splits - 1) / splits;
                let cut = ((stages + per - 1) / per, per);
                let mut y = Vec::new();
                for v in [2, wide] {
                    let r = grid_run(tag, (o, m), v, false, false, cut);
                    per_sm(r.name, r.threads, r.smem)?;
                    let (ws, ws_bytes) = (Buf::new(r.bytes.max(16))?, r.bytes.max(16));
                    let out = Buf::new(m as usize * rows * 2)?;
                    out.fill_async(if v == 2 { 0xA5 } else { 0x5A }, dev.stream)?;
                    // SAFETY: the pack, X [1000, cols], Y [m, rows] and the plan's own workspace, all live until the synchronize; one stream.
                    let ran = unsafe { prompt_launch(r, u, &pb.pack, xb.ptr, m, out.ptr, (ws.ptr, ws_bytes, 0), dev.stream)? };
                    synced(dev, || format!("the prompt product by block {v}, {name} {rows} x {cols}, {m} tokens"))?;
                    let mut got = vec![0u16; m as usize * rows];
                    out.read(0, &mut got)?;
                    y.push((ran, got));
                }
                n += 1;
                let differ = y[0].1.iter().zip(&y[1].1).filter(|(a, b)| a != b).count();
                if !(y[0].0 && y[1].0) || differ > 0 {
                    bad.push(format!("{name} {rows} x {cols}, {m} tokens, K in {} parts: {differ} of {} bf16 differ", cut.0, y[0].1.len()));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `kcheck35`'s products whose sums are not rounded (a head's logits) against the same products rounded, for every layout: at 1 to 64 rows by the step product (`linear_wide` against
/// `linear`), by the one whose sums are cut the same way at any number of rows (`row_linear`), by the few-row products (src/skinny.rs) and, of a matrix in FP8, by its own: each float
/// rounded once is the 16-bit product's value to the bit, and they are floats (some lies between two bf16 numbers). (compared, differences)
#[cfg(feature = "dev")]
pub fn floats_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::gpu_ops::GpuOps;
    use crate::skinny::SkinnyKern;
    let mut seed = 0xA076_1D64_78BD_642Fu64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    let skinny = SkinnyKern::load(dev)?;
    // (what: the rounded product into its first buffer, the unrounded into its second; false where the kernels do not take the matrix)
    let mut held = |what: String, values: usize, run: &dyn Fn(u64, u64) -> Result<[bool; 2]>| -> Result<bool> {
        let (a, b) = (Buf::new(2 * values)?, Buf::new(4 * values)?);
        a.fill_async(0xA5, dev.stream)?;
        b.fill_async(0x5A, dev.stream)?;
        let took = run(a.ptr, b.ptr)?;
        synced(dev, || what.clone())?;
        if took == [false; 2] {
            return Ok(false);
        }
        n += 1;
        let (mut va, mut vb) = (vec![0u16; values], vec![0f32; values]);
        a.read(0, &mut va)?;
        b.read(0, &mut vb)?;
        let round = |x: f32| (crate::runtime::reference::bf16(x).to_bits() >> 16) as u16;
        let differ = va.iter().zip(&vb).filter(|(&x, &y)| x != round(y)).count();
        if took != [true; 2] || differ > 0 || vb.iter().all(|x| x.to_bits() & 0xffff == 0) {
            bad.push(format!("{what}: taken {took:?}, {differ} of {values} not the rounded product's"));
        }
        Ok(true)
    };
    let ms = [1usize, 2, 7, 8, 9, 15, 16, 17, 24, 32, 33, 48, 64];
    let mut without = Vec::new();
    // (a head's rows by one kernel: the comparisons, and those that differ)
    let (mut by_one, mut apart) = (0, Vec::new());
    for (rows, cols) in [(256usize, 1024usize), (128, 4096)] {
        let x: Vec<u16> = (0..64 * cols).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits() >> 16) as u16).collect();
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        let done = Buf::zeroed(4 * rows / 64 + 64)?;
        for (name, p) in test_packs(rows, cols, &mut next) {
            let Some(pb) = p.map(crate::weights::upload_packed).transpose()? else { continue };
            let w = &pb.pack;
            let room = ms.iter().map(|&m| lib.linear_workspace(w.is_twelve(), w.rows, w.cols, m as i64)).collect::<Result<Vec<_>>>()?;
            let ws = Buf::new(room.into_iter().max().unwrap_or(0).max(even_room(rows, cols)).max(16))?;
            let at = (ws.ptr, ws.bytes, done.ptr);
            let (one, mut alike) = (Buf::new(64 * rows * 4)?, Vec::new());
            for &m in &ms {
                let what = |by: &str| format!("{by}, {name} {rows} x {cols}, {m} rows");
                // SAFETY: the pack, X [64, cols], Y [m, rows] of 16 bits and of 32, the workspace the products ask and zeroed counters; one stream.
                let took = held(what("the step product"), m * rows, &|a, b| unsafe {
                    Ok([linear(w, xb.ptr, m as i64, a, at.0, at.1, at.2, dev.stream)?, linear_wide(w, xb.ptr, m as i64, b, at, dev.stream)?])
                })?;
                if !took && !without.contains(&name) {
                    without.push(name);
                }
                if m > ROW_MOST as usize {
                    // SAFETY: as above.
                    let took = unsafe { linear_wide_alike(w, xb.ptr, m as i64, one.ptr, at, dev.stream)? };
                    let mut got = vec![0f32; m * rows];
                    dev.sync()?;
                    one.read(0, &mut got)?;
                    alike.push((m, if took { got } else { Vec::new() }));
                }
                if m <= ROW_MOST as usize {
                    // SAFETY: as above.
                    held(what("the product cut by the shape alone"), m * rows, &|a, b| unsafe {
                        Ok([
                            row_linear(w, rows, xb.ptr, m as i64, (a, false), at, dev.stream)?,
                            row_linear(w, rows, xb.ptr, m as i64, (b, true), at, dev.stream)?,
                        ])
                    })?;
                }
                if SkinnyKern::takes(w) && m <= crate::skinny::MOST_ROWS {
                    // SAFETY: as above.
                    held(what("the few-row product"), m * rows, &|a, b| unsafe {
                        skinny.gemv(dev.stream, w, xb.ptr, a, m)?;
                        skinny.gemv_wide(dev.stream, w, xb.ptr, b, m)?;
                        Ok([true; 2])
                    })?;
                }
            }
            // (a head's 17 to 64 rows by one kernel: each row's floats are those it has among 64)
            match alike.pop() {
                Some((_, all)) if !all.is_empty() => {
                    for (m, got) in &alike {
                        by_one += 1;
                        let differ = got.iter().zip(&all).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        if got.len() != m * rows || differ > 0 {
                            apart.push(format!("the step product by one kernel, {name} {rows} x {cols}: {differ} floats of {m} rows are not those among 64"));
                        }
                    }
                }
                _ if !w.is_twelve() && !without.contains(&name) => apart.push(format!("the step product by one kernel, {name} {rows} x {cols}: not taken")),
                _ => {}
            }
        }
        // (FP8 as released: any byte but the two that are not numbers, fp32 scales of 128 x 128 blocks)
        let q: Vec<u8> = (0..rows * cols).map(|_| next() as u8).map(|b| if b & 0x7f == 0x7f { b ^ 1 } else { b }).collect();
        let scales: Vec<f32> = (0..rows.div_ceil(128) * cols.div_ceil(128)).map(|i| 1e-3 * (1.0 + (i % 5) as f32 / 8.0)).collect();
        let f = crate::f8::F8Mat::pack(dev, lib, &q, &scales, rows, cols, false)?;
        let ws = Buf::new(f.workspace(lib, 64)?.max(16))?;
        for &m in &ms {
            // SAFETY: as above.
            held(format!("the FP8 product, {rows} x {cols}, {m} rows"), m * rows, &|a, b| unsafe {
                f.linear(lib, xb.ptr, m, a, ws.ptr, ws.bytes, done.ptr, dev.stream)?;
                Ok([true, f.linear_wide(xb.ptr, m, b, (ws.ptr, ws.bytes, done.ptr), dev.stream)?])
            })?;
        }
    }
    if !without.is_empty() {
        println!("  (the engine's kernels do not take these layouts on this GPU: {})", without.join(", "));
    }
    bad.extend(apart);
    Ok((n + by_one, bad))
}

/// `foldcheck`'s 12-bit route MID given (the library's product takes a route; the engine's is `mid12_linear`), 1 to 200 tokens: every tile of the route on
/// this GPU runs, those no route of its own reaches included: the 16-token tile (a development build's GLYD_MID_MIN under 17 alone asks it), the
/// tiles of four warpgroups (where a block's shared memory holds 153 KB: given the route, an H100) and the A100's four. Every bf16 and the workspace
/// compared, at 256 x 1024 and 128 x 4096; a GPU with no such kernel refuses it on both sides. (compared, differences)
#[cfg(feature = "dev")]
fn mid_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::weights::upload_packed;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad, mut folded) = (0, Vec::new(), 0);
    let ms = [1i64, 2, 7, 15, 16, 17, 24, 32, 33, 48, 64, 65, 80, 100, 128, 129, 200];
    for (rows, cols) in [(256usize, 1024usize), (128, 4096)] {
        let x: Vec<u16> = (0..200 * cols).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits() >> 16) as u16).collect();
        let xb = Buf::new(x.len() * 2)?;
        xb.write(0, &x)?;
        let Some(p) = test_packs(rows, cols, &mut next).into_iter().find(|p| p.0 == "12-bit").and_then(|p| p.1) else { continue };
        let pb = upload_packed(p)?;
        let u = unpacker(&pb.pack)?;
        let (o, k) = (rows as i64, cols as i64);
        for &m in &ms {
            n += 1;
            let theirs = lib.library_linear_workspace(true, o, k, m, ROUTE_MID as i64);
            let ours = mid12_runs(o, k, m)?.map(|r| r.1);
            let ws_bytes = match (&theirs, ours) {
                (Ok(a), Some(b)) if *a == b => b.max(16),
                (Err(_), None) => continue,
                _ => {
                    bad.push(format!("workspace of {rows} x {cols}, {m} tokens: the library's {theirs:?}, the engine's {ours:?}"));
                    continue;
                }
            };
            let (ws, da, db) = (Buf::new(ws_bytes)?, Buf::zeroed(4 * rows / 64 + 64)?, Buf::zeroed(4 * rows / 64 + 64)?);
            let (ya, yb) = (Buf::new(m as usize * rows * 2)?, Buf::new(m as usize * rows * 2)?);
            ya.fill_async(0xA5, dev.stream)?;
            yb.fill_async(0x5A, dev.stream)?;
            // SAFETY: the pack, X [200, cols], the workspace both sides asked, zeroed counters of each, Y [m, rows] each; one stream.
            let (ra, rb) = unsafe {
                let ra = lib.library_linear(&pb.pack, xb.ptr, m, ya.ptr, ws.ptr, ws_bytes, da.ptr, ROUTE_MID as i64, dev.stream);
                synced(dev, || format!("the library's route MID, {rows} x {cols}, {m} tokens"))?;
                (ra, mid12_linear(u, &pb.pack, xb.ptr, m, (yb.ptr, false), (ws.ptr, ws_bytes, db.ptr), dev.stream))
            };
            synced(dev, || format!("the engine's route MID, {rows} x {cols}, {m} tokens"))?;
            match (&ra, &rb) {
                (Ok(()), Ok(true)) => folded += 1,
                (Err(e), _) | (_, Err(e)) => {
                    bad.push(format!("{rows} x {cols}, {m} tokens: {e}"));
                    continue;
                }
                (Ok(()), Ok(false)) => {
                    bad.push(format!("{rows} x {cols}, {m} tokens: the library took it, the engine did not"));
                    continue;
                }
            }
            let (mut va, mut vb) = (vec![0u16; m as usize * rows], vec![0u16; m as usize * rows]);
            ya.read(0, &mut va)?;
            yb.read(0, &mut vb)?;
            let differ = va.iter().zip(&vb).filter(|(x, y)| x != y).count();
            if differ > 0 && bad.len() < 12 {
                bad.push(format!("{rows} x {cols}, {m} tokens: {differ} of {} bf16 differ", va.len()));
            }
        }
    }
    println!("  (the route MID given: {folded} products by the engine's kernels)");
    Ok((n, bad))
}

/// `foldcheck`'s decode attention: 12-bit pages written by the library (random values around each channel's exponent, some far), then the decode of 1 and 3
/// sequences (and from a first token, with bf16 scores) by the library's kernel and by the engine's, and the same over a bf16 cache; every output bf16, the
/// plan's splits and the workspace compared. (compared, differences)
#[cfg(feature = "dev")]
fn kv_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::ffi::KvGeom;
    let mut seed = 0x94D0_49BB_1331_11EBu64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    const A: i64 = 15;
    const RING: i64 = 256;
    for (h, d, g) in [(8usize, 128usize, 4usize), (4, 256, 2), (2, 512, 8), (1, 128, 1)] {
        let tokens: usize = 16 * 9 + 5;
        let blocks = tokens.div_ceil(16);
        let hp = (h * d / 128) as i64;
        let page = kv_page_bytes(h as i64, d as i64, A)?;
        let (nchunks, nslabs) = (4096i64, 64i64);
        let pool = Buf::zeroed(page as usize * blocks)?;
        let escape = Buf::zeroed(kv_escape_bytes(nchunks)? as usize)?;
        let raw = Buf::zeroed(kv_raw_bytes(nslabs, hp)? as usize)?;
        let status = Buf::zeroed(4 * (16 + 2 * RING) as usize)?;
        let geom = KvGeom { heads: h as i64, dim: d as i64, arena: A, page_stride: page, escape: escape.ptr, nchunks, raw: raw.ptr, nslabs };
        // values [tokens][h][d] around an exponent a channel, 1% far from it; each channel's window base the one that holds most of them
        let mut vals = || -> Vec<u16> {
            (0..tokens * h * d)
                .map(|i| {
                    let mu = 124 + (i % (h * d)) as u64 % 7;
                    let e = if next() % 100 == 0 { 3 + next() % 240 } else { mu + next() % 3 - 1 };
                    (((next() & 1) << 15) | (e << 7) | (next() % 128)) as u16
                })
                .collect()
        };
        let (k, v) = (vals(), vals());
        let bases = |x: &[u16]| -> Vec<u8> {
            (0..h * d)
                .map(|c| {
                    let mut hist = [0u32; 128];
                    for t in 0..tokens {
                        let b = x[t * h * d + c];
                        if (b >> 7) & 0xFF != 0xFF {
                            hist[((b >> 8) & 0x7F) as usize] += 1;
                        }
                    }
                    (0..=120usize).max_by_key(|&s| hist[s..s + 8].iter().sum::<u32>()).unwrap_or(0) as u8
                })
                .collect()
        };
        let (kb, vb) = (Buf::new(h * d)?, Buf::new(h * d)?);
        kb.write(0, &bases(&k))?;
        vb.write(0, &bases(&v))?;
        let (kbuf, vbuf, sl) = (Buf::new(2 * k.len())?, Buf::new(2 * v.len())?, Buf::new(8 * tokens)?);
        kbuf.write(0, &k)?;
        vbuf.write(0, &v)?;
        sl.write(0, &(0..tokens as i64).collect::<Vec<i64>>())?;
        let stride = (h * d) as i64;
        // SAFETY: the pool and its tables, the tokens' rows and slots, live; one stream.
        unsafe {
            lib.library_kv_write(
                &geom,
                pool.ptr,
                kb.ptr,
                vb.ptr,
                0,
                kbuf.ptr,
                stride,
                vbuf.ptr,
                stride,
                sl.ptr,
                tokens as i64,
                status.ptr,
                0,
                0,
                RING,
                dev.stream,
            )?
        };
        synced(dev, || format!("the library's KV write, {h} x {d}"))?;
        // the pages back by both kernels, unpacked (NHD keys and values) and gathered (the staging cache): every bf16 the same; then the same tokens written by the
        // engine's kernel into pools of their own, read back by the library's: every value the one written (the pools' bytes are not compared: the escape chunks a
        // page takes are found by atomics, in any order)
        let ids: Vec<i32> = (0..blocks as i32).collect();
        let (pages, dst) = (Buf::new(4 * blocks)?, Buf::new(4 * blocks)?);
        pages.write(0, &ids)?;
        dst.write(0, &ids)?;
        let words = blocks * 16 * h * d;
        let (uka, uva, ukb, uvb) = (Buf::zeroed(2 * words)?, Buf::zeroed(2 * words)?, Buf::zeroed(2 * words)?, Buf::zeroed(2 * words)?);
        let (gka, gkb) = (Buf::zeroed(4 * words)?, Buf::zeroed(4 * words)?);
        // SAFETY: the pool and its tables, the pages' and destinations' lists, outputs of `blocks` pages each; one stream.
        let r = unsafe {
            lib.library_kv_unpack(&geom, pool.ptr, kb.ptr, vb.ptr, pages.ptr, blocks as i64, uka.ptr, uva.ptr, dev.stream)?;
            synced(dev, || format!("the library's KV unpack, {h} x {d}"))?;
            lib.library_kv_gather(&geom, pool.ptr, kb.ptr, vb.ptr, pages.ptr, dst.ptr, blocks as i64, gka.ptr, dev.stream)?;
            synced(dev, || format!("the library's KV gather, {h} x {d}"))?;
            let u = kv_unpack(&geom, (pool.ptr, kb.ptr, vb.ptr), pages.ptr, blocks as i64, (ukb.ptr, uvb.ptr), dev.stream)?;
            synced(dev, || format!("the engine's KV unpack, {h} x {d}"))?;
            let gt = kv_gather(&geom, (pool.ptr, kb.ptr, vb.ptr), (pages.ptr, dst.ptr, blocks as i64), gkb.ptr, dev.stream)?;
            synced(dev, || format!("the engine's KV gather, {h} x {d}"))?;
            (u, gt)
        };
        let same = |a: &Buf, b: &Buf, len: usize| -> Result<usize> {
            let (mut x, mut y) = (vec![0u16; len], vec![0u16; len]);
            a.read(0, &mut x)?;
            b.read(0, &mut y)?;
            Ok(x.iter().zip(&y).filter(|(p, q)| p != q).count())
        };
        n += 2;
        if r != (true, true) {
            bad.push(format!("{h} x {d}: the engine's unpack or gather did not take the call ({r:?})"));
        } else {
            let (du, dg) = (same(&uka, &ukb, words)? + same(&uva, &uvb, words)?, same(&gka, &gkb, 2 * words)?);
            if du + dg > 0 {
                bad.push(format!("{h} x {d}: unpack {du}, gather {dg} bf16 differ"));
            }
        }
        let (pool2, escape2, raw2, status2) = (
            Buf::zeroed(page as usize * blocks)?,
            Buf::zeroed(kv_escape_bytes(nchunks)? as usize)?,
            Buf::zeroed(kv_raw_bytes(nslabs, hp)? as usize)?,
            Buf::zeroed(4 * (16 + 2 * RING) as usize)?,
        );
        let geom2 = KvGeom { escape: escape2.ptr, raw: raw2.ptr, ..geom };
        let (uk2, uv2) = (Buf::zeroed(2 * words)?, Buf::zeroed(2 * words)?);
        // SAFETY: the second pool and its tables, the tokens' rows and slots, outputs; one stream.
        let w2 = unsafe {
            let ok = kv_write(
                &geom2,
                (pool2.ptr, kb.ptr, vb.ptr, 0),
                (kbuf.ptr, stride, vbuf.ptr, stride, sl.ptr, tokens as i64),
                (status2.ptr, 0, 0, RING),
                dev.stream,
            )?;
            synced(dev, || format!("the engine's KV write, {h} x {d}"))?;
            lib.library_kv_unpack(&geom2, pool2.ptr, kb.ptr, vb.ptr, pages.ptr, blocks as i64, uk2.ptr, uv2.ptr, dev.stream)?;
            synced(dev, || format!("the library's KV unpack of the engine's write, {h} x {d}"))?;
            ok
        };
        n += 1;
        if !w2 {
            bad.push(format!("{h} x {d}: the engine's write did not take the call"));
        } else {
            let d2 = same(&uka, &uk2, words)? + same(&uva, &uv2, words)?;
            if d2 > 0 {
                bad.push(format!("{h} x {d}: the engine's write read back by the library: {d2} bf16 differ from the library's write"));
            }
        }
        // the same values as a bf16 cache [places][h][d], the places the pages' tokens: whole pages, as a cache read through its table is (the kernels read
        // a page's 16 places at once; a cache of the 149 tokens alone was read past its end, which compute-sanitizer's memcheck reported), zeros past the tokens
        let (kc, vc) = (Buf::zeroed(2 * blocks * 16 * h * d)?, Buf::zeroed(2 * blocks * 16 * h * d)?);
        kc.write(0, &k)?;
        vc.write(0, &v)?;
        dev.sync()?;
        for (lens, first, round) in [(vec![tokens as i32], 0, false), (vec![tokens as i32, 37, 16 * 4], 0, false), (vec![tokens as i32, 70], 21, true)] {
            let b = lens.len();
            let table: Vec<i32> = (0..b).flat_map(|_| 0..blocks as i32).collect();
            let (bt, sq, fb) = (Buf::new(4 * table.len())?, Buf::new(4 * b)?, Buf::new(4 * b)?);
            bt.write(0, &table)?;
            sq.write(0, &lens)?;
            fb.write(0, &vec![first; b])?;
            let q: Vec<u16> = (0..b * h * g * d).map(|_| (((next() % 2000) as f32 - 1000.0) / 5000.0).to_bits().wrapping_shr(16) as u16).collect();
            let qb = Buf::new(2 * q.len())?;
            qb.write(0, &q)?;
            let splits = lib.library_kv_decode_splits(b as i64, h as i64, blocks as i64)?;
            n += 1;
            match kv_decode_splits(b as i64, h as i64, blocks as i64)? {
                Some(s) if s != splits => bad.push(format!("{h} x {d}, {b} sequences: the plan's splits {splits} (library) against {s}")),
                _ => {}
            }
            let ws_bytes = kv_decode_workspace(b as i64, h as i64, g as i64, d as i64, splits)?;
            let w = (h * g * d) as i64;
            for bf16 in [false, true] {
                let (wa, wb, oa, ob) = (Buf::zeroed(ws_bytes)?, Buf::zeroed(ws_bytes)?, Buf::new(2 * b * h * g * d)?, Buf::new(2 * b * h * g * d)?);
                oa.fill_async(0xA5, dev.stream)?;
                ob.fill_async(0x5A, dev.stream)?;
                let fp = if first > 0 { fb.ptr } else { 0 };
                let what =
                    format!("{h} x {d}, {g} queries a head, {b} sequences (first {first}, bf16 scores {round}){}", if bf16 { ", a bf16 cache" } else { "" });
                // SAFETY: the pool (or the cache), its tables, queries [b][h g d], outputs and zeroed workspaces of the plan's size, live; one stream.
                let (ra, rb) = unsafe {
                    if bf16 {
                        let cache = (kc.ptr, vc.ptr, bt.ptr, blocks as i64, 0);
                        let seqs = (sq.ptr, fp, b as i64, splits);
                        let heads = (h as i64, g as i64, d as i64);
                        let ra = lib.library_kv_decode_bf16(qb.ptr, w, cache, seqs, heads, (0.0883883, round), oa.ptr, w, (wa.ptr, ws_bytes), dev.stream);
                        synced(dev, || format!("the library's decode attention, {what}"))?;
                        (
                            ra,
                            kv_decode_bf16((qb.ptr, w), cache, seqs, heads, (0.0883883, round), (ob.ptr, w), (wb.ptr, ws_bytes), Joined::default(), dev.stream),
                        )
                    } else {
                        let ra = lib.library_kv_decode_from(
                            &geom,
                            g as i64,
                            pool.ptr,
                            kb.ptr,
                            vb.ptr,
                            qb.ptr,
                            w,
                            bt.ptr,
                            blocks as i64,
                            sq.ptr,
                            fp,
                            round,
                            b as i64,
                            splits,
                            0.0883883,
                            oa.ptr,
                            w,
                            wa.ptr,
                            ws_bytes,
                            dev.stream,
                        );
                        synced(dev, || format!("the library's decode attention, {what}"))?;
                        let tables = (bt.ptr, blocks as i64, sq.ptr, fp, round);
                        (
                            ra,
                            kv_decode(
                                &geom,
                                g as i64,
                                (pool.ptr, kb.ptr, vb.ptr),
                                (qb.ptr, w),
                                tables,
                                b as i64,
                                splits,
                                0.0883883,
                                (ob.ptr, w),
                                (wb.ptr, ws_bytes),
                                Joined::default(),
                                dev.stream,
                            ),
                        )
                    }
                };
                synced(dev, || format!("the engine's decode attention, {what}"))?;
                n += 1;
                match (&ra, &rb) {
                    (Err(e), _) | (_, Err(e)) => {
                        bad.push(format!("{what}: {e}"));
                        continue;
                    }
                    (_, Ok(false)) => {
                        bad.push(format!("{what}: the engine's kernel did not take it"));
                        continue;
                    }
                    _ => {}
                }
                let (mut va, mut vb2) = (vec![0u16; b * h * g * d], vec![0u16; b * h * g * d]);
                oa.read(0, &mut va)?;
                ob.read(0, &mut vb2)?;
                let differ = va.iter().zip(&vb2).filter(|(x, y)| x != y).count();
                if differ > 0 {
                    bad.push(format!("{what}: {differ} of {} bf16 differ", va.len()));
                }
            }
        }
        // a prompt chunk's attention: rows from `start`, over the pages written (and over the bf16 cache), a window, bf16 scores, a soft cap
        let table: Vec<i32> = (0..blocks as i32).collect();
        let bt = Buf::new(4 * blocks)?;
        bt.write(0, &table)?;
        for (start, rows, window, round, softcap) in
            [(0i64, tokens as i64, 0i64, false, 0.0), (64, 40, 0, true, 0.0), (80, tokens as i64 - 80, 48, false, 30.0)]
        {
            let w = (h * g * d) as i64;
            let q: Vec<u16> = (0..rows as usize * h * g * d).map(|_| (((next() % 2000) as f32 - 1000.0) / 5000.0).to_bits().wrapping_shr(16) as u16).collect();
            let qb = Buf::new(2 * q.len())?;
            qb.write(0, &q)?;
            for bf16 in [false, true] {
                let (oa, ob) = (Buf::new(2 * q.len())?, Buf::new(2 * q.len())?);
                oa.fill_async(0xA5, dev.stream)?;
                ob.fill_async(0x5A, dev.stream)?;
                let (sc, scores) = ((0.0883883, round, softcap, 0u64), (0.0883883, round, softcap));
                let what = format!(
                    "{h} x {d}, {g} queries a head: a prompt's {rows} rows from {start} (window {window}, bf16 scores {round}, soft cap {softcap}){}",
                    if bf16 { ", a bf16 cache" } else { "" }
                );
                // SAFETY: the pages (or the cache), the table, queries and outputs [rows][h g d], live; one stream.
                let (ra, rb) = unsafe {
                    if bf16 {
                        let cache = (kc.ptr, vc.ptr, bt.ptr, 0);
                        let heads = (h as i64, g as i64, d as i64);
                        let ra = lib.library_kv_prefill_bf16(qb.ptr, w, cache, (rows, start, window), heads, scores, oa.ptr, w, dev.stream);
                        synced(dev, || format!("the library's prompt attention, {what}"))?;
                        (ra, kv_prefill_bf16((qb.ptr, w), cache, (rows, start, window), heads, scores, (ob.ptr, w), dev.stream))
                    } else {
                        let ra = lib.library_kv_prefill(
                            &geom, g as i64, pool.ptr, kb.ptr, vb.ptr, bt.ptr, qb.ptr, w, None, rows, start, window, 0.0883883, round, softcap, 0, oa.ptr, w,
                            dev.stream,
                        );
                        synced(dev, || format!("the library's prompt attention, {what}"))?;
                        (
                            ra,
                            kv_prefill(
                                &geom,
                                g as i64,
                                (pool.ptr, kb.ptr, vb.ptr, bt.ptr),
                                (qb.ptr, w),
                                None,
                                (rows, start, window),
                                sc,
                                (ob.ptr, w),
                                dev.stream,
                            ),
                        )
                    }
                };
                synced(dev, || format!("the engine's prompt attention, {what}"))?;
                n += 1;
                match (&ra, &rb) {
                    (Err(e), _) | (_, Err(e)) => {
                        bad.push(format!("{what}: {e}"));
                        continue;
                    }
                    (_, Ok(false)) => {
                        bad.push(format!("{what}: the engine's kernel did not take it"));
                        continue;
                    }
                    _ => {}
                }
                let (mut va, mut vb2) = (vec![0u16; q.len()], vec![0u16; q.len()]);
                oa.read(0, &mut va)?;
                ob.read(0, &mut vb2)?;
                let differ = va.iter().zip(&vb2).filter(|(x, y)| x != y).count();
                if differ > 0 {
                    bad.push(format!("{what}: {differ} of {} bf16 differ", va.len()));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s pages moved whole: 12-bit pages written by the library, some with escape chunks and some raw (their values with no common exponent), then
/// saved into images by the library's kernel and by the engine's (every byte and every count, a block outside the pool among them); the images loaded into
/// two fresh pools, one by each, and read back by the library's unpack (every bf16 the page's own, the pools' counters and the rings' names the same, a void
/// image among them); the loaded pages released, one pool by each, some under another layer's tag (the pages' bytes and the counters the same); and
/// arguments the library refuses, left to it. (compared, differences)
#[cfg(feature = "dev")]
fn kv_pages_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::ffi::KvGeom;
    let mut seed = 0xD6E8_FEB8_6659_FD93u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    const A: i64 = 15;
    const RING: i64 = 64;
    const LAYER: i64 = 3;
    // (the status words the kernels count in: kvc's ST_POOL_USED, ST_RAW_USED, and the rings from ST_RING)
    const POOL_USED: usize = 4;
    const RAW_USED: usize = 8;
    const RINGS: usize = 16;
    let bytes = |b: &Buf, len: usize| -> Result<Vec<u8>> {
        let mut v = vec![0u8; len];
        b.read(0, &mut v)?;
        Ok(v)
    };
    let words = |b: &Buf, len: usize| -> Result<Vec<u32>> {
        let mut v = vec![0u32; len];
        b.read(0, &mut v)?;
        Ok(v)
    };
    for (h, d) in [(8usize, 128usize), (4, 256), (2, 512), (1, 128)] {
        let (tokens, blocks, raw_from) = (16 * 9 + 5usize, 10usize, 16 * 6usize);
        let hp = (h * d / 128) as i64;
        let page = kv_page_bytes(h as i64, d as i64, A)? as usize;
        let image = kv_image_bytes(h as i64, d as i64, A)? as usize;
        let (nchunks, nslabs) = (4096i64, 64i64);
        let nb = blocks + 1;
        let pools = || -> Result<[Buf; 4]> {
            Ok([
                Buf::zeroed(page * nb)?,
                Buf::zeroed(kv_escape_bytes(nchunks)? as usize)?,
                Buf::zeroed(kv_raw_bytes(nslabs, hp)? as usize)?,
                Buf::zeroed(4 * (16 + 2 * RING) as usize)?,
            ])
        };
        let [pool, escape, raw, status] = pools()?;
        let geom = KvGeom { heads: h as i64, dim: d as i64, arena: A, page_stride: page as i64, escape: escape.ptr, nchunks, raw: raw.ptr, nslabs };
        // values [tokens][h][d]: the first blocks' around an exponent a channel with 1% far from it (escape chunks), the last blocks' of any exponent (raw pages)
        let mut vals = || -> Vec<u16> {
            (0..tokens * h * d)
                .map(|i| {
                    let mu = 124 + (i % (h * d)) as u64 % 7;
                    let far = i / (h * d) >= raw_from || next() % 100 == 0;
                    let e = if far { 3 + next() % 240 } else { mu + next() % 3 - 1 };
                    (((next() & 1) << 15) | (e << 7) | (next() % 128)) as u16
                })
                .collect()
        };
        let (k, v) = (vals(), vals());
        let bases = |x: &[u16]| -> Vec<u8> {
            (0..h * d)
                .map(|c| {
                    let mut hist = [0u32; 128];
                    for t in 0..raw_from {
                        hist[((x[t * h * d + c] >> 8) & 0x7F) as usize] += 1;
                    }
                    (0..=120usize).max_by_key(|&s| hist[s..s + 8].iter().sum::<u32>()).unwrap_or(0) as u8
                })
                .collect()
        };
        let (kb, vb) = (Buf::new(h * d)?, Buf::new(h * d)?);
        kb.write(0, &bases(&k))?;
        vb.write(0, &bases(&v))?;
        let (kbuf, vbuf, sl) = (Buf::new(2 * k.len())?, Buf::new(2 * v.len())?, Buf::new(8 * tokens)?);
        kbuf.write(0, &k)?;
        vbuf.write(0, &v)?;
        sl.write(0, &(0..tokens as i64).collect::<Vec<i64>>())?;
        let stride = (h * d) as i64;
        // SAFETY: the pool and its tables, the tokens' rows and slots, live; one stream.
        unsafe {
            lib.library_kv_write(
                &geom,
                pool.ptr,
                kb.ptr,
                vb.ptr,
                LAYER,
                kbuf.ptr,
                stride,
                vbuf.ptr,
                stride,
                sl.ptr,
                tokens as i64,
                status.ptr,
                0,
                0,
                RING,
                dev.stream,
            )?
        };
        synced(dev, || format!("the library's KV write, {h} x {d}"))?;
        let st = words(&status, 16)?;
        n += 1;
        if st[POOL_USED] == 0 || st[RAW_USED] == 0 {
            bad.push(format!("{h} x {d}: the test's pages hold {} escape chunks and {} raw slabs: both kinds are wanted", st[POOL_USED], st[RAW_USED]));
        }
        // the pages into images, and two that are no block of the pool (their images void)
        let ni = blocks + 2;
        let list: Vec<i32> = (0..blocks as i32).chain([nb as i32 + 3, -1]).collect();
        let pages = Buf::new(4 * ni)?;
        pages.write(0, &list)?;
        let (ia, ib, ma, mb) = (Buf::zeroed(image * ni)?, Buf::zeroed(image * ni)?, Buf::zeroed(4 * ni)?, Buf::zeroed(4 * ni)?);
        // SAFETY: the pool and its tables, the list of `ni` pages, images and counts of `ni` each; one stream.
        let took = unsafe {
            lib.library_kv_save(&geom, pool.ptr, nb as i64, pages.ptr, ni as i64, LAYER, ia.ptr, ma.ptr, dev.stream)?;
            synced(dev, || format!("the library's KV save, {h} x {d}"))?;
            let t = kv_save(&geom, pool.ptr, nb as i64, pages.ptr, ni as i64, LAYER, (ib.ptr, mb.ptr), dev.stream)?;
            synced(dev, || format!("the engine's KV save, {h} x {d}"))?;
            t
        };
        n += 1;
        if !took {
            bad.push(format!("{h} x {d}: the engine's save did not take the call"));
        } else {
            let diff = bytes(&ia, image * ni)?.iter().zip(&bytes(&ib, image * ni)?).filter(|(x, y)| x != y).count();
            let (wa, wb) = (words(&ma, ni)?, words(&mb, ni)?);
            if diff > 0 || wa != wb {
                bad.push(format!("{h} x {d}: save: {diff} bytes of the images differ; bytes moved {wb:?} against {wa:?}"));
            }
        }
        // the library's images into fresh pools, the blocks in the other order, a void image into a block of its own and one into no block
        let dst: Vec<i32> = (0..blocks as i32).rev().chain([blocks as i32, -1]).collect();
        let db = Buf::new(4 * ni)?;
        db.write(0, &dst)?;
        let ([p1, e1, r1, s1], [p2, e2, r2, s2]) = (pools()?, pools()?);
        let (g1, g2) = (KvGeom { escape: e1.ptr, raw: r1.ptr, ..geom }, KvGeom { escape: e2.ptr, raw: r2.ptr, ..geom });
        let cells = blocks * 16 * h * d;
        let unpacked = |g: &KvGeom, pool: &Buf, list: &Buf, what: &str| -> Result<Vec<u16>> {
            let (uk, uv) = (Buf::zeroed(2 * cells)?, Buf::zeroed(2 * cells)?);
            // SAFETY: the pool and its tables, a list of `blocks` pages, outputs of `blocks` pages each; one stream.
            unsafe { lib.library_kv_unpack(g, pool.ptr, kb.ptr, vb.ptr, list.ptr, blocks as i64, uk.ptr, uv.ptr, dev.stream)? };
            synced(dev, || format!("the library's KV unpack of {what}, {h} x {d}"))?;
            let mut out = vec![0u16; 2 * cells];
            uk.read(0, &mut out[..cells])?;
            uv.read(0, &mut out[cells..])?;
            Ok(out)
        };
        // SAFETY: the images, the destinations' list, the fresh pools and their tables; one stream.
        let took = unsafe {
            lib.library_kv_load(&g1, ia.ptr, db.ptr, ni as i64, p1.ptr, nb as i64, LAYER, s1.ptr, RING, dev.stream)?;
            synced(dev, || format!("the library's KV load, {h} x {d}"))?;
            let t = kv_load(&g2, (ia.ptr, db.ptr, ni as i64), p2.ptr, nb as i64, LAYER, (s2.ptr, RING), dev.stream)?;
            synced(dev, || format!("the engine's KV load, {h} x {d}"))?;
            t
        };
        n += 2;
        if !took {
            bad.push(format!("{h} x {d}: the engine's load did not take the call"));
        } else {
            // (image j is page j, now in block dst[j]: read in that order, the pages as they were)
            let was = unpacked(&geom, &pool, &pages, "the pages saved")?;
            let (u1, u2) = (unpacked(&g1, &p1, &db, "the library's load")?, unpacked(&g2, &p2, &db, "the engine's load")?);
            let (d1, d2) = (was.iter().zip(&u1).filter(|(x, y)| x != y).count(), was.iter().zip(&u2).filter(|(x, y)| x != y).count());
            if d1 + d2 > 0 {
                bad.push(format!("{h} x {d}: pages loaded and read back: {d2} bf16 differ from the pages saved (the library's load: {d1})"));
            }
            let (mut w1, mut w2) = (words(&s1, 16 + 2 * RING as usize)?, words(&s2, 16 + 2 * RING as usize)?);
            for w in [&mut w1, &mut w2] {
                // (a ring's names in any order: the pages are loaded at once)
                w[RINGS..RINGS + RING as usize].sort_unstable();
                w[RINGS + RING as usize..].sort_unstable();
            }
            if w1 != w2 {
                bad.push(format!("{h} x {d}: load: the pools' counters {:?} against the library's {:?}", &w2[..16], &w1[..16]));
            }
        }
        // the loaded pages released: three under another layer's tag (theirs is not the pools' name for them: counted, not given back), then all, and two blocks outside
        let (other, all): (Vec<i32>, Vec<i32>) = (vec![0, 5, 9], (0..nb as i32).chain([nb as i32 + 5, -1]).collect());
        let (ob, ab) = (Buf::new(4 * other.len())?, Buf::new(4 * all.len())?);
        ob.write(0, &other)?;
        ab.write(0, &all)?;
        // SAFETY: the pools and their tables, the lists of blocks; one stream.
        let took = unsafe {
            lib.library_kv_release(&g1, p1.ptr, nb as i64, ob.ptr, other.len() as i64, LAYER + 1, s1.ptr, dev.stream)?;
            lib.library_kv_release(&g1, p1.ptr, nb as i64, ab.ptr, all.len() as i64, LAYER, s1.ptr, dev.stream)?;
            synced(dev, || format!("the library's KV release, {h} x {d}"))?;
            let t = kv_release(&g2, p2.ptr, nb as i64, ob.ptr, other.len() as i64, LAYER + 1, s2.ptr, dev.stream)?
                && kv_release(&g2, p2.ptr, nb as i64, ab.ptr, all.len() as i64, LAYER, s2.ptr, dev.stream)?;
            synced(dev, || format!("the engine's KV release, {h} x {d}"))?;
            t
        };
        n += 1;
        if !took {
            bad.push(format!("{h} x {d}: the engine's release did not take the call"));
        } else {
            let diff = bytes(&p1, page * nb)?.iter().zip(&bytes(&p2, page * nb)?).filter(|(x, y)| x != y).count();
            let (w1, w2) = (words(&s1, 16)?, words(&s2, 16)?);
            if diff > 0 || w1 != w2 {
                bad.push(format!("{h} x {d}: release: {diff} bytes of the pages differ; the pools' counters {w2:?} against the library's {w1:?}"));
            }
        }
        // what the library refuses is left to it (its own words for it), and a call of no pages launches nothing
        // SAFETY: refused before any launch, or of no pages.
        unsafe {
            let cases: [(&str, bool, bool); 9] = [
                (
                    "release, layer 255",
                    kv_release(&g2, p2.ptr, nb as i64, ab.ptr, 1, 255, s2.ptr, dev.stream)?,
                    lib.library_kv_release(&g1, p1.ptr, nb as i64, ab.ptr, 1, 255, s1.ptr, dev.stream).is_ok(),
                ),
                (
                    "release, no status",
                    kv_release(&g2, p2.ptr, nb as i64, ab.ptr, 1, LAYER, 0, dev.stream)?,
                    lib.library_kv_release(&g1, p1.ptr, nb as i64, ab.ptr, 1, LAYER, 0, dev.stream).is_ok(),
                ),
                (
                    "release, no blocks",
                    kv_release(&g2, p2.ptr, nb as i64, ab.ptr, 0, LAYER, s2.ptr, dev.stream)?,
                    lib.library_kv_release(&g1, p1.ptr, nb as i64, ab.ptr, 0, LAYER, s1.ptr, dev.stream).is_ok(),
                ),
                (
                    "save, images not on a 16-byte line",
                    kv_save(&geom, pool.ptr, nb as i64, pages.ptr, 1, LAYER, (ib.ptr + 8, mb.ptr), dev.stream)?,
                    lib.library_kv_save(&geom, pool.ptr, nb as i64, pages.ptr, 1, LAYER, ia.ptr + 8, ma.ptr, dev.stream).is_ok(),
                ),
                (
                    "save, a count below zero",
                    kv_save(&geom, pool.ptr, nb as i64, pages.ptr, -1, LAYER, (ib.ptr, mb.ptr), dev.stream)?,
                    lib.library_kv_save(&geom, pool.ptr, nb as i64, pages.ptr, -1, LAYER, ia.ptr, ma.ptr, dev.stream).is_ok(),
                ),
                (
                    "save, no pages",
                    kv_save(&geom, pool.ptr, nb as i64, pages.ptr, 0, LAYER, (ib.ptr, mb.ptr), dev.stream)?,
                    lib.library_kv_save(&geom, pool.ptr, nb as i64, pages.ptr, 0, LAYER, ia.ptr, ma.ptr, dev.stream).is_ok(),
                ),
                (
                    "load, a ring of no places",
                    kv_load(&g2, (ia.ptr, db.ptr, 1), p2.ptr, nb as i64, LAYER, (s2.ptr, 0), dev.stream)?,
                    lib.library_kv_load(&g1, ia.ptr, db.ptr, 1, p1.ptr, nb as i64, LAYER, s1.ptr, 0, dev.stream).is_ok(),
                ),
                (
                    "load, a pool of pages too small",
                    kv_load(&KvGeom { page_stride: page as i64 - 16, ..g2 }, (ia.ptr, db.ptr, 1), p2.ptr, nb as i64, LAYER, (s2.ptr, RING), dev.stream)?,
                    lib.library_kv_load(&KvGeom { page_stride: page as i64 - 16, ..g1 }, ia.ptr, db.ptr, 1, p1.ptr, nb as i64, LAYER, s1.ptr, RING, dev.stream)
                        .is_ok(),
                ),
                (
                    "load, no images",
                    kv_load(&g2, (ia.ptr, db.ptr, 0), p2.ptr, nb as i64, LAYER, (s2.ptr, RING), dev.stream)?,
                    lib.library_kv_load(&g1, ia.ptr, db.ptr, 0, p1.ptr, nb as i64, LAYER, s1.ptr, RING, dev.stream).is_ok(),
                ),
            ];
            for (what, ours, theirs) in cases {
                n += 1;
                if ours != theirs {
                    bad.push(format!("{h} x {d}: {what}: the engine took it: {ours}, the library: {theirs}"));
                }
            }
        }
        synced(dev, || format!("the refused KV calls, {h} x {d}"))?;
    }
    Ok((n, bad))
}

/// `foldcheck`'s choice of layout H's packs (`GpuOps::f8h_plain`: the engine holds it and tells the library before each FP8 call of the library's own):
/// plain, then coded, the FP8 format's size, pack and unpack and its products under each by both, as `f8_check` and `f8_product_check` compare them
/// (the GPU's own choice is theirs, run before). A choice that reached one side alone would give packs of two kinds. (compared, differences)
#[cfg(feature = "dev")]
fn f8h_plain_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::gpu_ops::GpuOps;
    let runs: [fn(&crate::dev::Dev, &crate::ffi::Lib) -> Result<(usize, Vec<String>)>; 2] = [f8_check, f8_product_check];
    let (mut n, mut bad) = (0, Vec::new());
    for plain in [true, false] {
        for run in runs {
            lib.f8h_plain(Some(plain))?;
            let r = run(dev, lib);
            // (the GPU's own again, whatever the check said)
            lib.f8h_plain(None)?;
            let (m, b) = r?;
            n += m;
            bad.extend(b.into_iter().map(|x| format!("packs {}: {x}", if plain { "plain" } else { "coded" })));
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s grouped experts: 8 experts of 128 x 1024 in each layout the products take, a plan of random choices (2 a token) for 1 to 300 tokens, the
/// products with no activation, SiLU and GELU, gathered and not, and weighted sums: by the library's kernels and by the engine's (the step products,
/// which every call takes), every bf16 compared; and the expert cache's places (moe_placed), the tiered stack cut per expert as the store cuts it. A product the engine's kernels do not
/// take is the library's and is not compared: the line printed says how many were. (compared, differences)
#[cfg(feature = "dev")]
fn moe_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::weights::upload_packed;
    let mut seed = 0xA076_1D64_78BD_642Fu64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (e, o, kk) = (8i64, 128i64, 1024usize);
    let (mut n, mut bad, mut folded) = (0, Vec::new(), 0);
    let x: Vec<u16> = (0..300 * 2 * kk).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits() >> 16) as u16).collect();
    let xb = Buf::new(2 * x.len())?;
    xb.write(0, &x)?;
    for (name, p) in test_packs((e * o) as usize, kk, &mut next) {
        let Some(p) = p else { continue };
        if matches!(name, "compact" | "int3") {
            continue;
        }
        let pb = upload_packed(p)?;
        // (1 to 300 tokens, two choices a token: the step products at every count)
        for t in [1i64, 4, 16, 17, 32, 33, 64, 200, 300] {
            let k = 2i64;
            let ids: Vec<i64> = (0..t * k).map(|_| (next() % e as u64) as i64).collect();
            let wts: Vec<f32> = (0..t * k).map(|_| (next() % 1000) as f32 / 1000.0).collect();
            let (idb, wb, plan) = (Buf::new(8 * ids.len())?, Buf::new(4 * wts.len())?, Buf::new(4 * (2 + 2 * e + t * k) as usize)?);
            idb.write(0, &ids)?;
            wb.write(0, &wts)?;
            // SAFETY: the ids and the plan's room; one stream.
            unsafe { lib.library_moe_way(idb.ptr, t * k, e, plan.ptr, dev.stream)? };
            for (act, gather, weighted) in [(0i64, true, false), (0, false, false), (0, true, true), (1, true, false), (2, false, false)] {
                let twelve = pb.pack.is_twelve();
                let ws_bytes = lib.library_moe_workspace(twelve, e, o, kk as i64, t, k, act, weighted)?.max(16);
                let what = format!("{name}, {t} tokens, act {act}, gather {gather}, weighted {weighted}");
                let rows_out = if weighted { t } else { t * k };
                let width = if act != 0 { o / 2 } else { o };
                let len = (rows_out * width) as usize;
                let units = (if act != 0 { o / 128 } else { o / 64 }) * e.min(t * k);
                let (ws, da, db, ya, yb) = (
                    Buf::zeroed(ws_bytes)?,
                    Buf::zeroed(4 * units as usize + 64)?,
                    Buf::zeroed(4 * units as usize + 64)?,
                    Buf::new(2 * len)?,
                    Buf::new(2 * len)?,
                );
                ya.fill_async(0xA5, dev.stream)?;
                yb.fill_async(0x5A, dev.stream)?;
                let (wp, ip) = if weighted { (wb.ptr, idb.ptr) } else { (0, 0) };
                // SAFETY: the stack, X [300 2, K], the plan, the weights and ids, a workspace of the library's size, zeroed counters each, Y each; one stream.
                let (ra, rb) = unsafe {
                    let ra = lib.library_moe(&pb.pack, e, xb.ptr, t, k, gather, plan.ptr, act, wp, ip, ya.ptr, ws.ptr, ws_bytes, da.ptr, dev.stream, (0, 0));
                    synced(dev, || format!("the library's experts, {what}"))?;
                    (ra, moe(&pb.pack, None, e, (xb.ptr, t, k, gather), (plan.ptr, act, wp, ip), yb.ptr, (ws.ptr, ws_bytes, db.ptr), dev.stream, (0, 0)))
                };
                synced(dev, || format!("the engine's experts, {what}"))?;
                n += 1;
                match (&ra, &rb) {
                    (Err(x), _) | (_, Err(x)) => {
                        bad.push(format!("{what}: {x}"));
                        continue;
                    }
                    (_, Ok(false)) => continue,
                    _ => folded += 1,
                }
                let (mut va, mut vb) = (vec![0u16; len], vec![0u16; len]);
                ya.read(0, &mut va)?;
                yb.read(0, &mut vb)?;
                let differ = va.iter().zip(&vb).filter(|(p, q)| p != q).count();
                if differ > 0 && bad.len() < 12 {
                    bad.push(format!("{what}: {differ} of {len} bf16 differ"));
                }
            }
        }
    }
    // the expert cache's places: the tiered stack cut per expert (tiering::TieredPlaces: each place its blocks and entries), glyd_gpu_mma_moe_placed
    let w: Vec<u16> =
        (0..(e * o) as usize * kk).map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1).to_bits().wrapping_shr(16) as u16).collect();
    let places = crate::tiering::TieredPlaces::of(glyd_gpu::pack::pack_tiered(&w, (e * o) as usize, kk), e as usize)?;
    let pb = upload_packed(crate::weights::Packed {
        data: places.data.clone(),
        b1: places.blocks.clone(),
        b2: places.entries.clone(),
        words: Words::Tiered { blocks: 0, block_base: 0, tiers: places.tiers },
        rows: (e * o) as usize,
        cols: kk,
        from: Default::default(),
    })?;
    for t in [1i64, 4, 17, 33, 64, 300] {
        let k = 2i64;
        let ids: Vec<i64> = (0..t * k).map(|_| (next() % e as u64) as i64).collect();
        let (idb, plan) = (Buf::new(8 * ids.len())?, Buf::new(4 * (2 + 2 * e + t * k) as usize)?);
        idb.write(0, &ids)?;
        // SAFETY: the ids and the plan's room; one stream.
        unsafe { lib.library_moe_way(idb.ptr, t * k, e, plan.ptr, dev.stream)? };
        for act in [0i64, 1] {
            let ws_bytes = lib.library_moe_workspace(false, e, o, kk as i64, t, k, act, false)?.max(16);
            let len = (t * k * if act != 0 { o / 2 } else { o }) as usize;
            let units = (if act != 0 { o / 128 } else { o / 64 }) * e.min(t * k);
            let (ws, da, db, ya, yb) =
                (Buf::zeroed(ws_bytes)?, Buf::zeroed(4 * units as usize + 64)?, Buf::zeroed(4 * units as usize + 64)?, Buf::new(2 * len)?, Buf::new(2 * len)?);
            ya.fill_async(0xA5, dev.stream)?;
            yb.fill_async(0x5A, dev.stream)?;
            let stride = places.stride as u64;
            // SAFETY: the places, X, the plan, a workspace of the library's size, zeroed counters each, Y each; one stream.
            let (ra, rb) = unsafe {
                let ra =
                    lib.library_moe_placed(&pb.pack, stride, e, xb.ptr, t, k, true, plan.ptr, act, 0, 0, ya.ptr, ws.ptr, ws_bytes, da.ptr, dev.stream, (0, 0));
                synced(dev, || format!("the library's expert cache's places, {t} tokens, act {act}"))?;
                (ra, moe(&pb.pack, Some(stride as i64), e, (xb.ptr, t, k, true), (plan.ptr, act, 0, 0), yb.ptr, (ws.ptr, ws_bytes, db.ptr), dev.stream, (0, 0)))
            };
            synced(dev, || format!("the engine's expert cache's places, {t} tokens, act {act}"))?;
            n += 1;
            let what = format!("the expert cache's places, {t} tokens, act {act}");
            match (&ra, &rb) {
                (Err(x), _) | (_, Err(x)) => {
                    bad.push(format!("{what}: {x}"));
                    continue;
                }
                (_, Ok(false)) => continue,
                _ => folded += 1,
            }
            let (mut va, mut vb) = (vec![0u16; len], vec![0u16; len]);
            ya.read(0, &mut va)?;
            yb.read(0, &mut vb)?;
            let differ = va.iter().zip(&vb).filter(|(p, q)| p != q).count();
            if differ > 0 {
                bad.push(format!("{what}: {differ} of {len} bf16 differ"));
            }
        }
    }
    println!("  (the experts: {folded} products by the engine's kernels, the rest the library's on this GPU)");
    Ok((n, bad))
}

/// `foldcheck`'s lossless FP8 format, both layouts: random e4m3 bytes (every byte a value) of three shapes packed by the library's kernels and by the engine's (the
/// size's words, the heads, the cores and var compared byte for byte), and unpacked by both (the bytes back, and the same). Every buffer is filled first, the
/// library's with one byte and the engine's with another, so a byte that a pack or an unpack leaves unwritten makes the two differ. (compared, differences)
#[cfg(feature = "dev")]
fn f8_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let mut seed = 0xBF58_476D_1CE4_E5B9u64;
    let (mut n, mut bad) = (0, Vec::new());
    for (o, k) in [(64i64, 128i64), (200, 300), (512, 1024)] {
        let bytes: Vec<u8> = (0..o * k)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // (mostly small exponents, as weights have, and every byte now and then)
                if seed % 16 == 0 {
                    (seed >> 8) as u8
                } else {
                    (((seed >> 8) as u8) & 0x87) | 0x30
                }
            })
            .collect();
        let wb = Buf::new(bytes.len())?;
        wb.write(0, &bytes)?;
        let patches = f8_patches(o, k).unwrap_or(0);
        n += 1;
        if lib.library_f8_size_workspace(o, k)? != f8_size_workspace(o, k)? {
            bad.push(format!("{o} x {k}: the size's workspace differs"));
        }
        for h in [false, true] {
            let name = format!("{o} x {k}{}", if h { ", layout H" } else { "" });
            let filled = |len: usize, v: u8| -> Result<Buf> {
                let b = Buf::new(len)?;
                b.fill_async(v, dev.stream)?;
                Ok(b)
            };
            let (ha, hb, ws) = (filled((patches * 32) as usize, 0xA5)?, filled((patches * 32) as usize, 0x5A)?, Buf::zeroed(16)?);
            // SAFETY: W [o, k] bytes, heads of 8 words a patch, a workspace of 16 bytes; the stream is waited for by the size.
            let (va, vb) = unsafe {
                (lib.library_f8_size(h, wb.ptr, k, o, k, ha.ptr, ws.ptr, 16, dev.stream)?, f8_size(h, wb.ptr, k, o, k, hb.ptr, (ws.ptr, 16), dev.stream)?)
            };
            n += 1;
            let Some(vb) = vb else {
                bad.push(format!("{name}: the engine's size did not take it"));
                continue;
            };
            if va != vb {
                bad.push(format!("{name}: var words {va} (library) against {vb}"));
                continue;
            }
            let core_bytes = (patches * if h { 7168 } else { 6144 }) as usize;
            let (ca, cb, xa, xb) = (filled(core_bytes, 0xA5)?, filled(core_bytes, 0x5A)?, filled(va as usize * 4, 0xA5)?, filled(va as usize * 4, 0x5A)?);
            let (oa, ob) = (filled(bytes.len(), 0xA5)?, filled(bytes.len(), 0x5A)?);
            // SAFETY: the heads, cores of 6,144 (layout H 7,168) bytes a patch, var of the size's words, outputs [o, k]; one stream.
            let r = unsafe {
                lib.library_f8_pack(h, wb.ptr, k, o, k, ha.ptr, ca.ptr, xa.ptr, va, dev.stream)?;
                synced(dev, || format!("the library's FP8 pack, {name}"))?;
                let p = f8_pack(h, wb.ptr, k, o, k, hb.ptr, (cb.ptr, xb.ptr, vb), dev.stream)?;
                synced(dev, || format!("the engine's FP8 pack, {name}"))?;
                lib.library_f8_unpack(h, ca.ptr, ha.ptr, xa.ptr, o, k, oa.ptr, k, dev.stream)?;
                synced(dev, || format!("the library's FP8 unpack, {name}"))?;
                let u = f8_unpack(h, (cb.ptr, hb.ptr, xb.ptr), o, k, (ob.ptr, k), dev.stream)?;
                synced(dev, || format!("the engine's FP8 unpack, {name}"))?;
                (p, u)
            };
            n += 1;
            if r != (true, true) {
                bad.push(format!("{name}: the engine's pack or unpack did not take it ({r:?})"));
                continue;
            }
            let read = |b: &Buf, len: usize| -> Result<Vec<u8>> {
                let mut v = vec![0u8; len];
                b.read(0, &mut v)?;
                Ok(v)
            };
            // (each part's bytes apart: how many, and the first's place, a patch's byte where the part is `per` bytes a patch)
            let apart = |part: &str, a: &Buf, b: &Buf, len: usize, per: Option<usize>| -> Result<Option<String>> {
                let (x, y) = (read(a, len)?, read(b, len)?);
                let n = x.iter().zip(&y).filter(|(p, q)| p != q).count();
                let at = |i: usize| per.map_or(format!("byte {i}"), |c| format!("patch {} byte {}", i / c, i % c));
                Ok(x.iter().zip(&y).position(|(p, q)| p != q).map(|i| format!("{part}: {n} bytes apart, the first at {}", at(i))))
            };
            let parts: Vec<String> = [
                apart("heads", &ha, &hb, (patches * 32) as usize, Some(32))?,
                apart("cores", &ca, &cb, core_bytes, Some(if h { 7168 } else { 6144 }))?,
                apart("var", &xa, &xb, va as usize * 4, None)?,
            ]
            .into_iter()
            .flatten()
            .collect();
            let (ua, ub) = (read(&oa, bytes.len())?, read(&ob, bytes.len())?);
            if !parts.is_empty() || ua != ub || ua != bytes {
                bad.push(format!(
                    "{name}: the packs {}, the unpacks the same {}, the library's unpack the bytes {}",
                    if parts.is_empty() { "the same".to_string() } else { parts.join("; ") },
                    ua == ub,
                    ua == bytes
                ));
            }
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s FP8 products: random e4m3 weights packed by the library (both layouts), each kind of scales (layout H: block), 1 to 64 tokens on each side
/// of the tiles' sizes (layout H's one token its own kernel), and the experts' product over a plan of 2 choices a token, gathered and not: by the library's
/// kernels and by the engine's, the workspaces' sizes and every bf16 compared. (compared, differences)
#[cfg(feature = "dev")]
fn f8_product_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    let bf = |v: f32| (v.to_bits() >> 16) as u16;
    // W [o, k] packed by the library in layout `h`: (core, heads, var), in buffers made as `F8Mat::pack` makes them (written by the size and the pack alone,
    // so that a product reading a byte they did not write is one the memory checker's initcheck names)
    let pack = |o: i64, k: i64, h: bool| -> Result<(Buf, Buf, Buf)> {
        let mut r = 0xD1B5_4A32_D192_ED03u64 ^ (o * 65_537 + k) as u64;
        let w: Vec<u8> = (0..o * k)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                (((r >> 8) as u8) & 0x87) | 0x30
            })
            .collect();
        let wb = Buf::new(w.len())?;
        wb.write(0, &w)?;
        let patches = f8_patches(o, k).unwrap_or(0) as usize;
        let (heads, ws) = (Buf::new(patches * 32)?, Buf::zeroed(16)?);
        // SAFETY: W [o, k], heads of 8 words a patch, the size's workspace, the core and var of its sizes; one stream (the size waits for it).
        unsafe {
            let words = lib.library_f8_size(h, wb.ptr, k, o, k, heads.ptr, ws.ptr, 16, dev.stream)?;
            let (core, var) = (Buf::new(patches * if h { 7168 } else { 6144 })?, Buf::new(words as usize * 4)?);
            lib.library_f8_pack(h, wb.ptr, k, o, k, heads.ptr, core.ptr, var.ptr, words, dev.stream)?;
            synced(dev, || format!("the library's FP8 pack of {o} x {k}"))?;
            Ok((core, heads, var))
        }
    };
    let xs: Vec<u16> = (0..64 * 4096).map(|i| bf(((i * 7919 % 2001) as f32 - 1000.0) / 4000.0)).collect();
    let xb = Buf::new(2 * xs.len())?;
    xb.write(0, &xs)?;
    for (o, k) in [(128i64, 256i64), (320, 1000), (512, 4096)] {
        for h in [false, true] {
            let (core, heads, var) = pack(o, k, h)?;
            let (k128, k32) = ((k + 127) / 128, (k + 31) / 32);
            for kind in if h { 0..1 } else { 0..5 } {
                // the scales: fp32 a 128 x 128 block, one fp32, e8m0 a 1 x 32 and a 32 x 32 block, fp32 a row
                let (rows, lds, f32s) = match kind {
                    0 => ((o + 127) / 128, k128, true),
                    1 => (1, 1, true),
                    2 => (o, k32, false),
                    3 => ((o + 31) / 32, k32, false),
                    _ => (o, 1, true),
                };
                let sb = Buf::new((rows * lds * 4) as usize)?;
                if f32s {
                    sb.write(0, &(0..rows * lds).map(|i| 0.5 + (i % 5) as f32 / 8.0).collect::<Vec<f32>>())?;
                } else {
                    sb.write(0, &(0..rows * lds).map(|i| 124 + (i % 6) as u8).collect::<Vec<u8>>())?;
                }
                // (a row's bits whatever shares its call: row 0's at every count against its own at one token, the library's and the engine's)
                let mut alone: Option<Vec<u16>> = None;
                for m in [1i64, 2, 8, 9, 16, 17, 33, 64] {
                    let what = format!("{o} x {k}{}, kind {kind}, {m} tokens", if h { ", layout H" } else { "" });
                    let ws_bytes = lib.library_f8_linear_workspace(o, k, m)?;
                    n += 1;
                    match f8_linear_workspace(o, k, m)? {
                        Some(b) if b != ws_bytes => bad.push(format!("{what}: workspace {ws_bytes} (library) against {b}")),
                        _ => {}
                    }
                    let ws = Buf::zeroed(ws_bytes.max(16))?;
                    let (da, db) = (Buf::zeroed((4 * (o / 128 + 1) + 64) as usize)?, Buf::zeroed((4 * (o / 128 + 1) + 64) as usize)?);
                    let (ya, yb) = (Buf::new((2 * m * o) as usize)?, Buf::new((2 * m * o) as usize)?);
                    ya.fill_async(0xA5, dev.stream)?;
                    yb.fill_async(0x5A, dev.stream)?;
                    let w = (core.ptr, heads.ptr, var.ptr);
                    // SAFETY: the pack, its scales, X [64, 4096] (rows k apart: within it), Y [m, o] each, the library's workspace, zeroed counters each; one stream.
                    let rb = unsafe {
                        lib.library_f8_linear(h, w.0, w.1, w.2, o, k, kind, sb.ptr, lds, xb.ptr, m, ya.ptr, ws.ptr, ws_bytes, da.ptr, dev.stream)?;
                        synced(dev, || format!("the library's FP8 product, {what}"))?;
                        let r = f8_linear(h, w, (o, k, kind, sb.ptr, lds), (xb.ptr, m, (yb.ptr, false)), (ws.ptr, ws_bytes, db.ptr), dev.stream)?;
                        synced(dev, || format!("the engine's FP8 product, {what}"))?;
                        r
                    };
                    n += 1;
                    if !rb {
                        bad.push(format!("{what}: the engine's kernel did not take it"));
                        continue;
                    }
                    let (mut va, mut vb) = (vec![0u16; (m * o) as usize], vec![0u16; (m * o) as usize]);
                    ya.read(0, &mut va)?;
                    yb.read(0, &mut vb)?;
                    let differ = va.iter().zip(&vb).filter(|(p, q)| p != q).count();
                    if differ > 0 {
                        bad.push(format!("{what}: {differ} of {} bf16 differ", va.len()));
                    }
                    let first = alone.get_or_insert_with(|| va[..o as usize].to_vec());
                    n += 1;
                    for (who, v) in [("library", &va), ("engine", &vb)] {
                        let apart = v[..o as usize].iter().zip(first.iter()).filter(|(p, q)| p != q).count();
                        if apart > 0 {
                            bad.push(format!("{what}: the {who}'s row 0 has {apart} of {o} bf16 other than its own at one token"));
                        }
                    }
                }
            }
        }
    }
    // the experts' product: 4 experts of [128, 256] as one [512, 256], block scales [4][1][2], 2 choices a token (at 64 tokens this draw gives an expert
    // 38 and 36 pairs: the kernels of 8 tiles a warp, fold_f8_moe_8 and fold_f8_hmoe_8)
    let (e, o, k) = (4i64, 128i64, 256i64);
    let sb = Buf::new((e * 2 * 4) as usize)?;
    sb.write(0, &(0..e * 2).map(|i| 0.25 + i as f32 / 16.0).collect::<Vec<f32>>())?;
    for h in [false, true] {
        let (core, heads, var) = pack(e * o, k, h)?;
        for t in [1i64, 3, 17, 40, 64] {
            let ids: Vec<i64> = (0..t)
                .flat_map(|_| {
                    let a = (next() % e as u64) as i64;
                    [a, (a + 1 + (next() % (e as u64 - 1)) as i64) % e]
                })
                .collect();
            let most = (0..e).map(|x| ids.iter().filter(|&&i| i == x).count() as i64).max().unwrap_or(1).max(1);
            let (idb, plan) = (Buf::new(8 * ids.len())?, Buf::new(4 * (2 + 2 * e + 2 * t) as usize)?);
            idb.write(0, &ids)?;
            // SAFETY: the ids and the plan's room; one stream.
            unsafe { lib.library_moe_way(idb.ptr, 2 * t, e, plan.ptr, dev.stream)? };
            for gather in [true, false] {
                let what = format!("the experts' product{}, {t} tokens, gather {gather}", if h { ", layout H" } else { "" });
                let ws_bytes = lib.library_f8_moe_workspace(o, k, most, e)?;
                n += 1;
                match f8_moe_workspace(o, k, most, e)? {
                    Some(b) if b != ws_bytes => bad.push(format!("{what}: workspace {ws_bytes} (library) against {b}")),
                    _ => {}
                }
                let ws = Buf::zeroed(ws_bytes.max(16))?;
                let (da, db) = (Buf::zeroed((4 * e + 64) as usize)?, Buf::zeroed((4 * e + 64) as usize)?);
                let len = (2 * t * o) as usize;
                let (ya, yb) = (Buf::new(2 * len)?, Buf::new(2 * len)?);
                ya.fill_async(0xA5, dev.stream)?;
                yb.fill_async(0x5A, dev.stream)?;
                let f8 = (core.ptr, heads.ptr, var.ptr, e, o, k, sb.ptr);
                // SAFETY: the stack and its scales, X [64, 4096] (2t rows k apart: within it), the plan, Y [2t, o] each, the library's workspace, zeroed
                // counters each; one stream.
                let rb = unsafe {
                    lib.library_f8_moe(
                        h, f8.0, f8.1, f8.2, e, o, k, sb.ptr, xb.ptr, plan.ptr, 2, gather, most, e, ya.ptr, ws.ptr, ws_bytes, da.ptr, dev.stream,
                    )?;
                    synced(dev, || format!("the library's {what}"))?;
                    let r = f8_moe(h, f8, (xb.ptr, plan.ptr, 2, gather), (most, e, yb.ptr), (ws.ptr, ws_bytes, db.ptr), dev.stream)?;
                    synced(dev, || format!("the engine's {what}"))?;
                    r
                };
                n += 1;
                if !rb {
                    bad.push(format!("{what}: the engine's kernel did not take it"));
                    continue;
                }
                let (mut va, mut vb) = (vec![0u16; len], vec![0u16; len]);
                ya.read(0, &mut va)?;
                yb.read(0, &mut vb)?;
                let differ = va.iter().zip(&vb).filter(|(p, q)| p != q).count();
                if differ > 0 {
                    bad.push(format!("{what}: {differ} of {len} bf16 differ"));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s unpacking: random weights of each layout packed by glyd-gpu's packers, unpacked by the library's kernel and by the engine's, whole and
/// rows 64-127, every bf16 compared; 37 rows by id (some ids outside the matrix: rows of zeros) by both, every bf16 compared; a pack of a layout number
/// neither knows refused by both. (compared, differences)
#[cfg(feature = "dev")]
fn unpack_check(dev: &crate::dev::Dev, lib: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    use crate::weights::upload_packed;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    for (rows, cols) in [(256usize, 1024usize), (128, 4096)] {
        let packs = test_packs(rows, cols, &mut next);
        for (name, p) in packs {
            let Some(p) = p else {
                bad.push(format!("{name} {rows} x {cols}: glyd-gpu's packer did not pack the random weights"));
                continue;
            };
            let pb = upload_packed(p)?;
            let (a, b) = (Buf::new(rows * cols * 2)?, Buf::new(rows * cols * 2)?);
            for (row0, nr) in [(0i64, rows as i64), (64, 64)] {
                a.fill_async(0xA5, dev.stream)?;
                b.fill_async(0x5A, dev.stream)?;
                // SAFETY: the pack's buffers and two of rows x cols bf16, live; the same stream.
                let ra = unsafe { lib.library_unpack(&pb.pack, row0, nr, a.ptr, dev.stream) };
                synced(dev, || format!("the library's unpack, {name} {rows} x {cols} rows {row0}+{nr}"))?;
                // SAFETY: as above.
                let rb = unsafe { unpacker(&pb.pack).and_then(|u| unpack(u, &pb.pack, row0, nr, b.ptr, dev.stream)) };
                synced(dev, || format!("the engine's unpack, {name} {rows} x {cols} rows {row0}+{nr}"))?;
                n += 1;
                if let (Err(x), _) | (_, Err(x)) = (&ra, &rb) {
                    bad.push(format!("{name} {rows} x {cols} rows {row0}+{nr}: {x}"));
                    continue;
                }
                let (mut va, mut vb) = (vec![0u16; nr as usize * cols], vec![0u16; nr as usize * cols]);
                a.read(0, &mut va)?;
                b.read(0, &mut vb)?;
                let differ = va.iter().zip(&vb).filter(|(x, y)| x != y).count();
                if differ > 0 {
                    bad.push(format!("{name} {rows} x {cols} rows {row0}+{nr}: {differ} of {} bf16 differ", va.len()));
                }
            }
            // rows by id (an embedding's lookup): ids in W's rows, some below and past them (rows of zeros), by both kernels; and no ids at all
            let ids: Vec<i64> = (0..37)
                .map(|i| match i % 9 {
                    7 => -1 - (next() % 3) as i64,
                    8 => rows as i64 + (next() % 5) as i64,
                    _ => (next() % rows as u64) as i64,
                })
                .collect();
            let idb = Buf::new(8 * ids.len())?;
            idb.write(0, &ids)?;
            a.fill_async(0xA5, dev.stream)?;
            b.fill_async(0x5A, dev.stream)?;
            // SAFETY: the pack's buffers, the ids and two outputs of ids x cols bf16 (the buffers hold rows x cols), live; the same stream.
            let ra = unsafe { lib.library_rows(&pb.pack, idb.ptr, ids.len() as i64, a.ptr, dev.stream) };
            synced(dev, || format!("the library's rows by id, {name} {rows} x {cols}"))?;
            // SAFETY: as above.
            let rb = unsafe { self::rows(&pb.pack, idb.ptr, ids.len() as i64, b.ptr, dev.stream) };
            synced(dev, || format!("the engine's rows by id, {name} {rows} x {cols}"))?;
            // SAFETY: no ids: nothing is launched.
            let none = unsafe { (lib.library_rows(&pb.pack, idb.ptr, 0, a.ptr, dev.stream).is_ok(), self::rows(&pb.pack, idb.ptr, 0, b.ptr, dev.stream)) };
            n += 2;
            if !matches!(none, (true, Ok(true))) {
                bad.push(format!("{name} {rows} x {cols}: rows by id, no ids: the library {}, the engine {:?}", none.0, none.1.map_err(|e| e.msg)));
            }
            match (ra, rb) {
                (Ok(()), Ok(true)) => {
                    let (mut va, mut vb) = (vec![0u16; ids.len() * cols], vec![0u16; ids.len() * cols]);
                    a.read(0, &mut va)?;
                    b.read(0, &mut vb)?;
                    let differ = va.iter().zip(&vb).filter(|(x, y)| x != y).count();
                    if differ > 0 {
                        bad.push(format!("{name} {rows} x {cols}: rows by id: {differ} of {} bf16 differ", va.len()));
                    }
                }
                (ra, rb) => bad.push(format!(
                    "{name} {rows} x {cols}: rows by id: the library {:?}, the engine took it: {:?}",
                    ra.map_err(|e| e.msg),
                    rb.map_err(|e| e.msg)
                )),
            }
            // a layout number neither knows: both refuse (the engine leaves the rows' call to the library, which refuses it)
            let mut odd = pb.pack;
            if let Words::Tiered { ref mut tiers, .. } = odd.words {
                tiers[0] = (99 << 24) | (tiers[0] & 0xFF_FFFF);
                n += 2;
                // SAFETY: refused before anything is launched.
                let (ra, rb) = unsafe { (lib.library_unpack(&odd, 0, 64, a.ptr, dev.stream), unpacker(&odd).map(|_| ())) };
                if ra.is_ok() || rb.is_ok() {
                    bad.push(format!("{name}: an unknown layout number: the library {}, the engine {}", ra.is_ok(), rb.is_ok()));
                }
                // SAFETY: as above.
                let (ra, rb) = unsafe { (lib.library_rows(&odd, idb.ptr, 1, a.ptr, dev.stream), self::rows(&odd, idb.ptr, 1, b.ptr, dev.stream)) };
                if ra.is_ok() || !matches!(rb, Ok(false)) {
                    bad.push(format!("{name}: rows by id of an unknown layout number: the library {}, the engine {:?}", ra.is_ok(), rb.map_err(|e| e.msg)));
                }
            }
        }
    }
    Ok((n, bad))
}

/// `foldcheck`'s lookup of a prompt's tokens (`Dyn::embed`): random weights of each layout, their rows read by id in one launch against the same matrix unpacked in blocks of 64 rows: one token many
/// times with the vocabulary's last among them, and every row once in a shuffled order. (rows compared, differences)
#[cfg(feature = "dev")]
fn lookup_check(dev: &crate::dev::Dev, _: &crate::ffi::Lib) -> Result<(usize, Vec<String>)> {
    use crate::dev::Buf;
    let mut seed = 0x1F83_D9AB_FB41_BD6Bu64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut n, mut bad) = (0, Vec::new());
    let (rows, cols) = (256usize, 1024usize);
    let mut every: Vec<i64> = (0..rows as i64).collect();
    (1..rows).rev().for_each(|i| every.swap(i, (next() % (i as u64 + 1)) as usize));
    let one: Vec<i64> = (0..rows).map(|i| if i % 10 == 3 { rows as i64 - 1 } else { 5 }).collect();
    for (name, p) in test_packs(rows, cols, &mut next) {
        let Some(p) = p else {
            bad.push(format!("{name}: glyd-gpu's packer did not pack the random weights"));
            continue;
        };
        let pb = crate::weights::upload_packed(p)?;
        let (blocks, got) = (Buf::new(rows * cols * 2)?, Buf::new(rows * cols * 2)?);
        for at in (0..rows).step_by(64) {
            // SAFETY: the pack's buffers and room for the matrix, live.
            unsafe { unpacker(&pb.pack).and_then(|u| unpack(u, &pb.pack, at as i64, 64, blocks.ptr + (at * cols * 2) as u64, dev.stream))? };
        }
        synced(dev, || format!("the blocks unpacked, {name}"))?;
        let mut whole = vec![0u16; rows * cols];
        blocks.read(0, &mut whole)?;
        for (kind, ids) in [("one token many times, and the last", &one), ("every token once", &every)] {
            let idb = Buf::new(8 * rows)?;
            idb.write(0, ids)?;
            got.fill_async(0x5A, dev.stream)?;
            // SAFETY: the pack's buffers, the ids and an output of as many rows, live; the same stream.
            let took = unsafe { self::rows(&pb.pack, idb.ptr, rows as i64, got.ptr, dev.stream) };
            synced(dev, || format!("a prompt's rows by id, {name}"))?;
            let mut v = vec![0u16; rows * cols];
            got.read(0, &mut v)?;
            let wrong = ids.iter().zip(v.chunks(cols)).filter(|(&id, row)| whole[id as usize * cols..(id as usize + 1) * cols] != **row).count();
            n += rows;
            if !matches!(took, Ok(true)) || wrong > 0 {
                bad.push(format!("{name}, {kind}: {wrong} of {rows} rows are not the unpacked matrix's"));
            }
        }
    }
    Ok((n, bad))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel launched with several sizes of shared memory by turns keeps the largest one's limit; another kernel has its own.
    #[test]
    fn a_smaller_size_leaves_a_kernels_limit() {
        let mut limits = std::collections::BTreeMap::new();
        let seen: Vec<u32> = [43_520, 60_672, 16_640, 43_520].into_iter().map(|b| raised(&mut limits, (0, "tile"), b)).collect();
        assert_eq!((seen, raised(&mut limits, (0, "other"), 512), raised(&mut limits, (1, "tile"), 512)), (vec![43_520, 60_672, 60_672, 60_672], 512, 512));
    }

    /// Exact replies' cut of a sum over the columns: of the whole matrix's shape and the GPU's model, so the parts of a row block are the same for every GPU's rows
    /// of a matrix sliced across several of one model; bounded (32 steps a block of the step product or more, the blocks the workspace holds), and never slower on
    /// one GPU than one part a unit.
    #[test]
    fn a_sum_is_cut_alike_in_every_row_block() {
        for (whole, cols) in [(1024, 1024), (4096, 4096), (12288, 4096), (32768, 4096), (248_320, 4096), (128, 64), (64, 16)] {
            let (rb, ks) = (whole / 64, cols / 16);
            for cap in [24, 80, 320, 1024] {
                let q = even_parts(rb, ks, cap, EVEN_STEP);
                assert!(q >= 1 && (q == 1 || (ks / q >= 32 && rb * q <= 1280)) && q <= even_most(rb, ks, EVEN_STEP), "{whole} x {cols} on {cap}: {q}");
                // (the kernel's block bounds, blockIdx * total / blocks, at a row block's parts: the same places in it for the whole matrix's row block and a slice's)
                let bounds = |rows: i64, r: i64| -> Vec<i64> { (0..=q).map(|j| (r * q + j) * (rows * ks) / (rows * q) - r * ks).collect() };
                for n in [1, 2, 4].into_iter().filter(|n| rb % n == 0) {
                    for r in [0, rb / n - 1] {
                        assert_eq!(bounds(rb / n, r), bounds(rb, r + rb - rb / n), "{whole} x {cols} over {n}");
                    }
                }
            }
        }
        // (a prompt's tile on a GPU of 80 SMs, a block an SM: a down projection fills it once, a wide gate's blocks each hold a sum whole, and a matrix of few rows is
        // cut as fine as the kernel takes; never more blocks than one launch's workspace holds)
        assert_eq!([(20, 128, 80), (64, 40, 80), (128, 40, 80), (4, 40, 1000)].map(|(u, st, cap)| tile_parts(u, st, cap)), [4, 1, 1, 10]);
        assert!([24, 80, 320, 1024].iter().all(|&cap| [1, 4, 20, 64, 128, 500].iter().all(|&u| u * tile_parts(u, 128, cap) <= TILE_BLOCKS.max(u))));
        // (a head of 248,320 rows: a block a row block, no sums kept to add up; a small matrix: parts)
        assert_eq!(even_room(248_320, 4096), 0);
        assert!(even_room(4096, 4096) > 0 && even_room(4096, 4096) <= 96 << 20, "{}", even_room(4096, 4096));
    }

    /// The class by name as glyd_gpu.h says, on the names the driver reports for these GPUs.
    /// Where a block has 64 KiB of shared memory (Turing, an AMD GPU) a step's product past 32 tokens runs 32 at a time, each launch by the 32-token kernel, the
    /// last of 16 tokens or fewer too: with the 16-token one a row's last bits turned on where its pass ended (keepcheck, on a T4). Elsewhere one launch, by its tokens.
    #[test]
    fn a_product_cut_in_launches_is_one_kernels() {
        for u in [Unpacker::Tiered, Unpacker::Compact, Unpacker::Int6, Unpacker::Int4, Unpacker::Twelve { hb4: 0, xmax: 4 }] {
            for m in 33..=64 {
                assert_eq!(step_launches(u, 4096, m, true), Some((32, StepK::Mt(2))), "{u:?}, {m} tokens");
                assert_eq!(step_launches(u, 4096, m, false), Some((m, StepK::Mt(4))), "{u:?}, {m} tokens");
            }
            for m in 0..=32 {
                assert_eq!(step_launches(u, 4096, m, true), step_launches(u, 4096, m, false), "{u:?}, {m} tokens");
            }
            // (a head's rows by one kernel at every number of them, and never by one for fewer than there are)
            for m in 1..=64 {
                assert_eq!(step_launches_like(u, 4096, m, 64, false), Some((m, StepK::Mt(4))), "{u:?}, {m} tokens");
                assert_eq!(step_launches_like(u, 4096, m, 64, true), Some((m.min(32), StepK::Mt(2))), "{u:?}, {m} tokens");
                assert_eq!(step_launches_like(u, 4096, m, 0, false), step_launches(u, 4096, m, false), "{u:?}, {m} tokens");
            }
        }
    }

    /// A matrix the packer takes (rows a multiple of 64, columns of 16) has a product of the engine's at every number of tokens on every GPU: where K is no multiple
    /// of 64 no prompt kernel takes it, and a prompt's tokens run by the step product 64 at a time (a model of such a matrix did not load with a chunk past 64: its
    /// workspace was refused).
    #[test]
    fn every_packed_shape_has_a_product_at_any_number_of_tokens() {
        let layouts =
            [Unpacker::Tiered, Unpacker::Compact, Unpacker::Int6, Unpacker::Int5, Unpacker::Int4, Unpacker::Int3, Unpacker::Twelve { hb4: 0, xmax: 4 }];
        let gpus = [75, 80, L4 + 89, L40S + 89, GEFORCE + 89, A10 + 86, 90, H100 + 90, GH200 + 90, 120, 80 + WITH_SPLIT, H100 + 90 + WITH_SPLIT];
        for (o, k) in [(256, 32), (1024, 1200), (1152, 4304), (4096, 4096), (64, 16)] {
            for m in [1, 16, 17, 64, 65, 128, 129, 513, 1024, 1025, 4096, 8192] {
                for (u, gpu) in layouts.into_iter().flat_map(|u| gpus.map(|g| (u, g))) {
                    let r = route(gpu, matches!(u, Unpacker::Twelve { .. }), o, k, m).unwrap();
                    let w = way(u, r, o, k, m);
                    assert!(w.is_some(), "{o} x {k}, {m} tokens, {u:?}, GPU {gpu}: route {r}");
                    assert!(k % 64 == 0 || w == Some(Way::Step), "{o} x {k}, {m} tokens, {u:?}, GPU {gpu}: {w:?}");
                }
            }
        }
        assert_eq!(step_launches(Unpacker::Tiered, 32, 1000, false), Some((64, StepK::Mt(4))));
        assert_eq!(step_launches(Unpacker::Tiered, 32, 1000, true), Some((32, StepK::Mt(2))));
        // (a prompt's tokens by a K the prompt kernels take are still theirs)
        assert_eq!((step_ok(4096, 4096, 65), step_ok(4096, 4104, 65)), (false, false));
    }

    #[test]
    fn a_gpus_class_is_read_from_its_name() {
        for (name, class) in [
            ("NVIDIA GeForce RTX 4080 SUPER", GEFORCE),
            ("NVIDIA A10", A10),
            ("NVIDIA A10G", 0),
            ("NVIDIA A100-SXM4-40GB", 0),
            ("NVIDIA A100-PCIE-40GB", PCIE),
            ("NVIDIA A40", 0),
            ("NVIDIA L4", L4),
            ("NVIDIA L40S", L40S),
            ("NVIDIA L40", 0),
            ("NVIDIA GH200 480GB", GH200),
            ("NVIDIA H100 80GB HBM3", H100),
            ("NVIDIA H100 NVL", 0),
            ("NVIDIA H100 PCIe", PCIE),
            ("NVIDIA H200", 0),
            ("NVIDIA RTX A6000", 0),
            ("L4_x", 0),
        ] {
            assert_eq!(gpu_class(name), class, "{name}");
        }
        assert_eq!(gpu_code((8, 9), "NVIDIA GeForce RTX 4090"), 1089);
        assert_eq!(gpu_code((9, 0), "NVIDIA H100 80GB HBM3"), 7090);
    }

    /// A pin's key is the kernel set and the SMs: the two sm89 cards of the M2 gate (the CI runner's RTX 4080 SUPER, with GeForce Ada's stream-K prompt kernels; the
    /// L4, an L4's routes and 58 SMs) are two keys, and so are two cards of one class with other SMs (the products' blocks and K splits); two names of one class,
    /// capability and SM count are one key (an L40 and an RTX 6000 Ada), and the name words that tell the experts' H100 settings apart are in it (an H100 NVL, of
    /// class 0, against an H200).
    #[test]
    fn a_pins_key_is_the_kernel_set_and_the_sms() {
        let key = |cc, name: &str, sms| kernel_set(cc, name, sms);
        assert_eq!(key((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 80), "sm89-geforce-80sm");
        assert_eq!(key((8, 9), "NVIDIA L4", 58), "sm89-l4-58sm");
        assert_eq!(key((8, 6), "NVIDIA A10", 72), "sm86-a10-72sm");
        assert_ne!(key((8, 9), "NVIDIA GeForce RTX 4090", 128), key((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 80));
        assert_eq!(key((8, 9), "NVIDIA L40", 142), key((8, 9), "NVIDIA RTX 6000 Ada Generation", 142));
        assert_eq!(key((8, 9), "NVIDIA L40", 142), "sm89-142sm");
        assert_ne!(key((9, 0), "NVIDIA H100 NVL", 132), key((9, 0), "NVIDIA H200", 132));
        assert_ne!(key((9, 0), "NVIDIA H100 NVL", 132), key((9, 0), "NVIDIA H100 80GB HBM3", 132));
        assert_eq!(key((9, 0), "NVIDIA H100 PCIe", 114), "sm90-pcie-h100-114sm");
        // (what the key reads of the name is all the class reads: names of one key's words are of one class)
        let names = ["NVIDIA GeForce RTX 4080 SUPER", "NVIDIA A10", "NVIDIA A10G", "NVIDIA L4", "NVIDIA L40S", "NVIDIA A100-PCIE-40GB", "NVIDIA GH200 480GB"];
        for a in names.iter().chain(&["NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA H200", "L4_x"]) {
            for b in names.iter().chain(&["NVIDIA GeForce RTX 4090", "NVIDIA L40", "NVIDIA H800", "NVIDIA RTX A6000"]) {
                if key((8, 9), a, 1) == key((8, 9), b, 1) {
                    assert_eq!(gpu_class(a), gpu_class(b), "{a} / {b}");
                }
            }
        }
    }

    /// The ways the library's table gives, at its measured thresholds (gpu/glyd_gpu.cu route_for), with no tuning variable set.
    #[test]
    fn the_ways_are_the_librarys() {
        let r = |gpu: i64, twelve: bool, o: i64, k: i64, m: i64| route(gpu, twelve, o, k, m).unwrap();
        // an A100: the 12-bit layout's staged product from 17 to 128 tokens, its prompt decoded for cuBLAS from 769; the tiered one fused
        assert_eq!(
            [r(80, true, 4096, 4096, 16), r(80, true, 4096, 4096, 17), r(80, true, 4096, 4096, 128), r(80, true, 4096, 4096, 768)],
            [ROUTE_GEMM, ROUTE_MID, ROUTE_MID, ROUTE_BIG]
        );
        assert_eq!(r(80, true, 4096, 4096, 769), ROUTE_DECODE);
        assert_eq!([r(80, false, 4096, 4096, 64), r(80, false, 4096, 4096, 65), r(80, false, 4096, 4096, 1 << 20)], [ROUTE_GEMM, ROUTE_BIG, ROUTE_BIG]);
        // an L4: decoded from 896 tiered and 2560 12-bit; GeForce Ada and an A10 decode ahead; an L40S too
        assert_eq!(
            [r(L4 + 89, false, 4096, 4096, 895), r(L4 + 89, false, 4096, 4096, 896), r(L4 + 89, true, 4096, 4096, 2560)],
            [ROUTE_BIG, ROUTE_DECODE, ROUTE_DECODE]
        );
        assert_eq!(
            [r(GEFORCE + 89, false, 4096, 4096, 512), r(GEFORCE + 89, false, 4096, 4096, 513), r(GEFORCE + 89, true, 4096, 4096, 1793)],
            [ROUTE_BIG, ROUTE_AHEAD, ROUTE_AHEAD]
        );
        assert_eq!(
            [r(A10 + 86, false, 4096, 4096, 512), r(A10 + 86, true, 4096, 4096, 640), r(L40S + 89, false, 4096, 4096, 1024)],
            [ROUTE_AHEAD, ROUTE_AHEAD, ROUTE_AHEAD]
        );
        // Hopper: TMA and wgmma for the 12-bit layout from 17 to 1024, then decoded; the tiered layout's prompt decoded (no fused prompt kernel there)
        assert_eq!(
            [r(H100 + 90, true, 4096, 4096, 17), r(H100 + 90, true, 4096, 4096, 1024), r(H100 + 90, true, 4096, 4096, 1025)],
            [ROUTE_WG, ROUTE_WG, ROUTE_DECODE]
        );
        assert_eq!([r(90, false, 4096, 4096, 64), r(90, false, 4096, 4096, 65)], [ROUTE_GEMM, ROUTE_DECODE]);
        // K not a multiple of 64: no prompt kernel takes it
        assert_eq!([r(89, false, 4096, 1000, 65), r(89, true, 4096, 1000, 17)], [ROUTE_DECODE, ROUTE_GEMM]);
        // SPLIT only where asked: an A100's 12-bit prompts of 769 to 4096 tokens
        assert_eq!(
            [r(80 + WITH_SPLIT, true, 4096, 4096, 769), r(80 + WITH_SPLIT, true, 4096, 4096, 4097), r(80 + WITH_SPLIT, true, 5120, 5120, 8192)],
            [ROUTE_SPLIT, ROUTE_DECODE, ROUTE_SPLIT]
        );
        assert_eq!(split_sms(true, 80 + WITH_SPLIT, 4096, 4096, 1535), 12);
        assert_eq!(split_sms(true, 80 + WITH_SPLIT, 4096, 4096, 3072), 4);
        assert_eq!(r(GH200 + 90 + WITH_SPLIT, true, 5120, 5120, 2048), ROUTE_SPLIT);
        assert_eq!(r(GH200 + 90 + WITH_SPLIT, true, 4096, 4096, 2048), ROUTE_DECODE);
        // refused as the library refuses
        for (o, k, m) in [(0, 64, 1), (64, 0, 1), (64, 64, -1)] {
            assert_eq!(route(89, false, o, k, m).unwrap_err().kind, Kind::of_status(1));
        }
    }

    /// The decode attention's blocks take a second tile where a step's rows fill it, and never more columns than their tiles have.
    #[test]
    fn a_blocks_tiles_follow_the_calls_shape_and_sequences() {
        assert_eq!([1, 16, 64, 127, 128].map(|seqs| joined_tiles(2, seqs)), [1, 1, 1, 1, 2]);
        assert_eq!([1, 16, 31, 32, 128].map(|seqs| joined_tiles(8, seqs)), [1, 1, 1, 2, 2]);
        for (group, tiles) in (1..=8).flat_map(|g| [(g, 1), (g, 2)]) {
            let most = joined_most(group, tiles);
            assert!(most >= 1 && most * group <= 8 * tiles && (most + 1) * group > 8 * tiles, "{group} {tiles}: {most}");
        }
        assert!(!merged_apart(4, 1) && merged_apart(8, 1) && merged_apart(2, 2));
    }

    /// A bf16 cache that begins inside a 16-byte line is refused in words that say which half and by how much.
    #[test]
    fn a_bf16_cache_off_a_16_byte_line_is_refused_in_words() {
        assert!(bf16_cache_on_a_line(0x1000, 0x2010).is_ok());
        for (kc, vc, words) in [
            (0x1004, 0x2000, "keys begin 4 bytes past a 16-byte line"),
            (0x1000, 0x2008, "values begin 8 bytes past a 16-byte line"),
            (0x100e, 0x2002, "keys begin 14 bytes"),
        ] {
            let said = bf16_cache_on_a_line(kc, vc).unwrap_err().to_string();
            assert!(said.contains(words), "{said}");
        }
    }

    /// The KV cache's sizes by glyd_gpu.cu's formulas: a page is its header (16 bytes a head-page, the used word, 16 chunk words and the arena,
    /// to 128 bytes) and 6,144 bytes a head-page (3,072 for one stream); the pools' bitmaps and owners in 16-byte rows; the decode's counters
    /// (1 MiB) and its splits' partials.
    #[test]
    fn the_kv_caches_sizes_are_the_librarys() {
        assert_eq!(kv_page_bytes(8, 128, 0).unwrap(), 256 + 8 * 6144);
        assert_eq!(kv_page_bytes(8, 256, 0).unwrap(), 384 + 16 * 6144);
        assert_eq!(kv_page_bytes(1, 576 | KV_ONE, 0).unwrap_err().kind, Kind::of_status(1));
        assert_eq!(kv_page_bytes(1, 512 | KV_ONE, 33).unwrap(), 384 + 4 * 3072);
        assert_eq!(kv_page_bytes(4, 128, 1023).unwrap(), ((64 + 4 * 1040 + 127) & !127) + 4 * 6144);
        for (h, d, a) in [(0, 128, 0), (33, 128, 0), (9, 512, 0), (1, 64, 0), (1, 128, -1), (1, 128, 1024)] {
            assert!(kv_page_bytes(h, d, a).is_err(), "{h} {d} {a}");
        }
        assert_eq!(kv_escape_bytes(0).unwrap(), 0);
        assert_eq!(kv_escape_bytes(1).unwrap(), 16 + 16 + 256);
        assert_eq!(kv_escape_bytes(129).unwrap(), 32 + 33 * 16 + 129 * 256);
        assert!(kv_escape_bytes(-1).is_err() && kv_escape_bytes((1 << 30) + 1).is_err());
        assert_eq!(kv_raw_bytes(3, 8).unwrap(), 16 + 16 + 3 * 8 * 2048);
        assert!(kv_raw_bytes(1, 0).is_err() && kv_raw_bytes(1, 33).is_err());
        // (a page's image: the page, 16 chunks of 64 entries, a slab of 2048 bytes a head-page)
        assert_eq!(kv_image_bytes(8, 128, 0).unwrap(), 256 + 8 * 6144 + 4096 + 8 * 2048);
        assert_eq!(kv_image_bytes(4, 256, 15).unwrap(), kv_page_bytes(4, 256, 15).unwrap() + 4096 + 8 * 2048);
        assert_eq!(kv_image_bytes(1, 512 | KV_ONE, 33).unwrap(), 384 + 4 * 3072 + 4096 + 4 * 2048);
        assert_eq!(kv_image_bytes(33, 128, 0).unwrap_err().kind, Kind::of_status(1));
        assert_eq!(kv_decode_workspace(2, 8, 4, 128, 3).unwrap(), (1 << 20) + 2 * 8 * 3 * 4 * 130 * 4);
        // an odd count of partials: their sums padded to 16 bytes, so the partial outputs after them are float4-aligned
        assert_eq!(kv_decode_workspace(1, 1, 1, 128, 1).unwrap(), (1 << 20) + 4 * 4 + 128 * 4);
        assert_eq!(kv_decode_workspace(1, 3, 1, 128, 3).unwrap(), (1 << 20) + 20 * 4 + 9 * 128 * 4);
        for (b, h, g, d, s) in
            [(0, 8, 4, 128, 1), (1, 8, 9, 128, 1), (1, 8, 4, 128 | KV_ONE, 1), (1, 8, 4, 128, 0), (1, 8, 4, 128, 65536), (32769, 8, 1, 128, 1)]
        {
            assert!(kv_decode_workspace(b, h, g, d, s).is_err(), "{b} {h} {g} {d} {s}");
        }
    }

    /// A pack's words read as the library's unpack reads them: the layout by its number, a block layout refused where K is not a multiple of 32 or a
    /// buffer is not aligned, Int4H's base kept, the layout of v0.27 and before left to the library, a 12-bit base as either form the library takes.
    #[test]
    fn a_packs_words_are_read_as_the_library_reads_them() {
        let pack = |data: u64, blocks: u64, cols: i64, t0: u32, t1: u32| Pack {
            data,
            words: Words::Tiered { blocks, block_base: 0, tiers: [t0, t1, 0] },
            rows: 64,
            cols,
        };
        let read = |p: Pack| unpacker(&p);
        assert_eq!(read(pack(0x1000, 0x2000, 1024, TIERED_TAG << 24, 0)).unwrap(), Unpacker::Tiered);
        assert_eq!(read(pack(0x1000, 0x2000, 1000, COMPACT_TAG << 24, 0)).unwrap(), Unpacker::Compact);
        assert_eq!(read(pack(0x1000, 0x2000, 1024, TIERED_V1_TAG << 24, 0)).unwrap(), Unpacker::V1);
        assert_eq!(read(pack(0x1000, 0x2000, 1024, INT4H_TAG << 24, 110)).unwrap(), Unpacker::Int4H(110));
        assert_eq!(read(pack(0x1000, 0x2008, 1024, FP4_TAG << 24, 0)).unwrap(), Unpacker::Fp4);
        for bad in [
            pack(0x1000, 0x2000, 1008, INT6_TAG << 24, 0),
            pack(0x1008, 0x2000, 1024, INT5_TAG << 24, 0),
            pack(0x1000, 0x2008, 1024, INT4_TAG << 24, 0),
            pack(0x1000, 0x2000, 1024, INT4H_TAG << 24, 0),
            pack(0x1000, 0x2000, 1024, INT4H_TAG << 24, 240),
            pack(0x1000, 0x2004, 1024, FP4_TAG << 24, 0),
            pack(0x1000, 0x2000, 1024, 99 << 24, 0),
        ] {
            assert_eq!(read(bad).unwrap_err().kind, Kind::of_status(1), "{bad:?}");
        }
        let twelve = |sym: [u32; 4]| unpacker(&Pack { data: 0, words: Words::Twelve { exc: 0, exc_base: 0, sym }, rows: 64, cols: 1024 });
        assert_eq!(twelve([37, 0, 0, 0]).unwrap(), Unpacker::Twelve { hb4: 0x2525_2525, xmax: 4 });
        assert_eq!(twelve([0x2525_2525, 0, 0, 0]).unwrap(), Unpacker::Twelve { hb4: 0x2525_2525, xmax: 4 });
        assert!(twelve([0x2525_2526, 0, 0, 0]).is_err() && twelve([0x2525_2525, 1, 0, 0]).is_err() && twelve([0x7979_7979, 0, 0, 0]).is_err());
    }

    /// Fp4R's step / ks by a multiply-high (fp4r_fmt): (t + (n - t) / 2) >> sh with t = umulhi(n, mg) is n / ks for any 32-bit n.
    #[test]
    fn fp4rs_division_is_exact() {
        for k in [32i64, 64, 96, 1024, 1056, 2880, 4096, 7168, 18432, 1 << 20] {
            let Unpacker::Fp4R { ks, mg, sh } = fp4r(k) else { unreachable!() };
            assert_eq!(ks as i64, k / 16);
            for n in (0..2000u32).chain([u32::MAX, u32::MAX - 1, 1 << 31, 123_456_789, ks * 1000 - 1, ks * 1000]) {
                let t = ((n as u64 * mg as u64) >> 32) as u32;
                assert_eq!((t + (n - t) / 2) >> sh, n / ks, "K {k}, n {n}");
            }
        }
    }

    /// KvAttnParams is kvc::AttnParams byte for byte (the C struct's offsets on LP64: pointers and int64 at 8, int and float at 4).
    #[test]
    fn the_attention_params_are_the_kernels() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<KvRawPool>(), 40);
        assert_eq!((offset_of!(KvRawPool, ns), offset_of!(KvRawPool, plane)), (24, 32));
        assert_eq!(size_of::<KvAttnParams>(), 256);
        let at = [
            offset_of!(KvAttnParams, nc),
            offset_of!(KvAttnParams, raw),
            offset_of!(KvAttnParams, ws_ml),
            offset_of!(KvAttnParams, h),
            offset_of!(KvAttnParams, pfloor),
            offset_of!(KvAttnParams, cnt),
            offset_of!(KvAttnParams, round),
            offset_of!(KvAttnParams, kc),
            offset_of!(KvAttnParams, cap),
            offset_of!(KvAttnParams, led),
        ];
        assert_eq!(at, [80, 88, 128, 144, 176, 184, 216, 224, 240, 248]);
        assert_eq!(size_of::<KvPrefillParams>(), 232);
        let pf = [
            offset_of!(KvPrefillParams, nc),
            offset_of!(KvPrefillParams, raw),
            offset_of!(KvPrefillParams, sinks),
            offset_of!(KvPrefillParams, cap),
            offset_of!(KvPrefillParams, capl2),
        ];
        assert_eq!(pf, [96, 104, 144, 184, 228]);
        assert_eq!((size_of::<KvEscapePool>(), size_of::<KvWriteParams>()), (32, 200));
        let wp = [
            offset_of!(KvWriteParams, esc),
            offset_of!(KvWriteParams, raw),
            offset_of!(KvWriteParams, lost),
            offset_of!(KvWriteParams, ring),
            offset_of!(KvWriteParams, one),
        ];
        assert_eq!(wp, [80, 112, 152, 168, 192]);
        assert_eq!((size_of::<F8Pk>(), size_of::<F8Un>()), (40, 80));
        assert_eq!((offset_of!(F8Pk, plain), offset_of!(F8Un, o), offset_of!(F8Un, vec)), (32, 56, 76));
        // f8c::F8Lin's offsets as a host compiler lays it out (gpu/fp8/emu_f8.cpp's build of the f8c block, 2026-11-23): 168 bytes
        assert_eq!(size_of::<F8Lin>(), 168);
        assert_eq!((size_of::<MoePairs>(), offset_of!(MoePairs, k), offset_of!(MoePairs, w), offset_of!(MoePairs, skip)), (56, 16, 32, 52));
        let at =
            [offset_of!(F8Lin, lds), offset_of!(F8Lin, m), offset_of!(F8Lin, xvec), offset_of!(F8Lin, plan), offset_of!(F8Lin, e), offset_of!(F8Lin, gather)];
        assert_eq!(at, [80, 104, 128, 136, 152, 160]);
        // the products' shared memory as f8_lin_shared and f8h_one_shared give it (f8_lsmem<2> 29,888, layout H's 33,984; L1W 1,184, BW 1,152 words a warp)
        assert_eq!((F8_LSMEM, F8H_LSMEM, F8H_ONE_CODED, F8H_ONE_PLAIN), (29_888, 33_984, 37_888, 36_864));
        assert_eq!((f8_shared(1, false), f8_shared(64, false), f8_shared(64, true)), (30_400, 62_656, 66_752));
        assert_eq!([1, 8, 9, 16, 17, 32, 33, 64].map(f8_ntl), [1, 1, 2, 2, 4, 4, 8, 8]);
        assert_eq!((f8_work(4096, 4096), f8_work(64, 128), f8_work(65, 129)), (32 * 32, 1, 2));
    }

    #[test]
    fn the_fp8_products_names_are_the_kernels() {
        use crate::dev::Typed;
        use crate::kt;
        assert_eq!(f8_name(0, 1), kt::fold_f8_block_1::NAME);
        assert_eq!(f8_name(4, 8), kt::fold_f8_channel_8::NAME);
        assert_eq!(f8_name(5, 4), kt::fold_f8_moe_4::NAME);
        assert_eq!(f8_name(7, 2), kt::fold_f8_hmoe_2::NAME);
        assert_eq!(f8h_one_name(true, true), kt::fold_f8h_one_plain_1::NAME);
        assert_eq!(f8h_one_name(false, false), kt::fold_f8h_one_coded_0::NAME);
        assert_eq!(std::any::type_name::<<kt::fold_f8_h_8 as Typed>::Args>(), std::any::type_name::<(F8Lin,)>());
    }

    /// The arguments the experts' launches build by name are, in order and type, the kernels' own (crate::kt, read from kernels/fold.cu).
    #[test]
    fn the_experts_arguments_are_the_kernels() {
        use crate::dev::Typed;
        use crate::kt;
        fn args_of<T: Typed>() -> String {
            std::any::type_name::<T::Args>().replace(' ', "")
        }
        let pack = |words| Pack { data: 0, words, rows: 128, cols: 64 };
        let tiers = Words::Tiered { blocks: 0, block_base: 0, tiers: [0; 3] };
        let common = |s: Slots| s.i64(0).i64(0).p(0).i32(0).i64(0).i32(0).p(0).p(0).p(0).i32(0).p(0).p(0);
        let full = |s: Slots| common(s).i64(0).p(0).p(0).i32(0);
        let built = |s: Slots| format!("({})", s.1.trim_end_matches(", ")).replace(' ', "");
        let lead = |u, w, placed| layout_args(u, &pack(w), placed).unwrap();
        assert_eq!(built(full(lead(Unpacker::Tiered, tiers, None))), args_of::<kt::fold_moe_tiered_1_1_0>());
        assert_eq!(built(full(lead(Unpacker::Tiered, tiers, Some((1, 2))))), args_of::<kt::fold_moe_placed_4_0_2>());
        assert_eq!(built(full(lead(Unpacker::Int6, tiers, None))), args_of::<kt::fold_moe_int6_2_2_0>());
        assert_eq!(built(full(lead(Unpacker::Int4H(110), tiers, None))), args_of::<kt::fold_moe_int4h_1_0_10>());
        assert_eq!(built(full(lead(Unpacker::Fp4R { ks: 4, mg: 1, sh: 1 }, tiers, None))), args_of::<kt::fold_moe_fp4r_1_1_8>());
        assert_eq!(built(full(lead(Unpacker::Gguf { ks: 4, mg: 1, sh: 1 }, tiers, None))), args_of::<kt::fold_moe_gguf_1_1_8>());
        let twelve = Words::Twelve { exc: 0, exc_base: 0, sym: [0; 4] };
        assert_eq!(built(full(lead(Unpacker::Twelve { hb4: 0, xmax: 4 }, twelve, None))), args_of::<kt::fold_moe_twelve_4_2_2>());
        // (the prompt kernel's: the layout's words and the common arguments)
        assert_eq!(built(common(lead(Unpacker::Tiered, tiers, None))), args_of::<kt::fold_moep_tiered_1>());
        assert_eq!(built(common(lead(Unpacker::Int5, tiers, None))), args_of::<kt::fold_moep_int5_2>());
        assert_eq!(built(common(lead(Unpacker::Int4H(110), tiers, None))), args_of::<kt::fold_moep_int4h_0>());
        assert_eq!(built(common(lead(Unpacker::Fp4R { ks: 4, mg: 1, sh: 1 }, tiers, None))), args_of::<kt::fold_moep_fp4r_1>());
        assert_eq!(built(common(lead(Unpacker::Gguf { ks: 4, mg: 1, sh: 1 }, tiers, None))), args_of::<kt::fold_moep_gguf_1>());
        assert_eq!(built(common(lead(Unpacker::Twelve { hb4: 0, xmax: 4 }, twelve, None))), args_of::<kt::fold_moep_twelve_0>());
    }

    /// The value of an integer expression of numbers, names (`var`), + and * and parentheses.
    fn integer(s: &str, var: &dyn Fn(&str) -> Option<i64>) -> Option<i64> {
        fn sum(t: &[String], i: &mut usize, var: &dyn Fn(&str) -> Option<i64>) -> Option<i64> {
            let mut v = prod(t, i, var)?;
            while t.get(*i).is_some_and(|x| x == "+") {
                *i += 1;
                v += prod(t, i, var)?;
            }
            Some(v)
        }
        fn prod(t: &[String], i: &mut usize, var: &dyn Fn(&str) -> Option<i64>) -> Option<i64> {
            let mut v = atom(t, i, var)?;
            while t.get(*i).is_some_and(|x| x == "*") {
                *i += 1;
                v *= atom(t, i, var)?;
            }
            Some(v)
        }
        fn atom(t: &[String], i: &mut usize, var: &dyn Fn(&str) -> Option<i64>) -> Option<i64> {
            let x = t.get(*i)?;
            *i += 1;
            if x != "(" {
                return x.parse().ok().or_else(|| var(x));
            }
            let v = sum(t, i, var)?;
            *i += 1;
            (t.get(*i - 1)? == ")").then_some(v)
        }
        let (mut t, mut word) = (Vec::new(), String::new());
        for c in s.chars().chain([' ']) {
            if c.is_ascii_alphanumeric() || c == '_' {
                word.push(c);
                continue;
            }
            if !word.is_empty() {
                t.push(std::mem::take(&mut word));
            }
            if !c.is_whitespace() {
                t.push(c.to_string());
            }
        }
        let mut i = 0;
        let v = sum(&t, &mut i, var)?;
        (i == t.len()).then_some(v)
    }

    /// A `__launch_bounds__`'s threads (crate::kt::BOUNDS's text): an integer (`32 * (4 + 4)`), or a struct's THREADS of gpu/glyd_gpu_kernels.h with its
    /// template's arguments put in (`(glib::Tma12<16, 2>::THREADS)`: `template <int NT, int WG> struct Tma12 { static constexpr int THREADS = 128 * WG + 32;`).
    fn bound_threads(text: &str) -> Option<i64> {
        const HEADER: &str = include_str!("../../gpu/glyd_gpu_kernels.h");
        let t = text.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(text);
        let Some((name, args)) = t.strip_prefix("glib::").and_then(|t| t.strip_suffix(">::THREADS")).and_then(|t| t.split_once('<')) else {
            return integer(text, &|_| None);
        };
        let at = HEADER.find(&format!("> struct {name} {{"))?;
        let params = HEADER[HEADER[..at].rfind('\n')? + 1..at].strip_prefix("template <")?;
        let body = &HEADER[at..];
        let expr = body[body.find(" THREADS = ")? + 11..].split([';', ',']).next()?;
        let vals: Vec<(&str, i64)> =
            params.split(',').zip(args.split(',')).map(|(p, a)| Some((p.trim().strip_prefix("int ")?, a.trim().parse().ok()?))).collect::<Option<_>>()?;
        integer(expr, &|w| vals.iter().find(|(p, _)| *p == w).map(|v| v.1))
    }

    /// The GPU's number is read in `current_cc` alone: a choice made on AMD's own number took kernels its package has not (a prompt of a Radeon asked for the
    /// blocks of 128 KiB that only a GPU of compute capability 8 and later has).
    #[test]
    fn a_gpus_number_is_read_in_one_place() {
        let src = include_str!("fold.rs");
        assert_eq!(src.matches(concat!("Attr::Cc", "Major")).count(), 1, "a choice in fold.rs reads the GPU's own number: current_cc() has the one to take");
        assert_eq!(src.matches(concat!("Attr::Cc", "Minor")).count(), 1);
    }

    /// The prompt kernels' blocks (prompt_run's, mid12_runs' on an A100, the Hopper routes') are at most the threads their `__launch_bounds__` in
    /// kernels/fold.cu say (crate::kt::BOUNDS): a block past its kernel's bound does not launch, and ptxas gives the kernel the registers of its bound.
    #[test]
    fn the_prompt_kernels_blocks_are_within_their_bounds() {
        let bound = |name: &str| {
            let (_, text) = crate::kt::BOUNDS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name}: no __launch_bounds__ in kernels/"));
            bound_threads(text).unwrap_or_else(|| panic!("{name}: its bound {text:?} not read"))
        };
        assert_eq!(
            [bound("fold_big_tiered_v1"), bound("fold_sk_twelve_v2"), bound("fold_ws12_128"), bound("fold_tma12_16"), bound("fold_wgp12_256")],
            [256, 384, 512, 288, 384]
        );
        let layouts = [
            Unpacker::Tiered,
            Unpacker::Compact,
            Unpacker::Int6,
            Unpacker::Int5,
            Unpacker::Int4,
            Unpacker::Int4H(0),
            Unpacker::Fp4,
            Unpacker::Fp4R { ks: 4, mg: 1, sh: 1 },
            Unpacker::Gguf { ks: 4, mg: 1, sh: 1 },
            Unpacker::Int3,
            Unpacker::Twelve { hb4: 0, xmax: 4 },
        ];
        // (the wide block: the two layouts that have it)
        let has = |u, v| v != WIDE || matches!(u, Unpacker::Tiered | Unpacker::Twelve { .. });
        let shapes = layouts.into_iter().flat_map(|u| [1, 2, WIDE].map(|v| (u, v))).filter(|&(u, v)| has(u, v));
        for (u, variant, ada) in shapes.flat_map(|(u, v)| [(u, v, false), (u, v, true)]) {
            for turing in [false, true] {
                let (cw, pw, nb, rbb, cr, v, sk) = big_plan(variant, ada, matches!(u, Unpacker::Twelve { .. }), turing);
                let name = format!("fold_{}_{}_{v}", if sk { "sk" } else { "big" }, big_name(u).unwrap());
                let (threads, tile, smem) = big_shape(cw, pw, nb, rbb, cr);
                assert!(threads as i64 <= bound(&name), "{name}");
                // (Turing's: a tile as every GPU's first, and room in 64 KiB for the kernels' own tables beside it)
                assert!(!turing || (tile == TILE && smem <= 62 << 10), "{name}: {tile} tokens, {smem} bytes");
            }
        }
        for mc in [1, 32, 33, 64, 65, 96, 97, 128] {
            let (name, _, threads, _) = ws12_tile(mc);
            assert!(threads as i64 <= bound(name), "{name}");
        }
        for name in [16, 32, 64, 96, 112, 128].map(|nt| format!("fold_tma12_{nt}")).into_iter().chain([16, 32, 64].map(|nt| format!("fold_tmat_{nt}"))) {
            assert!(HOP_THREADS as i64 <= bound(&name), "{name}");
        }
        for nt in [192, 256] {
            assert!(WGP_THREADS as i64 <= bound(&format!("fold_wgp12_{nt}")), "fold_wgp12_{nt}");
        }
    }

    /// The wide block is taken by how many waves of blocks the product takes either way and by the GPU's class: on the two classes measured, never on a GeForce card or on a
    /// class not measured, and never by a layout with no such kernel.
    #[test]
    fn the_wide_prompt_block_goes_by_waves_and_class() {
        // (one block of either shape a multiprocessor of 142, K in one part: the matrix's rows and the tokens)
        let take = |o: i64, m: i64| {
            let (tiles, waves) = ((m + 255) / 256, |n: i64| (n + 141) / 142);
            wide_pays(waves(o / 64 * tiles), waves((o + 127) / 128 * tiles))
        };
        // (half the waves; then seven narrow waves that would be four wide ones, and three that would be two)
        assert_eq!([take(34816, 512), take(30720, 1024), take(8192, 512), take(30720, 512), take(8192, 768)], [true, true, true, false, false]);
        // (a matrix whose blocks do not fill one wave gains nothing by half of them)
        assert!(!take(1024, 1024));
        for name in ["NVIDIA L4", "NVIDIA L40S"] {
            let gpu = gpu_code((8, 9), name);
            assert!(wide_class(gpu, Unpacker::Tiered), "{name}");
            for u in
                [Unpacker::Compact, Unpacker::Int6, Unpacker::Int5, Unpacker::Int4, Unpacker::Int4H(110), Unpacker::Int3, Unpacker::Twelve { hb4: 0, xmax: 4 }]
            {
                assert!(!wide_class(gpu, u), "{name}");
            }
        }
        for (cc, name) in
            [((8, 9), "NVIDIA GeForce RTX 4080 SUPER"), ((8, 6), "NVIDIA A10G"), ((9, 0), "NVIDIA H100 80GB HBM3"), ((12, 0), "NVIDIA GeForce RTX 5090")]
        {
            assert!(!wide_class(gpu_code(cc, name), Unpacker::Tiered), "{name}");
        }
    }

    /// The step products take an expert's pairs 16 at a time up to 16 tokens, and beyond them while the experts have few pairs each, which the count of experts decides and not the count of tokens. A
    /// block with 64 KiB of shared memory never takes 64 at a time.
    #[test]
    fn the_experts_pairs_are_taken_in_small_groups_while_an_expert_has_few() {
        let of = |t: i64, k: i64, experts: i64| moe_groups(t, t * k, experts, true, false);
        // (256 experts, 8 a token: 24 pairs an expert are 768 tokens; 128 with 6 a token: 512)
        assert_eq!([1, 16, 17, 64, 768, 769, 2048].map(|t| of(t, 8, 256)), [1, 1, 1, 1, 1, 4, 4]);
        assert_eq!([16, 17, 64, 512, 513, 2048].map(|t| of(t, 6, 128)), [1, 1, 1, 1, 4, 4]);
        // (few experts have many pairs each from the 25th token on, and there the groups go by the tokens)
        assert_eq!([16, 24, 25, 32, 33].map(|t| of(t, 8, 8)), [1, 1, 2, 2, 4]);
        for t in [1, 17, 64, 2048] {
            assert!(moe_groups(t, t * 8, 8, false, true) <= 2, "{t}");
        }
    }

    #[test]
    fn atoll_reads_as_c_does() {
        assert_eq!([atoll("12"), atoll(" 12x"), atoll("-3"), atoll("+4"), atoll("x"), atoll("")], [12, 12, -3, 4, 0, 0]);
        assert_eq!([whole(" 17 "), whole("17x"), whole("-1"), whole("")], [Some(17), None, Some(-1), None]);
    }
}
