//! The Apple GPU through Metal: the device, its queue, the engine's kernels (`kernels.metal`, compiled from source when the GPU is opened), buffers in the
//! memory the CPU and the GPU share, and a pass: one command buffer whose kernels run in order (those launched `beside` one another together), committed and
//! waited for once, at once (`Pass::wait`) or later (`Pass::commit`, `Flying::wait`).
use crate::ffi::{err, Error, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ops::Range;
use std::ptr::NonNull;

/// The engine's Metal kernels, in the Metal shading language: the dense ones, those of Glyd's own weight formats (`quant`), of a mixture of experts, the products
/// made for speed, attention, the other layer kinds' (`kinds`), attention's other forms (`forms`), residuals of several rows (`streams`) and a sparse
/// attention's choice (`pools`), and a vision tower's (`pictures`).
pub const SOURCE: &str = concat!(
    include_str!("kernels.metal"),
    "\n",
    include_str!("formats.metal"),
    "\n",
    include_str!("moe.metal"),
    "\n",
    include_str!("products.metal"),
    "\n",
    include_str!("attention.metal"),
    "\n",
    include_str!("kinds.metal"),
    "\n",
    include_str!("forms.metal"),
    "\n",
    include_str!("streams.metal"),
    "\n",
    include_str!("pools.metal"),
    "\n",
    include_str!("pictures.metal")
);

/// The kernels' threads in a group: one SIMD group of 32 (each kernel's reductions are a SIMD group's).
pub const LANES: usize = 32;

/// The Apple GPU, its queue and the engine's kernels, each made into a pipeline once.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub name: String,
    /// Its kernels make matrices in the registers (`open`).
    pub registers: bool,
    /// The most any pass is waited for, in microseconds (none where unset: each pass's own deadline; a check sets it to make a pass time out).
    deadline_us: std::sync::atomic::AtomicU64,
}

// SAFETY: Metal's devices, queues and pipeline states may be used from any thread (Apple's Metal documentation: "thread-safe"); a `Gpu` is used by one
// step at a time, and a pass's command buffer stays on the thread that made it.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// The kernels `kernels.metal` defines, by name: every one is made into a pipeline when the GPU is opened, so a kernel that does not compile fails there.
pub const KERNELS: &[&str] = &[
    "matmul_bf16",
    "matmul_f32",
    "gather_bf16",
    "gather_f32",
    "embed_bf16",
    "embed_f32",
    "rms_norm",
    "silu_mul",
    "add_scaled",
    "rope",
    "rope_three",
    "take_chosen",
    "largest",
    "kv_store",
    "attention_few_1",
    "attention_few_2",
    "attention_few_3",
    "attention_few_4",
    "attention_few_5",
    "attention_few_8",
    "attention_heads_8",
    "attention_heads_16",
    "attention_many_8_1",
    "attention_many_8_2",
    "attention_many_16_1",
    "attention_many_16_2",
    "gq_unpack",
    "gq_embed",
    "gq_product",
    "gq_gather",
    "gq_rows_unpack",
    "gq_rows_product",
    "gq_rows_gather",
    "gq_cb_decode",
    "gq_cb_product",
    "gq_affine_embed",
    "gq_affine_product",
    "gq_affine_gather",
    "moe_route",
    "silu_halves",
    "moe_plan",
    "moe_sum",
    "experts_16_4",
    "experts_16_16",
    "experts_6_4",
    "experts_6_16",
    "experts_5_4",
    "experts_5_16",
    "experts_4_4",
    "experts_4_16",
    "few_6_1",
    "few_6_2",
    "few_6_4",
    "few_5_1",
    "few_5_2",
    "few_5_4",
    "few_4_1",
    "few_4_2",
    "few_4_4",
    "few_16_1",
    "few_16_2",
    "few_16_4",
    "own_6_1",
    "own_6_2",
    "own_5_1",
    "own_5_2",
    "own_4_1",
    "own_4_2",
    "own_16_1",
    "own_16_2",
    "places",
    "many_6_1",
    "many_6_2",
    "many_6_4",
    "many_5_1",
    "many_5_2",
    "many_5_4",
    "many_4_1",
    "many_4_2",
    "many_4_4",
    "many_16_1",
    "many_16_2",
    "many_16_4",
    "turns_6_64",
    "turns_6_32",
    "turns_5_64",
    "turns_5_32",
    "turns_4_64",
    "turns_4_32",
    "kind_map",
    "kind_mix",
    "kind_part",
    "kind_norm",
    "kind_conv",
    "kind_conv_keep",
    "kind_decay",
    "kind_delta",
    "kind_mamba",
    "kind_route",
    "kind_norm_of",
    "kind_itself",
    "kind_attend",
    "kind_attend_closed",
    "kind_closed",
    "kind_runs",
    "kind_heads",
    "kind_mix_heads",
    "kind_by_pos",
    "kind_into",
    "kind_onto",
    "kind_stream_weights",
    "kind_depth",
    "kind_recall",
    "kind_keep",
    "kind_pool",
    "kind_score",
    "kind_pick",
    "picture_rows",
    "picture_taps",
    "picture_turn",
    "picture_attend",
    "picture_conv",
    "picture_give",
];

/// Those of them that only the form with registers has (`Gpu::registers`).
const REGISTERS_ONLY: [&str; 9] =
    ["places", "attention_heads_8", "attention_heads_16", "turns_6_64", "turns_6_32", "turns_5_64", "turns_5_32", "turns_4_64", "turns_4_32"];

/// The kernels of `source`, their arithmetic compiled as it is written: the one place that compiles any. Metal by itself compiles for its fast mode, in which
/// the compiler may order a sum anew and take out a step that algebra says does nothing, as the rounding of a weight is (`gq_weights`). What it makes of that
/// is each compiler's own: another chip or macOS could give other values, with no error. In the safe mode it may do neither; a product and a sum in one
/// expression may still be fused, so where the bits count the kernels write `fma` or two steps. An exponential, a root and a largest value keep their quick
/// forms by name (`fast::`).
fn library(device: &ProtocolObject<dyn MTLDevice>, source: &str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let options = MTLCompileOptions::new();
    // (every macOS has this switch; from macOS 15 it is another name for `mathMode`, safe, with `mathFloatingPointFunctions`, precise)
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|e| Error(format!("Metal: the engine's kernels do not compile: {}", e.localizedDescription())))
}

impl Gpu {
    /// The system's GPU with the engine's kernels compiled; the refusal where Metal names no GPU or a kernel does not compile. The kernels that make matrices in
    /// the registers (products.metal, `GLYD_REGISTERS`) where they build here and the GPU keeps a matrix as they take it, else those that load them from memory.
    pub fn open() -> Result<Gpu> {
        let why = match Gpu::built(true).and_then(|g| g.places().map(|()| g)) {
            Ok(g) => return Ok(g),
            Err(why) => why,
        };
        let g = Gpu::built(false)?;
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("glyd: {} runs the kernels that need less of a GPU, slower for five or more users at once ({})", g.name, why.msg));
        Ok(g)
    }

    /// The GPU with its kernels in one of their two forms.
    pub(super) fn built(registers: bool) -> Result<Gpu> {
        Gpu::built_from(registers, SOURCE)
    }

    /// `built` with the kernels of `source` (a test's: the engine's own with a fault put in, which the test's check then has to find).
    pub(super) fn built_from(registers: bool, source: &str) -> Result<Gpu> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Error("Metal names no GPU on this computer".into()))?;
        let queue = device.newCommandQueue().ok_or_else(|| Error("Metal: no command queue".into()))?;
        let lib = library(&device, &format!("#define GLYD_REGISTERS {}\n{source}", registers as u8))?;
        let mut pipes = HashMap::new();
        for &k in KERNELS.iter().filter(|k| registers || !REGISTERS_ONLY.contains(k)) {
            let f = lib.newFunctionWithName(&NSString::from_str(k)).ok_or_else(|| Error(format!("Metal: no kernel {k}")))?;
            let p = device.newComputePipelineStateWithFunction_error(&f).map_err(|e| Error(format!("Metal: kernel {k}: {}", e.localizedDescription())))?;
            if p.maxTotalThreadsPerThreadgroup() < LANES {
                return err(format!("Metal: kernel {k} takes {} threads in a group, fewer than {LANES}", p.maxTotalThreadsPerThreadgroup()));
            }
            pipes.insert(k, p);
        }
        let name = device.name().to_string();
        Ok(Gpu { device, queue, pipes, name, registers, deadline_us: std::sync::atomic::AtomicU64::new(u64::MAX) })
    }

    /// Which lane of a SIMD group holds which values of a matrix is the GPU's own matter, and a kernel that fills a matrix itself takes it as products.metal's
    /// `place` says: a GPU that has them otherwise is found out here, for its products would be wrong without a word.
    fn places(&self) -> Result<()> {
        let wrong = self.buffer(4 * LANES)?;
        let mut p = self.pass()?;
        p.run("places", &[Arg::B(&wrong)], (1, 1, 1))?;
        p.wait()?;
        match wrong.read::<u32>().iter().all(|&w| w == 0) {
            true => Ok(()),
            false => err(format!("Metal: {} keeps a matrix's values in other registers than the engine's kernels fill", self.name)),
        }
    }

    /// The most SIMD groups this GPU gives a group of `kernel`, as a power of two: a kernel that holds much in registers gets fewer on an older GPU (the
    /// attention of four query heads: 12 on an Apple M1 Max, so 8 here; 16 on an M4).
    fn widest(&self, kernel: &str) -> Result<usize> {
        let p = self.pipes.get(kernel).ok_or_else(|| Error(format!("Metal: no kernel {kernel}")))?;
        Ok(1 << (p.maxTotalThreadsPerThreadgroup() / LANES).max(1).ilog2())
    }

    /// A buffer of `bytes` (zeroed) in the memory the CPU and the GPU share.
    pub fn buffer(&self, bytes: usize) -> Result<Buf> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error(format!("Metal: no buffer of {bytes} bytes")))?;
        // SAFETY: a new shared buffer of at least `bytes`, which the GPU does not use yet.
        unsafe { std::ptr::write_bytes(raw.contents().as_ptr() as *mut u8, 0, bytes) };
        Ok(Buf { raw, bytes })
    }

    /// `v` copied into a buffer of its own.
    pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buf> {
        let mut b = self.buffer(std::mem::size_of_val(v))?;
        b.write(0, v);
        Ok(b)
    }

    /// A pass: kernels put in one command buffer, run in order when it is waited for.
    pub fn pass(&self) -> Result<Pass<'_>> {
        let cmd = self.queue.commandBuffer().ok_or_else(|| Error("Metal: no command buffer".into()))?;
        let enc = cmd.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).ok_or_else(|| Error("Metal: no compute encoder".into()))?;
        Ok(Pass { gpu: self, cmd, enc, ended: false, beside: false, written: 0, exact: false })
    }

    /// The bytes this process holds on the GPU now.
    pub fn allocated(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }
}

/// A buffer in shared memory: the CPU reads and writes it between passes, the kernels during them.
pub struct Buf {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    bytes: usize,
}

// SAFETY: a Metal buffer may be used from any thread; its contents are read and written by the CPU only between passes (`Pass::wait` returns once the
// GPU is done with them).
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn ptr(&self) -> NonNull<u8> {
        self.raw.contents().cast()
    }

    /// The buffer's values as `T`s (as many as fit), for the CPU to read between passes.
    pub fn read<T: Copy>(&self) -> &[T] {
        let n = self.bytes / std::mem::size_of::<T>();
        // SAFETY: shared memory of `bytes`, aligned for any of the kernels' types (Metal's buffers are page-aligned), not written by the GPU outside a
        // pass, and every T here is a plain number type (f32, u16, u32).
        unsafe { std::slice::from_raw_parts(self.ptr().as_ptr() as *const T, n) }
    }

    /// `v` written at element `at` (counted in `T`s).
    pub fn write<T: Copy>(&mut self, at: usize, v: &[T]) {
        let size = std::mem::size_of::<T>();
        let end = at.checked_add(v.len()).and_then(|n| n.checked_mul(size));
        assert!(end.is_some_and(|e| e <= self.bytes), "a write past a buffer's end");
        // SAFETY: within the buffer (asserted), which the GPU does not use outside a pass; `&mut self` keeps it the one writer.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (self.ptr().as_ptr() as *mut T).add(at), v.len()) };
    }
}

/// A kernel's argument: a buffer (from a byte offset), or a few bytes of constants.
pub enum Arg<'a> {
    B(&'a Buf),
    At(&'a Buf, usize),
    U32(u32),
    F32(f32),
    /// A kernel's struct of numbers of four bytes each, in order.
    Words(&'a [u32]),
}

/// The three positions each place of a sequence with pictures has, [ctx, 3] of i32 (a time, a row, a column), and which of them angle i turns by, [dim / 2].
#[derive(Clone, Copy)]
pub struct Three<'a> {
    pub turns: &'a Buf,
    pub ctx: usize,
    pub axis: &'a Buf,
}

impl Three<'_> {
    /// Refused where the buffers are too small for a rotary of `dim` values, or an angle turns by a fourth position.
    pub fn held(&self, dim: usize) -> Result<()> {
        need("rope_three", &[(self.turns, 0, sz(&[12, self.ctx]), "three positions a place"), (self.axis, 0, sz(&[4, dim / 2]), "axes")])?;
        match self.axis.read::<u32>()[..dim / 2].iter().find(|&&a| a > 2) {
            Some(a) => err(format!("Metal rope_three: an angle by position {a} of three")),
            None => Ok(()),
        }
    }
}

/// An attention's shape: query heads, key heads, a key's and a value's width, the scores' factor.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub vd: usize,
    pub scale: f32,
}

/// A matrix as the products made for speed read it: `bits` 6, 5 or 4 a block layout's codes and their scales, 16 dense bf16 values (no scales: any
/// buffer); the bytes its first row is at in each; `rows` a multiple of 64, written into rows of y of `stride` values.
struct Fast<'a> {
    bits: u32,
    data: &'a Buf,
    data_at: usize,
    scales: &'a Buf,
    scales_at: usize,
    rows: usize,
    cols: usize,
    stride: usize,
    /// `PackRef::halves`.
    halves: bool,
}

/// How a head makes a logit of its product, as `largest` applies it: the product rounded to bf16 (`rounds` 1 and 2), times `scale`, rounded again (2); the
/// entries `masked.0..masked.1` are `Head::MASKED`.
#[derive(Clone, Copy, Debug)]
pub struct HeadRule {
    pub rounds: u32,
    pub scale: f32,
    pub masked: (u32, u32),
}

/// The most SIMD groups of a group of `many` (products.metal's TILES), which are those of one of `turns`, and the most parts a matrix's columns are cut in (a
/// SIMD group each).
const TILES: usize = 4;
const PARTS: usize = 8;

/// The tokens of a pass whose products have one order of adding, so that a token's bits are the same whatever runs beside it: the rows a step that writes
/// holds. A longer pass is a prompt's, by the kernel of many.
pub const ONE_ORDER: usize = 48;

/// The parts a matrix of `rows` rows has its columns cut in, each part's sum a chain of its own (products.metal). It is part of the order of adding: the
/// matrix's alone, never the tokens' nor the GPU's. Enough of them that the 64 rows a group takes, one SIMD group a part, make 128 SIMD groups of the whole
/// matrix and keep a GPU's cores at work; two at least, eight at most. (An Apple M2's 10 cores: a matrix of 256 to 1,024 rows is quickest in eight, of
/// 2,560 in four, of 4,096 to 32,768 in two or no slower in them than a hundredth part of a step.)
fn parts_of(rows: usize) -> usize {
    (128 * 64usize).div_ceil(rows.max(1)).next_power_of_two().clamp(2, PARTS)
}

/// The SIMD groups that share a row of `dim` values in its norm (kernels.metal): 256 values each, eight at most (NORM_PARTS). Part of the order of adding, as
/// `parts_of` is: by the row's width alone.
fn norm_parts(dim: usize) -> usize {
    (dim / 256).clamp(1, 8)
}

/// The pairs of one expert at most that a group of `experts` (products.metal) takes together, and those that a group of its kernel of few takes.
const RUN: usize = 16;
const FEW_PAIRS: usize = 4;

/// The parts an expert's matrix has its columns cut in, whatever its rows, a SIMD group each: a token's experts run at once, so their groups keep a GPU's
/// cores at work however few rows each has. And the threadgroup memory a part of a run takes in bytes: its sums, 64 rows of `RUN` tokens; or where matrices are
/// loaded from a tile (`Gpu::registers`), that tile and the activations beside it (OWN_APART's floats, products.metal).
const EXPERT_PARTS: usize = 4;
const RUN_ROOM: [usize; 2] = [4 * (64 * 16 + 256), 4 * 64 * RUN];

/// The most tokens left over groups of sixteen that go by `few`, by the bits of the weights (16: dense); more go by `own`. A matter of time alone: both have the
/// same bits. From an Apple M2 (10 cores), over matrices of 256 to 8,192 rows and 1,024 to 8,192 columns; no other GPU has been timed, and one that differs
/// needs only another table.
const FEW_MOST: [(u32, usize); 4] = [(4, 4), (5, 4), (6, 4), (16, 12)];

/// The most runs a plan of `pairs` pairs over `experts` experts has: one for each expert chosen (those past the last count as one), one more for every whole
/// `RUN` of pairs.
fn plan_runs(pairs: usize, experts: usize) -> usize {
    pairs.min(pairs.min(experts + 1) + pairs / RUN)
}

/// The pairs of a pass by their experts (`Pass::moe_plan`), for up to the pairs it was made for.
pub struct Plan {
    pub(super) list: Buf,
    pub(super) runs: Buf,
    /// The pairs and the experts of the last plan a pass was given.
    held: std::sync::Mutex<(usize, usize)>,
}

impl Plan {
    pub fn new(gpu: &Gpu, pairs: usize) -> Result<Plan> {
        Ok(Plan { list: gpu.buffer(4 * pairs)?, runs: gpu.buffer(12 * pairs)?, held: Default::default() })
    }

    /// It holds `pairs` pairs over `experts` experts from here on.
    pub(super) fn made(&self, pairs: usize, experts: usize) {
        *self.held.lock().unwrap() = (pairs, experts);
    }
}

/// The pairs of a mixture of experts' pass: each a token and one of the `topk` experts it chose.
#[derive(Clone, Copy)]
pub struct Pairs<'a> {
    /// Each pair's expert, of `experts` in a stack (one past the last gives zeros).
    pub ids: &'a Buf,
    /// These pairs by their experts, which the kernels made for speed take together (`Pass::moe_plan`; the plain ones go by `ids`).
    pub plan: Option<&'a Plan>,
    pub n: usize,
    pub experts: usize,
    pub topk: usize,
    /// The pairs, one after another, that read the same row of the input: `topk` where it holds the tokens' rows, 1 where it holds the pairs' own.
    pub each: usize,
}

impl Pairs<'_> {
    /// The rows of one expert's matrix in a stack of `rows` rows; or the refusal of numbers that do not divide.
    fn rows(&self, kernel: &str, rows: usize) -> Result<usize> {
        let &Pairs { n, experts, topk, each, .. } = self;
        match experts > 0 && rows > 0 && rows % experts == 0 && topk > 0 && each > 0 && n % each == 0 {
            true => Ok(rows / experts),
            false => err(format!("Metal {kernel}: {n} pairs, {each} a row, over {experts} experts of a stack of {rows} rows")),
        }
    }
}

/// One launch of a product: its kernel, the tokens before it and its own, its groups (by the matrix's rows, by the tokens), their SIMD groups and the bytes of
/// threadgroup memory each takes.
#[derive(Debug, PartialEq)]
struct Cut {
    kernel: String,
    at: usize,
    n: usize,
    groups: (usize, usize),
    wide: usize,
    room: usize,
}

/// How the `tokens` of a product by a matrix of `rows` rows (whole blocks of 64) in `bits` (16: dense) are cut among the kernels. Of a prompt, past `ONE_ORDER`
/// tokens, groups of 128, 64 and 32 go by the kernel of many, or groups of 64 and 32 by the faster one of the same bits where `turns` says that this GPU and
/// this matrix take it. What is left, and every token of a shorter pass, goes by the kernels of one order: which of them is a matter of time alone. Sixteen
/// at a time by `own`, which reads a weight once for them all; what is left over them by `few`, four, two or one at a time, up to `FEW_MOST`, else by one more
/// group of `own`, of eight or of sixteen. The first `written` tokens of a longer pass are rows of replies: cut apart
/// from the prompt's after them, they go by the kernels of one order as well. Without `registers` (`Gpu::registers`) `own` decodes into a tile, which a dense
/// weight pays for from thirteen tokens on; and its group of eight reads eight rows, which the input's buffer has to hold (it holds `held`).
fn cut(registers: bool, turns: bool, bits: u32, rows: usize, tokens: usize, written: usize, held: usize) -> Vec<Cut> {
    let many = Some(turns);
    if tokens <= ONE_ORDER || written == 0 {
        return cut_alike(registers, bits, rows, tokens, held, many.filter(|_| tokens > ONE_ORDER));
    }
    let written = written.min(tokens);
    let mut out = cut_alike(registers, bits, rows, written, held, None);
    out.extend(cut_alike(registers, bits, rows, tokens - written, held - written, many).into_iter().map(|c| Cut { at: written + c.at, ..c }));
    out
}

/// `cut` of tokens that are all rows of replies or all a prompt's: whole groups by a kernel of many where `many` is one (true: `turns`).
fn cut_alike(registers: bool, bits: u32, rows: usize, tokens: usize, held: usize, many: Option<bool>) -> Vec<Cut> {
    let (parts, dense, mut at, mut out) = (parts_of(rows), bits == 16, 0, Vec::new());
    // (`n` tokens by `kernel` in groups of `each`, a group's rows `high`)
    let mut launch = |kernel: String, n: usize, each: usize, high: usize, wide: usize, room: usize| {
        if n > 0 {
            out.push(Cut { kernel, at, n, groups: (rows / high, n.div_ceil(each)), wide, room });
            at += n;
        }
    };
    let mut left = tokens;
    // (a kernel and the tokens of its group)
    let groups = match many {
        None => vec![],
        Some(true) => vec![(format!("turns_{bits}_64"), 64), (format!("turns_{bits}_32"), 32)],
        Some(false) => [4, 2, 1].map(|eights| (format!("many_{bits}_{eights}"), 8 * eights * TILES)).to_vec(),
    };
    for (kernel, each) in groups {
        launch(kernel, left / each * each, each, 64, TILES, 0);
        left %= each;
    }
    // (a part's sums, 64 rows of a group's tokens; a tile of 64 rows and 16 columns, whose place the sums take after it, is as large as those of sixteen)
    let sums = |tokens: usize| parts * 4 * 64 * if registers { tokens } else { 16 };
    let (over, most) = (left % 16, FEW_MOST.iter().find(|f| f.0 == bits).map_or(0, |f| f.1));
    let (few, eight) = match registers {
        true if over <= most => (over, 0),
        true => (0, if over <= 8 { over } else { 0 }),
        false if dense => (if left <= 12 { left } else { 0 }, 0),
        false if over == 8 || (5..8).contains(&over) && tokens - over + 8 <= held => (0, over),
        false => (if over <= 8 { over } else { 0 }, 0),
    };
    launch(format!("own_{bits}_2"), left - few - eight, 16, 64, parts, sums(16));
    launch(format!("own_{bits}_1"), eight, 8, 64, parts, sums(8));
    if dense {
        let each = few.min(4).next_power_of_two();
        launch(format!("few_16_{each}"), few, each, 32, parts, parts * each * 128);
        return out;
    }
    // (three by a group of four; one or two after fours by a launch of their own)
    let fours = if few % 4 == 3 { few } else { few / 4 * 4 };
    launch(format!("few_{bits}_4"), fours, 4, 64, parts, parts * 1024);
    launch(format!("few_{bits}_{}", few - fours), few - fours, few - fours, 64, parts, parts * (few - fours) * 256);
    out
}

/// Groups of 32 threads over `n` values.
pub fn over(n: usize) -> (usize, usize, usize) {
    (n.div_ceil(LANES), 1, 1)
}

/// The product of sizes, or usize::MAX where it does not fit (then no buffer holds it).
pub(super) fn sz(parts: &[usize]) -> usize {
    parts.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).unwrap_or(usize::MAX)
}

/// A count as the kernels' u32.
pub(super) fn u(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error(format!("Metal: a count of {n}, past what a kernel takes")))
}

/// Each buffer (read from byte `at`) holds the bytes the kernel reaches, or the refusal naming it.
pub(super) fn need(kernel: &str, bufs: &[(&Buf, usize, usize, &str)]) -> Result<()> {
    for &(b, at, bytes, what) in bufs {
        if at.checked_add(bytes).is_none_or(|end| end > b.bytes) {
            return err(format!("Metal {kernel}: its {what} needs {bytes} bytes from byte {at}, where its buffer holds {}", b.bytes));
        }
    }
    Ok(())
}

/// The rows a cache of `ctx` positions is made of: a multiple of 8, which is how many positions the attention of a prompt reads at once.
pub fn cache_rows(ctx: usize) -> usize {
    ctx.next_multiple_of(8)
}

/// Each of the positions `run` in `pos` below `ctx` (read on the CPU from the buffer the kernel reads, written before the pass).
pub(super) fn below(pos: &Buf, run: Range<usize>, ctx: usize, kernel: &str) -> Result<()> {
    match pos.read::<u32>()[run].iter().find(|&&p| p as usize >= ctx) {
        Some(p) => err(format!("Metal {kernel}: position {p}, where the cache holds {ctx}")),
        None => Ok(()),
    }
}

/// A dense matrix [rows, cols] of bf16 or f32 values as its kernels read it.
#[derive(Clone, Copy)]
pub struct DenseRef<'a> {
    pub buf: &'a Buf,
    pub bf16: bool,
    pub rows: usize,
    pub cols: usize,
}

impl DenseRef<'_> {
    /// Its buffer held to its shape.
    fn reach(&self, kernel: &str) -> Result<()> {
        if self.rows == 0 || self.cols == 0 {
            return err(format!("Metal {kernel}: a matrix of [{}, {}]", self.rows, self.cols));
        }
        need(kernel, &[(self.buf, 0, sz(&[if self.bf16 { 2 } else { 4 }, self.rows, self.cols]), "weights")])
    }
}

/// The block layouts' numbers (`PackRef::fmt`): six-, five-, four- and three-bit codes, and the exact four-bit ones.
pub const BLOCK_LAYOUTS: [u32; 5] = [6, 5, 4, 3, 13];

/// A pack as the format kernels read it (formats.metal): its three buffers, its format's number (GQ_*: 6, 5, 4, 3 and 13 the block layouts, 2 the
/// tiered layout, 14 the compact one, 12 the 12-bit one), its words, and its shape [rows, cols].
pub struct PackRef<'a> {
    pub data: &'a Buf,
    pub aux: &'a Buf,
    pub base: &'a Buf,
    pub fmt: u32,
    pub words: [u32; 3],
    pub rows: usize,
    pub cols: usize,
    /// Whether a 16-bit float holds each weight as products.metal's `turns` puts it by (`quant::in_halves`).
    pub halves: bool,
}

/// A row-layout pack P [r, c] of `bits` (6, 5, 4) as its kernels read it.
#[derive(Clone, Copy)]
pub struct RowsRef<'a> {
    pub data: &'a Buf,
    pub blocks: &'a Buf,
    pub bits: u32,
    pub r: usize,
    pub c: usize,
}

/// A codebook row pack W [n, c] of `bits` (3, 2) as its kernels read it.
#[derive(Clone, Copy)]
pub struct CbRef<'a> {
    pub codes: &'a Buf,
    pub scales: &'a Buf,
    pub book: &'a Buf,
    pub bits: u32,
    pub n: usize,
    pub c: usize,
}

/// A matrix W [rows, cols] in MLX's affine layout as its kernels read it: `bits` a code (1 to 6, or 8), a scale and a bias a run of `group` columns in the
/// file's float type (`dt`: 0 bf16, 1 f16, 2 f32).
#[derive(Clone, Copy)]
pub struct AfRef<'a> {
    pub codes: &'a Buf,
    pub scales: &'a Buf,
    pub biases: &'a Buf,
    pub bits: u32,
    pub group: usize,
    pub dt: u32,
    pub rows: usize,
    pub cols: usize,
}

/// An affine matrix's buffers held to what its kernels reach over its rows and columns; its layout to the one they read.
fn affine_reach(kernel: &'static str, p: &AfRef) -> Result<()> {
    let AfRef { codes, scales, biases, bits, group, dt, rows, cols } = *p;
    if !matches!(bits, 1..=6 | 8) || dt > 2 || group == 0 || group % 32 != 0 || cols == 0 || cols % group != 0 {
        return err(format!("Metal {kernel}: MLX's layout of {bits} bits in groups of {group} over {cols} columns"));
    }
    let runs = sz(&[if dt == 2 { 4 } else { 2 }, rows, cols / group]);
    need(kernel, &[(codes, 0, sz(&[4, rows, cols / 32, bits as usize]), "codes"), (scales, 0, runs, "scales"), (biases, 0, runs, "biases")])
}

pub use super::takes::{MOE_EXPERTS, MOE_TOPK, PLAIN_EXPERTS};

/// A pack's steps, each of its buffers held to what its format's kernels reach over them: the steps' bytes in `data`; a block layout's scales (128 bytes
/// a pair of steps) in `aux`; a tiered, compact or 12-bit pack's starts ([steps + 1] i32) in `base` (its blocks or runs are read only below `aux`'s
/// length, which the kernels are given). Rows of 64, columns of 16 (32 for the block layouts), steps in 32 bits.
fn pack_reach(kernel: &str, p: &PackRef) -> Result<usize> {
    let (step, blocks) = match p.fmt {
        6 => (768, true),
        5 => (640, true),
        4 | 13 => (512, true),
        3 => (384, true),
        2 => (1280, false),
        14 => (768, false),
        12 => (1536, false),
        f => return err(format!("Metal {kernel}: a pack of the format numbered {f}")),
    };
    if p.rows == 0 || p.rows % 64 != 0 || p.cols == 0 || p.cols % if blocks { 32 } else { 16 } != 0 {
        return err(format!("Metal {kernel}: a pack of [{}, {}]", p.rows, p.cols));
    }
    let steps = sz(&[p.rows / 64, p.cols / 16]);
    u(steps)?;
    u(p.cols)?;
    let mut reach = vec![(p.data, 0, sz(&[steps, step]), "steps")];
    match blocks {
        true => reach.push((p.aux, 0, sz(&[steps / 2, 128]), "scales")),
        false => reach.push((p.base, 0, sz(&[4, steps + 1]), "starts")),
    }
    need(kernel, &reach)?;
    Ok(steps)
}

/// One command buffer's kernels, encoded in order.
pub struct Pass<'g> {
    gpu: &'g Gpu,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Its encoding ended (`commit`): a pass dropped before (a launch refused, an error on the way) ends it and commits nothing.
    ended: bool,
    /// Its launches run together now (`beside`).
    beside: bool,
    /// The first tokens of its products that are rows of replies being written (`Pass::written`).
    written: usize,
    /// Every token computed as a reply's row is, a prompt's too (`Pass::exact`).
    exact: bool,
}

/// A pass the GPU was given (`Pass::commit`): it runs after those given before it, while the host goes on.
pub struct Flying {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The most it is waited for (`Gpu::set_deadline`).
    most: std::time::Duration,
}

// SAFETY: a committed command buffer is read alone (its status, its error), which Metal allows from any thread.
unsafe impl Send for Flying {}
unsafe impl Sync for Flying {}

impl Flying {
    /// Its end waited for: every kernel's writes are in its buffers when this returns. The status is read until the buffer is done or has failed, or
    /// `within` is over. A pass that failed or did not end in time is a lost device (`lost`): its kernels may still write what it was given, so nothing
    /// that ran it is to be used again.
    pub fn wait(&self, within: std::time::Duration) -> Result<()> {
        let (t0, deadline) = (std::time::Instant::now(), within.min(self.most));
        loop {
            match self.cmd.status() {
                MTLCommandBufferStatus::Completed => return Ok(()),
                MTLCommandBufferStatus::Error => {
                    let why = self.cmd.error().map_or_else(|| "no error said".to_string(), |e| e.localizedDescription().to_string());
                    return Err(lost(format!("a pass failed: {why}")));
                }
                _ if t0.elapsed() >= deadline => {
                    return Err(lost(format!("a pass did not end within {:.3} s (a kernel that does not finish)", deadline.as_secs_f64())));
                }
                _ => std::thread::sleep(std::time::Duration::from_micros(50)),
            }
        }
    }
}

/// The longest a pass is waited for: past it the pass is an error (a kernel that does not end), never a hang.
pub const DEADLINE: std::time::Duration = std::time::Duration::from_secs(120);

/// The Apple GPU's error after which nothing that ran on it is used again: a sticky device error (`ffi::Error::sticky`), which a server takes as a lost
/// device (it fails its requests, says so, and ends itself for the service to start the model again), as it takes a lost CUDA context.
pub fn lost(what: impl std::fmt::Display) -> Error {
    Error::of(crate::ffi::Kind::Device { status: 0, sticky: true }, format!("the Apple GPU (Metal): {what}"))
}

impl Gpu {
    /// The most every later pass is waited for, below its own deadline: a check's, to make a pass time out.
    pub fn set_deadline(&self, d: std::time::Duration) {
        self.deadline_us.store(d.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if !self.ended {
            // (encoding ended, the command buffer never committed: Metal lets it go unrun)
            self.enc.endEncoding();
        }
    }
}

impl Pass<'_> {
    /// The first `rows` tokens of the pass's products are each the next one of a reply, what comes after them a prompt's: those rows are added in the one order
    /// (`ONE_ORDER`) however long the prompt's part is, so a reply's products have the same bits whatever is read beside it.
    pub fn written(&mut self, rows: usize) {
        self.written = rows;
    }

    /// Exact replies (`--exact-replies`): every token of the pass is computed by the kernels a reply's row takes and cut as its own position says, a prompt's
    /// tokens too, so that no bit of it turns on which tokens are read with it, however a prompt is cut.
    pub fn exact(&mut self, on: bool) {
        self.exact = on;
    }

    /// The launches `f` makes run together: none of them reads or writes what another writes. What is launched after them reads what they all wrote.
    pub fn beside(&mut self, f: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if self.beside {
            return f(self);
        }
        self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.beside = true;
        let r = f(self);
        self.beside = false;
        r
    }

    /// Kernel `name` on `groups` (x, y, z) groups of `LANES` threads, its arguments bound at indices 0, 1, ... in order. Kernels of a pass run one after
    /// another (a barrier before each, but for those `beside` one another), so each reads what the ones before it wrote. Private: a Metal kernel checks
    /// no bound, so every launch goes through one of the checked launchers below, which hold each buffer to the sizes the kernel's loops reach.
    pub(super) fn run(&mut self, name: &str, args: &[Arg], groups: (usize, usize, usize)) -> Result<()> {
        self.run_wide(name, args, groups, 1)
    }

    /// `run` with groups of `wide` SIMD groups of `LANES` threads each.
    fn run_wide(&mut self, name: &str, args: &[Arg], groups: (usize, usize, usize), wide: usize) -> Result<()> {
        self.run_with(name, args, groups, wide, 0)
    }

    /// `run_wide` with `shared` bytes of threadgroup memory a group of the launch's own size, where the kernel takes some.
    fn run_with(&mut self, name: &str, args: &[Arg], groups: (usize, usize, usize), wide: usize, shared: usize) -> Result<()> {
        let p = self.gpu.pipes.get(name).ok_or_else(|| Error(format!("Metal: no kernel {name}")))?;
        let (x, y, z) = groups;
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        if p.maxTotalThreadsPerThreadgroup() < wide * LANES {
            return err(format!("Metal: kernel {name} takes {} threads in a group, fewer than {}", p.maxTotalThreadsPerThreadgroup(), wide * LANES));
        }
        let (shared, own, most) = (shared.next_multiple_of(16), p.staticThreadgroupMemoryLength(), self.gpu.device.maxThreadgroupMemoryLength());
        if own.saturating_add(shared) > most {
            return err(format!("Metal: kernel {name} takes {} bytes of threadgroup memory in a group, where the GPU has {most}", own.saturating_add(shared)));
        }
        if !self.beside {
            self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        self.enc.setComputePipelineState(p);
        for (i, a) in args.iter().enumerate() {
            // SAFETY: the buffers outlive the pass (the command buffer holds its own reference to each until it completes); the constants are copied
            // now; the launchers below have held every buffer to the bytes the kernel reads and writes.
            unsafe {
                match a {
                    Arg::B(b) => self.enc.setBuffer_offset_atIndex(Some(&b.raw), 0, i),
                    Arg::At(b, off) => self.enc.setBuffer_offset_atIndex(Some(&b.raw), *off, i),
                    Arg::U32(v) => self.enc.setBytes_length_atIndex(NonNull::from(v).cast(), 4, i),
                    Arg::F32(v) => self.enc.setBytes_length_atIndex(NonNull::from(v).cast(), 4, i),
                    Arg::Words(v) => self.enc.setBytes_length_atIndex(NonNull::from(*v).cast(), 4 * v.len(), i),
                }
            }
        }
        if shared > 0 {
            // SAFETY: index 0 is the one threadgroup argument of the kernels that take one.
            unsafe { self.enc.setThreadgroupMemoryLength_atIndex(shared, 0) };
        }
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: x, height: y, depth: z }, MTLSize { width: wide * LANES, height: 1, depth: 1 });
        Ok(())
    }

    /// The products made for speed (products.metal) of `m`'s whole blocks of 64 rows: y [tokens, m.rows] = x [tokens, m.cols] times m turned, by the launches
    /// `cut` says, together. The caller has held every buffer to these numbers.
    fn fast_product(&mut self, x: &Buf, m: &Fast, y: &Buf, tokens: usize) -> Result<()> {
        let written = if self.exact { tokens } else { self.written };
        let launches = cut(self.gpu.registers, self.gpu.registers && m.halves, m.bits, m.rows, tokens, written, x.bytes / (4 * m.cols));
        self.beside(|p| {
            launches.iter().try_for_each(|&Cut { ref kernel, at, n, groups, wide, room }| {
                let a = [
                    Arg::At(x, 4 * at * m.cols),
                    Arg::At(m.data, m.data_at),
                    Arg::At(m.scales, m.scales_at),
                    Arg::At(y, 4 * at * m.stride),
                    Arg::U32(u(m.cols)?),
                    Arg::U32(u(m.stride)?),
                    Arg::U32(u(n)?),
                ];
                p.run_with(kernel, &a, (groups.0, groups.1, 1), wide, room)
            })
        })
    }

    /// y [tokens, rows] = x [tokens, cols] w^T, w [rows, cols] of bf16 (`bf16`) or f32 values.
    pub fn matmul(&mut self, x: &Buf, w: &Buf, bf16: bool, y: &Buf, rows: usize, cols: usize, tokens: usize) -> Result<()> {
        let e = if bf16 { 2 } else { 4 };
        need("matmul", &[(x, 0, sz(&[4, tokens, cols]), "input"), (w, 0, sz(&[e, rows, cols]), "weights"), (y, 0, sz(&[4, tokens, rows]), "output")])?;
        // (the rows in whole blocks of 64 by the products made for speed, where the columns are theirs: the rows left, every row otherwise, by the plain one)
        let fast = if bf16 && cols % 16 == 0 { rows / 64 * 64 } else { 0 };
        if fast > 0 {
            self.fast_product(x, &Fast { bits: 16, data: w, data_at: 0, scales: w, scales_at: 0, rows: fast, cols, stride: rows, halves: false }, y, tokens)?;
        }
        if fast == rows {
            return Ok(());
        }
        let k = if bf16 { "matmul_bf16" } else { "matmul_f32" };
        self.run(k, &[Arg::B(x), Arg::At(w, e * fast * cols), Arg::At(y, 4 * fast), Arg::U32(u(cols)?), Arg::U32(u(rows)?)], (rows - fast, tokens, 1))
    }

    /// The experts' products made for speed (products.metal) of the stack `m` of every expert's matrix, `rows` rows each, whole blocks of 64: the pairs of
    /// one expert together, by their plan. A pair's products have the same bits whichever are beside it. The caller has held every buffer to these numbers.
    fn fast_gather(&mut self, x: &Buf, m: &Fast, rows: usize, y: &Buf, of: &Pairs) -> Result<()> {
        let &Pairs { plan, n, experts, topk, each, .. } = of;
        let Some(plan) = plan else {
            return err(format!("Metal gather: {n} pairs over {experts} experts without a plan"));
        };
        let held = *plan.held.lock().unwrap();
        if held != (n, experts) {
            return err(format!("Metal gather: {n} pairs over {experts} experts by a plan of {} over {}", held.0, held.1));
        }
        let mut a = vec![Arg::B(x), Arg::B(m.data), Arg::B(m.scales), Arg::B(y)];
        for v in [m.cols, rows, each, experts] {
            a.push(Arg::U32(u(v)?));
        }
        a.extend([Arg::B(&plan.list), Arg::B(&plan.runs)]);
        // (a token's experts are each another, so no run has more pairs than there are tokens)
        let (runs, most) = (plan_runs(n, experts), n.div_ceil(topk));
        self.beside(|p| {
            p.run_with(&format!("experts_{}_{FEW_PAIRS}", m.bits), &a, (rows / 64, runs, 1), EXPERT_PARTS, EXPERT_PARTS * FEW_PAIRS * 4 * 64)?;
            match most > FEW_PAIRS {
                true => {
                    p.run_with(&format!("experts_{}_{RUN}", m.bits), &a, (rows / 64, runs, 1), EXPERT_PARTS, EXPERT_PARTS * RUN_ROOM[p.gpu.registers as usize])
                }
                false => Ok(()),
            }
        })
    }

    /// The experts' gather over a dense stack w [experts O, cols] of bf16 or f32 values: y [pairs, O], each pair its row of x times its expert's matrix
    /// turned (`Pairs`).
    pub fn gather(&mut self, x: &Buf, w: &DenseRef, y: &Buf, of: &Pairs) -> Result<()> {
        let (o, &Pairs { ids, n, experts, each, .. }) = (of.rows("gather", w.rows)?, of);
        w.reach("gather")?;
        need("gather", &[(x, 0, sz(&[4, n / each, w.cols]), "input"), (ids, 0, sz(&[4, n]), "experts"), (y, 0, sz(&[4, n, o]), "output")])?;
        if w.bf16 && w.cols % 16 == 0 && o % 64 == 0 {
            let m = Fast { bits: 16, data: w.buf, data_at: 0, scales: w.buf, scales_at: 0, rows: w.rows, cols: w.cols, stride: o, halves: false };
            return self.fast_gather(x, &m, o, y, of);
        }
        let a = [Arg::B(x), Arg::B(w.buf), Arg::B(y), Arg::B(ids), Arg::U32(u(w.cols)?), Arg::U32(u(o)?), Arg::U32(u(experts)?), Arg::U32(u(each)?)];
        self.run(if w.bf16 { "gather_bf16" } else { "gather_f32" }, &a, (o, n, 1))
    }

    /// The rows of the dense embedding w [rows, cols] of the `n` tokens in `tokens`, each times `scale`: x [n, cols].
    pub fn embed(&mut self, tokens: &Buf, w: &DenseRef, x: &Buf, n: usize, scale: f32) -> Result<()> {
        w.reach("embed")?;
        need("embed", &[(tokens, 0, sz(&[4, n]), "tokens"), (x, 0, sz(&[4, n, w.cols]), "output")])?;
        let a = [Arg::B(tokens), Arg::B(w.buf), Arg::B(x), Arg::U32(u(w.cols)?), Arg::U32(u(w.rows)?), Arg::F32(scale)];
        self.run(if w.bf16 { "embed_bf16" } else { "embed_f32" }, &a, (w.cols.div_ceil(LANES), n, 1))
    }

    /// The RMS norm of `rows` rows of `dim` values of x (from byte `at`) into y (from byte `to`), weight w [dim], mode as the kernel's.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(&mut self, x: &Buf, at: usize, w: &Buf, y: &Buf, to: usize, dim: usize, rows: usize, eps: f32, mode: u32) -> Result<()> {
        need("rms_norm", &[(x, at, sz(&[4, dim, rows]), "input"), (w, 0, sz(&[4, dim]), "weight"), (y, to, sz(&[4, dim, rows]), "output")])?;
        let a = [Arg::At(x, at), Arg::B(w), Arg::At(y, to), Arg::U32(u(dim)?), Arg::F32(eps), Arg::U32(mode)];
        self.run_wide("rms_norm", &a, (rows, 1, 1), norm_parts(dim).min(self.gpu.widest("rms_norm")?))
    }

    /// out = silu(g) u, n values.
    pub fn silu_mul(&mut self, g: &Buf, up: &Buf, out: &Buf, n: usize) -> Result<()> {
        need("silu_mul", &[(g, 0, sz(&[4, n]), "gate"), (up, 0, sz(&[4, n]), "up"), (out, 0, sz(&[4, n]), "output")])?;
        self.run("silu_mul", &[Arg::B(g), Arg::B(up), Arg::B(out), Arg::U32(u(n)?)], over(n))
    }

    /// x += s o, n values.
    pub fn add_scaled(&mut self, x: &Buf, o: &Buf, n: usize, s: f32) -> Result<()> {
        need("add_scaled", &[(x, 0, sz(&[4, n]), "stream"), (o, 0, sz(&[4, n]), "output")])?;
        self.run("add_scaled", &[Arg::B(x), Arg::B(o), Arg::U32(u(n)?), Arg::F32(s)], over(n))
    }

    /// The rotary of `heads` heads of `hd` values of each of the tokens `rows` of x, `dim` of each head from its `at`th on (`inv` [dim / 2]), to the positions
    /// in `pos`; or, for a sequence with pictures, to the three a place of the sequence has (`Three`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &mut self,
        x: &Buf,
        pos: &Buf,
        inv: &Buf,
        (heads, hd, at): (usize, usize, usize),
        dim: usize,
        style: u32,
        af: f32,
        rows: Range<usize>,
        three: Option<Three>,
    ) -> Result<()> {
        if at.checked_add(dim).is_none_or(|end| end > hd) || dim % 2 != 0 || style > 3 {
            return err(format!("Metal rope: a rotary of {dim} values from the {at}th on in heads of {hd}, in pairs of style {style}"));
        }
        let (tokens, xa, pa) = (rows.len(), sz(&[4, rows.start, heads, hd]), sz(&[4, rows.start]));
        need(
            "rope",
            &[(x, xa, sz(&[4, tokens, heads, hd]), "values"), (pos, pa, sz(&[4, tokens]), "positions"), (inv, 0, sz(&[4, (dim / 2)]), "frequencies")],
        )?;
        let mut a = vec![
            Arg::At(x, xa + 4 * at),
            Arg::At(pos, pa),
            Arg::B(inv),
            Arg::U32(u(heads)?),
            Arg::U32(u(hd)?),
            Arg::U32(u(dim)?),
            Arg::U32(style),
            Arg::F32(af),
        ];
        let Some(t) = three else { return self.run("rope", &a, (heads, tokens, 1)) };
        t.held(dim)?;
        below(pos, rows, t.ctx, "rope_three")?;
        a.extend([Arg::B(t.turns), Arg::B(t.axis)]);
        self.run("rope_three", &a, (heads, tokens, 1))
    }

    /// The tokens of a batch of `n` that an earlier pass chose, taken on the GPU: token[i] = chosen[after[i]] where after[i] is one of that pass's `rows`
    /// head rows; the others stay the host's.
    pub fn take_chosen(&mut self, token: &Buf, after: &Buf, n: usize, chosen: &Buf, rows: usize) -> Result<()> {
        need("take_chosen", &[(token, 0, sz(&[4, n]), "tokens"), (after, 0, sz(&[4, n]), "rows"), (chosen, 0, sz(&[4, rows]), "choices")])?;
        self.run("take_chosen", &[Arg::B(token), Arg::B(after), Arg::B(chosen), Arg::U32(u(n)?), Arg::U32(u(rows)?)], over(n))
    }

    /// The largest logit of each of `rows` rows of a head's products z [rows, width] over its first `vocab` entries, and the first entry that has it, by the
    /// head's rule (`HeadRule`).
    pub fn largest(&mut self, z: &Buf, chosen: &Buf, logit: &Buf, rows: usize, width: usize, vocab: usize, rule: HeadRule) -> Result<()> {
        if vocab > width {
            return err(format!("Metal largest: {vocab} entries of rows of {width}"));
        }
        need("largest", &[(z, 0, sz(&[4, rows, width]), "logits"), (chosen, 0, sz(&[4, rows]), "choices"), (logit, 0, sz(&[4, rows]), "largest")])?;
        let HeadRule { rounds, scale, masked } = rule;
        let a = [
            Arg::B(z),
            Arg::B(chosen),
            Arg::B(logit),
            Arg::U32(u(width)?),
            Arg::U32(u(vocab)?),
            Arg::U32(rounds),
            Arg::F32(scale),
            Arg::U32(masked.0),
            Arg::U32(masked.1),
            Arg::F32(crate::runtime::kinds::Head::MASKED),
        ];
        self.run_wide("largest", &a, (rows, 1, 1), PARTS)
    }

    /// Rows of `width` values of src (one a token, the tokens `run` of the batch) into their sequence's cache of `ctx` rows at the tokens' positions (`pos`,
    /// each held below `ctx`), two bytes a value there (bf16).
    pub fn kv_store(&mut self, src: &Buf, cache: &Buf, pos: &Buf, width: usize, run: Range<usize>, ctx: usize) -> Result<()> {
        let (n, sa, pa) = (run.len(), sz(&[4, run.start, width]), sz(&[4, run.start]));
        need("kv_store", &[(src, sa, sz(&[4, n, width]), "rows"), (cache, 0, sz(&[2, ctx, width]), "cache"), (pos, pa, sz(&[4, n]), "positions")])?;
        below(pos, run, ctx, "kv_store")?;
        self.run("kv_store", &[Arg::At(src, sa), Arg::B(cache), Arg::At(pos, pa), Arg::U32(u(width)?), Arg::U32(u(ctx)?)], (n, 1, 1))
    }

    /// Causal attention of the tokens `run` of the batch, at rising positions of one sequence, over its caches of `ctx` positions (each token's below it): `heads`
    /// query heads over `kv` key heads (heads a multiple of kv), heads of `hd` (values `vd`, at most 256), under a window (0: every position) and with a
    /// learned sink a head where given. The tokens in eights go by the kernel of a prompt's, what is left of them by that of a few.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: &Buf,
        kc: &Buf,
        vc: &Buf,
        out: &Buf,
        pos: &Buf,
        shape: AttnShape,
        run: Range<usize>,
        ctx: usize,
        window: usize,
        sinks: Option<&Buf>,
    ) -> Result<()> {
        let AttnShape { heads, kv, hd, vd, scale } = shape;
        if heads == 0 || kv == 0 || hd == 0 || vd == 0 || heads % kv != 0 || vd > 256 {
            return err(format!("Metal attention: {heads} query heads over {kv} key heads of {hd} (values {vd})"));
        }
        let (n, at) = (run.len(), run.start);
        let (qa, oa, pa) = (sz(&[4, at, heads, hd]), sz(&[4, at, heads, vd]), sz(&[4, at]));
        // (the kernel of a prompt's tokens reads eight positions at a time: a cache that ends inside eight holds them all, `cache_rows`)
        let eights = if super::in_eights(hd, vd) && !self.exact { n / 8 * 8 } else { 0 };
        let width = if hd.max(vd) <= 64 { 8 } else { 16 };
        let rows = if eights > 0 { cache_rows(ctx) } else { ctx };
        need(
            "attention",
            &[
                (q, qa, sz(&[4, n, heads, hd]), "queries"),
                (kc, 0, sz(&[2, rows, kv, hd]), "keys"),
                (vc, 0, sz(&[2, rows, kv, vd]), "values"),
                (out, oa, sz(&[4, n, heads, vd]), "output"),
                (pos, pa, sz(&[4, n]), "positions"),
                (sinks.unwrap_or(pos), 0, if sinks.is_some() { sz(&[4, heads]) } else { 0 }, "sinks"),
            ],
        )?;
        below(pos, run, ctx, "attention")?;
        if pos.read::<u32>()[at..at + n].windows(2).any(|w| w[1] <= w[0]) {
            return err("Metal attention: a run of tokens whose positions do not rise");
        }
        let sizes = [heads, kv, hd, vd].map(u);
        let [h, k, hdw, vdw] = sizes;
        let (h, k, hdw, vdw) = (h?, k?, hdw?, vdw?);
        // (each launch: its kernel, the tokens before it, its groups, their SIMD groups and memory, the query heads of each key head before its own)
        let pairs = eights / 16 * 16;
        let mut launches = vec![
            (format!("attention_many_{width}_2"), 0, (pairs / 16, heads), 1, 0, 0, 0),
            (format!("attention_many_{width}_1"), pairs, ((eights - pairs) / 8, heads), 1, 0, 0, 0),
        ];
        let (places, a_key) = (&pos.read::<u32>()[at..at + n], heads / kv);
        let (least, mut skip) = (super::heads_by_matrices(&self.gpu.name, hd.max(vd)), 0);
        while skip < a_key {
            // (heads whose widths are whole eights are the rows of a matrix, where they are enough of them to pay for its eight)
            let left = (a_key - skip).min(super::HEADS_AT_ONCE[0]);
            let (name, some) = match self.gpu.registers && super::in_eights(hd, vd) && left >= least {
                true => (format!("attention_heads_{width}"), left),
                false => {
                    let some = super::HEADS_AT_ONCE.into_iter().find(|&h| h <= left).unwrap_or(1);
                    (format!("attention_few_{some}"), some)
                }
            };
            let widest = self.gpu.widest(&name)?;
            // (the parts of a token whose last position is `p`; those of the run's last token for all of it, or each token's own where replies are exact)
            let parts = |p: u32| super::attention_parts(kv, some, vd, if window == 0 { p as usize + 1 } else { window.min(p as usize + 1) }).min(widest);
            let mut from = eights;
            while from < n {
                let wide = parts(if self.exact { places[from] } else { places[n - 1] });
                let to = if self.exact { from + places[from..].iter().take_while(|&&p| parts(p) == wide).count() } else { n };
                launches.push((name.clone(), from, (kv, to - from), wide, 4 * wide * some * vd, skip, some));
                from = to;
            }
            skip += some;
        }
        self.beside(|p| {
            launches.iter().filter(|l| l.2 .0 > 0 && l.2 .1 > 0).try_for_each(|&(ref kernel, from, groups, wide, shared, skip, some)| {
                let a = [
                    Arg::At(q, qa + sz(&[4, from, heads, hd])),
                    Arg::B(kc),
                    Arg::B(vc),
                    Arg::At(out, oa + sz(&[4, from, heads, vd])),
                    Arg::At(pos, pa + 4 * from),
                    Arg::U32(h),
                    Arg::U32(k),
                    Arg::U32(hdw),
                    Arg::U32(vdw),
                    Arg::F32(scale),
                    Arg::U32(u(ctx)?),
                    Arg::U32(u(window)?),
                    Arg::B(sinks.unwrap_or(pos)),
                    Arg::U32(sinks.is_some() as u32),
                    Arg::U32(u(skip)?),
                    Arg::U32(u(some)?),
                ];
                p.run_with(kernel, &a, (groups.0, groups.1, 1), wide, shared)
            })
        })
    }

    /// The format kernels' launches (formats.metal): each holds the pack's buffers to the bytes its shape's steps reach (`pack_reach`), the
    /// activations and the output to the rows, columns and tokens, before the kernel runs. A tiered block or a 12-bit run is read only below the aux
    /// buffer's own length, which the launch passes (not a number from the file).
    pub fn gq_product(&mut self, x: &Buf, p: &PackRef, y: &Buf, tokens: usize, row0: usize, n: usize) -> Result<()> {
        pack_reach("gq_product", p)?;
        if row0 % 64 != 0 || n % 64 != 0 || row0.checked_add(n).is_none_or(|e| e > p.rows) {
            return err(format!("Metal gq_product: rows {row0} to {} of a pack of {}", row0.saturating_add(n), p.rows));
        }
        need("gq_product", &[(x, 0, sz(&[4, tokens, p.cols]), "input"), (y, 0, sz(&[4, tokens, n]), "output")])?;
        if matches!(p.fmt, 4..=6) {
            // (a step's bytes and a pair of steps' scales, by which a part's first row is found)
            let (step, first) = (128 * p.fmt as usize, row0 / 64 * (p.cols / 16));
            let (data_at, scales_at) = (first * step, first / 2 * 128);
            let m = Fast { bits: p.fmt, data: p.data, data_at, scales: p.aux, scales_at, rows: n, cols: p.cols, stride: n, halves: p.halves };
            return self.fast_product(x, &m, y, tokens);
        }
        let a = [
            Arg::B(x),
            Arg::B(p.data),
            Arg::B(p.aux),
            Arg::B(p.base),
            Arg::B(y),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(n)?),
            Arg::U32(u(tokens)?),
            Arg::U32(p.fmt),
            Arg::U32(u(p.aux.bytes)?),
            Arg::U32(p.words[0]),
            Arg::U32(p.words[1]),
            Arg::U32(p.words[2]),
            Arg::U32(u(row0 / 64)?),
        ];
        self.run("gq_product", &a, (n / 64, tokens.div_ceil(8), 1))
    }

    /// The rows of the embedding `p`, a pack in a block layout, of the `n` tokens in `tokens`, each times `scale`: x [n, cols].
    pub fn gq_embed(&mut self, tokens: &Buf, p: &PackRef, x: &Buf, n: usize, scale: f32) -> Result<()> {
        pack_reach("gq_embed", p)?;
        if !BLOCK_LAYOUTS.contains(&p.fmt) {
            return err("Metal gq_embed: an embedding in a layout that is not a block one");
        }
        need("gq_embed", &[(tokens, 0, sz(&[4, n]), "tokens"), (x, 0, sz(&[4, n, p.cols]), "output")])?;
        let a = [
            Arg::B(tokens),
            Arg::B(p.data),
            Arg::B(p.aux),
            Arg::B(x),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(p.rows)?),
            Arg::U32(p.fmt),
            Arg::U32(p.words[0]),
            Arg::F32(scale),
        ];
        self.run("gq_embed", &a, (p.cols / 32, n, 1))
    }

    /// The pack decoded to bf16 into out [rows, cols].
    pub fn gq_unpack(&mut self, p: &PackRef, out: &Buf) -> Result<()> {
        let steps = pack_reach("gq_unpack", p)?;
        need("gq_unpack", &[(out, 0, sz(&[2, p.rows, p.cols]), "output")])?;
        let a = [
            Arg::B(p.data),
            Arg::B(p.aux),
            Arg::B(p.base),
            Arg::B(out),
            Arg::U32(u(p.cols)?),
            Arg::U32(p.fmt),
            Arg::U32(u(p.aux.bytes)?),
            Arg::U32(p.words[0]),
            Arg::U32(p.words[1]),
            Arg::U32(p.words[2]),
        ];
        self.run("gq_unpack", &a, (steps, 1, 1))
    }

    /// The plan of the products of `n` pairs whose experts are `ids`, of `experts`: what `Pairs` takes those that chose one expert together by.
    pub fn moe_plan(&mut self, ids: &Buf, plan: &Plan, n: usize, experts: usize) -> Result<()> {
        if experts == 0 || experts > MOE_EXPERTS {
            return err(format!("Metal moe_plan: {experts} experts (at most {MOE_EXPERTS})"));
        }
        let runs = plan_runs(n, experts);
        need("moe_plan", &[(ids, 0, sz(&[4, n]), "experts"), (&plan.list, 0, sz(&[4, n]), "list"), (&plan.runs, 0, sz(&[12, runs]), "runs")])?;
        let a = [Arg::B(ids), Arg::B(&plan.list), Arg::B(&plan.runs), Arg::U32(u(n)?), Arg::U32(u(experts)?), Arg::U32(u(runs)?)];
        self.run_with("moe_plan", &a, (1, 1, 1), 1, 4 * (experts + 1))?;
        plan.made(n, experts);
        Ok(())
    }

    /// The experts' gather: y [pairs, rows / experts], each pair its row of x times its expert's matrix turned (`Pairs`); the layouts of six, five and four
    /// bits by the kernels made for speed (`fast_gather`).
    pub fn gq_gather(&mut self, x: &Buf, p: &PackRef, y: &Buf, of: &Pairs) -> Result<()> {
        pack_reach("gq_gather", p)?;
        let (o, &Pairs { ids, n, experts, each, .. }) = (of.rows("gq_gather", p.rows)?, of);
        if o % 64 != 0 {
            return err(format!("Metal gq_gather: an expert of {o} rows, not whole row blocks of 64"));
        }
        need("gq_gather", &[(x, 0, sz(&[4, n / each, p.cols]), "input"), (ids, 0, sz(&[4, n]), "experts"), (y, 0, sz(&[4, n, o]), "output")])?;
        if matches!(p.fmt, 4..=6) {
            let m = Fast { bits: p.fmt, data: p.data, data_at: 0, scales: p.aux, scales_at: 0, rows: p.rows, cols: p.cols, stride: o, halves: p.halves };
            return self.fast_gather(x, &m, o, y, of);
        }
        let a = [
            Arg::B(x),
            Arg::B(p.data),
            Arg::B(p.aux),
            Arg::B(p.base),
            Arg::B(y),
            Arg::B(ids),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(o)?),
            Arg::U32(u(experts)?),
            Arg::U32(u(each)?),
            Arg::U32(p.fmt),
            Arg::U32(u(p.aux.bytes)?),
            Arg::U32(p.words[0]),
            Arg::U32(p.words[1]),
            Arg::U32(p.words[2]),
        ];
        self.run("gq_gather", &a, (o / 64, n, 1))
    }

    /// A row-layout pack P [r, c] (`bits` 6, 5 or 4): y [tokens, c] = x [tokens, r] P (`product`), or P decoded to bf16 into out [r, c].
    pub fn gq_rows(&mut self, p: &RowsRef, x: Option<(&Buf, &Buf, usize)>, out: Option<&Buf>) -> Result<()> {
        let RowsRef { data, blocks, bits, r, c } = *p;
        if !(4..=6).contains(&bits) || c == 0 || c % 32 != 0 {
            return err(format!("Metal gq_rows: a row layout of {bits} bits and {c} columns"));
        }
        let stride = glyd_gpu::pack::rows_stride(bits, c);
        need("gq_rows", &[(data, 0, sz(&[r, stride]), "rows"), (blocks, 0, sz(&[2, r, c / 32]), "scales")])?;
        if let Some(out) = out {
            need("gq_rows_unpack", &[(out, 0, sz(&[2, r, c]), "output")])?;
            let a = [Arg::B(data), Arg::B(blocks), Arg::B(out), Arg::U32(u(c)?), Arg::U32(bits), Arg::U32(u(stride)?)];
            self.run("gq_rows_unpack", &a, (c / 32, r, 1))?;
        }
        if let Some((x, y, tokens)) = x {
            need("gq_rows_product", &[(x, 0, sz(&[4, tokens, r]), "input"), (y, 0, sz(&[4, tokens, c]), "output")])?;
            let a = [Arg::B(x), Arg::B(data), Arg::B(blocks), Arg::B(y), Arg::U32(u(r)?), Arg::U32(u(c)?), Arg::U32(bits), Arg::U32(u(stride)?)];
            self.run("gq_rows_product", &a, (c / 32, tokens, 1))?;
        }
        Ok(())
    }

    /// The experts' gather of a row layout: P [r, c] the packs of `of.experts` experts one after another; y [pairs, c], each pair its row of x times its
    /// expert's pack [r / experts, c].
    pub fn gq_rows_gather(&mut self, x: &Buf, p: &RowsRef, y: &Buf, of: &Pairs) -> Result<()> {
        let RowsRef { data, blocks, bits, r, c } = *p;
        if !(4..=6).contains(&bits) || c == 0 || c % 32 != 0 {
            return err(format!("Metal gq_rows_gather: a row layout of {bits} bits and {c} columns"));
        }
        let (stride, inputs) = (glyd_gpu::pack::rows_stride(bits, c), of.rows("gq_rows_gather", r)?);
        let &Pairs { ids, n, experts, each, .. } = of;
        need(
            "gq_rows_gather",
            &[
                (data, 0, sz(&[r, stride]), "rows"),
                (blocks, 0, sz(&[2, r, c / 32]), "scales"),
                (x, 0, sz(&[4, n / each, inputs]), "input"),
                (ids, 0, sz(&[4, n]), "experts"),
                (y, 0, sz(&[4, n, c]), "output"),
            ],
        )?;
        let a = [
            Arg::B(x),
            Arg::B(data),
            Arg::B(blocks),
            Arg::B(y),
            Arg::B(ids),
            Arg::U32(u(inputs)?),
            Arg::U32(u(c)?),
            Arg::U32(bits),
            Arg::U32(u(stride)?),
            Arg::U32(u(experts)?),
            Arg::U32(u(each)?),
        ];
        self.run("gq_rows_gather", &a, (c / 32, n, 1))
    }

    /// A codebook row pack W [n, c] (`bits` 3 or 2): y = x W^T (x [tokens, c], y [tokens, n]), or turned y = x W (x [tokens, n], y [tokens, c]);
    /// or W decoded to f32 into out [n, c].
    pub fn gq_cb(&mut self, p: &CbRef, x: Option<(&Buf, &Buf, usize, bool)>, out: Option<&Buf>) -> Result<()> {
        let CbRef { codes, scales, book, bits, n, c } = *p;
        if !(2..=3).contains(&bits) || c == 0 || c % 32 != 0 {
            return err(format!("Metal gq_cb: a codebook layout of {bits} bits and {c} columns"));
        }
        need(
            "gq_cb",
            &[(codes, 0, sz(&[n, c, bits as usize]) / 8, "codes"), (scales, 0, sz(&[2, n, c / 32]), "scales"), (book, 0, sz(&[2, n, 1 << bits]), "codebooks")],
        )?;
        if let Some(out) = out {
            need("gq_cb_decode", &[(out, 0, sz(&[4, n, c]), "output")])?;
            let a = [Arg::B(codes), Arg::B(scales), Arg::B(book), Arg::B(out), Arg::U32(u(c)?), Arg::U32(bits)];
            self.run("gq_cb_decode", &a, (c / 32, n, 1))?;
        }
        if let Some((x, y, tokens, turned)) = x {
            let (i, o) = if turned { (n, c) } else { (c, n) };
            need("gq_cb_product", &[(x, 0, sz(&[4, tokens, i]), "input"), (y, 0, sz(&[4, tokens, o]), "output")])?;
            let a =
                [Arg::B(x), Arg::B(codes), Arg::B(scales), Arg::B(book), Arg::B(y), Arg::U32(u(n)?), Arg::U32(u(c)?), Arg::U32(bits), Arg::U32(turned as u32)];
            self.run("gq_cb_product", &a, if turned { (c / 32, tokens, 1) } else { (n, tokens, 1) })?;
        }
        Ok(())
    }

    /// The rows of the MLX affine embedding `p` of the `n` tokens in `tokens`, each times `scale`: x [n, cols].
    pub fn gq_affine_embed(&mut self, tokens: &Buf, p: &AfRef, x: &Buf, n: usize, scale: f32) -> Result<()> {
        affine_reach("gq_affine_embed", p)?;
        need("gq_affine_embed", &[(tokens, 0, sz(&[4, n]), "tokens"), (x, 0, sz(&[4, n, p.cols]), "output")])?;
        let a = [
            Arg::B(tokens),
            Arg::B(p.codes),
            Arg::B(p.scales),
            Arg::B(p.biases),
            Arg::B(x),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(p.rows)?),
            Arg::U32(p.bits),
            Arg::U32(u(p.group)?),
            Arg::U32(p.dt),
            Arg::F32(scale),
        ];
        self.run("gq_affine_embed", &a, (p.cols / 32, n, 1))
    }

    /// y [tokens, rows] = x [tokens, cols] times the MLX affine matrix `p` turned.
    pub fn gq_affine_product(&mut self, x: &Buf, p: &AfRef, y: &Buf, tokens: usize) -> Result<()> {
        affine_reach("gq_affine_product", p)?;
        need("gq_affine_product", &[(x, 0, sz(&[4, tokens, p.cols]), "input"), (y, 0, sz(&[4, tokens, p.rows]), "output")])?;
        let a = [
            Arg::B(x),
            Arg::B(p.codes),
            Arg::B(p.scales),
            Arg::B(p.biases),
            Arg::B(y),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(p.rows)?),
            Arg::U32(u(tokens)?),
            Arg::U32(p.bits),
            Arg::U32(u(p.group)?),
            Arg::U32(p.dt),
        ];
        self.run("gq_affine_product", &a, (p.rows, tokens.div_ceil(8), 1))
    }

    /// The experts' gather over the MLX affine stack `p` of every expert's matrix end to end: columns `at` to `at + rows / experts` of y [pairs, width], each
    /// pair its row of x times its expert's matrix turned (`Pairs`).
    pub fn gq_affine_gather(&mut self, x: &Buf, p: &AfRef, y: &Buf, of: &Pairs, (width, at): (usize, usize)) -> Result<()> {
        affine_reach("gq_affine_gather", p)?;
        let (o, &Pairs { ids, n, experts, each, .. }) = (of.rows("gq_affine_gather", p.rows)?, of);
        if at.checked_add(o).is_none_or(|e| e > width) {
            return err(format!("Metal gq_affine_gather: an expert's {o} rows at {at} of {width}"));
        }
        need("gq_affine_gather", &[(x, 0, sz(&[4, n / each, p.cols]), "input"), (ids, 0, sz(&[4, n]), "experts"), (y, 0, sz(&[4, n, width]), "output")])?;
        let a = [
            Arg::B(x),
            Arg::B(p.codes),
            Arg::B(p.scales),
            Arg::B(p.biases),
            Arg::B(y),
            Arg::B(ids),
            Arg::U32(u(p.cols)?),
            Arg::U32(u(o)?),
            Arg::U32(u(experts)?),
            Arg::U32(u(each)?),
            Arg::U32(p.bits),
            Arg::U32(u(p.group)?),
            Arg::U32(p.dt),
            Arg::U32(u(width)?),
            Arg::U32(u(at)?),
        ];
        self.run("gq_affine_gather", &a, (o, n, 1))
    }

    /// A mixture of experts' choice of each of `tokens` tokens: logits [tokens, experts] to ids and weights [tokens, topk] (`score` as moe.metal's). The
    /// choice is topk rounds over the scores a lane holds: experts at most `PLAIN_EXPERTS`, topk at most `MOE_TOPK`. `plan`: made for these pairs too, by the
    /// same launch where the pass is one token.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route(
        &mut self,
        logits: &Buf,
        ids: &Buf,
        w: &Buf,
        experts: usize,
        topk: usize,
        score: u32,
        renorm: bool,
        scale: f32,
        tokens: usize,
        plan: Option<&Plan>,
    ) -> Result<()> {
        if experts == 0 || experts > PLAIN_EXPERTS || topk == 0 || topk > experts.min(MOE_TOPK) || score > 2 {
            return err(format!("Metal moe_route: {topk} of {experts} experts (at most {MOE_TOPK} of {PLAIN_EXPERTS})"));
        }
        need(
            "moe_route",
            &[(logits, 0, sz(&[4, tokens, experts]), "logits"), (ids, 0, sz(&[4, tokens, topk]), "choice"), (w, 0, sz(&[4, tokens, topk]), "weights")],
        )?;
        let mut a =
            vec![Arg::B(logits), Arg::B(ids), Arg::B(w), Arg::U32(u(experts)?), Arg::U32(u(topk)?), Arg::U32(score), Arg::U32(renorm as u32), Arg::F32(scale)];
        let alone = plan.filter(|_| tokens == 1);
        a.push(Arg::U32(alone.is_some() as u32));
        match alone {
            Some(plan) => {
                need("moe_route", &[(&plan.list, 0, sz(&[4, topk]), "list"), (&plan.runs, 0, sz(&[12, topk]), "runs")])?;
                a.extend([Arg::B(&plan.list), Arg::B(&plan.runs)]);
            }
            // (not written)
            None => a.extend([Arg::B(ids), Arg::B(ids)]),
        }
        self.run("moe_route", &a, (tokens, 1, 1))?;
        match (alone, plan) {
            (Some(plan), _) => plan.made(topk, experts),
            (None, Some(plan)) => self.moe_plan(ids, plan, sz(&[tokens, topk]), experts)?,
            (None, None) => {}
        }
        Ok(())
    }

    /// out [rows, inter] = silu(x[:, :inter]) x[:, inter:] for x [rows, 2 inter].
    pub fn silu_halves(&mut self, x: &Buf, out: &Buf, rows: usize, inter: usize) -> Result<()> {
        need("silu_halves", &[(x, 0, sz(&[4, rows, 2, inter]), "input"), (out, 0, sz(&[4, rows, inter]), "output")])?;
        u(sz(&[rows, 2, inter]))?;
        self.run("silu_halves", &[Arg::B(x), Arg::B(out), Arg::U32(u(rows)?), Arg::U32(u(inter)?)], over(sz(&[rows, inter])))
    }

    /// o [tokens, d] = each token's `topk` rows of y [tokens topk, d] weighed by w [tokens topk] and summed, `shared` [tokens, d] added where given.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_sum(&mut self, y: &Buf, w: &Buf, shared: Option<&Buf>, o: &Buf, d: usize, topk: usize, tokens: usize) -> Result<()> {
        need(
            "moe_sum",
            &[
                (y, 0, sz(&[4, tokens, topk, d]), "experts' rows"),
                (w, 0, sz(&[4, tokens, topk]), "weights"),
                (shared.unwrap_or(w), 0, if shared.is_some() { sz(&[4, tokens, d]) } else { 0 }, "shared expert's rows"),
                (o, 0, sz(&[4, tokens, d]), "output"),
            ],
        )?;
        let a = [Arg::B(y), Arg::B(w), Arg::B(shared.unwrap_or(w)), Arg::B(o), Arg::U32(u(d)?), Arg::U32(u(topk)?), Arg::U32(shared.is_some() as u32)];
        self.run("moe_sum", &a, (d.div_ceil(LANES), tokens, 1))
    }

    /// The pass given to the GPU, not waited for.
    pub fn commit(mut self) -> Flying {
        self.ended = true;
        self.enc.endEncoding();
        self.cmd.commit();
        Flying { cmd: self.cmd.clone(), most: std::time::Duration::from_micros(self.gpu.deadline_us.load(std::sync::atomic::Ordering::Relaxed)) }
    }

    /// The pass given to the GPU and waited for (`Flying::wait`), at most `DEADLINE`.
    pub fn wait(self) -> Result<()> {
        self.commit().wait(DEADLINE)
    }
}

#[cfg(test)]
mod tests {
    use super::{cut, parts_of, plan_runs, Arg, DenseRef, Gpu, Pairs, Plan, EXPERT_PARTS, ONE_ORDER, PARTS, RUN, SOURCE, TILES};
    use crate::runtime::metal::quant::QMat;
    use crate::runtime::reference::matvec;
    use crate::runtime::reference::testing::{fill, rel};
    use glyd_gpu::pack;
    use objc2_foundation::NSString;
    use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

    /// A launch whose arrays and memory of its own size are together past the GPU's threadgroup memory is refused by name, with both numbers, before
    /// anything is encoded: all of that memory (32 KiB on most) beside the kernel's own 512 bytes.
    #[test]
    fn a_metal_launch_past_the_threadgroup_memory_is_refused() {
        let g = Gpu::open().unwrap();
        let most = g.device.maxThreadgroupMemoryLength();
        let mut p = g.pass().unwrap();
        let e = p.run_with("attention_few_4", &[], (1, 1, 1), 1, most).unwrap_err();
        assert!(e.msg.contains("attention_few_4") && e.msg.contains(&format!("{} bytes", most + 512)) && e.msg.contains(&format!("has {most}")), "{}", e.msg);
        p.wait().unwrap();
    }

    /// The products' and the largest value's kernels, whose groups are of one size on every GPU (a product's parts are part of its order of adding), get those
    /// groups on this one: only the attention of a few tokens asks how large they may be (`widest`).
    #[test]
    fn the_kernels_of_fixed_groups_get_them_on_this_gpu() {
        // (in both forms of the kernels: `Gpu::registers`)
        [Gpu::open().unwrap(), Gpu::built(false).unwrap()].iter().for_each(fixed_groups);
    }

    fn fixed_groups(g: &Gpu) {
        for (kernel, p) in &g.pipes {
            let ours = |names: &[&str]| names.iter().any(|n| kernel.starts_with(n));
            let wide = if ours(&["few_", "own_", "largest"]) {
                PARTS
            } else if ours(&["experts_"]) {
                EXPERT_PARTS
            } else if ours(&["many_", "turns_"]) {
                TILES
            } else {
                1
            };
            assert!(
                p.maxTotalThreadsPerThreadgroup() >= wide * super::LANES,
                "{kernel}: {} threads of {}",
                p.maxTotalThreadsPerThreadgroup(),
                wide * super::LANES
            );
        }
        assert!(super::super::HEADS_AT_ONCE.iter().all(|h| g.widest(&format!("attention_few_{h}")).unwrap() >= 1));
        assert!(!g.registers || [8, 16].iter().all(|w| g.widest(&format!("attention_heads_{w}")).unwrap() >= 1));
    }

    /// The launches a product's tokens are cut in take each token once and in order, from 1 to 300 tokens, in groups that hold them all; `many`, and `own`
    /// with a tile, never read a row the input does not hold, eight at once; and up to `ONE_ORDER` tokens every launch is of a kernel of one order, with the matrix's own
    /// parts, as is every launch of the rows of replies in a longer pass. Rows beside a prompt's 128 tokens take no launch more than the same tokens of a prompt.
    #[test]
    fn a_products_tokens_are_each_cut_into_one_launch() {
        for (bits, rows) in [(6, 64), (5, 512), (4, 576), (4, 1088), (16, 1024), (16, 8192), (6, 12288), (6, 32768)] {
            let forms: &[(bool, bool)] = if bits == 16 { &[(true, false), (false, false)] } else { &[(true, true), (true, false), (false, false)] };
            for &(registers, turns) in forms {
                let launches = |tokens: usize, written: usize| cut(registers, turns, bits, rows, tokens, written, 512).len();
                assert!((1..=48).all(|w| launches(w + 128, w) <= launches(w + 128, 0)), "{bits} bits, {rows} rows");
            }
            let written = |t: usize| [0, 1, 3, 6, 16, 50, t].into_iter().filter(move |&w| w <= t);
            let counts = (1..=300).flat_map(|t| written(t).flat_map(move |w| [(t, w, t), (t, w, t + 2), (t, w, 512)]));
            for ((tokens, written, held), (registers, turns)) in counts.flat_map(|c| forms.iter().map(move |&f| (c, f))) {
                let (mut at, what) =
                    (0, format!("{bits} bits, {rows} rows, {tokens} tokens of {held}, {written} of them written, registers {registers}, turns {turns}"));
                for c in cut(registers, turns, bits, rows, tokens, written, held) {
                    let (name, size) = c.kernel.rsplit_once('_').map(|(k, n)| (k, n.parse::<usize>().unwrap())).unwrap();
                    let (kind, of) = name.split_once('_').unwrap();
                    let (each, high, wide) = match kind {
                        "many" => (8 * size * TILES, 64, TILES),
                        "turns" => (size, 64, TILES),
                        "own" => (8 * size, 64, parts_of(rows)),
                        _ => (size, if bits == 16 { 32 } else { 64 }, parts_of(rows)),
                    };
                    assert!(c.at == at && c.n > 0 && c.groups == (rows / high, c.n.div_ceil(each)) && c.wide == wide, "{what}: {c:?}");
                    assert!(of == bits.to_string() && super::KERNELS.contains(&c.kernel.as_str()), "{what}: {c:?}");
                    assert!(kind == "few" || c.n >= 8 || kind == "own" && (registers || size == 1 && c.at + 8 <= held), "{what}: {c:?}");
                    assert!(!matches!(kind, "many" | "turns") || tokens > ONE_ORDER && c.at >= written && turns == (kind == "turns"), "{what}: {c:?}");
                    // (`turns` writes a group's tokens whole)
                    assert!(kind != "turns" || c.n % each == 0, "{what}: {c:?}");
                    assert!(c.at >= written || c.at + c.n <= written || tokens <= ONE_ORDER, "{what}: {c:?}");
                    at += c.n;
                }
                assert_eq!(at, tokens, "{what}");
            }
        }
    }

    /// The parts of a matrix's columns are the order its products are added in: a change of them moves the bits of replies, so they are held here.
    #[test]
    fn a_matrixs_parts_are_its_rows_alone() {
        let held = [(64, 8), (1024, 8), (1088, 8), (2048, 4), (2560, 4), (4032, 4), (4096, 2), (8192, 2), (262_144, 2)];
        assert!(held.iter().all(|&(rows, parts)| parts_of(rows) == parts));
    }

    /// Kernels are compiled in one place, and there as they are written: `(a + b) - b` and `a c + a - a c`, which algebra makes a, keep what rounding makes of
    /// them (in Metal's fast mode a compiler may give a for both).
    #[test]
    fn a_kernels_arithmetic_is_compiled_as_it_is_written() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let (mut left, mut found) = (vec![src], Vec::new());
        while let Some(dir) = left.pop() {
            for e in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
                match e.is_dir() {
                    true => left.push(e),
                    false if e.extension().is_some_and(|x| x == "rs") => {
                        let text = std::fs::read_to_string(&e).unwrap();
                        // (spelled in two parts here, so that this line is not one of them)
                        found.extend(text.matches(concat!("new", "Library")).map(|_| e.clone()));
                    }
                    false => {}
                }
            }
        }
        assert!(found.len() == 1 && found[0].ends_with("runtime/metal/gpu.rs"), "libraries are compiled in {found:?}");

        let source = "#include <metal_stdlib>
            kernel void as_written(device const float* x [[buffer(0)]], device float* y [[buffer(1)]]) {
                float a = x[0], b = x[1], c = x[2];
                y[0] = (a + b) - b;
                y[1] = metal::fma(a, c, a) - a * c;
            }";
        let mut g = Gpu::open().unwrap();
        let f = super::library(&g.device, source).unwrap().newFunctionWithName(&NSString::from_str("as_written")).unwrap();
        g.pipes.insert("as_written", g.device.newComputePipelineStateWithFunction_error(&f).unwrap());
        let (a, b, c) = (1.0f32 + f32::EPSILON, 65536.0f32, 65536.0f32);
        let (x, y) = (g.upload(&[a, b, c]).unwrap(), g.buffer(8).unwrap());
        let mut p = g.pass().unwrap();
        p.run("as_written", &[Arg::B(&x), Arg::B(&y)], (1, 1, 1)).unwrap();
        p.wait().unwrap();
        assert_eq!(y.read::<f32>()[..2], [(a + b) - b, a.mul_add(c, a) - a * c]);
        assert!(y.read::<f32>().iter().all(|&v| v != a), "rounding leaves another value than algebra's");
    }

    /// A code made a number by its bits is the one a conversion gives: every code of every width, by itself and as a weight under 2,048 scales over all bf16's
    /// normal values of both signs, to the bit, for the two values a lane of `few` takes at once and for the four of the matrices made in the registers.
    #[test]
    fn a_code_made_a_number_by_its_bits_is_the_code() {
        let kernel = "
            template <uint BITS> void coded(device float* out, uint2 at, ushort2 codes, float s) {
                float2 exact = float2(codes) - float(1u << (BITS - 1)), was = gq_rounded(exact, float2(s));
                float2 two = gq_weights<BITS>(codes, float2(s));
                float4 four = gq_weights<BITS>(ushort4(codes, codes.yx), float4(s));
                for (uint i = 0; i < 2; i++) {
                    device float* o = out + 5 * (at.x + i * at.y);
                    o[0] = exact[i]; o[1] = was[i]; o[2] = two[i]; o[3] = four[i]; o[4] = four[3 - i];
                }
            }
            kernel void coded_all(device const float* scales [[buffer(0)]], device float* out [[buffer(1)]], uint3 g [[threadgroup_position_in_grid]],
                                  uint l [[thread_index_in_simdgroup]]) {
                ushort code = ushort(l);
                float s = scales[g.x];
                device float* mine = out + (ulong)g.x * 5 * 112;
                coded<6>(mine, uint2(l, 32), ushort2(code, code + 32), s);
                if (l < 16) coded<5>(mine + 5 * 64, uint2(l, 16), ushort2(code, code + 16), s);
                if (l < 8) coded<4>(mine + 5 * 96, uint2(l, 8), ushort2(code, code + 8), s);
            }";
        let mut g = Gpu::open().unwrap();
        let source = format!("#define GLYD_REGISTERS {}\n{SOURCE}{kernel}", g.registers as u8);
        let f = super::library(&g.device, &source).unwrap().newFunctionWithName(&NSString::from_str("coded_all")).unwrap();
        g.pipes.insert("coded_all", g.device.newComputePipelineStateWithFunction_error(&f).unwrap());
        // (a scale times 65,537 times a code stays below the largest f32: the exponents from 1 to 230)
        let mut scales: Vec<f32> = (0..1024u32).map(|i| f32::from_bits(((1 + i * 229 / 1023) << 23) | ((i * 37 % 128) << 16))).collect();
        scales.extend(scales.clone().iter().map(|s| -s));
        let (sb, out) = (g.upload(&scales).unwrap(), g.buffer(4 * 5 * 112 * scales.len()).unwrap());
        let mut p = g.pass().unwrap();
        p.run("coded_all", &[Arg::B(&sb), Arg::B(&out)], (scales.len(), 1, 1)).unwrap();
        p.wait().unwrap();
        for (rows, &s) in out.read::<f32>().chunks(5 * 112).zip(&scales) {
            for (i, o) in rows.chunks(5).enumerate() {
                let (bits, code) = if i < 64 {
                    (6, i)
                } else if i < 96 {
                    (5, i - 64)
                } else {
                    (4, i - 96)
                };
                assert_eq!(o[0], code as f32 - (1 << (bits - 1)) as f32, "{bits} bits, code {code}");
                assert!(o[1].is_finite() && o[2..].iter().all(|v| v.to_bits() == o[1].to_bits()), "{bits} bits, code {code}, scale {s:e}: {o:?}");
            }
        }
    }

    /// The kernels' weights are the pack's to the bit, for scales from 2^-24 to 2^16 times the usual ones: a token that is one at column k and zero elsewhere
    /// has for its product the matrix's column k. By the kernel of a few (tokens alone) and by the kernel of many (all of them at once).
    #[test]
    fn a_products_weights_are_the_packs_to_the_bit() {
        let (g, cols, rows) = (Gpu::open().unwrap(), 160, 1088);
        let random = fill("weights", rows * cols, -0.1, 0.1);
        let w: Vec<u16> = random.iter().enumerate().map(|(i, v)| ((v * 2f32.powi((i / cols % 41) as i32 - 24)).to_bits() >> 16) as u16).collect();
        let ones: Vec<f32> = (0..cols * cols).map(|i| if i % (cols + 1) == 0 { 1.0 } else { 0.0 }).collect();
        let x = g.upload(&ones).unwrap();
        for bits in [6u32, 5, 4] {
            let mut held = w.clone();
            let p = match bits {
                6 => pack::pack_int6_checked(&w, rows, cols).unwrap(),
                5 => pack::pack_int5_checked(&w, rows, cols).unwrap(),
                _ => pack::pack_int4_checked(&w, rows, cols).unwrap(),
            };
            assert!(match bits {
                6 => pack::unpack_int6(&p, &mut held),
                5 => pack::unpack_int5(&p, &mut held),
                _ => pack::unpack_int4(&p, &mut held),
            });
            let m = QMat::of_tiered(&g, &p).unwrap();
            let y = g.buffer(cols * rows * 4).unwrap();
            for each in [cols, 1] {
                for at in (0..cols).step_by(each) {
                    let own = g.upload(&ones[at * cols..(at + each) * cols]).unwrap();
                    let mut p = g.pass().unwrap();
                    m.product(&mut p, if each == cols { &x } else { &own }, &y, each).unwrap();
                    p.wait().unwrap();
                    for (t, got) in y.read::<f32>()[..each * rows].chunks(rows).enumerate() {
                        for (r, &v) in got.iter().enumerate() {
                            let want = f32::from_bits((held[r * cols + at + t] as u32) << 16);
                            assert!(v == want, "{bits} bits, row {r}, column {}, {each} at once: {v:e} for {want:e}", at + t);
                        }
                    }
                }
            }
        }
    }

    /// A row's sum in the kernels' order (products.metal): by its parts, whole runs of 32 columns, the columns past them the last part's.
    fn in_order(w: &[f32], x: &[f32], parts: usize) -> f32 {
        let runs = w.len() / 32;
        (0..parts).fold(0.0f32, |all, p| {
            let end = if p + 1 == parts { w.len() } else { 32 * ((p + 1) * runs / parts) };
            all + (32 * (p * runs / parts)..end).fold(0.0f32, |sum, k| w[k].mul_add(x[k], sum))
        })
    }

    /// The experts' products of 1 to 40 tokens, of stacks of four shapes in each layout of the kernels made for speed: each pair's is to the bit what the CPU
    /// makes of its own token and its own expert in the kernels' order, a pair a group and with those of one expert together, so whatever tokens run beside
    /// it. The experts are chosen unevenly, so that runs of every length are met (1 to 16 pairs, and more than 16 of one expert); an expert past the last
    /// gives zeros. Nothing is written past the last pair, and a plan of other pairs is refused.
    #[test]
    fn an_experts_product_is_each_pairs_own() {
        [Gpu::open().unwrap(), Gpu::built(false).unwrap()].iter().for_each(of_each_pair);
    }

    fn of_each_pair(g: &Gpu) {
        const PAST: f32 = 12345.0;
        let mut met = [false; RUN + 1];
        for (o, cols, experts, topk, most) in
            [(128usize, 256usize, 6usize, 3usize, 130usize), (448, 96, 40, 8, 40), (1792, 160, 12, 4, 40), (64, 176, 9, 2, 130)]
        {
            let rows = o * experts;
            let w: Vec<u16> = fill("experts", rows * cols, -0.1, 0.1).iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            let x = fill("experts x", most * topk * cols, -3.0, 3.0);
            // (a token's experts are each another; low ones oftener than high ones; one pair's is past the last)
            let ids: Vec<u32> = (0..most * topk)
                .map(|j| match (j / topk, j % topk) {
                    (t, i) if t % 2 == 0 => ((i + t / 2 * (t % 3)) % experts) as u32,
                    (t, i) => ((i * 5 + t * 7) % experts) as u32,
                })
                .enumerate()
                .map(|(j, e)| if j == 2 * topk + 1 { experts as u32 + 3 } else { e })
                .collect();
            // (a pack's columns are whole 32s, a dense stack's whole 16s)
            for bits in [16u32, 6, 5, 4].into_iter().filter(|&b| b == 16 || cols % 32 == 0) {
                let pack = match bits {
                    6 => Some(pack::pack_int6_checked(&w, rows, cols).unwrap()),
                    5 => Some(pack::pack_int5_checked(&w, rows, cols).unwrap()),
                    4 => Some(pack::pack_int4_checked(&w, rows, cols).unwrap()),
                    _ => None,
                };
                let mut held = w.clone();
                if let Some(p) = &pack {
                    assert!(match bits {
                        6 => pack::unpack_int6(p, &mut held),
                        5 => pack::unpack_int5(p, &mut held),
                        _ => pack::unpack_int4(p, &mut held),
                    });
                }
                let (packed, dense) = (pack.map(|p| QMat::of_tiered(g, &p).unwrap()), g.upload(&held).unwrap());
                let gather = |p: &mut super::Pass, x: &super::Buf, y: &super::Buf, of: &Pairs| match &packed {
                    Some(m) => m.gather(p, x, y, of),
                    None => p.gather(x, &DenseRef { buf: &dense, bf16: true, rows, cols }, y, of),
                };
                let held: Vec<f32> = held.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                // (`each` pairs read one row: the tokens' rows, and the pairs' own)
                for each in [topk, 1] {
                    let want: Vec<f32> = (0..most * topk)
                        .flat_map(|j| {
                            let (e, x) = (ids[j] as usize, &x[j / each * cols..(j / each + 1) * cols]);
                            (0..o).map(|r| if e < experts { in_order(&held[(e * o + r) * cols..][..cols], x, EXPERT_PARTS) } else { 0.0 }).collect::<Vec<_>>()
                        })
                        .collect();
                    let (xb, ib) = (g.upload(&x).unwrap(), g.upload(&ids).unwrap());
                    for tokens in [1usize, 2, 3, 5, 16, 40, 130].into_iter().filter(|&t| t <= most) {
                        let n = tokens * topk;
                        let plan = Plan::new(g, n).unwrap();
                        let what = format!("{bits} bits, {experts} experts of {o} x {cols}, {n} pairs, {each} a row");
                        let y = g.upload(&vec![PAST; (n + 4) * o]).unwrap();
                        let of = Pairs { ids: &ib, plan: Some(&plan), n, experts, topk, each };
                        let mut p = g.pass().unwrap();
                        assert!(gather(&mut p, &xb, &y, &of).is_err(), "{what}: a plan not made");
                        p.moe_plan(&ib, &plan, n, experts).unwrap();
                        assert!(gather(&mut p, &xb, &y, &Pairs { n: n - each, ..of }).is_err() || n == each, "{what}: a plan of other pairs");
                        assert!(gather(&mut p, &xb, &y, &Pairs { plan: None, ..of }).is_err(), "{what}: no plan");
                        gather(&mut p, &xb, &y, &of).unwrap();
                        p.wait().unwrap();
                        let (got, past) = y.read::<f32>().split_at(n * o);
                        assert!(past.iter().all(|&v| v == PAST), "{what}: written past the last");
                        let apart = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        assert_eq!(apart, 0, "{what}: values that are not the CPU's in the kernels' order");
                        // (the plan: each pair once, with its own expert, in runs of `RUN` at most)
                        let (list, runs) = (plan.list.read::<u32>(), plan.runs.read::<u32>());
                        let mut seen = vec![0; n];
                        for run in runs.chunks(3).take(plan_runs(n, experts)) {
                            let (e, from, n) = (run[0] as usize, run[1] as usize, run[2] as usize);
                            met[n] = true;
                            for &j in &list[from..from + n] {
                                seen[j as usize] += 1;
                                assert_eq!((ids[j as usize] as usize).min(experts), e);
                            }
                        }
                        assert!(seen.iter().all(|&s| s == 1), "{n} pairs of {experts} experts: each in one run");
                    }
                }
            }
        }
        // (a run of each number of pairs that goes another way, and one of the most)
        for (from, to) in [(1, 1), (2, 2), (3, 4), (5, 8), (9, RUN - 1), (RUN, RUN)] {
            assert!(met[from..=to].contains(&true), "no run of {from} to {to} pairs");
        }
    }

    /// A token whose scores are not numbers, all of them or some, takes each of its experts once: every pair's product is written, and the tokens beside it
    /// have the bits they have without it. (A kernel that takes the pairs of one expert is launched only where the pass has as many tokens.)
    #[test]
    fn a_token_whose_scores_are_not_numbers_takes_each_of_its_experts_once() {
        const PAST: f32 = 12345.0;
        let g = Gpu::open().unwrap();
        let (experts, o, cols) = (48usize, 128usize, 96usize);
        let w: Vec<u16> = fill("not numbers, w", experts * o * cols, -0.1, 0.1).iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let held: Vec<f32> = w.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let (dense, x) = (g.upload(&w).unwrap(), fill("not numbers, x", 5 * cols, -3.0, 3.0));
        let xb = g.upload(&x).unwrap();
        // (every score; each lane's first expert, whose second has a number or none; every fifth)
        let kinds: [(&str, fn(usize) -> bool); 3] = [("every", |_| true), ("the first 32", |e| e < 32), ("every fifth", |e| e % 5 == 0)];
        for (topk, tokens, score) in [4usize, 8].into_iter().flat_map(|k| (1..=5usize).flat_map(move |t| (0..3u32).map(move |s| (k, t, s)))) {
            let n = tokens * topk;
            let run = |logits: &[f32]| {
                let (lb, ids, w, plan) = (g.upload(logits).unwrap(), g.buffer(4 * n).unwrap(), g.buffer(4 * n).unwrap(), Plan::new(&g, n).unwrap());
                let y = g.upload(&vec![PAST; n * o]).unwrap();
                let mut p = g.pass().unwrap();
                p.moe_route(&lb, &ids, &w, experts, topk, score, true, 1.0, tokens, Some(&plan)).unwrap();
                let of = Pairs { ids: &ids, plan: Some(&plan), n, experts, topk, each: topk };
                p.gather(&xb, &DenseRef { buf: &dense, bf16: true, rows: experts * o, cols }, &y, &of).unwrap();
                p.wait().unwrap();
                (ids.read::<u32>().to_vec(), w.read::<f32>().to_vec(), y.read::<f32>().to_vec())
            };
            let numbers = fill("not numbers, scores", tokens * experts, -4.0, 4.0);
            let (ids, weights, _) = run(&numbers);
            for (kind, no) in kinds {
                let (bad, mut scores) = (tokens / 2, numbers.clone());
                (0..experts).filter(|&e| no(e)).for_each(|e| scores[bad * experts + e] = f32::NAN);
                let what = format!("{topk} experts a token, {tokens} tokens, score {score}, {kind} not a number");
                let got = run(&scores);
                assert_eq!(got.2.iter().filter(|&&v| v == PAST).count(), 0, "{what}: values no launch has written");
                for t in 0..tokens {
                    let own = &got.0[t * topk..][..topk];
                    assert!(own.iter().all(|&e| (e as usize) < experts && own.iter().filter(|&&f| f == e).count() == 1), "{what}: token {t} takes {own:?}");
                    if t != bad {
                        assert_eq!(own, &ids[t * topk..][..topk], "{what}: token {t}'s experts");
                        assert_eq!(got.1[t * topk..][..topk], weights[t * topk..][..topk], "{what}: token {t}'s weights");
                    }
                    for (k, &e) in own.iter().enumerate() {
                        let y = &got.2[(t * topk + k) * o..][..o];
                        let same = (0..o).all(|r| y[r] == in_order(&held[(e as usize * o + r) * cols..][..cols], &x[t * cols..][..cols], EXPERT_PARTS));
                        assert!(same, "{what}: token {t}'s product by expert {e}");
                    }
                }
            }
        }
    }

    /// A router's choice makes the plan of its pairs, for one token by itself (`moe_route`) as for several (`moe_plan`): each pair once, with its own expert.
    #[test]
    fn a_choice_is_planned_for_one_token_as_for_several() {
        let g = Gpu::open().unwrap();
        for (experts, topk) in [(6usize, 1usize), (6, 6), (48, 4), (200, 32)] {
            let logits = fill("choice", 20 * experts, -4.0, 4.0);
            let lb = g.upload(&logits).unwrap();
            for tokens in [1usize, 2, 20] {
                let n = tokens * topk;
                let (ids, w, plan) = (g.buffer(4 * n).unwrap(), g.buffer(4 * n).unwrap(), Plan::new(&g, n).unwrap());
                let mut p = g.pass().unwrap();
                p.moe_route(&lb, &ids, &w, experts, topk, 0, true, 1.0, tokens, Some(&plan)).unwrap();
                let short = Plan::new(&g, n.div_ceil(2)).unwrap();
                assert!(p.moe_route(&lb, &ids, &w, experts, topk, 0, true, 1.0, tokens, Some(&short)).is_err() || n == 1, "a plan of fewer pairs");
                p.wait().unwrap();
                let ids = ids.read::<u32>();
                for (t, own) in ids.chunks(topk).enumerate() {
                    let mut want: Vec<u32> = (0..experts as u32).collect();
                    want.sort_by(|&a, &b| logits[t * experts + b as usize].total_cmp(&logits[t * experts + a as usize]));
                    assert_eq!(own, &want[..topk], "{topk} of {experts} experts, token {t}");
                }
                assert_eq!(*plan.held.lock().unwrap(), (n, experts));
                let (list, runs) = (plan.list.read::<u32>(), plan.runs.read::<u32>());
                let mut seen = vec![0; n];
                for run in runs.chunks(3).take(plan_runs(n, experts)) {
                    assert!(run[2] as usize <= RUN);
                    for &j in &list[run[1] as usize..][..run[2] as usize] {
                        seen[j as usize] += 1;
                        assert_eq!(ids[j as usize], run[0]);
                    }
                }
                assert!(seen.iter().all(|&s| s == 1), "{topk} of {experts} experts, {tokens} tokens: each pair in one run");
            }
        }
    }

    /// Products of 1 to 56 tokens by a matrix of each layout, cut in eight, four and two parts. Up to `ONE_ORDER` tokens each token's product is to the bit
    /// what the CPU makes of it in the order the kernels are written to (products.metal), so whatever runs beside it, and so are the products of the rows of
    /// replies (`Pass::written`) beside a prompt's 48 to 132 tokens; every other is the reference's to 1e-5 of the largest. Nothing is written past the last.
    #[test]
    fn a_product_of_any_count_of_tokens_is_each_tokens_own() {
        // (in both forms of the kernels: `Gpu::registers`)
        [Gpu::open().unwrap(), Gpu::built(false).unwrap()].iter().for_each(of_any_count);
    }

    /// A prompt's products by a matrix of a block layout are to the bit the CPU's sums, column after column in one chain, whichever kernel makes them: weights
    /// from 2^-26 to 6, which a 16-bit float holds as `turns` puts them by, and weights a part of which it does not (too large, too small), which go by `many`.
    #[test]
    fn a_prompts_product_is_one_chain_to_the_bit() {
        for g in [Gpu::open().unwrap(), Gpu::built(false).unwrap()] {
            for (rows, cols) in [(64usize, 32usize), (192, 160), (1088, 416)] {
                let x = fill("a prompt's x", 224 * cols, -3.0, 3.0);
                let xb = g.upload(&x).unwrap();
                // (the rows' sizes apart: each run of 32 weights has a scale of its own)
                for (least, most, held) in [(-17, 6, true), (-17, 10, false), (-30, 6, false)] {
                    let sized = |i: usize, v: f32| v * 2f32.powi(least + (i / cols * 11 + i % cols / 32) as i32 % (most - least + 1));
                    let w: Vec<u16> =
                        fill("a prompt's w", rows * cols, -0.1, 0.1).iter().enumerate().map(|(i, &v)| (sized(i, v).to_bits() >> 16) as u16).collect();
                    for bits in [6, 5, 4] {
                        let (p, mut back) = (
                            match bits {
                                6 => pack::pack_int6_checked(&w, rows, cols),
                                5 => pack::pack_int5_checked(&w, rows, cols),
                                _ => pack::pack_int4_checked(&w, rows, cols),
                            }
                            .unwrap(),
                            w.clone(),
                        );
                        assert!(match bits {
                            6 => pack::unpack_int6(&p, &mut back),
                            5 => pack::unpack_int5(&p, &mut back),
                            _ => pack::unpack_int4(&p, &mut back),
                        });
                        let m = QMat::of_tiered(&g, &p).unwrap();
                        assert_eq!(m.halves(), held, "{bits} bits, {rows} x {cols}, 2^{least} to 2^{most}");
                        let back: Vec<f32> = back.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                        let want: Vec<f32> = x.chunks(cols).flat_map(|r| back.chunks(cols).map(|w| in_order(w, r, 1)).collect::<Vec<_>>()).collect();
                        for tokens in [64, 96, 128, 224] {
                            let y = g.upload(&vec![12345.0f32; (tokens + 8) * rows]).unwrap();
                            let mut p = g.pass().unwrap();
                            m.product(&mut p, &xb, &y, tokens).unwrap();
                            p.wait().unwrap();
                            let (got, past) = y.read::<f32>().split_at(tokens * rows);
                            let apart = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                            let what = format!("{bits} bits, {rows} x {cols}, 2^{least} to 2^{most}, {tokens} tokens, registers {}", g.registers);
                            assert!(apart == 0 && past.iter().all(|&v| v == 12345.0), "{what}: {apart} values apart, or some past the last");
                        }
                    }
                }
            }
        }
    }

    fn of_any_count(g: &Gpu) {
        const PAST: f32 = 12345.0;
        let most = 148;
        for (rows, cols, layouts) in
            [(192usize, 160usize, &[16u32, 6, 5, 4][..]), (1088, 416, &[16, 6, 5, 4]), (2112, 288, &[16, 6, 5, 4]), (4160, 96, &[16, 6]), (576, 176, &[16])]
        {
            let x = fill("counts x", most * cols, -3.0, 3.0);
            let xb = g.upload(&x).unwrap();
            let w: Vec<u16> = fill("counts", rows * cols, -0.1, 0.1).iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            for &bits in layouts {
                let pack = match bits {
                    6 => Some(pack::pack_int6_checked(&w, rows, cols).unwrap()),
                    5 => Some(pack::pack_int5_checked(&w, rows, cols).unwrap()),
                    4 => Some(pack::pack_int4_checked(&w, rows, cols).unwrap()),
                    _ => None,
                };
                let mut held = w.clone();
                if let Some(p) = &pack {
                    assert!(match bits {
                        6 => pack::unpack_int6(p, &mut held),
                        5 => pack::unpack_int5(p, &mut held),
                        _ => pack::unpack_int4(p, &mut held),
                    });
                }
                let held_f: Vec<f32> = held.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                let want: Vec<f32> = x.chunks(cols).flat_map(|r| matvec(&held_f, cols, r)).collect();
                let ours: Vec<f32> =
                    x.chunks(cols).take(ONE_ORDER).flat_map(|r| held_f.chunks(cols).map(|w| in_order(w, r, parts_of(rows))).collect::<Vec<_>>()).collect();
                let (m, dense) = (pack.map(|p| QMat::of_tiered(g, &p).unwrap()), g.upload(&held).unwrap());
                // (five to seven tokens a second time, of an input that holds no more)
                let beside = [(49, 1), (60, 7), (132, 4), (136, 8), (143, 11), (148, 16)].map(|(t, w)| (t, w, most));
                for (tokens, written, held) in (1..=56).map(|t| (t, 0, most)).chain([(5, 0, 5), (6, 0, 6), (7, 0, 7)]).chain(beside) {
                    let what = format!("{bits} bits, {rows} x {cols}, {tokens} tokens of {held}, {written} written");
                    let own = g.upload(&x[..held * cols]).unwrap();
                    let xb = if held == most { &xb } else { &own };
                    let y = g.upload(&vec![PAST; (tokens + 8) * rows]).unwrap();
                    let mut p = g.pass().unwrap();
                    p.written(written);
                    match &m {
                        Some(m) => m.product(&mut p, xb, &y, tokens).unwrap(),
                        None => p.matmul(xb, &dense, true, &y, rows, cols, tokens).unwrap(),
                    }
                    p.wait().unwrap();
                    let (got, past) = y.read::<f32>().split_at(tokens * rows);
                    assert!(past.iter().all(|&v| v == PAST), "{what}: written past the last");
                    let off = rel(got, &want[..tokens * rows]);
                    assert!(off <= 1e-5, "{what}: off the reference by {off:.2e}");
                    let one = if tokens <= ONE_ORDER { tokens } else { written };
                    let apart = got[..one * rows].iter().zip(&ours).filter(|(a, b)| a != b).count();
                    assert_eq!(apart, 0, "{what}: values that are not the CPU's in the kernels' order");
                }
            }
        }
    }
}
