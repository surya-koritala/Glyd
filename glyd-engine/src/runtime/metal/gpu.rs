//! The Apple GPU through Metal: the device, its queue, the engine's kernels (`kernels.metal`, compiled from source when the GPU is opened), buffers in the
//! memory the CPU and the GPU share, and a pass: one command buffer whose kernels run in order, committed and waited for once.
use crate::ffi::{err, Error, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ptr::NonNull;

/// The engine's Metal kernels, in the Metal shading language: the dense ones, those of Glyd's own weight formats (`quant`) and of a mixture of experts.
pub const SOURCE: &str = concat!(include_str!("kernels.metal"), "\n", include_str!("formats.metal"), "\n", include_str!("moe.metal"));

/// The kernels' threads in a group: one SIMD group of 32 (each kernel's reductions are a SIMD group's).
pub const LANES: usize = 32;

/// The Apple GPU, its queue and the engine's kernels, each made into a pipeline once.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub name: String,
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
    "rms_norm",
    "silu_mul",
    "add_scaled",
    "rope",
    "kv_store",
    "attention",
    "gq_unpack",
    "gq_product",
    "gq_gather",
    "gq_rows_unpack",
    "gq_rows_product",
    "gq_cb_decode",
    "gq_cb_product",
    "gq_affine_product",
    "gq_affine_gather",
    "moe_route",
    "silu_halves",
    "moe_sum",
    "attention_ws",
];

impl Gpu {
    /// The system's GPU with the engine's kernels compiled; the refusal where Metal names no GPU or a kernel does not compile.
    pub fn open() -> Result<Gpu> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Error("Metal names no GPU on this computer".into()))?;
        let queue = device.newCommandQueue().ok_or_else(|| Error("Metal: no command queue".into()))?;
        let lib = device
            .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
            .map_err(|e| Error(format!("Metal: the engine's kernels do not compile: {}", e.localizedDescription())))?;
        let mut pipes = HashMap::new();
        for &k in KERNELS {
            let f = lib.newFunctionWithName(&NSString::from_str(k)).ok_or_else(|| Error(format!("Metal: no kernel {k}")))?;
            let p = device.newComputePipelineStateWithFunction_error(&f).map_err(|e| Error(format!("Metal: kernel {k}: {}", e.localizedDescription())))?;
            if p.maxTotalThreadsPerThreadgroup() < LANES {
                return err(format!("Metal: kernel {k} takes {} threads in a group, fewer than {LANES}", p.maxTotalThreadsPerThreadgroup()));
            }
            pipes.insert(k, p);
        }
        let name = device.name().to_string();
        Ok(Gpu { device, queue, pipes, name, deadline_us: std::sync::atomic::AtomicU64::new(u64::MAX) })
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
        let enc = cmd.computeCommandEncoder().ok_or_else(|| Error("Metal: no compute encoder".into()))?;
        Ok(Pass { gpu: self, cmd, enc, ended: false })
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

/// Groups of 32 threads over `n` values.
pub fn over(n: usize) -> (usize, usize, usize) {
    (n.div_ceil(LANES), 1, 1)
}

/// The product of sizes, or usize::MAX where it does not fit (then no buffer holds it).
fn sz(parts: &[usize]) -> usize {
    parts.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).unwrap_or(usize::MAX)
}

/// A count as the kernels' u32.
fn u(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error(format!("Metal: a count of {n}, past what a kernel takes")))
}

/// Each buffer (read from byte `at`) holds the bytes the kernel reaches, or the refusal naming it.
fn need(kernel: &str, bufs: &[(&Buf, usize, usize, &str)]) -> Result<()> {
    for &(b, at, bytes, what) in bufs {
        if at.checked_add(bytes).is_none_or(|end| end > b.bytes) {
            return err(format!("Metal {kernel}: its {what} needs {bytes} bytes from byte {at}, where its buffer holds {}", b.bytes));
        }
    }
    Ok(())
}

/// Each of the first `n` positions in `pos` below `ctx` (read on the CPU from the buffer the kernel reads, written before the pass).
fn below(pos: &Buf, n: usize, ctx: usize, kernel: &str) -> Result<()> {
    match pos.read::<u32>()[..n].iter().find(|&&p| p as usize >= ctx) {
        Some(p) => err(format!("Metal {kernel}: position {p}, where the cache holds {ctx}")),
        None => Ok(()),
    }
}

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

/// The most experts a router's choice takes, and the most it chooses (`moe_route`'s loop: a token's choice is topk x experts x topk steps of one lane).
pub const MOE_EXPERTS: usize = 1024;
pub const MOE_TOPK: usize = 32;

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
    /// Its encoding ended (`wait`): a pass dropped before (a launch refused, an error on the way) ends it and commits nothing.
    ended: bool,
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
    /// Kernel `name` on `groups` (x, y, z) groups of `LANES` threads, its arguments bound at indices 0, 1, ... in order. Kernels of a pass run one after
    /// another (a compute encoder's dispatches are serial unless it says otherwise), so each reads what the ones before it wrote. Private: a Metal kernel
    /// checks no bound, so every launch goes through one of the checked launchers below, which hold each buffer to the sizes the kernel's loops reach.
    fn run(&mut self, name: &str, args: &[Arg], groups: (usize, usize, usize)) -> Result<()> {
        let p = self.gpu.pipes.get(name).ok_or_else(|| Error(format!("Metal: no kernel {name}")))?;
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
                }
            }
        }
        let (x, y, z) = groups;
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: x, height: y, depth: z }, MTLSize { width: LANES, height: 1, depth: 1 });
        Ok(())
    }

    /// y [tokens, rows] = x [tokens, cols] w^T, w [rows, cols] of bf16 (`bf16`) or f32 values.
    pub fn matmul(&mut self, x: &Buf, w: &Buf, bf16: bool, y: &Buf, rows: usize, cols: usize, tokens: usize) -> Result<()> {
        let e = if bf16 { 2 } else { 4 };
        need("matmul", &[(x, 0, sz(&[4, tokens, cols]), "input"), (w, 0, sz(&[e, rows, cols]), "weights"), (y, 0, sz(&[4, tokens, rows]), "output")])?;
        let k = if bf16 { "matmul_bf16" } else { "matmul_f32" };
        self.run(k, &[Arg::B(x), Arg::B(w), Arg::B(y), Arg::U32(u(cols)?), Arg::U32(u(rows)?)], (rows, tokens, 1))
    }

    /// The RMS norm of `rows` rows of `dim` values of x (from byte `at`) into y, weight w [dim], mode as the kernel's.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(&mut self, x: &Buf, at: usize, w: &Buf, y: &Buf, dim: usize, rows: usize, eps: f32, mode: u32) -> Result<()> {
        need("rms_norm", &[(x, at, sz(&[4, dim, rows]), "input"), (w, 0, sz(&[4, dim]), "weight"), (y, 0, sz(&[4, dim, rows]), "output")])?;
        self.run("rms_norm", &[Arg::At(x, at), Arg::B(w), Arg::B(y), Arg::U32(u(dim)?), Arg::F32(eps), Arg::U32(mode)], (rows, 1, 1))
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

    /// The rotary of `heads` heads of `hd` values of each of `tokens` tokens of x, the first `dim` of each head (`inv` [dim / 2]), to the positions in `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: &Buf, pos: &Buf, inv: &Buf, heads: usize, hd: usize, dim: usize, style: u32, af: f32, tokens: usize) -> Result<()> {
        if dim > hd || dim % 2 != 0 {
            return err(format!("Metal rope: a rotary of {dim} values in heads of {hd}"));
        }
        need("rope", &[(x, 0, sz(&[4, tokens, heads, hd]), "values"), (pos, 0, sz(&[4, tokens]), "positions"), (inv, 0, sz(&[4, (dim / 2)]), "frequencies")])?;
        let a = [Arg::B(x), Arg::B(pos), Arg::B(inv), Arg::U32(u(heads)?), Arg::U32(u(hd)?), Arg::U32(u(dim)?), Arg::U32(style), Arg::F32(af)];
        self.run("rope", &a, (heads, tokens, 1))
    }

    /// Rows of `width` values of src (one a token) into a cache of `ctx` rows at the tokens' positions (`pos`, each held below `ctx`).
    pub fn kv_store(&mut self, src: &Buf, cache: &Buf, pos: &Buf, width: usize, tokens: usize, ctx: usize) -> Result<()> {
        need("kv_store", &[(src, 0, sz(&[4, tokens, width]), "rows"), (cache, 0, sz(&[4, ctx, width]), "cache"), (pos, 0, sz(&[4, tokens]), "positions")])?;
        below(pos, tokens, ctx, "kv_store")?;
        self.run("kv_store", &[Arg::B(src), Arg::B(cache), Arg::B(pos), Arg::U32(u(width)?), Arg::U32(u(ctx)?)], (tokens, 1, 1))
    }

    /// `kv_store` of one row of a batch: row `row` of `src` and of `pos` into its own sequence's cache (a step of several sequences, a token each).
    pub fn kv_store_row(&mut self, src: &Buf, cache: &Buf, pos: &Buf, width: usize, row: usize, ctx: usize) -> Result<()> {
        let (sa, pa) = (sz(&[4, row, width]), sz(&[4, row]));
        need("kv_store", &[(src, sa, sz(&[4, width]), "rows"), (cache, 0, sz(&[4, ctx, width]), "cache"), (pos, pa, 4, "positions")])?;
        below(pos, row + 1, ctx, "kv_store")?;
        self.run("kv_store", &[Arg::At(src, sa), Arg::B(cache), Arg::At(pos, pa), Arg::U32(u(width)?), Arg::U32(u(ctx)?)], (1, 1, 1))
    }

    /// `attention` (or `attention_ws`, with a window or sinks) of one row of a batch: the queries, the output and the position of row `row`, over its
    /// own sequence's caches.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_row(
        &mut self,
        q: &Buf,
        kc: &Buf,
        vc: &Buf,
        out: &Buf,
        pos: &Buf,
        shape: AttnShape,
        row: usize,
        ctx: usize,
        window: usize,
        sinks: Option<&Buf>,
    ) -> Result<()> {
        let AttnShape { heads, kv, hd, vd, scale } = shape;
        if heads == 0 || kv == 0 || hd == 0 || vd == 0 || heads % kv != 0 || vd > 256 {
            return err(format!("Metal attention: {heads} query heads over {kv} key heads of {hd} (values {vd})"));
        }
        let (qa, oa, pa) = (sz(&[4, row, heads, hd]), sz(&[4, row, heads, vd]), sz(&[4, row]));
        need(
            "attention",
            &[
                (q, qa, sz(&[4, heads, hd]), "queries"),
                (kc, 0, sz(&[4, ctx, kv, hd]), "keys"),
                (vc, 0, sz(&[4, ctx, kv, vd]), "values"),
                (out, oa, sz(&[4, heads, vd]), "output"),
                (pos, pa, 4, "positions"),
                (sinks.unwrap_or(pos), 0, if sinks.is_some() { sz(&[4, heads]) } else { 0 }, "sinks"),
            ],
        )?;
        below(pos, row + 1, ctx, "attention")?;
        let head = [Arg::At(q, qa), Arg::B(kc), Arg::B(vc), Arg::At(out, oa), Arg::At(pos, pa)];
        let dims = [Arg::U32(u(heads)?), Arg::U32(u(kv)?), Arg::U32(u(hd)?), Arg::U32(u(vd)?), Arg::F32(scale)];
        match (window, sinks) {
            (0, None) => {
                let a: Vec<Arg> = head.into_iter().chain(dims).chain([Arg::U32(u(ctx)?)]).collect();
                self.run("attention", &a, (heads, 1, 1))
            }
            _ => {
                let tail = [Arg::U32(u(window)?), Arg::B(sinks.unwrap_or(pos)), Arg::U32(sinks.is_some() as u32), Arg::U32(u(ctx)?)];
                let a: Vec<Arg> = head.into_iter().chain(dims).chain(tail).collect();
                self.run("attention_ws", &a, (heads, 1, 1))
            }
        }
    }

    /// Causal attention of `heads` query heads over `kv` key heads (heads a multiple of kv), heads of `hd` (values `vd`, at most 256), the caches of `ctx`
    /// positions, each token's position (`pos`) below `ctx`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&mut self, q: &Buf, kc: &Buf, vc: &Buf, out: &Buf, pos: &Buf, shape: AttnShape, tokens: usize, ctx: usize) -> Result<()> {
        let AttnShape { heads, kv, hd, vd, scale } = shape;
        if heads == 0 || kv == 0 || hd == 0 || vd == 0 || heads % kv != 0 || vd > 256 {
            return err(format!("Metal attention: {heads} query heads over {kv} key heads of {hd} (values {vd})"));
        }
        need(
            "attention",
            &[
                (q, 0, sz(&[4, tokens, heads, hd]), "queries"),
                (kc, 0, sz(&[4, ctx, kv, hd]), "keys"),
                (vc, 0, sz(&[4, ctx, kv, vd]), "values"),
                (out, 0, sz(&[4, tokens, heads, vd]), "output"),
                (pos, 0, sz(&[4, tokens]), "positions"),
            ],
        )?;
        below(pos, tokens, ctx, "attention")?;
        let a = [
            Arg::B(q),
            Arg::B(kc),
            Arg::B(vc),
            Arg::B(out),
            Arg::B(pos),
            Arg::U32(u(heads)?),
            Arg::U32(u(kv)?),
            Arg::U32(u(hd)?),
            Arg::U32(u(vd)?),
            Arg::F32(scale),
            Arg::U32(u(ctx)?),
        ];
        self.run("attention", &a, (heads, tokens, 1))
    }

    /// Causal attention as `attention`, a query reading the last `window` positions of the cache (0: all of them) and, where `sinks` is given, a learned
    /// logit a head (sinks [heads]) in its softmax.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_ws(
        &mut self,
        q: &Buf,
        kc: &Buf,
        vc: &Buf,
        out: &Buf,
        pos: &Buf,
        shape: AttnShape,
        tokens: usize,
        ctx: usize,
        window: usize,
        sinks: Option<&Buf>,
    ) -> Result<()> {
        let AttnShape { heads, kv, hd, vd, scale } = shape;
        if heads == 0 || kv == 0 || hd == 0 || vd == 0 || heads % kv != 0 || vd > 256 {
            return err(format!("Metal attention_ws: {heads} query heads over {kv} key heads of {hd} (values {vd})"));
        }
        need(
            "attention_ws",
            &[
                (q, 0, sz(&[4, tokens, heads, hd]), "queries"),
                (kc, 0, sz(&[4, ctx, kv, hd]), "keys"),
                (vc, 0, sz(&[4, ctx, kv, vd]), "values"),
                (out, 0, sz(&[4, tokens, heads, vd]), "output"),
                (pos, 0, sz(&[4, tokens]), "positions"),
                (sinks.unwrap_or(pos), 0, if sinks.is_some() { sz(&[4, heads]) } else { 0 }, "sinks"),
            ],
        )?;
        below(pos, tokens, ctx, "attention_ws")?;
        let a = [
            Arg::B(q),
            Arg::B(kc),
            Arg::B(vc),
            Arg::B(out),
            Arg::B(pos),
            Arg::U32(u(heads)?),
            Arg::U32(u(kv)?),
            Arg::U32(u(hd)?),
            Arg::U32(u(vd)?),
            Arg::F32(scale),
            Arg::U32(u(window)?),
            Arg::B(sinks.unwrap_or(pos)),
            Arg::U32(sinks.is_some() as u32),
            Arg::U32(u(ctx)?),
        ];
        self.run("attention_ws", &a, (heads, tokens, 1))
    }

    /// The format kernels' launches (formats.metal): each holds the pack's buffers to the bytes its shape's steps reach (`pack_reach`), the
    /// activations and the output to the rows, columns and tokens, before the kernel runs. A tiered block or a 12-bit run is read only below the aux
    /// buffer's own length, which the launch passes (not a number from the file).
    pub fn gq_product(&mut self, x: &Buf, p: &PackRef, y: &Buf, tokens: usize, row0: usize, n: usize) -> Result<()> {
        let steps = pack_reach("gq_product", p)?;
        if row0 % 64 != 0 || n % 64 != 0 || row0.checked_add(n).is_none_or(|e| e > p.rows) {
            return err(format!("Metal gq_product: rows {row0} to {} of a pack of {}", row0.saturating_add(n), p.rows));
        }
        need("gq_product", &[(x, 0, sz(&[4, tokens, p.cols]), "input"), (y, 0, sz(&[4, tokens, n]), "output")])?;
        let _ = steps;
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

    /// The experts' gather: `pairs` rows of y [pairs, rows / experts], pair j the row j / topk of x times expert ids[j]'s matrix (an id past the last
    /// gives zeros).
    #[allow(clippy::too_many_arguments)]
    pub fn gq_gather(&mut self, x: &Buf, p: &PackRef, ids: &Buf, y: &Buf, pairs: usize, topk: usize, experts: usize) -> Result<()> {
        pack_reach("gq_gather", p)?;
        let o = if experts > 0 && p.rows % experts == 0 { p.rows / experts } else { 0 };
        if o == 0 || o % 64 != 0 || topk == 0 || pairs % topk != 0 {
            return err(format!("Metal gq_gather: {pairs} pairs, {topk} a token, over {experts} experts of a pack of {} rows", p.rows));
        }
        need("gq_gather", &[(x, 0, sz(&[4, pairs / topk, p.cols]), "input"), (ids, 0, sz(&[4, pairs]), "experts"), (y, 0, sz(&[4, pairs, o]), "output")])?;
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
            Arg::U32(u(topk)?),
            Arg::U32(p.fmt),
            Arg::U32(u(p.aux.bytes)?),
            Arg::U32(p.words[0]),
            Arg::U32(p.words[1]),
            Arg::U32(p.words[2]),
        ];
        self.run("gq_gather", &a, (o / 64, pairs, 1))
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

    /// The experts' gather over the MLX affine stack `p` of `experts` matrices end to end: columns `at` to `at + rows / experts` of y [pairs, width], pair j
    /// the row j / topk of x times expert ids[j]'s matrix turned (an id past the last gives zeros).
    #[allow(clippy::too_many_arguments)]
    pub fn gq_affine_gather(
        &mut self,
        x: &Buf,
        p: &AfRef,
        ids: &Buf,
        y: &Buf,
        pairs: usize,
        topk: usize,
        experts: usize,
        (width, at): (usize, usize),
    ) -> Result<()> {
        affine_reach("gq_affine_gather", p)?;
        let o = if experts > 0 && p.rows % experts == 0 { p.rows / experts } else { 0 };
        if o == 0 || topk == 0 || pairs % topk != 0 || at.checked_add(o).is_none_or(|e| e > width) {
            return err(format!("Metal gq_affine_gather: {pairs} pairs, {topk} a token, over {experts} experts of {} rows, at {at} of {width}", p.rows));
        }
        need(
            "gq_affine_gather",
            &[(x, 0, sz(&[4, pairs / topk, p.cols]), "input"), (ids, 0, sz(&[4, pairs]), "experts"), (y, 0, sz(&[4, pairs, width]), "output")],
        )?;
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
            Arg::U32(u(topk)?),
            Arg::U32(p.bits),
            Arg::U32(u(p.group)?),
            Arg::U32(p.dt),
            Arg::U32(u(width)?),
            Arg::U32(u(at)?),
        ];
        self.run("gq_affine_gather", &a, (o, pairs, 1))
    }

    /// A mixture of experts' choice of each of `tokens` tokens: logits [tokens, experts] to ids and weights [tokens, topk] (`score` as moe.metal's). The
    /// choice is one lane's loop of topk x experts x topk steps a token: experts at most `MOE_EXPERTS`, topk at most `MOE_TOPK`.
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
    ) -> Result<()> {
        if experts == 0 || experts > MOE_EXPERTS || topk == 0 || topk > experts.min(MOE_TOPK) || score > 2 {
            return err(format!("Metal moe_route: {topk} of {experts} experts (at most {MOE_TOPK} of {MOE_EXPERTS})"));
        }
        need(
            "moe_route",
            &[(logits, 0, sz(&[4, tokens, experts]), "logits"), (ids, 0, sz(&[4, tokens, topk]), "choice"), (w, 0, sz(&[4, tokens, topk]), "weights")],
        )?;
        let a = [Arg::B(logits), Arg::B(ids), Arg::B(w), Arg::U32(u(experts)?), Arg::U32(u(topk)?), Arg::U32(score), Arg::U32(renorm as u32), Arg::F32(scale)];
        self.run("moe_route", &a, (tokens, 1, 1))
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

    /// The pass committed and waited for: every kernel's writes are in its buffers when this returns. A wait has the GPU's deadline (`DEADLINE`): the
    /// status is read until the buffer is done or has failed. A pass that failed or did not end in time is a lost device (`lost`): its kernels may still
    /// write what it was given, so nothing that ran it is to be used again.
    pub fn wait(self) -> Result<()> {
        self.wait_within(DEADLINE)
    }

    /// `wait` with the deadline `within` (a model's pass: from its expected time, `PassCost::deadline`).
    pub fn wait_within(mut self, within: std::time::Duration) -> Result<()> {
        self.ended = true;
        self.enc.endEncoding();
        self.cmd.commit();
        let t0 = std::time::Instant::now();
        let deadline = within.min(std::time::Duration::from_micros(self.gpu.deadline_us.load(std::sync::atomic::Ordering::Relaxed)));
        loop {
            match self.cmd.status() {
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => break,
                _ if t0.elapsed() >= deadline => {
                    return Err(lost(format!("a pass did not end within {:.3} s (a kernel that does not finish)", deadline.as_secs_f64())));
                }
                _ => std::thread::sleep(std::time::Duration::from_micros(50)),
            }
        }
        match self.cmd.status() {
            MTLCommandBufferStatus::Completed => Ok(()),
            s => Err(lost(format!(
                "a pass ended {s:?}: {}",
                self.cmd.error().map_or_else(|| "no error said".to_string(), |e| e.localizedDescription().to_string())
            ))),
        }
    }
}
