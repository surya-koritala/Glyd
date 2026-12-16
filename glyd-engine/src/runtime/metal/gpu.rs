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

/// The engine's Metal kernels, in the Metal shading language.
pub const SOURCE: &str = include_str!("kernels.metal");

/// The kernels' threads in a group: one SIMD group of 32 (each kernel's reductions are a SIMD group's).
pub const LANES: usize = 32;

/// The Apple GPU, its queue and the engine's kernels, each made into a pipeline once.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub name: String,
}

// SAFETY: Metal's devices, queues and pipeline states may be used from any thread (Apple's Metal documentation: "thread-safe"); a `Gpu` is used by one
// step at a time, and a pass's command buffer stays on the thread that made it.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// The kernels `kernels.metal` defines, by name: every one is made into a pipeline when the GPU is opened, so a kernel that does not compile fails there.
pub const KERNELS: &[&str] = &["matmul_bf16", "matmul_f32", "rms_norm", "silu_mul", "add_scaled", "rope", "kv_store", "attention"];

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
        Ok(Gpu { device, queue, pipes, name })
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
        Ok(Pass { gpu: self, cmd, enc })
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
        assert!((at + v.len()) * size <= self.bytes, "a write past a buffer's end");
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

/// One command buffer's kernels, encoded in order.
pub struct Pass<'g> {
    gpu: &'g Gpu,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Pass<'_> {
    /// Kernel `name` on `groups` (x, y, z) groups of `LANES` threads, its arguments bound at indices 0, 1, ... in order. Kernels of a pass run one after
    /// another (a compute encoder's dispatches are serial unless it says otherwise), so each reads what the ones before it wrote.
    pub fn run(&mut self, name: &str, args: &[Arg], groups: (usize, usize, usize)) -> Result<()> {
        let p = self.gpu.pipes.get(name).ok_or_else(|| Error(format!("Metal: no kernel {name}")))?;
        self.enc.setComputePipelineState(p);
        for (i, a) in args.iter().enumerate() {
            // SAFETY: the buffers outlive the pass (borrowed until `wait`, which the borrow of `self` orders after this call returns, and a buffer
            // dropped before the pass is done is kept alive by the command buffer's own reference to it); the constants are copied now.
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

    /// The pass committed and waited for: every kernel's writes are in its buffers when this returns; a kernel the GPU stopped is the error.
    pub fn wait(self) -> Result<()> {
        self.enc.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        match self.cmd.status() {
            MTLCommandBufferStatus::Completed => Ok(()),
            s => err(format!(
                "Metal: a pass ended {s:?}: {}",
                self.cmd.error().map_or_else(|| "no error said".to_string(), |e| e.localizedDescription().to_string())
            )),
        }
    }
}
