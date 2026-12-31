// glyd-engine's shared kernels: the small pieces of a layer of any family that are not a packed matrix product or the KV
// cache's attention (those are fold.cu's and attn.cu's; each family's own pieces are in its file: qwen35.cu, gemma4.cu, ...): row copies, the norms
// and the rotary, the gated activation, the logits' top-k and sums, the KV pages' tools, and dense bf16 products and a prompt's attention of their own.
// bf16 in memory, fp32 inside, one rounding where vLLM's native path rounds once. Built by build.rs into a fatbin and loaded with the driver.
#if defined(__HIPCC__)
#include "../../gpu/hip.h"  // AMD GPUs through HIP (build.rs, GLYD_HIP=1): the CUDA names the kernels use
#else
#include <cuda_bf16.h>
#endif
#include <math.h>
#include <stdint.h>
#include "../../gpu/turing.h"  // NVIDIA's Turing: what it lacks of Ampere's (empty elsewhere)
#if defined(GLYD_TURING) || defined(__HIP_PLATFORM_AMD__)
#define GLYD_BLOCK64 1  // a block has 64 KiB of shared memory at most: the kernels that take more elsewhere have a smaller shape (src/dev.rs `Dev::block64`)
#endif
#include "gemm_idx.h"

typedef __nv_bfloat16 bf16;

// A broken state's words before a kernel traps (device printf), in every build. None on AMD: a print there is a call to the host that the kernel waits
// for, over PCIe atomics that not every computer has, and the trap that follows is the driver's own error.
#ifdef __HIP_PLATFORM_AMD__
#define DEV_SAY(...) ((void)0)
#else
#define DEV_SAY(...) printf(__VA_ARGS__)
#endif

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }

// On Hopper a launch may begin before the one just before it on the stream has ended (src/dev.rs `Kernel::launch_early`): its blocks stand on the processors that are free and copy what they can before `earlier_done`,
// which comes back when that launch has ended and all it wrote is there to be read. `next_may_begin`, in the earlier kernel: once each of its blocks has come here or has ended, the next launch may begin, if it was
// launched so; any other waits for the end as ever. ONE RULE makes a single wait enough: a kernel says `next_may_begin` only right behind its own
// `earlier_done`, where everything queued before it has ended (in a launch that begins as ever, everything has by then, and the wait is none). So when a launch begins, only the one just before it can still be running.
// Nothing on other GPUs.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void next_may_begin() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void earlier_done() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
#else
__device__ __forceinline__ void next_may_begin() {}
__device__ __forceinline__ void earlier_done() {}
#endif

// The first statement of a kernel, and never anything else: the launch waits before anything it reads or writes, and then lets the next one begin. The build finds it in the kernel's text
// (build/kernel_types.rs, which stops at one that stands anywhere else), and src/dev.rs launches such a kernel early wherever a kernel comes just before it on the stream. So a kernel begins early because it waits,
// and no list of names can say so of one that does not.
__device__ __forceinline__ void waits_first() {
    earlier_done();
    next_may_begin();
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The sum over a block (blockDim.x a multiple of 32, at most 1024), the same on every thread.
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

// dst [K] = row `row` of src [., K].
extern "C" __global__ void copy_row(const bf16* src, int row, int K, bf16* dst) {
    waits_first();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < K; i += gridDim.x * blockDim.x) dst[i] = src[(size_t)row * K + i];
}

// dst rows <- src rows named by `pairs` ((dst row, src row) a pair; K a multiple of 8): block i copies pair i's row.
extern "C" __global__ void copy_rows(const bf16* src, const int2* pairs, int K, bf16* dst) {
    waits_first();
    const int2 p = pairs[blockIdx.x];
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)p.y * K);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)p.x * K);
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) d[i] = s[i];
}

// dst [n, w] (rows ds apart) = n rows of w values of src (rows ss apart), a value a thread: a prompt's part of a fused product's rows copied out (Op::Parts; one token's are read in place).
extern "C" __global__ void parts_rows(const bf16* src, long long ss, bf16* dst, long long ds, int w, int n) {
    waits_first();
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (long long)n * w) return;
    const long long r = e / w, c = e % w;
    dst[r * ds + c] = src[r * ss + c];
}

// The query and key heads of a qkv row [q heads | k heads | v heads] (each 128 channels): per head the RMSNorm with the
// head's weight (qw for the query heads, kw for the key heads), then rotary embedding in the NeoX layout (channel i with
// i + 64) by the position's cos and sin (bf16 tables [max_pos, 64]), all in fp32 and rounded once at the end. Query heads go to
// qo [M, nq 128], key heads to ko [M, nk 128]; the value heads stay where they are. Block (token, head), 64 threads.
extern "C" __global__ void qk_norm_rope(const bf16* qkv, int stride, const bf16* qw, const bf16* kw, const bf16* cs, const bf16* sn, const int* pos, bf16* qo, bf16* ko, int nq, int nk, float eps) {
    waits_first();
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // 64 threads: channels i and i + 64
    const bf16* x = qkv + (size_t)t * stride + (size_t)h * 128;
    const bool isq = h < nq;
    const bf16* w = isq ? qw : kw;
    float a = b2f(x[i]), b = b2f(x[i + 64]);
    float acc = block_sum(a * a + b * b);  // (two warps)
    float s = rsqrtf(acc / 128.f + eps);
    float n1 = a * s * b2f(w[i]);  // (no rounding between the norm and the rotation: vLLM's compiled graph fuses them)
    float n2 = b * s * b2f(w[i + 64]);
    int p = pos[t];
    float c = b2f(cs[(size_t)p * 64 + i]), sv = b2f(sn[(size_t)p * 64 + i]);
    float o1 = n1 * c - n2 * sv, o2 = n2 * c + n1 * sv;
    bf16* o = isq ? qo + (size_t)t * nq * 128 + (size_t)h * 128 : ko + (size_t)t * nk * 128 + (size_t)(h - nq) * 128;
    o[i] = f2b(o1);
    o[i + 64] = f2b(o2);
}

// A head's logits are floats, the product's sums as they are, and every reader of them below takes floats (the few layouts whose product only rounds have it widened first, `widen_bf16`).

// A float's bits as an unsigned number that grows with the value (-0 and +0 the same).
__device__ __forceinline__ unsigned f32_key(unsigned b) {
    if (b == 0x80000000u) b = 0;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// The value of such a number.
__device__ __forceinline__ float f32_of_key(unsigned key) { return __uint_as_float((key & 0x80000000u) ? key & 0x7FFFFFFFu : ~key); }

// A token t and its logit x as one number, the larger the earlier in a draw's order: the larger logit first, of equal ones the smaller token.
__device__ __forceinline__ unsigned long long draw_key(float x, int t) {
    return ((unsigned long long)f32_key(__float_as_uint(x)) << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)t);
}

// The first largest of each row of logits [rows, V], V a multiple of 8 (torch.argmax's choice among ties): row r's index into token[r], its value into value[r].
// Grid [rows, parts], 1024 threads: a row is read by `parts` blocks, 16 KiB each in turn, since one multiprocessor alone takes as long for a long row as the whole GPU for many. Each
// leaves its largest in most[r], and the last of them writes the row's and leaves most[r] and ended[r] zero, as the next launch needs them (one part: neither is touched).
extern "C" __global__ void argmax_f32(const float* logits, int V, int* token, float* value, unsigned long long* most, int* ended) {
    waits_first();
    const int row = blockIdx.x, parts = gridDim.y;
    logits += (size_t)row * V;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c * 4 < V; c += parts * blockDim.x) {  // (V a multiple of 8: 16-byte loads)
        const float4 q = *reinterpret_cast<const float4*>(logits + (size_t)c * 4);
        const float p[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float v = p[k];
            const int i = c * 4 + k;
            if (v > best || (v == best && i < bi)) {
                best = v;
                bi = i;
            }
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = best;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = blockDim.x >> 5;
        best = threadIdx.x < nw ? sv[threadIdx.x] : -INFINITY;
        bi = threadIdx.x < nw ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        if (threadIdx.x != 0) return;
        if (parts > 1) {
            if (bi != 0x7fffffff) atomicMax(&most[row], draw_key(best, bi));
            __threadfence();
            if (atomicAdd(&ended[row], 1) != parts - 1) return;
            __threadfence();
            const unsigned long long key = atomicExch(&most[row], 0ull);
            ended[row] = 0;
            best = key ? f32_of_key((unsigned)(key >> 32)) : -INFINITY;
            bi = key ? (int)(0xFFFFFFFFu - (unsigned)key) : 0x7fffffff;
        }
        token[row] = bi;
        value[row] = best;
    }
}

// The largest logits a row gives its reader, the host's candidates (`topk64_f32`).
#define TOPK 64

// The product y [n] (bf16) of a head whose kernels only round it (an old layout's), widened into the logits' floats x [n]. Grid-stride, 256 threads, eight values a thread
// at a time (n a multiple of 8, both on 16 bytes).
extern "C" __global__ void __launch_bounds__(256) widen_bf16(const bf16* y, long long n, float* x) {
    waits_first();
    for (long long c = blockIdx.x * 256ll + threadIdx.x; c * 8 < n; c += gridDim.x * 256ll) {
        const uint4 q = *reinterpret_cast<const uint4*>(y + c * 8);
        const bf16* p = reinterpret_cast<const bf16*>(&q);
        float4* d = reinterpret_cast<float4*>(x + c * 8);
        d[0] = make_float4(b2f(p[0]), b2f(p[1]), b2f(p[2]), b2f(p[3]));
        d[1] = make_float4(b2f(p[4]), b2f(p[5]), b2f(p[6]), b2f(p[7]));
    }
}

// A row's logits at n tokens: out[i] = row[idx[i]], each idx below the row's length (the host checks). A log-probability's token
// where it is not among the row's largest (src/sched.rs `pick`): that token's own logit, not the row.
extern "C" __global__ void __launch_bounds__(256) gather_f32(const float* row, const int* idx, int n, float* out) {
    waits_first();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = row[idx[i]];
}

// The 12-bit KV pages' arguments of n rows from their positions (src/dynamic/kvpages.rs): row r's slot, its block's page (tab[p / 16], or p / 16 where there is no table) times 16 plus p % 16;
// its length p + 1 and its window's first token (p + 1 - window, at least 0; window 0: 0) for each of its S parts of query heads (entries r S .. r S + S - 1: the decode attention's
// sequences). A padding row (a negative position) has slot -1 (not written) and length 0 (a zero output), and so has a row whose table names block 0 there: block 0 is no
// sequence's (a graph's capture runs a step at position 0 of a sequence that holds nothing; a pass's rows past the blocks their sequence holds), and rows of several tokens
// written to it at once would be runs of one page in one write (src/dynamic/kvpages.rs `clash`). A null output is not made. Row r's table is at tab + r tstride (the decode
// rows of several sequences, each its own: `row_tables`; 0: one table for every row).
extern "C" __global__ void __launch_bounds__(256) kv12_rows(const int* pos, int n, const int* tab, long long tstride, int window, int S, long long* slots, int* lens, int* first) {
    waits_first();
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= n) return;
    const int p = pos[r];
    if (slots) {
        const int b = p < 0 ? 0 : tab ? tab[(size_t)r * tstride + (p >> 4)] : p >> 4;
        slots[r] = p < 0 || (tab && b == 0) ? -1 : (long long)b * 16 + (p & 15);
    }
    if (!lens) return;
    for (int s = 0; s < S; s++) {
        lens[r * S + s] = p < 0 ? 0 : p + 1;
        first[r * S + s] = p < 0 || window <= 0 ? 0 : max(0, p + 1 - window);
    }
}

// The block tables of a pass's decode rows (src/dynamic/rows.rs `RowTabs`), one row of a sequence each: row r's sequence's table (row slot[r] of `tabs`, T entries a row) copied
// to rows r dup .. r dup + dup - 1 of `out` (a call of the library's decode takes a row's query heads as `dup` / its parts' sequences: each finds its row's table at a stride),
// the entries the row's position reads and writes (its window's first block, or the first, to its own). A padding row (slot or position negative) none: it reads and writes
// no key. Grid (x, n): x blocks of 256 entries at a time a row.
extern "C" __global__ void __launch_bounds__(256) row_tables(const int* tabs, long long T, const int* slot, const int* pos, int n, int window, int dup, int* out) {
    waits_first();
    const int r = blockIdx.y, s = r < n ? slot[r] : -1, p = r < n ? pos[r] : -1;
    if (s < 0 || p < 0) return;
    const int lo = window > 0 ? max(0, p + 1 - window) >> 4 : 0, hi = p >> 4;
    for (int b = lo + blockIdx.x * 256 + threadIdx.x; b <= hi; b += gridDim.x * 256) {
        const int v = tabs[(size_t)s * T + b];
        for (int j = 0; j < dup; j++) out[((size_t)r * dup + j) * T + b] = v;
    }
}

// A swap's copies (src/dynamic/swap.rs, R4d): item i is three words at items + 3 i, (source, destination, bytes), the bytes a multiple of 16 and both addresses 16-byte aligned;
// either side may be pinned host memory mapped into the device's addresses (the swap area), which the kernel then reads or writes over the link itself. A block an item at a time,
// its threads 16 bytes each: one launch moves a sequence's blocks of every layer, however scattered in their pools.
extern "C" __global__ void __launch_bounds__(256) swap_copy(const unsigned long long* items, int n) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const uint4* src = reinterpret_cast<const uint4*>(items[3 * i]);
        uint4* dst = reinterpret_cast<uint4*>(items[3 * i + 1]);
        const unsigned long long words = items[3 * i + 2] >> 4;
        for (unsigned long long w = threadIdx.x; w < words; w += 256) dst[w] = src[w];
    }
}

// A step's token ids for the embedding's lookup (src/dynamic/rows.rs: a step launched before the step before it has been read): row i's id is src[i] where that is a token
// (0 or more), else the token the step before chose in its head row -1 - src[i] (tok: the head's argmax, an int a row); and, where ids32 is not null, the same as ints for
// the operations that read the tokens (an n-gram embedding, routing by token).
extern "C" __global__ void __launch_bounds__(256) step_ids(const int* src, const int* tok, long long* ids, int* ids32, int n) {
    waits_first();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int s = src[i];
    const int t = s >= 0 ? s : tok[-1 - s];
    ids[i] = (long long)t;
    if (ids32) ids32[i] = t;
}

// The chance a draft head gives the token it chose, for n rows of a list as `step_ids` reads it (src[i] = -1 - row): 1 over the row's sum of exp(x - max) (`expsum_f32`), as fp32.
extern "C" __global__ void __launch_bounds__(256) row_chances(const int* src, const double* sums, int n, float* out) {
    waits_first();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = src[i] < 0 ? (float)(1.0 / sums[-1 - src[i]]) : 0.f;
}

// The row each of n sequences keeps last of a step whose rows carry guesses (src/dynamic/behind.rs `last_kept`): sequence i's rows are the `seqs[3 i + 1]` from row `seqs[3 i]` on, the first at position
// `seqs[3 i + 2]`; row r was run with the token given[r], and tok[r] was chosen after it. A guess stays where it is the token chosen after the row before it and every guess before it stayed. Into `out`,
// in lists of `cap` values: two of the pairs (i, its row) that `copy_rows` reads, one of -1 - its row as `step_ids` reads it, and `places` of the positions from its row's on.
extern "C" __global__ void __launch_bounds__(256) kept_rows(const int* seqs, const int* given, const int* tok, int n, int cap, int places, int* out) {
    waits_first();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int first = seqs[3 * i], rows = seqs[3 * i + 1], pos = seqs[3 * i + 2];
    int k = 0;
    while (k + 1 < rows && given[first + k + 1] == tok[first + k]) k++;
    out[2 * i] = i;
    out[2 * i + 1] = first + k;
    out[2 * cap + i] = -1 - (first + k);
    for (int d = 0; d < places; d++) out[(3 + d) * cap + i] = pos + k + d;
}

// The sum over each row of V logits [rows, V] of exp((x - max) / temp): the normalizer of the host's top-p cut over a row's largest logits (src/sampler.rs). The difference and the quotient in fp32 as the host forms them (the same
// exponents), each exponential by expf (within 2 ulp), eight of them added in fp32 and the eights in fp64: out[row] (topkcheck holds it within 2e-6 of the sum in fp64). maxv[row]: the row's largest (argmax_f32's value). V a multiple of 8.
// One block of 1024 threads a row.
extern "C" __global__ void expsum_f32(const float* logits, int V, const float* maxv, float temp, double* out) {
    waits_first();
    logits += (size_t)blockIdx.x * V;
    const float mx = maxv[blockIdx.x];
    double acc = 0.0;
    for (int c = threadIdx.x; c * 8 < V; c += blockDim.x) {  // (V a multiple of 8: 16-byte loads)
        const float4 a = *reinterpret_cast<const float4*>(logits + (size_t)c * 8), b = *reinterpret_cast<const float4*>(logits + (size_t)c * 8 + 4);
        const float p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) s += expf(__fdiv_rn(p[k] - mx, temp));
        acc += (double)s;
    }
    __shared__ double sh[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        double t = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) out[blockIdx.x] = t;
    }
}

// ---- What a head does after its product, and a prompt's log-probabilities (src/dynamic/score.rs): the head on every row of a prompt's pass, its logits made a block of B vocabulary entries
// at a time (`gemm3o`), what a log-probability takes of a row carried from block to block, so that no row's whole logits are ever held.

// The head's steps after its product on x [n, B], the entries from v0 on (a step's whole rows: v0 0, B the vocabulary), in the order the head has them and with no rounding between them: an
// entry's factor (chan [V], null: none), the multiplier (0: none), the soft-cap (0: none), the four-part correction (fix, null: none: with r0 .. r3 its first four numbers and t0 .. t3 the
// others, x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2), and the entries m0 to m1, which the head never writes (`kinds::Head::MASKED`).
extern "C" __global__ void __launch_bounds__(256) logits_steps_f32(float* x, int n, int B, int v0, const float* chan, float mult, float cap, const float* fix, int m0, int m1) {
    waits_first();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n * B; i += gridDim.x * 256) {
        const int t = v0 + i % B;
        float v = x[i];
        if (chan) v = __fmul_rn(v, chan[t]);
        if (mult > 0.f) v = __fmul_rn(v, mult);
        if (cap > 0.f) v = __fmul_rn(cap, tanhf(__fdiv_rn(v, cap)));
        if (fix) {
            const float lo = fmaxf(fix[0] - v, 0.f), hi = fmaxf(v - fix[1], 0.f), lo2 = fmaxf(fix[2] - v, 0.f), hi2 = fmaxf(v - fix[3], 0.f);
            v = v + fix[4] * lo + fix[5] * hi + fix[6] * lo2 * lo2 + fix[7] * hi2 * hi2;
        }
        x[i] = t >= m0 && t < m1 ? __uint_as_float(0xfefe0000u) : v;
    }
}

// x [n] += y [n], floats: a drafting head's second matrix's output on its first's logits.
extern "C" __global__ void __launch_bounds__(256) logits_add_f32(float* x, const float* y, int n) {
    waits_first();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) x[i] += y[i];
}

// A block's part of each row's figures, x [n, B] the entries from v0 on (B a multiple of 8) and tok, val [n, TOPK] its largest (`topk64_f32`), into what the blocks before left (v0 0: nothing yet):
// the TOPK largest of both, largest first, equal values by the smaller entry (ctok, cval); the sum of exp(x - the largest of both), eight terms added in fp32 and the eights in fp64 as `expsum_f32`'s,
// the sum before brought to the new largest; and the logit of the row's token next[row], where it is one of the block's. One block of 1024 threads a row.
extern "C" __global__ void __launch_bounds__(1024) logits_fold_f32(const float* x, int B, int v0, const int* next, const int* tok, const float* val, int* ctok, float* cval, double* sum, float* own) {
    waits_first();
    __shared__ float a[TOPK], b[TOPK];
    __shared__ int at[TOPK], bt[TOPK];
    __shared__ double sh[32];
    const size_t r = blockIdx.x;
    const float* row = x + r * B;
    const int tid = threadIdx.x;
    const bool more = v0 > 0;
    if (tid < TOPK) {
        a[tid] = more ? cval[r * TOPK + tid] : -INFINITY;
        at[tid] = more ? ctok[r * TOPK + tid] : 0;
        b[tid] = val[r * TOPK + tid];
        bt[tid] = v0 + tok[r * TOPK + tid];
    }
    __syncthreads();
    const float mx = more ? fmaxf(a[0], b[0]) : b[0];
    double acc = 0.0;
    for (int c = tid; c * 8 < B; c += blockDim.x) {
        const float4 p = *reinterpret_cast<const float4*>(row + (size_t)c * 8), q = *reinterpret_cast<const float4*>(row + (size_t)c * 8 + 4);
        const float s = expf(p.x - mx) + expf(p.y - mx) + expf(p.z - mx) + expf(p.w - mx) + expf(q.x - mx) + expf(q.y - mx) + expf(q.z - mx) + expf(q.w - mx);
        acc += (double)s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((tid & 31) == 0) sh[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        double t = tid < (blockDim.x >> 5) ? sh[tid] : 0.0;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (tid == 0) {
            sum[r] = more ? t + sum[r] * exp((double)a[0] - (double)mx) : t;
            const int k = next[r] - v0;
            if (k >= 0 && k < B) own[r] = row[k];
        }
    }
    // (each of the two lists is in order: an entry's place is its own plus those of the other list before it, where equal values are the earlier block's first)
    if (tid < TOPK) {
        int ra = tid, rb = tid;
        for (int k = 0; k < TOPK; k++) {
            ra += b[k] > a[tid] ? 1 : 0;
            rb += more && a[k] >= b[tid] ? 1 : 0;
        }
        if (more && ra < TOPK) {
            cval[r * TOPK + ra] = a[tid];
            ctok[r * TOPK + ra] = at[tid];
        }
        if (rb < TOPK) {
            cval[r * TOPK + rb] = b[tid];
            ctok[r * TOPK + rb] = bt[tid];
        }
    }
}

// ---- The row a request's draw sees, made on the GPU (src/sampler.rs `Proc`, `Resolved`; src/kern/mod.rs `ProcGpu`): the penalties, a bias and the tokens taken out (an allowed list,
// a grammar's mask, a least length) put on the model's row before its candidates, sums and buckets are made, so that the host draws from those of the row it would have made and
// never reads the row. Row r of W (floats, V a row) is made from row src[r] of the step's logits; mask: `words` words a row (1 + (V + 31) / 32), the first nonzero where the row
// has a mask, then token t's bit in word 1 + t / 32, bit t % 32.

// Each token's logit where the row's mask allows it, -inf where it does not (as the host's sampler takes a token out). V a multiple of 8; grid (x, rows), 256 threads, eight tokens a thread
// at a time.
extern "C" __global__ void __launch_bounds__(256) proc_fill(const float* logits, int V, const int* src, const unsigned* mask, int words, float* W) {
    waits_first();
    const int r = blockIdx.y;
    const float* row = logits + (size_t)src[r] * V;
    const unsigned* m = mask + (size_t)r * words;
    const bool held = m[0] != 0u;
    float* out = W + (size_t)r * V;
    for (int c = blockIdx.x * 256 + threadIdx.x; c * 8 < V; c += gridDim.x * 256) {
        const float4 a = *reinterpret_cast<const float4*>(row + (size_t)c * 8), b = *reinterpret_cast<const float4*>(row + (size_t)c * 8 + 4);
        const float p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const unsigned mb = held ? (m[1 + (c >> 2)] >> ((c & 3) * 8)) & 0xFFu : 0xFFu;
        float o[8];
#pragma unroll
        for (int k = 0; k < 8; k++) o[k] = ((mb >> k) & 1u) ? p[k] : -INFINITY;
        float4* d = reinterpret_cast<float4*>(out + (size_t)c * 8);
        d[0] = make_float4(o[0], o[1], o[2], o[3]);
        d[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
}

// The changed tokens' logits, after proc_fill on the same stream: entry i is (token, W's row, flags, said) at ent[i] and its bias at bias[i]; flags 1: a bias, 2: the repetition penalty,
// 4: an end token put back at 0; said: the times the answer has said it (the presence and frequency penalties; 0: none); scal[row]: (repetition, presence, frequency, unused). Each made
// from the model's logit as the host's sampler makes it, in its order and each operation rounded alone (no fused multiply-add): the bias added, -inf where the mask does not allow the
// token, 0 where it is put back, divided by the repetition penalty where above 0 (else multiplied by it), the presence penalty plus the frequency penalty times said taken off. A token
// is in a row's entries once.
extern "C" __global__ void __launch_bounds__(256) proc_entries(const float* logits, int V, const int* src, const unsigned* mask, int words, const int4* ent, const float* bias, int n, const float4* scal, float* W) {
    waits_first();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int4 e = ent[i];
    const int t = e.x, r = e.y, flags = e.z;
    const unsigned said = (unsigned)e.w;
    const unsigned* m = mask + (size_t)r * words;
    const bool ok = m[0] == 0u || ((m[1 + (t >> 5)] >> (t & 31)) & 1u) != 0u;
    const float4 s = scal[r];
    float x = logits[(size_t)src[r] * V + t];
    if (flags & 1) x = __fadd_rn(x, bias[i]);
    if (!ok) x = -INFINITY;
    if (flags & 4) x = 0.f;
    if (flags & 2) x = x > 0.f ? __fdiv_rn(x, s.x) : __fmul_rn(x, s.x);
    if (said) x = __fsub_rn(x, __fadd_rn(s.y, __fmul_rn(s.z, __uint2float_rn(said))));
    W[(size_t)r * V + t] = x;
}

// The same changes put on the model's row itself, for the token that the step chooses there (src/kern/mod.rs `LaidRows`): what draws from the row behind this (`draw_rows`), and the
// steps behind that, find it as the request has it. Row r's changes go on head row src[r]: its mask as proc_fill reads it, its entries ent[from[r]] up to ent[from[r + 1]] with their biases
// and scal[r] as proc_entries reads them, a token once; the bit of a token that is put back at 0 (flag 4) is set in the mask. The entries come first, while the row is the model's own, and
// the tokens taken out after them. maxv[src[r]] and tok[src[r]] are then the changed row's largest and its token, of equal ones the smaller (all taken out: -inf and token 0). One block of
// 1024 threads a row; V a multiple of 8.
extern "C" __global__ void __launch_bounds__(1024) lay_rows(float* logits, int V, const int* src, const int* from, const unsigned* mask, int words, const int4* ent, const float* bias, const float4* scal, float* maxv, int* tok) {
    __shared__ float most[32];
    __shared__ int whose[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, head = src[r];
    float* row = logits + (size_t)head * V;
    const unsigned* m = mask + (size_t)r * words;
    const bool held = m[0] != 0u;
    const float4 s = scal[r];
    const int last = from[r + 1];
    for (int i = from[r] + tid; i < last; i += blockDim.x) {
        const int4 e = ent[i];
        const unsigned said = (unsigned)e.w;
        float x = row[e.x];
        if (e.z & 1) x = __fadd_rn(x, bias[i]);
        if (e.z & 4) x = 0.f;
        if (e.z & 2) x = x > 0.f ? __fdiv_rn(x, s.x) : __fmul_rn(x, s.x);
        if (said) x = __fsub_rn(x, __fadd_rn(s.y, __fmul_rn(s.z, __uint2float_rn(said))));
        row[e.x] = x;
    }
    __syncthreads();
    float best = -INFINITY;
    int at = 0;
    for (int c = tid; c * 8 < V; c += blockDim.x) {
        float4* d = reinterpret_cast<float4*>(row + (size_t)c * 8);
        const float4 a = d[0], b = d[1];
        float p[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const unsigned mb = held ? (m[1 + (c >> 2)] >> ((c & 3) * 8)) & 0xFFu : 0xFFu;
        if (mb != 0xFFu) {
#pragma unroll
            for (int k = 0; k < 8; k++)
                if (!((mb >> k) & 1u)) p[k] = -INFINITY;
            d[0] = make_float4(p[0], p[1], p[2], p[3]);
            d[1] = make_float4(p[4], p[5], p[6], p[7]);
        }
#pragma unroll
        for (int k = 0; k < 8; k++)
            if (p[k] > best) {
                best = p[k];
                at = c * 8 + k;
            }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, best, o);
        const int t = __shfl_xor_sync(0xffffffffu, at, o);
        if (x > best || (x == best && t < at)) {
            best = x;
            at = t;
        }
    }
    if (lane == 0) {
        most[warp] = best;
        whose[warp] = at;
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < (int)(blockDim.x >> 5); i++)
            if (most[i] > best || (most[i] == best && whose[i] < at)) {
                best = most[i];
                at = whose[i];
            }
        maxv[head] = best;
        tok[head] = at;
    }
}

// A row's TOPK largest, of rows of V floats (a step's logits or W; V a multiple of 8 and at least TOPK): row r's, largest first, equal values by the smaller index (-0 and +0 equal), into tok
// and val at row dst[r] (null: r). Four histograms of 8 bits each find the TOPK-th largest key (the high byte over the row, each next byte over the values whose higher bytes are those
// found); one pass in index order takes every value above it and the first of those equal to it, by block-wide counts; a last step ranks the TOPK. One block of 1024 threads a row.
extern "C" __global__ void __launch_bounds__(1024) topk64_f32(const float* W, int V, const int* dst, int* tok, float* val) {
    waits_first();
    __shared__ unsigned hist[256];
    __shared__ unsigned hist32[256 * 32];  // a lane's counters apart from the other lanes' (the values of a row crowd into a few bins: counters shared by a warp's lanes would be updated one lane at a time)
    __shared__ unsigned sel[3];            // the key's bytes found so far, the values above them, how many equal ones to take
    __shared__ int s_idx[TOPK];
    __shared__ unsigned s_bits[TOPK];
    __shared__ unsigned wg[32], we[32];
    __shared__ unsigned run[2];
    const uint4* row = reinterpret_cast<const uint4*>(W + (size_t)blockIdx.x * V);
    const int nch = V / 8;  // eight floats: two 16-byte loads
    const int lane0 = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        sel[0] = 0;
        sel[1] = 0;
    }
    for (int d = 0; d < 4; d++) {
        const int shift = 24 - 8 * d;
        for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) hist32[i] = 0;
        __syncthreads();
        const unsigned prefix = sel[0];
        for (int c = threadIdx.x; c < nch; c += blockDim.x) {
            const uint4 a = row[2 * c], b = row[2 * c + 1];
            const unsigned u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const unsigned key = f32_key(u[k]);
                if (d == 0 || (key >> (shift + 8)) == prefix) atomicAdd(&hist32[((key >> shift) & 0xFFu) * 32 + lane0], 1u);
            }
        }
        __syncthreads();
        for (int b = threadIdx.x; b < 256; b += blockDim.x) {
            unsigned t = 0;
            for (int l = 0; l < 32; l++) t += hist32[b * 32 + l];
            hist[b] = t;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned want = TOPK - sel[1];
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; b--) {
                if (acc + hist[b] >= want) break;
                acc += hist[b];
            }
            sel[0] = (prefix << 8) | (unsigned)b;
            sel[1] += acc;
            sel[2] = want - acc;
        }
        __syncthreads();
    }
    const unsigned thr = sel[0], n_above = sel[1], need_eq = sel[2];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    if (threadIdx.x == 0) {
        run[0] = 0;
        run[1] = 0;
    }
    __syncthreads();
    // the values above the threshold, and the first `need_eq` equal to it, in index order
    for (int base = 0; base < nch; base += blockDim.x) {
        const int c = base + threadIdx.x;
        unsigned bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned gm = 0, em = 0;  // bit k: element k is above the threshold, equal to it
        if (c < nch) {
            const uint4 a = row[2 * c], b = row[2 * c + 1];
            bits[0] = a.x;
            bits[1] = a.y;
            bits[2] = a.z;
            bits[3] = a.w;
            bits[4] = b.x;
            bits[5] = b.y;
            bits[6] = b.z;
            bits[7] = b.w;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const unsigned key = f32_key(bits[k]);
                gm |= (key > thr ? 1u : 0u) << k;
                em |= (key == thr ? 1u : 0u) << k;
            }
        }
        const unsigned g = __popc(gm), e = __popc(em);
        unsigned ig = g, ie = e;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned tg = __shfl_up_sync(0xffffffffu, ig, o), te = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o) {
                ig += tg;
                ie += te;
            }
        }
        if (lane == 31) {
            wg[warp] = ig;
            we[warp] = ie;
        }
        __syncthreads();
        unsigned wog = 0, woe = 0;
        for (int w = 0; w < warp; w++) {
            wog += wg[w];
            woe += we[w];
        }
        unsigned tot_g = 0, tot_e = 0;
        for (int w = 0; w < nwarps; w++) {
            tot_g += wg[w];
            tot_e += we[w];
        }
        unsigned og = run[0] + wog + ig - g, oe = run[1] + woe + ie - e;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if ((gm >> k) & 1u) {
                s_idx[og] = c * 8 + k;
                s_bits[og] = bits[k];
                og++;
            }
            if ((em >> k) & 1u) {
                if (oe < need_eq) {
                    s_idx[n_above + oe] = c * 8 + k;
                    s_bits[n_above + oe] = bits[k];
                }
                oe++;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            run[0] += tot_g;
            run[1] += tot_e;
        }
        __syncthreads();
    }
    // the ranks: by key, largest first, the smaller index first among equal keys
    if (threadIdx.x < TOPK) {
        const int j = threadIdx.x;
        const unsigned kj = f32_key(s_bits[j]);
        const int ij = s_idx[j];
        int rank = 0;
        for (int m = 0; m < TOPK; m++) {
            const unsigned km = f32_key(s_bits[m]);
            rank += (km > kj || (km == kj && s_idx[m] < ij)) ? 1 : 0;
        }
        const size_t o = (size_t)(dst ? dst[blockIdx.x] : (int)blockIdx.x) * TOPK + rank;
        tok[o] = ij;
        val[o] = __uint_as_float(s_bits[j]);
    }
}

// ---- A draw's weights (src/sampler.rs `weight`, `key`, `Query`, `View`): a token's weight is exp(q) for q = (x - max) / temp as a whole number of 2^-40, made by the host's float
// operations in the host's order, each rounded alone, so that every sum of weights a draw takes is the host's to the bit, in any order (whole numbers); a token's key falls along the
// draw's order (the larger logit first, the smaller token of equal ones). Rows of floats, the model's logits or W; a token of -inf is in no sum.

__device__ __forceinline__ unsigned long long draw_weight(float q) {
    if (!(q > -32.f)) return 0ull;
    if (q >= 0.f) return 1ull << 40;
    const float k = rintf(__fmul_rn(q, __uint_as_float(0x3FB8AA3Bu)));
    const float r = __fsub_rn(__fsub_rn(q, __fmul_rn(k, __uint_as_float(0x3F318000u))), __fmul_rn(k, __uint_as_float(0xB95E8083u)));
    const unsigned c[6] = {0x3F000000u, 0x3E2AAAABu, 0x3D2AAAABu, 0x3C088889u, 0x3AB60B61u, 0x39500D01u};
    float p = __uint_as_float(c[5]);
#pragma unroll
    for (int i = 4; i >= 0; i--) p = __fadd_rn(__fmul_rn(p, r), __uint_as_float(c[i]));
    p = __fadd_rn(__fmul_rn(p, r), 1.f);
    p = __fadd_rn(__fmul_rn(p, r), 1.f);
    const unsigned b = __float_as_uint(p);
    const unsigned long long m = (b & 0x7FFFFFu) | 0x800000u;
    const int sh = (int)((b >> 23) & 0xFFu) - 127 - 23 + (int)k + 40;
    return sh >= 0 ? (m << sh) : (sh > -64 ? (m >> -sh) : 0ull);
}

// The sum over row blockIdx.x of the weights of its tokens (not -inf) about maxv[row] (its largest) at temp, into out[row]: a draw's total (src/sampler.rs `View::total`), made with a
// step's candidates. One block of 1024 threads a row.
extern "C" __global__ void __launch_bounds__(1024) draw_total(const float* rows, int V, const float* maxv, float temp, unsigned long long* out) {
    waits_first();
    const float* row = rows + (size_t)blockIdx.x * V;
    const float mx = maxv[blockIdx.x];
    unsigned long long acc = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float x = row[i];
        if (x > -INFINITY) acc += draw_weight(__fdiv_rn(__fsub_rn(x, mx), temp));
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ unsigned long long sh[32];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        unsigned long long t = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0ull;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) out[blockIdx.x] = t;
    }
}

// A query of a row (src/sampler.rs `Query`): its tokens (not -inf) whose keys lie in [lo, hi] and whose quotients (x - mx) / temp are qmin or more, in 256 bins by bits shift ..
// shift + 8 of their keys: each bin's count, weight, least and greatest key, into out (count: 256 u32, then weight, least, most: 256 u64 each). A thread takes a run of the row and
// adds to the bins once a run of tokens of one bin ends (a flat row's tokens are mostly of a few bins). One block of 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) draw_bins(const float* row, int V, float mx, float temp, unsigned long long lo, unsigned long long hi, float qmin, int shift, unsigned* out) {
    waits_first();
    __shared__ unsigned cnt[256];
    __shared__ unsigned long long wsum[256], least[256], most[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        cnt[i] = 0;
        wsum[i] = 0;
        least[i] = ~0ull;
        most[i] = 0;
    }
    __syncthreads();
    const int per = (V + blockDim.x - 1) / blockDim.x, a = threadIdx.x * per, e = min(V, a + per);
    int bin = -1;
    unsigned c = 0;
    unsigned long long w = 0, kl = ~0ull, kh = 0;
    for (int i = a; i < e; i++) {
        const float x = row[i];
        if (!(x > -INFINITY)) continue;
        const unsigned long long k = draw_key(x, i);
        const float q = __fdiv_rn(__fsub_rn(x, mx), temp);
        if (k < lo || k > hi || !(q >= qmin)) continue;
        const int b = (int)((k >> shift) & 0xFFull);
        if (b != bin) {
            if (bin >= 0) {
                atomicAdd(&cnt[bin], c);
                atomicAdd(&wsum[bin], w);
                atomicMin(&least[bin], kl);
                atomicMax(&most[bin], kh);
            }
            bin = b;
            c = 0;
            w = 0;
            kl = ~0ull;
            kh = 0;
        }
        c++;
        w += draw_weight(q);
        kl = min(kl, k);
        kh = max(kh, k);
    }
    if (bin >= 0) {
        atomicAdd(&cnt[bin], c);
        atomicAdd(&wsum[bin], w);
        atomicMin(&least[bin], kl);
        atomicMax(&most[bin], kh);
    }
    __syncthreads();
    unsigned long long* o64 = reinterpret_cast<unsigned long long*>(out + 256);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        out[i] = cnt[i];
        o64[i] = wsum[i];
        o64[256 + i] = least[i];
        o64[512 + i] = most[i];
    }
}

// The tokens of a query (as `draw_bins`', without the bins): token and logit into tok and val, cap at most, how many there are into n[0] (zeroed before; more than cap: some left out).
extern "C" __global__ void __launch_bounds__(256) draw_tokens(const float* row, int V, float mx, float temp, unsigned long long lo, unsigned long long hi, float qmin, int cap, unsigned* n, int* tok, float* val) {
    waits_first();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        const float x = row[i];
        if (!(x > -INFINITY)) continue;
        const unsigned long long k = draw_key(x, i);
        if (k < lo || k > hi || !(__fdiv_rn(__fsub_rn(x, mx), temp) >= qmin)) continue;
        const unsigned j = atomicAdd(n, 1u);
        if (j < (unsigned)cap) {
            tok[j] = i;
            val[j] = x;
        }
    }
}

// ---- A draw made with the step (src/sampler.rs `Draw`, whose layout RowDraw is): the token of a head row drawn on the GPU, seed for seed the host's, so that the step after this
// one can read it here. The top-k, the min-p's floor and the top-p's share each keep a first part of the draw's order: what all three keep weighs what the lightest does, and the
// draw's point falls in that weight. So up to three places are looked for in the order, the first by a count of tokens, the others by a sum of weights. The top of the order goes into
// a list of DRAW_LIST tokens at most, sorted, each with the weight of all up to it, and a place in it is read off; a place past it is narrowed down to a list of its own.
struct RowDraw {
    float temp, qmin;          // the temperature; the least quotient (logit - largest) / temp kept (-inf: any)
    int k;                     // the top-k (0: none)
    unsigned pm;               // the top-p, pm 2^-ps (ps -1: none)
    int ps;
    int row;                   // the head row
    unsigned long long point;  // the generator's number, 53 bits
};

#define DRAW_LIST 1024    // the tokens of a sorted list: one a thread
#define DRAW_STEPS 8.f    // the first count's bins: eighths of the temperature below the largest logit
#define DRAW_WEIGHS 224   // the bins whose tokens can weigh: at 28 temperatures below the largest a weight, 2^40 exp(-28), is under one and so none

// The first count's bin of a logit x: how far it is under the row's largest, in steps.
__device__ __forceinline__ int draw_gap(float x, float mx, float steps) { return min((int)__fmul_rn(__fsub_rn(mx, x), steps), 255); }

// floor(x 2^-s) of the 128-bit x = (hi, lo), one more where bits are lost; s from 0 to 149.
__device__ __forceinline__ unsigned long long shift_up(unsigned long long hi, unsigned long long lo, int s) {
    if (s >= 128) return (hi | lo) ? 1ull : 0ull;
    if (s >= 64) {
        const int t = s - 64;
        const unsigned long long lost = lo | (t ? hi & ((1ull << t) - 1) : 0ull);
        return (hi >> t) + (lost ? 1ull : 0ull);
    }
    if (s == 0) return lo;
    return ((hi << (64 - s)) | (lo >> s)) + ((lo & ((1ull << s) - 1)) ? 1ull : 0ull);
}

// A sorted list of a draw: thread t's token is the t-th of it in the draw's order (key 0: none), w its weight and upto the weight of the list's tokens up to it, it included.
struct DrawList {
    unsigned long long key, w, upto;
};

// The list of the n tokens (1 to DRAW_LIST) whose keys are in sh[0 .. n), the rest of sh[DRAW_LIST] zeros: a bitonic network, whose partners within a warp trade by shuffles, then a
// prefix sum. sh is overwritten.
__device__ __forceinline__ DrawList draw_list(unsigned long long* sh, int n, float mx, float temp) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned long long k = sh[t];
    __syncthreads();
    for (int size = 2; size < 2 * n; size <<= 1) {
        // (the first turn of a size pairs its two sorted halves end to end, the others halves of halves: the larger key always goes to the smaller place)
        for (int m = size - 1, half = size >> 1; half > 0; half >>= 1, m = half) {
            unsigned long long o;
            if (m < 32) {
                o = __shfl_xor_sync(0xffffffffu, k, m);
            } else {
                sh[t] = k;
                __syncthreads();
                o = sh[t ^ m];
                __syncthreads();
            }
            k = t < (t ^ m) ? max(k, o) : min(k, o);
        }
    }
    DrawList l;
    l.key = k;
    l.w = k ? draw_weight(__fdiv_rn(__fsub_rn(f32_of_key((unsigned)(k >> 32)), mx), temp)) : 0ull;
    l.upto = l.w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffffu, l.upto, o);
        if (lane >= o) l.upto += v;
    }
    if (lane == 31) sh[warp] = l.upto;
    __syncthreads();
    for (int i = 0; i < warp; i++) l.upto += sh[i];
    __syncthreads();
    return l;
}

// What a draw cut its row to, for the check of a guess at its place (guesses.cu): the tokens left weigh `kept` together, and are those at the floor or above whose keys are `low` or more.
struct DrawCut {
    unsigned long long kept, low;
};

// One block of 1024 threads a draw. maxv: each head row's largest, tok: its token, the largest logit's (the head's own), which the draw's takes the place of. cuts: each draw's cut, or 0.
extern "C" __global__ void __launch_bounds__(1024) draw_rows(const float* logits, int V, const RowDraw* draws, const float* maxv, int* tok, DrawCut* cuts) {
    waits_first();
    __shared__ unsigned long long room[256 * 16];  // the first count, a lane's counters apart from the other lanes' (as topk64_f32's); then a list's keys, or a narrowing's bins
    __shared__ unsigned long long part[32][2];     // a warp's sums: the weight of the whole row, and of the tokens at the floor or above
    __shared__ unsigned long long want, kept, list, lo, hi, before, upto, hit, low;
    __shared__ unsigned n, held, tokens;           // tokens: of the order before lo's range
    __shared__ int task;                           // what is looked for next (0: nothing left, 1: the top-k's last token, 2: the top-p's, 3: the draw's)
    __shared__ float edge;
    const RowDraw d = draws[blockIdx.x];
    const float4* row = reinterpret_cast<const float4*>(logits + (size_t)d.row * V);
    const float mx = maxv[d.row], steps = __fdiv_rn(DRAW_STEPS, d.temp);
    const int nch = V / 4, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned* lanes = reinterpret_cast<unsigned*>(room);
    // the row once: its tokens by how far under the largest they are (a count that grows as the draw's order goes), and the weights' sums
    for (int i = tid; i < 256 * 16; i += blockDim.x) room[i] = 0;
    __syncthreads();
    unsigned long long all = 0, floored = 0;
    for (int c = tid; c < nch; c += blockDim.x) {
        const float4 v4 = row[c];
        const float x4[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float x = x4[j];
            if (!(x > -INFINITY)) continue;
            atomicAdd(&lanes[draw_gap(x, mx, steps) * 32 + lane], 1u);
            const float q = __fdiv_rn(__fsub_rn(x, mx), d.temp);
            const unsigned long long w = draw_weight(q);
            all += w;
            if (q >= d.qmin) floored += w;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        all += __shfl_xor_sync(0xffffffffu, all, o);
        floored += __shfl_xor_sync(0xffffffffu, floored, o);
    }
    if (lane == 0) {
        part[warp][0] = all;
        part[warp][1] = floored;
    }
    __syncthreads();
    for (int b = tid; b < 256; b += blockDim.x) {
        unsigned t = 0;
        for (int l = 0; l < 32; l++) t += lanes[b * 32 + l];
        lanes[b * 32] = t;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned long long a = 0, f = 0;
        for (int i = 0; i < (int)(blockDim.x >> 5); i++) {
            a += part[i][0];
            f += part[i][1];
        }
        // (the list: as many whole bins from the top as it holds)
        unsigned in = 0, weigh = 0;
        int b = 0;
        for (; b < DRAW_WEIGHS && in + lanes[b * 32] <= DRAW_LIST; b++) in += lanes[b * 32];
        for (int i = 0; i < DRAW_WEIGHS; i++) weigh += lanes[i * 32];
        edge = (float)b;
        n = in;
        held = 0;
        list = a;
        low = 0;
        if (cuts) cuts[blockIdx.x].kept = 0ull;
        kept = min(a, f);
        // (a top-k that takes every token that weighs takes no weight away)
        if (d.k > 0 && (unsigned)d.k < weigh) {
            task = 1;
            want = (unsigned long long)d.k;
        } else {
            task = d.ps >= 0 ? 2 : 3;
        }
    }
    __syncthreads();
    for (int i = tid; i < DRAW_LIST; i += blockDim.x) room[i] = 0;
    __syncthreads();
    const int top = (int)n;
    DrawList first = {0ull, 0ull, 0ull};
    if (top > 0) {
        for (int c = tid; c < nch; c += blockDim.x) {
            const float4 v4 = row[c];
            const float x4[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                // (as the count's bins: a gap that is not a number, 0 times an infinite step, is the largest's own)
                if (x4[j] > -INFINITY && !(__fmul_rn(__fsub_rn(mx, x4[j]), steps) >= edge)) room[atomicAdd(&held, 1u)] = draw_key(x4[j], c * 4 + j);
            }
        }
        __syncthreads();
        first = draw_list(room, top, mx, d.temp);
    }
    // each place looked for in turn: the token of the draw's order at which the tokens hold `want` of the count (the top-k) or of the weight
    for (int step = 0; step < 3; step++) {
        if (tid == 0) {
            if (task == 2) {
                if (list == 0) {
                    task = 0;
                } else {
                    want = max(shift_up(__umul64hi((unsigned long long)d.pm, list), (unsigned long long)d.pm * list, d.ps), 1ull);
                }
            }
            if (task == 3) {
                if (kept == 0) {
                    task = 0;
                } else {
                    want = ((__umul64hi(d.point, kept) << 11) | ((d.point * kept) >> 53)) + 1;
                }
            }
            if (cuts && (task == 3 || task == 0)) {
                cuts[blockIdx.x].kept = task ? kept : 0ull;
                cuts[blockIdx.x].low = low;
            }
            hit = 0;
        }
        __syncthreads();
        const int doing = task;
        const unsigned long long w = want;
        if (doing == 0) return;  // (nothing weighs: the largest logit's token stands)
        if (first.key && (doing == 1 ? (unsigned long long)tid + 1 == w : first.upto >= w && first.upto - first.w < w)) {
            hit = first.key;
            upto = first.upto;
        }
        __syncthreads();
        if (hit == 0) {
            // past the list: the tokens left in 64 bins, each bin's count and weight, until the place's bin is a list: first by how far under the largest they are, in sixty-fourths
            // of what the first count spans, then by the first six bits in which the keys left differ
            unsigned long long* wsum = room;
            unsigned* cnt = reinterpret_cast<unsigned*>(room + 64 * 32);
            __syncthreads();
            if (top > 0 && tid == top - 1) {
                lo = 0;
                hi = first.key - 1;
                before = first.upto;
                tokens = (unsigned)top;
            } else if (top == 0 && tid == 0) {
                lo = 0;
                hi = ~0ull;
                before = 0;
                tokens = 0;
            }
            __syncthreads();
            int in = DRAW_LIST + 1;
            for (bool gaps = true; in > DRAW_LIST; gaps = false) {
                // (a lane's counters apart from the other lanes', as the first count's: most tokens are of a few bins)
                for (int i = tid; i < 64 * 32; i += blockDim.x) {
                    wsum[i] = 0;
                    cnt[i] = 0;
                }
                __syncthreads();
                const unsigned long long kl = lo, kh = hi;
                const int shift = max(58 - __clzll(kl ^ kh), 0);
                for (int c = tid; c < nch; c += blockDim.x) {
                    const float4 v4 = row[c];
                    const float x4[4] = {v4.x, v4.y, v4.z, v4.w};
                    for (int j = 0; j < 4; j++) {
                        const float x = x4[j];
                        if (!(x > -INFINITY)) continue;
                        const unsigned long long k = draw_key(x, c * 4 + j);
                        if (k < kl || k > kh) continue;
                        const int b = (gaps ? draw_gap(x, mx, steps) >> 2 : 63 - (int)((k >> shift) & 63ull)) * 32 + lane;
                        atomicAdd(&cnt[b], 1u);
                        const unsigned long long v = draw_weight(__fdiv_rn(__fsub_rn(x, mx), d.temp));
                        if (v) atomicAdd(&wsum[b], v);
                    }
                }
                __syncthreads();
                for (int b = tid; b < 64; b += blockDim.x) {
                    unsigned long long a = 0;
                    unsigned t = 0;
                    for (int l = 0; l < 32; l++) {
                        a += wsum[b * 32 + l];
                        t += cnt[b * 32 + l];
                    }
                    wsum[b * 32] = a;
                    cnt[b * 32] = t;
                }
                __syncthreads();
                if (tid == 0) {
                    n = 0;
                    held = 0;
                    int b = 0;
                    for (; b < 64; b++) {
                        const unsigned t = cnt[b * 32];
                        if (t && (doing == 1 ? (unsigned long long)tokens + t : before + wsum[b * 32]) >= w) {
                            n = t;
                            break;
                        }
                        tokens += t;
                        before += wsum[b * 32];
                    }
                    if (n && gaps) {
                        // (the bin's ends as keys: a gap grows as the key falls, from the least number's on)
                        unsigned a = 0x007FFFFFu, c = (unsigned)(kh >> 32);
                        while (a < c) {
                            const unsigned m = a + (c - a) / 2;
                            if ((draw_gap(f32_of_key(m), mx, steps) >> 2) <= b) c = m; else a = m + 1;
                        }
                        const unsigned long long least = (unsigned long long)c << 32;
                        a = 0x007FFFFFu, c = (unsigned)(kh >> 32);
                        while (a < c) {
                            const unsigned m = c - (c - a) / 2;
                            if ((draw_gap(f32_of_key(m), mx, steps) >> 2) >= b) a = m; else c = m - 1;
                        }
                        lo = max(kl, least);
                        hi = min(kh, ((unsigned long long)a << 32) | 0xFFFFFFFFull);
                    } else if (n) {
                        const unsigned long long same = shift >= 58 ? 0ull : (kh >> (shift + 6)) << (shift + 6), least = same | ((unsigned long long)(63 - b) << shift);
                        lo = max(kl, least);
                        hi = min(kh, least | ((1ull << shift) - 1));
                    }
                    // (one value: its keys end in the tokens' numbers, none of them V or more)
                    if (((lo ^ hi) >> 32) == 0) lo = max(lo, (hi & 0xFFFFFFFF00000000ull) | (0xFFFFFFFFu - (unsigned)(V - 1)));
                }
                __syncthreads();
                in = (int)n;
            }
            if (in == 0) return;  // (never: the weights' sum and the count are the row's own)
            for (int i = tid; i < DRAW_LIST; i += blockDim.x) room[i] = 0;
            __syncthreads();
            for (int c = tid; c < nch; c += blockDim.x) {
                const float4 v4 = row[c];
                const float x4[4] = {v4.x, v4.y, v4.z, v4.w};
                for (int j = 0; j < 4; j++) {
                    const unsigned long long k = draw_key(x4[j], c * 4 + j);
                    if (x4[j] > -INFINITY && k >= lo && k <= hi) room[atomicAdd(&held, 1u)] = k;
                }
            }
            __syncthreads();
            const DrawList l = draw_list(room, in, mx, d.temp);
            const unsigned long long b4 = before, u = b4 + l.upto;
            if (l.key && (doing == 1 ? (unsigned long long)tokens + tid + 1 == w : u >= w && u - l.w < w)) {
                hit = l.key;
                upto = u;
            }
            __syncthreads();
        }
        if (doing == 3) break;
        if (tid == 0) {
            if (doing == 1) list = upto;
            kept = min(kept, upto);
            low = max(low, hit);
            task = doing == 1 && d.ps >= 0 ? 2 : 3;
        }
        __syncthreads();
    }
    if (tid == 0 && hit) tok[d.row] = (int)(0xFFFFFFFFu - (unsigned)hit);
}

// Every float q from -0 down to -32 (bits 0x80000001 .. 0xC2000000) weighed (`draw_weight`): the sum of the weights and the sum of each weight times its q's bits, mod 2^64, into
// out[0], out[1] (zeroed before), against the host's (`weightcheck`). Grid-stride.
extern "C" __global__ void __launch_bounds__(256) draw_weight_sums(unsigned long long* out) {
    waits_first();
    unsigned long long s = 0, h = 0;
    for (unsigned long long b = 0x80000001ull + blockIdx.x * 256ull + threadIdx.x; b <= 0xC2000000ull; b += (unsigned long long)gridDim.x * 256ull) {
        const unsigned long long w = draw_weight(__uint_as_float((unsigned)b));
        s += w;
        h += w * b;
    }
    atomicAdd(&out[0], s);
    atomicAdd(&out[1], h);
}

// The 16-bit values of a [n] (a page's [16, H, 2 D]) that are not b's: added to count[0] (all of them) and, by head and by key or value, to count[1 + 2 h + half] (the KV cache's check against a bf16 copy).
extern "C" __global__ void count_diff_u16(const unsigned short* a, const unsigned short* b, size_t n, unsigned long long* count, int H, int D) {
    __shared__ unsigned long long sc[17];
    if (threadIdx.x < 17) sc[threadIdx.x] = 0;
    __syncthreads();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (a[i] != b[i]) {
            int h = (int)((i / (2 * D)) % H), half = (int)((i % (2 * D)) / D);
            atomicAdd(&sc[0], 1ull);
            atomicAdd(&sc[1 + (2 * h + half) % 16], 1ull);
        }
    }
    __syncthreads();
    if (threadIdx.x < 17 && sc[threadIdx.x]) atomicAdd(&count[threadIdx.x], sc[threadIdx.x]);
}

// For the proofs: the log-sum-exp of V logits (fp32, one block of 1024 threads), so the chosen token's logprob is
// value - lse without moving the logits.
extern "C" __global__ void logsumexp_f32(const float* logits, int V, float maxv, float* lse) {
    waits_first();
    float acc = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) acc += expf(logits[i] - maxv);
    acc = block_sum(acc);
    if (threadIdx.x == 0) *lse = maxv + logf(acc);
}

// For the proofs: a streaming read of n 16-byte words, the memory bandwidth a kernel that only reads can get (each thread folds what it loads
// so the loads stay).
extern "C" __global__ void read_stream(const uint4* p, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}

// l2check (a development command, GLY-312): does a line asked of L2 ahead make the read of it faster on this GPU? mode 0: prefetch.global.L2::evict_last a line of
// 128 bytes; mode 1: a load of each line (the warp waits for it). gap_wait: a block busy for ns nanoseconds (the gap a small kernel makes).
extern "C" __global__ void l2_ask(const unsigned char* p, size_t bytes, int mode, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 128; i < bytes; i += (size_t)gridDim.x * blockDim.x * 128) {
#if defined(__HIP_PLATFORM_AMD__)
        if (mode == 0) continue;  // (RDNA has no prefetch into L2: mode 0 asks nothing)
#elif defined(GLYD_TURING)
        if (mode == 0) glyd_ask_l2(p + i);
#else
        if (mode == 0) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p + i));
#endif
        else acc ^= __ldcg(reinterpret_cast<const unsigned*>(p + i));
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}

extern "C" __global__ void gap_wait(long long ns) {
    long long t0, t;
#if defined(__HIP_PLATFORM_AMD__)
    // ponytail: RDNA's wall clock taken as 100 MHz (10 ns a tick, hipDeviceAttributeWallClockRate on RDNA 3); read the rate if a card says otherwise
    t0 = (long long)wall_clock64() * 10;
    do t = (long long)wall_clock64() * 10; while (t - t0 < ns);
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); while (t - t0 < ns);
#endif
}

// ---- prompt attention --------------------------------------------------------------------------------------------------------------
// Causal attention for the n tokens of a prompt chunk (positions start .. start + n - 1) over the keys and values of tokens 0 .. start + n - 1
// held in bf16 as kv [tokens, kv_heads, 256] (a token's head: its 128 keys, then its 128 values), the query heads q [n, heads, 128] (rows q_stride
// apart), out [n, heads, 128] (rows out_stride apart); heads / kv_heads query heads read a kv head. fp32 softmax and sums, the probabilities rounded to bf16
// for the values, as FlashAttention does. A block takes 16 * WARPS query rows of one head and walks the keys BN at a time, K and V in shared memory
// two tiles deep (cp.async), the scores and the output in registers (mma.sync m16n8k16). scale_log2 = softmax scale * log2(e).
#define HD 128

#if defined(__HIP_PLATFORM_AMD__)
// AMD has no async copies, ldmatrix or mma.sync: the copies are made when asked (cp_commit and cp_wait have nothing to wait for), and ldmatrix and mma.sync are
// gpu/warp_emu.h's shuffles and FMAs over the same fragments (glyd-engine/tools/warp_emu_test.cu holds them to the instructions on an NVIDIA GPU; a wave of 64 lanes is two warps: gpu/hip.h). The tensor-core kernels (gemm3,
// the prompt attention, the cb2 and qwen4x prompt kernels, skinny's tensor form) run unchanged on these: correct, slower.
__device__ __forceinline__ uint32_t s_addr(const void* p) { return glyd_lds_addr(p); }

// 16 bytes global -> shared, zeros where !ok
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) { glyd_lds_put16(dst, ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0)); }
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) { glyd_ldsm4(r, a); }
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) { glyd_ldsm4t(r, a); }
// c += a (16x16 bf16, row) * b (16x8 bf16, col), fp32
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { glyd_mma16816(c, a, b0, b1); }
__device__ __forceinline__ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }  // (v_exp_f32: ex2.approx's)
#else
__device__ __forceinline__ uint32_t s_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// 16 bytes global -> shared, zeros where !ok
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
#if defined(GLYD_TURING)
    glyd_cp16(dst, src, ok);  // (gpu/turing.h: no async copies there, nor bf16 products)
#else
    int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
#endif
}
#if defined(GLYD_TURING)
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
#else
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#endif

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// c += a (16x16 bf16, row) * b (16x8 bf16, col), fp32
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(GLYD_TURING)
    glyd_mma_fp16(c, a, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
#endif
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
// the element offset of 16-byte chunk c (0..15) of a 256-byte row r in a tile: the chunks of a row XORed by r % 8 so that ldmatrix's eight rows meet no bank twice
__device__ __forceinline__ int swz(int r, int c) { return r * HD + ((c ^ (r & 7)) << 3); }

template <int WARPS, int BN>
__device__ __forceinline__ void prefill_attn_t(const bf16* __restrict__ q, int q_stride, const bf16* __restrict__ kv, bf16* __restrict__ out, int out_stride, int n, int start,
                                               int heads, int kv_heads, float scale_log2, const int* __restrict__ table) {
    constexpr int BM = WARPS * 16;
    constexpr int NT = WARPS * 32;
    constexpr int NJ = BN / 8;  // 8-key tiles of the score tile
    extern __shared__ __align__(128) unsigned char smem_raw[];
    bf16* sQ = reinterpret_cast<bf16*>(smem_raw);  // [BM][128]
    bf16* sK = sQ + BM * HD;                       // [2][BN][128]
    bf16* sV = sK + 2 * BN * HD;                   // [2][BN][128]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qt = gridDim.x - 1 - blockIdx.x;  // the tiles with the most keys first
    const int h = blockIdx.y;
    const int hk = h / (heads / kv_heads);
    const int q0 = qt * BM;
    const int kv_len = start + n;
    const int kv_end = min(kv_len, start + q0 + BM);
    const int nblk = (kv_end + BN - 1) / BN;

    for (int i = tid; i < BM * 16; i += NT) {
        int r = i >> 4, c = i & 15;
        bool ok = q0 + r < n;
        cp16(s_addr(sQ + swz(r, c)), ok ? q + (size_t)(q0 + r) * q_stride + (size_t)h * HD + c * 8 : q, ok);
    }
    auto load_kv = [&](int stage, int kb) {
        bf16* dk = sK + stage * BN * HD;
        bf16* dv = sV + stage * BN * HD;
        for (int i = tid; i < BN * 16; i += NT) {
            int r = i >> 4, c = i & 15;
            int kt = kb * BN + r;
            bool ok = kt < kv_len;
            // (a position's row: through the block table where the keys are paged, `table[p / 16] * 16 + p % 16`; else the position)
            const int row = !ok ? 0 : table ? (table[kt >> 4] << 4) + (kt & 15) : kt;
            const bf16* src = kv + ((size_t)row * kv_heads + hk) * 256 + c * 8;
            cp16(s_addr(dk + swz(r, c)), src, ok);
            cp16(s_addr(dv + swz(r, c)), src + HD, ok);
        }
    };
    load_kv(0, 0);
    cp_commit();

    const int g = lane >> 2, t4 = lane & 3;   // the row of an accumulator and its column pair
    const int mi = lane >> 3, r8 = lane & 7;  // ldmatrix: the matrix a lane's address is for, and its row
    const int wrow = warp * 16;
    uint32_t qa[HD / 16][4];
    float o[HD / 8][4];
#pragma unroll
    for (int i = 0; i < HD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    for (int jb = 0; jb < nblk; jb++) {
        if (jb + 1 < nblk) load_kv((jb + 1) & 1, jb + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (jb == 0) {
#pragma unroll
            for (int ks = 0; ks < HD / 16; ks++) ldsm4(qa[ks], s_addr(sQ + swz(wrow + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
        }
        const bf16* cK = sK + (jb & 1) * BN * HD;
        const bf16* cV = sV + (jb & 1) * BN * HD;

        float s[NJ][4];
#pragma unroll
        for (int i = 0; i < NJ; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < HD / 16; ks++) {
#pragma unroll
            for (int nt2 = 0; nt2 < NJ / 2; nt2++) {
                uint32_t b[4];
                ldsm4(b, s_addr(cK + swz(nt2 * 16 + (mi >> 1) * 8 + r8, ks * 2 + (mi & 1))));
                mma16816(s[nt2 * 2], qa[ks], b[0], b[1]);
                mma16816(s[nt2 * 2 + 1], qa[ks], b[2], b[3]);
            }
        }

        // the scale, the causal mask where this block reaches past the warp's first row or the last key, the new row maxima
        const bool mask = (jb * BN + BN - 1 > start + q0 + wrow) || (jb * BN + BN > kv_len);
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int nt = 0; nt < NJ; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = s[nt][e] * scale_log2;
                if (mask) {
                    int key = jb * BN + nt * 8 + 2 * t4 + (e & 1);
                    int qpos = start + q0 + wrow + g + ((e >> 1) << 3);
                    if (key > qpos || key >= kv_len) v = -INFINITY;
                }
                s[nt][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
        }
        float mm[2], corr[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mm[i] = mx[i] == -INFINITY ? 0.f : mx[i];
            corr[i] = ex2(m[i] - mm[i]);
            m[i] = mx[i];
            l[i] *= corr[i];
        }
#pragma unroll
        for (int i = 0; i < HD / 8; i++) {
            o[i][0] *= corr[0];
            o[i][1] *= corr[0];
            o[i][2] *= corr[1];
            o[i][3] *= corr[1];
        }
#pragma unroll
        for (int nt = 0; nt < NJ; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float p = ex2(s[nt][e] - mm[e >> 1]);
                s[nt][e] = p;
                l[e >> 1] += p;
            }
        }
#pragma unroll
        for (int kk = 0; kk < BN / 16; kk++) {
            uint32_t pa[4] = {pack_bf16(s[2 * kk][0], s[2 * kk][1]), pack_bf16(s[2 * kk][2], s[2 * kk][3]), pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int nt2 = 0; nt2 < HD / 16; nt2++) {
                uint32_t b[4];
                ldsm4t(b, s_addr(cV + swz(kk * 16 + (mi & 1) * 8 + r8, nt2 * 2 + (mi >> 1))));
                mma16816(o[nt2 * 2], pa, b[0], b[1]);
                mma16816(o[nt2 * 2 + 1], pa, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    float inv[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float t = l[i];
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        inv[i] = 1.f / t;
    }
    const int row0 = q0 + wrow + g, row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < HD / 8; nt++) {
        int col = h * HD + nt * 8 + 2 * t4;
        if (row0 < n) *reinterpret_cast<uint32_t*>(out + (size_t)row0 * out_stride + col) = pack_bf16(o[nt][0] * inv[0], o[nt][1] * inv[0]);
        if (row1 < n) *reinterpret_cast<uint32_t*>(out + (size_t)row1 * out_stride + col) = pack_bf16(o[nt][2] * inv[1], o[nt][3] * inv[1]);
    }
}

// dynamic shared memory: (16 WARPS + 4 BN) * 256 bytes
extern "C" __global__ void __launch_bounds__(128, 1) prefill_attn_w4_b64(const bf16* q, int qs, const bf16* kv, bf16* out, int os, int n, int start, int heads, int kvh, float sl2, const int* table) { prefill_attn_t<4, 64>(q, qs, kv, out, os, n, start, heads, kvh, sl2, table); }
extern "C" __global__ void __launch_bounds__(256, 1) prefill_attn_w8_b64(const bf16* q, int qs, const bf16* kv, bf16* out, int os, int n, int start, int heads, int kvh, float sl2, const int* table) { prefill_attn_t<8, 64>(q, qs, kv, out, os, n, start, heads, kvh, sl2, table); }
extern "C" __global__ void __launch_bounds__(128, 2) prefill_attn_w4_b32(const bf16* q, int qs, const bf16* kv, bf16* out, int os, int n, int start, int heads, int kvh, float sl2, const int* table) { prefill_attn_t<4, 32>(q, qs, kv, out, os, n, start, heads, kvh, sl2, table); }
extern "C" __global__ void __launch_bounds__(256, 1) prefill_attn_w8_b32(const bf16* q, int qs, const bf16* kv, bf16* out, int os, int n, int start, int heads, int kvh, float sl2, const int* table) { prefill_attn_t<8, 32>(q, qs, kv, out, os, n, start, heads, kvh, sl2, table); }

// ---- KV calibration (src/calib.rs; the plugin's kvcal rule) ---------------------------------------------------------------------------
// The keys or values of tokens are bf16 bits x [T, C] (C = kv heads * 128 channels, rows `stride` elements apart). A value's exponent >> 1 is bits 8 to 14: 128 bins; a channel's window is 8
// consecutive bins from its base; a value is outside it where its bin is below the base or at base + 8 or more.

// counts [C, 128] += the bins of x's values, per channel. A block takes 16 channels; its threads walk the tokens.
extern "C" __global__ void kv_hist(const unsigned short* x, int stride, int T, int C, int* counts) {
    __shared__ int sh[16 * 128];
    for (int i = threadIdx.x; i < 16 * 128; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    const int c0 = blockIdx.x * 16;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const unsigned short* r = x + (size_t)t * stride + c0;
#pragma unroll
        for (int j = 0; j < 16; j++) atomicAdd(&sh[j * 128 + ((r[j] >> 8) & 127)], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * 128; i += blockDim.x)
        if (sh[i]) atomicAdd(&counts[(size_t)c0 * 128 + i], sh[i]);
}

__device__ __forceinline__ int outside(unsigned short bits, int base) {
    int e = (bits >> 8) & 127;
    return e < base || e >= base + 8;
}

// *total += the values of x [T, C] outside their channels' windows.
extern "C" __global__ void kv_outside_total(const unsigned short* x, int stride, int T, int C, const unsigned char* base, unsigned long long* total) {
    unsigned long long acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)T * C; i += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(i / C), c = (int)(i % C);
        acc += outside(x[(size_t)t * stride + c], base[c]);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0 && acc) atomicAdd(total, acc);
}

// hp [page, head] = the values outside the windows in a page's 16 tokens' keys and values together, for `npages` pages from the token at row 0 of k and v (rows ks and vs apart); the page's
// number in hp is page0 + its index. Block (page, head), 128 threads: a thread a channel.
extern "C" __global__ void kv_leaf_hp(const unsigned short* k, int ks, const unsigned short* v, int vs, const unsigned char* kbase, const unsigned char* vbase, int H, int page0, int* hp) {
    const int p = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int c = h * 128 + d;
    int n = 0;
    for (int t = 0; t < 16; t++) {
        size_t row = (size_t)p * 16 + t;
        n += outside(k[row * ks + c], kbase[c]) + outside(v[row * vs + c], vbase[c]);
    }
    n = (int)block_sum((float)n);
    if (threadIdx.x == 0) hp[(size_t)(page0 + p) * H + h] = n;
}

// The sweep of one token a row: for row t of k and v [M, C]: its exceptions in each head (keys and values together), the entries past its heads' inline ones that a page of 16 of it needs
// (sum over heads of max(16 e - 3, 0)) into need[(row0 + t) * layers + layer] and its exceptions in all heads into exc[...] (int16). Block (row), a warp a head.
extern "C" __global__ void kv_sweep(const unsigned short* k, int ks, const unsigned short* v, int vs, const unsigned char* kbase, const unsigned char* vbase, int H, int layer, int layers, int row0, int* need, short* exc) {
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = 0;
    for (int j = lane; j < 128; j += 32) {
        int c = h * 128 + j;
        n += outside(k[(size_t)t * ks + c], kbase[c]) + outside(v[(size_t)t * vs + c], vbase[c]);
    }
    for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
    __shared__ int hp[32];
    if (lane == 0) hp[h] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nd = 0, ex = 0;
        for (int i = 0; i < H; i++) {
            nd += max(hp[i] * 16 - 3, 0);
            ex += hp[i];
        }
        need[(size_t)(row0 + t) * layers + layer] = nd;
        exc[(size_t)(row0 + t) * layers + layer] = (short)ex;
    }
}

// A one-token sequence's attention: the softmax of its one score is 1, so each query head's output is its key-value head's value row. out [M, heads, 128] from the values v [M, kv_heads, 128]
// (rows vs apart, out rows os apart). Block (row, head), 128 threads.
extern "C" __global__ void attn_self(const bf16* v, int vs, bf16* out, int os, int heads, int kv_heads) {
    const int t = blockIdx.x, h = blockIdx.y;
    out[(size_t)t * os + h * 128 + threadIdx.x] = v[(size_t)t * vs + (h / (heads / kv_heads)) * 128 + threadIdx.x];
}

// ---- dense bf16 products ----------------------------------------------------------------------------------------------------------------
// Y [M, N] = X [M, K] W^T with W [N, K] bf16 (the weights decoded for a long prompt): row-major, K contiguous in both operands, fp32 sums, one rounding to bf16. A block takes BM rows of
// X and BN rows of W (WARPS_M x WARPS_N warps, each WM x WN of the tile), walking K in steps of BK through STAGES shared-memory stages of cp.async loads, each warp's tile in registers
// (mma.sync m16n8k16, ldmatrix). N a multiple of BN and K of BK; M any (rows past it are zeros in, nothing out). Blocks are numbered in groups of GROUP_M row tiles so that the blocks
// that run together share operands in L2.
// The same product with its address arithmetic done once, before the main loop (gemm2's loads were loops of a runtime trip count, each chunk's row, swizzle and 64-bit address worked out again
// every k-tile: 7 instructions to a tensor-core instruction in the loop, and the power cap of an L4 is spent on them): each thread's chunk offsets and ldmatrix offsets are registers, a k-tile adds one
// constant to a pointer, the loads and fragment loads are unrolled with immediate offsets (kernels/gemm_idx.h, checked on the host by tools/gemm_idx_test.cpp).
// FUSE: Y [M, N/2] = silu(gate) * up where W's rows are [gate rows (N/2) | up rows (N/2)]: a tile's B rows are gathered so that each warp holds a gate column and its up column in registers (its WN rows:
// the first half gate rows, the second half up rows of the same columns), and the product is rounded to bf16 first and then combined, as the separate product and the row kernel's SiLU gate do (the same bits).
template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES, int GROUP_M, bool FUSE, bool F32 = false>
__device__ __forceinline__ void gemm3_nt_t(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int M, int N, int K) {
    constexpr int NTH = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    constexpr int MT = WM / 16, NTL = WN / 8;
    constexpr int KS = BK / 16;
    using F = Fill<BK, NTH>;
    constexpr int RPI = F::RPI, PA = BM / RPI, PB = BN / RPI;
    constexpr uint32_t STAGE_A = BM * BK * 2, STAGE_B = BN * BK * 2;
    static_assert(BM % RPI == 0 && BN % RPI == 0 && KS % 2 == 0 && WM % 16 == 0 && WN % 16 == 0, "the tile's shape");
    static_assert(!FUSE || (NTL % 2 == 0), "a fused warp tile holds gate and up halves");
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const uint32_t sbase = s_addr(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int num_m = (M + BM - 1) / BM, num_n = N / BN;
    const int pid = blockIdx.x;
    const int in_group = GROUP_M * num_n;
    const int first_m = (pid / in_group) * GROUP_M;
    const int gsz = min(num_m - first_m, GROUP_M);
    const int m_tile = first_m + (pid % in_group) % gsz;
    const int n_tile = (pid % in_group) / gsz;
    const int m0 = m_tile * BM, n0 = n_tile * BN;
    const int nk = K / BK;

    // the loads: this thread's chunk of each pass, as byte offsets from the start of the operand's k-tile
    const int lr = F::row(tid), lc = F::chunk(tid);
    const uint32_t soff = (uint32_t)F::soff(tid) * 2;
    uint32_t goffA[PA], goffB[PB];
    bool okA[PA];
#pragma unroll
    for (int p = 0; p < PA; p++) {
        const int row = m0 + lr + p * RPI;
        okA[p] = row < M;
        goffA[p] = (uint32_t)(okA[p] ? row : 0) * (uint32_t)K * 2u + (uint32_t)lc * 16u;
    }
#pragma unroll
    for (int p = 0; p < PB; p++) {
        int wrow;
        if (FUSE) {
            const int r = lr + p * RPI, slice = r / WN, within = r % WN, half = within / (WN / 2), cc = within % (WN / 2);
            wrow = half * (N / 2) + n_tile * (BN / 2) + slice * (WN / 2) + cc;
        } else {
            wrow = n0 + lr + p * RPI;
        }
        goffB[p] = (uint32_t)wrow * (uint32_t)K * 2u + (uint32_t)lc * 16u;
    }
    const char* xb = reinterpret_cast<const char*>(X);
    const char* wb = reinterpret_cast<const char*>(W);
    auto load_stage = [&](int st, int kt) {
        const char* xk = xb + (size_t)kt * (BK * 2);
        const char* wk = wb + (size_t)kt * (BK * 2);
        const uint32_t da = sbase + st * STAGE_A + soff;
        const uint32_t db = sbase + STAGES * STAGE_A + st * STAGE_B + soff;
#pragma unroll
        for (int p = 0; p < PA; p++) cp16(da + p * RPI * BK * 2, xk + goffA[p], okA[p]);
#pragma unroll
        for (int p = 0; p < PB; p++) cp16(db + p * RPI * BK * 2, wk + goffB[p], true);
    };
    // the fragments: one offset a k-step for A and for B, in bytes from the stage's start
    uint32_t aoff[KS], boff[KS];
#pragma unroll
    for (int ks = 0; ks < KS; ks++) {
        aoff[ks] = (uint32_t)frag_a_off<BK>(wm * WM, lane, ks) * 2;
        boff[ks] = (uint32_t)frag_b_off<BK>(wn * WN, lane, ks) * 2;
    }
    auto load_frags = [&](uint32_t (&af)[MT][4], uint32_t (&bfr)[NTL][2], int st, int ks) {
        const uint32_t a = sbase + st * STAGE_A + aoff[ks];
        const uint32_t b = sbase + STAGES * STAGE_A + st * STAGE_B + boff[ks];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) ldsm4(af[mt], a + mt * 16 * BK * 2);
#pragma unroll
        for (int np = 0; np < NTL / 2; np++) {
            uint32_t t[4];
            ldsm4(t, b + np * 16 * BK * 2);
            bfr[2 * np][0] = t[0];
            bfr[2 * np][1] = t[1];
            bfr[2 * np + 1][0] = t[2];
            bfr[2 * np + 1][1] = t[3];
        }
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; st++) {
        if (st < nk) load_stage(st, st);
        cp_commit();
    }
    float acc[MT][NTL][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NTL; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    cp_wait<STAGES - 2>();
    __syncthreads();
    uint32_t af[2][MT][4], bfr[2][NTL][2];
    load_frags(af[0], bfr[0], 0, 0);
    int rd = 0, wr = STAGES - 1;
    for (int kt = 0; kt < nk; kt++) {
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            const int cur = ks & 1, nxt = cur ^ 1;
            if (ks == KS - 1) {
                cp_wait<STAGES - 2>();
                __syncthreads();
                rd = rd + 1 == STAGES ? 0 : rd + 1;
            }
            load_frags(af[nxt], bfr[nxt], rd, (ks + 1) % KS);
            if (ks == 0) {
                if (kt + STAGES - 1 < nk) load_stage(wr, kt + STAGES - 1);
                cp_commit();
                wr = wr + 1 == STAGES ? 0 : wr + 1;
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTL; nt++) mma16816(acc[mt][nt], af[cur][mt], bfr[cur][nt][0], bfr[cur][nt][1]);
        }
    }
    cp_wait<0>();
    const int g = lane >> 2, t4 = lane & 3;
    if (FUSE) {
        // silu(gate) * up from the two halves of the warp's columns
        constexpr int HALF = NTL / 2;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < HALF; nt++) {
                const int col = n_tile * (BN / 2) + wn * (WN / 2) + nt * 8 + 2 * t4;
                float v[4];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float x = b2f(f2b(acc[mt][nt][e])), u = b2f(f2b(acc[mt][nt + HALF][e]));
                    v[e] = x / (1.f + expf(-x)) * u;
                }
                if (r0 < M) *reinterpret_cast<uint32_t*>(Y + (size_t)r0 * (N / 2) + col) = pack_bf16(v[0], v[1]);
                if (r1 < M) *reinterpret_cast<uint32_t*>(Y + (size_t)r1 * (N / 2) + col) = pack_bf16(v[2], v[3]);
            }
        }
    } else if (F32) {
        // (the sums as they are, fp32: Y is a float [M, N])
        float* Yf = reinterpret_cast<float*>(Y);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTL; nt++) {
                const int col = n0 + wn * WN + nt * 8 + 2 * t4;
                if (r0 < M) *reinterpret_cast<float2*>(Yf + (size_t)r0 * N + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (r1 < M) *reinterpret_cast<float2*>(Yf + (size_t)r1 * N + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < NTL; nt++) {
                const int col = n0 + wn * WN + nt * 8 + 2 * t4;
                if (r0 < M) *reinterpret_cast<uint32_t*>(Y + (size_t)r0 * N + col) = pack_bf16(acc[mt][nt][0], acc[mt][nt][1]);
                if (r1 < M) *reinterpret_cast<uint32_t*>(Y + (size_t)r1 * N + col) = pack_bf16(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    }
}

// dynamic shared memory: STAGES * (BM + BN) * BK * 2 bytes
// the tiles kern.rs chooses among (and the experiments' in tools/gemm_old.cuh); each is written out, not made by a macro
extern "C" __global__ void __launch_bounds__(256, 1) gemm3_256x128_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<256, 128, 32, 4, 2, 3, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3_128x256_b64_s2(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 256, 64, 2, 4, 2, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(128, 1) gemm3_128x128_b64_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 128, 64, 2, 2, 3, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3_128x256_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 256, 32, 2, 4, 3, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(128, 1) gemm3_128x128_s4(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 128, 32, 2, 2, 4, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3_256x128_b64_s2(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<256, 128, 64, 4, 2, 2, 8, false>(X, W, Y, M, N, K); }
// a small tile for the products a big tile leaves the GPU half idle with (few columns: Qwen3.8-Flash-Next's Gated Residual bottleneck of 384, its router's 512), two blocks an SM; and the same with fp32 sums out (the router's logits)
extern "C" __global__ void __launch_bounds__(128, 2) gemm3_64x64_b64_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<64, 64, 64, 2, 2, 3, 8, false>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(128, 2) gemm3o_64x64_b64_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<64, 64, 64, 2, 2, 3, 8, false, true>(X, W, Y, M, N, K); }
// (and a big one, for the head's product with fp32 logits on a prompt's rows: src/dynamic/score.rs)
extern "C" __global__ void __launch_bounds__(256, 1) gemm3o_128x256_b64_s2(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 256, 64, 2, 4, 2, 8, false, true>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3f_256x128_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<256, 128, 32, 4, 2, 3, 8, true>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3f_128x256_b64_s2(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 256, 64, 2, 4, 2, 8, true>(X, W, Y, M, N, K); }
extern "C" __global__ void __launch_bounds__(256, 1) gemm3f_128x256_s3(const bf16* X, const bf16* W, bf16* Y, int M, int N, int K) { gemm3_nt_t<128, 256, 32, 2, 4, 3, 8, true>(X, W, Y, M, N, K); }

// A line of 128 bytes asked into L2, to be read soon.
__device__ __forceinline__ void ask_l2(const void* a) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)a;  // (RDNA has no prefetch into L2)
#elif defined(GLYD_TURING)
    glyd_ask_l2(a);
#else
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
#endif
}

#include "causal_conv.h"  // the causal convolutions' one walk over a pass's rows
#include "qwen35.cu"  // Qwen3.5's kernels
#include "small_linear.cu"  // the small matrices' products that the library does not pack, every family's
#include "delta.cu"   // the gated delta rule of a prompt in two passes, every family's (after qwen35.cu)
#include "moe.cu"     // the mixture-of-experts layer's (the router, the activations between the experts' products)
#include "residual.cu"  // the residual rules' and the input-scaled norm's, every family's (after qwen35.cu: its helpers)
#include "moe_rows.cu"  // the sparse experts' (the second product for the neurons that are not zero)
#include "moe_hb.cu"    // the Hummingbird experts' (codebook rows: the rotation, the two products, the weighted sum and the rotation back)
#include "moe_hbg.cu"   // the Hummingbird experts' for every mixture of experts (any width, gated or not, a block of 32 to 1,024; after moe_hb.cu: its helpers)
#include "dense_hb.cu"   // Hummingbird for dense models: a matrix of codebook rows of any width, its input rotated (after moe_hbg.cu: its helpers)
#include "guesses.cu"  // the guesses of a draft head for the replies that draw (after the draws above: their weights)
#include "block_draft.cu"  // a block draft model's own: its convolutions and its choice among pairs (after moe.cu and guesses.cu: their loads and draws)
#include "nemotron.cu"  // Nemotron 3 Super's kernels (after qwen35.cu: they use its helpers)
#include "scan.cu"  // the Mamba-2 scan of a prompt in one launch, every family's (after delta.cu and nemotron.cu: their helpers and sizes)
#include "short_conv.cu"  // the gated short convolution's (LFM's conv layers)
#include "lora.cu"  // LoRA adapters added at a product's output, a row's adapter each (after the helpers: block_sum)
#include "gemma4.cu"   // Gemma 4's kernels (after qwen35.cu: they use its helpers)
#include "attn.cu"     // the attention layer kind's, every family's (after gemma4.cu and qwen35.cu: they use their helpers)
#include "prompt_attn.cu"  // the attention of a prompt's rows in tiles of keys copied ahead, every family's (after attn.cu: its arguments, scores and sinks)
#include "step_attn.cu"    // the attention of a step's rows, a sequence's together and its keys cut into parts, every family's (after prompt_attn.cu: its tiles)
#include "glm.cu"  // GLM-5.3-Flash's kernels (after qwen35.cu and moe.cu: they use their helpers)
#include "delta_channels.cu"  // the delta rule with a decay a key channel of a prompt in two passes, every family's with the kind (after delta.cu and glm.cu: their helpers)
#include "mla.cu"  // the latent attention layer kind's and the indexer's (after glm.cu and qwen35.cu: they use their helpers)
#include "row_steps.cu"  // the small steps of a row and the kernels that run a list of them, every family's (after moe.cu and mla.cu: they use their helpers)
#include "attn_prep.cu"  // the attention's preparation of many rows, several heads a warp, every family's (after attn.cu and row_steps.cu: their arguments, helpers and stores)
#include "glm_cb.cu"  // GLM-5.3-Flash's routed experts as codebook rows (after glm.cu)
#include "kimi.cu"  // Kimi-K3's kernels (after glm.cu and moe.cu)
#include "dsv4.cu"  // DeepSeek-V4's kernels (after glm.cu and moe.cu: they use their helpers)
#include "mla_tiles.cu"  // the attention over latents in tiles, many query heads a block (after mla.cu, dsv4.cu and prompt_attn.cu: it uses their helpers)
#include "muse.cu"  // Muse Spark's kernels
#include "cb2_prefill.cu"  // GLM-5.3-Flash's experts as codebook rows for the tokens of a prompt chunk (after moe_hb.cu: its tile helpers)
#include "qwen4x.cu"  // Qwen3.8-Flash-Next's kernels (after qwen35.cu and glm.cu: they use their helpers)
#include "picks.cu"   // the attention of a prompt's rows over the tokens an indexer picked for each, every family's (after mla.cu and qwen35.cu: they use their helpers)
#include "held.cu"    // recurrent states written now and then: every family's with such a kind (after qwen35.cu and qwen4x.cu: their arithmetic of a row)
#include "vision.cu"  // its vision tower's (after the prompt attention's helpers)
#include "tower.cu"  // a vision tower of described stages (after vision.cu, whose LayerNorm, bias and attention it runs too)
#include "skinny.cu"  // the four-, five- and six-bit block layouts' products for a few rows (a decode step's and a verification's)
#include "gguf_rows.cu"  // a GGUF file's blocks held as the file has them, for a few rows (after skinny.cu: how an output is put)
#include "mix_parts.cu"  // the gated residuals' mix with its low-rank products cut over all processors (after skinny.cu and residual.cu: their steps, products and gates)
#include "mix_many.cu"  // the same mix for a pass of many rows, its inject product in the launch of the up product (after mix_parts.cu: its tiles)
#include "tp.cu"  // a model's layers across the GPUs of one machine: the gather of the slices of a product's rows
#include "fold.cu"  // R17: the GPU library's kernels the engine runs from its own fatbin (gpu/glyd_gpu_kernels.h, the library's own source)
#include "fp4_blocks.cu"  // a release's NVFP4 and MXFP4 matrices as released, on consumer Blackwell alone (after fold.cu: the library's activations)
#include "tile.cu"  // the same layouts' products for 17 to 64 rows, cut over all processors (after fold.cu: the library's layouts and its tensor-core instructions)
#include "few_rows.cu"  // the products of 1 to 16 rows by the large matrices on Hopper, by 128 columns a stage (after tile.cu: its unpacking of the weights)
#include "whole_rows.cu"  // the same layouts' products for 1 to 16 rows by the smaller matrices, a block a few outputs and all their columns (after tile.cu: its unpacking)
#include "dense_hopper.cu"  // the product of a step's 17 to 64 rows on Hopper (after fold.cu: the library's wgmma, barriers and copies)
#include "step_hopper.cu"  // the product of a step's 17 to 128 rows on Hopper, by tiles of as many rows (after tile.cu and dense_hopper.cu: their masks, instruction and scales)
#include "fed_hopper.cu"  // the product of 17 to 128 rows on Hopper, by tiles of 128 outputs and a thread that feeds them (after dense_hopper.cu and step_hopper.cu: their instruction, scales and weights)
#include "scan_hopper.cu"  // a prompt's Mamba-2 scan on Hopper, its chunks beside one another (after dense_hopper.cu, whose lists of registers it takes, and nemotron.cu)
#include "mix_plain.cu"  // the gated residuals' mix with its matrices in plain bf16 on Hopper (after mix_parts.cu, dense_hopper.cu and scan_hopper.cu: their gates, lists of registers and helpers)
#include "experts.cu"  // a layer's experts in one launch (after fold.cu: the library's steps, tensor-core instruction and activations)
#include "experts_tile.cu"  // the same for a round of many users on Hopper, by a wider tile (after experts.cu: its board and waits)
#include "experts_hopper.cu"  // the experts of a pass of many rows on Hopper (after fold.cu: the library's wgmma and barriers)
#include "calibrate.cu"  // the calibrated rounding of a block layout's matrices (`pack --calibrate`)
