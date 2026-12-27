// The attention of a step's rows: the rows of a sequence that stand together (its own token and the guesses after it) in one block a key head, which reads the keys once for all of them, the keys cut
// into parts, a block each, and a launch that adds the parts (after prompt_attn.cu: its tiles).
//
// Written after vLLM's kernel_unified_attention and reduce_segments (vllm/v1/attention/ops/triton_unified_attention.py; Apache License 2.0; Copyright contributors to the vLLM project; its authors
// Burkhard Ringlein, Jan van Lunteren, Chih-Chieh Yang and Thomas Parnell). Taken from there: a block is some rows of one sequence with every query head of one key head, and one segment of the
// sequence's keys; it leaves its sums undivided, its largest score and its probabilities' sum; a second kernel weighs the segments by their largest scores and divides. Changed: the block's loop is
// the one of a prompt's rows (`attn_tile_t`: products on the tensor cores in a fixed order, the next tile copied while one is multiplied); a block finds its rows in the launch's own list of
// sequences, so that a graph holds the launch and the host makes no table for it; and the segments' lengths follow from a row's position, where vLLM's follow the sequence's length and the number of
// sequences in the launch. So a row's sums are the same bits whatever rows are beside it, of its own sequence or of others. The parts of 64 keys for a step of a few rows are the ones vLLM cuts such a
// step's keys into.

// The positions of a part of the keys of a row whose last key is at p: `unit` where that is above 0 (a window's), else a sixteenth of the power of two that holds p + 1 keys, and at least 256, so that
// a row has 16 parts at most. unit below 0: the same in 32 parts at most of 64 positions at least, for a step of a few rows, whose blocks are fewer than the GPU's processors (src/kern/step_attn.rs
// `Cut::unit_at`, the same).
__device__ __forceinline__ int sa_unit(int p, int unit) {
    if (unit > 0) return unit;
    const int next = 1 << (32 - __clz(p | 1));  // (the power of two that holds p + 1 keys)
    return unit < 0 ? max(64, next >> 5) : max(256, next >> 4);
}

// The first key of row t's window, and the last key the row reads.
__device__ __forceinline__ int sa_first(const AttnArgs& a, int t) { return max(0, (a.two ? a.qpos : a.kpos)[t] - a.window + 1); }
__device__ __forceinline__ int sa_last(const AttnArgs& a, int t) { return a.two && a.window > 0 ? min(a.kpos[t], a.qpos[t] + a.window - 1) : a.kpos[t]; }

// How many of the 32 lanes from the first on say `yes`, without one between that does not.
__device__ __forceinline__ int sa_run(bool yes) {
    const unsigned no = __ballot_sync(0xffffffffu, !yes);
    return no ? __ffs(no) - 1 : 32;
}

// Grid (the step's rows over `apart`, the key heads, the places of parts). apart: 1, a block for each row; or the rows from one block of a sequence's rows to the next (a draft model's), blocks for the first rows alone, where
// all of a block's rows have parts of one length and are one run (src/kern/step_attn.rs `StepTiles::apart`). A block takes the rows from row blockIdx.x apart on where that is the first of its run or a whole number of blocks after it, and else nothing; a
// run is rows side by side of one sequence whose parts are equally long. slots: each row's sequence, whose block table is at tab + slot tstride (negative: no row, a graph's padding); null: the rows
// are one sequence's, tab its table. A block takes the part of the keys that has the place blockIdx.z where the parts are counted round, so that the few parts of a window have places of their own
// wherever it lies. Rows at the position `below` or past it are another launch's (`attn_picks`, picks.cu: rows for which an indexer picks among their keys, where a row before that position reads every one), and
// this one leaves them; a row's position alone says whose it is, so that a graph holds both launches and a row has the same sums whatever rows are beside it.
// A window that reaches as far after a row as before it (`AttnArgs::two`) lies about the row's own position, a.qpos; its last key is a.kpos or before it: the last of the rows it stands with, as a block
// draft model's rows read each other. The keys after a row are so many as its run has rows at the most, and a part of a window is never shorter: the places are enough for them.
template <int D, int HV, int RG, int KT, bool QS, bool MASK = false, bool BIAS = false>
__device__ __forceinline__ void attn_step_t(const AttnArgs& a, const int* slots, int unit, int below, int apart = 1) {
    const int t = blockIdx.x * apart, places = gridDim.z, most = 16 * RG / (a.nq / a.nk), lane = threadIdx.x & 31;
    const int slot = slots ? slots[t] : 0, p = a.kpos[t];
    if (slot < 0 || p < 0 || p >= below) return;
    const int u = sa_unit(p, unit);
    const auto ours = [&](int i) { return i >= 0 && i < a.n && (!slots || slots[i] == slot) && a.kpos[i] >= 0 && a.kpos[i] < below && sa_unit(a.kpos[i], unit) == u; };
    int before = 0, n = 1;
    for (int m = 32; m == 32; before += m) m = sa_run(ours(t - 1 - before - lane));
    if (before % most) return;
    for (int m = 32; m == 32 && n < most; n += m) m = sa_run(ours(t + n + lane));
    n = min(n, most);
    const int s0 = a.window > 0 ? sa_first(a, t) / u : 0, s = s0 + (blockIdx.z + places - s0 % places) % places;
    if (s > sa_last(a, t + n - 1) / u) return;
    attn_tile_t<D, HV, RG, KT, QS, true, MASK, BIAS>(a, {n, t, 0, a.tab ? a.tab + (size_t)slot * a.tstride : nullptr, s * u, (s + 1) * u, (int)blockIdx.z});
}

// (each launched as its form in src/kern/step_attn.rs says)
#define ATTN_STEP(NAME, D, HV, RG, KT, QS) \
    extern "C" __global__ void __launch_bounds__(32 * HV * RG) attn_step_##NAME(const __grid_constant__ AttnArgs a, const int* slots, int unit, int below, int apart) { \
        waits_first(); \
        attn_step_t<D, HV, RG, KT, QS>(a, slots, unit, below, apart); \
    }
ATTN_STEP(64, 64, 1, 4, 64, false)
ATTN_STEP(128, 128, 1, 4, 32, false)
ATTN_STEP(192, 192, 1, 4, 32, false)
ATTN_STEP(256, 256, 2, 2, 32, false)
ATTN_STEP(512, 512, 4, 2, 32, false)
// (the same with a mask of the keys a row reads, and with a bias by distance: `attn_tile_t`)
#define ATTN_STEP_MORE(NAME, D, HV, RG, KT, MASK, BIAS) \
    extern "C" __global__ void __launch_bounds__(32 * HV * RG) attn_step_##NAME(const __grid_constant__ AttnArgs a, const int* slots, int unit, int below, int apart) { \
        waits_first(); \
        attn_step_t<D, HV, RG, KT, false, MASK, BIAS>(a, slots, unit, below, apart); \
    }
ATTN_STEP_MORE(mask_64, 64, 1, 4, 64, true, false)
ATTN_STEP_MORE(mask_128, 128, 1, 4, 32, true, false)
ATTN_STEP_MORE(bias_64, 64, 1, 4, 64, false, true)
ATTN_STEP_MORE(bias_128, 128, 1, 4, 32, false, true)

// The parts of each row added in the order of their keys, each times 2^(its largest score less the largest of all), over the probabilities' sums added likewise, with a sink's share; then the gate
// where there is one. Block (row, query head), a thread a channel; values narrower than the head (`dv`; the cache holds zeros past them) are its first ones, which no gate follows. A row of no keys (a graph's
// padding) is zeros, as attn_merge gives it. A row at `below` or past it has `others` parts from first to last, whatever its position (the launch that left them: `attn_step_t`).
template <int MOST> __device__ __forceinline__ void attn_step_merge_t(const AttnArgs& a, int unit, int places, int below, int others) {
    const int D = a.d, DV = at_dv(a), t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, p = a.kpos[t], u = sa_unit(p, unit);
    if (d >= DV) return;
    const float* parts = a.part + ((size_t)t * a.nq + h) * a.S * (D + 2);
    const bool whole = p < below;
    const int s0 = p >= 0 && whole && a.window > 0 ? sa_first(a, t) / u : 0, n = p < 0 ? 0 : whole ? sa_last(a, t) / u - s0 + 1 : others;
    float v[MOST];
    float2 ms[MOST];
    // (every part's numbers asked for before the first is used)
#pragma unroll
    for (int i = 0; i < MOST; i++)
        if (i < n) {
            const float* q = parts + (size_t)(whole ? (s0 + i) % places : i) * (D + 2);
            v[i] = q[d];
            ms[i] = *reinterpret_cast<const float2*>(q + D);
        }
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < MOST; i++)
        if (i < n) mx = fmaxf(mx, ms[i].x);
    float l = 0.f, acc = 0.f;
#pragma unroll
    for (int i = 0; i < MOST; i++)
        if (i < n && ms[i].x > -INFINITY) {
            const float w = exp2f(ms[i].x - mx);
            l = fmaf(ms[i].y, w, l);
            acc = fmaf(v[i], w, acc);
        }
    if (mx > -INFINITY) l += at_sink(a, t, h, mx);
    const float o = l > 0.f ? acc / l : 0.f;
    a.out[(size_t)t * a.os + h * DV + d] = a.gate ? f2b(at_gated(a, b2f(f2b(o)), t, h, d)) : f2b(o);
}
// The most parts of a row: src/kern/step_attn.rs `PLACES`, and `FEW_ROOM` for a step of a few rows, whose bound leaves room for a thread for each value of the widest heads, 512: so many parts would have more registers than such a block has.
extern "C" __global__ void attn_step_merge(const __grid_constant__ AttnArgs a, int unit, int places, int below, int others) {
    waits_first();
    attn_step_merge_t<16>(a, unit, places, below, others);
}
extern "C" __global__ void __launch_bounds__(512) attn_step_merge_few(const __grid_constant__ AttnArgs a, int unit, int places, int below, int others) {
    waits_first();
    attn_step_merge_t<33>(a, unit, places, below, others);
}
