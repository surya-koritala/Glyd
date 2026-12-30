// The row kernels: a list of small steps (kernels/steps.h) run on every row of a call, whichever family's layer the row is of. `row_steps` takes any list: it reads the
// list as it runs. The others are the same source compiled for one list each, for the lists a layer runs (the ROW_SUMS, ROW_LONG and ROW_EACH lines at the end); a launch
// takes the compiled kernel by its list, and gives the same bits by either. Measured on one GPU of 58 multiprocessors, 1 to 16 rows: a compiled norm ends 0.6 to 7.9 us
// sooner than a read one (1.8 in the middle), a compiled activation or add 0.4 to 2.3 (0.9 in the middle). A list that runs once a step is left to be read. Included by
// engine.cu after moe.cu and mla.cu.
//
// Two shapes. A list with a norm needs the whole row in one block (or the whole of one head of it, where a row is several: a residual's streams): a thread holds the row's values t, t + T, t + 2 T, ... (T threads a block), and adds their squares in
// that order, then the block adds the threads' sums (`block_sum`); so T is part of what a norm's bits are, and the caller names it. A list without one takes any blocks:
// a value a thread, or 8 in a row, read and written 16 bytes at a time where the rows' places allow it (`per`: src/kern/steps.rs `StepList` says which is sooner).
#include "steps.h"

// A slot: the address of its first value, and the values from a row to the next and from a head of a row to the next (0: every row's, every head's the same).
struct RowMem {
    const void* p;
    int rs, hs;
};

// The arguments of every row kernel (src/kern/steps.rs `RowArgs`). Row r, head h of slot k starts at p + r rs + h hs; K values each. What every list reads comes first: a
// block of a small call is not longer than a few of the cache's misses, and its arguments are read a line of 64 bytes at a time.
struct RowArgs {
    int K, per;  // (per: the values a thread takes where the list has no norm, 8 or 1)
    float eps;
    unsigned short reads, f32;  // a bit a slot: read before the steps; its values fp32 (else bf16)
    // The rows are the order of an experts' plan (of `experts`) where one is given: a row past the pairs it routes is none.
    const int* plan;
    // The rows of slot ST_OUT are a cache's where pos is given: row r's is that of position pos[r], through its table of 16 positions a block (tab + r ts) where there is
    // one; a row at a negative position (a graph's padding row) is left alone.
    const int* pos;
    RowMem mem[ST_SLOTS];
    float num[4];
    unsigned long long lo, hi;  // the list: a step a byte, the first in lo's lowest
    long long experts;
    const int* tab;
    long long ts;
};

// A list known as the kernel is compiled, and one read from the arguments.
template <unsigned long long LO, unsigned long long HI>
struct ListOf {
    static constexpr bool FIXED = true;
    __device__ __forceinline__ static constexpr unsigned step(int s) { return (unsigned)((s < 8 ? LO >> (8 * s) : HI >> (8 * (s - 8))) & 255u); }
    __device__ __forceinline__ static constexpr unsigned at(const RowArgs&, int s) { return step(s); }
    __device__ __forceinline__ static constexpr bool reads(unsigned k) {
        bool r = k == 0;
        for (int s = 0; s < ST_STEPS; s++) r = r || st_reads(step(s), k);
        return r;
    }
};
__device__ __forceinline__ unsigned row_list_step(const RowArgs& a, int s) { return (unsigned)((s < 8 ? a.lo >> (8 * s) : a.hi >> (8 * (s - 8))) & 255ull); }
struct ListRead {
    static constexpr bool FIXED = false;
    __device__ __forceinline__ static unsigned at(const RowArgs& a, int s) { return row_list_step(a, s); }
};

// A compiled list's steps from the S-th on, one after another.
template <class L, int S, class F>
__device__ __forceinline__ void row_fixed(const F& step) {
    if constexpr (S < ST_STEPS) {
        if constexpr (L::step(S) != 0u) {
            step(L::step(S));
            row_fixed<L, S + 1>(step);
        }
    }
}

// What a block's row is: its place in each slot.
struct RowAt {
    const RowArgs& a;
    long long row, head;
    __device__ __forceinline__ long long first(unsigned k) const {
        long long r = row;
        if (k == ST_OUT && a.pos) r = (long long)ml_place(ml_row_tab(a.tab, a.ts, (int)row), a.pos[row]);
        return r * a.mem[k].rs + head * a.mem[k].hs;
    }
    __device__ __forceinline__ bool f32(unsigned k) const { return (a.f32 >> k) & 1u; }
    // The first value of slot k for the row (`st_values`).
    __device__ __forceinline__ const void* own(unsigned k) const { return static_cast<const char*>(a.mem[k].p) + first(k) * (f32(k) ? 4 : 2); }
};

// The sum over a block with the warps' sums added one after another (`block_sum`: in halves).
__device__ __forceinline__ float line_sum(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll 1
    for (unsigned i = 0; i < (blockDim.x >> 5); i++) t += sh[i];
    return t;
}
__device__ __forceinline__ float row_total(unsigned op, float part) { return op == ST_RMSL ? line_sum(part) : block_sum(part); }

// ---- a list with a norm: a block a row --------------------------------------------------------------------------------------------------------------------------------
// The values base + t, base + t + T, ... of the row that this thread holds, N at a time; the first SURE of them are in the row whatever the thread.
template <class L, int N, int SURE>
struct RowSums {
    const RowAt at;
    const int K, T, t;
    float v[N], m[ST_READS][N];

    __device__ __forceinline__ RowSums(const RowAt& w, int base) : at(w), K(w.a.K), T(blockDim.x), t(base + threadIdx.x) {}

    __device__ __forceinline__ bool in(int j) const { return j < SURE || t + j * T < K; }

    __device__ __forceinline__ void read() {
#pragma unroll
        for (unsigned k = 0; k < ST_READS; k++) {
            if constexpr (L::FIXED) {
                if (!L::reads(k)) continue;
            } else if (!((at.a.reads >> k) & 1u)) {
                continue;
            }
            const long long from = at.first(k) + t;
            if (!L::FIXED && at.f32(k)) {
                const float* p = static_cast<const float*>(at.a.mem[k].p) + from;
#pragma unroll
                for (int j = 0; j < N; j++) m[k][j] = in(j) ? p[j * T] : 0.f;
            } else {
                const bf16* p = static_cast<const bf16*>(at.a.mem[k].p) + from;
#pragma unroll
                for (int j = 0; j < N; j++) m[k][j] = in(j) ? b2f(p[j * T]) : 0.f;
            }
        }
#pragma unroll
        for (int j = 0; j < N; j++) v[j] = m[0][j];
    }

    // The thread's part of a sum over the row: of the squares, or of the values.
    __device__ __forceinline__ float part(unsigned op, float acc) const {
#pragma unroll
        for (int j = 0; j < N; j++)
            if (in(j)) acc = op == ST_CENTER ? __fadd_rn(acc, v[j]) : fmaf(v[j], v[j], acc);
        return acc;
    }
    // The sum's step from the row's sum: its factor, or the mean.
    __device__ __forceinline__ float whole(unsigned op, float sum) const { return op == ST_CENTER ? sum / (float)K : st_factor(op, sum, K, at.a.eps); }
    __device__ __forceinline__ void take(unsigned op, float f) {
#pragma unroll
        for (int j = 0; j < N; j++) v[j] = op == ST_CENTER ? __fsub_rn(v[j], f) : __fmul_rn(v[j], f);
    }

    __device__ __forceinline__ void store(unsigned k) const {
        bf16* p = static_cast<bf16*>(const_cast<void*>(at.a.mem[k].p)) + at.first(k) + t;
#pragma unroll
        for (int j = 0; j < N; j++)
            if (in(j)) p[j * T] = f2b(v[j]);
    }

    __device__ __forceinline__ void other(unsigned b) {
        const unsigned k = st_arg(b);
        st_values<N>(b, v, m, at.a.num, at.own(k), at.f32(k));
    }

    // A step of a row whose every value is held at once.
    __device__ __forceinline__ void step(unsigned b) {
        const unsigned op = st_op(b);
        if (st_sums(op)) take(op, whole(op, row_total(op, part(op, 0.f))));
        else if (op == ST_STORE) store(st_arg(b));
        else other(b);
    }
};

// A row of more than SURE and at most N values a thread, held whole.
template <class L, int N, int SURE>
__device__ __forceinline__ void row_held(const RowAt& at) {
    RowSums<L, N, SURE> r(at, 0);
    r.read();
    if constexpr (L::FIXED) {
        row_fixed<L, 0>([&](unsigned b) { r.step(b); });
    } else {
        for (int s = 0; s < ST_STEPS; s++) {
            const unsigned b = row_list_step(at.a, s);
            if (!b) break;
            r.step(b);
        }
    }
}

// A row wider than its threads hold: read again for each sum, 8 values a thread at a time, the steps before a sum made again with the sums found so far; what the list
// stores is stored in the last pass alone, so that every pass reads the row as it was.
template <class L>
__device__ __forceinline__ void row_passes(const RowAt& at) {
    constexpr int UNROLL = L::FIXED ? ST_STEPS : 1;
    float f[4];  // (a list has at most four sums: src/kern/steps.rs)
    int sums = 0;
#pragma unroll UNROLL
    for (int s = 0; s < ST_STEPS; s++) sums += st_sums(st_op(L::at(at.a, s))) ? 1 : 0;
#pragma unroll 1
    for (int pass = 0; pass <= sums; pass++) {
        float acc = 0.f;
        unsigned of = ST_RMS;
        for (int base = 0; base < at.a.K; base += 8 * blockDim.x) {
            RowSums<L, 8, 0> r(at, base);
            r.read();
            int g = 0;
#pragma unroll UNROLL
            for (int s = 0; s < ST_STEPS; s++) {
                const unsigned b = L::at(at.a, s), op = st_op(b);
                if (!b) break;
                if (st_sums(op)) {
                    if (g == pass) {
                        acc = r.part(op, acc);
                        of = op;
                        break;
                    }
                    r.take(op, f[g++]);
                } else if (op != ST_STORE) {
                    r.other(b);
                } else if (pass == sums) {
                    r.store(st_arg(b));
                }
            }
        }
        if (pass < sums) f[pass] = RowSums<L, 8, 0>(at, 0).whole(of, row_total(of, acc));
    }
}

// MOST: the values a thread holds at most (8 in a block of 1,024 threads, whose registers hold no more; 16 in one of 512). The row's width decides how many it holds, so
// a narrow row's threads make no step for values they have not.
template <class L, int MOST>
__device__ __forceinline__ void row_sums_t(const RowArgs& a) {
    const RowAt at{a, blockIdx.x, blockIdx.y};
    if (a.pos && a.pos[at.row] < 0) return;
    const int K = a.K, T = blockDim.x;
    if constexpr (L::FIXED) {
        if (K <= T) return row_held<L, 1, 0>(at);
        if (K <= 2 * T) return row_held<L, 2, 1>(at);
        if (K <= 3 * T) return row_held<L, 3, 2>(at);
        if (K <= 4 * T) return row_held<L, 4, 3>(at);
        if (K <= 6 * T) return row_held<L, 6, 4>(at);
        if (K <= 8 * T) return row_held<L, 8, 6>(at);
        if constexpr (MOST > 8) {
            if (K <= 12 * T) return row_held<L, 12, 8>(at);
            if (K <= 16 * T) return row_held<L, 16, 12>(at);
        }
    } else {
        if (K <= 2 * T) return row_held<L, 2, 0>(at);
        if (K <= 4 * T) return row_held<L, 4, 2>(at);
        if (K <= 8 * T) return row_held<L, 8, 4>(at);
    }
    row_passes<L>(at);
}

// ---- the same with an eighth of the threads: more rows at once ---------------------------------------------------------------------------------------------------------
// A sum is shared out over T shares, share t the values t, t + T, ... of the row, which a block of T threads makes one a thread (`row_sums_t`) and adds in a set order. Here a block of T / 8 threads makes
// them, thread i the shares 8 i to 8 i + 7: eight values that lie in a row, read and written 16 bytes at a time. They are added in the same order, so the bits are the same. A row takes an eighth of a
// processor's threads, so a prompt's rows run many at a time where a block of 1,024 threads a row leaves room for two; a call of few rows ends sooner by those. K a multiple of 8, the rows on 16 bytes.
//
// The passes over the row: one for each sum and a last one. A pass makes the list's steps again from the row's first values with the sums found so far, but where the value a sum was taken of is one of
// bf16 (a rounding right before it): it is kept in shared memory, and the passes after go on from it. What is stored before such a sum is stored in its pass, all else in the last.
template <class L>
struct Passes {
    // The sums, and the step of the g-th.
    static __device__ __forceinline__ constexpr int sums() {
        int n = 0;
        for (int s = 0; s < ST_STEPS; s++) n += st_sums(st_op(L::step(s))) ? 1 : 0;
        return n;
    }
    static __device__ __forceinline__ constexpr int at(int g) {
        for (int s = 0; s < ST_STEPS; s++)
            if (st_sums(st_op(L::step(s))) && g-- == 0) return s;
        return ST_STEPS;
    }
    static __device__ __forceinline__ constexpr bool kept(int g) {
        if (g >= sums()) return false;
        int s = at(g) - 1;
        while (s >= 0 && st_op(L::step(s)) == ST_STORE) s--;
        return s >= 0 && st_op(L::step(s)) == ST_ROUND;
    }
    // The sum whose value pass p goes on from (-1: the row's first values), and the pass's steps.
    static __device__ __forceinline__ constexpr int from(int p) {
        for (int g = p - 1; g >= 0; g--)
            if (kept(g)) return g;
        return -1;
    }
    static __device__ __forceinline__ constexpr int begin(int p) { return from(p) < 0 ? 0 : at(from(p)); }
    static __device__ __forceinline__ constexpr int end(int p) { return p < sums() ? at(p) : ST_STEPS; }
    static __device__ __forceinline__ constexpr bool reads(int p, unsigned k) {
        bool r = k == 0 && from(p) < 0;
        for (int s = begin(p); s < end(p); s++) r = r || st_reads(L::step(s), k);
        return r;
    }
    // (the slots a pass reads, a bit each: asked for as a constant, or the compiler leaves the search through the steps to the threads)
    static __device__ __forceinline__ constexpr unsigned slots(int p) {
        unsigned all = 0;
        for (unsigned k = 0; k < ST_READS; k++) all |= reads(p, k) ? 1u << k : 0u;
        return all;
    }
    static __device__ __forceinline__ constexpr bool stores(int p) { return p == sums() || kept(p); }
    static __device__ __forceinline__ constexpr bool keeps() {
        for (int g = 0; g < sums(); g++)
            if (kept(g)) return true;
        return false;
    }
    // Whether no pass reads a slot that one before it stored to.
    static __device__ __forceinline__ constexpr bool sound() {
        for (int g = 0; g < sums(); g++)
            for (int s = 0; kept(g) && s < at(g); s++)
                for (int t = at(g); st_op(L::step(s)) == ST_STORE && t < ST_STEPS; t++)
                    if (st_reads(L::step(t), st_arg(L::step(s)))) return false;
        return true;
    }
};

// The block's shares, eight a thread, added as `block_sum` and `line_sum` add those of a block of one a thread: over 32 in a row by halves (the first two halvings between threads, the other three a
// thread's own), then those sums.
__device__ __forceinline__ float eights_total(unsigned op, const float (&share)[8]) {
    __shared__ __align__(16) float sh[32];
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; j++) s[j] = share[j] + __shfl_xor_sync(0xffffffffu, share[j], 2);
#pragma unroll
    for (int j = 0; j < 8; j++) s[j] += __shfl_xor_sync(0xffffffffu, s[j], 1);
#pragma unroll
    for (int j = 0; j < 4; j++) s[j] += s[j + 4];
    float t = (s[0] + s[2]) + (s[1] + s[3]);
    const unsigned n = blockDim.x >> 2;
    __syncthreads();
    if ((threadIdx.x & 3) == 0) sh[threadIdx.x >> 2] = t;
    __syncthreads();
    if (op == ST_RMSL) {
        // (all of them read, then added in turn)
        float4 q[8];
#pragma unroll
        for (unsigned i = 0; i < 8; i++) q[i] = 4 * i < n ? reinterpret_cast<const float4*>(sh)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) t = (((t + q[i].x) + q[i].y) + q[i].z) + q[i].w;
        return t;
    }
    if (threadIdx.x < 32) {
        t = warp_sum(threadIdx.x < n ? sh[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ uint4 eights_bf16(const float (&v)[8]) {
    uint4 q;
    bf16* o = reinterpret_cast<bf16*>(&q);
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = f2b(v[j]);
    return q;
}

// Pass P's steps from the S-th on, G sums before it, on the row's c-th eight values. f: the sums' steps (a factor, a mean).
template <class L, int P, int S, int G>
__device__ __forceinline__ void eights_steps(const RowAt& at, int c, float (&v)[8], const float (&m)[ST_READS][8], const float* f) {
    if constexpr (S < Passes<L>::end(P)) {
        constexpr unsigned b = L::step(S), op = st_op(b), k = st_arg(b);
        if constexpr (b != 0u) {
            if constexpr (st_sums(op)) {
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = op == ST_CENTER ? __fsub_rn(v[j], f[G]) : __fmul_rn(v[j], f[G]);
            } else if constexpr (op == ST_STORE) {
                if constexpr (Passes<L>::stores(P)) static_cast<uint4*>(const_cast<void*>(at.own(k)))[c] = eights_bf16(v);
            } else {
                st_values<8>(b, v, m, at.a.num, at.own(k), at.f32(k));
            }
            eights_steps<L, P, S + 1, G + (st_sums(op) ? 1 : 0)>(at, c, v, m, f);
        }
    }
}

#define EIGHTS_AHEAD 4
template <class L, int P>
__device__ __forceinline__ void eights_pass(const RowAt& at, uint4* kept, float* f) {
    using Of = Passes<L>;
    constexpr bool sums = P < Of::sums();
    constexpr unsigned op = sums ? st_op(L::step(Of::at(P) % ST_STEPS)) : 0u, slots = Of::slots(P);
    float share[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int n = at.a.K >> 3, by = blockDim.x;
    // (a thread's next EIGHTS_AHEAD eights are asked for together: a row alone would wait for the memory once for each)
#pragma unroll 1
    for (int first = threadIdx.x; first < n; first += EIGHTS_AHEAD * by) {
        uint4 q[EIGHTS_AHEAD][ST_READS];
#pragma unroll
        for (int u = 0; u < EIGHTS_AHEAD; u++)
#pragma unroll
            for (unsigned k = 0; k < ST_READS; k++)
                if ((slots >> k & 1u) && first + u * by < n) q[u][k] = static_cast<const uint4*>(at.own(k))[first + u * by];
#pragma unroll
        for (int u = 0; u < EIGHTS_AHEAD; u++) {
            const int c = first + u * by;
            if (c >= n) break;
            float v[8], m[ST_READS][8];
#pragma unroll
            for (unsigned k = 0; k < ST_READS; k++)
                if (slots >> k & 1u) moe_bf8(q[u][k], m[k]);
            if constexpr (Of::from(P) < 0) {
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = m[0][j];
            } else {
                moe_bf8(kept[c], v);
            }
            eights_steps<L, P, Of::begin(P), (Of::from(P) < 0 ? 0 : Of::from(P))>(at, c, v, m, f);
            if constexpr (sums) {
#pragma unroll
                for (int j = 0; j < 8; j++) share[j] = op == ST_CENTER ? __fadd_rn(share[j], v[j]) : fmaf(v[j], v[j], share[j]);
                if constexpr (Of::kept(P)) kept[c] = eights_bf16(v);
            }
        }
    }
    if constexpr (sums) {
        const float sum = eights_total(op, share);
        f[P] = op == ST_CENTER ? sum / (float)at.a.K : st_factor(op, sum, at.a.K, at.a.eps);
        eights_pass<L, P + 1>(at, kept, f);
    }
}

#define EIGHTS_MOST 8192  // the values of a row at most, where a list keeps them (src/kern/steps.rs holds the same number)
template <class L>
__device__ __forceinline__ void row_eights_t(const RowArgs& a) {
    static_assert(Passes<L>::sound(), "a pass would read what the one before it stored");
    const RowAt at{a, blockIdx.x, blockIdx.y};
    if (a.pos && a.pos[at.row] < 0) return;
    float f[5];
    if constexpr (Passes<L>::keeps()) {
        __shared__ uint4 kept[EIGHTS_MOST / 8];
        eights_pass<L, 0>(at, kept, f);
    } else {
        eights_pass<L, 0>(at, nullptr, f);
    }
}

// ---- a list without one: any blocks a row -------------------------------------------------------------------------------------------------------------------------------
// N values in a row a thread: 8, read and written 16 bytes at a time where they lie so, or 1.
template <class L, int N>
__device__ __forceinline__ void row_each_n(const RowArgs& a) {
    const RowAt at{a, blockIdx.x, 0};
    const long long c = (long long)(blockIdx.y * blockDim.x + threadIdx.x) * N;
    if (c >= a.K || (a.plan && at.row >= a.plan[1 + a.experts + a.plan[0]])) return;
    const bool whole = c + N <= a.K;  // (else the row's last values, one at a time)
    const auto quad = [&](const bf16* p) { return N == 8 && whole && (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    float v[N], m[ST_READS][N];
#pragma unroll
    for (unsigned k = 0; k < ST_READS; k++) {
        if constexpr (L::FIXED) {
            if (!L::reads(k)) continue;
        } else if (!((a.reads >> k) & 1u)) {
            continue;
        }
        const long long from = at.first(k) + c;
        if (at.f32(k)) {
            const float* p = static_cast<const float*>(a.mem[k].p) + from;
#pragma unroll
            for (int j = 0; j < N; j++) m[k][j] = N == 1 || c + j < a.K ? p[j] : 0.f;
            continue;
        }
        const bf16* p = static_cast<const bf16*>(a.mem[k].p) + from;
        if (quad(p)) {
            const uint4 q = *reinterpret_cast<const uint4*>(p);
            if constexpr (N == 8) moe_bf8(q, m[k]);
        } else {
#pragma unroll
            for (int j = 0; j < N; j++) m[k][j] = N == 1 || c + j < a.K ? b2f(p[j]) : 0.f;
        }
    }
#pragma unroll
    for (int j = 0; j < N; j++) v[j] = m[0][j];
    const auto step = [&](unsigned b) {
        const unsigned k = st_arg(b);
        if (st_op(b) != ST_STORE) return st_values<N>(b, v, m, a.num, at.own(k), at.f32(k));
        bf16* p = static_cast<bf16*>(const_cast<void*>(a.mem[k].p)) + at.first(k) + c;
        if (quad(p)) {
            uint4 q;
            bf16* o = reinterpret_cast<bf16*>(&q);
#pragma unroll
            for (int j = 0; j < N; j++) o[j] = f2b(v[j]);
            *reinterpret_cast<uint4*>(p) = q;
        } else {
#pragma unroll
            for (int j = 0; j < N; j++)
                if (N == 1 || c + j < a.K) p[j] = f2b(v[j]);
        }
    };
    if constexpr (L::FIXED) {
        row_fixed<L, 0>(step);
    } else {
        for (int s = 0; s < ST_STEPS; s++) {
            const unsigned b = row_list_step(a, s);
            if (!b) break;
            step(b);
        }
    }
}
template <class L>
__device__ __forceinline__ void row_each_t(const RowArgs& a) {
    a.per == 1 ? row_each_n<L, 1>(a) : row_each_n<L, 8>(a);
}

// A call of a value a thread whose rows are neither a plan's nor a cache's, the slots of F32 (a bit a slot) fp32: what the shortest lists do in a few rows. Such a block
// ends before its instructions and arguments are all in the GPU's first caches, so what counts is how few of them it has: the rows' places are unsigned, and what the
// general form asks of its arguments as it runs is known here as it is compiled. Measured on 58 multiprocessors, 1 to 16 rows: an add, a GELU's gate and a mean's SiLU end up
// to 0.38 us sooner than by the general form (0.15 in the middle).
template <class L, unsigned F32>
__device__ __forceinline__ void row_one(const RowArgs& a) {
    const unsigned c = blockIdx.y * blockDim.x + threadIdx.x, row = blockIdx.x;
    if (c >= (unsigned)a.K) return;
    const auto from = [&](unsigned k) { return (unsigned long long)row * (unsigned)a.mem[k].rs; };
    float v[1], m[ST_READS][1];
#pragma unroll
    for (unsigned k = 0; k < ST_READS; k++) {
        if (!L::reads(k)) continue;
        if ((F32 >> k) & 1u) {
            m[k][0] = static_cast<const float*>(a.mem[k].p)[from(k) + c];
        } else {
            m[k][0] = b2f(static_cast<const bf16*>(a.mem[k].p)[from(k) + c]);
        }
    }
    v[0] = m[0][0];
    row_fixed<L, 0>([&](unsigned b) {
        const unsigned k = st_arg(b);
        if (st_op(b) != ST_STORE) {
            const bool wide = (F32 >> k) & 1u;
            return st_values<1>(b, v, m, a.num, static_cast<const char*>(a.mem[k].p) + from(k) * (wide ? 4 : 2), wide);
        }
        static_cast<bf16*>(const_cast<void*>(a.mem[k].p))[from(k) + c] = f2b(v[0]);
    });
}

// ---- the kernels --------------------------------------------------------------------------------------------------------------------------------------------------------
// Any list: a block a row and head (grid rows x heads), as every list with a norm runs and every one on rows of heads; or, without a norm, a row's values shared out over
// blocks (grid rows x blocks of `per` x 256 values).
extern "C" __global__ void __launch_bounds__(1024) row_steps(RowArgs a) { waits_first(); row_sums_t<ListRead, 8>(a); }
extern "C" __global__ void __launch_bounds__(256) row_each(RowArgs a) { waits_first(); row_each_t<ListRead>(a); }

// One list each, which is the kernel's name: lo and hi in hexadecimal (the first step in lo's last two digits). ROW_LONG: a list whose rows are summed by at most 512
// threads, which then hold up to 16 values each.
#define ROW_SUMS(LO, HI) \
    extern "C" __global__ void __launch_bounds__(1024) row_sums_##LO##_##HI(RowArgs a) { waits_first(); row_sums_t<ListOf<0x##LO##ull, 0x##HI##ull>, 8>(a); }
#define ROW_LONG(LO, HI) \
    extern "C" __global__ void __launch_bounds__(512) row_long_##LO##_##HI(RowArgs a) { waits_first(); row_sums_t<ListOf<0x##LO##ull, 0x##HI##ull>, 16>(a); }
#define ROW_EACH(LO, HI) \
    extern "C" __global__ void __launch_bounds__(256) row_each_##LO##_##HI(RowArgs a) { waits_first(); row_each_t<ListOf<0x##LO##ull, 0x##HI##ull>>(a); }
// ROW_EIGHTS: a list of ROW_SUMS or ROW_LONG in the form for many rows (`row_eights_t`), whose block has an eighth of the threads that the sums are shared out over.
#define ROW_EIGHTS(LO, HI) \
    extern "C" __global__ void __launch_bounds__(128) row_eights_##LO##_##HI(RowArgs a) { waits_first(); row_eights_t<ListOf<0x##LO##ull, 0x##HI##ull>>(a); }
// ROW_ONE: a list of a decode step in the form of a call of few rows (`row_one`), with its fp32 slots.
#define ROW_ONE(LO, HI, F32) \
    extern "C" __global__ void row_one_##LO##_##HI##_##F32(RowArgs a) { waits_first(); row_one<ListOf<0x##LO##ull, 0x##HI##ull>, 0x##F32##u>(a); }
ROW_SUMS(e2241b, 0)                 // NORM
ROW_SUMS(e2251b, 0)                 // NORM_PLUS_ONE
ROW_SUMS(e2441b0223, 0)             // ADD_NORM
ROW_SUMS(e2451b0223, 0)             // ADD_NORM_PLUS_ONE
ROW_SUMS(641c22012301441c, e2)      // SANDWICH
ROW_SUMS(2201aa012301441c, e2641c)  // SANDWICH_SCALED
ROW_LONG(e224011b, 0)               // NORM_ROUNDED
ROW_LONG(e2261b1d, 0)               // LAYER_NORM
ROW_LONG(e21b0124, 0)               // NORM_INPUT
ROW_LONG(e2251a, 0)                 // NORM_PLUS_ONE_IN_TURN
ROW_LONG(2223016a, 0)               // STREAM_UPDATE
ROW_LONG(e2451a012223016a, 0)       // STREAM_UPDATE_NORM
ROW_EIGHTS(e2241b, 0)                 // NORM
ROW_EIGHTS(e2251b, 0)                 // NORM_PLUS_ONE
ROW_EIGHTS(e2441b0223, 0)             // ADD_NORM
ROW_EIGHTS(e2451b0223, 0)             // ADD_NORM_PLUS_ONE
ROW_EIGHTS(641c22012301441c, e2)      // SANDWICH
ROW_EIGHTS(2201aa012301441c, e2641c)  // SANDWICH_SCALED
ROW_EIGHTS(e224011b, 0)               // NORM_ROUNDED
ROW_EIGHTS(e2261b1d, 0)               // LAYER_NORM
ROW_EIGHTS(e21b0124, 0)               // NORM_INPUT
ROW_EIGHTS(e2251a, 0)                 // NORM_PLUS_ONE_IN_TURN
ROW_EIGHTS(2223016a, 0)               // STREAM_UPDATE
ROW_EIGHTS(e2451a012223016a, 0)       // STREAM_UPDATE_NORM
ROW_EACH(223, 0)                    // ADD
ROW_EACH(24724, 0)                  // GATED_ADD
ROW_EACH(e2240f, 0)                 // SILU_GATE
ROW_EACH(e224010f, 0)               // SILU_GATE_ROUNDED
ROW_EACH(e2240110, 0)               // SILU_PRODUCT_GATE_ROUNDED
ROW_EACH(e2240113, 0)               // GELU_GATE_ROUNDED
ROW_EACH(e22c0f0b, 0)               // SILU_GATE_LIMITED
ROW_EACH(e22c130b, 0)               // GELU_GATE_LIMITED
ROW_EACH(e22c140b, 0)               // GELU_ERF_GATE_LIMITED
ROW_EACH(e22c0b0f, 0)               // SILU_LIMITED_GATE
ROW_EACH(e22d010f0b, 0)             // SILU_GATE_ROUNDED_LIMITED
ROW_EACH(e22e310b, 0)               // SHARP_SILU_GATE
ROW_EACH(e237, 0)                   // SITU_GATE
ROW_EACH(e215, 0)                   // RELU2
ROW_EACH(e2b8, 0)                   // XIELU
ROW_EACH(210, 0)                    // SILU
ROW_EACH(2100109, 0)                // MEAN_SILU
ROW_EACH(22240112, 0)               // SIGMOID_GATE
ROW_EACH(e22801230108, 0)           // LAYER_INPUT
ROW_ONE(223, 0, 0)                  // ADD
ROW_ONE(223, 0, 2)                  // ADD, of an fp32 slot
ROW_ONE(24724, 0, 6)                // GATED_ADD, its factors fp32
ROW_ONE(e2240f, 0, 0)               // SILU_GATE
ROW_ONE(e2240110, 0, 0)             // SILU_PRODUCT_GATE_ROUNDED
ROW_ONE(e2240113, 0, 0)             // GELU_GATE_ROUNDED
ROW_ONE(e215, 0, 0)                 // RELU2
ROW_ONE(e2b8, 0, 0)                 // XIELU
ROW_ONE(210, 0, 0)                  // SILU
ROW_ONE(2100109, 0, 0)              // MEAN_SILU
ROW_ONE(e22801230108, 0, 0)         // LAYER_INPUT
