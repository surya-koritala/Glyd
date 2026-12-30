// The experts in one launch, a decode step's here and a pass of many rows' further down (`many`): both products of every chosen expert, the activation between them and each token's weighted sum, for few
// rows, whatever model the layer is of. The step products (gpu/glyd_gpu_kernels.h, mma_moe_body) give a block to an (expert, output rows) pair and take a
// launch a product and one for the sum; at the end of each the memory runs empty and the next one fills it again, and with few rows most of the GPU
// has no block. Here a fixed number of blocks take units of work from one counter until none is left.
//
// A unit is 8 warps' work on one group: up to 8 pairs of one expert (a pair is a token and one of its choices), the 8 columns of a tensor-core product.
//   First product:  64 rows of the gate and the same 64 of the up, all of K: a warp takes a half and one of K's 4 ranges. The block adds the ranges, applies
//                   the activation and writes the group's 64 columns of the activation's rows.
//   Second product: 64 rows, all of K: a warp takes one of K's 8 ranges. The block adds the ranges and writes each pair's sums times the pair's weight to the pair's slot.
//                   (Units of 8 such row blocks, a warp each, read more bytes a block and were slower, most with few pairs: too few units for the GPU's blocks.)
// The first product's units are numbered before the second's, only a running block takes a number, and the numbers a block takes grow. So when a block waits, in a second unit,
// every first unit is done or is the one another running block works on, and first units wait for nothing: the wait ends, however many of the blocks the GPU holds at once.
//   The first product's units of a group add one to the group's count when their rows are written (release); a second unit asks for its weights, then waits
//   for the whole count (acquire).
//   A second unit adds one to its tokens' counts when its rows are written; the block that completes a token's count adds the token's slots in the order of its
//   choices and rounds once.
//
// The bits are the step products': the same steps of 16 columns through the same tensor-core instruction (weights and rows change sides, which leaves each of its
// 16 products in its place), K in the same ranges (4 for the gated product, 8 for the plain one: `per` below), the ranges added in the same order, the same
// roundings. Which block ran a unit, and when, is in no sum.
//
// `units` (int32) is the launch's board, made by experts_plan before it: `Board`.

namespace xc {

constexpr int GROUP = 8;                // pairs a group
constexpr int WARPS = 8;                // warps a block
constexpr long long GIVE_UP = 1ll << 34;  // clocks a wait takes at most (7 seconds at 2.4 GHz): past it the counts are wrong, and a trap is better than a GPU that hangs

struct Board {
    int* next;    // the next unit's number, alone in its line
    int* count;   // the groups
    int4* group;  // [groups]: the expert, its first pair in the plan's order, its pairs
    int* ready;   // [groups]: first units done
    int* need;    // [T]: the token's pairs that have an expert
    int* seen;    // [T][H / 64]: the token's pairs whose second unit is done
    __device__ __forceinline__ Board(int* u, int P, int T)
        : next(u), count(u + 32), group((int4*)(u + 64)), ready(u + 64 + 4 * P), need(u + 64 + 5 * P), seen(u + 64 + 5 * P + T) {}
    // [T / 8, rounded up]: the shared expert's first units done, a group of 8 tokens each (`Beside`)
    __device__ __forceinline__ int* beside(int T, int H) const { return seen + T * (H / 64); }
};

// *p, and every write before the atom_inc_acq_rel that made it so (its block's, up to the last barrier before it) seen by the reads after this one.
__device__ __forceinline__ int read_acquire(const int* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

// The whole block waits until *p is `want`, and sees what was written before it became so.
__device__ __forceinline__ void wait_for(const int* p, int want) {
    if (threadIdx.x == 0) {
        long long from = 0;
        for (int spin = 0; read_acquire(p) < want; spin++) {
            if ((spin & 1023) != 0) continue;
            const long long now = clock64();
            if (spin == 0) from = now;
            else if (now - from > GIVE_UP) {
                DEV_SAY("experts_core: a group's first product did not come\n");
                __trap();
            }
        }
    }
    __syncthreads();
}

// A step's 64 rows of weights (R: a lane's 16 pairs, as Fmt::decode leaves them) by the group's rows' 16 columns (b0, b1: columns 2 t and 8 + 2 t of row
// g): four tiles of 16 weight rows, a column a pair.
__device__ __forceinline__ void multiply(const uint32_t (&R)[16], uint32_t b0, uint32_t b1, float (&acc)[4][4]) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint32_t a[4] = {R[4 * q], R[4 * q + 2], R[4 * q + 1], R[4 * q + 3]};
        glib::mma16816(acc[q], a, b0, b1);
    }
}

// A warp's sums of a row block by a group's rows over one range of K: n steps of weights from `base` on, and of rows from xr on (pair g's row at the range's first column + 2 t;
// none: a column past the group's pairs). D steps' loads are in flight. `ready`: what the block does between its first weights' loads and the rows' first read.
template <class Fmt, int D, class Ready>
__device__ __forceinline__ void row_block(const Fmt& f, int64_t base, int n, const __nv_bfloat16* xr, int lane, uint32_t* s2, const uint32_t* tab, Ready ready, float (&acc)[4][4]) {
    typename Fmt::St st[D];
    uint32_t b[D][2];
    auto rows = [&](int d, int i) {
        b[d][0] = xr ? *(const uint32_t*)(xr + (int64_t)i * 16) : 0u;
        b[d][1] = xr ? *(const uint32_t*)(xr + (int64_t)i * 16 + 8) : 0u;
    };
#pragma unroll
    for (int d = 0; d < D; d++)
        if (d < n) f.load(st[d], base + d, lane);
    ready();
#pragma unroll
    for (int d = 0; d < D; d++)
        if (d < n) rows(d, d);
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[q][j] = 0.f;
    for (int i = 0; i < n; i += D) {
#pragma unroll
        for (int d = 0; d < D; d++) {
            if (i + d >= n) break;
            const typename Fmt::St cur = st[d];
            const uint32_t b0 = b[d][0], b1 = b[d][1];
            if (i + d + D < n) {
                f.load(st[d], base + i + d + D, lane);
                rows(d, i + d + D);
            }
            uint32_t R[16];
            f.decode(cur, lane, s2, tab, R);
            multiply(R, b0, b1, acc);
        }
    }
}

// The arguments both products share: E experts whose first matrices are [2 I, H] (the gate's rows, then the up's) and second [H, I]; T tokens of k choices.
// x [T, H]; w [T k] fp32; a [T k, I] the activation's rows in the plan's order; slots [T k, H] fp32 each pair's weighted row; y [T, H].
struct Args {
    int E, H, I, T, k, act;
    const int64_t* ids;
    const int* plan;
    int* units;
    const __nv_bfloat16* x;
    const float* w;
    __nv_bfloat16* a;
    float* slots;
    __nv_bfloat16* y;
};

// The layer's shared expert, which every token takes, as more units of the same launch: groups of 8 tokens in the tokens' order, whose first units are numbered before all others and whose
// second before the other second ones. The bits are those of the launches it had (src/moe.rs: shared_mlp_with and shared_add_with), whose sums and roundings are others than the experts':
//   its first product cuts K in parts of 32 steps, each of 8 warps' ranges, and rounds before the activation; its output is rounded, and added to the experts' rounded sum with its gate.
struct Beside {
    int I, act;                  // its inner width; its activation (1 SiLU, 2 GELU)
    float limit;                 // the activation's limit (infinity: none)
    const __nv_bfloat16* gate;   // [H]: the weights of its gate (null: it has none)
    float scale;                 // its output's factor
    __nv_bfloat16* a;            // [T, I]: the activation's rows
    float* g;                    // [T]: the gate's sums
    __nv_bfloat16* y;            // [T, H]: its output
};
constexpr int PART = 32;  // steps of a part of the first product's K: a warp's

// A warp's sums of a row block over one part of K, its 8 ranges one after the other as the step product's 8 warps have them (0 and 4, 1 and 5, ...): the two of a pair added, then the pairs in order.
// cell(q, h): the shared memory of the lane's sums of quarter q, half h, where a pair's first range waits too.
template <class Fmt, class Cell>
__device__ __forceinline__ void part_block(const Fmt& f, int64_t base, const __nv_bfloat16* xr, int lane, uint32_t* s2, const uint32_t* tab, const Cell& cell) {
    constexpr int PER = PART / 8;
    auto step = [](int i) { return ((i / PER >> 1) + 4 * (i / PER & 1)) * PER + i % PER; };
    typename Fmt::St st[2];
    uint32_t b[2][2];
    auto load = [&](int d, int i) {
        const int at = step(i);
        f.load(st[d], base + at, lane);
        b[d][0] = xr ? *(const uint32_t*)(xr + (int64_t)at * 16) : 0u;
        b[d][1] = xr ? *(const uint32_t*)(xr + (int64_t)at * 16 + 8) : 0u;
    };
    load(0, 0);
    load(1, 1);
    float acc[4][4], sum[4][4];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int j = 0; j < 4; j++) sum[q][j] = acc[q][j] = 0.f;
    for (int r = 0; r < 8; r++) {
#pragma unroll
        for (int i = 0; i < PER; i++) {
            const int d = i & 1, at = r * PER + i;
            const typename Fmt::St cur = st[d];
            const uint32_t b0 = b[d][0], b1 = b[d][1];
            if (at + 2 < PART) load(d, at + 2);
            uint32_t R[16];
            f.decode(cur, lane, s2, tab, R);
            multiply(R, b0, b1, acc);
        }
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float2* wait = cell(q, h);
                float& x = acc[q][2 * h];
                float& y = acc[q][2 * h + 1];
                if (r & 1) {
                    const float2 w = *wait;
                    sum[q][2 * h] += w.x + x;
                    sum[q][2 * h + 1] += w.y + y;
                } else {
                    *wait = make_float2(x, y);
                }
                x = y = 0.f;
            }
    }
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int h = 0; h < 2; h++) *cell(q, h) = make_float2(sum[q][2 * h], sum[q][2 * h + 1]);
}

// The shared expert's gate for the n tokens of a group, x's rows from `row` on: moe_logits' sums (four quarters of a row, a warp each, the lanes' chains added, the quarters in order).
__device__ __forceinline__ void gate_sums(const Beside& S, const __nv_bfloat16* x, int row, int n, int H, float (&red)[64][GROUP]) {
    const int q = threadIdx.x >> 5, lane = threadIdx.x & 31, H8 = H >> 3, c1 = (q + 1) * H8 / 4;
    if (q < 4) {
        float acc[GROUP];
#pragma unroll
        for (int j = 0; j < GROUP; j++) acc[j] = 0.f;
        for (int c = q * H8 / 4 + lane; c < c1; c += 32) {
            float w[8];
            moe_bf8(reinterpret_cast<const uint4*>(S.gate)[c], w);
#pragma unroll
            for (int j = 0; j < GROUP; j++) {
                if (j >= n) break;
                float v[8];
                moe_bf8(reinterpret_cast<const uint4*>(x + (size_t)(row + j) * H)[c], v);
#pragma unroll
                for (int i = 0; i < 8; i++) acc[j] = fmaf(v[i], w[i], acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < GROUP; j++) {
            const float sj = warp_sum(acc[j]);
            if (lane == 0) red[q][j] = sj;
        }
    }
    __syncthreads();
    const int j = threadIdx.x;
    if (j < n) S.g[row + j] = ((red[0][j] + red[1][j]) + red[2][j]) + red[3][j];
}

__device__ __forceinline__ float beside_act(const Beside& S, float gate, float up) {
    const float v = fminf(gate, S.limit);
    return __fmul_rn(S.act == 1 ? st_silu(v) : st_gelu(v), fminf(fmaxf(up, -S.limit), S.limit));
}

// BOTH: with the shared expert's units (`sup`, `sdown`, S), else those are not read.
template <class Fmt, int D, bool BOTH = false>
__device__ __forceinline__ void core(const Fmt& up, const Fmt& down, const Args& A, const Fmt& sup, const Fmt& sdown, const Beside& S) {
    __shared__ __align__(16) float part[WARPS][64][GROUP];  // each warp's sums: 64 rows by the group's pairs
    __shared__ uint32_t tab[Fmt::kTable ? 256 : 1];
    __shared__ int taken, whole[GROUP];
    // the warps' scratch for a decode that needs it [8][S2_BYTES], then the call's tables (each [P]), read once a block: a unit begins with no read but its weights'
    extern __shared__ __align__(16) uint32_t scratch[];
    glib::fill_groups(tab);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    uint32_t* s2 = scratch + warp * (glib::S2_BYTES / 4);
    const int P = A.T * A.k, U1 = A.I / 64, U2 = A.H / 64, KS1 = A.H / 16, KS2 = A.I / 16;
    const Board B(A.units, P, A.T);
    int4* group = (int4*)(scratch + WARPS * (glib::S2_BYTES / 4));
    int *order = (int*)(group + P), *to = order + P;  // the pair at a place of the plan's order; the pair's expert (-1: none)
    float* weight = (float*)(to + P);
    // (the next unit's number is asked for while the block works on one: a block that waits, in a second unit, may hold another second one, never a first)
    int next = 0;
    if (tid == 0) next = atomicAdd(B.next, 1);
    const int G = __ldg(B.count);
    for (int i = tid; i < P; i += WARPS * 32) {
        const int4 gi = __ldg(B.group + i);
        const int oi = __ldg(A.plan + 2 + 2 * A.E + i);
        const int64_t ei = __ldg(A.ids + i);
        weight[i] = __ldg(A.w + i);
        group[i] = gi, order[i] = oi, to[i] = ei >= 0 && ei < A.E ? (int)ei : -1;
    }
    // the shared expert's groups, its row blocks of a first unit, and all of its first units
    const int GS = BOTH ? (A.T + GROUP - 1) / GROUP : 0, V1 = BOTH ? S.I / 64 : 0, FS = GS * V1, F = FS + G * U1;
    for (;;) {
        if (tid == 0) taken = next;
        __syncthreads();
        const int unit = taken;  // (written again after the unit's other barriers alone)
        if (unit >= F + (GS + G) * U2) return;
        if (tid == 0) next = atomicAdd(B.next, 1);
        const bool first = unit < F;
        // a token's sum, once its last row is in: `tok`'s 64 values from column 64 u on, by one warp
        auto token = [&](int tok, int u) {
            const int o = u * 64 + 2 * lane;
            float v0 = 0.f, v1 = 0.f;
            for (int j = tok * A.k; j < (tok + 1) * A.k; j++) {
                if (to[j] < 0) continue;
                const float2 s = __ldcg((const float2*)(A.slots + (int64_t)j * A.H + o));
                v0 += s.x;
                v1 += s.y;
            }
            if constexpr (BOTH) {
                // (moe_add's arithmetic, after the experts' own rounding)
                const float g = (S.gate ? 1.f / (1.f + expf(-__ldcg(S.g + tok))) : 1.f) * S.scale;
                const uint32_t w = __ldcg((const uint32_t*)(S.y + (int64_t)tok * A.H + o));
                v0 = b2f(f2b(v0)) + g * __uint_as_float(w << 16);
                v1 = b2f(f2b(v1)) + g * __uint_as_float(w & 0xffff0000u);
            }
            *(__nv_bfloat162*)(A.y + (int64_t)tok * A.H + o) = __floats2bfloat162_rn(v0, v1);
        };
        // the rows of the block's group that are in: whole[i] the token whose sum is left to add, or -1
        auto rows_in = [&](int u, int n, auto token_of) {
            __syncthreads();
            if (tid < n) {
                const int tok = token_of(tid);
                whole[tid] = glib::atom_inc_acq_rel(B.seen + tok * U2 + u) + 1 == __ldg(B.need + tok) + BOTH ? tok : -1;
            }
            __syncthreads();
            // (a token whose last row this was: warp c adds the token of the group's pair c)
            if (warp < n && whole[warp] >= 0) token(whole[warp], u);
            __syncthreads();  // (whole is written again)
        };
        if constexpr (BOTH) {
            if (unit < FS || (!first && unit < F + GS * U2)) {
                const int at = first ? unit : unit - F, gr = at / (first ? V1 : U2), u = at - gr * (first ? V1 : U2), row = gr * GROUP, n = min(GROUP, A.T - row), KS = S.I / 16;
                int* ready = B.beside(A.T, A.H) + gr;
                auto cell = [&](int q, int h) { return (float2*)&part[warp][16 * q + 8 * h + g][2 * t]; };
                if (first) {
                    part_block(sup, (int64_t)(u + (warp & 1) * V1) * KS1 + (warp >> 1) * PART, g < n ? A.x + (int64_t)(row + g) * A.H + (warp >> 1) * PART * 16 + 2 * t : nullptr, lane, s2, tab, cell);
                } else {
                    float c[4][4];
                    const int s0 = min(KS, warp * ((KS + 7) / 8)), steps = min(KS, s0 + (KS + 7) / 8) - s0;
                    row_block<Fmt, D>(sdown, (int64_t)u * KS + s0, steps, g < n ? S.a + (int64_t)(row + g) * S.I + s0 * 16 + 2 * t : nullptr, lane, s2, tab, [&] { wait_for(ready, V1); }, c);
#pragma unroll
                    for (int q = 0; q < 4; q++) *cell(q, 0) = make_float2(c[q][0], c[q][1]), *cell(q, 1) = make_float2(c[q][2], c[q][3]);
                }
                __syncthreads();
                for (int i = tid; i < n * 64; i += WARPS * 32) {
                    const int o = i & 63, pr = i >> 6;
                    auto of = [&](int c) { return part[c][o][pr]; };
                    if (first) {
                        const float gate = ((of(0) + of(2)) + of(4)) + of(6), upv = ((of(1) + of(3)) + of(5)) + of(7);
                        S.a[(int64_t)(row + pr) * S.I + u * 64 + o] = f2b(beside_act(S, b2f(f2b(gate + 0.f)), b2f(f2b(upv + 0.f))));
                    } else {
                        const float sum = (((of(0) + of(4)) + (of(1) + of(5))) + (of(2) + of(6))) + (of(3) + of(7));
                        S.y[(int64_t)(row + pr) * A.H + u * 64 + o] = f2b(sum + 0.f);
                    }
                }
                if (!first) {
                    rows_in(u, n, [&](int i) { return row + i; });
                    continue;
                }
                __syncthreads();
                if (u == 0 && S.gate) {
                    gate_sums(S, A.x, row, n, A.H, part[0]);
                    __syncthreads();
                }
                if (tid == 0) glib::atom_inc_acq_rel(ready);
                continue;
            }
        }
        const int at = first ? unit - FS : unit - F - GS * U2, per_group = first ? U1 : U2, gr = at / per_group, u = at - gr * per_group;
        const int4 grp = group[gr];
        const int e = grp.x, p0 = grp.y, n = grp.z;
        // the first product: warps 2 c (the gate) and 2 c + 1 (the up) take range c of 4; the second: warp c takes range c of 8
        const int KS = first ? KS1 : KS2, per = first ? (KS1 + 3) / 4 : (KS2 + 7) / 8, s0 = min(KS, (first ? warp >> 1 : warp) * per), steps = min(KS, s0 + per) - s0;
        const int64_t rb = first ? (int64_t)e * 2 * U1 + u + (warp & 1) * U1 : (int64_t)e * U2 + u;
        const __nv_bfloat16* xr = g >= n ? nullptr : first ? A.x + (int64_t)(order[p0 + g] / A.k) * A.H + s0 * 16 + 2 * t : A.a + (int64_t)(p0 + g) * A.I + s0 * 16 + 2 * t;
        auto wait = [&] {
            if (!first) wait_for(B.ready + gr, U1);
        };
        Fmt f = down;
        if (first) f = up;
        float c[4][4];
        row_block<Fmt, D>(f, rb * KS + s0, steps, xr, lane, s2, tab, wait, c);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            *(float2*)&part[warp][16 * q + g][2 * t] = make_float2(c[q][0], c[q][1]);
            *(float2*)&part[warp][16 * q + 8 + g][2 * t] = make_float2(c[q][2], c[q][3]);
        }
        __syncthreads();
        if (first) {
            for (int i = tid; i < n * 64; i += WARPS * 32) {
                const int o = i & 63, pr = i >> 6;
                const float gate = ((part[0][o][pr] + part[4][o][pr]) + (part[2][o][pr] + part[6][o][pr])) + 0.f;
                const float upv = ((part[1][o][pr] + part[5][o][pr]) + (part[3][o][pr] + part[7][o][pr])) + 0.f;
                A.a[(int64_t)(p0 + pr) * A.I + u * 64 + o] = __float2bfloat16((A.act == 1 ? glib::silu(gate) : glib::gelu_tanh(gate)) * upv);
            }
            __syncthreads();
            if (tid == 0) glib::atom_inc_acq_rel(B.ready + gr);
            continue;
        }
        for (int i = tid; i < n * 64; i += WARPS * 32) {
            const int o = i & 63, pr = i >> 6, j = order[p0 + pr];
            auto two = [&](int c) { return part[c][o][pr] + part[c + 4][o][pr]; };  // ranges c and c + 4
            const float sum = ((two(0) + two(1)) + two(2)) + two(3);
            A.slots[(int64_t)j * A.H + u * 64 + o] = (sum + 0.f) * weight[j];
        }
        rows_in(u, n, [&](int i) { return order[p0 + i] / A.k; });
    }
}

// ---- A pass of many rows (a prompt's, or many users' steps at once) ----------------------------------------------------------------------------------
//
// The same units, board, waits and bits, for more pairs an expert:
//   A group is up to 24 pairs of an expert, three tiles of 8: a step's 64 rows of weights are unpacked once and multiplied by every tile of the group. (Four tiles need
//   more registers than two blocks an SM leave, and one block an SM was slower from 256 rows on: an L4, an L40S and an RTX 4080 SUPER.)
//   A second unit is 128 rows: a warp takes a half of them and two of K's 8 ranges, one after the other, so that a block reads the group's rows once for twice the weights.
//   The second units go row block by row block, all groups of one before the next, so that a token's weighted rows are added soon after they are written.
//   The tables of the pairs are read from the board a unit at a time: a pass has too many for the shared memory.

constexpr int TILES = 3;            // tiles of 8 pairs a group
constexpr int MANY = GROUP * TILES; // pairs a group
constexpr int WIDE = 2;             // 64-row blocks a second unit

// `row_block` for the first NT tiles of a group, one step's loads in flight. NT is chosen outside the loop, and a column past the group's pairs reads the group's first row (its
// sums are not kept): no step asks which rows there are.
template <int NT, class Fmt, class Ready>
__device__ __forceinline__ void row_tiles(const Fmt& f, int64_t base, int n, const __nv_bfloat16* const (&xr)[TILES], int lane, Ready ready, float (&acc)[TILES][4][4]) {
    typename Fmt::St st;
    uint32_t b[NT][2];
    auto rows = [&](int i) {
#pragma unroll
        for (int j = 0; j < NT; j++) {
            b[j][0] = *(const uint32_t*)(xr[j] + (int64_t)i * 16);
            b[j][1] = *(const uint32_t*)(xr[j] + (int64_t)i * 16 + 8);
        }
    };
    if (n > 0) f.load(st, base, lane);
    ready();
    if (n > 0) rows(0);
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[j][q][c] = 0.f;
    for (int i = 0; i < n; i++) {
        uint32_t R[16], now[NT][2];
        f.decode(st, lane, nullptr, nullptr, R);  // (the four-bit layout's reads no table and no scratch)
        if (i + 1 < n) f.load(st, base + i + 1, lane);
#pragma unroll
        for (int j = 0; j < NT; j++) now[j][0] = b[j][0], now[j][1] = b[j][1];
        if (i + 1 < n) rows(i + 1);
#pragma unroll
        for (int j = 0; j < NT; j++) multiply(R, now[j][0], now[j][1], acc[j]);
    }
}

template <class Fmt>
__device__ __forceinline__ void many(const Fmt& up, const Fmt& down, const Args& A) {
    __shared__ int taken, whole[MANY], order[MANY];
    __shared__ float weight[MANY];
    // [4 WIDE][64][MANY]: the block's sums, two of K's ranges added in each
    extern __shared__ __align__(16) float part[][64][MANY];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int P = A.T * A.k, U1 = A.I / 64, U2 = A.H / (64 * WIDE), KS1 = A.H / 16, KS2 = A.I / 16;
    const Board B(A.units, P, A.T);
    const int* places = A.plan + 2 + 2 * A.E;
    int next = 0;
    if (tid == 0) next = atomicAdd(B.next, 1);
    const int G = __ldg(B.count);
    for (;;) {
        if (tid == 0) taken = next;
        __syncthreads();
        const int unit = taken;
        if (unit >= G * (U1 + U2)) return;
        if (tid == 0) next = atomicAdd(B.next, 1);
        const bool first = unit < G * U1;
        const int at = first ? unit : unit - G * U1, gr = first ? at / U1 : at % G, u = first ? at % U1 : at / G;
        const int4 grp = __ldg(B.group + gr);
        const int e = grp.x, p0 = grp.y, n = grp.z, nt = (n + GROUP - 1) / GROUP;
        // warps 2 c and 2 c + 1 take range c of the first product's 4 (the gate's rows and the up's), or ranges c and c + 4 of the second's 8 (the unit's two halves)
        const int KS = first ? KS1 : KS2, per = first ? (KS1 + 3) / 4 : (KS2 + 7) / 8, half = warp & 1, cell = first ? warp & 3 : warp;
        const int64_t rb = first ? (int64_t)e * 2 * U1 + u + half * U1 : (int64_t)(e * U2 + u) * WIDE + half;
        Fmt f = down;
        if (first) f = up;
        for (int turn = 0; turn < (first ? 1 : 2); turn++) {
            const int s0 = min(KS, ((warp >> 1) + 4 * turn) * per), steps = min(KS, s0 + per) - s0;
            const __nv_bfloat16* xr[TILES];
            auto wait = [&] {
                if (turn == 0 && !first) {
                    if (tid < n) {
                        const int j = __ldg(places + p0 + tid);
                        order[tid] = j;
                        weight[tid] = __ldg(A.w + j);
                    }
                    wait_for(B.ready + gr, U1);
                }
#pragma unroll
                for (int j = 0; j < TILES; j++) {
                    const int pr = p0 + (GROUP * j + g < n ? GROUP * j + g : 0);
                    xr[j] = (first ? A.x + (int64_t)(__ldg(places + pr) / A.k) * A.H : A.a + (int64_t)pr * A.I) + s0 * 16 + 2 * t;
                }
            };
            float c[TILES][4][4];
            if (nt == 1) row_tiles<1>(f, rb * KS + s0, steps, xr, lane, wait, c);
            else if (nt == 2) row_tiles<2>(f, rb * KS + s0, steps, xr, lane, wait, c);
            else row_tiles<3>(f, rb * KS + s0, steps, xr, lane, wait, c);
            auto each = [&](auto keep) {
#pragma unroll
                for (int j = 0; j < TILES; j++) {
                    if (j >= nt) break;
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        keep((float2*)&part[cell][16 * q + g][GROUP * j + 2 * t], c[j][q][0], c[j][q][1]);
                        keep((float2*)&part[cell][16 * q + 8 + g][GROUP * j + 2 * t], c[j][q][2], c[j][q][3]);
                    }
                }
            };
            auto put = [](float2* p, float a, float b) { *p = make_float2(a, b); };
            auto add = [](float2* p, float a, float b) {
                const float2 v = *p;
                *p = make_float2(v.x + a, v.y + b);
            };
            // (ranges c and c + 4 of the second product: the warp's own two turns, the same lane at the same places; ranges c and c + 2 of the first: two warps')
            if (!first && turn == 0) each(put);
            else if (!first) each(add);
            else {
                if (warp >= 4) each(put);
                __syncthreads();
                if (warp < 4) each(add);
            }
        }
        __syncthreads();
        if (first) {
            for (int i = tid; i < n * 64; i += WARPS * 32) {
                const int o = i & 63, pr = i >> 6;
                const float gate = (part[0][o][pr] + part[2][o][pr]) + 0.f, upv = (part[1][o][pr] + part[3][o][pr]) + 0.f;
                A.a[(int64_t)(p0 + pr) * A.I + u * 64 + o] = __float2bfloat16((A.act == 1 ? glib::silu(gate) : glib::gelu_tanh(gate)) * upv);
            }
            __syncthreads();
            if (tid == 0) glib::atom_inc_acq_rel(B.ready + gr);
            continue;
        }
        // (the slots' places are another order than the step products': [H / 128][P][128], a row block's together, so that what a unit adds up was written lately)
        constexpr int R = 64 * WIDE;
        for (int i = tid; i < n * R; i += WARPS * 32) {
            const int o = i % R, pr = i / R, h = o >> 6, q = o & 63;
            const float sum = ((part[h][q][pr] + part[WIDE + h][q][pr]) + part[2 * WIDE + h][q][pr]) + part[3 * WIDE + h][q][pr];
            A.slots[((int64_t)u * P + order[pr]) * R + o] = (sum + 0.f) * weight[pr];
        }
        __syncthreads();
        if (tid < n) {
            const int tok = order[tid] / A.k;
            whole[tid] = glib::atom_inc_acq_rel(B.seen + tok * U2 + u) + 1 == __ldg(B.need + tok) ? tok : -1;
        }
        __syncthreads();
        // (warp c adds the tokens of the group's pairs c, c + 8 and c + 16, where this was their last row)
        for (int j0 = warp; j0 < n; j0 += WARPS) {
            const int tok = whole[j0];
            if (tok < 0) continue;
            for (int h = 0; h < WIDE; h++) {
                const int o = 64 * h + 2 * lane;
                float v0 = 0.f, v1 = 0.f;
                for (int j = tok * A.k; j < (tok + 1) * A.k; j++) {
                    const int64_t ej = __ldg(A.ids + j);
                    if (ej < 0 || ej >= A.E) continue;
                    const float2 s = __ldcg((const float2*)(A.slots + ((int64_t)u * P + j) * R + o));
                    v0 += s.x;
                    v1 += s.y;
                }
                *(__nv_bfloat162*)(A.y + (int64_t)tok * A.H + u * R + o) = __floats2bfloat162_rn(v0, v1);
            }
        }
        __syncthreads();  // (whole is written again)
    }
}

}  // namespace xc

// The board of `many` from the plan fold_moe_route made: one block of 256 threads, its first warp for the groups.
extern "C" __global__ void __launch_bounds__(256) experts_board(const int64_t* ids, int T, int k, int E, int H, const int* plan, int* units, __nv_bfloat16* y) {
    waits_first();
    using namespace xc;
    const int tid = threadIdx.x, P = T * k, R = H / (64 * WIDE);
    const Board B(units, P, T);
    if (tid < 32) {
        const int hits = plan[0], *hit = plan + 1, *start = plan + 1 + E;
        int groups = 0;
        for (int h0 = 0; h0 < hits; h0 += 32) {
            const int h = h0 + tid, p0 = h < hits ? start[h] : 0, p1 = h < hits ? start[h + 1] : 0, e = h < hits ? hit[h] : 0;
            const uint32_t own = (p1 - p0 + MANY - 1) / MANY;
            uint32_t all;
            const int from = groups + (int)glib::scan(own, tid, all);
            for (int i = 0; i < (int)own; i++) B.group[from + i] = make_int4(e, p0 + i * MANY, min(MANY, p1 - p0 - i * MANY), 0);
            groups += (int)all;
        }
        if (tid == 0) *B.next = 0, *B.count = groups;
    }
    for (int i = tid; i < P; i += 256) B.ready[i] = 0;
    for (int i = tid; i < T * R; i += 256) B.seen[i] = 0;
    for (int tok = tid; tok < T; tok += 256) {
        int n = 0;
        for (int j = tok * k; j < (tok + 1) * k; j++) n += ids[j] >= 0 && ids[j] < E;
        B.need[tok] = n;
        // (a token routed to no expert is in no unit: its sum, zero, is written here)
        for (int o = 0; n == 0 && o < H; o += 2) *(uint32_t*)(y + (int64_t)tok * H + o) = 0u;
    }
}

// The plan of the pairs by expert (fold_moe_route's, bit for bit) and the board of the launch after it, whose groups have up to `group` pairs. One warp, which reads the ids once, all of them asked for together, and
// works in shared memory: `at` [E] int32 (moe_route_body's), the ids [T k] int64, the plan [2 + 2 E + T k] int32.
extern "C" __global__ void experts_plan(const int64_t* ids, int T, int k, int E, int H, int group, int* plan, int* units, __nv_bfloat16* y) {
    waits_first();
    using namespace xc;
    extern __shared__ int64_t room[];
    const int lane = threadIdx.x, P = T * k, R = H / 64;
    int64_t* id = room + (E + 1) / 2;
    int* mine = (int*)(id + P);
    for (int i = lane; i < P; i += 32 * 4) {
        int64_t v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) v[u] = i + u * 32 < P ? __ldg(ids + i + u * 32) : 0;
#pragma unroll
        for (int u = 0; u < 4; u++)
            if (i + u * 32 < P) id[i + u * 32] = v[u];
    }
    __syncwarp();
    glib::moe_route_body(id, P, E, mine);
    __syncwarp();
    const int hits = mine[0], *hit = mine + 1, *start = mine + 1 + E;
    // (what the plan's launch leaves alone is left alone: the places past the experts hit and the pairs routed)
    for (int i = lane; i < E; i += 32)
        if (i < hits) plan[1 + i] = hit[i];
    for (int i = lane; i <= hits; i += 32) plan[1 + E + i] = start[i];
    for (int i = lane; i < start[hits]; i += 32) plan[2 + 2 * E + i] = mine[2 + 2 * E + i];
    const Board B(units, P, T);
    int groups = 0;
    for (int h0 = 0; h0 < hits; h0 += 32) {
        const int h = h0 + lane, p0 = h < hits ? start[h] : 0, p1 = h < hits ? start[h + 1] : 0, e = h < hits ? hit[h] : 0;
        const uint32_t own = (p1 - p0 + group - 1) / group;
        uint32_t all;
        const int from = groups + (int)glib::scan(own, lane, all);
        for (int i = 0; i < (int)own; i++) B.group[from + i] = make_int4(e, p0 + i * group, min(group, p1 - p0 - i * group), 0);
        groups += (int)all;
    }
    if (lane == 0) plan[0] = hits, *B.next = 0, *B.count = groups;
    for (int i = lane; i < P; i += 32) B.ready[i] = 0;
    for (int i = lane; i < T * R + (T + GROUP - 1) / GROUP; i += 32) B.seen[i] = 0;  // (and `beside`'s counts, right after)
    for (int t0 = 0; t0 < T; t0 += 32) {
        const int tok = t0 + lane;
        int n = 0;
        for (int j = tok * k; tok < T && j < (tok + 1) * k; j++) n += id[j] >= 0 && id[j] < E;
        if (tok < T) B.need[tok] = n;
        // (a token routed to no expert is in no unit: its sum, zero, is written here)
        for (uint32_t none = __ballot_sync(0xffffffffu, tok < T && n == 0); none; none &= none - 1) {
            const int row = t0 + __ffs(none) - 1;
            for (int o = lane * 2; o < H; o += 64) *(uint32_t*)(y + (int64_t)row * H + o) = 0u;
        }
    }
}

// The four-bit block layout's: its two matrices' steps and scales. A processor holds two blocks of this launch at once. While one of them waits for its weights the other multiplies, but the more there
// are the fewer registers a thread has.
extern "C" __global__ void __launch_bounds__(256, 2)
    experts_core_int4(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k, int act, const int64_t* ids, const int* plan,
                      int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a, float* slots, __nv_bfloat16* y) {
    waits_first();
    const glib::Int4 none{};
    xc::core<glib::Int4, 2>(glib::Int4{up, up_scales}, glib::Int4{down, down_scales}, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y}, none, none, {});
}

// The shared expert's part of a launch that takes it (src/experts_core.rs `BesideArgs`, field for field): its matrices, then what `xc::Beside` names.
struct BesideArgs {
    const uint8_t *up, *up_scales, *down, *down_scales;
    const __nv_bfloat16* gate;
    __nv_bfloat16* a;
    float* g;
    __nv_bfloat16* y;
    int I, act;
    float limit, scale;
};

// experts_core_int4 with the layer's shared expert, its gate and its add as units of the same launch.
extern "C" __global__ void __launch_bounds__(256, 2)
    experts_both_int4(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k, int act, const int64_t* ids, const int* plan,
                      int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a, float* slots, __nv_bfloat16* y, BesideArgs b) {
    waits_first();
    xc::core<glib::Int4, 2, true>(glib::Int4{up, up_scales}, glib::Int4{down, down_scales}, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y}, glib::Int4{b.up, b.up_scales},
                                  glib::Int4{b.down, b.down_scales}, xc::Beside{b.I, b.act, b.limit, b.gate, b.scale, b.a, b.g, b.y});
}

// The same with four blocks a processor: on Hopper the faster for the steps of many users, where the units are many, and the slower for a few rows (src/experts_core.rs: ROWS_HOPPER).
extern "C" __global__ void __launch_bounds__(256, 4)
    experts_core4_int4(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k, int act, const int64_t* ids, const int* plan,
                       int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a, float* slots, __nv_bfloat16* y) {
    waits_first();
    const glib::Int4 none{};
    xc::core<glib::Int4, 2>(glib::Int4{up, up_scales}, glib::Int4{down, down_scales}, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y}, none, none, {});
}

extern "C" __global__ void __launch_bounds__(256, 2) experts_many_int4(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k,
                                                                      int act, const int64_t* ids, const int* plan, int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a,
                                                                      float* slots, __nv_bfloat16* y) {
    waits_first();
    xc::many<glib::Int4>(glib::Int4{up, up_scales}, glib::Int4{down, down_scales}, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y});
}
