// The experts of a round of replies in one launch on Hopper (sm_90a), by a wider tile than experts.cu's. Included by engine.cu after tile.cu, whose steps' decodes it takes, and after experts.cu, whose board and
// waits it uses; src/experts_tile.rs launches it after the same plan (experts_plan).
//
// The tile is that of humming-kernels (0.1.21, Apache License 2.0, https://github.com/vllm-project/humming: what src/humming/tune/sm90_policies.py picks for experts chosen by few rows, select_moe_a16).
// Taken from it: a unit of few pairs of one expert by 256 matrix rows by all of K, cut in stages of 128 columns; a few stages in flight in shared memory; the weights brought there by
// bulk copies whose arrival an mbarrier counts; the tensor cores' ordinary products of 16 by 8 by 16 on 256 threads; two blocks a processor.
// Ours, and different from it: the weights as our packs hold them (the four-, five- and six-bit block layouts and the lossless 12-bit one, decoded as every other product here decodes them); up to 16 pairs a unit, by
// one or two of the tensor cores' tiles of 8, so that an expert many rows choose is read half as often; the first product with a gate or without one, and the activation in the launch; the second product in the
// same launch, or none (a second matrix by rows, moe_rows.cu, whose product reads the neurons that are not zero alone); the tokens' weighted sums, by experts.cu's board, so that nothing is taken twice and no
// launch ends with its memory running empty; the pairs' rows copied by the threads, with a barrier of their own, since the second product's exist only once the first one's units are done; and the rows of a token
// added up in the order of its choices, so that a sum is the same in every run.
//
// A unit is a group of the plan (up to 16 pairs of one expert) by 256 rows of a matrix: 256 outputs of a first product without a gate, 128 of one with a gate (the gate's rows and the up's), 256 of the second. A
// stage holds four runs of 64 matrix rows by 128 columns, their codes and their scales, and the pairs' 128 values. A warp takes a run and one half of its columns. A matrix whose rows or columns are no whole number
// of units or stages leaves runs, or the last stage's second half, that nobody fetches or multiplies. While a block works on a unit it fetches the first stages of its next one, where there are units enough to
// hold one ahead: where there are not, a block that held a second one would keep it from a block with none.
//
// The lossless layout's stages have 64 columns, for its codes are three times as long, and in the scales' place the bounds of the stage's runs of exceptions. The exceptions themselves, which most steps have none of, are read
// from global memory where there are any.
//
// The tensor cores cut every sum toward zero as they add to it, so that one added up over a whole K falls short along itself, the more the longer K is. So a warp adds its sums to the unit's every ANEW stages, by
// additions that round to the nearest, and begins anew: no more than 16 of the tensor cores' additions follow one another. (The two halves of a stage do it at stages of their own, two apart: neither waits.)
//
// The bits are not the step products': a warp adds up its half of the stages, ANEW at a time, where they add ranges of K. They are a row's own all the same: how many rows share the pass, and a pair's place in its
// group, are in no sum. `--exact-replies` never takes this launch.

namespace xt {
using xc::Args;
using xc::Board;
constexpr int TILE = 8, GROUP = 16;         // pairs a tile of the tensor cores' product, and a group at the most
constexpr int RUNS = 4;                     // of 64 matrix rows, a unit
constexpr int BARRIERS = 512;               // the room before the stages: their barriers, a unit's number, and the pairs of the unit and of the next
constexpr int SUMS = RUNS * 64 * GROUP * 4; // a unit's

// A stage: COLS columns, STEPS steps of 16 of them a run; behind a run's codes its scales, in pieces of 128 bytes for two steps, or its steps' first exceptions, an int each and the one after. ANEW: the stages after which a
// warp begins its sums anew.
template <class Fmt> struct Stage {
    static constexpr bool LL = rowtile::LOSSLESS<Fmt>;
    static constexpr int COLS = LL ? 64 : 128, STEPS = COLS / 16, ANEW = 512 / COLS, PIECES = COLS / 8;
    static constexpr int STEP = rowtile::Step<Fmt>::BYTES, CODES = STEPS * STEP, SCALE = LL ? 4 : 64, SCALES = LL ? 64 : STEPS * SCALE, RUN = CODES + SCALES, BYTES = RUNS * RUN + GROUP * 2 * COLS;
    static constexpr int IN_FLIGHT = STEP == 512 ? 4 : 3, SCRATCH = LL ? 8 * 1024 : 0, SHARED = BARRIERS + IN_FLIGHT * BYTES + SUMS + SCRATCH;
};
// What a stage has beside its codes, in global memory.
template <class Fmt> __device__ __forceinline__ const uint8_t* beside(const Fmt& f) { return f.scales; }
__device__ __forceinline__ const uint8_t* beside(const rowtile::Lossless& f) { return (const uint8_t*)f.exc_base; }
template <int N> struct Num { static constexpr int value = N; };

struct Unit {
    int gr, u, e, p0, n;  // its group, the outputs' number, the group's expert, first pair in the plan's order and pairs
    bool first, none;     // a unit of the first product; past the last one
    int row;              // this thread's pair's place among the choices (tid / PIECES: the pair), -1: none
};

// The activation between the products, of a gate g and an up u, or of u alone (src/experts_tile.rs: `Activation`; steps.h has each by itself). lim: how far from zero the up goes, and the gate before its
// activation or, 4, after it; situ's two numbers are lim and num, the sharp SiLU's slope num.
__device__ __forceinline__ float activation(int act, float g, float u, float lim, float num) {
    if (act == 3) return __fmul_rn(fmaxf(u, 0.f), fmaxf(u, 0.f));
    if (act == 6) return moe_situ(g, u, lim, num);
    const float up = fminf(fmaxf(u, -lim), lim);
    if (act == 4) return fminf(glib::silu(g), lim) * up;
    const float gate = fminf(g, lim);
    if (act == 5) return gate / (1.f + expf(-num * gate)) * (up + 1.f);
    return (act == 1 ? glib::silu(gate) : glib::gelu_tanh(gate)) * up;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <class Fmt>
__device__ __forceinline__ void core(const Fmt& up, const Fmt& down, const Args& A, bool gated, bool second, float lim, float num) {
    using S = Stage<Fmt>;
    constexpr int NS = S::IN_FLIGHT, COLS = S::COLS, STEPS = S::STEPS, ANEW = S::ANEW, PIECES = S::PIECES;
    extern __shared__ __align__(128) uint8_t raw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, run = warp & 3, half = warp >> 2;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(raw), ring = base + BARRIERS, full = base, rows_in = base + 8 * NS;
    int* const ticket = (int*)(raw + 64);
    int(*order)[GROUP] = (int(*)[GROUP])(raw + 128);         // the pairs of the block's unit and of its next one, by turns: their places among the choices
    float(*weight)[GROUP] = (float(*)[GROUP])(raw + 256);    // and their weights
    float(*part)[64][GROUP] = (float(*)[64][GROUP])(raw + BARRIERS + NS * S::BYTES);
    // (R1, R2: the runs of 64 outputs of an expert's products; U1, U2: their units)
    const int P = A.T * A.k, R1 = A.I / 64, R2 = A.H / 64, OUTS = gated ? 2 : 4, U1 = (R1 + OUTS - 1) / OUTS, U2 = second ? (R2 + RUNS - 1) / RUNS : 0;
    const Board B(A.units, P, A.T);
    const int* const places = A.plan + 2 + 2 * A.E;
    if (tid == 0) {
        for (int i = 0; i < NS; i++) glib::mbar_init(full + 8 * i, 2 * RUNS), glib::mbar_init(rows_in + 8 * i, 256);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    [[maybe_unused]] uint32_t* const scratch = (uint32_t*)(raw + BARRIERS + NS * S::BYTES + SUMS) + 256 * warp;  // (`load_lossless`)
    if constexpr (S::LL) {
        ((uint4*)scratch)[2 * lane] = ((uint4*)scratch)[2 * lane + 1] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
    }
    const int G = __ldg(B.count), all = G * (U1 + U2);
    const bool ahead = all > 2 * (int)gridDim.x;

    // The block's next unit; with one held ahead, whose number was asked for a unit ago, and the one after it is asked for now. (A block that waits, in a second unit, holds second ones alone: the numbers it is
    // given grow. So the wait ends, as in experts.cu.)
    int asked = ahead && tid == 0 ? atomicAdd(B.next, 1) : 0, turn = 0;
    auto take = [&] {
        __syncthreads();
        if (tid == 0) {
            *ticket = ahead ? asked : atomicAdd(B.next, 1);
            if (ahead) asked = atomicAdd(B.next, 1);
        }
        __syncthreads();
        const int no = *ticket;
        Unit v{0, 0, 0, 0, 0, no < G * U1, no >= all, -1};
        turn ^= 1;
        if (!v.none) {
            const int at = v.first ? no : no - G * U1, per = v.first ? U1 : U2;
            v.gr = at / per, v.u = at - v.gr * per;
            const int4 q = __ldg(B.group + v.gr);
            v.e = q.x, v.p0 = q.y, v.n = q.z;
            if (tid / PIECES < v.n) v.row = __ldg(places + v.p0 + tid / PIECES);
            if (tid < v.n) {
                const int pair = __ldg(places + v.p0 + tid);
                order[turn][tid] = pair;
                weight[turn][tid] = __ldg(A.w + pair);
            }
        }
        return v;
    };
    // Run r of a unit among the runs of its matrix, all experts' end to end; -1: the unit has none there. (The first product's runs with a gate: the gate's two, then the up's.)
    auto run_of = [&](const Unit& v, int r) -> int64_t {
        if (!v.first) return RUNS * v.u + r < R2 ? (int64_t)v.e * R2 + RUNS * v.u + r : -1;
        const int o = OUTS * v.u + (gated ? r & 1 : r);
        return o < R1 ? (int64_t)v.e * (gated ? 2 : 1) * R1 + o + (gated ? (r >> 1) * R1 : 0) : -1;
    };
    // Stage s of a unit's weights into place j of the ring: one lane a warp asks for a run's codes or for its scales.
    auto weights = [&](const Unit& v, int s, int j) {
        if (lane != 0) return;
        const int r = warp >> 1, K = v.first ? A.H : A.I;
        const bool scales = warp & 1;
        const int64_t rb = run_of(v, r);
        const uint32_t bar = full + 8 * (j % NS);
        if (rb < 0) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
            return;
        }
        // (a run's steps of 16 columns, K / 16 of them, end to end; the last stage of 128 may have four and not eight. The bounds of four steps' exceptions are five, and a copy has four ints or eight)
        const uint32_t each = scales ? S::SCALE : S::STEP, bytes = min(STEPS, K / 16 - STEPS * s) * each + (S::LL && scales ? 16 : 0);
        const uint8_t* src = (scales ? (v.first ? beside(up) : beside(down)) : (v.first ? up.data : down.data)) + (rb * (K / 16) + STEPS * s) * each;
        glib::mbar_expect_tx(bar, bytes);
        glib::bulk_g2s(ring + (j % NS) * S::BYTES + r * S::RUN + (scales ? S::CODES : 0), src, bytes, bar);
    };
    // Stage s of the values a unit's pairs multiply: a token's row for the first product, the activation's for the second. (A pair's pieces of 8 values change places by its number, so that the eight rows a warp
    // reads at once lie in memory banks of their own.)
    auto rows = [&](const Unit& v, int s, int j) {
        const int m = tid / PIECES, c = tid % PIECES, col = s * COLS + c * 8;
        const bool has = m < v.n && col < (v.first ? A.H : A.I);
        const __nv_bfloat16* x = has ? (v.first ? A.x + (int64_t)(v.row / A.k) * A.H : A.a + (int64_t)(v.p0 + m) * A.I) + col : A.x;
        if (m < GROUP) glib::cp_async16(ring + (j % NS) * S::BYTES + RUNS * S::RUN + m * 2 * COLS + ((c ^ (m & 7)) << 4), x, has ? 16 : 0);
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(rows_in + 8 * (j % NS)) : "memory");
    };
    auto begin = [&](const Unit& v, int J) {
#pragma unroll 1
        for (int s = 0; s < NS; s++) {
            weights(v, s, J + s);
            if (v.first) rows(v, s, J + s);
        }
    };

    Unit cur = take(), nxt = cur;
    if (cur.none) return;
    int mine = turn;  // (the table of this unit's pairs)
    if (ahead) nxt = take();
    else nxt.none = true;
    begin(cur, 0);
    for (int J = 0;;) {  // (the stages of the units before)
        const int K = cur.first ? A.H : A.I, n = (K + COLS - 1) / COLS;
        if (!cur.first) {
            xc::wait_for(B.ready + cur.gr, U1);
#pragma unroll 1
            for (int s = 0; s < NS; s++) rows(cur, s, J + s);
        }
        const bool live = run_of(cur, run) >= 0;
        Fmt f = down;
        if (cur.first) f = up;
        // the unit's stages by NT tiles of 8 pairs, and the two halves of K added
        auto stages = [&](auto tiles) {
            constexpr int NT = decltype(tiles)::value;
            float c[NT][4][4];
            auto zero = [&] {
#pragma unroll
                for (int i = 0; i < NT * 16; i++) c[i >> 4][(i >> 2) & 3][i & 3] = 0.f;
            };
            // (the warp's sums into the unit's, as the first of them there or added to those that are)
            auto put = [&](bool add) {
#pragma unroll
                for (int m = 0; m < NT; m++)
#pragma unroll
                    for (int q = 0; q < 4; q++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            float2* const p = (float2*)&part[run][16 * q + 8 * h + g][TILE * m + 2 * t];
                            const float2 v = add ? *p : make_float2(0.f, 0.f);
                            *p = make_float2(v.x + c[m][q][2 * h], v.y + c[m][q][2 * h + 1]);
                        }
            };
            zero();
            for (int s = 0; s < n; s++) {
                const int j = J + s;
                const uint8_t *slot = raw + BARRIERS + (j % NS) * S::BYTES, *codes = slot + run * S::RUN, *scales = codes + S::CODES;
                glib::mbar_wait(full + 8 * (j % NS), (j / NS) & 1);
                glib::mbar_wait(rows_in + 8 * (j % NS), (j / NS) & 1);
                if (live && s * COLS + half * (COLS / 2) < K) {
#pragma unroll
                    for (int i = 0; i < STEPS / 2; i++) {
                        const int at = STEPS / 2 * half + i;
                        typename Fmt::St st;
                        if constexpr (S::LL) {
                            const int* const bound = (const int*)scales + at;
                            rowtile::load_lossless(st, f, codes + at * S::STEP, bound[0], bound[1], nullptr, -1, lane, scratch);
                        } else {
                            rowtile::load_codes(st, codes + at * S::STEP, lane);
                            const uint4 z = ((const uint4*)(scales + (at >> 1) * 128))[lane >> 2];
                            st.sc[0] = z.x, st.sc[1] = z.y, st.sc[2] = z.z, st.sc[3] = z.w;
                        }
                        uint32_t b[NT][2];
#pragma unroll
                        for (int m = 0; m < NT; m++) {
                            const uint8_t* const x = slot + RUNS * S::RUN + (TILE * m + g) * 2 * COLS + 4 * t;
                            b[m][0] = *(const uint32_t*)(x + (((2 * at) ^ g) << 4)), b[m][1] = *(const uint32_t*)(x + (((2 * at + 1) ^ g) << 4));
                        }
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t R[4];
                            rowtile::weights(f, st, q, R);
                            const uint32_t a[4] = {R[0], R[2], R[1], R[3]};
#pragma unroll
                            for (int m = 0; m < NT; m++) glib::mma16816(c[m][q], a, b[m][0], b[m][1]);
                        }
                    }
                }
                // (the second halves of 128 columns at the 2nd stage, the 6th and so on, the first halves at the 4th, the 8th: a wait lies between any two)
                if (s + 1 < n && s % ANEW == (half ? ANEW / 2 : ANEW) - 1) put(s >= ANEW / 2), zero();
                __syncthreads();
                // (this stage's place is free: the unit's stage after those in flight, or the next unit's)
                const int in = s + NS;
                if (in < n) {
                    weights(cur, in, j + NS);
                    rows(cur, in, j + NS);
                } else if (!nxt.none) {
                    weights(nxt, in - n, j + NS);
                    if (nxt.first) rows(nxt, in - n, j + NS);
                }
            }
            if (half) put(n > ANEW / 2);
            __syncthreads();
            if (!half) put(true);
        };
        if (cur.n > TILE) stages(Num<2>{});
        else stages(Num<1>{});
        __syncthreads();
        if (cur.first) {
            const int wide = 64 * OUTS, from = cur.u * wide;
            for (int i = tid; i < cur.n * wide; i += 256) {
                const int o = i & (wide - 1), pr = i / wide, r = o >> 6;
                if (from + o >= A.I) continue;
                const float a = part[r][o & 63][pr], b = gated ? part[2 + r][o & 63][pr] : a;
                A.a[(int64_t)(cur.p0 + pr) * A.I + from + o] = __float2bfloat16(activation(A.act, a, b, lim, num));
            }
            __syncthreads();
            if (tid == 0) glib::atom_inc_acq_rel(B.ready + cur.gr);
        } else {
            for (int i = tid; i < cur.n * 256; i += 256) {
                const int o = i & 255, pr = i >> 8;
                if (cur.u * 256 + o < A.H) A.slots[(int64_t)order[mine][pr] * A.H + cur.u * 256 + o] = part[o >> 6][o & 63][pr] * weight[mine][pr];
            }
            __syncthreads();
            // (warp m the group's pairs m and m + 8: a token whose last rows these were is added up by it, its choices in their order)
            for (int m = warp; m < cur.n; m += 8) {
                const int tok = order[mine][m] / A.k;
                int done = lane == 0 ? glib::atom_inc_acq_rel(B.seen + tok * R2 + cur.u) + 1 == __ldg(B.need + tok) : 0;
                done = __shfl_sync(0xffffffffu, done, 0);
                if (!done) continue;
                const int64_t e = lane < A.k ? __ldg(A.ids + tok * A.k + lane) : -1;
                const uint32_t held = __ballot_sync(0xffffffffu, e >= 0 && e < A.E);
                for (int h = 0; h < RUNS && cur.u * RUNS + h < R2; h++) {
                    const int o = cur.u * 256 + 64 * h + 2 * lane;
                    float v0 = 0.f, v1 = 0.f;
                    for (int i0 = 0; i0 < A.k; i0 += 8) {
                        float2 v[8];
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            v[i] = make_float2(0.f, 0.f);
                            if (i0 + i < A.k && (held >> (i0 + i) & 1u)) v[i] = __ldcg((const float2*)(A.slots + (int64_t)(tok * A.k + i0 + i) * A.H + o));
                        }
#pragma unroll
                        for (int i = 0; i < 8; i++) v0 += v[i].x, v1 += v[i].y;
                    }
                    *(__nv_bfloat162*)(A.y + (int64_t)tok * A.H + o) = __floats2bfloat162_rn(v0, v1);
                }
            }
        }
        J += n;
        if (ahead) {
            cur = nxt, mine = turn;
            if (cur.none) return;
            nxt = take();
        } else {
            cur = take(), mine = turn;
            if (cur.none) return;
            begin(cur, J);
        }
    }
}
#endif
}  // namespace xt

// E experts whose first matrices are [(gated ? 2 : 1) I, H] and second [H, I] (second 0: none here, down is null); the rest as experts.cu's `Args`. A development build's bench and the engine hold SHARED_ to
// src/experts_tile.rs `SHARED`.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define TILE_BODY(FMT, SHARED_) \
    static_assert(xt::Stage<glib::FMT>::SHARED == SHARED_, "src/experts_tile.rs: SHARED"); \
    const glib::FMT* const kind = nullptr; \
    xt::core<glib::FMT>(rowtile::of(kind, up, up_scales, 0), rowtile::of(kind, down, down_scales, 0), xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y}, gated != 0, second != 0, lim, num);
#else
#define TILE_BODY(FMT, SHARED_)
#endif
#define EXPERTS_TILE(NAME, FMT, SHARED_) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k, int gated, int second, int act, float lim, float num, const int64_t* ids, const int* plan, int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a, float* slots, __nv_bfloat16* y) { waits_first(); \
        TILE_BODY(FMT, SHARED_) \
    }
EXPERTS_TILE(experts_tile_int4, Int4, 107008)
EXPERTS_TILE(experts_tile_int5, Int5, 96768)
EXPERTS_TILE(experts_tile_int6, Int6, 109056)
#undef EXPERTS_TILE
#undef TILE_BODY
// The lossless layout's: beside each matrix's codes its exceptions, their bounds and its high bytes' base.
extern "C" __global__ void __launch_bounds__(256, 2) experts_tile_lossless(const uint8_t* up, const uint32_t* up_exc, const int* up_bounds, unsigned up_hb4, const uint8_t* down, const uint32_t* down_exc, const int* down_bounds, unsigned down_hb4, int E, int H, int I, int T, int k, int gated, int second, int act, float lim, float num, const int64_t* ids, const int* plan, int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a, float* slots, __nv_bfloat16* y) {
    waits_first();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static_assert(xt::Stage<rowtile::Lossless>::SHARED == 105728, "src/experts_tile.rs: SHARED");
    xt::core<rowtile::Lossless>(rowtile::Lossless{up, up_exc, up_bounds, up_hb4}, rowtile::Lossless{down, down_exc, down_bounds, down_hb4}, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y}, gated != 0, second != 0, lim, num);
#endif
}
