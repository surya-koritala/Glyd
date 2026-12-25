// The experts of a round of many users in one launch on Hopper (sm_90a), by a wider tile than experts.cu's. Included by engine.cu after experts.cu, whose board, waits and activations it uses; src/experts_core.rs
// launches it (`Form::Tile`) after the same plan (experts_plan).
//
// The tile is that of humming-kernels (0.1.21, Apache License 2.0, https://github.com/vllm-project/humming: what src/humming/tune/sm90_policies.py picks for experts chosen by few rows, select_moe_a16).
// Taken from it: a unit of 8 pairs of one expert by 256 outputs by all of K, cut in stages of 128 columns; four stages in flight in shared memory; the weights brought there by
// bulk copies whose arrival an mbarrier counts; the tensor cores' ordinary products of 16 by 8 by 16 on 256 threads; two blocks a processor.
// Ours, and different from it: the weights as our packs hold them (the four-bit block layout, decoded as every other product here decodes it); both products of an expert, the activation between them and the
// tokens' weighted sums in the one launch, by experts.cu's board, so that nothing is taken twice and no launch ends with its memory running empty; the pairs' rows copied by the threads, with a barrier of
// their own, since the second product's exist only once the first one's units are done; and the rows of a token added up in the order of its choices, so that a sum is the same in every run.
//
// A unit is a group of the plan (up to 8 pairs of one expert) by 128 outputs of the first product (the gate's 128 rows and the up's) or by 256 of the second. A stage holds four runs of 64 matrix rows by 128
// columns, their codes and their scales, and the pairs' 128 values. A warp takes a run and one half of its columns. While a block works on a unit it fetches the first stages of its next one.
//
// The bits are not the step products': a warp adds up its half of every stage and the two halves are added at the end, where they add ranges of K. They are a row's own all the same: how many rows share the pass,
// and a pair's place in its group, are in no sum. `--exact-replies` never takes this launch.

namespace xt {
using xc::Args;
using xc::Board;
using xc::GROUP;
constexpr int STAGES = 4;                             // in flight
constexpr int RUNS = 4;                               // of 64 matrix rows, a unit
constexpr int CODES = 4096, SCALES = 512;             // a run's bytes a stage: 8 steps of 16 columns, their scales in pieces of 128
constexpr int RUN = CODES + SCALES;
constexpr int SLOT = RUNS * RUN + GROUP * 256;        // a stage: the runs, then the pairs' values
constexpr int BARRIERS = 1024;                        // the barriers' room before the stages
constexpr int SUMS = 2 * RUNS * 64 * GROUP * 4;       // each half's sums
constexpr int A_PAIR = 4 + 4 + 2 + 2;                 // the call's tables: a group, a weight, a place and whether it has an expert a pair (src/experts_core.rs: tile_shared)

struct Unit {
    int gr, u, e, p0, n;  // its group, the outputs' number, the group's expert, first pair in the plan's order and pairs
    bool first, none;     // a unit of the first product; past the last one
};

__device__ __forceinline__ void core(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, const Args& A) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(128) uint8_t raw[];
    __shared__ int ticket;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, run = warp & 3, half = warp >> 2;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(raw), ring = base + BARRIERS, full = base, rows_in = base + 8 * STAGES;
    const int P = A.T * A.k, U1 = A.I / 128, R2 = A.H / 64, U2 = A.H / 256;
    const Board B(A.units, P, A.T);
    float(*part)[RUNS][64][GROUP] = (float(*)[RUNS][64][GROUP])(raw + BARRIERS + STAGES * SLOT);
    // (the call's tables, small enough that two blocks with the pairs of 128 rows fit a processor. A group is one word: its expert, its first place in 12 bits, its pairs in 4)
    uint32_t* group = (uint32_t*)((uint8_t*)part + SUMS);
    float* weight = (float*)(group + P);
    uint16_t *order = (uint16_t*)(weight + P), *held = order + P;  // the pair at a place of the plan's order; whether a pair has an expert
    if (tid == 0) {
        for (int i = 0; i < STAGES; i++) {
            glib::mbar_init(full + 8 * i, 2 * RUNS);
            glib::mbar_init(rows_in + 8 * i, 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    const int G = __ldg(B.count), all = G * (U1 + U2);
    for (int i = tid; i < P; i += 256) {
        const int4 gi = __ldg(B.group + i);
        const int oi = __ldg(A.plan + 2 + 2 * A.E + i);
        const int64_t ei = __ldg(A.ids + i);
        weight[i] = __ldg(A.w + i);
        group[i] = (uint32_t)gi.x << 16 | (uint32_t)(gi.y & 0xfff) << 4 | (uint32_t)(gi.z & 0xf), order[i] = (uint16_t)oi, held[i] = ei >= 0 && ei < A.E;
    }

    // The block's next unit, whose number was asked for a unit ago; the one after it is asked for now. (A block that waits, in a second unit, holds second ones alone: the numbers it is given grow. So the wait ends,
    // as in experts.cu.)
    int asked = tid == 0 ? atomicAdd(B.next, 1) : 0;
    auto take = [&] {
        __syncthreads();
        if (tid == 0) {
            ticket = asked;
            asked = atomicAdd(B.next, 1);
        }
        __syncthreads();
        const int no = ticket;
        Unit v{0, 0, 0, 0, 0, no < G * U1, no >= all};
        if (!v.none) {
            const int at = v.first ? no : no - G * U1, per = v.first ? U1 : U2;
            v.gr = at / per, v.u = at - v.gr * per;
            const uint32_t q = group[v.gr];
            v.e = (int)(q >> 16), v.p0 = (int)(q >> 4 & 0xfff), v.n = (int)(q & 0xf);
        }
        return v;
    };
    // Stage s of a unit's weights into place j of the ring: one lane a warp asks for a run's codes or for its scales.
    auto weights = [&](const Unit& v, int s, int j) {
        if (lane != 0) return;
        const int r = warp >> 1, pieces = (v.first ? A.H : A.I) / 128;
        const bool scales = warp & 1;
        // (the first product's runs: the gate's two, then the up's)
        const int64_t rb = v.first ? (int64_t)v.e * 4 * U1 + 2 * v.u + (r & 1) + (r >> 1) * 2 * U1 : (int64_t)v.e * R2 + RUNS * v.u + r;
        const uint8_t* src = scales ? (v.first ? up_scales : down_scales) + (rb * pieces + s) * SCALES : (v.first ? up : down) + (rb * pieces + s) * CODES;
        const uint32_t bar = full + 8 * (j % STAGES), bytes = scales ? SCALES : CODES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
        glib::bulk_g2s(ring + (j % STAGES) * SLOT + r * RUN + (scales ? CODES : 0), src, bytes, bar);
    };
    // Stage s of the values a unit's pairs multiply: a token's row for the first product, the activation's for the second.
    auto rows = [&](const Unit& v, int s, int j) {
        if (tid >= 128) return;
        const int m = tid >> 4, c = tid & 15;
        const bool has = m < v.n;
        const __nv_bfloat16* x = has ? (v.first ? A.x + (int64_t)(order[v.p0 + m] / A.k) * A.H : A.a + (int64_t)(v.p0 + m) * A.I) + s * 128 + c * 8 : A.x;
        glib::cp_async16(ring + (j % STAGES) * SLOT + RUNS * RUN + tid * 16, x, has ? 16 : 0);
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(rows_in + 8 * (j % STAGES)) : "memory");
    };

    Unit cur = take(), nxt = take();
    if (cur.none) return;
    for (int s = 0; s < STAGES; s++) {
        weights(cur, s, s);
        if (cur.first) rows(cur, s, s);
    }
    for (int J = 0;;) {  // (the stages of the units before)
        const int n = (cur.first ? A.H : A.I) / 128;
        if (!cur.first) {
            xc::wait_for(B.ready + cur.gr, U1);
            for (int s = 0; s < STAGES; s++) rows(cur, s, J + s);
        }
        float c[4][4];
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[q][i] = 0.f;
        for (int s = 0; s < n; s++) {
            const int j = J + s;
            const uint8_t *slot = raw + BARRIERS + (j % STAGES) * SLOT, *codes = slot + run * RUN, *scales = codes + CODES;
            const uint32_t* xr = (const uint32_t*)(slot + RUNS * RUN + g * 256 + 4 * t);
            glib::mbar_wait(full + 8 * (j % STAGES), (j / STAGES) & 1);
            glib::mbar_wait(rows_in + 8 * (j % STAGES), (j / STAGES) & 1);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int at = 4 * half + i;
                const uint2 *l = (const uint2*)(codes + at * 512) + lane, a = l[0], b = l[32];
                const uint4 z = ((const uint4*)(scales + (at >> 1) * 128))[lane >> 2];
                glib::Int4::St st;
                st.lo[0] = a.x, st.lo[1] = a.y, st.lo[2] = b.x, st.lo[3] = b.y;
                st.sc[0] = z.x, st.sc[1] = z.y, st.sc[2] = z.z, st.sc[3] = z.w;
                uint32_t R[16];
                glib::Int4{nullptr, nullptr}.decode(st, lane, nullptr, nullptr, R);
                xc::multiply(R, xr[at * 8], xr[at * 8 + 4], c);
            }
            __syncthreads();
            // (this stage's place is free: the unit's stage after those in flight, or the next unit's)
            const int in = s + STAGES;
            if (in < n) {
                weights(cur, in, j + STAGES);
                rows(cur, in, j + STAGES);
            } else if (!nxt.none) {
                weights(nxt, in - n, j + STAGES);
                if (nxt.first) rows(nxt, in - n, j + STAGES);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            *(float2*)&part[half][run][16 * q + g][2 * t] = make_float2(c[q][0], c[q][1]);
            *(float2*)&part[half][run][16 * q + 8 + g][2 * t] = make_float2(c[q][2], c[q][3]);
        }
        __syncthreads();
        auto sum = [&](int r, int o, int pr) { return part[0][r][o][pr] + part[1][r][o][pr]; };
        if (cur.first) {
            for (int i = tid; i < cur.n * 128; i += 256) {
                const int o = i & 127, pr = i >> 7, r = o >> 6;
                const float gate = sum(r, o & 63, pr), upv = sum(2 + r, o & 63, pr);
                A.a[(int64_t)(cur.p0 + pr) * A.I + cur.u * 128 + o] = __float2bfloat16((A.act == 1 ? glib::silu(gate) : glib::gelu_tanh(gate)) * upv);
            }
            __syncthreads();
            if (tid == 0) glib::atom_inc_acq_rel(B.ready + cur.gr);
        } else {
            for (int i = tid; i < cur.n * 256; i += 256) {
                const int o = i & 255, pr = i >> 8, pair = order[cur.p0 + pr];
                A.slots[(int64_t)pair * A.H + cur.u * 256 + o] = sum(o >> 6, o & 63, pr) * weight[pair];
            }
            __syncthreads();
            // (warp m the group's pair m: a token whose last rows these were is added up by it, its choices in their order)
            int done = -1;
            if (warp < cur.n) {
                const int tok = order[cur.p0 + warp] / A.k;
                if (lane == 0) done = glib::atom_inc_acq_rel(B.seen + tok * R2 + cur.u) + 1 == __ldg(B.need + tok) ? tok : -1;
                done = __shfl_sync(0xffffffffu, done, 0);
            }
            for (int h = 0; done >= 0 && h < 4; h++) {
                const int o = cur.u * 256 + 64 * h + 2 * lane;
                float2 v[GROUP];
#pragma unroll
                for (int i = 0; i < GROUP; i++) {
                    v[i] = make_float2(0.f, 0.f);
                    if (i < A.k && held[done * A.k + i]) v[i] = __ldcg((const float2*)(A.slots + (int64_t)(done * A.k + i) * A.H + o));
                }
                float v0 = 0.f, v1 = 0.f;
#pragma unroll
                for (int i = 0; i < GROUP; i++) v0 += v[i].x, v1 += v[i].y;
                *(__nv_bfloat162*)(A.y + (int64_t)done * A.H + o) = __floats2bfloat162_rn(v0, v1);
            }
        }
        J += n;
        cur = nxt;
        if (cur.none) return;
        nxt = take();
    }
#endif
}
}  // namespace xt

extern "C" __global__ void __launch_bounds__(256, 2) experts_tile_int4(const uint8_t* up, const uint8_t* up_scales, const uint8_t* down, const uint8_t* down_scales, int E, int H, int I, int T, int k,
                                                                      int act, const int64_t* ids, const int* plan, int* units, const __nv_bfloat16* x, const float* w, __nv_bfloat16* a,
                                                                      float* slots, __nv_bfloat16* y) {
    xt::core(up, up_scales, down, down_scales, xc::Args{E, H, I, T, k, act, ids, plan, units, x, w, a, slots, y});
}
