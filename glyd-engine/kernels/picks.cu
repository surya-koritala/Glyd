// The attention of a row over the tokens an indexer picked for it, every family's whose indexer gives a row a list (src/kern/picks.rs).
//
// attn_picks: row t of q [n, qs] (query head h at h * 256) over the tokens sel[t][0 .. cnt[t]) of the cache kc, vc [positions, nk, 256] (a position's row through the row's table,
// ml_row_tab and ml_place), G = nq / nk query heads to a key-value head, G up to 16. The arithmetic is qx_attn_sel's (kernels/qwen4x.cu: fp32 scores and sums, exp2 of the scores
// times sl2, the probabilities rounded to bf16 for the values, out = bf16(bf16(attention) sigmoid(gate)), the gate at gate[t gs + h 512 + 256 ..]), its terms added in another order, on the tensor cores.
//
// A block of 4 warps takes a (row, key-value head) and 64 of its picks a round. Each warp scores 16 of them (keys x queries: the picks are the instruction's 16 rows, the query heads its columns, 8 a tile, two
// tiles, heads past G zero); the block normalizes the 64 of a head together; then each warp sums 64 channels of the values over all 64 (values x probabilities: 16 channels a tile, 4 tiles). So a head's sums need
// no merging between the warps. The keys and values go from the cache straight into registers by 16-byte loads, all of a round's before its products begin: a round waits for the cache once for each and not once
// a step. The channels of the first product are taken in another order (a dot product's terms add in any): in step k of 16 lane t4 of a row holds channels 64 t4 + 4 k .. + 3. The queries wait in shared
// memory, a head's 64 groups of 4 channels, a group's place XOR-ed by its head and lane so that a step's loads spread over the banks. A row's values do not depend on the rows beside it, nor on a table.
//
// With `part` a block has the z-th of S parts of the row's picks, and leaves its unnormalized outputs, their maximum and their sum at part [(t nq + h) room + z][258] for attn_merge (kernels/attn.cu), or
// for attn_step_merge (kernels/step_attn.cu), where rows before the position `from_pos` (pos: each row's) read every key and are left to attn_step_t.
//
// Grid n nk S blocks of 4 warps. Dynamic shared memory G 512 bytes. A row of no picks (a graph's padding row) gives zeros. NT: the tiles of 8 query heads, two, or one where G is no more; the heads past G
// are zeros, so the sums are the same bits.
template <int NT>
__device__ __forceinline__ void attn_picks_t(const bf16* __restrict__ q, int qs, const bf16* __restrict__ gate, int gs, const bf16* __restrict__ kc, const bf16* __restrict__ vc, const int* tab, long long ts,
                                           const int* __restrict__ sel, const int* __restrict__ cnt, int tmax, bf16* __restrict__ out, int os, int n, int nq, int nk, float sl2, float* __restrict__ part, int S, int room, const int* __restrict__ pos, int from_pos) {
    extern __shared__ uint2 picks_sm[];
    __shared__ float sc[16][64], mxs[16], ls[16], cs[16];  // a round's scores in log2 units; at the end each head's maximum and sum; what a round's new maximum leaves of the sums before it
    __shared__ bf16 P[16][64];                             // a round's probabilities, zeros for the heads past G
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, G = nq / nk;
    const int unit = blockIdx.x, z = unit % S, t = unit / S / nk, kvh = unit / S % nk;
    if (t >= n || (pos && pos[t] < from_pos)) return;
    tab = ml_row_tab(tab, ts, t);
    for (int e = threadIdx.x; e < G * 64; e += 128) {
        const int r = e >> 6, c = e & 63, tq = c >> 4, kq = c & 15;
        picks_sm[r * 64 + tq * 16 + (kq ^ (4 * (r & 3) + tq))] = *reinterpret_cast<const uint2*>(q + (size_t)t * qs + (kvh * G + r) * 256 + c * 4);
    }
    if (G < 16)
        for (int e = G * 64 + threadIdx.x; e < 16 * 64; e += 128) P[e >> 6][e & 63] = 0;
    // (the part's picks: whole rounds of 64)
    const int span = ((cnt[t] + S - 1) / S + 63) / 64 * 64, from = min(cnt[t], z * span), total = min(cnt[t], from + span);
    const int* tok = sel + (size_t)t * tmax;
    // (past the last pick: the last one again, its probability 0)
    auto row = [&](const bf16* c, int i) { return c + (ml_place(tab, tok[min(i, total - 1)]) * nk + kvh) * 256; };
    // o[T][j]: channels 64 warp + 8 g + 2 j and + 1 of heads 8 T + 2 t4 and + 1; m, l: the maximum of heads 4 warp .. + 3 and the lane's part of their sum
    float o[NT][4][4], m[4], l[4];
#pragma unroll
    for (int T = 0; T < NT; T++)
#pragma unroll
        for (int j = 0; j < 4; j++) o[T][j][0] = o[T][j][1] = o[T][j][2] = o[T][j][3] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) m[i] = -INFINITY, l[i] = 0.f;
    for (int r0 = from; r0 < total; r0 += 64) {
        const int k0 = r0 + 16 * warp;
        {
            uint4 xa[8], xb[8];
            const bf16 *Ka = row(kc, k0 + g) + 64 * t4, *Kb = row(kc, k0 + g + 8) + 64 * t4;
#pragma unroll
            for (int c = 0; c < 8; c++) xa[c] = *reinterpret_cast<const uint4*>(Ka + 8 * c), xb[c] = *reinterpret_cast<const uint4*>(Kb + 8 * c);
            float s[NT][4];
#pragma unroll
            for (int T = 0; T < NT; T++) s[T][0] = s[T][1] = s[T][2] = s[T][3] = 0.f;
            __syncthreads();  // (the queries are there, and the last round's probabilities have been read)
#pragma unroll
            for (int c = 0; c < 8; c++)
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    const uint32_t a[4] = {h2 ? xa[c].z : xa[c].x, h2 ? xb[c].z : xb[c].x, h2 ? xa[c].w : xa[c].y, h2 ? xb[c].w : xb[c].y};
#pragma unroll
                    for (int T = 0; T < NT; T++) {
                        const int h = 8 * T + g;
                        const uint2 u = h < G ? picks_sm[h * 64 + t4 * 16 + ((2 * c + h2) ^ (4 * (h & 3) + t4))] : make_uint2(0, 0);
                        mma16816(s[T], a, u.x, u.y);
                    }
                }
#pragma unroll
            for (int T = 0; T < NT; T++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int h = 8 * T + 2 * t4 + r;
                    sc[h][16 * warp + g] = k0 + g < total ? s[T][r] * sl2 : -INFINITY;
                    sc[h][16 * warp + g + 8] = k0 + g + 8 < total ? s[T][2 + r] * sl2 : -INFINITY;
                }
        }
        // the values' loads go out before the block waits
        uint4 y[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int i = 0; i < 4; i++) y[k][i] = *reinterpret_cast<const uint4*>(row(vc, r0 + 16 * k + 2 * t4 + (i & 1) + 8 * (i >> 1)) + 64 * warp + 8 * g);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int h = 4 * warp + i;
            if (h >= G) continue;
            const float v0 = sc[h][lane], v1 = sc[h][lane + 32];
            float mx = fmaxf(v0, v1);
#pragma unroll
            for (int d = 1; d < 32; d *= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
            const float mn = fmaxf(m[i], mx), p0 = exp2f(v0 - mn), p1 = exp2f(v1 - mn), corr = exp2f(m[i] - mn);
            m[i] = mn;
            l[i] = l[i] * corr + (p0 + p1);
            P[h][lane] = f2b(p0);
            P[h][lane + 32] = f2b(p1);
            if (lane == 0) cs[h] = corr;
        }
        __syncthreads();
#pragma unroll
        for (int T = 0; T < NT; T++) {
            const float c0 = 8 * T + 2 * t4 < G ? cs[8 * T + 2 * t4] : 0.f, c1 = 8 * T + 2 * t4 + 1 < G ? cs[8 * T + 2 * t4 + 1] : 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) o[T][j][0] *= c0, o[T][j][1] *= c1, o[T][j][2] *= c0, o[T][j][3] *= c1;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t w[4][4] = {{y[k][0].x, y[k][0].y, y[k][0].z, y[k][0].w}, {y[k][1].x, y[k][1].y, y[k][1].z, y[k][1].w}, {y[k][2].x, y[k][2].y, y[k][2].z, y[k][2].w}, {y[k][3].x, y[k][3].y, y[k][3].z, y[k][3].w}};
            uint32_t p[NT][2];
#pragma unroll
            for (int T = 0; T < NT; T++)
#pragma unroll
                for (int i = 0; i < 2; i++) p[T][i] = *reinterpret_cast<const uint32_t*>(&P[8 * T + g][16 * k + 2 * t4 + 8 * i]);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const uint32_t a[4] = {__byte_perm(w[0][e], w[1][e], 0x5410u), __byte_perm(w[0][e], w[1][e], 0x7632u), __byte_perm(w[2][e], w[3][e], 0x5410u), __byte_perm(w[2][e], w[3][e], 0x7632u)};
#pragma unroll
                for (int T = 0; T < NT; T++) mma16816(o[T][e], a, p[T][0], p[T][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float sum = l[i];
#pragma unroll
        for (int d = 1; d < 32; d *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if (lane == 0) ls[4 * warp + i] = sum, mxs[4 * warp + i] = m[i];
    }
    __syncthreads();
#pragma unroll
    for (int T = 0; T < NT; T++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int hq = 8 * T + 2 * t4 + r;
            if (hq >= G) continue;
            if (part) {
                float* pp = part + ((size_t)(t * nq + kvh * G + hq) * room + z) * 258;
#pragma unroll
                for (int j = 0; j < 4; j++) *reinterpret_cast<float2*>(pp + 64 * warp + 8 * g + 2 * j) = make_float2(o[T][j][r], o[T][j][2 + r]);
                if (warp == 0 && g == 0) *reinterpret_cast<float2*>(pp + 256) = make_float2(mxs[hq], ls[hq]);
                continue;
            }
            const float sum = ls[hq];
            const bf16* gr = gate + (size_t)t * gs + (kvh * G + hq) * 512 + 256 + 64 * warp + 8 * g;
            bf16* to = out + (size_t)t * os + (kvh * G + hq) * 256 + 64 * warp + 8 * g;
            auto one = [&](float x, uint32_t gb) { return (sum > 0.f ? b2f(f2b(x / sum)) : 0.f) / (1.f + expf(-__uint_as_float(gb))); };
            const uint4 gv = *reinterpret_cast<const uint4*>(gr);
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            uint32_t ow[4];
#pragma unroll
            for (int j = 0; j < 4; j++) ow[j] = pack_bf16(one(o[T][j][r], gw[j] << 16), one(o[T][j][2 + r], gw[j] & 0xffff0000u));
            *reinterpret_cast<uint4*>(to) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
}

#define ATTN_PICKS(NAME, NT) \
    extern "C" __global__ void __launch_bounds__(128) NAME(const bf16* __restrict__ q, int qs, const bf16* __restrict__ gate, int gs, const bf16* __restrict__ kc, const bf16* __restrict__ vc, const int* tab, \
                                                           long long ts, const int* __restrict__ sel, const int* __restrict__ cnt, int tmax, bf16* __restrict__ out, int os, int n, int nq, int nk, float sl2, \
                                                           float* __restrict__ part, int S, int room, const int* __restrict__ pos, int from_pos) { waits_first(); \
        attn_picks_t<NT>(q, qs, gate, gs, kc, vc, tab, ts, sel, cnt, tmax, out, os, n, nq, nk, sl2, part, S, room, pos, from_pos); \
    }
ATTN_PICKS(attn_picks, 2)
ATTN_PICKS(attn_picks_8, 1)
