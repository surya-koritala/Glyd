// The attention's preparation for many rows: attn.cu's `attn_prep` (the queries' and keys' norm, the rotary, the cache write, and all else it does; its arguments and its helpers) with an eighth of the
// threads. There a block of d / 2 threads makes one head of one row, thread t its values t and t + d / 2, a value at a time. Here thread i makes the values 8 i to 8 i + 7 and those d / 2 past them, read
// and written 16 bytes at a time, so a head takes 4 to 32 threads of a warp: a prompt's heads stand on the GPU at once where the other form's wait for each other's blocks.
// A norm's sum is over the same d / 2 shares in the same order (`block_sum`: the halvings of 32 shares in a row, then those of their sums), so every value written is the other form's to the bit. Where
// a sum has a product in it, the instructions are named as the compiler chose them there: a norm's share is one fused step, a turned value two products and their sum.
// Included by engine.cu after row_steps.cu, whose `eights_bf16` it takes.

// The sum of a head's shares, eight a thread, G threads (threads past d / 16 hold zeros, as `block_sum` counts the warps it has not).
template <int G>
__device__ __forceinline__ float prep_sum(const float (&share)[8], unsigned mask) {
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; j++) s[j] = share[j] + __shfl_xor_sync(mask, share[j], 2);
#pragma unroll
    for (int j = 0; j < 8; j++) s[j] += __shfl_xor_sync(mask, s[j], 1);
#pragma unroll
    for (int j = 0; j < 4; j++) s[j] += s[j + 4];
    float t = (s[0] + s[2]) + (s[1] + s[3]);
#pragma unroll
    for (int o = G >> 1; o >= 4; o >>= 1) t += __shfl_xor_sync(mask, t, o);
    return t;
}

// The eight values from `x` as they are before the rotary: times the norm's factor and its weight, then the queries' scale.
__device__ __forceinline__ void prep_values(const AttnArgs& a, bool isq, const uint4* x, const uint4* w, float s, float (&v)[8]) {
    moe_bf8(*x, v);
    if (a.norm) {
        float m[8];
        if (a.norm == 1 || a.norm == 2) moe_bf8(*w, m);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            v[j] = v[j] * s;
            if (a.norm == 1) v[j] = v[j] * m[j];
            if (a.norm == 2) v[j] = v[j] * (1.f + m[j]);
            v[j] = at_r(v[j], a.round);
        }
    }
    if (isq && a.q_scale != 1.f) {
#pragma unroll
        for (int j = 0; j < 8; j++) v[j] = at_r(v[j] * a.q_scale, a.round);
    }
}

// The rotary of the eight values from the head's J-th on (`at_rot`, value for value): o their pairs' other values, in the values' order.
__device__ __forceinline__ void prep_turn(const AttnArgs& a, int J, int p, int r, const float (&o)[8], float (&v)[8]) {
    const int half = a.span >> 1, k0 = a.inter ? J >> 1 : (J < half ? J : J - half);
    if (J >= a.span || k0 >= a.pairs) return;
    float c[8], n[8];
    if (a.rpos) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k = a.inter ? k0 + (j >> 1) : k0 + j;
            const size_t q = (size_t)a.rpos[6 * r + mrope_ax(a.rax, k)] * a.pairs + k;
            c[j] = b2f(a.cs[q]);
            n[j] = b2f(a.sn[q]);
        }
    } else {
        // (of pairs side by side the eight values are four pairs': the half of the 16 bytes that holds them, each angle for two values)
        const size_t q = (size_t)p * a.pairs + (k0 & ~7);
        moe_bf8(*reinterpret_cast<const uint4*>(a.cs + q), c);
        moe_bf8(*reinterpret_cast<const uint4*>(a.sn + q), n);
        if (a.inter) {
            const bool up = k0 & 4;
            const float c4[4] = {up ? c[4] : c[0], up ? c[5] : c[1], up ? c[6] : c[2], up ? c[7] : c[3]}, n4[4] = {up ? n[4] : n[0], up ? n[5] : n[1], up ? n[6] : n[2], up ? n[7] : n[3]};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                c[j] = c4[j >> 1];
                n[j] = n4[j >> 1];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const bool lo = a.inter ? (j & 1) == 0 : J < half;
        if (a.round) {
            const float x = b2f(f2b(v[j] * c[j])), y = b2f(f2b(o[j] * n[j]));
            v[j] = b2f(f2b(lo ? x - y : x + y));
        } else {
            const float x = __fmul_rn(v[j], c[j]), y = __fmul_rn(o[j], n[j]);
            v[j] = __fadd_rn(x, lo ? -y : y);
        }
    }
}

template <int D>
__device__ __forceinline__ void attn_prep_eights_t(const AttnArgs& a, int heads) {
    constexpr int H = D / 2, T = H / 8, G = T <= 4 ? 4 : T <= 8 ? 8 : T <= 16 ? 16 : 32;
    const long long at = (long long)blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
    if (at >= (long long)a.n * heads) return;
    const int r = (int)(at / heads), hh = (int)(at % heads), i = threadIdx.x & (G - 1), p = a.qpos[r];
    if (p < 0) return;
    const unsigned mask = G == 32 ? 0xffffffffu : ((1u << (G & 31)) - 1u) << (threadIdx.x & 31 & ~(G - 1));
    const bool isq = hh < a.nq, has = i < T;
    const int kh = hh - a.nq;
    const bf16* row = a.src + (size_t)r * a.stride;
    const uint4* x = reinterpret_cast<const uint4*>(row + (isq ? at_head(a, hh, a.nq, 0, a.q_step) : at_head(a, kh, a.nk, a.k_off, D)));
    const uint4* w = reinterpret_cast<const uint4*>(isq ? a.qw : a.kw);
    float s = 1.f;
    if (a.norm) {
        float share[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (has) {
            float v0[8], v1[8];
            moe_bf8(x[i], v0);
            moe_bf8(x[i + T], v1);
#pragma unroll
            for (int j = 0; j < 8; j++) share[j] = fmaf(v0[j], v0[j], v1[j] * v1[j]);
        }
        s = at_rs(prep_sum<G>(share, mask), D, a.eps, a.round);
    }
    float v[2][8];
    if (has) {
#pragma unroll
        for (int c = 0; c < 2; c++) prep_values(a, isq, x + i + c * T, w + i + c * T, s, v[c]);
        if (a.cs) {
            float o[2][8];
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int J = 8 * (i + c * T), half = a.span >> 1;
                if (a.inter) {
#pragma unroll
                    for (int j = 0; j < 8; j++) o[c][j] = v[c][j ^ 1];
                } else if (half == H) {
#pragma unroll
                    for (int j = 0; j < 8; j++) o[c][j] = v[1 - c][j];
                } else if (J < a.span) {
                    // (a rotary of a part of the head: the other values are another thread's, made here from the row again)
                    const int e = (J < half ? J + half : J - half) >> 3;
                    prep_values(a, isq, x + e, w + e, s, o[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < 2; c++) prep_turn(a, 8 * (i + c * T), p, r, o[c], v[c]);
        }
        if (isq && a.pos_pow != 0.f) {
            const float f = expf(a.pos_pow * log1pf((float)(p + 1) / a.pos_base));
#pragma unroll
            for (int j = 0; j < 16; j++) v[j >> 3][j & 7] = b2f(f2b(v[j >> 3][j & 7])) * f;
        }
        if (isq && a.ls_alpha != 0.f) {
            const float tau = at_tau(a, p);
#pragma unroll
            for (int j = 0; j < 16; j++) v[j >> 3][j & 7] = b2f(f2b(v[j >> 3][j & 7])) * tau;
        }
    }
    const size_t slot = a.cap < 0 ? (size_t)r : at_place(a.tab ? a.tab + (size_t)r * a.tstride : nullptr, p, a.cap);
    if (has) {
        uint4* o = reinterpret_cast<uint4*>(isq ? a.qo + (size_t)r * a.nq * D + hh * D : a.kc + (slot * a.nk + kh) * D);
        o[i] = eights_bf16(v[0]);
        o[i + T] = eights_bf16(v[1]);
    }
    if (isq) return;
    const int DV = at_dv(a);
    const uint4* xv = a.v_off >= 0 ? reinterpret_cast<const uint4*>(row + at_head(a, kh, a.nk, a.v_off, DV)) : x;
    float u[2][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int c = 0; c < 2; c++)
        if (has && 8 * (i + c * T) < DV) moe_bf8(xv[i + c * T], u[c]);
    if (a.v_norm) {
        float share[8];
#pragma unroll
        for (int j = 0; j < 8; j++) share[j] = fmaf(u[0][j], u[0][j], u[1][j] * u[1][j]);
        const float f = at_rs(prep_sum<G>(share, mask), DV, a.eps, a.round);
#pragma unroll
        for (int j = 0; j < 16; j++) u[j >> 3][j & 7] *= f;
    }
    if (a.v_scale != 0.f && a.v_scale != 1.f) {
#pragma unroll
        for (int j = 0; j < 16; j++) u[j >> 3][j & 7] = at_r(u[j >> 3][j & 7], a.round) * a.v_scale;
    }
    if (has) {
        uint4* o = reinterpret_cast<uint4*>(a.vc + (slot * a.nk + kh) * D);
        o[i] = eights_bf16(u[0]);
        o[i + T] = eights_bf16(u[1]);
    }
}

// Heads of 64, 128, 192, 256 and 512 values, `heads` a row (the query heads, then the key heads with their values, as attn_prep's grid counts them); blocks of 32 to 128 threads, as many as the
// rows' heads fill.
extern "C" __global__ void __launch_bounds__(128) attn_prep_eights64(AttnArgs a, int heads) {
    waits_first();
    attn_prep_eights_t<64>(a, heads);
}
extern "C" __global__ void __launch_bounds__(128) attn_prep_eights128(AttnArgs a, int heads) {
    waits_first();
    attn_prep_eights_t<128>(a, heads);
}
extern "C" __global__ void __launch_bounds__(128) attn_prep_eights192(AttnArgs a, int heads) {
    waits_first();
    attn_prep_eights_t<192>(a, heads);
}
extern "C" __global__ void __launch_bounds__(128) attn_prep_eights256(AttnArgs a, int heads) {
    waits_first();
    attn_prep_eights_t<256>(a, heads);
}
extern "C" __global__ void __launch_bounds__(128) attn_prep_eights512(AttnArgs a, int heads) {
    waits_first();
    attn_prep_eights_t<512>(a, heads);
}
