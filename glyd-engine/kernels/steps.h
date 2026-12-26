// The small steps of a row: the norms, the residual's add, the activations with their gate, scales, limits, the roundings between them. Each is written once, here,
// and a list of them is data (`StepList`: a step a byte): the row kernels (kernels/row_steps.cu) run a list on rows of their own, and a product's kernel can run one on
// the values it reads or writes. src/kern/steps.rs makes the lists and holds the same numbers.
//
// A family differs from another in WHERE it rounds to bf16, in which of two forms a norm's factor has and in what an activation multiplies by. Each of these is a step or
// a form of its own: two that give other bits are never made one. Values are fp32 between the steps and rounded where a list says so (ST_ROUND) and where it stores.
// Included by row_steps.cu (after engine.cu's helpers and moe.cu: the situ activation).
#pragma once

// A step's byte: its number in the low 5 bits, its operand in the high 3 (a slot, or one of the list's numbers `num`). v: the value; m: the operand slot's value.
enum : unsigned {
    ST_END = 0,       // (no more steps)
    ST_ROUND = 1,     // v = bf16(v)
    ST_STORE = 2,     // the slot's value = bf16(v); v stays as it is (a residual's sum is normed from before its rounding, or, after an ST_ROUND, from after it)
    ST_ADD = 3,       // v + m
    ST_MUL = 4,       // v m
    ST_MUL1 = 5,      // v (1 + m): a norm's weight centered on zero
    ST_FMA = 6,       // v m + (the next slot's value), one rounding to fp32: a LayerNorm's weight and bias
    ST_ADDP = 7,      // v + (m times the next slot's value, rounded to fp32): the gated residual's second product
    ST_SCALE = 8,     // v num
    ST_DIV = 9,       // v / num
    ST_SCALES = 10,   // v times the slot's one value for the row (a layer's scalar on the GPU), or for the row's head (a stream's weight); bf16 or fp32, as the slot is
    ST_MIN = 11,      // min(v, num)
    ST_MULC = 12,     // v min(max(m, -num[0]), num[0])
    ST_MULCT = 13,    // v max(min(m, num[0]), -num[0]): the same but for a NaN, which goes to the other end
    ST_MULC1 = 14,    // v (min(max(m, -num[0]), num[0]) + 1)
    ST_SILU = 15,     // v / (1 + exp(-v))
    ST_SILUM = 16,    // v (1 / (1 + exp(-v))): two roundings where ST_SILU has one
    ST_SILUB = 17,    // v / (1 + exp(-num v))
    ST_SIGMOID = 18,  // 1 / (1 + exp(-v))
    ST_GELU = 19,     // GELU by tanh
    ST_GELUE = 20,    // GELU by erf
    ST_RELU2 = 21,    // max(v, 0)^2
    ST_SITU = 23,     // num[0] tanh(v / num[0]) sigmoid(v) num[1] tanh(m / num[1]) (moe.cu's moe_situ: the host computes it to the bit)
    ST_XIELU = 24,    // the xIELU of the slot's four numbers (alpha_p, alpha_n, beta, eps: bf16)
    // the steps that need the whole row (a sum over it): a norm's factor
    ST_RMSL = 26,    // ST_RMS with the block's warps' sums added one after another, where ST_RMS adds them in halves
    ST_RMS = 27,     // v rsqrt(mean(v^2) + eps), the GPU's own reciprocal root (vLLM's compiled form)
    ST_RMSQ = 28,    // v (1 / sqrt(mean(v^2) + eps)), each correctly rounded (transformers')
    ST_CENTER = 29,  // v - mean(v): a LayerNorm's first half (ST_RMS the second)
};

#define ST_SLOTS 8   // a list's slots: 0 to 3 are read before its steps (v starts as slot 0's value), any may be stored to
#define ST_READS 4   // the slots that are read
#define ST_STEPS 16  // steps a list has at most
#define ST_OUT 7     // the slot a list leaves its result in, where that is none of those it read: its rows can be a cache's (`RowArgs::pos`)

__device__ __forceinline__ constexpr unsigned st_op(unsigned b) { return b & 31u; }
__device__ __forceinline__ constexpr unsigned st_arg(unsigned b) { return b >> 5; }
// Whether a step has the operand `slot` among the values it reads.
__device__ __forceinline__ constexpr bool st_reads(unsigned b, unsigned slot) {
    const unsigned op = st_op(b), a = st_arg(b);
    const bool one = op == ST_ADD || op == ST_MUL || op == ST_MUL1 || op == ST_MULC || op == ST_MULCT || op == ST_MULC1 || op == ST_SITU;
    const bool two = op == ST_FMA || op == ST_ADDP;
    return ((one || two) && a == slot) || (two && a + 1 == slot);
}

// Slot k's values of the N a thread holds. Every index is a constant where the list is one; where it is read as the kernel runs, a choice among registers (an array
// indexed by a value read at run time would be kept in memory).
template <int N>
__device__ __forceinline__ float st_pick(const float (&m)[ST_READS][N], unsigned k, int j) {
    return k == 1 ? m[1][j] : k == 2 ? m[2][j] : k == 3 ? m[3][j] : m[0][j];
}

// Whether a step takes a sum over the row.
__device__ __forceinline__ constexpr bool st_sums(unsigned op) { return op >= ST_RMSL; }

// The factor of an RMS norm from the row's sum of squares.
__device__ __forceinline__ float st_factor(unsigned op, float ss, int K, float eps) { return op == ST_RMSQ ? 1.f / sqrtf(ss / (float)K + eps) : rsqrtf(ss / (float)K + eps); }

__device__ __forceinline__ float st_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float st_silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float st_gelu(float x) { return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
__device__ __forceinline__ float st_gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }
// The xIELU's two slopes from its numbers as they are stored (softplus the value itself past 20, as torch's), and the activation.
__device__ __forceinline__ float st_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float st_xielu(float v, float ap, float an, float beta, float eps) { return v > 0.f ? ap * v * v + beta * v : (expm1f(fminf(v, eps)) - v) * an + beta * v; }

// Each value to bf16's nearest. Two at a time: one instruction makes a pair from the Ampere GPUs on, where one value alone goes to the slow unit of the conversions.
template <int N>
__device__ __forceinline__ void st_round(float (&v)[N]) {
    int j = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
    for (; j + 1 < N; j += 2) {
        const __nv_bfloat162 two = __floats2bfloat162_rn(v[j], v[j + 1]);
        const unsigned q = *reinterpret_cast<const unsigned*>(&two);
        v[j] = __uint_as_float(q << 16);
        v[j + 1] = __uint_as_float(q & 0xffff0000u);
    }
#endif
#pragma unroll
    for (; j < N; j++) v[j] = b2f(f2b(v[j]));
}

// One step that needs no other value of the row, on the N values a thread holds. `own`: the first value of the step's slot for the row, fp32 where `wide`: the one value of
// ST_SCALES, the four numbers of ST_XIELU.
#define ST_EACH(EXPR)                                   \
    {                                                   \
        _Pragma("unroll") for (int j = 0; j < N; j++) { \
            const float x = v[j];                       \
            v[j] = (EXPR);                              \
        }                                               \
        return;                                         \
    }
#define ST_M st_pick(m, a, j)
#define ST_M2 st_pick(m, a + 1, j)
template <int N>
__device__ __forceinline__ void st_values(unsigned b, float (&v)[N], const float (&m)[ST_READS][N], const float* num, const void* own, bool wide) {
    const unsigned a = st_arg(b);
    switch (st_op(b)) {
        case ST_ROUND: st_round(v); return;
        case ST_ADD: ST_EACH(__fadd_rn(x, ST_M))
        case ST_MUL: ST_EACH(__fmul_rn(x, ST_M))
        case ST_MUL1: ST_EACH(__fmul_rn(x, __fadd_rn(1.f, ST_M)))
        case ST_FMA: ST_EACH(fmaf(x, ST_M, ST_M2))
        case ST_ADDP: ST_EACH(__fadd_rn(x, __fmul_rn(ST_M, ST_M2)))
        case ST_SCALE: {
            const float s = num[a & 3u];
            ST_EACH(__fmul_rn(x, s))
        }
        case ST_DIV: {
            const float s = num[a & 3u];
            ST_EACH(__fdiv_rn(x, s))
        }
        case ST_SCALES: {
            const float s = wide ? *static_cast<const float*>(own) : b2f(*static_cast<const bf16*>(own));
            ST_EACH(__fmul_rn(x, s))
        }
        case ST_MIN: {
            const float s = num[a & 3u];
            ST_EACH(fminf(x, s))
        }
        case ST_MULC: {
            const float s = num[0];
            ST_EACH(__fmul_rn(x, fminf(fmaxf(ST_M, -s), s)))
        }
        case ST_MULCT: {
            const float s = num[0];
            ST_EACH(__fmul_rn(x, fmaxf(fminf(ST_M, s), -s)))
        }
        case ST_MULC1: {
            const float s = num[0];
            ST_EACH(__fmul_rn(x, __fadd_rn(fminf(fmaxf(ST_M, -s), s), 1.f)))
        }
        case ST_SILU: ST_EACH(st_silu(x))
        case ST_SILUM: ST_EACH(__fmul_rn(x, st_sigmoid(x)))
        case ST_SILUB: {
            const float s = num[a & 3u];
            ST_EACH(x / (1.f + expf(-s * x)))
        }
        case ST_SIGMOID: ST_EACH(st_sigmoid(x))
        case ST_GELU: ST_EACH(st_gelu(x))
        case ST_GELUE: ST_EACH(st_gelu_erf(x))
        case ST_RELU2: ST_EACH(__fmul_rn(fmaxf(x, 0.f), fmaxf(x, 0.f)))
        case ST_SITU: {
            const float lim = num[0], lin = num[1];
            ST_EACH(moe_situ(x, ST_M, lim, lin))
        }
        case ST_XIELU: {
            const bf16* four = static_cast<const bf16*>(own);
            const float beta = b2f(four[2]), eps = b2f(four[3]), ap = st_softplus(b2f(four[0])), an = beta + st_softplus(b2f(four[1]));
            ST_EACH(st_xielu(x, ap, an, beta, eps))
        }
        default: return;
    }
}
#undef ST_EACH
#undef ST_M
#undef ST_M2
