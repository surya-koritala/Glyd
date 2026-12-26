// A block draft model's own kernels (src/runtime/kinds.rs `DFlash`; src/kern/block_draft.rs launches them): the convolutions over the rows of a drafted block (`BlockConv`) and the
// choice of each row's token among its candidates by the token chosen before it (`PairPick`). The definitions are the CPU reference's (src/runtime/reference/mtp.rs
// `block_conv`, `pair_scores`). Included by engine.cu after moe.cu (its 16-byte loads).
//
// The convolution follows vLLM's kernel (vllm/model_executor/models/qwen3_dflash2.py, `_dflash2_grouped_conv_kernel`; Apache License 2.0, Copyright contributors to the vLLM
// project), which is adapted from LightSeek TokenSpeed (its pull request 1399; MIT License, Copyright (c) 2026 LightSeek Foundation). Changed here: written in CUDA C++, eight channels a thread, over
// groups of a multiple of 8 channels, the rows of the engine's slots side by side. The pairs' scores are those of `_dflash2_score_edges_kernel` of the same file. Changed here: only the
// scores after the token really chosen are formed, a row after another, in the launch that chooses, where vLLM scores every pair of candidates and then walks them with a
// kernel of its own; and the product of the row's state and the token before it is kept in fp32, where vLLM rounds it to bf16. Without the rows' states the scores are a DSpark model's
// Markov head's, as vLLM's `_sample_markov_chain` (vllm/v1/worker/gpu/spec_decode/dspark/speculator.py, the same license and copyright) makes them for the largest logits of a row.

#define BD_TOP 64  // the most candidates a row (kern::TOPK, which `topk64_f32` gives)

// One side (0 before the body, 1 after it) of a layer's convolutions over n rows of blocks of `block` rows: y [n, d] of x [n, d], y not x. Channel c of row t is the sum over the taps j that
// stay in the row's block of (base [2, taps, d] of the side, tap and channel + w [n, 2 taps groups] of the row, side, tap and c's group of `group` channels) times x's channel c
// of row t - j; fp32, rounded once. d and `group` multiples of 8. A thread eight channels; blocks of 256 threads, grid (d / 2048, n).
extern "C" __global__ void __launch_bounds__(256) bd_conv(const bf16* x, const bf16* w, const bf16* base, bf16* y, int d, int taps, int group, int side, int block) {
    waits_first();
    const int t = blockIdx.y, c0 = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c0 >= d) return;
    const int groups = d / group, at = t % block;
    const bf16* own = w + (size_t)t * (2 * taps * groups) + (size_t)side * taps * groups + c0 / group;
    const bf16* fix = base + (size_t)side * taps * d + c0;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int j = 0; j < taps && j <= at; j++) {
        const float add = b2f(own[(size_t)j * groups]);
        float b[8], u[8];
        moe_bf8(*reinterpret_cast<const uint4*>(fix + (size_t)j * d), b);
        moe_bf8(*reinterpret_cast<const uint4*>(x + (size_t)(t - j) * d + c0), u);
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = fmaf(b[i] + add, u[i], acc[i]);
    }
    uint4 q;
    bf16* o = reinterpret_cast<bf16*>(&q);
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = f2b(acc[i]);
    *reinterpret_cast<uint4*>(y + (size_t)t * d + c0) = q;
}

// The rows of the drafted blocks of n sequences behind a step of which the GPU itself finds the rows kept (engine.cu `kept_rows`), `each` a block: block b is that of the sequence in slots[b], whose last
// row kept stands at the place pos[b] and is named by from[b] as `step_ids` reads it, and its rows stand at the places after that one. The first has the token the step chose after that row (tok), the others
// the token `noise`. Into `out` three lists of n each values: the rows' slots, their places, and the place of the last key of each, its block's last; into ids, and as ints into ids32 where it is not
// null, their tokens.
extern "C" __global__ void __launch_bounds__(256) bd_rows(const int* slots, const int* pos, const int* from, const int* tok, int noise, int n, int each, int* out, long long* ids, int* ids32) {
    const int i = blockIdx.x * 256 + threadIdx.x, rows = n * each;
    if (i >= rows) return;
    const int b = i / each, r = i % each;
    const int t = r > 0 ? noise : from[b] >= 0 ? from[b] : tok[-1 - from[b]];
    out[i] = slots[b];
    out[rows + i] = pos[b] + 1 + r;
    out[2 * rows + i] = pos[b] + each;
    ids[i] = (long long)t;
    if (ids32) ids32[i] = t;
}

// The rows of a drafter's embedding that are its own over those of the model's: row i of x [., K], where its token ids[i] is one of the `count` in `tokens` (each once, the smallest first), = that token's
// row of `own` [count, K]. K a multiple of 8. A block a row.
extern "C" __global__ void __launch_bounds__(256) bd_own_rows(const long long* ids, const int* tokens, int count, const bf16* own, int K, bf16* x) {
    const int id = (int)ids[blockIdx.x];
    int lo = 0, hi = count;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (tokens[mid] < id)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == count || tokens[lo] != id) return;
    const uint4* s = reinterpret_cast<const uint4*>(own + (size_t)lo * K);
    uint4* d = reinterpret_cast<uint4*>(x + (size_t)blockIdx.x * K);
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) d[i] = s[i];
}

// The largest of the numbers that the block's 1,024 threads hold, by way of w [32], a number a warp.
__device__ __forceinline__ unsigned long long bd_most(unsigned long long mine, unsigned long long* w, unsigned long long* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mine = max(mine, __shfl_xor_sync(0xffffffffu, mine, o));
    if (lane == 0) w[warp] = mine;
    __syncthreads();
    if (warp == 0) {
        unsigned long long t = w[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (lane == 0) *out = t;
    }
    __syncthreads();
    return *out;
}

#define BD_BEST 17  // the most that bd_best finds

// A row's `top` largest, of rows of V floats x [., V]: row r's, the largest first, equal values by the smaller index (-0 and +0 equal), into cand and val at r cs: the first `top` of what topk64_f32 gives.
// A row is read once: each thread keeps the largest of its own 16-byte pairs of loads, eight values each, every 1,024th of the row's. A value of the row's `top` largest lies with one of the `top` threads
// whose own largest are the largest, so theirs alone are read again, eight values a thread. V a multiple of 8, of 8 top at least and of 8,192 (1,024 / top) at the most; top at most BD_BEST. A block a row.
extern "C" __global__ void __launch_bounds__(1024) bd_best(const float* x, int V, int top, int cs, int* cand, float* val) {
    waits_first();
    __shared__ unsigned long long w[32], best[BD_BEST];
    const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)blockIdx.x * V);
    const int nch = V / 8, t = threadIdx.x;
    if (top > BD_BEST) return;
    const auto eight = [&](int c, unsigned long long k[8]) {
        const uint4 a = row[2 * c], b = row[2 * c + 1];
        const unsigned u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; i++) k[i] = draw_key(__uint_as_float(u[i]), 8 * c + i);
    };
    unsigned long long k[8], mine = 0;
    for (int c = t; c < nch; c += 1024) {
        eight(c, k);
#pragma unroll
        for (int i = 0; i < 8; i++) mine = max(mine, k[i]);
    }
    for (int j = 0; j < top; j++)
        if (bd_most(mine, w, best + j) == mine) mine = 0;
    // (the thread that had the j-th of them read the words th, th + 1,024, ...: thread t takes one of them)
    const int each = (nch + 1023) / 1024, j = t / each;
    const int c = j < top ? (int)((0xFFFFFFFFu - (unsigned)best[j]) / 8u % 1024u) + t % each * 1024 : nch;
#pragma unroll
    for (int i = 0; i < 8; i++) k[i] = 0;
    if (c < nch) eight(c, k);
    __syncthreads();
    unsigned long long last = ~0ull;
    for (int n = 0; n < top; n++) {
        mine = 0;
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (k[i] < last) mine = max(mine, k[i]);
        last = bd_most(mine, w, best + n);
    }
    if (t < top) {
        cand[(size_t)blockIdx.x * cs + t] = (int)(0xFFFFFFFFu - (unsigned)best[t]);
        val[(size_t)blockIdx.x * cs + t] = f32_of_key((unsigned)(best[t] >> 32));
    }
}

// The tokens of the guessing rows of the drafted blocks of several sequences, the launch's block b sequence b's: its spans[2 b + 1] rows from row spans[2 b] on, one after another. A row's candidates are
// the first `top` of its `cs` in cand and val [., cs] (tokens below `vocab` and their logits, the largest first), and its token the first of the largest val + sum over r of h[row][r] before[p][r]
// after[c][r], p the token chosen for the row before; for the sequence's first row last[b], or where that is below 0 the token the step chose at its row -1 - last[b] (tok); one past the vocabulary takes
// the last row. h [., rank] bf16, or 0: no factor of the score (a DSpark drafter's Markov head); before, after [vocab, rank] bf16. out [.] the tokens; scores [., top] fp32 where given; sums [.] fp64 where
// given: the sum of exp(score - the largest) over a row's candidates. Where the sequence's reply draws (asks[b]: guesses.cu), the token of its row j is drawn among the candidates by their scores
// instead, with the ask's number j, or where `pos` is given the one of the token at place pos[b] + 2 + j, if there is one; and the row's sum is 1 over the token's share of what it was drawn from, which goes to
// lists[list + j] of the ask's `list`, where it has one. Blocks of `rank` threads rounded up to a multiple of 32 (at most 1,024), `top` of them at least.
extern "C" __global__ void __launch_bounds__(1024) bd_pairs(const int* cand, const float* val, int cs, const bf16* h, const bf16* before, const bf16* after, int vocab, int rank, int top, const int* spans,
                                                            const int* last, const int* tok, int* out, float* scores, double* sums, const GuessAsk* asks, const unsigned long long* points,
                                                            const int* pos, GuessList* lists) {
    waits_first();
    __shared__ unsigned long long w[GUESS_TOP];
    __shared__ float part[32 * BD_TOP];  // each warp's part of each candidate's sum
    __shared__ float z[BD_TOP], sorted[GUESS_TOP];
    __shared__ int ids[GUESS_TOP];
    __shared__ int chosen, kept;
    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    if (top > BD_TOP) return;
    const int b = blockIdx.x, from = spans[2 * b], rows = spans[2 * b + 1];
    const GuessAsk* const ask = asks ? asks + b : 0;
    const int skip = ask && pos ? pos[b] + 2 - ask->from : 0;  // the ask's number for the sequence's first row
    cand += (size_t)from * cs;
    val += (size_t)from * cs;
    if (h) h += (size_t)from * rank;
    out += from;
    if (scores) scores += (size_t)from * top;
    if (sums) sums += from;
    int prev = last[b] >= 0 ? last[b] : tok[-1 - last[b]];
    for (int j = 0; j < rows; j++) {
        const int* c = cand + (size_t)j * cs;
        const size_t p = (size_t)min(max(prev, 0), vocab - 1) * rank;
        const float m = r < rank ? (h ? b2f(h[(size_t)j * rank + r]) : 1.f) * b2f(before[p + r]) : 0.f;
        float e[BD_TOP];
        for (int k = 0; k < top; k++) e[k] = r < rank ? m * b2f(after[(size_t)c[k] * rank + r]) : 0.f;
        for (int k = 0; k < top; k++) {
            const float v = warp_sum(e[k]);
            if (lane == 0) part[warp * BD_TOP + k] = v;
        }
        __syncthreads();
        if (r < top) {
            float v = 0.f;
            for (int i = 0; i < warps; i++) v += part[i * BD_TOP + r];
            z[r] = val[(size_t)j * cs + r] + v;
            if (scores) scores[(size_t)j * top + r] = z[r];
        }
        __syncthreads();
        if (ask && ask->temp > 0.f && skip + j >= 0 && skip + j < ask->n) {
            if (r < top) {
                // (in the draw's order: the larger score first, the smaller token of equal ones)
                const unsigned mine = f32_key(__float_as_uint(z[r]));
                int k = 0;
                for (int m = 0; m < top; m++) {
                    const unsigned its = f32_key(__float_as_uint(z[m]));
                    k += its > mine || (its == mine && c[m] < c[r]);
                }
                sorted[k] = z[r];
                ids[k] = c[r];
            }
            __syncthreads();
            unsigned long long sum;
            const int at = guess_place(sorted, top, *ask, points[ask->at + skip + j], w, sum, kept);
            if (r == 0) {
                chosen = ids[at];
                out[j] = chosen;
                if (sums) sums[j] = w[at] ? (double)sum / (double)w[at] : 1.0;
            }
            if (lists && ask->list >= 0) {
                __syncthreads();
                keep_list(lists + ask->list + j, ids, w, kept, sum, ids[at]);
            }
        } else if (r == 0) {
            int best = 0;
            for (int k = 1; k < top; k++)
                if (z[k] > z[best]) best = k;
            chosen = c[best];
            out[j] = chosen;
            if (lists && ask && ask->list >= 0) lists[ask->list + j].n = 0;
            if (sums) {
                double all = 0.0;
                for (int k = 0; k < top; k++) all += (double)expf(z[k] - z[best]);
                sums[j] = all;
            }
        }
        __syncthreads();
        prev = chosen;
        __syncthreads();
    }
}
