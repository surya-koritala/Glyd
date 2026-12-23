// A vision tower of described stages (src/runtime/kinds.rs `TowerDesc`, LFM3-VL's the first, Granite Vision's of tiles the second; src/tower.rs): its kernels beside the engine's dense products and the Qwen-VL
// tower's (vision.cu: the LayerNorm, the bias and the attention over an image's patches, which this tower runs too). The definition is the CPU reference's
// (src/runtime/reference/tower.rs); the rounding where a bf16 reader rounds, the rest in fp32. Included from engine.cu after vision.cu.

// y [n, C] = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))): an RMS norm with a weight, the normed row rounded before the weight's product. Block a row.
extern "C" __global__ void tw_rms(const bf16* x, const bf16* w, bf16* y, int C, float eps) {
    const bf16* r = x + (size_t)blockIdx.x * C;
    float q = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float v = b2f(r[i]);
        q += v * v;
    }
    const float rs = rsqrtf(block_sum(q) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) y[(size_t)blockIdx.x * C + i] = f2b(b2f(w[i]) * b2f(f2b(b2f(r[i]) * rs)));
}

// x = bf16(x + y), `total` values: a residual sum.
extern "C" __global__ void tw_add(bf16* x, const bf16* y, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) x[i] = f2b(b2f(x[i]) + b2f(y[i]));
}

// The gated MLP's middle: gu [rows, 2 I] (a row's gate product in its first I columns, its up product in the last I) to m [rows, I] = bf16(bf16(silu(gate)) * up). total = rows I.
extern "C" __global__ void tw_gate(const bf16* gu, bf16* m, int I, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / I;
        const int c = (int)(i % I);
        const float g = b2f(gu[r * 2 * I + c]);
        m[i] = f2b(b2f(f2b(g / (1.f + expf(-g)))) * b2f(gu[r * 2 * I + I + c]));
    }
}

// tw_gate with GLM-5.3's limit (kinds::TowerMixer::Clamped, kinds::Downsample): the gate clamped above at L and the up to within +-L before m = bf16(bf16(silu(gate)) * up).
extern "C" __global__ void tw_gate_clamp(const bf16* gu, bf16* m, int I, float L, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / I;
        const int c = (int)(i % I);
        const float g = fminf(b2f(gu[r * 2 * I + c]), L);
        const float u = fmaxf(fminf(b2f(gu[r * 2 * I + I + c]), L), -L);
        m[i] = f2b(b2f(f2b(g / (1.f + expf(-g)))) * u);
    }
}

#define TWD 128  // the widest head; a head's values padded with zeros to the attention kernel's width W (vision.cu: 80, or 128)

// The heads of a patch's q, k and v products (qkv [n, (H + 2 KV) D]: H query heads, then KV key heads, then KV value heads) into q, k, v [H, n, W] (zeros past D), a key or
// value head given to each of the H / KV query heads it serves: each query and key head through an RMS norm of its own weight (qn, kn [D]; rounded as tw_rms; none where qn
// is null), then turned by the 2D rotary of the patch's (row, column) (pos [n, 2]), the row on the first D / 4 angles of each half and the column on the last D / 4 (rot
// [positions, D / 2, 2]: the cos and sin of a position on each of a half's angles, its first D / 4 the row's frequencies and its last the column's, fp32), q cos +
// rotate_half(q) sin in fp32, rounded once (pairs 1: each head's channels in interleaved pairs, 2j and 2j + 1 turned by angle j; 2: such pairs, the even j by
// the first of the patch's two places and the odd by the second, kinds::TowerMixer::Slim; 3: halves of 3 (D / 6) channels, their last third by the first place
// and the others by the second, the channels past the halves as they are, kinds::TowerMixer::Triaxial: rot's first third is then the frame's, the same at every
// place; rot [positions, a half, 2]). Block a patch, a thread a head of q, k or v.
extern "C" __global__ void tw_heads(const bf16* qkv, const bf16* qn, const bf16* kn, const int* pos, const float* rot, bf16* q, bf16* k, bf16* v, int n, int H, int KV, int D, float eps, int W, int pairs) {
    const int t = blockIdx.x, half = pairs == 3 ? 3 * (D / 6) : D / 2, q4 = D / 4, group = H / KV;
    const bool beside = pairs == 1 || pairs == 2;
    const bf16* row = qkv + (size_t)t * (H + 2 * KV) * D;
    for (int i = threadIdx.x; i < 3 * H; i += blockDim.x) {
        const int which = i / H, h = i % H;
        const bf16* src = which == 0 ? row + h * D : row + (H + (which - 1) * KV + h / group) * D;
        bf16* out = (which == 0 ? q : which == 1 ? k : v) + ((size_t)h * n + t) * W;
        for (int d = D; d < W; d++) out[d] = f2b(0.f);
        if (which == 2) {
            for (int d = 0; d < D; d++) out[d] = src[d];
            continue;
        }
        const bf16* w = which == 0 ? qn : kn;
        float y[TWD];
        if (w) {
            float ss = 0.f;
            for (int d = 0; d < D; d++) {
                const float x = b2f(src[d]);
                ss += x * x;
            }
            const float rs = rsqrtf(ss / D + eps);
            for (int d = 0; d < D; d++) y[d] = b2f(f2b(b2f(w[d]) * b2f(f2b(b2f(src[d]) * rs))));
        } else {
            for (int d = 0; d < D; d++) y[d] = b2f(src[d]);
        }
        for (int d = 0; d < D; d++) {
            if (d >= 2 * half) {
                out[d] = f2b(y[d]);
                continue;
            }
            // (rotate_half's halves; or, beside, the interleaved pairs: channel 2j + p the half p's channel of angle j)
            const int j = beside ? d / 2 : d % half;
            const int axis = pairs == 2 ? j & 1 : pairs == 3 ? (j < 2 * (D / 6) ? 1 : 0) : (j < q4 ? 0 : 1);
            const float* cs = rot + ((size_t)pos[2 * t + axis] * half + j) * 2;
            const float r = beside ? ((d & 1) ? y[d - 1] : -y[d + 1]) : (d < half ? -y[d + half] : y[d - half]);
            out[d] = f2b(__fadd_rn(__fmul_rn(y[d], cs[0]), __fmul_rn(r, cs[1])));
        }
    }
}

#undef TWD

// The gated depthwise convolution over an image's grid of gh x gw patches, the patches in blocks of m x m (a block after a block in row order, a block's patches in theirs):
// z [n, 3 C] the input product's rows (the input gate at column c, the output gate at C + c, the input at 2 C + c), w [C, K, K] a channel's taps (zeros outside the image);
// y [n, C] = bf16(output gate * bf16(sum of taps * bf16(input gate * input))), the sum in fp32 in the taps' row order. Block a patch, a thread a channel.
extern "C" __global__ void tw_conv(const bf16* z, const bf16* w, bf16* y, int C, int gh, int gw, int m, int K) {
    const int t = blockIdx.x, mm = m * m, bw = gw / m;
    const int row = (t / mm / bw) * m + (t % mm) / m, col = (t / mm % bw) * m + (t % mm) % m, half = K / 2;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.f;
        for (int dy = 0; dy < K; dy++) {
            const int yy = row + dy - half;
            if (yy < 0 || yy >= gh) continue;
            for (int dx = 0; dx < K; dx++) {
                const int xx = col + dx - half;
                if (xx < 0 || xx >= gw) continue;
                const bf16* nb = z + (size_t)(((yy / m) * bw + xx / m) * mm + (yy % m) * m + xx % m) * 3 * C;
                const float g = b2f(f2b(b2f(nb[c]) * b2f(nb[2 * C + c])));
                acc = __fadd_rn(acc, __fmul_rn(b2f(w[((size_t)c * K + dy) * K + dx]), g));
            }
        }
        y[(size_t)t * C + c] = f2b(b2f(z[(size_t)t * 3 * C + C + c]) * b2f(f2b(acc)));
    }
}

// Rows picked from src [., C] into dst [m, C] (idx [m, k]: the rows each is made of): the row itself where k is 1 (zeros where its index is under 0), else bf16(the mean of its k rows), fp32; then, with tab
// ([., C], tidx [m]: the row of it each takes), bf16(that + tab's row). A window's keys with their places, its queries with their rows brought down. Block a row.
extern "C" __global__ void tw_pick(const bf16* src, const int* idx, int k, const bf16* tab, const int* tidx, bf16* dst, int C) {
    const int i = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d;
        if (k == 1) {
            d = idx[i] < 0 ? 0.f : b2f(src[(size_t)idx[i] * C + c]);
        } else {
            float a = 0.f;
            for (int j = 0; j < k; j++) a += b2f(src[(size_t)idx[i * k + j] * C + c]);
            d = b2f(f2b(a / k));
        }
        dst[(size_t)i * C + c] = tab ? f2b(d + b2f(tab[(size_t)tidx[i] * C + c])) : f2b(d);
    }
}

// sum[idx[i]] = bf16(sum[idx[i]] + bf16(out[i] * w[i])) for the m rows out [m, C] of one of a layer's routed experts (kinds::TowerExperts, dots3.note's): its patches' places idx
// [m] in sum [n, C], each once, and their weights w [m] in fp32. An expert's launch after another's adds them in the experts' order. Block a row.
extern "C" __global__ void tw_route_add(const bf16* out, const int* idx, const float* w, bf16* sum, int C) {
    const int i = blockIdx.x;
    bf16* at = sum + (size_t)idx[i] * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) at[c] = f2b(b2f(at[c]) + b2f(f2b(b2f(out[(size_t)i * C + c]) * w[i])));
}

// x [n, C] = bf16(bf16(e + b) + bf16(table[idx])): a tower of slices' patch stage, the patch product's sums e [n, C] in f32 as the f32 product leaves
// them, its bias (b [C]) and the learned row of each patch's bucketed place (table [., C], idx [n]): a bf16 reader's product with its bias rounded once,
// then the sum. Block a row.
extern "C" __global__ void tw_embed32(const float* e, const bf16* b, const bf16* table, const int* idx, bf16* x, int C) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const size_t i = (size_t)t * C + c;
        x[i] = f2b(b2f(f2b(e[i] + b2f(b[c]))) + b2f(table[(size_t)idx[t] * C + c]));
    }
}

// y [rows, C] = bf16(act(bf16(y32 + b))) (act 0 none, 1 GELU tanh, 2 GELU erf, 3 relu2: vision.cu's): a product's f32 sums with its bias rounded once, as a bf16
// reader's product with a bias, then its activation; with plus, plus = bf16(plus + bf16(y32 + b)) and y is not written (a residual sum). total = rows C.
extern "C" __global__ void tw_bias32(const float* y32, const bf16* b, bf16* y, bf16* plus, int C, int act, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const float v = b2f(f2b(y32[i] + b2f(b[i % C])));
        if (plus) plus[i] = f2b(b2f(plus[i]) + v);
        else y[i] = f2b(vis_act(v, act));
    }
}

// The rows a convolution of 3 x 3 reads (Step 5's downsamplers), gathered so that it is a product: y [m, 9 C], channel c of the k-th of place i's nine rows
// at 9 c + k, the row idx [m, 9] of x [n, C], zeros where the index is under 0 (past the border). Block a place.
extern "C" __global__ void tw_nine(const bf16* x, const int* idx, bf16* y, int C) {
    const int i = blockIdx.x;
    for (int j = threadIdx.x; j < 9 * C; j += blockDim.x) {
        const int at = idx[(size_t)i * 9 + j % 9];
        y[(size_t)i * 9 * C + j] = at < 0 ? f2b(0.f) : x[(size_t)at * C + j / 9];
    }
}

// x [rows, C] = bf16(x + bf16(bf16(y32 + b) * g)) (g [C]): a product's f32 sums with its bias rounded once, times a learned number a channel, added (a layer scale,
// kinds::TowerMixer::Scaled). total = rows C.
extern "C" __global__ void tw_scale32(const float* y32, const bf16* b, const bf16* g, bf16* x, int C, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(i % C);
        x[i] = f2b(b2f(x[i]) + b2f(f2b(b2f(f2b(y32[i] + b2f(b[c]))) * b2f(g[c]))));
    }
}

#define TWK 256  // the most keys a window's attention takes

// Attention within windows: query row i (q, rows qs values apart: its H heads of D) over the nk key rows of its window i / nq (k and v, rows ks values apart), no mask;
// out [m, H D] (H the grid's y). The scores bf16(bf16(q . k) * scale), the softmax in fp32, each probability rounded, the sum of the values in fp32 rounded once: the
// rounding points of the same operations on bf16 tensors one after another. Block a query row and a head; nk at most 256.
extern "C" __global__ void tw_wattn(const bf16* q, int qs, const bf16* k, const bf16* v, int ks, bf16* out, int nq, int nk, int D, float scale) {
    __shared__ float p[TWK];
    const int i = blockIdx.x, h = blockIdx.y, H = gridDim.y;
    const bf16* qr = q + (size_t)i * qs + h * D;
    const size_t k0 = (size_t)(i / nq) * nk;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const bf16* kr = k + (k0 + j) * ks + h * D;
        float a = 0.f;
        for (int d = 0; d < D; d++) a += b2f(qr[d]) * b2f(kr[d]);
        p[j] = b2f(f2b(b2f(f2b(a)) * scale));
    }
    __syncthreads();
    float mx = p[0];
    for (int j = 1; j < nk; j++) mx = fmaxf(mx, p[j]);
    float total = 0.f;
    for (int j = 0; j < nk; j++) total += expf(p[j] - mx);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nk; j++) acc += b2f(f2b(expf(p[j] - mx) / total)) * b2f(v[(k0 + j) * ks + h * D + d]);
        out[((size_t)i * H + h) * D + d] = f2b(acc);
    }
}

// Attention within windows at a flash attention's rounding points (a tower of slices' window merge, whose release runs it so; the reference's `attend`):
// query row i (q, rows qs values apart: its H heads of D) over the nk key rows of its window i / nq (k and v, rows ks values apart), no mask; out [m, H D].
// The scores q . k times scale in fp32, the probabilities unnormalized against the row's largest score and each rounded for the values, the sum of the
// values in fp32 divided by the probabilities' fp32 sum and rounded once. Block a query row and a head; nk at most 256.
extern "C" __global__ void tw_wattn_f(const bf16* q, int qs, const bf16* k, const bf16* v, int ks, bf16* out, int nq, int nk, int D, float scale) {
    __shared__ float p[TWK];
    const int i = blockIdx.x, h = blockIdx.y, H = gridDim.y;
    const bf16* qr = q + (size_t)i * qs + h * D;
    const size_t k0 = (size_t)(i / nq) * nk;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const bf16* kr = k + (k0 + j) * ks + h * D;
        float a = 0.f;
        for (int d = 0; d < D; d++) a += b2f(qr[d]) * b2f(kr[d]);
        p[j] = a * scale;
    }
    __syncthreads();
    float mx = p[0];
    for (int j = 1; j < nk; j++) mx = fmaxf(mx, p[j]);
    float total = 0.f;
    for (int j = 0; j < nk; j++) total += expf(p[j] - mx);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nk; j++) acc += b2f(f2b(expf(p[j] - mx))) * b2f(v[(k0 + j) * ks + h * D + d]);
        out[((size_t)i * H + h) * D + d] = f2b(acc / total);
    }
}

#undef TWK

#define TW_REL 64  // the most rows a side of a square tw_rel attends over

// Attention over squares of S x S rows with learned rows of relative places (kinds::DeepStem, Unlimited OCR's first tower): qkv [squares S^2, 3 H D] a square's
// rows after another's in row order (each row's H heads of q, then of k, then of v), out [n, H D] (H the grid's y) the output of the rows place [n] (null: every
// row). The score of query (r, c) and key (r', c') is q . k * scale + q . rh[r - r' + S - 1] + q . rw[c - c' + S - 1] (rh, rw [2 S - 1, D]), the last two dots
// each rounded, their sum too where `once`; all else fp32. The probabilities unnormalized against the row's largest score and each rounded for the values, the
// sum of the values in fp32 divided by the probabilities' fp32 sum and rounded once (as tw_wattn_f). Block a query row and a head; S at most 64, D at most 256.
extern "C" __global__ void tw_rel(const bf16* qkv, const int* place, const bf16* rh, const bf16* rw, bf16* out, int S, int D, float scale, int once) {
    __shared__ float p[TW_REL * TW_REL];
    __shared__ float near[2 * TW_REL];
    __shared__ float part[256];
    const int i = blockIdx.x, h = blockIdx.y, H = gridDim.y, tid = threadIdx.x, T = blockDim.x, A = S * S;
    const int at = place ? place[i] : i, u = at % A;
    const size_t W = (size_t)3 * H * D, first = (size_t)(at - u) * W;
    const bf16* q = qkv + (size_t)at * W + h * D;
    const bf16* k = qkv + first + (size_t)(H + h) * D;
    const bf16* v = qkv + first + (size_t)(2 * H + h) * D;
    for (int j = tid; j < 2 * S; j += T) {
        const bf16* r = (j < S ? rh : rw) + (size_t)((j < S ? u / S : u % S) - j % S + S - 1) * D;
        float a = 0.f;
        for (int d = 0; d < D; d++) a += b2f(q[d]) * b2f(r[d]);
        near[j] = b2f(f2b(a));
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = tid; j < A; j += T) {
        const bf16* kr = k + (size_t)j * W;
        float a = 0.f;
        for (int d = 0; d < D; d++) a += b2f(q[d]) * b2f(kr[d]);
        const float y = near[j / S], x = near[S + j % S];
        const float e = once ? a * scale + b2f(f2b(y + x)) : a * scale + y + x;
        p[j] = e;
        mx = fmaxf(mx, e);
    }
    part[tid] = mx;
    __syncthreads();
    for (int j = 0; j < T; j++) mx = fmaxf(mx, part[j]);
    __syncthreads();
    float mine = 0.f;
    for (int j = tid; j < A; j += T) {
        const float e = expf(p[j] - mx);
        mine += e;
        p[j] = b2f(f2b(e));
    }
    const float total = block_sum(mine);
    // (each channel's sum over the keys by as many threads as the block has a channel)
    const int lanes = T / D, d = tid % D, lane = tid / D;
    float acc = 0.f;
    if (lane < lanes)
        for (int j = lane; j < A; j += lanes) acc += p[j] * b2f(v[(size_t)j * W + d]);
    part[tid] = acc;
    __syncthreads();
    if (tid < D) {
        for (int l = 1; l < lanes; l++) acc += part[l * D + tid];
        out[((size_t)i * H + h) * D + tid] = f2b(acc / total);
    }
}

#undef TW_REL

// y [m, 2 C] = the row a [idx[i]] and the row b [i] side by side (a [., C], b [m, C]). Block a row.
extern "C" __global__ void tw_beside(const bf16* a, const int* idx, const bf16* b, bf16* y, int C) {
    const size_t i = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[i * 2 * C + c] = a[(size_t)idx[i] * C + c];
        y[(i * 2 + 1) * C + c] = b[i * C + c];
    }
}

// The deepstack add of a set of an image's rows (kinds::Windows; src/dynamic/images.rs): each row of a pass whose flag is set (flags [rows]) takes x = bf16(x + d) (x, d
// [rows, C]: d the set's row for it); with last (the pass's last set), its flag is cleared. A row with no flag is left as it is. Block a row.
extern "C" __global__ void tw_deep(bf16* x, const bf16* d, int* flags, int C, int last) {
    const size_t r = blockIdx.x;
    const int on = flags[r];
    __syncthreads();
    if (!on) return;
    for (int c = threadIdx.x; c < C; c += blockDim.x) x[r * C + c] = f2b(b2f(x[r * C + c]) + b2f(d[r * C + c]));
    if (last && threadIdx.x == 0) flags[r] = 0;
}

// An adapter's pixel shuffle (kinds::Adapter, Muse Spark's tower): x [n, C] the patches' rows, a block's m rows consecutive, into y [n / m, C m], channel c of the
// block's row k at c m + k. Block a block.
extern "C" __global__ void tw_shuffle(const bf16* x, bf16* y, int C, int m) {
    const size_t b = blockIdx.x;
    for (int j = threadIdx.x; j < C * m; j += blockDim.x) y[b * C * m + j] = x[(b * m + j % m) * C + j / m];
}

// y [n, C] = bf16(x * rsqrt(mean(x^2) + eps) * w): an RMS norm with a weight, rounded once (an audio tower's, kinds::AudioDesc: its row times the root in
// fp32, then its weight). Block a row.
extern "C" __global__ void au_rms(const bf16* x, const bf16* w, bf16* y, int C, float eps) {
    const bf16* r = x + (size_t)blockIdx.x * C;
    float q = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float v = b2f(r[i]);
        q += v * v;
    }
    const float rs = rsqrtf(block_sum(q) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) y[(size_t)blockIdx.x * C + i] = f2b(b2f(r[i]) * rs * b2f(w[i]));
}

// An audio tower's depthwise causal convolution (kinds::AudioDesc): x [T, C], w [C, K] each channel's taps, b [C]; y [T, C] = bf16(b + the sum over the taps of
// w[c, k] x[t - K + 1 + k, c]), a row before the start zero, the sum in fp32 in the taps' order. Block a row, a thread a channel.
extern "C" __global__ void au_conv(const bf16* x, const bf16* w, const bf16* b, bf16* y, int C, int K) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K; k++) {
            const int src = t - K + 1 + k;
            if (src >= 0) acc = __fadd_rn(acc, __fmul_rn(b2f(w[(size_t)c * K + k]), b2f(x[(size_t)src * C + c])));
        }
        y[(size_t)t * C + c] = f2b(acc + b2f(b[c]));
    }
}
