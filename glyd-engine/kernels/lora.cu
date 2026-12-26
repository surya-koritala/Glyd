// LoRA adapters on a product's output (src/lora.rs; included by engine.cu after its helpers; src/kern/lora.rs's table runs them for the executor's
// adapted products, `Dyn::lora_add`). The definition is the CPU reference's (src/lora.rs `reference_add`): for a row r of a pass whose adapter is k
// (ids[r]; -1: none), y[r, col + o] = bf16(y[r, col + o] + sum_j t[r, j] B_k[o, j]) with t[r, j] = s_k sum_c x[r, c] A_k[j, c]: the base product's
// output is left as it was and the low-rank update is added to it, never merged into the weights. A_k [rank, in] and B_k [out, rank] are bf16, each
// adapter's own in one stack (rank the stack's: an adapter of a lower rank is zeros past its own); s_k the adapter's scale, 0 where the adapter does not
// adapt this product (its row is then left as it is). fp32 inside, y rounded once. A row's arithmetic is its own: the same whatever the pass's other rows.

// t [n, rank] fp32: a block a (j, row), its threads over the input's columns, then summed (block_sum).
extern "C" __global__ void __launch_bounds__(256) lora_shrink(const bf16* x, int xs, const bf16* a, const int* ids, const float* scale, float* t, int rank, int in) {
    waits_first();
    const int j = blockIdx.x, r = blockIdx.y;
    const int k = ids[r];
    if (k < 0) return;
    const float s = scale[k];
    if (s == 0.f) return;
    const bf16* xr = x + (size_t)r * xs;
    const bf16* aj = a + ((size_t)k * rank + j) * in;
    float acc = 0.f;
    for (int c = threadIdx.x; c < in; c += blockDim.x) acc = fmaf(b2f(xr[c]), b2f(aj[c]), acc);
    acc = block_sum(acc);
    if (threadIdx.x == 0) t[(size_t)r * rank + j] = acc * s;
}

// y [n, ys] bf16, its columns col .. col + out: a thread an output column of a row, the rank's terms in order.
extern "C" __global__ void __launch_bounds__(256) lora_expand(const float* t, const bf16* b, const int* ids, const float* scale, bf16* y, int ys, int col, int rank, int out) {
    waits_first();
    const int o = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (o >= out) return;
    const int k = ids[r];
    if (k < 0 || scale[k] == 0.f) return;
    const float* tr = t + (size_t)r * rank;
    const bf16* bo = b + ((size_t)k * out + o) * rank;
    float acc = 0.f;
    for (int j = 0; j < rank; j++) acc = fmaf(tr[j], b2f(bo[j]), acc);
    bf16* at = y + (size_t)r * ys + col + o;
    *at = f2b(b2f(*at) + acc);
}
