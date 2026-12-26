// Gemma 4's own kernel (included by engine.cu; the description executor runs it through src/kern/gemma4.rs's table): its draft model's input. Its norms, its residual, its activation and its
// soft cap are lists of steps (row_steps.cu), its attention the attention kind's (kernels/attn.cu).

// The draft model's input (Gemma 4's "-assistant" models) of n rows: out [n, 2H], a row the last token's embedding as the big model scales it, bf16(emb * scale), then the big model's final
// (normed) hidden state for the position before it. One grid-stride loop.
extern "C" __global__ void g4_draft_in(const bf16* emb, float scale, const bf16* hid, bf16* out, int H, int n) {
    waits_first();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 2 * H * n; i += gridDim.x * blockDim.x) {
        const int r = i / (2 * H), c = i - r * 2 * H;
        out[i] = c < H ? f2b(b2f(emb[r * H + c]) * scale) : hid[r * H + c - H];
    }
}
