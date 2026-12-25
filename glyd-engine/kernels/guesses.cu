// The guesses of a draft head or a draft model for the replies that draw (src/sampler.rs `GuessDraws`; src/dynamic/drawn.rs queues them behind its passes). A reply that takes its largest logit is
// guessed by the head's largest. One that draws is guessed by a draw too: from the head's own row at the request's temperature and cuts, among the row's largest logits (`topk64_f32`), with the very
// number that the model's draw of that token takes. The two draws go through their rows in the same order, so the nearer the rows are the more often the two are one token; the model's stands either way.
// Included by engine.cu after its draws (`draw_weight`, `shift_up`) and before block_draft.cu, which draws among its pairs so.

// What a sequence's guesses are drawn with (src/sampler.rs `GuessAsk`, whose layout this is).
struct GuessAsk {
    float temp, qmin;  // the temperature (0: this one's guesses are not drawn); the least quotient (logit - largest) / temp kept (-inf: any)
    int k;             // the top-k (0: none)
    unsigned pm;       // the top-p, pm 2^-ps (ps -1: none)
    int ps;
    int from;          // the position of the token that its first number is for
    int at, n;         // its numbers: n of them from points[at] on
};

#define GUESS_TOP 64  // the tokens a guess is drawn among (kern::TOPK, which `topk64_f32` gives)

// The place, among the n (1 to GUESS_TOP) values x of a row in the draw's order, of the token that `point` draws there: as the row's own draw cuts it (src/sampler.rs `cut`), of these tokens alone. w
// [GUESS_TOP]: their weights; sum: what those kept weigh. x and w are shared, every thread of the block calls this (n of them at least), and the place and the sum are thread 0's. 0 where nothing weighs.
__device__ __forceinline__ int guess_place(const float* x, int n, const GuessAsk& a, unsigned long long point, unsigned long long* w, unsigned long long& sum) {
    const int t = threadIdx.x;
    if (t < n) w[t] = draw_weight(__fdiv_rn(__fsub_rn(x[t], x[0]), a.temp));
    __syncthreads();
    sum = 0;
    if (t != 0) return 0;
    int m = a.k > 0 ? min(n, a.k) : n;
    unsigned long long all = 0, acc = 0;
    for (int j = 0; j < m; j++) all += w[j];
    int keep = 1;
    while (keep < m && __fdiv_rn(__fsub_rn(x[keep], x[0]), a.temp) >= a.qmin) keep++;
    m = keep;
    if (a.ps >= 0) {
        const unsigned long long want = max(shift_up(__umul64hi((unsigned long long)a.pm, all), (unsigned long long)a.pm * all, a.ps), 1ull);
        for (int j = 0; j < m; j++) {
            acc += w[j];
            if (acc >= want) m = j + 1;
        }
    }
    for (int j = 0; j < m; j++) sum += w[j];
    const unsigned long long r = (__umul64hi(point, sum) << 11) | ((point * sum) >> 53);
    acc = 0;
    for (int j = 0; j < m; j++) {
        acc += w[j];
        if (acc > r) return j;
    }
    return 0;
}

// The guesses of n sequences behind a pass of the head, a block a sequence: sequence i's guess is made at the pass's row -1 - src[i] (src 0: at row i), whose GUESS_TOP largest logits are in cand and val
// [rows, GUESS_TOP], the largest first, and takes the place of the row's largest in tok; sums [rows] (or 0) then holds 1 over its share of what it was drawn from. It is the (g + 1)-th guess after the
// sequence's token at position pos[i] + 1, so of the token at pos[i] + 2 + g, whose number the ask has; with pos 0, of the ask's first number. A sequence that does not draw, or that has no number for
// the token, keeps the row's largest.
extern "C" __global__ void __launch_bounds__(GUESS_TOP) guess_rows(const int* cand, const float* val, const int* src, const GuessAsk* asks, const unsigned long long* points, const int* pos, int g,
                                                                  int* tok, double* sums) {
    __shared__ unsigned long long w[GUESS_TOP];
    __shared__ float x[GUESS_TOP];
    const int i = blockIdx.x, t = threadIdx.x, row = src ? -1 - src[i] : i;
    const GuessAsk a = asks[i];
    const int j = pos ? pos[i] + 2 + g - a.from : g;
    if (!(a.temp > 0.f) || j < 0 || j >= a.n) return;
    x[t] = val[(size_t)row * GUESS_TOP + t];
    __syncthreads();
    unsigned long long sum;
    const int at = guess_place(x, GUESS_TOP, a, points[a.at + j], w, sum);
    if (t != 0) return;
    tok[row] = cand[(size_t)row * GUESS_TOP + at];
    if (sums && w[at]) sums[row] = (double)sum / (double)w[at];
}
