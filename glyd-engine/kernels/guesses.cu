// The guesses of a draft head or a draft model for the replies that draw (src/sampler.rs `GuessDraws`; src/dynamic/drawn.rs queues them behind its passes). A reply that takes its largest logit is
// guessed by the head's largest. One that draws is guessed by a draw too: from the head's own row at the request's temperature and cuts, among the row's largest logits (`topk64_f32`), with the very
// number that the model's draw of that token takes. The two draws go through their rows in the same order, so the nearer the rows are the more often the two are one token; the model's stands either way.
// Included by engine.cu after its draws (`draw_weight`, `shift_up`) and before block_draft.cu, which draws among its pairs so.
//
// A reply whose request names no seed need not be that draw, and its guesses are checked by a rule that keeps more of them (speculative sampling: Leviathan et al. 2023, Chen et al. 2023). What a guess was
// drawn from, the head's cut row q, is kept (`GuessList`). The step that checks it has the model's cut row p: it keeps the guess d with the chance
// min(1, p(d) / q(d)), and otherwise draws the token from what p has over q, max(p - q, 0). Each token then comes out with its chance in p, whatever q is.

// What a sequence's guesses are drawn with (src/sampler.rs `GuessAsk`, whose layout this is).
struct GuessAsk {
    float temp, qmin;  // the temperature (0: this one's guesses are not drawn); the least quotient (logit - largest) / temp kept (-inf: any)
    int k;             // the top-k (0: none)
    unsigned pm;       // the top-p, pm 2^-ps (ps -1: none)
    int ps;
    int from;          // the position of the token that its first number is for
    int at, n;         // its numbers: n of them from points[at] on
    int list, pad;     // where what its guesses are drawn from is kept, the first one's (-1: nowhere)
};

#define GUESS_TOP 64  // the tokens a guess is drawn among (kern::TOPK, which `topk64_f32` gives)

// What a guess was drawn from (src/sampler.rs `GuessList`, whose layout this is).
struct GuessList {
    int n;    // the tokens (0: the guess was not drawn, or nothing weighed)
    int tok;  // the one drawn
    unsigned long long sum;           // what they weigh together
    unsigned long long w[GUESS_TOP];  // each one's weight
    int id[GUESS_TOP];
};

// The place, among the n (1 to GUESS_TOP) values x of a row in the draw's order, of the token that `point` draws there: as the row's own draw cuts it (src/sampler.rs `cut`), of these tokens alone. w
// [GUESS_TOP]: their weights; sum: what those kept weigh, kept: how many they are. x and w are shared, every thread of the block calls this (n of them at least), and the place, the sum and the number are
// thread 0's. 0 where nothing weighs.
__device__ __forceinline__ int guess_place(const float* x, int n, const GuessAsk& a, unsigned long long point, unsigned long long* w, unsigned long long& sum, int& kept) {
    const int t = threadIdx.x;
    if (t < n) w[t] = draw_weight(__fdiv_rn(__fsub_rn(x[t], x[0]), a.temp));
    __syncthreads();
    sum = 0;
    if (t != 0) return 0;
    kept = 0;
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
    kept = sum ? m : 0;
    const unsigned long long r = (__umul64hi(point, sum) << 11) | ((point * sum) >> 53);
    acc = 0;
    for (int j = 0; j < m; j++) {
        acc += w[j];
        if (acc > r) return j;
    }
    return 0;
}

// What a guess was drawn from kept in l: the first n tokens of ids with their weights w, which weigh `sum` together, `tok` the one drawn (the last two thread 0's).
__device__ __forceinline__ void keep_list(GuessList* l, const int* ids, const unsigned long long* w, int n, unsigned long long sum, int tok) {
    const int t = threadIdx.x;
    if (t < n) {
        l->w[t] = w[t];
        l->id[t] = ids[t];
    }
    if (t == 0) {
        l->n = n;
        l->tok = tok;
        l->sum = sum;
    }
}

// The guesses of n sequences behind a pass of the head, a block a sequence: sequence i's guess is made at the pass's row -1 - src[i] (src 0: at row i), whose GUESS_TOP largest logits are in cand and val
// [rows, GUESS_TOP], the largest first, and takes the place of the row's largest in tok; sums [rows] (or 0) then holds 1 over its share of what it was drawn from. It is the (g + 1)-th guess after the
// sequence's token at position pos[i] + 1, so of the token at pos[i] + 2 + g, whose number the ask has; with pos 0, of the ask's first number. A sequence that does not draw, or that has no number for
// the token, keeps the row's largest. What each was drawn from goes to lists[list + g] of its ask's `list`, where it has one.
extern "C" __global__ void __launch_bounds__(GUESS_TOP) guess_rows(const int* cand, const float* val, const int* src, const GuessAsk* asks, const unsigned long long* points, const int* pos, int g,
                                                                  int* tok, double* sums, GuessList* lists) {
    waits_first();
    __shared__ unsigned long long w[GUESS_TOP];
    __shared__ float x[GUESS_TOP];
    __shared__ int kept;
    const int i = blockIdx.x, t = threadIdx.x, row = src ? -1 - src[i] : i;
    const GuessAsk a = asks[i];
    const int j = pos ? pos[i] + 2 + g - a.from : g;
    if (!(a.temp > 0.f)) return;
    GuessList* const list = lists && a.list >= 0 ? lists + a.list + g : 0;
    if (j < 0 || j >= a.n) {
        if (list && t == 0) list->n = 0;
        return;
    }
    x[t] = val[(size_t)row * GUESS_TOP + t];
    __syncthreads();
    unsigned long long sum;
    const int at = guess_place(x, GUESS_TOP, a, points[a.at + j], w, sum, kept), guess = cand[(size_t)row * GUESS_TOP + at];
    if (t == 0) {
        tok[row] = guess;
        if (sums && w[at]) sums[row] = (double)sum / (double)w[at];
    }
    if (list) {
        __syncthreads();
        keep_list(list, cand + (size_t)row * GUESS_TOP, w, kept, sum, guess);
    }
}

// ---- The check of a guess (src/sampler.rs `emu::check_of` is the same on the host).

// A guess to check: the step's draw of the token at its place (by its number among the step's), what the guess was drawn from, the guess, and two numbers of 53 bits, neither of them a
// draw's: the one that decides, and the one that a token in the guess's place is drawn with (src/sampler.rs `GuessCheck`).
struct GuessCheck {
    int draw, list, guess;
    int seen;  // 0; the kernel makes it 1 where the rule decided over the guess (else the step's own draw stands)
    unsigned long long coin, point;
};

// What the token t with the logit x weighs in a row as its draw cuts it: nothing past the cut.
__device__ __forceinline__ unsigned long long cut_weight(float x, int t, float mx, const RowDraw& d, unsigned long long low) {
    if (!(x > -INFINITY) || draw_key(x, t) < low) return 0ull;
    const float q = __fdiv_rn(__fsub_rn(x, mx), d.temp);
    return q >= d.qmin ? draw_weight(q) : 0ull;
}

// Each thread's w and those of the threads before it, summed. room [32], shared; a block of whole warps, 1,024 threads at most.
__device__ __forceinline__ unsigned long long sum_upto(unsigned long long w, unsigned long long* room) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffffu, w, o);
        if (lane >= o) w += v;
    }
    if (lane == 31) room[warp] = w;
    __syncthreads();
    for (int i = 0; i < warp; i++) w += room[i];
    __syncthreads();
    return w;
}

// The tokens of a step's rows whose places were guessed, one block of 1024 threads a guess, behind the step's own draws (`draw_rows`, which left the cut of each in `cuts`): the guess with the chance
// min(1, p / q), else a draw from what p has over q, by a number of its own. In whole numbers: of the tokens the guess was drawn among, each one's weight w in p's cut row is
// covered by q up to m = min(w, its share of q in p's weight), so that the guess is kept with m's part of that share, and the draw is of what is not covered. The step's own draw stands where the guess was
// not drawn, or nothing weighs. V up to 2^20.
extern "C" __global__ void __launch_bounds__(1024) check_guesses(const float* logits, int V, const RowDraw* draws, const DrawCut* cuts, GuessCheck* checks, const GuessList* lists,
                                                                 const float* maxv, int* tok) {
    waits_first();
    __shared__ unsigned long long room[32], whole[GUESS_TOP], covered[GUESS_TOP], rest;
    __shared__ int ids[GUESS_TOP], owner;
    __shared__ bool keep;
    const GuessCheck c = checks[blockIdx.x];
    const RowDraw d = draws[c.draw];
    const DrawCut cut = cuts[c.draw];
    const GuessList* const l = lists + c.list;
    const int n = l->n, t = threadIdx.x;
    if (n <= 0 || cut.kept == 0 || l->tok != c.guess) return;
    const float* const row = logits + (size_t)d.row * V;
    const float mx = maxv[d.row];
    if (t == 0) {
        checks[blockIdx.x].seen = 1;
        keep = false;
        owner = -1;
    }
    __syncthreads();
    if (t < n) {
        const int id = l->id[t];
        // (a drafter's token past the model's own ones is none that the model draws)
        const unsigned long long w = id < V ? cut_weight(row[id], id, mx, d, cut.low) : 0ull, q = l->w[t];
        const unsigned long long m = min(w, (unsigned long long)((double)q * ((double)cut.kept / (double)l->sum)));
        ids[t] = id;
        whole[t] = w;
        covered[t] = m;
        if (id == c.guess && (double)c.coin < ((double)m * (double)l->sum) / ((double)q * (double)cut.kept) * 9007199254740992.0) keep = true;
    }
    __syncthreads();
    if (t == 0) {
        if (keep) {
            tok[d.row] = c.guess;
        } else {
            unsigned long long left = cut.kept;
            for (int j = 0; j < n; j++) left -= covered[j];
            if (left) {
                unsigned long long r = (__umul64hi(c.point, left) << 11) | ((c.point * left) >> 53);
                int j = 0;
                for (; j < n && r >= whole[j] - covered[j]; j++) r -= whole[j] - covered[j];
                if (j < n) tok[d.row] = ids[j];
                else owner = 1024;
                rest = r;
            }
        }
    }
    __syncthreads();
    if (owner < 0) return;
    // the tokens the guess was not drawn among: first the thread's of every 1,024 on whose the draw falls, then which of its own
    unsigned long long w = 0;
    for (int i = t; i < V; i += 1024) w += cut_weight(row[i], i, mx, d, cut.low);
    for (int j = 0; j < n; j++)
        if ((ids[j] & 1023) == t) w -= whole[j];
    unsigned long long upto = sum_upto(w, room);
    const unsigned long long r = rest;
    __syncthreads();
    if (r < upto && r >= upto - w) {
        owner = t;
        rest = r - (upto - w);
    }
    __syncthreads();
    if (owner == 1024) return;  // (never: the weights' sum is the draw's own)
    const int i = owner + 1024 * t;
    w = i < V ? cut_weight(row[i], i, mx, d, cut.low) : 0ull;
    for (int j = 0; j < n; j++)
        if (ids[j] == i) w = 0;
    upto = sum_upto(w, room);
    if (rest < upto && rest >= upto - w) tok[d.row] = i;
}
