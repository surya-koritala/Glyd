// A model's layers across the GPUs of one machine (src/dynamic/tp.rs; included by engine.cu last): each GPU holds a slice of the rows of every big matrix, and after
// its product the slices are gathered, so that every GPU has the whole output and runs the small operations itself. The gather writes over the GPUs' links
// (peer access), no host in between; GPUs with no peer access write the staging in the computer's memory instead, which every GPU maps.
//
// tp_gather: src [rows, sl] (this GPU's slice of the output, 16-byte vectors: sl8 of them a row) into dst [rows, n sl] (rows ld8 vectors apart) at columns
// rank sl, and to every other GPU's staging; then, once every other GPU's slice is in this GPU's staging, theirs into dst too. tab: the GPUs' staging bases [n],
// then their flag words [n]. A GPU's staging: [2 parities][n senders][TP_BLOCKS blocks][sub16 vectors]; its flags: [n senders][TP_BLOCKS] words, the sequence
// number a sender's block last wrote. ctr [TP_BLOCKS]: this GPU's count of the gathers on this stream that block b took part in, a word a block. A gather of B
// blocks (as few as its vectors take: a decode step's, one) gives block b the same share of the vectors on every GPU, in block b's own region of the staging,
// so a block waits for the same block of the others alone; block b's parity alternates with its own count, so a sender writes a region two of that block's
// gathers later, after the receiver has passed the one between (whose flags it waited for) and so read it.
#define TP_BLOCKS 16

// A staging read after the flags said it is written: a fresh fetch (ld.cv: a line of the computer's memory cached before is taken as stale), as the staging
// of GPUs that do not reach each other is the computer's memory, which their writes reach past this GPU's cache (src/dynamic/tp.rs `Room::Host`); in a
// GPU's own memory it is the cache-global load it was.
#if defined(__HIP_PLATFORM_AMD__)
#define TP_LD_STAGED(p) __ldcg(p)
#else
#define TP_LD_STAGED(p) __ldcv(p)
#endif

__device__ __forceinline__ unsigned long long tp_ns() {
#if defined(__HIP_PLATFORM_AMD__)
    return (unsigned long long)wall_clock64() * 10;  // (RDNA's wall clock at 100 MHz, as gpu/glyd_gpu.cu's hold_kernel takes it)
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

extern "C" __global__ void __launch_bounds__(256) tp_gather(const uint4* src, int rows, int sl8, uint4* dst, long long ld8, int rank, int n, const unsigned long long* tab, unsigned int* flags, unsigned int* ctr, long long sub16) {
    waits_first();
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
    __shared__ unsigned int seq;
    if (tid == 0) seq = ctr[b] + 1;
    __syncthreads();
    const unsigned int s = seq;
    const long long par = s & 1, total = (long long)rows * sl8, per = (total + nb - 1) / nb, lo = b * per, hi = min(total, lo + per);
    const auto region = [&](int sender) { return ((par * n + sender) * TP_BLOCKS + b) * sub16 - lo; };  // (vector v of block b's share: at region + v)
    for (long long v = lo + tid; v < hi; v += blockDim.x) {
        const uint4 x = src[v];
        const long long r = v / sl8, c = v % sl8;
        dst[r * ld8 + (long long)rank * sl8 + c] = x;
        for (int q = 0; q < n; q++) {
            if (q != rank) reinterpret_cast<uint4*>(tab[q])[region(rank) + v] = x;
        }
    }
    // (the block's writes, then one fence of the system's scope by the thread that tells the others: each thread's own fence cost a decode step's gather
    // most of its 20 us on 8 GPUs)
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        for (int q = 0; q < n; q++) {
            if (q != rank) reinterpret_cast<volatile unsigned int*>(tab[n + q])[rank * TP_BLOCKS + b] = s;
        }
        const volatile unsigned int* mine = flags;
        const unsigned long long t0 = tp_ns();
        for (int q = 0; q < n; q++) {
            if (q != rank) {
                while (mine[q * TP_BLOCKS + b] < s) {
                    const unsigned long long t = tp_ns();
                    // (a GPU that has not come to this gather in 10 s: the group is broken, said and stopped)
                    if (t - t0 > 10000000000ull) {
                        DEV_SAY("tp_gather: GPU %d block %d waited 10 s for GPU %d at gather %u (its flag says %u; %d rows of %d vectors)\n", rank, b, q, s, mine[q * TP_BLOCKS + b], rows, sl8);
                        __trap();
                    }
                }
            }
        }
        __threadfence();
        ctr[b] = s;
    }
    __syncthreads();
    const uint4* stage = reinterpret_cast<const uint4*>(tab[rank]);
    for (int q = 0; q < n; q++) {
        if (q == rank) continue;
        for (long long v = lo + tid; v < hi; v += blockDim.x) {
            const long long r = v / sl8, c = v % sl8;
            dst[r * ld8 + (long long)q * sl8 + c] = TP_LD_STAGED(&stage[region(q) + v]);
        }
    }
}

// tp_gather_ll: tp_gather for a gather small enough (a decode step's: a few KB a GPU) that its time is the protocol's, not the bytes'. Each 8-byte word a
// GPU writes into another's staging is 4 bytes of the slice and the gather's sequence number, so the receiver waits on the words themselves: no system
// fence and no flag words after the data. tab: [n] the regular staging, [n] the flags, [n] this staging (u64 words: [2 parities][n senders][TP_BLOCKS
// blocks][sub words]); ctr as tp_gather's (the two take turns on a stream's sequence). A word of this staging is written only by gathers of this kind, with
// sequence numbers below the current one, and the staging starts at zero, so a word from before never reads as this gather's.
extern "C" __global__ void __launch_bounds__(256) tp_gather_ll(const uint4* src, int rows, int sl8, uint4* dst, long long ld8, int rank, int n, const unsigned long long* tab, unsigned int* ctr, long long sub) {
    waits_first();
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
    const unsigned int s = ctr[b] + 1;
    __syncthreads();
    if (tid == 0) ctr[b] = s;  // (read by the next gather on this stream, after this one has ended)
    const unsigned long long tag = (unsigned long long)s << 32;
    const long long par = s & 1, total = (long long)rows * sl8, per = (total + nb - 1) / nb, lo = b * per, hi = min(total, lo + per);
    const auto region = [&](int sender) { return ((par * n + sender) * TP_BLOCKS + b) * sub - 4 * lo; };  // (vector v of block b's share: words region + 4 v on)
    for (long long v = lo + tid; v < hi; v += blockDim.x) {
        const uint4 x = src[v];
        const long long r = v / sl8, c = v % sl8;
        dst[r * ld8 + (long long)rank * sl8 + c] = x;
        for (int q = 0; q < n; q++) {
            if (q == rank) continue;
            volatile unsigned long long* w = reinterpret_cast<unsigned long long*>(tab[2 * n + q]) + region(rank) + 4 * v;
            w[0] = tag | x.x;
            w[1] = tag | x.y;
            w[2] = tag | x.z;
            w[3] = tag | x.w;
        }
    }
    const volatile unsigned long long* mine = reinterpret_cast<const unsigned long long*>(tab[2 * n + rank]);
    const unsigned long long t0 = tp_ns();
    for (int q = 0; q < n; q++) {
        if (q == rank) continue;
        for (long long v = lo + tid; v < hi; v += blockDim.x) {
            const volatile unsigned long long* w = mine + region(q) + 4 * v;
            unsigned long long a, bb, c2, d;
            for (unsigned int spin = 1;; spin++) {
                a = w[0], bb = w[1], c2 = w[2], d = w[3];
                if ((a >> 32) == s && (bb >> 32) == s && (c2 >> 32) == s && (d >> 32) == s) break;
                // (a GPU that has not come to this gather in 10 s: the group is broken, said and stopped)
                if ((spin & 1023) == 0 && tp_ns() - t0 > 10000000000ull) {
                    DEV_SAY("tp_gather_ll: GPU %d block %d waited 10 s for GPU %d at gather %u (%d rows of %d vectors)\n", rank, b, q, s, rows, sl8);
                    __trap();
                }
            }
            const long long r = v / sl8, c = v % sl8;
            dst[r * ld8 + (long long)q * sl8 + c] = make_uint4((unsigned int)a, (unsigned int)bb, (unsigned int)c2, (unsigned int)d);
        }
    }
}

// tp_spread: the slices of every GPU as NCCL gathers them, one GPU's after another (src [n][rows, sl8]), into dst's rows (ld8 vectors apart), GPU q's at columns
// q sl8.
extern "C" __global__ void __launch_bounds__(256) tp_spread(const uint4* src, int rows, int sl8, uint4* dst, long long ld8, int n) {
    waits_first();
    const long long one = (long long)rows * sl8, total = one * n;
    for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (long long)gridDim.x * blockDim.x) {
        const long long q = v / one, i = v % one;
        dst[i / sl8 * ld8 + q * sl8 + i % sl8] = src[v];
    }
}

// tp_rows: rows of w16 vectors copied by lists: row i of the call is src's row from[i] (no list: i) into dst's row to[i] (no list: i). The experts a group's GPUs hold
// whole (src/dynamic/wide.rs): a GPU's own pairs' rows put together to be sent, and the rows that came put at their pairs' places.
extern "C" __global__ void __launch_bounds__(256) tp_rows(const uint4* src, const int* from, uint4* dst, const int* to, int rows, int w16) {
    waits_first();
    const long long total = (long long)rows * w16;
    for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (long long)gridDim.x * blockDim.x) {
        const long long i = v / w16, c = v % w16;
        dst[(to ? to[i] : i) * w16 + c] = src[(from ? from[i] : i) * w16 + c];
    }
}
