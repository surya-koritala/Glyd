// The causal convolution of a channel alone (K taps: a token reads its own input and the K - 1 before it), one walk for every layer kind that has one: the gated short convolution
// (short_conv.cu), the gated delta rule's and Kimi delta attention's (qwen35.cu), the Mamba-2 layer's (nemotron.cu). Each gives the walk its inputs, its state's layout and its sum.
//
// A thread takes a channel and `cut` of the pass's rows: run r (a row of the launch's grid) has the rows from r cut on. A walk over all the rows at once gave a layer of 2,048 channels 8
// blocks, each a chain of reads that wait for one another: 0.44 us a row and a layer on an RTX 4080 SUPER, 12% of LFM3-1.7B's prompt pass. A run's history is read where it is, the K - 1
// rows before its first one, and before the pass's first row the sequence's state. Each sum is of the same values in the same order whatever the cut, so the outputs and the state after are
// the same bits.
//
// The first run alone reads the state and alone writes it, the pass's last K - 1 inputs, after it has read what it held: no block reads what another writes. So a later run's history must
// be all rows of the pass: cut is at least K - 1 wherever the pass has more than one run (src/kern/causal_conv.rs `conv_runs`).
#pragma once

// H = K - 1 inputs of history (at most M). in(t): row t's input; old(j): the state's value j (the oldest first) before the pass; keep(t, j, v): its value j after row t, written after the
// pass's last row or, with `each` (a decode step's rows of one sequence, all in one run: `RowStates`), after every row; out(t, s, u): row t's sum from its history s and its own input u,
// and what is written of it.
template <int M, bool each, typename In, typename Old, typename Keep, typename Out>
__device__ __forceinline__ void causal_walk(int run, int cut, int n, int H, In in, Old old, Keep keep, Out out) {
    const int t0 = run * cut, t1 = min(n, t0 + cut);
    float s[M];
    for (int j = 0; j < H; j++) s[j] = t0 > 0 ? in(t0 - H + j) : old(j);
    for (int t = t0; t < t1; t++) {
        const float u = in(t);
        out(t, s, u);
        for (int j = 0; j + 1 < H; j++) s[j] = s[j + 1];
        if (H > 0) s[H - 1] = u;
        if (each)
            for (int j = 0; j < H; j++) keep(t, j, s[j]);
    }
    if (!each && run == 0)
        for (int j = 0; j < H; j++) keep(n - 1, j, t1 == n ? s[j] : in(n - H + j));
}

// The states of a decode step's rows, one kind of state: `sts` [rows, ss] a table of addresses (offset to the state's entry): where row r's state is read, at r ss (0: a padding row, which
// has none), and where it is written, at r ss + ss / 2. The two are one address where a sequence has one row in the step and its states are in their own buffers. A row that reads what the
// row before it writes goes on from that row: the rows of one sequence, its own token's and then its guessed tokens', which the first of them's block runs one after another, writing the state
// after each to that row's place: the state after the last token kept is there, whichever that is. The other rows' blocks end at once.
struct RowStates {
    const unsigned long long* sts;
    int ss;
    __device__ __forceinline__ unsigned long long from(int r) const { return sts[(size_t)r * ss]; }
    __device__ __forceinline__ unsigned long long to(int r) const { return sts[(size_t)r * ss + ss / 2]; }
    __device__ __forceinline__ bool follows(int r) const { return r > 0 && from(r) == to(r - 1); }
    // the rows of the sequence whose first is r, in a step of `rows`
    __device__ __forceinline__ int run(int r, int rows) const {
        int n = 1;
        while (r + n < rows && from(r + n) && follows(r + n)) n++;
        return n;
    }
};

// Where the walk over a sequence's rows leaves its state after row t: in the sequence's one place (`KeepLast`, asked after the pass's last row alone), or in each row's own (`KeepEach`: the
// rows from r on of the table).
template <typename T>
struct KeepLast {
    static const bool each = false;
    T* st;
    __device__ __forceinline__ T* at(int) const { return st; }
};
template <typename T>
struct KeepEach {
    static const bool each = true;
    RowStates s;
    int r;
    __device__ __forceinline__ T* at(int t) const { return reinterpret_cast<T*>(s.to(r + t)); }
};
