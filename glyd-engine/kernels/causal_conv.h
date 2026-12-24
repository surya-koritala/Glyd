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

// H = K - 1 inputs of history (at most M). in(t): row t's input; old(j) and keep(j, v): the state's value j read and written (the oldest first); out(t, s, u): row t's sum from its history s
// and its own input u, and what is written of it.
template <int M, typename In, typename Old, typename Keep, typename Out>
__device__ __forceinline__ void causal_walk(int run, int cut, int n, int H, In in, Old old, Keep keep, Out out) {
    const int t0 = run * cut, t1 = min(n, t0 + cut);
    float s[M];
    for (int j = 0; j < H; j++) s[j] = t0 > 0 ? in(t0 - H + j) : old(j);
    for (int t = t0; t < t1; t++) {
        const float u = in(t);
        out(t, s, u);
        for (int j = 0; j + 1 < H; j++) s[j] = s[j + 1];
        if (H > 0) s[H - 1] = u;
    }
    if (run == 0)
        for (int j = 0; j < H; j++) keep(j, t1 == n ? s[j] : in(n - H + j));
}
