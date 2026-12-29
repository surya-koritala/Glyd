// A sparse attention's choice of what a query reads: each token's index key (kept a row a position), a key a pool of `block` positions made of them once the
// pool is whole, the pools scored by a token's index queries, and the best kept, as addends for the attention (forms.metal `kind_attend`). One SIMD group of 32
// threads a group, f32 throughout. The kernels' numbers come in structs whose fields the launchers (pools.rs) write in this order.

// Rows of W values of x [T, W] into the cache [ctx, W] at their tokens' positions, as they are. Groups (T).
kernel void kind_keep(device const float* x [[buffer(0)]], device float* cache [[buffer(1)]], device const uint* pos [[buffer(2)]], constant uint& W [[buffer(3)]],
                      constant uint& ctx [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    if (pos[g.x] >= ctx) return;
    for (uint i = l; i < W; i += 32) cache[(ulong)pos[g.x] * W + i] = x[(ulong)g.x * W + i];
}

// The keys of the pools `first` on, out [pools, D], each of the `block` positions j block .. (j + 1) block of keys [ctx, D]: 0 their mean; 1 their sum a channel
// at a time weighed by the softmax over the positions of gates [ctx, D] plus ape [block, D] (`ape` not 0); 2 the same, the gates less the largest of any channel,
// 0 where a channel's weights are all 0, rounded to bf16 and that to E4M3; 3 as 1 of keys and gates (and ape) of 2 D values a position, over the first D of
// the pool's before it, where it has one, and the last D of its own; 4 its last position's key. Then the norm (`kind` 0 RMS, 1 L2, 2 LayerNorm, 3 none;
// times w where `weight` is 1, 1 + w where it is 2; plus b where `bias`), then the `dim` values from the `at`th on turned to the pool's first position
// (kernels.metal `rope`), or, `three` not 0, to the three positions of that place (`rope_three`: turns [context, 3], axis [dim / 2]). Groups (pools).
struct PoolP { uint D, block, first, form, ape, kind, weight, bias, dim, at, style, three; float eps, af; };
kernel void kind_pool(device const float* keys [[buffer(0)]], device const float* gates [[buffer(1)]], device const float* ape [[buffer(2)]],
                      device const float* w [[buffer(3)]], device const float* b [[buffer(4)]], device const float* inv [[buffer(5)]],
                      device float* out [[buffer(6)]], constant PoolP& p [[buffer(7)]], device const int* turns [[buffer(8)]],
                      device const uint* axis [[buffer(9)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]) {
    uint j = p.first + g.x;
    uint wide = p.form == 3 ? 2 * p.D : p.D;
    ulong from = (ulong)j * p.block * wide;
    device float* key = out + (ulong)j * p.D;
    float any = LOWEST;
    for (uint i = l; p.form == 2 && i < p.D; i += 32) {
        for (uint t = 0; t < p.block; t++) any = max(any, gates[from + (ulong)t * p.D + i]);
    }
    any = simd_max(any);
    for (uint i = l; i < p.D; i += 32) {
        float a = 0.0f;
        if (p.form == 0) {
            for (uint t = 0; t < p.block; t++) a += keys[from + (ulong)t * p.D + i];
            a /= float(p.block);
        } else if (p.form == 4) {
            a = keys[from + (ulong)(p.block - 1) * p.D + i];
        } else if (p.form == 3) {
            // (place t of the pool before it, then of its own)
            float top = LOWEST, sum = 0.0f;
            for (uint part = j == 0 ? 1 : 0; part < 2; part++) {
                device const float* g = gates + from + (ulong)part * p.D + i - (part == 0 ? (ulong)p.block * wide : 0);
                for (uint t = 0; t < p.block; t++) top = max(top, g[(ulong)t * wide] + (p.ape != 0 ? ape[t * wide + part * p.D + i] : 0.0f));
            }
            for (uint part = j == 0 ? 1 : 0; part < 2; part++) {
                ulong of = from + (ulong)part * p.D + i - (part == 0 ? (ulong)p.block * wide : 0);
                for (uint t = 0; t < p.block; t++) {
                    float e = exp(gates[of + (ulong)t * wide] + (p.ape != 0 ? ape[t * wide + part * p.D + i] : 0.0f) - top);
                    sum += e;
                    a = fma(e, keys[of + (ulong)t * wide], a);
                }
            }
            a /= sum;
        } else {
            float top = p.form == 2 ? any : LOWEST, sum = 0.0f;
            for (uint t = 0; p.form == 1 && t < p.block; t++) top = max(top, gates[from + (ulong)t * p.D + i] + (p.ape != 0 ? ape[t * p.D + i] : 0.0f));
            for (uint t = 0; t < p.block; t++) {
                float e = exp(gates[from + (ulong)t * p.D + i] + (p.ape != 0 ? ape[t * p.D + i] : 0.0f) - top);
                sum += e;
                a = fma(e, keys[from + (ulong)t * p.D + i], a);
            }
            a = p.form == 1 ? a / sum : sum > 0.0f ? e4m3_of(gq_bf(gq_round(a / max(sum, 1e-20f)))) : 0.0f;
        }
        key[i] = a;
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (p.kind != 3) {
        float mean = 0.0f, s = 0.0f;
        if (p.kind == 2) {
            for (uint i = l; i < p.D; i += 32) mean += key[i];
            mean = simd_sum(mean) / float(p.D);
        }
        for (uint i = l; i < p.D; i += 32) s = fma(key[i] - mean, key[i] - mean, s);
        s = simd_sum(s);
        float r = 1.0f / sqrt((p.kind == 1 ? s : s / float(p.D)) + p.eps);
        for (uint i = l; i < p.D; i += 32) {
            float v = (key[i] - mean) * r;
            if (p.weight != 0) v *= p.weight == 2 ? 1.0f + w[i] : w[i];
            key[i] = p.bias != 0 ? v + b[i] : v;
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
    uint half_ = p.dim / 2;
    for (uint i = l; i < half_; i += 32) {
        float a = (p.three != 0 ? float(turns[(ulong)j * p.block * 3 + axis[i]]) : float(j * p.block)) * inv[i];
        float c = precise::cos(a) * p.af, s = precise::sin(a) * p.af;
        uint i1 = p.at + (p.style == 0 ? i : 2 * i), i2 = p.at + (p.style == 0 ? i + half_ : 2 * i + 1);
        float x1 = key[i1], x2 = key[i2];
        key[i1] = x1 * c - x2 * s;
        key[i2] = x2 * c + x1 * s;
    }
}

// A token's scores of the pools it may choose among, out [T, lists, pools] (list n's queries the H / lists heads from n H / lists on of q [T, H, D]): form 0
// by sum_h w[t, h] relu(q_h . key_j) over the list's heads, `weighed` 0 every weight 1, keys [pools, D]; form 1 the largest q_h . key over the pool's positions
// at or before the token's, keys [ctx, D] a key a position. The pools: those before (pos + 1) / block, or up to pos / block in form 1. Groups (lists, T).
struct ScoreP { uint H, D, lists, pools, block, form, weighed; float by; };
kernel void kind_score(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]], device const float* w [[buffer(2)]],
                       device const uint* pos [[buffer(3)]], device float* out [[buffer(4)]], constant ScoreP& p [[buffer(5)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint at = pos[g.y], many = min(p.form == 1 ? at / p.block + 1 : (at + 1) / p.block, p.pools), per = p.H / p.lists;
    device float* to = out + ((ulong)g.y * p.lists + g.x) * p.pools;
    for (uint j = l; j < many; j += 32) {
        float a = p.form == 1 ? LOWEST : 0.0f;
        for (uint h = g.x * per; h < (g.x + 1) * per; h++) {
            device const float* query = q + ((ulong)g.y * p.H + h) * p.D;
            for (uint t = 0; t < (p.form == 1 ? p.block : 1); t++) {
                uint row = p.form == 1 ? j * p.block + t : j;
                if (p.form == 1 && row > at) break;
                float z = 0.0f;
                for (uint i = 0; i < p.D; i++) z = fma(query[i], keys[(ulong)row * p.D + i], z);
                if (p.form == 1) a = max(a, z);
                else a += max(z, 0.0f) * (p.weighed != 0 ? w[(ulong)g.y * p.H + h] : 1.0f);
            }
        }
        to[j] = p.form == 1 ? a : a * p.by;
    }
}

// A float's bits so that a larger one's are the larger number (0 and -0 one number).
inline uint in_order(float x) {
    uint u = as_type<uint>(x + 0.0f);
    return (u & 0x80000000u) != 0 ? ~u : u | 0x80000000u;
}

// Each list's scores [T, lists, pools] made addends in place: 0 for the `keep` best of the pools before C = (pos + open) / block - near, of equal ones the
// earlier, LOWEST for the others of them and for those that score LOWEST; 0 for those from C on, which are kept whatever they score. The keep-th best is found
// by its bits, a float's order made an integer's. Groups (lists, T).
struct PickP { uint lists, pools, block, open, near, keep; };
kernel void kind_pick(device float* scores [[buffer(0)]], device const uint* pos [[buffer(1)]], constant PickP& p [[buffer(2)]],
                      uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint at = pos[g.y], end = min((at + p.open) / p.block, p.pools), many = end > p.near ? end - p.near : 0, all = min(at / p.block + 1, p.pools);
    device float* s = scores + ((ulong)g.y * p.lists + g.x) * p.pools;
    if (many > p.keep) {
        uint least = 0, above = 0;
        for (uint bit = 0x80000000u; bit != 0; bit >>= 1) {
            uint n = 0;
            for (uint j = l; j < many; j += 32) n += in_order(s[j]) >= (least | bit) ? 1 : 0;
            if (simd_sum(n) >= p.keep) least |= bit;
        }
        for (uint j = l; j < many; j += 32) above += in_order(s[j]) > least ? 1 : 0;
        uint level = p.keep - simd_sum(above), met = 0;
        for (uint b = 0; b < many; b += 32) {
            uint o = b + l < many ? in_order(s[b + l]) : 0, same = b + l < many && o == least ? 1 : 0;
            uint before = met + simd_prefix_exclusive_sum(same);
            met += simd_sum(same);
            if (b + l < many) s[b + l] = s[b + l] > LOWEST && (o > least || (same != 0 && before < level)) ? 0.0f : LOWEST;
        }
    } else {
        for (uint j = l; j < many; j += 32) s[j] = s[j] > LOWEST ? 0.0f : LOWEST;
    }
    for (uint j = many + l; j < all; j += 32) s[j] = 0.0f;
}

// out [T, D] = the key of the pool that a token's position closes, pools [.., D] a row a pool of `block` positions; 0 for a token that closes none. Groups (T).
kernel void kind_closed(device const float* pools [[buffer(0)]], device float* out [[buffer(1)]], device const uint* pos [[buffer(2)]],
                        constant uint& D [[buffer(3)]], constant uint& block [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                        uint l [[thread_index_in_simdgroup]]) {
    uint after = pos[g.x] + 1;
    for (uint i = l; i < D; i += 32) out[(ulong)g.x * D + i] = after % block == 0 ? pools[(ulong)(after / block - 1) * D + i] : 0.0f;
}

// Runs of `each` pools (of `block` positions) by their pools' scores [T, pools]. `tell` 0: best [T, runs] = the largest score of each run's pools that a token
// sees, those before (pos + 1) / block, and HIGHEST for the run of the last of them; 1: the scores of the pools whose run's best is LOWEST are LOWEST.
// Groups (T).
struct RunsP { uint pools, block, each, tell; };
constant float HIGHEST = 3.4028234663852886e38f;
kernel void kind_runs(device float* scores [[buffer(0)]], device float* best [[buffer(1)]], device const uint* pos [[buffer(2)]],
                      constant RunsP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint n = min((pos[g.x] + 1) / p.block, p.pools), runs = (p.pools + p.each - 1) / p.each;
    device float* s = scores + (ulong)g.x * p.pools;
    device float* b = best + (ulong)g.x * runs;
    if (p.tell != 0) {
        for (uint j = l; j < n; j += 32) {
            if (b[j / p.each] <= LOWEST) s[j] = LOWEST;
        }
        return;
    }
    for (uint r = l; r * p.each < n; r += 32) {
        float a = LOWEST;
        for (uint j = r * p.each; j < min((r + 1) * p.each, n); j++) a = max(a, s[j]);
        b[r] = r == (n - 1) / p.each ? HIGHEST : a;
    }
}

// Attention of T tokens of one sequence over the keys of a window and those of the pools closed by then, each key its own value: out[t, h] = sum_j w_j k_j, w
// the softmax of `scale` (q[t, h] . k_j) over the positions p - W + 1 ..= p of keys [ctx, D] (bf16) and the pools before (p + 1) / block of pools
// [.., D] (f32; none where block is 0), of them, where `chosen`, those whose addend in adds [T, pools] is over LOWEST; and the head's sink, a score that
// attends to nothing. The softmax is a running one over 32 keys at a time, a lane each. Groups (H, T).
struct ClosedP { uint H, D, W, block, pools, chosen, ctx; float scale; };
kernel void kind_attend_closed(device const float* q [[buffer(0)]], device const bfloat* keys [[buffer(1)]], device const float* pools [[buffer(2)]],
                               device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], device const float* sinks [[buffer(5)]],
                               device const float* adds [[buffer(6)]], constant ClosedP& p [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
                               uint l [[thread_index_in_simdgroup]]) {
    uint h = g.x, t = g.y, at = min(pos[t], p.ctx - 1), tall = (p.D + 31 - l) / 32;
    uint first = reads_from(at, p.W), near = at + 1 - first, n = near + (p.block != 0 ? min((at + 1) / p.block, p.pools) : 0);
    device const float* query = q + ((ulong)t * p.H + h) * p.D;
    device const float* add = adds + (ulong)t * p.pools;
    float most = sinks[h], sum = 1.0f, blend[32];
    for (uint k = 0; k < tall; k++) blend[k] = 0.0f;
    for (uint b = 0; b < n; b += 32) {
        uint j = b + l;
        bool seen = j < n && (j < near || p.chosen == 0 || add[j - near] > LOWEST);
        if (!simd_any(seen)) continue;
        float z = 0.0f;
        if (seen && j < near) {
            device const bfloat* key = keys + (ulong)(first + j) * p.D;
            for (uint d = 0; d < p.D; d++) z = fma(query[d], float(key[d]), z);
        } else if (seen) {
            device const float* key = pools + (ulong)(j - near) * p.D;
            for (uint d = 0; d < p.D; d++) z = fma(query[d], key[d], z);
        }
        z *= p.scale;
        float now = max(most, simd_max(seen ? z : LOWEST)), before = exp(most - now), mine = seen ? exp(z - now) : 0.0f;
        sum = sum * before + simd_sum(mine);
        most = now;
        for (uint k = 0; k < tall; k++) blend[k] *= before;
        for (uint i = 0; i < 32; i++) {
            float share = simd_shuffle(mine, i);
            if (share == 0.0f) continue;
            uint o = b + i;
            if (o < near) {
                device const bfloat* value = keys + (ulong)(first + o) * p.D + l;
                for (uint k = 0; k < tall; k++) blend[k] = fma(share, float(value[32 * k]), blend[k]);
            } else {
                device const float* value = pools + (ulong)(o - near) * p.D + l;
                for (uint k = 0; k < tall; k++) blend[k] = fma(share, value[32 * k], blend[k]);
            }
        }
    }
    device float* to = out + ((ulong)t * p.H + h) * p.D + l;
    for (uint k = 0; k < tall; k++) to[32 * k] = blend[k] / sum;
}
