#!/usr/bin/env python3
"""slices.py: the patches of an image as MiniCPM-V 4.7's slicing cuts it (the engine's src/vision.rs `sliced_grid`, `best_resize`, `refine_size` and the
bound `Prep::load_slices` sets: crops of at most (9 + 1) x 2 x 448 x 448 pixels), for the record's images; then the most patches an image the engine
takes makes at nine slices, and at any number (a search over sizes, extreme shapes included)."""
import math

S, B, MOST, P = 448, 56, 9, 14
CAP = (MOST + 1) * 2 * S * S


def ed(l, d):
    return max(int(round(l / d)) * d, d)  # (Python's round is half to even, as the processor's)


def best_resize(h, w, up):
    if h * w > S * S or up:
        sh = w / h
        h = math.trunc(S / math.sqrt(sh))
        w = math.trunc(h * sh)
    return ed(h, B), ed(w, B)


def grid(h, w):
    lg, mult = math.log(w / h), min(math.ceil(w * h / (S * S)), MOST)
    if mult <= 1:
        return None
    best, least = (1, 1), float("inf")
    for n in (mult - 1, mult, mult + 1):
        if n == 1 or n > MOST:
            continue
        for r in (r for r in range(1, n + 1) if n % r == 0):
            e = abs(lg - math.log((n // r) / r))
            if e < least or (e == least and r > best[0]):
                best, least = (r, n // r), e
    return best


def crops(h, w):
    g = grid(h, w)
    out = [best_resize(h, w, g is None)]
    if g:
        bh, bw = best_resize(ed(h, g[0]) / g[0], ed(w, g[1]) / g[1], True)
        out += [(bh, bw)] * (g[0] * g[1])
    return g, out


def patches(h, w):
    g, c = crops(h, w)
    px = sum(a * b for a, b in c)
    return g, px // (P * P), px <= CAP


for w, h in [(1024, 768), (1265, 1112), (30000, 15), (35826, 1)]:
    g, n, ok = patches(h, w)
    print(f"{w} x {h}: grid {g}, {n} patches, {n // 16} tokens, taken: {ok}")
best9 = max((patches(h, w)[1], w, h) for h in range(100, 2001) for w in range(h, 2 * h + 1, 3) if patches(h, w)[0] == (3, 3))
print("the most patches at nine slices (3 x 3), images 100 to 2,000 pixels tall and as wide to twice as wide:", best9)
best9 = max((patches(h, w)[1], w, h) for h in range(14, 400) for w in range(h, 40000, 11) if (g := patches(h, w)[0]) and g[0] * g[1] == 9 and patches(h, w)[2])
print("the most patches at nine slices, any shape the engine takes:", best9)
most = max((patches(h, w)[1], w, h) for h in range(1, 260) for w in range(max(h, 14), 90000, 7) if patches(h, w)[2])
print("the most patches of any image the engine takes:", most, "of the bound's", CAP // (P * P))
