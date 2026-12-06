#!/usr/bin/env python3
"""How far the same step's log-probabilities move between two runs, while the replies still agree.

usage: noise.py ALONE.json OTHER.json [OTHER.json ...]

Over every step at which the two replies have had the same tokens so far (the step itself included, whatever it chose): the gap between the two
tokens that are likeliest alone, in OTHER less in ALONE. Its values are counted (the logits are bf16, so the gaps move by whole steps of their
grid: 0.125 nat where the logits are between 16 and 32), and the steps where the choice changed.
"""
import collections, json, sys

alone = json.load(open(sys.argv[1]))
moves, steps, flips, exact, exact_flips, one, one_flips = collections.Counter(), 0, 0, 0, 0, 0, 0
for p in sys.argv[2:]:
    for x, y in zip(alone, json.load(open(p))):
        for t in range(min(len(x["tokens"]), len(y["tokens"]))):
            if x["tokens"][:t] != y["tokens"][:t]:
                break
            a = sorted(x["top"][t], key=x["top"][t].get, reverse=True)[:2]
            if a[0] not in y["top"][t] or a[1] not in y["top"][t]:
                moves["one of the two not among the other run's five"] += 1
                steps += 1
                continue
            ga, go = x["top"][t][a[0]] - x["top"][t][a[1]], y["top"][t][a[0]] - y["top"][t][a[1]]
            moves[round(go - ga, 4)] += 1
            steps += 1
            f = x["tokens"][t] != y["tokens"][t]
            flips += f
            if ga < 0.01:
                exact += 1
                exact_flips += f
            elif ga < 0.13:
                one += 1
                one_flips += f
print("%d steps with the same tokens before them, %d files; the choice changed at %d (%.2f%% of steps)" % (steps, len(sys.argv) - 2, flips, 100.0 * flips / steps))
print("the gap alone was 0 (the two likeliest the same bf16 value) at %d steps, of which the choice changed at %d; one step of the grid at %d, changed at %d" % (exact, exact_flips, one, one_flips))
print("the gap's change (nats: steps):", ", ".join("%s: %d" % (k, v) for k, v in sorted(moves.items(), key=lambda kv: str(kv[0]))))
z = sum(v for k, v in moves.items() if k == 0)
print("unchanged at %d of %d steps (%.1f%%)" % (z, steps, 100.0 * z / steps))
