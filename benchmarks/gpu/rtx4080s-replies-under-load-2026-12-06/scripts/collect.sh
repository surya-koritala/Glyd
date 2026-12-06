#!/bin/bash
# The record's files from the sessions' output (out/ of the work directory): run after every session.
set -uo pipefail
cd ${W:?the work directory on the machine}; O=out; R=record; mkdir -p $R
G=scripts/gaps.py
{
  echo "# group 0 (the 16 short prompts before the file's last one): alone on a new server (b1) against 16 at once on ten new servers (c1 to c10) and as one list (l1)"
  python3 $G $O/b1-alone-0-5-0.json $O/c?-together-0-5-0.json $O/c10-together-0-5-0.json $O/l1-list-0-5-0.json
  for g in 1 2 3; do
    echo "# group $g: alone (g1) against 16 at once on two new servers (g2, g3)$([ $g = 2 ] && echo ' and as one list (h1)')"
    python3 $G $O/g1-alone-$g-5-$((g - 1)).json $O/g2-together-$g-5-$((g - 1)).json $O/g3-together-$g-5-$((g - 1)).json $([ $g = 2 ] && echo $O/h1-list-2-5-0.json)
  done
  echo "# group 0, one request at a time: the second time on the same server (the kept sequence: os0-a's and df-a's third ask) against the first time on a new one (b1)"
  python3 $G $O/b1-alone-0-5-0.json $O/os0-a-alone-0-5-2.json $O/df-a-alone-0-5-2.json
  echo "# group 2, one request at a time: the second time on the same server against the first (h3)"
  python3 $G $O/h3-alone-2-5-0.json $O/h3-alone-2-5-1.json
} > $R/divergences.tsv
{
  echo "# alone on a new server against alone on another, with and without log-probabilities asked"
  python3 $G same $O/b1-alone-0-5-0.json $O/n1-alone-0-0-0.json $O/keep0-a-alone-0-5-0.json $O/os0-a-alone-0-5-0.json $O/bp0-a-alone-0-5-0.json $O/df-a-alone-0-5-0.json
  echo "# 16 at once and as one list, each on a new server, each against each (texts the same of 16); the list's three servers last"
  for a in c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 l1 l2 l3; do
    f=$(ls $O/$a-*-0-5-0.json); printf "%s\t" $a
    for b in c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 l1 l2 l3; do python3 $G same $f $(ls $O/$b-*-0-5-0.json) | sed 's/.*: \([0-9]*\) of.*/\1/' | tr '\n' '\t'; done; echo
  done
  echo "# no log-probabilities asked: 16 at once on a new server (n2) against alone (n1)"
  python3 $G same $O/n1-alone-0-0-0.json $O/n2-together-0-0-0.json
  echo "# a server asked together, then a new server asked the same prompts as one list in the order of the first one's request ids (r10s: with the first two the other way round)"
  for k in 7 8 9 10; do python3 $G same $O/c$k-together-0-5-0.json $O/r$k-list-0-5-0.json; done
  python3 $G same $O/c10-together-0-5-0.json $O/r10s-list-0-5-0.json
  echo "# the request ids of each prompt, in the prompts' order, on the four servers asked together"
  for k in 7 8 9 10; do python3 -c "import json;print('c$k', [int(x['id'].split('-')[-1]) for x in json.load(open('$O/c$k-together-0-5-0.json'))])"; done
  echo "# by the request's place in that order (c10's first two the other way round)"
  python3 scripts/byplace.py $O/b1-alone-0-5-0.json $O/c7-together-0-5-0.json $O/c8-together-0-5-0.json $O/c9-together-0-5-0.json $O/c10-together-0-5-0.json:0,1
  echo "# one server asked many ways one after another (a1): every later ask against its second (alone again); and its first ask against a new server's (b1)"
  python3 $G same $O/a1-alone-0-0-1.json $O/a1-alone-0-5-2.json $O/a1-alone-0-5-14.json $O/a1-together-0-5-3.json $O/a1-together-0-5-6.json $O/a1-together-0-0-7.json $O/a1-list-0-5-9.json $O/a1-list-0-0-12.json
  python3 $G same $O/b1-alone-0-5-0.json $O/a1-alone-0-5-0.json $O/a1-alone-0-0-1.json
  echo "# a new server asked 16 at once twice (a2): the second time against the first"
  python3 $G same $O/a2-together-0-5-0.json $O/a2-together-0-5-1.json
  echo "# group 2 as one list on two new servers (h1, h1b); its first prompt beside other groups' prompts (h2: group 3's, h2b: group 1's)"
  python3 $G same $O/h1-list-2-5-0.json $O/h1b-list-2-5-0.json
  python3 - << 'PY'
import json
g = lambda n: json.load(open("out/%s.json" % n))
h1 = g("h1-list-2-5-0")
for n in ("h2", "h2b"):
    o = g(n + "-list-2-5-0")
    print("%s: the first prompt's tokens the same as in h1: %s; its every listed log-probability the same: %s" % (n, h1[0]["tokens"] == o[0]["tokens"], h1[0]["top"] == o[0]["top"]))
a = g("g1-alone-2-5-1")
for nm, o in (("alone (g1)", a), ("as one list (h1)", h1), ("alone, the second time on one server (h3)", g("h3-alone-2-5-1"))):
    print("group 2's first prompt, step 45, %s: chose %r; %s; the 45 tokens before it the same as alone: %s" % (nm, o[0]["tokens"][45], {k: round(v, 3) for k, v in o[0]["top"][45].items()}, o[0]["tokens"][:45] == a[0]["tokens"][:45]))
print("group 2's first prompt sent as the list's k-th (from 0; p1 to p15, and h1 for 0): the 45 tokens before step 45 the same as alone, the token chosen there, bytes less cache in nats")
for k in range(16):
    o = g("h1-list-2-5-0" if k == 0 else "p%d-list-2-5-0" % k)[0]
    t = o["top"][45]
    print("%d\t%s\t%s\t%.3f" % (k, o["tokens"][:45] == a[0]["tokens"][:45], o["tokens"][45], t["bytes"] - t["cache"]))
for t, al, ot in (("ONE_STEP=0 and KEEP=0, group 2", "h4b-alone-2-5-0", "h4-list-2-5-0"), ("ONE_STEP=0 and KEEP=0, group 3", "h4-alone-3-5-1", "h4b-list-3-5-1"), ("BATCH_PREFILL=0, group 2", "h5b-alone-2-5-0", "h5-list-2-5-0"), ("BATCH_PREFILL=0, group 3", "h5-alone-3-5-1", "h5b-list-3-5-1")):
    x, y = g(al), g(ot)
    print("%s: as one list against alone, each on a new server: %d of 16 replies the same tokens, %d of 16 every listed log-probability the same" % (t, sum(p["tokens"] == q["tokens"] for p, q in zip(x, y)), sum(p["top"] == q["top"] for p, q in zip(x, y))))
PY
} > $R/replies.txt
python3 scripts/flags.py $O $O/b1-alone-0-5-0.json bp0 os0 os0keep0 keep0 df dfkeep0 > $R/switches.tsv
{
  echo "# 16 at once (ten servers) and as one list, against alone"
  python3 scripts/noise.py $O/b1-alone-0-5-0.json $O/c?-together-0-5-0.json $O/c10-together-0-5-0.json $O/l1-list-0-5-0.json
  echo "# one request at a time, the second time on the same server against the first time"
  python3 scripts/noise.py $O/b1-alone-0-5-0.json $O/os0-a-alone-0-5-2.json
} > $R/moves.txt
{
  echo "# the last token of a prompt of 100: in the prompt's pass of 100 rows (d1's pass 24, row 99) against a pass of that one row (the same request again, from the kept sequence: pass 25)"
  python3 scripts/opdiff.py $O/opdump-d1.0 24 99 $O/opdump-d1.0 25 0
  echo "# a prompt of 100 alone (d4's pass 25) against the same prompt beside one row that decodes (d2's pass 25, 101 rows: its rows 1 to 100)"
  for r in 0 99; do python3 scripts/opdiff.py $O/opdump-d4.0 25 $r $O/opdump-d2.0 25 $((r + 1)); done
  echo "of the prompt's 100 rows, those whose every output is the same after every operation: $(for r in $(seq 0 99); do python3 scripts/opdiff.py $O/opdump-d4.0 25 $r $O/opdump-d2.0 25 $((r + 1)); done | grep -c 'every output of the row the same')"
  echo "# the same prompt of 100 alone on two servers (d1's pass 24, d2's pass 24)"
  python3 scripts/opdiff.py $O/opdump-d1.0 24 99 $O/opdump-d2.0 24 99
} > $R/operations.txt
{
  echo "# a prompt pass's time by its rows, ms (three prompts a length, each alone, nothing found in the cache; the server's trace)"
  grep "^sched.*prompts \[" $O/serve-lens.log | sed 's/.*of \([0-9]*\) tokens, \([0-9.]*\) ms.*/\1 \2/' | sort -n | awk '{a[$1]=a[$1]" "$2} END{for(k in a) print k"\t"a[k]}' | sort -n
  echo "# the steps of a server asked 16 at once (c7), without their times: rows that decode, prompts and their tokens"
  grep "^sched" $O/serve-c7.log | sed 's/sched [0-9.]* //; s/step from [0-9.]*: //; s/, [0-9.]* ms//' | uniq -c | sed -n '2,45p'
} > $R/passes.txt
mkdir -p sp && cp $O/sp*.tsv $O/run-sp*.log sp/ && python3 scripts/summarize.py sp | grep -v mixed > $R/speed.tsv
for f in $O/sp*-mixed.mixed.tsv; do echo "# $(basename $f .mixed.tsv)"; cat $f; done > $R/mixed.tsv
grep -v '^$\|^=\|CUDA\|NVIDIA\|license\|Container image' $O/checks.txt > $R/checks.txt
cat $O/refcheck-first.txt $O/refcheck-more.txt | grep -v '^$\|^=\|CUDA\|NVIDIA\|license\|Container image' | cut -c1-700 > $R/refcheck.txt
for f in $(ls -tr $O/run-*.log); do grep "^== [a-z]\|before the requests\|seconds from\|group .* lp\|client rc" $f | cut -c1-330; done > $R/runs.txt
cp $O/pull.log $R/pull.txt
ls -la $R
