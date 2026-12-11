#!/bin/bash
# card.sh REF.json CAND.json: the quality card of CAND against REF (REF relabelled as the reference level where it is a lossy level's run, as the
# release records do: a card is taken against penguin), one line
set -u
B=$WORK/bin/glyd-engine
d=$(mktemp -d)
python3 -I - "$1" "$d/ref.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); r["model"]["level"] = "penguin"; json.dump(r, open(sys.argv[2], "w"))
PY
$B quality --card $d/ref.json $2 --level hummingbird --out $d/card.json > /dev/null 2>&1
cp $d/card.json "${2%.json}-card-$(basename ${1%.json}).json"
python3 -I - "$d/card.json" "$1" "$2" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); k = c["kl"]; t = c.get("tasks", {})
by = " ".join(f'{n}={v["mean"]:.3f}' for n, v in k["by_text"].items())
tk = " ".join(f'{n}={v["candidate"]*10:.0f}/{v["reference"]*10:.0f}' for n, v in t.items())
print(f'{sys.argv[3].split("/")[-1]:40s} vs {sys.argv[2].split("/")[-1]:14s} KL {k["mean"]:.4f} max {k["max"]:.2f} top1 {k["top1"]*100:.1f}%  [{by}]  {tk}')
PY
rm -rf $d
