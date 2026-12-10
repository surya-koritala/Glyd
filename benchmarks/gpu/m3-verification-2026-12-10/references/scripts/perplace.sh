#!/bin/bash
# One prompt, place by place up to the first differing place: each engine's likeliest token and its log-probability, the margin to its second,
# and the largest absolute difference of the log-probabilities of the tokens both list.
# usage: perplace.sh A B PROMPT_ID
set -euo pipefail
A=$1; B=$2; P=$3
jq -rn --arg p "$P" --slurpfile ag "$A.gen.jsonl" --slurpfile bg "$B.gen.jsonl" '
  def lp($row; $t): ([$row[] | select(.[0] == $t) | .[1]] | first) // null;
  ($ag[] | select(.id == $p)) as $a | ($bg[] | select(.id == $p)) as $b
  | ([range(0; [($a.ids|length), ($b.ids|length)] | min) | select($a.ids[.] != $b.ids[.])] | first) as $d
  | "place\ta_best\ta_lp\ta_margin\tb_best\tb_lp\tb_margin\tmax_abs_dlogprob",
    (range(0; ($d // 63) + 1) as $i
     | [$i, $a.top[$i][0][0], ($a.top[$i][0][1]*1000|round/1000), (($a.top[$i][0][1] - $a.top[$i][1][1])*1000|round/1000),
        $b.top[$i][0][0], ($b.top[$i][0][1]*1000|round/1000), (($b.top[$i][0][1] - $b.top[$i][1][1])*1000|round/1000),
        ([$a.top[$i][] as $t | lp($b.top[$i]; $t[0]) as $q | select($q != null) | (($t[1] - $q) | fabs)] | max * 1000 | round / 1000)] | @tsv)'
