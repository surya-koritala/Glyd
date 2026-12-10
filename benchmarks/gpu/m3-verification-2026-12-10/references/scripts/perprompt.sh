#!/bin/bash
# Per prompt, over the places compared as stats.sh counts them: the number of log-probabilities compared, their mean and largest absolute difference.
# usage: perprompt.sh A B
set -euo pipefail
A=$1; B=$2
jq -rn --slurpfile ag "$A.gen.jsonl" --slurpfile bg "$B.gen.jsonl" '
  def firstdiff($x; $y): ([range(0; [($x|length), ($y|length)] | min) | select($x[.] != $y[.])] | first);
  def lp($row; $t): ([$row[] | select(.[0] == $t) | .[1]] | first) // null;
  $ag[] as $a | ($bg[] | select(.id == $a.id)) as $b
  | firstdiff($a.ids; $b.ids) as $d | ([($a.ids|length), ($b.ids|length)] | min) as $m
  | (if $d == null then $m else $d + 1 end) as $n
  | [range(0; $n) as $i | $a.top[$i][] as $t | lp($b.top[$i]; $t[0]) as $q | select($q != null) | (($t[1] - $q) | fabs)] as $ds
  | "\($a.id)\t\($ds|length)\t\(($ds|add)/($ds|length) * 10000 | round / 10000)\t\($ds|max * 10000 | round / 10000)"'
