#!/bin/bash
# One line for a pair of runs, over all prompts: prompts whose prompt ids are the same, prompts whose made tokens are all the same, and, over the places compared
# (same tokens before them, up to and including the first differing place), how many have the same likeliest token and the differences of the log-probabilities
# of the tokens both list: how many, their mean, median, 99th percentile and largest (absolute, in nats). A prompt whose prompt ids differ is counted in the
# first figure and left out of the others: the engines were not given the same tokens.
# usage: stats.sh A B
set -euo pipefail
A=$1; B=$2
jq -rn --arg a "$(basename $A)" --arg b "$(basename $B)" --slurpfile ai "$A.ids.jsonl" --slurpfile bi "$B.ids.jsonl" --slurpfile ag "$A.gen.jsonl" --slurpfile bg "$B.gen.jsonl" '
  def firstdiff($x; $y): ([range(0; [($x|length), ($y|length)] | min) | select($x[.] != $y[.])] | first);
  def lp($row; $t): ([$row[] | select(.[0] == $t) | .[1]] | first) // null;
  [ $ag[] as $a | ($bg[] | select(.id == $a.id)) as $b
    | ($ai[] | select(.id == $a.id) | .prompt_ids) as $pa | ($bi[] | select(.id == $a.id) | .prompt_ids) as $pb
    | firstdiff($a.ids; $b.ids) as $d | ([($a.ids|length), ($b.ids|length)] | min) as $m
    | (if $d == null then $m else $d + 1 end) as $n
    | {ids:($pa == $pb), all:($d == null and ($a.ids|length) == ($b.ids|length)), places:$n,
       best:([range(0; $n) | select($a.top[.][0][0] == $b.top[.][0][0])] | length),
       ds:[range(0; $n) as $i | $a.top[$i][] as $t | lp($b.top[$i]; $t[0]) as $q | select($q != null) | (($t[1] - $q) | fabs)]} ] as $all
  | [$all[] | select(.ids)] as $r
  | ([$r[].ds[]] | sort) as $s | ($s|length) as $c
  | "\($a) | \($b) | \($r|length)/\($all|length) | \([$r[]|select(.all)]|length)/\($r|length) | \([$r[].best]|add)/\([$r[].places]|add) | \($c) | \(($s|add)/$c) | \($s[($c/2|floor)]) | \($s[($c*0.99|floor)]) | \($s[-1])"'
