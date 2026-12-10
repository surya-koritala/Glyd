#!/bin/bash
# Compares two runs of ask.sh, A (the reference) and B, prompt by prompt:
#   the prompt's token ids; the tokens made, place by place (the first place they differ); over the places both engines reached with the same tokens before them
#   (up to and including the first differing place), whether the likeliest token is the same and the largest difference of the log-probabilities of the tokens both list.
#   At the first differing place: each engine's margin between its two likeliest, and the log-probability each gives the other's choice where it lists it.
# usage: compare.sh A B   (the names given to ask.sh)
set -euo pipefail
A=$1; B=$2
jq -rn --slurpfile ai "$A.ids.jsonl" --slurpfile bi "$B.ids.jsonl" --slurpfile ag "$A.gen.jsonl" --slurpfile bg "$B.gen.jsonl" '
  def firstdiff($x; $y): ([range(0; [($x|length), ($y|length)] | min) | select($x[.] != $y[.])] | first) // (if ($x|length) == ($y|length) then null else ([($x|length), ($y|length)] | min) end);
  def lp($row; $t): ([$row[] | select(.[0] == $t) | .[1]] | first) // null;
  "prompt\tprompt_tokens\tprompt_ids_same\ttokens_a\ttokens_b\tfirst_diff\tplaces_compared\tbest_same\tmax_abs_dlogprob\tat_place\ta_margin_at_diff\tb_margin_at_diff\ta_lp_of_b_choice\tb_lp_of_a_choice",
  ( range(0; $ag|length) as $p
    | $ag[$p] as $a | ($bg[] | select(.id == $a.id)) as $b
    | ($ai[] | select(.id == $a.id) | .prompt_ids) as $pa | ($bi[] | select(.id == $a.id) | .prompt_ids) as $pb
    | firstdiff($a.ids; $b.ids) as $d
    | ([($a.ids|length), ($b.ids|length)] | min) as $m
    | (if $d == null then $m else ([$d + 1, $m] | min) end) as $n
    | [range(0; $n) as $i | {i:$i, same:($a.top[$i][0][0] == $b.top[$i][0][0]),
        d:([$a.top[$i][] as $t | lp($b.top[$i]; $t[0]) as $q | select($q != null) | (($t[1] - $q) | fabs)] | max // 0)}] as $rows
    | ($rows | max_by(.d)) as $w
    | [$a.id, ($pa|length), (if $pa == $pb then "yes" else "NO at \(firstdiff($pa; $pb))" end), ($a.ids|length), ($b.ids|length), ($d // "none"), $n,
       "\([$rows[] | select(.same)] | length)/\($n)", ($w.d // 0), ($w.i // "-"),
       (if $d != null and $d < $m then ($a.top[$d][0][1] - ($a.top[$d][1][1] // -1e9)) else "-" end),
       (if $d != null and $d < $m then ($b.top[$d][0][1] - ($b.top[$d][1][1] // -1e9)) else "-" end),
       (if $d != null and $d < $m then (lp($a.top[$d]; $b.ids[$d]) // "not listed") else "-" end),
       (if $d != null and $d < $m then (lp($b.top[$d]; $a.ids[$d]) // "not listed") else "-" end)] | @tsv )'
