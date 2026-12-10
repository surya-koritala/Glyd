#!/bin/bash
# The token ids two servers make of the same prompts (tok.sh's outputs): per prompt, both counts and the first place they differ, with the ids around it.
# usage: tokcmp.sh A.tok.jsonl B.tok.jsonl
set -euo pipefail
jq -rn --slurpfile a "$1" --slurpfile b "$2" '
  def firstdiff($x; $y): ([range(0; [($x|length), ($y|length)] | min) | select($x[.] != $y[.])] | first) // (if ($x|length) == ($y|length) then null else ([($x|length), ($y|length)] | min) end);
  "prompt\ttokens_a\ttokens_b\tsame\tfirst_diff\ta_ids_there\tb_ids_there",
  ($a[] as $x | ($b[] | select(.id == $x.id)) as $y | ($x.ids // []) as $p | ($y.ids // []) as $q | firstdiff($p; $q) as $d
   | [$x.id, ($p|length), ($q|length), (if $d == null then "yes" else "NO" end), ($d // "-"),
      (if $d == null then "-" else ($p[([$d-2,0]|max):$d+3] | map(tostring) | join(",")) end),
      (if $d == null then "-" else ($q[([$d-2,0]|max):$d+3] | map(tostring) | join(",")) end)] | @tsv)'
