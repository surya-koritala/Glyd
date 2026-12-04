#!/bin/bash
# Streams each prompt's greedy completion and prints: the HTTP status, the prompt's tokens, the tokens made, the seconds to the first token's chunk,
# and the tokens a second after it ((made - 1) / (last chunk's time - first chunk's time)). Times are the client's, on the same machine.
# usage: time.sh URL MODEL PROMPTS [NEW] [REPEATS]
set -uo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; NEW=${4:-128}; REP=${5:-3}
echo -e "prompt\trun\thttp\tprompt_tokens\tmade\tfirst_token_s\ttokens_per_s"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  req=$(jq -c --arg m "$MODEL" --argjson n "$NEW" '{model:$m,prompt:.prompt,temperature:0,max_tokens:$n,stream:true,stream_options:{include_usage:true},seed:0}' <<< "$line")
  for r in $(seq 1 $REP); do
    t0=$EPOCHREALTIME; first=; last=; usage=; code=
    while IFS= read -r l; do
      case $l in
        HTTP*) code=${l#HTTP } ;;
        data:\ \[DONE\]*) ;;
        data:*) now=$EPOCHREALTIME
                if [[ $l == *'"usage":{'* ]]; then usage=${l#data: }; fi
                if [[ $l == *'"text":"'* || $l == *'"token_ids"'* ]]; then [ -z "$first" ] && first=$now; last=$now; fi ;;
      esac
    done < <(curl -sS -N --max-time 600 -H 'Content-Type: application/json' -d "$req" -w '\nHTTP %{http_code}\n' "$URL/v1/completions")
    pt=$(jq -r '.usage.prompt_tokens // "-"' <<< "${usage:-{\}}"); ct=$(jq -r '.usage.completion_tokens // "-"' <<< "${usage:-{\}}")
    if [ -n "$first" ] && [ "$ct" != - ]; then
      awk -v id="$id" -v r="$r" -v c="$code" -v pt="$pt" -v ct="$ct" -v t0="$t0" -v f="$first" -v l="$last" \
        'BEGIN { printf "%s\t%d\t%s\t%s\t%s\t%.4f\t%s\n", id, r, c, pt, ct, f - t0, (ct > 1 && l > f) ? sprintf("%.1f", (ct - 1) / (l - f)) : "-" }'
    else
      echo -e "$id\t$r\t$code\t$pt\t$ct\t-\t-"
    fi
  done
done < "$PROMPTS"
