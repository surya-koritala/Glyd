#!/bin/bash
# Streams each prompt's greedy answer (a completion or a chat, as the prompt says; the five likeliest tokens' log-probabilities asked for, as ask.sh
# asks) and prints: the HTTP status, the prompt's tokens, the tokens made, the seconds to the first token's chunk, and the tokens a second after it
# ((made - 1) / (last chunk's time - first chunk's time)). Times are the client's, on the same machine.
# usage: time.sh URL MODEL PROMPTS [NEW] [REPEATS]
set -uo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; NEW=${4:-64}; REP=${5:-2}
echo -e "prompt\trun\thttp\tprompt_tokens\tmade\tfirst_token_s\ttokens_per_s\ttotal_s"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  if [ "$(jq -r .kind <<< "$line")" = chat ]; then
    path=/v1/chat/completions
    req=$(jq -c --arg m "$MODEL" --argjson n "$NEW" '{model:$m,messages:.messages,temperature:0,max_tokens:$n,logprobs:true,top_logprobs:5,stream:true,stream_options:{include_usage:true},seed:0}' <<< "$line")
  else
    path=/v1/completions
    req=$(jq -c --arg m "$MODEL" --argjson n "$NEW" '{model:$m,prompt:.prompt,temperature:0,max_tokens:$n,logprobs:5,stream:true,stream_options:{include_usage:true},seed:0}' <<< "$line")
  fi
  for r in $(seq 1 $REP); do
    t0=$EPOCHREALTIME; first=; last=; usage=; code=
    while IFS= read -r l; do
      case $l in
        HTTP*) code=${l#HTTP } ;;
        data:\ \[DONE\]*) ;;
        data:*) now=$EPOCHREALTIME
                if [[ $l == *'"usage":{'* ]]; then usage=${l#data: }; fi
                if [[ $l == *'"text":"'* || $l == *'"content":"'* || $l == *'"reasoning_content":"'* || $l == *'"reasoning":"'* || $l == *'"token_ids"'* ]]; then [ -z "$first" ] && first=$now; last=$now; fi ;;
      esac
    done < <(curl -sS -N --max-time 1800 -H 'Content-Type: application/json' -d "$req" -w '\nHTTP %{http_code}\n' "$URL$path")
    t1=$EPOCHREALTIME
    pt=$(jq -r '.usage.prompt_tokens // "-"' <<< "${usage:-{\}}"); ct=$(jq -r '.usage.completion_tokens // "-"' <<< "${usage:-{\}}")
    if [ -n "$first" ] && [ "$ct" != - ]; then
      awk -v id="$id" -v r="$r" -v c="$code" -v pt="$pt" -v ct="$ct" -v t0="$t0" -v f="$first" -v l="$last" -v t1="$t1" \
        'BEGIN { printf "%s\t%d\t%s\t%s\t%s\t%.3f\t%s\t%.2f\n", id, r, c, pt, ct, f - t0, (ct > 1 && l > f) ? sprintf("%.2f", (ct - 1) / (l - f)) : "-", t1 - t0 }'
    else
      echo -e "$id\t$r\t$code\t$pt\t$ct\t-\t-\t$(awk -v a=$t0 -v b=$t1 'BEGIN { printf "%.2f", b - a }')"
    fi
  done
done < "$PROMPTS"
