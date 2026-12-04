#!/bin/bash
# What of a session's answers the record keeps: that runs a and b are the same files (the token ids fed, the tokens made and their log-probabilities),
# run a's tokens with the log-probabilities to four places (LEVEL.gen.jsonl), the prompts' token counts, the texts, and the cache's counters.
# usage: reduce.sh LEVEL
set -euo pipefail
W=${W:?the work directory of this record on the machine}
lv=$1
cmp $W/out/$lv-a.ids.jsonl $W/out/$lv-b.ids.jsonl && cmp $W/out/$lv-a.gen.jsonl $W/out/$lv-b.gen.jsonl && echo "$lv: runs a and b are the same"
jq -c '{id, finish, ids, top:[.top[] | map([.[0], (.[1] * 10000 | round / 10000)])]}' $W/out/$lv-a.gen.jsonl > $W/out/$lv.gen.jsonl
jq -c '{id, prompt_tokens:(.prompt_ids | length)}' $W/out/$lv-a.ids.jsonl > $W/out/$lv.prompt-tokens.jsonl
jq -c '{id, finish:.reply.choices[0].finish_reason, text:(.reply.choices[0].text // .reply.choices[0].message.content // ""),
        reasoning:(.reply.choices[0].message.reasoning_content // .reply.choices[0].message.reasoning // "")}' $W/out/$lv-a.raw.jsonl > $W/out/$lv.text.jsonl
bash $W/s/cache.sh $W/out/$lv.stats?.json > $W/out/$lv.cache.tsv
