#!/usr/bin/env bash
# Small random models of the described layers' row through the run path at penguin (gpu-tests.yml): `logitsmodel CASE DIR --servable`, then
# `serve DIR:penguin` twice, a completion of 8 tokens (200 beside a draft head) each time. This is the path `run`, `serve` and `prepare` take (the level's directory made ready,
# the cache, the load), which the checks that load a model's directory themselves do not: a release with routed experts, a tensor an expert, was
# packed into the cache at penguin and its load then ended at the first expert it asked for, and a dense one was packed again at every start.
# The first start makes what the level needs; the second must find it and pack nothing.
# CASE+head is the case's model with its own draft head, at wren, a lossy level a server loads the head at. The pools its plan makes
# beside the head are made here alone (the checks that load a directory themselves size theirs from the GPU's free memory), and a server at its own
# settings sends the blocks of a conversation, the head's keys among them, to the computer's memory. The start must say that the head guesses, the
# server must be there after the reply, and the reply must be the one that `--no-draft` gives; then so must those of four conversations of several
# turns, which leave the GPU between their turns and come back (tests/clients/turns_check.py).
# Before that such a model is served for one user (`--users 1`), whose memory for conversations is one whole context and the room for the head's guesses,
# and no more: the head must have guessed by the server's own count (/stats), and the reply must be the one that `--no-draft` gives. A model that keeps
# states after each guess is started once more with no place for them: its start must not say that the head guesses.
# CASE+draft is the case's model with a draft model in the release's own draft/, which the level's packed copy does not hold: checked as a head is, and
# CASE+draft1 for a server of one user, without the conversations of several turns. With a head and with a draft model /stats must count the rounds, the tokens
# guessed and the tokens kept, and none of them with `--no-draft`.
# usage: ci_serve_small.sh ENGINE [CASE[+head|+draft|+draft1]...]     env PORT (8353)
set -euo pipefail
E=$1
shift
[ $# -gt 0 ] || set -- granite unlimited-ocr unlimited-ocr-2 mellum cohere2-moe qwen35+head qwen4+head gemma4+draft gemma4+draft1
PORT=${PORT:-8353}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"

# one_user CASE TOKENS CONTEXT plain|places|none: the model served for one user, one reply of TOKENS tokens. `plain`: without the head, the reply that the others must give (`alone`); `places`: the head has
# guessed; `none`: there is no place for the states after a guess, and neither the start nor the count says that the head guesses.
one_user() {
    local c=$1 tokens=$2 ctx=$3 how=$4 log="$tmp/serve-$1-one-$4.log" room=() plain=() server up=0 reply="" words="" guessed="" ok=1
    [ "$how" != plain ] || plain=(--no-draft)
    [ "$how" != none ] || room=(GLYD_ENGINE_GUESS_PLACES=0)
    env ${room[@]+"${room[@]}"} "$E" serve "$tmp/$c:wren" --port "$PORT" --ctx "$ctx" --users 1 ${plain[@]+"${plain[@]}"} > "$log" 2>&1 &
    server=$!
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
        kill -0 "$server" 2> /dev/null || break
        sleep 1
    done
    if [ "$up" = 1 ]; then
        reply=$(curl -sf -H 'Content-Type: application/json' -d '{"prompt":"abc abc","max_tokens":'"$tokens"',"temperature":0,"ignore_eos":true,"return_token_ids":true}' \
            "http://127.0.0.1:$PORT/v1/completions") || true
        words=$(python3 -c 'import json, sys; print(*json.load(sys.stdin)["choices"][0]["token_ids"])' <<< "$reply") || true
        guessed=$(curl -sf "http://127.0.0.1:$PORT/stats" | python3 -c 'import json, sys; print(json.load(sys.stdin)["drafts"]["tokens"])') || true
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    [ "$how" != plain ] || alone=$words
    [ "$(wc -w <<< "$words")" -eq "$tokens" ] || { echo "$c, one user, $how: no reply of $tokens tokens"; ok=0; }
    [ "$words" = "$alone" ] || { echo "$c, one user, $how: the tokens $words, without the draft head $alone"; ok=0; }
    if [ "$how" = places ]; then
        [ "${guessed:-0}" -gt 0 ] || { echo "$c, one user: the draft head guessed nothing in a reply of $tokens tokens"; ok=0; }
        grep -q "with the model's own draft head for every reply" "$log" || { echo "$c, one user: the start does not say that the draft head guesses"; ok=0; }
    else
        [ "${guessed:-1}" = 0 ] || { echo "$c, one user, $how: ${guessed:-no count of} tokens guessed"; ok=0; }
        ! grep -q "with the model's own draft head" "$log" || { echo "$c, one user, $how: the start says that the draft head guesses"; ok=0; }
    fi
    if [ "$ok" = 0 ]; then
        echo "$c at wren through serve for one user, $how: failed"
        tail -40 "$log"
        exit 1
    fi
    echo "ok   $c at wren through serve for one user, $how: $tokens tokens, $guessed guessed"
}

for c in "$@"; do
    head=() level=penguin tokens=8 users=1 ctx=1024
    # (a recurrent model goes on from the states kept at the end of a prompt's piece, 2,048 tokens: its conversations are longer than that)
    [ "${c%+*}" = "$c" ] || head=(--draft-head) level=wren tokens=200 users=4 ctx=4096
    [ "${c%+draft1}" = "$c" ] || users=1
    # (the start names a draft model by the folder it lies in)
    by="the model's own draft head" named="the model's own draft head"
    [ "${c%+draft*}" = "$c" ] || by="the draft model" named=".*$c/draft"
    "$E" logitsmodel "${c%+*}" "$tmp/$c" --servable ${head[@]+"${head[@]}"} > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    if [ "${c%+head}" != "$c" ]; then
        one_user "$c" "$tokens" "$ctx" plain
        one_user "$c" "$tokens" "$ctx" places
        # (a head that guesses in a pass of its own, for a request that runs alone, needs no places)
        if grep -q "places for the states after a guess" "$tmp/serve-$c-one-places.log"; then
            one_user "$c" "$tokens" "$ctx" none
        fi
    fi
    # (a start whose server found every copy back dearer than running the prompt again, which it measures as it starts, says nothing of a conversation that
    # comes back: it is made again, four times at most)
    passed=0 again=0
    for start in 1 1 1 1 1 2 2 2 2 2; do
        [ "$start" -gt "$passed" ] || continue
        log="$tmp/serve-$c-$start.log"
        # (the second start of a model with a head runs without it)
        plain=()
        [ "${#head[@]}" = 0 ] || [ "$start" = 1 ] || plain=(--no-draft)
        "$E" serve "$tmp/$c:$level" --port "$PORT" --ctx "$ctx" --users "$users" ${plain[@]+"${plain[@]}"} > "$log" 2>&1 &
        server=$!
        up=0
        for _ in $(seq 1 150); do
            if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
            kill -0 "$server" 2> /dev/null || break
            sleep 1
        done
        status=0 counted=
        reply=""
        if [ "$up" = 1 ]; then
            reply=$(curl -sf -H 'Content-Type: application/json' -d '{"prompt":"abc abc","max_tokens":'"$tokens"',"temperature":0,"ignore_eos":true,"return_token_ids":true}' \
                "http://127.0.0.1:$PORT/v1/completions") || status=1
            case $reply in *'"completion_tokens":'"$tokens"*) ;; *) status=1 ;; esac
        else
            status=1
        fi
        if [ "${#head[@]}" != 0 ] && [ "$status" = 0 ]; then
            words=$(python3 -c 'import json, sys; print(*json.load(sys.stdin)["choices"][0]["token_ids"])' <<< "$reply") || status=1
            # (a conversation's blocks go to the computer's memory once it has ended)
            sleep 1
            curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "$c: the server is not there after its reply"; status=1; }
            if [ "$start" = 1 ]; then
                first=$words
                grep -q "Drafting with $named" "$log" || { echo "$c: the start does not say that $by guesses"; status=1; }
            elif [ "$words" != "$first" ]; then
                echo "$c: with $by the tokens $first, without it $words"
                status=1
            fi
            # (the conversations of several turns)
            [ "$users" = 1 ] || python3 "$(dirname "$0")/../tests/clients/turns_check.py" "http://127.0.0.1:$PORT" "$ctx" "$tmp/turns-$c-$start" || status=$?
            if [ "$start" = 2 ] && [ "$status" = 0 ] && [ "$users" != 1 ] && ! diff "$tmp/turns-$c-1" "$tmp/turns-$c-2"; then
                echo "$c: a reply above with $by (<) is another without it (>)"
                status=1
            fi
            # (what was guessed, as whoever tries it sees it: a server without the head or the draft model counts none)
            counted=$(curl -sf "http://127.0.0.1:$PORT/stats" | python3 -c 'import json, sys; d = json.load(sys.stdin)["drafts"]; print(d["rounds"], d["tokens"], d["kept"])') || status=1
            read -r rounds guessed kept <<< "$counted"
            if [ "$start" = 1 ] && ! { [ "$rounds" -gt 0 ] && [ "$guessed" -ge "$rounds" ] && [ "$kept" -gt 0 ] && [ "$kept" -le "$guessed" ]; }; then
                echo "$c: /stats counts $rounds rounds, $guessed guessed and $kept kept tokens with $by"
                status=1
            elif [ "$start" = 2 ] && [ "$counted" != "0 0 0" ]; then
                echo "$c: /stats counts $rounds rounds, $guessed guessed and $kept kept tokens with --no-draft"
                status=1
            fi
        fi
        # (the second start reads what the first made)
        if [ "$start" = 2 ] && grep -qi "packing" "$log"; then
            echo "$c: the second start packed the model again"
            status=1
        fi
        kill "$server" 2> /dev/null || true
        wait "$server" 2> /dev/null || true
        if [ "$status" = 3 ] && [ "$again" -lt 4 ]; then
            again=$((again + 1))
            echo "     $c at $level through serve, start $start: made again ($again of 4)"
            continue
        fi
        if [ "$status" != 0 ]; then
            echo "$c at $level through serve, start $start: failed (the reply: ${reply:-none})"
            tail -40 "$log"
            exit 1
        fi
        echo "ok   $c at $level through serve, start $start: $tokens tokens${counted:+, drafts $counted}$([ "$again" = 0 ] || echo ", at the $((again + 1)). try")"
        passed=$start again=0
    done
done
