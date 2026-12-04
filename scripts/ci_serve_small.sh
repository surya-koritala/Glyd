#!/usr/bin/env bash
# Small random models of the described layers' row through the run path at penguin (gpu-tests.yml): `logitsmodel CASE DIR --servable`, then
# `serve DIR:penguin` twice, a completion of 8 tokens each time. This is the path `run`, `serve` and `prepare` take (the level's directory made ready,
# the cache, the load), which the checks that load a model's directory themselves do not: a release with routed experts, a tensor an expert, was
# packed into the cache at penguin and its load then ended at the first expert it asked for, and a dense one was packed again at every start.
# The first start makes what the level needs; the second must find it and pack nothing.
# usage: ci_serve_small.sh ENGINE [CASE...]     env PORT (8353)
set -euo pipefail
E=$1
shift
[ $# -gt 0 ] || set -- granite unlimited-ocr unlimited-ocr-2 mellum cohere2-moe
PORT=${PORT:-8353}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"
for c in "$@"; do
    "$E" logitsmodel "$c" "$tmp/$c" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    for start in 1 2; do
        log="$tmp/serve-$c-$start.log"
        "$E" serve "$tmp/$c:penguin" --port "$PORT" --ctx 1024 --users 1 > "$log" 2>&1 &
        server=$!
        up=0
        for _ in $(seq 1 150); do
            if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
            kill -0 "$server" 2> /dev/null || break
            sleep 1
        done
        status=0
        reply=""
        if [ "$up" = 1 ]; then
            reply=$(curl -sf -H 'Content-Type: application/json' -d '{"prompt":"abc abc","max_tokens":8,"temperature":0,"ignore_eos":true}' \
                "http://127.0.0.1:$PORT/v1/completions") || status=1
            case $reply in *'"completion_tokens":8'*) ;; *) status=1 ;; esac
        else
            status=1
        fi
        # (the second start reads what the first made)
        if [ "$start" = 2 ] && grep -qi "packing" "$log"; then
            echo "$c: the second start packed the model again"
            status=1
        fi
        kill "$server" 2> /dev/null || true
        wait "$server" 2> /dev/null || true
        if [ "$status" != 0 ]; then
            echo "$c at penguin through serve, start $start: failed (the reply: ${reply:-none})"
            tail -40 "$log"
            exit 1
        fi
        echo "ok   $c at penguin through serve, start $start: 8 tokens"
    done
done
