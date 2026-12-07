#!/usr/bin/env bash
# Embeddings on a small random model made here (gpu-tests.yml): `logitsmodel dense DIR --servable` (the plain dense kind, a character-level
# tokenizer) given sentence-transformers' files (modules.json, 1_Pooling/config.json, a Normalize module), served three ways, each checked by
# tests/clients/embed_check.py: the mean, normalised, through OpenAI's and Ollama's clients (float and base64, a batch against each input alone, a
# request for text refused); the first token's row read in order (two inputs that begin with the same token have the same vector); and the first
# token's row of the same weights with `is_causal: false` in the config (the input read both ways: the two vectors differ). No release is downloaded.
# usage: ci_serve_embed.sh ENGINE PYTHON     env PORT (8355)
set -euo pipefail
E=$1
PY=$2
PORT=${PORT:-8355}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"
"$E" logitsmodel dense "$tmp/base" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }

# a copy of the model as an embedding model: NAME POOLING NORMALISE BOTH_WAYS
embedding() {
    cp -r "$tmp/base" "$tmp/$1"
    "$PY" - "$tmp/$1" "$2" "$3" "$4" << 'EOF'
import json, os, sys
d, pooling, norm, both = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
c = json.load(open(os.path.join(d, "config.json")))
if both:
    c["is_causal"] = False
json.dump(c, open(os.path.join(d, "config.json"), "w"))
mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]
if norm:
    mods.append({"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"})
json.dump(mods, open(os.path.join(d, "modules.json"), "w"))
os.makedirs(os.path.join(d, "1_Pooling"), exist_ok=True)
json.dump({"embedding_dimension": c["hidden_size"], "pooling_mode": pooling, "include_prompt": True}, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
EOF
}

# serve DIR, then the check's mode against it
served() {
    local c=$1 mode=$2 log="$tmp/serve-$1.log" server up=0 status=0
    "$E" serve "$tmp/$c" --port "$PORT" --ctx 2048 > "$log" 2>&1 &
    server=$!
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
        kill -0 "$server" 2> /dev/null || break
        sleep 1
    done
    if [ "$up" = 1 ]; then
        "$PY" "$here/tests/clients/embed_check.py" "$mode" "http://127.0.0.1:$PORT" || status=1
    else
        echo "$c through serve: it did not come up"
        status=1
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    if [ "$status" != 0 ]; then
        tail -40 "$log"
        exit 1
    fi
}

embedding mean mean 1 0
served mean clients
embedding cls cls 0 0
served cls in-order
embedding both cls 0 1
served both both-ways
echo "embeddings: ok"
