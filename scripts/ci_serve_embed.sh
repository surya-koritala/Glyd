#!/usr/bin/env bash
# Embeddings on a small random model made here (gpu-tests.yml): `logitsmodel dense DIR --servable` (the plain dense kind, a character-level
# tokenizer) given sentence-transformers' files (modules.json, 1_Pooling/config.json, a Normalize module), served three ways, each checked by
# tests/clients/embed_check.py: the mean, normalised, through OpenAI's and Ollama's clients (float and base64, a batch against each input alone, a
# request for text refused); the first token's row read in order (two inputs that begin with the same token have the same vector); and the first
# token's row of the same weights with `is_causal: false` in the config (the input read both ways: the two vectors differ). The same weights with a sliding
# window of 64 tokens, read in order: inputs longer than the window and a pass, each vector that of the input's end alone. Then the same weights as a
# reranker (tests/clients/rerank_check.py): sentence-transformers' CrossEncoder files (a mean Pooling, a Dense module of one score, its pairs as query and
# document messages through a chat template), every reranking shape, /score and /classify agreeing; and its scores against the same weights served as an
# embedding model (the mean read both ways), its vector through the Dense module's weights. Then images on the embedding routes: Nemotron 3.5 Embed's
# small model (`logitsmodel retrieval-vl`: its Pixtral tower stage by stage against the CPU reference, then inputs of text, an image and both). No
# release is downloaded.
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

# a copy of the model as an embedding model whose layers all have a sliding window, read in order (Mistral's layout: `sliding_window` a number): NAME WINDOW
windowed() {
    embedding "$1" lasttoken 1 0
    "$PY" - "$tmp/$1/config.json" "$2" << 'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c["model_type"], c["architectures"], c["sliding_window"] = "mistral", ["MistralForCausalLM"], int(sys.argv[2])
# (Qwen's keys of its window, off in the small model's config: left out, as Mistral's configs have none)
for k in ("use_sliding_window", "max_window_layers", "layer_types"):
    c.pop(k, None)
json.dump(c, open(sys.argv[1], "w"))
EOF
}

# a copy of the model as a reranker: NAME (read both ways; the mean, a Dense module of one score and no bias, raw scores; pairs as query and document
# messages through its template)
reranker() {
    cp -r "$tmp/base" "$tmp/$1"
    "$PY" - "$tmp/$1" << 'EOF'
import json, os, random, struct, sys
d = sys.argv[1]
c = json.load(open(os.path.join(d, "config.json")))
c["is_causal"] = False
c["id2label"] = {"0": "LABEL_0"}
json.dump(c, open(os.path.join(d, "config.json"), "w"))
h = c["hidden_size"]
mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.base.modules.dense.Dense"}]
json.dump(mods, open(os.path.join(d, "modules.json"), "w"))
for f in ("1_Pooling", "2_Dense"):
    os.makedirs(os.path.join(d, f), exist_ok=True)
json.dump({"embedding_dimension": h, "pooling_mode": "mean", "include_prompt": True}, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
json.dump({"in_features": h, "out_features": 1, "bias": False, "activation_function": "torch.nn.modules.linear.Identity"},
          open(os.path.join(d, "2_Dense", "config.json"), "w"))
r = random.Random(7)
w = [r.uniform(-1.0, 1.0) for _ in range(h)]
head = json.dumps({"linear.weight": {"dtype": "F32", "shape": [1, h], "data_offsets": [0, 4 * h]}}).encode()
open(os.path.join(d, "2_Dense", "model.safetensors"), "wb").write(struct.pack("<Q", len(head)) + head + struct.pack(f"<{h}f", *w))
json.dump({"model_type": "CrossEncoder", "activation_fn": "torch.nn.modules.linear.Identity", "prompts": {}, "default_prompt_name": None},
          open(os.path.join(d, "config_sentence_transformers.json"), "w"))
json.dump({"modality_config": {"text": {"method": "forward"}, "message": {"method": "forward", "format": "structured"}}},
          open(os.path.join(d, "sentence_bert_config.json"), "w"))
open(os.path.join(d, "chat_template.jinja"), "w").write("query: {{ messages[0]['content'] }}\n\npassage: {{ messages[1]['content'] }}")
EOF
}

# serve DIR, then the check's mode against it (CHECK: the client check, embed_check.py where not given; `ctx`: the context, 2,048 where not set)
served() {
    local c=$1 mode=$2 check=${3:-embed} log="$tmp/serve-$1.log" server up=0 status=0
    "$E" serve "$tmp/$c" --port "$PORT" --ctx "${ctx:-2048}" > "$log" 2>&1 &
    server=$!
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
        kill -0 "$server" 2> /dev/null || break
        sleep 1
    done
    if [ "$up" = 1 ]; then
        if [ "$check" = embed ]; then
            "$PY" "$here/tests/clients/embed_check.py" "$mode" "http://127.0.0.1:$PORT" "${width:-}" || status=1
        else
            "$PY" "$here/tests/clients/rerank_check.py" "$mode" "http://127.0.0.1:$PORT" "$tmp/rerank" "$tmp/scores.json" || status=1
        fi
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
windowed window 64
ctx=8192 width=64 served window window
# (Nemotron 3.5 Embed's small model: its Pixtral tower stage by stage against the CPU reference, then images on the embedding routes)
"$E" logitsmodel retrieval-vl "$tmp/seeing" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
mkdir "$tmp/img"
"$PY" "$here/tests/clients/image_check.py" make "$tmp/img"
"$E" towercheck "$tmp/seeing" "$tmp/img/wide.png" "$tmp/img/tall.png"
served seeing images
echo "embeddings: ok"
reranker rerank
served rerank rerank rerank
embedding pooled mean 0 1
served pooled head rerank
echo "rerankers: ok"
