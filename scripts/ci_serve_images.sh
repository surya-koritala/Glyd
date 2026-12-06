#!/usr/bin/env bash
# Images on small random models made here (gpu-tests.yml): the two families whose vision towers are towers of described stages, LFM3-VL's
# (the whole image in blocks of patches, gated convolutions and attention, an MLP projector) and Granite Vision's (tiles, window projectors,
# rows added before layers of the text model). For each: `logitsmodel CASE DIR --servable` (the release's chat template, the image's tokens,
# the image processor's settings of the small tower), `towercheck` on two pictures (every stage of the tower on this GPU against its CPU
# reference), then `serve DIR:penguin` and tests/clients/image_check.py: an image's tokens in the prompt against its size and the model's
# settings, the same request twice, two images, an image in a later turn, a stream, the Anthropic image block and Ollama's `images`; and
# `serve --exact-replies`, which a model that reads images is refused at the start. Then a model that reads text alone (the `granite`
# case): an image is refused in words. No release is downloaded and no picture fetched: the pictures are made by the check and sent as
# data: URLs.
# usage: ci_serve_images.sh ENGINE     env PORT (8354)
set -euo pipefail
E=$1
PORT=${PORT:-8354}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"
mkdir "$tmp/img"
python3 "$here/tests/clients/image_check.py" make "$tmp/img"

# serve DIR, then the check's mode against it
served() {
    local c=$1 mode=$2 log="$tmp/serve-$1.log" server up=0 status=0
    shift 2
    "$E" serve "$tmp/$c:penguin" --port "$PORT" --ctx 2048 --users 2 > "$log" 2>&1 &
    server=$!
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
        kill -0 "$server" 2> /dev/null || break
        sleep 1
    done
    if [ "$up" = 1 ]; then
        python3 "$here/tests/clients/image_check.py" "$mode" "http://127.0.0.1:$PORT" "$@" || status=1
    else
        echo "$c at penguin through serve: it did not come up"
        status=1
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    if [ "$status" != 0 ]; then
        tail -40 "$log"
        exit 1
    fi
}

for c in lfm3-vl granite-vision; do
    echo "== $c"
    "$E" logitsmodel "$c" "$tmp/$c" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    "$E" towercheck "$tmp/$c" "$tmp/img/wide.png" "$tmp/img/tall.png"
    served "$c" see "$tmp/$c"
    # (the server said what it reads images as)
    grep -q "^images: " "$tmp/serve-$c.log" || { echo "$c: the server did not say it reads images"; tail -40 "$tmp/serve-$c.log"; exit 1; }
    # (exact replies are not held for a model that reads images: `serve --exact-replies` ends at its start and says so)
    if timeout 120 "$E" serve "$tmp/$c:penguin" --port "$PORT" --ctx 2048 --users 2 --exact-replies > "$tmp/exact-$c.log" 2>&1; then
        echo "$c: serve --exact-replies did not end with an error"
        exit 1
    fi
    grep -q "exact replies (--exact-replies) are not held for this model: it reads images" "$tmp/exact-$c.log" \
        || { echo "$c: serve --exact-replies did not say why it is refused"; tail -20 "$tmp/exact-$c.log"; exit 1; }
    echo "ok   $c with --exact-replies: refused at the start, in words"
done
echo "== granite (text alone)"
"$E" logitsmodel granite "$tmp/granite" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
served granite text
echo "ok   images through towercheck and serve on the small models"
