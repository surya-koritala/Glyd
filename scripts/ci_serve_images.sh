#!/usr/bin/env bash
# Images on small random models made here (gpu-tests.yml), one for each kind of vision tower: LFM3-VL's
# (the whole image in blocks of patches, gated convolutions and attention, an MLP projector), Granite Vision's (tiles, window projectors,
# rows added before layers of the text model) and MiniCPM-V 4.7's (a thumbnail and slices, the window merge, canvas M-RoPE positions in the
# text), MiniCPM-OCR's (the same tower in the "4x" mode: no window merge, a token a block of 2 x 2 patches, the marks the tokenizer's, the image's
# tokens at their places in the sequence), GLM-5.3's (a product with a bias over patches two frames deep, layers of attention turned by a 2-D rotary with clamped gated MLPs, a
# 2 x 2 convolution and a clamped gated merger; the image padded on a canvas of whole blocks, its tokens between the template's two marks, beside a text
# model of streams), North's (the Qwen-VL tower with deepstack mergers, whose rows are added after the text's first layers; M-RoPE positions of an
# image's rows and columns in a text model of parallel blocks), and Muse Spark's (a learned table resampled to the image, windowed layers turned by a
# 2-D rotary, an adapter; the image's tokens between two marks, at their places in the sequence), and Muse Glimmer's (the same tower beside a dense
# text model), and Hy4's (a learned table resized to the image, layers over the image with no rotary, a merger whose rows end each line with a
# token of their own, M-RoPE positions in a latent attention on four streams), and Mistral Large's (Pixtral's tower: an RMS norm after the patches, attention
# turned by its 2-D rotary on heads of 128, gated SiLU MLPs, Mistral 3's projector; a row of an image's tokens ended by a mark, the last by another, beside
# a latent attention), and Nemotron 3.5's (RADIO's tower: a learned table resized and cut to the image, ten learned rows before the patches, layers over
# the whole image with no rotary, a pixel shuffle's projector with an RMS norm and relu2; the image's tokens between two marks, beside a Mamba-2 hybrid
# text model), and Ling 3's and Intern-S2-Mobius's (the Qwen-VL tower with no deepstack merger, Ling 3's with a projector of its own; Ling 3's image
# positions about the image's own, in the rotary of a latent attention), and Granite Docling's (a page's tiles and the whole page, a connector of two routes
# with rows added before the text's next layers, a router that picks the route before the prompt is made),
# and Cosmos3-Edge's (SigLIP 2's tower at the picture's own grid), Inkling 2's (layer scale, a class row, a resampled table), Step 5's (crops and an overview,
# two convolutions after the layers), dots3.note's (an encoder with routed experts), Kimi's (RMS norms, no biases, the picture's size written before its
# tokens), MiniMax's (attention turned by three axes, two MLPs in a row) and both Unlimited OCR releases' (two encoders in a row over crops and an
# overview; the second's images are pages behind their markers). For each: `logitsmodel CASE DIR --servable` (the release's chat template, the image's tokens, the image processor's settings of the
# small tower), `towercheck` on two pictures (every stage of the tower on this GPU against its CPU reference; MiniCPM-V's on a third, large
# enough to be sliced), then `serve DIR:penguin` and tests/clients/image_check.py: an image's tokens in the prompt against its size and the
# model's settings, the same request twice, a large image, two images, an image in a later turn, a stream, the Anthropic image block and
# Ollama's `images`; for Muse Spark's, clips of audio too (its audio tower on two clips, one resampled from 16 kHz; then `input_audio` and
# `audio_url` parts and Ollama's `images` carrying a clip, a clip's tokens between its marks, MP3 and a clip past its bound refused); and
# `serve --exact-replies`: requests with images, clips and text alone, each the same tokens and log-probabilities by itself and among the others. Then a model that reads text alone (the `granite`
# case): an image is refused in words. No release is downloaded and no picture fetched: the pictures are made by the check and sent as
# data: URLs.
# Then MLX_FORM, the models among them whose text is named as mlx-vlm's conversions are read: each written in that form (`--mlx`) and served, its images
# read by the release's checks and the start saying that they are read.
# usage: ci_serve_images.sh ENGINE     env PORT (8354)
set -euo pipefail
E=$1
PORT=${PORT:-8354}
MLX_FORM="lfm3-vl granite-vision minicpm-v glm-vl intern-vl north muse-glimmer"
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"
mkdir "$tmp/img"
python3 "$here/tests/clients/image_check.py" make "$tmp/img"

# serve DIR, then the check's mode against it
served() {
    local c=$1 mode=$2 log="$tmp/serve-$1.log" server up=0 status=0 ctx=2048 users=2
    shift 2
    # (Unlimited OCR's crops: up to 3,793 tokens a picture)
    case $c in unlimited-vl | unlimited2-vl) ctx=8192 ;; esac
    # (the replies among others: four at a time)
    [ "$mode" = exact ] && users=4
    # (SERVE_FLAGS: more flags of serve, --exact-replies)
    # shellcheck disable=SC2086
    "$E" serve "$tmp/$c:penguin" --port "$PORT" --ctx "$ctx" --users "$users" ${SERVE_FLAGS:-} > "$log" 2>&1 &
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

for c in lfm3-vl granite-vision docling-vl cosmos-vl inkling2-vl step5-vl dots-vl kimi-vl minimax-vl unlimited-vl unlimited2-vl minicpm-v minicpm-ocr glm-vl north muse muse-glimmer hy4-vl mistral-vl nemotron-vl ling-vl intern-vl; do
    echo "== $c"
    "$E" logitsmodel "$c" "$tmp/$c" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    pictures=("$tmp/img/wide.png" "$tmp/img/tall.png")
    # (a reader of slices: a picture it cuts into a thumbnail and slices too)
    case $c in minicpm-v | minicpm-ocr) pictures+=("$tmp/img/large.png") ;; esac
    "$E" towercheck "$tmp/$c" "${pictures[@]}"
    # (Muse Spark's audio tower too: each step on a clip against its CPU reference, one clip at 16 kHz resampled to the tower's 24 kHz first)
    [ "$c" = muse ] && "$E" towercheck "$tmp/$c" "$tmp/img/tone.wav" "$tmp/img/low.wav"
    # (a prompt's rows turned by an image's own positions, angle by angle: Ling 3's in a latent attention, Intern-S2-Mobius's in its full layers,
    # Cosmos3-Edge's in every layer)
    case $c in ling-vl | intern-vl | cosmos-vl) "$E" visioncheck rope "$tmp/$c" "$tmp/img/tall.png" ;; esac
    served "$c" see "$tmp/$c"
    # (the server said what it reads images as)
    grep -q "^images: " "$tmp/serve-$c.log" || { echo "$c: the server did not say it reads images"; tail -40 "$tmp/serve-$c.log"; exit 1; }
    if [ "$c" = muse ]; then
        grep -q "^audio: " "$tmp/serve-$c.log" || { echo "$c: the server did not say it reads audio"; tail -40 "$tmp/serve-$c.log"; exit 1; }
    fi
    # (exact replies: a request with an image or a clip is the same tokens and log-probabilities alone, beside others, arriving while others are answered and
    # asked again; the start says that the mode is on and how images are read)
    SERVE_FLAGS=--exact-replies served "$c" exact "$tmp/$c"
    grep -q "^images: " "$tmp/serve-$c.log" && ! grep -q "^images: off" "$tmp/serve-$c.log" && grep -q "^Exact replies" "$tmp/serve-$c.log" \
        || { echo "$c: serve --exact-replies did not say that it reads images and that the mode is on"; tail -20 "$tmp/serve-$c.log"; exit 1; }
    echo "ok   $c with --exact-replies: replies to images the same alone and among others"
done
mlx=0
for c in $MLX_FORM; do
    echo "== $c, an MLX checkpoint"
    rm -rf "${tmp:?}/$c"
    "$E" logitsmodel "$c" "$tmp/$c" --servable --mlx "$tmp/$c-mlx" > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    served "$c-mlx" see "$tmp/$c"
    log="$tmp/serve-$c-mlx.log"
    if ! grep -q "MLX affine INT4" "$log" || ! grep -q "^images: " "$log" || grep -q "^images: off\|are not read" "$log"; then
        echo "$c: the server did not say that it reads an MLX checkpoint and its images"
        tail -40 "$log"
        exit 1
    fi
    mlx=$((mlx + 1))
    rm -rf "${tmp:?}/$c" "$tmp/$c-mlx"
done
echo "ok   $mlx small models as MLX checkpoints served with images"
echo "== granite (text alone)"
"$E" logitsmodel granite "$tmp/granite" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
served granite text
echo "ok   images through towercheck and serve on the small models"
