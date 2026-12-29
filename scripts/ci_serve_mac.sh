#!/usr/bin/env bash
# Small random models through the run path on a Mac's GPU (the Metal job of ci.yml): `logitsmodel CASE DIR --servable`, then `serve DIR:LEVEL` as a person
# starts it, with no --device, at penguin and at a lossy level. This is the path `run` and `serve` take (what the GPU has is asked, the plan, the level's
# packs made and found again, the load, the server), which the Metal backend's own tests, which load a directory themselves, do not. For each: the start
# says that the model runs on the Metal backend, tests/clients/small_check.py's checks pass, the second start of a lossy level packs nothing, and with
# --exact-replies four replies made at once are each the reply alone. Then a model with a kind of layer that Metal does not have: its start says which, in
# one line, that it runs on the processor, and it answers there; and `--device metal` refuses it. Then small models that read images at penguin, held by
# tests/clients/image_check.py as on an NVIDIA GPU, and with --exact-replies, which leaves the tower off; a clip of audio is refused in words.
# usage: ci_serve_mac.sh ENGINE [CASE...]     env PORT (8355), SEEING (the cases of the images' part)
set -euo pipefail
E=$1
shift
[ $# -gt 0 ] || set -- dense granite mellum gemma4 cohere2-moe qwen35 qwen35moe qwen4x glm-dsa kimi deepseek-v41 dory ernie intern
# (a model whose sparse attention is drawn by an entmax: no kernel of it yet)
LACKS=unlimited-ocr-2
SEEING=${SEEING-lfm3-vl granite-vision docling-vl cosmos-vl minicpm-v minicpm-ocr north nemotron-vl ling-vl muse muse-glimmer hy4-vl mistral-vl glm-vl step5-vl dots-vl kimi-vl minimax-vl unlimited-vl}
# (GitHub's Macs have 7 GB, of which less than 5 are free: the 6 GB that a start keeps for the system would refuse the smallest model there)
MARGIN="--host-margin 1"
PORT=${PORT:-8355}
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (the packed copies go with the models: nothing is left in the machine's cache)
export GLYD_CACHE="$tmp/cache"
levels="kestrel linnet wren"
done_=0

# served NAME DIR:LEVEL DEVICE [FLAG...]: the server started with FLAGs, the checks against it, its log in $log; 1 where one failed. DEVICE `eyes`: the
# images' checks on the Metal device; `closed`: those of a model whose tower is left off.
served() {
    local name=$1 model=$2 device=$3 server up=0 status=0 exact="" ctx=1024
    shift 3
    case " $* " in *" --exact-replies "*) exact=exact ;; esac
    case $device in eyes | closed) ctx=2048 ;; esac
    # (Unlimited OCR's crops: up to 3,793 tokens a picture)
    case $name in unlimited-vl*) ctx=8192 ;; esac
    log="$tmp/serve-$name.log"
    # shellcheck disable=SC2086
    "$E" serve "$model" --port "$PORT" --ctx "$ctx" --users 4 $MARGIN "$@" > "$log" 2>&1 &
    server=$!
    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then up=1; break; fi
        kill -0 "$server" 2> /dev/null || break
        sleep 1
    done
    if [ "$up" = 1 ]; then
        # shellcheck disable=SC2086
        case $device in
            eyes) python3 "$here/tests/clients/image_check.py" see "http://127.0.0.1:$PORT" "${model%:*}" deaf || status=1 ;;
            closed) python3 "$here/tests/clients/image_check.py" text "http://127.0.0.1:$PORT" exact || status=1 ;;
            *) python3 "$here/tests/clients/small_check.py" "http://127.0.0.1:$PORT" "$device" $exact || status=1 ;;
        esac
    else
        echo "$name: the server did not come up"
        status=1
    fi
    kill "$server" 2> /dev/null || true
    wait "$server" 2> /dev/null || true
    return "$status"
}

failed() {
    echo "$1"
    tail -40 "$log"
    exit 1
}

n=0 wanted=0
for c in "$@"; do
    "$E" logitsmodel "$c" "$tmp/$c" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    # (each lossy level in turn: three models hold all three; the packer makes no lossy level of these families)
    case $c in
        qwen4x* | glm-* | kimi* | deepseek-* | ernie) lossy="" ;;
        *)
            # shellcheck disable=SC2086
            set -- $levels
            shift $((n % 3))
            n=$((n + 1)) lossy=$1
            ;;
    esac
    # shellcheck disable=SC2086
    set -- penguin $lossy
    wanted=$((wanted + $#))
    for level in "$@"; do
        echo "== $c at $level"
        served "$c-$level" "$tmp/$c:$level" metal || failed "$c at $level: failed"
        grep -q "runs on the Metal backend of the" "$log" || failed "$c at $level: the start does not say that it runs on the Metal backend"
        served "$c-$level-exact" "$tmp/$c:$level" metal --exact-replies || failed "$c at $level with --exact-replies: failed"
        ! grep -qi "packing" "$log" || failed "$c at $level: the second start packed the model again"
        done_=$((done_ + 1))
    done
    rm -rf "${tmp:?}/$c" "$tmp/cache"
done

echo "== $LACKS, on the processor"
"$E" logitsmodel "$LACKS" "$tmp/$LACKS" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
served "$LACKS" "$tmp/$LACKS:penguin" cpu || failed "$LACKS on the processor: failed"
grep "runs on the processor, which is slower: " "$log" || failed "$LACKS: the start does not say why it runs on the processor"
# shellcheck disable=SC2086
if "$E" serve "$tmp/$LACKS:penguin" --port "$PORT" --ctx 1024 $MARGIN --device metal > "$log" 2>&1; then
    failed "$LACKS with --device metal: it was not refused"
fi
seen=0
for c in $SEEING; do
    echo "== $c, with images"
    "$E" logitsmodel "$c" "$tmp/$c" --servable > "$tmp/make.log" 2>&1 || { cat "$tmp/make.log"; exit 1; }
    served "$c" "$tmp/$c:penguin" eyes || failed "$c with images: failed"
    grep -q "runs on the Metal backend of the" "$log" || failed "$c: the start does not say that it runs on the Metal backend"
    grep "^images: " "$log" || failed "$c: the start does not say how it reads images"
    ! grep -q "^images: off" "$log" || failed "$c: images are off"
    served "$c-exact" "$tmp/$c:penguin" closed --exact-replies || failed "$c with --exact-replies: failed"
    grep -q "^images: off with --exact-replies" "$log" || failed "$c: serve --exact-replies did not say that the tower is off"
    seen=$((seen + 1))
    rm -rf "${tmp:?}/$c" "$tmp/cache"
done
echo "ok   $seen small models that read images served on the Mac's GPU"
echo "ok   $done_ starts of small models served on the Mac's GPU, and one on the processor in words"
[ "$done_" = "$wanted" ] && [ "$done_" -gt 0 ]
