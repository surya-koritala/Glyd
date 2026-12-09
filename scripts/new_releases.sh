#!/usr/bin/env bash
# The daily check of new releases (ci.yml's nightly job `new-releases`): every model the organisations of .github/release-orgs.txt created on the
# Hugging Face Hub in the last DAYS days, taken in by `glyd-engine intake` (its config.json and its safetensors' headers, read by HTTP ranges: no
# weights are downloaded), written to OUT as Markdown: each release recognised by its own builder, recognised generically (from its files: no
# builder takes its type), or refused with what kept it from being recognised. Nothing else is written.
#
#   scripts/new_releases.sh ENGINE DAYS OUT
#
# ENGINE is a development build of glyd-engine (intake is a development command). A repository with no safetensors listed (a GGUF's, an adapter's)
# is not taken in; a gated one is said to be gated. At most MAX releases (60) are taken in a run, the newest first.
set -euo pipefail
engine=$1
days=$2
out=$3
max=${MAX:-60}
[[ "$days" =~ ^[0-9]+$ && "$max" =~ ^[0-9]+$ ]] || { echo "DAYS and MAX: whole numbers" >&2; exit 2; }
orgs="$(dirname "$0")/../.github/release-orgs.txt"
api=https://huggingface.co/api/models
now=$(date -u +%s)
since=$(date -u -r $((now - days * 86400)) +%Y-%m-%dT%H:%M:%S 2> /dev/null || date -u -d "@$((now - days * 86400))" +%Y-%m-%dT%H:%M:%S)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# (each organisation's newest repositories, those created since then that list safetensors files, newest first over them all)
while read -r org _; do
    [ -z "$org" ] || [ "${org:0:1}" = "#" ] && continue
    curl -sf --retry 3 "$api?author=$org&sort=createdAt&direction=-1&limit=100&expand[]=createdAt&expand[]=safetensors&expand[]=gated" \
        > "$work/list.json" || { echo "$org: the Hub's list could not be read" >&2; continue; }
    jq -r --arg since "$since" '.[] | select(.createdAt >= $since and .safetensors != null) | "\(.createdAt) \(.id) \(.gated)"' "$work/list.json"
done < "$orgs" | sort -r | head -n "$max" > "$work/releases.txt"

count=$(wc -l < "$work/releases.txt" | tr -d ' ')
{
    echo "Releases of the organisations in \`.github/release-orgs.txt\` created on the Hugging Face Hub since $since UTC ($days days): $count, each taken in by \`glyd-engine intake\` (its config.json and its safetensors' headers, no weights)."
    echo
} > "$out"
[ "$count" = 0 ] && { echo "None." >> "$out"; exit 0; }

builder=0 generic=0 refused=0 unread=0
: > "$work/rows.md"
: > "$work/details.md"
while read -r created repo gated; do
    day=${created:0:10}
    if [ "$gated" != "false" ] && [ "$gated" != "null" ]; then
        echo "| [$repo](https://huggingface.co/$repo) | $day | not read: gated |" >> "$work/rows.md"
        unread=$((unread + 1))
        continue
    fi
    # (ten minutes at most a release, where the system has `timeout`: a repository of very many shards is read header by header)
    if command -v timeout > /dev/null; then
        timeout 600 "$engine" intake "$repo" > "$work/intake.txt" 2>&1 || true
    else
        "$engine" intake "$repo" > "$work/intake.txt" 2>&1 || true
    fi
    verdict=$(sed -n 's/^Verdict: //p' "$work/intake.txt" | head -n 1)
    case "$verdict" in
        "recognised by its own builder")
            builder=$((builder + 1))
            row=$(sed -n 's/^Runs: the support table.s row "\([^"]*\)".*/\1/p; s/^Runs at no level: the support table.s row "\([^"]*\)".*/\1 (at no level)/p' "$work/intake.txt" | head -n 1)
            left=$(sed -n 's/^In the checkpoint, not read by the description: \([0-9]*\) tensor.*/\1/p' "$work/intake.txt" | head -n 1)
            what="recognised by its own builder${row:+ (the row \"$row\")}${left:+; $left of its tensors not read}" ;;
        "recognised generically")
            generic=$((generic + 1))
            row=$(sed -n 's/^Runs: the support table.s row "\([^"]*\)".*/\1/p' "$work/intake.txt" | head -n 1)
            what="recognised generically: no builder takes its type, its files are of the class read from them${row:+ (the row \"$row\")}" ;;
        "refused")
            refused=$((refused + 1))
            why=$(sed -n 's/^Does not describe: //p' "$work/intake.txt" | head -n 1 | sed 's/, and its files are not recognised without one:.*//' | cut -c1-200)
            what="refused: ${why//|/\\|}"
            # (what kept it from being recognised, each line, below the table)
            {
                echo "<details><summary>$repo: refused</summary>"
                echo
                echo '```'
                sed -n '/^Does not describe: /p; /^Not recognised from its files either/,/^[A-Z]/p; /^Config keys its family.s builder does not understand/,/^[A-Z]/p' "$work/intake.txt" \
                    | grep -v '^No builder takes this model type' | head -n 60 | cut -c1-400
                echo '```'
                echo
                echo "</details>"
                echo
            } >> "$work/details.md" ;;
        *)
            unread=$((unread + 1))
            what="not read: $(tail -n 1 "$work/intake.txt" | cut -c1-200 | sed 's/|/\\|/g')" ;;
    esac
    echo "| [$repo](https://huggingface.co/$repo) | $day | $what |" >> "$work/rows.md"
done < "$work/releases.txt"

{
    echo "$builder by their own builder, $generic generically, $refused refused, $unread not read."
    echo
    echo "| Release | Created | What loads |"
    echo "| :--- | :--- | :--- |"
    cat "$work/rows.md"
    echo
    cat "$work/details.md"
} >> "$out"
