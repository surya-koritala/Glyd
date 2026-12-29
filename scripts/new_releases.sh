#!/usr/bin/env bash
# The daily check of new releases (ci.yml's nightly job `new-releases`): every model the organisations of .github/release-orgs.txt created on the
# Hugging Face Hub in the last DAYS days, taken in by `glyd-engine intake` (its config.json and its safetensors' headers, read by HTTP ranges: no
# weights are downloaded), written to OUT as Markdown: each release recognised by its own builder, recognised generically (from its files: no
# builder takes its type), or refused with what kept it from being recognised. Then two sections more:
#   - the recorded releases (glyd-engine/tests/fixtures/headers) whose files moved on the Hub since their headers were recorded, each taken in again
#     at the Hub's commit, its config.json and its tensors compared with the record's: a release that changes its config is seen the day it does
#     (the records themselves are held to their descriptions on every merge, by `every_recorded_release_describes_or_says_what_it_lacks`);
#   - transformers' new architectures: the model folders its newest release added, and those on its main branch that no release has yet, each with
#     whether a description builder of the engine takes a model type of that name.
# Nothing else is written but NIGHT, where it is given: a line a release taken in, `ORG/NAME`, the day it was created and its outcome (builder, generic,
# refused, gated, unread), tab-separated, which `cargo xtask day0 add` puts into the day-0 record (ci.yml's job new-releases; xtask/src/day0.rs).
#
#   scripts/new_releases.sh ENGINE DAYS OUT [NIGHT]
#
# ENGINE is a development build of glyd-engine (intake is a development command). A repository with no safetensors listed (a GGUF's, an adapter's)
# is not taken in; a gated one is said to be gated. At most MAX releases (60) are taken in a run, the newest first.
set -euo pipefail
engine=$1
days=$2
out=$3
# (one order of names for `sort` and `comm`, whatever the machine's language and tools)
export LC_ALL=C
night=${4:-/dev/null}
max=${MAX:-60}
[[ "$days" =~ ^[0-9]+$ && "$max" =~ ^[0-9]+$ ]] || { echo "DAYS and MAX: whole numbers" >&2; exit 2; }
: > "$night"
here=$(cd "$(dirname "$0")/.." && pwd)
orgs="$here/.github/release-orgs.txt"
api=https://huggingface.co/api/models
now=$(date -u +%s)
since=$(date -u -r $((now - days * 86400)) +%Y-%m-%dT%H:%M:%S 2> /dev/null || date -u -d "@$((now - days * 86400))" +%Y-%m-%dT%H:%M:%S)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# `glyd-engine intake ARGS...` into FILE: ten minutes at most, where the system has `timeout` (a repository of very many shards is read header by header).
take_in() {
    local file=$1
    shift
    if command -v timeout > /dev/null; then
        timeout 600 "$engine" intake "$@" > "$file" 2>&1 || true
    else
        "$engine" intake "$@" > "$file" 2>&1 || true
    fi
}

# The recorded releases: each one whose commit on the Hub is not the one its header was recorded at is taken in again at the Hub's commit (its record
# written into the work folder), and its config.json and its tensors (the record's groups: names, types, shapes) are compared with the record's.
recorded() {
    local f repo was id sha gated renamed rec verdict config tensors n=0 same=0 moved=0 unread=0
    : > "$work/recorded.md"
    for f in "$here"/glyd-engine/tests/fixtures/headers/*.json; do
        n=$((n + 1))
        repo=$(jq -r '.repo // empty' "$f")
        was=$(jq -r '.commit // empty' "$f")
        if [ -z "$repo" ] || [ -z "$was" ]; then
            unread=$((unread + 1))
            echo "| $(basename "$f") | | | | | not read: the record names no repository or commit |" >> "$work/recorded.md"
            continue
        fi
        # (a repository renamed on the Hub answers by a redirect to its new name, which is followed and said)
        if ! curl -sfL --retry 3 "$api/$repo?expand[]=sha&expand[]=gated" > "$work/model.json" || ! jq -e .id "$work/model.json" > /dev/null 2>&1; then
            unread=$((unread + 1))
            echo "| [$repo](https://huggingface.co/$repo) | ${was:0:8} | | | | not read: the Hub did not answer (gone, or private) |" >> "$work/recorded.md"
            continue
        fi
        id=$(jq -r '.id' "$work/model.json")
        sha=$(jq -r '.sha // empty' "$work/model.json")
        gated=$(jq -r '.gated' "$work/model.json")
        if [ "$sha" = "$was" ] && [ "$id" = "$repo" ]; then
            same=$((same + 1))
            continue
        fi
        moved=$((moved + 1))
        renamed=""
        [ "$id" = "$repo" ] || renamed="renamed [$id](https://huggingface.co/$id); "
        if [ "$sha" = "$was" ]; then
            echo "| [$repo](https://huggingface.co/$repo) | ${was:0:8} | ${sha:0:8} | same | same | ${renamed}its files are the ones recorded |" >> "$work/recorded.md"
            continue
        fi
        if [ "$gated" != "false" ] && [ "$gated" != "null" ]; then
            echo "| [$repo](https://huggingface.co/$repo) | ${was:0:8} | ${sha:0:8} | | | ${renamed}not read: gated |" >> "$work/recorded.md"
            continue
        fi
        mkdir -p "$work/rec/$n"
        take_in "$work/intake.txt" "$id" --revision "$sha" --record "$work/rec/$n"
        verdict=$(sed -n 's/^Verdict: //p' "$work/intake.txt" | head -n 1)
        rec=$(find "$work/rec/$n" -name '*.json' | head -n 1)
        config="not read" tensors="not read"
        if [ -n "$rec" ]; then
            config=$(cmp -s <(jq -r .config "$f" | jq -S .) <(jq -r .config "$rec" | jq -S .) && echo same || echo changed)
            tensors=$(cmp -s <(jq -S .groups "$f") <(jq -S .groups "$rec") && echo same || echo changed)
        fi
        [ -n "$verdict" ] || verdict="not read: $(tail -n 1 "$work/intake.txt" | cut -c1-200 | sed 's/|/\\|/g')"
        echo "| [$repo](https://huggingface.co/$repo) | ${was:0:8} | ${sha:0:8} | $config | $tensors | ${renamed}$verdict |" >> "$work/recorded.md"
    done
    {
        echo
        echo "## The recorded releases"
        echo
        echo "The releases whose headers the tests hold (\`glyd-engine/tests/fixtures/headers\`): $n; $same as recorded, $moved moved or renamed on the Hub since, $unread not read. Each whose commit moved is taken in again at the Hub's commit, and its config.json and its tensors are compared with the record's; a record is made anew by \`glyd-engine intake ORG/NAME --record glyd-engine/tests/fixtures/headers\`, in a pull request."
        if [ -s "$work/recorded.md" ]; then
            echo
            echo "| Release | Recorded | On the Hub | config.json | Tensors | What loads |"
            echo "| :--- | :--- | :--- | :--- | :--- | :--- |"
            cat "$work/recorded.md"
        fi
    } >> "$out"
}

# transformers' new architectures: the model folders (src/transformers/models) of its newest release that the last release of the minor before it lacks,
# and those of its main branch that no release has yet (an architecture is there first, often on its release day), each said with whether a description
# builder of the engine takes a model type of that name (src/runtime/describe.rs). Read by git: the tags, and the trees of three commits, no file.
transformers() {
    local tf=https://github.com/huggingface/transformers.git g="$work/transformers" tags latest base
    {
        echo
        echo "## transformers' new architectures"
        echo
    } >> "$out"
    tags=$(git ls-remote --tags --refs "$tf" 'v*' 2> /dev/null | sed 's#.*refs/tags/##' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V || true)
    if [ -z "$tags" ]; then
        echo "Not read: the tags of $tf could not be listed." >> "$out"
        return 0
    fi
    latest=$(tail -n 1 <<< "$tags")
    base=$(grep -v "^${latest%.*}\." <<< "$tags" | tail -n 1 || true)
    if ! git clone -q --depth 1 --filter=blob:none --no-checkout --branch main "$tf" "$g" 2> "$work/git.txt" \
        || ! git -C "$g" fetch -q --depth 1 origin tag "$latest" ${base:+tag "$base"} 2> "$work/git.txt"; then
        echo "Not read: $(tail -n 1 "$work/git.txt")" >> "$out"
        return 0
    fi
    folders() { git -C "$g" ls-tree -d --name-only "$1" src/transformers/models/ | sed 's#.*/##' | sort; }
    named() {
        local d list=""
        while read -r d; do
            if grep -qF "\"$d\"" "$here/glyd-engine/src/runtime/describe.rs"; then
                list+="${list:+, }\`$d\` (a builder takes it)"
            else
                list+="${list:+, }\`$d\` (no builder)"
            fi
        done < "$1"
        echo "${list:-none}"
    }
    if [ -n "$base" ]; then
        comm -13 <(folders "$base") <(folders "$latest") > "$work/released.txt"
        echo "- Release $latest ($(git -C "$g" log -1 --format=%cs "$latest")), against $base: $(named "$work/released.txt")." >> "$out"
    fi
    comm -13 <(folders "$latest") <(folders main) > "$work/main.txt"
    echo "- On main ($(git -C "$g" log -1 --format=%cs main)), in no release yet: $(named "$work/main.txt")." >> "$out"
}

# (each organisation's newest repositories, those created since then that list safetensors files, newest first over them all)
while read -r org _; do
    [ -z "$org" ] || [ "${org:0:1}" = "#" ] && continue
    curl -sf --retry 3 "$api?author=$org&sort=createdAt&direction=-1&limit=100&expand[]=createdAt&expand[]=safetensors&expand[]=gated" \
        > "$work/list.json" || { echo "$org: the Hub's list could not be read" >&2; continue; }
    jq -r --arg since "$since" '.[] | select(.createdAt >= $since and .safetensors != null) | "\(.createdAt) \(.id) \(.gated)"' "$work/list.json"
done < "$orgs" | sort -r | sed -n "1,${max}p" > "$work/releases.txt"

count=$(wc -l < "$work/releases.txt" | tr -d ' ')
{
    echo "Releases of the organisations in \`.github/release-orgs.txt\` created on the Hugging Face Hub since $since UTC ($days days): $count, each taken in by \`glyd-engine intake\` (its config.json and its safetensors' headers, no weights)."
    echo
} > "$out"
if [ "$count" = 0 ]; then
    echo "None." >> "$out"
    recorded
    transformers
    exit 0
fi

builder=0 generic=0 refused=0 unread=0
: > "$work/rows.md"
: > "$work/details.md"
while read -r created repo gated; do
    day=${created:0:10}
    if [ "$gated" != "false" ] && [ "$gated" != "null" ]; then
        echo "| [$repo](https://huggingface.co/$repo) | $day | not read: gated |" >> "$work/rows.md"
        printf '%s\t%s\tgated\n' "$repo" "$day" >> "$night"
        unread=$((unread + 1))
        continue
    fi
    take_in "$work/intake.txt" "$repo"
    verdict=$(sed -n 's/^Verdict: //p' "$work/intake.txt" | head -n 1)
    case "$verdict" in
        "recognised by its own builder")
            builder=$((builder + 1))
            outcome=builder
            row=$(sed -n 's/^Runs: the support table.s row "\([^"]*\)".*/\1/p; s/^Runs at no level: the support table.s row "\([^"]*\)".*/\1 (at no level)/p' "$work/intake.txt" | head -n 1)
            left=$(sed -n 's/^In the checkpoint, not read by the description: \([0-9]*\) tensor.*/\1/p' "$work/intake.txt" | head -n 1)
            what="recognised by its own builder${row:+ (the row \"$row\")}${left:+; $left of its tensors not read}" ;;
        "recognised generically")
            generic=$((generic + 1))
            outcome=generic
            row=$(sed -n 's/^Runs: the support table.s row "\([^"]*\)".*/\1/p' "$work/intake.txt" | head -n 1)
            what="recognised generically: no builder takes its type, its files are of the class read from them${row:+ (the row \"$row\")}" ;;
        "refused")
            refused=$((refused + 1))
            outcome=refused
            why=$(sed -n 's/^Does not describe: //p' "$work/intake.txt" | head -n 1 | sed 's/, and its files are not recognised without one:.*//' | cut -c1-200)
            what="refused: ${why//|/\\|}"
            # (what kept it from being recognised, each line, below the table; no `head`: it stops reading early, which fails the lines before it on a runner)
            {
                echo "<details><summary>$repo: refused</summary>"
                echo
                echo '```'
                sed -n '/^Does not describe: /p; /^Not recognised from its files either/,/^[A-Z]/p; /^Config keys its family.s builder does not understand/,/^[A-Z]/p' "$work/intake.txt" \
                    | sed '/^No builder takes this model type/d' | sed -n '1,60p' | cut -c1-400
                echo '```'
                echo
                echo "</details>"
                echo
            } >> "$work/details.md" ;;
        *)
            unread=$((unread + 1))
            outcome=unread
            what="not read: $(tail -n 1 "$work/intake.txt" | cut -c1-200 | sed 's/|/\\|/g')" ;;
    esac
    echo "| [$repo](https://huggingface.co/$repo) | $day | $what |" >> "$work/rows.md"
    printf '%s\t%s\t%s\n' "$repo" "$day" "$outcome" >> "$night"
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
recorded
transformers
