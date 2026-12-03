#!/bin/bash
# The document prompts of the document model's section: plain text, the first bytes of the repository's own documents at the commit measured, cut at a line's end.
# usage: mkprompts_doc.sh REPO_DIR > prompts-doc.jsonl
set -euo pipefail
R=$1
cut_doc() { head -c "$2" "$R/$1" | sed '$d'; }
cut_doc docs/bench.md 900 | jq -Rsc '{id:"doc-200",kind:"completion",prompt:.}'
cut_doc docs/quality.md 8000 | jq -Rsc '{id:"doc-2k",kind:"completion",prompt:.}'
cut_doc docs/serve-api.md 36000 | jq -Rsc '{id:"doc-9k",kind:"completion",prompt:.}'
