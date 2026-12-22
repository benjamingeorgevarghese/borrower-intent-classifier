#!/usr/bin/env bash
# Commit result files from a workflow run, even when another run pushed first.
# Usage: scripts/save_results.sh "commit message" results/a.json results/b.json ...
# The files are set aside, the branch is updated, the files are put back and the
# error report is regenerated from everything now in results/, then pushed.
set -euo pipefail
message="$1"; shift
keep=$(mktemp -d)
for f in "$@"; do [ -f "$f" ] && cp "$f" "$keep/"; done
git checkout -q -- . 2>/dev/null || true
for f in "$@"; do rm -f "$f"; done
git pull -q --ff-only origin "${GITHUB_REF_NAME:-main}"
for f in "$@"; do [ -f "$keep/$(basename "$f")" ] && cp "$keep/$(basename "$f")" "$f"; done
python src/analyze.py
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add "$@" results/error_analysis.md
git diff --cached --quiet && { echo "nothing to save"; exit 0; }
git commit -q -m "$message"
git push -q
