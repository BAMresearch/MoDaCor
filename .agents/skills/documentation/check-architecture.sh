#!/bin/sh
# Checks docs/architecture.md against the repository. Run from the root:
#   sh .agents/skills/documentation/check-architecture.sh [threshold] [document]
# - A path or glob in backticks (outside code blocks) must match a tracked
#   file or folder, from the root or from a folder boundary; any other name
#   must be the name of a tracked file or occur as a word in the tracked
#   files.
# - The document must name the commit it describes ("Describes commit
#   abc1234"); it warns when more than `threshold` (default 20) commits
#   since then changed files outside docs/, .agents/ and Markdown.
# - Its Mermaid diagrams must parse, when npx is available.
# Exits 1 on a missing name, a missing or unknown commit, or a diagram that
# does not parse; a warning alone exits 0.
#
# The name check is adapted from ArjanCodes/agent-baseline,
# .agents/skills/architecture/check-names.sh at commit 46e832c (2026-12-21).
# Copyright (c) 2026 ArjanCodes, MIT licence:
# LICENSES/ArjanCodes-agent-baseline-MIT.txt in the baseline repository.
threshold=${1:-20}
doc=${2:-docs/architecture.md}
[ -f "$doc" ] || { echo "No $doc: write it from .agents/skills/documentation/templates/architecture.md." >&2; exit 1; }
case $threshold in '' | *[!0-9]*) echo "The threshold is a number of commits." >&2; exit 2 ;; esac
files=$(git ls-files)
status=0
set -f

# Names in backticks, outside fenced code blocks.
names=$(awk '/^[[:space:]]*```/ { fence = !fence; next } !fence' "$doc" |
  grep -oE '`[^` <>]+`' | tr -d '`' | sort -u)
for name in $names; do
  case $name in
  */*)
    # A tracked path, from the root or from any folder boundary
    # (`adapter/app.py`), or a folder holding tracked files; * matches
    # within one path segment.
    re=$(printf '%s' "${name%/}" | sed 's/[][\\.^$+?(){}|]/\\&/g; s/\*/[^\/]*/g')
    printf '%s\n' "$files" | grep -qE -- "(^|/)$re(/.*)?$" || { echo "missing path: $name"; status=1; }
    ;;
  *)
    # The name of a tracked file (`app.py`), or a word in the tracked files.
    printf '%s\n' "$files" | awk -F/ -v n="$name" '$NF == n { found = 1 } END { exit !found }' && continue
    word=$(printf '%s' "$name" | sed -E 's/\(.*$//; s/^[^A-Za-z0-9_]+//; s/[^A-Za-z0-9_]+$//')
    [ -n "$word" ] || continue
    git grep -qwF -- "$word" -- ":!$doc" || { echo "missing name: $name"; status=1; }
    ;;
  esac
done

# The commit it describes, and how far the code has moved since.
commit=$(grep -oE 'Describes commit [0-9a-f]{7,40}' "$doc" | head -n 1 | awk '{ print $3 }')
if [ -z "$commit" ]; then
  echo "No 'Describes commit <hash>' line in $doc."
  status=1
elif ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
  echo "$doc names commit $commit, which this repository does not have."
  status=1
else
  behind=$(git rev-list --count "$commit..HEAD" -- . ':!docs' ':!.agents' ':!*.md')
  echo "$doc describes $commit; $behind commits since then changed code."
  if [ "$behind" -gt "$threshold" ]; then
    echo "warning: more than $threshold commits behind; bring $doc up to date."
  fi
fi

# The Mermaid diagrams.
if grep -q '^```mermaid' "$doc"; then
  if ! command -v npx >/dev/null 2>&1; then
    echo "No npx to check the Mermaid diagrams: keep to plain syntax (no HTML in labels, quote labels with brackets or parentheses)."
  else
    out=$(mktemp -d)
    # In CI (Ubuntu 23.10 and later) Chromium cannot use its sandbox; the
    # document rendered is the repository's own.
    set --
    if [ -n "${CI:-}" ]; then
      printf '{"args": ["--no-sandbox"]}\n' >"$out/puppeteer.json"
      set -- -p "$out/puppeteer.json"
    fi
    if ! npx -y @mermaid-js/mermaid-cli "$@" -i "$doc" -o "$out/out.md" </dev/null >"$out/log" 2>&1; then
      tail -n 20 "$out/log"
      echo "A Mermaid diagram does not parse, or mermaid-cli could not run."
      status=1
    fi
    rm -rf "$out"
  fi
fi
exit "$status"
