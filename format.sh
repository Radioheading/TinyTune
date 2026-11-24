#!/usr/bin/env bash
# Format and lint changed Python files (yapf + pylint), adapted from alpa.
set -eo pipefail
builtin cd "$(git rev-parse --show-toplevel)"
files=$(git diff --name-only --diff-filter=ACM origin/main -- '*.py' || true)
[[ -z "$files" ]] && exit 0
yapf --style .style.yapf --in-place $files
pylint --rcfile .pylintrc $files
