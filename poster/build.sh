#!/bin/bash
# Build poster/poster.pdf and a low-resolution poster/poster_preview.png.
# Usage: poster/build.sh [PYTHON]   (default ~/inkling_dm/venv_poster/bin/python, needs `pip install typst`)
set -euo pipefail
PY=${1:-$HOME/inkling_dm/venv_poster/bin/python}
cd "$(dirname "$0")/.."
"$PY" - <<'PYEOF'
import typst
typst.compile("poster/poster.typ", output="poster/poster.pdf", root=".")
typst.compile("poster/poster.typ", output="poster/poster_preview.png", root=".", format="png", ppi=40)
PYEOF
