#!/bin/zsh
# Render paper/figs/overview.html to assets/teaser_tasks.png (README) and
# paper/figs/tasks.pdf (report Fig. 1) with headless Chrome.
set -e
cd ${0:A:h}
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
"$CHROME" --headless=new --hide-scrollbars --force-device-scale-factor=1 --window-size=2200,1110 \
  --virtual-time-budget=4000 --screenshot="$PWD/../../assets/teaser_tasks.png" "file://$PWD/overview.html"
"$CHROME" --headless=new --virtual-time-budget=4000 --no-pdf-header-footer \
  --print-to-pdf="$PWD/tasks.pdf" "file://$PWD/overview.html"
