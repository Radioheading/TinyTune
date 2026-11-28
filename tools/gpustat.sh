#!/bin/zsh
# usage: tools/gpustat.sh build            compile tools/gpustat.m -> tools/gpustat (no root, nothing installed; links the SDK's libIOReport stub)
#        tools/gpustat.sh [gpustat args]   run it (builds first when missing), e.g.  tools/gpustat.sh --interval 0.5 --seconds 10 --header
# GPU frequency / power / temperature sampler via IOReport (read-only, no sudo).
D=${0:A:h}
build() { xcrun -sdk macosx clang -O2 -fobjc-arc -Wall -Wno-deprecated-declarations -framework Foundation -framework IOKit -lIOReport "$D/gpustat.m" -o "$D/gpustat"; }
[ "$1" = build ] && { build; exit $?; }
[ -x "$D/gpustat" ] && [ "$D/gpustat" -nt "$D/gpustat.m" ] || build || exit 1
exec "$D/gpustat" "$@"
