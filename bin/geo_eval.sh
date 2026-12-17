#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/../env.sh"
export LD_LIBRARY_PATH="$K/env_geo/lib:$LD_LIBRARY_PATH"
export LD_PRELOAD="$K/env_geo/lib/libjpeg.so.8${LD_PRELOAD:+:$LD_PRELOAD}"
export PROJ_DATA="$K/env_geo/share/proj" PROJ_LIB="$K/env_geo/share/proj"
if [[ " $* " != *" --dry-run "* && "$2" =~ ^JAX_(004|068|214|260)$ ]]; then
(cd "$K/data/gt/DFC2019/Track3-Truth" && sha256sum --quiet -c "$K/locks/truth.sha256")
fi
exec "$K/env_geo/bin/python" "$K/bin/score.py" geo "$@"
