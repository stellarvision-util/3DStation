#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/../env.sh"
exec python "$K/bin/score.py" img "$@"
