#!/usr/bin/env bash
export K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export S="$K/engine" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$K/tools:$K/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$K/tools/media:$S:$S/submodules/FlowEdit:$S/submodules/MoGe"
export HOME="$K/runtime/home" HF_HOME="$K/runtime/hub" TORCH_HOME="$K/runtime/torch"
export XDG_CACHE_HOME="$K/runtime/cache" TMPDIR="$K/runtime/tmp"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_TOKEN_PATH="$K/runtime/unused" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GDAL_PAM_ENABLED=NO STATION_EMB_FILE="$K/runtime/prompts.pt"
export STATION_SNAPSHOT="$HF_HOME/hub/models--black-forest-labs--FLUX.1-dev/snapshots/45d95c497444bbaebe766e1528792fc9158c0c3a"
mkdir -p "$HOME" "$TMPDIR" "$K/tools" "$K/runs"
