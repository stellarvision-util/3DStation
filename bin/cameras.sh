#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/../env.sh"
cd "$S"
for size in 512 1024; do
  out=$(mktemp -d)
  python gen_render_path.py --radius 400 --elevation 90 --fov 60 --height "$size" --width "$size" --output_folder "$out"
  suffix=""
  if [[ $size == 1024 ]]; then suffix=_1024; fi
  mkdir -p camera_path
  mv "$out/r400_e90_fov60.json" "camera_path/r400_e90_fov60${suffix}.json"
  rmdir "$out"
done
sha256sum -c "$K/locks/cameras.sha256"
