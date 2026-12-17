#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/../env.sh"
cd "$K"
case "${1:-cpu}" in
  cpu|imports)
    export CUDA_VISIBLE_DEVICES=""
    echo "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99  tools/ffmpeg" | sha256sum -c -
    python - <<'PY'
import csv
from importlib.metadata import version
from pathlib import Path
for row in csv.DictReader(Path("locks/packages.tsv").read_text().splitlines(), delimiter="\t"):
    expected = row["version"]
    if row["wheel_build"] != "-":
        expected += "." + row["wheel_build"]
    actual = version(row["distribution"])
    if actual != expected:
        raise SystemExit(f"{row['distribution']} expected {expected}, found {actual}")
print("Package versions verified")
PY
    python -c 'import torch, diffusers, transformers, cleanfid, pyiqa, moge.model; assert (torch.__version__, diffusers.__version__)==("2.11.0+cu128","0.30.1")'
    LD_LIBRARY_PATH="$K/env_geo/lib:$LD_LIBRARY_PATH" LD_PRELOAD="$K/env_geo/lib/libjpeg.so.8" PROJ_DATA="$K/env_geo/share/proj" "$K/env_geo/bin/python" -c 'from osgeo import gdal; import dsmr, plyflatten, utm; assert gdal.__version__=="3.13.3"'
    (cd "$S" && sha256sum --quiet -c "$K/locks/cameras.sha256")
    if [[ ${1:-cpu} == cpu ]]; then python bin/assets.py check models; fi
    ;;
  gpu)
    python - <<'PY'
import torch, diff_gauss, fused_ssim_cuda, simple_knn._C
from moge.model import MoGeModel
assert torch.cuda.get_device_capability() == (12, 0)
pts = torch.rand(128, 3, device="cuda")
assert simple_knn._C.distCUDA2(pts).isfinite().all()
model = MoGeModel.from_pretrained("Ruicheng/moge-vitl").eval().cuda()
with torch.no_grad():
    result = model.infer(torch.rand(3, 256, 256, device="cuda"))
assert result["mask"].any()
PY
    ;;
  *) exit 2 ;;
esac
echo "check_env ${1:-cpu} OK"
