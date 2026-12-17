"""Run selected satellite scenes sequentially from the project root."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

root = Path(os.environ["K"])
os.chdir(root)
p = argparse.ArgumentParser()
p.add_argument("--scene", action="append")
p.add_argument("--step", choices=["stage1", "stage2", "image", "geometry", "summary", "all"], default="all")
p.add_argument("--dry-run", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--output-root", type=Path, default=root / "runs")
args = p.parse_args()
runs = args.output_root.resolve()
if root not in runs.parents:
    p.error("Choose an output directory inside the checkout")
os.environ["STATION_RUNS"] = str(runs)
if any(Path(scene).name != scene or scene in ("", ".", "..") for scene in args.scene or []):
    p.error("Expected a single directory name per scene")
scenes = args.scene or ["JAX_068", "JAX_214", "JAX_004", "JAX_260"]

def run(step, argv):
    if args.step not in ("all", step):
        return
    cmd = list(map(str, argv))
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd + (["--dry-run"] if args.dry_run else []), check=True)

for scene in scenes:
    a = runs / scene / "stage1"
    b = a.parent / "stage2"
    launch = [sys.executable, "bin/launch.py"]
    run("stage1", [*launch, "stage1", scene, args.seed, a, "--fused"])
    run("stage2", [*launch, "stage2", scene, args.seed, a/"chkpnt30000.pth", b])
    run("image", [sys.executable, "bin/image.py", scene, runs/"image"/scene])
    for model, n in ((a, 30000), (b, 80000)):
        run("geometry", ["bin/geo_eval.sh", model, scene, n, runs/"geometry"/scene/str(n),
                         "--size", 512, "--origin", "table5"])

if args.step in ("all", "summary") and not args.dry_run:
    summary = {}
    for scene in scenes:
        summary[scene] = {}
        for key, folder in (("image", runs/"image"/scene/"eval"),
                            ("geometry_30000", runs/"geometry"/scene/"30000"),
                            ("geometry_80000", runs/"geometry"/scene/"80000")):
            with (folder/"metrics.csv").open() as f:
                summary[scene][key] = list(csv.DictReader(f))
    metrics = ("clip_fid", "cmmd", "psnr", "ssim", "lpips")
    means = {m: sum(float(summary[s]["image"][0][m]) for s in scenes)/len(scenes) for m in metrics}
    print(json.dumps({"scenes":summary, "image_mean":means}, indent=2, allow_nan=False))
