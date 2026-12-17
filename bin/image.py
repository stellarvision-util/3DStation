import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

K = Path(__file__).resolve().parents[1]
S = K / "engine"
RUNS = Path(os.environ.get("STATION_RUNS", K / "runs")).resolve()
STEM = "r328_e17_fov20"


def inputs(scene):
    gt = K / "data/data_eval_JAX" / scene / "GT"
    cam = S / "camera_paths/JAX" / scene.split("_", 1)[-1] / (STEM + ".json")
    return gt, cam


def output(parser, args, folder, leaf):
    out = RUNS / folder / leaf
    if args.output not in (out.relative_to(K), out):
        parser.error(f"Expected {out.relative_to(K)}")
    if out.exists() or any(p.is_symlink() for p in (RUNS, out.parent, out)):
        parser.error(f"Existing or linked output: {out}")
    if os.environ.get("K") != str(K):
        parser.error("Source env.sh first")
    return out


def model_files(model, t):
    files = [model / name for name in
             ("cfg_args", f"chkpnt{t}.pth", f"point_cloud/iteration_{t}/point_cloud.ply")]
    for item in files:
        if not item.is_file():
            raise FileNotFoundError(item)
    return files


def link_view(view, files):
    view.mkdir()
    for item in files[:2]:
        (view / item.name).symlink_to(item)
    (view / "point_cloud").symlink_to(files[2].parents[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    out = output(p, args, "image", args.scene)
    t = "80000"
    model = RUNS / args.scene / "stage2"
    if not args.dry_run:
        files = model_files(model, t)
    stem = STEM
    gt, cam = inputs(args.scene)
    if not args.dry_run and (not cam.is_file() or list(gt.glob("*.mp4")) != [gt / (args.scene + "_lower_merged.mp4")]
            or not (K / "tools/ffmpeg").is_file()):
        p.error("Missing camera, unique GT or ffmpeg")
    os.environ["PATH"] = str(K / "tools") + os.pathsep + os.environ["PATH"]
    view = out / "model"
    render = [sys.executable, S / "render_video.py", "-m", view, "--load_from_checkpoints",
              "--iteration", t, "--camera_path", cam, "--save_images"]
    score = [K / "bin/img_eval.sh", out / "data", out / "eval", "--methods", "stage2"]
    for cmd in (render, score):
        print(shlex.join(map(str, cmd)), flush=True)
    if args.dry_run:
        subprocess.run([*score, "--dry-run"], check=True)
        return
    out.mkdir(parents=True)
    link_view(view, files)
    with (out / "render.log").open("x") as log:
        subprocess.run(render, cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT)
    video = view / f"video/ours_{t}" / (stem + ".mp4")
    frames = video.parent / (stem + "_frames")
    if not video.is_file() or {x.name for x in frames.glob("*.png")} != {f"{i:05d}.png" for i in range(300)}:
        raise ValueError("Expected mp4 and 300 numbered PNGs")
    data = out / "data" / args.scene
    (data / "stage2").mkdir(parents=True)
    (data / "GT").symlink_to(gt)
    (data / "stage2" / video.name).symlink_to(video)
    subprocess.run(score, cwd=out, check=True)


if __name__ == "__main__":
    main()
