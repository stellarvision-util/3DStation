import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

K = Path(os.environ["K"])
S = K / "engine"
D = K / "data"
BAD = ("DSMR registration failed", "Falling back", "Error rendering camera")


def valid(log, rows):
    return (not any(x.lower() in log.lower() for x in BAD)
            and len(rows) == 1 and int(rows[0]["valid_renders"]) == 24)


def img():
    import cv2
    import eval as author
    real = cv2.VideoCapture
    patch = author.patchify_parallel

    class Capture:
        def __init__(self, name, *args, **kwargs):
            self.name = name
            self.cap = real(name, *args, **kwargs)

        def __getattr__(self, key):
            return getattr(self.cap, key)

        def set(self, key, value):
            ok = self.cap.set(key, value)
            if key == cv2.CAP_PROP_POS_FRAMES:
                print("CAP_PROP_POS_FRAMES", self.name, int(value), ok, flush=True)
            return ok

    def counted(*args, **kwargs):
        n = patch(*args, **kwargs)
        print("PATCH_COUNT", args[1], n, flush=True)
        return n

    cv2.VideoCapture = Capture
    author.patchify_parallel = counted
    sys.argv = [str(S/"eval.py"), *sys.argv[2:]]
    author.main()


def prepare_geo(model, work, args):
    # Author writes PNG and PLY into -m. Give each evaluation its own model view.
    view = work/"model"
    view.mkdir()
    for name in ("cfg_args", f"chkpnt{args.iteration}.pth", "point_cloud"):
        (view/name).symlink_to((model/name).resolve(strict=True))
    (view/"point_cloud"/f"iteration_{args.iteration}/point_cloud.ply").stat()
    source = K/"data/datasets_JAX"/args.scene
    enu = Path("outputs_srtm/enu_observer_latlonalt.json")
    lat, lon, alt = json.loads((source/enu).read_text())
    (work/"origin.json").write_text(json.dumps(dict(origin=args.origin,lat=lat,lon=lon,alt=alt)))


def main():
    if sys.argv[1] == "img_worker":
        img()
        return
    geo = sys.argv[1] == "geo"
    p = argparse.ArgumentParser()
    if geo:
        p.add_argument("model", type=Path)
        p.add_argument("scene")
        p.add_argument("iteration", type=int)
        p.add_argument("--origin", choices=["table5"], default="table5")
        p.add_argument("--size", choices=[512], type=int, default=512)
    else:
        p.add_argument("data", type=Path)
        p.add_argument("--methods", nargs="+")
    p.add_argument("out", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(sys.argv[2:])
    out = args.out.resolve()
    if K not in out.parents or out.exists() or args.out.is_symlink():
        p.error("Output must be new and under project")
    work = out/"work"
    result = out/"metrics.csv"
    log = out/"eval.log"
    if geo:
        model = args.model.resolve(strict=not args.dry_run)
        if K not in model.parents:
            p.error("Only project models")
        camera = "r400_e90_fov60.json"
        truth = D/"gt/DFC2019"
        cmd = [sys.executable, S/"evaluate_gs_geometry.py", "-m", work/"model",
               "--iteration", str(args.iteration), "--scenes", args.scene,
               "--load_from_checkpoints", "--satellite_data_path",
               K/"data/datasets_JAX",
               "--gt_data_path", truth, "--camera_path", S/"camera_path"/camera]
    else:
        cmd = [sys.executable, Path(__file__).resolve(), "img_worker", "--data_dir",
               args.data.resolve(strict=not args.dry_run), "--frame_rate","30","--resolution","1024",
               "--batch_size","64","--temp_dir",work/"temp_frames"]
        if args.methods:
            cmd += ["--methods", *args.methods]
    cmd += ["--output_file", result]
    print(shlex.join(map(str, cmd)), flush=True)
    if args.dry_run:
        return
    out.mkdir(parents=True)
    work.mkdir()
    status = out/"status.json"
    status.write_text(json.dumps(dict(ok=False, cmd=list(map(str,cmd)))))
    if geo:
        (S/"camera_path"/camera).stat()
        prepare_geo(model,work,args)
    with log.open("x") as f:
        subprocess.run(cmd, cwd=work, stdout=f, stderr=subprocess.STDOUT, check=True)
    with result.open() as f:
        rows = list(csv.DictReader(f))
    if geo:
        if not valid(log.read_text(errors="replace"), rows):
            raise RuntimeError("Geometry log or render count failed")
        import dsmr
        crop, = work.glob("tmp_crop_dsm_to_delete_*.tif")
        registered, = work.glob("tmp_crop_rdsm_to_delete_*.tif")
        gt = truth/"Track3-Truth"/(args.scene+"_DSM.tif")
        dx,dy,a,b = map(float,dsmr.compute_shift(str(gt),str(crop),scaling=False))
        match = (dx,dy,a) == tuple(float(rows[0][k]) for k in ("dx_offset","dy_offset","dz_offset"))
        (out/"dsmr_params.json").write_text(json.dumps(dict(dx=dx,dy=dy,a=a,b=b,
            matches_csv=match, before=str(crop), after=str(registered)),allow_nan=False))
        if not match:
            raise RuntimeError("DSMR mismatch")
    else:
        import math
        if not rows or not all(math.isfinite(float(r[k])) for r in rows for k in ("clip_fid","cmmd","psnr","ssim","lpips")):
            raise RuntimeError("Missing image metrics")
    status.write_text(json.dumps(dict(ok=True, cmd=list(map(str,cmd)))))


if __name__ == "__main__":
    main()
