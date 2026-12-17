import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

K = Path(os.environ["K"])
S = K / "engine"
p = argparse.ArgumentParser()
p.add_argument("stage", choices=["stage1", "stage2"])
p.add_argument("scene")
p.add_argument("seed", type=int)
p.add_argument("checkpoint", nargs="?", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--fused", action="store_true")
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()
second = a.stage == "stage2"
if second != bool(a.checkpoint) or second and a.fused:
    p.error("stage1 SCENE SEED OUT [--fused] or stage2 SCENE SEED CKPT OUT")
out = a.output.resolve()
if K not in out.parents or out.exists() or a.output.is_symlink():
    p.error("Expected a fresh output inside project")
scene = K / "data/datasets_JAX" / a.scene
source = scene if second else scene / "outputs_skew"
os.environ.update(OMP_NUM_THREADS="4", STATION_SEED=str(a.seed),
                  STATION_MEMLOG=str(out / "mem.jsonl"))
cmd = [sys.executable, str(S / "train.py"), "-s", str(source), "-m", str(out)]
if second:
    ck = a.checkpoint.resolve()
    if K not in ck.parents:
        p.error("Expected project checkpoint")
    cmd += ["--start_checkpoint", str(ck), "--iterative_datasets_update"]
    os.environ.update(STATION_FLUX_MODE="embcache", STATION_IDU_OFFLOAD_GS="1")
cmd += "--eval --port 6209 --kernel_size 0.1 --resolution 1 --sh_degree 1 --appearance_enabled".split()
if second:
    cmd += """--lambda_depth 0.0 --lambda_opacity 0.0 --opacity_reset_interval 10000000
    --idu_opacity_reset_interval 5000 --idu_refine --idu_num_samples_per_view 2
    --densify_grad_threshold 0.0002 --datasets_type jax_v1 --idu_num_cams 6
    --idu_use_flow_edit --idu_render_size 1024 --idu_flow_edit_n_min 4 --idu_flow_edit_n_max 10
    --idu_flow_edit_n_max_end 10 --idu_grid_size 3 --idu_grid_width 512 --idu_grid_height 512
    --idu_episode_iterations 10000 --idu_iter_full_train 0 --idu_opacity_cooling_iterations 500
    --lambda_pseudo_depth 0.5 --idu_densify_until_iter 9000 --idu_train_ratio 0.75 --data_device cpu""".split()
else:
    cmd += """--lambda_depth 0 --lambda_opacity 10 --densify_until_iter 21000
    --densify_grad_threshold 0.0001 --lambda_pseudo_depth 0.5 --start_sample_pseudo 1000
    --end_sample_pseudo 21000 --size_threshold 20 --scaling_lr 0.001 --rotation_lr 0.001
    --opacity_reset_interval 3000 --sample_pseudo_interval 10""".split()
commands = [cmd]
if a.fused:
    commands.append([sys.executable, str(S/"create_fused_ply.py"), "-m", str(out),
                     "--output_ply", str(out/"fused"/(a.scene+"_toned_iter_30000.ply")),
                     "--load_from_checkpoints", "--iteration", "30000"])
keys = """K S PATH LD_LIBRARY_PATH PYTHONPATH HOME XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME
TORCH_HOME TMPDIR MPLCONFIGDIR PIP_CACHE_DIR CUDA_HOME CUDA_CACHE_PATH HF_HOME HF_HUB_OFFLINE
HF_TOKEN_PATH HF_HUB_DISABLE_IMPLICIT_TOKEN HF_HUB_DISABLE_TELEMETRY TRANSFORMERS_OFFLINE
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD PYTORCH_CUDA_ALLOC_CONF CUDA_VISIBLE_DEVICES OMP_NUM_THREADS
PYTHONNOUSERSITE PYTHONDONTWRITEBYTECODE GDAL_PAM_ENABLED""".split()
env = {k:v for k,v in os.environ.items() if k in keys or k.startswith("STATION_")}
for line in commands:
    print(shlex.join(line), flush=True)
if a.dry_run:
    sys.exit()
if second and (not ck.is_file() or not Path(env["STATION_EMB_FILE"]).is_file()):
    p.error("Missing checkpoint or prompt cache")
out.mkdir(parents=True)
if a.fused:
    (out/"fused").mkdir()
os.chdir(out)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def source_commit():
    return subprocess.check_output(["git", "-C", K, "rev-parse", "HEAD"], text=True).strip()


manifest = dict(commands=commands, environment=env, start=now(), cwd=str(out),
                source_commit=source_commit(),
                snapshot=Path(env["STATION_SNAPSHOT"]).name,
                nvidia_smi=subprocess.check_output(["nvidia-smi"], text=True))
path = out/"manifest.json"
path.write_text(json.dumps(manifest, indent=2))
rc = 1
try:
    with open("train.log","x") as log:
        for line in commands:
            rc = subprocess.run(line, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                break
except BaseException:
    rc = 1
    raise
finally:
    manifest.update(end=now(), exit_code=rc)
    path.write_text(json.dumps(manifest, indent=2))
sys.exit(rc)
