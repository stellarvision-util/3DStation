# 3DStation

3DStation trains a 3D Gaussian scene from satellite imagery and sparse geometry.
Stage one fits a scene for 30,000 iterations. Stage two refines it through 80,000
iterations using FlowEdit and MoGe. The pipeline renders an evaluation orbit,
scores its frames, and compares elevation against a reference DSM at both stages.

## Requirements

Use Linux x86-64, Git, Conda, a C++ compiler, CUDA toolkit 12.8 and a compatible
driver. The target configuration is one RTX 5090 with 32 GB VRAM and at least
64 GB host RAM. Reserve storage for two environments, 34 GB of FLUX weights,
scene inputs, checkpoints and rendered frames. Keep the checkout in its final
location because checkpoint configurations contain absolute paths.

## Quick start

Run these commands from the checkout root. Obtain FLUX.1-dev access and the
DFC2019 reference files first. Supply your read token in HF_TOKEN for the gated
download and the distributor's ZIP URL in DFC_TRUTH_URL.

```bash
git submodule update --init --recursive
bash bin/install.sh
source env.sh
bash bin/check_env.sh imports
python bin/assets.py fetch models
unset HF_TOKEN
bash bin/check_env.sh cpu
python bin/assets.py fetch data
python bin/assets.py fetch truth
python bin/run.py --dry-run
bash bin/check_env.sh gpu
python bin/embeddings.py
python bin/run.py --scene JAX_068 --seed 0 --output-root runs
```

## Layout and outputs

Edit training, rendering and geometry code in `engine/`. FlowEdit and the CUDA
rasterizer live under `engine/submodules/`. The `bin/` directory contains
environment setup, data preparation, launchers and scoring. File lists, expected
sizes, revisions and hashes live in `locks/`.

The default examples are JAX_068, JAX_214, JAX_004 and JAX_260. Repeat
`--scene` to choose scenes and use a fresh output directory inside the checkout
for each seed. For another JAX-format scene, supply its two dataset layouts under
`data/datasets_JAX/<scene>/`, its ENU origin, reference video, 300-frame
evaluation orbit under `engine/camera_paths/JAX/<id>/r328_e17_fov20.json`,
and matching DFC-format truth layers. See the example layouts created by
`bin/assets.py`. Run individual phases with `--step`. Each scene writes training
manifests, image metrics and DSM registration results under the output directory.

[Agent runbook](CLAUDE.md) · [Dependency inventory](DEPENDENCIES.md)

## Attribution and terms

3DStation is for academic, non-commercial research and development. It builds
on Skyfall-GS (Lee et al., ECCV 2026). Third-party software, data and weights
remain subject to their respective terms. The depth rasterizer uses the
Gaussian Splatting non-commercial research license. Skyfall-GS includes
Apache-2.0 and additional component notices. FlowEdit uses MIT.
See [NOTICE](NOTICE) for upstream revisions, citation, modifications and licenses.
