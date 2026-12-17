# 3DStation runbook

Use Bash on Linux from the repository root. Times below are planning estimates for one RTX 5090 and depend on network, CPU and disk. Start each training or scoring step in a fresh output directory. Existing outputs cause a stop. Retain failed logs and checkpoints for inspection.

| Step | Commands | Completion check | Budget and stop conditions |
|---|---|---|---|
| Source | `git submodule update --init --recursive`, then `git submodule status --recursive` | Four entries start with a space and match the gitlinks. | A few minutes. Stop on a missing checkout or revision mismatch. |
| Environment | `bash bin/install.sh`, then `source env.sh` and `bash bin/check_env.sh imports` | The two nadir trajectories and all supplied evaluation orbits pass their hash checks, the env and env_geo Python interpreters exist, tools/ffmpeg is executable and imports print OK. | Allow 20–60 min. For build errors verify nvcc 12.8, compatible C++ compiler, cu128 wheels and arch 12.0. For GDAL import errors check the env_geo shared libraries. |
| Weights | Accept the FLUX.1-dev terms using the recipient's Hugging Face account. Inject its read token into the shell as HF_TOKEN. Run `python bin/assets.py fetch models`, then `unset HF_TOKEN` and `bash bin/check_env.sh cpu`. | Every model verifies by content, followed by check_env cpu OK. | Allow 15–90 min depending on bandwidth. For 401/403 verify access and token. Rerun interrupted transfers. On a hash error identify the listed file before replacing it. |
| Data | `python bin/assets.py fetch data` and `python bin/assets.py check data`. Provide DFC_TRUTH_URL as described in DEPENDENCIES.md. Run `python bin/assets.py fetch truth`. | Four scenes, 300 training files, 12 videos, four PLYs, origin hashes and all required GT hashes pass. | Allow 5–30 min plus time to obtain DFC2019 access. Missing v2 masks or wrong origins block geometry. |
| GPU preflight | `bash bin/check_env.sh gpu` then `python bin/embeddings.py` and `python bin/run.py --dry-run` | CUDA extension loads, small kNN and MoGe forward pass, nonempty runtime/prompts.pt, commands for four scenes. | Allow 2–10 min. Verify the device, VRAM and host RAM on OOM. The encoder script refuses to overwrite a cache. Reuse a known compatible cache. |
| Stage one | `python bin/run.py --step stage1` | For each scene, runs/<scene>/stage1/chkpnt30000.pth, cfg_args, iteration_30000 PLY, fused PLY and manifest.json with exit_code 0. | Allow roughly 0.5–2 h per scene. Inspect train.log at the first failure. |
| Stage two | `python bin/run.py --step stage2` | Each scene has 40k through 80k checkpoints at 10k intervals and a successful manifest. | Allow roughly 2–6 h per scene. If memory is exhausted, inspect mem.jsonl, confirm CPU camera storage, the disk embedding cache and available RAM. Preserve the seed, precision and refinement settings. |
| Image scoring | `python bin/run.py --step image` | Each runs/image/<scene>/eval has status.json with ok true and metrics.csv with five finite scores. Render output has 300 PNGs and one MP4. | Allow 5–20 min per scene. Check the GT filename, FFmpeg and CLIP caches on missing frames or scores. |
| Geometry | `python bin/run.py --step geometry` | For each scene and both iterations, runs/geometry/<scene>/<iteration>/status.json is OK and dsmr_params.json has matches_csv true. | Allow 5–20 min per scene. Stop on missing masks, registration fallback or fewer than 24 valid renders. |
| Summary | `python bin/run.py --step summary` | JSON contains four scenes, both geometry rows per scene and the five image means. | Seconds. Missing rows identify an incomplete step. |

For an uninterrupted run after preflight, `python bin/run.py` executes both training stages and both scorers for each scene. After interruption, use `--scene JAX_214 --step stage2` or the corresponding scene and step to run an outstanding phase. Continue in the same shell after sourcing env.sh. Execute GPU preflight, training and scoring only on the allocated device.
## Editing the pipeline

Change the model and its CUDA rasterizer in engine, and the orchestration in bin.
Edit vendored FlowEdit in place. Keep MoGe, simple-knn, fused-ssim and GLM at
their gitlink revisions. Make dependency updates by reviewing a new upstream
commit. After changes, source env.sh and run the following checks.

```bash
git ls-files -z '*.py' | xargs -0 -r python -m py_compile
git ls-files -z '*.sh' | xargs -0 -r -n1 bash -n
bash bin/check_env.sh imports
python bin/run.py --dry-run
```

On shared servers, user site-packages can shadow pinned distributions.
env.sh exports PYTHONNOUSERSITE=1 and uses a per-checkout HOME. Source it before
running checks or launchers. To select another seed or output directory use
`--seed 1 --output-root runs/seed1` consistently for every phase.
