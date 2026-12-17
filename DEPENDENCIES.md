# Dependencies and verification

File locks give relative names, bytes and digests. A 64-character digest is SHA-256. A 40-character digest is the Git blob SHA-1 including its header. Keep all downloaded files at the locations created by the scripts. Downloading is resumable. A digest mismatch stops the pipeline.

### Source and compiled extensions

Skyfall-GS, FlowEdit and the depth rasterizer are included in engine.
Initialize the four pinned dependencies with `git submodule update --init --recursive`.
Check `git submodule status --recursive` against the gitlinks before building.
Run `bash bin/install.sh` to build extensions and prepare camera trajectories.
The generated nadir trajectories have SHA-256 locks in locks/cameras.sha256.
See NOTICE for upstream revisions and component licenses.

| Component | Stage | Source and fixed revision | Size reference |
|---|---|---|---|
| Depth rasterizer (Mip-Splatting) | Both stages, rendering, DSM | jayin92/diff-gaussian-rasterization, edfff19f, with g-truc/glm at 2d4c4b4d | Compiled extension about 2.85 MB |
| simple-knn | Gaussian initialization | camenduru/simple-knn, 60f461f4 | Compiled extension about 2.69 MB |
| Fused SSIM | Training | rahul-goel/fused-ssim, 031f3213 | Compiled extension about 307 KB |
| FlowEdit | IDU image refinement | jayin92/FlowEdit, e0f2e0ad, with local prompt and memory handling | Working checkout about 22 MB |
| MoGe and bundled DINOv2 backbone code | Depth initialization in train.py and depth inference in IDU | jayin92/MoGe, aca893a4 | Working checkout about 5 MB |

The build targets sm_120 using `TORCH_CUDA_ARCH_LIST=12.0`, CUDA 12.8 and the PyTorch cu128 index. Install torch 2.11.0, torchvision 0.26.0 and torchaudio 2.11.0 first. The three CUDA packages require `--no-build-isolation`. The CLIP Python package is pinned to openai/CLIP commit dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1 and needs setuptools below 80 for pkg_resources. OpenCV uses release 5.1.0, wheel build 95. The remaining direct pip versions are in [requirements.txt](requirements.txt).

[Package inventory](locks/packages.tsv) gives distribution versions and installed file bytes from package metadata. PyPI provides these packages except for the cu128 wheels and Git-sourced CLIP named above. The CPU check compares the installed versions.

Geometry uses a clone of the training environment with conda-forge GDAL 3.13.3, PROJ 9.8.1, libjpeg-turbo 3.2.1 and pip plyflatten 0.2.0. The geometry launcher selects this environment's shared libraries, JPEG and PROJ data. Rasterio, pyproj, utm, numba, scipy and open3d are required by the author scorer. Image scoring uses imageio-ffmpeg 0.6.0's Linux FFmpeg 7.0.2 executable (79,826,272 bytes). For CPU imports and the CUDA smoke test see the runbook.

### Model files

Run `python bin/assets.py fetch models`, followed by `python bin/assets.py check models`. The check streams file contents on CPU. For the training and image subsets use `training` and `image`. The identifiers below are Hugging Face repositories except for the two URL-addressed weights. Exact per-file sizes and hashes of the snapshot models are in [models.json](locks/models.json). The other three hashes and download URLs are in [assets.py](bin/assets.py).

| Dependency | Stage and consumer | Revision or content digest | Bytes |
|---|---|---|---:|
| black-forest-labs/FLUX.1-dev | IDU, diffusers 0.30.1 FluxPipeline, two text encoders, tokenizers, scheduler, transformer and VAE | 45d95c497444bbaebe766e1528792fc9158c0c3a, 25 files | 33,746,406,863 |
| Ruicheng/moge-vitl | Both training stages instantiate MoGe, IDU predicts depth | ad326bfb61facd6c52b5a825bc1e34d7c97d9672, model.pt, SHA-256 da96b09a… | 1,256,823,446 |
| ViT-B/32 | clean-fid 0.1.35, CLIP image features for FID | OpenAI model URL, SHA-256 40d36571… | 353,976,522 |
| openai/clip-vit-large-patch14-336 | CMMD image features | ce19dc912ca5cd21c8a653c79e251e808ccabcd1, two configs and pytorch_model.bin | 1,711,979,154 |
| AlexNet | torchvision backbone of pyiqa LPIPS | download.pytorch.org, SHA-256 7be5be79… | 244,408,911 |
| LPIPS v0.1 Alex | pyiqa 0.1.15.post2 learned calibration | chaofengc/IQA-PyTorch-Weights, SHA-256 df73285e… | 6,009 |

FID uses clean-fid's `clip_vit_b_32` backend. PSNR and SSIM use pyiqa functions. Those metrics require no additional Inception or learned metric weights. Generate the two prompt embeddings on the receiver's GPU. The loader checks model revision, prompt hashes, dtype, tensor finiteness and library versions.

### Public inputs

Run `python bin/assets.py fetch data` then `python bin/assets.py check data`. Model snapshots and the two dataset file lists pin exactly the four scenes. Training can rewrite points3D.ply, so the loader creates private copies for each stage and links read-only input directories. ENU origin files are reconstructed from Table 5. Their byte hashes are in [origins.sha256](locks/origins.sha256).

| Source | Use | Revision | Files and bytes |
|---|---|---|---|
| jayinnn/Skyfall-GS-datasets | Satellite training inputs | 82bcd8ae044afcf3182d335a47d0694ba2b4daa2 | 300 files, 790,775,744 B |
| jayinnn/Skyfall-GS-eval | GES references and author videos | 8bed6a833bf8e95fd99c8ad15622517a0bc68348 | 12 files, 84,743,015 B |
| jayinnn/Skyfall-GS-ply | Author final PLYs, reference assets | cdd48ec6ad5177afba2e57d28ddb86118143009c | 4 files, 847,890,924 B |
| IEEE GRSS DFC2019 Track 3 truth | DSM, metadata and classification masks | SHA-256 per file | See [truth.sha256](locks/truth.sha256) |

Select “Track 3 / Training data / Reference” (Train-Track3-Truth, 37.46 MB) on IEEE DataPort. Supply the distributor’s HTTPS ZIP link in `DFC_TRUTH_URL` and run `python bin/assets.py fetch truth`. Alternatively put the locked files in `data/gt/DFC2019/Track3-Truth/` and run `python bin/assets.py check truth`. Geometry specifically requires the revised CLS_v2 masks for JAX_004 and JAX_260. Stop if the archive lacks them or its bytes differ. [DFC2019 distribution](https://ieee-dataport.org/open-access/data-fusion-contest-2019-dfc2019)
