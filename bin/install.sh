#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root=$PWD
conda_exe=${CONDA_EXE:-$(command -v conda)}
source env.sh
[[ -x "$CUDA_HOME/bin/nvcc" ]]
"$CUDA_HOME/bin/nvcc" --version | grep 'release 12.8'
[[ -x env/bin/python ]] || "$conda_exe" create -y -p "$root/env" -c conda-forge --override-channels python=3.10.22 pip
py="$root/env/bin/python"
"$py" -m pip install setuptools==78.1.0 wheel
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchaudio==2.11.0+cu128
"$py" -m pip install --no-build-isolation 'clip @ git+https://github.com/openai/CLIP.git@dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1'
opencv_release=5.1.0
opencv_build=95
"$py" -m pip install "opencv-python==${opencv_release}.${opencv_build}" -r requirements.txt
export TORCH_CUDA_ARCH_LIST=12.0
for module in diff-gaussian-rasterization-depth simple-knn fused-ssim; do
  "$py" -m pip install --no-build-isolation "$S/submodules/$module"
done
[[ -x env_geo/bin/python ]] || "$conda_exe" create -y -p "$root/env_geo" --clone "$root/env"
"$conda_exe" install -y -p "$root/env_geo" -c conda-forge --override-channels gdal=3.13.3 proj=9.8.1 libjpeg-turbo=3.2.1
env_geo/bin/python -m pip install plyflatten==0.2.0
ln -sfn "$("$py" -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" tools/ffmpeg
bash bin/cameras.sh
