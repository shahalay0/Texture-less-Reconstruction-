#!/usr/bin/env bash
set -e
ENV=tl2dgs
PROJ=$HOME/textureless-recon
REPO=$PROJ/third_party/2d-gaussian-splatting

echo "== 1. GPU check =="
if ! nvidia-smi > /dev/null 2>&1; then echo "STOP: GPU not visible (nvidia-smi failed). Send me this log."; exit 1; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== 2. Location check =="
if grep -qi microsoft /proc/version; then
  echo "Running in WSL2"
  case "$PWD" in /mnt/*) echo "STOP: you are on a Windows drive. Run 'cd ~' and try again."; exit 1;; esac
else echo "Running in native Linux"; fi
df -h "$HOME" | tail -1

echo "== 3. Basic tools =="
sudo apt-get update -y -qq
sudo apt-get install -y -qq git wget build-essential ninja-build
GCC_MAJOR=$(gcc -dumpversion | cut -d. -f1)
echo "gcc version: $GCC_MAJOR"
if [ "$GCC_MAJOR" -gt 11 ]; then
  echo "gcc too new for CUDA 11.8, installing gcc-11"
  sudo apt-get install -y -qq gcc-11 g++-11
  export CC=gcc-11 CXX=g++-11 NVCC_CCBIN=g++-11
fi

echo "== 4. Conda =="
if ! command -v conda > /dev/null 2>&1; then
  if [ -x "$HOME/miniconda3/bin/conda" ]; then echo "Found Miniconda, activating"
  else
    echo "Installing Miniconda"
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
    bash /tmp/mc.sh -b -p "$HOME/miniconda3"
  fi
  export PATH="$HOME/miniconda3/bin:$PATH"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main > /dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r > /dev/null 2>&1 || true
echo "Existing envs:"; conda env list

echo "== 5. COLMAP (report only) =="
if command -v colmap > /dev/null 2>&1; then colmap -h 2>&1 | head -2; else echo "COLMAP not found (fine for now)"; fi

echo "== 6. 2DGS code =="
mkdir -p "$PROJ/third_party"
if [ ! -d "$REPO" ]; then git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git "$REPO"
else echo "Repo exists, updating submodules"; git -C "$REPO" submodule update --init --recursive; fi

echo "== 7. Environment =="
if ! conda env list | grep -q "^$ENV "; then conda create -y -q -n $ENV python=3.10; else echo "Env $ENV exists"; fi
conda activate $ENV
if ! python -c "import torch" 2> /dev/null; then
  pip install -q torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
else echo "PyTorch already installed"; fi
if [ ! -x "$CONDA_PREFIX/bin/nvcc" ]; then
  conda install -y -q -c "nvidia/label/cuda-11.8.0" cuda-toolkit
else echo "nvcc already installed"; fi
pip install -q "setuptools<70" wheel
pip install -q "numpy<2" plyfile tqdm opencv-python "open3d==0.18.0" trimesh scikit-image mediapy lpips

echo "== 8. Compile 2DGS CUDA extensions =="
export CUDA_HOME=$CONDA_PREFIX
export TORCH_CUDA_ARCH_LIST="7.5"
cd "$REPO"
pip install -q --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn

echo "== 9. Final check =="
python -c "import torch, diff_surfel_rasterization, simple_knn._C; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0)); print('ALL OK: 2DGS environment ready')"
