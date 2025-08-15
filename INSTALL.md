# ∂gym — Installation Guide

This guide walks you through a clean, reproducible setup of **∂gym (dgym)** and its required third-party components.

> **Tested on:** Ubuntu 22.04 with an NVIDIA GeForce RTX 2080 Ti

## Requirements

- [**Python**](https://www.python.org/) ≥ 3.10
- [**CUDA Toolkit**](https://developer.nvidia.com/cuda-12-4-1-download-archive) 12.4 — with a compatible Nvidia driver (e.g., version 550)
- [**CSRL**](https://github.com/alperkamil/csrl/) ≥ 2.0 — see the [CSRL installation guide](https://github.com/alperkamil/csrl/blob/master/INSTALL.md)
- [**dFlex & DiffRL**](https://github.com/imgeorgiev/DiffRL.git) ≥ commit bb59db5


## Python
See [Python Setup and Usage](https://docs.python.org/3/using/index.html) for installation details.
Ubuntu 22+ ships with Python ≥ 3.10.

Verify:
```bash
python3 --version
# Expect: Python 3.10.x or newer
```

Create and activate a virtual environment (recommended) and install the Python packages:
```bash
export VENV_DIR=~/venvs/dgym
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install -U pip setuptools wheel
```

## CUDA Toolkit & NVIDIA Driver
Ensure the correct CUDA toolkit and Nvidia driver are installed and visible in your `PATH`/`LD_LIBRARY_PATH`. See [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
Check installation:
```bash
nvidia-smi
nvcc --version
```

## CSRL Toolkit
Please follow the instructions in the [CSRL installation guide](https://github.com/alperkamil/csrl/blob/master/INSTALL.md) (including its dependencies such as Owl and Spot).
```bash
# CSRL
cd externals
git clone https://github.com/alperkamil/csrl
cd csrl
pip install -e .
cd ../..
```

Verify:
```bash
python -c "import csrl"
# Expect no output
```


## dFlex & DiffRL
Clone at the pinned commit and apply the local modifications provided by ∂gym:
```bash
cd externals
# Clone
git clone https://github.com/imgeorgiev/DiffRL.git
cd DiffRL
git checkout bb59db5cf65e63740787bf22f91bae3103b30d19
# Replace environment and algorithm files
cp ../../dgym/diff_rl/cheetah.py dflex/dflex/envs/cheetah.py
cp ../../dgym/diff_rl/shac.py src/shac/algorithms/shac.py 
cp ../../dgym/diff_rl/ahac.py src/shac/algorithms/ahac.py
# Install as editable packages
pip install -e dflex
pip install -e .
cd ../..
```


---
## Example: Ubuntu 22.04 Script
This script installs system packages, CUDA 12.4 + driver 550, Owl, Spot, CSRL, DiffRL, and ∂gym in a new venv.

```bash
# --- System essentials ---
sudo apt update
sudo apt install -y zip wget git build-essential python3-dev python3-venv pkg-config autoconf automake libtool bison flex

# --- Python virtual environment ---
export VENV_DIR=~/venvs/dgym
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install -U pip setuptools wheel

# --- dgym ---
git clone https://github.com/alperkamil/dgym
cd dgym
pip install -r requirements.txt

# --- NVIDIA Driver / CUDA Toolkit ---
cd externals
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda-repo-ubuntu2204-12-4-local_12.4.1-550.54.15-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-4-local_12.4.1-550.54.15-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-4-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install -y cuda-toolkit-12-4 nvidia-driver-550-open cuda-drivers-550
cd ..
nvidia-smi
nvcc --version

# --- Locations for third-party installs ---
export LOCAL=/usr/local
export PATH="$LOCAL/bin:$PATH"
export LD_LIBRARY_PATH="$LOCAL/lib:${LD_LIBRARY_PATH:-}"

# --- Owl Toolkit ---
cd externals
wget https://github.com/owl-toolkit/owl/releases/download/release-21.0/owl-linux-amd64-21.0.zip
unzip -q owl-linux-amd64-21.0.zip
sudo cp -r owl-*/bin/* "$LOCAL/bin/"
sudo cp -r owl-*/lib/* "$LOCAL/lib/"
cd ..
owl --version

# --- Spot ---
cd externals
export PYTHON_VERSION=$(python -c 'import sys;print(f"python{sys.version_info[0]}.{sys.version_info[1]}")')
wget http://www.lrde.epita.fr/dload/spot/spot-2.12.1.tar.gz
tar -xzf spot-2.12.1.tar.gz
cd spot-2.12.1
./configure --prefix="$LOCAL" --with-pythondir="$VENV_DIR/lib/$PYTHON_VERSION/site-packages"
make -j"$(nproc)"
sudo make install
cd ../..
python -c "import spot"

# --- CSRL ---
cd externals
git clone https://github.com/alperkamil/csrl
cd csrl
pip install -e .
cd ../..
python -c "import csrl"

# --- dFlex & DiffRL ---
cd externals
# Clone
git clone https://github.com/imgeorgiev/DiffRL.git
cd DiffRL
git checkout bb59db5cf65e63740787bf22f91bae3103b30d19
# Replace environment and algorithm files
cp ../../dgym/diff_rl/cheetah.py dflex/dflex/envs/cheetah.py
cp ../../dgym/diff_rl/shac.py src/shac/algorithms/shac.py 
cp ../../dgym/diff_rl/ahac.py src/shac/algorithms/ahac.py
# Install as editable packages
pip install -e dflex
pip install -e .
cd ../..

```

