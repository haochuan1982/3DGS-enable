# Running gsplat `benchmarks/basic.sh` on Intel XPU

Step-by-step commands for two hosts:

| Host | RAM | torch | oneAPI compiler |
|------|-----|-------|-----------------|
| ARL host | 32 GB | 2.10.0+xpu | 2025.3  |
| WCL host | 8 GB | 2.16.0+xpu | 2026.2.0 |

> **Rule:** the oneAPI compiler version used to build gsplat must match the SYCL runtime
> that the installed PyTorch XPU wheel depends on. Never `source setvars.sh` when running
> torch/gsplat.

---

## 1. ARL host (32 GB) — torch 2.10 + oneAPI 2025.3

### 1.1 Install the matching oneAPI compiler

Download and install the Intel oneAPI DPC++/C++ compiler whose version matches the runtime
that PyTorch XPU depends on (here torch 2.10 depends on 2025.3.1):
<https://www.intel.com/content/www/us/en/developer/articles/tool/oneapi-archive.html>

The newest archived 2025 release is 2025.3.2:

```bash
~/intel/oneapi/compiler/2025.3/bin/icx --version
# Intel(R) oneAPI DPC++/C++ Compiler 2025.3.2 (2025.3.2.20260112)
# Target: x86_64-unknown-linux-gnu
# Thread model: posix
# InstalledDir: /home/arl/intel/oneapi/compiler/2025.3/bin/compiler
```

### 1.2 Create the env and install PyTorch XPU

```bash
conda create -n gsplat210 python==3.12
conda activate gsplat210
pip install torch==2.10 torchvision --index-url https://download.pytorch.org/whl/xpu   # depends on runtime 2025.3.1
```

Optional: align the pip runtime with the installed compiler (2025.3.2):

```bash
pip install --no-deps --upgrade \
  intel-sycl-rt==2025.3.2 intel-cmplr-lib-rt==2025.3.2 \
  intel-cmplr-lib-ur==2025.3.2 intel-cmplr-lic-rt==2025.3.2 \
  dpcpp-cpp-rt==2025.3.2 intel-opencl-rt==2025.3.2 intel-openmp==2025.3.2
```

### 1.3 Build gsplat from source

The benchmark needs gsplat built from source (a prebuilt wheel is only an alternative):

```bash
# alternative, prebuilt wheel (torch 2.10 only):
# pip install gsplat --find-links https://isl-org.github.io/gsplat/whl/gsplat

git clone https://github.com/isl-org/gsplat.git
cd gsplat
pip install pybind11 cmake ninja setuptools wheel
```

Build environment (compiler on `PATH`, clean library path):

```bash
export PATH=$HOME/miniforge3/envs/gsplat210/bin:$HOME/intel/oneapi/compiler/2025.3/bin/:$PATH
export CMPLR_ROOT=$HOME/intel/oneapi/compiler/2025.3
unset LD_LIBRARY_PATH LD_PRELOAD
which icx                            # .../compiler/2025.3/bin/icx
rm -rf build
BUILD_SYCL=1 pip install --no-build-isolation .   # gsplat-1.5.3+pt210xpu
```

- `--no-build-isolation`: use the env's own torch instead of a temporary one.
- `BUILD_SYCL=1`: never fall back to the CUDA build.

### 1.4 Example requirements and fused-ssim

```bash
cd examples
pip install --extra-index-url=https://download.pytorch.org/whl/xpu -r requirements_xpu.txt
```

`requirements_xpu.txt` pulls `fused-ssim` from git, which is built from source and needs
the `icpx` compiler on `PATH`. If that fails, install it explicitly without build isolation:

```bash
pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@b42e988db507702aa1198920ec7b36a5aa3f72b2"
```

---

## 2. WCL host (8 GB RAM) — torch 2.16 + oneAPI 2026.2

### 2.1 Create the env and install PyTorch XPU

```bash
conda create -n gsplat python==3.12
conda activate gsplat
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
```

Check the runtime and device:

```bash
pip list | grep -i "intel-sycl-rt\|intel-cmplr-lib-ur"
# intel-cmplr-lib-ur   2026.2.0
# intel-sycl-rt        2026.2.0

python -c "import torch; print(torch.__version__); print('xpu available:', torch.xpu.is_available()); print(torch.xpu.get_device_name(0))"
# 2.16.0+xpu
# xpu available: True
# Intel(R) Graphics [0xfd80]
```

### 2.2 Install the matching compiler (2026.2.0)

```bash
wget https://registrationcenter-download.intel.com/akdlm/IRC_NAS/902d3dfc-ece4-4282-9a4a-48020ca454e6/intel-oneapi-toolkit-2026.2.0.667_offline.sh
chmod +x intel-oneapi-toolkit-2026.2.0.667_offline.sh
./intel-oneapi-toolkit-2026.2.0.667_offline.sh
```

### 2.3 Build gsplat (low memory: `MAX_JOBS=2`)

```bash
pip install pybind11 cmake wheel
cd ~/gsplat
git submodule update --init          # fetches GLM, needed by the SYCL kernels

export PATH=$HOME/miniforge3/envs/gsplat/bin:$HOME/intel/oneapi/compiler/2026.2/bin:$PATH
export CMPLR_ROOT=$HOME/intel/oneapi/compiler/2026.2
# unset LD_LIBRARY_PATH LD_PRELOAD
which icx                            # .../compiler/2026.2/bin/icx
rm -rf build

# default MAX_JOBS=10 is killed by the OOM killer on 8 GB
MAX_JOBS=2 BUILD_SYCL=1 pip install --no-build-isolation .
```

### 2.4 Example requirements

```bash
pip install --extra-index-url=https://download.pytorch.org/whl/xpu -r examples/requirements_xpu.txt
pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@b42e988db507702aa1198920ec7b36a5aa3f72b2"
```

### 2.5 fused-ssim on torch 2.16 (needs C++20)

The pinned fused-ssim hardcodes `-std=c++17`, but torch 2.16 headers require C++20.
Build a patched local copy:

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/rahul-goel/fused-ssim
cd fused-ssim
git checkout b42e988db507702aa1198920ec7b36a5aa3f72b2
sed -i 's/-std=c++17/-std=c++20/g' setup.py
grep -n "std=" setup.py                 # lines 53 and 63 now say c++20

cd ~
MAX_JOBS=1 pip install --no-build-isolation ~/src/fused-ssim
```

Check:

```bash
cd /tmp && python -I -c "import torch, fused_ssim; print(torch.__version__, 'ok')"
```

### 2.6 Extend swap (8 GB host)

```bash
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
free -h
```

### 2.7 Reduce DataLoader workers (8 GB, 1-CPU host)

The host has 1 CPU, but `examples/simple_trainer.py` starts 4 DataLoader workers, each
holding its own copy of the data. This can push the process into the OOM killer
(`Killed` at step 0/30000). Edit the train DataLoader:

```
trainloader = torch.utils.data.DataLoader(
    self.trainset,
    batch_size=cfg.batch_size,
    shuffle=True,
    num_workers=1,          # was 4
    persistent_workers=True,
    pin_memory=False,       # was True
)
```

---

## 3. Run the benchmark

```bash
cd ~/gsplat/examples
bash benchmarks/basic.sh
```

If a training run fails, the script keeps going and later prints
`FileNotFoundError: ... ckpts/*`. That is only a symptom; read the **first** error.
