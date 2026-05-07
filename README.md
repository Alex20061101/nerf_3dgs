# NeRF & 3D Gaussian Splatting: From Implicit to Explicit Scene Representations

## Overview

This project reproduces and evaluates two state-of-the-art Novel View Synthesis (NVS) techniques:

- **NeRF** (Neural Radiance Fields) - implicit neural representation using volumetric rendering
- **3D Gaussian Splatting (3DGS)** - explicit primitive-based rendering with real-time performance

We analyze baseline results, identify limitations of vanilla 3DGS on glossy surfaces, and implement improvements including Adaptive KCCR + Normal Consistency regularization and Gaussian Shader integration.

**HKU Image Processing and Computer Vision Course Project**

---

## Repository Structure

```
NeRF_3DGS/
├── papers/                          # Original research papers
│   ├── NeRF.pdf
│   ├── 3DGS.pdf
│   └── Project.pdf
├── repos/                           # Source code repositories
│   ├── nerf-pytorch/                 # NeRF (PyTorch implementation)
│   └── gaussian-splatting/           # 3DGS (with KCCR variant)
├── datasets/                        # Raw datasets
│   ├── lego/                        # Synthetic Lego scene
│   └── toaster/                     # Toaster scene (incomplete)
├── notebooks/                       # Jupyter notebooks for experiments
│   ├── 3dgs_baseline/               # 3DGS baseline training
│   │   ├── gsplat.ipynb
│   │   ├── db/                      # Copied datasets
│   │   └── output/                  # Training outputs
│   ├── gshader/                     # Gaussian Shader experiments
│   │   └── GaussianShader/
│   ├── kccr/                        # KCCR regularization experiments
│   └── vq/                          # Vector quantization compression
├── analysis/                        # Research notes and summaries
│   ├── 3dgs_notes.md
│   ├── nerf_notes.md
│   └── project_status.md
├── output/                          # Training outputs
│   ├── lego/                        # NeRF/3DGS baseline results
│   └── shiny_toaster/               # Improved 3DGS results
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.8+
- NVIDIA GPU with 24GB VRAM (RTX 4090 recommended)

### Environment Setup

```bash
# Create conda environments
conda create -n nerf python=3.10 pyTorch=2.0.1 torchvision pytorch-cuda=11.7 -c pytorch -c nvidia
conda create -n gaussian_splatting python=3.8 pyTorch=2.0.1 torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install dependencies for 3DGS
conda activate gaussian_splatting
cd repos/gaussian-splatting
pip install -q plyfile
pip install -q ./submodules/diff-gaussian-rasterization
pip install -q -e ./submodules/simple-knn
```

---

## Datasets

### Blender Synthetic (NeRF Format)

Required for both NeRF and 3DGS baseline:
- Location: `repos/gaussian-splatting/data/shiny_toaster/` (Blender format with `transforms_train.json`)
- Alternative: `repos/nerf-pytorch/nerf_synthetic/` (contains Lego, Chair, Ficus, etc.)

### Dataset Copying for Experiments

Use the notebooks to copy datasets to the required format:

```python
# From notebook Cell 4 in gsplat.ipynb
scene_name = "toaster"  # or "lego", "car", etc.
source_path = "repos/gaussian-splatting/data/shiny_toaster"
data_root = f"db/{scene_name}_repro"
```

---

## Running Experiments

### NeRF (PyTorch)

```bash
cd repos/nerf-pytorch
python run_nerf.py --config configs/lego.txt
```

Training outputs saved to `repos/nerf-pytorch/logs/`.

### 3DGS Baseline

```bash
cd notebooks/3dgs_baseline
jupyter notebook gsplat.ipynb
```

Run cells in order:
1. **Cell 1**: Set workspace directory
2. **Cell 2**: Verify CUDA availability
3. **Cell 3**: Install 3DGS dependencies
4. **Cell 4**: Copy dataset to experiment root
5. **Cell 5**: Train + Render + Evaluate

Training command (inside Cell 5):
```bash
python train.py -s <dataset_path> --model_path <output_path> --iterations 30000 --eval --save_iterations 7000 30000 --white_background
```

### KCCR Regularization

```bash
cd repos/gaussian-splatting
python train_kccr.py -s <dataset_path> --model_path <output_path> --iterations 30000
```

### Gaussian Shader

See `notebooks/gshader/GaussianShader/` for the full implementation.

---

## Results

### Baseline Reproduction

| Method | Scene | PSNR | SSIM | LPIPS |
|--------|-------|------|------|-------|
| NeRF (Paper) | Lego | 32.54 | 0.961 | 0.050 |
| NeRF (Ours) | Lego | 31.17 | 0.963 | 0.050 |
| NeRF (Paper) | Fern | 25.17 | 0.792 | 0.280 |
| NeRF (Ours) | Fern | 26.66 | 0.856 | 0.178 |
| 3DGS (Paper) | Truck | 25.19 | 0.879 | 0.148 |
| 3DGS (Ours) | Truck | 25.52 | 0.885 | 0.142 |
| 3DGS (Paper) | Train | 21.10 | 0.802 | 0.218 |
| 3DGS (Ours) | Train | 21.98 | 0.820 | 0.197 |
| 3DGS (Paper) | Garden | 27.59 | 0.865 | 0.125 |
| 3DGS (Ours) | Garden | 27.34 | 0.857 | 0.126 |
| 3DGS (Ours) | Lego | 35.76 | 0.983 | 0.015 |
| 3DGS (Ours) | Toaster | 21.14 | 0.896 | 0.126 |

### Improvement Results (Glossy Scenes)

| Method | PSNR | SSIM | LPIPS |
|--------|------|------|-------|
| 3DGS (Toaster) | 21.124 | 0.895 | 0.126 |
| + KCCR + Normal | 21.174 | 0.896 | 0.125 |
| + Gaussian Shader | **24.947** | **0.921** | **0.091** |
| 3DGS (Car) | 26.927 | 0.924 | 0.048 |
| + KCCR + Normal | 26.992 | 0.929 | 0.047 |
| + Gaussian Shader | **28.327** | **0.936** | **0.031** |

---

## Key Findings

### Vanilla 3DGS Limitations

On glossy scenes (Toaster, Car), vanilla 3DGS exhibits:

1. **Geometric artifacts**: Floating, needle-like Gaussians protruding from smooth surfaces
2. **Diffuse specular highlights**: Low-order Spherical Harmonics (SH) cannot model high-frequency view-dependent effects

### Improvements Implemented

#### 1. Adaptive KCCR + Normal Consistency

- **KCCR Loss**: Encourages local coherence in Gaussian scales and rotations
  - Uses curvature-aware weighting: $w_i = (\frac{\min_j \exp(s_{i,j})}{\max_j \exp(s_{i,j})+10^{-8}})^2$
  - Flatter Gaussians receive stronger regularization

- **Normal Consistency Loss**: Ensures neighboring Gaussians share consistent surface normals
  - Analytic normals derived from covariance ellipsoids
  - Reduces needle-like artifacts

**Effect**: Reduces geometric artifacts but specular highlights remain diffuse.

#### 2. Gaussian Shader (CVPR 2024)

Replaces SH with a BRDF MLP + environment map for physically-based shading.

**Effect**: Dramatically improves specular highlights; maintains real-time rendering speed.

---

## Project Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/3dgs_baseline/gsplat.ipynb` | 3DGS baseline training |
| `notebooks/gshader/gshader_colab.ipynb` | Gaussian Shader experiments |
| `notebooks/kccr/kccr_colab.ipynb` | KCCR regularization experiments |

---

## Papers

1. **NeRF**: Mildenhall et al. "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" ECCV 2020
2. **3DGS**: Kerbl et al. "3D Gaussian Splatting for Real-Time Radiance Field Rendering" SIGGRAPH 2023
3. **Gaussian Shader**: Jiang et al. "Gaussian Shader" CVPR 2024
4. **Ref-NeRF**: Verbin et al. "Ref-NeRF" CVPR 2022

---

*Hong Kong University - Image Processing and Computer Vision Course Project*