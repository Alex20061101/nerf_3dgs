# NeRF: Neural Radiance Fields Summary

## Core Ideas
- Represents a static scene as a continuous 5D function.
- Input: 3D location $(x, y, z)$ and 2D viewing direction $(\theta, \phi)$.
- Output: Volume density $\sigma$ and view-dependent RGB color.
- Uses **Volume Rendering** to composite samples along rays into 2D images.
- Differentiable rendering allows optimization from sparse RGB images with known poses.

## Key Technical Components
- **Positional Encoding (PE)**: Transforms 1D coordinates into higher-dimensional space using $\sin/\cos$ to capture high-frequency details. $L=10$ for positions, $L=4$ for directions.
- **Hierarchical Volume Sampling**: Simultaneously optimizes a "coarse" and a "fine" network to allocate samples more efficiently towards visible content.
- **MLP Architecture**: 8 layers of 256 channels for density/feature extraction, followed by view-dependent color branch.

## Representative Experiments & Metrics
- **Scenes for Reproduction**: 
  - **Lego** (Realistic Synthetic 360).
  - **Fern** (Real Forward-Facing).
- **Paper Metric Targets (Realistic Synthetic 360 average)**:
  - PSNR: 31.01 dB
  - SSIM: 0.947
  - LPIPS: 0.081
- **Training Details**: 100-300k iterations, ~1-2 days on a V100 GPU per scene.

## Comparison Targets
- Figure 5: Qualitative results on Lego (look for fine details in gears/treads).
- Table 1: Quantitative results on synthetic and real datasets.
- Qualitative artifacts: Check for "oversmoothing" (if PE is off) or "specularity" issues (if VD is off).
