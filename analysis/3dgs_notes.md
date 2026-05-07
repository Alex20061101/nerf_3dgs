# 3D Gaussian Splatting (3DGS) Summary

## Core Ideas
- Represents scenes using an unstructured set of 3D Gaussians.
- Parameters: 3D position (mean), anisotropic covariance (represented by scale $S$ and rotation $R$ quaternion), opacity $\alpha$, and spherical harmonics (SH) for view-dependent color.
- Instead of ray marching, it uses a **tile-based rasterizer** for efficient splatting.
- Achieves real-time rendering (100+ FPS) and fast training (minutes to hours).

## Key Technical Components
- **Anisotropic Covariance**: Allows Gaussians to stretch and represent flat or thin surfaces compactly.
- **Adaptive Density Control**: Interleaved optimization steps that clone, split, or prune Gaussians based on positional gradients and opacity.
- **Fast Tile-Based Rasterizer**: 
  - Subdivides the screen into 16x16 tiles.
  - Pre-sorts Gaussians per tile using Radix sort.
  - Differentiable forward and backpropagation for gradient flow over all blended primitives.

## Representative Experiments & Metrics
- **Scenes for Reproduction**:
  - **Flower** (Mip-NeRF 360 dataset).
- **Paper Metric Targets (Mip-NeRF 360 average @ 30k iterations)**:
  - PSNR: 27.21 dB
  - SSIM: 0.815
  - LPIPS: 0.214
- **Training Speed**: ~41 minutes on an A100 (high quality).

## Comparison Targets
- Figure 5: Qualitative comparisons on datasets like Mip-NeRF 360.
- Table 1: Quantitative comparison against NeRF, InstantNGP, and Plenoxels.
- Qualitative artifacts: Look for "floaters" or blurred regions in areas with low SfM point density.
