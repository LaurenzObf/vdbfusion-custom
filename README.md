# VDBFusion: Flexible and Efficient TSDF Integration

## Custom Fork Notice (LaurenzObf)

This repository is a **custom fork** of the original [PRBonn/vdbfusion](https://github.com/PRBonn/vdbfusion) for deformation analysis workflows in TLS point clouds.

### What is custom here?
- Direct TSDF/SDF querying from Python (`query_sdf`) for arbitrary world points.
- Weight-aware unknown handling in SDF queries (`min_weight`, `unknown_value`).
- Optional half-voxel shift control during querying.
- Voxel export helpers for analysis (`ijk + counts`, `ijk + centers`, `ijk + corners`).
- Additional voxel hit counting grid for points-per-voxel statistics.

