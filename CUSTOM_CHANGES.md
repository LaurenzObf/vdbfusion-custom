# Custom Changes in `vdbfusion-custom`

This document summarizes the project-specific changes compared to upstream `PRBonn/vdbfusion`.

## Why this fork exists
This fork is used for TSDF-based deformation analysis (Soll-Ist comparison) on TLS point clouds. The upstream library is excellent for integration/mesh extraction, but this workflow also needs direct, query-based TSDF analysis.

## Main functional additions

### 1) Direct SDF querying from Python
- Added public query API to evaluate signed TSDF/SDF values at arbitrary world points.
- Supports:
  - `min_weight` filtering
  - configurable `unknown_value`
  - optional `apply_half_voxel_shift`

Relevant files:
- `src/vdbfusion/vdbfusion/VDBVolume.h`
- `src/vdbfusion/vdbfusion/VDBVolume.cpp`
- `src/vdbfusion/pybind/vdbfusion_pybind.cpp`
- `src/vdbfusion/pybind/vdb_volume.py`

### 2) Voxel hit counting grid
- Added `counts_` grid to track point hits per voxel during integration.
- Useful for data density diagnostics (median/mean points per voxel).

Relevant files:
- `src/vdbfusion/vdbfusion/VDBVolume.h`
- `src/vdbfusion/vdbfusion/VDBVolume.cpp`

### 3) Export helpers for voxel analysis
- Added Python-accessible exports:
  - `export_voxels_ijk_counts`
  - `export_voxels_ijk_centers`
  - `export_voxels_ijk_corners`

Relevant files:
- `src/vdbfusion/vdbfusion/VDBVolume.h`
- `src/vdbfusion/vdbfusion/VDBVolume.cpp`
- `src/vdbfusion/pybind/vdbfusion_pybind.cpp`
- `src/vdbfusion/pybind/vdb_volume.py`

## Compatibility note
The fork is intended to stay close to upstream behavior for standard TSDF integration, while extending analysis functionality for custom pipelines.

## Upstream credit
Original project and core implementation:
- https://github.com/PRBonn/vdbfusion
- Vizzo et al., Sensors 2022
