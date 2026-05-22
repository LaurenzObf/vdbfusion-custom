// MIT License
//
// # Copyright (c) 2022 Ignacio Vizzo, Cyrill Stachniss, University of Bonn
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "VDBVolume.h"

// OpenVDB
#include <openvdb/Types.h>
#include <openvdb/math/DDA.h>
#include <openvdb/math/Ray.h>
#include <openvdb/openvdb.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include <openvdb/tools/Interpolation.h>
#include <limits>
#include <stdexcept>


namespace {

float ComputeSDF(const Eigen::Vector3d& origin,
                 const Eigen::Vector3d& point,
                 const Eigen::Vector3d& voxel_center) {
    const Eigen::Vector3d v_voxel_origin = voxel_center - origin;
    const Eigen::Vector3d v_point_voxel = point - voxel_center;
    const double dist = v_point_voxel.norm();
    const double proj = v_voxel_origin.dot(v_point_voxel);
    const double sign = proj / std::abs(proj);
    return static_cast<float>(sign * dist);
}

Eigen::Vector3d GetVoxelCenter(const openvdb::Coord& voxel, const openvdb::math::Transform& xform) {
    const float voxel_size = xform.voxelSize()[0];
    openvdb::math::Vec3d v_wf = xform.indexToWorld(voxel) + voxel_size / 2.0;
    return Eigen::Vector3d(v_wf.x(), v_wf.y(), v_wf.z());
}

Eigen::Vector3d IndexToWorld(const openvdb::math::Transform& xform,
                            const openvdb::Vec3d& ijk) {
    const openvdb::Vec3d w = xform.indexToWorld(ijk);
    return Eigen::Vector3d(w.x(), w.y(), w.z());
}

// 8 Ecken: (i,j,k) + {0,1}^3 in Index-Space -> World
void GetVoxelCornersWorld(const openvdb::Coord& voxel,
                          const openvdb::math::Transform& xform,
                          Eigen::Vector3d corners_out[8]) {
    // voxel ist "cell index" -> seine Ecken liegen bei:
    // (i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k),
    // (i,j,k+1), (i+1,j,k+1), (i+1,j+1,k+1), (i,j+1,k+1)

    const int i = voxel.x();
    const int j = voxel.y();
    const int k = voxel.z();

    const openvdb::Vec3d c0(i + 0.0, j + 0.0, k + 0.0);
    const openvdb::Vec3d c1(i + 1.0, j + 0.0, k + 0.0);
    const openvdb::Vec3d c2(i + 1.0, j + 1.0, k + 0.0);
    const openvdb::Vec3d c3(i + 0.0, j + 1.0, k + 0.0);
    const openvdb::Vec3d c4(i + 0.0, j + 0.0, k + 1.0);
    const openvdb::Vec3d c5(i + 1.0, j + 0.0, k + 1.0);
    const openvdb::Vec3d c6(i + 1.0, j + 1.0, k + 1.0);
    const openvdb::Vec3d c7(i + 0.0, j + 1.0, k + 1.0);

    corners_out[0] = IndexToWorld(xform, c0);
    corners_out[1] = IndexToWorld(xform, c1);
    corners_out[2] = IndexToWorld(xform, c2);
    corners_out[3] = IndexToWorld(xform, c3);
    corners_out[4] = IndexToWorld(xform, c4);
    corners_out[5] = IndexToWorld(xform, c5);
    corners_out[6] = IndexToWorld(xform, c6);
    corners_out[7] = IndexToWorld(xform, c7);
}

}  // namespace

namespace vdbfusion {

VDBVolume::VDBVolume(float voxel_size, float sdf_trunc, bool space_carving /* = false*/)
    : voxel_size_(voxel_size), sdf_trunc_(sdf_trunc), space_carving_(space_carving) {
    tsdf_ = openvdb::FloatGrid::create(sdf_trunc_);
    tsdf_->setName("D(x): signed distance grid");
    tsdf_->setTransform(openvdb::math::Transform::createLinearTransform(voxel_size_));
    tsdf_->setGridClass(openvdb::GRID_LEVEL_SET);

    weights_ = openvdb::FloatGrid::create(0.0f);
    weights_->setName("W(x): weights grid");
    weights_->setTransform(openvdb::math::Transform::createLinearTransform(voxel_size_));
    weights_->setGridClass(openvdb::GRID_UNKNOWN);

    counts_ = openvdb::Int32Grid::create(0);
    counts_->setName("C(x): point hits per voxel");
    counts_->setTransform(openvdb::math::Transform::createLinearTransform(voxel_size_));
    counts_->setGridClass(openvdb::GRID_UNKNOWN);
}

void VDBVolume::UpdateTSDF(const float& sdf,
                           const openvdb::Coord& voxel,
                           const std::function<float(float)>& weighting_function) {
    using AccessorRW = openvdb::tree::ValueAccessorRW<openvdb::FloatTree>;
    if (sdf > -sdf_trunc_) {
        AccessorRW tsdf_acc = AccessorRW(tsdf_->tree());
        AccessorRW weights_acc = AccessorRW(weights_->tree());
        const float tsdf = std::min(sdf_trunc_, sdf);
        const float weight = weighting_function(sdf);
        const float last_weight = weights_acc.getValue(voxel);
        const float last_tsdf = tsdf_acc.getValue(voxel);
        const float new_weight = weight + last_weight;
        const float new_tsdf = (last_tsdf * last_weight + tsdf * weight) / (new_weight);
        tsdf_acc.setValue(voxel, new_tsdf);
        weights_acc.setValue(voxel, new_weight);
    }
}

void VDBVolume::Integrate(openvdb::FloatGrid::Ptr grid,
                          const std::function<float(float)>& weighting_function) {
    for (auto iter = grid->cbeginValueOn(); iter.test(); ++iter) {
        const auto& sdf = iter.getValue();
        const auto& voxel = iter.getCoord();
        this->UpdateTSDF(sdf, voxel, weighting_function);
    }
}

void VDBVolume::Integrate(const std::vector<Eigen::Vector3d>& points,
                          const Eigen::Vector3d& origin,
                          const std::function<float(float)>& weighting_function) {
    if (points.empty()) {
        std::cerr << "PointCloud provided is empty\n";
        return;
    }

    // Get some variables that are common to all rays
    const openvdb::math::Transform& xform = tsdf_->transform();
    const openvdb::Vec3R eye(origin.x(), origin.y(), origin.z());

    // grid acessors
    auto tsdf_acc = tsdf_->getUnsafeAccessor();
    auto weights_acc = weights_->getUnsafeAccessor();

    // counts grid accessor
    //const openvdb::math::Transform& xform = tsdf_->transform();
    auto counts_acc = counts_->getUnsafeAccessor();

    // Launch an for_each execution, use std::execution::par to parallelize this region
    std::for_each(points.cbegin(), points.cend(), [&](const auto& point) {

        // --- NEW: point hit count per voxel ---
        // point (world) -> continuous index -> voxel coord = floor()
        const openvdb::Vec3d pw(point.x(), point.y(), point.z());
        const openvdb::Vec3d ijk = xform.worldToIndex(pw);
        const openvdb::Coord v = openvdb::Coord::floor(ijk);

        // increment
        // counts_acc.setValue(v, counts_acc.getValue(v) + 1);
        counts_acc.setValueOn(v, counts_acc.getValue(v) + 1);


        // Get the direction from the sensor origin to the point and normalize it
        const Eigen::Vector3d direction = point - origin;
        openvdb::Vec3R dir(direction.x(), direction.y(), direction.z());
        dir.normalize();

        // Truncate the Ray before and after the source unless space_carving_ is specified.
        const auto depth = static_cast<float>(direction.norm());
        const float t0 = space_carving_ ? 0.0f : depth - sdf_trunc_;
        const float t1 = depth + sdf_trunc_;

        // Create one DDA per ray(per thread), the ray must operate on voxel grid coordinates.
        const auto ray = openvdb::math::Ray<float>(eye, dir, t0, t1).worldToIndex(*tsdf_);
        openvdb::math::DDA<decltype(ray)> dda(ray);
        do {
            const auto voxel = dda.voxel();
            const auto voxel_center = GetVoxelCenter(voxel, xform);
            const auto sdf = ComputeSDF(origin, point, voxel_center);
            if (sdf > -sdf_trunc_) {
                const float tsdf = std::min(sdf_trunc_, sdf);
                const float weight = weighting_function(sdf);
                const float last_weight = weights_acc.getValue(voxel);
                const float last_tsdf = tsdf_acc.getValue(voxel);
                const float new_weight = weight + last_weight;
                const float new_tsdf = (last_tsdf * last_weight + tsdf * weight) / (new_weight);
                tsdf_acc.setValue(voxel, new_tsdf);
                weights_acc.setValue(voxel, new_weight);
            }
        } while (dda.step());
    });
}

openvdb::FloatGrid::Ptr VDBVolume::Prune(float min_weight) const {
    const auto weights = weights_->tree();
    const auto tsdf = tsdf_->tree();
    const auto background = sdf_trunc_;
    openvdb::FloatGrid::Ptr clean_tsdf = openvdb::FloatGrid::create(sdf_trunc_);
    clean_tsdf->setName("D(x): Pruned signed distance grid");
    clean_tsdf->setTransform(openvdb::math::Transform::createLinearTransform(voxel_size_));
    clean_tsdf->setGridClass(openvdb::GRID_LEVEL_SET);
    clean_tsdf->tree().combine2Extended(tsdf, weights, [=](openvdb::CombineArgs<float>& args) {
        if (args.aIsActive() && args.b() > min_weight) {
            args.setResult(args.a());
            args.setResultIsActive(true);
        } else {
            args.setResult(background);
            args.setResultIsActive(false);
        }
    });
    return clean_tsdf;
}

Eigen::VectorXf VDBVolume::QuerySDF(const Eigen::MatrixXd& points_world,
                                    float min_weight,
                                    float unknown_value,
                                    bool apply_half_voxel_shift) const
{
    // check input shape
    if (points_world.cols() != 3) {
        throw std::runtime_error("QuerySDF: points_world must have shape (N,3)");
    }

    const int N = static_cast<int>(points_world.rows()); // number of points
    Eigen::VectorXf out(N);     // output vector

    // early exit if no tsdf
    if (!tsdf_) {
        out.setConstant(unknown_value);
        return out;
    }

    // prepare samplers
    auto tsdf_acc = tsdf_->getConstAccessor();
    openvdb::tools::GridSampler<decltype(tsdf_acc), openvdb::tools::BoxSampler>
        tsdf_sampler(tsdf_acc, tsdf_->transform());

    // half voxel shift vector
    const double half = 0.5 * static_cast<double>(voxel_size_);
    const openvdb::Vec3d half_shift(half, half, half);

    // weights sampler
    if (weights_) {
        auto w_acc = weights_->getConstAccessor();
        openvdb::tools::GridSampler<decltype(w_acc), openvdb::tools::BoxSampler>
            w_sampler(w_acc, weights_->transform());

        // loop over points
        for (int i = 0; i < N; ++i) {
            openvdb::Vec3d w(points_world(i, 0), points_world(i, 1), points_world(i, 2));

            // apply half voxel shift if requested
            if (apply_half_voxel_shift) {
                w -= half_shift;
            }

            // convert from world to index space
            const openvdb::Vec3d ijk = tsdf_->transform().worldToIndex(w);

            // weight check if below min weight
            const float ww = static_cast<float>(w_sampler.isSample(ijk));
            if (ww < min_weight) {
                out(i) = unknown_value;
                continue;
            }

            // interpolated tsdf value at point
            out(i) = static_cast<float>(tsdf_sampler.isSample(ijk));
        }
        return out;
    }

    // fallback ohne weights
    for (int i = 0; i < N; ++i) {
        openvdb::Vec3d w(points_world(i, 0), points_world(i, 1), points_world(i, 2));

        if (apply_half_voxel_shift) {
            w -= half_shift;
        }

        const openvdb::Vec3d ijk = tsdf_->transform().worldToIndex(w);
        out(i) = static_cast<float>(tsdf_sampler.isSample(ijk));
    }

    return out;
}


namespace {
// Sammle Voxels, die exportiert werden sollen (einheitliche Logik).
static std::vector<openvdb::Coord> CollectExportVoxels(
    const openvdb::FloatGrid::Ptr& weights,
    const openvdb::Int32Grid::Ptr& counts,
    float min_weight,
    bool only_active)
{
    std::vector<openvdb::Coord> voxels;
    voxels.reserve(100000);

    if (!weights || !counts) return voxels;

    auto w_acc = weights->getConstAccessor();

    if (only_active) {
        // "Active" = beobachtet -> über counts_ iterieren
        for (auto it = counts->cbeginValueOn(); it.test(); ++it) {
            const openvdb::Coord v = it.getCoord();
            const int cnt = it.getValue();
            if (cnt <= 0) continue;

            const float ww = w_acc.getValue(v);
            if (ww < min_weight) continue;

            voxels.push_back(v);
        }
    } else {
        // Ohne Bounding Box kann man "alles" nicht sinnvoll iterieren.
        // weights_->cbeginValueAll() liefert alle gespeicherten Werte (inkl. background),
        // meist besser: cbeginValueOn() oder cbeginValueAll() je nach deinem Grid.
        for (auto it = weights->cbeginValueOn(); it.test(); ++it) {
            const openvdb::Coord v = it.getCoord();
            const float ww = it.getValue();
            if (ww < min_weight) continue;

            voxels.push_back(v);
        }
    }

    return voxels;
}
} // namespace

std::tuple<Eigen::MatrixXi, Eigen::VectorXi>
VDBVolume::ExportVoxelsIJKAndCounts(float min_weight, bool only_active) const
{
    if (!weights_ || !counts_) {
        return {Eigen::MatrixXi(0, 3), Eigen::VectorXi(0)};
    }

    const auto voxels = CollectExportVoxels(weights_, counts_, min_weight, only_active);
    const int N = static_cast<int>(voxels.size());

    Eigen::MatrixXi ijk(N, 3);
    Eigen::VectorXi counts(N);

    auto c_acc = counts_->getConstAccessor();

    for (int i = 0; i < N; ++i) {
        const openvdb::Coord v = voxels[i];
        ijk(i, 0) = v.x();
        ijk(i, 1) = v.y();
        ijk(i, 2) = v.z();
        counts(i) = c_acc.getValue(v);
    }

    return {ijk, counts};
}


std::tuple<Eigen::MatrixXi, Eigen::MatrixXd>
VDBVolume::ExportVoxelsIJKAndCenters(float min_weight, bool only_active) const
{
    if (!tsdf_ || !weights_ || !counts_) {
        return {Eigen::MatrixXi(0, 3), Eigen::MatrixXd(0, 3)};
    }

    const auto voxels = CollectExportVoxels(weights_, counts_, min_weight, only_active);
    const int N = static_cast<int>(voxels.size());

    Eigen::MatrixXi ijk(N, 3);
    Eigen::MatrixXd centers(N, 3);

    const auto& xform = tsdf_->transform();

    for (int i = 0; i < N; ++i) {
        const openvdb::Coord v = voxels[i];
        ijk(i, 0) = v.x();
        ijk(i, 1) = v.y();
        ijk(i, 2) = v.z();

        const Eigen::Vector3d c = GetVoxelCenter(v, xform);
        centers(i, 0) = c.x();
        centers(i, 1) = c.y();
        centers(i, 2) = c.z();
    }

    return {ijk, centers};
}


std::tuple<Eigen::MatrixXi, Eigen::MatrixXd>
VDBVolume::ExportVoxelsIJKAndCorners(float min_weight, bool only_active) const
{
    if (!tsdf_ || !weights_ || !counts_) {
        return {Eigen::MatrixXi(0, 3), Eigen::MatrixXd(0, 3)};
    }

    const auto voxels = CollectExportVoxels(weights_, counts_, min_weight, only_active);
    const int N = static_cast<int>(voxels.size());

    Eigen::MatrixXi ijk(N, 3);
    Eigen::MatrixXd corners(N * 8, 3);

    const auto& xform = tsdf_->transform();
    Eigen::Vector3d c8[8];

    for (int i = 0; i < N; ++i) {
        const openvdb::Coord v = voxels[i];
        ijk(i, 0) = v.x();
        ijk(i, 1) = v.y();
        ijk(i, 2) = v.z();

        GetVoxelCornersWorld(v, xform, c8);
        for (int k = 0; k < 8; ++k) {
            const int r = i * 8 + k;
            corners(r, 0) = c8[k].x();
            corners(r, 1) = c8[k].y();
            corners(r, 2) = c8[k].z();
        }
    }

    return {ijk, corners};
}



}  // namespace vdbfusion
