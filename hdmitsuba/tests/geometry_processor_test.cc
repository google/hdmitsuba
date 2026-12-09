// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "hdmitsuba/mesh/geometry_processor.h"

#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <pxr/base/gf/math.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

using ::testing::ElementsAre;

const TfToken kSt("st");

template <typename T>
const T& GetPrimvar(const VertexPrimvarMap& primvars, const TfToken& name) {
  return primvars.at(name).Get<T>();
}

// Two quads sharing the edge between points 2 and 3.
const VtIntArray kQuadCounts = {4, 4};
const VtIntArray kQuadIndices = {0, 1, 2, 3, 3, 2, 4, 5};

PrimvarMap QuadPoints() {
  return {{HdTokens->points,
           {VtValue(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, 0, 0),
                                 GfVec3f(1, 1, 0), GfVec3f(0, 1, 0),
                                 GfVec3f(0, 2, 0), GfVec3f(1, 2, 0)}),
            HdInterpolationVertex}}};
}

TEST(GeometryProcessorTest, ExpandPrimDataSplitsUniform) {
  PrimvarMap primvars = QuadPoints();
  primvars[kSt] = {VtValue(VtFloatArray{0.25f, 0.75f}), HdInterpolationUniform};

  auto [indices, vertex_points, expanded] = GeometryProcessor::ExpandPrimData(
      kQuadCounts, kQuadIndices, /*num_points=*/6, primvars);

  // Differing uniform values split the shared points.
  EXPECT_THAT(indices, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7));
  EXPECT_EQ(GetPrimvar<VtVec3fArray>(expanded, HdTokens->points).size(), 8);
  EXPECT_THAT(
      GetPrimvar<VtFloatArray>(expanded, kSt),
      ElementsAre(0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f, 0.75f));
  EXPECT_THAT(vertex_points, ElementsAre(0, 1, 2, 3, 3, 2, 4, 5));
}

TEST(GeometryProcessorTest, ExpandPrimDataDeduplicatesFaceVarying) {
  PrimvarMap primvars = QuadPoints();
  // Shared point 3 has matching UVs on both faces, shared point 2 does not.
  primvars[kSt] = {
      VtValue(VtVec2fArray{GfVec2f(0, 0), GfVec2f(1, 0), GfVec2f(1, 1),
                           GfVec2f(0, 1), GfVec2f(0, 1), GfVec2f(5, 5),
                           GfVec2f(6, 6), GfVec2f(7, 7)}),
      HdInterpolationFaceVarying};

  auto [indices, vertex_points, expanded] = GeometryProcessor::ExpandPrimData(
      kQuadCounts, kQuadIndices, /*num_points=*/6, primvars);

  EXPECT_THAT(indices, ElementsAre(0, 1, 2, 3, 3, 4, 5, 6));
  EXPECT_THAT(vertex_points, ElementsAre(0, 1, 2, 3, 2, 4, 5));
  EXPECT_THAT(GetPrimvar<VtVec3fArray>(expanded, HdTokens->points),
              ElementsAre(GfVec3f(0, 0, 0), GfVec3f(1, 0, 0), GfVec3f(1, 1, 0),
                          GfVec3f(0, 1, 0), GfVec3f(1, 1, 0), GfVec3f(0, 2, 0),
                          GfVec3f(1, 2, 0)));
  EXPECT_THAT(
      GetPrimvar<VtVec2fArray>(expanded, kSt),
      ElementsAre(GfVec2f(0, 0), GfVec2f(1, 0), GfVec2f(1, 1), GfVec2f(0, 1),
                  GfVec2f(5, 5), GfVec2f(6, 6), GfVec2f(7, 7)));
}

TEST(GeometryProcessorTest, ExpandPrimDataIgnoresEmptyFaceVarying) {
  PrimvarMap primvars = QuadPoints();
  primvars[kSt] = {VtValue(VtVec2fArray()), HdInterpolationFaceVarying};

  auto [indices, vertex_points, expanded] = GeometryProcessor::ExpandPrimData(
      kQuadCounts, kQuadIndices, /*num_points=*/6, primvars);

  EXPECT_THAT(indices, ElementsAre(0, 1, 2, 3, 3, 2, 4, 5));
  EXPECT_EQ(GetPrimvar<VtVec3fArray>(expanded, HdTokens->points).size(), 6);
  EXPECT_EQ(expanded.count(kSt), 0);
}

TEST(GeometryProcessorTest, TransformPrimvarsIdentityKeepsPoints) {
  const VtVec3fArray points = {GfVec3f(1, 2, 3)};
  VertexPrimvarMap primvars = {{HdTokens->points, VtValue(points)}};

  GeometryProcessor::TransformPrimvars(primvars, GfMatrix4d(1.0));

  // The identity transform shares the input buffer instead of copying it.
  EXPECT_TRUE(
      GetPrimvar<VtVec3fArray>(primvars, HdTokens->points).IsIdentical(points));
}

void VerifyConcaveTriangulation(const VtVec3fArray& pts,
                                const GfVec3f& expected_n,
                                float expected_area) {
  int n = static_cast<int>(pts.size());
  VtIntArray counts = {n}, indices(n);
  for (bool left_handed : {false, true}) {
    SCOPED_TRACE(left_handed ? "left_handed" : "right_handed");
    for (int i = 0; i < n; ++i) indices[i] = left_handed ? n - 1 - i : i;
    auto [tris, params] = GeometryProcessor::TriangulateWithFaceMapping(
        pts, counts, indices, left_handed);
    ASSERT_EQ(tris.size(), static_cast<size_t>((n - 2) * 3));
    EXPECT_EQ(params, VtIntArray(n - 2, 0));
    float area = 0.0f;
    for (size_t t = 0; t < tris.size(); t += 3) {
      GfVec3f cross = 0.5f * GfCross(pts[tris[t + 1]] - pts[tris[t]],
                                     pts[tris[t + 2]] - pts[tris[t]]);
      EXPECT_GT(GfDot(cross.GetNormalized(), expected_n), 0.9999f);
      area += GfDot(cross, expected_n);
    }
    EXPECT_NEAR(area, expected_area, 1e-5f);
    VtVec3fArray normals =
        GeometryProcessor::ComputeNormals(pts, counts, indices, left_handed);
    for (const GfVec3f& normal : normals) {
      EXPECT_LT((normal - expected_n).GetLength(), 1e-5f);
    }
  }
}

TEST(GeometryProcessorTest, SplitAndCompactMeshesKeepsSourceVertexOrder) {
  // Two triangulations of the same faces compact to the same vertex layout, so
  // in-place updates can keep the previously uploaded per-vertex data.
  const VertexPrimvarMap primvars = {
      {HdTokens->points,
       VtValue(VtVec3fArray{GfVec3f(0, 0, 0), GfVec3f(1, 0, 0),
                            GfVec3f(1, 1, 0), GfVec3f(0, 1, 0),
                            GfVec3f(2, 0, 0)})}};
  const std::vector<SdfPath> material_ids = {SdfPath("/A"), SdfPath("/B")};
  auto split = [&](const VtIntArray& triangles) {
    return GeometryProcessor::SplitAndCompactMeshes(
        SdfPath("/Mesh"), triangles, VtIntArray{0, 0, 1}, primvars,
        material_ids, VtIntArray{0, 1});
  };
  auto diagonal_02 = split({0, 1, 2, 0, 2, 3, 1, 4, 2});
  auto diagonal_13 = split({1, 2, 3, 1, 3, 0, 1, 4, 2});
  ASSERT_EQ(diagonal_02.size(), 2);
  ASSERT_EQ(diagonal_13.size(), 2);
  EXPECT_EQ(
      GetPrimvar<VtVec3fArray>(diagonal_02[0].primvars, HdTokens->points),
      GetPrimvar<VtVec3fArray>(diagonal_13[0].primvars, HdTokens->points));
  EXPECT_EQ(diagonal_13[0].triangles, VtIntArray({1, 2, 3, 1, 3, 0}));
}

TEST(GeometryProcessorTest, TriangulateConcavePolygons) {
  // Dart quad (wing vertex first so fan triangulation inverts a triangle). The
  // reversed left-handed order also covers a reflex vertex on the 0-2 diagonal.
  VerifyConcaveTriangulation({GfVec3f(2, 0, 0), GfVec3f(0.5f, 0.5f, 0),
                              GfVec3f(0, 2, 0), GfVec3f(0, 0, 0)},
                             GfVec3f(0, 0, 1), 1.0f);

  // Concave U-shape on a tilted 3D plane.
  GfVec3f n = GfVec3f(1, 1, 1).GetNormalized();
  GfVec3f u = GfCross(n, GfVec3f(1, 0, 0)).GetNormalized(), v = GfCross(n, u);
  VtVec3fArray u_shape;
  for (GfVec2f p :
       {GfVec2f(0, 0), GfVec2f(3, 0), GfVec2f(3, 3), GfVec2f(2, 3),
        GfVec2f(2, 1), GfVec2f(1, 1), GfVec2f(1, 3), GfVec2f(0, 3)}) {
    u_shape.push_back(GfVec3f(1, -2, 3) + u * p[0] + v * p[1]);
  }
  VerifyConcaveTriangulation(u_shape, n, 7.0f);
}

// A star with `num_spikes` spikes of radius 1 and inner radius 0.5, spaced by
// `step` radians, starting at angle 0.
VtVec3fArray StarPolygon(int num_spikes, double step) {
  VtVec3fArray pts;
  for (int i = 0; i < 2 * num_spikes; ++i) {
    const double angle = 0.5 * i * step, radius = i % 2 ? 0.5 : 1.0;
    pts.push_back(
        GfVec3f(radius * std::cos(angle), radius * std::sin(angle), 0.0f));
  }
  return pts;
}

TEST(GeometryProcessorTest, TriangulateLargeConcavePolygon) {
  constexpr int kSpikes = 250;
  const double step = GfDegreesToRadians(360.0) / kSpikes;
  VerifyConcaveTriangulation(StarPolygon(kSpikes, step), GfVec3f(0, 0, 1),
                             kSpikes * 0.5f * std::sin(step / 2));
}

TEST(GeometryProcessorTest, TriangulateOverlappingConcavePolygonQuickly) {
  // A star winding twice around with offset spikes, so that each ear contains
  // a reflex vertex of the other winding and ear clipping finds no valid ear.
  constexpr int kSpikes = 2 * 2000 + 1;
  const VtVec3fArray pts =
      StarPolygon(kSpikes, GfDegreesToRadians(720.0) / kSpikes);
  const int n = static_cast<int>(pts.size());
  VtIntArray indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  const absl::Time start = absl::Now();
  auto [tris, _] =
      GeometryProcessor::TriangulateWithFaceMapping(pts, {n}, indices, false);
  EXPECT_LT(absl::Now() - start, absl::Seconds(10));
  EXPECT_EQ(tris.size(), static_cast<size_t>((n - 2) * 3));
}

}  // namespace

PXR_NAMESPACE_CLOSE_SCOPE
