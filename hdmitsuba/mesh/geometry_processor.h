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

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <absl/types/span.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

PXR_NAMESPACE_OPEN_SCOPE

struct PrimvarState {
  VtValue value;
  HdInterpolation interpolation = HdInterpolationVertex;
};

using PrimvarMap =
    std::unordered_map<TfToken, PrimvarState, TfToken::HashFunctor>;
using VertexPrimvarMap =
    std::unordered_map<TfToken, VtValue, TfToken::HashFunctor>;

struct SubMeshOutput {
  std::string id;
  SdfPath material_id;
  VtIntArray triangles;
  VertexPrimvarMap primvars;
};

// Polygon mesh (after subdivision) processed by `RunGeometryPipeline`.
struct MeshGeometry {
  VtIntArray face_vertex_counts;
  // Point index of each face corner.
  VtIntArray face_vertex_indices;
  // Whether the polygons are wound clockwise.
  bool left_handed = false;
  // Whether the mesh is a smooth (catmullClark or loop) subdivision surface.
  // Without authored normals, such meshes get smooth normals, also when they
  // are not refined (like Storm).
  bool is_smooth_surface = false;
  // Faces that are not rendered. Subdivision removes them from the topology.
  VtIntArray hole_indices;
  // Materials of the faces, indexed by `face_material_indices`.
  std::vector<SdfPath> material_ids;
  VtIntArray face_material_indices;
  PrimvarMap primvars;
};

// Polygon mesh whose primvars were expanded to per-vertex arrays, where a
// vertex is a unique combination of a point and the values of the
// face-varying and uniform primvars at it.
struct ExpandedMesh {
  // Vertex index of each face corner.
  VtIntArray face_vertices;
  // Point index of each vertex.
  std::vector<int> vertex_points;
  VertexPrimvarMap primvars;
};

class GeometryProcessor {
 public:
  GeometryProcessor() = delete;
  ~GeometryProcessor() = delete;

  // Returns the number of points referenced by the face vertex indices (the
  // largest index plus one) if the face vertex counts are non-negative and sum
  // to the number of face vertex indices, which are non-negative. Warns about
  // the mesh `id` and returns std::nullopt otherwise.
  static std::optional<size_t> ValidateTopology(
      const SdfPath& id, const VtIntArray& face_vertex_counts,
      const VtIntArray& face_vertex_indices);

  // Returns whether the `num_points` points of the mesh `id` cover the
  // `num_referenced_points` returned by `ValidateTopology`, and warns
  // otherwise.
  static bool ValidatePointCount(const SdfPath& id,
                                 size_t num_referenced_points,
                                 size_t num_points);

  // Removes the non-empty array primvars of the mesh `id` with fewer values
  // than their interpolation requires for `num_points` points, `num_faces`
  // faces and `num_corners` face corners, and warns about them. These would be
  // read out of bounds by `ExpandPrimData`.
  static void RemoveTruncatedPrimvars(const SdfPath& id, PrimvarMap& primvars,
                                      size_t num_points, size_t num_faces,
                                      size_t num_corners);

  // Returns a boolean mask of length `num_faces` with entries in
  // `hole_indices` (ignoring out-of-range indices) set to true.
  static std::vector<bool> HoleMask(size_t num_faces,
                                    absl::Span<const int> hole_indices);

  // Triangulates a mesh topology and returns the triangle indices and primitive
  // parameters mapping each triangle to its parent polygon index. Triangles are
  // always wound counter-clockwise (right-handed), so the winding of
  // `left_handed` polygons is reversed. Concave polygons are triangulated with
  // 2D ear-clipping using `points`. The faces `hole_indices` are skipped.
  static std::pair<VtIntArray, VtIntArray> TriangulateWithFaceMapping(
      absl::Span<const GfVec3f> points, const VtIntArray& face_vertex_counts,
      const VtIntArray& face_vertex_indices, bool left_handed,
      absl::Span<const int> hole_indices = {});

  // Returns the smooth (angle-weighted) normal of each point of a polygon mesh,
  // whose polygons are wound clockwise if `left_handed`. The faces
  // `hole_indices` are skipped.
  static VtVec3fArray ComputeNormals(const VtVec3fArray& points,
                                     const VtIntArray& face_vertex_counts,
                                     const VtIntArray& face_vertex_indices,
                                     bool left_handed,
                                     absl::Span<const int> hole_indices = {});

  // Returns the normal of each face of a polygon mesh, whose polygons are
  // wound clockwise if `left_handed`.
  static VtVec3fArray ComputeFaceNormals(const VtVec3fArray& points,
                                         const VtIntArray& face_vertex_counts,
                                         const VtIntArray& face_vertex_indices,
                                         bool left_handed);

  // Transforms the `points` and `normals` primvars by the given matrix. Other
  // primvars keep their authored values, which materials read.
  static void TransformPrimvars(VertexPrimvarMap& primvars,
                                const GfMatrix4d& transform);

  // Expands the primvars of a polygon mesh with `num_points` points into
  // per-vertex arrays, merging the corners of each point whose face-varying
  // and uniform primvars agree into one vertex.
  static ExpandedMesh ExpandPrimData(const VtIntArray& face_vertex_counts,
                                     const VtIntArray& face_vertex_indices,
                                     size_t num_points,
                                     const PrimvarMap& primvars);

  // Returns the values of the primvar `state` at the given points, faces or
  // face corners (depending on its interpolation; `points[i]`, `faces[i]` and
  // `corners[i]` describe the same sample) as `channels` floats per sample,
  // broadcasting scalars and zero-padding vectors with fewer channels. Returns
  // nullopt if the primvar is empty or of an unsupported type.
  static std::optional<std::vector<float>> GatherPrimvar(
      const PrimvarState& state, int channels, absl::Span<const int> points,
      absl::Span<const int> faces, absl::Span<const int> corners);

  // Sets `mesh.material_ids` and `mesh.face_material_indices` from the
  // (material id, face indices) pairs of the GeomSubsets of the mesh. Faces not
  // covered by any subset use `mesh_material`, which is only added if it is
  // referenced, so that meshes fully partitioned into single-material subsets
  // are not split.
  static void AssignFaceMaterials(
      absl::Span<const std::pair<SdfPath, VtIntArray>> subsets,
      const SdfPath& mesh_material, MeshGeometry& mesh);

  // Constructs the shape ID for a multi-material mesh subset. The material
  // suffix is delimited by '#', which cannot appear in an `SdfPath`, so that
  // sub-mesh IDs never collide with the paths of child prims.
  static std::string MakeSubMeshId(const SdfPath& mesh_id,
                                   const SdfPath& material_id,
                                   size_t material_index);

  // Splits a triangulated mesh into multiple sub-meshes by material index and
  // compacts unused vertices from the primvar buffers.
  static std::vector<SubMeshOutput> SplitAndCompactMeshes(
      const SdfPath& id, const VtIntArray& triangles,
      const VtIntArray& primitive_params,
      const VertexPrimvarMap& final_primvars,
      absl::Span<const SdfPath> material_ids,
      const VtIntArray& face_material_indices);
};

PXR_NAMESPACE_CLOSE_SCOPE
