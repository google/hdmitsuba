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

#include <cstddef>
#include <optional>
#include <utility>

#include <absl/container/flat_hash_map.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/mesh/geometry_processor.h"
#include "hdmitsuba/mesh/subdivision.h"
#include "hdmitsuba/plugin_builder.h"

PXR_NAMESPACE_OPEN_SCOPE

#define HDMITSUBA_MESH_TOKENS ((subdivision_level, "mitsuba:subdivision_level"))

TF_DECLARE_PUBLIC_TOKENS(HdMitsubaMeshTokens, HDMITSUBA_MESH_TOKENS);

class SceneManager;

class HdMitsubaMesh final : public HdMesh {
 public:
  // Custom dirty bit for mesh lights (may be removed in the future once
  // Hydra tracks these correctly automatically)
  static constexpr HdDirtyBits DirtyLight = HdChangeTracker::CustomBitsBegin;

  explicit HdMitsubaMesh(const SdfPath& id);
  ~HdMitsubaMesh() override = default;

  void Sync(HdSceneDelegate* sceneDelegate, HdRenderParam* renderParam,
            HdDirtyBits* dirtyBits, const TfToken& reprToken) override;

  void Finalize(HdRenderParam* renderParam) override;

  HdDirtyBits GetInitialDirtyBitsMask() const override;

 protected:
  HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override;
  void _InitRepr(const TfToken& reprToken, HdDirtyBits* dirtyBits) override;

 private:
  SubdivisionEvaluator subdiv_evaluator_;

  // Topology (after subdivision), face materials and (refined) primvars.
  MeshGeometry geometry_;
  PluginSpecNode mitsuba_emitter_spec_;
  PluginSpecNode shape_spec_;

  // Resolves the effective subdivision level from the display style and the
  // optional `mitsuba:subdivision_level` override.
  int ResolveRefineLevel(HdSceneDelegate* sceneDelegate) const;

  // Returns the (welded) faceVarying values if the mesh is subdivided.
  SubdivisionEvaluator::FVarValuesMap SyncTopology(
      HdSceneDelegate* sceneDelegate, int refine_level);
  void SyncPrimvars(HdSceneDelegate* sceneDelegate, HdDirtyBits dirtyBits,
                    const SubdivisionEvaluator::FVarValuesMap& fvar_values,
                    const VtValue& points);
  void UpdateScene(HdSceneDelegate* sceneDelegate, HdRenderParam* renderParam,
                   HdDirtyBits dirtyBits);

  void RemoveFromScene(SceneManager* scene);

  absl::flat_hash_map<TfToken, HdPrimvarDescriptor, TfToken::HashFunctor>
  GetAllPrimvarDescriptors(HdSceneDelegate* sceneDelegate);
  std::pair<SubdivisionEvaluator::FVarIndicesMap,
            SubdivisionEvaluator::FVarValuesMap>
  GetFVarData(HdSceneDelegate* sceneDelegate);
  // Returns the (coarse) points, which may be a computed primvar.
  VtValue FetchPoints(HdSceneDelegate* sceneDelegate);

  bool in_scene_ = false;
  int refine_level_ = -1;  // -1 means "not yet synced"
  // Face vertex indices before subdivision, used to weld non-indexed
  // faceVarying primvars.
  VtIntArray coarse_face_vertex_indices_;
  // Number of points referenced by the face vertex indices, or std::nullopt
  // if the topology is inconsistent.
  std::optional<size_t> num_referenced_points_;
  // Number of (coarse) points.
  size_t num_points_ = 0;
  uint8_t primvar_layout_ = 0;
};

PXR_NAMESPACE_CLOSE_SCOPE
