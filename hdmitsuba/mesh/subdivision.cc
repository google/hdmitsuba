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

#include "hdmitsuba/mesh/subdivision.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <opensubdiv/far/patchTable.h>
#include <opensubdiv/far/patchTableFactory.h>
#include <opensubdiv/far/stencilTable.h>
#include <opensubdiv/far/stencilTableFactory.h>
#include <opensubdiv/far/topologyRefiner.h>
#include <opensubdiv/far/types.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/pxOsd/meshTopology.h>
#include <pxr/imaging/pxOsd/refinerFactory.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// Invokes `fn(array)` with the typed `VtArray` held by `value` if it is one of
// the refinable primvar array types, returning its result (or a
// default-constructed value otherwise).
template <typename Fn>
auto VisitRefinableArray(const VtValue& value, Fn&& fn)
    -> decltype(fn(std::declval<const VtFloatArray&>())) {
  if (value.IsHolding<VtVec4fArray>()) {
    return fn(value.UncheckedGet<VtVec4fArray>());
  }
  if (value.IsHolding<VtVec3fArray>()) {
    return fn(value.UncheckedGet<VtVec3fArray>());
  }
  if (value.IsHolding<VtVec2fArray>()) {
    return fn(value.UncheckedGet<VtVec2fArray>());
  }
  if (value.IsHolding<VtFloatArray>()) {
    return fn(value.UncheckedGet<VtFloatArray>());
  }
  if (value.IsHolding<VtIntArray>()) {
    return fn(value.UncheckedGet<VtIntArray>());
  }
  if (value.IsHolding<VtBoolArray>()) {
    return fn(value.UncheckedGet<VtBoolArray>());
  }
  return {};
}

// Evaluates subdivision stencils for a primvar array.
template <typename T>
VtArray<T> EvalSubdivisionStencil(const VtArray<T>& coarse_primvar,
                                  const OpenSubdiv::Far::StencilTable* stencil,
                                  bool include_coarse = true) {
  const int num_coarse = include_coarse ? stencil->GetNumControlVertices() : 0;
  const int num_refined = stencil->GetNumStencils();
  VtArray<T> refined_primvar(num_coarse + num_refined);
  T* dst_ptr = refined_primvar.data();
  const size_t src_size = coarse_primvar.size();

  // 1. Copy coarse primvars.
  if (include_coarse) {
    const size_t num_src_to_copy =
        std::min(static_cast<size_t>(num_coarse), src_size);
    for (size_t i = 0; i < num_src_to_copy; ++i) {
      dst_ptr[i] = coarse_primvar[i];
    }
  }

  if (num_refined == 0) {
    return refined_primvar;
  }

  // 2. Compute refined primvars.
  const int* sizes = stencil->GetSizes().data();
  const int* offsets = stencil->GetOffsets().data();
  const int* indices = stencil->GetControlIndices().data();
  const float* weights = stencil->GetWeights().data();

  for (int i = 0; i < num_refined; ++i) {
    T refined_value(0);
    const int stencil_size = sizes[i];
    const int stencil_offset = offsets[i];
    for (int j = 0; j < stencil_size; ++j) {
      const int index = indices[stencil_offset + j];
      const float weight = weights[stencil_offset + j];
      if (index >= 0 && static_cast<size_t>(index) < src_size) {
        refined_value += coarse_primvar[index] * weight;
      }
    }
    dst_ptr[num_coarse + i] = refined_value;
  }
  return refined_primvar;
}

template <typename T>
std::pair<VtIntArray, VtValue> WeldFaceVaryingImpl(
    const VtArray<T>& src, const VtIntArray& face_vertex_indices,
    size_t num_points) {
  const size_t n = face_vertex_indices.size();
  VtIntArray welded(n);
  int* out = welded.data();
  VtArray<T> compacted;
  // head[pt]/next[u]: per-point chains of welded value ids.
  std::vector<int> head(num_points, -1), next;
  for (size_t c = 0; c < n; ++c) {
    const int pt = face_vertex_indices[c];
    int u = head[pt];
    while (u >= 0 && std::as_const(compacted)[u] != src[c]) u = next[u];
    if (u < 0) {
      u = static_cast<int>(compacted.size());
      compacted.push_back(src[c]);
      next.push_back(head[pt]);
      head[pt] = u;
    }
    out[c] = u;
  }
  return {std::move(welded), VtValue(std::move(compacted))};
}

}  // namespace

void SubdivisionEvaluator::Initialize(const PxOsdMeshTopology& topology,
                                      int refine_level,
                                      const FVarIndicesMap& fvar_indices,
                                      const TfToken& mesh_name) {
  Clear();

  const TfToken scheme = topology.GetScheme();
  if (!IsSmoothScheme(scheme) || refine_level <= 0) {
    return;
  }
  fvar_indices_ = fvar_indices;

  // Non-indexed primvars have one value per face corner.
  VtIntArray identity(topology.GetFaceVertexIndices().size());
  std::iota(identity.begin(), identity.end(), 0);
  std::vector<VtIntArray> fvar_topologies;
  for (const auto& [token, indices] : fvar_indices) {
    const VtIntArray& channel_indices = indices.empty() ? identity : indices;
    auto it = std::find(fvar_topologies.begin(), fvar_topologies.end(),
                        channel_indices);
    fvar_primvar_to_channel_[token] =
        std::distance(fvar_topologies.begin(), it);
    if (it == fvar_topologies.end()) fvar_topologies.push_back(channel_indices);
  }

  auto refiner =
      PxOsdRefinerFactory::Create(topology, fvar_topologies, mesh_name);
  if (!refiner) {
    Clear();
    return;
  }
  refiner->RefineUniform(
      OpenSubdiv::Far::TopologyRefiner::UniformOptions(refine_level));
  refiner_ = std::move(refiner);

  OpenSubdiv::Far::StencilTableFactory::Options stencil_options;
  stencil_options.generateOffsets = true;
  stencil_options.generateIntermediateLevels = false;
  stencil_options.interpolationMode =
      OpenSubdiv::Far::StencilTableFactory::INTERPOLATE_VERTEX;
  vertex_stencils_ = std::unique_ptr<OpenSubdiv::Far::StencilTable const>(
      OpenSubdiv::Far::StencilTableFactory::Create(*refiner_, stencil_options));

  stencil_options.interpolationMode =
      OpenSubdiv::Far::StencilTableFactory::INTERPOLATE_VARYING;
  varying_stencils_ = std::unique_ptr<OpenSubdiv::Far::StencilTable const>(
      OpenSubdiv::Far::StencilTableFactory::Create(*refiner_, stencil_options));

  const int num_fvar_channels = refiner_->GetNumFVarChannels();
  stencil_options.interpolationMode =
      OpenSubdiv::Far::StencilTableFactory::INTERPOLATE_FACE_VARYING;
  for (int i = 0; i < num_fvar_channels; ++i) {
    stencil_options.fvarChannel = i;
    face_varying_stencils_.push_back(
        std::unique_ptr<const OpenSubdiv::Far::StencilTable>(
            OpenSubdiv::Far::StencilTableFactory::Create(*refiner_,
                                                         stencil_options)));
  }

  // The patch table holds one patch per refined face that is not a hole.
  const int max_level = refiner_->GetMaxLevel();
  const OpenSubdiv::Far::TopologyLevel& last_level =
      refiner_->GetLevel(max_level);
  refined_to_coarse_map_.reserve(last_level.GetNumFaces());
  for (int face = 0; face < last_level.GetNumFaces(); ++face) {
    if (last_level.IsFaceHole(face)) continue;
    int parent_face_index = face;
    for (int level = max_level; level > 0; --level) {
      parent_face_index =
          refiner_->GetLevel(level).GetFaceParentFace(parent_face_index);
    }
    refined_to_coarse_map_.push_back(parent_face_index);
  }

  // If all faces are holes, there are no patches. OpenSubdiv's patch table
  // construction does not support this case, so skip subdivision entirely.
  if (refined_to_coarse_map_.empty()) {
    Clear();
    return;
  }

  OpenSubdiv::Far::PatchTableFactory::Options patch_options(refine_level);
  if (num_fvar_channels > 0) {
    patch_options.generateFVarTables = true;
  }
  patch_table_ = std::unique_ptr<OpenSubdiv::Far::PatchTable const>(
      OpenSubdiv::Far::PatchTableFactory::Create(*refiner_, patch_options));

  const OpenSubdiv::Far::Index* refined_indices_ptr =
      patch_table_->GetPatchControlVerticesTable().data();
  const size_t num_refined_indices =
      patch_table_->GetPatchControlVerticesTable().size();
  if (num_refined_indices > 0) {
    refined_face_vertex_indices_.assign(
        refined_indices_ptr, refined_indices_ptr + num_refined_indices);
  }

  if (scheme == PxOsdOpenSubdivTokens->loop) {
    refined_face_vertex_counts_.assign(num_refined_indices / 3, 3);
  } else {
    refined_face_vertex_counts_.assign(num_refined_indices / 4, 4);
  }
}

void SubdivisionEvaluator::Clear() {
  refiner_.reset();
  vertex_stencils_.reset();
  varying_stencils_.reset();
  face_varying_stencils_.clear();
  patch_table_.reset();
  refined_to_coarse_map_.clear();
  fvar_primvar_to_channel_.clear();
  fvar_indices_.clear();
  refined_face_vertex_counts_.clear();
  refined_face_vertex_indices_.clear();
}

void SubdivisionEvaluator::RefineTopology(MeshGeometry& mesh) const {
  if (!IsSubdivided()) return;
  mesh.face_vertex_counts = refined_face_vertex_counts_;
  mesh.face_vertex_indices = refined_face_vertex_indices_;
  // OpenSubdiv refines `leftHanded` meshes into right-handed faces.
  mesh.left_handed = false;
  mesh.hole_indices = {};
  const size_t num_refined = refined_to_coarse_map_.size();
  VtIntArray mapped(num_refined);
  int* dst_ptr = mapped.data();
  for (size_t i = 0; i < num_refined; ++i) {
    dst_ptr[i] = mesh.face_material_indices[refined_to_coarse_map_[i]];
  }
  mesh.face_material_indices = std::move(mapped);
}

template <typename T>
VtValue SubdivisionEvaluator::RefinePrimvarImpl(
    const VtArray<T>& initial_values,
    const OpenSubdiv::Far::StencilTable* stencil, int fvar_channel) const {
  // Truncated primvars are returned unrefined, to be removed by
  // `GeometryProcessor::RemoveTruncatedPrimvars`.
  if (initial_values.size() <
      static_cast<size_t>(stencil->GetNumControlVertices())) {
    return VtValue(initial_values);
  }

  if (fvar_channel < 0) {
    VtArray<T> refined_values = EvalSubdivisionStencil(initial_values, stencil,
                                                       /*include_coarse=*/true);
    return VtValue(std::move(refined_values));
  }

  // If the primvar is face-varying, we only need the refined values and flatten
  // them via the patch table's face-varying value indices.
  const VtArray<T> refined_values =
      EvalSubdivisionStencil(initial_values, stencil, /*include_coarse=*/false);
  const auto& fvar_indices = patch_table_->GetFVarValues(fvar_channel);
  const size_t num_fvar = fvar_indices.size();
  VtArray<T> flattened_values(num_fvar);
  T* dst_ptr = flattened_values.data();
  for (size_t i = 0; i < num_fvar; ++i) {
    dst_ptr[i] = refined_values[fvar_indices[i]];
  }
  return VtValue(std::move(flattened_values));
}

bool SubdivisionEvaluator::CanRefine(const VtValue& value) {
  return VisitRefinableArray(value, [](const auto&) { return true; });
}

std::pair<VtIntArray, VtValue> SubdivisionEvaluator::WeldFaceVarying(
    const VtValue& value, const VtIntArray& face_vertex_indices,
    size_t num_points) {
  if (value.GetArraySize() < face_vertex_indices.size()) return {{}, value};
  return VisitRefinableArray(value, [&](const auto& src) {
    return WeldFaceVaryingImpl(src, face_vertex_indices, num_points);
  });
}

VtValue SubdivisionEvaluator::RefinePrimvar(const VtValue& value,
                                            HdInterpolation interpolation,
                                            const TfToken& token) const {
  if (!IsSubdivided() || interpolation == HdInterpolationConstant) {
    return value;
  }
  if (!CanRefine(value)) {
    return {};
  }

  // Uniform primvars hold one value per face, which refined faces inherit from
  // their parent coarse face. Truncated primvars are returned unrefined, to be
  // removed by `GeometryProcessor::RemoveTruncatedPrimvars`.
  if (interpolation == HdInterpolationUniform) {
    return VisitRefinableArray(value, [&](const auto& src) -> VtValue {
      if (src.size() < static_cast<size_t>(refiner_->GetLevel(0).GetNumFaces()))
        return value;
      std::decay_t<decltype(src)> dst(refined_to_coarse_map_.size());
      auto* dst_ptr = dst.data();
      for (size_t i = 0; i < refined_to_coarse_map_.size(); ++i) {
        dst_ptr[i] = src[refined_to_coarse_map_[i]];
      }
      return VtValue(std::move(dst));
    });
  }

  int fvar_channel = -1;
  const OpenSubdiv::Far::StencilTable* stencil = nullptr;
  if (interpolation == HdInterpolationFaceVarying) {
    auto it = fvar_primvar_to_channel_.find(token);
    if (it != fvar_primvar_to_channel_.end()) {
      fvar_channel = it->second;
      if (fvar_channel >= 0 &&
          static_cast<size_t>(fvar_channel) < face_varying_stencils_.size()) {
        stencil = face_varying_stencils_[fvar_channel].get();
      }
    }
  } else if (interpolation == HdInterpolationVertex) {
    stencil = vertex_stencils_.get();
  } else if (interpolation == HdInterpolationVarying) {
    stencil = varying_stencils_.get();
  }

  if (!stencil) {
    return {};
  }

  return VisitRefinableArray(value, [&](const auto& src) -> VtValue {
    using ArrayT = std::decay_t<decltype(src)>;
    if constexpr (std::is_same_v<ArrayT, VtIntArray> ||
                  std::is_same_v<ArrayT, VtBoolArray>) {
      // Integer and boolean primvars are interpolated as floats.
      return RefinePrimvarImpl(VtFloatArray(src.begin(), src.end()), stencil,
                               fvar_channel);
    } else {
      return RefinePrimvarImpl(src, stencil, fvar_channel);
    }
  });
}

PXR_NAMESPACE_CLOSE_SCOPE
