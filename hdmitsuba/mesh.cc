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

#include "hdmitsuba/mesh.h"

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <mitsuba/core/vector.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/trace/trace.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/hd/extComputationUtils.h>
#include <pxr/imaging/hd/geomSubset.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/pxOsd/tokens.h>
#include <pxr/pxr.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/instancer.h"
#include "hdmitsuba/light.h"
#include "hdmitsuba/mesh/geometry_processor.h"
#include "hdmitsuba/mesh/subdivision.h"
#include "hdmitsuba/motion.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/render_param.h"
#include "hdmitsuba/scene_manager.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

bool ValidateNormalsSize(const VtValue& value, HdInterpolation interpolation,
                         size_t vertex_count, size_t face_count,
                         size_t corner_count) {
  size_t size = 0;
  if (value.IsHolding<VtVec3fArray>()) {
    size = value.UncheckedGet<VtVec3fArray>().size();
  } else if (value.IsHolding<GfVec3f>()) {
    size = 1;
  } else {
    return true;
  }

  switch (interpolation) {
    case HdInterpolationConstant:
      return size == 1;
    case HdInterpolationUniform:
      return size == face_count;
    case HdInterpolationVertex:
    case HdInterpolationVarying:
      return size == vertex_count;
    case HdInterpolationFaceVarying:
      return size == corner_count;
    default:
      return false;
  }
}

std::optional<LightSpec> GetMeshEmitterSpec(
    const HdContainerDataSourceHandle& prim_source, const SdfPath& id) {
  const HdContainerDataSourceHandle light =
      HdLightSchema::GetFromParent(prim_source).GetContainer();
  if (!light ||
      !HdSampledDataSource::Cast(light->Get(HdLightTokens->intensity))) {
    return std::nullopt;
  }
  LightSpec spec;
  spec.id = id;
  spec.emission = GetLightBaseEmission(light);
  spec.normalize = GetParam<bool>(light, HdLightTokens->normalize, false);
  spec.shaping = GetShapingSpec(light, id);
  // Meshes bake their transform into the vertices, so the `ies` light frame is
  // given explicitly. USD lights emit along -Z, the `ies` emitter along +Z.
  spec.transform = MotionTransform::Static(
      UsdToMitsubaTransform(GetPrimTransform(prim_source)) *
      ScalarAffineTransform4f::rotate(mitsuba::Vector<float, 3>(1, 0, 0), 180));
  return spec;
}

}  // namespace

TF_DEFINE_PUBLIC_TOKENS(HdMitsubaMeshTokens, HDMITSUBA_MESH_TOKENS);

HdMitsubaMesh::HdMitsubaMesh(const SdfPath& id) : HdMesh(id) {}

HdDirtyBits HdMitsubaMesh::GetInitialDirtyBitsMask() const {
  return HdChangeTracker::AllDirty;
}

HdDirtyBits HdMitsubaMesh::_PropagateDirtyBits(HdDirtyBits bits) const {
  return bits;
}

void HdMitsubaMesh::Sync(HdSceneDelegate* sceneDelegate,
                         HdRenderParam* renderParam, HdDirtyBits* dirtyBits,
                         const TfToken& /*reprToken*/) {
  TRACE_FUNCTION();
  if (*dirtyBits == HdChangeTracker::Clean) {
    return;
  }
  _UpdateInstancer(sceneDelegate, dirtyBits);
  HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(),
                                        GetInstancerId());
  TF_DEBUG(HDMITSUBA_SYNC).Msg("HdMitsubaMesh::Sync: %s\n", GetId().GetText());

  auto* mitsuba_render_param = static_cast<HdMitsubaRenderParam*>(renderParam);
  auto* scene = mitsuba_render_param->GetScene();

  // Visibility changes can make the mesh visible or invisible.
  bool visible = GetPrimVisible(GetPrimDataSource(sceneDelegate, GetId()));
  if ((*dirtyBits & HdChangeTracker::DirtyVisibility) && visible) {
    *dirtyBits |= HdChangeTracker::AllDirty;
  }
  if (!visible) {
    RemoveFromScene(scene);
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  // Update topology and/or primvars if the corresponding bits are set.
  int refine_level = refine_level_;
  if (refine_level_ < 0 ||
      (*dirtyBits &
       (HdChangeTracker::DirtyDisplayStyle | HdChangeTracker::DirtyPrimvar |
        HdChangeTracker::DirtyTopology)) != 0) {
    refine_level = ResolveRefineLevel(sceneDelegate);
  }
  bool topology_dirty =
      (*dirtyBits &
       (HdChangeTracker::DirtyTopology | HdChangeTracker::DirtySubdivTags |
        HdChangeTracker::DirtyMaterialId)) != 0 ||
      refine_level != refine_level_;
  SubdivisionEvaluator::FVarValuesMap fvar_values;
  if (!topology_dirty && subdiv_evaluator_.IsSubdivided() &&
      (*dirtyBits & HdChangeTracker::DirtyPrimvar) != 0) {
    SubdivisionEvaluator::FVarIndicesMap indices;
    std::tie(indices, fvar_values) = GetFVarData(sceneDelegate);
    topology_dirty = indices != subdiv_evaluator_.FVarIndices();
  }
  const bool primvars_dirty =
      (*dirtyBits &
       (HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyPoints |
        HdChangeTracker::DirtyNormals)) != 0;
  const bool scene_update_dirty =
      (*dirtyBits &
       (HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyInstancer |
        HdChangeTracker::DirtyInstanceIndex |
        HdChangeTracker::DirtyDoubleSided | HdMitsubaMesh::DirtyLight |
        kDirtyMitsubaParams)) != 0;

  if (topology_dirty) {
    *dirtyBits |= HdChangeTracker::DirtyTopology |
                  HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyNormals |
                  HdChangeTracker::DirtyPrimvar;
  }
  // The points are fetched before the topology is synced, which validates
  // their (coarse) count before allocating per-point memory.
  VtValue points;
  if (*dirtyBits & HdChangeTracker::DirtyPoints) {
    points = FetchPoints(sceneDelegate);
    num_points_ = points.GetArraySize();
  }
  if (topology_dirty) {
    fvar_values = SyncTopology(sceneDelegate, refine_level);
  }

  if (topology_dirty || primvars_dirty || scene_update_dirty) {
    // Inconsistent topologies would be read out of bounds by the geometry
    // pipeline, so such meshes are not rendered (like in Storm). The topology
    // is validated in `SyncTopology` (before syncing primvars, which would be
    // refined by a stale subdivision evaluator), the (possibly animated)
    // points in O(1).
    if (num_referenced_points_ && (topology_dirty || primvars_dirty)) {
      SyncPrimvars(sceneDelegate, *dirtyBits, fvar_values, points);
    }
    if (!num_referenced_points_ ||
        !GeometryProcessor::ValidatePointCount(GetId(), *num_referenced_points_,
                                               num_points_)) {
      RemoveFromScene(scene);
      refine_level_ = -1;  // Fully re-sync the mesh once it is valid.
      *dirtyBits = HdChangeTracker::Clean;
      return;
    }
    UpdateScene(sceneDelegate, renderParam, *dirtyBits);
  }

  *dirtyBits = HdChangeTracker::Clean;
}

void HdMitsubaMesh::Finalize(HdRenderParam* renderParam) {
  RemoveFromScene(static_cast<HdMitsubaRenderParam*>(renderParam)->GetScene());
}

void HdMitsubaMesh::_InitRepr(const TfToken& reprToken,
                              HdDirtyBits* dirtyBits) {
  if (reprToken == HdReprTokens->hull) {
    *dirtyBits |=
        HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyTopology |
        HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyMaterialId;
  }
}

int HdMitsubaMesh::ResolveRefineLevel(HdSceneDelegate* sceneDelegate) const {
  const VtValue subdiv_level_value =
      sceneDelegate->Get(GetId(), HdMitsubaMeshTokens->subdivision_level);
  if (subdiv_level_value.IsHolding<int>()) {
    return subdiv_level_value.UncheckedGet<int>();
  }
  return GetDisplayStyle(sceneDelegate).refineLevel;
}

SubdivisionEvaluator::FVarValuesMap HdMitsubaMesh::SyncTopology(
    HdSceneDelegate* sceneDelegate, int refine_level) {
  TRACE_FUNCTION();
  refine_level_ = refine_level;
  HdMeshTopology topology =
      HdMeshTopology(GetMeshTopology(sceneDelegate), refine_level);
  num_referenced_points_ = GeometryProcessor::ValidateTopology(
      GetId(), topology.GetFaceVertexCounts(), topology.GetFaceVertexIndices());
  // Welding faceVarying primvars and OpenSubdiv allocate memory per referenced
  // point, so validate them against the points first.
  if (num_referenced_points_ &&
      !GeometryProcessor::ValidatePointCount(GetId(), *num_referenced_points_,
                                             num_points_)) {
    num_referenced_points_.reset();
  }
  if (!num_referenced_points_) return {};

  geometry_.face_vertex_counts = topology.GetFaceVertexCounts();
  geometry_.face_vertex_indices = topology.GetFaceVertexIndices();
  coarse_face_vertex_indices_ = geometry_.face_vertex_indices;
  geometry_.left_handed =
      topology.GetOrientation() == PxOsdOpenSubdivTokens->leftHanded;
  geometry_.is_smooth_surface = IsSmoothScheme(topology.GetScheme());
  geometry_.hole_indices = topology.GetHoleIndices();
  std::vector<std::pair<SdfPath, VtIntArray>> subsets;
  for (const HdGeomSubset& subset : topology.GetGeomSubsets()) {
    // Faces of subsets without a material binding use the mesh's material.
    if (!subset.materialId.IsEmpty()) {
      subsets.emplace_back(subset.materialId, subset.indices);
    }
  }
  GeometryProcessor::AssignFaceMaterials(
      subsets, sceneDelegate->GetMaterialId(GetId()), geometry_);

  SubdivisionEvaluator::FVarIndicesMap fvar_indices;
  SubdivisionEvaluator::FVarValuesMap fvar_values;
  if (refine_level > 0 && geometry_.is_smooth_surface) {
    std::tie(fvar_indices, fvar_values) = GetFVarData(sceneDelegate);
  }

  topology.SetSubdivTags(GetSubdivTags(sceneDelegate));

  subdiv_evaluator_.Initialize(topology.GetPxOsdMeshTopology(), refine_level,
                               fvar_indices, TfToken(GetId().GetText()));
  subdiv_evaluator_.RefineTopology(geometry_);
  return fvar_values;
}

void HdMitsubaMesh::UpdateScene(HdSceneDelegate* sceneDelegate,
                                HdRenderParam* renderParam,
                                HdDirtyBits dirtyBits) {
  TRACE_FUNCTION();
  auto* mitsuba_render_param = static_cast<HdMitsubaRenderParam*>(renderParam);
  auto* scene = mitsuba_render_param->GetScene();
  auto id = GetId();
  auto points_it = geometry_.primvars.find(HdTokens->points);
  if (points_it == geometry_.primvars.end() ||
      points_it->second.value.IsEmpty() ||
      points_it->second.value.UncheckedGet<VtVec3fArray>().empty()) {
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg("Mesh %s has no points. Removing from scene.\n", id.GetText());
    RemoveFromScene(scene);
    return;
  }

  const HdContainerDataSourceHandle prim_source =
      GetPrimDataSource(sceneDelegate, id);
  std::optional<LightSpec> emitter_spec = GetMeshEmitterSpec(prim_source, id);

  GfMatrix4d transform = GetPrimTransform(prim_source);
  std::vector<MotionTransform> instance_transforms;
  bool motion_wrapped = false;
  const SdfPath& instancer_id = GetInstancerId();
  if (!instancer_id.IsEmpty()) {
    instance_transforms =
        static_cast<HdMitsubaInstancer*>(
            sceneDelegate->GetRenderIndex().GetInstancer(instancer_id))
            ->ComputeInstanceTransforms(id);
    if (instance_transforms.empty()) {
      RemoveFromScene(scene);
      return;
    }
  } else {
    MotionTransform motion_transform =
        SampleTransform(prim_source, GetMotionInterval(sceneDelegate),
                        /*uniform=*/true)
            .Map([](const GfMatrix4d& m) { return UsdToMitsubaTransform(m); });
    if (motion_transform.IsAnimated()) {
      // Transform motion blur requires wrapping the mesh in a Mitsuba instance.
      // The static `transform` is kept for the SceneManager, which falls back
      // to it if the mesh carries an emitter or sensor.
      motion_wrapped = true;
      instance_transforms.push_back(std::move(motion_transform));
    }
  }

  MeshSpec spec;
  spec.id = id;
  spec.geometry = geometry_;
  GeometryProcessor::RemoveTruncatedPrimvars(
      id, spec.geometry.primvars,
      points_it->second.value.UncheckedGet<VtVec3fArray>().size(),
      spec.geometry.face_vertex_counts.size(),
      spec.geometry.face_vertex_indices.size());

  static const TfToken kSt("st");
  auto has_primvar = [&](const TfToken& name, auto elem_tag) {
    using Elem = decltype(elem_tag);
    auto it = spec.geometry.primvars.find(name);
    if (it == spec.geometry.primvars.end()) return false;
    const VtValue& val = it->second.value;
    if (val.IsHolding<VtArray<Elem>>()) {
      return !val.UncheckedGet<VtArray<Elem>>().empty();
    }
    return it->second.interpolation == HdInterpolationConstant &&
           val.IsHolding<Elem>();
  };
  // Mitsuba's mesh layout (normals and texcoords presence) is fixed at
  // creation.
  const uint8_t layout = (has_primvar(HdTokens->normals, GfVec3f()) ? 1 : 0) |
                         (has_primvar(kSt, GfVec2f()) ? 2 : 0);

  bool needs_rebuild = (dirtyBits & HdChangeTracker::DirtyTopology) != 0 ||
                       layout != primvar_layout_;
  primvar_layout_ = layout;

  if (!in_scene_ || (dirtyBits & kDirtyMitsubaParams) != 0) {
    ScopedResolverCache resolver_cache(
        mitsuba_render_param->ResolverCacheData());
    const HdContainerDataSourceHandle mitsuba_ds =
        GetMitsubaDataSource(prim_source);
    mitsuba_emitter_spec_ = SanitizeEmitterSpec(
        ParsePluginSpec(mitsuba_ds, kMitsubaEmitterNamespace), id);
    shape_spec_ = SanitizeShapeSpec(
        ParsePluginSpec(mitsuba_ds, kMitsubaShapeNamespace), id);
  }

  spec.transform = transform;
  spec.emitter_spec = std::move(emitter_spec);
  spec.mitsuba_emitter_spec = mitsuba_emitter_spec_;
  spec.shape_spec = shape_spec_;
  spec.instance_transforms = std::move(instance_transforms);
  spec.motion_wrapped = motion_wrapped;
  spec.needs_rebuild = needs_rebuild;
  spec.dirty_bits = dirtyBits;
  spec.double_sided = IsDoubleSided(sceneDelegate);
  spec.visibility = GetShapeVisibility(prim_source);
  scene->SyncMesh(std::move(spec));
  in_scene_ = true;
}

void HdMitsubaMesh::RemoveFromScene(SceneManager* scene) {
  if (std::exchange(in_scene_, false)) {
    scene->RemoveShape(GetId());
  }
}

absl::flat_hash_map<TfToken, HdPrimvarDescriptor, TfToken::HashFunctor>
HdMitsubaMesh::GetAllPrimvarDescriptors(HdSceneDelegate* sceneDelegate) {
  static const HdInterpolation interpolations[] = {
      HdInterpolationConstant, HdInterpolationUniform, HdInterpolationVertex,
      HdInterpolationFaceVarying, HdInterpolationVarying};
  absl::flat_hash_map<TfToken, HdPrimvarDescriptor, TfToken::HashFunctor>
      primvar_descriptors;
  for (const auto& interpolation : interpolations) {
    auto descriptors = GetPrimvarDescriptors(sceneDelegate, interpolation);
    for (const auto& descriptor : descriptors) {
      primvar_descriptors[descriptor.name] = descriptor;
    }
  }
  return primvar_descriptors;
}

std::pair<SubdivisionEvaluator::FVarIndicesMap,
          SubdivisionEvaluator::FVarValuesMap>
HdMitsubaMesh::GetFVarData(HdSceneDelegate* sceneDelegate) {
  SubdivisionEvaluator::FVarIndicesMap fvar_indices;
  SubdivisionEvaluator::FVarValuesMap fvar_values;
  for (const auto& primvar :
       GetPrimvarDescriptors(sceneDelegate, HdInterpolationFaceVarying)) {
    // Subdivided meshes recompute their normals.
    if (primvar.name == HdTokens->normals) continue;
    VtIntArray indices;
    VtValue value = primvar.indexed ? GetIndexedPrimvar(sceneDelegate,
                                                        primvar.name, &indices)
                                    : GetPrimvar(sceneDelegate, primvar.name);
    if (SubdivisionEvaluator::CanRefine(value)) {
      if (indices.empty()) {
        std::tie(indices, value) = SubdivisionEvaluator::WeldFaceVarying(
            value, coarse_face_vertex_indices_, *num_referenced_points_);
      }
      fvar_indices[primvar.name] = std::move(indices);
      fvar_values[primvar.name] = std::move(value);
    }
  }
  return {std::move(fvar_indices), std::move(fvar_values)};
}

VtValue HdMitsubaMesh::FetchPoints(HdSceneDelegate* sceneDelegate) {
  // UsdSkel provides skinned points as a computed primvar.
  for (const auto& desc : sceneDelegate->GetExtComputationPrimvarDescriptors(
           GetId(), HdInterpolationVertex)) {
    if (desc.name == HdTokens->points) {
      return HdExtComputationUtils::GetComputedPrimvarValues(
          {desc}, sceneDelegate)[HdTokens->points];
    }
  }
  return GetPrimvar(sceneDelegate, HdTokens->points);
}

void HdMitsubaMesh::SyncPrimvars(
    HdSceneDelegate* sceneDelegate, HdDirtyBits dirtyBits,
    const SubdivisionEvaluator::FVarValuesMap& fvar_values,
    const VtValue& points) {
  TRACE_FUNCTION();
  TF_DEBUG(HDMITSUBA_SYNC)
      .Msg("SyncPrimvars for %s dirtyBits: %d subdivided: %d\n",
           GetId().GetText(), dirtyBits, subdiv_evaluator_.IsSubdivided());
  const bool need_descriptors =
      (dirtyBits &
       (HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyNormals)) != 0;
  absl::flat_hash_map<TfToken, HdPrimvarDescriptor, TfToken::HashFunctor>
      primvar_descriptors;
  if (need_descriptors) {
    primvar_descriptors = GetAllPrimvarDescriptors(sceneDelegate);
  }

  // Remove primvars that no longer exist from the primvar map.
  // Protect built-in geometric attributes (points, normals) from removal.
  if (dirtyBits & HdChangeTracker::DirtyPrimvar) {
    for (auto it = geometry_.primvars.begin();
         it != geometry_.primvars.end();) {
      if (it->first != HdTokens->points && it->first != HdTokens->normals &&
          !primvar_descriptors.contains(it->first)) {
        it = geometry_.primvars.erase(it);
      } else {
        ++it;
      }
    }
  }

  const SdfPath& id = GetId();
  if (subdiv_evaluator_.IsSubdivided()) {
    geometry_.primvars.erase(HdTokens->normals);
  }

  // Query and evaluate computed primvars.
  HdExtComputationPrimvarDescriptorVector computed_primvar_descs;
  for (size_t i = 0; i < HdInterpolationCount; ++i) {
    HdInterpolation interp = static_cast<HdInterpolation>(i);
    auto descs = sceneDelegate->GetExtComputationPrimvarDescriptors(id, interp);
    for (const auto& desc : descs) {
      // The points were already fetched (see `FetchPoints`).
      if (desc.name != HdTokens->points &&
          HdChangeTracker::IsPrimvarDirty(dirtyBits, id, desc.name)) {
        computed_primvar_descs.push_back(desc);
      }
    }
  }

  HdExtComputationUtils::ValueStore computed_values;
  if (!computed_primvar_descs.empty()) {
    computed_values = HdExtComputationUtils::GetComputedPrimvarValues(
        computed_primvar_descs, sceneDelegate);
  }

  // Helper to resolve the value (computed vs standard)
  auto resolve_primvar_value = [&](const TfToken& name,
                                   bool unflattened = false) -> VtValue {
    if (name == HdTokens->points) {
      return points;
    }
    auto it = computed_values.find(name);
    if (it != computed_values.end()) {
      return it->second;
    }
    if (unflattened) {
      return fvar_values.at(name);
    }
    return GetPrimvar(sceneDelegate, name);
  };

  // Helper to sync and refine a primvar
  auto sync_primvar = [&](const TfToken& name, HdInterpolation interpolation) {
    // FaceVarying primvars are refined on their unflattened values, matching
    // the topology of their OpenSubdiv channel.
    VtValue value =
        resolve_primvar_value(name, subdiv_evaluator_.HasFVarChannel(name));
    if (value.IsEmpty()) return;
    if (subdiv_evaluator_.IsSubdivided()) {
      value = subdiv_evaluator_.RefinePrimvar(value, interpolation, name);
      if (value.IsEmpty()) {
        geometry_.primvars.erase(name);
        return;
      }
    }
    geometry_.primvars[name] = {std::move(value), interpolation};
  };

  // 1. Explicitly sync points (built-in geometric attribute)
  if (dirtyBits & HdChangeTracker::DirtyPoints) {
    sync_primvar(HdTokens->points, HdInterpolationVertex);
  }

  // 2. Explicitly sync normals (only if no subdivision is used).
  if (!subdiv_evaluator_.IsSubdivided() &&
      ((dirtyBits & HdChangeTracker::DirtyNormals) ||
       HdChangeTracker::IsPrimvarDirty(dirtyBits, id, HdTokens->normals))) {
    VtValue value = resolve_primvar_value(HdTokens->normals);
    if (value.IsEmpty()) {
      geometry_.primvars.erase(HdTokens->normals);
    } else {
      const HdInterpolation interpolation =
          primvar_descriptors.contains(HdTokens->normals)
              ? primvar_descriptors.at(HdTokens->normals).interpolation
              : HdInterpolationVertex;
      const size_t face_count = geometry_.face_vertex_counts.size();
      const size_t corner_count = geometry_.face_vertex_indices.size();
      if (ValidateNormalsSize(value, interpolation, num_points_, face_count,
                              corner_count)) {
        geometry_.primvars[HdTokens->normals] = {std::move(value),
                                                 interpolation};
      } else {
        geometry_.primvars.erase(HdTokens->normals);
        size_t actual_size = value.IsHolding<VtVec3fArray>()
                                 ? value.UncheckedGet<VtVec3fArray>().size()
                                 : 0;
        // Only warn if the user explicitly authored a non-empty array with
        // incorrect length (>1)
        if (actual_size > 1) {
          TF_WARN(
              "Ignored invalid normals for %s (size mismatch). "
              "Interpolation: %d, Actual size: %zu, Expected (Vertex: %zu, "
              "Face: "
              "%zu, Corner: %zu)",
              id.GetText(), static_cast<int>(interpolation), actual_size,
              num_points_, face_count, corner_count);
        }
      }
    }
  }

  // 3. Sync user primvars
  if (dirtyBits & HdChangeTracker::DirtyPrimvar) {
    for (auto const& [token, descriptor] : primvar_descriptors) {
      // Skip explicitly handled attributes
      if (token == HdTokens->points || token == HdTokens->normals ||
          token == HdMitsubaMeshTokens->subdivision_level ||
          token == HdMitsubaUtilsTokens->visibility ||
          token == HdMitsubaMotionTokens->motion_samples) {
        continue;
      }
      TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncPrimvar: %s\n", token.GetText());
      if (HdChangeTracker::IsPrimvarDirty(dirtyBits, id, token)) {
        sync_primvar(token, descriptor.interpolation);
      }
    }
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
