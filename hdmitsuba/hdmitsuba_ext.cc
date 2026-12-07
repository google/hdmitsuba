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

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <absl/container/flat_hash_set.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/logger.h>
#include <mitsuba/core/object.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/pxOsd/meshTopology.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primFlags.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/curves.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/tokens.h>
#include <pxr/usd/usdSkel/animQuery.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/blendShapeQuery.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdSkel/utils.h>

#include "hdmitsuba/ies_emitter.h"
#include "hdmitsuba/materialx/compiler.h"
#include "hdmitsuba/mesh/displacement.h"
#include "hdmitsuba/mesh/geometry_processor.h"
#include "hdmitsuba/mesh/subdivision.h"
#include "hdmitsuba/motion.h"
#include "hdmitsuba/prim_translator.h"
#include "hdmitsuba/spherical_harmonics.h"
#include "hdmitsuba/texture_cache.h"
#include "hdmitsuba/utils.h"
#include "nanobind/usd.h"

NANOBIND_BOOST_CASTER(pxr::VtIntArray, "Vt.IntArray");
NANOBIND_BOOST_CASTER(pxr::VtVec3fArray, "Vt.Vec3fArray");
NANOBIND_BOOST_CASTER(pxr::VtVec2fArray, "Vt.Vec2fArray");
NANOBIND_BOOST_CASTER(pxr::GfMatrix4d, "Gf.Matrix4d");
NANOBIND_BOOST_CASTER(pxr::GfQuatf, "Gf.Quatf");

namespace nb = nanobind;
PXR_NAMESPACE_USING_DIRECTIVE

namespace {

using mitsuba::ClassName;
using mitsuba::Color;
using mitsuba::Error;
using mitsuba::Spectrum;
namespace dr = drjit;

// The coarse mesh geometry of a UsdGeomMesh with its subdivision settings.
// The material ids are the paths of the GeomSubsets, and the empty path for
// the faces not covered by any subset.
struct MeshExtractionData : public MeshGeometry {
  SdfPath id;
  TfToken scheme;
  TfToken interp_boundary = PxOsdOpenSubdivTokens->edgeAndCorner;
  TfToken face_varying_interp = PxOsdOpenSubdivTokens->cornersPlus1;
  TfToken triangle_subdiv = PxOsdOpenSubdivTokens->catmullClark;
  VtIntArray crease_indices, crease_lengths, corner_indices;
  VtFloatArray crease_sharpnesses, corner_sharpnesses;
  // Unflattened values and indices (empty if not indexed) of faceVarying
  // primvars, which are subdivided using their own face-varying topology.
  absl::flat_hash_map<TfToken, VtValue, TfToken::HashFunctor>
      unflattened_fvar_values;
  absl::flat_hash_map<TfToken, VtIntArray, TfToken::HashFunctor> fvar_indices;

  PxOsdMeshTopology GetTopology() const {
    PxOsdSubdivTags tags(interp_boundary, face_varying_interp, TfToken(),
                         triangle_subdiv, crease_indices, crease_lengths,
                         crease_sharpnesses, corner_indices,
                         corner_sharpnesses);
    return PxOsdMeshTopology(scheme,
                             left_handed ? PxOsdOpenSubdivTokens->leftHanded
                                         : PxOsdOpenSubdivTokens->rightHanded,
                             face_vertex_counts, face_vertex_indices,
                             hole_indices, tags);
  }
};

HdInterpolation UsdInterpolationToHdInterpolation(const TfToken& interp) {
  if (interp == UsdGeomTokens->constant) return HdInterpolationConstant;
  if (interp == UsdGeomTokens->uniform) return HdInterpolationUniform;
  if (interp == UsdGeomTokens->vertex) return HdInterpolationVertex;
  if (interp == UsdGeomTokens->varying) return HdInterpolationVarying;
  if (interp == UsdGeomTokens->faceVarying) return HdInterpolationFaceVarying;
  return HdInterpolationConstant;
}

// Applies the UsdSkel blend shapes and skinning bound to `prim` to its
// `points` and (possibly empty) `normals`, in the local space of `prim`.
void ApplySkelDeformation(const UsdPrim& prim, UsdTimeCode time,
                          VtVec3fArray& points, VtVec3fArray& normals) {
  UsdSkelRoot skel_root = UsdSkelRoot::Find(prim);
  if (!skel_root) return;
  UsdSkelCache skel_cache;
  skel_cache.Populate(skel_root, UsdPrimDefaultPredicate);
  UsdSkelSkinningQuery skinning_query = skel_cache.GetSkinningQuery(prim);
  if (!skinning_query) return;

  std::vector<UsdSkelBinding> bindings;
  skel_cache.ComputeSkelBindings(skel_root, &bindings, UsdPrimDefaultPredicate);
  UsdSkelSkeletonQuery skel_query;
  for (const auto& binding : bindings) {
    for (const auto& target : binding.GetSkinningTargets()) {
      if (target.GetPrim() == prim) {
        skel_query = skel_cache.GetSkelQuery(binding.GetSkeleton());
        break;
      }
    }
    if (skel_query) break;
  }
  if (!skel_query) return;

  // Blend shapes are applied before skinning. Like UsdSkelImaging, this
  // ignores the normal offsets.
  const UsdSkelAnimQuery& anim_query = skel_query.GetAnimQuery();
  VtFloatArray anim_weights, weights, sub_shape_weights;
  VtUIntArray blend_shape_indices, sub_shape_indices;
  UsdSkelBlendShapeQuery blend_shape_query{UsdSkelBindingAPI(prim)};
  if (skinning_query.HasBlendShapes() && anim_query &&
      anim_query.ComputeBlendShapeWeights(&anim_weights, time) &&
      skinning_query.GetBlendShapeMapper()->Remap(anim_weights, &weights) &&
      blend_shape_query.ComputeSubShapeWeights(weights, &sub_shape_weights,
                                               &blend_shape_indices,
                                               &sub_shape_indices)) {
    blend_shape_query.ComputeDeformedPoints(
        sub_shape_weights, blend_shape_indices, sub_shape_indices,
        blend_shape_query.ComputeBlendShapePointIndices(),
        blend_shape_query.ComputeSubShapePointOffsets(), points);
  }

  VtMatrix4dArray skinning_xforms;
  if (!skel_query.ComputeSkinningTransforms(&skinning_xforms, time)) {
    return;
  }

  bool skinned_points = false;
  if (!points.empty()) {
    skinned_points =
        skinning_query.ComputeSkinnedPoints(skinning_xforms, &points, time);
  }

  bool skinned_normals = false;
  if (!normals.empty()) {
    skinned_normals =
        skinning_query.ComputeSkinnedNormals(skinning_xforms, &normals, time);
  }

  if (skinned_points || skinned_normals) {
    UsdGeomXformCache xform_cache(time);
    GfMatrix4d skel_local_to_world =
        xform_cache.GetLocalToWorldTransform(skel_query.GetPrim());
    GfMatrix4d prim_local_to_world = xform_cache.GetLocalToWorldTransform(prim);
    GfMatrix4d skel_to_prim_local =
        skel_local_to_world * prim_local_to_world.GetInverse();

    if (skinned_points) {
      GfVec3f* pts_ptr = points.data();
      const size_t n = points.size();
      for (size_t i = 0; i < n; ++i) {
        pts_ptr[i] = GfVec3f(skel_to_prim_local.Transform(pts_ptr[i]));
      }
    }
    if (skinned_normals) {
      GfMatrix3d skel_to_prim_local_inv_transpose =
          skel_to_prim_local.ExtractRotationMatrix()
              .GetInverse()
              .GetTranspose();
      GfVec3f* nrm_ptr = normals.data();
      const size_t n = normals.size();
      for (size_t i = 0; i < n; ++i) {
        nrm_ptr[i] = GfVec3f(nrm_ptr[i] * skel_to_prim_local_inv_transpose);
      }
    }
  }
}

// Fetches the mesh's vertex positions at a given time.
std::pair<VtVec3fArray, VtVec3fArray> GetMeshPointsAndNormals(
    const UsdPrim& prim, const UsdGeomMesh& mesh, UsdTimeCode time) {
  VtVec3fArray points;
  VtVec3fArray normals;
  if (!mesh.GetPointsAttr().Get(&points, time)) {
    return {points, normals};
  }
  mesh.GetNormalsAttr().Get(&normals, time);
  ApplySkelDeformation(prim, time, points, normals);
  return {std::move(points), std::move(normals)};
}

// Fetches the control points of a curves prim at a given time.
VtVec3fArray ExtractCurvePoints(const UsdPrim& prim, UsdTimeCode time) {
  VtVec3fArray points, normals;
  UsdGeomCurves(prim).GetPointsAttr().Get(&points, time);
  ApplySkelDeformation(prim, time, points, normals);
  return points;
}

MeshExtractionData ExtractMeshData(UsdStagePtr stage, const SdfPath& path,
                                   UsdTimeCode time) {
  MeshExtractionData data;
  data.id = path;

  if (!stage) return data;
  UsdPrim prim = stage->GetPrimAtPath(path);
  if (!prim || !prim.IsA<UsdGeomMesh>()) return data;

  UsdGeomMesh mesh(prim);
  mesh.GetFaceVertexCountsAttr().Get(&data.face_vertex_counts, time);
  mesh.GetFaceVertexIndicesAttr().Get(&data.face_vertex_indices, time);
  mesh.GetSubdivisionSchemeAttr().Get(&data.scheme);
  data.is_smooth_surface = IsSmoothScheme(data.scheme);
  TfToken orientation;
  mesh.GetOrientationAttr().Get(&orientation);
  data.left_handed = orientation == UsdGeomTokens->leftHanded;
  mesh.GetInterpolateBoundaryAttr().Get(&data.interp_boundary, time);
  mesh.GetFaceVaryingLinearInterpolationAttr().Get(&data.face_varying_interp,
                                                   time);
  mesh.GetTriangleSubdivisionRuleAttr().Get(&data.triangle_subdiv, time);
  mesh.GetHoleIndicesAttr().Get(&data.hole_indices, time);
  mesh.GetCreaseIndicesAttr().Get(&data.crease_indices, time);
  mesh.GetCreaseLengthsAttr().Get(&data.crease_lengths, time);
  mesh.GetCreaseSharpnessesAttr().Get(&data.crease_sharpnesses, time);
  mesh.GetCornerIndicesAttr().Get(&data.corner_indices, time);
  mesh.GetCornerSharpnessesAttr().Get(&data.corner_sharpnesses, time);

  UsdGeomPrimvarsAPI primvars_api(mesh);
  for (const UsdGeomPrimvar& primvar : primvars_api.GetPrimvars()) {
    const TfToken name = primvar.GetPrimvarName();
    const HdInterpolation interpolation =
        UsdInterpolationToHdInterpolation(primvar.GetInterpolation());
    VtValue value;
    if (primvar.ComputeFlattened(&value, time) && !value.IsEmpty()) {
      // Subdivided meshes recompute their normals.
      if (interpolation == HdInterpolationFaceVarying &&
          name != HdTokens->normals && SubdivisionEvaluator::CanRefine(value)) {
        primvar.Get(&data.unflattened_fvar_values[name], time);
        primvar.GetIndices(&data.fvar_indices[name], time);
      }
      data.primvars[name] = {std::move(value), interpolation};
    }
  }

  auto [points, normals] = GetMeshPointsAndNormals(prim, mesh, time);

  if (!points.empty()) {
    data.primvars[HdTokens->points] = {VtValue(std::move(points)),
                                       HdInterpolationVertex};
  }

  if (!normals.empty()) {
    data.primvars[HdTokens->normals] = {
        VtValue(std::move(normals)),
        UsdInterpolationToHdInterpolation(mesh.GetNormalsInterpolation())};
  }

  std::vector<std::pair<SdfPath, VtIntArray>> subsets;
  if (UsdGeomSubset::GetFamilyType(mesh, UsdShadeTokens->materialBind) ==
      UsdGeomTokens->nonOverlapping) {
    for (const UsdGeomSubset& subset : UsdGeomSubset::GetGeomSubsets(
             mesh, UsdGeomTokens->face, UsdShadeTokens->materialBind)) {
      VtIntArray indices;
      subset.GetIndicesAttr().Get(&indices, time);
      subsets.emplace_back(subset.GetPath(), std::move(indices));
    }
  }
  GeometryProcessor::AssignFaceMaterials(subsets, SdfPath(), data);
  return data;
}

// Returns the name of the active Mitsuba variant.
std::string ActiveVariant() {
  return nb::cast<std::string>(
      nb::module_::import_("mitsuba").attr("variant")());
}

mitsuba::Object* UnwrapMitsubaObject(const nb::object& obj) {
  if (obj.is_none()) return nullptr;
  return reinterpret_cast<mitsuba::Object*>(
      nb::cast<uintptr_t>(obj.attr("ptr")));
}

// Subdivides `mesh_data` and runs `RunGeometryPipeline` on it, see
// `process_mesh` below.
std::vector<SubMeshOutput> ProcessMesh(
    const MeshExtractionData& mesh_data, int refine_level,
    const GfMatrix4d& transform,
    const std::vector<std::tuple<nb::object, bool, bool,
                                 MeshAttributeRequests>>& displacements,
    const std::set<std::string>& requested_attributes) {
  const auto points_it = mesh_data.primvars.find(HdTokens->points);
  const std::optional<size_t> num_referenced_points =
      GeometryProcessor::ValidateTopology(mesh_data.id,
                                          mesh_data.face_vertex_counts,
                                          mesh_data.face_vertex_indices);
  if (!num_referenced_points ||
      !GeometryProcessor::ValidatePointCount(
          mesh_data.id, *num_referenced_points,
          points_it == mesh_data.primvars.end()
              ? 0
              : points_it->second.value.GetArraySize())) {
    return {};
  }
  SubdivisionEvaluator::FVarIndicesMap fvar_indices;
  SubdivisionEvaluator::FVarValuesMap fvar_values;
  if (refine_level > 0 && mesh_data.is_smooth_surface) {
    for (const auto& [token, indices] : mesh_data.fvar_indices) {
      const VtValue& value = mesh_data.unflattened_fvar_values.at(token);
      std::tie(fvar_indices[token], fvar_values[token]) =
          indices.empty() ? SubdivisionEvaluator::WeldFaceVarying(
                                value, mesh_data.face_vertex_indices,
                                *num_referenced_points)
                          : std::pair{indices, value};
    }
  }
  SubdivisionEvaluator subdiv;
  subdiv.Initialize(mesh_data.GetTopology(), refine_level, fvar_indices,
                    mesh_data.id.GetNameToken());
  MeshGeometry geometry = mesh_data;
  if (subdiv.IsSubdivided()) {
    // Normals will be recomputed after subdivision, skip refining them here.
    geometry.primvars.erase(HdTokens->normals);
    for (auto it = geometry.primvars.begin(); it != geometry.primvars.end();) {
      auto& [token, state] = *it;
      // FaceVarying primvars are refined on their unflattened values.
      if (subdiv.HasFVarChannel(token)) state.value = fvar_values.at(token);
      state.value =
          subdiv.RefinePrimvar(state.value, state.interpolation, token);
      if (state.value.IsEmpty()) {
        it = geometry.primvars.erase(it);
      } else {
        ++it;
      }
    }
    subdiv.RefineTopology(geometry);
  }

  std::vector<MaterialDisplacement> material_displacements;
  material_displacements.reserve(displacements.size());
  for (const auto& [texture, requires_uv, is_vector, attributes] :
       displacements) {
    MaterialDisplacement& displacement = material_displacements.emplace_back();
    displacement.texture = UnwrapMitsubaObject(texture);
    displacement.requires_uv = requires_uv;
    displacement.is_vector = is_vector;
    displacement.attributes = attributes;
  }
  const absl::flat_hash_set<std::string> requested(requested_attributes.begin(),
                                                   requested_attributes.end());

  // Displacement textures are evaluated in the active Mitsuba variant.
  return MI_INVOKE_VARIANT(ActiveVariant(), RunGeometryPipeline, mesh_data.id,
                           geometry, transform, material_displacements,
                           requested);
}

template <typename Float, typename Spectrum>
void AttachMeshAttributes(mitsuba::Object* mesh,
                          const VertexPrimvarMap& primvars,
                          const MeshAttributeRequests& mesh_attributes) {
  PrimTranslator<Float, Spectrum>::AttachMeshAttributes(mesh, primvars,
                                                        mesh_attributes);
}

// Adds the requested primvars of `sub` as vertex attributes to the Mitsuba
// mesh `mesh` of the active variant, see `add_mesh_attributes` below.
void AddMeshAttributes(const nb::object& mesh, const SubMeshOutput& sub,
                       const MeshAttributeRequests& mesh_attributes) {
  MI_INVOKE_VARIANT(ActiveVariant(), AttachMeshAttributes,
                    UnwrapMitsubaObject(mesh), sub.primvars, mesh_attributes);
}

// Returns the Python object of `obj`, with the type of the active variant
// (e.g. `mi.BSDF`). This module cannot cast Mitsuba objects itself, as it does
// not share the nanobind domain of the Mitsuba bindings, so it calls the
// function that they export for this purpose.
nb::object CastMitsubaObject(mitsuba::Object* obj) {
  if (!obj) return nb::none();
  using Caster = nb::object (*)(mitsuba::Object*);
  return reinterpret_cast<Caster>(
      nb::borrow<nb::capsule>(
          nb::module_::import_("mitsuba.mitsuba_ext").attr("cast_object"))
          .data())(obj);
}

nb::object TranslateMaterialX(const UsdPrim& prim, UsdTimeCode time) {
  std::string variant = ActiveVariant();
  auto trans = TranslateUsdMaterialX(prim, time, variant);
  if (!trans) return nb::none();
  auto& [mat, has_disp] = *trans;
  mitsuba::ref<mitsuba::Object> emitter_radiance;
  if (mat.shape_emitter_props) {
    emitter_radiance =
        mat.shape_emitter_props->get<mitsuba::ref<mitsuba::Object>>("radiance");
  }
  return nb::make_tuple(
      CastMitsubaObject(mat.bsdf.get()),
      CastMitsubaObject(emitter_radiance.get()), std::move(mat.mesh_attributes),
      has_disp ? nb::object(nb::make_tuple(
                     CastMitsubaObject(mat.displacement.texture.get()),
                     mat.displacement.requires_uv, mat.displacement.is_vector,
                     std::move(mat.displacement.attributes)))
               : nb::none());
}

}  // namespace

NB_MODULE(hdmitsuba_ext, m) {
  PXR_NS::RegisterIesEmitter();
  m.doc() = "Python bindings for hdMitsuba utilities.";

  nb::class_<SubMeshOutput>(m, "SubMeshOutput")
      .def_ro("material_id", &SubMeshOutput::material_id)
      .def_ro("triangles", &SubMeshOutput::triangles)
      .def_ro("primvars", &SubMeshOutput::primvars);

  nb::class_<MeshExtractionData>(m, "MeshExtractionData")
      .def_ro("material_ids", &MeshExtractionData::material_ids);

  m.def("add_mesh_attributes", &AddMeshAttributes, nb::arg("mesh"),
        nb::arg("sub"), nb::arg("mesh_attributes"),
        "Adds the `(primvar name, channel count)` pairs `mesh_attributes` of "
        "the sub-mesh `sub` that exist to the Mitsuba mesh `mesh` of the "
        "active variant as vertex attributes, like the Hydra delegate.");
  m.def("mesh_attribute_name", &MeshAttributeName, nb::arg("primvar"),
        nb::arg("channels"),
        "Returns the name of the Mitsuba vertex attribute holding `primvar` "
        "with `channels` channels, as read by a `mesh_attribute` texture.");
  m.def("extract_mesh_data", &ExtractMeshData, nb::arg("stage"),
        nb::arg("path"), nb::arg("time"),
        "Extracts the topology, primvars and GeomSubset material assignment "
        "of the UsdGeomMesh at `path`.");
  m.def("extract_curve_points", &ExtractCurvePoints, nb::arg("prim"),
        nb::arg("time"),
        "Extracts the control points of the UsdGeomCurves `prim` at `time`, "
        "applying the UsdSkel blend shapes and skinning bound to it.");
  m.def("process_mesh", &ProcessMesh, nb::arg("mesh_data"),
        nb::arg("refine_level"), nb::arg("transform"), nb::arg("displacements"),
        nb::arg("requested_attributes"),
        "Subdivides, displaces, transforms to world space, triangulates and "
        "splits `mesh_data` into one sub-mesh per material.\n\n"
        "`displacements` holds one "
        "`(texture, requires_uv, is_vector, attributes)` "
        "tuple per entry of `mesh_data.material_ids`, where `texture` is a "
        "Mitsuba texture of the active variant or None, and `attributes` are "
        "the `(primvar name, channel count)` pairs it reads. "
        "`requested_attributes` are the primvar names read by the materials, "
        "which may include the intrinsic `__p_object`, `__n_object`, "
        "`__n_disp_object` and `__n_disp_world` primvars.");
  m.def(
      "sample_world_transform",
      [](const UsdPrim& prim, UsdTimeCode time,
         std::pair<float, float> interval, bool uniform) {
        return SampleTransform(prim, time,
                               GfVec2f(interval.first, interval.second),
                               uniform)
            .samples;
      },
      nb::arg("prim"), nb::arg("time"), nb::arg("interval"),
      nb::arg("uniform") = false);
  m.def("sample_point_instancer_transforms",
        [](const UsdPrim& prim, UsdTimeCode time,
           std::pair<float, float> interval) {
          std::vector<std::vector<std::pair<float, GfMatrix4d>>> out;
          for (auto& s : SamplePointInstancerTransforms(
                   prim, time, GfVec2f(interval.first, interval.second))) {
            out.push_back(std::move(s.samples));
          }
          return out;
        });
  m.def("rotate_sh_coefficients", &RotateShCoefficients, nb::arg("sh_coeffs"),
        nb::arg("degree"), nb::arg("rotation"), nb::arg("reflect"),
        "Rotates real SH coefficients (`count * (degree + 1)^2` entries) by "
        "`rotation` in Dr.Jit's Condon-Shortley `dr::sh_eval` basis, followed "
        "by the point reflection `d -> -d` if `reflect`.");
  m.def("translate_materialx", &TranslateMaterialX, nb::arg("prim"),
        nb::arg("time"),
        "Translates a MaterialX UsdShadeMaterial prim into a "
        "`(bsdf, emitter_radiance, mesh_attributes, displacement)` tuple "
        "(where `emitter_radiance` is a Mitsuba texture or None and "
        "`displacement` is `(texture, requires_uv, is_vector, attributes)` "
        "or None, with the mesh `attributes` read by `texture`), or "
        "None if the material has no active MaterialX surface or "
        "displacement shader.");
  m.def(
      "read_bitmap",
      [](const std::string& path) {
        return CastMitsubaObject(ReadBitmap(path).get());
      },
      nb::arg("path"),
      "Loads an image at `path` into a Mitsuba `Bitmap` via USD's asset "
      "resolver, falling back to OpenUSD's `HioImage` plugins for formats "
      "unsupported by Mitsuba.");
}
