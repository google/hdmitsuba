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

#include "hdmitsuba/curves.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/matrix4f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/basisCurves.h>
#include <pxr/imaging/hd/basisCurvesSchema.h>
#include <pxr/imaging/hd/basisCurvesTopology.h>
#include <pxr/imaging/hd/basisCurvesTopologySchema.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/extComputationUtils.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/render_param.h"
#include "hdmitsuba/scene_manager.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

template <typename Handle>
auto GetTypedValue(const Handle& ds) {
  using Value = decltype(ds->GetTypedValue(0.0f));
  return ds ? ds->GetTypedValue(0.0f) : Value();
}

float CalculateMeanWidth(const VtFloatArray& widths) {
  double sum = 0.0;
  for (float w : widths) {
    sum += w;
  }
  return static_cast<float>(sum / static_cast<double>(widths.size()));
}

template <typename WidthFn>
std::vector<float> PackControlPoints(const VtVec3fArray& points,
                                     WidthFn&& width_fn) {
  std::vector<float> control_points(points.size() * 4);
  for (size_t i = 0; i < points.size(); ++i) {
    const GfVec3f& point = points[i];
    control_points[4 * i + 0] = point[0];
    control_points[4 * i + 1] = point[1];
    control_points[4 * i + 2] = point[2];
    control_points[4 * i + 3] = width_fn(i);
  }
  return control_points;
}

// Converts Catmull-Rom strands into disjoint 4-point B-spline segments via
// M_bspline^-1 * M_catmullRom. With `wrap = pinned`, reflects phantom
// endpoint positions (2*P_0 - P_1, 2*P_{N-1} - P_{N-2}) while clamping
// endpoint radii so tapered tips do not extrapolate to negative radii.
std::vector<float> ConvertCatmullRomToBSpline(
    bool pinned, const VtIntArray& vertex_counts,
    const std::vector<float>& control_points) {
  static const GfMatrix4f kCatmullRomToBSpline(
      7.0f / 6.0f, -4.0f / 6.0f, 5.0f / 6.0f, -2.0f / 6.0f, -2.0f / 6.0f,
      11.0f / 6.0f, -4.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f, -4.0f / 6.0f,
      11.0f / 6.0f, -2.0f / 6.0f, -2.0f / 6.0f, 5.0f / 6.0f, -4.0f / 6.0f,
      7.0f / 6.0f);
  int first = pinned ? -1 : 0;
  size_t num_segments = 0;
  for (int count : vertex_counts) {
    num_segments += std::max(0, count - 3 - 2 * first);
  }
  std::vector<float> bspline_points(num_segments * 16);
  float* out = bspline_points.data();
  int offset = 0;
  for (int count : vertex_counts) {
    for (int start = first; start + 3 <= count - 1 - first; ++start) {
      GfMatrix4f window;
      for (int k = 0; k < 4; ++k) {
        int local = start + k;
        int clamped = std::clamp(local, 0, count - 1);
        // For in-range indices, clamped == local, so 2*anchor - neighbor ==
        // anchor.
        GfVec4f anchor(&control_points[4 * (offset + clamped)]);
        GfVec4f neighbor(&control_points[4 * (offset + 2 * clamped - local)]);
        GfVec4f row = 2.0f * anchor - neighbor;
        row[3] = anchor[3];
        window.SetRow(k, row);
      }
      out = std::copy_n((kCatmullRomToBSpline * window).data(), 16, out);
    }
    offset += count;
  }
  return bspline_points;
}

}  // namespace

HdMitsubaCurves::HdMitsubaCurves(const SdfPath& id) : HdBasisCurves(id) {}

HdDirtyBits HdMitsubaCurves::GetInitialDirtyBitsMask() const {
  return HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyRepr |
         HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyTransform |
         HdChangeTracker::DirtyVisibility | HdChangeTracker::DirtyMaterialId |
         kDirtyMitsubaParams;
}

void HdMitsubaCurves::Sync(HdSceneDelegate* sceneDelegate,
                           HdRenderParam* renderParam, HdDirtyBits* dirtyBits,
                           const TfToken& /*reprToken*/) {
  if (*dirtyBits == HdChangeTracker::Clean) return;

  const SdfPath& id = GetId();
  HdContainerDataSourceHandle data_source =
      GetPrimDataSource(sceneDelegate, id);

  // 1. Visibility
  bool visible = GetPrimVisible(data_source);
  if ((*dirtyBits & HdChangeTracker::DirtyVisibility) && visible) {
    *dirtyBits |= HdChangeTracker::AllDirty;
  }
  SceneManager* scene_manager =
      static_cast<HdMitsubaRenderParam*>(renderParam)->GetScene();

  if (!visible) {
    RemoveFromScene(scene_manager);
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  // 2. Transform
  GfMatrix4d transform = GetPrimTransform(data_source);

  // 3. Primvars (Points and Widths)
  if (points_.empty() || widths_.empty() ||
      HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, HdTokens->points) ||
      HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, HdTokens->widths)) {
    // UsdSkelImaging provides the deformed points as a computed primvar.
    HdExtComputationUtils::ValueStore computed =
        HdExtComputationUtils::GetComputedPrimvarValues(
            sceneDelegate->GetExtComputationPrimvarDescriptors(
                id, HdInterpolationVertex),
            sceneDelegate);
    const HdPrimvarsSchema primvars =
        HdPrimvarsSchema::GetFromParent(data_source);
    auto get_primvar = [&](const TfToken& name) {
      const HdSampledDataSourceHandle value =
          primvars.GetPrimvar(name).GetPrimvarValue();
      return value ? value->GetValue(0.0f) : VtValue();
    };
    auto it = computed.find(HdTokens->points);
    points_ =
        it != computed.end()
            ? it->second.Get<VtVec3fArray>()
            : get_primvar(HdTokens->points).GetWithDefault<VtVec3fArray>();
    if (points_.empty()) {
      TF_WARN("Curves %s: missing or invalid points primvar.", id.GetText());
    }
    widths_ = get_primvar(HdTokens->widths).GetWithDefault<VtFloatArray>();
    if (widths_.empty()) {
      TF_WARN("Curves %s: missing or invalid widths primvar.", id.GetText());
    }
  }

  // 4. Topology
  const HdBasisCurvesTopologySchema topology =
      HdBasisCurvesSchema::GetFromParent(data_source).GetTopology();
  const TfToken basis = GetTypedValue(topology.GetBasis());
  const TfToken type = GetTypedValue(topology.GetType());
  const bool is_catmull_rom =
      basis == HdTokens->catmullRom && type == HdTokens->cubic;
  std::string plugin_name =
      ((basis == HdTokens->bspline && type == HdTokens->cubic) ||
       is_catmull_rom)
          ? "bsplinecurve"
          : "linearcurve";
  const VtIntArray vertex_counts =
      GetTypedValue(topology.GetCurveVertexCounts());

  if (points_.empty() || widths_.empty()) {
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg("Curves %s has no points or widths. Removing from scene.\n",
             id.GetText());
    RemoveFromScene(scene_manager);
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  bool has_negative = false;
  size_t total_vertices = 0;
  for (int count : vertex_counts) {
    if (count < 0) {
      has_negative = true;
      break;
    }
    total_vertices += count;
  }
  if (has_negative || total_vertices != points_.size()) {
    TF_WARN("Curves %s has invalid curveVertexCounts. Removing from scene.",
            id.GetText());
    RemoveFromScene(scene_manager);
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  // 5. Material binding for the render delegate's purpose (e.g.
  // material:binding:full), falling back to the allPurpose binding.
  SdfPath material_id;
  if (HdPathDataSourceHandle material_path =
          HdMaterialBindingsSchema::GetFromParent(data_source)
              .GetMaterialBinding(sceneDelegate->GetRenderIndex()
                                      .GetRenderDelegate()
                                      ->GetMaterialBindingPurpose())
              .GetPath()) {
    material_id = material_path->GetTypedValue(0.0f);
  }

  if (!in_scene_ || (*dirtyBits & kDirtyMitsubaParams) != 0) {
    ScopedResolverCache resolver_cache(
        static_cast<HdMitsubaRenderParam*>(renderParam)->ResolverCacheData());
    const HdContainerDataSourceHandle mitsuba_ds =
        GetMitsubaDataSource(data_source);
    mitsuba_emitter_spec_ = SanitizeEmitterSpec(
        ParsePluginSpec(mitsuba_ds, kMitsubaEmitterNamespace), id);
    shape_spec_ = SanitizeShapeSpec(
        ParsePluginSpec(mitsuba_ds, kMitsubaShapeNamespace), id);
  }

  // 6. Convert data to CurveSpec and pass it to the scene manager.
  CurveSpec spec;
  spec.id = id;
  spec.mitsuba_emitter_spec = mitsuba_emitter_spec_;
  spec.shape_spec = shape_spec_;
  spec.transform = UsdToMitsubaTransform(transform);
  spec.material_id = std::move(material_id);
  spec.needs_rebuild = true;
  spec.plugin_name = std::move(plugin_name);
  spec.visibility = GetShapeVisibility(data_source);

  // Pack control points [x, y, z, r] (lazy-evaluating widths based on layout)
  if (widths_.size() == points_.size()) {
    spec.control_points = PackControlPoints(
        points_, [&](size_t i) { return widths_.AsConst()[i] * 0.5f; });
  } else {
    const float uniform_radius = CalculateMeanWidth(widths_) * 0.5f;
    spec.control_points = PackControlPoints(
        points_, [&](size_t /*i*/) { return uniform_radius; });
  }

  if (is_catmull_rom) {
    spec.control_points = ConvertCatmullRomToBSpline(
        GetTypedValue(topology.GetWrap()) == HdTokens->pinned, vertex_counts,
        spec.control_points);
  }

  // Generate segment indices
  if (is_catmull_rom) {
    const size_t num_segments = spec.control_points.size() / 16;
    spec.segment_indices.reserve(num_segments);
    for (size_t i = 0; i < num_segments; ++i) {
      spec.segment_indices.push_back(static_cast<uint32_t>(i * 4));
    }
  } else {
    int degree = (spec.plugin_name == "bsplinecurve") ? 3 : 1;
    int accumulated_vertices = 0;
    for (int count : vertex_counts) {
      for (int j = 0; j < count - degree; ++j) {
        spec.segment_indices.push_back(accumulated_vertices + j);
      }
      accumulated_vertices += count;
    }
  }
  if (spec.segment_indices.empty()) {
    TF_WARN("Curves %s has no valid segments. Removing from scene.",
            id.GetText());
    RemoveFromScene(scene_manager);
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }
  scene_manager->SyncCurves(std::move(spec));
  in_scene_ = true;
  *dirtyBits = HdChangeTracker::Clean;
}

void HdMitsubaCurves::Finalize(HdRenderParam* renderParam) {
  RemoveFromScene(static_cast<HdMitsubaRenderParam*>(renderParam)->GetScene());
}

void HdMitsubaCurves::RemoveFromScene(SceneManager* scene) {
  if (std::exchange(in_scene_, false)) {
    scene->RemoveShape(GetId());
  }
}

HdDirtyBits HdMitsubaCurves::_PropagateDirtyBits(HdDirtyBits bits) const {
  return bits;
}

void HdMitsubaCurves::_InitRepr(const TfToken& /*reprToken*/,
                                HdDirtyBits* /*dirtyBits*/) {}

PXR_NAMESPACE_CLOSE_SCOPE
