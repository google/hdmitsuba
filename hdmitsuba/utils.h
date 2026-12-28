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

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <drjit-core/jit.h>
#include <drjit/matrix.h>
#include <drjit/transform.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/transform.h>
#include <nanothread/nanothread.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix3f.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/matrix4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/type.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/pxr.h>
#include <pxr/usd/ar/resolverScopedCache.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/sdf/valueTypeName.h>

PXR_NAMESPACE_OPEN_SCOPE

// Prefix used for Mitsuba mesh vertex attributes created from USD primvars.
inline constexpr std::string_view kVertexAttributePrefix = "vertex_";

// Attribute namespace for Mitsuba emitter plugin specs (`mitsuba:emitter:*`).
inline constexpr std::string_view kMitsubaEmitterNamespace = "mitsuba:emitter:";
// Attribute namespace for Mitsuba shape plugin specs (`mitsuba:shape:*`).
inline constexpr std::string_view kMitsubaShapeNamespace = "mitsuba:shape:";

// Custom Hydra rprim dirty bit for `mitsuba:*` attributes (leaves
// `HdChangeTracker::CustomBitsBegin` for `HdMitsubaMesh::DirtyLight`).
inline constexpr HdDirtyBits kDirtyMitsubaParams =
    HdChangeTracker::CustomBitsBegin << 1;

// Primvars that a material reads as mesh attributes, paired with the number of
// channels read (1 or 3). A primvar read with both channel counts appears
// twice.
using MeshAttributeRequests = std::set<std::pair<std::string, int>>;

// Returns the name of the Mitsuba vertex attribute holding `primvar` with
// `channels` channels. Mitsuba stores 3-channel attributes whose name contains
// "color" as rgb2spec coefficients in spectral variants, so "color" is
// capitalized to keep the raw values.
std::string MeshAttributeName(std::string_view primvar, int channels);

// clang-format off
#define HDMITSUBA_UTILS_TOKENS         \
  (mitsuba)                            \
  (type)                               \
  (value)                              \
  ((visibility, "mitsuba:visibility"))
// clang-format on

TF_DECLARE_PUBLIC_TOKENS(HdMitsubaUtilsTokens, HDMITSUBA_UTILS_TOKENS);

// Returns the Mitsuba ray visibility ("all", "primary", "secondary" or
// "hidden") held by `value`, a string or token `mitsuba:visibility` attribute
// or primvar, or `fallback` if `value` is empty. Warns about and ignores other
// values.
std::string ParseMitsubaVisibility(const VtValue& value,
                                   const std::string& fallback);

// Returns the Mitsuba ray visibility of the shape `prim_source`, which is
// authored as its (inherited) constant `mitsuba:visibility` primvar.
std::string GetShapeVisibility(const HdContainerDataSourceHandle& prim_source);

template <typename T>
T GetParam(const HdContainerDataSourceHandle& container,
           const HdDataSourceLocator& locator, const T& default_value = T(),
           HdSampledDataSource::Time shutter_offset = 0.0f) {
  if (!container) return default_value;
  if (auto data_source = HdSampledDataSource::Cast(
          HdContainerDataSource::Get(container, locator))) {
    VtValue value = data_source->GetValue(shutter_offset);
    if (value.IsHolding<T>()) {
      return value.UncheckedGet<T>();
    }
    TF_WARN(
        "GetParam type mismatch for locator '%s': expected %s, got %s "
        "(empty=%d)",
        locator.GetString().c_str(), TfType::Find<T>().GetTypeName().c_str(),
        value.GetTypeName().c_str(), value.IsEmpty());
  }
  return default_value;
}

template <typename T>
T GetParam(const HdContainerDataSourceHandle& container, const TfToken& name,
           const T& default_value = T()) {
  return GetParam<T>(container, HdDataSourceLocator(name), default_value);
}

// Returns whether `type` is a (non-array) point, vector, or normal, which are
// passed to Mitsuba as vectors. Other 3-tuples are passed as colors.
inline bool IsVectorType(const SdfValueTypeName& type) {
  const TfToken& role = type.GetRole();
  return type.IsScalar() && (role == SdfValueRoleNames->Point ||
                             role == SdfValueRoleNames->Vector ||
                             role == SdfValueRoleNames->Normal);
}

inline HdContainerDataSourceHandle GetPrimDataSource(
    HdSceneDelegate* scene_delegate, const SdfPath& id) {
  HdSceneIndexBaseRefPtr scene_index =
      scene_delegate->GetRenderIndex().GetTerminalSceneIndex();
  if (!TF_VERIFY(scene_index)) return nullptr;
  return scene_index->GetPrim(id).dataSource;
}

inline HdContainerDataSourceHandle GetMitsubaDataSource(
    const HdContainerDataSourceHandle& prim_source) {
  if (!prim_source) return nullptr;
  return HdContainerDataSource::Cast(
      prim_source->Get(HdMitsubaUtilsTokens->mitsuba));
}

inline bool GetPrimVisible(const HdContainerDataSourceHandle& prim_source,
                           bool default_visible = true) {
  if (auto schema = HdVisibilitySchema::GetFromParent(prim_source)) {
    if (auto vis = schema.GetVisibility()) {
      return vis->GetTypedValue(0.0f);
    }
  }
  return default_visible;
}

inline GfMatrix4d GetPrimTransform(
    const HdContainerDataSourceHandle& prim_source) {
  if (auto schema = HdXformSchema::GetFromParent(prim_source)) {
    if (auto matrix = schema.GetMatrix()) {
      return matrix->GetTypedValue(0.0f);
    }
  }
  return GfMatrix4d(1.0);
}

using ScalarAffineTransform3f =
    mitsuba::Transform<mitsuba::Point<float, 3>, true>;
using ScalarAffineTransform4f =
    mitsuba::Transform<mitsuba::Point<float, 4>, true>;

// USD's Gf matrices use the row-vector convention (p' = p * M, translation in
// the last row) while Mitsuba uses column vectors (p' = M * p). Converting is
// therefore a transpose. All USD -> Mitsuba matrix conversions must go through
// these helpers so the convention is applied consistently.
inline ScalarAffineTransform4f UsdToMitsubaTransform(const GfMatrix4d& m) {
  drjit::Matrix<float, 4> t;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) t(i, j) = static_cast<float>(m[j][i]);
  return ScalarAffineTransform4f(t);
}

inline ScalarAffineTransform3f UsdToMitsubaTransform(const GfMatrix3d& m) {
  drjit::Matrix<float, 3> t;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) t(i, j) = static_cast<float>(m[j][i]);
  return ScalarAffineTransform3f(t);
}

// Strips scale and shear from `transform`, keeping only rotation and
// translation.
inline ScalarAffineTransform4f RemoveScaleFromTransform(
    const ScalarAffineTransform4f& transform) {
  if (!transform.has_scale()) {
    return transform;
  }
  auto [s, q, t] = drjit::transform_decompose(transform.matrix);
  return ScalarAffineTransform4f(
      drjit::transform_compose<drjit::Matrix<float, 4>>(
          drjit::Matrix<float, 3>(1.0f), q, t));
}

inline std::optional<ScalarAffineTransform3f> ExtractTransform3f(
    const VtValue& val) {
  if (val.IsHolding<GfMatrix3f>()) {
    return UsdToMitsubaTransform(GfMatrix3d(val.Get<GfMatrix3f>()));
  }
  if (val.IsHolding<GfMatrix3d>()) {
    return UsdToMitsubaTransform(val.Get<GfMatrix3d>());
  }
  return std::nullopt;
}

inline std::optional<ScalarAffineTransform4f> ExtractTransform4f(
    const VtValue& val) {
  if (val.IsHolding<GfMatrix4f>()) {
    return UsdToMitsubaTransform(GfMatrix4d(val.Get<GfMatrix4f>()));
  }
  if (val.IsHolding<GfMatrix4d>()) {
    return UsdToMitsubaTransform(val.Get<GfMatrix4d>());
  }
  return std::nullopt;
}

// Returns the resolved path of an `SdfAssetPath` value (or its asset path if
// it is unresolved), or an empty string otherwise.
std::string ResolvePathFromValue(const VtValue& value);

inline std::string ExtractStringOrToken(const VtValue& value) {
  if (value.IsHolding<std::string>()) {
    return value.UncheckedGet<std::string>();
  }
  if (value.IsHolding<TfToken>()) {
    return value.UncheckedGet<TfToken>().GetString();
  }
  return ResolvePathFromValue(value);
}

inline std::optional<int64_t> ExtractInt64Value(const VtValue& value) {
  if (value.IsHolding<bool>() || value.IsHolding<float>() ||
      value.IsHolding<double>() || value.IsHolding<GfHalf>()) {
    return std::nullopt;
  }
  VtValue casted = VtValue::Cast<int64_t>(value);
  return casted.IsHolding<int64_t>()
             ? std::optional<int64_t>(casted.UncheckedGet<int64_t>())
             : std::nullopt;
}

inline std::optional<double> ExtractDoubleValue(const VtValue& value) {
  if (value.IsHolding<bool>()) {
    return std::nullopt;
  }
  VtValue casted = VtValue::Cast<double>(value);
  return casted.IsHolding<double>()
             ? std::optional<double>(casted.UncheckedGet<double>())
             : std::nullopt;
}

// Creates the Mitsuba object of type `type` described by `props`, and returns
// the first object of its expansion (e.g. the texture that a `bitmap` plugin
// expands to), or the object itself if it does not expand.
mitsuba::ref<mitsuba::Object> CreateExpandedObject(
    const mitsuba::Properties& props, std::string_view variant,
    mitsuba::ObjectType type);

// Enters a fresh JIT scope on the calling thread, see `jit_new_scope()`.
template <typename Float>
void NewJitScope() {
  if constexpr (drjit::is_jit_v<Float>) {
    jit_new_scope(drjit::backend_v<Float>);
  }
}

// Runs `fn(i)` for all `i` in [0, n), inline for `n == 1` and on worker
// threads when `n > 1`.
//
// Using Dr.Jit in a multithreaded environment requires a fresh JIT scope
// whenever variables cross thread boundaries. Like Mitsuba's parallel scene
// loading (`parser.cpp`), for `n > 1` a scope is pre-allocated for every item
// on the calling thread, which continues in a scope succeeding all item scopes,
// and all work queued by worker threads has finished on return. Worker threads
// share the calling thread's ArResolver cache.
template <typename Float, typename Fn>
void JitParallelFor(size_t n, Fn&& fn) {
  if (n == 0) return;
  if (n == 1) {
    fn(0);
    return;
  }
  std::vector<uint32_t> scopes(n);
  if constexpr (drjit::is_jit_v<Float>) {
    // Flush any work queued on the calling thread before worker threads run.
    jit_eval();
    jit_sync_thread();
    for (uint32_t& scope : scopes) {
      scope = jit_new_scope(drjit::backend_v<Float>);
    }
  }
  ArResolverScopedCache resolver_cache;
  auto run = [&](drjit::blocked_range<size_t> range) {
    ArResolverScopedCache worker_resolver_cache(&resolver_cache);
    for (size_t i = range.begin(); i != range.end(); ++i) {
      if constexpr (drjit::is_jit_v<Float>) {
        jit_set_scope(drjit::backend_v<Float>, scopes[i]);
      }
      fn(i);
    }
    if constexpr (drjit::is_jit_v<Float>) {
      // Side effects (e.g., scatters) queued on this thread can only be
      // evaluated by this thread.
      jit_eval();
      jit_flush_thread();
    }
  };
  drjit::parallel_for(drjit::blocked_range<size_t>(0, n), std::move(run));
  if constexpr (drjit::is_jit_v<Float>) {
    jit_sync_device();
    jit_new_scope(drjit::backend_v<Float>);
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
