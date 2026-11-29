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
#include <string>
#include <vector>

#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/texture.h>

#include "hdmitsuba/materialx/program.h"
#include "hdmitsuba/materialx/srgb_lut.h"

namespace mitsuba::mtlx {

// Evaluates the value bands `[0 .. surface_end)` and `regions` of a scheduled
// flat SSA `Program` for the variant `Float`/`Spectrum`, given its texture
// inputs. Used standalone by `MtlxExprTexture` and embedded by `MtlxBsdf`.
template <typename Float, typename Spectrum>
class Evaluator {
 public:
  MI_IMPORT_TYPES(Texture)
  // Values have up to four channels. A 1-channel value is replicated to all
  // of them, and the unused channels of other values are unspecified.
  using Val = Vector<Float, 4>;

  struct CachedAttr {
    Mask has;
    Val val;
  };

  struct EvalScratch {
    absl::InlinedVector<std::optional<CachedAttr>, 4> attr_cache;
    std::optional<SurfaceInteraction3f> si_uv;
  };

  // Per-query evaluation buffers shared across the opacity and surface stages
  // of a BSDF query. Only varying nodes (`surface_end - uniform_end`) are
  // stored per ray; uniform nodes `[0 .. uniform_end)` live in
  // `uniform_scalars_` (except under AD on `params_`, where width-1 attached
  // values are stored in `uniform_vals`).
  struct EvalState {
    absl::InlinedVector<Val, 32> uniform_vals;
    absl::InlinedVector<Val, 64> varying_vals;
    EvalScratch scratch;
    uint32_t evaluated_end = 0;
    bool uniform_ready = false;
  };

  void Init(const Properties& props);

  const Program& GetProgram() const { return prog_; }
  void Traverse(TraversalCallback* cb);
  void ParametersChanged();
  std::string ToString() const;
  bool IsSpatiallyVarying() const;

  Val ReadVal(NodeId id, const EvalState& state) const;
  UnpolarizedSpectrum EvalSpectrum(NodeId id, const Wavelength& wavelengths,
                                   const EvalState& state) const;
  Float EvalOpacity(const SurfaceInteraction3f& si, Mask active,
                    EvalState& state) const;
  void EvalSurface(const SurfaceInteraction3f& si, Mask active,
                   EvalState& state) const;

  // Returns the luminance of 3-channel results, like Mitsuba's `bitmap`.
  Float Eval1(const SurfaceInteraction3f& si, Mask active) const;
  Color3f Eval3(const SurfaceInteraction3f& si, Mask active) const;

  void TraverseCb(void* payload, const drjit::TraverseVisitor& cb);

 private:
  struct EvalFrame {
    absl::Span<Val> out_vals;
    const Val* uniform_vals;
    EvalScratch& scratch;
    bool skip_to_spectrum = false;
  };

  bool HasParamGrad() const;
  Val LoadUniform(NodeId id) const;
  Val ReadFromFrame(NodeId id, const EvalFrame& frame) const;
  void UpdateUniformState();
  absl::InlinedVector<Val, 32> EvalUniformNodes(
      bool skip_to_spectrum = false) const;
  void EvalUntil(uint32_t end, const SurfaceInteraction3f& si, Mask active,
                 EvalState& state) const;
  void EvalRange(absl::Span<const Node> nodes,
                 absl::Span<const NodeId> extra_args, uint32_t begin,
                 uint32_t end, uint32_t out_offset, EvalFrame& frame,
                 const SurfaceInteraction3f& si, Mask active) const;

  Program prog_;
  std::vector<ref<Texture>> inputs_;
  // Runtime scalar parameters (`dr::opaque`), passed as kernel inputs rather
  // than literals.
  std::vector<Float> params_;
  // Hoisted size-1 evaluated spatially-invariant scalars (including hoisted
  // `Op::ToSpectrum` polynomial coefficients on spectral variants).
  std::vector<Float> uniform_scalars_;
  // Precomputed finite-difference UV step per `HeightToNormal` region.
  std::vector<ScalarPoint2f> region_eps_;
  // Whether each `HeightToNormal` region reads any hoisted uniform node
  // (`uniform_offsets[id] != kNoUniformScalar`), requiring uniform
  // re-evaluation inside its `while_loop` under AD.
  std::vector<uint8_t> region_uses_hoisted_uniform_;
  detail::SrgbUpsampler<Float, Spectrum> srgb_;
};

// Registers the `materialx_expr` texture and `materialx_bsdf` BSDF with
// Mitsuba's plugin manager. Idempotent and thread-safe. Must be called before
// creating the corresponding plugin; deliberately not done in a static
// initializer to avoid depending on the initialization order of Mitsuba's
// `PluginManager` singleton.
void RegisterMaterialXExprTexture();
void RegisterMaterialXBsdf();

}  // namespace mitsuba::mtlx
