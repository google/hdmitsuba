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

#include "hdmitsuba/materialx/evaluator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/string.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>

#include "hdmitsuba/materialx/math.h"
#include "hdmitsuba/materialx/noise.h"

namespace mitsuba::mtlx {
namespace {

template <int Dim, typename Out, typename Float>
Vector<Float, 4> EvalNoiseOp(const Node& node, const Vector<Float, 4>* a) {
  Vector<Float, Dim> p(dr::head<Dim>(a[0]));
  Out res;
  if (node.op == Op::CellNoise) {
    res = detail::MxCellNoise<Dim, Out, Float>(p);
  } else if (node.op == Op::Noise) {
    res = detail::MxPerlinNoise<Dim, Out, Float>(p);
  } else if (node.op == Op::Worley) {
    if (WorleyDistanceOnly(node.imm)) {
      res = detail::MxWorleyNoise<Dim, Out, true, Float>(p, a[1].x());
    } else {
      res = detail::MxWorleyNoise<Dim, Out, false, Float>(
          p, a[1].x(), dr::round(a[2].x()) == 1.0f);
    }
  } else {
    uint16_t oct = FractalOctaves(node.imm);
    if (oct == kFractalDynamicOctaves) {
      res = detail::MxFractalNoise<Dim, Out, Float>(
          p, a[3].x(), a[1].x(), a[2].x(), kMaxFractalOctaves);
    } else {
      res = detail::MxFractalNoise<Dim, Out, Float>(p, int(oct), a[1].x(),
                                                    a[2].x());
    }
  }
  if constexpr (std::is_same_v<Out, Float>) {
    return Vector<Float, 4>(res);
  } else {
    return Vector<Float, 4>(res.x(), res.y(), res.z(), 0.0f);
  }
}

/**!

.. _texture-materialx_expr:

MaterialX Expression (:monosp:`materialx_expr`)
-------------------------------------------------

.. pluginparameters::

 * - program
   - |any|
   - Compiled ``mitsuba::mtlx::Program`` SSA IR and constant/parameter tables.

 * - in0, in1, ...
   - |texture|
   - Nested input textures referenced by ``Op::SampleInput`` and
     ``Op::SampleInputUV``.
   - |exposed|, |differentiable|

 * - param0, param1, ...
   - |float|
   - Differentiable opaque scalar parameters exposed through traversal.
   - |exposed|, |differentiable|

Evaluates a compiled MaterialX expression DAG over surface interactions,
supporting procedural noises, 2D texture lookups, geometric intrinsics,
and mesh attributes.

*/
template <typename Float, typename Spectrum>
class MtlxExprTexture final : public Texture<Float, Spectrum> {
 public:
  MI_IMPORT_TYPES(Texture)

  explicit MtlxExprTexture(const Properties& props) : Texture(props) {
    eval_.Init(props);
  }

  void traverse(TraversalCallback* cb) override { eval_.Traverse(cb); }

  void parameters_changed(const std::vector<std::string>& = {}) override {
    eval_.ParametersChanged();
  }

  UnpolarizedSpectrum eval(const SurfaceInteraction3f& si,
                           Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
    typename Evaluator<Float, Spectrum>::EvalState state;
    eval_.EvalSurface(si, active, state);
    return eval_.EvalSpectrum(eval_.GetProgram().result_root, si.wavelengths,
                              state);
  }

  std::pair<Wavelength, UnpolarizedSpectrum> sample_spectrum(
      const SurfaceInteraction3f& si, [[maybe_unused]] const Wavelength& sample,
      Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::TextureSample, active);
    if constexpr (is_spectral_v<Spectrum>) {
      SurfaceInteraction3f si2(si);
      si2.wavelengths = MI_CIE_MIN + (MI_CIE_MAX - MI_CIE_MIN) * sample;
      return {si2.wavelengths,
              eval(si2, active) * ScalarFloat(MI_CIE_MAX - MI_CIE_MIN)};
    } else {
      return {dr::empty<Wavelength>(), eval(si, active)};
    }
  }

  Wavelength pdf_spectrum(const SurfaceInteraction3f&, Mask) const override {
    if constexpr (is_spectral_v<Spectrum>) {
      return dr::rcp(ScalarFloat(MI_CIE_MAX - MI_CIE_MIN));
    } else {
      return dr::empty<Wavelength>();
    }
  }

  Float eval_1(const SurfaceInteraction3f& si, Mask active) const override {
    return eval_.Eval1(si, active);
  }

  Color3f eval_3(const SurfaceInteraction3f& si, Mask active) const override {
    return eval_.Eval3(si, active);
  }

  bool is_spatially_varying() const override {
    return eval_.IsSpatiallyVarying();
  }

  std::string to_string() const override {
    return "MtlxExprTexture[\n" + eval_.ToString() + "]";
  }

  MI_DECLARE_CLASS(MtlxExprTexture)

  void traverse_cb(void* payload, const drjit::TraverseVisitor& cb) override {
    if (cb.role != drjit::TraverseRole::Freeze &&
        cb.role != drjit::TraverseRole::Children) {
      return;
    }
    Texture::traverse_cb(payload, cb);
    eval_.TraverseCb(payload, cb);
  }

 private:
  Evaluator<Float, Spectrum> eval_;
};

void TraverseProgramState(const Program& prog, void* payload,
                          const drjit::TraverseVisitor& cb) {
  if (!cb.state) return;
  auto put_span = [&](const auto& vec, const char* name) {
    size_t n = vec.size();
    drjit::detail::traverse_state(payload, cb, &n, sizeof(n), name);
    if (n > 0) {
      drjit::detail::traverse_state(payload, cb, vec.data(), n * sizeof(vec[0]),
                                    name);
    }
  };
  put_span(prog.nodes, "nodes");
  put_span(prog.extra_args, "extra_args");
  size_t n_regions = prog.regions.size();
  DR_TRAVERSE_STATE(n_regions)
  for (const Region& r : prog.regions) {
    put_span(r.nodes, "region_nodes");
    put_span(r.extra_args, "region_extra_args");
    DR_TRAVERSE_STATE(r.height_root)
    DR_TRAVERSE_STATE(r.tc_root)
  }
  put_span(prog.consts, "consts");
  put_span(prog.uniform_offsets, "uniform_offsets");
  size_t n_attrs = prog.attr_names.size();
  DR_TRAVERSE_STATE(n_attrs)
  for (const std::string& s : prog.attr_names) {
    put_span(s, "attr_names");
  }
  DR_TRAVERSE_STATE(prog.uniform_end)
  DR_TRAVERSE_STATE(prog.opacity_end)
  DR_TRAVERSE_STATE(prog.surface_end)
  DR_TRAVERSE_STATE(prog.result_root)
  DR_TRAVERSE_STATE(prog.bsdf_root)
  DR_TRAVERSE_STATE(prog.opacity_root)
}

template <typename Float>
void MakeOpaqueVec([[maybe_unused]] std::vector<Float>& values) {
  if constexpr (dr::is_jit_v<Float>) {
    bool scheduled = false;
    for (Float& v : values) scheduled |= dr::detail::schedule_force(v);
    if (scheduled) dr::eval();
  }
}

}  // namespace

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::Init(const Properties& props) {
  inputs_.clear();
  for (size_t i = 0;; ++i) {
    std::string name = "in" + std::to_string(i);
    if (!props.has_property(name)) break;
    inputs_.push_back(props.get_texture<Texture>(name));
  }

  prog_ = props.get_any<Program>("program");
  params_.clear();
  params_.reserve(prog_.params.size());
  for (double v : prog_.params) {
    params_.push_back(dr::opaque<Float>(static_cast<ScalarFloat>(v)));
  }

  if constexpr (is_spectral_v<Spectrum>) {
    bool needs_srgb =
        prog_.result_root != kInvalidNode && !prog_.ResultScalar();
    for (uint32_t i = 0; !needs_srgb && i < prog_.surface_end; ++i) {
      if (prog_.nodes[i].op == Op::ToSpectrum) needs_srgb = true;
    }
    if (needs_srgb) srgb_.Load();
  }

  region_uses_hoisted_uniform_.assign(prog_.regions.size(), 0);
  for (size_t r_idx = 0; r_idx < prog_.regions.size(); ++r_idx) {
    const Region& r = prog_.regions[r_idx];
    bool uses_hoisted = false;
    auto check_uniform = [&](NodeId id) {
      if (id != kInvalidNode && id < prog_.uniform_end &&
          prog_.uniform_offsets[id] != kNoUniformScalar) {
        uses_hoisted = true;
      }
    };
    for (const Node& n : r.nodes) {
      ForEachValidArg(n, r.extra_args, check_uniform);
    }
    check_uniform(r.height_root);
    check_uniform(r.tc_root);
    region_uses_hoisted_uniform_[r_idx] = uses_hoisted ? 1 : 0;
  }

  UpdateUniformState();
}

template <typename Float, typename Spectrum>
bool Evaluator<Float, Spectrum>::HasParamGrad() const {
  if constexpr (dr::is_diff_v<Float>) {
    for (const Float& p : params_) {
      if (dr::grad_enabled(p)) return true;
    }
  }
  return false;
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::UpdateUniformState() {
  // Precompute finite-difference UV steps per `HeightToNormal` region.
  region_eps_.resize(prog_.regions.size());
  for (size_t r_idx = 0; r_idx < prog_.regions.size(); ++r_idx) {
    ScalarVector2i max_res(1);
    for (const Node& n : prog_.regions[r_idx].nodes) {
      if (n.op == Op::SampleInput || n.op == Op::SampleInputUV) {
        max_res = dr::maximum(max_res, inputs_[n.imm]->resolution());
      }
    }
    // Use an exact multiple of 1/256 texel (`0.125 / res`) when sampling
    // bitmaps so CUDA's 8-bit fixed-point `tex2D` sub-texel interpolation
    // introduces zero quantization error in central differences.
    region_eps_[r_idx] =
        dr::select(max_res > 1,
                   dr::maximum(ScalarFloat(0.125f) / ScalarPoint2f(max_res),
                               ScalarFloat(1e-5f)),
                   ScalarPoint2f(1e-4f));
  }

  uniform_scalars_.clear();
  if (prog_.uniform_scalar_count == 0) return;

  absl::InlinedVector<Val, 32> uvals = EvalUniformNodes();

  uniform_scalars_.reserve(prog_.uniform_scalar_count);
  for (uint32_t u = 0; u < prog_.uniform_end; ++u) {
    if (prog_.uniform_offsets[u] == kNoUniformScalar) continue;
    uint8_t ch = prog_.nodes[u].channels;
    for (uint8_t c = 0; c < ch; ++c) {
      uniform_scalars_.push_back(dr::detach(uvals[u][c]));
    }
  }
  MakeOpaqueVec(uniform_scalars_);
}

template <typename Float, typename Spectrum>
typename Evaluator<Float, Spectrum>::Val
Evaluator<Float, Spectrum>::LoadUniform(NodeId id) const {
  const Node& n = prog_.nodes[id];
  if (n.op == Op::Param) return Val(params_[n.imm]);
  uint32_t off = prog_.uniform_offsets[id];
  if (off != kNoUniformScalar) {
    if (n.channels == 1) return Val(uniform_scalars_[off]);
    Val out(0.0f);
    for (uint8_t c = 0; c < n.channels; ++c) out[c] = uniform_scalars_[off + c];
    return out;
  }
  return Val(static_cast<ScalarFloat>(prog_.consts[n.imm]));
}

template <typename Float, typename Spectrum>
typename Evaluator<Float, Spectrum>::Val
Evaluator<Float, Spectrum>::ReadFromFrame(NodeId id,
                                          const EvalFrame& frame) const {
  if (id < prog_.uniform_end) {
    return frame.uniform_vals ? frame.uniform_vals[id] : LoadUniform(id);
  }
  return frame.out_vals[id - prog_.uniform_end];
}

template <typename Float, typename Spectrum>
absl::InlinedVector<typename Evaluator<Float, Spectrum>::Val, 32>
Evaluator<Float, Spectrum>::EvalUniformNodes(bool skip_to_spectrum) const {
  absl::InlinedVector<Val, 32> uvals(prog_.uniform_end);
  EvalScratch scratch;
  EvalFrame frame{absl::MakeSpan(uvals), uvals.data(), scratch,
                  skip_to_spectrum};
  SurfaceInteraction3f si = dr::zeros<SurfaceInteraction3f>();
  EvalRange(prog_.nodes, prog_.extra_args, 0, prog_.uniform_end, 0, frame, si,
            Mask(true));
  return uvals;
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::EvalUntil(uint32_t end,
                                           const SurfaceInteraction3f& si,
                                           Mask active,
                                           EvalState& state) const {
  if (!state.uniform_ready) {
    state.uniform_ready = true;
    if (prog_.uniform_scalar_count > 0 && HasParamGrad()) {
      state.uniform_vals = EvalUniformNodes();
    }
  }
  uint32_t start = std::max(state.evaluated_end, prog_.uniform_end);
  if (start >= end) return;

  state.varying_vals.resize(end - prog_.uniform_end);
  const Val* uptr =
      state.uniform_vals.empty() ? nullptr : state.uniform_vals.data();
  EvalFrame frame{absl::MakeSpan(state.varying_vals), uptr, state.scratch};
  EvalRange(prog_.nodes, prog_.extra_args, start, end, prog_.uniform_end, frame,
            si, active);
  state.evaluated_end = end;
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::Traverse(TraversalCallback* cb) {
  for (size_t i = 0; i < inputs_.size(); ++i) {
    cb->put("in" + std::to_string(i), inputs_[i], ParamFlags::Differentiable);
  }
  for (size_t i = 0; i < params_.size(); ++i) {
    cb->put("param" + std::to_string(i), params_[i],
            ParamFlags::Differentiable);
  }
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::ParametersChanged() {
  if constexpr (dr::is_jit_v<Float>) {
    for (const Float& p : params_) {
      if (unlikely(p.size() != 1)) {
        Throw("Evaluator: parameter must have size 1 (got %zu)!", p.size());
      }
    }
  }
  MakeOpaqueVec(params_);
  UpdateUniformState();
}

template <typename Float, typename Spectrum>
std::string Evaluator<Float, Spectrum>::ToString() const {
  std::ostringstream oss;
  oss << "  code_size = " << prog_.surface_end << ",\n";
  for (size_t i = 0; i < inputs_.size(); ++i) {
    oss << "  in" << i << " = " << string::indent(inputs_[i]) << ",\n";
  }
  return oss.str();
}

template <typename Float, typename Spectrum>
bool Evaluator<Float, Spectrum>::IsSpatiallyVarying() const {
  for (size_t i = prog_.uniform_end; i < prog_.surface_end; ++i) {
    const Node& n = prog_.nodes[i];
    if (n.op == Op::SampleInput || n.op == Op::SampleInputUV) {
      if (inputs_[n.imm]->is_spatially_varying()) return true;
    } else if (IsSpatiallyVaryingOp(n.op)) {
      return true;
    }
  }
  return false;
}

template <typename Float, typename Spectrum>
typename Evaluator<Float, Spectrum>::Val Evaluator<Float, Spectrum>::ReadVal(
    NodeId id, const EvalState& state) const {
  if (id < prog_.uniform_end) {
    return state.uniform_vals.empty() ? LoadUniform(id)
                                      : state.uniform_vals[id];
  }
  return state.varying_vals[id - prog_.uniform_end];
}

template <typename Float, typename Spectrum>
Float Evaluator<Float, Spectrum>::EvalOpacity(const SurfaceInteraction3f& si,
                                              Mask active,
                                              EvalState& state) const {
  EvalUntil(prog_.opacity_end, si, active, state);
  return ReadVal(prog_.opacity_root, state).x();
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::EvalSurface(const SurfaceInteraction3f& si,
                                             Mask active,
                                             EvalState& state) const {
  EvalUntil(prog_.surface_end, si, active, state);
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::EvalRange(
    absl::Span<const Node> nodes, absl::Span<const NodeId> extra_args,
    uint32_t begin, uint32_t end, uint32_t out_offset, EvalFrame& frame,
    const SurfaceInteraction3f& si, Mask active) const {
  auto xyz = [](const Val& v) -> Vector3f { return dr::head<3>(v); };
  auto val3 = [](const auto& v, const Float& w = 0.0f) {
    return Val(v.x(), v.y(), v.z(), w);
  };
  auto eval_input = [&](uint16_t k, bool mono,
                        const SurfaceInteraction3f& si_q) -> Val {
    return mono ? Val(inputs_[k]->eval_1(si_q, active))
                : val3(inputs_[k]->eval_3(si_q, active));
  };

  Val a[8];
  for (uint32_t i = begin; i < end; ++i) {
    const Node& n = nodes[i];
    if (n.op == Op::ToSpectrum && frame.skip_to_spectrum) continue;
    auto arg_ids = NodeArgs(n, extra_args);
    for (size_t j = 0; j < arg_ids.size(); ++j) {
      a[j] = ReadFromFrame(arg_ids[j], frame);
    }

    Val out(0.0f);
    if (detail::EvalPureOp<Float>(n, a, out)) {
      frame.out_vals[i - out_offset] = out;
      continue;
    }

    uint16_t imm = n.imm;
    bool mono = (n.flags & kNodeReadChannelsMask) == 1;
    switch (n.op) {
      case Op::Const:
        out = Val(static_cast<ScalarFloat>(prog_.consts[imm]));
        break;
      case Op::Param:
        out = Val(params_[imm]);
        break;
      case Op::SampleInput:
        out = eval_input(imm, mono, si);
        break;
      case Op::SampleInputUV:
        if (!frame.scratch.si_uv) {
          frame.scratch.si_uv.emplace(dr::zeros<SurfaceInteraction3f>());
          frame.scratch.si_uv->footprint = si.footprint;
          frame.scratch.si_uv->footprint_scale = si.footprint_scale;
        }
        frame.scratch.si_uv->uv = Point2f(a[0].x(), a[1].x());
        out = eval_input(imm, mono, *frame.scratch.si_uv);
        break;
      case Op::Attr: {
        out = a[0];
        if constexpr (!dr::is_jit_v<Float>) {
          if (!active || !si.shape) break;
        }
        auto& attr_cache = frame.scratch.attr_cache;
        if (attr_cache.empty()) attr_cache.resize(prog_.attr_names.size());
        std::optional<CachedAttr>& cached = attr_cache[imm];
        if (!cached) {
          const std::string& attr = prog_.attr_names[imm];
          Mask has = si.shape->has_attribute(attr, active) & active;
          Val val =
              dr::none_or<false>(has)
                  ? Val(0.0f)
                  : (mono ? Val(si.shape->eval_attribute_1(attr, si, has))
                          : val3(si.shape->eval_attribute_3(attr, si, has)));
          cached.emplace(CachedAttr{has, val});
        }
        if (dr::none_or<false>(cached->has)) break;
        // A fourth channel is that of the default.
        out =
            dr::select(cached->has,
                       mono ? cached->val : val3(cached->val, a[0].w()), a[0]);
        break;
      }

      case Op::GeomUV:
        out = Val(si.uv.x(), 1.0f - si.uv.y(), 0.0f, 0.0f);
        break;
      case Op::GeomPosWorld:
        out = val3(si.p);
        break;
      case Op::GeomNormalWorld:
        out = val3(si.sh_frame.n);
        break;
      case Op::GeomTangentWorld:
        out = val3(detail::GeomTangentWorld(si));
        break;
      case Op::GeomBitangentWorld:
        out =
            val3(detail::GeomBitangentWorld(si, detail::GeomTangentWorld(si)));
        break;
      case Op::GeomIncidentDir:
        out = val3(-si.to_world(si.wi));
        break;

      case Op::NormalMap:
        if (imm == kNormalMapDefaultFrame) {
          Vector3f t = detail::GeomTangentWorld(si);
          out = val3(detail::MxNormalMapFrame(
              xyz(a[0]), Vector2f(dr::head<2>(a[1])),
              Frame3f(t, detail::GeomBitangentWorld(si, t), si.sh_frame.n)));
        } else {
          out = val3(detail::MxNormalMap(xyz(a[0]), Vector2f(dr::head<2>(a[1])),
                                         xyz(a[2]), xyz(a[3]), xyz(a[4]),
                                         Vector3f(si.sh_frame.n)));
        }
        break;

      case Op::HeightToNormal: {
        Float scale = a[0].x();
        const Region& r = prog_.regions[imm];
        ScalarPoint2f eps = region_eps_[imm];
        // Matches MaterialX 1.39 `mx_heighttonormal_vector3` (`1 / 16` Sobel
        // scale factor and cross-product Jacobian over `(u_mtlx, v_mtlx)`).
        ScalarFloat inv_2eps_u = 0.5f / eps.x();
        ScalarFloat inv_2eps_v = 0.5f / eps.y();
        constexpr ScalarFloat kSobelScale = 1.0f / 16.0f;
        bool ad_uniform = frame.uniform_vals != nullptr &&
                          region_uses_hoisted_uniform_[imm] != 0;
        using Int32 = dr::int32_array_t<Float>;
        size_t w = dr::width(si, active);
        auto run_h2n = [&](auto zero_acc) {
          using Acc = decltype(zero_acc);
          auto [_, d_u, d_v] = detail::WhileLoopWithInvariants(
              std::make_tuple(dr::zeros<Int32>(w), zero_acc, zero_acc),
              std::make_tuple(si),
              [](const Int32& k, const auto&...) { return k < 4; },
              [this, &r, ad_uniform, active, eps](
                  Int32& k, Acc& du_acc, Acc& dv_acc,
                  const SurfaceInteraction3f& si_in) {
                Mask is_v = (k & 2) != 0;
                Float sgn = dr::select((k & 1) == 0, Float(1.0f), Float(-1.0f));
                // MaterialX's v is `1 - si.uv.y`, so `+v` steps along
                // `-si.uv.y`.
                Float du = dr::select(is_v, Float(0.0f), sgn * eps.x());
                Float dv = dr::select(is_v, -sgn * eps.y(), Float(0.0f));
                SurfaceInteraction3f s = si_in;
                s.uv += Point2f(du, dv);
                s.p += du * si_in.dp_du + dv * si_in.dp_dv;
                absl::InlinedVector<Val, 32> reg_uvals;
                if (ad_uniform) {
                  reg_uvals = EvalUniformNodes(/*skip_to_spectrum=*/true);
                }
                const Val* uptr =
                    reg_uvals.empty() ? nullptr : reg_uvals.data();
                absl::InlinedVector<Val, 64> reg_vals(r.nodes.size());
                EvalScratch reg_scratch;
                EvalFrame reg_frame{absl::MakeSpan(reg_vals), uptr,
                                    reg_scratch};
                EvalRange(r.nodes, r.extra_args, 0,
                          static_cast<uint32_t>(r.nodes.size()), 0, reg_frame,
                          s, active);
                Val hv = ReadFromFrame(r.height_root, reg_frame);
                Acc val;
                if constexpr (std::is_same_v<Acc, Float>) {
                  val = hv.x();
                } else {
                  Val tcv = ReadFromFrame(r.tc_root, reg_frame);
                  val = Vector3f(hv.x(), tcv.x(), tcv.y());
                }
                du_acc += dr::select(is_v, Acc(0.0f), sgn * val);
                dv_acc += dr::select(is_v, sgn * val, Acc(0.0f));
                k += 1;
              },
              "MaterialX heighttonormal", -1);
          return std::make_pair(d_u, d_v);
        };
        Vector3f norm;
        if (r.tc_root != kInvalidNode) {
          auto [d_u, d_v] = run_h2n(dr::zeros<Vector3f>(w));
          Float dh_du = d_u.x() * (inv_2eps_u * kSobelScale) * scale;
          Float dh_dv = d_v.x() * (inv_2eps_v * kSobelScale) * scale;
          Vector3f tangent(d_u.y() * inv_2eps_u, d_u.z() * inv_2eps_u, dh_du);
          Vector3f bitangent(d_v.y() * inv_2eps_v, d_v.z() * inv_2eps_v, dh_dv);
          norm = dr::cross(tangent, bitangent);
          norm = detail::SafeNormalize(
              dr::select(norm.z() < 0.0f, -norm, norm),
              Vector3f(0.0f, 0.0f, 1.0f),
              static_cast<ScalarFloat>(kFloatEps * kFloatEps));
        } else {
          auto [d_u, d_v] = run_h2n(dr::zeros<Float>(w));
          Float dh_du = d_u * (inv_2eps_u * kSobelScale) * scale;
          Float dh_dv = d_v * (inv_2eps_v * kSobelScale) * scale;
          norm = dr::normalize(Vector3f(-dh_du, -dh_dv, 1.0f));
        }
        out = val3(norm * 0.5f + 0.5f);
        break;
      }

      case Op::ToSpectrum: {
        bool unbounded = imm != 0;
        Color3f c(dr::head<3>(a[0]));
        if (!unbounded && !prog_.IsClipped01(arg_ids[0])) {
          c = dr::clip(c, 0.0f, 1.0f);
        }
        if constexpr (is_spectral_v<Spectrum>) {
          auto [coeff, scale] = srgb_.FetchCoeffs(c, unbounded);
          out = val3(coeff, scale);
        } else if constexpr (is_monochromatic_v<Spectrum>) {
          out = Val(luminance(c));
        } else {
          out = val3(c);
        }
        break;
      }

      case Op::CellNoise:
      case Op::Noise:
      case Op::Worley:
      case Op::Fractal: {
        bool is_3d = NoiseIs3D(imm);
        if (NoiseIsVec3(imm)) {
          out = is_3d ? EvalNoiseOp<3, Vector3f>(n, a)
                      : EvalNoiseOp<2, Vector3f>(n, a);
        } else {
          out =
              is_3d ? EvalNoiseOp<3, Float>(n, a) : EvalNoiseOp<2, Float>(n, a);
        }
        break;
      }
      case Op::Flake: {
        out = NoiseIs3D(imm)
                  ? detail::MxFlake<true>(xyz(a[0]), a[1].x(), a[2].x())
                  : detail::MxFlake<false>(Vector3f(a[0].x(), a[0].y(), 0.0f),
                                           a[1].x(), a[2].x());
        break;
      }

      default:  // Pure ops are handled above.
        break;
    }
    frame.out_vals[i - out_offset] = out;
  }
}

template <typename Float, typename Spectrum>
Float Evaluator<Float, Spectrum>::Eval1(const SurfaceInteraction3f& si,
                                        Mask active) const {
  Color3f c = Eval3(si, active);
  return prog_.ResultScalar() ? c.x() : luminance(c);
}

template <typename Float, typename Spectrum>
typename Evaluator<Float, Spectrum>::Color3f Evaluator<Float, Spectrum>::Eval3(
    const SurfaceInteraction3f& si, Mask active) const {
  MI_MASKED_FUNCTION(ProfilerPhase::TextureEvaluate, active);
  EvalState state;
  EvalSurface(si, active, state);
  NodeId root = prog_.result_root;
  if (prog_.nodes[root].op == Op::ToSpectrum) root = prog_.nodes[root].args[0];
  return Color3f(dr::head<3>(ReadVal(root, state)));
}

template <typename Float, typename Spectrum>
typename Evaluator<Float, Spectrum>::UnpolarizedSpectrum
Evaluator<Float, Spectrum>::EvalSpectrum(NodeId id,
                                         const Wavelength& wavelengths,
                                         const EvalState& state) const {
  Val v = ReadVal(id, state);
  const Node& n = prog_.nodes[id];
  if constexpr (is_monochromatic_v<Spectrum>) {
    return UnpolarizedSpectrum(n.op == Op::ToSpectrum || n.channels == 1
                                   ? v.x()
                                   : luminance(Color3f(dr::head<3>(v))));
  } else if constexpr (is_rgb_v<Spectrum>) {
    return Color3f(dr::head<3>(v));
  } else {
    if (n.channels == 1) return UnpolarizedSpectrum(v.x());
    if (n.op != Op::ToSpectrum) {
      auto [coeff, scale] =
          srgb_.FetchCoeffs(Color3f(dr::head<3>(v)), /*unbounded=*/true);
      return detail::SrgbUpsampler<Float, Spectrum>::EvalCoeffs(
          coeff, scale, wavelengths, /*unbounded=*/true);
    }
    return detail::SrgbUpsampler<Float, Spectrum>::EvalCoeffs(
        dr::head<3>(v), v.w(), wavelengths, n.imm != 0);
  }
}

template <typename Float, typename Spectrum>
void Evaluator<Float, Spectrum>::TraverseCb(void* payload,
                                            const drjit::TraverseVisitor& cb) {
  DR_TRAVERSE_MEMBER(inputs_)
  DR_TRAVERSE_MEMBER(params_)
  DR_TRAVERSE_MEMBER(uniform_scalars_)
  srgb_.TraverseCb(payload, cb);
  TraverseProgramState(prog_, payload, cb);
}

MI_INSTANTIATE_CLASS(Evaluator)

void RegisterMaterialXExprTexture() {
  static const bool registered = [] {
    auto register_fn = [](auto... args) {
      PluginManager::instance()->register_plugin(args..., nullptr, nullptr);
    };
    MI_REGISTER_PLUGIN(register_fn, "materialx_expr", MtlxExprTexture)
    return true;
  }();
  (void)registered;
}

}  // namespace mitsuba::mtlx
