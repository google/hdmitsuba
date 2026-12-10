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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/container/inlined_vector.h>
#include <mitsuba/core/frame.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/shape.h>

#include "hdmitsuba/materialx/bsdf_detail.h"
#include "hdmitsuba/materialx/evaluator.h"
#include "hdmitsuba/materialx/math.h"

namespace mitsuba::mtlx {
namespace {

// Curve tangent along the fiber axis (`dp_dv` / `sh_frame.t` on Mitsuba
// `BSplineCurve` / `LinearCurve`, where `u` is circumferential), falling back
// to `GeomTangentWorld` (`dp_du`) on meshes and other shapes.
template <typename SurfaceInteraction>
auto GeomCurveTangentWorld(const SurfaceInteraction& si) {
  using Vec3 = std::decay_t<decltype(si.sh_frame.s)>;
  if constexpr (!dr::is_jit_v<Vec3>) {
    if (!si.shape) return detail::GeomTangentWorld(si);
  }
  auto is_curve = (si.shape->shape_type() &
                   (+ShapeType::BSplineCurve | +ShapeType::LinearCurve)) != 0u;
  Vec3 raw = dr::select(is_curve, si.dp_dv, si.dp_du);
  Vec3 fallback = dr::select(is_curve, si.sh_frame.t, si.sh_frame.s);
  return detail::OrthogonalizeTangent(Vec3(si.sh_frame.n), raw, fallback);
}

/**!

.. _bsdf-materialx_bsdf:

MaterialX BSDF (:monosp:`materialx_bsdf`)
-----------------------------------------

.. pluginparameters::

 * - program
   - |any|
   - Compiled ``mitsuba::mtlx::Program`` SSA value and closure program.

 * - in0, in1, ...
   - |texture|
   - Nested input textures referenced by ``Op::SampleInput`` and
     ``Op::SampleInputUV``.
   - |exposed|, |differentiable|

 * - param0, param1, ...
   - |float|
   - Differentiable opaque scalar parameters exposed through traversal.
   - |exposed|, |differentiable|

Evaluates and importance-samples a compiled MaterialX closure over surface
interactions.

*/
template <typename Float, typename Spectrum>
class MtlxBsdf final : public BSDF<Float, Spectrum> {
 public:
  MI_IMPORT_BASE(BSDF, m_flags, m_components)
  MI_IMPORT_TYPES()
  using Val = typename Evaluator<Float, Spectrum>::Val;
  using EvalState = typename Evaluator<Float, Spectrum>::EvalState;

  explicit MtlxBsdf(const Properties& props) : Base(props) {
    eval_.Init(props);
    const Program& p = Prog();

    uint32_t surf_flags = 0u;
    for (uint32_t nid = p.surface_end; nid < p.nodes.size(); ++nid) {
      const Node& n = p.nodes[nid];
      if (IsLeafClosure(n.op)) {
        FrameKey key = LeafFrameKey(n);
        auto it = std::find_if(unique_frames_.begin(), unique_frames_.end(),
                               [&](const FrameKey& f) {
                                 return f.normal == key.normal &&
                                        f.tangent == key.tangent &&
                                        f.is_curve == key.is_curve;
                               });
        size_t f_idx = static_cast<size_t>(it - unique_frames_.begin());
        if (it == unique_frames_.end()) {
          unique_frames_.push_back(key);
        } else {
          it->need_tangent |= key.need_tangent;
        }
        Leaf leaf{static_cast<NodeId>(nid), f_idx};
        switch (n.op) {
          case Op::ClosureSheen:
            if (n.imm == kSheenZeltner) surf_flags |= +BSDFFlags::NonSymmetric;
            break;
          case Op::ClosureDielectric:
          case Op::ClosureConductor:
          case Op::ClosureGenSchlick: {
            leaf.mf_idx = num_microfacet_++;
            if (key.need_tangent) surf_flags |= +BSDFFlags::Anisotropic;
            surf_flags |= +BSDFFlags::NonSymmetric;
            auto args = p.Args(n);
            const Node& rough = p.nodes[args[MicrofacetArg::kRoughness]];
            bool const_smooth =
                rough.op == Op::Const &&
                p.consts[rough.imm] <= detail::kDielectricMsMinAlpha;
            int scatter_mode = ScatterMode(n);
            leaf.use_dielectric_ms =
                !const_smooth &&
                detail::GetDielectricMsMode(
                    ToMicrofacetKind(n.op), (n.imm & kScatterThinWalled) != 0,
                    scatter_mode == kScatterR, scatter_mode == kScatterT,
                    args[MicrofacetArg::kTfThickness] != kInvalidNode) !=
                    detail::DielectricMsMode::None;
            if constexpr (dr::is_jit_v<Float>) {
              if (leaf.use_dielectric_ms && !dielectric_lut_) {
                dielectric_lut_ = detail::GetDielectricLut<LutFloat32>();
              }
            }
            break;
          }
          case Op::ClosureChiangHair:
            leaf.hair_idx = num_hair_++;
            surf_flags |= BSDFFlags::Anisotropic | BSDFFlags::NonSymmetric;
            break;
          default:
            break;
        }
        leaves_.push_back(leaf);
        surface_types_ |= LeafType(n);
        if (key.normal != kInvalidNode) surf_flags |= +BSDFFlags::NormalMapped;
      } else if (n.op == Op::ClosureLayer) {
        has_layers_ = true;
        surf_flags |= +BSDFFlags::NonSymmetric;
      }
    }

    uint32_t sv =
        eval_.IsSpatiallyVarying() ? +BSDFFlags::SpatiallyVarying : 0u;
    if (surface_types_ != 0u) {
      m_components.push_back(surface_types_ | surf_flags |
                             BSDFFlags::FrontSide | BSDFFlags::BackSide | sv);
    }
    if (p.opacity_root != kInvalidNode) {
      null_component_ = static_cast<int>(m_components.size());
      m_components.push_back(BSDFFlags::Null | BSDFFlags::FrontSide |
                             BSDFFlags::BackSide | sv);
    }
    m_flags = +BSDFFlags::Empty;
    for (uint32_t f : m_components) m_flags |= f;
  }

  void traverse(TraversalCallback* cb) override { eval_.Traverse(cb); }

  void parameters_changed(const std::vector<std::string>& = {}) override {
    eval_.ParametersChanged();
  }

  std::pair<BSDFSample3f, Spectrum> sample(const BSDFContext& ctx,
                                           const SurfaceInteraction3f& si,
                                           Float sample1,
                                           const Point2f& sample2,
                                           Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::BSDFSample, active);
    if (unlikely(dr::none_or<false>(active) ||
                 (!HasSurfaceEnabled(ctx) && !HasCutout(ctx)))) {
      return {dr::zeros<BSDFSample3f>(), 0.0f};
    }
    State s = EvaluateState(ctx, si, active);
    return SampleImpl(ctx, si, s, sample1, sample2, active);
  }

  Spectrum eval(const BSDFContext& ctx, const SurfaceInteraction3f& si,
                const Vector3f& wo, Mask active) const override {
    return eval_pdf(ctx, si, wo, active).first;
  }

  Float pdf(const BSDFContext& ctx, const SurfaceInteraction3f& si,
            const Vector3f& wo, Mask active) const override {
    return eval_pdf(ctx, si, wo, active).second;
  }

  std::pair<Spectrum, Float> eval_pdf(const BSDFContext& ctx,
                                      const SurfaceInteraction3f& si,
                                      const Vector3f& wo,
                                      Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::BSDFEvaluate, active);
    if (unlikely(dr::none_or<false>(active) || !HasSurfaceEnabled(ctx))) {
      return {0.0f, 0.0f};
    }
    State s = EvaluateState(ctx, si, active);
    return EvalPdfImpl(ctx, s, wo);
  }

  std::tuple<Spectrum, Float, BSDFSample3f, Spectrum> eval_pdf_sample(
      const BSDFContext& ctx, const SurfaceInteraction3f& si,
      const Vector3f& wo, Float sample1, const Point2f& sample2,
      Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::BSDFEvaluate, active);
    if (unlikely(dr::none_or<false>(active) ||
                 (!HasSurfaceEnabled(ctx) && !HasCutout(ctx)))) {
      return {0.0f, 0.0f, dr::zeros<BSDFSample3f>(), 0.0f};
    }
    State s = EvaluateState(ctx, si, active);
    return std::tuple_cat(EvalPdfImpl(ctx, s, wo),
                          SampleImpl(ctx, si, s, sample1, sample2, active));
  }

  Spectrum eval_null(const SurfaceInteraction3f& si,
                     Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::BSDFEvaluate, active);
    if (null_component_ < 0 || unlikely(dr::none_or<false>(active)))
      return 0.0f;
    EvalState state;
    return Spectrum(1.0f - eval_.EvalOpacity(si, active, state)) & active;
  }

  BSDFFeatures3f eval_features(const SurfaceInteraction3f& si,
                               Mask active) const override {
    MI_MASKED_FUNCTION(ProfilerPhase::BSDFEvaluate, active);
    if (unlikely(dr::none_or<false>(active))) {
      return dr::zeros<BSDFFeatures3f>();
    }
    State s = EvaluateState(BSDFContext(), si, active, /*compute_probs=*/false);
    Float transparency = 1.0f - s.opacity;
    Mask has_trans = active && (transparency > 0.0f);
    UnpolarizedSpectrum diffuse_albedo(0.0f), specular_reflectance(0.0f),
        specular_transmittance = UnpolarizedSpectrum(transparency) & active;
    Float spec_roughness = dr::select(has_trans, 0.0f, 1.0f);
    Float best_spec_w = dr::select(has_trans, transparency, 0.0f);
    Float best_wt_w = best_spec_w;
    Vector3f wt = dr::select(has_trans, -si.to_world(si.wi), Vector3f(0.0f));
    Frame3f sh_frame = si.sh_frame;
    if (s.has_surface) {
      UnpolarizedSpectrum surf_transmittance(0.0f);
      auto update_trans = [&](const UnpolarizedSpectrum& trans, const Float& tw,
                              const Vector3f& wt_cand) {
        surf_transmittance += trans;
        Mask pick_wt = s.surf_active && (tw > best_wt_w);
        wt = dr::select(pick_wt, wt_cand, wt);
        best_wt_w = dr::select(pick_wt, tw, best_wt_w);
      };
      auto update_rough = [&](const Float& sw, const Float& rough) {
        Mask pick_spec = s.surf_active && (sw > best_spec_w);
        spec_roughness = dr::select(pick_spec, rough, spec_roughness);
        best_spec_w = dr::select(pick_spec, sw, best_spec_w);
      };
      for (size_t k = 0; k < leaves_.size(); ++k) {
        const Leaf& leaf = leaves_[k];
        const Node& n = Prog().nodes[leaf.node];
        UnpolarizedSpectrum contrib = s.leaf_weight[k] * LeafAlbedo(k, s);
        switch (n.op) {
          case Op::ClosureDielectric:
          case Op::ClosureConductor:
          case Op::ClosureGenSchlick: {
            const auto& m = s.microfacet[leaf.mf_idx];
            auto mf = detail::MicrofacetEvalFeatures(
                m, s.wi_local[leaf.frame],
                m.has_trans_tint ? s.leaf_weight[k] : contrib);
            specular_reflectance += mf.refl;
            if (mf.has_trans) {
              update_trans(
                  mf.trans, mf.trans_w,
                  m.thin_walled
                      ? -si.to_world(si.wi)
                      : si.to_world(
                            IsIdentityFrame(unique_frames_[leaf.frame])
                                ? mf.wt_local
                                : s.frames[leaf.frame].to_world(mf.wt_local)));
            }
            update_rough(mf.spec_w, mf.roughness);
            break;
          }
          case Op::ClosureChiangHair: {
            const auto& hp = s.hair[leaf.hair_idx];
            specular_reflectance +=
                s.leaf_weight[k] * (hp.ap[0] + hp.ap[2] + 0.5f * hp.ap[3]);
            UnpolarizedSpectrum trans =
                s.leaf_weight[k] * (hp.ap[1] + 0.5f * hp.ap[3]);
            update_trans(trans, SelectionWeight(trans), -si.to_world(si.wi));
            update_rough(SelectionWeight(contrib),
                         dr::minimum(dr::max(dr::head<2>(ReadVal(
                                         Prog().Args(n)[HairArg::kRoughR], s))),
                                     1.0f));
            break;
          }
          default:
            diffuse_albedo += contrib;
            break;
        }
      }
      diffuse_albedo = dr::minimum(diffuse_albedo, 1.0f) & s.surf_active;
      specular_reflectance =
          dr::minimum(specular_reflectance, 1.0f) & s.surf_active;
      specular_transmittance = dr::minimum(
          specular_transmittance + (surf_transmittance & s.surf_active), 1.0f);
      if (!s.frames.empty()) {
        Frame3f f = s.frames[0];
        if (unique_frames_.size() > 1) {
          Float best_w(0.0f);
          for (size_t k = 0; k < leaves_.size(); ++k) {
            Float sw = SelectionWeight(s.leaf_weight[k]);
            f = dr::select(sw > best_w, s.frames[leaves_[k].frame], f);
            best_w = dr::maximum(best_w, sw);
          }
        }
        sh_frame = dr::select(
            s.surf_active,
            Frame3f(si.sh_frame.to_world(f.s), si.sh_frame.to_world(f.t),
                    si.sh_frame.to_world(f.n)),
            sh_frame);
      }
    }
    return {diffuse_albedo, specular_reflectance, specular_transmittance,
            sh_frame,       spec_roughness,       wt};
  }

  std::string to_string() const override {
    std::ostringstream oss;
    NodeId opacity_root = Prog().opacity_root;
    oss << "MtlxBsdf[\n"
        << "  closures = " << (Prog().nodes.size() - Prog().surface_end)
        << ",\n"
        << "  opacity_root = "
        << (opacity_root == kInvalidNode ? -1 : static_cast<int>(opacity_root))
        << ",\n"
        << eval_.ToString() << "]";
    return oss.str();
  }

  void traverse_cb(void* payload, const drjit::TraverseVisitor& cb) override {
    if (cb.role != drjit::TraverseRole::Freeze &&
        cb.role != drjit::TraverseRole::Children) {
      return;
    }
    Base::traverse_cb(payload, cb);
    eval_.TraverseCb(payload, cb);
    if constexpr (dr::is_jit_v<Float>) {
      if (dielectric_lut_) {
        drjit::traverse_fn(*dielectric_lut_, payload, cb, "dielectric_lut");
      }
    }
  }

  MI_DECLARE_CLASS(MtlxBsdf)

 private:
  struct FrameKey {
    NodeId normal;
    NodeId tangent;
    bool need_tangent;
    bool is_curve;
  };

  struct Leaf {
    NodeId node;
    size_t frame;
    int mf_idx = -1;
    int hair_idx = -1;
    bool use_dielectric_ms = false;
  };

  using SpecVec = absl::InlinedVector<UnpolarizedSpectrum, 8>;

  // Per-query material state shared by all BSDF entry points.
  struct State {
    EvalState eval;
    // Deduplicated local shading frames and incident directions (relative to
    // `si.sh_frame`).
    absl::InlinedVector<Frame3f, 4> frames;
    absl::InlinedVector<Vector3f, 4> wi_local;
    // Per-leaf combined linear weights (combinators * leaf weight), optional
    // cached transmissive layer directional albedos (when layered), and
    // detached sampling probabilities.
    SpecVec leaf_weight;
    SpecVec layer_albedo;
    absl::InlinedVector<detail::MicrofacetParams<Float, Spectrum>, 2>
        microfacet;
    absl::InlinedVector<detail::ChiangHairParams<Float, Spectrum>, 1> hair;
    absl::InlinedVector<Float, 8> leaf_prob;
    Vector3f n_geom;
    Wavelength wavelengths;
    Float opacity;
    Mask surf_active;
    bool has_surface = false;
  };

  const Program& Prog() const { return eval_.GetProgram(); }
  Val ReadVal(NodeId id, const State& s) const {
    return eval_.ReadVal(id, s.eval);
  }
  UnpolarizedSpectrum ReadSpec(NodeId id, const State& s) const {
    return eval_.EvalSpectrum(id, s.wavelengths, s.eval);
  }
  static bool IsIdentityFrame(const FrameKey& f) {
    return f.normal == kInvalidNode && !f.need_tangent;
  }

  static uint16_t ScatterMode(const Node& n) {
    return n.imm & kScatterModeMask;
  }

  static detail::MicrofacetKind ToMicrofacetKind(Op op) {
    return op == Op::ClosureDielectric ? detail::MicrofacetKind::Dielectric
           : op == Op::ClosureConductor
               ? detail::MicrofacetKind::Conductor
               : detail::MicrofacetKind::GeneralizedSchlick;
  }

  FrameKey LeafFrameKey(const Node& n) const {
    auto args = Prog().Args(n);
    switch (n.op) {
      case Op::ClosureDiffuse:
      case Op::ClosureBurley:
      case Op::ClosureSheen:
      case Op::ClosureTranslucent:
        return {args[DiffuseArg::kNormal], kInvalidNode, false, false};
      case Op::ClosureDielectric:
      case Op::ClosureConductor:
      case Op::ClosureGenSchlick:
        return {args[MicrofacetArg::kNormal], args[MicrofacetArg::kTangent],
                !Prog().IsScalar(args[MicrofacetArg::kRoughness]) ||
                    args[MicrofacetArg::kTangent] != kInvalidNode,
                false};
      default:  // ClosureChiangHair
        return {args[HairArg::kNormal], args[HairArg::kCurveDir], true,
                args[HairArg::kCurveDir] == kInvalidNode};
    }
  }

  static uint32_t LeafType(const Node& n) {
    switch (n.op) {
      case Op::ClosureTranslucent:
        return +BSDFFlags::DiffuseTransmission;
      case Op::ClosureConductor:
      case Op::ClosureDielectric:
      case Op::ClosureGenSchlick: {
        int sm = ScatterMode(n);
        return (sm != kScatterT ? +BSDFFlags::GlossyReflection : 0u) |
               (sm != kScatterR ? +BSDFFlags::GlossyTransmission : 0u);
      }
      case Op::ClosureChiangHair:
        return +BSDFFlags::Glossy;
      default:
        return +BSDFFlags::DiffuseReflection;
    }
  }

  static bool LeafEnabled(const BSDFContext& ctx, const Node& n) {
    return (LeafType(n) & ctx.type_mask) != 0u;
  }

  detail::MicrofacetParams<Float, Spectrum> BuildMicrofacetParams(
      const BSDFContext& ctx, const Node& n, const State& s) const {
    using Distr = MicrofacetDistribution<Float, Color3f>;
    auto args = Prog().Args(n);
    detail::MicrofacetParams<Float, Spectrum> m;
    int sm = ScatterMode(n);
    m.kind = ToMicrofacetKind(n.op);
    m.refl_on = sm != kScatterT && ctx.is_enabled(BSDFFlags::GlossyReflection);
    m.trans_on =
        sm != kScatterR && ctx.is_enabled(BSDFFlags::GlossyTransmission);
    m.thin_walled = (n.imm & kScatterThinWalled) != 0;
    m.two_sided = (n.imm & kScatterTwoSided) != 0;
    m.retroreflective = (n.imm & kScatterRetroreflective) != 0;
    m.trans_only = sm == kScatterT;
    m.refl_only = sm == kScatterR;
    NodeId rough_id = args[MicrofacetArg::kRoughness];
    Val rough = ReadVal(rough_id, s);
    m.distr = Prog().IsScalar(rough_id)
                  ? Distr(MicrofacetType::GGX, rough.x())
                  : Distr(MicrofacetType::GGX, rough.x(), rough.y());
    if (n.op == Op::ClosureDielectric) {
      m.ior = ReadVal(args[DielectricArg::kIor], s).x();
      NodeId refl_tint = args[DielectricArg::kReflTint];
      NodeId trans_tint = args[DielectricArg::kTransTint];
      m.spec0 = ReadSpec(refl_tint, s);
      if (trans_tint != refl_tint) {
        m.has_trans_tint = true;
        m.spec1 = ReadSpec(trans_tint, s);
      }
    } else if (n.op == Op::ClosureConductor) {
      m.spec0 = ReadSpec(args[ConductorArg::kIor], s);
      m.spec1 = ReadSpec(args[ConductorArg::kExt], s);
    } else {
      m.spec0 = ReadSpec(args[GenSchlickArg::kColor0], s);
      m.spec1 = ReadSpec(args[GenSchlickArg::kColor82], s);
      m.spec2 = ReadSpec(args[GenSchlickArg::kColor90], s);
      m.exponent = ReadVal(args[GenSchlickArg::kExponent], s).x();
      if (args[GenSchlickArg::kIor] != kInvalidNode) {
        m.ior = ReadVal(args[GenSchlickArg::kIor], s).x();
      }
    }
    if (args[MicrofacetArg::kTfThickness] != kInvalidNode) {
      m.has_thinfilm = true;
      m.tf_thickness = ReadVal(args[MicrofacetArg::kTfThickness], s).x();
      m.tf_ior = ReadVal(args[MicrofacetArg::kTfIor], s).x();
    }
    m.ms_mode = detail::GetDielectricMsMode(m.kind, m.thin_walled, m.refl_only,
                                            m.trans_only, m.has_thinfilm);
    m.wavelengths = s.wavelengths;
    return m;
  }

  Float SheenDirAlbedo(const Node& n, const Vector3f& wi_l,
                       const State& s) const {
    return detail::SheenDirAlbedo(
        dr::abs(Frame3f::cos_theta(wi_l)),
        ReadVal(Prog().Args(n)[DiffuseArg::kRoughness], s).x(),
        n.imm == kSheenZeltner);
  }

  UnpolarizedSpectrum CachedSheenDirAlbedo(size_t k, const State& s) const {
    const Leaf& leaf = leaves_[k];
    const Node& n = Prog().nodes[leaf.node];
    if ((n.flags & kNodeClosureNeedsTp) != 0) return s.layer_albedo[k];
    return UnpolarizedSpectrum(SheenDirAlbedo(n, s.wi_local[leaf.frame], s));
  }

  UnpolarizedSpectrum LeafAlbedo(size_t k, const State& s) const {
    const Leaf& leaf = leaves_[k];
    const Node& n = Prog().nodes[leaf.node];
    auto args = Prog().Args(n);
    bool cached_tp =
        (n.flags & kNodeClosureNeedsTp) != 0 && LeafHasLayerThroughput(n);
    switch (n.op) {
      case Op::ClosureDielectric:
      case Op::ClosureConductor:
      case Op::ClosureGenSchlick: {
        const auto& m = s.microfacet[leaf.mf_idx];
        UnpolarizedSpectrum a =
            !m.refl_only ? UnpolarizedSpectrum(1.0f)
                         : (cached_tp ? s.layer_albedo[k]
                                      : detail::MicrofacetReflAlbedo(
                                            m, s.wi_local[leaf.frame]));
        if (m.kind == detail::MicrofacetKind::Dielectric) {
          return (m.has_trans_tint ? dr::maximum(m.spec0, m.spec1) : m.spec0) *
                 a;
        }
        return a;
      }
      case Op::ClosureSheen:
        return ReadSpec(args[DiffuseArg::kColor], s) *
               CachedSheenDirAlbedo(k, s);
      case Op::ClosureChiangHair: {
        const auto& hp = s.hair[leaf.hair_idx];
        return hp.ap[0] + hp.ap[1] + hp.ap[2] + hp.ap[3];
      }
      default:
        return ReadSpec(args[DiffuseArg::kColor], s);
    }
  }

  // Flattens the closure DAG into per-leaf effective linear weights
  // (combinators * leaf weight), computing layer throughputs and caching
  // transmissive layer albedos only for closures marked `kNodeClosureNeedsTp`.
  void FlattenClosures(State& s) const {
    const Program& p = Prog();
    uint32_t closure_count =
        static_cast<uint32_t>(p.nodes.size()) - p.surface_end;
    auto cid = [&](NodeId nid) -> uint32_t { return nid - p.surface_end; };

    absl::InlinedVector<UnpolarizedSpectrum, 16> tp;
    if (has_layers_) {
      tp.resize(closure_count - 1);
      s.layer_albedo.resize(leaves_.size(), 0.0f);
      size_t leaf_k = 0;
      for (uint32_t ci = 0; ci + 1 < closure_count; ++ci) {
        const Node& n = p.nodes[p.surface_end + ci];
        bool is_leaf = IsLeafClosure(n.op);
        size_t k = is_leaf ? leaf_k++ : 0;
        if (!(n.flags & kNodeClosureNeedsTp)) continue;
        auto args = p.Args(n);
        if (n.op == Op::ClosureNull) {
          tp[ci] = 1.0f;
        } else if (n.op == Op::ClosureOpaqueBlocker) {
          tp[ci] = 0.0f;
        } else if (is_leaf) {
          if (LeafHasLayerThroughput(n)) {
            const Leaf& leaf = leaves_[k];
            UnpolarizedSpectrum albedo =
                n.op == Op::ClosureSheen
                    ? UnpolarizedSpectrum(
                          SheenDirAlbedo(n, s.wi_local[leaf.frame], s))
                    : detail::MicrofacetReflAlbedo(s.microfacet[leaf.mf_idx],
                                                   s.wi_local[leaf.frame]);
            s.layer_albedo[k] = albedo;
            Float w_leaf = ReadVal(LeafWeightId(n, p.extra_args), s).x();
            tp[ci] = dr::maximum(0.0f, 1.0f - w_leaf * albedo);
          } else {
            tp[ci] = 0.0f;
          }
        } else if (n.op == Op::ClosureLayer) {
          tp[ci] =
              tp[cid(args[CombArg::kFirst])] * tp[cid(args[CombArg::kSecond])];
        } else if (n.op == Op::ClosureMix) {
          tp[ci] = dr::lerp(tp[cid(args[CombArg::kSecond])],
                            tp[cid(args[CombArg::kFirst])],
                            ReadSpec(args[CombArg::kWeight], s));
        } else if (n.op == Op::ClosureAdd) {
          tp[ci] =
              dr::maximum(0.0f, tp[cid(args[CombArg::kFirst])] +
                                    tp[cid(args[CombArg::kSecond])] - 1.0f);
        } else {  // ClosureMultiply
          tp[ci] = tp[cid(args[CombArg::kFirst])];
        }
      }
    }

    absl::InlinedVector<UnpolarizedSpectrum, 16> w(closure_count, 0.0f);
    w[closure_count - 1] = 1.0f;
    for (int ci = static_cast<int>(closure_count) - 1; ci >= 0; --ci) {
      const Node& n = p.nodes[p.surface_end + ci];
      if (!IsCombinatorClosure(n.op)) continue;
      auto args = p.Args(n);
      uint32_t c0 = cid(args[CombArg::kFirst]);
      if (n.op == Op::ClosureLayer) {
        uint32_t c1 = cid(args[CombArg::kSecond]);
        w[c0] += w[ci];
        w[c1] = dr::fmadd(w[ci], tp[c0], w[c1]);
      } else if (n.op == Op::ClosureMix) {
        uint32_t c1 = cid(args[CombArg::kSecond]);
        UnpolarizedSpectrum m = ReadSpec(args[CombArg::kWeight], s);
        w[c0] = dr::fmadd(w[ci], m, w[c0]);
        w[c1] = dr::fmadd(w[ci], 1.0f - m, w[c1]);
      } else if (n.op == Op::ClosureAdd) {
        uint32_t c1 = cid(args[CombArg::kSecond]);
        w[c0] += w[ci];
        w[c1] += w[ci];
      } else {  // ClosureMultiply
        w[c0] = dr::fmadd(w[ci], ReadSpec(args[CombArg::kFactor], s), w[c0]);
      }
    }

    s.leaf_weight.resize(leaves_.size());
    for (size_t k = 0; k < leaves_.size(); ++k) {
      NodeId nid = leaves_[k].node;
      const Node& n = p.nodes[nid];
      NodeId w_id = LeafWeightId(n, p.extra_args);
      s.leaf_weight[k] = w_id != kInvalidNode
                             ? w[cid(nid)] * ReadVal(w_id, s).x()
                             : w[cid(nid)];
    }
  }

  State EvaluateState(const BSDFContext& ctx, const SurfaceInteraction3f& si,
                      Mask active, bool compute_probs = true) const {
    State s;
    if (null_component_ < 0) {
      s.opacity = Float(1.0f);
    } else {
      s.opacity = eval_.EvalOpacity(si, active, s.eval);
    }
    s.surf_active = (null_component_ < 0 || dr::grad_enabled(s.opacity))
                        ? active
                        : (active && (s.opacity > 0.0f));
    s.has_surface = HasSurfaceEnabled(ctx) && dr::any_or<true>(s.surf_active);
    if (!s.has_surface) return s;

    eval_.EvalSurface(si, s.surf_active, s.eval);

    // Restrict geometric-normal clamping and side checks to perturbed normals
    // so unperturbed BSDFs match built-in Mitsuba BSDFs and avoid reading
    // `si.n` / `si.sh_frame` in GPU vcalls.
    if (has_flag(m_flags, BSDFFlags::NormalMapped)) {
      s.n_geom =
          detail::SafeNormalize(si.to_local(si.n), Vector3f(0.0f, 0.0f, 1.0f),
                                detail::kMinLen2<ScalarFloat>);
    }
    s.wavelengths = si.wavelengths;

    s.wi_local.resize(unique_frames_.size());
    if (has_flag(m_flags, BSDFFlags::NeedsTangents)) {
      s.frames.resize(unique_frames_.size());
    }
    for (size_t f = 0; f < unique_frames_.size(); ++f) {
      const FrameKey& key = unique_frames_[f];
      if (IsIdentityFrame(key)) {
        if (!s.frames.empty()) {
          s.frames[f] =
              Frame3f(Vector3f(1.0f, 0.0f, 0.0f), Vector3f(0.0f, 1.0f, 0.0f),
                      Vector3f(0.0f, 0.0f, 1.0f));
        }
        s.wi_local[f] = si.wi;
        continue;
      }
      Vector3f nl(0.0f, 0.0f, 1.0f);
      if (key.normal != kInvalidNode) {
        Vector3f nw = dr::head<3>(ReadVal(key.normal, s));
        if (!Prog().IsUnitNormal(key.normal)) {
          nw = detail::SafeNormalize(nw, Vector3f(si.sh_frame.n),
                                     detail::kMinLen2<ScalarFloat>);
        }
        nl = detail::ClampShadingNormal(si.wi, s.n_geom, si.to_local(nw));
      }
      if (!key.need_tangent) {
        s.frames[f] = Frame3f(nl);
      } else {
        Vector3f t_world;
        if (key.tangent != kInvalidNode) {
          t_world = dr::head<3>(ReadVal(key.tangent, s));
          if (!Prog().IsUnitNormal(key.tangent)) {
            t_world = detail::SafeNormalize(t_world, si.sh_frame.s,
                                            detail::kMinLen2<ScalarFloat>);
          }
        } else {
          t_world = key.is_curve ? GeomCurveTangentWorld(si)
                                 : detail::GeomTangentWorld(si);
        }
        Vector3f s_loc = detail::OrthogonalizeTangent(
            nl, si.to_local(t_world), coordinate_system(nl).first);
        s.frames[f] = Frame3f(s_loc, dr::cross(nl, s_loc), nl);
      }
      s.wi_local[f] = s.frames[f].to_local(si.wi);
    }

    if (num_microfacet_ > 0) {
      s.microfacet.resize(num_microfacet_);
      for (const Leaf& leaf : leaves_) {
        if (leaf.mf_idx < 0) continue;
        const Node& n = Prog().nodes[leaf.node];
        bool enabled = LeafEnabled(ctx, n);
        if (!enabled &&
            (!(n.flags & kNodeClosureNeedsTp) || !LeafHasLayerThroughput(n))) {
          continue;
        }
        auto& m = s.microfacet[leaf.mf_idx];
        m = BuildMicrofacetParams(ctx, n, s);
        if (compute_probs && enabled && leaf.use_dielectric_ms) {
          m.ms = detail::EvalDielectricMsState(
              m, s.wi_local[leaf.frame], s.surf_active, dielectric_lut_.get());
        }
      }
    }
    if (num_hair_ > 0 && (ctx.type_mask & +BSDFFlags::Glossy) != 0u) {
      bool refl_on = ctx.is_enabled(BSDFFlags::GlossyReflection);
      bool trans_on = ctx.is_enabled(BSDFFlags::GlossyTransmission);
      s.hair.resize(num_hair_);
      for (const Leaf& leaf : leaves_) {
        if (leaf.hair_idx < 0) continue;
        auto args = Prog().Args(leaf.node);
        s.hair[leaf.hair_idx] = detail::ChiangHairBuildParams<Float, Spectrum>(
            s.wi_local[leaf.frame], ReadSpec(args[HairArg::kTintR], s),
            ReadSpec(args[HairArg::kTintTt], s),
            ReadSpec(args[HairArg::kTintTrt], s),
            dr::head<2>(ReadVal(args[HairArg::kRoughR], s)),
            dr::head<2>(ReadVal(args[HairArg::kRoughTt], s)),
            dr::head<2>(ReadVal(args[HairArg::kRoughTrt], s)),
            ReadVal(args[HairArg::kIor], s).x(),
            ReadSpec(args[HairArg::kAbsorption], s),
            ReadVal(args[HairArg::kCuticleAngle], s).x(), refl_on, trans_on);
      }
    }
    FlattenClosures(s);
    if (compute_probs) ComputeLeafProbs(ctx, s);
    return s;
  }

  void ComputeLeafProbs(const BSDFContext& ctx, State& s) const {
    size_t num_leaves = leaves_.size();
    s.leaf_prob.resize(num_leaves);
    if (num_leaves == 1) {
      s.leaf_prob[0] = 1.0f;
      return;
    }
    Float w_sum(0.0f);
    for (size_t k = 0; k < num_leaves; ++k) {
      const Node& n = Prog().nodes[leaves_[k].node];
      if (!LeafEnabled(ctx, n)) {
        s.leaf_prob[k] = 0.0f;
      } else {
        UnpolarizedSpectrum alb =
            (n.op == Op::ClosureSheen && n.imm != kSheenZeltner)
                ? ReadSpec(Prog().Args(n)[DiffuseArg::kColor], s) *
                      dr::maximum(CachedSheenDirAlbedo(k, s), 1e-3f)
                : LeafAlbedo(k, s);
        Float sw = SelectionWeight(s.leaf_weight[k] * alb);
        s.leaf_prob[k] = sw;
        w_sum += sw;
      }
    }
    Float inv_sum = detail::MxSafeDiv(Float(1.0f), w_sum);
    for (Float& p : s.leaf_prob) p = dr::detach(p * inv_sum);
  }

  static Float SelectionWeight(const UnpolarizedSpectrum& c) {
    return detail::SelectionWeight<Spectrum>(c);
  }

  bool HasCutout(const BSDFContext& ctx) const {
    return null_component_ >= 0 &&
           ctx.is_enabled(BSDFFlags::Null,
                          static_cast<uint32_t>(null_component_));
  }

  bool HasSurfaceEnabled(const BSDFContext& ctx) const {
    return (ctx.component == uint32_t(-1) || ctx.component == 0) &&
           (surface_types_ & ctx.type_mask) != 0u;
  }

  std::pair<Spectrum, Float> EvalPdfImpl(const BSDFContext& ctx, const State& s,
                                         const Vector3f& wo) const {
    if (!s.has_surface) return {0.0f, 0.0f};
    auto [f, pdf] = EvalAndPdfLeaves(ctx, s, wo);
    return {depolarizer<Spectrum>(f) & s.surf_active,
            dr::detach(dr::select(
                s.surf_active, HasCutout(ctx) ? pdf * s.opacity : pdf, 0.0f))};
  }

  detail::LobeSample<Float> SampleSurfaceLobe(const BSDFContext& ctx,
                                              const State& s, Float sample1,
                                              const Point2f& sample2,
                                              Mask active) const {
    detail::LobeSample<Float> out;
    if (!s.has_surface || dr::none_or<false>(active)) return out;
    Float u1 = dr::clip(sample1, 0.0f, dr::OneMinusEpsilon<Float>);
    Mask remaining = active;
    Float total_p(0.0f);
    for (const Float& p : s.leaf_prob) total_p += p;
    Float xi = u1 * total_p;
    Float cdf(0.0f);
    for (size_t k = 0; k < leaves_.size(); ++k) {
      if (!LeafEnabled(ctx, Prog().nodes[leaves_[k].node])) continue;
      Float cdf_prev = cdf;
      cdf += s.leaf_prob[k];
      Mask pick = remaining && (xi < cdf);
      remaining = remaining && !pick;
      if (dr::none_or<false>(pick)) continue;
      Float leaf_u1 = dr::select(
          pick, (xi - cdf_prev) / dr::select(pick, s.leaf_prob[k], 1.0f), 1.0f);
      detail::LobeSample<Float> ls = SampleLeaf(k, leaf_u1, sample2, s);
      Mask hit = pick && ls.valid;
      out.wo = dr::select(hit, ls.wo, out.wo);
      out.sampled_type = dr::select(hit, ls.sampled_type, out.sampled_type);
      out.eta = dr::select(hit, ls.eta, out.eta);
      out.valid = out.valid || hit;
    }
    return out;
  }

  std::pair<BSDFSample3f, Spectrum> SampleImpl(const BSDFContext& ctx,
                                               const SurfaceInteraction3f& si,
                                               const State& s, Float sample1,
                                               const Point2f& sample2,
                                               Mask active) const {
    bool cutout = HasCutout(ctx);
    Float prob_surface = cutout ? s.opacity : Float(1.0f);
    Mask pass_through =
        cutout ? (active && (prob_surface < 1.0f) && (sample1 >= prob_surface))
               : Mask(false);
    Mask surf_mask = s.surf_active && !pass_through;
    if (cutout && s.has_surface) {
      sample1 = detail::MxSafeDiv(sample1, dr::detach(prob_surface));
    }

    detail::LobeSample<Float> lobe =
        SampleSurfaceLobe(ctx, s, sample1, sample2, surf_mask);

    // Detached one-sample MIS over the lobe mixture: weight = f_tot / pdf_tot.
    Vector3f wo = dr::detach(lobe.wo);
    auto [f_tot, pdf_tot] =
        (s.has_surface && dr::any_or<true>(lobe.valid))
            ? EvalAndPdfLeaves(ctx, s, wo)
            : std::pair<UnpolarizedSpectrum, Float>(0.0f, 0.0f);
    Float surf_pdf = dr::select(lobe.valid, pdf_tot * prob_surface, 0.0f);
    Mask surf_valid = lobe.valid && (surf_pdf > 0.0f);

    BSDFSample3f bs = dr::zeros<BSDFSample3f>();
    bs.wo = dr::select(pass_through, -si.wi, wo);
    bs.pdf =
        dr::detach(dr::select(pass_through, 1.0f - prob_surface, surf_pdf));
    bs.eta = lobe.eta;
    bs.sampled_type =
        dr::select(pass_through, UInt32(+BSDFFlags::Null), lobe.sampled_type);
    bs.sampled_component =
        cutout ? dr::select(pass_through,
                            UInt32(static_cast<uint32_t>(null_component_)),
                            UInt32(0))
               : UInt32(0);

    Float pass_weight(1.0f);
    if constexpr (dr::is_diff_v<Float>) {
      if (cutout && dr::grad_enabled(s.opacity)) {
        pass_weight = dr::replace_grad(
            pass_weight, (1.0f - s.opacity) /
                             dr::select(pass_through,
                                        dr::detach(1.0f - prob_surface), 1.0f));
      }
    }
    UnpolarizedSpectrum surf_weight =
        f_tot / dr::select(surf_valid, dr::detach(surf_pdf), 1.0f);
    return {bs, dr::select(pass_through, Spectrum(pass_weight),
                           depolarizer<Spectrum>(surf_weight) & surf_valid)};
  }

  // Samples a direction from leaf `k` (with `wo` in `si.sh_frame` coordinates).
  detail::LobeSample<Float> SampleLeaf(size_t k, const Float& sample1,
                                       const Point2f& sample2,
                                       const State& s) const {
    const Leaf& leaf = leaves_[k];
    const Node& n = Prog().nodes[leaf.node];
    const Vector3f& wi_l = s.wi_local[leaf.frame];
    detail::LobeSample<Float> ls;
    switch (n.op) {
      case Op::ClosureDielectric:
      case Op::ClosureConductor:
      case Op::ClosureGenSchlick:
        ls = detail::MicrofacetSample(s.microfacet[leaf.mf_idx], wi_l, sample1,
                                      sample2);
        break;
      case Op::ClosureChiangHair:
        ls = detail::ChiangHairSample(s.hair[leaf.hair_idx], wi_l, sample1,
                                      sample2);
        break;
      case Op::ClosureSheen:
        ls.sampled_type = UInt32(LeafType(n));
        std::tie(ls.wo, ls.valid) = detail::SheenSample(
            wi_l, ReadVal(Prog().Args(n)[DiffuseArg::kRoughness], s).x(),
            n.imm == kSheenZeltner, sample2);
        break;
      default:
        ls.sampled_type = UInt32(LeafType(n));
        std::tie(ls.wo, ls.valid) = detail::CosineHemisphereSample(
            wi_l, /*same_side=*/n.op != Op::ClosureTranslucent, sample2);
        break;
    }
    const FrameKey& fkey = unique_frames_[leaf.frame];
    if (!IsIdentityFrame(fkey)) {
      Float cos_o = Frame3f::cos_theta(ls.wo);
      ls.wo = s.frames[leaf.frame].to_world(ls.wo);
      if (fkey.normal != kInvalidNode) {
        ls.valid = ls.valid && (dr::dot(s.n_geom, ls.wo) * cos_o > 0.0f);
      }
    }
    return ls;
  }

  std::pair<UnpolarizedSpectrum, Float> EvalAndPdfLeaf(const BSDFContext& ctx,
                                                       size_t k,
                                                       const Vector3f& wo,
                                                       const State& s) const {
    const Leaf& leaf = leaves_[k];
    const Node& n = Prog().nodes[leaf.node];
    auto args = Prog().Args(n);
    const FrameKey& fkey = unique_frames_[leaf.frame];
    const Vector3f& wi_l = s.wi_local[leaf.frame];
    Vector3f wo_l =
        IsIdentityFrame(fkey) ? wo : s.frames[leaf.frame].to_local(wo);
    Mask same_side(true);
    if (fkey.normal != kInvalidNode) {
      same_side = dr::dot(s.n_geom, wo) * Frame3f::cos_theta(wo_l) > 0.0f;
      if (dr::none_or<false>(same_side)) return {0.0f, 0.0f};
    }
    UnpolarizedSpectrum f(0.0f);
    Float pdf(0.0f);
    switch (n.op) {
      case Op::ClosureDielectric:
      case Op::ClosureConductor:
      case Op::ClosureGenSchlick:
        std::tie(f, pdf) = detail::MicrofacetEvalPdf(s.microfacet[leaf.mf_idx],
                                                     wi_l, wo_l, ctx.mode);
        break;
      case Op::ClosureChiangHair:
        std::tie(f, pdf) =
            detail::ChiangHairEvalPdf(s.hair[leaf.hair_idx], wi_l, wo_l);
        break;
      case Op::ClosureTranslucent:
        std::tie(f, pdf) = detail::TranslucentEvalPdf(
            wi_l, wo_l, ReadSpec(args[DiffuseArg::kColor], s));
        break;
      case Op::ClosureSheen:
        std::tie(f, pdf) = detail::SheenEvalPdf(
            wi_l, wo_l, ReadSpec(args[DiffuseArg::kColor], s),
            ReadVal(args[DiffuseArg::kRoughness], s).x(),
            n.imm == kSheenZeltner);
        break;
      case Op::ClosureBurley:
        std::tie(f, pdf) = detail::BurleyDiffuseEvalPdf(
            wi_l, wo_l, ReadSpec(args[DiffuseArg::kColor], s),
            ReadVal(args[DiffuseArg::kRoughness], s).x());
        break;
      default:
        std::tie(f, pdf) = detail::OrenNayarEvalPdf(
            wi_l, wo_l, ReadSpec(args[DiffuseArg::kColor], s),
            ReadVal(args[DiffuseArg::kRoughness], s).x(), n.imm != 0);
        break;
    }
    if (fkey.normal != kInvalidNode) {
      return {dr::select(same_side, f, 0.0f), dr::select(same_side, pdf, 0.0f)};
    }
    return {f, pdf};
  }

  std::pair<UnpolarizedSpectrum, Float> EvalAndPdfLeaves(
      const BSDFContext& ctx, const State& s, const Vector3f& wo) const {
    UnpolarizedSpectrum f(0.0f);
    Float pdf(0.0f);
    for (size_t k = 0; k < leaves_.size(); ++k) {
      if (!LeafEnabled(ctx, Prog().nodes[leaves_[k].node])) continue;
      auto [f_k, pdf_k] = EvalAndPdfLeaf(ctx, k, wo, s);
      f = dr::fmadd(s.leaf_weight[k], f_k, f);
      pdf = dr::fmadd(s.leaf_prob[k], pdf_k, pdf);
    }
    return {f, pdf};
  }

  using LutFloat32 = dr::float32_array_t<dr::detached_t<Float>>;
  Evaluator<Float, Spectrum> eval_;
  std::shared_ptr<LutFloat32> dielectric_lut_;
  bool has_layers_ = false;
  int num_microfacet_ = 0;
  int num_hair_ = 0;
  uint32_t surface_types_ = 0u;
  int null_component_ = -1;
  // Leaf closures paired with their deduplicated frame and param indices.
  std::vector<Leaf> leaves_;
  // Deduplicated shading frame descriptors.
  std::vector<FrameKey> unique_frames_;
};

}  // namespace

void RegisterMaterialXBsdf() {
  static const bool registered = [] {
    auto register_fn = [](auto... args) {
      PluginManager::instance()->register_plugin(args..., nullptr, nullptr);
    };
    MI_REGISTER_PLUGIN(register_fn, "materialx_bsdf", MtlxBsdf)
    return true;
  }();
  (void)registered;
}

}  // namespace mitsuba::mtlx
