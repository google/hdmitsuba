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

// Pure local-space MaterialX BSDF optics and lobe physics. Include only from
// `bsdf.cc`.

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include <mitsuba/core/frame.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/core/warp.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/fresnel.h>
#include <mitsuba/render/microfacet.h>

#include "hdmitsuba/materialx/dielectric_lut.h"
#include "hdmitsuba/materialx/math.h"

namespace mitsuba::mtlx::detail {

template <typename Float>
Float Pow5(const Float& x) {
  return dr::square(dr::square(x)) * x;
}

template <typename Spectrum, typename UnpolSpec>
auto SelectionWeight(const UnpolSpec& c) {
  if constexpr (is_rgb_v<Spectrum>) {
    return luminance(c);
  } else {
    return dr::mean(c);
  }
}

// Stretched-hemisphere cosine `cos_h = mu / sqrt(mu^2 + alpha^2 * (1 - mu^2))`.
template <typename Float>
Float GgxStretchedCos(const Float& mu, const Float& alpha) {
  Float m2 = dr::square(mu);
  return mu * dr::safe_rsqrt(dr::fmadd(dr::square(alpha), 1.0f - m2, m2));
}

// Pole-free rational fit to height-correlated Smith GGX multi-scattering factor
// `K = (1 - Ess) / Ess` in `(cos_h, alpha)`. Vanishes identically at
// `alpha = 0` (`Ess = 1`), keeping worst-case furnace error <= 1.2% on [0,1]^2.
template <typename Float>
Float GgxEnergyCompFactor(const Float& a, const Float& ch, const Float& om) {
  Float t0 = om * dr::horner(om, 1.551740f, 7.074814f, -3.671078f) /
             dr::horner(om, 1.0f, 11.156741f, 16.364502f);
  Float num1 =
      0.735592f * om + a * (dr::horner(ch, 2.185516f, -3.279385f, 5.596207f) +
                            a * dr::fmadd(2.367598f, ch, 3.384262f));
  Float t1 = a * num1 / (1.0f + 2.805622f * ch + 0.739688f * a);
  return dr::maximum(ch * (t0 + t1), 0.0f);
}

template <typename Float>
Float GgxEnergyCompFactor(const Float& n_dot_v, const Float& alpha) {
  Float m = dr::clip(n_dot_v, 0.0f, 1.0f), a = dr::clip(alpha, 0.0f, 1.0f);
  Float ch = GgxStretchedCos(m, a), om = 1.0f - ch;
  return GgxEnergyCompFactor(a, ch, om);
}

// Energy-compensated GGX directional albedo from `(F0, F(n_dot_v), F90)`.
// Splits single-scattering albedo as `Ess(F0, F90) = F0 * A + F90 * B` with
// `A + B = 1 / (1 + k)`, matching `(1 - (1 - mu)^5, (1 - mu)^5)` at
// `alpha = 0`.
template <typename Float, typename Spectrum>
Spectrum GgxReflAlbedo(const Float& n_dot_v, const Float& alpha,
                       const Spectrum& f0, const Spectrum& f_nv,
                       const Spectrum& f90) {
  Float m = dr::clip(n_dot_v, 0.0f, 1.0f), al = dr::clip(alpha, 0.0f, 1.0f);
  Float ch = GgxStretchedCos(m, al), om = 1.0f - ch, f5 = Pow5(1.0f - m);
  Float k = GgxEnergyCompFactor(al, ch, om);
  Float d = dr::maximum(
      al * (4.638592f + 8.074068f * al + 20.465916f * om - 11.350670f * m) +
          om * dr::fmadd(-0.147684f, om, 0.440158f),
      0.0f);
  Float corr = (al * (0.333570f + 0.594580f * al - 1.328653f * om -
                      0.882842f * m + 0.119223f * f5) +
                0.436355f * om) /
               (1.0f + 5.555219f * al + 1.749208f * m + 1.018869f * om);
  Float ess = dr::rcp(1.0f + k);
  Float b = ess * dr::clip(f5 / (1.0f + d) + corr, 0.0f, 1.0f);
  Float a = ess - b;
  // Decay the Schlick-vs-exact Fresnel residual smoothly with roughness so
  // smooth coats (`alpha -> 0`) match exact Fresnel `f_nv` identically.
  Spectrum f_schlick = dr::lerp(f0, f90, f5);
  Spectrum e_ss = dr::clip(
      dr::fmadd(f0, a, f90 * b) + (f_nv - f_schlick) * dr::square(1.0f - al),
      0.0f, ess);
  return dr::minimum(dr::fmadd(f_nv, k, 1.0f) * e_ss, 1.0f);
}

// Hoffman-Schlick generalized Fresnel (MaterialX `mx_fresnel_hoffman_schlick`).
template <typename Float, typename Spectrum>
Spectrum FresnelHoffmanSchlick(const Float& cos_theta, const Spectrum& f0,
                               const Spectrum& f82, const Spectrum& f90,
                               const Float& exponent) {
  using Scalar = dr::scalar_t<Float>;
  // `1 / ((1/7) * (6/7)^6) = 7^7 / 6^6`
  constexpr Scalar kFactor = Scalar(823543.0 / 46656.0);
  Float x = dr::clip(cos_theta, 0.0f, 1.0f);
  Float exp_c = dr::maximum(exponent, 0.0f);
  Float omx = 1.0f - x;
  auto pos = omx > 0.0f;
  Float t = dr::select(pos, dr::pow(dr::select(pos, omx, 1.0f), exp_c),
                       dr::select(exp_c > 0.0f, 0.0f, 1.0f));
  Spectrum a = dr::lerp(f0, f90, dr::pow(Float(Scalar(6.0 / 7.0)), exp_c)) *
               (1.0f - f82) * kFactor;
  return dr::clip(
      dr::lerp(f0, f90, t) - a * (x * dr::square(omx * dr::square(omx))), 0.0f,
      1.0f);
}

// Extracts Belcour-Barla `(r_p, r_s, phi_p, phi_s)` from Mitsuba's polarized
// Fresnel reflection amplitudes `(a_s, a_p)` (`<mitsuba/render/fresnel.h>`).
template <typename Val>
std::tuple<Val, Val, Val, Val> PolarizedFresnelRPhi(
    const dr::Complex<Val>& a_s, const dr::Complex<Val>& a_p) {
  return {dr::squared_norm(a_p), dr::squared_norm(a_s),
          MxSafeAtan2(-dr::imag(a_p), dr::real(a_p)),
          MxSafeAtan2(dr::imag(a_s), -dr::real(a_s))};
}

// Belcour & Barla (2017) cosine/sine sensitivity basis in CIE-RGB (or
// monochromatic CIE-Y) for thin-film interference (`mx_eval_sensitivity`),
// decoupled from per-channel phase shifts so `XYZ_TO_RGB` never mixes R/G/B
// phases.
template <typename Float, typename Spectrum>
std::pair<unpolarized_spectrum_t<Spectrum>, unpolarized_spectrum_t<Spectrum>>
EvalSensitivityCs(const Float& opd) {
  using Scalar = dr::scalar_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  constexpr Scalar kNorm = Scalar(1.0 / 1.0685e-7);
  Float phase = dr::TwoPi<Float> * opd, phase2 = dr::square(phase);
  if constexpr (is_rgb_v<Spectrum>) {
    using Color3f = Color<Float, 3>;
    using ScalarColor3 = Color<Scalar, 3>;
    ScalarColor3 kVar(Scalar(4.3278e+09), Scalar(9.3046e+09),
                      Scalar(6.6121e+09));
    ScalarColor3 kAmp = ScalarColor3(Scalar(5.4856e-13), Scalar(4.4201e-13),
                                     Scalar(5.2481e-13)) *
                        dr::sqrt(dr::TwoPi<Scalar> * kVar) * kNorm;
    ScalarColor3 kPos(Scalar(1.6810e+06), Scalar(1.7953e+06),
                      Scalar(2.2084e+06));
    constexpr Scalar kVarX2 = Scalar(4.5282e+09);
    Scalar kAmpX2 =
        Scalar(9.7470e-14) * dr::sqrt(dr::TwoPi<Scalar> * kVarX2) * kNorm;
    constexpr Scalar kPosX2 = Scalar(2.2399e+06);
    dr::Matrix<Scalar, 3> kXyzToRgb(
        Scalar(2.3706743), Scalar(-0.9000405), Scalar(-0.4706338),
        Scalar(-0.5138850), Scalar(1.4253036), Scalar(0.0885814),
        Scalar(0.0052982), Scalar(-0.0146949), Scalar(1.0093968));

    Color3f env = Color3f(kAmp) * dr::exp(Color3f(-kVar) * phase2);
    auto [s_xyz, c_xyz] = dr::sincos(Color3f(kPos) * phase);
    Color3f xyz_c = env * c_xyz, xyz_s = env * s_xyz;
    Float env_x2 = kAmpX2 * dr::exp(-kVarX2 * phase2);
    auto [s_x2, c_x2] = dr::sincos(kPosX2 * phase);
    xyz_c.x() += env_x2 * c_x2;
    xyz_s.x() += env_x2 * s_x2;
    return {kXyzToRgb * xyz_c, kXyzToRgb * xyz_s};
  } else {
    constexpr Scalar kVarY = Scalar(9.3046e+09);
    Scalar kAmpY =
        Scalar(4.4201e-13) * dr::sqrt(dr::TwoPi<Scalar> * kVarY) * kNorm;
    constexpr Scalar kPosY = Scalar(1.7953e+06);
    Float env = kAmpY * dr::exp(-kVarY * phase2);
    auto [sy, cy] = dr::sincos(kPosY * phase);
    return {UnpolSpec(env * cy), UnpolSpec(env * sy)};
  }
}

// Belcour & Barla (2017) Airy thin-film reflectance given air-to-film polarized
// amplitudes `(a12_s, a12_p)`, optical path difference `opd` in nanometers
// (`2 * eta2 * ct2 * thickness_nm`), and substrate polarized
// reflectances/phases.
template <typename Float, typename Spectrum>
unpolarized_spectrum_t<Spectrum> AiryThinfilmReflectance(
    const dr::Complex<Float>& a12_s, const dr::Complex<Float>& a12_p,
    const Float& opd, const unpolarized_spectrum_t<Spectrum>& r23_p,
    const unpolarized_spectrum_t<Spectrum>& r23_s,
    const unpolarized_spectrum_t<Spectrum>& phi23_p,
    const unpolarized_spectrum_t<Spectrum>& phi23_s,
    const wavelength_t<Spectrum>& wavelengths) {
  using Scalar = dr::scalar_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  Float r12_s = dr::squared_norm(a12_s), r12_p = dr::squared_norm(a12_p);
  Float phi21_p =
      dr::select(dr::real(a12_p) < 0.0f, Float(0.0f), Float(dr::Pi<Float>));

  auto eval_both = [&](auto&& eval_pol) {
    return dr::clip(
        0.5f * (eval_pol(r12_p, r23_p, phi21_p, phi23_p) +
                eval_pol(r12_s, r23_s, Float(dr::Pi<Float>), phi23_s)),
        0.0f, 1.0f);
  };

  if constexpr (is_spectral_v<Spectrum>) {
    UnpolSpec phase =
        dr::TwoPi<Float> * opd /
        dr::select(wavelengths > 0.0f, wavelengths, UnpolSpec(550.0f));
    return eval_both([&](const Float& r12, const UnpolSpec& r23,
                         const Float& phi21, const UnpolSpec& phi23) {
      UnpolSpec r123 = dr::safe_sqrt(r12 * r23);
      UnpolSpec s = dr::sin(0.5f * (phase + phi23 + phi21));
      UnpolSpec denom = dr::square(1.0f - r123) + 4.0f * r123 * dr::square(s);
      return 1.0f - MxSafeDiv((1.0f - r12) * (1.0f - r23), denom);
    });
  } else {
    std::pair<UnpolSpec, UnpolSpec> sens[3];
    for (int m = 1; m <= 3; ++m) {
      sens[m - 1] = EvalSensitivityCs<Float, Spectrum>(Scalar(m * 1e-9) * opd);
    }
    return eval_both([&](const Float& r12, const UnpolSpec& r23,
                         const Float& phi21, const UnpolSpec& phi23) {
      UnpolSpec r123 = dr::safe_sqrt(r12 * r23), shift = phi23 + phi21;
      Float t121 = 1.0f - r12;
      UnpolSpec rs = (dr::square(t121) * r23) /
                     dr::maximum(1.0f - r12 * r23, dr::Epsilon<Float>);
      UnpolSpec out = r12 + rs, cm = 2.0f * (rs - t121);
      for (int m = 1; m <= 3; ++m) {
        cm *= r123;
        auto [ss, cs] = dr::sincos(Float(m) * shift);
        out += cm * (sens[m - 1].first * cs - sens[m - 1].second * ss);
      }
      return out;
    });
  }
}

// Height-correlated Smith masking-shadowing ratio `G2 / G1(wi)`.
template <typename Float>
Float GgxG2OverG1(const Float& g1_i, const Float& g1_o) {
  return g1_o /
         dr::maximum(dr::fmadd(g1_o, 1.0f - g1_i, g1_i), dr::Epsilon<Float>);
}

// Clamps conductor `ior` away from zero to avoid `0 / 0` in
// `fresnel_conductor` at normal incidence when `ior == extinction == 0`.
template <typename Float, typename Spectrum>
dr::Complex<Spectrum> SafeConductorEta(const Spectrum& ior,
                                       const Spectrum& extinction) {
  return dr::Complex<Spectrum>(dr::maximum(ior, dr::Epsilon<Float>),
                               extinction);
}

// Reflects `nl` into the geometric hemisphere and keeps it on the geometric
// side of `wi` (Schuessler et al. 2017; reduces to `(-nl.x, -nl.y, nl.z)`
// when `n_geom == (0, 0, 1)`).
template <typename Float>
Vector<Float, 3> ClampShadingNormal(const Vector<Float, 3>& wi,
                                    const Vector<Float, 3>& n_geom,
                                    Vector<Float, 3> nl) {
  Float n_dot_g = dr::dot(n_geom, nl);
  nl = dr::select(n_dot_g < 0.0f, nl - 2.0f * n_dot_g * n_geom, nl);
  n_dot_g = dr::abs(n_dot_g);
  return dr::select(
      dr::mulsign(dr::dot(wi, nl), dr::dot(n_geom, wi)) <= 0.0f,
      dr::select(n_dot_g > 0.0f, 2.0f * n_dot_g * n_geom - nl, n_geom), nl);
}

enum class MicrofacetKind : uint8_t {
  Dielectric,
  Conductor,
  GeneralizedSchlick,
};

template <typename Float>
struct LobeSample {
  Vector<Float, 3> wo = Vector<Float, 3>(0.0f, 0.0f, 1.0f);
  dr::uint32_array_t<Float> sampled_type = 0u;
  Float eta = 1.0f;
  dr::mask_t<Float> valid = false;
};

template <typename Float, typename UnpolSpec>
struct MicrofacetFeatures {
  UnpolSpec refl = UnpolSpec(0.0f);
  UnpolSpec trans = UnpolSpec(0.0f);
  Float spec_w = Float(0.0f);
  Float trans_w = Float(0.0f);
  Float roughness = Float(1.0f);
  Vector<Float, 3> wt_local = Vector<Float, 3>(0.0f);
  bool has_trans = false;
};

// Per-incident-ray Kulla-Conty (2017) multiple-scattering state cached on
// `MicrofacetParams` by `MtlxBsdf::EvaluateState`.
template <typename Float, typename UnpolSpec>
struct DielectricMsState {
  UnpolSpec refl_scale = UnpolSpec(0.0f);
  UnpolSpec trans_scale = UnpolSpec(0.0f);
  Float alpha_eff = Float(0.0f);
  dr::uint32_array_t<Float> eta0 = 0u;
  Float weight_eta = Float(0.0f);
  dr::uint32_array_t<Float> alpha0 = 0u;
  Float weight_alpha = Float(0.0f);
  // Detached branch probabilities matching the enabled `BSDFContext` lobes.
  Float sample_prob = Float(0.0f);
  Float pdf_refl_prob = Float(0.0f);
  Float pdf_trans_prob = Float(0.0f);
  dr::mask_t<Float> entering = true;
  dr::mask_t<Float> active = false;
};

// Typed per-query microfacet lobe parameters for `Dielectric`, `Conductor`, and
// `GeneralizedSchlick` (constructed once per microfacet leaf in
// `MtlxBsdf::EvaluateState`, reusing Mitsuba's `MicrofacetDistribution`).
template <typename Float, typename Spectrum>
struct MicrofacetParams {
  MicrofacetKind kind = MicrofacetKind::Dielectric;
  bool refl_on = false;
  bool trans_on = false;
  bool thin_walled = false;
  bool two_sided = false;
  bool retroreflective = false;
  bool trans_only = false;
  bool refl_only = false;
  Float ior = Float(1.0f);
  MicrofacetDistribution<Float, Color<Float, 3>> distr;

  // Fresnel / tint spectra:
  // - `Dielectric`: `spec0 = refl_tint`, `spec1 = trans_tint` (when
  //   `has_trans_tint` is set)
  // - `Conductor`: `spec0 = ior`, `spec1 = extinction`
  // - `GeneralizedSchlick`: `spec0 = color0`, `spec1 = color82`,
  //   `spec2 = color90`, `exponent`
  unpolarized_spectrum_t<Spectrum> spec0 =
      unpolarized_spectrum_t<Spectrum>(1.0f);
  unpolarized_spectrum_t<Spectrum> spec1 =
      unpolarized_spectrum_t<Spectrum>(0.0f);
  unpolarized_spectrum_t<Spectrum> spec2 =
      unpolarized_spectrum_t<Spectrum>(1.0f);
  Float exponent = Float(5.0f);

  bool has_trans_tint = false;
  bool has_thinfilm = false;
  Float tf_thickness = Float(0.0f);
  Float tf_ior = Float(1.5f);
  wavelength_t<Spectrum> wavelengths = dr::zeros<wavelength_t<Spectrum>>();
  const DielectricLut<dr::float32_array_t<dr::detached_t<Float>>>*
      dielectric_lut = nullptr;
  std::optional<DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>> ms;
};

// Wraps `mitsuba::fresnel`, handling two-sided dielectrics (`thin_walled` or
// reflection-only), multi-bounce slab reflectance `2F / (1 + F)` for
// thin-walled transmissive `Dielectric(RT)`, and clamping `F` to exact `1`
// under TIR (`cos_theta_t == 0`), where `dr::rcp` can round `F` just below `1`.
// Returns `{0, 0, 1, 1}` when exact IOR Fresnel is not needed.
template <typename Float, typename Spectrum>
std::tuple<Float, Float, Float, Float> ExactFresnel(
    const MicrofacetParams<Float, Spectrum>& m, const Float& cos_theta_i) {
  bool need_ior =
      (m.kind == MicrofacetKind::Dielectric &&
       (!m.thin_walled || !m.trans_only)) ||
      (m.kind == MicrofacetKind::GeneralizedSchlick && !m.two_sided);
  if (!need_ior) return {Float(0.0f), Float(0.0f), Float(1.0f), Float(1.0f)};
  auto [f, cos_theta_t, eta_it, eta_ti] =
      fresnel(m.two_sided ? dr::abs(cos_theta_i) : cos_theta_i, m.ior);
  f = dr::select((cos_theta_t == 0.0f) && (eta_it < 1.0f), Float(1.0f), f);
  if (m.kind == MicrofacetKind::Dielectric && m.thin_walled && !m.refl_only &&
      !m.trans_only) {
    f *= 2.0f / (1.0f + f);
  }
  return {f, cos_theta_t, eta_it, eta_ti};
}

// Maps a (possibly anisotropic) GGX lobe and incident direction `wi_l` to an
// equivalent isotropic `(cos_theta_eff, alpha_eff)` pair preserving Smith's
// masking factor `Lambda(wi_l)` with RMS slope roughness
// `alpha_rms = sqrt(0.5 * (alpha_x^2 + alpha_y^2))`.
template <typename Float, typename Spectrum>
std::pair<Float, Float> MicrofacetIsoParams(
    const MicrofacetParams<Float, Spectrum>& m, const Vector<Float, 3>& wi_l) {
  Float ndv = dr::abs(Frame<Float>::cos_theta(wi_l));
  if (m.distr.is_isotropic()) return {ndv, m.distr.alpha()};
  Float au = m.distr.alpha_u(), av = m.distr.alpha_v();
  Float a_rms2 = 0.5f * (dr::square(au) + dr::square(av));
  Float a_rms = dr::sqrt(a_rms2);
  Float xy_a2 = dr::square(au * wi_l.x()) + dr::square(av * wi_l.y());
  Float ndv_eff =
      a_rms * ndv * dr::safe_rsqrt(dr::fmadd(a_rms2, dr::square(ndv), xy_a2));
  return {ndv_eff, a_rms};
}

template <typename Float, typename Spectrum>
unpolarized_spectrum_t<Spectrum> MicrofacetThinfilmFresnel(
    const MicrofacetParams<Float, Spectrum>& m,
    const unpolarized_spectrum_t<Spectrum>& f_base, const Float& cos_theta) {
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  if (!m.has_thinfilm) return f_base;
  Float eta2 = dr::maximum(m.tf_ior, 1.0f);
  auto [a12_s, a12_p, cos_t2, _e1, _e2] =
      fresnel_polarized(dr::clip(cos_theta, 0.0f, 1.0f), eta2);
  Float ct2 = dr::abs(cos_t2);
  UnpolSpec r23_p, r23_s, phi23_p, phi23_s;
  if (m.kind == MicrofacetKind::GeneralizedSchlick) {
    r23_p = r23_s =
        FresnelHoffmanSchlick(ct2, m.spec0, m.spec1, m.spec2, m.exponent);
    phi23_p = phi23_s =
        dr::select(m.spec0 < dr::square((eta2 - 1.0f) / (eta2 + 1.0f)),
                   UnpolSpec(dr::Pi<Float>), UnpolSpec(0.0f));
  } else if (m.kind == MicrofacetKind::Dielectric) {
    auto [a23_s, a23_p, _c, _e3, _e4] = fresnel_polarized(ct2, m.ior / eta2);
    std::tie(r23_p, r23_s, phi23_p, phi23_s) =
        PolarizedFresnelRPhi(a23_s, a23_p);
  } else {
    auto [a23_s, a23_p, _c, _e3, _e4] = fresnel_polarized(
        UnpolSpec(ct2),
        SafeConductorEta<Float>(m.spec0 / eta2, m.spec1 / eta2));
    std::tie(r23_p, r23_s, phi23_p, phi23_s) =
        PolarizedFresnelRPhi(a23_s, a23_p);
  }
  return dr::select(m.tf_thickness > 0.0f,
                    AiryThinfilmReflectance<Float, Spectrum>(
                        a12_s, a12_p, 2.0f * eta2 * ct2 * m.tf_thickness, r23_p,
                        r23_s, phi23_p, phi23_s, m.wavelengths),
                    f_base);
}

template <typename Float, typename Spectrum>
unpolarized_spectrum_t<Spectrum> MicrofacetFresnel(
    const MicrofacetParams<Float, Spectrum>& m, const Float& cos_im,
    const Float& f_d, const Float& cos_theta_t) {
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  if (m.kind == MicrofacetKind::Dielectric && !m.has_thinfilm) {
    return UnpolSpec(f_d);
  }
  Float cos_tf = m.two_sided
                     ? dr::abs(cos_im)
                     : dr::select(cos_im < 0.0f, dr::abs(cos_theta_t), cos_im);
  UnpolSpec f_base =
      m.kind == MicrofacetKind::Dielectric ? UnpolSpec(f_d)
      : m.kind == MicrofacetKind::Conductor
          ? fresnel_conductor(
                UnpolSpec(dr::maximum(cos_tf, dr::Epsilon<Float>)),
                SafeConductorEta<Float>(m.spec0, m.spec1))
          : FresnelHoffmanSchlick(cos_tf, m.spec0, m.spec1, m.spec2,
                                  m.exponent);
  UnpolSpec f_tf = MicrofacetThinfilmFresnel(m, f_base, cos_tf);
  return m.two_sided ? f_tf
                     : dr::select((cos_im < 0.0f) && (cos_theta_t == 0.0f),
                                  UnpolSpec(1.0f), f_tf);
}

template <typename Float, typename Spectrum>
Float MicrofacetReflProb(const MicrofacetParams<Float, Spectrum>& m,
                         const Float& f_d,
                         const unpolarized_spectrum_t<Spectrum>& f_c) {
  if (m.has_trans_tint) {
    Float wr = SelectionWeight<Spectrum>(m.spec0 * f_c);
    Float wt = SelectionWeight<Spectrum>(m.spec1 * (1.0f - f_c));
    Float sum = wr + wt;
    return dr::select(sum > 0.0f, wr / dr::select(sum > 0.0f, sum, 1.0f), f_d);
  }
  return (m.kind == MicrofacetKind::Dielectric && !m.has_thinfilm)
             ? f_d
             : SelectionWeight<Spectrum>(f_c);
}

template <typename Float, typename Spectrum>
unpolarized_spectrum_t<Spectrum> MicrofacetReflAlbedo(
    const MicrofacetParams<Float, Spectrum>& m, const Vector<Float, 3>& wi_l) {
  using Mask = dr::mask_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  Float cos_i = Frame<Float>::cos_theta(wi_l);
  Float ndv = dr::abs(cos_i);
  auto [ndv_eff, ae] = MicrofacetIsoParams(m, wi_l);
  Mask tf_active = m.has_thinfilm
                       ? ((m.tf_thickness > 0.0f) && (m.tf_ior > 1.0f))
                       : Mask(false);
  UnpolSpec f_nv, f0, f90(1.0f);
  Mask index_matched(false);
  if (m.kind == MicrofacetKind::Conductor) {
    f_nv = MicrofacetFresnel(m, ndv, Float(0.0f), Float(0.0f));
    f0 = MicrofacetFresnel(m, Float(1.0f), Float(0.0f), Float(0.0f));
  } else if (m.kind == MicrofacetKind::GeneralizedSchlick) {
    f_nv = MicrofacetFresnel(m, ndv, Float(0.0f), Float(0.0f));
    f0 = MicrofacetThinfilmFresnel(m, m.spec0, Float(1.0f));
    f90 = m.has_thinfilm ? dr::select(tf_active, UnpolSpec(1.0f), m.spec2)
                         : m.spec2;
  } else {
    auto [f_d, cos_t, eta_it, eta_ti] = ExactFresnel(m, cos_i);
    f_nv = MicrofacetFresnel(m, cos_i, f_d, cos_t);
    f0 = dr::select(eta_it < 1.0f, f_nv,
                    MicrofacetThinfilmFresnel(
                        m, UnpolSpec(std::get<0>(ExactFresnel(m, Float(1.0f)))),
                        Float(1.0f)));
    index_matched = m.ior == 1.0f;
    if (m.has_thinfilm) index_matched = index_matched && !tf_active;
  }
  UnpolSpec res = GgxReflAlbedo(ndv_eff, ae, f0, f_nv, f90);
  if (m.has_thinfilm) {
    res = dr::select(tf_active, dr::lerp(f_nv, res, dr::sqrt(ae)), res);
  }
  return m.kind == MicrofacetKind::Dielectric
             ? dr::select(index_matched, 0.0f, res)
             : res;
}

// Lookup helpers for the packed unorm16 Kulla-Conty dielectric LUT
// (`dielectric_lut.h`). Corner fetches are detached while interpolation weights
// remain attached in `Float` for smooth AD gradients in `ior` and `roughness`.
template <typename Float, typename Spectrum>
Float DielectricLutFetch(const MicrofacetParams<Float, Spectrum>& m,
                         const dr::uint32_array_t<Float>& index,
                         const dr::mask_t<Float>& active) {
  if constexpr (dr::is_jit_v<Float>) {
    using Float32 = dr::float32_array_t<dr::detached_t<Float>>;
    return Float(dr::gather<Float32>(m.dielectric_lut->data,
                                     dr::detach<false>(index),
                                     dr::detach<false>(active)));
  } else {
    (void)m;
    constexpr float kInvMax = 1.0f / 65535.0f;
    return active
               ? Float(static_cast<float>(kDielectricLutData[index]) * kInvMax)
               : Float(0.0f);
  }
}

template <typename Float>
std::pair<dr::uint32_array_t<Float>, Float> LutCoord(const Float& unit_coord,
                                                     int size) {
  using UInt32 = dr::uint32_array_t<Float>;
  Float scaled =
      dr::clip(unit_coord, 0.0f, 1.0f) * static_cast<float>(size - 1);
  UInt32 base =
      dr::minimum(UInt32(dr::detach(scaled)), static_cast<uint32_t>(size - 2));
  return {base, scaled - Float(base)};
}

template <typename Fetch, typename UInt32, typename Float>
Float BilinearInterp(Fetch&& fetch, const UInt32& base, uint32_t stride_x,
                     uint32_t stride_y, const Float& weight_x,
                     const Float& weight_y) {
  Float row0 = dr::lerp(fetch(base), fetch(base + stride_y), weight_y);
  Float row1 = dr::lerp(fetch(base + stride_x),
                        fetch(base + stride_x + stride_y), weight_y);
  return dr::lerp(row0, row1, weight_x);
}

// Skip at or below `optimizer.cc`'s `kMinRoughness = 1e-3` smooth-glass clamp
// (with ULP margin for anisotropic RMS) so smooth glass incurs zero LUT cost
// and avoids stray samples from interpolating against `ia = 1`.
inline constexpr float kDielectricMsMinAlpha = 1.5e-3f;

inline bool UseSolidDielectricMs(MicrofacetKind kind, bool thin_walled,
                                 bool refl_only, bool trans_only,
                                 bool has_thinfilm) {
  return kind == MicrofacetKind::Dielectric && !thin_walled && !refl_only &&
         !trans_only && !has_thinfilm;
}

inline bool UseDielectricMs(MicrofacetKind kind, bool thin_walled,
                            bool refl_only, bool trans_only,
                            bool has_thinfilm) {
  return UseSolidDielectricMs(kind, thin_walled, refl_only, trans_only,
                              has_thinfilm) ||
         (kind != MicrofacetKind::Conductor && thin_walled && !refl_only);
}

template <typename Float, typename Spectrum>
bool UseSolidDielectricMs(const MicrofacetParams<Float, Spectrum>& m) {
  return UseSolidDielectricMs(m.kind, m.thin_walled, m.refl_only, m.trans_only,
                              m.has_thinfilm);
}

template <typename Float, typename Spectrum>
Float EvalDielectricMsMissing(
    const MicrofacetParams<Float, Spectrum>& m,
    const DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>& state,
    const Float& mu, const dr::mask_t<Float>& sparse_side,
    const dr::mask_t<Float>& active) {
  using UInt32 = dr::uint32_array_t<Float>;
  constexpr uint32_t kStrideAlpha = kDielectricLutMu;
  constexpr uint32_t kStrideEta = kDielectricLutAlpha * kDielectricLutMu;
  Float stretched = GgxStretchedCos(mu, state.alpha_eff);
  bool solid = UseSolidDielectricMs(m);
  Float u_mu = solid
                   ? dr::select(sparse_side, stretched, 0.5f * (stretched + mu))
                   : stretched;
  auto [mu0, weight_mu] = LutCoord(u_mu, kDielectricLutMu);
  auto fetch_mu = [&](const UInt32& offset) {
    return dr::lerp(DielectricLutFetch<Float>(m, offset, active),
                    DielectricLutFetch<Float>(m, offset + 1u, active),
                    weight_mu);
  };
  Float albedo;
  if (solid) {
    UInt32 table_offset =
        dr::select(sparse_side, UInt32(kEOutOff), UInt32(kEInOff));
    UInt32 base = table_offset + state.eta0 * kStrideEta +
                  state.alpha0 * kStrideAlpha + mu0;
    albedo = BilinearInterp(fetch_mu, base, kStrideEta, kStrideAlpha,
                            state.weight_eta, state.weight_alpha);
  } else {
    constexpr uint32_t kMirrorOffset =
        kEOutOff + (kDielectricLutEta - 1) * kStrideEta;
    UInt32 base = kMirrorOffset + state.alpha0 * kStrideAlpha + mu0;
    albedo = dr::lerp(fetch_mu(base), fetch_mu(base + kStrideAlpha),
                      state.weight_alpha);
  }
  return dr::clip(1.0f - albedo, 0.0f, 1.0f);
}

template <typename Float, typename Spectrum>
DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>
EvalDielectricMsState(const MicrofacetParams<Float, Spectrum>& m,
                      const Vector<Float, 3>& wi_l,
                      const dr::mask_t<Float>& active) {
  using Mask = dr::mask_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  constexpr float kMinMissingAvg = 1e-6f;

  DielectricMsState<Float, UnpolSpec> state;
  auto [mu_eff, alpha_eff] = MicrofacetIsoParams(m, wi_l);
  Float alpha_clamped = dr::clip(alpha_eff, 0.0f, 1.0f);
  Mask alpha_ok = active && (alpha_clamped > kDielectricMsMinAlpha);
  if (dr::none_or<false>(alpha_ok)) return state;

  state.alpha_eff = alpha_clamped;
  std::tie(state.alpha0, state.weight_alpha) = LutCoord(
      (2.0f * alpha_clamped) / (1.0f + alpha_clamped), kDielectricLutAlpha);
  Float mu_clamped = dr::clip(mu_eff, 0.0f, 1.0f);

  Float missing_i;
  UnpolSpec refl_weight, trans_weight;
  Float refl_denom, trans_denom;
  Mask has_refl, has_trans;

  if (UseSolidDielectricMs(m)) {
    Float cos_i = Frame<Float>::cos_theta(wi_l);
    Mask ior_ge_one = m.ior >= 1.0f;
    Mask entering = dr::select(cos_i > 0.0f, ior_ge_one, m.ior <= 1.0f);
    Float ior_ratio = dr::select(ior_ge_one, m.ior, dr::rcp(m.ior));
    Float ior_ratio_sq = dr::square(ior_ratio);
    state.entering = entering;
    Mask greater_than_one = ior_ratio > 1.0f;
    Float safe_ratio = dr::select(greater_than_one, ior_ratio, 2.0f);
    Float u_eta =
        dr::select(greater_than_one,
                   dr::sqrt((safe_ratio - 1.0f) / (safe_ratio + 1.0f)), 0.0f);
    std::tie(state.eta0, state.weight_eta) = LutCoord(u_eta, kDielectricLutEta);

    missing_i =
        EvalDielectricMsMissing(m, state, mu_clamped, entering, alpha_ok);

    constexpr uint32_t kStrideEta = kDielectricLutAlpha;
    UInt32 avg_base = state.eta0 * kStrideEta + state.alpha0;
    auto fetch = [&](const UInt32& index) {
      return DielectricLutFetch<Float>(m, index, alpha_ok);
    };
    auto interp_avg = [&](uint32_t table_offset) {
      return BilinearInterp(fetch, avg_base + table_offset, kStrideEta, 1u,
                            state.weight_eta, state.weight_alpha);
    };
    Float missing_out = dr::maximum(1.0f - interp_avg(kEAvgOutOff), 0.0f);
    Float missing_in = dr::maximum(1.0f - interp_avg(kEAvgInOff), 0.0f);
    Float t_lut = interp_avg(kTMsOff);

    Mask both_pos =
        (missing_out > kMinMissingAvg) && (missing_in > kMinMissingAvg);
    Float safe_out = dr::maximum(missing_out, kMinMissingAvg);
    Float safe_in = dr::maximum(missing_in, kMinMissingAvg);
    Float t_out = dr::select(
        both_pos, dr::minimum(t_lut, ior_ratio_sq * missing_in / safe_out),
        0.0f);
    Float t_in = dr::select(
        both_pos, t_out * missing_out / (ior_ratio_sq * safe_in), 0.0f);
    Float trans_frac = dr::select(entering, t_out, t_in);
    Float refl_frac = 1.0f - trans_frac;

    Float missing_same = dr::select(entering, missing_out, missing_in);
    state.active = alpha_ok && (missing_same > kMinMissingAvg);
    has_refl = state.active && (refl_frac > 0.0f);
    has_trans = state.active && (trans_frac > 0.0f);
    refl_weight = UnpolSpec(refl_frac);
    trans_weight = UnpolSpec(trans_frac);
    refl_denom = dr::select(entering, safe_out, safe_in);
    trans_denom = dr::select(entering, safe_in, safe_out);
  } else {
    // Thin-walled transmissive dielectric or generalized Schlick: height-
    // correlated G2 on both reflection and transmission matches the `u_eta = 1`
    // mirror slice of the outer GGX LUT.
    missing_i =
        EvalDielectricMsMissing(m, state, mu_clamped, Mask(true), alpha_ok);
    constexpr uint32_t kMirrorAvgOffset =
        kEAvgOutOff + (kDielectricLutEta - 1) * kDielectricLutAlpha;
    UInt32 avg_base = kMirrorAvgOffset + state.alpha0;
    Float e_avg =
        dr::lerp(DielectricLutFetch<Float>(m, avg_base, alpha_ok),
                 DielectricLutFetch<Float>(m, avg_base + 1u, alpha_ok),
                 state.weight_alpha);
    Float missing_avg = dr::maximum(1.0f - e_avg, 0.0f);
    state.active = alpha_ok && (missing_avg > kMinMissingAvg);
    refl_denom = dr::maximum(missing_avg, kMinMissingAvg);
    trans_denom = refl_denom;
    if (m.trans_only) {
      refl_weight = UnpolSpec(0.0f);
      trans_weight = UnpolSpec(1.0f);
    } else if (m.kind == MicrofacetKind::Dielectric) {
      // Angle-independent hemisphere-average Fresnel (Kulla & Conty 2017) with
      // thin-walled multi-bounce slab factor `2F / (1 + F)` for reciprocity.
      Mask ge_one = m.ior >= 1.0f;
      Float ior_ratio = dr::select(ge_one, m.ior, dr::rcp(m.ior));
      Float f_ext = (ior_ratio - 1.0f) / (4.08567f + 1.00071f * ior_ratio);
      Float f_single = dr::select(
          ge_one, f_ext, 1.0f - (1.0f - f_ext) / dr::square(ior_ratio));
      Float f_slab =
          dr::clip((2.0f * f_single) / (1.0f + f_single), 0.0f, 1.0f);
      refl_weight = UnpolSpec(f_slab);
      trans_weight = UnpolSpec(1.0f - f_slab);
    } else {
      // Exact cosine-weighted hemisphere average of Schlick Fresnel.
      Float exp_c = dr::maximum(m.exponent, 0.0f);
      UnpolSpec f_avg = dr::clip(
          dr::lerp(m.spec0, m.spec2, 2.0f / ((exp_c + 1.0f) * (exp_c + 2.0f))),
          0.0f, 1.0f);
      refl_weight = f_avg;
      trans_weight = 1.0f - f_avg;
    }
    has_refl = state.active && !m.trans_only;
    has_trans = state.active;
  }

  UnpolSpec refl_colored = m.kind == MicrofacetKind::Dielectric
                               ? m.spec0 * refl_weight
                               : refl_weight;
  UnpolSpec trans_colored =
      m.kind == MicrofacetKind::Dielectric
          ? (m.has_trans_tint ? m.spec1 : m.spec0) * trans_weight
          : trans_weight;
  Float missing_over_pi = missing_i * dr::InvPi<Float>;
  state.refl_scale = dr::select(
      has_refl, refl_colored * (missing_over_pi / refl_denom), UnpolSpec(0.0f));
  state.trans_scale =
      dr::select(has_trans, trans_colored * (missing_over_pi / trans_denom),
                 UnpolSpec(0.0f));

  Float weight_r =
      dr::select(has_refl, SelectionWeight<Spectrum>(refl_colored), 0.0f);
  Float weight_t =
      dr::select(has_trans, SelectionWeight<Spectrum>(trans_colored), 0.0f);
  Float weight_sum = weight_r + weight_t;
  Float raw_refl_prob = dr::detach(MxSafeDiv(weight_r, weight_sum));
  Float raw_trans_prob = dr::detach(MxSafeDiv(weight_t, weight_sum));
  Float raw_ms_prob =
      dr::detach(dr::select(weight_sum > 0.0f, missing_i, 0.0f));
  state.pdf_refl_prob = m.refl_on ? raw_ms_prob * raw_refl_prob : Float(0.0f);
  state.pdf_trans_prob =
      m.trans_on ? raw_ms_prob * raw_trans_prob : Float(0.0f);
  state.sample_prob =
      (m.refl_on && m.trans_on)
          ? raw_ms_prob
          : (m.refl_on ? state.pdf_refl_prob : state.pdf_trans_prob);
  return state;
}

template <typename Float, typename Spectrum>
Float EvalDielectricMsCdfKnot(
    const MicrofacetParams<Float, Spectrum>& m,
    const DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>& state,
    const dr::mask_t<Float>& exit_sparse, const dr::uint32_array_t<Float>& knot,
    const dr::mask_t<Float>& active) {
  using UInt32 = dr::uint32_array_t<Float>;
  constexpr uint32_t kStrideAlpha = kDielectricCdfKnots;
  constexpr uint32_t kStrideEta = kDielectricLutAlpha * kDielectricCdfKnots;
  constexpr uint32_t kMaxBin = static_cast<uint32_t>(kDielectricCdfBins);
  dr::mask_t<Float> is_interior = active && (knot > 0u) && (knot < kMaxBin);
  UInt32 clamped_idx =
      dr::clip(knot, 1u, static_cast<uint32_t>(kDielectricCdfKnots)) - 1u;
  Float weight_alpha = dr::detach(state.weight_alpha);
  auto fetch = [&](const UInt32& index) {
    return DielectricLutFetch<Float>(m, index, is_interior);
  };
  Float interior;
  if (UseSolidDielectricMs(m)) {
    UInt32 table_offset =
        dr::select(exit_sparse, UInt32(kCdfOutOff), UInt32(kCdfInOff));
    UInt32 base = table_offset + state.eta0 * kStrideEta +
                  state.alpha0 * kStrideAlpha + clamped_idx;
    interior = BilinearInterp(fetch, base, kStrideEta, kStrideAlpha,
                              dr::detach(state.weight_eta), weight_alpha);
  } else {
    constexpr uint32_t kMirrorCdfOffset =
        kCdfOutOff + (kDielectricLutEta - 1) * kStrideEta;
    UInt32 base = kMirrorCdfOffset + state.alpha0 * kStrideAlpha + clamped_idx;
    interior = dr::lerp(fetch(base), fetch(base + kStrideAlpha), weight_alpha);
  }
  return dr::select(knot == 0u, 0.0f,
                    dr::select(knot >= kMaxBin, 1.0f, interior));
}

template <typename Float, typename Spectrum>
Vector<Float, 3> SampleDielectricMsDir(
    const MicrofacetParams<Float, Spectrum>& m,
    const DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>& state,
    const dr::mask_t<Float>& ms_refl, const Float& cos_i,
    const Point<Float, 2>& u2, const dr::mask_t<Float>& active) {
  using Mask = dr::mask_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  Mask exit_sparse = UseSolidDielectricMs(m)
                         ? dr::select(ms_refl, state.entering, !state.entering)
                         : Mask(true);
  Float u = dr::clip(dr::detach(u2.x()), 0.0f, 1.0f);
  UInt32 bin(0u);
  Float c_lo(0.0f);
  Float c_hi(1.0f);
  for (uint32_t step = kDielectricCdfBins / 2; step > 0u; step >>= 1u) {
    UInt32 mid = bin + step;
    Float c_mid = EvalDielectricMsCdfKnot(m, state, exit_sparse, mid, active);
    Mask go_right = c_mid <= u;
    bin = dr::select(go_right, mid, bin);
    c_lo = dr::select(go_right, c_mid, c_lo);
    c_hi = dr::select(go_right, c_hi, c_mid);
  }
  Float u_local = dr::clip(
      (u - c_lo) / dr::maximum(c_hi - c_lo, dr::Epsilon<Float>), 0.0f, 1.0f);
  Float mu_o =
      (Float(bin) + u_local) * (1.0f / static_cast<float>(kDielectricCdfBins));
  Float sin_o = warp::circ(mu_o);
  auto [sin_phi, cos_phi] = dr::sincos(dr::TwoPi<Float> * dr::detach(u2.y()));
  return Vector<Float, 3>(
      sin_o * cos_phi, sin_o * sin_phi,
      dr::mulsign(mu_o, dr::select(ms_refl, cos_i, -cos_i)));
}

template <typename Float, typename Spectrum>
Float EvalDielectricMsDirPdf(
    const MicrofacetParams<Float, Spectrum>& m,
    const DielectricMsState<Float, unpolarized_spectrum_t<Spectrum>>& state,
    const dr::mask_t<Float>& exit_sparse, const Float& abs_cos_o,
    const dr::mask_t<Float>& active) {
  using UInt32 = dr::uint32_array_t<Float>;
  Float mu_o = dr::clip(dr::detach(abs_cos_o), 0.0f, 1.0f);
  Float scaled = mu_o * static_cast<float>(kDielectricCdfBins);
  UInt32 bin = dr::minimum(UInt32(scaled),
                           static_cast<uint32_t>(kDielectricCdfBins - 1));
  Float c_lo = EvalDielectricMsCdfKnot(m, state, exit_sparse, bin, active);
  Float c_hi = EvalDielectricMsCdfKnot(m, state, exit_sparse, bin + 1u, active);
  Float mass = dr::maximum(c_hi - c_lo, 0.0f);
  return mass * (static_cast<float>(kDielectricCdfBins) * dr::InvTwoPi<Float>);
}

// Follows `roughdielectric`: sample visible normals for `wi` flipped into the
// upper hemisphere, then reflect/refract the unflipped `wi`. For transmissive
// dielectrics (solid `RT` and thin-walled `RT`/`T`), adds a reciprocal
// Kulla-Conty (2017) multiple-scattering lobe importance-sampled from a 16-bin
// inverse CDF over `mu_o` to minimize multi-bounce weight variance.
template <typename Float, typename Spectrum>
LobeSample<Float> MicrofacetSample(const MicrofacetParams<Float, Spectrum>& m,
                                   const Vector<Float, 3>& wi_l,
                                   const Float& u1, const Point<Float, 2>& u2) {
  using Mask = dr::mask_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  using Vector3f = Vector<Float, 3>;
  Float cos_i = Frame<Float>::cos_theta(wi_l);
  bool use_solid_ms = UseSolidDielectricMs(m);
  bool use_kc_ms = m.ms.has_value();
  Mask take_ms(false);
  Mask ms_refl(false);
  Float u1_ss = u1;
  if (use_kc_ms) {
    const auto& ms = *m.ms;
    take_ms = u1 < ms.sample_prob;
    ms_refl = dr::select(ms.pdf_refl_prob <= ms.pdf_trans_prob,
                         u1 < ms.pdf_refl_prob, !(u1 < ms.pdf_trans_prob));
    if (m.refl_on && m.trans_on) {
      u1_ss = MxSafeDiv(u1 - ms.sample_prob, 1.0f - ms.sample_prob);
    }
  }
  Normal<Float, 3> h = m.distr.sample(dr::mulsign(wi_l, cos_i), u2).first;
  Vector3f wo_refl = reflect(wi_l, h);
  Vector3f wo_l = m.retroreflective ? reflect(wo_refl) : wo_refl;
  Mask do_reflect(m.refl_on);
  Mask trans_ok(false);
  Float out_eta(1.0f);
  if (m.trans_on) {
    Float cos_ih = dr::dot(wi_l, h);
    auto [fres, cos_theta_t, eta_it, eta_ti] = ExactFresnel(m, cos_ih);
    trans_ok = m.thin_walled ? Mask(true) : (fres < 1.0f);
    if (m.refl_on) {
      do_reflect =
          !trans_ok ||
          (u1_ss <
           MicrofacetReflProb(m, fres,
                              MicrofacetFresnel(m, cos_ih, fres, cos_theta_t)));
    }
    Vector3f wo_trans = m.thin_walled
                            ? Vector3f(wo_refl.x(), wo_refl.y(), -wo_refl.z())
                            : refract(wi_l, h, cos_theta_t, eta_ti);
    wo_l = dr::select(do_reflect, wo_l, wo_trans);
    if (!m.thin_walled) {
      out_eta = dr::select(do_reflect, Float(1.0f), eta_it);
    }
  }
  if (use_kc_ms && dr::any_or<true>(take_ms)) {
    Vector3f wo_ms =
        SampleDielectricMsDir(m, *m.ms, ms_refl, cos_i, u2, take_ms);
    wo_l = dr::select(take_ms, wo_ms, wo_l);
    do_reflect = dr::select(take_ms, ms_refl, do_reflect);
    trans_ok = dr::select(take_ms, Mask(true), trans_ok);
    if (use_solid_ms && m.trans_on) {
      Float eta = dr::select(cos_i > 0.0f, m.ior, dr::rcp(m.ior));
      out_eta =
          dr::select(take_ms, dr::select(ms_refl, Float(1.0f), eta), out_eta);
    }
  }
  Float cos_o = Frame<Float>::cos_theta(wo_l);
  UInt32 sampled_type =
      dr::select(do_reflect, UInt32(+BSDFFlags::GlossyReflection),
                 UInt32(+BSDFFlags::GlossyTransmission));
  Mask valid = dr::select(do_reflect, cos_i * cos_o > 0.0f,
                          trans_ok && (cos_i * cos_o < 0.0f));
  return {wo_l, sampled_type, out_eta, valid};
}

// Follows `roughdielectric::eval()` / `pdf()`, using height-correlated Smith
// G2 for reflection (and thin-walled transmission) and Kulla-Conty (2017)
// multiple-scattering compensation for transmissive dielectrics.
template <typename Float, typename Spectrum>
std::pair<unpolarized_spectrum_t<Spectrum>, Float> MicrofacetEvalPdf(
    const MicrofacetParams<Float, Spectrum>& m, const Vector<Float, 3>& wi_l,
    const Vector<Float, 3>& wo_l, TransportMode transport_mode) {
  using ScalarFloat = dr::scalar_t<Float>;
  using Mask = dr::mask_t<Float>;
  using Vector3f = Vector<Float, 3>;
  using Frame3f = Frame<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  Float cos_i = Frame3f::cos_theta(wi_l), cos_o = Frame3f::cos_theta(wo_l);
  Mask is_refl = cos_i * cos_o > 0.0f;
  Mask is_trans = cos_i * cos_o < 0.0f;
  if (m.refl_on != m.trans_on &&
      dr::none_or<false>(m.refl_on ? is_refl : is_trans)) {
    return {0.0f, 0.0f};
  }
  bool solid_trans = m.trans_on && !m.thin_walled;
  bool use_solid_ms = UseSolidDielectricMs(m);
  bool use_kc_ms = m.ms.has_value();
  Float n_dot_v = dr::abs(cos_i);
  Vector3f wo_m =
      (m.trans_on && m.thin_walled)
          ? Vector3f(wo_l.x(), wo_l.y(), dr::mulsign(dr::abs(cos_o), cos_i))
          : wo_l;
  if (m.retroreflective) wo_m = dr::select(is_refl, reflect(wo_m), wo_m);
  Float eta = solid_trans ? dr::select(cos_i > 0.0f, m.ior, dr::rcp(m.ior))
                          : Float(1.0f);
  Vector3f h = SafeNormalize(
      wi_l +
          (solid_trans ? wo_m * dr::select(is_refl, Float(1.0f), eta) : wo_m),
      Vector3f(0.0f, 0.0f, 1.0f), kMinLen2<ScalarFloat>);
  h = dr::mulsign(h, Frame3f::cos_theta(h));
  Float cos_ih = dr::dot(wi_l, h), cos_oh = dr::dot(wo_m, h);
  Mask valid =
      (cos_ih * cos_i > 0.0f) && (cos_oh * Frame3f::cos_theta(wo_m) > 0.0f);

  auto [f_d, cos_theta_t, _e1, _e2] = ExactFresnel(m, cos_ih);
  UnpolSpec f_c = m.trans_only ? UnpolSpec(0.0f)
                               : MicrofacetFresnel(m, cos_ih, f_d, cos_theta_t);
  Mask trans_ok = m.thin_walled ? Mask(true) : (f_d < 1.0f);
  Float p_r = (m.refl_on && m.trans_on)
                  ? dr::select(trans_ok, MicrofacetReflProb(m, f_d, f_c), 1.0f)
                  : Float(m.refl_on ? 1.0f : 0.0f);
  Float g1_i = m.distr.smith_g1(wi_l, h), g1_o = m.distr.smith_g1(wo_m, h);
  Float d_g1_over_cos =
      m.distr.eval(h) * g1_i / dr::select(valid, n_dot_v, 1.0f);
  Float refl_pdf = 0.25f * d_g1_over_cos;
  UnpolSpec val(0.0f);
  Float pdf(0.0f);
  if (m.refl_on) {
    Mask use_refl = valid && is_refl;
    if (dr::any_or<true>(use_refl)) {
      UnpolSpec refl_scale = f_c;
      if (!use_kc_ms) {
        auto [ndv_eff, ae] = MicrofacetIsoParams(m, wi_l);
        Float k_ms = GgxEnergyCompFactor(ndv_eff, ae);
        refl_scale *= dr::fmadd(f_c, k_ms, 1.0f);
      }
      UnpolSpec rv = refl_scale * (refl_pdf * GgxG2OverG1(g1_i, g1_o));
      if (m.kind == MicrofacetKind::Dielectric) rv *= m.spec0;
      val = dr::select(use_refl, rv, val);
      pdf = dr::select(use_refl, p_r * refl_pdf, pdf);
    }
  }
  if (m.trans_on) {
    Mask use_trans = valid && is_trans && trans_ok;
    if (dr::any_or<true>(use_trans)) {
      Float trans_val, trans_pdf;
      if (solid_trans) {
        Float denom = dr::square(cos_ih + eta * cos_oh);
        use_trans = use_trans && (denom > kMinLen2<ScalarFloat>);
        Float base = d_g1_over_cos * dr::abs(cos_ih * cos_oh) /
                     dr::select(use_trans, denom, 1.0f);
        trans_pdf = base * dr::square(eta);
        trans_val =
            (transport_mode == TransportMode::Radiance ? base : trans_pdf) *
            g1_o;
      } else {
        trans_val = refl_pdf * GgxG2OverG1(g1_i, g1_o);
        trans_pdf = refl_pdf;
      }
      UnpolSpec tv =
          m.trans_only ? UnpolSpec(trans_val) : (1.0f - f_c) * trans_val;
      if (m.kind == MicrofacetKind::Dielectric) {
        tv *= m.has_trans_tint ? m.spec1 : m.spec0;
      }
      val = dr::select(use_trans, tv, val);
      pdf = dr::select(use_trans, (1.0f - p_r) * trans_pdf, pdf);
    }
  }
  if (use_kc_ms && dr::any_or<true>(m.ms->active)) {
    const auto& ms = *m.ms;
    pdf *= (1.0f - ms.sample_prob);
    Float abs_cos_o = dr::abs(cos_o);
    auto [mu_eff_o, _alpha] = MicrofacetIsoParams(m, wo_l);
    Mask exit_sparse = use_solid_ms
                           ? dr::select(is_refl, ms.entering, !ms.entering)
                           : Mask(true);
    Mask eval_ms = ms.active && ((m.refl_on && m.trans_on)
                                     ? (is_refl || is_trans)
                                     : (m.refl_on ? is_refl : is_trans));
    Float missing_o = EvalDielectricMsMissing(
        m, ms, dr::clip(mu_eff_o, 0.0f, 1.0f), exit_sparse, eval_ms);
    Float dir_pdf =
        EvalDielectricMsDirPdf(m, ms, exit_sparse, abs_cos_o, eval_ms);
    Float out_factor = missing_o * abs_cos_o;
    if (m.refl_on) {
      Mask add_refl = is_refl && ms.active;
      val =
          dr::select(add_refl, dr::fmadd(ms.refl_scale, out_factor, val), val);
      pdf =
          dr::select(add_refl, dr::fmadd(ms.pdf_refl_prob, dir_pdf, pdf), pdf);
    }
    if (m.trans_on) {
      Mask add_trans = is_trans && ms.active;
      Float scale = (use_solid_ms && transport_mode == TransportMode::Radiance)
                        ? dr::rcp(dr::square(eta))
                        : Float(1.0f);
      val = dr::select(add_trans,
                       dr::fmadd(ms.trans_scale, out_factor * scale, val), val);
      pdf = dr::select(add_trans, dr::fmadd(ms.pdf_trans_prob, dir_pdf, pdf),
                       pdf);
    }
  }
  return {val, pdf};
}

template <typename Float, typename Spectrum>
MicrofacetFeatures<Float, unpolarized_spectrum_t<Spectrum>>
MicrofacetEvalFeatures(const MicrofacetParams<Float, Spectrum>& m,
                       const Vector<Float, 3>& wi_l,
                       const unpolarized_spectrum_t<Spectrum>& contrib) {
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  MicrofacetFeatures<Float, UnpolSpec> out;
  out.roughness = m.distr.is_isotropic()
                      ? m.distr.alpha()
                      : dr::maximum(m.distr.alpha_u(), m.distr.alpha_v());
  if (m.refl_only) {
    out.refl = contrib;
    out.spec_w = SelectionWeight<Spectrum>(contrib);
    return out;
  }
  out.has_trans = true;
  Float cos_i = Frame<Float>::cos_theta(wi_l);
  auto [f_d, cos_t, _e1, eta_ti] = ExactFresnel(m, cos_i);
  if (!m.trans_only) {
    UnpolSpec f_c = MicrofacetFresnel(m, cos_i, f_d, cos_t);
    out.refl = (m.has_trans_tint ? contrib * m.spec0 : contrib) * f_c;
    out.trans = (m.has_trans_tint ? contrib * m.spec1 : contrib) * (1.0f - f_c);
  } else {
    out.trans = m.thin_walled ? contrib : (contrib & (f_d < 1.0f));
  }
  out.trans_w = SelectionWeight<Spectrum>(out.trans);
  out.spec_w = !m.trans_only ? SelectionWeight<Spectrum>(out.refl + out.trans)
                             : out.trans_w;
  if (!m.thin_walled) out.wt_local = refract(wi_l, cos_t, eta_ti);
  return out;
}

template <typename Float>
struct HemisphereAngles {
  Float n_dot_v, n_dot_l, pdf;
  dr::mask_t<Float> valid;
};

template <typename Float>
HemisphereAngles<Float> ComputeHemisphereAngles(const Vector<Float, 3>& wi_l,
                                                const Vector<Float, 3>& wo_l,
                                                bool same_side = true) {
  Float cos_i = Frame<Float>::cos_theta(wi_l),
        cos_o = Frame<Float>::cos_theta(wo_l);
  Float n_dot_v = dr::abs(cos_i);
  Float n_dot_l = dr::mulsign(cos_o, same_side ? cos_i : -cos_i);
  return {n_dot_v, n_dot_l, n_dot_l * dr::InvPi<Float>,
          (n_dot_v > 0.0f) && (n_dot_l > 0.0f)};
}

template <typename Float>
std::pair<Vector<Float, 3>, dr::mask_t<Float>> CosineHemisphereSample(
    const Vector<Float, 3>& wi_l, bool same_side, const Point<Float, 2>& u2) {
  Float cos_i = Frame<Float>::cos_theta(wi_l);
  Vector<Float, 3> wo_l = warp::square_to_cosine_hemisphere(u2);
  wo_l.z() = dr::mulsign(wo_l.z(), same_side ? cos_i : -cos_i);
  return {wo_l, cos_i != 0.0f};
}

template <typename Float>
Float FujiiDirAlbedo(const Float& cos_theta, const Float& roughness,
                     const Float& a) {
  Float ct = dr::clip(cos_theta, 0.0f, 1.0f);
  Float sin_theta_2 = dr::fnmadd(ct, ct, 1.0f);
  Float sin_theta = dr::safe_sqrt(sin_theta_2);
  // Factored form of `(sin / cos) * (1 - sin^3) = sin * cos * (1 + sin^2 / (1 +
  // sin))` to avoid the 0/0 singularity at grazing angles.
  Float g =
      sin_theta *
      (dr::safe_acos(ct) - sin_theta * ct +
       (2.0f / 3.0f) * (ct * (1.0f + sin_theta_2 / (1.0f + sin_theta)) - 1.0f));
  return dr::clip(a * dr::fmadd(roughness * dr::InvPi<Float>, g, 1.0f), 0.0f,
                  1.0f);
}

template <typename Float, typename Spectrum>
std::pair<Spectrum, Float> OrenNayarEvalPdf(const Vector<Float, 3>& wi_l,
                                            const Vector<Float, 3>& wo_l,
                                            const Spectrum& color,
                                            const Float& roughness,
                                            bool energy_comp) {
  auto h = ComputeHemisphereAngles(wi_l, wo_l);
  Float s = dr::fnmadd(h.n_dot_l, h.n_dot_v, dr::dot(wi_l, wo_l));
  Float s_div =
      s / dr::maximum(dr::maximum(h.n_dot_l, h.n_dot_v), dr::Epsilon<Float>);
  Float stinv = dr::select(s > 0.0f, s_div, energy_comp ? s : Float(0.0f));
  Spectrum val;
  if (energy_comp) {
    using Scalar = dr::scalar_t<Float>;
    constexpr Scalar kFujii1 = 0.5 - (2.0 / 3.0) * dr::InvPi<Scalar>;
    constexpr Scalar kFujii2 = (2.0 / 3.0) - (28.0 / 15.0) * dr::InvPi<Scalar>;
    Float a = dr::rcp(dr::fmadd(kFujii1, roughness, 1.0f));
    Float avg_a = a * dr::fmadd(kFujii2, roughness, 1.0f);
    Float one_minus_avg_a = dr::maximum(1.0f - avg_a, 0.0f);
    Spectrum col_ms =
        dr::square(color) * avg_a /
        dr::maximum(1.0f - color * one_minus_avg_a, dr::Epsilon<Float>);
    Float ms_weight = (1.0f - FujiiDirAlbedo(h.n_dot_v, roughness, a)) *
                      (1.0f - FujiiDirAlbedo(h.n_dot_l, roughness, a)) /
                      dr::maximum(one_minus_avg_a, dr::Epsilon<Float>);
    val = dr::maximum(color * (a * dr::fmadd(roughness, stinv, 1.0f)) +
                          col_ms * ms_weight,
                      0.0f) *
          h.pdf;
  } else {
    Float sigma2 = dr::square(roughness);
    Float f = dr::fmadd(0.45f * sigma2 / (sigma2 + 0.09f), stinv,
                        1.0f - 0.5f * sigma2 / (sigma2 + 0.33f));
    val = color * (h.pdf * f);
  }
  return {dr::select(h.valid, val, 0.0f), dr::select(h.valid, h.pdf, 0.0f)};
}

template <typename Float, typename Spectrum>
std::pair<Spectrum, Float> BurleyDiffuseEvalPdf(const Vector<Float, 3>& wi_l,
                                                const Vector<Float, 3>& wo_l,
                                                const Spectrum& color,
                                                const Float& roughness) {
  auto h = ComputeHemisphereAngles(wi_l, wo_l);
  // For unit vectors, `2 * (wo_l . h)^2 = 1 + wi_l . wo_l`.
  Float f90_m1 = dr::fmadd(roughness, 1.0f + dr::dot(wi_l, wo_l), -0.5f);
  Float burley = dr::fmadd(f90_m1, Pow5(1.0f - h.n_dot_l), 1.0f) *
                 dr::fmadd(f90_m1, Pow5(1.0f - h.n_dot_v), 1.0f);
  return {dr::select(h.valid, color * (h.pdf * burley), 0.0f),
          dr::select(h.valid, h.pdf, 0.0f)};
}

// Sheen directional albedo: Zeltner et al. (2022) LTC
// (`mx_zeltner_sheen_dir_albedo`) or Imageworks / Conty-Kulla rational
// quadratic fit
// (`mx_imageworks_sheen_dir_albedo_analytic`).
template <typename Float>
Float SheenDirAlbedo(const Float& n_dot_v, const Float& roughness,
                     bool zeltner) {
  Float x = dr::clip(n_dot_v, 0.0f, 1.0f);
  if (zeltner) {
    Float y = dr::clip(roughness, 0.01f, 1.0f);
    Float s = y * dr::horner(y, 0.0206607f, 1.58491f) /
              dr::horner(y, 0.0379424f, 1.32227f, 1.0f);
    Float m = y *
              dr::horner(y, -0.193854f, -1.14885f, 1.7932f, 0.0f, -0.95943f) /
              (0.046391f + y);
    Float o = y * dr::horner(y, 0.000654023f, -0.0207818f, 0.119681f) /
              dr::horner(y, 1.26264f, -1.92021f, 1.0f);
    return dr::clip(
        dr::exp(-0.5f * dr::square((x - m) / s)) * dr::InvSqrtTwoPi<Float> / s +
            o,
        0.0f, 1.0f);
  }
  Float y = dr::clip(roughness, 0.0f, 1.0f);
  Float x2 = dr::square(x), y2 = dr::square(y), xy = x * y;
  Float rx = 13.673f - 68.78018f * x + 799.08825f * y - 905.00061f * xy +
             60.28956f * x2 + 1086.96473f * y2;
  Float ry = 1.0f + 61.57746f * x + 442.78211f * y + 2597.49308f * xy +
             121.81241f * x2 + 3045.55075f * y2;
  return dr::clip(rx / ry, 0.0f, 1.0f);
}

// Returns `(a_inv, b_inv, tx, ty)` for Zeltner LTC sheen oriented by `wi_pos`
// (local frame with `wi_pos.z() >= 0`).
template <typename Float>
std::tuple<Float, Float, Float, Float> ZeltnerSheenLtc(
    const Vector<Float, 3>& wi_pos, const Float& roughness) {
  const Float& x = wi_pos.z();
  Float y = dr::clip(roughness, 0.01f, 1.0f);
  Float a_inv = (2.58126f * x + 0.813703f * y) * y /
                (1.0f + 0.310327f * dr::square(x) + 2.60994f * x * y);
  Float b_inv = dr::safe_sqrt(1.0f - x) * (y - 1.0f) * y * dr::square(y) /
                (0.0000254053f + 1.71228f * x - 1.71506f * x * y +
                 1.34174f * dr::square(y));
  auto t = SafeNormalize(dr::head<2>(wi_pos), dr::Array<Float, 2>(1.0f, 0.0f),
                         kMinLen2<dr::scalar_t<Float>>);
  return {a_inv, b_inv, t.x(), t.y()};
}

template <typename Float>
std::pair<Vector<Float, 3>, dr::mask_t<Float>> SheenSample(
    const Vector<Float, 3>& wi_l, const Float& roughness, bool zeltner,
    const Point<Float, 2>& u2) {
  if (!zeltner) return CosineHemisphereSample(wi_l, /*same_side=*/true, u2);
  using Vector3f = Vector<Float, 3>;
  Float cos_i = Frame<Float>::cos_theta(wi_l), n_dot_v = dr::abs(cos_i);
  auto [a_inv, b_inv, tx, ty] =
      ZeltnerSheenLtc(Vector3f(wi_l.x(), wi_l.y(), n_dot_v), roughness);
  Vector3f wo = warp::square_to_cosine_hemisphere(u2);
  Vector3f w =
      dr::normalize(Vector3f(wo.x() - b_inv * wo.z(), wo.y(), a_inv * wo.z()));
  Vector3f wo_l(tx * w.x() - ty * w.y(), ty * w.x() + tx * w.y(),
                dr::mulsign(w.z(), cos_i));
  return {wo_l, (n_dot_v > 0.0f) && (w.z() > 0.0f)};
}

template <typename Float, typename Spectrum>
std::pair<Spectrum, Float> SheenEvalPdf(const Vector<Float, 3>& wi_l,
                                        const Vector<Float, 3>& wo_l,
                                        const Spectrum& color,
                                        const Float& roughness, bool zeltner) {
  using ScalarFloat = dr::scalar_t<Float>;
  using Vector3f = Vector<Float, 3>;
  auto ha = ComputeHemisphereAngles(wi_l, wo_l);
  Vector3f wi_pos(wi_l.x(), wi_l.y(), ha.n_dot_v),
      wo_pos(wo_l.x(), wo_l.y(), ha.n_dot_l);
  if (zeltner) {
    auto [a_inv, b_inv, tx, ty] = ZeltnerSheenLtc(wi_pos, roughness);
    Float x = tx * wo_pos.x() + ty * wo_pos.y(),
          y = tx * wo_pos.y() - ty * wo_pos.x();
    Vector3f w(a_inv * x + b_inv * ha.n_dot_l, a_inv * y, ha.n_dot_l);
    Float density = dr::select(
        ha.valid,
        ha.pdf *
            dr::square(a_inv / dr::select(ha.valid, dr::squared_norm(w), 1.0f)),
        0.0f);
    return {color * (SheenDirAlbedo(ha.n_dot_v, roughness, /*zeltner=*/true) *
                     density),
            density};
  }
  Float inv_r = dr::rcp(dr::clip(roughness, 0.005f, 1.0f));
  Vector3f h = SafeNormalize(wi_pos + wo_pos, Vector3f(0.0f, 0.0f, 1.0f),
                             kMinLen2<ScalarFloat>);
  Float sin2 = Frame<Float>::sin_theta_2(h);
  auto pos_sin = sin2 > 0.0f;
  Float d_pi = dr::select(
      pos_sin,
      (2.0f + inv_r) * dr::pow(dr::select(pos_sin, sin2, 1.0f), 0.5f * inv_r) *
          0.5f,
      0.0f);
  Float denom = 4.0f * (ha.n_dot_l + ha.n_dot_v - ha.n_dot_l * ha.n_dot_v);
  return {dr::select(
              ha.valid,
              color * (ha.pdf * d_pi / dr::maximum(denom, dr::Epsilon<Float>)),
              0.0f),
          dr::select(ha.valid, ha.pdf, 0.0f)};
}

template <typename Float, typename Spectrum>
std::pair<Spectrum, Float> TranslucentEvalPdf(const Vector<Float, 3>& wi_l,
                                              const Vector<Float, 3>& wo_l,
                                              const Spectrum& color) {
  auto h = ComputeHemisphereAngles(wi_l, wo_l, /*same_side=*/false);
  return {dr::select(h.valid, color * h.pdf, 0.0f),
          dr::select(h.valid, h.pdf, 0.0f)};
}

// Longitudinal (`Mp`) and trimmed-logistic azimuthal (`Np`) scattering
// functions for Chiang et al. (2016) hair (`mx_chiang_hair_bsdf.glsl`).
template <typename Float>
Float HairMp(const Float& sin_theta_i, const Float& cos_theta_i,
             const Float& sin_theta_o, const Float& cos_theta_o,
             const Float& v) {
  Float inv_v = dr::rcp(v);
  Float a = cos_theta_i * cos_theta_o * inv_v;
  Float st = sin_theta_i * sin_theta_o;
  Float i0_lo = warp::detail::i0(dr::minimum(a, 12.0f));
  Float a_hi = dr::maximum(a, 12.0f);
  Float log_i0 = dr::select(
      a > 12.0f,
      a + 0.5f * (-dr::log(dr::TwoPi<Float> * a_hi) + dr::rcp(8.0f * a_hi)),
      dr::log(i0_lo));
  // Bound `inv_v_lo` so eager SIMD/JIT evaluation of the `v >= 0.1` branch
  // never overflows `sinh` in float32 when `v` is small.
  Float inv_v_lo = dr::minimum(inv_v, 20.0f);
  return dr::select(
      v < 0.1f, dr::exp(log_i0 - st * inv_v - inv_v + dr::log(inv_v)),
      dr::exp(-st * inv_v_lo) * i0_lo * inv_v_lo / (2.0f * dr::sinh(inv_v_lo)));
}

template <typename Float>
Float HairTrimmedLogistic(const Float& x, const Float& s) {
  Float e = dr::exp(-dr::abs(x) / s);
  Float e_pi = dr::exp(-dr::Pi<Float> / s);
  return e / (s * dr::square(1.0f + e)) * (1.0f + e_pi) /
         dr::maximum(1.0f - e_pi, dr::Epsilon<Float>);
}

template <typename Float>
Float HairTrimmedLogisticSample(const Float& u, const Float& s) {
  Float e_pi = dr::exp(-dr::Pi<Float> / s);
  return dr::clip(-s * dr::log(dr::lerp(Float(1.0f), e_pi, u) /
                               dr::lerp(e_pi, Float(1.0f), u)),
                  -dr::Pi<Float>, dr::Pi<Float>);
}

template <typename Float, typename Spectrum>
struct ChiangHairParams {
  bool refl_on = false;
  bool trans_on = false;
  unpolarized_spectrum_t<Spectrum> ap[4];
  Float ap_pdf[4], sin_vp[4], cos_vp[4], v[4], s_az[3];
  Float gamma_t, phi_i;
};

template <typename Float>
Vector<Float, 3> ToHairLocal(const Vector<Float, 3>& v, const Float& cos_i) {
  return Vector<Float, 3>(v.x(), v.y(), dr::mulsign(v.z(), cos_i));
}

template <typename Float, typename Spectrum>
Float HairPhi(const Float& p, const ChiangHairParams<Float, Spectrum>& hp) {
  return p * (2.0f * hp.gamma_t + dr::Pi<Float>)-2.0f * hp.phi_i +
         dr::Pi<Float>;
}

template <typename Float, typename Spectrum>
ChiangHairParams<Float, Spectrum> ChiangHairBuildParams(
    const Vector<Float, 3>& wi_l,
    const unpolarized_spectrum_t<Spectrum>& tint_r,
    const unpolarized_spectrum_t<Spectrum>& tint_tt,
    const unpolarized_spectrum_t<Spectrum>& tint_trt,
    const Vector<Float, 2>& r_r, const Vector<Float, 2>& r_tt,
    const Vector<Float, 2>& r_trt, const Float& ior_raw,
    const unpolarized_spectrum_t<Spectrum>& sigma_a, const Float& cuticle_angle,
    bool refl_on, bool trans_on) {
  using Scalar = dr::scalar_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  Vector<Float, 3> wi_h = ToHairLocal(wi_l, Frame<Float>::cos_theta(wi_l));
  Float ior = dr::maximum(ior_raw, 1.0001f);

  Float sin_theta_v = dr::clip(wi_h.x(), -1.0f, 1.0f);
  Float cos_theta_v = warp::circ(sin_theta_v);

  Float inv_eta_p = dr::safe_rsqrt(dr::square(ior) - dr::square(sin_theta_v));
  Float sin_gamma_t = dr::clip(-wi_h.y() * inv_eta_p, -1.0f, 1.0f);
  Float cos_gamma_t = warp::circ(sin_gamma_t);

  Float f = std::get<0>(fresnel(dr::clip(wi_h.z(), 0.0f, 1.0f), ior));
  UnpolSpec tr = dr::exp(-sigma_a * (2.0f * cos_gamma_t * ior * inv_eta_p));
  UnpolSpec a1 = dr::square(1.0f - f) * tr;
  UnpolSpec tr_f = tr * f;

  ChiangHairParams<Float, Spectrum> hp;
  hp.refl_on = refl_on;
  hp.trans_on = trans_on;
  hp.ap[0] = tint_r * f;
  hp.ap[1] = tint_tt * a1;
  hp.ap[2] = tint_trt * (a1 * tr_f);
  hp.ap[3] = hp.ap[2] * tr_f / dr::maximum(1.0f - tr_f, 1e-5f);

  Float w[4] = {
      SelectionWeight<Spectrum>(hp.ap[0]), SelectionWeight<Spectrum>(hp.ap[1]),
      SelectionWeight<Spectrum>(hp.ap[2]), SelectionWeight<Spectrum>(hp.ap[3])};
  Float w_sum = w[0] + w[1] + w[2] + w[3];
  auto ok = w_sum > 0.0f;
  Float inv_w = dr::rcp(dr::select(ok, w_sum, 1.0f));
  for (int p = 0; p < 4; ++p) {
    hp.ap_pdf[p] = dr::detach(dr::select(ok, w[p] * inv_w, 0.25f));
  }

  auto [sa, ca] = dr::sincos((cuticle_angle - 0.5f) * dr::Pi<Float>);
  Float s2a = 2.0f * sa * ca, c2a = dr::square(ca) - dr::square(sa);
  Float s4a = 2.0f * s2a * c2a, c4a = dr::square(c2a) - dr::square(s2a);
  hp.sin_vp[0] = sin_theta_v * c2a + cos_theta_v * s2a;
  hp.cos_vp[0] = dr::abs(cos_theta_v * c2a - sin_theta_v * s2a);
  hp.sin_vp[1] = sin_theta_v * ca - cos_theta_v * sa;
  hp.cos_vp[1] = dr::abs(cos_theta_v * ca + sin_theta_v * sa);
  hp.sin_vp[2] = sin_theta_v * c4a - cos_theta_v * s4a;
  hp.cos_vp[2] = dr::abs(cos_theta_v * c4a + sin_theta_v * s4a);
  hp.sin_vp[3] = sin_theta_v;
  hp.cos_vp[3] = cos_theta_v;

  hp.v[0] = r_r.x();
  hp.v[1] = r_tt.x();
  hp.v[2] = hp.v[3] = r_trt.x();
  constexpr Scalar kSqrtPiOver8 = Scalar(0.25) * dr::SqrtTwoPi<Scalar>;
  hp.s_az[0] = r_r.y() * kSqrtPiOver8;
  hp.s_az[1] = r_tt.y() * kSqrtPiOver8;
  hp.s_az[2] = r_trt.y() * kSqrtPiOver8;
  hp.gamma_t = dr::safe_asin(sin_gamma_t);
  hp.phi_i = MxSafeAtan2(wi_h.z(), wi_h.y());
  return hp;
}

template <typename Float, typename Spectrum>
LobeSample<Float> ChiangHairSample(const ChiangHairParams<Float, Spectrum>& hp,
                                   const Vector<Float, 3>& wi_l,
                                   const Float& u1, const Point<Float, 2>& u2) {
  using Mask = dr::mask_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  using Vector3f = Vector<Float, 3>;
  Float u0 = dr::clip(u1, 0.0f, dr::OneMinusEpsilon<Float>);
  Float u_rem = u0, p_pdf = hp.ap_pdf[0];
  Mask rem[3] = {(hp.ap_pdf[1] + hp.ap_pdf[2] + hp.ap_pdf[3]) > 0.0f,
                 (hp.ap_pdf[2] + hp.ap_pdf[3]) > 0.0f, hp.ap_pdf[3] > 0.0f};
  UInt32 p(0);
  Float v_p = hp.v[0], sin_vp = hp.sin_vp[0], cos_vp = hp.cos_vp[0],
        s_p = hp.s_az[0];
  for (uint32_t j = 0; j < 3; ++j) {
    Mask next = (u0 >= hp.ap_pdf[j]) && rem[j];
    u0 -= hp.ap_pdf[j];
    p = dr::select(next, UInt32(j + 1), p);
    u_rem = dr::select(next, u0, u_rem);
    p_pdf = dr::select(next, hp.ap_pdf[j + 1], p_pdf);
    v_p = dr::select(next, hp.v[j + 1], v_p);
    sin_vp = dr::select(next, hp.sin_vp[j + 1], sin_vp);
    cos_vp = dr::select(next, hp.cos_vp[j + 1], cos_vp);
    if (j < 2) s_p = dr::select(next, hp.s_az[j + 1], s_p);
  }
  Float u_az = dr::clip(u_rem / dr::select(p_pdf > 0.0f, p_pdf, 1.0f), 1e-6f,
                        1.0f - 1e-6f);

  Vector3f vmf = warp::square_to_von_mises_fisher(u2, dr::rcp(v_p));
  Float sin_theta_o =
      dr::clip(vmf.x() * cos_vp - vmf.z() * sin_vp, -1.0f, 1.0f);
  Float cos_theta_o = warp::circ(sin_theta_o);

  Float delta_phi = dr::select(
      p < 3u, HairPhi(Float(p), hp) + HairTrimmedLogisticSample(u_az, s_p),
      dr::TwoPi<Float> * u_az);
  auto [sin_phi_o, cos_phi_o] = dr::sincos(hp.phi_i + delta_phi);
  Vector3f wo_h(sin_theta_o, cos_theta_o * cos_phi_o, cos_theta_o * sin_phi_o);
  Vector3f wo_l = ToHairLocal(wo_h, Frame<Float>::cos_theta(wi_l));
  Mask is_refl = wo_h.z() > 0.0f;
  UInt32 sampled_type =
      dr::select(is_refl, UInt32(+BSDFFlags::GlossyReflection),
                 UInt32(+BSDFFlags::GlossyTransmission));
  Mask dir_ok = dr::select(is_refl, Mask(hp.refl_on), Mask(hp.trans_on));
  return {wo_l, sampled_type, Float(1.0f),
          dir_ok && (wi_l.z() != 0.0f) && (wo_h.z() != 0.0f)};
}

template <typename Float, typename Spectrum>
std::pair<unpolarized_spectrum_t<Spectrum>, Float> ChiangHairEvalPdf(
    const ChiangHairParams<Float, Spectrum>& hp, const Vector<Float, 3>& wi_l,
    const Vector<Float, 3>& wo_l) {
  using Mask = dr::mask_t<Float>;
  using UnpolSpec = unpolarized_spectrum_t<Spectrum>;
  Vector<Float, 3> wo_h = ToHairLocal(wo_l, Frame<Float>::cos_theta(wi_l));
  Mask dir_ok =
      dr::select(wo_h.z() > 0.0f, Mask(hp.refl_on), Mask(hp.trans_on));
  Mask valid = (wi_l.z() != 0.0f) && (wo_h.z() != 0.0f) && dir_ok;

  Float sin_theta_o = dr::clip(wo_h.x(), -1.0f, 1.0f);
  Float cos_theta_o = warp::circ(sin_theta_o);
  Float phi = MxSafeAtan2(wo_h.z(), wo_h.y()) - hp.phi_i;

  UnpolSpec val(0.0f);
  Float pdf(0.0f);
  for (int p = 0; p < 3; ++p) {
    Float mp =
        HairMp(hp.sin_vp[p], hp.cos_vp[p], sin_theta_o, cos_theta_o, hp.v[p]);
    Float dphi = phi - HairPhi(Float(p), hp);
    dphi -= dr::TwoPi<Float> * dr::round(dphi * dr::InvTwoPi<Float>);
    Float lobe = mp * HairTrimmedLogistic(dphi, hp.s_az[p]);
    val = dr::fmadd(hp.ap[p], lobe, val);
    pdf = dr::fmadd(hp.ap_pdf[p], lobe, pdf);
  }
  Float mp3 =
      HairMp(hp.sin_vp[3], hp.cos_vp[3], sin_theta_o, cos_theta_o, hp.v[3]) *
      dr::InvTwoPi<Float>;
  val = dr::fmadd(hp.ap[3], mp3, val);
  pdf = dr::fmadd(hp.ap_pdf[3], mp3, pdf);
  Mask ok = valid && dr::isfinite(pdf);
  return {dr::select(ok, val, 0.0f), dr::select(ok, pdf, 0.0f)};
}

}  // namespace mitsuba::mtlx::detail
