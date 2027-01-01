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

// Pure Dr.Jit port of the MaterialX noise functions in
// `libraries/stdlib/genglsl/lib/mx_noise.glsl` (Apache-2.0, Contributors to the
// MaterialX Project). Include only from `evaluator.cc`.

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#include <drjit/if_stmt.h>
#include <mitsuba/core/math.h>
#include <mitsuba/core/vector.h>

#include "hdmitsuba/materialx/math.h"

namespace mitsuba::mtlx::detail {

constexpr uint32_t MxHashSeed(uint32_t n) {
  return 0xdeadbeefu + (n << 2u) + 13u;
}

template <typename UInt32>
UInt32 MxRotl32(const UInt32& x, int k) {
  return (x << k) | (x >> (32 - k));
}

template <typename UInt32>
void MxBjmix(UInt32& a, UInt32& b, UInt32& c) {
  a -= c;
  a ^= MxRotl32(c, 4);
  c += b;
  b -= a;
  b ^= MxRotl32(a, 6);
  a += c;
  c -= b;
  c ^= MxRotl32(b, 8);
  b += a;
  a -= c;
  a ^= MxRotl32(c, 16);
  c += b;
  b -= a;
  b ^= MxRotl32(a, 19);
  a += c;
  c -= b;
  c ^= MxRotl32(b, 4);
  b += a;
}

template <typename UInt32>
UInt32 MxBjfinal(UInt32 a, UInt32 b, UInt32 c) {
  c ^= b;
  c -= MxRotl32(b, 14);
  a ^= c;
  a -= MxRotl32(c, 11);
  b ^= a;
  b -= MxRotl32(a, 25);
  c ^= b;
  c -= MxRotl32(b, 16);
  a ^= c;
  a -= MxRotl32(c, 4);
  b ^= a;
  b -= MxRotl32(a, 14);
  c ^= b;
  c -= MxRotl32(b, 24);
  return c;
}

template <typename Float, typename UInt32 = dr::uint32_array_t<Float>>
Float MxBitsTo01(const UInt32& bits) {
  return Float(bits) * Float(1.0 / 0xffffffffu);
}

template <typename Float>
Float MxFade(const Float& t) {
  return t * t * t * dr::fmadd(t, dr::fmadd(t, 6.0f, -15.0f), 10.0f);
}

template <typename Int32, typename... Z>
dr::uint32_array_t<Int32> MxHashInt(const Int32& x, const Int32& y,
                                    const Z&... z) {
  using UInt32 = dr::uint32_array_t<Int32>;
  UInt32 seed(MxHashSeed(2u + static_cast<uint32_t>(sizeof...(Z))));
  return MxBjfinal(seed + UInt32(x), seed + UInt32(y),
                   (seed + ... + UInt32(z)));
}

template <typename Float, size_t Dim>
std::pair<Vector<dr::int32_array_t<Float>, Dim>, Vector<Float, Dim>>
MxFloorFrac(const Vector<Float, Dim>& p) {
  Vector<Float, Dim> fl = dr::floor(p);
  return {Vector<dr::int32_array_t<Float>, Dim>(fl), p - fl};
}

template <int Dim, typename Float, typename UInt32>
Float MxGradientFloat(const UInt32& hash, const Float& x, const Float& y,
                      const Float& z) {
  Float u, v;
  if constexpr (Dim == 2) {
    auto lt4 = (hash & 4u) == 0u;
    u = dr::select(lt4, x, y);
    v = 2.0f * dr::select(lt4, y, x);
  } else {
    u = dr::select((hash & 8u) == 0u, x, y);
    v = dr::select((hash & 12u) == 0u, y,
                   dr::select((hash & 13u) == 12u, x, z));
  }
  return dr::select((hash & 1u) != 0u, -u, u) +
         dr::select((hash & 2u) != 0u, -v, v);
}

template <int Dim, typename Out, typename Float>
Out MxCellNoise(const Vector<dr::int32_array_t<Float>, Dim>& c) {
  using Int32 = dr::int32_array_t<Float>;
  if constexpr (std::is_same_v<Out, Float>) {
    if constexpr (Dim == 3) {
      return MxBitsTo01<Float>(MxHashInt(c.x(), c.y(), c.z()));
    } else {
      return MxBitsTo01<Float>(MxHashInt(c.x(), c.y()));
    }
  } else if constexpr (Dim == 2) {
    Out r;
    for (int i = 0; i < int(dr::size_v<Out>); ++i) {
      r[i] = MxBitsTo01<Float>(MxHashInt(c.x(), c.y(), Int32(i)));
    }
    return r;
  } else {
    using UInt32 = dr::uint32_array_t<Float>;
    UInt32 ha(MxHashSeed(4u));
    UInt32 hb = ha + UInt32(c.y()), hc = ha + UInt32(c.z());
    ha += UInt32(c.x());
    MxBjmix(ha, hb, hc);
    return Out(MxBitsTo01<Float>(MxBjfinal(ha, hb, hc)),
               MxBitsTo01<Float>(MxBjfinal(ha + 1u, hb, hc)),
               MxBitsTo01<Float>(MxBjfinal(ha + 2u, hb, hc)));
  }
}

template <int Dim, typename Out, typename Float>
Out MxCellNoise(const Vector<Float, Dim>& p) {
  return MxCellNoise<Dim, Out, Float>(
      Vector<dr::int32_array_t<Float>, Dim>(dr::floor(p)));
}

template <int Dim, typename Out, typename Float>
Out MxPerlinNoise(const Vector<Float, Dim>& p) {
  using Int32 = dr::int32_array_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  using VecD = Vector<Float, Dim>;
  auto [cell, frac] = MxFloorFrac(p);
  VecD fade = MxFade(frac);
  static constexpr uint32_t kSeed = MxHashSeed(uint32_t(Dim));
  Vector<UInt32, Dim> hbase = Vector<UInt32, Dim>(cell) + kSeed;
  Vector<UInt32, Dim> hbase1 = hbase + 1u;
  size_t w = dr::width(p);
  Out sum = std::get<1>(WhileLoopWithInvariants(
      std::make_tuple(dr::zeros<Int32>(w), dr::zeros<Out>(w)),
      std::make_tuple(frac, fade),
      [](const Int32& k, const auto&...) { return k < (1 << Dim); },
      [hbase, hbase1](Int32& k, Out& acc, const VecD& f, const VecD& fd) {
        auto bx = (k & 1) != 0, by = (k & 2) != 0;
        UInt32 hx = dr::select(bx, hbase1.x(), hbase.x());
        UInt32 hy = dr::select(by, hbase1.y(), hbase.y());
        UInt32 h;
        Float gx = dr::select(bx, f.x() - 1.0f, f.x());
        Float gy = dr::select(by, f.y() - 1.0f, f.y());
        Float gz(0.0f);
        Float wt = dr::select(bx, fd.x(), 1.0f - fd.x()) *
                   dr::select(by, fd.y(), 1.0f - fd.y());
        if constexpr (Dim == 3) {
          auto bz = (k & 4) != 0;
          h = MxBjfinal(hx, hy, dr::select(bz, hbase1.z(), hbase.z()));
          gz = dr::select(bz, f.z() - 1.0f, f.z());
          wt *= dr::select(bz, fd.z(), 1.0f - fd.z());
        } else {
          h = MxBjfinal(hx, hy, UInt32(kSeed));
        }
        if constexpr (std::is_same_v<Out, Float>) {
          acc = dr::fmadd(wt, MxGradientFloat<Dim>(h, gx, gy, gz), acc);
        } else {
          acc = dr::fmadd(wt,
                          Out(MxGradientFloat<Dim>(h, gx, gy, gz),
                              MxGradientFloat<Dim>(h >> 8, gx, gy, gz),
                              MxGradientFloat<Dim>(h >> 16, gx, gy, gz)),
                          acc);
        }
        k += 1;
      },
      "MaterialX Perlin noise", -1));
  return (Dim == 3 ? 0.9820f : 0.6616f) * sum;
}

// Fractal noise with an octave count that varies per sample.
template <int Dim, typename Out, typename Float>
Out MxFractalNoise(const Vector<Float, Dim>& p, const Float& octaves,
                   const Float& lacunarity, const Float& diminish,
                   int max_octaves) {
  using Int32 = dr::int32_array_t<Float>;
  using VecD = Vector<Float, Dim>;
  // Widen loop-carried state up front so forward-mode AD never sees a width
  // 1 -> W transition mid-body, and copy AD-enabled scalar invariants so
  // symbolic virtual calls wrap outer AD variables in `Gather` nodes.
  size_t w = dr::width(p, octaves, lacunarity, diminish);
  Int32 max_oct = Int32(dr::round(dr::clip(octaves, 0.0f, Float(max_octaves))));
  Float lac = lacunarity, dim = diminish;
  if constexpr (dr::is_diff_v<Float>) {
    if (dr::grad_enabled(lac)) lac = lac.copy();
    if (dr::grad_enabled(dim)) dim = dim.copy();
  }
  return std::get<1>(WhileLoopWithInvariants(
      std::make_tuple(dr::zeros<Int32>(w), dr::zeros<Out>(w),
                      dr::full<Float>(1.0f, w), p + dr::zeros<Float>(w)),
      std::make_tuple(lac, dim),
      [max_oct](const Int32& i, const auto&...) { return i < max_oct; },
      [](Int32& i, Out& result, Float& amplitude, VecD& p_cur,
         const Float& lac_in, const Float& dim_in) {
        result = dr::fmadd(amplitude, MxPerlinNoise<Dim, Out>(p_cur), result);
        amplitude *= dim_in;
        p_cur *= lac_in;
        i += 1;
      },
      "MaterialX fractal noise", max_octaves));
}

template <int Dim, typename Out, typename Float>
Out MxFractalNoise(const Vector<Float, Dim>& p, int octaves,
                   const Float& lacunarity, const Float& diminish) {
  if (octaves <= 0) return Out(0.0f);
  if (octaves == 1) return MxPerlinNoise<Dim, Out>(p);
  return MxFractalNoise<Dim, Out>(p, Float(octaves), lacunarity, diminish,
                                  octaves);
}

// Returns the cell noise of the cell containing the nearest jittered feature
// point where `cell` is set (a scalar for `Out = Float`), and the distances
// to the three nearest feature points elsewhere, matching
// `mx_worley_noise_*()` in `mx_noise.glsl`. When `DistanceOnly` is true, skips
// `min_delta` tracking and the cell-color lookup.
template <int Dim, typename Out, bool DistanceOnly, typename Float>
Out MxWorleyNoise(
    const Vector<Float, Dim>& p, const Float& jitter,
    [[maybe_unused]] const dr::mask_t<Float>& cell = dr::mask_t<Float>(false)) {
  using Int32 = dr::int32_array_t<Float>;
  using Mask = dr::mask_t<Float>;
  using VecD = Vector<Float, Dim>;
  auto [base, local_pos] = MxFloorFrac(p);

  size_t w = dr::width(p, jitter);
  Float jit = jitter;
  if constexpr (dr::is_diff_v<Float>) {
    if (dr::grad_enabled(jit)) jit = jit.copy();
  }
  VecD bias = dr::fmadd(jit, -0.5f, 0.5f) - local_pos;
  Vector<Int32, Dim> d0(dr::full<Int32>(-1, w));
  auto cond = [](const Vector<Int32, Dim>& d, const auto&...) {
    return d.x() <= 1;
  };
  auto step = [base = base](Vector<Int32, Dim>& d, Out& f_acc,
                            VecD* min_delta_acc, const VecD& b,
                            const Float& j) {
    VecD rnd = MxCellNoise<Dim, VecD, Float>(base + d);
    VecD delta = dr::fmadd(rnd, j, VecD(d) + b);
    Float d2 = dr::squared_norm(delta);
    if constexpr (std::is_same_v<Out, Float>) {
      if constexpr (!DistanceOnly) {
        *min_delta_acc =
            dr::select(d2 < f_acc, dr::detach(delta), *min_delta_acc);
      }
      f_acc = dr::minimum(f_acc, d2);
    } else {
      if constexpr (!DistanceOnly) {
        *min_delta_acc =
            dr::select(d2 < f_acc.x(), dr::detach(delta), *min_delta_acc);
      }
      f_acc = Out(dr::minimum(f_acc.x(), d2),
                  dr::minimum(f_acc.y(), dr::maximum(d2, f_acc.x())),
                  dr::minimum(f_acc.z(), dr::maximum(d2, f_acc.y())));
    }
    if constexpr (Dim == 3) {
      Mask z_wrap = d.z() == 1;
      Mask y_wrap = z_wrap & (d.y() == 1);
      d.z() = dr::select(z_wrap, Int32(-1), d.z() + 1);
      d.y() =
          dr::select(y_wrap, Int32(-1), dr::select(z_wrap, d.y() + 1, d.y()));
      d.x() = dr::select(y_wrap, d.x() + 1, d.x());
    } else {
      Mask y_wrap = d.y() == 1;
      d.y() = dr::select(y_wrap, Int32(-1), d.y() + 1);
      d.x() = dr::select(y_wrap, d.x() + 1, d.x());
    }
  };
  constexpr long long kIters = (Dim == 3) ? 27 : 9;
  if constexpr (DistanceOnly) {
    auto [_, f] = WhileLoopWithInvariants(
        std::make_tuple(d0, Out(dr::full<Float>(1e6f, w))),
        std::make_tuple(bias, jit), cond,
        [step](Vector<Int32, Dim>& d, Out& f_acc, const VecD& b,
               const Float& j) { step(d, f_acc, nullptr, b, j); },
        "MaterialX Worley noise", kIters);
    return dr::safe_sqrt(f);
  } else {
    auto [_, f, min_delta] = WhileLoopWithInvariants(
        std::make_tuple(d0, Out(dr::full<Float>(1e6f, w)), dr::zeros<VecD>(w)),
        std::make_tuple(bias, jit), cond,
        [step](Vector<Int32, Dim>& d, Out& f_acc, VecD& min_delta_acc,
               const VecD& b,
               const Float& j) { step(d, f_acc, &min_delta_acc, b, j); },
        "MaterialX Worley noise", kIters);
    Vector<Int32, Dim> min_cell =
        base + Vector<Int32, Dim>(dr::floor(min_delta + dr::detach(local_pos)));
    return dr::select(cell, MxCellNoise<Dim, Out, Float>(min_cell),
                      dr::safe_sqrt(f));
  }
}

template <typename Float>
Vector<Float, 3> MxCellNoise4Vec3(const Vector<dr::int32_array_t<Float>, 3>& c,
                                  uint32_t w) {
  using UInt32 = dr::uint32_array_t<Float>;
  UInt32 ha(MxHashSeed(5u));
  UInt32 hb = ha + UInt32(c.y()), hc = ha + UInt32(c.z());
  ha += UInt32(c.x());
  MxBjmix(ha, hb, hc);
  ha += w;
  return Vector<Float, 3>(MxBitsTo01<Float>(MxBjfinal(ha, hb, hc)),
                          MxBitsTo01<Float>(MxBjfinal(ha, hb + 1u, hc)),
                          MxBitsTo01<Float>(MxBjfinal(ha, hb + 2u, hc)));
}

template <typename Float>
Vector<Float, 3> MxRotateFlake(const Vector<Float, 3>& p,
                               const Vector<Float, 3>& i) {
  auto [s_theta, c_theta] = dr::sincos(dr::TwoPi<Float> * i.x());
  auto [s_phi, c_phi] = dr::sincos(dr::TwoPi<Float> * i.y());
  Float z = 2.0f * i.z();
  Float r = dr::safe_sqrt(z);
  Float vx = s_phi * r;
  Float vy = c_phi * r;
  Float vz = dr::safe_sqrt(2.0f - z);
  Float sx = vx * c_theta - vy * s_theta;
  Float sy = vx * s_theta + vy * c_theta;
  Float d = dr::dot(Vector<Float, 3>(vx, vy, vz), p);
  return Vector<Float, 3>(sx * d - c_theta * p.x() + s_theta * p.y(),
                          sy * d - s_theta * p.x() - c_theta * p.y(),
                          vz * d - p.z());
}

// Evaluates MaterialX 2D/3D flake noise. Returns `(xi0, xi1, rand, presence)`
// in `[0, 1]`, or zero when no flake is present.
template <bool Is3D, typename Float>
Vector<Float, 4> MxFlake(const Vector<Float, 3>& position, const Float& size,
                         const Float& coverage) {
  using Int32 = dr::int32_array_t<Float>;
  using UInt32 = dr::uint32_array_t<Float>;
  using Mask = dr::mask_t<Float>;
  using ScalarFloat = dr::scalar_t<Float>;
  using Vec3f = Vector<Float, 3>;
  using Vec3i = Vector<Int32, 3>;

  Float det_size = dr::detach(size);
  Vec3f p = MxSafeDiv(dr::detach(position), Vec3f(det_size));
  Float x = dr::clip(dr::detach(coverage), 0.0f, 1.0f);
  Float probability = (x * dr::fmadd(x, -26.19771808f, 26.39663835f)) /
                      dr::horner(x, 118.45082288f, -101.42634862f,
                                 -102.35069432f, 85.53857017f);
  auto [base, local_pos] = MxFloorFrac(p);
  Vec3f local_centered = local_pos - 0.5f;

  const ScalarFloat flake_diameter =
      ScalarFloat(1.5) / dr::sqrt(ScalarFloat(3.0));

  size_t w = dr::width(p, probability);
  auto [_, best_priority, best_cell] = dr::while_loop(
      std::make_tuple(Vec3i(dr::full<Int32>(-1, w)), dr::zeros<Float>(w),
                      dr::zeros<Vec3i>(w)),
      [](const Vec3i& d, const Float&, const Vec3i&) { return d.x() <= 1; },
      [base = base, local_centered = local_centered, probability,
       flake_diameter](Vec3i& d, Float& best_p, Vec3i& best_c) {
        Vec3i cell = base + d;
        Vec3f pp = local_centered - Vec3f(d);
        Mask hit = dr::squared_norm(pp) < ScalarFloat(2.25);
        if (dr::any_or<true>(hit)) {
          hit &= MxCellNoise<3, Float, Float>(cell) <= probability;
        }
        std::tie(best_p, best_c) = dr::if_stmt(
            std::make_tuple(cell, pp, best_p, best_c), hit,
            [flake_diameter](const Vec3i& c, const Vec3f& p_rel,
                             const Float& bp, const Vec3i& bc) {
              UInt32 ha(MxHashSeed(4u));
              UInt32 hb = ha + UInt32(c.y()), hc = ha + UInt32(c.z());
              ha += UInt32(c.x());
              MxBjmix(ha, hb, hc);
              Float priority = MxBitsTo01<Float>(MxBjfinal(ha + 3u, hb, hc));
              Mask ok = priority >= bp;
              if (dr::any_or<true>(ok)) {
                Vec3f rot(MxBitsTo01<Float>(MxBjfinal(ha, hb, hc)),
                          MxBitsTo01<Float>(MxBjfinal(ha + 1u, hb, hc)),
                          MxBitsTo01<Float>(MxBjfinal(ha + 2u, hb, hc)));
                Vec3f pp_rot = MxRotateFlake(p_rel, rot);
                ok &= dr::max(dr::abs(pp_rot)) <= flake_diameter;
                return std::make_tuple(dr::select(ok, priority, bp),
                                       dr::select(ok, c, bc));
              }
              return std::make_tuple(bp, bc);
            },
            [](const Vec3i&, const Vec3f&, const Float& bp, const Vec3i& bc) {
              return std::make_tuple(bp, bc);
            },
            "MaterialX flake cell");
        Mask z_wrap = d.z() == Int32(Is3D ? 1 : 0);
        Mask y_wrap = z_wrap && (d.y() == 1);
        d.z() = dr::select(z_wrap, Int32(-1), d.z() + 1);
        d.y() =
            dr::select(y_wrap, Int32(-1), dr::select(z_wrap, d.y() + 1, d.y()));
        d.x() = dr::select(y_wrap, d.x() + 1, d.x());
      },
      "MaterialX flake", -1);

  Mask has_flake =
      (best_priority > 0.0f) && (probability > 0.0f) && (det_size != 0.0f);
  Vec3f noise(0.0f);
  if (dr::any_or<true>(has_flake)) {
    noise = MxCellNoise4Vec3<Float>(best_cell, 2u);
  }
  return dr::select(
      has_flake,
      Vector<Float, 4>(noise.x(), noise.y(), noise.z(), best_priority),
      Vector<Float, 4>(0.0f));
}

}  // namespace mitsuba::mtlx::detail
