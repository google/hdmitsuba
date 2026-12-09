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

#include "hdmitsuba/spherical_harmonics.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE

VtVec3fArray RotateShCoefficients(const VtVec3fArray& sh_coeffs, int degree,
                                  const GfQuatf& rotation, bool reflect) {
  if (degree < 0 || degree > kMaxShDegree) {
    throw std::invalid_argument("Unsupported SH degree " +
                                std::to_string(degree));
  }
  const GfQuatd q = GfQuatd(rotation).GetNormalized();
  if (degree == 0 || (!reflect && q.GetImaginary().GetLengthSq() <= 1e-12)) {
    return sh_coeffs;
  }

  // Block-diagonal rotation matrix over all coefficients, built with the
  // Ivanic-Ruedenberg (1996) recurrence in the phase-free real SH basis, where
  // (l, m) has index l * l + l + m and band 1 corresponds to (y, z, x).
  const size_t num_coeffs = static_cast<size_t>(degree + 1) * (degree + 1);
  std::vector<double> rot(num_coeffs * num_coeffs);
  auto M = [&](int l, int m, int n) -> double& {
    return rot[(l * l + l + m) * num_coeffs + (l * l + l + n)];
  };
  M(0, 0, 0) = 1.0;
  const GfVec3d axes[3] = {q.Transform(GfVec3d::XAxis()),
                           q.Transform(GfVec3d::YAxis()),
                           q.Transform(GfVec3d::ZAxis())};
  constexpr int kAxis[3] = {1, 2, 0};
  for (int m = -1; m <= 1; ++m) {
    for (int n = -1; n <= 1; ++n) M(1, m, n) = axes[kAxis[n + 1]][kAxis[m + 1]];
  }

  auto P = [&](int i, int l, int a, int b) {
    if (b == l)
      return M(1, i, 1) * M(l - 1, a, l - 1) - M(1, i, -1) * M(l - 1, a, 1 - l);
    if (b == -l)
      return M(1, i, 1) * M(l - 1, a, 1 - l) + M(1, i, -1) * M(l - 1, a, l - 1);
    return M(1, i, 0) * M(l - 1, a, b);
  };
  auto V = [&](int l, int m, int n) {
    if (m == 0) return P(1, l, 1, n) + P(-1, l, -1, n);
    if (std::abs(m) == 1) return std::sqrt(2.0) * P(m, l, 0, n);
    if (m > 0) return P(1, l, m - 1, n) - P(-1, l, 1 - m, n);
    return P(1, l, m + 1, n) + P(-1, l, -m - 1, n);
  };

  for (int l = 2; l <= degree; ++l) {
    for (int m = -l; m <= l; ++m) {
      const int abs_m = std::abs(m);
      for (int n = -l; n <= l; ++n) {
        const double denom =
            std::abs(n) == l ? 2 * l * (2 * l - 1) : (l + n) * (l - n);
        double val = (m == 0 ? -0.5 : 0.5) *
                     std::sqrt((m == 0 ? 2.0 : 1.0) * (l + abs_m - 1) *
                               (l + abs_m) / denom) *
                     V(l, m, n);
        if (abs_m < l)
          val += std::sqrt((l + m) * (l - m) / denom) * P(0, l, m, n);
        if (m != 0 && abs_m <= l - 2)
          val -= 0.5 * std::sqrt((l - abs_m - 1) * (l - abs_m) / denom) *
                 (m > 0 ? P(1, l, m + 1, n) + P(-1, l, -m - 1, n)
                        : P(1, l, m - 1, n) - P(-1, l, 1 - m, n));
        M(l, m, n) = val;
      }
    }
  }

  // Apply the Condon-Shortley phase (-1)^(m + n) (the parity of an index
  // matches that of m) and the reflection parity (-1)^l, and convert to float
  // once before the per-element loop.
  std::vector<float> mat(rot.size());
  for (int l = 0; l <= degree; ++l) {
    const bool flip = reflect && (l & 1);
    for (int r = l * l; r < (l + 1) * (l + 1); ++r) {
      for (size_t c = 0; c < num_coeffs; ++c) {
        const double v = rot[r * num_coeffs + c];
        mat[r * num_coeffs + c] =
            static_cast<float>((((r + c) & 1) != 0) != flip ? -v : v);
      }
    }
  }

  VtVec3fArray rotated(sh_coeffs.size());
  const size_t count = sh_coeffs.size() / num_coeffs;
  for (size_t s = 0; s < count; ++s) {
    const GfVec3f* src = sh_coeffs.cdata() + s * num_coeffs;
    GfVec3f* dst = rotated.data() + s * num_coeffs;
    for (int l = 0; l <= degree; ++l) {
      for (int r = l * l; r < (l + 1) * (l + 1); ++r) {
        GfVec3f acc(0.0f);
        for (int c = l * l; c < (l + 1) * (l + 1); ++c) {
          acc += mat[r * num_coeffs + c] * src[c];
        }
        dst[r] = acc;
      }
    }
  }
  return rotated;
}

PXR_NAMESPACE_CLOSE_SCOPE
