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

#include <pxr/base/gf/quatf.h>
#include <pxr/base/vt/types.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE

// Rotates real SH coefficients (`count * (degree + 1)^2` entries) by `rotation`
// in Dr.Jit's Condon-Shortley `dr::sh_eval` basis, followed by the point
// reflection `d -> -d` if `reflect` (for transforms with negative determinant).
VtVec3fArray RotateShCoefficients(const VtVec3fArray& sh_coeffs, int degree,
                                  const GfQuatf& rotation, bool reflect);

PXR_NAMESPACE_CLOSE_SCOPE
