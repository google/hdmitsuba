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

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <mitsuba/render/fwd.h>
#include <pxr/pxr.h>

#include "hdmitsuba/render_buffer.h"

PXR_NAMESPACE_OPEN_SCOPE

struct AovRequest {
  std::string mitsuba_name;
  HdMitsubaRenderBuffer* buffer = nullptr;
  int channel_count = 0;
};

// Denoises the RGB beauty channels of `display_result` using OptiX on CUDA
// variants and OpenImageDenoise on CPU/LLVM/Metal variants, optionally guided
// by `albedo` and `sh_normal` AOVs (from `aov_requests` or emitted directly by
// the integrator in `integrator_aov_names`). On CUDA variants, OptiX also
// performs temporal denoising when `allow_temporal_flow` is true and
// `integrator_aov_names` contains `flow.X`/`flow.Y`.
MI_VARIANT
class Denoiser {
 public:
  using Sensor = mitsuba::Sensor<Float, Spectrum>;
  using TensorXf = typename mitsuba::CoreAliases<Float>::TensorXf;

  Denoiser();
  ~Denoiser();
  Denoiser(Denoiser&&) noexcept;
  Denoiser& operator=(Denoiser&&) noexcept;

  // Returns a denoised beauty tensor (`{H, W, 3}`, or `{H, W, 4}` for
  // single-AOV RGBA OptiX) without mutating `display_result`, or an empty
  // tensor on failure. When `interactive` is true, OIDN uses its faster
  // interactive quality mode.
  TensorXf Denoise(const TensorXf& display_result, const Sensor* sensor,
                   const std::vector<AovRequest>& aov_requests,
                   size_t base_channels,
                   const std::vector<std::string>& integrator_aov_names,
                   bool allow_temporal_flow, bool interactive = false);

  // Clears cached temporal denoising history.
  void Reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

PXR_NAMESPACE_CLOSE_SCOPE
