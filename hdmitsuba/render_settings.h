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

#include <pxr/imaging/hd/bprim.h>
#include <pxr/imaging/hd/renderSettings.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdMitsubaRenderDelegate;

class HdMitsubaRenderSettings final : public HdRenderSettings {
 public:
  HdMitsubaRenderSettings(const SdfPath& id,
                          HdMitsubaRenderDelegate* render_delegate);
  ~HdMitsubaRenderSettings() override = default;

  void Finalize(HdRenderParam* renderParam) override;

 protected:
  void _Sync(HdSceneDelegate* sceneDelegate, HdRenderParam* renderParam,
             const HdDirtyBits* dirtyBits) override;

 private:
  HdMitsubaRenderDelegate* render_delegate_;
};

PXR_NAMESPACE_CLOSE_SCOPE
