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

#include "hdmitsuba/render_settings.h"

#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderSettings.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneGlobalsSchema.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/render_delegate.h"

PXR_NAMESPACE_OPEN_SCOPE

HdMitsubaRenderSettings::HdMitsubaRenderSettings(
    const SdfPath& id, HdMitsubaRenderDelegate* render_delegate)
    : HdRenderSettings(id), render_delegate_(render_delegate) {}

void HdMitsubaRenderSettings::Finalize(HdRenderParam* renderParam) {
  render_delegate_->ClearPrimSettings(GetId());
  HdRenderSettings::Finalize(renderParam);
}

void HdMitsubaRenderSettings::_Sync(HdSceneDelegate* sceneDelegate,
                                    HdRenderParam* /*renderParam*/,
                                    const HdDirtyBits* dirtyBits) {
  TF_DEBUG(HDMITSUBA_SYNC).Msg("HdMitsubaRenderSettings::_Sync\n");
  // If the host specifies an active render settings prim path (even if that
  // target prim is currently deactivated), other render settings prims do not
  // apply.
  HdRenderIndex& render_index = sceneDelegate->GetRenderIndex();
  HdSceneIndexBaseRefPtr scene_index = render_index.GetTerminalSceneIndex();
  if (auto active_ds = HdSceneGlobalsSchema::GetFromSceneIndex(scene_index)
                           .GetActiveRenderSettingsPrim()) {
    if (const SdfPath active_path = active_ds->GetTypedValue(0.0f);
        !active_path.IsEmpty() && active_path != GetId()) {
      if (scene_index->GetPrim(active_path).primType !=
          HdPrimTypeTokens->renderSettings) {
        render_delegate_->ClearPrimSettings(GetId());
      }
      return;
    }
  }
  if (*dirtyBits & HdRenderSettings::DirtyNamespacedSettings) {
    render_delegate_->SyncPrimSettings(GetId(), GetNamespacedSettings());
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
