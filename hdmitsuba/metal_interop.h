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

#include <absl/types/span.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdMitsubaRenderBuffer;
class Hgi;

// Returns whether `hgi` is an `HgiMetal` on the same `MTLDevice` as Dr.Jit's
// Metal backend, so that Dr.Jit's allocations can be blitted into its textures.
#if defined(__APPLE__)
bool SharesMetalDevice(Hgi* hgi);

// Copies each buffer's valid Dr.Jit Metal pixels into its requested Hgi
// texture on `HgiMetal`'s command queue and waits for completion. Callers must
// synchronize Dr.Jit first so pixel writes have completed.
void SyncMetalHgiTextures(absl::Span<HdMitsubaRenderBuffer* const> buffers);
#else
inline bool SharesMetalDevice(Hgi* /*hgi*/) { return false; }

inline void SyncMetalHgiTextures(
    absl::Span<HdMitsubaRenderBuffer* const> /*buffers*/) {}
#endif

PXR_NAMESPACE_CLOSE_SCOPE
