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

#include "hdmitsuba/metal_interop.h"

#include <cstddef>
#include <utility>

#import <Metal/Metal.h>
#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>
#include <drjit-core/jit.h>
#include <drjit-core/metal.h>
#include <pxr/imaging/hgi/texture.h>
#include <pxr/imaging/hgi/types.h>
#include <pxr/imaging/hgiMetal/hgi.h>
#include <pxr/imaging/hgiMetal/texture.h>
#include <pxr/pxr.h>

#include "hdmitsuba/render_buffer.h"

PXR_NAMESPACE_OPEN_SCOPE

bool SharesMetalDevice(Hgi* hgi) {
  auto* hgi_metal = dynamic_cast<HgiMetal*>(hgi);
  if (hgi_metal == nullptr || !jit_has_backend(JitBackend::Metal)) {
    return false;
  }
  id<MTLDevice> hgi_device = hgi_metal->GetPrimaryDevice();
  id<MTLDevice> jit_device = (__bridge id<MTLDevice>)jit_metal_device_handle();
  return hgi_device != nil && hgi_device == jit_device;
}

void SyncMetalHgiTextures(absl::Span<HdMitsubaRenderBuffer* const> buffers) {
  if (buffers.empty() || !jit_has_backend(JitBackend::Metal)) {
    return;
  }
  struct Copy {
    HdMitsubaRenderBuffer* buffer;
    const void* src;
    HgiTextureHandle dst;
  };
  Hgi* checked_hgi = nullptr;
  bool checked_shares = false;
  HgiMetal* batch_hgi = nullptr;
  absl::InlinedVector<Copy, 8> copies;
  auto flush = [&]() {
    if (copies.empty()) {
      return;
    }
    @autoreleasepool {
      // Commit any pending primary HgiMetal commands before the blit (inside
      // the pool since `CommitPrimaryCommandBuffer` allocates a fresh
      // autoreleased command buffer), then run on HgiMetal's own queue so
      // Metal orders the writes strictly after any prior frame's reads or
      // in-place draws on the destination textures.
      batch_hgi->CommitPrimaryCommandBuffer(HgiMetal::CommitCommandBuffer_NoWait);
      id<MTLCommandBuffer> command_buffer = [batch_hgi->GetQueue() commandBuffer];
      id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
      if (command_buffer != nil && blit != nil) {
        absl::InlinedVector<HdMitsubaRenderBuffer*, 8> blitted;
        for (const Copy& copy : copies) {
          size_t offset = 0;
          id<MTLBuffer> buffer =
              (__bridge id<MTLBuffer>)jit_metal_lookup_buffer(const_cast<void*>(copy.src), &offset);
          id<MTLTexture> dst_texture =
              static_cast<HgiMetalTexture*>(copy.dst.Get())->GetTextureId();
          if (buffer == nil || dst_texture == nil) {
            continue;
          }
          const HgiTextureDesc& desc = copy.dst->GetDescriptor();
          const NSUInteger width = desc.dimensions[0];
          const NSUInteger height = desc.dimensions[1];
          const NSUInteger row_bytes = width * HgiGetDataSizeOfFormat(desc.format);
          [blit copyFromBuffer:buffer
                     sourceOffset:offset
                sourceBytesPerRow:row_bytes
              sourceBytesPerImage:row_bytes * height
                       sourceSize:MTLSizeMake(width, height, 1)
                        toTexture:dst_texture
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
          blitted.push_back(copy.buffer);
        }
        [blit endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        for (HdMitsubaRenderBuffer* buffer : blitted) {
          buffer->MarkTextureValid();
        }
      }
    }
    copies.clear();
  };
  for (HdMitsubaRenderBuffer* buffer : buffers) {
    const void* src = buffer->GetMetalPixels();
    Hgi* hgi = buffer->GetHgi();
    if (src == nullptr || hgi == nullptr) {
      continue;
    }
    if (hgi != checked_hgi) {
      checked_hgi = hgi;
      checked_shares = SharesMetalDevice(hgi);
    }
    if (!checked_shares) {
      continue;
    }
    if (HgiTextureHandle texture = buffer->PrepareTexture()) {
      auto* hgi_metal = static_cast<HgiMetal*>(hgi);
      if (hgi_metal != batch_hgi) {
        flush();
        batch_hgi = hgi_metal;
      }
      copies.push_back({buffer, src, std::move(texture)});
    }
  }
  flush();
}

PXR_NAMESPACE_CLOSE_SCOPE
