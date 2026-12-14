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

#include "hdmitsuba/render_buffer.h"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>

#include <drjit-core/jit.h>
#include <pxr/base/gf/vec3i.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hgi/enums.h>
#include <pxr/imaging/hgi/hgi.h>
#include <pxr/imaging/hgi/texture.h>
#include <pxr/imaging/hgi/types.h>
#include <pxr/pxr.h>

#include "hdmitsuba/debug_codes.h"

PXR_NAMESPACE_OPEN_SCOPE

HdMitsubaRenderBuffer::HdMitsubaRenderBuffer(const SdfPath& id, Hgi* hgi)
    : HdRenderBuffer(id), hgi_(hgi) {}

HdMitsubaRenderBuffer::~HdMitsubaRenderBuffer() { _Deallocate(); }

bool HdMitsubaRenderBuffer::Allocate(const GfVec3i& dimensions, HdFormat format,
                                     bool multiSampled) {
  TF_DEBUG(HDMITSUBA_LIFECYCLE)
      .Msg("Allocate: %d x %d x %d format: %d (multisampled: %d)\n",
           dimensions[0], dimensions[1], dimensions[2], format, multiSampled);

  if (dimensions[0] <= 0 || dimensions[1] <= 0 || dimensions[2] != 1) {
    TF_CODING_ERROR("Invalid dimensions %s for render buffer %s",
                    TfStringify(dimensions).c_str(), GetId().GetText());
    return false;
  }

  size_t format_size = HdDataSizeOfFormat(format);
  if (format_size == 0) {
    TF_CODING_ERROR("Invalid format %s for render buffer %s",
                    TfStringify(format).c_str(), GetId().GetText());
    return false;
  }

  if (multiSampled) {
    TF_WARN("Multisampled render buffers are not supported.");
  }

  width_ = dimensions[0];
  height_ = dimensions[1];
  format_ = format;
  byte_size_ = static_cast<size_t>(width_) * height_ * format_size;
  mapped_ = false;
  converged_ = false;
  // Defer allocation/zeroing until either a render writes the buffer or a
  // caller maps it. Keep any existing pixel storage to be reused or freed on
  // the render thread (Allocate may run on a parallel Hydra sync thread).
  pixels_valid_ = false;
  texture_valid_ = false;
  return true;
}

void* HdMitsubaRenderBuffer::PrepareHostBuffer(bool zero_fill) {
  return PreparePixels(JitBackend::None, zero_fill);
}

void* HdMitsubaRenderBuffer::PrepareSharedBuffer(JitBackend backend) {
  return PreparePixels(backend, /*zero_fill=*/false);
}

void* HdMitsubaRenderBuffer::PreparePixels(JitBackend backend, bool zero_fill) {
  texture_valid_ = false;
  pixels_valid_ = false;
  if (byte_size_ == 0) {
    pixels_.reset();
    pixels_backend_ = JitBackend::None;
    pixels_size_ = 0;
    return nullptr;
  }
  // Write into fresh storage while a `GetResource()` caller holds the pixels.
  const long refs = pixels_.use_count();
  if (refs == 1) {
    // Pair with the releasing thread's acq_rel decrement before reusing or
    // freeing `pixels_`.
    std::atomic_thread_fence(std::memory_order_acquire);
  }
  if (refs != 1 || pixels_backend_ != backend || pixels_size_ != byte_size_) {
    pixels_.reset();
    pixels_backend_ = JitBackend::None;
    pixels_size_ = 0;
    if (backend == JitBackend::None) {
      pixels_.reset(new uint8_t[byte_size_]);
    } else {
      pixels_.reset(
          static_cast<uint8_t*>(jit_malloc(backend, byte_size_, /*shared=*/1)),
          [backend](uint8_t* ptr) {
            // May run after this buffer is gone (or Dr.Jit shut down), on
            // whichever thread drops the last reference (including from
            // `noexcept` destructors). `jit_free` leaks shared allocations on
            // threads without a Dr.Jit thread state for `backend`, and only
            // returns them to Dr.Jit's pool on a later sync, which Metal skips
            // until a command buffer was committed.
            try {
              if (!jit_has_backend(backend)) {
                return;
              }
              if (backend == JitBackend::Metal) {
                jit_enqueue_host_func(JitBackend::Metal, [](void*) {}, nullptr);
                jit_flush_thread();
              } else {
                (void)jit_scope(backend);
              }
              jit_free(ptr);
              jit_sync_thread();
            } catch (...) {
            }
          });
    }
    pixels_backend_ = backend;
    pixels_size_ = byte_size_;
  }
  if (zero_fill) {
    std::memset(pixels_.get(), 0, byte_size_);
  }
  pixels_valid_ = true;
  return pixels_.get();
}

void* HdMitsubaRenderBuffer::Map() {
  mapped_ = true;
  return pixels_valid_ ? pixels_.get() : PrepareHostBuffer(/*zero_fill=*/true);
}

void HdMitsubaRenderBuffer::Unmap() { mapped_ = false; }

void HdMitsubaRenderBuffer::Resolve() {
  // No-op for non-multisampled buffers.
}

bool HdMitsubaRenderBuffer::IsConverged() const { return converged_; }

VtValue HdMitsubaRenderBuffer::GetResource(bool /*multiSampled*/) const {
  if (hgi_ != nullptr) {
    texture_requested_ = true;
    return texture_valid_ ? VtValue(texture_) : VtValue();
  }
  return pixels_valid_ ? VtValue(pixels_) : VtValue();
}

HgiTextureHandle HdMitsubaRenderBuffer::PrepareTexture() {
  const HgiFormat format = format_ == HdFormatFloat32Vec4 ? HgiFormatFloat32Vec4
                           : format_ == HdFormatFloat16Vec4
                               ? HgiFormatFloat16Vec4
                               : HgiFormatInvalid;
  if (hgi_ == nullptr || !texture_requested_ || width_ == 0 || height_ == 0 ||
      format == HgiFormatInvalid) {
    DestroyTexture();
    return {};
  }
  const GfVec3i dimensions(width_, height_, 1);
  if (!texture_ || texture_->GetDescriptor().format != format ||
      texture_->GetDescriptor().dimensions != dimensions) {
    DestroyTexture();
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg("Creating Hgi texture for render buffer %s\n", GetId().GetText());
    HgiTextureDesc desc;
    desc.debugName = GetId().GetString();
    desc.usage = HgiTextureUsageBitsColorTarget | HgiTextureUsageBitsShaderRead;
    desc.format = format;
    desc.dimensions = dimensions;
    texture_ = hgi_->CreateTexture(desc);
    if (!texture_ || texture_->GetRawResource() == 0) {
      DestroyTexture();
      return {};
    }
  }
  texture_valid_ = false;
  return texture_;
}

void HdMitsubaRenderBuffer::DestroyTexture() {
  if (texture_) {
    hgi_->DestroyTexture(&texture_);
  }
  texture_valid_ = false;
}

void HdMitsubaRenderBuffer::_Deallocate() {
  pixels_.reset();
  pixels_backend_ = JitBackend::None;
  pixels_size_ = 0;
  pixels_valid_ = false;
  DestroyTexture();
  width_ = 0;
  height_ = 0;
  format_ = HdFormatInvalid;
  byte_size_ = 0;
  mapped_ = false;
  converged_ = false;
}

PXR_NAMESPACE_CLOSE_SCOPE
