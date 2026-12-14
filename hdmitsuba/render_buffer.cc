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

#include <cstddef>
#include <cstring>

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
  // caller maps it. Keep any existing Dr.Jit shared buffer to be reused or
  // freed on the render thread (Allocate may run on a parallel Hydra sync
  // thread).
  host_buffer_.clear();
  shared_valid_ = false;
  texture_valid_ = false;
  return true;
}

void* HdMitsubaRenderBuffer::PrepareHostBuffer(bool zero_fill) {
  FreeSharedBuffer();
  texture_valid_ = false;
  if (byte_size_ == 0) {
    return nullptr;
  }
  if (host_buffer_.size() != byte_size_) {
    host_buffer_.assign(byte_size_, 0);
  } else if (zero_fill) {
    std::memset(host_buffer_.data(), 0, byte_size_);
  }
  return host_buffer_.data();
}

void* HdMitsubaRenderBuffer::PrepareSharedBuffer(JitBackend backend) {
  host_buffer_.clear();
  host_buffer_.shrink_to_fit();
  if (byte_size_ == 0) {
    FreeSharedBuffer();
    return nullptr;
  }
  if (shared_ptr_ != nullptr && shared_backend_ == backend &&
      shared_size_ == byte_size_) {
    shared_valid_ = true;
    return shared_ptr_;
  }
  // PerformBatchedCopy immediately enqueues jit_memcpy_async + dr::sync_thread
  // on `backend`, draining any deferred free; flush eagerly only when switching
  // GPU backends.
  FreeSharedBuffer(/*flush=*/shared_backend_ != backend);
  shared_ptr_ = jit_malloc(backend, byte_size_, /*shared=*/1);
  shared_backend_ = backend;
  shared_size_ = byte_size_;
  shared_valid_ = true;
  return shared_ptr_;
}

void* HdMitsubaRenderBuffer::Map() {
  mapped_ = true;
  if (shared_valid_ && shared_ptr_ != nullptr) {
    return shared_ptr_;
  }
  if (byte_size_ == 0) {
    return nullptr;
  }
  if (host_buffer_.size() != byte_size_) {
    host_buffer_.assign(byte_size_, 0);
  }
  return host_buffer_.data();
}

void HdMitsubaRenderBuffer::Unmap() { mapped_ = false; }

void HdMitsubaRenderBuffer::Resolve() {
  // No-op for non-multisampled buffers.
}

bool HdMitsubaRenderBuffer::IsConverged() const { return converged_; }

VtValue HdMitsubaRenderBuffer::GetResource(bool /*multiSampled*/) const {
  if (hgi_ == nullptr) {
    return VtValue();
  }
  texture_requested_ = true;
  return texture_valid_ ? VtValue(texture_) : VtValue();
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

void HdMitsubaRenderBuffer::FreeSharedBuffer(bool flush) {
  if (shared_ptr_ != nullptr) {
    if (jit_has_backend(shared_backend_)) {
      try {
        // `jit_free` drops shared allocations (leaking them) when the calling
        // thread has no Dr.Jit thread state for `shared_backend_`, and defers
        // returning them to Dr.Jit's pool until a command buffer/stream sync.
        if (flush && shared_backend_ == JitBackend::Metal) {
          // Metal only drains `free_later` on sync when a command buffer has
          // been committed (`metal_last_cb != nullptr`); commit an empty one
          // before freeing so `jit_sync_thread()` releases synchronously.
          jit_enqueue_host_func(JitBackend::Metal, [](void*) {}, nullptr);
          jit_flush_thread();
          jit_free(shared_ptr_);
          jit_sync_thread();
        } else {
          (void)jit_scope(shared_backend_);
          jit_free(shared_ptr_);
          if (flush) {
            jit_sync_thread();
          }
        }
      } catch (...) {
      }
    }
    shared_ptr_ = nullptr;
    shared_backend_ = JitBackend::None;
    shared_size_ = 0;
    shared_valid_ = false;
  }
}

void HdMitsubaRenderBuffer::_Deallocate() {
  FreeSharedBuffer();
  DestroyTexture();
  host_buffer_.clear();
  host_buffer_.shrink_to_fit();
  width_ = 0;
  height_ = 0;
  format_ = HdFormatInvalid;
  byte_size_ = 0;
  mapped_ = false;
  converged_ = false;
}

PXR_NAMESPACE_CLOSE_SCOPE
