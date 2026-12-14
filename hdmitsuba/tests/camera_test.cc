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

#include "hdmitsuba/camera.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

#include <drjit-core/jit.h>
#include <drjit/jit.h>
#include <drjit/matrix.h>
#include <drjit/tensor.h>
#include <gtest/gtest.h>
#include <mitsuba/core/fwd.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/render/scene.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec3i.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/aov.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/driver.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/rprimCollection.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hgi/blitCmds.h>
#include <pxr/imaging/hgi/blitCmdsOps.h>
#include <pxr/imaging/hgi/enums.h>
#include <pxr/imaging/hgi/hgi.h>
#include <pxr/imaging/hgi/texture.h>
#include <pxr/imaging/hgi/tokens.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/common.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usdImaging/usdImaging/delegate.h>

#include "hdmitsuba/framebuffer.h"
#include "hdmitsuba/mesh.h"
#include "hdmitsuba/metal_interop.h"
#include "hdmitsuba/render_buffer.h"
#include "hdmitsuba/render_delegate.h"
#include "hdmitsuba/render_pass.h"
#include "hdmitsuba/scene_manager.h"
#include "hdmitsuba/tests/test_util.h"
#include "hdmitsuba/traversal.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

constexpr float kTolerance = 1e-6f;

using Float = float;
using Scene = mitsuba::Scene<Float, mitsuba::Color<Float, 3>>;
static MitsubaStaticState<Scene> global_static_state;

TEST(HdMitsubaCameraTest, Sync) {
  using ScalarFloat = float;

  // Create a camera prim in the USD stage.
  UsdStageRefPtr stage = UsdStage::CreateInMemory();
  SdfPath camera_path("/World/camera");
  UsdGeomCamera camera = UsdGeomCamera::Define(stage, camera_path);
  camera.GetProjectionAttr().Set(UsdGeomTokens->perspective);
  camera.GetFocalLengthAttr().Set(50.0f);
  camera.GetHorizontalApertureAttr().Set(36.0f);
  camera.GetVerticalApertureAttr().Set(24.0f);
  camera.GetClippingRangeAttr().Set(GfVec2f(0.5f, 50.0f));

  // Create a scene delegate and populate it with the camera prim.
  auto [render_delegate, render_index, scene_delegate, scene_manager,
        render_param] = CreateRenderDelegateStateObjects<Scene>();

  scene_delegate->Populate(stage->GetPseudoRoot());

  // Check camera sync/conversion.
  HdMitsubaCamera mitsuba_camera(camera_path);

  HdDirtyBits dirty_bits = HdCamera::DirtyBits::AllDirty;

  mitsuba_camera.Sync(scene_delegate.get(), render_param, &dirty_bits);
  EXPECT_EQ(dirty_bits, HdChangeTracker::Clean);

  scene_manager->CommitResources();  // Creates the scene.

  Scene* scene = dynamic_cast<Scene*>(scene_manager->GetScene());
  EXPECT_NE(scene, nullptr);
  EXPECT_EQ(scene->sensors().size(), 1);
  EXPECT_EQ(scene->sensors()[0]->class_name(), "PerspectiveCamera");
  EXPECT_EQ(scene->sensors()[0]->id(), "/World/camera");
  TraversalCallback cb;
  scene->traverse(&cb);

  Float* value = cb.get<Float>("/World/camera.x_fov");
  EXPECT_EQ(*value, 39.5977554f);
  ScalarFloat* near_clip = cb.get<ScalarFloat>("/World/camera.near_clip");
  EXPECT_EQ(*near_clip, 0.5f);
  ScalarFloat* far_clip = cb.get<ScalarFloat>("/World/camera.far_clip");
  EXPECT_EQ(*far_clip, 50.0f);

  mitsuba::AffineTransform<mitsuba::Point<Float, 3>> transform =
      scene->sensors()[0]->world_transform();
  drjit::Matrix<Float, 4> matrix = transform.matrix;
  constexpr float kExpected[4][4] = {
      {-1.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, -1.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 1.0f},
  };
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      EXPECT_NEAR(matrix[r][c], kExpected[r][c], kTolerance);
    }
  }
  scene_delegate.reset();
  render_index.reset();
  render_delegate.reset();
}

struct ShapeOnlyTensor {
  std::array<size_t, 3> dims;
  const std::array<size_t, 3>& shape() const { return dims; }
};

TEST(FramebufferCopyTest, BroadcastsLuminanceAndLuminanceAlphaToColor) {
  // 1x2 source buffers (height=2, width=1) also verify vertical flip.
  const float y_src[] = {0.25f, 0.75f};
  const float ya_src[] = {0.2f, 0.4f, 0.8f, 0.6f};
  const ShapeOnlyTensor y_tensor{{2, 1, 1}};
  const ShapeOnlyTensor ya_tensor{{2, 1, 2}};

  auto copy_and_read = [](const float* src, const ShapeOnlyTensor& tensor,
                          int channels, HdFormat format) {
    HdMitsubaRenderBuffer buffer(SdfPath("/color"));
    EXPECT_TRUE(
        buffer.Allocate(GfVec3i(1, 2, 1), format, /*multiSampled=*/false));
    CopyFromHostToRenderBuffer(&buffer, src, tensor, /*src_offset=*/0,
                               channels);
    const auto* mapped = static_cast<const float*>(buffer.Map());
    std::vector<float> out(mapped, mapped + 2 * HdGetComponentCount(format));
    buffer.Unmap();
    return out;
  };

  EXPECT_EQ(copy_and_read(y_src, y_tensor, 1, HdFormatFloat32Vec3),
            (std::vector<float>{0.75f, 0.75f, 0.75f, 0.25f, 0.25f, 0.25f}));
  EXPECT_EQ(copy_and_read(y_src, y_tensor, 1, HdFormatFloat32Vec4),
            (std::vector<float>{0.75f, 0.75f, 0.75f, 1.0f, 0.25f, 0.25f, 0.25f,
                                1.0f}));
  EXPECT_EQ(copy_and_read(ya_src, ya_tensor, 2, HdFormatFloat32Vec3),
            (std::vector<float>{0.8f, 0.8f, 0.8f, 0.2f, 0.2f, 0.2f}));
  EXPECT_EQ(
      copy_and_read(ya_src, ya_tensor, 2, HdFormatFloat32Vec4),
      (std::vector<float>{0.8f, 0.8f, 0.8f, 0.6f, 0.2f, 0.2f, 0.2f, 0.4f}));
}

TEST(FramebufferCopyTest, MapAfterAllocateReturnsZeros) {
  HdMitsubaRenderBuffer buffer(SdfPath("/zero"));
  ASSERT_TRUE(buffer.Allocate(GfVec3i(2, 2, 1), HdFormatFloat32Vec4,
                              /*multiSampled=*/false));
  const auto* ptr = static_cast<const float*>(buffer.Map());
  EXPECT_EQ(std::vector<float>(ptr, ptr + 16), std::vector<float>(16, 0.0f));
  buffer.Unmap();
}

TEST(FramebufferCopyTest, UpscalingNearestNeighbor) {
  // Cropped 2x2 -> 4x4 inside 6x6 RGBA with vertical flip and strided alpha.
  const float rgb[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const float rgba[] = {0, 0, 0, .1f, 0, 0, 0, .2f, 0, 0, 0, .3f, 0, 0, 0, .4f};
  HdMitsubaRenderBuffer buf(SdfPath("/up_crop"));
  ASSERT_TRUE(buf.Allocate(GfVec3i(6, 6, 1), HdFormatFloat32Vec4, false));
  CopyFromHostToRenderBuffer(&buf, rgb, ShapeOnlyTensor{{2, 2, 3}}, 0, 3,
                             GfRect2i(GfVec2i(1, 1), 4, 4), rgba + 3, 4);
  const auto* out = static_cast<const float*>(buf.Map());
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 6; ++x) {
      const float* dp = out + (y * 6 + x) * 4;
      if (x < 1 || x >= 5 || y < 1 || y >= 5) {
        EXPECT_EQ(dp[0], 0.0f);
        EXPECT_EQ(dp[3], 0.0f);
      } else {
        const int idx = ((y < 3) ? 1 : 0) * 2 + ((x < 3) ? 0 : 1);
        EXPECT_EQ(dp[0], rgb[idx * 3]);
        EXPECT_EQ(dp[2], rgb[idx * 3 + 2]);
        EXPECT_EQ(dp[3], rgba[idx * 4 + 3]);
      }
    }
  }
  buf.Unmap();

  // Odd-width integer upscaling (2x1 -> 5x2): x={0,1,2}->3, x={3,4}->7.
  const float int_src[] = {3.f, 7.f};
  HdMitsubaRenderBuffer int_buf(SdfPath("/up_int"));
  ASSERT_TRUE(int_buf.Allocate(GfVec3i(5, 2, 1), HdFormatInt32, false));
  CopyFromHostToRenderBuffer(&int_buf, int_src, ShapeOnlyTensor{{1, 2, 1}}, 0,
                             1);
  const auto* iout = static_cast<const int32_t*>(int_buf.Map());
  EXPECT_EQ(std::vector<int32_t>(iout, iout + 10),
            (std::vector<int32_t>{3, 3, 3, 7, 7, 3, 3, 3, 7, 7}));
  int_buf.Unmap();
}

template <typename Float, typename TensorFloat>
void VerifyBatchedFloat16AndErrors() {
  // 2 rows x 3 cols x 3 channels (exercises width > 1 row-stride in flat_copy).
  const std::array<float, 18> src = {
      -0.25f, 0.5f,  1.5f, 1.0f,  2.0f,  3.0f, 4.0f, 5.0f, 6.0f,
      0.0f,   0.25f, 1.0f, -1.0f, -0.5f, 0.0f, 7.0f, 8.0f, 9.0f,
  };
  const std::array<size_t, 3> shape = {2, 3, 3};
  drjit::Tensor<TensorFloat> tensor(
      drjit::load<TensorFloat>(src.data(), src.size()), 3, shape.data());

  HdMitsubaRenderBuffer f16(SdfPath("/f16"));
  HdMitsubaRenderBuffer f16_rgb(SdfPath("/f16_rgb"));
  HdMitsubaRenderBuffer bad_size(SdfPath("/bad_size"));
  HdMitsubaRenderBuffer bad_fmt(SdfPath("/bad_fmt"));
  HdMitsubaRenderBuffer bad_int(SdfPath("/bad_int"));
  ASSERT_TRUE(f16.Allocate(GfVec3i(3, 2, 1), HdFormatFloat16Vec4, false));
  ASSERT_TRUE(f16_rgb.Allocate(GfVec3i(3, 2, 1), HdFormatFloat16Vec3, false));
  ASSERT_TRUE(bad_size.Allocate(GfVec3i(4, 3, 1), HdFormatFloat16Vec3, false));
  ASSERT_TRUE(bad_fmt.Allocate(GfVec3i(3, 2, 1), HdFormatUNorm8Vec4, false));
  ASSERT_TRUE(bad_int.Allocate(GfVec3i(3, 2, 1), HdFormatInt32Vec4, false));

  TfErrorMark mark;
  PerformBatchedCopy<Float>(tensor, {{&f16, 0, 3},
                                     {&f16_rgb, 0, 3},
                                     {&bad_size, 0, 3},
                                     {&bad_fmt, 0, 3},
                                     {&bad_int, 0, 3}});
  EXPECT_EQ(std::distance(mark.begin(), mark.end()), 3);
  mark.Clear();

  const auto* fh = static_cast<const GfHalf*>(f16.Map());
  EXPECT_EQ((std::vector<GfHalf>(fh, fh + 24)),
            (std::vector<GfHalf>{
                0.0f, 0.25f, 1.0f, 1.0f, -1.0f,  -0.5f, 0.0f, 1.0f,
                7.0f, 8.0f,  9.0f, 1.0f, -0.25f, 0.5f,  1.5f, 1.0f,
                1.0f, 2.0f,  3.0f, 1.0f, 4.0f,   5.0f,  6.0f, 1.0f,
            }));
  f16.Unmap();
  const auto* rgb = static_cast<const GfHalf*>(f16_rgb.Map());
  const std::vector<GfHalf> expected_rgb = {
      0.0f,   0.25f, 1.0f, -1.0f, -0.5f, 0.0f, 7.0f, 8.0f, 9.0f,
      -0.25f, 0.5f,  1.5f, 1.0f,  2.0f,  3.0f, 4.0f, 5.0f, 6.0f,
  };
  EXPECT_EQ(std::vector<GfHalf>(rgb, rgb + 18), expected_rgb);
  f16_rgb.Unmap();
}

TEST(FramebufferCopyTest, Float16CropAndErrorSafety) {
  VerifyBatchedFloat16AndErrors<float, drjit::DynamicArray<float>>();
  jit_init(1u << static_cast<uint32_t>(JitBackend::Metal));
  if (jit_has_backend(JitBackend::Metal)) {
    VerifyBatchedFloat16AndErrors<drjit::MetalArray<float>,
                                  drjit::MetalArray<float>>();
  }
  jit_init(1u << static_cast<uint32_t>(JitBackend::CUDA));
  if (jit_has_backend(JitBackend::CUDA)) {
    VerifyBatchedFloat16AndErrors<drjit::CUDAArray<float>,
                                  drjit::CUDAArray<float>>();
  }

  // Overscan clamping, disjoint zero-fill, and oversized tensor error safety.
  const auto clamped =
      detail::ResolveCropRect(GfRect2i(GfVec2i(-4, -2), GfVec2i(3, 5)), 8, 8);
  EXPECT_EQ((std::array<size_t, 4>{clamped.x, clamped.y, clamped.w, clamped.h}),
            (std::array<size_t, 4>{0, 0, 4, 6}));

  // Unallocated render buffers return null from Map() and empty GetResource().
  HdMitsubaRenderBuffer unalloc(SdfPath("/unalloc"));
  EXPECT_EQ(unalloc.Map(), nullptr);
  unalloc.Unmap();
  EXPECT_TRUE(unalloc.GetResource(false).IsEmpty());

  HdMitsubaRenderBuffer buf(SdfPath("/buf"));
  ASSERT_TRUE(buf.Allocate(GfVec3i(2, 2, 1), HdFormatFloat32, false));
  const float fill[] = {1.f, 2.f, 3.f, 4.f};
  CopyFromHostToRenderBuffer(&buf, fill, ShapeOnlyTensor{{2, 2, 1}}, 0, 1);
  TfErrorMark mark;
  CopyFromHostToRenderBuffer(&buf, fill, ShapeOnlyTensor{{2, 2, 1}}, 0, 1,
                             GfRect2i(GfVec2i(10, 10), GfVec2i(12, 12)));
  EXPECT_TRUE(mark.IsClean());
  const auto* out = static_cast<const float*>(buf.Map());
  EXPECT_EQ(std::vector<float>(out, out + 4), std::vector<float>(4, 0.0f));
  buf.Unmap();

  std::vector<float> big(16, 1.0f);
  CopyFromHostToRenderBuffer(&buf, big.data(), ShapeOnlyTensor{{4, 4, 1}}, 0,
                             1);
  EXPECT_FALSE(mark.IsClean());
  mark.Clear();
}

#if defined(__APPLE__)
TEST(FramebufferCopyTest, MetalCopiesIntoRequestedHgiTexture) {
  jit_init(1u << static_cast<uint32_t>(JitBackend::Metal));
  HgiUniquePtr hgi = Hgi::CreatePlatformDefaultHgi();
  if (!jit_has_backend(JitBackend::Metal) || !SharesMetalDevice(hgi.get())) {
    GTEST_SKIP() << "Requires a Metal device shared by Dr.Jit and Hgi.";
  }
  using Float = drjit::MetalArray<float>;

  // Exercise SetDrivers() -> CreateBprim() plumbing.
  HdMitsubaRenderDelegate delegate;
  HdDriver hgi_driver{HgiTokens->renderDriver, VtValue(hgi.get())};
  delegate.SetDrivers({&hgi_driver});
  auto* buf = static_cast<HdMitsubaRenderBuffer*>(
      delegate.CreateBprim(HdPrimTypeTokens->renderBuffer, SdfPath("/color")));
  ASSERT_NE(buf, nullptr);
  EXPECT_EQ(buf->GetHgi(), hgi.get());
  ASSERT_TRUE(buf->Allocate(GfVec3i(3, 2, 1), HdFormatFloat32Vec4, false));

  auto read_texture = [&](HgiTextureHandle tex, void* dst, size_t byte_size) {
    HgiTextureGpuToCpuOp op;
    op.gpuSourceTexture = tex;
    op.cpuDestinationBuffer = dst;
    op.destinationBufferByteSize = byte_size;
    HgiBlitCmdsUniquePtr blit = hgi->CreateBlitCmds();
    blit->CopyTextureGpuToCpu(op);
    hgi->SubmitCmds(blit.get(), HgiSubmitWaitTypeWaitUntilCompleted);
  };

  // 2 rows x 3 cols x 4 channels (exercises width > 1 sourceBytesPerRow).
  std::array<float, 24> src;
  std::iota(src.begin(), src.end(), 1.0f);
  const std::array<size_t, 3> shape = {2, 3, 4};
  const drjit::Tensor<Float> tensor(drjit::load<Float>(src.data(), src.size()),
                                    3, shape.data());

  // First frame before any GetResource() call: no texture yet, and an Hgi-bound
  // buffer returns empty VtValue() (never a private shared_ptr).
  PerformBatchedCopy<Float>(tensor, {{buf, 0, 4}});
  EXPECT_TRUE(buf->GetResource(false).IsEmpty());

  // Second frame writes the requested Hgi texture.
  PerformBatchedCopy<Float>(tensor, {{buf, 0, 4}});
  const VtValue resource = buf->GetResource(false);
  ASSERT_TRUE(resource.IsHolding<HgiTextureHandle>());
  HgiTextureHandle tex = resource.UncheckedGet<HgiTextureHandle>();

  std::array<float, 24> pixels{};
  read_texture(tex, pixels.data(), sizeof(pixels));
  // Rows are stored bottom-up, preserving horizontal order within each row.
  std::array<float, 24> expected;
  std::copy(src.begin() + 12, src.end(), expected.begin());
  std::copy(src.begin(), src.begin() + 12, expected.begin() + 12);
  EXPECT_EQ(pixels, expected);
  const auto* mapped = static_cast<const float*>(buf->Map());
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), mapped));
  buf->Unmap();

  // Simulate downstream Hdx task mutating the texture in-place; converged-frame
  // SyncMetalHgiTextures restores the clean pixels from the shared buffer.
  std::array<float, 24> dirty{};
  dirty.fill(-99.0f);
  {
    HgiTextureCpuToGpuOp upload;
    upload.cpuSourceBuffer = dirty.data();
    upload.bufferByteSize = sizeof(dirty);
    upload.gpuDestinationTexture = tex;
    HgiBlitCmdsUniquePtr blit = hgi->CreateBlitCmds();
    blit->CopyTextureCpuToGpu(upload);
    hgi->SubmitCmds(blit.get(), HgiSubmitWaitTypeNoWait);
  }
  SyncMetalHgiTextures({buf});
  pixels.fill(0.0f);
  read_texture(tex, pixels.data(), sizeof(pixels));
  EXPECT_EQ(pixels, expected);

  // Resize + Float16Vec4 format transition recreates the texture.
  ASSERT_TRUE(buf->Allocate(GfVec3i(2, 2, 1), HdFormatFloat16Vec4, false));
  const std::array<float, 16> src16 = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
  };
  const std::array<size_t, 3> shape16 = {2, 2, 4};
  const drjit::Tensor<Float> tensor16(
      drjit::load<Float>(src16.data(), src16.size()), 3, shape16.data());
  PerformBatchedCopy<Float>(tensor16, {{buf, 0, 4}});
  const VtValue res16 = buf->GetResource(false);
  ASSERT_TRUE(res16.IsHolding<HgiTextureHandle>());
  std::array<GfHalf, 16> half_pixels{};
  read_texture(res16.UncheckedGet<HgiTextureHandle>(), half_pixels.data(),
               sizeof(half_pixels));
  const std::array<GfHalf, 16> expected16 = {
      9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8,
  };
  EXPECT_EQ(half_pixels, expected16);

  // CPU fallback invalidates the Hgi texture.
  buf->PrepareHostBuffer(/*zero_fill=*/true);
  EXPECT_TRUE(buf->GetResource(false).IsEmpty());

  // Unsupported non-RGBA format destroys the texture and returns empty.
  ASSERT_TRUE(buf->Allocate(GfVec3i(2, 2, 1), HdFormatFloat32Vec3, false));
  const std::array<float, 12> src_rgb = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const std::array<size_t, 3> shape_rgb = {2, 2, 3};
  const drjit::Tensor<Float> tensor_rgb(
      drjit::load<Float>(src_rgb.data(), src_rgb.size()), 3, shape_rgb.data());
  PerformBatchedCopy<Float>(tensor_rgb, {{buf, 0, 3}});
  EXPECT_TRUE(buf->GetResource(false).IsEmpty());

  delegate.DestroyBprim(buf);
}
#endif

TEST(HdMitsubaRenderDelegateTest, ExposesRenderSettingDefaults) {
  HdMitsubaRenderDelegate delegate;
  auto find_default = [&](const TfToken& key) -> VtValue {
    for (const auto& d : delegate.GetRenderSettingDescriptors()) {
      if (d.key == key) return d.defaultValue;
    }
    return {};
  };
  EXPECT_EQ(find_default(HdMitsubaRenderSettingsTokens->integrator_max_depth),
            VtValue(8));
  EXPECT_EQ(find_default(HdMitsubaRenderSettingsTokens->integrator_rr_depth),
            VtValue(5));
  EXPECT_EQ(find_default(HdMitsubaRenderSettingsTokens->interactive_downsample),
            VtValue(2));
}

float ReadFloat(HdMitsubaRenderBuffer* buf) {
  const float v = *static_cast<const float*>(buf->Map());
  buf->Unmap();
  return v;
}

// Minimal single-quad USD/Hydra fixture with deterministic reverse teardown.
struct QuadTestFixture {
  std::unique_ptr<HdMitsubaRenderDelegate> delegate;
  std::unique_ptr<HdRenderIndex> index;
  std::unique_ptr<UsdImagingDelegate> scene_delegate;
  HdMitsubaRenderParam* param = nullptr;
  UsdStageRefPtr stage = UsdStage::CreateInMemory();
  std::vector<HdMitsubaCamera> cameras;
  HdMitsubaMesh mesh{SdfPath("/quad")};

  QuadTestFixture() {
    UsdGeomCamera::Define(stage, SdfPath("/cam"));
    UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/quad"));
    quad.CreatePointsAttr(
        VtValue(VtVec3fArray{GfVec3f(-10, -10, -5), GfVec3f(10, -10, -5),
                             GfVec3f(10, 10, -5), GfVec3f(-10, 10, -5)}));
    quad.CreateFaceVertexCountsAttr(VtValue(VtIntArray{4}));
    quad.CreateFaceVertexIndicesAttr(VtValue(VtIntArray{0, 1, 2, 3}));
    std::tie(delegate, index, scene_delegate, std::ignore, param) =
        CreateRenderDelegateStateObjects<Scene>();
  }

  void PopulateAndSync(std::initializer_list<const char*> cam_paths) {
    delegate->CommitResources(nullptr);
    scene_delegate->Populate(stage->GetPseudoRoot());
    cameras.reserve(cam_paths.size());
    for (const char* path : cam_paths) {
      HdDirtyBits dirty = HdCamera::AllDirty;
      cameras.emplace_back(SdfPath(path))
          .Sync(scene_delegate.get(), param, &dirty);
    }
    HdDirtyBits dirty = HdChangeTracker::AllDirty;
    mesh.Sync(scene_delegate.get(), param, &dirty, HdReprTokens->hull);
    param->GetScene()->CommitResources();
  }

  void Reset() {
    scene_delegate.reset();
    index.reset();
    delegate.reset();
  }
  ~QuadTestFixture() { Reset(); }
};

TEST(HdMitsubaRenderDelegateTest, AovBindingFallbackAndUnknownAov) {
  QuadTestFixture env;
  env.delegate->SetRenderSetting(HdRenderSettingsTokens->enableInteractive,
                                 VtValue(false));
  env.delegate->SetRenderSetting(
      HdMitsubaRenderSettingsTokens->sampler_sample_count, VtValue(1));
  env.PopulateAndSync({"/cam"});

  const SdfPath depth_id("/buf/depth");
  auto alloc_depth = [&]() {
    env.index->InsertBprim(HdPrimTypeTokens->renderBuffer,
                           env.scene_delegate.get(), depth_id);
    auto* buf = static_cast<HdMitsubaRenderBuffer*>(
        env.index->GetBprim(HdPrimTypeTokens->renderBuffer, depth_id));
    EXPECT_TRUE(buf->Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
    return buf;
  };
  HdMitsubaRenderBuffer* depth_buf = alloc_depth();
  HdMitsubaRenderBuffer unknown_buf(SdfPath("/buf/unknown"));
  ASSERT_TRUE(unknown_buf.Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
  *static_cast<float*>(unknown_buf.PrepareHostBuffer(/*zero_fill=*/false)) =
      42.f;

  // Unknown AOV + null binding must not drop valid AOVs; `renderBuffer ==
  // nullptr` resolves via `renderBufferId` including across Bprim replacement.
  HdMitsubaRenderPass pass(env.index.get(), HdRprimCollection());
  auto pass_state = std::make_shared<HdRenderPassState>();
  HdRenderPassAovBinding unknown_b, null_b, depth_b;
  unknown_b.aovName = TfToken("unsupported_aov");
  unknown_b.renderBuffer = &unknown_buf;
  null_b.aovName = HdAovTokens->color;
  depth_b.aovName = HdAovTokens->depth;
  depth_b.renderBufferId = depth_id;

  TfErrorMark mark;
  pass_state->SetAovBindings({unknown_b, null_b, depth_b});
  pass.Execute(pass_state, {});
  EXPECT_TRUE(mark.IsClean());
  EXPECT_TRUE(depth_buf->IsConverged());
  EXPECT_TRUE(unknown_buf.IsConverged());
  // Default UsdGeomCamera near_clip is 1.0, so the quad at z=-5 has t ~= 4.0.
  EXPECT_NEAR(ReadFloat(depth_buf), 4.0f, 0.5f);
  EXPECT_EQ(ReadFloat(&unknown_buf), 0.0f);

  // Pin freed slots until the replacement gets a new address (macOS malloc
  // may reuse it).
  const auto* old_depth_buf = depth_buf;
  SdfPathVector pins;
  while (depth_buf == old_depth_buf) {
    env.index->RemoveBprim(HdPrimTypeTokens->renderBuffer, depth_id);
    pins.emplace_back(TfStringPrintf("/buf/pin%zu", pins.size()));
    env.index->InsertBprim(HdPrimTypeTokens->renderBuffer,
                           env.scene_delegate.get(), pins.back());
    depth_buf = alloc_depth();
  }
  pass.Execute(pass_state, {});
  EXPECT_TRUE(depth_buf->IsConverged());
  EXPECT_NEAR(ReadFloat(depth_buf), 4.0f, 0.5f);

  // Reallocating (resizing) an unsupported AOV re-converges without rebinding.
  ASSERT_TRUE(unknown_buf.Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
  pass.Execute(pass_state, {});
  EXPECT_TRUE(unknown_buf.IsConverged());

  for (const SdfPath& pin : pins) {
    env.index->RemoveBprim(HdPrimTypeTokens->renderBuffer, pin);
  }
  env.index->RemoveBprim(HdPrimTypeTokens->renderBuffer, depth_id);
}

TEST(HdMitsubaRenderDelegateTest, MultiPassProgressiveAndLifecycle) {
  QuadTestFixture env;
  // Distinct `near_clip` (host scalar) tests `FrozenRender::CacheKey` sensor
  // isolation even when JIT inputs match.
  UsdGeomCamera::Define(env.stage, SdfPath("/cam_clip"))
      .GetClippingRangeAttr()
      .Set(GfVec2f(2.5f, 100.0f));
  env.delegate->SetRenderSetting(HdMitsubaRenderSettingsTokens->variant,
                                 VtValue(std::string("llvm_ad_rgb")));
  env.delegate->SetRenderSetting(
      HdMitsubaRenderSettingsTokens->use_kernel_freezing, VtValue(true));
  env.delegate->SetRenderSetting(HdRenderSettingsTokens->enableInteractive,
                                 VtValue(true));
  env.delegate->SetRenderSetting(
      HdMitsubaRenderSettingsTokens->sampler_sample_count, VtValue(3));
  env.PopulateAndSync({"/cam", "/cam_clip"});

  HdMitsubaRenderBuffer buf_a(SdfPath("/buf/a"));
  HdMitsubaRenderBuffer buf_b(SdfPath("/buf/b"));
  auto make_state = [](const HdCamera* cam, HdMitsubaRenderBuffer* buf,
                       TfToken aov, HdFormat fmt) {
    EXPECT_TRUE(buf->Allocate(GfVec3i(1, 1, 1), fmt, false));
    auto s = std::make_shared<HdRenderPassState>();
    s->SetCamera(cam);
    HdRenderPassAovBinding b;
    b.aovName = aov;
    b.renderBuffer = buf;
    s->SetAovBindings({b});
    return s;
  };
  auto state_a =
      make_state(&env.cameras[0], &buf_a, HdAovTokens->depth, HdFormatFloat32);
  auto state_b =
      make_state(&env.cameras[1], &buf_b, HdAovTokens->depth, HdFormatFloat32);
  auto pass_a = std::make_unique<HdMitsubaRenderPass>(env.index.get(),
                                                      HdRprimCollection());
  auto pass_b = std::make_unique<HdMitsubaRenderPass>(env.index.get(),
                                                      HdRprimCollection());

  for (int i = 0; i < 2; ++i) {
    pass_a->Execute(state_a, {});
    pass_b->Execute(state_b, {});
    EXPECT_FALSE(pass_a->IsConverged());
    EXPECT_FALSE(pass_b->IsConverged());
  }
  pass_a->Execute(state_a, {});
  EXPECT_TRUE(pass_a->IsConverged());
  EXPECT_FALSE(pass_b->IsConverged());
  EXPECT_NEAR(ReadFloat(&buf_a), 4.0f, 0.5f);

  pass_b->Execute(state_b, {});
  EXPECT_TRUE(pass_b->IsConverged());
  EXPECT_NEAR(ReadFloat(&buf_b), 2.5f, 0.5f);

  // Scene rebuild on one pass invalidates convergence for other passes too.
  pass_a->Execute(state_a, {HdRenderTagTokens->proxy});
  EXPECT_FALSE(pass_b->IsConverged());

  // Interleaved 3ch RGB and 4ch RGBA passes sharing a sensor converge.
  state_a = make_state(&env.cameras[0], &buf_a, HdAovTokens->color,
                       HdFormatFloat32Vec3);
  state_b = make_state(&env.cameras[0], &buf_b, HdAovTokens->color,
                       HdFormatFloat32Vec4);
  for (int i = 0; i < 4; ++i) {
    pass_a->Execute(state_a, {});
    pass_b->Execute(state_b, {});
  }
  EXPECT_TRUE(pass_a->IsConverged());
  EXPECT_TRUE(pass_b->IsConverged());

  // Pass destruction cleans up state and survives variant switches / teardown.
  std::weak_ptr<SceneManager> old_scene = env.param->GetSceneShared();
  pass_a.reset();
  env.delegate->SetRenderSetting(HdMitsubaRenderSettingsTokens->variant,
                                 VtValue(std::string("scalar_rgb")));
  env.delegate->CommitResources(nullptr);
  EXPECT_TRUE(old_scene.expired());
  EXPECT_EQ(env.delegate->GetRenderStats()["totalSamples"], VtValue(3));
  env.Reset();
  pass_b.reset();
}

}  // namespace

PXR_NAMESPACE_CLOSE_SCOPE
