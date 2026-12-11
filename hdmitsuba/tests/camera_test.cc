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

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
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
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/aov.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/rprimCollection.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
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
  const std::array<float, 6> src = {-0.25f, 0.5f, 1.5f, 0.0f, 0.25f, 1.0f};
  const std::array<size_t, 3> shape = {2, 1, 3};
  drjit::Tensor<TensorFloat> tensor(
      drjit::load<TensorFloat>(src.data(), src.size()), 3, shape.data());

  HdMitsubaRenderBuffer f16(SdfPath("/f16"));
  HdMitsubaRenderBuffer bad_size(SdfPath("/bad_size"));
  HdMitsubaRenderBuffer bad_fmt(SdfPath("/bad_fmt"));
  HdMitsubaRenderBuffer bad_int(SdfPath("/bad_int"));
  ASSERT_TRUE(f16.Allocate(GfVec3i(1, 2, 1), HdFormatFloat16Vec4, false));
  ASSERT_TRUE(bad_size.Allocate(GfVec3i(3, 3, 1), HdFormatFloat16Vec3, false));
  ASSERT_TRUE(bad_fmt.Allocate(GfVec3i(1, 2, 1), HdFormatUNorm8Vec4, false));
  ASSERT_TRUE(bad_int.Allocate(GfVec3i(1, 2, 1), HdFormatInt32Vec4, false));

  TfErrorMark mark;
  PerformBatchedCopy<Float>(
      tensor,
      {{&f16, 0, 3}, {&bad_size, 0, 3}, {&bad_fmt, 0, 3}, {&bad_int, 0, 3}});
  EXPECT_EQ(std::distance(mark.begin(), mark.end()), 3);
  mark.Clear();

  const auto* fh = static_cast<const GfHalf*>(f16.Map());
  EXPECT_EQ(
      (std::vector<GfHalf>(fh, fh + 8)),
      (std::vector<GfHalf>{0.0f, 0.25f, 1.0f, 1.0f, -0.25f, 0.5f, 1.5f, 1.0f}));
  f16.Unmap();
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

TEST(HdMitsubaRenderDelegateTest, AovBindingFallbackAndUnknownAov) {
  UsdStageRefPtr stage = UsdStage::CreateInMemory();
  UsdGeomCamera::Define(stage, SdfPath("/cam"));
  UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/quad"));
  quad.CreatePointsAttr(
      VtValue(VtVec3fArray{GfVec3f(-10, -10, -5), GfVec3f(10, -10, -5),
                           GfVec3f(10, 10, -5), GfVec3f(-10, 10, -5)}));
  quad.CreateFaceVertexCountsAttr(VtValue(VtIntArray{4}));
  quad.CreateFaceVertexIndicesAttr(VtValue(VtIntArray{0, 1, 2, 3}));

  auto [render_delegate, render_index, scene_delegate, scene_manager,
        render_param] = CreateRenderDelegateStateObjects<Scene>();
  render_delegate->SetRenderSetting(HdRenderSettingsTokens->enableInteractive,
                                    VtValue(false));
  render_delegate->SetRenderSetting(
      HdMitsubaRenderSettingsTokens->sampler_sample_count, VtValue(1));
  render_delegate->CommitResources(nullptr);
  scene_delegate->Populate(stage->GetPseudoRoot());

  HdMitsubaCamera cam(SdfPath("/cam"));
  HdMitsubaMesh mesh(SdfPath("/quad"));
  HdDirtyBits dirty = HdCamera::AllDirty;
  cam.Sync(scene_delegate.get(), render_param, &dirty);
  dirty = HdChangeTracker::AllDirty;
  mesh.Sync(scene_delegate.get(), render_param, &dirty, HdReprTokens->hull);
  scene_manager->CommitResources();

  const SdfPath depth_id("/buf/depth");
  auto alloc_depth = [ri = render_index.get(), sd = scene_delegate.get(),
                      &depth_id]() {
    ri->InsertBprim(HdPrimTypeTokens->renderBuffer, sd, depth_id);
    auto* buf = static_cast<HdMitsubaRenderBuffer*>(
        ri->GetBprim(HdPrimTypeTokens->renderBuffer, depth_id));
    EXPECT_TRUE(buf->Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
    return buf;
  };
  auto read_f32 = [](HdMitsubaRenderBuffer* buf) {
    const float v = *static_cast<const float*>(buf->Map());
    buf->Unmap();
    return v;
  };
  HdMitsubaRenderBuffer* depth_buf = alloc_depth();
  HdMitsubaRenderBuffer unknown_buf(SdfPath("/buf/unknown"));
  ASSERT_TRUE(unknown_buf.Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
  *static_cast<float*>(unknown_buf.PrepareHostBuffer(/*zero_fill=*/false)) =
      42.f;

  // Unknown AOV + null binding must not drop valid AOVs; `renderBuffer ==
  // nullptr` resolves via `renderBufferId` including across Bprim replacement.
  HdMitsubaRenderPass pass(render_index.get(), HdRprimCollection());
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
  EXPECT_NEAR(read_f32(depth_buf), 4.0f, 0.5f);
  EXPECT_EQ(read_f32(&unknown_buf), 0.0f);

  const auto* old_depth_buf = depth_buf;
  render_index->RemoveBprim(HdPrimTypeTokens->renderBuffer, depth_id);
  auto pin = std::make_unique<HdMitsubaRenderBuffer>(SdfPath("/buf/pin"));
  depth_buf = alloc_depth();
  EXPECT_NE(depth_buf, old_depth_buf);
  pass.Execute(pass_state, {});
  EXPECT_TRUE(depth_buf->IsConverged());
  EXPECT_NEAR(read_f32(depth_buf), 4.0f, 0.5f);

  // Reallocating (resizing) an unsupported AOV re-converges without rebinding.
  ASSERT_TRUE(unknown_buf.Allocate(GfVec3i(1, 1, 1), HdFormatFloat32, false));
  pass.Execute(pass_state, {});
  EXPECT_TRUE(unknown_buf.IsConverged());

  render_index->RemoveBprim(HdPrimTypeTokens->renderBuffer, depth_id);
  scene_delegate.reset();
  render_index.reset();
  render_delegate.reset();
}

}  // namespace

PXR_NAMESPACE_CLOSE_SCOPE
