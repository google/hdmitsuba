# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the hdMitsuba render delegate shapes/meshes."""

from __future__ import annotations

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdShade
from pxr import UsdSkel
from pxr import UsdVol
from pxr import Vt
import pytest

from hdmitsuba.tests import test_helpers
import usd_render


@pytest.mark.parametrize(
    'scene_name, time, expect_non_black',
    [
        ('subdiv_cube', Usd.TimeCode.Default(), True),
        ('subdiv_plane', Usd.TimeCode.Default(), True),
        ('subdiv_two_quads', Usd.TimeCode.Default(), True),
        ('subdiv_indexed_uvs', Usd.TimeCode.Default(), True),
        ('displacement_preview_surface', Usd.TimeCode.Default(), True),
        ('curve', Usd.TimeCode.Default(), True),
        ('curve_catmull_rom', Usd.TimeCode.Default(), True),
        ('curve_catmull_rom_pinned', Usd.TimeCode.Default(), True),
        ('geom_subsets', Usd.TimeCode.Default(), True),
        ('empty_mesh', Usd.TimeCode.Default(), False),
        ('invalid_topology', Usd.TimeCode.Default(), True),
        ('skinned_mesh', Usd.TimeCode(20), True),
        ('skel_deformation', Usd.TimeCode(20), True),
        ('gaussian_splats', Usd.TimeCode.Default(), True),
        ('gaussian_splats_half', Usd.TimeCode.Default(), True),
        ('implicit_surfaces', Usd.TimeCode.Default(), True),
        ('mitsuba_shape_overrides', Usd.TimeCode.Default(), True),
        ('point_instancer_masked', Usd.TimeCode.Default(), True),
        ('visibility', Usd.TimeCode.Default(), True),
        ('points', Usd.TimeCode.Default(), True),
    ],
)
def test_render(scene_name: str, time: Usd.TimeCode, expect_non_black: bool):
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/{scene_name}.usda'
  )
  test_helpers.create_render_settings(stage, resolution=(512, 512))
  image_hd, image_usd = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_render_{scene_name}',
      atol=0.05,
      subdivision_level=4,
      refine_level_fallback=4,
      time=time,
  )

  # Comparing the two paths against each other passes trivially when both go
  # black, which is exactly what happens if a scene silently stops rendering
  # (e.g. splats losing their radiance-field integrator). Assert the images
  # carry signal for every scene that is supposed to produce some.
  if expect_non_black:
    assert np.max(image_hd[..., :3]) > 0.05
    assert np.max(image_usd) > 0.05


@pytest.mark.parametrize('displacement', ['off', 'on'])
@pytest.mark.parametrize('subdivision_scheme', ['none', 'catmullClark'])
def test_left_handed_orientation(subdivision_scheme: str, displacement: str):
  images = []
  for orientation in ('rightHanded', 'leftHanded'):
    stage = Usd.Stage.Open(
        f'{test_helpers.TEST_ASSETS_PATH}/shapes/left_handed_plane.usda'
    )
    test_helpers.create_render_settings(stage, resolution=(256, 256))
    variant_sets = stage.GetDefaultPrim().GetVariantSets()
    variant_sets.SetSelection('orientation', orientation)
    variant_sets.SetSelection('subdivisionScheme', subdivision_scheme)
    variant_sets.SetSelection('displacement', displacement)
    images.append(
        test_helpers.assert_hydra_equal_to_offline(
            stage,
            output_prefix=(
                f'test_{orientation}_{subdivision_scheme}_{displacement}'
            ),
            subdivision_level=2,
            refine_level_fallback=2,
        )
    )
  (ref_hd, ref_usd), (left_hd, left_usd) = images
  assert np.max(ref_hd[..., :3]) > 0.05
  np.testing.assert_allclose(left_hd, ref_hd, atol=1e-3)
  np.testing.assert_allclose(left_usd, ref_usd, atol=1e-3)


def test_modify_shape_transform():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda')
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image = engine.render()['color']
  test_helpers.write_image(image, 'test_modify_shape_transform_original.png')

  cube_xform = UsdGeom.Xformable.Get(stage, '/root/Cube')
  cube_xform.AddTranslateOp(opSuffix='new_translation').Set((0.9, 0.1, -0.1))
  cube_xform.AddScaleOp(opSuffix='new_scale').Set((1.0, 1.0, 0.5))
  cube_xform.AddRotateZOp(opSuffix='new_rotation').Set(-40)
  image_modified = engine.render()['color']
  test_helpers.write_image(
      image_modified, 'test_modify_shape_transform_modified.png'
  )
  assert np.mean(np.abs(image_modified[..., :3] - image[..., :3])) > 0.02

  # Re-render with a new render engine and check that the results match.
  engine_new = usd_render.RenderEngine(stage)
  engine_new.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_modified_2 = engine_new.render()['color']
  test_helpers.write_image(
      image_modified_2, 'test_modify_shape_transform_new.png'
  )
  np.testing.assert_allclose(image_modified, image_modified_2, atol=0.05)


def test_curve_transform():
  stage = test_helpers.open_test_stage('shapes/curve.usda')
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_original = engine.render()['color']

  curve_xform = UsdGeom.Xformable.Get(stage, '/root/mycurve')
  curve_xform.AddTranslateOp(opSuffix='new_translation').Set((0.1, -0.1, 0.0))
  curve_xform.AddRotateXYZOp(opSuffix='new_rotation').Set((0.0, 0.0, -15.0))
  curve_xform.AddScaleOp(opSuffix='new_scale').Set((1.1, 0.9, 1.0))
  image_hd_modified, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_curve_transform',
      atol=0.05,
      engine=engine,
  )
  assert (
      np.max(np.abs(image_hd_modified[..., :3] - image_original[..., :3])) > 0.2
  )


def test_modify_points():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda')
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image = engine.render()['color']
  test_helpers.write_image(image, 'test_modify_points_original.png')

  mesh = UsdGeom.Mesh.Get(stage, '/root/Cube/Cube')
  points = np.array(mesh.GetPointsAttr().Get())
  points[0] = np.array([3.0, 1.0, 1.0])
  points[7] = np.array([-2.0, -2.0, -3.0])
  points *= 1.3
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))

  image_modified, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_modify_points_modified',
      atol=0.05,
      engine=engine,
  )
  assert np.mean(np.abs(image_modified[..., :3] - image[..., :3])) > 0.02


@pytest.mark.parametrize('mode', ['visibility', 'active'])
def test_visibility_and_active(mode: str):
  stage = test_helpers.open_test_stage('shapes/cube.usda')
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_original = engine.render()['color']
  assert np.max(image_original[..., :3]) > 0.1

  cube_prim = stage.GetPrimAtPath('/root/Cube')
  if mode == 'visibility':
    UsdGeom.Imageable(cube_prim).MakeInvisible()
  else:
    cube_prim.SetActive(False)

  image_hidden, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_{mode}_hidden',
      spp=8,
      atol=0.05,
      engine=engine,
  )
  assert np.max(image_hidden[..., :3]) < 0.01

  if mode == 'visibility':
    UsdGeom.Imageable(cube_prim).MakeVisible()
  else:
    cube_prim.SetActive(True)
  image_restored, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_{mode}_restored',
      atol=0.05,
      engine=engine,
  )
  np.testing.assert_allclose(image_original, image_restored, atol=0.05)


def test_modify_curve_width():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/shapes/curve.usda')
  test_helpers.create_render_settings(stage, resolution=(64, 64))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  _ = engine.render()['color']

  curve = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
  widths = np.array(curve.GetWidthsAttr().Get()) * 2.5
  curve.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))

  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_modify_curve_width',
      atol=0.1,
      engine=engine,
  )


def test_curve_bspline_type():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/shapes/curve.usda')
  test_helpers.create_render_settings(stage, resolution=(128, 128))
  curve = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
  curve.GetBasisAttr().Set(UsdGeom.Tokens.bspline)
  curve.GetTypeAttr().Set(UsdGeom.Tokens.cubic)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_curve_bspline_type',
      atol=0.05,
  )


def test_curve_width_world_scale():
  stage_ref = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/curve.usda'
  )
  test_helpers.create_render_settings(stage_ref, resolution=(128, 128))
  image_ref_hd, image_ref_usd = test_helpers.assert_hydra_equal_to_offline(
      stage_ref,
      output_prefix='test_curve_width_world_scale_ref',
      atol=0.05,
  )

  stage_scaled = test_helpers.open_test_stage('shapes/curve.usda')
  test_helpers.create_render_settings(stage_scaled, resolution=(128, 128))
  curve_xform = UsdGeom.Xformable.Get(stage_scaled, '/root/mycurve')
  curve_xform.AddScaleOp(opSuffix='cm_scale').Set((0.01, 0.01, 0.01))
  curve = UsdGeom.BasisCurves.Get(stage_scaled, '/root/mycurve/curve')
  curve.GetPointsAttr().Set(
      Vt.Vec3fArray.FromNumpy(np.array(curve.GetPointsAttr().Get()) * 100.0)
  )
  curve.GetWidthsAttr().Set(
      Vt.FloatArray.FromNumpy(np.array(curve.GetWidthsAttr().Get()) * 100.0)
  )

  image_scaled_hd, image_scaled_usd = (
      test_helpers.assert_hydra_equal_to_offline(
          stage_scaled,
          output_prefix='test_curve_width_world_scale_scaled',
          atol=0.05,
      )
  )
  np.testing.assert_allclose(
      image_scaled_hd[..., :3], image_ref_hd[..., :3], atol=0.05
  )
  np.testing.assert_allclose(image_scaled_usd, image_ref_usd, atol=0.05)


def test_subdivision_refinement():
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/subdiv_cube.usda'
  )
  test_helpers.create_render_settings(stage, resolution=(64, 64), spp=16)

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      refine_level_fallback=0,
  )
  img_coarse = engine.render()['color']

  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      refine_level_fallback=2,
  )
  img_refined = engine.render()['color']
  assert np.mean(np.abs(img_refined[..., :3] - img_coarse[..., :3])) > 0.005

  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      refine_level_fallback=None,
  )
  np.testing.assert_allclose(engine.render()['color'], img_coarse, atol=1e-4)

  subdiv_primvar = UsdGeom.PrimvarsAPI(
      stage.GetPrimAtPath('/root/Cube/Cube')
  ).CreatePrimvar('mitsuba:subdivision_level', Sdf.ValueTypeNames.Int)
  subdiv_primvar.Set(2)
  np.testing.assert_allclose(engine.render()['color'], img_refined, atol=1e-4)

  subdiv_primvar.Set(0)
  np.testing.assert_allclose(engine.render()['color'], img_coarse, atol=1e-4)


def test_modify_implicit_surfaces():
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/implicit_surfaces.usda'
  )
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_original = engine.render()['color']

  UsdGeom.Sphere.Get(stage, '/root/Sphere').GetRadiusAttr().Set(0.5)
  UsdGeom.Xformable.Get(stage, '/root/Sphere').AddScaleOp().Set((1.0, 0.5, 1.5))
  cylinder = UsdGeom.Cylinder.Get(stage, '/root/Cylinder')
  cylinder.GetHeightAttr().Set(0.8)
  cylinder.GetAxisAttr().Set(UsdGeom.Tokens.y)

  image_modified, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_modify_implicit_surfaces',
      atol=0.05,
      engine=engine,
  )
  assert np.max(np.abs(image_modified[..., :3] - image_original[..., :3])) > 0.2


def test_modify_gaussian_splat_positions():
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.Camera.Define(stage, '/camera').AddTranslateOp().Set((0, 0, 8))
  # Multiple fields, so that their in-place updates run on worker threads.
  splats = []
  for i in range(4):
    prim = stage.DefinePrim(f'/Splats_{i}')
    prim.GetReferences().AddReference(
        f'{test_helpers.TEST_ASSETS_PATH}/shapes/gaussian_splats.usda',
        '/World/gaussian_splats',
    )
    UsdGeom.Xformable(prim).AddTranslateOp().Set((1.5 * i - 2.25, 0, 0))
    splats.append(UsdVol.ParticleField3DGaussianSplat(prim))
  settings = test_helpers.create_render_settings(stage, resolution=(64, 64))
  settings.GetPrim().CreateAttribute(
      'mitsuba:integrator:type', Sdf.ValueTypeNames.String
  ).Set('volprim_rf_basic')
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/camera'
  )
  image = engine.render()['color']

  for field in splats:
    positions = field.GetPositionsAttr()
    positions.Set([p + Gf.Vec3f(0, 0, -3) for p in positions.Get()])
  assert not np.allclose(image, engine.render()['color'], atol=1e-2)


def test_gaussian_splat_sh_rotation():
  stage = test_helpers.open_test_stage('shapes/gaussian_splats.usda')
  test_helpers.create_render_settings(stage, resolution=(64, 64), spp=16)
  splat = UsdVol.ParticleField3DGaussianSplat.Get(
      stage, '/World/gaussian_splats'
  )
  splat.GetRadianceSphericalHarmonicsDegreeAttr().Set(3)
  sh = np.random.default_rng(0).uniform(-0.35, 0.35, (12 * 16, 3))
  sh[::16] = [0.4, 0.3, 0.2]
  splat.GetRadianceSphericalHarmonicsCoefficientsAttr().Set(
      Vt.Vec3fArray.FromNumpy(sh.astype(np.float32))
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  img_ref = engine.render()['color']
  assert img_ref[..., :3].max() > 0.1

  # A rotation followed by a mirror, which also negates the odd SH bands.
  world = UsdGeom.Xformable(stage.GetPrimAtPath('/World'))
  world.AddRotateXYZOp().Set(Gf.Vec3f(37.0, -53.0, 29.0))
  world.AddScaleOp().Set(Gf.Vec3f(-1.0))
  img_rot, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_gaussian_splat_sh_rotation',
      atol=0.02,
      engine=engine,
  )
  test_helpers.robust_assert_close(img_rot, img_ref, atol=0.02)


@pytest.mark.parametrize('degree', [-2, 10])
def test_gaussian_splat_unsupported_sh_degree(degree: int):
  stage = test_helpers.open_test_stage('shapes/gaussian_splats.usda')
  test_helpers.create_render_settings(stage, resolution=(64, 64), spp=16)
  splat = UsdVol.ParticleField3DGaussianSplat.Get(
      stage, '/World/gaussian_splats'
  )
  splat.GetRadianceSphericalHarmonicsDegreeAttr().Set(degree)
  # Colored DC terms with a coefficient count that matches `(degree + 1)^2`.
  sh_attr = splat.GetRadianceSphericalHarmonicsCoefficientsAttr()
  sh = np.zeros((12, (degree + 1) ** 2, 3), dtype=np.float32)
  sh[:, 0] = np.array(sh_attr.Get())
  sh_attr.Set(Vt.Vec3fArray.FromNumpy(sh.reshape(-1, 3)))

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  img, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_gaussian_splat_unsupported_sh_degree_{degree}',
      engine=engine,
  )

  # Both paths fall back to the uniform white DC color.
  splat.GetRadianceSphericalHarmonicsDegreeAttr().Set(0)
  sh_attr.Set(Vt.Vec3fArray([Gf.Vec3f(1.0)] * 12))
  np.testing.assert_allclose(engine.render()['color'], img, atol=1e-3)


def test_skel_deformation_time_change():
  stage = test_helpers.open_test_stage('shapes/skel_deformation.usda')
  test_helpers.create_render_settings(stage, resolution=(128, 128))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_t1, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_skel_deformation_t1',
      engine=engine,
      time=Usd.TimeCode(1),
  )
  # Changing the time on the same engine re-syncs the skinned points.
  image_t20, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_skel_deformation_t20',
      engine=engine,
      time=Usd.TimeCode(20),
  )
  assert np.mean(np.abs(image_t20[..., :3] - image_t1[..., :3])) > 0.01

  # Compare against the points baked by OpenUSD's reference implementation.
  # The USD type stubs do not declare `BakeSkinning`.
  # pyrefly: ignore[missing-attribute]
  assert UsdSkel.BakeSkinning(stage.Traverse(), Gf.Interval(20, 20))
  image_baked, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_skel_deformation_baked_t20',
      time=Usd.TimeCode(20),
  )
  test_helpers.robust_assert_close(
      image_t20[..., :3], image_baked[..., :3], atol=0.05
  )


def test_mitsuba_shape_dynamic_updates():
  stage = test_helpers.open_test_stage('shapes/mitsuba_shape_overrides.usda')
  test_helpers.create_render_settings(stage, resolution=(48, 48), spp=256)
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/World/Camera'
  )
  image_initial = engine.render()['color']
  assert np.max(image_initial[..., :3]) > 0.2

  # Flip mesh normals, mutate BSDF/medium/emitter leaves, and translate the
  # X-aligned cylinder.
  quad = stage.GetPrimAtPath('/World/Quad')
  quad.GetAttribute('mitsuba:shape:flip_normals').Set(True)
  quad.GetAttribute('mitsuba:emitter:radiance:value').Set((0.1, 0.3, 0.9))
  stage.GetPrimAtPath('/World/Cube').GetAttribute(
      'mitsuba:shape:bsdf:reflectance'
  ).Set((0.9, 0.5, 0.1))
  sphere = stage.GetPrimAtPath('/World/MediumSphere')
  sphere.GetAttribute('mitsuba:shape:interior:scale').Set(4.0)
  sphere.GetAttribute('mitsuba:shape:interior:phase:g').Set(-0.4)
  stage.GetPrimAtPath('/World/Cylinder').GetAttribute('xformOp:translate').Set(
      (0.5, -0.6, 0.0)
  )

  image_updated, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_shape_dynamic_updates',
      spp=256,
      engine=engine,
  )
  assert np.mean(np.abs(image_updated[..., :3] - image_initial[..., :3])) > 0.02

  # Translate the mesh while `flip_normals` stays True (triggers rebuild) and
  # deactivate the custom-ID sphere.
  quad.GetAttribute('xformOp:translate').Set((-0.9, 0.75, 0.0))
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_shape_flip_normals_rebuild',
      spp=256,
      engine=engine,
  )

  sphere.SetActive(False)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_shape_custom_id_deactivated',
      spp=256,
      engine=engine,
  )


def test_mesh_smooth_normals_recomputed_on_inplace_transform():
  stage = Usd.Stage.CreateInMemory()
  test_helpers.create_render_settings(stage, resolution=(48, 48), spp=32)
  cam = UsdGeom.Camera.Define(stage, '/World/Camera')
  cam.AddTranslateOp().Set((0.0, 0.0, 4.0))
  light = stage.DefinePrim('/World/Light', 'SphereLight')
  light.CreateAttribute('treatAsPoint', Sdf.ValueTypeNames.Bool).Set(True)
  light.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(30.0)
  UsdGeom.Xformable(light).AddTranslateOp().Set((2.0, 2.0, 3.0))

  # Bent two-quad mesh with no authored USD `normals` and `face_normals = False`
  # so Mitsuba generates smooth vertex normals and must recompute them when
  # rotated in place.
  mesh = UsdGeom.Mesh.Define(stage, '/World/BentMesh')
  mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
  mesh.CreatePointsAttr([
      (-1.0, -0.8, 0.0),
      (0.0, -0.8, 0.5),
      (1.0, -0.8, 0.0),
      (-1.0, 0.8, 0.0),
      (0.0, 0.8, 0.5),
      (1.0, 0.8, 0.0),
  ])
  mesh.CreateFaceVertexCountsAttr([4, 4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 4, 3, 1, 2, 5, 4])
  mesh.GetPrim().CreateAttribute(
      'mitsuba:shape:face_normals', Sdf.ValueTypeNames.Bool
  ).Set(False)
  rot_op = mesh.AddRotateYOp()
  rot_op.Set(0.0)

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/World/Camera'
  )
  image_initial, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_smooth_normals_initial',
      spp=32,
      engine=engine,
  )
  assert np.max(image_initial[..., :3]) > 0.1
  rot_op.Set(45.0)
  image_rotated, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_smooth_normals_rotated_inplace',
      spp=32,
      engine=engine,
  )
  assert np.mean(np.abs(image_rotated[..., :3] - image_initial[..., :3])) > 0.01


def test_basis_curves_mitsuba_shape_overrides():
  stage = test_helpers.open_test_stage('shapes/curve.usda')
  test_helpers.create_render_settings(stage, resolution=(40, 40), spp=32)
  curve_prim = stage.GetPrimAtPath('/root/mycurve/curve')
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_initial = engine.render()['color']

  curve_prim.CreateAttribute('mitsuba:shape:id', Sdf.ValueTypeNames.String).Set(
      'hero_curves'
  )
  curve_prim.CreateAttribute(
      'mitsuba:shape:bsdf:type', Sdf.ValueTypeNames.String
  ).Set('diffuse')
  curve_prim.CreateAttribute(
      'mitsuba:shape:bsdf:reflectance', Sdf.ValueTypeNames.Color3f
  ).Set((0.95, 0.1, 0.2))

  image_updated, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_curves_mitsuba_overrides_updated',
      spp=32,
      engine=engine,
  )
  assert np.max(np.abs(image_updated[..., :3] - image_initial[..., :3])) > 0.1

  # Unsupported `mitsuba:shape:type` is warned and ignored without dropping the
  # curve shape.
  curve_prim.CreateAttribute(
      'mitsuba:shape:type', Sdf.ValueTypeNames.String
  ).Set('nonexistent_curve_shape')
  image_ignored, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_curves_mitsuba_type_ignored',
      spp=32,
      engine=engine,
  )
  test_helpers.robust_assert_close(
      image_ignored[..., :3], image_updated[..., :3], atol=0.05
  )

  # Deactivating a custom-ID curve removes it cleanly from Hydra.
  curve_prim.SetActive(False)
  image_deactivated, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_curves_mitsuba_custom_id_deactivated',
      spp=32,
      engine=engine,
  )
  assert (
      np.max(np.abs(image_deactivated[..., :3] - image_updated[..., :3])) > 0.1
  )


def test_failed_shape_plugin_keeps_fallback_bsdf():
  stage = Usd.Stage.CreateInMemory()
  test_helpers.create_render_settings(stage, resolution=(32, 32), spp=16)
  cam = UsdGeom.Camera.Define(stage, '/World/Camera')
  cam.AddTranslateOp().Set((0.0, 0.0, 4.0))
  light = stage.DefinePrim('/World/Light', 'SphereLight')
  light.CreateAttribute('treatAsPoint', Sdf.ValueTypeNames.Bool).Set(True)
  light.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(30.0)
  UsdGeom.Xformable(light).AddTranslateOp().Set((0.0, 0.0, 3.0))

  sphere = UsdGeom.Sphere.Define(stage, '/World/Sphere')
  sphere.CreateRadiusAttr(1.0)
  sphere.CreateDisplayColorAttr([(0.9, 0.1, 0.1)])
  prim = sphere.GetPrim()
  prim.CreateAttribute(
      'mitsuba:shape:bsdf:type', Sdf.ValueTypeNames.String
  ).Set('nonexistent_bsdf')
  prim.CreateAttribute(
      'mitsuba:shape:interior:type', Sdf.ValueTypeNames.String
  ).Set('nonexistent_medium')

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/World/Camera'
  )
  center_rgb = engine.render()['color'][16, 16, :3]
  assert center_rgb[0] > 0.2 and center_rgb[0] > 3.0 * center_rgb[1]

  # Without `displayColor` or a material, a failed `interior` medium must keep
  # the default gray diffuse BSDF instead of attaching `null` (invisible).
  sphere.GetDisplayColorAttr().Clear()
  prim.RemoveProperty('mitsuba:shape:bsdf:type')
  gray_rgb = engine.render()['color'][16, 16, :3]
  assert np.min(gray_rgb) > 0.15


def test_gaussian_splat_lifecycle():
  stage = test_helpers.open_test_stage('shapes/gaussian_splats.usda')
  test_helpers.create_render_settings(stage, resolution=(64, 64), spp=16)
  prim = stage.GetPrimAtPath('/World/gaussian_splats')
  splat = UsdVol.ParticleField3DGaussianSplat(prim)
  xform = UsdGeom.Xformable(prim).AddTranslateOp()
  xform.Set(Gf.Vec3f(0.0, 0.0, 0.0))

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  engine.render()

  def assert_matches_offline(name: str) -> None:
    test_helpers.assert_hydra_equal_to_offline(
        stage,
        output_prefix=f'test_gaussian_splat_{name}',
        spp=16,
        atol=0.02,
        engine=engine,
    )

  # Editing the transform while hidden takes effect when shown again.
  UsdGeom.Imageable(prim).MakeInvisible()
  xform.Set(Gf.Vec3f(1.5, 0.0, 0.0))
  engine.render()
  UsdGeom.Imageable(prim).MakeVisible()
  assert_matches_offline('reshow_moved')

  # Blocking sh_coeffs clears the cached values (white DC fallback).
  xform.Set(Gf.Vec3f(0.0, 0.0, 0.0))
  splat.GetRadianceSphericalHarmonicsCoefficientsAttr().Set(Sdf.ValueBlock())
  assert_matches_offline('sh_blocked')

  # Mismatched scales remove the shape; fixing them restores it.
  scales_attr = splat.GetScalesAttr()
  scales = scales_attr.Get()
  scales_attr.Set(scales[:2])
  assert np.max(engine.render()['color'][..., :3]) == 0.0
  scales_attr.Set(scales)
  assert_matches_offline('recovered')


def test_points_removed_material_restores_display_color():
  stage = Usd.Stage.CreateInMemory()
  test_helpers.create_render_settings(stage, resolution=(32, 32), spp=64)
  UsdGeom.Camera.Define(stage, '/Camera').AddTranslateOp().Set((0.0, 0.0, 4.0))
  stage.DefinePrim('/Light', 'DomeLight')
  pts = UsdGeom.Points.Define(stage, '/Points')
  pts.CreatePointsAttr([(-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)])
  pts.CreateDisplayColorAttr([(0.9, 0.05, 0.05), (0.05, 0.05, 0.9)])
  pts.GetDisplayColorPrimvar().SetInterpolation(UsdGeom.Tokens.vertex)
  mat = UsdShade.Material.Define(stage, '/Mat')
  shader = UsdShade.Shader.Define(stage, '/Mat/Preview')
  shader.CreateIdAttr('UsdPreviewSurface')
  mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
  UsdShade.MaterialBindingAPI.Apply(pts.GetPrim()).Bind(mat)

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/Camera'
  )
  engine.render()

  # Deactivating the bound material (without changing the binding on `/Points`)
  # must rebuild the shape and restore per-point displayColor (red/blue).
  mat.GetPrim().SetActive(False)
  img, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_points_removed_mat_display_color',
      spp=64,
      atol=0.05,
      engine=engine,
  )
  assert img[16, 12, 0] > 3.0 * img[16, 12, 1]
  assert img[16, 20, 2] > 3.0 * img[16, 20, 1]
