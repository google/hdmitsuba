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

"""Fuzz tests for meshes, subdivision, subsets, curves, and Gaussian splats."""

from __future__ import annotations

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdShade
from pxr import UsdVol
from pxr import Vt
import pytest

from hdmitsuba.tests.fuzzing import fuzz_helpers


def _scale_points(
    path: str, scale: float | tuple[float, float, float]
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    prim = UsdGeom.PointBased.Get(stage, path)
    points = np.array(prim.GetPointsAttr().Get()) * np.asarray(
        scale, dtype=np.float32
    )
    prim.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))

  return _mutate


def _mesh_points_and_extent(stage: Usd.Stage) -> None:
  _scale_points('/root/Cube/Cube', 0.7)(stage)
  UsdGeom.Mesh.Get(stage, '/root/Cube/Cube').GetExtentAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(-0.7, -0.7, -0.7), Gf.Vec3f(0.7, 0.7, 0.7)])
  )


def _mesh_flip_normals(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Cube/Cube')
  normals = np.array(mesh.GetNormalsAttr().Get()) * -1.0
  mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))


def _mesh_degenerate_extent(stage: Usd.Stage) -> None:
  UsdGeom.Mesh.Get(stage, '/root/Cube/Cube').GetExtentAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, 0)])
  )


def _two_quads_normals_and_points(stage: Usd.Stage) -> None:
  UsdGeom.Mesh.Get(stage, '/root/Plane/Plane').GetNormalsAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(0.1, 0.1, 0.9)] * 8)
  )
  _scale_points('/root/Plane/Plane', 0.9)(stage)


def _two_quads_opposite_normals(stage: Usd.Stage) -> None:
  normals = [Gf.Vec3f(0, 0, 1)] * 4 + [Gf.Vec3f(0, 0, -1)] * 4
  UsdGeom.Mesh.Get(stage, '/root/Plane/Plane').GetNormalsAttr().Set(
      Vt.Vec3fArray(normals)
  )


_MESH_GEOMETRY_CASES = [
    (
        'points_and_extent',
        'shapes/cube.usda',
        _mesh_points_and_extent,
        None,
        True,
    ),
    (
        'planar_collapse',
        'shapes/cube.usda',
        _scale_points('/root/Cube/Cube', (1.0, 1.0, 0.0)),
        None,
        True,
    ),
    ('flip_normals', 'shapes/cube.usda', _mesh_flip_normals, None, True),
    (
        'degenerate_extent_cube',
        'shapes/cube.usda',
        _mesh_degenerate_extent,
        None,
        False,
    ),
    (
        'degenerate_extent_subdiv',
        'shapes/subdiv_cube.usda',
        _mesh_degenerate_extent,
        3,
        False,
    ),
    (
        'two_quads_normals_and_points',
        'shapes/subdiv_two_quads.usda',
        _two_quads_normals_and_points,
        None,
        True,
    ),
    (
        'two_quads_opposite_normals',
        'shapes/subdiv_two_quads.usda',
        _two_quads_opposite_normals,
        None,
        True,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate', 'refine_level', 'expect_change'),
    _MESH_GEOMETRY_CASES,
    ids=[c[0] for c in _MESH_GEOMETRY_CASES],
)
def test_mesh_geometry_mutations(
    name: str,
    scene: str,
    mutate: fuzz_helpers.StageCallback,
    refine_level: int | None,
    expect_change: bool,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene,
      mutate,
      output_prefix=f'fuzz_mesh_{name}',
      refine_level=refine_level,
      expect_change=expect_change,
  )


def test_double_sided_emissive_toggle() -> None:
  def mutate(stage: Usd.Stage) -> None:
    UsdGeom.Gprim.Get(stage, '/root/double_sided').CreateDoubleSidedAttr().Set(
        False
    )
    UsdGeom.Gprim.Get(stage, '/root/single_sided').CreateDoubleSidedAttr().Set(
        True
    )

  fuzz_helpers.assert_mutation_matches_offline(
      'lights/emissive_material_plane.usda',
      mutate,
      output_prefix='fuzz_double_sided_emissive',
  )


def _subdiv_cube_puckering(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Cube/Cube')
  points = np.array(mesh.GetPointsAttr().Get())
  points[0] += [1.0, 1.0, 1.0]
  points[3] -= [1.0, 1.0, 1.0]
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))


def _subdiv_scheme_to_none(stage: Usd.Stage) -> None:
  UsdGeom.Mesh.Get(stage, '/root/Cube/Cube').GetSubdivisionSchemeAttr().Set(
      'none'
  )


def _subdiv_plane_wobble(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Plane/Plane')
  points = np.array(mesh.GetPointsAttr().Get())
  points[0] += np.array([0.0, 0.0, 0.5])
  points[2] -= np.array([0.0, 0.0, 0.5])
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))


def _subdiv_plane_translate_z(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Plane/Plane')
  points = np.array(mesh.GetPointsAttr().Get())
  points[:, 2] += 1.0
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))


_SUBDIV_CASES = [
    (
        'cube_nonuniform',
        'shapes/subdiv_cube.usda',
        _scale_points('/root/Cube/Cube', (1.5, 0.5, 1.0)),
        3,
    ),
    (
        'cube_implosion',
        'shapes/subdiv_cube.usda',
        _scale_points('/root/Cube/Cube', 0.05),
        2,
    ),
    (
        'cube_expand',
        'shapes/subdiv_cube.usda',
        _scale_points('/root/Cube/Cube', 3.0),
        3,
    ),
    ('cube_puckering', 'shapes/subdiv_cube.usda', _subdiv_cube_puckering, 2),
    ('scheme_to_none', 'shapes/subdiv_cube.usda', _subdiv_scheme_to_none, 3),
    (
        'plane_scale',
        'shapes/subdiv_plane.usda',
        _scale_points('/root/Plane/Plane', 1.5),
        None,
    ),
    ('plane_wobble', 'shapes/subdiv_plane.usda', _subdiv_plane_wobble, None),
    (
        'plane_translate_z',
        'shapes/subdiv_plane.usda',
        _subdiv_plane_translate_z,
        None,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate', 'refine_level'),
    _SUBDIV_CASES,
    ids=[c[0] for c in _SUBDIV_CASES],
)
def test_subdiv_mutations(
    name: str,
    scene: str,
    mutate: fuzz_helpers.StageCallback,
    refine_level: int | None,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene,
      mutate,
      output_prefix=f'fuzz_subdiv_{name}',
      refine_level=refine_level,
  )


def _subsets_edit_materials(stage: Usd.Stage) -> None:
  UsdShade.Shader.Get(stage, '/root/_materials/red/Principled_BSDF').GetInput(
      'diffuseColor'
  ).Set(Gf.Vec3f(0.1, 0.9, 0.2))
  UsdShade.Shader.Get(stage, '/root/_materials/blue/Principled_BSDF').GetInput(
      'diffuseColor'
  ).Set(Gf.Vec3f(0.9, 0.2, 0.9))


def _unbind_subsets(*names: str) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    for name in names:
      UsdShade.MaterialBindingAPI(
          stage.GetPrimAtPath(f'/root/Cube/Cube/{name}')
      ).UnbindAllBindings()

  return _mutate


def _rebind_subsets(
    mapping: dict[str, str], deactivate_light: bool = False
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    for subset, mat_name in mapping.items():
      mat = UsdShade.Material.Get(stage, f'/root/_materials/{mat_name}')
      UsdShade.MaterialBindingAPI(
          stage.GetPrimAtPath(f'/root/Cube/Cube/{subset}')
      ).Bind(mat)
    if deactivate_light:
      stage.GetPrimAtPath('/root/Light/Light').SetActive(False)

  return _mutate


def _subsets_bind_emissive(stage: Usd.Stage) -> None:
  em_mat = UsdShade.Material.Define(stage, '/root/_materials/EmissiveSubset')
  em_shd = UsdShade.Shader.Define(stage, '/root/_materials/EmissiveSubset/Shd')
  em_shd.CreateIdAttr('UsdPreviewSurface')
  em_shd.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(2.0, 0.2, 0.2)
  )
  em_mat.CreateSurfaceOutput().ConnectToSource(
      em_shd.CreateOutput('surface', Sdf.ValueTypeNames.Token)
  )
  UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/root/Cube/Cube/red')).Bind(
      em_mat
  )


_SUBSET_CASES = [
    ('edit_materials', _subsets_edit_materials),
    ('unbind_single', _unbind_subsets('red')),
    ('unbind_all', _unbind_subsets('default', 'red', 'blue')),
    (
        'cyclic_rebind',
        _rebind_subsets({'default': 'blue', 'red': 'default', 'blue': 'red'}),
    ),
    (
        'rebind_all_to_red',
        _rebind_subsets({'default': 'red', 'red': 'red', 'blue': 'red'}),
    ),
    ('bind_emissive', _subsets_bind_emissive),
    (
        'rebind_and_deactivate_light',
        _rebind_subsets({'red': 'blue'}, deactivate_light=True),
    ),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _SUBSET_CASES,
    ids=[c[0] for c in _SUBSET_CASES],
)
def test_geom_subset_mutations(
    name: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/geom_subsets.usda',
      mutate,
      output_prefix=f'fuzz_subsets_{name}',
  )


def _curves_scale_widths(
    factor: float, unbind: bool = False
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    curves = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
    if unbind:
      UsdShade.MaterialBindingAPI(curves.GetPrim()).UnbindAllBindings()
    widths = np.array(curves.GetWidthsAttr().Get()) * factor
    curves.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))

  return _mutate


def _curves_interleaved_widths(stage: Usd.Stage) -> None:
  curves = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
  widths = np.array(curves.GetWidthsAttr().Get())
  widths[::2] *= 3.0
  widths[1::2] *= 0.2
  curves.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))


def _curves_rebind_metallic(stage: Usd.Stage) -> None:
  new_mat = UsdShade.Material.Define(stage, '/root/_materials/CurveMat')
  new_shader = UsdShade.Shader.Define(stage, '/root/_materials/CurveMat/Shd')
  new_shader.CreateIdAttr('UsdPreviewSurface')
  new_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(0.9, 0.2, 0.2)
  )
  new_shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.8)
  new_shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.1)
  new_mat.CreateSurfaceOutput().ConnectToSource(
      new_shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
  )
  UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/root/mycurve/curve')).Bind(
      new_mat, materialPurpose=UsdShade.Tokens.full
  )


_CURVE_CASES = [
    ('widths_massive', _curves_scale_widths(5.0)),
    ('widths_subtle', _curves_scale_widths(0.1)),
    ('widths_hairline', _curves_scale_widths(0.0001)),
    ('widths_interleaved', _curves_interleaved_widths),
    ('points_uniform_scale', _scale_points('/root/mycurve/curve', 1.5)),
    (
        'points_nonuniform_z',
        _scale_points('/root/mycurve/curve', (1.0, 1.0, 10.0)),
    ),
    ('rebind_metallic', _curves_rebind_metallic),
    ('unbind_and_thin', _curves_scale_widths(0.05, unbind=True)),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _CURVE_CASES,
    ids=[c[0] for c in _CURVE_CASES],
)
def test_curves_mutations(
    name: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/curve.usda', mutate, output_prefix=f'fuzz_curves_{name}'
  )


def test_multicurves_opposite_rotations() -> None:
  def setup(stage: Usd.Stage) -> None:
    orig = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
    cloned = UsdGeom.BasisCurves.Define(stage, '/root/mycurve/curve2')
    cloned.GetPointsAttr().Set(orig.GetPointsAttr().Get())
    cloned.GetWidthsAttr().Set(orig.GetWidthsAttr().Get())
    cloned.GetCurveVertexCountsAttr().Set(orig.GetCurveVertexCountsAttr().Get())
    cloned.GetExtentAttr().Set(orig.GetExtentAttr().Get())
    mat = UsdShade.Material.Get(stage, '/root/_materials/Material_001')
    UsdShade.MaterialBindingAPI.Apply(cloned.GetPrim()).Bind(mat)

  def mutate(stage: Usd.Stage) -> None:
    UsdGeom.Xformable(
        stage.GetPrimAtPath('/root/mycurve/curve')
    ).AddRotateXYZOp(opSuffix='c_rot1').Set((0.0, 0.0, 45.0))
    UsdGeom.Xformable(
        stage.GetPrimAtPath('/root/mycurve/curve2')
    ).AddRotateXYZOp(opSuffix='c_rot2').Set((0.0, 0.0, -45.0))

  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/curve.usda',
      mutate,
      setup=setup,
      output_prefix='fuzz_multicurves_opposite_rotations',
  )


def _setup_gaussian_splats(stage: Usd.Stage) -> None:
  stage.GetPrimAtPath('/Render/PrimarySettings').CreateAttribute(
      'mitsuba:integrator:type', Sdf.ValueTypeNames.String
  ).Set('volprim_rf_basic')


def test_gaussian_splats_transform_and_primvars() -> None:
  def step1_transform_and_primvars(stage: Usd.Stage) -> None:
    xform = UsdGeom.Xformable.Get(stage, '/World/gaussian_splats')
    xform.AddTranslateOp(opSuffix='fuzz_trans').Set(Gf.Vec3d(0.2, -0.3, 0.1))
    xform.AddRotateXYZOp(opSuffix='fuzz_rot').Set(Gf.Vec3f(25.0, -40.0, 10.0))
    xform.AddScaleOp(opSuffix='fuzz_scale').Set(Gf.Vec3f(1.3, 1.3, 1.3))

    splats = UsdVol.ParticleField3DGaussianSplat.Get(
        stage, '/World/gaussian_splats'
    )
    scales = np.array(splats.GetScalesAttr().Get()) * 1.3
    splats.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))

    sh_attr = splats.GetRadianceSphericalHarmonicsCoefficientsAttr()
    sh_coeffs = np.array(sh_attr.Get())
    sh_coeffs[..., 0], sh_coeffs[..., 2] = (
        sh_coeffs[..., 2].copy(),
        sh_coeffs[..., 0].copy(),
    )
    sh_attr.Set(Vt.Vec3fArray.FromNumpy(sh_coeffs))

    opacities = np.full(len(sh_coeffs), 0.5, dtype=np.float32)
    splats.GetOpacitiesAttr().Set(Vt.FloatArray.FromNumpy(opacities))

  def step2_opacity_only(stage: Usd.Stage) -> None:
    # Pure opacity-only mutation with near-zero/sub-threshold values exercises
    # in-place opacity clamping and proxy mesh recomputation when
    # geometry_dirty is False.
    splats = UsdVol.ParticleField3DGaussianSplat.Get(
        stage, '/World/gaussian_splats'
    )
    count = len(splats.GetOpacitiesAttr().Get())
    mixed = np.linspace(0.0, 0.9, count, dtype=np.float32)
    splats.GetOpacitiesAttr().Set(Vt.FloatArray.FromNumpy(mixed))

  results = fuzz_helpers.assert_mutation_matches_offline(
      'shapes/gaussian_splats.usda',
      [step1_transform_and_primvars, step2_opacity_only],
      setup=_setup_gaussian_splats,
      output_prefix='fuzz_gaussian_splats_primvars',
      camera_path='/World/camera',
      atol=0.05,
  )
  assert np.max(results[0][0][..., :3]) > 0.05


def test_gaussian_splats_visibility_active_cycle() -> None:
  def step1_invisible(stage: Usd.Stage) -> None:
    UsdGeom.Imageable(
        stage.GetPrimAtPath('/World/gaussian_splats')
    ).MakeInvisible()

  def step2_visible(stage: Usd.Stage) -> None:
    UsdGeom.Imageable(
        stage.GetPrimAtPath('/World/gaussian_splats')
    ).MakeVisible()

  def step3_inactive(stage: Usd.Stage) -> None:
    stage.GetPrimAtPath('/World/gaussian_splats').SetActive(False)

  results = fuzz_helpers.assert_mutation_matches_offline(
      'shapes/gaussian_splats.usda',
      [step1_invisible, step2_visible, step3_inactive],
      setup=_setup_gaussian_splats,
      output_prefix='fuzz_gaussian_splats_vis_active',
      camera_path='/World/camera',
      atol=0.05,
  )
  assert np.max(results[0][0][..., :3]) > 0.05
  assert np.max(results[1][0][..., :3]) < 0.01
  np.testing.assert_allclose(results[0][0], results[2][0], atol=0.05)
  assert np.max(results[3][0][..., :3]) < 0.01
