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

"""Fuzz tests for transforms, hierarchy, prim lifecycle, and compound edits."""

from __future__ import annotations

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
from pxr import Vt
import pytest

from hdmitsuba.tests.fuzzing import fuzz_helpers


def _clone_mesh(
    stage: Usd.Stage,
    source_path: str,
    target_path: str,
    offset: tuple[float, float, float],
    subdiv_scheme: str = 'none',
    copy_normals: bool = False,
) -> UsdGeom.Mesh:
  orig = UsdGeom.Mesh.Get(stage, source_path)
  cloned = UsdGeom.Mesh.Define(stage, target_path)
  cloned.GetPointsAttr().Set(orig.GetPointsAttr().Get())
  cloned.GetFaceVertexCountsAttr().Set(orig.GetFaceVertexCountsAttr().Get())
  cloned.GetFaceVertexIndicesAttr().Set(orig.GetFaceVertexIndicesAttr().Get())
  cloned.GetExtentAttr().Set(orig.GetExtentAttr().Get())
  cloned.GetSubdivisionSchemeAttr().Set(subdiv_scheme)
  if copy_normals:
    cloned.GetNormalsAttr().Set(orig.GetNormalsAttr().Get())
    cloned.SetNormalsInterpolation(orig.GetNormalsInterpolation())
  st_attr = orig.GetPrim().GetAttribute('primvars:st')
  if st_attr.IsValid():
    cloned.GetPrim().CreateAttribute('primvars:st', st_attr.GetTypeName()).Set(
        st_attr.Get()
    )
  cloned.AddTranslateOp().Set(offset)
  material = UsdShade.Material.Get(stage, '/root/_materials/Material')
  UsdShade.MaterialBindingAPI.Apply(cloned.GetPrim()).Bind(material)
  return cloned


def _xform_compound_srt(stage: Usd.Stage) -> None:
  xform = UsdGeom.Xformable.Get(stage, '/root/Cube')
  xform.AddScaleOp(opSuffix='seq_scale').Set((0.8, 1.1, 0.9))
  xform.AddRotateXYZOp(opSuffix='seq_rotate').Set((10.0, -10.0, 20.0))
  xform.AddTranslateOp(opSuffix='seq_translate').Set((-0.1, 0.2, 0.1))


def _xform_deep_mesh(stage: Usd.Stage) -> None:
  xform = UsdGeom.Xformable.Get(stage, '/root/Cube/Cube')
  xform.AddRotateXYZOp(opSuffix='fuzz_deep').Set((10.0, 20.0, 30.0))


def _xform_nested_chain(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root/Cube').AddRotateXYZOp(
      opSuffix='chain_p'
  ).Set((15.0, 0.0, 0.0))
  UsdGeom.Xformable.Get(stage, '/root/Cube/Cube').AddTranslateOp(
      opSuffix='chain_c'
  ).Set((0.0, 0.5, 0.0))


def _xform_massive_world_scale(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root').AddScaleOp(opSuffix='fuzz_root').Set(
      (20.0, 20.0, 20.0)
  )


def _xform_subsets_parent(stage: Usd.Stage) -> None:
  parent = UsdGeom.Xformable.Get(stage, '/root/Cube')
  parent.AddScaleOp(opSuffix='fuzz_s').Set((1.2, 0.8, 1.1))
  parent.AddTranslateOp(opSuffix='fuzz_t').Set((0.2, -0.1, 0.2))


def _xform_multimesh_collision(stage: Usd.Stage) -> None:
  UsdGeom.Xformable(stage.GetPrimAtPath('/root/Meshes/Mesh1')).AddTranslateOp(
      opSuffix='collide1'
  ).Set((0.5, 0.0, 0.0))
  UsdGeom.Xformable(stage.GetPrimAtPath('/root/Meshes/Mesh2')).AddTranslateOp(
      opSuffix='collide2'
  ).Set((-0.5, 0.0, 0.0))


_XFORM_CASES = [
    ('compound_srt', 'shapes/cube.usda', _xform_compound_srt),
    ('deep_mesh', 'shapes/cube.usda', _xform_deep_mesh),
    ('nested_chain', 'shapes/cube.usda', _xform_nested_chain),
    ('massive_world_scale', 'shapes/cube.usda', _xform_massive_world_scale),
    ('subsets_parent', 'shapes/geom_subsets.usda', _xform_subsets_parent),
    (
        'multimesh_collision',
        'materials/nodegraphs.usda',
        _xform_multimesh_collision,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _XFORM_CASES,
    ids=[c[0] for c in _XFORM_CASES],
)
def test_xform_mutations(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_xform_{name}'
  )


def test_shared_hierarchy_curve_and_subdiv() -> None:
  def setup(stage: Usd.Stage) -> None:
    subdiv = UsdGeom.Mesh.Define(stage, '/root/mycurve/SharedMesh')
    subdiv.GetPointsAttr().Set(
        [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)]
    )
    subdiv.GetFaceVertexCountsAttr().Set([4])
    subdiv.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    subdiv.GetSubdivisionSchemeAttr().Set('catmullClark')
    mat = UsdShade.Material.Get(stage, '/root/_materials/Material_001')
    UsdShade.MaterialBindingAPI.Apply(subdiv.GetPrim()).Bind(mat)

  def mutate(stage: Usd.Stage) -> None:
    UsdGeom.Xformable.Get(stage, '/root/mycurve').AddRotateXYZOp(
        opSuffix='fuzz_shared'
    ).Set((45.0, 30.0, 15.0))

  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/curve.usda',
      mutate,
      setup=setup,
      output_prefix='fuzz_shared_hierarchy_curve_subdiv',
  )


def _insert_sphere(stage: Usd.Stage) -> None:
  sphere = UsdGeom.Sphere.Define(stage, '/root/FuzzSphere')
  sphere.GetRadiusAttr().Set(0.5)
  sphere.AddTranslateOp().Set((1.5, 0.0, 0.0))
  mat = UsdShade.Material.Get(stage, '/root/_materials/Material')
  UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(mat)


def _insert_second_cube(stage: Usd.Stage) -> None:
  _clone_mesh(
      stage,
      '/root/Cube/Cube',
      '/root/Cube2',
      (2.5, 0.0, 0.0),
      copy_normals=True,
  )


def _insert_three_overlapping_cubes(stage: Usd.Stage) -> None:
  for i, offset in enumerate(
      [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)]
  ):
    _clone_mesh(stage, '/root/Cube/Cube', f'/root/OverlapCube_{i}', offset)


def _insert_second_subdiv_cube(stage: Usd.Stage) -> None:
  _clone_mesh(
      stage,
      '/root/Cube/Cube',
      '/root/CubeSubdivClone',
      (2.0, 2.0, 0.0),
      subdiv_scheme='catmullClark',
  )


_INSERT_CASES = [
    ('sphere', 'shapes/cube.usda', _insert_sphere, None),
    ('second_cube', 'shapes/cube.usda', _insert_second_cube, None),
    (
        'three_overlapping_cubes',
        'shapes/cube.usda',
        _insert_three_overlapping_cubes,
        None,
    ),
    (
        'second_subdiv_cube',
        'shapes/subdiv_cube.usda',
        _insert_second_subdiv_cube,
        2,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate', 'refine_level'),
    _INSERT_CASES,
    ids=[c[0] for c in _INSERT_CASES],
)
def test_dynamic_prim_insertion(
    name: str,
    scene: str,
    mutate: fuzz_helpers.StageCallback,
    refine_level: int | None,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene,
      mutate,
      output_prefix=f'fuzz_insert_{name}',
      refine_level=refine_level,
  )


def test_active_reactivation_and_light_deactivation() -> None:
  def step1_deactivate_cube(stage: Usd.Stage) -> None:
    stage.GetPrimAtPath('/root/Cube').SetActive(False)

  def step2_reactivate_cube(stage: Usd.Stage) -> None:
    stage.GetPrimAtPath('/root/Cube').SetActive(True)

  def step3_unbind_and_deactivate_light(stage: Usd.Stage) -> None:
    UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath('/root/Cube/Cube')
    ).UnbindAllBindings()
    stage.GetPrimAtPath('/root/Light').SetActive(False)

  results = fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda',
      [
          step1_deactivate_cube,
          step2_reactivate_cube,
          step3_unbind_and_deactivate_light,
      ],
      output_prefix='fuzz_active_lifecycle',
  )
  assert np.max(results[1][0][..., :3]) < 0.01
  assert np.max(results[3][0][..., :3]) < 0.01


def _compound_cube_overload(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Cube/Cube')
  points = np.array(mesh.GetPointsAttr().Get()) * 1.1
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  UsdGeom.Xformable.Get(stage, '/root/Cube').AddRotateXYZOp(
      opSuffix='ovl_rot'
  ).Set((5.0, 10.0, 15.0))

  shader = UsdShade.Shader.Get(
      stage, '/root/_materials/Material/Principled_BSDF'
  )
  shader.GetInput('diffuseColor').Set(Gf.Vec3f(0.8, 0.9, 0.2))
  shader.GetInput('roughness').Set(0.3)
  shader.GetInput('metallic').Set(0.7)
  shader.GetInput('clearcoat').Set(0.8)
  shader.GetInput('clearcoatRoughness').Set(0.15)
  shader.GetInput('specular').Set(0.4)

  camera = UsdGeom.Camera.Get(stage, '/root/Camera/Camera')
  camera.GetFocalLengthAttr().Set(0.55)
  camera.GetHorizontalApertureOffsetAttr().Set(0.05)
  camera.GetVerticalApertureOffsetAttr().Set(-0.05)
  camera.GetClippingRangeAttr().Set(Gf.Vec2f(2.0, 50.0))
  UsdGeom.Xformable.Get(stage, '/root/Camera').AddTranslateOp(
      opSuffix='ovl_trans'
  ).Set((0.1, -0.1, 0.1))

  sphere_light = UsdLux.SphereLight.Get(stage, '/root/Light/Light')
  sphere_light.GetIntensityAttr().Set(300.0)
  sphere_light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.8, 0.8))
  extra_light = UsdLux.SphereLight.Define(stage, '/root/OverloadSphere')
  extra_light.CreateTreatAsPointAttr(True)
  extra_light.CreateIntensityAttr(150.0)
  extra_light.CreateColorAttr(Gf.Vec3f(0.2, 0.8, 0.8))
  extra_light.AddTranslateOp().Set((-3.0, 3.0, 3.0))


def _compound_curves(stage: Usd.Stage) -> None:
  curves = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
  widths = np.array(curves.GetWidthsAttr().Get()) * 1.5
  curves.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))
  UsdLux.SphereLight.Get(stage, '/root/Point').GetIntensityAttr().Set(100.0)
  UsdShade.Shader.Get(
      stage, '/root/_materials/Material_001/Principled_BSDF'
  ).GetInput('diffuseColor').Set(Gf.Vec3f(0.8, 0.9, 0.2))


def _compound_materials_macro(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Sphere_003/Sphere_003')
  points = np.array(mesh.GetPointsAttr().Get()) * 1.05
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  UsdGeom.Xformable.Get(stage, '/root/Sphere_003').AddTranslateOp(
      opSuffix='macro_t'
  ).Set((0.1, 0.1, 0.1))

  shader = UsdShade.Shader.Get(stage, '/root/_materials/ground/Principled_BSDF')
  shader.GetInput('diffuseColor').Set(Gf.Vec3f(0.8, 0.2, 0.8))
  shader.GetInput('roughness').Set(0.2)
  shader.GetInput('metallic').Set(0.5)

  light = UsdLux.SphereLight.Define(stage, '/root/MacroLight')
  light.CreateTreatAsPointAttr(True)
  light.CreateIntensityAttr(20.0)
  light.CreateColorAttr(Gf.Vec3f(0.8, 1.0, 0.8))
  light.AddTranslateOp().Set((0.0, 0.0, 4.0))


_COMPOUND_CASES = [
    ('cube_overload', 'shapes/cube.usda', _compound_cube_overload),
    ('curves', 'shapes/curve.usda', _compound_curves),
    ('materials_macro', 'materials/materials.usda', _compound_materials_macro),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _COMPOUND_CASES,
    ids=[c[0] for c in _COMPOUND_CASES],
)
def test_compound_stress(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_compound_{name}'
  )
