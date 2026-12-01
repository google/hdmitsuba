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

"""Fuzz tests for materials, bindings, UV textures, nodegraphs, and fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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

_CUBE_SHADER = '/root/_materials/Material/Principled_BSDF'
_CHECKER_SHADER = '/root/_materials/ground/myshader/nested_bsdf/base_color'


def _set_cube_inputs(**inputs: Any) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    shader = UsdShade.Shader.Get(stage, _CUBE_SHADER)
    for name, value in inputs.items():
      inp = shader.GetInput(name)
      if not inp:
        type_name = (
            Sdf.ValueTypeNames.Color3f
            if isinstance(value, Gf.Vec3f)
            else Sdf.ValueTypeNames.Float
        )
        inp = shader.CreateInput(name, type_name)
      inp.Set(value)

  return _mutate


def _add_env_dome(**shader_inputs: Any) -> fuzz_helpers.StageCallback:
  def _setup(stage: Usd.Stage) -> None:
    UsdLux.DomeLight.Define(stage, '/root/SpecDome').CreateIntensityAttr(1.0)
    if shader_inputs:
      _set_cube_inputs(**shader_inputs)(stage)

  return _setup


_PREVIEW_SURFACE_CASES = [
    (
        'diffuse_color',
        None,
        _set_cube_inputs(diffuseColor=Gf.Vec3f(0.1, 0.8, 0.2)),
    ),
    (
        'diffuse_black',
        None,
        _set_cube_inputs(diffuseColor=Gf.Vec3f(0.0, 0.0, 0.0)),
    ),
    (
        'emissive',
        None,
        _set_cube_inputs(emissiveColor=Gf.Vec3f(0.5, 0.1, 0.1)),
    ),
    ('opacity', None, _set_cube_inputs(opacity=0.5)),
    (
        'transmissive_ior',
        _set_cube_inputs(opacity=0.5),
        _set_cube_inputs(ior=2.2),
    ),
    ('clearcoat', _add_env_dome(), _set_cube_inputs(clearcoat=1.0)),
    (
        'clearcoat_rough',
        _add_env_dome(),
        _set_cube_inputs(clearcoat=1.0, clearcoatRoughness=0.5),
    ),
    (
        'clearcoat_mirror',
        _add_env_dome(),
        _set_cube_inputs(clearcoat=1.0, clearcoatRoughness=0.0),
    ),
    (
        'clearcoat_on_black',
        None,
        _set_cube_inputs(
            diffuseColor=Gf.Vec3f(0.0, 0.0, 0.0),
            clearcoat=1.0,
            clearcoatRoughness=0.1,
        ),
    ),
    (
        'clearcoat_roughness_specular_grid',
        None,
        _set_cube_inputs(clearcoat=0.9, roughness=0.05, specular=0.1),
    ),
    (
        'ior_and_zero_specular',
        _add_env_dome(roughness=0.1),
        _set_cube_inputs(ior=2.5, specular=0.0),
    ),
    (
        'diffuse_to_metal_mirror',
        None,
        _set_cube_inputs(metallic=1.0, roughness=0.0),
    ),
]


@pytest.mark.parametrize(
    ('name', 'setup', 'mutate'),
    _PREVIEW_SURFACE_CASES,
    ids=[c[0] for c in _PREVIEW_SURFACE_CASES],
)
def test_preview_surface_param_mutations(
    name: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda',
      mutate,
      setup=setup,
      output_prefix=f'fuzz_preview_{name}',
  )


_PREVIEW_EXTREME_CASES = [
    (
        'roughness_extremes',
        [_set_cube_inputs(roughness=0.0), _set_cube_inputs(roughness=1.0)],
    ),
    (
        'metallic_extremes',
        [_set_cube_inputs(metallic=1.0), _set_cube_inputs(metallic=0.0)],
    ),
]


@pytest.mark.parametrize(
    ('name', 'steps'),
    _PREVIEW_EXTREME_CASES,
    ids=[c[0] for c in _PREVIEW_EXTREME_CASES],
)
def test_preview_surface_extreme_transitions(
    name: str, steps: Sequence[fuzz_helpers.StageCallback]
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda', steps, output_prefix=f'fuzz_preview_{name}'
  )


@pytest.mark.parametrize(
    ('input_name', 'value'),
    [('metallic', 1.0), ('roughness', 0.1)],
    ids=['metallic', 'roughness'],
)
def test_textured_ground_material_params(input_name: str, value: float) -> None:
  def mutate(stage: Usd.Stage) -> None:
    UsdShade.Shader.Get(
        stage, '/root/_materials/ground/Principled_BSDF'
    ).GetInput(input_name).Set(value)

  fuzz_helpers.assert_mutation_matches_offline(
      'materials/materials.usda',
      mutate,
      output_prefix=f'fuzz_textured_ground_{input_name}',
  )


def _rebind_new_cube_material(stage: Usd.Stage) -> None:
  new_mat = UsdShade.Material.Define(stage, '/root/_materials/NewMaterial')
  new_shd = UsdShade.Shader.Define(stage, '/root/_materials/NewMaterial/Shader')
  new_shd.CreateIdAttr('UsdPreviewSurface')
  new_shd.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(0.2, 0.3, 0.8)
  )
  new_mat.CreateSurfaceOutput().ConnectToSource(
      new_shd.CreateOutput('surface', Sdf.ValueTypeNames.Token)
  )
  UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/root/Cube/Cube')).Bind(
      new_mat
  )


def _unbind_prims(*paths: str) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    for path in paths:
      UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).UnbindAllBindings()

  return _mutate


_BINDING_CASES = [
    ('rebind_new_material', 'shapes/cube.usda', _rebind_new_cube_material),
    ('unbind_cube', 'shapes/cube.usda', _unbind_prims('/root/Cube/Cube')),
    (
        'unbind_multiple_meshes',
        'materials/nodegraphs.usda',
        _unbind_prims(
            '/root/Meshes/Mesh1', '/root/Meshes/Mesh2', '/root/Meshes/Mesh3'
        ),
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _BINDING_CASES,
    ids=[c[0] for c in _BINDING_CASES],
)
def test_material_binding_mutations(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_binding_{name}'
  )


def _checker_color0(stage: Usd.Stage) -> None:
  UsdShade.Shader.Get(stage, _CHECKER_SHADER).GetInput('color0').Set(
      Gf.Vec3f(0.1, 0.1, 0.9)
  )


def _checker_swap_colors(stage: Usd.Stage) -> None:
  shader = UsdShade.Shader.Get(stage, _CHECKER_SHADER)
  c0 = shader.GetInput('color0').Get()
  c1 = shader.GetInput('color1').Get()
  shader.GetInput('color0').Set(c1)
  shader.GetInput('color1').Set(c0)


def _checker_uv_scale(scale: float) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdShade.Shader.Get(stage, _CHECKER_SHADER).GetInput('to_uv').Set(
        Gf.Matrix3d(scale, 0, 0, 0, scale, 0, 0, 0, 1.0)
    )

  return _mutate


_CHECKERBOARD_CASES = [
    ('color0', _checker_color0),
    ('swap_colors', _checker_swap_colors),
    ('uv_scale_10', _checker_uv_scale(10.0)),
    ('uv_scale_50', _checker_uv_scale(50.0)),
    ('uv_scale_0_05', _checker_uv_scale(0.05)),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _CHECKERBOARD_CASES,
    ids=[c[0] for c in _CHECKERBOARD_CASES],
)
def test_checkerboard_mutations(
    name: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'materials/checkerboard.usda',
      mutate,
      output_prefix=f'fuzz_checkerboard_{name}',
  )


def test_bitmap_to_uv_translation() -> None:
  # Step 1 scales UVs by 4 and shifts by (0.25, 0.4) (row-vector convention:
  # translation in the last row). Step 2 drops the translation so we assert
  # the offset visibly moves the texture in both Hydra and offline.
  def step1_scale_and_shift(stage: Usd.Stage) -> None:
    shader = UsdShade.Shader.Get(
        stage, '/root/_materials/ground/myshader/base_color'
    )
    shader.CreateInput('to_uv', Sdf.ValueTypeNames.Matrix3d).Set(
        Gf.Matrix3d(4.0, 0, 0, 0, 4.0, 0, 0.25, 0.4, 1.0)
    )

  def step2_scale_only(stage: Usd.Stage) -> None:
    shader = UsdShade.Shader.Get(
        stage, '/root/_materials/ground/myshader/base_color'
    )
    shader.GetInput('to_uv').Set(Gf.Matrix3d(4.0, 0, 0, 0, 4.0, 0, 0, 0, 1.0))

  results = fuzz_helpers.assert_mutation_matches_offline(
      'materials/mitsuba_bitmap.usda',
      [step1_scale_and_shift, step2_scale_only],
      output_prefix='fuzz_bitmap_to_uv_translation',
      change_atol=0.05,
  )
  assert not np.allclose(results[1][1], results[2][1], atol=0.05)


def _disconnect_input(path: str, input_name: str) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdShade.Shader.Get(stage, path).GetInput(input_name).SetConnectedSources(
        []
    )

  return _mutate


def _disconnect_output(
    path: str, output_name: str
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdShade.Material.Get(stage, path).GetOutput(
        output_name
    ).SetConnectedSources([])

  return _mutate


def _nodegraph_encapsulated_color(stage: Usd.Stage) -> None:
  UsdShade.Shader.Get(
      stage, '/root/_materials/encapsulation/NodeGraph/Shader'
  ).GetInput('diffuseColor').Set(Gf.Vec3f(0.9, 0.2, 0.8))


def _nodegraph_override_ior_opacity(stage: Usd.Stage) -> None:
  shader = UsdShade.Shader.Get(stage, '/root/_materials/preview_input/Shader')
  shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.9)
  shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(0.6)


_NODEGRAPH_CASES = [
    ('encapsulated_color', _nodegraph_encapsulated_color),
    (
        'disconnect_mitsuba_input',
        _disconnect_input(
            '/root/_materials/mitsuba_input/Shader', 'reflectance'
        ),
    ),
    (
        'disconnect_preview_input',
        _disconnect_input(
            '/root/_materials/preview_input/Shader', 'diffuseColor'
        ),
    ),
    (
        'disconnect_mitsuba_surface_fallback',
        _disconnect_output(
            '/root/_materials/mitsuba_context', 'mitsuba:surface'
        ),
    ),
    ('override_ior_opacity', _nodegraph_override_ior_opacity),
    (
        'disconnect_surface_output',
        _disconnect_output('/root/_materials/encapsulation', 'surface'),
    ),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _NODEGRAPH_CASES,
    ids=[c[0] for c in _NODEGRAPH_CASES],
)
def test_nodegraph_mutations(
    name: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'materials/nodegraphs.usda',
      mutate,
      output_prefix=f'fuzz_nodegraph_{name}',
  )


def _displacement_points_and_diffuse(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Plane/Plane')
  points = np.array(mesh.GetPointsAttr().Get()) * 1.5
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  UsdShade.Shader.Get(stage, _CUBE_SHADER).GetInput('diffuseColor').Set(
      Gf.Vec3f(0.9, 0.1, 0.1)
  )


def _texture_fallback_color(stage: Usd.Stage) -> None:
  UsdShade.Shader.Get(
      stage, '/root/_materials/Material/Texture_Fallback_Test'
  ).GetInput('fallback').Set(Gf.Vec4f(0.0, 0.0, 1.0, 1.0))


_DISPLACEMENT_AND_FALLBACK_CASES = [
    (
        'displacement_points_and_diffuse',
        'shapes/displacement_preview_surface.usda',
        _displacement_points_and_diffuse,
    ),
    (
        'displacement_disconnect',
        'shapes/displacement_preview_surface.usda',
        _disconnect_output('/root/_materials/Material', 'displacement'),
    ),
    (
        'texture_fallback_color',
        'materials/texture_fallback.usda',
        _texture_fallback_color,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _DISPLACEMENT_AND_FALLBACK_CASES,
    ids=[c[0] for c in _DISPLACEMENT_AND_FALLBACK_CASES],
)
def test_displacement_and_fallback_mutations(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_{name}'
  )
