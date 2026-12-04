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

"""Fuzz tests for inline BSDF, wrapper, shape, lifecycle, and compound edits."""

from __future__ import annotations

from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
from pxr import Vt

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers

_BSDF_PREFIX = 'mitsuba:shape:bsdf:'


def _set_bsdf(
    prim: Usd.Prim,
    params: dict[str, object],
    *,
    clear_existing: bool = False,
) -> None:
  if clear_existing:
    fuzz_helpers.clear_attrs(prim, _BSDF_PREFIX)
  fuzz_helpers.set_attrs(
      prim, {f'{_BSDF_PREFIX}{key}': value for key, value in params.items()}
  )


def test_inline_bsdf_plugin_family_live_updates():
  """Sweeps Mitsuba's core inline BSDF plugins on a live shape prim."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44), spp=96, integrator_type='path'
  )
  subject_prim = stage.GetPrimAtPath('/World/Subject')

  steps: list[tuple[str, bool, dict[str, object], float]] = [
      (
          'diffuse_green',
          False,
          {'type': 'diffuse', 'reflectance': Gf.Vec3f(0.15, 0.8, 0.25)},
          0.05,
      ),
      (
          'diffuse_magenta_in_place',
          False,
          {'reflectance': Gf.Vec3f(0.85, 0.2, 0.6)},
          0.05,
      ),
      (
          'conductor_gold',
          True,
          {'type': 'conductor', 'material': 'Au'},
          0.06,
      ),
      (
          'roughconductor_aniso_gold',
          True,
          {
              'type': 'roughconductor',
              'distribution': 'ggx',
              'alpha_u': 0.04,
              'alpha_v': 0.35,
              'specular_reflectance': Gf.Vec3f(0.95, 0.75, 0.35),
          },
          0.06,
      ),
      (
          'roughconductor_rougher_cyan_in_place',
          False,
          {
              'alpha_u': 0.45,
              'specular_reflectance': Gf.Vec3f(0.4, 0.85, 1.0),
          },
          0.06,
      ),
      (
          'dielectric_water_133',
          True,
          {'type': 'dielectric', 'int_ior': 1.33},
          0.06,
      ),
      (
          'dielectric_high_ior_22',
          False,
          {'int_ior': 2.2},
          0.06,
      ),
      (
          'roughdielectric_frosted',
          True,
          {'type': 'roughdielectric', 'alpha': 0.22, 'int_ior': 1.5},
          0.07,
      ),
      (
          'thindielectric_bubble',
          True,
          {'type': 'thindielectric', 'int_ior': 1.55},
          0.06,
      ),
      (
          'plastic_nonlinear_blue',
          True,
          {
              'type': 'plastic',
              'diffuse_reflectance': Gf.Vec3f(0.1, 0.3, 0.85),
              'nonlinear': True,
          },
          0.06,
      ),
      (
          'roughplastic_orange',
          True,
          {
              'type': 'roughplastic',
              'diffuse_reflectance': Gf.Vec3f(0.85, 0.35, 0.1),
              'alpha': 0.18,
          },
          0.06,
      ),
      (
          'pplastic_teal',
          True,
          {
              'type': 'pplastic',
              'diffuse_reflectance': Gf.Vec3f(0.15, 0.75, 0.55),
              'alpha': 0.12,
          },
          0.06,
      ),
      (
          'principled_matte_red',
          True,
          {
              'type': 'principled',
              'base_color': Gf.Vec3f(0.9, 0.2, 0.25),
              'metallic': 0.1,
              'roughness': 0.45,
          },
          0.06,
      ),
      (
          'principled_metallic_gold_in_place',
          False,
          {
              'base_color': Gf.Vec3f(0.95, 0.8, 0.25),
              'metallic': 0.95,
              'roughness': 0.12,
          },
          0.06,
      ),
      (
          'principledthin_translucent_leaf',
          True,
          {
              'type': 'principledthin',
              'base_color': Gf.Vec3f(0.3, 0.9, 0.35),
              'diff_trans': 0.8,
              'roughness': 0.3,
          },
          0.06,
      ),
  ]

  _set_bsdf(subject_prim, steps[0][2])
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'bsdf_plugin_family')
  harness.verify(steps[0][0], atol=steps[0][3])

  for label, clear_existing, params, atol in steps[1:]:
    _set_bsdf(subject_prim, params, clear_existing=clear_existing)
    harness.verify(label, atol=atol)


def test_wrapper_bsdfs_and_filtered_bitmap_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44),
      spp=64,
      integrator_type='path',
      include_subject=False,
  )
  card = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/Card',
      [
          (-1.05, -1.0, 0.1),
          (1.05, -1.0, 0.1),
          (1.05, 1.0, -0.3),
          (-1.05, 1.0, -0.3),
      ],
      diffuse_color=(0.7, 0.7, 0.7),
      double_sided=False,
  )
  card_prim = card.GetPrim()
  texture_dir = f'{test_helpers.TEST_ASSETS_PATH}/materials/textures'

  # Start with `nearest` (zero filtered textures in scene).
  _set_bsdf(
      card_prim,
      {
          'type': 'twosided',
          'bsdf:type': 'diffuse',
          'bsdf:reflectance:type': 'bitmap',
          'bsdf:reflectance:filename': f'{texture_dir}/uv_quadrants.png',
          'bsdf:reflectance:filter_type': 'nearest',
      },
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'bsdf_wrappers_textures')
  harness.verify('initial_nearest_bitmap', atol=0.05)

  # Switch to `trilinear` + tiled bitmap (`Scene::has_filtered_textures()`).
  _set_bsdf(
      card_prim,
      {
          'bsdf:reflectance:filter_type': 'trilinear',
          'bsdf:reflectance:filename': f'{texture_dir}/albedo.png',
          'bsdf:reflectance:to_uv': (
              Gf.Matrix4d().SetScale(Gf.Vec3d(3.0, 3.0, 1.0))
          ),
      },
  )
  harness.verify('swapped_to_tiled_trilinear_bitmap', atol=0.05)

  # Wrap in `blendbsdf` mixing cyan diffuse and gold conductor, then shift
  # weight.
  _set_bsdf(
      card_prim,
      {
          'type': 'blendbsdf',
          'weight': 0.1,
          'bsdf_0:type': 'diffuse',
          'bsdf_0:reflectance': Gf.Vec3f(0.1, 0.85, 0.9),
          'bsdf_1:type': 'roughconductor',
          'bsdf_1:alpha': 0.08,
          'bsdf_1:specular_reflectance': Gf.Vec3f(1.0, 0.72, 0.2),
      },
      clear_existing=True,
  )
  harness.verify('blendbsdf_weight_01_mostly_diffuse', atol=0.05)

  _set_bsdf(card_prim, {'weight': 0.92})
  harness.verify('blendbsdf_weight_092_mostly_gold_in_place', atol=0.06)

  # Switch to `mask` BSDF with checkerboard opacity, then raise opacity in
  # place.
  _set_bsdf(
      card_prim,
      {
          'type': 'mask',
          'opacity:type': 'checkerboard',
          'opacity:color0': Gf.Vec3f(1.0, 1.0, 1.0),
          'opacity:color1': Gf.Vec3f(0.0, 0.0, 0.0),
          'opacity:to_uv': Gf.Matrix4d().SetScale(Gf.Vec3d(4.0, 4.0, 1.0)),
          'bsdf:type': 'diffuse',
          'bsdf:reflectance': Gf.Vec3f(0.95, 0.2, 0.35),
      },
      clear_existing=True,
  )
  harness.verify('mask_bsdf_checkerboard_cutout', atol=0.06)

  _set_bsdf(card_prim, {'opacity:color1': Gf.Vec3f(0.85, 0.85, 0.85)})
  harness.verify('mask_bsdf_opacity_raised_in_place', atol=0.06)

  # Switch to `normalmap`, then `bumpmap` with in-place scale edit.
  _set_bsdf(
      card_prim,
      {
          'type': 'normalmap',
          'normalmap:type': 'bitmap',
          'normalmap:filename': f'{texture_dir}/normalmap.png',
          'normalmap:raw': True,
          'bsdf:type': 'roughconductor',
          'bsdf:alpha': 0.2,
      },
      clear_existing=True,
  )
  harness.verify('normalmap_on_roughconductor', atol=0.06)

  _set_bsdf(
      card_prim,
      {
          'type': 'bumpmap',
          'scale': 0.2,
          'texture:type': 'bitmap',
          'texture:filename': f'{texture_dir}/albedo.png',
          'texture:raw': True,
          'texture:to_uv': Gf.Matrix4d().SetScale(Gf.Vec3d(4.0, 4.0, 1.0)),
          'bsdf:type': 'roughplastic',
          'bsdf:diffuse_reflectance': Gf.Vec3f(0.3, 0.5, 0.9),
      },
      clear_existing=True,
  )
  harness.verify('bumpmap_scale_02', atol=0.06)

  _set_bsdf(card_prim, {'scale': 4.0})
  harness.verify('bumpmap_scale_40_in_place', atol=0.06)


def test_mesh_subsets_and_inline_override_roundtrip():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44),
      spp=64,
      integrator_type='path',
      include_subject=False,
  )
  box = fuzz_helpers.add_box_mesh(
      stage,
      '/World/MultiBox',
      half_extents=(0.62, 0.62, 0.62),
      center=(0.0, -0.35, 0.0),
  )
  UsdGeom.Xformable(box).AddRotateXYZOp().Set(Gf.Vec3f(22.0, 35.0, 0.0))
  box_prim = box.GetPrim()

  red_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/SubRed', diffuse_color=(0.9, 0.15, 0.15)
  )
  green_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/SubGreen', diffuse_color=(0.15, 0.85, 0.25)
  )
  gold_material = fuzz_helpers.add_preview_material(
      stage,
      '/World/Materials/SubGold',
      diffuse_color=(0.95, 0.78, 0.2),
      metallic=0.9,
      roughness=0.15,
  )

  UsdGeom.Subset.SetFamilyType(
      box, UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping
  )
  front_subset = UsdGeom.Subset.CreateGeomSubset(
      box,
      'FrontFaces',
      UsdGeom.Tokens.face,
      Vt.IntArray([0, 2]),
      UsdShade.Tokens.materialBind,
  )
  fuzz_helpers.bind_material(front_subset.GetPrim(), red_material)
  top_subset = UsdGeom.Subset.CreateGeomSubset(
      box,
      'TopFaces',
      UsdGeom.Tokens.face,
      Vt.IntArray([4, 5]),
      UsdShade.Tokens.materialBind,
  )
  fuzz_helpers.bind_material(top_subset.GetPrim(), green_material)
  other_subset = UsdGeom.Subset.CreateGeomSubset(
      box,
      'OtherFaces',
      UsdGeom.Tokens.face,
      Vt.IntArray([1, 3]),
      UsdShade.Tokens.materialBind,
  )
  fuzz_helpers.bind_material(other_subset.GetPrim(), gold_material)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'shapes_mesh_subsets')
  harness.verify('initial_geom_subsets', atol=0.05)

  # Reassign face indices between subsets and edit subset shader color.
  front_subset.GetIndicesAttr().Set(Vt.IntArray([4]))
  top_subset.GetIndicesAttr().Set(Vt.IntArray([0, 2, 5]))
  green_shader = UsdShade.Shader.Get(
      stage, '/World/Materials/SubGreen/PreviewSurface'
  )
  green_shader.GetInput('diffuseColor').Set(Gf.Vec3f(0.15, 0.8, 0.95))
  harness.verify('reassigned_subset_indices_and_color', atol=0.05)

  # Override subsets with inline `dielectric`, flip normals, and add transform.
  _set_bsdf(box_prim, {'type': 'dielectric', 'int_ior': 1.55})
  harness.verify('inline_dielectric_overrides_subsets', atol=0.06)

  fuzz_helpers.set_attrs(box_prim, {'mitsuba:shape:flip_normals': True})
  harness.verify('dielectric_flip_normals_true', atol=0.06)

  custom_transform = Gf.Matrix4d().SetScale(
      Gf.Vec3d(0.85, 1.25, 0.85)
  ) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(-0.3, 0.1, 0.15))
  transform_op = UsdGeom.Xformable(box).AddTransformOp()
  transform_op.Set(custom_transform)
  harness.verify('added_xform_transform_while_flipped', atol=0.06)

  # Remove inline overrides and reset transform to restore per-subset materials.
  fuzz_helpers.clear_attrs(box_prim, 'mitsuba:shape:')
  transform_op.Set(Gf.Matrix4d(1.0))
  harness.verify('restored_subsets_after_removing_inline_bsdf', atol=0.05)


def test_implicit_shapes_nonuniform_instancing_and_overrides():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44),
      spp=64,
      integrator_type='path',
      include_subject=False,
  )

  sphere = UsdGeom.Sphere.Define(stage, '/World/SpherePrim')
  sphere.CreateRadiusAttr(0.45)
  sphere.AddTranslateOp().Set(Gf.Vec3d(-0.55, -0.35, 0.0))
  sphere_scale = sphere.AddScaleOp()
  sphere_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  sphere_prim = sphere.GetPrim()
  _set_bsdf(
      sphere_prim,
      {
          'type': 'roughplastic',
          'diffuse_reflectance': Gf.Vec3f(0.2, 0.8, 0.35),
      },
  )

  cylinder = UsdGeom.Cylinder.Define(stage, '/World/CylinderPrim')
  cylinder.CreateRadiusAttr(0.3)
  cylinder.CreateHeightAttr(1.1)
  cylinder.CreateAxisAttr(UsdGeom.Tokens.y)
  cylinder.AddTranslateOp().Set(Gf.Vec3d(0.6, -0.35, -0.1))
  cylinder_scale = cylinder.AddScaleOp()
  cylinder_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  cylinder_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/CylinderMat', diffuse_color=(0.85, 0.55, 0.15)
  )
  fuzz_helpers.bind_material(cylinder.GetPrim(), cylinder_material)

  plane = UsdGeom.Plane.Define(stage, '/World/TiltedPlane')
  plane.CreateWidthAttr(0.9)
  plane.CreateLengthAttr(0.6)
  plane.CreateAxisAttr(UsdGeom.Tokens.z)
  plane.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.65, -0.6))
  plane.AddRotateXOp().Set(25.0)
  plane_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/PlaneMat', diffuse_color=(0.6, 0.25, 0.9)
  )
  fuzz_helpers.bind_material(plane.GetPrim(), plane_material)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'shapes_implicit_nonuniform')
  harness.verify('initial_uniform_sphere_cylinder_plane', atol=0.05)

  # Non-uniform scale forces `shapegroup` + `instance` wrapping in place.
  sphere_scale.Set(Gf.Vec3f(1.35, 0.6, 1.0))
  cylinder_scale.Set(Gf.Vec3f(1.4, 1.0, 0.55))
  harness.verify('nonuniform_scaled_ellipsoid_and_cylinder', atol=0.06)

  # Edit inline BSDF and cylinder axis/height while non-uniformly wrapped.
  _set_bsdf(sphere_prim, {'diffuse_reflectance': Gf.Vec3f(0.9, 0.15, 0.5)})
  cylinder.GetAxisAttr().Set(UsdGeom.Tokens.x)
  cylinder.GetHeightAttr().Set(0.85)
  plane.GetWidthAttr().Set(1.5)
  harness.verify('edited_bsdf_and_axis_while_nonuniform_instanced', atol=0.06)

  # Restore uniform scale to unwrap `instance` + `shapegroup` cleanly.
  sphere_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  cylinder_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  harness.verify('unwrapped_back_to_uniform_scale', atol=0.05)

  # Author `xformOp:transform` and `flip_normals` on implicit Sphere, then undo.
  sphere_transform = sphere.AddTransformOp()
  sphere_transform.Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.4, 0.5, 0.2)))
  fuzz_helpers.set_attrs(sphere_prim, {'mitsuba:shape:flip_normals': True})
  harness.verify('implicit_sphere_custom_xform_and_flip', atol=0.05)

  sphere_transform.Set(Gf.Matrix4d(1.0))
  fuzz_helpers.set_attrs(sphere_prim, {'mitsuba:shape:flip_normals': None})
  harness.verify('implicit_sphere_restored_xform_and_flip', atol=0.05)


def test_basis_curves_hair_shader_live_updates():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/shapes/curve.usda')
  try:
    settings = test_helpers.create_render_settings(
        stage, resolution=(44, 44), spp=64
    )
    fuzz_helpers.set_attrs(settings.GetPrim(), {'mitsuba:seed': 0})

    hair_material = UsdShade.Material.Define(stage, '/root/_materials/HairMat')
    hair_shader = UsdShade.Shader.Define(
        stage, '/root/_materials/HairMat/HairBSDF'
    )
    hair_shader.CreateIdAttr('mitsuba_hair')
    eumelanin_input = hair_shader.CreateInput(
        'eumelanin', Sdf.ValueTypeNames.Float
    )
    eumelanin_input.Set(0.15)
    pheomelanin_input = hair_shader.CreateInput(
        'pheomelanin', Sdf.ValueTypeNames.Float
    )
    pheomelanin_input.Set(0.1)
    longitudinal_input = hair_shader.CreateInput(
        'longitudinal_roughness', Sdf.ValueTypeNames.Float
    )
    longitudinal_input.Set(0.25)
    hair_output = hair_shader.CreateOutput('bsdf', Sdf.ValueTypeNames.Token)
    material_output = hair_material.CreateOutput(
        'mitsuba:bsdf', Sdf.ValueTypeNames.Token
    )
    material_output.ConnectToSource(hair_output)

    curves = UsdGeom.BasisCurves.Get(stage, '/root/mycurve/curve')
    fuzz_helpers.bind_material(curves.GetPrim(), hair_material)

    harness = fuzz_helpers.LiveUpdateHarness(stage, 'shapes_curves_hair')
    harness.verify('initial_blonde_curves', atol=0.05)

    curves.GetWidthsAttr().Set(Vt.FloatArray([0.28] * 7))
    eumelanin_input.Set(0.4)
    pheomelanin_input.Set(4.5)
    longitudinal_input.Set(0.55)
    harness.verify('thickened_auburn_hair_curves', atol=0.06)
  finally:
    stage.GetRootLayer().Reload(force=True)


def test_point_instancer_mesh_prototype_and_inline_bsdf_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44),
      spp=64,
      integrator_type='path',
      include_subject=False,
  )
  instancer = UsdGeom.PointInstancer.Define(stage, '/World/Instancer')
  UsdGeom.Scope.Define(stage, '/World/Instancer/Protos')
  prototype = fuzz_helpers.add_box_mesh(
      stage,
      '/World/Instancer/Protos/Box',
      half_extents=(0.28, 0.28, 0.28),
  )
  prototype_prim = prototype.GetPrim()
  prototype_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/ProtoMat', diffuse_color=(0.2, 0.85, 0.4)
  )
  fuzz_helpers.bind_material(prototype_prim, prototype_material)

  instancer.CreatePrototypesRel().SetTargets([prototype.GetPath()])
  instancer.CreateProtoIndicesAttr(Vt.IntArray([0, 0]))
  instancer.CreatePositionsAttr(
      Vt.Vec3fArray([Gf.Vec3f(-0.6, -0.5, 0.0), Gf.Vec3f(0.6, -0.5, 0.0)])
  )
  instancer.CreateScalesAttr(
      Vt.Vec3fArray([Gf.Vec3f(1.0, 1.0, 1.0), Gf.Vec3f(1.0, 1.0, 1.0)])
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'shapes_point_instancer_mesh')
  harness.verify('initial_two_green_mesh_instances', atol=0.05)

  instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0, 0, 0]))
  instancer.GetPositionsAttr().Set(
      Vt.Vec3fArray([
          Gf.Vec3f(-0.75, -0.6, 0.2),
          Gf.Vec3f(0.75, -0.6, 0.2),
          Gf.Vec3f(0.0, 0.35, -0.3),
      ])
  )
  instancer.GetScalesAttr().Set(
      Vt.Vec3fArray([
          Gf.Vec3f(1.1, 1.1, 1.1),
          Gf.Vec3f(0.9, 0.9, 0.9),
          Gf.Vec3f(1.25, 1.25, 1.25),
      ])
  )
  harness.verify('three_repositioned_mesh_instances', atol=0.05)

  _set_bsdf(
      prototype_prim,
      {
          'type': 'roughconductor',
          'alpha': 0.1,
          'specular_reflectance': Gf.Vec3f(1.0, 0.76, 0.25),
      },
  )
  harness.verify('prototype_inline_bsdf_switched_to_gold', atol=0.06)


def test_point_instancer_implicit_sphere_prototype_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=48,
      integrator_type='direct',
      include_subject=False,
  )
  instancer = UsdGeom.PointInstancer.Define(stage, '/World/Instancer')
  UsdGeom.Scope.Define(stage, '/World/Instancer/Protos')
  prototype = UsdGeom.Sphere.Define(stage, '/World/Instancer/Protos/Ball')
  prototype.CreateRadiusAttr(0.35)
  prototype_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/ProtoMat', diffuse_color=(0.2, 0.85, 0.4)
  )
  fuzz_helpers.bind_material(prototype.GetPrim(), prototype_material)

  instancer.CreatePrototypesRel().SetTargets([prototype.GetPath()])
  instancer.CreateProtoIndicesAttr(Vt.IntArray([0, 0]))
  instancer.CreatePositionsAttr(
      Vt.Vec3fArray([Gf.Vec3f(-0.6, -0.5, 0.0), Gf.Vec3f(0.6, -0.5, 0.0)])
  )

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'shapes_point_instancer_sphere'
  )
  harness.verify('initial_two_implicit_sphere_instances', atol=0.05)

  prototype.GetRadiusAttr().Set(0.25)
  instancer.GetPositionsAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(-0.35, 0.2, 0.2), Gf.Vec3f(0.55, -0.65, -0.2)])
  )
  harness.verify('repositioned_resized_sphere_instances', atol=0.05)


def test_prim_lifecycle_and_sdf_path_recreation():
  """Tests hide/unhide, deactivate/reactivate, and `SdfPath` schema reuse."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=96,
      integrator_type='volpath',
      include_subject=False,
      include_key_light=False,
  )

  # Define shape emitter before standalone lights so `m_emitters` order matches.
  actor_box = fuzz_helpers.add_box_mesh(
      stage,
      '/World/DynamicActor',
      half_extents=(0.55, 0.55, 0.55),
      center=(-0.35, -0.35, 0.0),
  )
  actor_prim = actor_box.GetPrim()
  fuzz_helpers.set_attrs(
      actor_prim,
      {
          'mitsuba:shape:bsdf:type': 'roughconductor',
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(3.0, 1.5, 0.3),
      },
  )

  accent = UsdLux.SphereLight.Define(stage, '/World/AccentLight')
  accent.CreateTreatAsPointAttr(True)
  accent.AddTranslateOp().Set(Gf.Vec3d(0.6, 0.5, 1.2))
  accent_prim = accent.GetPrim()
  fuzz_helpers.set_attrs(
      accent_prim,
      {
          'mitsuba:emitter:type': 'spot',
          'mitsuba:emitter:intensity': Gf.Vec3f(4.0, 18.0, 14.0),
          'mitsuba:emitter:cutoff_angle': 25.0,
      },
  )

  key_light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
  key_light.CreateTreatAsPointAttr(True)
  key_light.CreateIntensityAttr(18.0)
  key_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
  key_light.AddTranslateOp().Set(Gf.Vec3d(0.35, 1.15, 0.9))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'shapes_prim_lifecycle')
  harness.verify('initial_emissive_box_and_spot', atol=0.06)

  UsdGeom.Imageable(actor_prim).MakeInvisible()
  UsdGeom.Imageable(accent_prim).MakeInvisible()
  harness.verify('both_hidden_via_visibility', atol=0.05)

  # Show both while editing Mitsuba plugin attributes simultaneously.
  UsdGeom.Imageable(actor_prim).MakeVisible()
  UsdGeom.Imageable(accent_prim).MakeVisible()
  fuzz_helpers.set_attrs(
      actor_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(0.4, 2.5, 5.0)}
  )
  fuzz_helpers.set_attrs(
      accent_prim, {'mitsuba:emitter:intensity': Gf.Vec3f(20.0, 4.0, 16.0)}
  )
  harness.verify('unhidden_with_updated_plugin_params', atol=0.06)

  actor_prim.SetActive(False)
  accent_prim.SetActive(False)
  harness.verify('deactivated_prims', atol=0.05)

  actor_prim.SetActive(True)
  accent_prim.SetActive(True)
  harness.verify('reactivated_prims', atol=0.06)

  # Remove Mesh + emitter, then reuse exact `SdfPath` as a medium Sphere.
  stage.RemovePrim('/World/DynamicActor')
  harness.verify('removed_dynamic_actor_mesh', atol=0.06)

  reborn_sphere = UsdGeom.Sphere.Define(stage, '/World/DynamicActor')
  reborn_sphere.CreateRadiusAttr(0.75)
  reborn_sphere.AddTranslateOp().Set(Gf.Vec3d(0.25, -0.25, 0.1))
  fuzz_helpers.set_attrs(
      reborn_sphere.GetPrim(),
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.9, 0.55, 0.3),
          'mitsuba:shape:interior:scale': 2.8,
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.2, 0.95, 0.5),
      },
  )
  harness.verify('redefined_same_path_as_medium_sphere', atol=0.07)

  # Remove medium Sphere and reuse exact `SdfPath` as a dielectric Mesh box.
  stage.RemovePrim('/World/DynamicActor')
  reborn_box = fuzz_helpers.add_box_mesh(
      stage,
      '/World/DynamicActor',
      half_extents=(0.5, 0.65, 0.5),
      center=(0.0, -0.35, 0.2),
  )
  _set_bsdf(reborn_box.GetPrim(), {'type': 'dielectric'})
  harness.verify('redefined_same_path_as_dielectric_mesh', atol=0.06)


def test_compound_multi_plugin_simultaneous_edits():
  """Stress-tests simultaneous edits across integrator, sensor, media, light."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=256,
      integrator_type='path',
      include_subject=False,
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings_prim, {'mitsuba:sampler:type': 'independent'})
  camera_prim = stage.GetPrimAtPath('/World/Camera')

  # Author shapes alphabetically after `/World/RightWall` so `shapes_` order
  # matches offline traversal.
  orb = UsdGeom.Sphere.Define(stage, '/World/Z1LeftOrb')
  orb.CreateRadiusAttr(0.45)
  orb_move = orb.AddTranslateOp()
  orb_move.Set(Gf.Vec3d(-0.6, -0.5, 0.1))
  orb_prim = orb.GetPrim()
  _set_bsdf(
      orb_prim, {'type': 'diffuse', 'reflectance': Gf.Vec3f(0.85, 0.35, 0.2)}
  )

  fog_box = fuzz_helpers.add_box_mesh(
      stage,
      '/World/Z2RightVolume',
      half_extents=(0.45, 0.55, 0.45),
      center=(0.6, -0.5, -0.1),
  )
  fog_prim = fog_box.GetPrim()
  fog_scale = UsdGeom.Xformable(fog_prim).AddScaleOp()
  fog_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  _set_bsdf(
      fog_prim, {'type': 'diffuse', 'reflectance': Gf.Vec3f(0.25, 0.65, 0.85)}
  )

  panel = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/Z3TopGlow',
      [
          (-0.6, 1.25, -0.5),
          (0.6, 1.25, -0.5),
          (0.6, 1.25, 0.5),
          (-0.6, 1.25, 0.5),
      ],
      double_sided=True,
  )
  panel_prim = panel.GetPrim()
  fuzz_helpers.set_attrs(
      panel_prim,
      {
          'mitsuba:shape:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.0, 0.0, 0.0),
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(1.8, 1.6, 1.4),
      },
  )

  key_light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
  key_light.CreateTreatAsPointAttr(True)
  key_light.CreateIntensityAttr(4.5)
  key_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
  key_light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.65, 0.95))
  key_prim = key_light.GetPrim()

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'compound_multi_plugin')
  harness.verify('step0_surface_baseline', atol=0.14, rtol=0.05)

  # Step 1: Simultaneous overhaul across integrator, sampler, sensor, medium,
  # projector emitter, and BSDF.
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:type': 'volpath',
          'mitsuba:integrator:max_depth': 6,
          'mitsuba:sampler:type': 'multijitter',
      },
  )
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': 'thinlens',
          'mitsuba:sensor:aperture_radius': 0.1,
          'mitsuba:sensor:focus_distance': 4.0,
          'mitsuba:sensor:film:rfilter:type': 'gaussian',
          'mitsuba:sensor:film:rfilter:stddev': 0.8,
      },
  )
  _set_bsdf(fog_prim, {'type': 'null'}, clear_existing=True)
  fuzz_helpers.set_attrs(
      fog_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.55, 1.0, 0.35),
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.9, 0.4, 0.85),
          'mitsuba:shape:interior:scale': 4.0,
          'mitsuba:shape:interior:phase:type': 'hg',
          'mitsuba:shape:interior:phase:g': 0.5,
      },
  )
  key_xform = UsdGeom.Xformable(key_prim)
  key_xform.ClearXformOpOrder()
  key_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.4, 1.3))
  fuzz_helpers.set_attrs(
      key_prim,
      {
          'mitsuba:emitter:type': 'projector',
          'mitsuba:emitter:fov': 45.0,
          'mitsuba:emitter:scale': 20.0,
          'mitsuba:emitter:irradiance:type': 'bitmap',
          'mitsuba:emitter:irradiance:filename': (
              f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/'
              'uv_quadrants.png'
          ),
      },
  )
  _set_bsdf(
      orb_prim,
      {
          'type': 'principled',
          'base_color': Gf.Vec3f(0.2, 0.9, 0.7),
          'metallic': 0.35,
          'roughness': 0.65,
      },
      clear_existing=True,
  )
  harness.verify('step1_simultaneous_plugin_overhaul', atol=0.16, rtol=0.05)

  # Step 2: Pure in-place parameter tweaks across all 6 plugin families.
  fuzz_helpers.set_attrs(settings_prim, {'mitsuba:seed': 9})
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:focus_distance': 2.5,
          'mitsuba:sensor:aperture_radius': 0.24,
      },
  )
  fuzz_helpers.set_attrs(
      fog_prim,
      {
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.2, 0.95, 0.35),
          'mitsuba:shape:interior:scale': 4.5,
          'mitsuba:shape:interior:phase:g': -0.5,
      },
  )
  fog_scale.Set(Gf.Vec3f(1.2, 1.15, 1.1))
  orb_move.Set(Gf.Vec3d(-0.45, 0.1, 0.4))
  _set_bsdf(orb_prim, {'base_color': Gf.Vec3f(1.0, 0.65, 0.15)})
  fuzz_helpers.set_attrs(
      panel_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(0.8, 2.2, 3.2)}
  )
  fuzz_helpers.set_attrs(key_prim, {'mitsuba:emitter:fov': 65.0})
  harness.verify(
      'step2_simultaneous_in_place_parameter_sweep', atol=0.16, rtol=0.05
  )

  # Step 3: Switch to `volpathmis` + `ldsampler` + `perspective` +
  # heterogeneous `gridvolume` + hide mesh emitter.
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:type': 'volpathmis',
          'mitsuba:sampler:type': 'ldsampler',
      },
  )
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:aperture_radius': None,
          'mitsuba:sensor:focus_distance': None,
          'mitsuba:sensor:type': 'perspective',
      },
  )
  UsdGeom.Imageable(panel_prim).MakeInvisible()
  fuzz_helpers.clear_attrs(fog_prim, 'mitsuba:shape:interior:')
  fuzz_helpers.set_attrs(
      fog_prim,
      {
          'mitsuba:shape:interior:type': 'heterogeneous',
          'mitsuba:shape:interior:scale': 18.0,
          'mitsuba:shape:interior:sigma_t:type': 'gridvolume',
          'mitsuba:shape:interior:sigma_t:filename': (
              f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/density.vol'
          ),
          'mitsuba:shape:interior:sigma_t:to_world': (
              Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.1, -1.0, -0.5))
          ),
      },
  )
  harness.verify(
      'step3_volpathmis_heterogeneous_ldsampler', atol=0.16, rtol=0.05
  )
