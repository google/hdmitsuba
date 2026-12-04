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

"""Shared helpers for Hydra incremental-update fuzzing tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
from pxr import UsdShade
from pxr import Vt

from hdmitsuba.tests import test_helpers
from usd_mitsuba import translator as usd_mitsuba
import usd_render

RENDER_SETTINGS_PATH = '/Render/PrimarySettings'

StageCallback = Callable[[Usd.Stage], None]


def assert_mutation_matches_offline(
    scene: str,
    mutate: StageCallback | Sequence[StageCallback],
    *,
    setup: StageCallback | None = None,
    output_prefix: str = 'fuzz',
    resolution: tuple[int, int] = (128, 128),
    spp: int = 128,
    atol: float = 0.2,
    camera_path: str | None = None,
    refine_level: int | None = None,
    expect_change: bool | Sequence[bool] = True,
    change_atol: float = 0.02,
) -> list[tuple[np.ndarray, np.ndarray]]:
  """Renders `scene`, applies mutation(s), and checks Hydra-vs-offline parity.

  Opens `scene` (reloading its root layer on exit so edits never leak across
  tests), creates render settings, renders and checks the initial state, then
  applies each callback in `mutate` to the live stage without recreating
  `RenderEngine`, asserting Hydra-vs-offline parity after every step and
  verifying the render visibly changed where expected.

  Args:
    scene: Relative path under `test_helpers.TEST_ASSETS_PATH`.
    mutate: Mutation callback or sequence of mutation callbacks.
    setup: Optional stage setup run after creating render settings and before
      the initial render.
    output_prefix: Prefix for saved debug images.
    resolution: Render resolution `(width, height)`.
    spp: Samples per pixel for both Hydra and offline renders.
    atol: Absolute tolerance passed to `assert_hydra_equal_to_offline`.
    camera_path: Optional explicit camera prim path.
    refine_level: Optional subdivision level applied to both Hydra
      (`refine_level_fallback`) and offline (`subdivision_level`).
    expect_change: Whether each mutation step must visibly change the render
      compared to the preceding step.
    change_atol: Absolute tolerance used to verify a visible change.

  Returns:
    List of `(image_hd, image_usd)` pairs: initial render followed by each
    mutation step.
  """
  # Open the asset layer directly and reload it in `finally` rather than
  # sublayering, because OpenUSD's UsdImagingDataSourceMaterial does not
  # invalidate cached networks for sublayer `over` edits on nested shaders.
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/{scene}')
  engine: Any = None
  try:
    test_helpers.create_render_settings(stage, resolution=resolution, spp=spp)
    if setup is not None:
      setup(stage)

    engine = usd_render.RenderEngine(stage)
    configure_args: dict[str, Any] = {
        'hydra_delegate_id': 'HdMitsubaRendererPlugin',
    }
    if camera_path is not None:
      configure_args['camera_path'] = camera_path
    if refine_level is not None:
      configure_args['refine_level_fallback'] = refine_level
    engine.configure(**configure_args)

    subdivision_level = 1 if refine_level is None else refine_level
    results = [
        test_helpers.assert_hydra_equal_to_offline(
            stage,
            camera_path=camera_path,
            output_prefix=f'{output_prefix}_initial',
            spp=spp,
            atol=atol,
            engine=engine,
            subdivision_level=subdivision_level,
            refine_level_fallback=refine_level,
        )
    ]

    mutations = [mutate] if callable(mutate) else list(mutate)
    expects = (
        [expect_change] * len(mutations)
        if isinstance(expect_change, bool)
        else list(expect_change)
    )
    assert len(expects) == len(mutations)

    for step, (mutation, should_change) in enumerate(
        zip(mutations, expects), start=1
    ):
      mutation(stage)
      suffix = 'modified' if len(mutations) == 1 else f'step{step}'
      current = test_helpers.assert_hydra_equal_to_offline(
          stage,
          camera_path=camera_path,
          output_prefix=f'{output_prefix}_{suffix}',
          spp=spp,
          atol=atol,
          engine=engine,
          subdivision_level=subdivision_level,
          refine_level_fallback=refine_level,
      )
      if should_change:
        prev_hd = results[-1][0][..., :3]
        curr_hd = current[0][..., :3]
        assert not np.allclose(curr_hd, prev_hd, atol=change_atol), (
            f'{output_prefix} step {step}: mutation did not visibly change the'
            ' rendered image (max'
            f' diff={np.max(np.abs(curr_hd - prev_hd)):.4f})'
        )
      results.append(current)

    return results
  finally:
    engine = None
    stage.GetRootLayer().Reload(force=True)


def _infer_sdf_type(value: Any) -> Sdf.ValueTypeName:
  """Infers an `Sdf.ValueTypeName` for a Python or `pxr` attribute value."""
  if isinstance(value, bool):
    return Sdf.ValueTypeNames.Bool
  if isinstance(value, int):
    return Sdf.ValueTypeNames.Int
  if isinstance(value, float):
    return Sdf.ValueTypeNames.Float
  if isinstance(value, str):
    return Sdf.ValueTypeNames.String
  if isinstance(value, Sdf.AssetPath):
    return Sdf.ValueTypeNames.Asset
  if isinstance(value, Gf.Vec2i):
    return Sdf.ValueTypeNames.Int2
  if isinstance(value, Gf.Vec3f):
    return Sdf.ValueTypeNames.Color3f
  if isinstance(value, Gf.Matrix4d):
    return Sdf.ValueTypeNames.Matrix4d
  if isinstance(value, Vt.FloatArray):
    return Sdf.ValueTypeNames.FloatArray
  raise TypeError(f'Unsupported attribute value type: {type(value)!r}')


def set_attrs(prim: Usd.Prim, attrs: Mapping[str, Any]) -> None:
  """Authors or removes typed attributes on `prim`.

  Values equal to `None` remove the property. Values given as a
  `(Sdf.ValueTypeName, value)` pair use the explicit SDF type (useful for
  spatial `Point3f`/`Vector3f` roles); all other values infer the SDF type.

  Args:
    prim: Target USD prim to modify.
    attrs: Mapping from attribute name to value, `(type_name, value)`, or
      `None`.
  """
  for name, value in attrs.items():
    if value is None:
      prim.RemoveProperty(name)
      continue
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], Sdf.ValueTypeName)
    ):
      sdf_type, attr_value = value
    else:
      sdf_type, attr_value = _infer_sdf_type(value), value
    prim.CreateAttribute(name, sdf_type).Set(attr_value)


def clear_attrs(prim: Usd.Prim, prefix: str) -> None:
  """Removes every property on `prim` whose name starts with `prefix`."""
  for name in list(prim.GetPropertyNames()):
    if name.startswith(prefix):
      prim.RemoveProperty(name)


def bind_material(prim: Usd.Prim, material: UsdShade.Material) -> None:
  """Binds `material` to `prim` using `MaterialBindingAPI`."""
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def add_preview_material(
    stage: Usd.Stage,
    path: str,
    diffuse_color: tuple[float, float, float] = (0.75, 0.75, 0.75),
    roughness: float = 0.5,
    metallic: float = 0.0,
    opacity: float = 1.0,
) -> UsdShade.Material:
  """Authors a `UsdPreviewSurface` material at `path`."""
  material = UsdShade.Material.Define(stage, path)
  shader = UsdShade.Shader.Define(stage, f'{path}/PreviewSurface')
  shader.CreateIdAttr('UsdPreviewSurface')
  shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(*diffuse_color)
  )
  shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
  shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
  shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
  material.CreateSurfaceOutput().ConnectToSource(
      shader.ConnectableAPI(), 'surface'
  )
  return material


def add_quad_mesh(
    stage: Usd.Stage,
    path: str,
    points: Sequence[tuple[float, float, float]],
    diffuse_color: tuple[float, float, float] | None = None,
    double_sided: bool = True,
) -> UsdGeom.Mesh:
  """Authors a planar quad mesh with face-varying `[0, 1]^2` UVs."""
  mesh = UsdGeom.Mesh.Define(stage, path)
  mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*point) for point in points]))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
  mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  mesh.CreateDoubleSidedAttr(double_sided)
  uv_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
      'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
  )
  uv_primvar.Set(
      Vt.Vec2fArray([
          Gf.Vec2f(0.0, 0.0),
          Gf.Vec2f(1.0, 0.0),
          Gf.Vec2f(1.0, 1.0),
          Gf.Vec2f(0.0, 1.0),
      ])
  )
  if diffuse_color is not None:
    material_name = path.strip('/').replace('/', '_')
    material = add_preview_material(
        stage, f'/World/Materials/{material_name}', diffuse_color=diffuse_color
    )
    bind_material(mesh.GetPrim(), material)
  return mesh


def add_box_mesh(
    stage: Usd.Stage,
    path: str,
    half_extents: tuple[float, float, float] = (0.6, 0.6, 0.6),
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    double_sided: bool = False,
) -> UsdGeom.Mesh:
  """Authors a closed 6-quad box mesh with outward CCW winding."""
  hx, hy, hz = half_extents
  cx, cy, cz = center
  vertices = [
      (cx - hx, cy - hy, cz + hz),
      (cx + hx, cy - hy, cz + hz),
      (cx + hx, cy + hy, cz + hz),
      (cx - hx, cy + hy, cz + hz),
      (cx - hx, cy - hy, cz - hz),
      (cx + hx, cy - hy, cz - hz),
      (cx + hx, cy + hy, cz - hz),
      (cx - hx, cy + hy, cz - hz),
  ]
  indices = [
      0,
      1,
      2,
      3,  # +Z
      5,
      4,
      7,
      6,  # -Z
      1,
      5,
      6,
      2,  # +X
      4,
      0,
      3,
      7,  # -X
      3,
      2,
      6,
      7,  # +Y
      4,
      5,
      1,
      0,  # -Y
  ]
  mesh = UsdGeom.Mesh.Define(stage, path)
  mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*point) for point in vertices]))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4, 4, 4, 4, 4, 4]))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
  mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  mesh.CreateDoubleSidedAttr(double_sided)
  face_uvs = [
      Gf.Vec2f(0.0, 0.0),
      Gf.Vec2f(1.0, 0.0),
      Gf.Vec2f(1.0, 1.0),
      Gf.Vec2f(0.0, 1.0),
  ] * 6
  uv_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
      'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
  )
  uv_primvar.Set(Vt.Vec2fArray(face_uvs))
  return mesh


def create_cornell_stage(
    resolution: tuple[int, int] = (48, 48),
    spp: int = 64,
    integrator_type: str = 'path',
    include_subject: bool = True,
    include_key_light: bool = True,
    color_data_type: str | None = None,
) -> Usd.Stage:
  """Creates an enclosed in-memory Cornell-style USD stage for live tests."""
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, '/World')
  UsdGeom.Scope.Define(stage, '/World/Materials')

  settings = test_helpers.create_render_settings(
      stage,
      resolution=resolution,
      spp=spp,
      color_data_type=color_data_type,
  )
  settings_attrs: dict[str, Any] = {
      'mitsuba:seed': 0,
      'mitsuba:integrator:type': integrator_type,
  }
  if integrator_type in ('path', 'volpath', 'volpathmis', 'ptracer'):
    settings_attrs['mitsuba:integrator:max_depth'] = 5
  set_attrs(settings.GetPrim(), settings_attrs)

  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.CreateFocalLengthAttr(35.0)
  camera.CreateHorizontalApertureAttr(36.0)
  camera.CreateVerticalApertureAttr(36.0)
  camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 100.0))
  camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 4.0))

  walls = (
      (
          '/World/BackWall',
          [
              (-1.6, -1.5, -1.5),
              (1.6, -1.5, -1.5),
              (1.6, 1.5, -1.5),
              (-1.6, 1.5, -1.5),
          ],
          (0.75, 0.75, 0.75),
      ),
      (
          '/World/Ceiling',
          [
              (-1.6, 1.5, -1.5),
              (1.6, 1.5, -1.5),
              (1.6, 1.5, 1.5),
              (-1.6, 1.5, 1.5),
          ],
          (0.75, 0.75, 0.75),
      ),
      (
          '/World/Floor',
          [
              (-1.6, -1.5, 1.5),
              (1.6, -1.5, 1.5),
              (1.6, -1.5, -1.5),
              (-1.6, -1.5, -1.5),
          ],
          (0.72, 0.68, 0.60),
      ),
      (
          '/World/LeftWall',
          [
              (-1.6, -1.5, 1.5),
              (-1.6, -1.5, -1.5),
              (-1.6, 1.5, -1.5),
              (-1.6, 1.5, 1.5),
          ],
          (0.78, 0.16, 0.14),
      ),
      (
          '/World/RightWall',
          [
              (1.6, -1.5, -1.5),
              (1.6, -1.5, 1.5),
              (1.6, 1.5, 1.5),
              (1.6, 1.5, -1.5),
          ],
          (0.14, 0.28, 0.78),
      ),
  )
  for wall_path, wall_points, wall_color in walls:
    add_quad_mesh(stage, wall_path, wall_points, diffuse_color=wall_color)

  if include_subject:
    subject = UsdGeom.Sphere.Define(stage, '/World/Subject')
    subject.CreateRadiusAttr(0.65)
    subject.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.35, -0.1))
    subject_material = add_preview_material(
        stage,
        '/World/Materials/SubjectMat',
        diffuse_color=(0.82, 0.82, 0.82),
        roughness=0.35,
    )
    bind_material(subject.GetPrim(), subject_material)

  if include_key_light:
    light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
    light.CreateTreatAsPointAttr(True)
    light.CreateIntensityAttr(18.0)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
    light.AddTranslateOp().Set(Gf.Vec3d(0.35, 1.15, 0.9))

  return stage


def _select_offline_sensor(
    scene: Any,
    camera_path: str | None,
    stage: Usd.Stage | None = None,
) -> Any:
  """Selects the offline Mitsuba sensor matching `camera_path`."""
  sensors = scene.sensors()
  if not camera_path or len(sensors) == 1:
    return 0
  mangled_id = camera_path.replace('/', '_').replace('.', '_')
  for sensor in sensors:
    if sensor.id() in (camera_path, mangled_id):
      return sensor
  if stage is not None:
    camera_prim = stage.GetPrimAtPath(camera_path)
    if camera_prim and camera_prim.IsValid():
      shape_attr = camera_prim.GetAttribute('mitsuba:sensor:shape')
      if shape_attr and shape_attr.HasAuthoredValue():
        type_attr = camera_prim.GetAttribute('mitsuba:sensor:type')
        sensor_type = (
            str(type_attr.Get()).lower()
            if type_attr and type_attr.HasAuthoredValue()
            else ''
        )
        for sensor in sensors:
          sensor_id = sensor.id()
          if not sensor_id or sensor_id.startswith('_unnamed_'):
            if not sensor_type or sensor_type in repr(sensor).lower():
              return sensor
  raise ValueError(
      f'Camera {camera_path!r} not found among offline sensors '
      f'{[sensor.id() for sensor in sensors]}'
  )


def _read_stage_seed(stage: Usd.Stage) -> int:
  """Reads `mitsuba:seed` from the active RenderSettings prim if authored."""
  settings_path = stage.GetMetadata(UsdRender.Tokens.renderSettingsPrimPath)
  if not settings_path:
    return 0
  prim = stage.GetPrimAtPath(settings_path)
  if not prim or not prim.IsValid():
    return 0
  seed_attr = prim.GetAttribute('mitsuba:seed')
  if seed_attr and seed_attr.HasAuthoredValue():
    return int(seed_attr.Get())
  return 0


def _slice_rgb(
    image: np.ndarray,
    crop_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
  """Extracts the RGB comparison region from `image`."""
  if crop_box is None:
    return image[..., :3]
  offset_x, offset_y, crop_width, crop_height = crop_box
  return image[
      offset_y : offset_y + crop_height,
      offset_x : offset_x + crop_width,
      :3,
  ]


def _assert_images_close(
    actual_rgb: np.ndarray,
    expected_rgb: np.ndarray,
    *,
    atol: float,
    rtol: float,
    quantile: float,
    failure_prefix: str,
) -> None:
  """Asserts two finite RGB images match within `atol`/`rtol`/`quantile`."""
  is_broadcast_signal = False
  if actual_rgb.shape != expected_rgb.shape:
    if (
        expected_rgb.shape[:2] == (1, 1)
        and actual_rgb.shape[2:] == expected_rgb.shape[2:]
    ):
      expected_rgb = np.broadcast_to(expected_rgb, actual_rgb.shape)
      is_broadcast_signal = True
    elif (
        actual_rgb.shape[:2] == (1, 1)
        and actual_rgb.shape[2:] == expected_rgb.shape[2:]
    ):
      actual_rgb = np.broadcast_to(actual_rgb, expected_rgb.shape)
      is_broadcast_signal = True
  try:
    if is_broadcast_signal or actual_rgb.size <= 12 or quantile >= 1.0:
      np.testing.assert_allclose(actual_rgb, expected_rgb, atol=atol, rtol=rtol)
    else:
      test_helpers.robust_assert_close(
          actual_rgb,
          expected_rgb,
          quantile=quantile,
          atol=atol,
          rtol=rtol,
      )
  except AssertionError as err:
    diff = np.abs(actual_rgb - expected_rgb)
    raise AssertionError(
        f'{failure_prefix}: mean_abs={float(np.mean(diff)):.5f}, '
        f'q99_abs={float(np.quantile(diff, 0.99)):.5f}, '
        f'max_abs={float(np.max(diff)):.5f}'
    ) from err


class LiveUpdateHarness:
  """Verifies persistent `hdMitsuba` edits against fresh Hydra and offline."""

  def __init__(
      self,
      stage: Usd.Stage,
      test_name: str,
      camera_path: str | None = None,
      subdivision_level: int = 1,
      refine_level_fallback: int | None = None,
  ):
    """Initializes the persistent Hydra `RenderEngine` for `stage`."""
    self.stage = stage
    self.test_name = test_name
    self.camera_path = camera_path
    self.subdivision_level = subdivision_level
    self.refine_level_fallback = refine_level_fallback
    self.step_index = 0
    self.last_hd_rgb: np.ndarray | None = None
    self.engine = self._create_hydra_engine()

  def _create_hydra_engine(self) -> usd_render.RenderEngine:
    engine = usd_render.RenderEngine(self.stage)
    configure_args: dict[str, Any] = {
        'hydra_delegate_id': 'HdMitsubaRendererPlugin',
    }
    if self.camera_path is not None:
      configure_args['camera_path'] = self.camera_path
    if self.refine_level_fallback is not None:
      configure_args['refine_level_fallback'] = self.refine_level_fallback
    engine.configure(**configure_args)
    return engine

  def set_camera(self, camera_path: str) -> None:
    """Switches the active camera on the persistent Hydra `RenderEngine`."""
    self.camera_path = camera_path
    configure_args: dict[str, Any] = {
        'hydra_delegate_id': 'HdMitsubaRendererPlugin',
        'camera_path': camera_path,
    }
    if self.refine_level_fallback is not None:
      configure_args['refine_level_fallback'] = self.refine_level_fallback
    self.engine.configure(**configure_args)

  def render_fresh_hydra(
      self,
      time: Usd.TimeCode = Usd.TimeCode.Default(),
  ) -> np.ndarray:
    """Renders `self.stage` from scratch with a brand-new `hdMitsuba` engine."""
    fresh_engine = self._create_hydra_engine()
    try:
      return np.array(fresh_engine.render(time_code=time)['color'], copy=True)
    finally:
      del fresh_engine

  def render_offline(
      self,
      spp: int = 0,
      time: Usd.TimeCode = Usd.TimeCode.Default(),
  ) -> np.ndarray:
    """Translates `self.stage` cleanly via `usd_mitsuba` and renders it."""
    scene_dict = usd_mitsuba.convert_to_mitsuba(
        self.stage,
        time=time,
        subdivision_level=self.subdivision_level,
    )
    scene = mi.load_dict(scene_dict)
    sensor = _select_offline_sensor(scene, self.camera_path, self.stage)
    seed = _read_stage_seed(self.stage)
    return np.array(mi.render(scene, sensor=sensor, seed=seed, spp=spp))

  def verify(
      self,
      label: str,
      *,
      atol: float = 0.05,
      rtol: float = 1e-2,
      fresh_atol: float | None = None,
      quantile: float = 0.99,
      spp: int = 0,
      expect_changed: bool | None = None,
      min_max_delta: float = 0.015,
      crop_box: tuple[int, int, int, int] | None = None,
      time: Usd.TimeCode = Usd.TimeCode.Default(),
  ) -> tuple[np.ndarray, np.ndarray]:
    """Runs 3-way check: persistent Hydra vs. fresh Hydra vs. `usd_mitsuba`."""
    prefix = f'{self.test_name}_{self.step_index:02d}_{label}'
    image_hd = np.array(self.engine.render(time_code=time)['color'], copy=True)
    test_helpers.write_image(image_hd[..., :3], f'{prefix}_hd.png')
    hd_rgb = _slice_rgb(image_hd, crop_box)
    assert np.all(np.isfinite(hd_rgb)), f'Non-finite Hydra pixels at {prefix}'

    if self.step_index > 0:
      image_fresh_hd = self.render_fresh_hydra(time=time)
      test_helpers.write_image(
          image_fresh_hd[..., :3], f'{prefix}_fresh_hd.png'
      )
      fresh_hd_rgb = _slice_rgb(image_fresh_hd, crop_box)
      assert np.all(
          np.isfinite(fresh_hd_rgb)
      ), f'Non-finite fresh Hydra pixels at {prefix}'
      _assert_images_close(
          hd_rgb,
          fresh_hd_rgb,
          atol=atol if fresh_atol is None else fresh_atol,
          rtol=rtol,
          quantile=quantile,
          failure_prefix=(
              'Incremental Hydra update mismatch (live_hd != fresh_hd) '
              f'at step {self.step_index} ({label})'
          ),
      )

    image_usd = self.render_offline(spp=spp, time=time)
    test_helpers.write_image(image_usd[..., :3], f'{prefix}_usd.png')
    usd_rgb = image_usd[..., :3]
    assert np.all(
        np.isfinite(usd_rgb)
    ), f'Non-finite offline pixels at {prefix}'

    parity_context = (
        'Hydra vs offline usd_mitsuba parity mismatch (live_hd == fresh_hd)'
        if self.step_index > 0
        else 'Initial Hydra vs offline usd_mitsuba mismatch'
    )
    _assert_images_close(
        hd_rgb,
        usd_rgb,
        atol=atol,
        rtol=rtol,
        quantile=quantile,
        failure_prefix=f'{parity_context} at step {self.step_index} ({label})',
    )

    should_change = (
        self.step_index > 0 if expect_changed is None else expect_changed
    )
    if (
        should_change
        and self.last_hd_rgb is not None
        and self.last_hd_rgb.shape == hd_rgb.shape
    ):
      max_delta = float(np.max(np.abs(hd_rgb - self.last_hd_rgb)))
      assert max_delta > min_max_delta, (
          f'Expected live edit at step {self.step_index} ({label}) to change '
          f'rendered output by > {min_max_delta}, but max_abs_delta='
          f'{max_delta:.6f}'
      )

    self.last_hd_rgb = hd_rgb
    self.step_index += 1
    return image_hd, image_usd
