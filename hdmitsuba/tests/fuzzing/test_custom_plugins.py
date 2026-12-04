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

"""Fuzz tests for custom Python Mitsuba plugin live updates."""

from __future__ import annotations

from typing import Any

import drjit as dr
import mitsuba as mi
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
from pxr import UsdShade
from pxr import Vt
import pytest

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers


def _register_custom_plugins(*_: Any) -> None:
  if not mi.variant():
    return

  class _TraversableNormalTintIntegrator(mi.SamplingIntegrator):
    """Custom integrator exposing JIT parameters via `traverse()`."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      tint_raw = props.get('tint', mi.ScalarColor3f(1.0, 1.0, 1.0))
      self.tint = mi.Color3f(tint_raw)
      self.falloff = mi.Float(float(props.get('falloff', 4.0)))

    def traverse(self, callback):
      super().traverse(callback)
      callback.put('tint', self.tint, mi.ParamFlags.NonDifferentiable)
      callback.put('falloff', self.falloff, mi.ParamFlags.NonDifferentiable)

    def sample(self, scene, sampler, ray, medium=None, active=True):
      del sampler, medium
      interaction = scene.ray_intersect(ray, active)
      normal_vis = 0.5 * (interaction.sh_frame.n + 1.0)
      attenuation = dr.exp(-interaction.t / dr.maximum(self.falloff, 1e-3))
      color = dr.select(
          interaction.is_valid(),
          mi.Spectrum(self.tint * mi.Color3f(normal_vis) * attenuation),
          mi.Spectrum(0.0),
      )
      return color, interaction.is_valid()

    def to_string(self) -> str:
      return '_TraversableNormalTintIntegrator[]'

  class _CtorOnlyDepthBandIntegrator(mi.SamplingIntegrator):
    """Custom constructor-only integrator without `traverse()` override."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.band_frequency = float(props.get('band_freq', 1.5))
      self.invert = bool(props.get('invert', False))

    def sample(self, scene, sampler, ray, medium=None, active=True):
      del sampler, medium
      interaction = scene.ray_intersect(ray, active)
      wave = 0.5 + 0.5 * dr.sin(interaction.t * self.band_frequency)
      if self.invert:
        wave = 1.0 - wave
      color = dr.select(
          interaction.is_valid(),
          mi.Spectrum(mi.Color3f(wave, 0.3 * wave, 1.0 - wave)),
          mi.Spectrum(0.0),
      )
      return color, interaction.is_valid()

    def to_string(self) -> str:
      return f'_CtorOnlyDepthBandIntegrator[freq={self.band_frequency}]'

  class _CustomEquidistantFisheye(mi.Sensor):
    """Custom fisheye sensor with traversable intrinsics and FOV clamping."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.m_needs_sample_3 = False
      self.fx = mi.Float(float(props.get('fx', 24.0)))
      self.fy = mi.Float(float(props.get('fy', 24.0)))
      film_size = self.film().size()
      self.cx = mi.Float(float(props.get('cx', film_size.x * 0.5)))
      self.cy = mi.Float(float(props.get('cy', film_size.y * 0.5)))
      self.max_fov = mi.Float(float(props.get('max_fov', 180.0)))
      self.flip_y = mi.Bool(bool(props.get('flip_y', True)))
      self.max_theta = dr.deg2rad(self.max_fov) * 0.5

    def traverse(self, callback):
      super().traverse(callback)
      callback.put('to_world', self.m_to_world, mi.ParamFlags.NonDifferentiable)
      callback.put('fx', self.fx, mi.ParamFlags.NonDifferentiable)
      callback.put('fy', self.fy, mi.ParamFlags.NonDifferentiable)
      callback.put('cx', self.cx, mi.ParamFlags.NonDifferentiable)
      callback.put('cy', self.cy, mi.ParamFlags.NonDifferentiable)
      callback.put('max_fov', self.max_fov, mi.ParamFlags.NonDifferentiable)
      callback.put('flip_y', self.flip_y, mi.ParamFlags.NonDifferentiable)

    def parameters_changed(self, keys=()):
      super().parameters_changed(keys)
      self.max_theta = dr.deg2rad(self.max_fov) * 0.5

    def sample_ray(
        self,
        time,
        wavelength_sample,
        position_sample,
        aperture_sample,
        active=True,
    ):
      del aperture_sample
      wavelengths, wavelength_weight = self.sample_wavelengths(
          dr.zeros(mi.SurfaceInteraction3f), wavelength_sample, active
      )
      film_size = mi.Point2f(self.film().size())
      pixel_x = position_sample.x * film_size.x
      pixel_y = position_sample.y * film_size.y
      delta_x = (self.cx - pixel_x) / self.fx
      delta_y_raw = (pixel_y - self.cy) / self.fy
      delta_y = dr.select(self.flip_y, -delta_y_raw, delta_y_raw)
      theta = dr.sqrt(delta_x * delta_x + delta_y * delta_y)
      phi = dr.atan2(delta_y, delta_x)
      sin_theta, cos_theta = dr.sincos(theta)
      sin_phi, cos_phi = dr.sincos(phi)
      local_direction = dr.normalize(
          mi.Vector3f(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta)
      )
      valid = active & (theta <= self.max_theta)
      to_world = self.world_transform()
      ray = mi.Ray3f(
          to_world.translation(),
          to_world @ local_direction,
          time,
          wavelengths,
      )
      return ray, dr.select(valid, wavelength_weight, 0.0)

    def sample_ray_differential(
        self,
        time,
        wavelength_sample,
        position_sample,
        aperture_sample,
        active=True,
    ):
      ray, weight = self.sample_ray(
          time, wavelength_sample, position_sample, aperture_sample, active
      )
      return mi.RayDifferential3f(ray), weight

    def bbox(self):
      return mi.ScalarBoundingBox3f()

  class _CustomTrajectorySensor(mi.Sensor):
    """Per-pixel pose-tensor sensor with Python-float `fov` via `traverse()`."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self._poses_tensor = mi.TensorXf()
      self.poses = mi.Transform4f()
      self.num_poses = 0
      poses_raw = props.get('poses', None)
      if isinstance(poses_raw, str):
        poses_raw = mi.TensorXf(
            mi.Float(
                [float(token) for token in poses_raw.replace(',', ' ').split()]
            )
        )
      if isinstance(poses_raw, mi.TensorXf) and dr.width(poses_raw.array) > 0:
        self._poses_tensor = poses_raw
      self.fov = float(props.get('fov', 10.0))
      self.near_clip = float(props.get('near_clip', 1e-4))
      self.far_clip = float(props.get('far_clip', 1e4))
      self.parameters_changed()

    def traverse(self, callback):
      super().traverse(callback)
      callback.put('poses', self._poses_tensor, mi.ParamFlags.NonDifferentiable)
      callback.put('fov', self.fov, mi.ParamFlags.NonDifferentiable)
      callback.put('near_clip', self.near_clip, mi.ParamFlags.NonDifferentiable)
      callback.put('far_clip', self.far_clip, mi.ParamFlags.NonDifferentiable)

    def parameters_changed(self, keys=()):
      super().parameters_changed(keys)
      if 'poses' in keys or (
          not keys and dr.width(self._poses_tensor.array) > 0
      ):
        flat = self._poses_tensor.array
        self.num_poses = dr.width(flat) // 16
        if self.num_poses > 0:
          self.poses = mi.Transform4f(
              dr.gather(mi.Matrix4f, flat, dr.arange(mi.UInt32, self.num_poses))
          )

    def sample_ray(
        self,
        time,
        wavelength_sample,
        position_sample,
        aperture_sample,
        active=True,
    ):
      del aperture_sample
      wavelengths, wavelength_weight = self.sample_wavelengths(
          dr.zeros(mi.SurfaceInteraction3f), wavelength_sample, active
      )
      film_size = self.film().size()
      sample_x = position_sample.x * float(film_size.x)
      sample_y = position_sample.y * float(film_size.y)
      pixel_x = dr.clip(mi.UInt32(sample_x), 0, max(1, film_size.x) - 1)
      pixel_y = dr.clip(mi.UInt32(sample_y), 0, max(1, film_size.y) - 1)
      pose_index = dr.minimum(
          pixel_y * mi.UInt32(film_size.x) + pixel_x,
          max(1, self.num_poses) - 1,
      )
      pose = dr.gather(mi.Transform4f, self.poses, pose_index, active)
      half_tan = dr.tan(dr.deg2rad(self.fov) * 0.5)
      jitter_x = ((sample_x - mi.Float(pixel_x)) * 2.0 - 1.0) * half_tan
      jitter_y = ((sample_y - mi.Float(pixel_y)) * 2.0 - 1.0) * half_tan
      local_direction = dr.normalize(mi.Vector3f(jitter_x, jitter_y, 1.0))
      ray = mi.Ray3f(
          pose.translation(), pose @ local_direction, time, wavelengths
      )
      return ray, wavelength_weight

    def sample_ray_differential(
        self,
        time,
        wavelength_sample,
        position_sample,
        aperture_sample,
        active=True,
    ):
      ray, weight = self.sample_ray(
          time, wavelength_sample, position_sample, aperture_sample, active
      )
      return mi.RayDifferential3f(ray), weight

    def bbox(self):
      return mi.ScalarBoundingBox3f()

  class _CustomStripeTexture(mi.Texture):
    """Traversable UV stripe texture with optional `filtered()` reporting."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.color_a = mi.Color3f(
          props.get('color_a', mi.ScalarColor3f(0.9, 0.1, 0.2))
      )
      self.color_b = mi.Color3f(
          props.get('color_b', mi.ScalarColor3f(0.1, 0.85, 0.9))
      )
      self.frequency = mi.Float(float(props.get('frequency', 4.0)))
      self._is_filtered = bool(props.get('report_filtered', False))

    def traverse(self, callback):
      callback.put('color_a', self.color_a, mi.ParamFlags.Differentiable)
      callback.put('color_b', self.color_b, mi.ParamFlags.Differentiable)
      callback.put('frequency', self.frequency, mi.ParamFlags.NonDifferentiable)

    def eval(self, interaction, active=True):
      del active
      pattern = dr.sin(interaction.uv.x * self.frequency * (2.0 * dr.pi))
      # Mitsuba computes UV footprints only when `Scene.has_filtered_textures()`
      # is true; drop brightness to 0.15x if a filtered texture lacks them.
      footprint_scale = dr.select(
          mi.Bool(self._is_filtered) & ~interaction.has_footprint(), 0.15, 1.0
      )
      color = (
          dr.select(pattern >= 0.0, self.color_a, self.color_b)
          * footprint_scale
      )
      return mi.Spectrum(color)

    def eval_3(self, interaction, active=True):
      return mi.Color3f(self.eval(interaction, active))

    def is_spatially_varying(self) -> bool:
      return True

    def filtered(self) -> bool:
      return self._is_filtered

    def __repr__(self) -> str:
      return '_CustomStripeTexture[]'

  class _CustomRimVelvetBSDF(mi.BSDF):
    """Traversable cosine-scattered BSDF with grazing rim sheen and texture."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      base = props.get('albedo', mi.ScalarColor3f(0.5, 0.5, 0.5))
      if isinstance(base, mi.Texture):
        self.albedo_texture: Any = base
        self.albedo_color: Any = None
      else:
        self.albedo_texture = None
        self.albedo_color = mi.Color3f(base)
      self.rim_color = mi.Color3f(
          props.get('rim_color', mi.ScalarColor3f(1.0, 0.85, 0.2))
      )
      self.rim_weight = mi.Float(float(props.get('rim_weight', 0.5)))
      flags = mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide
      self.m_components = [flags]
      self.m_flags = flags

    def traverse(self, callback):
      if self.albedo_texture is not None:
        callback.put(
            'albedo', self.albedo_texture, mi.ParamFlags.Differentiable
        )
      elif self.albedo_color is not None:
        callback.put('albedo', self.albedo_color, mi.ParamFlags.Differentiable)
      callback.put('rim_color', self.rim_color, mi.ParamFlags.Differentiable)
      callback.put('rim_weight', self.rim_weight, mi.ParamFlags.Differentiable)

    def _color(self, interaction, active):
      base = (
          self.albedo_texture.eval(interaction, active)
          if self.albedo_texture is not None
          else mi.Spectrum(self.albedo_color)
      )
      cos_incident = dr.clip(mi.Frame3f.cos_theta(interaction.wi), 0.0, 1.0)
      rim = dr.power(1.0 - cos_incident, 2.0) * self.rim_weight
      return dr.clip(base + mi.Spectrum(self.rim_color) * rim, 0.0, 1.0)

    def sample(self, ctx, interaction, sample1, sample2, active=True):
      del sample1
      cos_incident = mi.Frame3f.cos_theta(interaction.wi)
      valid = (
          active
          & ctx.is_enabled(mi.BSDFFlags.DiffuseReflection)
          & (cos_incident > 0.0)
      )
      bsdf_sample = dr.zeros(mi.BSDFSample3f)
      bsdf_sample.wo = mi.warp.square_to_cosine_hemisphere(sample2)
      bsdf_sample.pdf = mi.warp.square_to_cosine_hemisphere_pdf(bsdf_sample.wo)
      bsdf_sample.eta = 1.0
      bsdf_sample.sampled_type = mi.UInt32(+mi.BSDFFlags.DiffuseReflection)
      bsdf_sample.sampled_component = 0
      return bsdf_sample, self._color(interaction, valid) & valid

    def eval(self, ctx, interaction, wo, active=True):
      cos_incident = mi.Frame3f.cos_theta(interaction.wi)
      cos_outgoing = mi.Frame3f.cos_theta(wo)
      valid = (
          active
          & ctx.is_enabled(mi.BSDFFlags.DiffuseReflection)
          & (cos_incident > 0.0)
          & (cos_outgoing > 0.0)
      )
      return dr.select(
          valid,
          self._color(interaction, valid) * dr.inv_pi * cos_outgoing,
          0.0,
      )

    def pdf(self, ctx, interaction, wo, active=True):
      cos_incident = mi.Frame3f.cos_theta(interaction.wi)
      cos_outgoing = mi.Frame3f.cos_theta(wo)
      valid = (
          active
          & ctx.is_enabled(mi.BSDFFlags.DiffuseReflection)
          & (cos_incident > 0.0)
          & (cos_outgoing > 0.0)
      )
      return dr.select(valid, mi.warp.square_to_cosine_hemisphere_pdf(wo), 0.0)

    def eval_pdf(self, ctx, interaction, wo, active=True):
      return (
          self.eval(ctx, interaction, wo, active),
          self.pdf(ctx, interaction, wo, active),
      )

    def to_string(self) -> str:
      return '_CustomRimVelvetBSDF[]'

  class _CustomLobeSelectorBSDF(mi.BSDF):
    """Constructor-mode wrapper BSDF forwarding reflection or transmission."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.nested = props.get('nested')
      self.mode = str(props.get('mode', 'reflection'))
      target = (
          mi.BSDFFlags.Reflection
          if self.mode == 'reflection'
          else mi.BSDFFlags.Transmission
      )
      self.mask_flag = int(target)
      components = []
      flags = 0
      for index in range(self.nested.component_count()):
        component_flags = self.nested.flags(index)
        if mi.has_flag(component_flags, target):
          components.append(component_flags)
          flags |= int(component_flags)
      self.m_components = components
      self.m_flags = flags

    def traverse(self, callback):
      callback.put('nested', self.nested, mi.ParamFlags.Differentiable)

    def _filter_context(self, ctx):
      filtered = mi.BSDFContext(ctx.mode)
      filtered.type_mask = ctx.type_mask & self.mask_flag
      return filtered

    def sample(self, ctx, interaction, sample1, sample2, active=True):
      return self.nested.sample(
          self._filter_context(ctx), interaction, sample1, sample2, active
      )

    def eval(self, ctx, interaction, wo, active=True):
      return self.nested.eval(
          self._filter_context(ctx), interaction, wo, active
      )

    def pdf(self, ctx, interaction, wo, active=True):
      return self.nested.pdf(self._filter_context(ctx), interaction, wo, active)

    def eval_pdf(self, ctx, interaction, wo, active=True):
      return self.nested.eval_pdf(
          self._filter_context(ctx), interaction, wo, active
      )

    def to_string(self) -> str:
      return f'_CustomLobeSelectorBSDF[mode={self.mode}]'

  class _CustomSkyGradientEmitter(mi.Emitter):
    """Infinite environment emitter interpolating nadir-to-zenith colors."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.zenith = mi.Color3f(
          props.get('zenith', mi.ScalarColor3f(0.1, 0.4, 1.0))
      )
      self.nadir = mi.Color3f(
          props.get('nadir', mi.ScalarColor3f(0.9, 0.35, 0.1))
      )
      self.gain = mi.Float(float(props.get('gain', 1.0)))
      self.flip_axis = bool(props.get('flip_axis', False))
      self.m_flags = +mi.EmitterFlags.Infinite

    def traverse(self, callback):
      super().traverse(callback)
      callback.put('zenith', self.zenith, mi.ParamFlags.Differentiable)
      callback.put('nadir', self.nadir, mi.ParamFlags.Differentiable)
      callback.put('gain', self.gain, mi.ParamFlags.Differentiable)

    def _eval_direction(self, world_direction):
      blend = 0.5 * (
          (-world_direction.y if self.flip_axis else world_direction.y) + 1.0
      )
      blend = dr.clip(blend, 0.0, 1.0)
      color = (self.nadir * (1.0 - blend) + self.zenith * blend) * self.gain
      return mi.Spectrum(color)

    def eval(self, interaction, active=True):
      return dr.select(active, self._eval_direction(-interaction.wi), 0.0)

    def sample_direction(self, interaction, sample, active=True):
      direction = mi.warp.square_to_uniform_sphere(sample)
      pdf = mi.warp.square_to_uniform_sphere_pdf(direction)
      direction_sample = dr.zeros(mi.DirectionSample3f)
      direction_sample.p = interaction.p + direction * 1e4
      direction_sample.n = -direction
      direction_sample.d = direction
      direction_sample.dist = 1e4
      direction_sample.pdf = pdf
      direction_sample.delta = False
      direction_sample.time = interaction.time
      weight = dr.select(
          active & (pdf > 0.0), self._eval_direction(direction) / pdf, 0.0
      )
      return direction_sample, weight

    def pdf_direction(self, interaction, direction_sample, active=True):
      del interaction
      return dr.select(
          active, mi.warp.square_to_uniform_sphere_pdf(direction_sample.d), 0.0
      )

    def eval_direction(self, interaction, direction_sample, active=True):
      del interaction
      return dr.select(active, self._eval_direction(direction_sample.d), 0.0)

    def sample_ray(self, time, sample1, sample2, sample3, active=True):
      del time, sample1, sample2, sample3, active
      return dr.zeros(mi.Ray3f), mi.Spectrum(0.0)

    def sample_wavelengths(self, interaction, sample, active=True):
      del interaction, sample, active
      return dr.zeros(mi.Wavelength), mi.Spectrum(1.0)

    def bbox(self):
      return mi.ScalarBoundingBox3f()

    def to_string(self) -> str:
      return '_CustomSkyGradientEmitter[]'

  class _CustomLinearPhase(mi.PhaseFunction):
    """Linear phase function `p(cos theta) = (1 + bias * cos theta) / 4pi`."""

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.bias = mi.Float(float(props.get('bias', 0.0)))
      self.m_flags = +mi.PhaseFunctionFlags.Anisotropic

    def traverse(self, callback):
      callback.put('bias', self.bias, mi.ParamFlags.Differentiable)

    def _pdf_value(self, medium_interaction, wo):
      cos_theta = dr.dot(-medium_interaction.wi, wo)
      clamped_bias = dr.clip(self.bias, -0.95, 0.95)
      return mi.warp.square_to_uniform_sphere_pdf(wo) * (
          1.0 + clamped_bias * cos_theta
      )

    def sample(self, ctx, medium_interaction, sample1, sample2, active=True):
      del ctx, sample1
      wo_local = mi.warp.square_to_uniform_sphere(sample2)
      wo = medium_interaction.to_world(wo_local)
      uniform_pdf = mi.warp.square_to_uniform_sphere_pdf(wo_local)
      value = self._pdf_value(medium_interaction, wo)
      weight = dr.select(active, mi.Spectrum(value / uniform_pdf), 0.0)
      return wo, weight, dr.select(active, uniform_pdf, 0.0)

    def eval_pdf(self, ctx, medium_interaction, wo, active=True):
      del ctx
      value = dr.select(active, self._pdf_value(medium_interaction, wo), 0.0)
      return mi.Spectrum(value), value

    def to_string(self) -> str:
      return '_CustomLinearPhase[]'

  mi.register_integrator(
      '_fuzz_tint_integrator', _TraversableNormalTintIntegrator
  )
  mi.register_integrator('_fuzz_band_integrator', _CtorOnlyDepthBandIntegrator)
  mi.register_sensor('_fuzz_fisheye_sensor', _CustomEquidistantFisheye)
  mi.register_sensor('_fuzz_trajectory_sensor', _CustomTrajectorySensor)
  mi.register_texture('_fuzz_stripes_texture', _CustomStripeTexture)
  mi.register_bsdf('_fuzz_velvet_bsdf', _CustomRimVelvetBSDF)
  mi.register_bsdf('_fuzz_lobe_selector_bsdf', _CustomLobeSelectorBSDF)
  mi.register_emitter('_fuzz_sky_gradient_emitter', _CustomSkyGradientEmitter)
  mi.register_phase('_fuzz_linear_phase', _CustomLinearPhase)


@pytest.fixture(scope='module', autouse=True)
def _register_custom_plugins_fixture():
  mi.detail.add_variant_callback(_register_custom_plugins)
  _register_custom_plugins()
  try:
    yield
  finally:
    mi.detail.remove_variant_callback(_register_custom_plugins)


def _pose_looking_along(direction: tuple[float, float, float]) -> list[float]:
  """Builds a row-major 4x4 Mitsuba pose matrix at origin aiming +Z at dir."""
  forward = Gf.Vec3d(*direction).GetNormalized()
  reference = (
      Gf.Vec3d(0.0, 1.0, 0.0)
      if abs(forward[1]) < 0.9
      else Gf.Vec3d(1.0, 0.0, 0.0)
  )
  left = (reference ^ forward).GetNormalized()
  up = forward ^ left
  return [
      float(left[0]),
      float(up[0]),
      float(forward[0]),
      0.0,
      float(left[1]),
      float(up[1]),
      float(forward[1]),
      0.0,
      float(left[2]),
      float(up[2]),
      float(forward[2]),
      0.0,
      0.0,
      0.0,
      0.0,
      1.0,
  ]


def test_custom_python_integrators_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36), spp=16, integrator_type='_fuzz_tint_integrator'
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:tint': Gf.Vec3f(1.0, 0.4, 0.2),
          'mitsuba:integrator:falloff': 6.0,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_integrators')
  harness.verify('initial_custom_tint_integrator', atol=0.01)

  # In-place edit on traversable parameters.
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:tint': Gf.Vec3f(0.15, 0.9, 1.0),
          'mitsuba:integrator:falloff': 2.0,
      },
  )
  harness.verify('edited_custom_integrator_tint_and_falloff', atol=0.01)

  # Switch to constructor-only integrator and edit non-traversable params.
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:tint': None,
          'mitsuba:integrator:falloff': None,
          'mitsuba:integrator:type': '_fuzz_band_integrator',
          'mitsuba:integrator:band_freq': 2.0,
          'mitsuba:integrator:invert': False,
      },
  )
  harness.verify('switched_to_ctor_only_custom_integrator', atol=0.01)

  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:band_freq': 6.0,
          'mitsuba:integrator:invert': True,
      },
  )
  harness.verify('edited_ctor_only_custom_integrator', atol=0.01)


def test_custom_fisheye_sensor_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=48, integrator_type='direct'
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': '_fuzz_fisheye_sensor',
          'mitsuba:sensor:fx': 22.0,
          'mitsuba:sensor:fy': 22.0,
          'mitsuba:sensor:cx': 20.0,
          'mitsuba:sensor:cy': 20.0,
          'mitsuba:sensor:max_fov': 170.0,
          'mitsuba:sensor:flip_y': True,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_fisheye_sensor')
  harness.verify('initial_custom_fisheye_wide', atol=0.04)

  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:fx': 14.0,
          'mitsuba:sensor:fy': 14.0,
          'mitsuba:sensor:max_fov': 65.0,
      },
  )
  harness.verify('custom_fisheye_vignetted_fov65_in_place', atol=0.04)

  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:flip_y': False,
          'mitsuba:sensor:cx': 12.0,
      },
  )
  harness.verify('custom_fisheye_flipped_y_and_shifted_cx', atol=0.04)


def test_custom_trajectory_sensor_poses_and_fov_updates():
  """Tests FloatArray pose tensors, film resize, and Python-float `fov`."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(2, 2),
      spp=64,
      integrator_type='direct',
      include_subject=False,
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  poses_initial = (
      _pose_looking_along((-1.0, 0.0, 0.0))
      + _pose_looking_along((1.0, 0.0, 0.0))
      + _pose_looking_along((0.0, -1.0, 0.0))
      + _pose_looking_along((0.0, 0.0, -1.0))
  )
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': '_fuzz_trajectory_sensor',
          'mitsuba:sensor:poses': Vt.FloatArray(poses_initial),
          'mitsuba:sensor:fov': 4.0,
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_trajectory_sensor')
  harness.verify('initial_4_poses', atol=0.04)

  # Same-length 4-pose FloatArray mutation.
  poses_swapped = (
      _pose_looking_along((1.0, 0.0, 0.0))
      + _pose_looking_along((-1.0, 0.0, 0.0))
      + _pose_looking_along((0.0, 1.0, 0.0))
      + _pose_looking_along((-1.0, -0.5, -1.0))
  )
  fuzz_helpers.set_attrs(
      camera_prim, {'mitsuba:sensor:poses': Vt.FloatArray(poses_swapped)}
  )
  harness.verify('updated_same_length_4_poses', atol=0.04, fresh_atol=0.04)

  # Resize film `(2, 2) -> (3, 2)` and grow poses array `4 -> 6`.
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  settings_prim.GetAttribute(UsdRender.Tokens.resolution).Set(Gf.Vec2i(3, 2))
  poses_six = poses_swapped + (
      _pose_looking_along((-1.0, 0.0, 0.0))
      + _pose_looking_along((1.0, 0.0, 0.0))
  )
  fuzz_helpers.set_attrs(
      camera_prim, {'mitsuba:sensor:poses': Vt.FloatArray(poses_six)}
  )
  image_resized, _ = harness.verify(
      'resized_to_6_poses_3x2', atol=0.05, fresh_atol=0.04
  )
  assert image_resized.shape[:2] == (2, 3)

  # Aim near the gray BackWall / red LeftWall seam and mutate only Python-float
  # `fov` (`4.0 -> 140.0`) to pull in adjacent colored walls.
  poses_corner = _pose_looking_along((-1.45, 0.0, -1.5)) * 6
  fuzz_helpers.set_attrs(
      camera_prim, {'mitsuba:sensor:poses': Vt.FloatArray(poses_corner)}
  )
  harness.verify('aimed_at_corner_narrow_fov4', atol=0.04, fresh_atol=0.04)

  fuzz_helpers.set_attrs(camera_prim, {'mitsuba:sensor:fov': 140.0})
  harness.verify(
      'widened_trajectory_fov_to_140',
      atol=0.05,
      fresh_atol=0.04,
      min_max_delta=0.05,
  )


def test_custom_bsdf_and_texture_inline_and_shader_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=64, integrator_type='path'
  )
  subject_prim = stage.GetPrimAtPath('/World/Subject')
  back_wall_prim = stage.GetPrimAtPath('/World/BackWall')

  fuzz_helpers.set_attrs(
      back_wall_prim,
      {
          'mitsuba:shape:bsdf:type': '_fuzz_velvet_bsdf',
          'mitsuba:shape:bsdf:albedo:type': '_fuzz_stripes_texture',
          'mitsuba:shape:bsdf:albedo:color_a': Gf.Vec3f(0.9, 0.85, 0.15),
          'mitsuba:shape:bsdf:albedo:color_b': Gf.Vec3f(0.15, 0.2, 0.85),
          'mitsuba:shape:bsdf:albedo:frequency': 3.0,
          'mitsuba:shape:bsdf:rim_weight': 0.0,
      },
  )

  material = UsdShade.Material.Define(stage, '/World/Materials/CustomVelvetMat')
  velvet_shader = UsdShade.Shader.Define(
      stage, '/World/Materials/CustomVelvetMat/Velvet'
  )
  velvet_shader.CreateIdAttr('mitsuba__fuzz_velvet_bsdf')
  albedo_srgb = UsdShade.Shader.Define(
      stage, '/World/Materials/CustomVelvetMat/Albedo'
  )
  albedo_srgb.CreateIdAttr('mitsuba_srgb')
  albedo_input = albedo_srgb.CreateInput('color', Sdf.ValueTypeNames.Color3f)
  albedo_input.Set(Gf.Vec3f(0.1, 0.65, 0.3))
  velvet_shader.CreateInput(
      'albedo', Sdf.ValueTypeNames.Color3f
  ).ConnectToSource(albedo_srgb.CreateOutput('rgb', Sdf.ValueTypeNames.Color3f))
  rim_srgb = UsdShade.Shader.Define(
      stage, '/World/Materials/CustomVelvetMat/Rim'
  )
  rim_srgb.CreateIdAttr('mitsuba_srgb')
  rim_color_input = rim_srgb.CreateInput('color', Sdf.ValueTypeNames.Color3f)
  rim_color_input.Set(Gf.Vec3f(1.0, 0.2, 0.8))
  velvet_shader.CreateInput(
      'rim_color', Sdf.ValueTypeNames.Color3f
  ).ConnectToSource(rim_srgb.CreateOutput('rgb', Sdf.ValueTypeNames.Color3f))
  rim_weight_input = velvet_shader.CreateInput(
      'rim_weight', Sdf.ValueTypeNames.Float
  )
  rim_weight_input.Set(0.8)
  material.CreateOutput(
      'mitsuba:bsdf', Sdf.ValueTypeNames.Token
  ).ConnectToSource(
      velvet_shader.CreateOutput('bsdf', Sdf.ValueTypeNames.Token)
  )
  fuzz_helpers.bind_material(subject_prim, material)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_bsdf_and_texture')
  harness.verify('initial_custom_velvet_and_stripes', atol=0.06)

  fuzz_helpers.set_attrs(
      back_wall_prim,
      {
          'mitsuba:shape:bsdf:albedo:frequency': 7.0,
          'mitsuba:shape:bsdf:albedo:color_a': Gf.Vec3f(0.1, 0.95, 0.4),
      },
  )
  albedo_input.Set(Gf.Vec3f(0.8, 0.15, 0.15))
  rim_color_input.Set(Gf.Vec3f(0.2, 1.0, 1.0))
  rim_weight_input.Set(0.1)
  harness.verify('edited_custom_stripes_freq_and_velvet_shader', atol=0.06)


@pytest.mark.parametrize('mode', ['inline_bsdf', 'material_shader'])
def test_custom_filtered_texture_triggers_footprint_support(mode: str):
  """Verifies introducing a `filtered()` texture refreshes ray footprints."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(32, 32),
      spp=32,
      integrator_type='direct',
      include_subject=False,
  )
  back_wall_prim = stage.GetPrimAtPath('/World/BackWall')

  if mode == 'inline_bsdf':
    harness = fuzz_helpers.LiveUpdateHarness(
        stage, 'custom_filtered_tex_inline'
    )
    harness.verify('initial_no_filtered_textures', atol=0.04)

    fuzz_helpers.set_attrs(
        back_wall_prim,
        {
            'mitsuba:shape:bsdf:type': 'diffuse',
            'mitsuba:shape:bsdf:reflectance:type': '_fuzz_stripes_texture',
            'mitsuba:shape:bsdf:reflectance:report_filtered': True,
        },
    )
    harness.verify('added_filtered_texture_via_inline_bsdf', atol=0.04)
  else:
    material = UsdShade.Material.Define(stage, '/World/Materials/DynFilterMat')
    diffuse_shader = UsdShade.Shader.Define(
        stage, '/World/Materials/DynFilterMat/Diffuse'
    )
    diffuse_shader.CreateIdAttr('mitsuba_diffuse')
    stripe_shader = UsdShade.Shader.Define(
        stage, '/World/Materials/DynFilterMat/Tex'
    )
    stripe_shader.CreateIdAttr('mitsuba__fuzz_stripes_texture')
    filtered_input = stripe_shader.CreateInput(
        'report_filtered', Sdf.ValueTypeNames.Bool
    )
    filtered_input.Set(False)
    diffuse_shader.CreateInput(
        'reflectance', Sdf.ValueTypeNames.Token
    ).ConnectToSource(
        stripe_shader.CreateOutput('texture', Sdf.ValueTypeNames.Token)
    )
    material.CreateOutput(
        'mitsuba:bsdf', Sdf.ValueTypeNames.Token
    ).ConnectToSource(
        diffuse_shader.CreateOutput('bsdf', Sdf.ValueTypeNames.Token)
    )
    fuzz_helpers.bind_material(back_wall_prim, material)

    harness = fuzz_helpers.LiveUpdateHarness(
        stage, 'custom_filtered_tex_material'
    )
    harness.verify('initial_unfiltered_material_shader', atol=0.04)

    filtered_input.Set(True)
    harness.verify(
        'material_flipped_to_filtered_texture',
        atol=0.04,
        expect_changed=False,
    )


def test_custom_lobe_selector_wrapper_bsdf_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=96, integrator_type='path'
  )
  subject_prim = stage.GetPrimAtPath('/World/Subject')
  fuzz_helpers.set_attrs(
      subject_prim,
      {
          'mitsuba:shape:bsdf:type': '_fuzz_lobe_selector_bsdf',
          'mitsuba:shape:bsdf:mode': 'reflection',
          'mitsuba:shape:bsdf:nested:type': 'dielectric',
          'mitsuba:shape:bsdf:nested:int_ior': 1.5,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_lobe_selector')
  harness.verify('initial_reflection_only_dielectric', atol=0.05)

  fuzz_helpers.set_attrs(
      subject_prim, {'mitsuba:shape:bsdf:nested:int_ior': 2.4}
  )
  harness.verify('edited_nested_dielectric_ior_in_place', atol=0.05)

  fuzz_helpers.set_attrs(
      subject_prim, {'mitsuba:shape:bsdf:mode': 'transmission'}
  )
  harness.verify('flipped_ctor_mode_to_transmission', atol=0.06)


def test_custom_python_environment_emitter_live_updates():
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, '/World')
  UsdGeom.Scope.Define(stage, '/World/Materials')

  settings = test_helpers.create_render_settings(
      stage, resolution=(36, 36), spp=64
  )
  fuzz_helpers.set_attrs(settings.GetPrim(), {'mitsuba:seed': 0})

  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.CreateFocalLengthAttr(28.0)
  camera.CreateHorizontalApertureAttr(36.0)
  camera.CreateVerticalApertureAttr(36.0)
  camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 3.2))

  sphere = UsdGeom.Sphere.Define(stage, '/World/Sphere')
  sphere.CreateRadiusAttr(0.75)
  material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/Matte', diffuse_color=(0.85, 0.85, 0.85)
  )
  fuzz_helpers.bind_material(sphere.GetPrim(), material)

  dome = UsdLux.DomeLight.Define(stage, '/World/Sky')
  dome_prim = dome.GetPrim()
  fuzz_helpers.set_attrs(
      dome_prim,
      {
          'mitsuba:emitter:type': '_fuzz_sky_gradient_emitter',
          'mitsuba:emitter:zenith': Gf.Vec3f(0.1, 0.35, 1.0),
          'mitsuba:emitter:nadir': Gf.Vec3f(1.0, 0.4, 0.1),
          'mitsuba:emitter:gain': 1.0,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_emitter')
  harness.verify('initial_custom_sky_grad', atol=0.05)

  fuzz_helpers.set_attrs(
      dome_prim,
      {
          'mitsuba:emitter:zenith': Gf.Vec3f(0.1, 1.0, 0.35),
          'mitsuba:emitter:nadir': Gf.Vec3f(0.9, 0.1, 0.85),
          'mitsuba:emitter:gain': 1.6,
      },
  )
  harness.verify('edited_custom_emitter_colors_and_gain', atol=0.06)

  fuzz_helpers.set_attrs(dome_prim, {'mitsuba:emitter:flip_axis': True})
  harness.verify('flipped_custom_emitter_axis_ctor_param', atol=0.06)


def test_custom_python_phase_function_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=128,
      integrator_type='volpathmis',
      include_subject=False,
      include_key_light=False,
  )
  backlight = UsdLux.SphereLight.Define(stage, '/World/BackLight')
  backlight.CreateTreatAsPointAttr(True)
  backlight.CreateIntensityAttr(26.0)
  backlight.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.2))

  slab = fuzz_helpers.add_box_mesh(
      stage,
      '/World/Slab',
      half_extents=(1.1, 1.1, 0.35),
      center=(0.0, 0.0, 0.1),
  )
  slab_prim = slab.GetPrim()
  fuzz_helpers.set_attrs(
      slab_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.75, 0.75, 0.75),
          'mitsuba:shape:interior:scale': 2.0,
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.9, 0.85, 0.7),
          'mitsuba:shape:interior:phase:type': '_fuzz_linear_phase',
          'mitsuba:shape:interior:phase:bias': -0.9,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'custom_phase')
  harness.verify('initial_custom_phase_backward', atol=0.07)

  fuzz_helpers.set_attrs(slab_prim, {'mitsuba:shape:interior:phase:bias': 0.9})
  harness.verify('edited_custom_phase_forward_in_place', atol=0.08)
