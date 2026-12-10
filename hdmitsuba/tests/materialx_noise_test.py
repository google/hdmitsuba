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

"""Tests for MaterialX 2D/3D procedural noises."""

from __future__ import annotations

import drjit as dr
import mitsuba as mi
import numpy as np
from pxr import Usd
import pytest

from hdmitsuba.tests import materialx_test_helpers as mtlx


def test_worley_solid_large_jitter() -> None:
  """Verifies that Solid Worley with `jitter > 1` hashes the jittered cell."""
  stage = Usd.Stage.CreateInMemory()
  # At `texcoord = (0.98, 0.5)` with `jitter = 1.8`, the closest feature point
  # originates in cell `(0, 0)` and jitters across the boundary into `(0, -1)`;
  # `style=1` hashes cell `(0, -1)` (`floor(minpos + p)`).
  np.testing.assert_allclose(
      mtlx.eval_emission_expr(
          (
              'ND_worleynoise2d_float',
              {'texcoord': (0.98, 0.5), 'jitter': 1.8, 'style': 1},
          ),
          stage=stage,
          channels=1,
      ),
      mtlx.eval_emission_expr(
          ('ND_cellnoise2d_float', {'texcoord': (0.5, -0.5)}),
          stage=stage,
          channels=1,
      ),
      atol=1e-6,
  )


@pytest.mark.parametrize(
    'node_id, param, values, inputs',
    [
        (
            'ND_fractal3d_float',
            'octaves',
            (1, 4),
            {'position': (0.3, 0.7, 0.2)},
        ),
        (
            'ND_worleynoise2d_float',
            'style',
            (0, 1),
            {'texcoord': (0.3, 0.7), 'jitter': 0.8},
        ),
    ],
)
def test_dynamic_noise_parameter(
    node_id: str,
    param: str,
    values: tuple[int, int],
    inputs: dict[str, object],
) -> None:
  """Tests per-sample varying fractal octaves and Worley style.

  Args:
    node_id: MaterialX noise NodeDef identifier.
    param: Name of the varying integer parameter.
    values: `(low, high)` parameter values selected by `p.x > 0`.
    inputs: Additional constant inputs for `node_id`.
  """
  stage = Usd.Stage.CreateInMemory()
  si, px, _, _ = mtlx.make_position_batch(stage, [-1.0, 1.0])
  varying = (
      'ND_ifgreater_integer',
      {'value1': px, 'value2': 0.0, 'in1': values[1], 'in2': values[0]},
  )
  expected = np.concatenate([
      mtlx.eval_emission_expr(
          (node_id, {**inputs, param: v}), stage=stage, channels=1
      )
      for v in values
  ])
  np.testing.assert_allclose(
      mtlx.eval_emission_expr(
          (node_id, {**inputs, param: varying}), stage=stage, si=si, channels=1
      ),
      expected,
      atol=1e-6,
  )


def test_constant_coord_noise_not_spatially_varying() -> None:
  """Verifies constant-coordinate noise and flake omit `SpatiallyVarying`."""
  for expr in (
      ('ND_noise3d_color3', {'position': (0.3, 0.7, 0.2)}),
      ('ND_flake3d', {'position': (0.3, 0.7, 0.2)}, 'presence'),
  ):
    em = mtlx.compile_emission(expr)
    assert not (em.flags() & int(mi.EmitterFlags.SpatiallyVarying))


def test_dynamic_fractal_ad() -> None:
  """Verifies forward and reverse AD for symbolic `while_loop` fractal noise."""
  stage = Usd.Stage.CreateInMemory()
  # Lanes with `p.x <= 0` run 2 octaves; lanes with `p.x > 0` run 4 octaves.
  xs = [-0.2, 0.5, -0.8, 1.1]
  hi_mask = np.array(xs) > 0.0
  si4, px, _, _ = mtlx.make_position_batch(stage, xs, 0.3, 0.4)

  dyn_octaves = (
      'ND_ifgreater_integer',
      {'value1': px, 'value2': 0.0, 'in1': 4, 'in2': 2},
  )

  def compile_fractals(**inputs: object) -> list[mi.Emitter]:
    return [
        mtlx.compile_emission(
            (
                'ND_fractal3d_color3',
                {
                    'octaves': octaves,
                    'lacunarity': 2.1,
                    'diminish': 0.5,
                    **inputs,
                },
            ),
            stage=stage,
        )
        for octaves in (dyn_octaves, 2, 4)
    ]

  # A constant (width 1) position checks that the loop state is widened.
  ems = compile_fractals(position=(0.3, 0.7, 0.2))
  for val in (2.1, 0.5):
    fwd = []
    bwd_dyn = None
    for em in ems:
      p = mi.traverse(em)
      key = mtlx.find_param_key(p, val)
      dr.enable_grad(p[key])
      dr.set_grad(p[key], 1.0)
      p.update()
      y = em.eval(si4)
      dr.forward_to(y)
      fwd.append(dr.grad(y)[0])
      if em is ems[0]:
        dr.set_grad(p[key], 0.0)
        dr.backward(dr.sum(dr.full(mi.EmitterPtr, em, 4).eval(si4)[0]))
        bwd_dyn = dr.grad(p[key])
      dr.disable_grad(p[key])
      p.update()
    expected_fwd = np.where(hi_mask, fwd[2], fwd[1])
    np.testing.assert_allclose(fwd[0], expected_fwd, rtol=1e-5, atol=1e-6)
    assert bwd_dyn is not None
    np.testing.assert_allclose(
        bwd_dyn, np.sum(expected_fwd), rtol=1e-5, atol=1e-6
    )

  pos_grads = []
  for em in compile_fractals():
    px_g = mi.Float(xs)
    dr.enable_grad(px_g)
    si4.p = mi.Point3f(px_g, 0.3, 0.4)
    dr.backward(dr.sum(em.eval(si4)[0]))
    pos_grads.append(dr.grad(px_g))
  np.testing.assert_allclose(
      pos_grads[0],
      np.where(hi_mask, pos_grads[2], pos_grads[1]),
      rtol=1e-5,
      atol=1e-6,
  )


def test_worley_ad() -> None:
  """Verifies Worley reverse AD for static `style=0` and dynamic `style`."""
  stage = Usd.Stage.CreateInMemory()
  xs = [-0.25, 0.35, -0.75, 0.85]
  cell_mask = np.array(xs) > 0.0
  si, px, _, _ = mtlx.make_position_batch(stage, xs, 0.3, 0.4)
  dyn_style = (
      'ND_ifgreater_integer',
      {'value1': px, 'value2': 0.0, 'in1': 1, 'in2': 0},
  )
  ems = tuple(
      mtlx.compile_emission(
          (
              'ND_worleynoise3d_float',
              {
                  'position': ('ND_position_vector3', {'space': 'world'}),
                  'jitter': 0.8,
                  'style': style,
              },
          ),
          stage=stage,
      )
      for style in (0, dyn_style)
  )

  eps = 1e-4
  si.p = mi.Point3f([x + eps for x in xs], 0.3, 0.4)
  y_hi = np.array(ems[0].eval(si)[0])
  si.p = mi.Point3f([x - eps for x in xs], 0.3, 0.4)
  fd_px = (y_hi - np.array(ems[0].eval(si)[0])) / (2.0 * eps)

  px_grads = []
  for em in ems:
    px_g = mi.Float(xs)
    dr.enable_grad(px_g)
    si.p = mi.Point3f(px_g, 0.3, 0.4)
    dr.backward(dr.sum(em.eval(si)[0]))
    px_grads.append(np.array(dr.grad(px_g)))
  np.testing.assert_allclose(px_grads[0], fd_px, rtol=1e-2, atol=1e-3)
  np.testing.assert_allclose(
      px_grads[1], np.where(cell_mask, 0.0, px_grads[0]), rtol=1e-5, atol=1e-6
  )

  # Symbolic vcall reverse AD wrt `jitter`.
  si.p = mi.Point3f(xs, 0.3, 0.4)
  jit_grads = []
  p_keys = []
  for em in ems:
    p = mi.traverse(em)
    key = mtlx.find_param_key(p)
    p_keys.append((p, key))
    dr.enable_grad(p[key])
    p.update()
    dr.backward(dr.sum(dr.full(mi.EmitterPtr, em, 4).eval(si)[0]))
    jit_grads.append(float(dr.grad(p[key])[0]))
    dr.disable_grad(p[key])
    p.update()
  p, key = p_keys[0]
  p[key] = mi.Float(0.8 + eps)
  p.update()
  j_hi = np.array(ems[0].eval(si)[0])
  p[key] = mi.Float(0.8 - eps)
  p.update()
  fd_jit = (j_hi - np.array(ems[0].eval(si)[0])) / (2.0 * eps)
  np.testing.assert_allclose(jit_grads[0], np.sum(fd_jit), rtol=1e-2, atol=1e-3)
  np.testing.assert_allclose(
      jit_grads[1], np.sum(fd_jit[~cell_mask]), rtol=1e-2, atol=1e-3
  )


def test_flake2d_and_flake3d() -> None:
  """Verifies `flake2d`/`flake3d` parity across outputs and zero edge cases."""
  stage = Usd.Stage.CreateInMemory()
  u = np.linspace(-0.2, 0.9, 8)
  v = np.linspace(-0.3, 0.8, 8)
  si = mtlx.make_test_si(
      wi=(0.0, 0.0, 1.0), size=len(u), p=(u, v, 0.0), uv=(u, 1.0 - v)
  )
  pos = mtlx.define_shader(stage, 'Pos', 'ND_position_vector3', space='world')
  uv = mtlx.define_shader(stage, 'UV', 'ND_texcoord_vector2')
  base = {'size': 0.2, 'roughness': 0.25, 'coverage': 0.5}

  def eval_flake(
      node_id: str, inputs: dict[str, object], out: str
  ) -> np.ndarray:
    return mtlx.eval_emission_expr(
        (node_id, inputs, out),
        stage=stage,
        si=si,
        channels=3 if out == 'flakenormal' else 1,
    )

  pres = eval_flake('ND_flake3d', {**base, 'position': pos}, 'presence')
  assert np.any(pres > 0.0) and np.any(pres == 0.0)
  for out in ('id', 'rand', 'presence', 'flakenormal'):
    np.testing.assert_allclose(
        eval_flake('ND_flake2d', {**base, 'texcoord': uv}, out),
        eval_flake('ND_flake3d', {**base, 'position': pos}, out),
        atol=1e-6,
    )

  base_n = np.broadcast_to([0.0, 0.0, 1.0], (len(u), 3))
  for override in ({'coverage': 0.0}, {'size': 0.0}):
    np.testing.assert_allclose(
        eval_flake('ND_flake3d', {'position': pos, **override}, 'presence'),
        0.0,
        atol=1e-6,
    )
  for override in ({'coverage': 0.0}, {'roughness': 0.0}):
    np.testing.assert_allclose(
        eval_flake(
            'ND_flake3d', {**base, 'position': pos, **override}, 'flakenormal'
        ),
        base_n,
        atol=1e-6,
    )


def test_flake_freeze_update_and_ad() -> None:
  """Verifies `@dr.freeze`, `mi.traverse()` updates, and AD on `ND_flake3d`."""
  stage = Usd.Stage.CreateInMemory()
  u = np.linspace(0.0, 0.8, 8)
  v = np.linspace(0.0, 0.8, 8)
  si = mtlx.make_test_si(wi=(0.0, 0.0, 1.0), size=len(u), p=(u, v, 0.0))
  pos = mtlx.define_shader(stage, 'Pos', 'ND_position_vector3', space='world')
  inputs = {'position': pos, 'size': 0.17, 'roughness': 0.29, 'coverage': 0.63}

  em_pres = mtlx.compile_emission(
      ('ND_flake3d', inputs, 'presence'), stage=stage
  )

  @dr.freeze
  def eval_pres(s: mi.SurfaceInteraction3f) -> mi.Spectrum:
    return em_pres.eval(s)

  pres0 = np.array(eval_pres(si)[0])
  hits = pres0 > 0.0
  assert np.any(hits) and np.any(~hits)

  with dr.scoped_set_flag(dr.JitFlag.CompressLoops, True):
    np.testing.assert_allclose(em_pres.eval(si)[0], pres0, atol=1e-6)

  params = mi.traverse(em_pres)
  cov_k = mtlx.find_param_key(params, 0.63)
  size_k = mtlx.find_param_key(params, 0.17)
  params[cov_k] = mi.Float(0.0)
  params.update()
  np.testing.assert_allclose(eval_pres(si)[0], 0.0, atol=1e-6)
  params[cov_k], params[size_k] = mi.Float(0.63), mi.Float(0.0)
  params.update()
  np.testing.assert_allclose(eval_pres(si)[0], 0.0, atol=1e-6)
  params[cov_k], params[size_k] = mi.Float(0.85), mi.Float(0.31)
  params.update()
  assert not np.allclose(eval_pres(si)[0], pres0)

  em_norm = mtlx.compile_emission(
      ('ND_flake3d', inputs, 'flakenormal'), stage=stage
  )
  p_norm = mi.traverse(em_norm)
  r_k = mtlx.find_param_key(p_norm, 0.29)
  eps = 1e-4
  p_norm[r_k] = mi.Float(0.29 + eps)
  p_norm.update()
  hi = np.array(em_norm.eval(si)[0])
  p_norm[r_k] = mi.Float(0.29 - eps)
  p_norm.update()
  fd = (hi - np.array(em_norm.eval(si)[0])) / (2.0 * eps)

  p_norm[r_k] = mi.Float(0.29)
  dr.enable_grad(p_norm[r_k])
  p_norm.update()
  dr.backward(dr.sum(dr.full(mi.EmitterPtr, em_norm, len(u)).eval(si)[0]))
  np.testing.assert_allclose(fd[~hits], 0.0, atol=1e-6)
  np.testing.assert_allclose(
      dr.grad(p_norm[r_k]), np.sum(fd[hits]), rtol=1e-2, atol=1e-3
  )
  dr.disable_grad(p_norm[r_k])
  p_norm.update()

  px_g = mi.Float(u)
  dr.enable_grad(px_g)
  si.p = mi.Point3f(px_g, v, 0.0)
  out_g = em_norm.eval(si)
  assert dr.all(dr.isfinite(out_g), axis=None)
  dr.backward(dr.sum(out_g[0]), flags=dr.ADFlag.Default | dr.ADFlag.AllowNoGrad)
  np.testing.assert_allclose(dr.grad(px_g), 0.0, atol=1e-6)
