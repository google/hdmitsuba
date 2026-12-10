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

"""Regenerates `kDielectricLutData` in `hdmitsuba/materialx/dielectric_lut.h`.

Computes the 31,104-entry unorm16 GGX dielectric multiple-scattering LUT using
Dr.Jit and Mitsuba primitives (supports LLVM, CUDA, and Metal JIT variants):
  - `e_out`, `e_in` (24 x 16 x 24): hybrid-G2 single-scattering albedo via 2D R2
    low-discrepancy quadrature over Mitsuba's GGX VNDF.
  - `e_avg_out`, `e_avg_in` (24 x 16) and `ms_cdf_out`, `ms_cdf_in`
    (24 x 16 x 15): hemisphere averages and 16-bin CDFs over quantized slices.
  - `t_ms_out` (24 x 16): Heitz (2016) multi-scattering transmission fraction
    via a batched `dr.while_loop` random walk with bounce-1 continuation
    forcing and common random numbers across IOR.

Usage (after `source build/setpath.sh`):
  python hdmitsuba/materialx/generate_dielectric_lut.py
"""

from __future__ import annotations

import argparse
import pathlib
import re
import textwrap

import drjit as dr
import mitsuba as mi

_N_ETA, _N_ALPHA, _N_MU = 24, 16, 24
_CDF_BINS, _U16_MAX = 16, 65535
_ALPHA_ZERO_EPS, _CDF_UNIFORM_BLEND, _SS_QMC_SAMPLES = 1e-4, 0.01, 65536


def _ggx_stretched_cos(mu: mi.Float, alpha: mi.Float | float) -> mi.Float:
  m2 = dr.square(mu)
  return mu * dr.rsqrt(
      dr.maximum(dr.fma(dr.square(alpha), 1.0 - m2, m2), 1e-30)
  )


def _inv_u_mu(u_mu: mi.Float, alpha: mi.Float | float, is_in: bool) -> mi.Float:
  a2 = dr.square(alpha)
  if not is_in:
    u2 = dr.square(u_mu)
    mu = dr.sqrt((a2 * u2) / dr.maximum(1.0 - u2 + a2 * u2, 1e-30))
  else:
    lo = dr.zeros(mi.Float, dr.width(u_mu))
    hi = dr.ones(mi.Float, dr.width(u_mu))
    for _ in range(24):
      mid = 0.5 * (lo + hi)
      below = 0.5 * (_ggx_stretched_cos(mid, alpha) + mid) < u_mu
      lo = dr.select(below, mid, lo)
      hi = dr.select(below, hi, mid)
    mu = 0.5 * (lo + hi)
  mu_eps = 1e-6 * dr.maximum(alpha, _ALPHA_ZERO_EPS)
  return dr.select(u_mu <= 0.0, mu_eps, dr.select(u_mu >= 1.0, 1.0, mu))


def _quantize_u16(values: mi.Float) -> mi.UInt32:
  return mi.UInt32(dr.round(dr.clip(values, 0.0, 1.0) * _U16_MAX))


def _compute_directional_albedos(
    ns: list[float], alphas: list[float]
) -> tuple[mi.UInt32, mi.UInt32]:
  # Fixed-point uint32 plastic-constant R2 sequence (`floor(2^32 / g^{1,2})`).
  k = dr.arange(mi.UInt32, 1, _SS_QMC_SAMPLES + 1)
  q_u = mi.Point2f(
      mi.Float((k * 0xC13FA9A9 + 0x80000000) >> 8) * (1.0 / (1 << 24)),
      mi.Float((k * 0x91E10DA6 + 0x80000000) >> 8) * (1.0 / (1 << 24)),
  )
  idx = dr.arange(mi.UInt32, _N_MU * _SS_QMC_SAMPLES)
  im = idx // _SS_QMC_SAMPLES
  u_q = dr.gather(mi.Point2f, q_u, idx - im * _SS_QMC_SAMPLES)
  dr.eval(im, u_q)

  u_mu = dr.linspace(mi.Float, 0.0, 1.0, _N_MU)
  mu_idx = dr.arange(mi.UInt32, _N_MU)
  stride_eta = _N_ALPHA * _N_MU
  e_out = dr.zeros(mi.Float, _N_ETA * stride_eta)
  e_in = dr.zeros(mi.Float, _N_ETA * stride_eta)
  e0_out = (2.0 * u_mu) / (1.0 + u_mu)
  inv_q = 1.0 / _SS_QMC_SAMPLES

  for ia, alpha in enumerate(alphas):
    dr.scatter(e_out, e0_out, ia * _N_MU + mu_idx)
    alpha_f = dr.opaque(mi.Float, alpha)
    distr = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, alpha_f)
    for is_in, table, etas in (
        (False, e_out, [*ns, None]),
        (True, e_in, [*(1.0 / n for n in ns), None]),
    ):
      mus = _inv_u_mu(u_mu, alpha_f, is_in)
      if is_in:
        ch = _ggx_stretched_cos(mus, alpha_f)
        e0_in = dr.select(u_mu <= 0.0, 0.0, (2.0 * ch) / (1.0 + ch))
        dr.scatter(e_in, e0_in, ia * _N_MU + mu_idx)
      mu = dr.gather(mi.Float, mus, im)
      wi = mi.Vector3f(dr.safe_sqrt(1.0 - dr.square(mu)), 0.0, mu)
      h, _ = distr.sample(wi, u_q)
      g1_i = distr.smith_g1(wi, h)
      wo_r = mi.reflect(wi, h)
      g1_or = distr.smith_g1(wo_r, h)
      g2_r = g1_or / dr.maximum(dr.fma(g1_or, 1.0 - g1_i, g1_i), 1e-7)
      cos_ih = dr.dot(wi, h)
      dr.eval(h, wo_r, g2_r, cos_ih)
      for ie, eta in enumerate(etas, start=1):
        if eta is None:
          val = dr.select(wo_r.z > 0.0, g2_r, 0.0)
        else:
          f, cos_t, eta_it, eta_ti = mi.fresnel(
              cos_ih, dr.opaque(mi.Float, eta)
          )
          f = dr.select((cos_t == 0.0) & (eta_it < 1.0), 1.0, f)
          wo_t = mi.refract(wi, h, cos_t, eta_ti)
          val = dr.select(wo_r.z > 0.0, f * g2_r, 0.0) + dr.select(
              (f < 1.0) & (wo_t.z < 0.0),
              (1.0 - f) * distr.smith_g1(wo_t, h),
              0.0,
          )
        avg = dr.block_sum(val, _SS_QMC_SAMPLES) * inv_q
        dr.scatter(
            table,
            avg,
            dr.opaque(mi.UInt32, ie * stride_eta + ia * _N_MU) + mu_idx,
        )
    dr.eval(e_out, e_in)
  return _quantize_u16(e_out), _quantize_u16(e_in)


def _compute_avg_and_cdf(
    table_q: mi.UInt32, alphas: list[float], is_in: bool
) -> tuple[mi.UInt32, mi.UInt32]:
  table_f = mi.Float(table_q) * (1.0 / _U16_MAX)
  alphas_dr = mi.Float(alphas)
  n_knots = _CDF_BINS - 1
  n_sub = 64

  def eval_lut(ie: mi.UInt32, ia: mi.UInt32, u: mi.Float) -> mi.Float:
    sc = dr.clip(u, 0.0, 1.0) * (_N_MU - 1)
    i0 = dr.minimum(mi.UInt32(sc), _N_MU - 2)
    base = (ie * _N_ALPHA + ia) * _N_MU + i0
    return dr.lerp(
        dr.gather(mi.Float, table_f, base),
        dr.gather(mi.Float, table_f, base + 1),
        sc - mi.Float(i0),
    )

  # Precompute `mu` knot edges for all `ia = 0.._N_ALPHA-1` in one launch.
  k_idx = dr.arange(mi.UInt32, _N_ALPHA * _N_MU)
  k_ia = k_idx // _N_MU
  k_im = k_idx - k_ia * _N_MU
  k_u = mi.Float(k_im) * (1.0 / (_N_MU - 1))
  knots_mu = dr.select(
      k_im == 0,
      0.0,
      _inv_u_mu(k_u, dr.gather(mi.Float, alphas_dr, k_ia), is_in),
  )

  # Hemisphere averages: piecewise midpoint quadrature on `u_mu` intervals.
  n_seg = _N_MU - 1
  q_per_cell = n_seg * n_sub
  q_idx = dr.arange(mi.UInt32, _N_ETA * _N_ALPHA * q_per_cell)
  cell = q_idx // q_per_cell
  rem = q_idx - cell * q_per_cell
  ie, ia = cell // _N_ALPHA, cell % _N_ALPHA
  seg, sub = rem // n_sub, rem % n_sub
  k_base = ia * _N_MU + seg
  mu0 = dr.gather(mi.Float, knots_mu, k_base)
  dmu = dr.gather(mi.Float, knots_mu, k_base + 1) - mu0
  mu_q = mu0 + dmu * ((mi.Float(sub) + 0.5) * (1.0 / n_sub))
  ch_q = _ggx_stretched_cos(mu_q, dr.gather(mi.Float, alphas_dr, ia))
  u_q = 0.5 * (ch_q + mu_q) if is_in else ch_q
  e_avg = dr.block_sum(
      eval_lut(ie, ia, u_q) * mu_q * dmu * (2.0 / n_sub), q_per_cell
  )
  e_avg = dr.select(
      (dr.arange(mi.UInt32, _N_ETA * _N_ALPHA) % _N_ALPHA) == 0, 1.0, e_avg
  )

  # 16-bin importance-sampling CDFs over uniform `mu` (1% uniform blend).
  b_per_cell = _CDF_BINS * n_sub
  b_idx = dr.arange(mi.UInt32, _N_ETA * _N_ALPHA * b_per_cell)
  b_cell = b_idx // b_per_cell
  b_rem = b_idx - b_cell * b_per_cell
  b_ie, b_ia = b_cell // _N_ALPHA, b_cell % _N_ALPHA
  b_ia_eff = dr.select(b_ia == 0, 1, b_ia)
  mu_b = (mi.Float(b_rem) + 0.5) * (1.0 / b_per_cell)
  ch_b = _ggx_stretched_cos(mu_b, dr.gather(mi.Float, alphas_dr, b_ia_eff))
  u_b = 0.5 * (ch_b + mu_b) if is_in else ch_b
  masses = dr.block_sum(
      dr.maximum(1.0 - eval_lut(b_ie, b_ia_eff, u_b), 0.0) * mu_b, n_sub
  )
  tot = dr.gather(
      mi.Float,
      dr.block_sum(masses, _CDF_BINS),
      dr.arange(mi.UInt32, _N_ETA * _N_ALPHA * _CDF_BINS) // _CDF_BINS,
  )
  probs = dr.select(
      tot > 0.0,
      dr.fma(
          1.0 - _CDF_UNIFORM_BLEND,
          masses / dr.maximum(tot, 1e-30),
          _CDF_UNIFORM_BLEND / _CDF_BINS,
      ),
      1.0 / _CDF_BINS,
  )
  cdf_all = dr.block_prefix_sum(probs, _CDF_BINS, exclusive=False)
  c_idx = dr.arange(mi.UInt32, _N_ETA * _N_ALPHA * n_knots)
  c_cell, c_k = c_idx // n_knots, c_idx % n_knots
  cdfs = _quantize_u16(dr.gather(mi.Float, cdf_all, c_cell * _CDF_BINS + c_k))
  return _quantize_u16(e_avg), cdfs


def _compute_t_ms(
    ns: list[float],
    alphas: list[float],
    e_avg_out_q: mi.UInt32,
    e_avg_in_q: mi.UInt32,
    base_rays: int,
    batch_rays: int,
) -> mi.UInt32:
  m = len(ns)
  ns_dr = mi.Float(ns)
  ie_interior = dr.arange(mi.UInt32, 1, _N_ETA - 1)
  e_ao = mi.Float(e_avg_out_q) * (1.0 / _U16_MAX)
  e_ai = mi.Float(e_avg_in_q) * (1.0 / _U16_MAX)
  t_ms = dr.zeros(mi.Float, _N_ETA * _N_ALPHA)
  dr.scatter(t_ms, mi.Float(1.0), dr.arange(mi.UInt32, _N_ALPHA))

  for ia in range(1, _N_ALPHA):
    alpha_f = dr.opaque(mi.Float, alphas[ia])
    alpha2 = dr.square(alpha_f)
    distr = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, alpha_f)
    rays_per_ie = base_rays * ((16, 8, 4, 4)[ia - 1] if ia <= 4 else 1)
    sum_done = dr.zeros(mi.Float, m)
    sum_down = dr.zeros(mi.Float, m)

    for b in range((rays_per_ie + batch_rays - 1) // batch_rays):
      n_b = min(batch_rays, rays_per_ie - b * batch_rays)
      idx = dr.arange(mi.UInt32, m * n_b)
      ie_idx = idx // n_b
      local = idx - ie_idx * n_b
      n_arr = dr.gather(mi.Float, ns_dr, ie_idx)

      # Common random numbers across `ie` keep `t_ms_out` smooth in IOR.
      rng = mi.PCG32(
          initstate=dr.opaque(mi.UInt64, 1000 + ia * 97 + b * 1000003),
          initseq=mi.UInt64(local) + 1,
      )
      cos_i = dr.clip(
          (mi.Float(local) + rng.next_float32())
          * dr.opaque(mi.Float, 1.0 / n_b),
          1e-6,
          1.0,
      )
      d0 = mi.Vector3f(dr.safe_sqrt(1.0 - dr.square(cos_i)), 0.0, -cos_i)

      def body(d, c1, outside, active, escaped_down, w, step, rng):
        away = dr.select(outside, d.z > 0.0, d.z < 0.0)
        h_cdf = dr.select(outside, c1, 1.0 - c1)
        c2 = dr.maximum(dr.square(d.z), 1e-12)
        lam = 0.5 * (dr.sqrt(1.0 + alpha2 * (1.0 - c2) / c2) - 1.0)
        u_h = dr.clip(rng.next_float32(), 1e-7, 1.0 - 1e-7)
        esc_p = dr.select(
            lam > 1e-7, dr.power(dr.maximum(h_cdf, 1e-12), lam), 1.0
        )

        # Force bounce 1 -> bounce >= 2 analytically to cut low-alpha variance.
        is_s1 = step == 1
        p_cont = dr.select(away, 1.0 - esc_p, 1.0)
        w = dr.select(is_s1, w * p_cont, w)
        active = dr.select(is_s1, active & (p_cont > 1e-12), active)
        u_h = dr.select(
            is_s1 & away, dr.clip(esc_p + p_cont * u_h, 1e-7, 1.0 - 1e-7), u_h
        )

        esc = (step >= 2) & active & away & (u_h < esc_p)
        escaped_down = dr.select(esc, ~outside, escaped_down)
        active = active & ~esc

        u_pow = dr.maximum(u_h, 1e-12)
        h_next = dr.clip(
            dr.select(
                away,
                h_cdf / dr.power(u_pow, dr.rcp(dr.maximum(lam, 1e-7))),
                h_cdf * dr.power(u_pow, dr.rcp(1.0 + lam)),
            ),
            1e-7,
            1.0 - 1e-7,
        )
        c1 = dr.select(active, dr.select(outside, h_next, 1.0 - h_next), c1)

        wi_s = mi.Vector3f(-d.x, -d.y, dr.select(outside, -d.z, d.z))
        wi_s = dr.select(
            wi_s.z > -0.999999, wi_s, mi.Vector3f(1e-3, 0.0, -0.999999)
        )
        h_s, _ = distr.sample(
            wi_s, mi.Point2f(rng.next_float32(), rng.next_float32())
        )
        f, cos_t, eta_it, eta_ti = mi.fresnel(
            dr.dot(wi_s, h_s), dr.select(outside, n_arr, dr.rcp(n_arr))
        )
        f = dr.select((cos_t == 0.0) & (eta_it < 1.0), 1.0, f)
        do_refl = rng.next_float32() < f
        d_s = dr.select(
            do_refl, mi.reflect(wi_s, h_s), mi.refract(wi_s, h_s, cos_t, eta_ti)
        )
        d = dr.select(
            active,
            mi.Vector3f(d_s.x, d_s.y, dr.select(outside, d_s.z, -d_s.z)),
            d,
        )
        outside = dr.select(active & ~do_refl, ~outside, outside)
        return d, c1, outside, active, escaped_down, w, step + 1, rng

      _, _, _, active, escaped_down, w, _, _ = dr.while_loop(
          state=(
              d0,
              mi.Float(1.0),
              mi.Bool(True),
              mi.Bool(True),
              mi.Bool(False),
              2.0 * cos_i,
              mi.UInt32(0),
              rng,
          ),
          cond=lambda _d, _c, _o, a, _e, _w, s, _r: a & (s < 64),
          body=body,
      )
      sum_done += dr.block_sum(dr.select(~active, w, 0.0), n_b)
      sum_down += dr.block_sum(dr.select((~active) & escaped_down, w, 0.0), n_b)
      dr.eval(sum_done, sum_down)

    cell_idx = ie_interior * _N_ALPHA + ia
    miss_in = dr.maximum(1.0 - dr.gather(mi.Float, e_ai, cell_idx), 0.0)
    miss_out = dr.maximum(1.0 - dr.gather(mi.Float, e_ao, cell_idx), 1e-9)
    cap = dr.minimum(1.0, dr.square(ns_dr) * miss_in / miss_out)
    vals = dr.clip(sum_down / dr.maximum(sum_done, 1e-30), 0.0, cap)
    dr.scatter(t_ms, vals, cell_idx)
    if ia == 1:
      dr.scatter(t_ms, vals, ie_interior * _N_ALPHA)

  return _quantize_u16(t_ms)


def _ensure_strict_cdf(knots: list[int]) -> list[int]:
  n_knots = _CDF_BINS - 1
  for base in range(0, len(knots), n_knots):
    for k in range(n_knots):
      lo = 1 if k == 0 else knots[base + k - 1] + 1
      knots[base + k] = min(max(knots[base + k], lo), _U16_MAX - (n_knots - k))
  return knots


def _format_sections(sections: list[tuple[str, list[int]]]) -> str:
  blocks = [
      f'    // {label} ({len(vals)})\n'
      + textwrap.fill(
          ' '.join(f'{v},' for v in vals),
          width=80,
          initial_indent='    ',
          subsequent_indent='    ',
          break_on_hyphens=False,
      )
      for label, vals in sections
  ]
  return '\n'.join(blocks).rstrip(',')


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--output',
      type=pathlib.Path,
      default=pathlib.Path(__file__).with_name('dielectric_lut.h'),
      help='Header containing `kDielectricLutData` to update in place.',
  )
  parser.add_argument(
      '--variant',
      default=None,
      help='Mitsuba JIT variant (default: fastest available GPU/LLVM variant).',
  )
  parser.add_argument('--base-rays', type=int, default=2_000_000)
  parser.add_argument('--batch-rays', type=int, default=1_000_000)
  args = parser.parse_args()

  if args.variant is not None:
    mi.set_variant(args.variant)
  else:
    available = set(mi.variants())
    for candidate in (
        'cuda_rgb',
        'cuda_ad_rgb',
        'metal_rgb',
        'metal_ad_rgb',
        'llvm_rgb',
        'llvm_ad_rgb',
    ):
      if candidate in available:
        mi.set_variant(candidate)
        break
    else:
      raise RuntimeError(f'No supported JIT variant in {sorted(available)}')
  ns = [
      (1.0 + u * u) / (1.0 - u * u)
      for u in (ie / (_N_ETA - 1) for ie in range(1, _N_ETA - 1))
  ]
  alphas = [
      _ALPHA_ZERO_EPS if ia == 0 else (u / (2.0 - u))
      for ia, u in enumerate(ia / (_N_ALPHA - 1) for ia in range(_N_ALPHA))
  ]

  e_out_q, e_in_q = _compute_directional_albedos(ns, alphas)
  e_avg_out_q, cdf_out_q = _compute_avg_and_cdf(e_out_q, alphas, is_in=False)
  e_avg_in_q, cdf_in_q = _compute_avg_and_cdf(e_in_q, alphas, is_in=True)
  t_ms_q = _compute_t_ms(
      ns, alphas, e_avg_out_q, e_avg_in_q, args.base_rays, args.batch_rays
  )
  dr.eval(e_out_q, e_in_q, e_avg_out_q, e_avg_in_q, t_ms_q, cdf_out_q, cdf_in_q)

  body = _format_sections([
      ('e_out', list(e_out_q)),
      ('e_in', list(e_in_q)),
      ('e_avg_out', list(e_avg_out_q)),
      ('e_avg_in', list(e_avg_in_q)),
      ('t_ms_out', list(t_ms_q)),
      ('ms_cdf_out', _ensure_strict_cdf(list(cdf_out_q))),
      ('ms_cdf_in', _ensure_strict_cdf(list(cdf_in_q))),
  ])
  src = args.output.read_text(encoding='utf-8')
  updated, n_sub = re.subn(
      r'(kDielectricLutData\[kDielectricLutSize\] = \{\n).*?(\};)',
      lambda m: m.group(1) + body + m.group(2),
      src,
      count=1,
      flags=re.DOTALL,
  )
  if n_sub != 1:
    raise RuntimeError(f'kDielectricLutData array not found in {args.output}')
  args.output.write_text(updated, encoding='utf-8')


if __name__ == '__main__':
  main()
