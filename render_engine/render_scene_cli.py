#!/usr/bin/env python3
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

"""Simple CLI that renders a fixed USD scene using Mitsuba."""

from __future__ import annotations

import argparse
import os

import drjit as dr
import mitsuba as mi
from pxr import Tf
from pxr import Trace
from pxr import Usd

import usd_render

_DEFAULT_FRAME = 'default'


def _parse_frame(value: str) -> str | float:
  """Parses the --frame argument.

  Args:
    value: Either 'default' (case-insensitive) or a numeric time code.

  Returns:
    The string 'default' or the time code as a float.
  """
  if value.lower() == _DEFAULT_FRAME:
    return _DEFAULT_FRAME
  try:
    return float(value)
  except ValueError:
    raise argparse.ArgumentTypeError(
        f"invalid frame {value!r}: expected a number or '{_DEFAULT_FRAME}'"
    ) from None


def _resolve_time_code(
    stage: Usd.Stage, frame: str | float | None
) -> Usd.TimeCode:
  """Resolves the time code at which to render the stage.

  Args:
    stage: The USD stage to render.
    frame: The parsed --frame argument. None selects the stage's start time
      code if the stage has an authored time code range, and the default time
      code otherwise. 'default' always selects the default time code.

  Returns:
    The time code to render at.
  """
  if frame is None:
    if stage.HasAuthoredTimeCodeRange():
      return Usd.TimeCode(stage.GetStartTimeCode())
    return Usd.TimeCode.Default()
  if frame == _DEFAULT_FRAME:
    return Usd.TimeCode.Default()
  return Usd.TimeCode(frame)


def main() -> None:
  parser = argparse.ArgumentParser(
      description='Simple CLI that renders a fixed scene.'
  )
  parser.add_argument(
      '--scene',
      required=True,
      help='Scene path (e.g. .usd file).',
  )
  parser.add_argument(
      '--renderer',
      default='HdMitsubaRendererPlugin',
      help='Renderer plugin name.',
  )
  parser.add_argument(
      '--extension',
      default='exr',
      help='Image extension.',
  )
  parser.add_argument(
      '--camera_path',
      default=None,
      help='Camera path.',
  )
  parser.add_argument(
      '--variant',
      default=None,
      help='Mitsuba variant (auto-selected if not set).',
  )
  parser.add_argument(
      '--output',
      default=None,
      help=(
          'Output image path. If not set, writes to'
          ' /tmp/<scene_name>_<renderer>.<extension>.'
      ),
  )
  parser.add_argument(
      '--frame',
      type=_parse_frame,
      default=None,
      help=(
          'Time code to render, or "default" for UsdTimeCode::Default(). If'
          ' not set, uses the stage start time code if the stage has an'
          ' authored time code range, and the default time code otherwise.'
      ),
  )
  parser.add_argument(
      '--width',
      type=int,
      default=512,
      help='Image width in pixels.',
  )
  parser.add_argument(
      '--spp',
      type=int,
      default=None,
      help='Samples per pixel. If not set, uses default.',
  )
  parser.add_argument(
      '--seed',
      type=int,
      default=None,
      help='Random seed for rendering. If not set, uses default.',
  )
  parser.add_argument(
      '--profile',
      action='store_true',
      help='Enable USD tracing and output to <output_path>.trace.json.',
  )
  parser.add_argument(
      '--drjit_log',
      default=None,
      help='Dr.Jit log level (disable, error, warn, info, debug, trace).',
  )
  parser.add_argument(
      '--mitsuba_log',
      default=None,
      help='Mitsuba log level (disable, error, warn, info, debug, trace).',
  )

  args = parser.parse_args()

  for name, log_enum, set_log_level, level_name in (
      ('Dr.Jit', dr.LogLevel, dr.set_log_level, args.drjit_log),
      ('Mitsuba', mi.LogLevel, mi.set_log_level, args.mitsuba_log),
  ):
    if not level_name:
      continue
    log_level = getattr(log_enum, level_name.capitalize(), None)
    if log_level is not None:
      set_log_level(log_level)
    else:
      Tf.Warn(f'Unknown {name} log level: {level_name}')

  if args.profile:
    Trace.Collector().enabled = True
    Trace.Collector().pythonTracingEnabled = True

  mi.set_variant(*([args.variant] if args.variant else mi.variants()))

  stage = Usd.Stage.Open(args.scene)

  overrides: dict[str, object] = {'mitsuba:variant': mi.variant()}
  if args.spp is not None:
    overrides['mitsuba:sampler:sample_count'] = args.spp
  if args.seed is not None:
    overrides['mitsuba:seed'] = args.seed

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id=args.renderer,
      width=args.width,
      camera_path=args.camera_path,
      overrides=overrides,
  )
  time_code = _resolve_time_code(stage, args.frame)
  print(f'Rendering at time code {time_code}')
  outputs = engine.render(time_code=time_code)

  dr.sync_thread()
  image = outputs['color']
  output_path = args.output
  if not output_path:
    scene_name = os.path.splitext(os.path.basename(args.scene))[0]
    output_path = f'/tmp/{scene_name}_{args.renderer}.{args.extension}'

  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  ext = os.path.splitext(output_path)[1].lower().lstrip('.')
  bmp = mi.Bitmap(image)
  if ext in ['png', 'jpg', 'jpeg']:
    bmp = bmp.convert(component_format=mi.Bitmap.UInt8, srgb_gamma=True)
  bmp.write(output_path)

  if args.profile:
    Trace.Collector().enabled = False
    reporter = Trace.Reporter.globalReporter
    reporter.UpdateTraceTrees()
    trace_path = output_path + '.trace.json'
    reporter.ReportChromeTracingToFile(trace_path)
    print(f'USD Trace written to {trace_path}')


if __name__ == '__main__':
  main()
