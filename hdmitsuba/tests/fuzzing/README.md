# Fuzzing tests

This folder contains state-transition fuzz tests for the Hydra delegate, aimed
at catching incremental-update and state-management bugs. Tests use one of two
helpers in [`fuzz_helpers.py`](fuzz_helpers.py):

*   `fuzz_helpers.assert_mutation_matches_offline`: opens an on-disk test scene
    (reloading its root layer on teardown so edits never leak between tests),
    renders the initial state with both `hdMitsuba` and offline `usd_mitsuba`,
    and applies a sequence of live stage mutations without recreating
    `RenderEngine`, asserting parity and visible change after each step.
*   `fuzz_helpers.LiveUpdateHarness`: drives in-memory or on-disk stages across
    multi-step `mitsuba:*` plugin spec transitions, verifying 3-way parity
    (`live_hd` vs. a fresh `RenderEngine` vs. offline `usd_mitsuba`) after every
    step.

The tests are grouped into modules by domain:

*   `test_transforms_and_hierarchy.py`: xform chains, hierarchy edits, prim
    insertion/lifecycle, and compound multi-domain stress edits.
*   `test_geometry.py`: meshes, normals/extents, `doubleSided` emitters,
    subdivision surfaces, `GeomSubset` bindings, `BasisCurves`, and Gaussian
    splats.
*   `test_materials.py`: `UsdPreviewSurface` parameters, material
    rebind/unbind, Mitsuba checkerboard/bitmap UV transforms, `NodeGraph` edits,
    displacement, and texture fallback.
*   `test_lights.py`: sphere/point, rect, disk, distant, dome/envmap, and
    shaped spot lights, dynamic light insertion/replacement, and multi-light
    updates.
*   `test_cameras_and_settings.py`: camera transforms, projection/aperture/clip
    edits, camera switching, pixel filter transitions, and irradiancemeters.
*   `test_integrators_and_samplers.py`: surface/volumetric integrators, nested
    AOV/direct/ptracer/stokes/moment/volpath transitions, samplers, kernel
    freezing, RGBA/depth AOVs, and interactive accumulation resets.
*   `test_sensor_specs.py`: `mitsuba:sensor:*` projective/thinlens/orthographic
    overrides, `radiancemeter`/`distant`/`irradiancemeter` meters, reconstruction
    filters, per-camera samplers, and dynamic crop windows.
*   `test_emitter_specs.py`: `mitsuba:emitter:*` point/spot/projector/d65,
    directional bbox expansion, constant/envmap/sunsky, `sampling_weight` PMF,
    area/`directionalarea`/color temperature, shape-attached emitter lifecycles,
    IES shaping profiles, and `portal` emitters.
*   `test_media_and_volumes.py`: homogeneous/heterogeneous participating media,
    `UsdShade` volume materials, `gridvolume`/`constvolume`, phase function
    transitions, and sensor medium immersion.
*   `test_bsdf_and_shape_specs.py`: inline Mitsuba BSDF plugins, wrapper BSDFs
    and filtered bitmaps, `GeomSubset` inline overrides, non-uniform implicit
    shape instancing, curves hair shaders, `PointInstancer`, prim lifecycle /
    `SdfPath` reuse, and compound multi-plugin stress edits.
*   `test_custom_plugins.py`: custom Python Mitsuba integrators, sensors
    (fisheye and pose-tensor trajectory), BSDFs, filtered textures, emitters,
    and phase functions.

These tests are excluded from the default `pytest` run via `norecursedirs` in
`pyproject.toml` because of their runtime. Run them explicitly with:

```sh
pytest hdmitsuba/tests/fuzzing/
```
