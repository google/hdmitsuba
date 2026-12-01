# Fuzzing tests

This folder contains state-transition fuzz tests for the Hydra delegate, aimed
at catching incremental-update and state-management bugs. Each test follows the
same pattern via
[`fuzz_helpers.assert_mutation_matches_offline`](fuzz_helpers.py):

1. Open a test scene (reloading its root layer on teardown so edits never leak
   between tests) and configure a `RenderEngine` backed by
   `HdMitsubaRendererPlugin`.
2. Render the initial scene with both `hdMitsuba` and the offline `usd_mitsuba`
   translator (`test_helpers.assert_hydra_equal_to_offline`) and assert parity.
3. Apply one or more live mutations to the stage without recreating the
   `RenderEngine`.
4. Render again after each step via both code paths, assert Hydra-vs-offline
   parity, and assert that the mutation visibly changed the render where
   expected.

The tests are grouped into parametrized modules by domain:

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

These tests are excluded from the default `pytest` run via `norecursedirs` in
`pyproject.toml` because of their runtime. Run them explicitly with:

```sh
pytest hdmitsuba/tests/fuzzing/
```
