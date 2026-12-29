# hdMitsuba User Guide: Supported Features & Render Settings

This document provides an overview of the USD features supported by `hdMitsuba`, custom render settings, and how to author USD scenes for rendering with Mitsuba 3. Most features are covered by unit tests, so the `test_assets` folder is also a good reference.

## 1. Supported USD Features

`hdMitsuba` translates many standard USD concepts into Mitsuba equivalents. We are continuously expanding the supported feature set, currently we support:

### Geometry & Animation
*   **Meshes**: Flat meshes, subdivision surfaces (Catmull-Clark), and deforming geometry (such as UsdSkel skinning and blend shapes). Subdivision surfaces are evaluated at a fixed subdivision level before rendering (no on-the-fly or adaptive tessellation). The subdivision level can be overridden per mesh by authoring the `primvars:mitsuba:subdivision_level` (int) primvar. Creases, corners, and hole faces (`holeIndices`) are supported, the latter also on meshes that are not subdivided.
*   **Curves**: Linear and cubic (`bspline` and `catmullRom`, with `nonperiodic` and `pinned` wrap modes) `BasisCurves` (translated to Mitsuba curve shapes), including UsdSkel skinning and blend shapes. USD supports additional curve types (e.g., Bezier) which Mitsuba itself currently does not support.
*   **Implicit Surfaces**: Spheres and cylinders are rendered as exact native Mitsuba shapes (cylinders as a `cylinder` with two `disk` caps), including under non-uniform scaling, which is handled by wrapping them in a Mitsuba instance. Since Mitsuba has no tapered cylinder, a cylinder with differing `radiusTop` and `radiusBottom` is rendered with its bottom radius. Displacement is not supported on these shapes. Cubes, planes, cones, and capsules are tessellated. Set the environment variable `HDMITSUBA_TESSELLATE_IMPLICIT_SURFACES=1` to tessellate spheres and cylinders as well.
*   **Points**: `Points` prims are rendered as a sphere per point (using a single Mitsuba `ellipsoids` shape), with a diameter given by their constant or per-point `widths` (1 if not authored). Without a bound material, they use their constant or per-point `displayColor`. Primvar readers, emission, and displacement are not supported on points.
*   **Ray Visibility**: Meshes, implicit surfaces, points, and curves can be hidden from specific ray types with the constant `primvars:mitsuba:visibility` (string or token) primvar, which is inherited by descendant prims and maps to the Mitsuba shape `visibility` property: `"all"` (default), `"primary"` (camera rays only, e.g., for a skydome sphere that must not occlude the sun or dome light), `"secondary"` (all but camera rays: invisible to the camera, but still casting shadows and appearing in reflections and indirect lighting), or `"hidden"`. Mitsuba only distinguishes camera rays from all other rays, so shadow and indirect rays cannot be hidden separately, and rays continuing through perfectly specular (delta) BSDFs keep the camera class. Renderer-specific attributes (e.g., `primvars:glimpse:visibility:shadow`) are not translated. Gaussian splats and volumes do not support this primvar.
*   **Instancing**: Full support for USD point instancers and instanced geometry references. Note that Mitsuba's instances cannot be light sources currently.
*   **Displacement Mapping**: Fully supports displacement mapping. The delegate evaluates displacement textures connected to `mitsuba:displacement` or standard USD displacement terminals, either directly or through a `UsdPreviewSurface`'s `inputs:displacement`. Scalar displacement values are used as-is as offsets along the vertex normal (there is no implicit 0.5 mid-level); remap them with `UsdUVTexture` `inputs:scale` and `inputs:bias`.

### Shading & Materials
*   **MaterialX Shading Networks**: Support for MaterialX surface, emissive,
    displacement, and pattern shading networks (via `outputs:mtlx:surface`,
    `outputs:mtlx:displacement`, or standard terminals; `outputs:mitsuba:*`
    still takes precedence):
    *   Surface BSDF closures, emission, and stochastic cutout opacity via
        `surface`, `surface_unlit`, `standard_surface`, `open_pbr_surface`,
        `gltf_pbr`, `disney_principled`, and `mix` (`surfaceshader`):
        *   BSDF lobes: `oren_nayar_diffuse_bsdf` (standard and energy-
            compensated), `burley_diffuse_bsdf`, `sheen_bsdf` (Conty-Kulla and
            Zeltner LTC), `translucent_bsdf`, `subsurface_bsdf` (diffuse
            approximation), `dielectric_bsdf` (`R`, `T`, `RT`, solid and
            `thin_walled`), `conductor_bsdf`, `generalized_schlick_bsdf` (`R`,
            `T`, `RT`, solid and `thin_walled`), `chiang_hair_bsdf`,
            Belcour-Barla Airy thin-film iridescence
            (`thinfilm_thickness`/`thinfilm_ior`, RGB and spectral),
            `retroreflective` specular reflection, and combinators `layer`,
            `mix`, `add`, and `multiply` (with per-lobe `normal`/`tangent`
            shading frames). VDF closures (volume absorption/scattering) are not
            supported yet.
        *   EDF closures: `uniform_edf`, `generalized_schlick_edf`,
            `conical_edf`, `measured_edf`, and EDF combinators `add`,
            `multiply`, `mix` (directional EDFs are approximated as diffuse
            `area` emission, and IES profiles on `measured_edf` are not
            supported).
    *   Displacement shaders: scalar (`displacement` float along the vertex
        normal) and tangent-space vector (`displacement` vector3 in
        `(dPdu, dPdv, N)` space, or an arbitrary orthonormal frame around `N`
        without `st`), plus `mix` (`displacementshader`) and `surfacematerial`
        `displacementshader` inputs. Procedural displacement graphs that do not
        read UVs work on meshes without `st`; displacement expressions can read
        object- and world-space positions/normals as well as mesh primvars
        (`geompropvalue` / `geomcolor`), while offsets are applied in object
        space (UV tangents are computed only for vector displacement).
    *   Custom MaterialX `.mtlx` node definitions
        (`info:implementationSource = "sourceAsset"`) are also supported if
        OpenUSD is built with MaterialX support.
    *   Procedural pattern graphs,
        math/vector/matrix/color/channel/compositing/logic nodes,
        `heighttonormal` and `bump` normal perturbation (following MaterialX
        1.39's `texcoord`-gradient `heighttonormal` specification; in
        displacement shaders, heights read from object-space intrinsics or
        primvars are constant and yield the unperturbed normal), 2D/3D
        procedural noises (`cellnoise2d`/`3d`, `noise2d`/`3d`,
        `worleynoise2d`/`3d`, `fractal2d`/`3d`, `unifiednoise2d`/`3d`; fractal
        noises evaluate at most 16 octaves), `flake2d`/`3d`, `randomfloat`,
        `randomcolor`, image textures (`image`, `tiledimage`,
        `triplanarprojection`), and geometric intrinsics
        (`geompropvalue` primvars and built-in `Pobject`/`Pworld`,
        `Nobject`/`Nworld`, `Tobject`/`Tworld`, `Bobject`/`Bworld`, `UV0`
        aliases, `geomcolor`, object/world positions, object/world/tangent
        normals, world/tangent tangents and bitangents, world view direction,
        and primary UVs; `Tobject`/`Bobject` warn and evaluate in world space,
        `color4`/`vector4` primvars read 3 channels from the mesh and take
        their 4th channel from `default`, and object-space positions/normals
        and primvars fall back to world space / default values on non-mesh
        shapes). Color value inputs and
        `color3`/`color4` images with a USD/MaterialX color space are converted
        to linear Rec.709 (images without an authored color space are treated as
        linear).
    *   Unsupported pattern nodes emit a warning and evaluate to their `in`
        input (or `0` if none). MaterialX `mtlx` material outputs
        (`mtlx:surface`, `mtlx:displacement`, `mtlx:volume`) take precedence
        over universal outputs even if the MaterialX shader cannot be
        translated (volume shaders are not supported yet and are ignored).
*   **UsdPreviewSurface**: Various USD preview surface parameters are mapped to Mitsuba's `principled` BSDF:
    *   `diffuseColor` (Base color)
    *   `roughness` (Specular roughness)
    *   `metallic` (Metalness)
    *   `specular` (Specular reflectance; constant only, a connected texture is ignored)
    *   `clearcoat` & `clearcoatRoughness`
    *   `opacity`, `opacityMode` & `opacityThreshold`: As per the specification, an `opacityThreshold` > 0 cuts out the surface where `opacity < opacityThreshold` and renders it fully visible elsewhere. Otherwise, the `presence` opacity mode fades the entire surface (`opacity` is the fraction of rays that hit it), and the default `transparent` mode maps to specular transmission (`spec_trans = 1 - opacity`), which keeps the specular response. Cutouts and presence use a Mitsuba `mask` BSDF, which shadow rays of the `path` integrator pass through as well, but which does not mask the emission of emissive materials. All three modes support constant and textured (or primvar reader) opacities.
    *   `ior` (Index of refraction; constant only, a connected texture is ignored)
    *   `normal` (Normal mapping; expects tangent-space normals in `[-1, 1]` as per the [UsdPreviewSurface spec](https://openusd.org/release/spec_usdpreviewsurface.html#preview-surface), i.e. 8-bit textures need `scale = (2, 2, 2, 1)`, `bias = (-1, -1, -1, 0)` and `sourceColorSpace = "raw"`)
*   **UsdUVTexture**: `inputs:scale` and `inputs:bias` are applied (`texture * scale + bias`), including to `inputs:fallback`. Scaled or biased textures are wrapped in a Mitsuba `math` texture, which does not support bump mapping (`mitsuba_bumpmap`), emissive textures with the `ptracer` integrator, or per-channel scale/bias on color inputs in spectral variants. UDIM textures (`<UDIM>` file names) are not supported and use the fallback color. Set the environment variable `TF_DEBUG=HDMITSUBA_MATERIAL` to log ignored textures.
*   **Image Formats**: Textures (in MaterialX, `UsdUVTexture`, native Mitsuba shaders, and lights) support Mitsuba's built-in formats (EXR, PNG, JPEG, HDR/RGBE, PFM, PPM, TGA, BMP) and fall back to OpenUSD's `HioImage` plugins for additional formats (such as TIFF, `.tx`, or AVIF when supported by the OpenUSD build's Hio plugins).
*   **Native Mitsuba BSDFs & Textures**: We support embedding native Mitsuba BSDFs and textures as custom USD shader prims. This allows accessing all of Mitsuba's built-in BSDFs. Examples for this are provided in `test_assets/materials`. Parameters that take a Mitsuba vector instead of a color (e.g., `value` of `mitsuba_rawconstant`) must be authored as `vector3f`, `point3f`, or `normal3f` inputs. Note that USD natively allows specifying both a generic preview surface and a renderer-specific material. hdMitsuba will automatically use the shader that is connected to `outputs:mitsuba:surface`, if available. 
*   **Primvar Readers**: `UsdPrimvarReader_*` shaders (`float`, `int`, `float2`, `float3`, `float4`, `normal`, `point`, and `vector`) connected to UsdPreviewSurface inputs or native Mitsuba shaders read mesh primvars of any interpolation as Mitsuba `mesh_attribute` textures. They return the authored primvar values, in object space. Their `fallback` input is not supported (missing primvars read as zero), and they are not supported in displacement and volume shaders.
*   **Fallback Shading (displayColor)**: If a mesh has no bound material (or its bound material yields neither a BSDF nor an emitter), the delegate automatically maps the USD `displayColor` attribute to a fallback `diffuse` BSDF with its `reflectance` bound to the color.

### Lights & Camera
*   **Light Types**: Sphere lights, point lights, spot lights, rectangle lights, distant lights, dome lights (for HDR environment map backgrounds), and portal lights (`PortalLight`). Portal lights translate to Mitsuba's `portal` emitter using `inputs:width`, `inputs:height`, and their world transform (transmitting along `-Z`). Because Mitsuba supports at most one environment emitter per scene, all active, visible `PortalLight` prims guide the active dome light (ignoring `DomeLight`'s `portals` relationship); emission and `mitsuba:visibility` attributes are ignored. IES profiles (`UsdLuxShapingAPI` `inputs:shaping:ies:*`, Type C) are supported on sphere, point, rectangle, disk, and mesh lights. Mesh lights (`MeshLightAPI`) honor `inputs:normalize`, dividing their emission by the world-space surface area of the (subdivided and displaced) mesh. As OpenUSD doesn't define the profile orientation, it follows hdEmbree: `theta = 0` along the light's -Z axis (its emission direction), and `phi = 0` along its -X axis, increasing towards -Y. Standard USDLux area lights (`SphereLight` when not point, `RectLight`, `DiskLight`) default to `"secondary"` ray visibility (invisible to primary camera rays while still illuminating the scene and reflecting in secondary rays). Ray visibility on area lights and dome lights can be controlled by setting the `mitsuba:visibility` (string or token) attribute (`"all"`, `"primary"`, `"secondary"`, `"hidden"`). Supported USD lights and geometry prims (`Mesh`, `Sphere`, `Cylinder`, `Cube`, `Plane`, and `BasisCurves`) can customize or attach native Mitsuba emitters via `mitsuba:emitter:*` attributes (emitters are not supported on `Points` or instanced prototypes), and area lights and those geometry prims (including instanced prototypes, excluding `Points`) support shape-level overrides via `mitsuba:shape:*` attributes.
*   **Cameras & Custom Sensors**:
    *   Supports standard perspective and orthographic cameras (`projection =
        "perspective"` or `"orthographic"`) with horizontal/vertical aperture
        offsets, and thin-lens depth of field (`thinlens`) on perspective
        cameras whenever both `fStop` and `focusDistance` are positive
        (`aperture_radius = 0.5 * focalLength_scene_units / fStop`).
        Orthographic cameras (including `mitsuba:sensor:type = "orthographic"`)
        map `horizontalAperture` (in tenths of a scene unit, per OpenUSD) to the
        horizontal scene-space view width and derive height from the film aspect
        ratio with square pixels (ignoring `verticalAperture` when a resolution
        is set).
    *   **Custom Sensor Plugins (`mitsuba:sensor:*`)**: Customize the Mitsuba
        sensor backend and any flat or nested sensor properties on a `Camera`
        prim (e.g., `mitsuba:sensor:type = "perspective"`, `"thinlens"`,
        `"orthographic"`, `"radiancemeter"`, `"distant"`, or
        `"irradiancemeter"`, along with parameters such as `mitsuba:sensor:fov`,
        `mitsuba:sensor:fov_axis`, `mitsuba:sensor:aperture_radius`,
        `mitsuba:sensor:focus_distance`, or spectral response
        `mitsuba:sensor:srf:*`). Sensor transforms always come from USD
        `xformOp`s (`to_world`, `direction`, and `origin` on `mitsuba:sensor:*`
        are ignored with a warning). Single-pixel sensors (`radiancemeter`,
        `distant`) use a `1x1` film and tile their output across larger Hydra
        render buffers.
    *   **Film & Pixel Filter (`mitsuba:sensor:film:*`)**: Customize the film
        and nested reconstruction filter on a `Camera` prim (e.g.,
        `mitsuba:sensor:film:rfilter:type = "gaussian"`,
        `mitsuba:sensor:film:rfilter:stddev`,
        `mitsuba:sensor:film:sample_border`, `mitsuba:sensor:film:pixel_format`,
        or `mitsuba:sensor:film:crop_*`). Interactive progressive mode and
        denoising override the reconstruction filter with `box`. In `hdMitsuba`,
        film `width` and `height` always follow the Hydra render buffer
        dimensions (with a warning if overridden differently).
    *   **Per-Camera Sampler (`mitsuba:sensor:sampler:*`)**: Override the global
        `RenderSettings` sampler for an individual `Camera` prim (e.g.,
        `mitsuba:sensor:sampler:type`, `mitsuba:sensor:sampler:sample_count`).
    *   **Surface Sensors**: Attach a surface sensor (e.g., `irradiancemeter`)
        to a geometry prim by setting `mitsuba:sensor:shape` (string or token)
        on the `Camera` prim. This allows measuring light hitting that specific
        surface (e.g., for irradiance mapping). An example is provided in
        `test_assets/shapes`.
*   **Motion Blur**: Transformation motion blur is supported for cameras, non-area lights (point, spot, distant, and dome lights), and geometry (meshes, implicit surfaces, and point instancers, wrapped in Mitsuba instances when their transform is animated) via standard USD time-sampled transforms and camera `shutter:open` / `shutter:close` attributes. The maximum number of transform samples over the shutter interval can be overridden by authoring the `primvars:mitsuba:motion_samples` (int, default `32`) primvar on a prim or any of its ancestors. Area lights, portal lights, emissive meshes, meshes with an attached surface sensor, and deformation motion blur are not supported; these render with their static transform at frame time.

### Hydra AOVs (Arbitrary Output Variables)
The default Hydra descriptor for the `color` AOV is RGBA (`Float32Vec4`) for compatibility with Hydra hosts that expect 4-channel color buffers (such as Blender). `hdMitsuba` supports `Float32`, `Float16`, and `Int32` Hydra render buffer formats. When rendering via `usd_render`, the fallback `RenderVar` uses `color3f` (3-channel RGB, `Float32Vec3`), and alpha is only rendered when a 4-channel color buffer is bound (e.g., by setting the `dataType` of the color `RenderVar` to `color4f`, `float4`, `color4h`, or `half4`). Half-precision `RenderVar` `dataType`s (e.g., `half`, `color3h`, `color4h`, `normal3h`) are also honored. When rendered, alpha holds pixel coverage (`0` where no geometry is visible); skipping alpha for 3-channel buffers avoids the extra film channel overhead during accumulation.

When requested by the Hydra host, `hdMitsuba` automatically routes and maps standard AOVs to Mitsuba's AOV integrator. It supports the following standard USD AOVs:
*   `depth` $\rightarrow$ `depth:depth` (1 channel)
*   `normal` $\rightarrow$ `sh_normal:sh_normal` (3 channels)
*   `primId` / `instanceId` $\rightarrow$ `shape_index` (1 channel)
*   `elementId` $\rightarrow$ `prim_index` (1 channel)

Additionally, Mitsuba's native AOV names are also supported (e.g., `albedo`, `diffuse_albedo`, `specular_reflectance`, `specular_transmittance`, `roughness`, `position`, `uv`, `geo_normal`, `sh_normal`, `dp_du`, `dp_dv`).

Wrapping the configured integrator in Mitsuba's `aov` integrator is only supported for `SamplingIntegrator` plugins. For AOV-only renders (without a `color`/`raw` binding), both `hdMitsuba` and `usd_mitsuba` run Mitsuba's `aov` integrator directly without executing the configured color integrator. For color + AOV renders with non-`SamplingIntegrator` plugins (such as `ptracer` or custom integrators), both `hdMitsuba` and `usd_mitsuba` skip the `aov` wrapper; `hdMitsuba` passes through any requested standard AOVs emitted directly by the integrator using Mitsuba's standard channel names (e.g., `albedo.{R,G,B}`, `sh_normal.{X,Y,Z}`, `depth.T`, `uv.{U,V}`), and zero-fills any other requested AOV buffers with a one-time warning.

`usd_render.RenderEngine.render()` returns read-only NumPy arrays that share memory with the `hdMitsuba` render buffers instead of copying them. Later renders never overwrite an array that is still referenced (use `.copy()` to get a writable array).

## 2. Render Settings Configuration

You can configure the render delegate by authoring a `RenderSettings` prim inside your USD stage, or by passing settings programmatically. The most recent change to a setting applies, and settings passed programmatically (e.g., as overrides) take precedence over the values initially authored on the `RenderSettings` prim.

### Custom Mitsuba Settings
*   **`mitsuba:variant`**: The Mitsuba variant to use for rendering (e.g., `scalar_rgb`, `cuda_ad_rgb`, `llvm_ad_rgb`).
*   **`mitsuba:seed`**: The random number generator seed offset (int, default `0`) passed to the Mitsuba integrator. Changing `mitsuba:seed` resets progressive accumulation.
*   **`mitsuba:interactive_samples_per_pass`**: Number of samples per pixel rendered in each Hydra pass while `enableInteractive` is `true` (default `1`). Larger values reduce per-pass overhead (and, with kernel freezing enabled, are replayed as a single frozen kernel) at the cost of coarser progressive updates. Can be adjusted between passes (e.g., ramping per-pass SPP) without resetting progressive accumulation.
*   **`mitsuba:interactive_downsample`**: Downsampling factor (int, default `2`, `1` disables) for the initial interactive preview pass after a camera or scene edit while `enableInteractive` is `true`. While continuously navigating or editing, `hdMitsuba` renders 1 SPP at `1/N` resolution and nearest-neighbor upscales the result to the full viewport; once edits stop, subsequent passes switch to full resolution and accumulate progressively to full convergence. Has no effect in batch mode (`enableInteractive = false`).
*   **`mitsuba:batch_samples_per_pass`**: Maximum number of samples per pixel rendered at once in batch mode (`enableInteractive = false`; int, default `0` for no limit). Higher sample counts are split evenly into passes with different seeds, whose samples are combined within the same render call as if rendered at once. This reduces the floating point error of very high sample counts, and the memory use if Dr.Jit evaluates loops in wavefront mode. Use a limit of at least `128` with samplers other than `independent` (e.g., `stratified`), which stratify each pass separately and can be biased with fewer samples.
*   **`mitsuba:integrator:type`**: The Mitsuba integrator to use (e.g., `path`, `volpath`, `aov`, `direct`).
*   **`mitsuba:integrator:max_depth`**: Maximum path length for depth-supporting integrators (`path`, `volpath`, `volpathmis`, `ptracer`, `prb*`; int, `-1` for unlimited). When unset, defaults to `8` in interactive mode (`enableInteractive = true`) and Mitsuba's native `-1` in batch/offline renders.
*   **`mitsuba:integrator:rr_depth`**: Path depth at which Russian roulette termination begins (int, default `5`).
*   **`mitsuba:integrator:<param>`**: Any flat or nested setting in the `mitsuba:integrator:` namespace is forwarded to the Mitsuba integrator (including nested child integrators). Unset properties use the Mitsuba integrator's defaults (except `max_depth`, which defaults to `8` in interactive mode), and properties not supported by the integrator are ignored with a warning. Changing these settings recreates the integrator and resets progressive accumulation.
*   **`mitsuba:sampler:type`**: The Mitsuba sampler to use for offline batch renders (string, default `independent`, e.g., `independent`, `stratified`, `multijitter`, `orthogonal`, `ldsampler`). In interactive progressive mode (`enableInteractive = true`), `hdMitsuba` uses `independent` so multi-pass accumulation remains unbiased.
*   **`mitsuba:sampler:sample_count`**: The target samples per pixel (SPP, int, default `128`) for both offline batch renders and interactive progressive convergence. Changing this setting resets progressive accumulation without rebuilding sensors.
*   **`mitsuba:sampler:<param>`**: Any additional flat or nested setting in the `mitsuba:sampler:` namespace is forwarded to the Mitsuba sampler (e.g., `mitsuba:sampler:jitter`, `mitsuba:sampler:seed`). Changing sampler parameters rebuilds sensors and resets progressive accumulation.
*   **`mitsuba:use_kernel_freezing`**: Enables Dr.Jit's kernel freezing (bool, default `true`). When enabled, the JIT compilation is frozen after the first frame, drastically reducing JIT tracing overhead for subsequent frames (extremely beneficial for interactive camera navigation in viewports). Recordings are cached across resolution and per-pass SPP changes. Set to `false` (or `HDMITSUBA_USE_KERNEL_FREEZING=0`) to disable it if needed.
*   **`mitsuba:denoise`**: Denoises the rendered `color` image (bool, default
    `false`) using NVIDIA OptiX on CUDA variants (`cuda_*`) or Intel
    OpenImageDenoise on CPU/LLVM/Metal variants (`scalar_*`, `llvm_*`,
    `metal_*`), optionally guided by the `albedo` and `sh_normal`/`normal` AOVs
    when requested or emitted directly by the integrator as `albedo.{R,G,B}` and
    `sh_normal.{X,Y,Z}` (normal guidance requires `albedo`). On CUDA variants,
    OptiX automatically enables temporal denoising when the integrator emits
    2-channel `flow.X`/`flow.Y` motion vectors (in batch mode or single-pass
    interactive mode). On macOS, OpenImageDenoise automatically uses Metal when
    supported by the installed OIDN library and GPU (sharing Dr.Jit's Metal
    command queue and buffers on `metal_*` variants) and falls back to CPU
    otherwise. In interactive mode (`enableInteractive = true`),
    OpenImageDenoise uses its fast preview quality mode and caches filters
    across coarse and full resolutions. Enabling `mitsuba:denoise` forces the
    `box` pixel filter so pixel noise remains uncorrelated.

### Hierarchical Mitsuba Plugin Specs (`mitsuba:<plugin>:*`)

Both `hdMitsuba` and the offline `usd_mitsuba` translator share a uniform USD
namespace convention for configuring native Mitsuba plugins and nested child
plugins:

*   **Supported Namespaces**: `mitsuba:integrator:*` and `mitsuba:sampler:*` on
    `RenderSettings` prims; `mitsuba:sensor:*` on `Camera` prims;
    `mitsuba:emitter:*` on supported USD lights and non-instanced geometry prims
    (`Mesh`, `Sphere`, `Cylinder`, `Cube`, `Plane`, and `BasisCurves`); and
    `mitsuba:shape:*` on area lights and those geometry prims (including
    instanced prototypes, excluding `Points`; supports `flip_normals`,
    `face_normals`, `id` on single-part non-prototype shapes only, custom shape
    parameters, and nested `bsdf`, `interior`, `exterior` plugins; `type`,
    `to_world`, `emitter`, `sensor`, and implicit-surface geometry overrides are
    ignored with a warning in favor of native USD schemas, `xformOp`s,
    `mitsuba:emitter:*`, and `UsdGeomCamera` with `mitsuba:sensor:shape`; meshes
    with `flip_normals = true` rebuild on geometry/transform edits instead of
    updating in place).
*   **Hierarchy & Plugin Selection**: Colon-separated attribute names map to
    nested Mitsuba plugin properties. `:type` selects a plugin type, `:id`
    assigns a Mitsuba object ID, and nested `:child:type` / `:child:<param>`
    entries recursively instantiate child plugins.
*   **Emitter Override Contract (`mitsuba:emitter:*`)**:
    *   *Omitted or matching `:type`*: overrides matching properties on the
        translated `UsdLux` (or emissive material) emitter, keeping unauthored
        properties from USD (e.g., spectral emission or `sampling_weight`).
    *   *Different `:type`*: replaces the emitter using only
        `mitsuba:emitter:*` properties (e.g., `directionalarea` on a
        `RectLight`, or a custom plugin).
    *   *Transforms*: USD `xformOp`s are the single source of truth; `to_world`,
        `direction`, `origin`, and `position` on `mitsuba:emitter:*` (and on
        `nested_emitter` of an `ies` wrapper) are ignored with a warning.
        Nested child plugins (such as volumes or custom plugins) may still author their
        own `to_world`.
    *   *`UsdLuxShapingAPI`*: when shaping wraps a light in an outer `ies`
        emitter, `mitsuba:emitter:type = "ies"` targets the outer `ies` (with
        inner overrides under `nested_emitter:*`); any other spec applies the
        override/replacement rule to the inner emitter and keeps the `ies`
        wrapper.
    *   *Incremental Hydra Updates*: pure `UsdLux` lights update transform and
        emission parameters in place (except `PortalLight`, which rebuilds on
        transform or size edits). Lights carrying any `mitsuba:emitter:*`
        attribute only update pure USD `xformOp` changes in place (except
        `directionalarea` and `portal`, which rebuild because Mitsuba caches
        area / packed portal data); editing any USD light parameter or
        `mitsuba:emitter:*` attribute
        triggers a rebuild.
*   **Value Conversions**: `color3f` attributes convert to RGB spectra, spatial
    `point3f` / `vector3f` / `normal3f` attributes convert to Mitsuba 3-vectors,
    `matrix3d` / `matrix4d` convert to Mitsuba transforms, `float[]` arrays
    convert to comma-separated strings, `asset` paths resolve through USD's
    asset resolver, and inline child specs support `:type = "rgb"`, `"spectrum"`
    (wavelength:weight pairs or uniform float), and `"vector"`.

### Standard Hydra Viewport Settings
*   **`enableInteractive`**:
    *   When `true` (default and in interactive viewports), the delegate runs in **progressive mode** (rendering sample-by-sample and clearing the accumulator instantly when the camera or objects move). Rendering each sample progressively has a high JIT tracing cost (unless kernel freezing is enabled), which means this mode should only be used in interactive viewports.
    *   When `false` (in offline batch renderers, e.g., our Python render engine), the delegate renders all samples at once, unless limited by `mitsuba:batch_samples_per_pass`. Note that due to Mitsuba's JIT tracing, this is expected to be *significantly* faster than interactive mode.


## 3. Authoring Example

To configure Mitsuba rendering parameters directly inside a USD file, define a `RenderSettings` prim as follows:

```usd
#usda 1.0

def RenderSettings "/Render/MitsubaSettings"
{
    # Standard USD settings
    rel camera = </World/main_camera>
    int2 resolution = (1920, 1080)

    # Custom Mitsuba settings
    custom string mitsuba:variant = "llvm_ad_rgb"
    custom int mitsuba:seed = 0
    custom int mitsuba:interactive_samples_per_pass = 4
    custom string mitsuba:integrator:type = "path"
    custom string mitsuba:sampler:type = "independent"
    custom int mitsuba:sampler:sample_count = 256

    # Enable Dr.Jit kernel freezing for fast interactive viewport updates
    custom bool mitsuba:use_kernel_freezing = true
}
```

To render this scene using the CLI or `usdrecord`, ensure the `RenderSettings` prim path is set as the active render settings in your layer metadata:
```usd
#usda 1.0
(
    renderSettingsPrimPath = "/Render/MitsubaSettings"
)
```

If the prim referenced by `renderSettingsPrimPath` is deactivated or removed, the default settings apply; other `RenderSettings` prims do not take over.
