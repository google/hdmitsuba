# hdMitsuba - USD Hydra Delegate for Mitsuba 3

[![Linux CI](https://github.com/google/hdmitsuba/actions/workflows/ci-linux.yml/badge.svg)](https://github.com/google/hdmitsuba/actions/workflows/ci-linux.yml)
[![macOS CI](https://github.com/google/hdmitsuba/actions/workflows/ci-macos.yml/badge.svg)](https://github.com/google/hdmitsuba/actions/workflows/ci-macos.yml)

`hdMitsuba` is a USD Hydra render delegate that enables [OpenUSD](https://github.com/PixarAnimationStudios/OpenUSD) to render scenes using [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3). It allows integrating Mitsuba rendering into USD-compatible applications (e.g., usdview, Houdini, Blender, ...), or using it programmatically via Hydra.

<p align="center">
  <img src="docs/usdview_example.gif" alt="Mitsuba in usdview" width="640" />
  <br>
  <p align="center"><i>The video shows interactive rendering using Mitsuba in usdview on MacOS (using Metal GPU acceleration and kernel freezing).</i></p>
</p>

## Motivation

This Hydra delegate bridges the gap between rendering research and production pipelines by bringing Mitsuba 3 into the Pixar OpenUSD ecosystem. This allows to use the wide range of existing USD tools for scene assembly, while benefitting from various Mitsuba capabilities. USD provides a clean separation between renderer-agnostic scene assembly and final image rendering. Some of the key benefits of `hdMitsuba` are:

*   **Direct USD rendering**: Render USD stages directly using Mitsuba 3 without (inefficient) manual scene translation. This allows harnessing both USD-compatible tools as well as USD's APIs for authoring scenes that are then rendered in Mitsuba. Moreover, Mitsuba can be used as a viewport renderer in USD-native applications.
*   **Efficient incremental updates**: Leverage Hydra's *incremental* update mechanism. Only modified scene elements (e.g., camera motion, material edits) are passed to Mitsuba, enabling efficient interactive and sequence rendering.
*   **Advanced research features**: Exposes Mitsuba's unique capabilities, such as **spectral** and **polarized** rendering, and ease of research prototyping, to the USD ecosystem.
*   **Extensibility**: Mitsuba's modular design allows to easily prototype custom BSDFs or camera models (often in Python), and immediately use them within USD pipelines.


## Components

This repository provies the following components:

*   **`hdmitsuba`**: C++ implementation of the Hydra render delegate and its unit tests.
*   **`usd_mitsuba`**: A Python package for offline USD-to-Mitsuba scene translation. This code provides a reference implementation converting a USD scene to a Mitsuba scene dictionary. This is much slower than the Hydra delegate, but offers a very hackable and easy-to-understand code path. Morever, we use this code as a reference to test the hydra delegate.
*   **`render_engine`**: A simple USD render engine with Python bindings. This allows rendering using Hydra delegates and directly obtaining the result as NumPy arrays.
*   **`hosts`**: Host application integrations (Houdini package/parameter definitions and Blender Hydra startup script).
*   **`nanobind/usd.h`**: A generic Nanobind caster for USD types. This allows writing Nanobind-wrapped functions that interact with USD's Python bindings.


## Features & Documentation

`hdMitsuba` supports many features of both USD (subdivision surfaces, displacement maps, skeletal animation, instances, ...) and Mitsuba (native BSDFs, integrators, ...). For a detailed guide on supported features, custom render settings (variants, sample counts), and scene authoring examples, please refer to the [hdMitsuba User Guide](docs/user_guide.md). Please also see the extensive unit tests in `hdmitsuba/tests/` for usage examples.

## Building

### Prerequisites

1.  **Toolchain**: A modern C++17 compiler (e.g., Clang, GCC)
    *   **macOS**: Clang is required (Xcode toolchain).
    *   **Linux**: Either GCC or Clang work. If you install OpenUSD using `conda`, you need to use GCC for ABI compatibility.
2.  **Dependencies**:
    *   **OpenUSD**: Version 26.05 or newer. For example [built locally](https://github.com/PixarAnimationStudios/OpenUSD/blob/dev/BUILDING.md) or installed via `conda` (`conda-forge`'s `openusd`). Due to the size and complexity of this dependency, we currently do not include it as a git submodule.
    *   **MaterialX**: Version 1.39 or newer. Either installed separately (`libmaterialx` on `conda-forge` for Linux/Windows, or built from [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) and added to `CMAKE_PREFIX_PATH`) or bundled with a local OpenUSD build (`build_usd.py --materialx`).
    *   **Mitsuba 3**: Locally built from source. Similarly to USD, it is not included as a submodule. For compatibility, it is recommended to use commit [`a000d03b`](https://github.com/mitsuba-renderer/mitsuba3/commit/a000d03bd0a5c2efb0faf085b784ffc5cc488b98) (which is the version validated in our CI configuration). The `pip`-installed version of Mitsuba currently is not supported.
    *   **Additional dependencies**: Additional C++ dependencies are included as git submoduls. When cloning this repository, use `git clone --recursive` to initialize submodules. Otherwise, they can also be initialized using `git submodule update --init --recursive`.
    *   **Python dependencies**: `numpy`, `pytest`.

### Build Steps

The build configuration has been tested on Linux and MacOS.
Configure and build using CMake and Ninja from the repository root:

```bash
cmake -G Ninja \
  -DCMAKE_PREFIX_PATH="/path/to/usd/installation/prefix" \
  -DMITSUBA_DIR="/path/to/mitsuba3/source" \
  -B build
cmake --build build
```

To build against a local **Houdini** installation (Houdini 22.0 or newer, which bundles OpenUSD >= 26.05, MaterialX >= 1.39, and Python), pass the Houdini installation path as `CMAKE_PREFIX_PATH` (e.g. `/Applications/Houdini/Current` on macOS, or `/opt/hfs22.0` on Linux):

```bash
cmake -G Ninja \
  -DCMAKE_PREFIX_PATH="/Applications/Houdini/Current" \
  -DMITSUBA_DIR="/path/to/mitsuba3/source" \
  -B build
cmake --build build
```

To build against **Blender** (e.g. Blender 5.3, which bundles a monolithic `libusd_ms` without C++ headers), pass `BLENDER_DIR` together with `BLENDER_HEADERS_DIR` pointing to matching OpenUSD / OpenSubdiv / TBB / OIDN headers and `MaterialX_DIR` pointing to a standalone MaterialX >= 1.39 installation (plus `Python_INCLUDE_DIR` if Blender's bundled Python omits `Python.h`):

```bash
cmake -G Ninja \
  -DBLENDER_DIR="/Applications/Blender.app" \
  -DBLENDER_HEADERS_DIR="/path/to/matching/usd/include" \
  -DMaterialX_DIR="/path/to/materialx/lib/cmake/MaterialX" \
  -DPython_INCLUDE_DIR="/path/to/python3.13/include" \
  -DMITSUBA_DIR="/path/to/mitsuba3/source" \
  -DHDMITSUBA_BUILD_TESTS=OFF \
  -B build-blender
cmake --build build-blender
```

To avoid conflicts with the MaterialX version of a host application, MaterialX can be linked statically into `hdMitsuba` with hidden symbols. Build MaterialX with `-DMATERIALX_BUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON`, and pass its installation prefix as `-DHDMITSUBA_STATIC_MATERIALX_DIR="/path/to/static/materialx"`.

### Installation

`hdMitsuba` can be used directly from the build directory (see below). To install it instead, run:

```bash
cmake --install build --prefix /path/to/hdmitsuba

source /path/to/hdmitsuba/setpath.sh
render_scene_cli --scene /path/to/scene.usd
```

On Linux and macOS, the installation includes Mitsuba and the MaterialX standard libraries, and can be moved to another location or machine:

*   `patchelf` is required on Linux.
*   After rebuilding Mitsuba, run `cmake --install` again to update the included copy.
*   Mitsuba and `hdMitsuba` are built with `-march=native` by default. To support other CPUs, configure them with e.g. `-DMI_NATIVE_FLAGS=-march=haswell` and `-DHDMITSUBA_NATIVE_FLAGS=-march=haswell`, respectively.
*   OpenUSD and its dependencies are not included: use the same OpenUSD and Python versions as for the build, and add the Python modules of OpenUSD to `PYTHONPATH` if needed. On another machine, `setpath.sh` finds the libraries of an active `conda` environment. For other OpenUSD installations on Linux, add their `lib` directory to `LD_LIBRARY_PATH`.
*   Without `HDMITSUBA_STATIC_MATERIALX_DIR`, the MaterialX libraries must also be available at runtime.

## Running Tests

The binaries in the build directory locate the USD and Mitsuba libraries through their RPATH (which refers to the USD installation and the Mitsuba build directory), so `LD_LIBRARY_PATH` does not need to be set. Only two things need to be configured:

*   `PXR_PLUGINPATH_NAME` must contain the directory of the `hdMitsuba` plugin (`build/hdmitsuba`, or `<prefix>/plugin/usd` after `cmake --install build --prefix <prefix>`). This is all that is needed to use the delegate in an existing USD application such as `usdview`: in a Python process, the delegate itself makes the Python modules of Mitsuba importable.
*   `PYTHONPATH` must additionally contain the Python modules of this project, Mitsuba and USD to run the tests, the render CLI or the offline translator.

### Environment Setup

CMake generates a `setpath.sh` script in your build directory that automatically configures these environment variables based on your build configuration.

Before running any tests, source this script from the repository root:

```bash
source build/setpath.sh
```

### Running Test Suites

#### 1. Python Tests (pytest)
We use `pytest` to run all Python-based tests (including high-level integration tests, Hydra delegate tests, and offline translator tests). Ensure you have sourced `setpath.sh` first, and then run:

```bash
# Run all Python tests
pytest

# Run the more extensive suite of state update tests (not enabled by default):
pytest hdmitsuba/tests/fuzzing
```

#### 2. C++ Unit Tests (ctest)
We use `ctest` (part of CMake) to run the C++ unit tests. These tests verify some of the internal Hydra delegate classes and geometry processing helpers.

Sourcing `setpath.sh` is generally not required for C++ tests as CMake configures build-tree RPATHs.

```bash
ctest --test-dir build
```

#### 3. Running with usdview
You can visualize USD stages interactively in Pixar's `usdview` using the Mitsuba delegate:

```bash
# Launch usdview with Mitsuba pre-selected as the renderer
usdview -r Mitsuba /path/to/scene.usd
```

Or, launch `usdview` normally and select **Mitsuba** from the **Renderer** menu in the top menu bar.

#### 4. Running the Render CLI
You can use the provided command-line script to render a USD stage using `hdMitsuba` programmatically:

```bash
# Render a scene using the default Mitsuba variant
python render_engine/render_scene_cli.py --scene /path/to/scene.usd

# Render with a specific Mitsuba variant, sample count, and output path
python render_engine/render_scene_cli.py --scene /path/to/scene.usd --variant llvm_ad_rgb --spp 32 --output output.png

# Render an animated scene at a specific frame (time code)
python render_engine/render_scene_cli.py --scene /path/to/scene.usd --frame 1030
```

**Key Features of the CLI:**
*   **Automatic Camera Framing**: If your USD stage has no authored cameras, the CLI automatically computes the scene's bounding box and creates a default camera (`/default_cam`) that frames the entire scene.
*   **Time Code Selection**: Pass `--frame <time code>` to render an animated stage at a specific time code, or `--frame default` to render at `UsdTimeCode::Default()`. If `--frame` is omitted, the CLI renders at the stage's start time code if the stage has an authored time code range (`startTimeCode`/`endTimeCode`), and at the default time code otherwise.
*   **Performance Profiling**: Pass the `--profile` flag to collect a detailed Chrome tracing JSON profile (saved as `<output_path>.trace.json`). You can load this file into [Perfetto UI](https://ui.perfetto.dev/) or `chrome://tracing` to inspect and profile execution times (JIT tracing, scene sync, rendering).
*   **Dr.Jit Logging**: Pass `--drjit_log info` to print Dr.Jit's own log statements.

#### 5. Running with Houdini (Solaris & Husk)
When built against Houdini, CMake generates a Houdini package file at `build/hdmitsuba.json`. Copy it into your Houdini user preferences `packages` directory (for example `~/Library/Preferences/houdini/22.0/packages/` on macOS, or `~/houdini22.0/packages/` on Linux):

```bash
mkdir -p ~/Library/Preferences/houdini/22.0/packages
cp build/hdmitsuba.json ~/Library/Preferences/houdini/22.0/packages/
```

Once installed:
*   **Solaris Viewport**: Launch Houdini, switch to the Solaris (**Stage**) context, and select **Mitsuba** from the viewport renderer menu. Interactive settings are exposed in Display Options (**D** $\rightarrow$ **Renderer**) and denoising on the viewport sidebar toolbar, or can be authored via the **Mitsuba** tab on a **Render Settings LOP** (`mitsuba:*` attributes).
*   **Husk CLI**: Render USD stages from the command line via `husk --renderer HdMitsubaRendererPlugin scene.usd -o output.exr`.

#### 6. Running with Blender (Hydra Viewport & Render)
When built against Blender, CMake generates a startup script at `build-blender/hydra_mitsuba.py`. Copy it into Blender's user `scripts/startup` directory (for example `~/Library/Application Support/Blender/5.3/scripts/startup/` on macOS, or `~/.config/blender/5.3/scripts/startup/` on Linux):

```bash
mkdir -p ~/Library/Application\ Support/Blender/5.3/scripts/startup
cp build-blender/hydra_mitsuba.py ~/Library/Application\ Support/Blender/5.3/scripts/startup/
```

Launch Blender, select **Hydra Mitsuba** under **Render Properties $\rightarrow$ Render Engine**, and switch the 3D Viewport to **Rendered** shading (or press **F12** for a final render). Viewport and final render sampling settings (samples, denoising, progressive/batch mode), Light Paths (`max_depth`, `rr_depth`), and Mitsuba options (integrator, variant, seed, kernel freezing) are exposed in **Render Properties**. On macOS, use `metal_ad_rgb` (default) or `scalar_*` rather than `llvm_*`, as Blender's bundled `liboslexec.dylib` exports LLVM symbols that conflict with Dr.Jit's dynamic `libLLVM`.

## Static Type Checking (Pyrefly)

We use `pyrefly` for static type checking of the Python code. A local `pyrefly.toml` configuration file is automatically generated by CMake in your project root.

To run the type checker, ensure your environment is set up and execute:

```bash
source build/setpath.sh
pyrefly check
```

*Note: Currently Pyrefly is configured to not check USD or Mitsuba types. It's a useful sanity check, but not a guarantee of overall code correctness. The rigor of the type checking may be expanded in the future.*

## Python Code Formatting (Pyink)

Python code follows the Google Python style (2-space indentation, 80 columns). We use [`pyink`](https://github.com/google/pyink) to format the code and [`isort`](https://pycqa.github.io/isort/) to sort imports. Both are configured in `pyproject.toml`, and CI checks that the code is formatted. Formatter output can change between releases, so install the versions pinned in the CI configuration:

```bash
pip install pyink==26.5.1 isort==9.0.2

# Format all Python files
pyink .
isort .
```

## C++ Code Formatting (clang-format)

C++ code follows the Google C++ style and is formatted with [`clang-format`](https://clang.llvm.org/docs/ClangFormat.html), configured in `.clang-format`. CI checks that the code is formatted. As for Python, install the version pinned in the CI configuration:

```bash
pip install clang-format==23.1.5

# Format all C++ files
git ls-files '*.cc' '*.h' | xargs clang-format -i
```


## Limitations and Future Work

While `hdMitsuba` already supports many Mitsuba & USD features, it currently has a number of known limitations. Some areas of future work are:

*   **Flexible plugin discovery**: The list of discoverable Mitsuba plugins is currently hardcoded in `hdmitsuba/sdr_discovery.cc`. Custom Mitsuba plugins will not be automatically discovered by USD applications without adding them to this list and rebuilding the delegate.
*   **Custom Emitter Support**: Currently, we only support standard USD emitters. In the near future, we will add support to specify custom Mitsuba textures on emitters (e.g., to set up spectral emission).
*   **Incremental Material Updates**: Materials are currently re-instantiated when modified. It would be useful to extend material support to also support efficient incremental updates.
*   **Performance**: There is room to further reduce overheads and improve performance. Note that `hdMitsuba` also inherits Mitsuba's performance characteristics (e.g., high JIT costs for scenes containing a very large number of materials).
*   **Volume rendering**: Volume rendering is not yet supported.
*   **Windows support**: Mitsuba 3 is Windows compatible, but we have not tested hdMitsuba on Windows. The Windows CI setup is brittle and slow, and we therefore have temporarily disabled it.

## Contributing
We welcome community contributions and bug reports. To contribute code, please see the instructions in [CONTRIBUTING](CONTRIBUTING).

## Citation

This project was created by [Delio Vicini](https://dvicini.github.io/), and significant improvements and fixes were contributed by [Philippe Weier](https://weiphil.github.io/portfolio/), [Alyssa Cheng](https://github.com/squarefish711), [Oscar Lin](https://github.com/dongclin) and [Rus Maxham](https://github.com/rrrus). We also acknowledge [Matt Estela](https://tokeru.com/cgwiki/), [Luca Prasso](https://www.lucaprasso.com), [Iker J. de los Mozos](linkedin.com/in/ikerj), [Stephan Garbin](http://stephangarbin.com/), [Bernd Bickel](https://www.berndbickel.com), [Vincent Huang](https://github.com/katsura0), and [Thabo Beeler](https://thabobeeler.com) for helpful discussions and support. If you use `hdMitsuba` in your research, please consider citing it using the following BibTeX entry:

```bibtex
@software{hdmitsuba,
	title   = {hdMitsuba: A Hydra Render Delegate for Mitsuba 3},
	author  = {Delio Vicini, Philippe Weier, Alyssa Cheng, Oscar Lin, Rus Maxham},
	year    = 2026,
	note    = {https://github.com/google/hdmitsuba},
	version = {0.1.0}
}
```

## Disclaimer

This is not an officially supported Google product. This project is not eligible for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
