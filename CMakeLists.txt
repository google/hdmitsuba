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

cmake_minimum_required(VERSION 3.15)
project(hdmitsuba VERSION 0.1.0 LANGUAGES CXX)

# Suppress FetchContent timestamp warning on CMake >= 3.24
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

set(MITSUBA_DIR "" CACHE PATH "Path to Mitsuba 3 source directory")
set(MITSUBA_BUILD_DIR "" CACHE PATH "Path to Mitsuba 3 build directory (defaults to MITSUBA_DIR/build)")
set(EMBREE_LIB_DIR "" CACHE PATH "Path to Embree library directory (if needed at runtime)")
set(HDMITSUBA_STATIC_MATERIALX_DIR "" CACHE PATH "Path to a static MaterialX install prefix (optional; embeds MaterialX privately)")

if(NOT MITSUBA_DIR)
  message(FATAL_ERROR "Please set MITSUBA_DIR to your Mitsuba 3 source directory.")
endif()

if(NOT MITSUBA_BUILD_DIR)
  set(MITSUBA_BUILD_DIR "${MITSUBA_DIR}/build")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
endif()

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/inst" CACHE PATH "Install path prefix" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
  set(PLATFORM_ORIGIN "@loader_path")
  set(HDMITSUBA_HOST_INSTALL_RPATH ";@executable_path/../lib")
  string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,-dead_strip_dylibs")
  string(APPEND CMAKE_MODULE_LINKER_FLAGS " -Wl,-dead_strip_dylibs")
else()
  set(PLATFORM_ORIGIN "$ORIGIN")
  set(HDMITSUBA_HOST_INSTALL_RPATH "")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,--as-needed")
    string(APPEND CMAKE_MODULE_LINKER_FLAGS " -Wl,--as-needed")
  endif()
endif()

# Build Abseil statically with hidden visibility before adding project-wide
# arch/warning flags so native flags (e.g. /arch:AVX2 on MSVC, -march=haswell
# on GCC) do not leak into Abseil and no Abseil shared libraries need to be
# installed or relocated.
message(STATUS "hdmitsuba: Building Abseil from submodule as static libraries...")
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/abseil-cpp/CMakeLists.txt")
  message(FATAL_ERROR "Abseil submodule is missing. Please run: git submodule update --init --recursive")
endif()
set(ABSL_ENABLE_INSTALL OFF CACHE INTERNAL "Disable install rule")
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
add_subdirectory(third_party/abseil-cpp)
unset(CMAKE_VISIBILITY_INLINES_HIDDEN)
unset(CMAKE_CXX_VISIBILITY_PRESET)
unset(BUILD_SHARED_LIBS)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Werror=unused-variable -Werror=unused-but-set-variable -Wno-deprecated)
endif()

if(NOT EXISTS "${MITSUBA_DIR}/ext/drjit/ext/drjit-core/ext/nanothread/ext/cmake-defaults/CMakeLists.txt")
  message(FATAL_ERROR "cmake-defaults not found in Mitsuba's nanothread. Please ensure Mitsuba submodules are updated.")
endif()
include(${MITSUBA_DIR}/ext/drjit/ext/drjit-core/ext/nanothread/ext/cmake-defaults/CMakeLists.txt)
set(CMAKE_CXX_VISIBILITY_PRESET default)

# --- Set up dependencies ---

include(cmake/HoudiniUSD.cmake)
if(NOT Houdini_FOUND)
  include(cmake/BlenderUSD.cmake)
endif()
if(NOT Houdini_FOUND AND NOT Blender_FOUND)
  # Ensure user-installed Python is preferred.
  set(Python_FIND_FRAMEWORK LAST)
  set(Python3_FIND_FRAMEWORK LAST)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
endif()

# Ensure USD uses the same Python.
set(Python3_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Path to Python 3 interpreter" FORCE)

# Add the directories of the linked libraries (USD, Mitsuba) to the RPATH of the
# installed binaries, so that they are found without LD_LIBRARY_PATH.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

if(Houdini_FOUND)
  hdmitsuba_setup_houdini()
elseif(Blender_FOUND)
  hdmitsuba_setup_blender()
else()
  find_package(OpenGL REQUIRED)
  find_package(pxr REQUIRED)
  set(PXR_PYTHON_DIR "${pxr_DIR}/lib/python")
endif()

# hdmitsuba targets the OpenUSD 26.x scene-index pipeline.
# Keep this in sync with the PXR_VERSION guard in hdmitsuba/scene_index_plugin.cc
# and with the `openusd` version pinned in .github/workflows/build-and-test-template.yml.
set(HDMITSUBA_MIN_PXR_VERSION 2605)
if(NOT DEFINED PXR_VERSION)
  message(FATAL_ERROR
    "pxrConfig.cmake did not define PXR_VERSION. hdmitsuba requires OpenUSD "
    "${HDMITSUBA_MIN_PXR_VERSION} (26.05) or newer.")
endif()
if(PXR_VERSION LESS HDMITSUBA_MIN_PXR_VERSION)
  message(FATAL_ERROR
    "hdmitsuba requires OpenUSD 26.05 or newer (PXR_VERSION >= "
    "${HDMITSUBA_MIN_PXR_VERSION}), but found "
    "${PXR_MAJOR_VERSION}.${PXR_MINOR_VERSION}.${PXR_PATCH_VERSION} "
    "(PXR_VERSION=${PXR_VERSION}) at '${PXR_CMAKE_DIR}'. "
    "Install a newer OpenUSD, e.g. `mamba install -c conda-forge \"openusd>=26.05\"`.")
endif()
message(STATUS "hdmitsuba: Using OpenUSD ${PXR_MAJOR_VERSION}.${PXR_MINOR_VERSION}.${PXR_PATCH_VERSION} (PXR_VERSION=${PXR_VERSION})")

# MaterialX: either linked statically from HDMITSUBA_STATIC_MATERIALX_DIR
# (embedded privately in hdMitsuba with hidden symbols), or linked against
# the host / standalone MaterialX installation.
add_library(hdMitsuba::MaterialX INTERFACE IMPORTED)
if(HDMITSUBA_STATIC_MATERIALX_DIR)
  hdmitsuba_parse_materialx_version(
    "${HDMITSUBA_STATIC_MATERIALX_DIR}/include/MaterialXCore/Generated.h")
  if(_mtlx_h MATCHES "#define[ \t]+MATERIALX_BUILD_SHARED_LIBS")
    message(FATAL_ERROR
      "HDMITSUBA_STATIC_MATERIALX_DIR='${HDMITSUBA_STATIC_MATERIALX_DIR}' "
      "was built as shared libraries (MATERIALX_BUILD_SHARED_LIBS is defined). "
      "Build MaterialX with -DMATERIALX_BUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON.")
  endif()
  if(_mtlx_h MATCHES "#define[ \t]+MATERIALX_NAMESPACE_BEGIN[ \t]+namespace[ \t]+([A-Za-z0-9_]+)")
    set(HDMITSUBA_MATERIALX_NAMESPACE "${CMAKE_MATCH_1}")
  endif()

  set(_mtlx_static_libs)
  foreach(_mtlx_lib MaterialXFormat MaterialXCore)
    # Search again when HDMITSUBA_STATIC_MATERIALX_DIR changes.
    unset(_mtlx_static_${_mtlx_lib} CACHE)
    find_library(_mtlx_static_${_mtlx_lib}
      NAMES "${CMAKE_STATIC_LIBRARY_PREFIX}${_mtlx_lib}${CMAKE_STATIC_LIBRARY_SUFFIX}"
      PATHS "${HDMITSUBA_STATIC_MATERIALX_DIR}"
      PATH_SUFFIXES lib lib64
      NO_DEFAULT_PATH REQUIRED)
    list(APPEND _mtlx_static_libs "${_mtlx_static_${_mtlx_lib}}")
  endforeach()
  set_target_properties(hdMitsuba::MaterialX PROPERTIES
    INTERFACE_LINK_LIBRARIES "${_mtlx_static_libs}")

  if(EXISTS "${HDMITSUBA_STATIC_MATERIALX_DIR}/libraries")
    set(MATERIALX_STDLIB_DIR "${HDMITSUBA_STATIC_MATERIALX_DIR}/libraries")
  elseif(EXISTS "${HDMITSUBA_STATIC_MATERIALX_DIR}/share/materialx/libraries")
    set(MATERIALX_STDLIB_DIR "${HDMITSUBA_STATIC_MATERIALX_DIR}/share/materialx/libraries")
  else()
    message(FATAL_ERROR
      "HDMITSUBA_STATIC_MATERIALX_DIR='${HDMITSUBA_STATIC_MATERIALX_DIR}' "
      "does not contain the MaterialX standard libraries ('libraries' directory).")
  endif()
  message(STATUS "hdmitsuba: Linking static MaterialX ${MaterialX_VERSION} (namespace: ${HDMITSUBA_MATERIALX_NAMESPACE}) from '${HDMITSUBA_STATIC_MATERIALX_DIR}'")
else()
  if(NOT TARGET MaterialXCore)
    find_package(MaterialX 1.39 REQUIRED)
  endif()
  set_target_properties(hdMitsuba::MaterialX PROPERTIES
    INTERFACE_LINK_LIBRARIES "MaterialXFormat;MaterialXCore")
endif()
if(DEFINED MaterialX_VERSION AND MaterialX_VERSION VERSION_LESS 1.39)
  message(FATAL_ERROR
    "hdmitsuba requires MaterialX 1.39 or newer, but found "
    "MaterialX ${MaterialX_VERSION}.")
endif()

if(NOT Houdini_FOUND AND NOT Blender_FOUND)
  find_package(OpenSubdiv REQUIRED)
  find_package(OpenImageDenoise 2.1 QUIET)
endif()

function(_hdmitsuba_find_mitsuba_lib out_var lib_name)
  set(_configs "${CMAKE_BUILD_TYPE}" Release RelWithDebInfo Debug MinSizeRel)
  list(REMOVE_DUPLICATES _configs)

  set(_suffixes ${_configs})
  foreach(_dir IN LISTS ARGN)
    list(APPEND _suffixes "${_dir}")
    foreach(_cfg IN LISTS _configs)
      list(APPEND _suffixes "${_dir}/${_cfg}")
    endforeach()
  endforeach()

  find_library(${out_var}
    NAMES ${lib_name}
    PATHS ${MITSUBA_BUILD_DIR}
    PATH_SUFFIXES "" ${_suffixes}
    NO_DEFAULT_PATH
  )
endfunction()

_hdmitsuba_find_mitsuba_lib(MITSUBA_LIBRARY mitsuba "dist" "src")
if(NOT MITSUBA_LIBRARY)
  message(FATAL_ERROR "Could not find libmitsuba in ${MITSUBA_BUILD_DIR}")
endif()

_hdmitsuba_find_mitsuba_lib(DRJIT_CORE_LIBRARY drjit-core
  "dist" "ext/drjit" "ext/drjit/drjit-core" "ext/drjit/ext/drjit-core"
  "ext_build/drjit" "ext_build/drjit/drjit-core"
)
if(NOT DRJIT_CORE_LIBRARY)
  message(FATAL_ERROR "Could not find libdrjit-core in ${MITSUBA_BUILD_DIR}")
endif()

_hdmitsuba_find_mitsuba_lib(DRJIT_EXTRA_LIBRARY drjit-extra
  "dist" "ext/drjit" "ext/drjit/drjit-extra" "ext/drjit/src/extra"
  "ext_build/drjit" "ext_build/drjit/drjit-extra"
)

_hdmitsuba_find_mitsuba_lib(NANOTHREAD_LIBRARY nanothread
  "dist" "ext/drjit" "ext/drjit/nanothread"
  "ext/drjit/ext/drjit-core/ext/nanothread"
  "ext_build/drjit" "ext_build/drjit/nanothread"
)
if(NOT NANOTHREAD_LIBRARY)
  message(FATAL_ERROR "Could not find libnanothread in ${MITSUBA_BUILD_DIR}")
endif()

# Match mitsuba3 build configuration to ensure ABI compatibility by querying mitsuba via Python
execute_process(
  COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${MITSUBA_BUILD_DIR}/python"
          "LD_LIBRARY_PATH=${MITSUBA_BUILD_DIR}"
          "DYLD_LIBRARY_PATH=${MITSUBA_BUILD_DIR}"
          ${Python_EXECUTABLE} -c "import mitsuba; print(';'.join(mitsuba.variants()))"
  OUTPUT_VARIABLE MITSUBA_VARIANTS_LIST
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_VARIABLE PYTHON_ERRORS
  RESULT_VARIABLE PYTHON_RESULT
)

set(MITSUBA_HAS_AD FALSE)
if(NOT PYTHON_RESULT EQUAL 0)
  message(WARNING "Could not query mitsuba variants using Python (Result: ${PYTHON_RESULT}, Error: ${PYTHON_ERRORS}). Using fallback compile definitions.")
  add_compile_definitions(
    MI_ENABLE_LLVM=1
    MI_ENABLE_JIT=1
    MI_ENABLE_EMBREE=1
  )
  if(APPLE)
    add_compile_definitions(MI_ENABLE_METAL=1)
  endif()
  # Fallback: assume AD is enabled to be safe
  set(MITSUBA_HAS_AD TRUE)
else()
  set(HAS_JIT_VARIANT FALSE)
  if(MITSUBA_VARIANTS_LIST MATCHES "cuda_")
    message(STATUS "hdmitsuba: Mitsuba 3 has CUDA enabled, enabling CUDA.")
    add_compile_definitions(MI_ENABLE_CUDA=1)
    set(HAS_JIT_VARIANT TRUE)
  endif()
  if(MITSUBA_VARIANTS_LIST MATCHES "llvm_")
    message(STATUS "hdmitsuba: Mitsuba 3 has LLVM enabled, enabling LLVM.")
    add_compile_definitions(MI_ENABLE_LLVM=1)
    set(HAS_JIT_VARIANT TRUE)
  endif()
  if(MITSUBA_VARIANTS_LIST MATCHES "metal_")
    message(STATUS "hdmitsuba: Mitsuba 3 has Metal enabled, enabling Metal.")
    add_compile_definitions(MI_ENABLE_METAL=1)
    set(HAS_JIT_VARIANT TRUE)
  endif()
  if(HAS_JIT_VARIANT)
    add_compile_definitions(MI_ENABLE_JIT=1)
  endif()
  if(MITSUBA_VARIANTS_LIST MATCHES "ad_")
    set(MITSUBA_HAS_AD TRUE)
  endif()
  # Embree is typically enabled in mitsuba3
  add_compile_definitions(MI_ENABLE_EMBREE=1)
endif()

if(MITSUBA_HAS_AD)
  if(NOT DRJIT_EXTRA_LIBRARY)
    message(FATAL_ERROR "Mitsuba has AD variants enabled (or fallback active), but libdrjit-extra could not be found in ${MITSUBA_BUILD_DIR}")
  endif()
  message(STATUS "hdmitsuba: Mitsuba has AD variants enabled, linking drjit-extra.")
endif()

if(NOT EXISTS "${MITSUBA_DIR}/ext/nanobind/CMakeLists.txt")
  message(FATAL_ERROR "Nanobind not found in Mitsuba directory: ${MITSUBA_DIR}/ext/nanobind. Please ensure MITSUBA_DIR is correct.")
endif()
add_subdirectory(${MITSUBA_DIR}/ext/nanobind ${CMAKE_CURRENT_BINARY_DIR}/nanobind)
if(Houdini_FOUND OR Blender_FOUND OR NOT WIN32)
  # Build nanobind_backend for the host's bundled Python so split-mode Mitsuba
  # Python bindings can be imported without modifying its site-packages. It is
  # also part of the installation.
  set(_nb_init "${MITSUBA_DIR}/ext/nanobind/nanobind-backend/src/nanobind_backend/__init__.py")
  if(COMMAND nanobind_add_backend AND EXISTS "${_nb_init}")
    nanobind_add_backend(_nb_backend_v1 NB_SUPPRESS_WARNINGS)
    set_target_properties(_nb_backend_v1 PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/nanobind_backend")
    file(COPY "${_nb_init}" DESTINATION "${CMAKE_BINARY_DIR}/nanobind_backend")
    if(NOT WIN32)
      # Install next to the Mitsuba modules, which the delegate adds to sys.path.
      install(TARGETS _nb_backend_v1
        LIBRARY DESTINATION lib/mitsuba/python/nanobind_backend)
      install(FILES "${_nb_init}"
        DESTINATION lib/mitsuba/python/nanobind_backend)
    endif()
  endif()
endif()

# Optional: GoogleTest (for C++ unit tests)
option(HDMITSUBA_BUILD_TESTS "Build C++ unit tests" ON)
if(HDMITSUBA_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
endif()


# --- HdMitsuba ---

set(HDMITSUBA_COMMON_INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR} # For nanobind/usd.h, engine.h
  ${MITSUBA_DIR}/include
  ${MITSUBA_BUILD_DIR}/include
  ${MITSUBA_DIR}/ext/nanobind/include
  ${MITSUBA_DIR}/ext/nanobind/ext/robin_map/include
  ${MITSUBA_DIR}/ext/tinyformat
  ${MITSUBA_DIR}/ext/asmjit/src
  ${MITSUBA_DIR}/ext/drjit/include
  ${MITSUBA_DIR}/ext/drjit/ext/drjit-core/include
  ${MITSUBA_DIR}/ext/drjit/ext/drjit-core/ext/nanothread/include
  ${MITSUBA_DIR}/ext/embree/include
  ${MITSUBA_DIR}/ext/struct-jit/include
)
add_subdirectory(hdmitsuba)
add_subdirectory(render_engine)

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/setpath.sh.in
  ${CMAKE_BINARY_DIR}/setpath.sh
  @ONLY
)
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/pyrefly.toml.in
  ${CMAKE_CURRENT_SOURCE_DIR}/pyrefly.toml
  @ONLY
)

# --- Installation Rules ---
install(DIRECTORY usd_mitsuba
  DESTINATION lib/python
  FILES_MATCHING
  PATTERN "*.py"
  PATTERN "tests" EXCLUDE
  PATTERN "__pycache__" EXCLUDE
)
install(PROGRAMS render_engine/render_scene_cli.py
  DESTINATION bin
  RENAME render_scene_cli
)

# Make the installation relocatable by including Mitsuba and the MaterialX
# standard libraries (not yet supported on Windows).
if(NOT WIN32)
  get_filename_component(_mitsuba_lib_dir "${MITSUBA_LIBRARY}" DIRECTORY)
  file(GLOB _mitsuba_shared_libs
    "${_mitsuba_lib_dir}/lib*${CMAKE_SHARED_LIBRARY_SUFFIX}"
    "${_mitsuba_lib_dir}/lib*${CMAKE_SHARED_LIBRARY_SUFFIX}.*"
  )
  install(PROGRAMS ${_mitsuba_shared_libs} DESTINATION lib/mitsuba)

  install(DIRECTORY "${_mitsuba_lib_dir}/plugins"
    DESTINATION lib/mitsuba
    FILES_MATCHING PATTERN "*${CMAKE_SHARED_LIBRARY_SUFFIX}"
  )
  install(DIRECTORY "${_mitsuba_lib_dir}/data"
    DESTINATION lib/mitsuba
  )
  install(DIRECTORY "${_mitsuba_lib_dir}/python"
    DESTINATION lib/mitsuba
    PATTERN "*.pyi" EXCLUDE
    PATTERN "_python" EXCLUDE
    PATTERN "test" EXCLUDE
    PATTERN "__pycache__" EXCLUDE
    PATTERN "*.pyc" EXCLUDE
  )

  if(NOT MATERIALX_STDLIB_DIR OR NOT EXISTS "${MATERIALX_STDLIB_DIR}")
    message(FATAL_ERROR
      "The MaterialX standard libraries do not exist "
      "(MATERIALX_STDLIB_DIR='${MATERIALX_STDLIB_DIR}').")
  endif()
  install(DIRECTORY "${MATERIALX_STDLIB_DIR}/"
    DESTINATION plugin/usd/resources/materialx/libraries
  )

  install(FILES LICENSE DESTINATION .)
  install(FILES third_party/abseil-cpp/LICENSE DESTINATION licenses/abseil-cpp)
  if(HDMITSUBA_STATIC_MATERIALX_DIR)
    install(FILES "${HDMITSUBA_STATIC_MATERIALX_DIR}/LICENSE"
      DESTINATION licenses/materialx)
  endif()
  file(GLOB _mitsuba_licenses RELATIVE "${MITSUBA_DIR}"
    "${MITSUBA_DIR}/LICENSE*"
    "${MITSUBA_DIR}/ext/*/LICENSE*"
    "${MITSUBA_DIR}/ext/drjit/ext/*/LICENSE*"
    "${MITSUBA_DIR}/ext/drjit/ext/drjit-core/ext/*/LICENSE*"
  )
  foreach(_license IN LISTS _mitsuba_licenses)
    get_filename_component(_license_dir "${_license}" DIRECTORY)
    install(FILES "${MITSUBA_DIR}/${_license}"
      DESTINATION "licenses/mitsuba3/${_license_dir}")
  endforeach()
  install(FILES cmake/install_setpath.sh DESTINATION . RENAME setpath.sh)

  set(_mitsuba_build_lib_dirs)
  foreach(_lib IN ITEMS
      "${MITSUBA_LIBRARY}"
      "${DRJIT_CORE_LIBRARY}"
      "${DRJIT_EXTRA_LIBRARY}"
      "${NANOTHREAD_LIBRARY}")
    if(_lib)
      get_filename_component(_d "${_lib}" DIRECTORY)
      get_filename_component(_d_real "${_d}" REALPATH)
      list(APPEND _mitsuba_build_lib_dirs "${_d}" "${_d_real}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _mitsuba_build_lib_dirs)

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstallFixup.cmake.in"
    "${CMAKE_BINARY_DIR}/InstallFixup.cmake"
    @ONLY
  )
  install(SCRIPT "${CMAKE_BINARY_DIR}/InstallFixup.cmake")
endif()
