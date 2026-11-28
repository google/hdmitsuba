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

# Configures Python, OpenUSD (monolithic libusd_ms), OpenSubdiv, and
# OpenImageDenoise targets when BLENDER_DIR points to a Blender installation
# (e.g. /Applications/Blender.app on macOS). Because Blender bundles shared
# libraries without C++ headers, BLENDER_HEADERS_DIR must point to a matching
# OpenUSD / OpenSubdiv / TBB / OIDN include directory. MaterialX is linked from
# a standalone MaterialX >= 1.39 installation via find_package(MaterialX).

set(BLENDER_DIR "" CACHE PATH "Path to Blender installation (e.g. /Applications/Blender.app)")
set(BLENDER_HEADERS_DIR "" CACHE PATH "Include directory with matching OpenUSD/OpenSubdiv/TBB/OIDN headers")

set(Blender_FOUND FALSE)

if(BLENDER_DIR)
  if(EXISTS "${BLENDER_DIR}/Contents/Resources/lib")
    set(_blender_resources "${BLENDER_DIR}/Contents/Resources")
  elseif(EXISTS "${BLENDER_DIR}/lib")
    set(_blender_resources "${BLENDER_DIR}")
  else()
    message(FATAL_ERROR "BLENDER_DIR='${BLENDER_DIR}' does not contain a 'lib' directory.")
  endif()
  set(BLENDER_LIB_DIR "${_blender_resources}/lib")

  file(GLOB _blender_py_bins "${_blender_resources}/*/python/bin/python3*")
  list(FILTER _blender_py_bins EXCLUDE REGEX "-config$")
  list(SORT _blender_py_bins)
  list(GET _blender_py_bins 0 _blender_python_bin)
  if(NOT _blender_python_bin)
    message(FATAL_ERROR "Could not locate Blender's bundled Python under '${_blender_resources}'.")
  endif()
  get_filename_component(_blender_py_root "${_blender_python_bin}" DIRECTORY)
  get_filename_component(_blender_py_root "${_blender_py_root}" DIRECTORY)
  file(GLOB _blender_py_incs "${_blender_py_root}/include/python3*")
  if(_blender_py_incs)
    list(GET _blender_py_incs 0 _candidate_py_inc)
    if(EXISTS "${_candidate_py_inc}/Python.h")
      set(Python_INCLUDE_DIR "${_candidate_py_inc}" CACHE PATH "" FORCE)
    endif()
  endif()

  set(Blender_FOUND TRUE)
  message(STATUS "hdmitsuba: Building against Blender at '${_blender_resources}' (Python: ${_blender_python_bin})")
  set(Python_EXECUTABLE "${_blender_python_bin}" CACHE FILEPATH "" FORCE)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
endif()

function(_hdmitsuba_write_if_changed path content)
  if(EXISTS "${path}")
    file(READ "${path}" _existing)
    if(_existing STREQUAL content)
      return()
    endif()
  endif()
  file(WRITE "${path}" "${content}")
endfunction()

macro(hdmitsuba_setup_blender)
  if(NOT BLENDER_HEADERS_DIR OR NOT EXISTS "${BLENDER_HEADERS_DIR}/pxr/pxr.h")
    message(FATAL_ERROR
      "BLENDER_HEADERS_DIR must point to an include directory containing pxr/pxr.h "
      "matching Blender's OpenUSD version.")
  endif()

  list(APPEND CMAKE_BUILD_RPATH "${BLENDER_LIB_DIR}")

  find_library(_blender_usd_ms NAMES usd_ms PATHS "${BLENDER_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
  find_library(_blender_tbb NAMES tbb PATHS "${BLENDER_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
  find_library(_blender_osd NAMES osdCPU PATHS "${BLENDER_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
  find_library(_blender_oidn NAMES OpenImageDenoise PATHS "${BLENDER_LIB_DIR}" NO_DEFAULT_PATH)

  # Detect Blender's custom PXR internal namespace (e.g. pxrBlender_v26_08__pxrReserved__).
  if(APPLE)
    set(_nm_flags -g --defined-only)
  else()
    set(_nm_flags -D --defined-only)
  endif()
  execute_process(
    COMMAND nm ${_nm_flags} "${_blender_usd_ms}"
    COMMAND grep -m 1 -Eo "pxr[A-Za-z0-9_]*__pxrReserved__"
    OUTPUT_VARIABLE _blender_pxr_ns
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(NOT _blender_pxr_ns)
    message(FATAL_ERROR "Failed to detect PXR_INTERNAL_NS from '${_blender_usd_ms}'.")
  endif()
  message(STATUS "hdmitsuba: Detected Blender USD namespace: ${_blender_pxr_ns}")

  # Generate overlay pxr/pxr.h overriding only PXR_INTERNAL_NS.
  set(_blender_overlay_inc "${CMAKE_BINARY_DIR}/blender-include")
  file(READ "${BLENDER_HEADERS_DIR}/pxr/pxr.h" _pxr_h)
  foreach(_v PXR_MAJOR_VERSION PXR_MINOR_VERSION PXR_PATCH_VERSION PXR_VERSION)
    if(_pxr_h MATCHES "#define[ \t]+${_v}[ \t]+([0-9]+)")
      set(${_v} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  string(REGEX REPLACE
    "#define[ \t]+PXR_INTERNAL_NS[ \t]+[^\n]+"
    "#define PXR_INTERNAL_NS ${_blender_pxr_ns}"
    _pxr_h_patched "${_pxr_h}")
  _hdmitsuba_write_if_changed("${_blender_overlay_inc}/pxr/pxr.h" "${_pxr_h_patched}")

  # Blender patches OpenUSD on macOS to use a custom Mach-O constructor section
  # (e.g. __DATA,pxbctor / __DATA,pxbdtor) so its plugins don't collide with
  # other OpenUSD builds in the same process. Detect it from libusd_ms and
  # generate an overlay pxr/base/arch/attributes.h when it differs from pxrctor.
  if(APPLE AND EXISTS "${BLENDER_HEADERS_DIR}/pxr/base/arch/attributes.h")
    execute_process(
      COMMAND otool -l "${_blender_usd_ms}"
      COMMAND grep -m 1 -Eo "sectname[ \t]+px[a-z]+ctor"
      OUTPUT_VARIABLE _blender_ctor_line
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_blender_ctor_line MATCHES "px([a-z]+)ctor")
      set(_blender_ctor_sect "px${CMAKE_MATCH_1}ctor")
      set(_blender_dtor_sect "px${CMAKE_MATCH_1}dtor")
      if(NOT _blender_ctor_sect STREQUAL "pxrctor")
        message(STATUS "hdmitsuba: Detected Blender USD ctor section: __DATA,${_blender_ctor_sect}")
        file(READ "${BLENDER_HEADERS_DIR}/pxr/base/arch/attributes.h" _arch_attr_h)
        string(REPLACE "__DATA,pxrctor" "__DATA,${_blender_ctor_sect}" _arch_attr_h "${_arch_attr_h}")
        string(REPLACE "__DATA,pxrdtor" "__DATA,${_blender_dtor_sect}" _arch_attr_h "${_arch_attr_h}")
        _hdmitsuba_write_if_changed(
          "${_blender_overlay_inc}/pxr/base/arch/attributes.h" "${_arch_attr_h}")
      endif()
    endif()
  endif()

  set(PXR_CMAKE_DIR "${BLENDER_LIB_DIR}")
  set(pxr_DIR "${_blender_resources}")
  set(PXR_PYTHON_DIR "${Python_SITELIB}")

  # Monolithic OpenUSD target and per-library interface aliases.
  add_library(blender_usd_ms SHARED IMPORTED)
  set_target_properties(blender_usd_ms PROPERTIES
    IMPORTED_LOCATION "${_blender_usd_ms}"
    INTERFACE_INCLUDE_DIRECTORIES "${_blender_overlay_inc};${BLENDER_HEADERS_DIR};${Python_INCLUDE_DIRS}"
    INTERFACE_LINK_LIBRARIES "${_blender_tbb}"
    INTERFACE_COMPILE_DEFINITIONS "TBB_USE_DEBUG=0")
  if(APPLE)
    set_property(TARGET blender_usd_ms APPEND PROPERTY
      INTERFACE_LINK_OPTIONS "LINKER:SHELL:-undefined dynamic_lookup")
  endif()

  foreach(_lib ar arch cameraUtil gf hd hdsi hdx hio pxOsd sdf sdr tf trace
               usd usdGeom usdImaging usdLux usdRender usdShade usdSkel usdVol vt)
    add_library(${_lib} INTERFACE)
    target_link_libraries(${_lib} INTERFACE blender_usd_ms)
  endforeach()

  add_library(OpenSubdiv::osdCPU SHARED IMPORTED)
  set_target_properties(OpenSubdiv::osdCPU PROPERTIES
    IMPORTED_LOCATION "${_blender_osd}"
    INTERFACE_INCLUDE_DIRECTORIES "${BLENDER_HEADERS_DIR}")

  if(_blender_oidn AND EXISTS "${BLENDER_HEADERS_DIR}/OpenImageDenoise/oidn.hpp")
    add_library(OpenImageDenoise SHARED IMPORTED)
    set_target_properties(OpenImageDenoise PROPERTIES
      IMPORTED_LOCATION "${_blender_oidn}"
      INTERFACE_INCLUDE_DIRECTORIES "${BLENDER_HEADERS_DIR}")
    set(OpenImageDenoise_FOUND TRUE)
  endif()

  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/hosts/blender/hydra_mitsuba.py.in
    ${CMAKE_BINARY_DIR}/hydra_mitsuba.py
    @ONLY)
endmacro()
