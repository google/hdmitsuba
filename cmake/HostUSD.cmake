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

# Shared helpers for host-application USD setups (Houdini, Blender).
include_guard()

set(HDMITSUBA_USD_LIBS
  ar arch cameraUtil gf hd hdsi hdx hio plug pxOsd sdf sdr tf trace
  usd usdGeom usdImaging usdLux usdRender usdShade usdSkel usdVol vt)

macro(hdmitsuba_parse_pxr_version pxr_h_path)
  file(READ "${pxr_h_path}" _pxr_h)
  foreach(_v PXR_MAJOR_VERSION PXR_MINOR_VERSION PXR_PATCH_VERSION PXR_VERSION)
    if(_pxr_h MATCHES "#define[ \t]+${_v}[ \t]+([0-9]+)")
      set(${_v} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
endmacro()

macro(hdmitsuba_parse_materialx_version generated_h_path)
  file(READ "${generated_h_path}" _mtlx_h)
  foreach(_v MATERIALX_MAJOR_VERSION MATERIALX_MINOR_VERSION MATERIALX_BUILD_VERSION)
    if(_mtlx_h MATCHES "#define[ \t]+${_v}[ \t]+([0-9]+)")
      set(_${_v} "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  set(MaterialX_VERSION
    "${_MATERIALX_MAJOR_VERSION}.${_MATERIALX_MINOR_VERSION}.${_MATERIALX_BUILD_VERSION}")
endmacro()

macro(hdmitsuba_setup_host_deps lib_dir include_dir)
  find_library(_host_osd_lib NAMES osdCPU PATHS "${lib_dir}" NO_DEFAULT_PATH REQUIRED)
  add_library(OpenSubdiv::osdCPU SHARED IMPORTED)
  set_target_properties(OpenSubdiv::osdCPU PROPERTIES
    IMPORTED_LOCATION "${_host_osd_lib}"
    INTERFACE_INCLUDE_DIRECTORIES "${include_dir}")

  find_library(_host_oidn_lib NAMES OpenImageDenoise PATHS "${lib_dir}" NO_DEFAULT_PATH)
  if(_host_oidn_lib AND EXISTS "${include_dir}/OpenImageDenoise/oidn.hpp")
    add_library(OpenImageDenoise SHARED IMPORTED)
    set_target_properties(OpenImageDenoise PROPERTIES
      IMPORTED_LOCATION "${_host_oidn_lib}"
      INTERFACE_INCLUDE_DIRECTORIES "${include_dir}")
    set(OpenImageDenoise_FOUND TRUE)
  endif()
endmacro()
