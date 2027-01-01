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

# hdmitsuba/CMakeLists.txt

# Core object library shared by the Hydra plugin and C++ unit tests so
# sources compile once and static Abseil stays private to each binary.
add_library(hdMitsuba_core OBJECT
  material.cc
  camera.cc
  config.cc
  debug_codes.cc
  denoiser.cc
  curves.cc
  implicit_surface.cc
  ies_emitter.cc
  light.cc
  instancer.cc
  materialx/bsdf.cc
  materialx/compiler.cc
  materialx/document_builder.cc
  materialx/evaluator.cc
  materialx/expr_lower.cc
  materialx/graph_resolver.cc
  materialx/ir_builder.cc
  materialx/optimizer.cc
  materialx/shader_lower.cc
  mesh.cc
  mesh/geometry_processor.cc
  mesh/subdivision.cc
  motion.cc
  render_buffer.cc
  render_delegate.cc
  render_pass.cc
  render_settings.cc
  scene_manager.cc
  particle_field.cc
  spherical_harmonics.cc
  traversal.cc
  plugin_builder.cc
  prim_translator.cc
  texture_cache.cc
  utils.cc
)

target_include_directories(hdMitsuba_core PUBLIC
  ${HDMITSUBA_COMMON_INCLUDES}
)

set(_mitsuba_libs
  ${MITSUBA_LIBRARY}
  ${DRJIT_CORE_LIBRARY}
  ${NANOTHREAD_LIBRARY}
)
if(MITSUBA_HAS_AD)
  list(APPEND _mitsuba_libs ${DRJIT_EXTRA_LIBRARY})
endif()

set(_hdmitsuba_public_libs
  absl::span
  ar
  arch
  gf
  hd
  hdsi
  pxOsd
  sdf
  tf
  usd
  usdGeom
  usdImaging
  usdLux
  usdShade
  usdVol
  vt
)

# Link dependencies
# We try to use targets, fallback to variables if needed (especially for OpenSubdiv)
target_link_libraries(hdMitsuba_core
  PUBLIC
    ${_hdmitsuba_public_libs}
    absl::base
    absl::btree
    absl::flat_hash_map
    absl::flat_hash_set
    absl::inlined_vector
    absl::strings
    absl::str_format
    absl::synchronization
    absl::time
  PRIVATE
    hio
    plug
    sdr
    hdMitsuba::MaterialX
    ${_mitsuba_libs}
)
if(HDMITSUBA_STATIC_MATERIALX_DIR)
  target_include_directories(hdMitsuba_core SYSTEM BEFORE PRIVATE
    "${HDMITSUBA_STATIC_MATERIALX_DIR}/include")
endif()

# OpenSubdiv handling
# Try to use standard CMake targets if they exist (usually defined by modern FindOpenSubdiv)
if(TARGET OpenSubdiv::osdCPU)
  target_link_libraries(hdMitsuba_core PUBLIC OpenSubdiv::osdCPU)
elseif(OPENSUBDIV_LIBRARIES)
  target_link_libraries(hdMitsuba_core PRIVATE ${OPENSUBDIV_LIBRARIES})
  if(OPENSUBDIV_INCLUDE_DIR)
    target_include_directories(hdMitsuba_core PUBLIC ${OPENSUBDIV_INCLUDE_DIR})
  endif()
else()
  # Fallback: assume it might be linked via USD or try to link it directly if target is just 'opensubdiv'
  find_library(OPENSUBDIV_FAR_LIB NAMES osdCPU Far PATHS /usr/lib /usr/local/lib)
  if(OPENSUBDIV_FAR_LIB)
    target_link_libraries(hdMitsuba_core PRIVATE ${OPENSUBDIV_FAR_LIB})
  else()
    message(WARNING "OpenSubdiv library not found explicitly, relying on transitive linking or system paths.")
  endif()
endif()

# Optional OpenImageDenoise support for CPU/LLVM/Metal denoising
if(OpenImageDenoise_FOUND AND TARGET OpenImageDenoise)
  message(STATUS "hdmitsuba: Found OpenImageDenoise, enabling OIDN denoiser.")
  target_compile_definitions(hdMitsuba_core PRIVATE HDMITSUBA_ENABLE_OIDN=1)
  target_link_libraries(hdMitsuba_core PRIVATE OpenImageDenoise)
else()
  message(STATUS "hdmitsuba: OpenImageDenoise not found, CPU/LLVM/Metal OIDN denoiser disabled.")
endif()

file(TO_CMAKE_PATH "${MATERIALX_STDLIB_DIR}" HDMITSUBA_MTLX_STDLIB_PATH)
target_compile_definitions(hdMitsuba_core PRIVATE
  HDMITSUBA_MATERIALX_STDLIB_DIR="${HDMITSUBA_MTLX_STDLIB_PATH}"
)

# Define the Hydra delegate plugin target. Links hdMitsuba_core privately so
# static Abseil is embedded in hdMitsuba and not propagated to hdmitsuba_ext.
add_library(hdMitsuba SHARED
  renderer_plugin.cc
  scene_index_plugin.cc
  sdr_discovery.cc
  sdr_parser.cc
)
target_include_directories(hdMitsuba PUBLIC
  ${HDMITSUBA_COMMON_INCLUDES}
)
target_link_libraries(hdMitsuba
  PUBLIC
    ${_hdmitsuba_public_libs}
  PRIVATE
    hdMitsuba_core
    sdr
)

# Hide Abseil (and static MaterialX/pugixml when enabled) instantiations emitted
# in our default-visibility objects so libhdMitsuba cannot collide with host copies.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
  set(_hidden_symbols
    _ZN4absl* _ZNK4absl* _ZNR4absl* _ZNO4absl* _ZNKR4absl* _ZNKO4absl*
    _ZZN4absl* _ZZNK4absl* _ZZZN4absl*
    _ZGVN4absl* _ZGVZN4absl* _ZGVZNK4absl*
    _ZTVN4absl* _ZTTN4absl* _ZTCN4absl*
    _ZTIN4absl* _ZTIZN4absl* _ZTSN4absl* _ZTSZN4absl*
    _ZTWN4absl* _ZTHN4absl* AbslInternal*
  )
  if(HDMITSUBA_STATIC_MATERIALX_DIR)
    string(LENGTH "${HDMITSUBA_MATERIALX_NAMESPACE}" _mtlx_ns_len)
    list(APPEND _hidden_symbols
      "*${_mtlx_ns_len}${HDMITSUBA_MATERIALX_NAMESPACE}*" "*4pugi*")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(JOIN ";\n    " _hidden_entries ${_hidden_symbols})
    set(_hidden_symbols_file "${CMAKE_CURRENT_BINARY_DIR}/hidden_symbols.map")
    file(GENERATE OUTPUT "${_hidden_symbols_file}" CONTENT
      "{\n  global:\n    *;\n  local:\n    ${_hidden_entries};\n};\n"
    )
    target_link_options(hdMitsuba PRIVATE
      "-Wl,--exclude-libs,ALL"
      "-Wl,--version-script=${_hidden_symbols_file}"
    )
  else()
    list(TRANSFORM _hidden_symbols PREPEND "_")
    string(JOIN "\n" _hidden_entries ${_hidden_symbols})
    set(_hidden_symbols_file "${CMAKE_CURRENT_BINARY_DIR}/hidden_symbols.txt")
    file(GENERATE OUTPUT "${_hidden_symbols_file}" CONTENT "${_hidden_entries}\n")
    target_link_options(hdMitsuba PRIVATE
      "-Wl,-unexported_symbols_list,${_hidden_symbols_file}"
    )
  endif()
  set_target_properties(hdMitsuba PROPERTIES LINK_DEPENDS "${_hidden_symbols_file}")
endif()
set_target_properties(hdMitsuba PROPERTIES
  WINDOWS_EXPORT_ALL_SYMBOLS ON
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
  INSTALL_RPATH "${PLATFORM_ORIGIN}/../../lib/mitsuba;${PLATFORM_ORIGIN}/../../lib${HDMITSUBA_HOST_INSTALL_RPATH}"
)

# Copy plugInfo.json and resources to the build directory for runtime loading
set(PLUG_INFO_LIBRARY_PATH
  "${CMAKE_SHARED_LIBRARY_PREFIX}hdMitsuba${CMAKE_SHARED_LIBRARY_SUFFIX}")
configure_file(plugInfo.json.in plugInfo.json @ONLY)
file(COPY resources/curve.txt DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/resources)

# --- Nanobind Module ---
nanobind_add_module(hdmitsuba_ext
  hdmitsuba_ext.cc
)
target_link_libraries(hdmitsuba_ext PRIVATE
  hdMitsuba
  usdSkel
  ${_mitsuba_libs}
)
set_target_properties(hdmitsuba_ext PROPERTIES
  INSTALL_RPATH "${PLATFORM_ORIGIN}/../../../plugin/usd;${PLATFORM_ORIGIN}/../../../lib/mitsuba;${PLATFORM_ORIGIN}/../../../lib${HDMITSUBA_HOST_INSTALL_RPATH}"
)

# --- C++ Unit Tests ---
if(HDMITSUBA_BUILD_TESTS)
  # Helper function to define a test
  function(add_hdmitsuba_test Name Source)
    add_executable(${Name} ${Source})
    target_link_libraries(${Name} PRIVATE
      hdMitsuba_core
      gtest_main
      gmock
    )
    if(Houdini_FOUND AND HOUDINI_TCMALLOC_LIBRARY)
      target_link_libraries(${Name} PRIVATE "${HOUDINI_TCMALLOC_LIBRARY}")
    endif()
    add_test(NAME ${Name} COMMAND ${Name})
    set(_test_env "HDMITSUBA_VARIANT=scalar_rgb")
    if(Houdini_FOUND)
      list(APPEND _test_env
        "PXR_PLUGINPATH_NAME=${_houdini_hfs_root}/houdini/dso/usd_plugins/hdHoudini/resources"
        "HOUDINI_USD_DSO_PATH=&")
    else()
      list(APPEND _test_env "PXR_PLUGINPATH_NAME=")
    endif()
    set_tests_properties(${Name} PROPERTIES ENVIRONMENT "${_test_env}")
  endfunction()

  add_hdmitsuba_test(camera_test tests/camera_test.cc)
  add_hdmitsuba_test(mesh_test tests/mesh_test.cc)
  add_hdmitsuba_test(geometry_processor_test tests/geometry_processor_test.cc)
  add_hdmitsuba_test(materialx_optimizer_test tests/materialx_optimizer_test.cc)
endif()

# --- Installation Rules ---
install(TARGETS hdMitsuba
  LIBRARY DESTINATION plugin/usd
  ARCHIVE DESTINATION plugin/usd
  RUNTIME DESTINATION plugin/usd
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/plugInfo.json
  DESTINATION plugin/usd
)

install(DIRECTORY resources
  DESTINATION plugin/usd
)

install(TARGETS hdmitsuba_ext
  LIBRARY DESTINATION lib/python/hdmitsuba
  ARCHIVE DESTINATION lib/python/hdmitsuba
  RUNTIME DESTINATION lib/python/hdmitsuba
)

