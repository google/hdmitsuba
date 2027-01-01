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

# Source this script to use an installed hdMitsuba:
#   source /path/to/hdmitsuba/setpath.sh

# The script path in bash or zsh.
_hdmitsuba_src="${BASH_SOURCE[0]:-${(%):-%x}}"
_hdmitsuba_root="$(cd "$(dirname "${_hdmitsuba_src}")" >/dev/null && pwd)"

export PATH="${_hdmitsuba_root}/bin${PATH:+:${PATH}}"
export PYTHONPATH="${_hdmitsuba_root}/lib/python:${_hdmitsuba_root}/lib/mitsuba/python${PYTHONPATH:+:${PYTHONPATH}}"
export PXR_PLUGINPATH_NAME="${_hdmitsuba_root}/plugin/usd${PXR_PLUGINPATH_NAME:+:${PXR_PLUGINPATH_NAME}}"
export DRJIT_NO_RTLD_DEEPBIND=1

if [ -n "${CONDA_PREFIX:-}" ] && [ -d "${CONDA_PREFIX}/lib" ]; then
  case "$(uname -s)" in
    Linux)
      if [ "${_hdmitsuba_root}" != "${CONDA_PREFIX}" ]; then
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      fi
      ;;
    Darwin)
      if [ -z "${DRJIT_LIBLLVM_PATH:-}" ]; then
        _llvm="$(find "${CONDA_PREFIX}/lib" -maxdepth 1 \( -type f -o -type l \) \
          \( -name 'libLLVM.dylib' -o -name 'libLLVM-[0-9]*.dylib' -o -name 'libLLVM.[0-9]*.dylib' \) \
          2>/dev/null | head -n 1)"
        if [ -n "${_llvm}" ]; then export DRJIT_LIBLLVM_PATH="${_llvm}"; fi
        unset _llvm
      fi
      ;;
  esac
fi

unset _hdmitsuba_src _hdmitsuba_root
echo "hdMitsuba environment set up."
