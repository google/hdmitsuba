// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "hdmitsuba/traversal.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>

#include <absl/strings/str_cat.h>
#include <mitsuba/core/object.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE

using mitsuba::Object;

void TraversalCallback::put_value(std::string_view name, void* value,
                                  uint32_t /*flags*/,
                                  const std::type_info& type) {
  data.insert({absl::StrCat(prefix_, name), {value, type}});
}

/// Actual implementation for Object references [To be provided by subclass]
void TraversalCallback::put_object(std::string_view name, Object* value,
                                   uint32_t /*flags*/) {
  if (!recurse_objects_ || value == nullptr ||
      !hierarchy_.insert(value).second) {
    return;
  }
  std::string full_name = absl::StrCat(prefix_, name);
  objects.try_emplace(full_name, value);
  std::string saved_prefix = std::move(prefix_);
  prefix_ = absl::StrCat(full_name, ".");
  value->traverse(this);
  prefix_ = std::move(saved_prefix);
}

PXR_NAMESPACE_CLOSE_SCOPE
