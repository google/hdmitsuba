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

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <absl/types/span.h>

#include "hdmitsuba/materialx/program.h"

namespace mitsuba::mtlx {

// Compacts `vec` in place to the elements at monotonically increasing indices
// `live`.
template <typename Vec>
inline void CompactVec(Vec& vec, absl::Span<const uint16_t> live) {
  for (size_t i = 0; i < live.size(); ++i) {
    if (i != live[i]) vec[i] = std::move(vec[live[i]]);
  }
  vec.resize(live.size());
}

// Reachability masks `{live_nodes, live_regions}` from program roots.
// `live_regions[k]` is empty when region `k` is dead, otherwise parallel to
// `prog.regions[k].nodes`.
std::pair<std::vector<uint8_t>, std::vector<std::vector<uint8_t>>>
ComputeLiveMask(const Program& prog);

// Scheduled program and compaction tables returned by `OptimizeProgram` so the
// compiler can compact parallel input textures and mesh attribute requests to
// only live entries in original order.
struct OptimizeResult {
  Program prog;
  // Maps compacted texture input index -> original texture input index.
  std::vector<uint16_t> live_inputs;
  // Maps compacted mesh attribute index -> original mesh attribute index.
  std::vector<uint16_t> live_attrs;
};

// Runs IR optimization and scheduling (`SimplifyClosures ->
// ExpandClosureParams -> PruneAndSchedule`), verifying stage invariants along
// the way. When `spectral_result` is true, wraps `prog.result_root` in
// unbounded `Op::ToSpectrum`.
OptimizeResult OptimizeProgram(Program prog, bool spectral_result = false);

// Validates SSA, region, closure, and stage invariants. Throws
// `std::logic_error` on any violation.
void VerifyProgram(const Program& prog, ProgramStage stage);

// Formats a program in human-readable SSA form grouped by
// `[uniform]` / `[opacity]` / `[surface]` / `[closures]` / `[region]` bands.
std::string DumpProgram(const Program& prog);

}  // namespace mitsuba::mtlx
