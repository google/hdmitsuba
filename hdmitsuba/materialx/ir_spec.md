# hdMitsuba MaterialX IR & Compilation Specification

This document specifies the unified MaterialX SSA IR (`Program`), its
compilation phases, stage invariants, and runtime execution contract in
`hdmitsuba/materialx/`.

---

## 1. Design Goals & Layer Boundaries

1. **One IR, one pipeline.** Values, symbolic texture samples (`Op::Image`),
   spectral conversions (`Op::ToSpectrum`), and BSDF closures (`Op::Closure*`)
   live in one flat SSA representation (`Program`), refined linearly from
   MaterialX lowering to a render-ready schedule.
2. **Progressive passes via plain free functions.** No abstract pass-manager
   framework—`ResolveImages` (`compiler.cc`) and `OptimizeProgram`
   (`optimizer.cc`: `SimplifyClosures`, `ExpandClosureParams`,
   `PruneAndSchedule`) transform `Program` by value, with explicit stage
   invariants checked by `VerifyProgram(prog, stage)`.
3. **Single source of truth for op metadata.** Every `Op` is declared once in
   `constexpr OpInfo kOpInfo[]` (kind, immediate kind, element-wise arity,
   purity, spatial variance, commutativity). The builder, verifier, dumper,
   and table compactor all drive off this table.
4. **Strict 1:1 file ownership (no duplicate logic):**
   - **IR Core (`program.h`, `ir_builder.h/.cc`)**: `Program`, `Region`,
     `Node`, `Op`, `kOpInfo[]`, and `IrBuilder` (per-scope LVN, constant
     folding, algebraic & affine rewrites, bottom-up `NodeFlag` inference).
     `program.h` and `ir_builder.h` have zero USD, MaterialX, Mitsuba, or
     Dr.Jit header dependencies.
   - **Stage 1 — Document (`document_builder.h/.cc`)**: `HdMaterialNetwork2 ->
     BuiltDocument` (`mx::Document` plus authored input provenance
     `param_sources` preserved across `upgradeVersion()`).
   - **Stage 2 — Lowering (`shader_lower.h/.cc`, `expr_lower.h/.cc`,
     `graph_resolver.h/.cc`)**: `BuiltDocument -> LoweredDocument`
     (`ProgramStage::Unresolved` BSDF, EDF, and displacement programs, plus
     pre-compaction `LoweredParamBinding`s for updatable parameters).
     `shader_lower` is the top-down entry point (`LowerMaterialXDocument`)
     walking shader/closure nodes and calling into `expr_lower` for
     value/dataflow expressions and `graph_resolver` for lazy `NodeGraph`
     call-frame / port resolution. Only short-circuits statically dead
     MaterialX subgraphs (`weight == 0`, `mix == 0/1`, `opacity == 0`) so
     unused textures aren't preloaded and dead warnings aren't fired. Does
     **not** perform whole-graph closure optimization, `two_sided`/`needs_tp`
     analysis, or spectral conversion.
   - **Stage 3 — Pure IR Optimization (`optimizer.h/.cc`)**: Whole-graph closure
     simplification, closure parameter expansion, DCE, selective constant
     hoisting, band scheduling, and table compaction (returning
     `OptimizeResult::param_remap`). Zero USD/MaterialX/`TextureCache`
     dependencies.
   - **Stage 4 — Pipeline & Plugins (`compiler.h/.cc`)**: Public API
     (`LowerMaterialXNetwork`, `CompileMaterialXNetwork`,
     `DiffMaterialXParams`, `TranslateUsdMaterialX`), `CollectLiveImages` (live
     `TextureKey` discovery and single-channel narrowing), `ResolveImages`,
     immutable `MaterialXParamState` construction, and Mitsuba plugin creation.
     `compiler.h` hides internal IR structs behind `LoweredMaterialX::doc` and
     `MaterialXParamState`.
   - **Runtime (`evaluator.h/.cc`, `bsdf.cc`, `bsdf_detail.h`)**: Pure execution
     of `ProgramStage::Scheduled` IR. No side-table spectrum registration, no
     default-normal stripping, no `F0ToIor` / `SafeDielectricIor` / opacity
     clamp recomputation.

---

## 2. Compilation Pipeline Overview

```
HdMaterialNetwork2 (Hydra / USD)
   │  Stage 1: BuildMaterialXDocument (document_builder.h/.cc)
   ▼
mx::Document (upgraded + stdlib)
   │  Stage 2: LowerMaterialXDocument (shader_lower + expr_lower + graph_resolver)
   │  Stage 4: VerifyProgram(Unresolved) + CollectLiveImages (compiler.cc)
   ▼
LoweredMaterialX [ProgramStage::Unresolved] — Values + Op::Image + Raw Closures
   │
   │  Pass 1: ResolveImages (compiler.cc)          [Unresolved -> Resolved]
   ▼
Program [ProgramStage::Resolved]        — Zero Op::Image; concrete SampleInput / UV
   │  Stage 3: OptimizeProgram (optimizer.h/.cc):  [Resolved -> Scheduled]
   │    Pass 2: SimplifyClosures    — thin_walled, opacity clip/fold, Dielectric(RT), two_sided, needs_tp
   │    Pass 3: ExpandClosureParams — Op::ToSpectrum, F0ToIor, SafeIor, clamps
   │    Pass 4: PruneAndSchedule    — DCE, 4-band schedule + regions, const hoisting
   ▼
Program [ProgramStage::Scheduled]       — Bands: uniform | opacity | surface | closures (+ regions)
   ├──► Evaluator (executes [uniform | opacity | surface] + regions)
   └──► MtlxBsdf  (executes [closures] + bsdf_detail.h kernels)
```

Image-free and image-bearing materials follow the **exact same pipeline**:
`LowerMaterialXNetwork` always lowers to `ProgramStage::Unresolved` and
populates `LoweredMaterialX::texture_keys`; `CompileMaterialXNetwork` always
runs `ResolveImages` (a fast no-op when `prog` contains no `Op::Image`) followed
by `OptimizeProgram`.

---

## 3. Core IR Layout & Flags (`program.h`)

`Program` lives in `namespace mitsuba::mtlx` with zero USD, MaterialX, Mitsuba,
or Dr.Jit dependencies. Variant-independent `std::vector<SymbolicImage>` and
`attr_requests` live alongside `Program` inside `mtlx_detail::LoweredProgram` in
`shader_lower.h` (`SymbolicImage` in `expr_lower.h`). See `program.h` for exact
struct definitions.

- **`Node` (12 bytes, trivially hashable):** `{op, channels, arity, flags, imm,
  args[3]}`. Inline args when `arity <= 3`, else `args[0]` indexes `extra_args`.
  Value/symbolic ops have `channels` in `1..4` and never hold `kInvalidNode`
  operands; closure ops have `channels == 0` and may hold `kInvalidNode` for
  optional inputs (`normal`, `tangent`, `curve_dir`, `tf_thickness`, `tf_ior`,
  `GenSchlickArg::kIor`, `Translucent` roughness). Generic graph walkers use
  `ForEachValidArg`.
- **`Region`:** Owns its own `nodes` and `extra_args` vectors plus
  `{height_root, tc_root}` for one `Op::HeightToNormal` slice. Before scheduling
  (`uniform_end == 0`), region-local `NodeId`s are `0 .. nodes.size() - 1`.
  After scheduling, operands `< uniform_end` reference hoisted uniform values in
  `prog.nodes`, and `>= uniform_end` reference `r.nodes[id - uniform_end]`.
- **4 scheduled bands in `Program::nodes` (+ `regions`):**
  - `[0 .. uniform_end)`: spatially invariant values (main + regions), with
    escaped non-`Param`, non-`{0, 1}` values (and cloned boundary-param
    constants) packed into `uniform_scalars_` via `uniform_offsets`.
  - `[uniform_end .. opacity_end)`: varying values for early cutout opacity.
  - `[opacity_end .. surface_end)`: remaining varying values (surface / expr).
  - `[surface_end .. nodes.size())`: BSDF closure DAG in topological post-order
    (`bsdf_root == nodes.size() - 1`).
  - `regions[k].nodes`: varying values per `HeightToNormal` region.
- **`NodeFlag` layout (8 bits):**

| Bit(s) | Flag | Scope | Meaning |
| :--- | :--- | :--- | :--- |
| `0..1` | `kNodeReadChannelsMask` | `SampleInput`, `SampleInputUV`, `Attr` | Read channel count (`1` or `3`). Included in LVN key. |
| `2` | `kNodeClipped01` | Value ops | Bottom-up proof: active channels guaranteed in `[0, 1]`. |
| `3` | `kNodeUnitNormal` | 3-ch Value ops | Bottom-up proof: finite unit-length 3-vector. |
| `4` | `kNodeClosureOpaque` | Closure ops | Bottom-up proof: layer throughput is identically `0`. |
| `5` | `kNodeClosureNeedsTp` | Closure ops | Top-down (`SimplifyClosures`): throughput feeds a `Layer` base. |

---

## 4. Opcode Taxonomy (`kOpInfo[]` in `program.h`)

- **Symbolic (`OpKind::Symbolic` — legal only in `ProgramStage::Unresolved`):**
  - `Op::Image` (`ImmKind::Image`): `{def_val}` (`arity == 1`, default UV) or
    `{u, v, def_val}` (`arity == 3`). Mixed-axis UV wrapping
    (`Periodic`/`Mirror`) and V-flip are lowered into `(u, v)` during Stage 2
    (uniform wrap modes stay in `TextureKey::wrap_mode`); eliminated by
    `ResolveImages`.
- **Value (`OpKind::Value` — executed by `Evaluator`):**
  - Leaves (`Const`, `Param`) and inputs (`SampleInput`, `SampleInputUV`,
    `Attr`; `is_varying = true`).
  - Geometry (`is_varying = true`): `GeomUV`, `GeomPosWorld`, `GeomNormalWorld`,
    `GeomTangentWorld`, `GeomBitangentWorld`, `GeomIncidentDir`, `NormalMap`,
    `HeightToNormal`.
  - Pure ops: 1/2/3-ary element-wise ops (`Neg`..`Fma`), vector/color ops
    (`Chan`, `MakeVec`, `Dot`, `Normalize`, `Cross`, `Rotate2D`, `Rotate3D`,
    `RgbToHsv`, `HsvToRgb`, `Blackbody`).
  - Spectral: `ToSpectrum` (`imm = 0` bounded `[0, 1]`, `1` unbounded;
    `is_pure = false`). Scalar inputs fold to `Clip01` (`imm = 0`) or identity
    (`imm = 1`) in `IrBuilder`; 3-channel outputs occupy `3` (bounded) or `4`
    (unbounded: `(c0, c1, c2, scale)`) channels.
  - Procedural noise: `CellNoise`, `Noise`, `Worley`, `Fractal`.
- **Closures (`OpKind::Closure` — executed by `MtlxBsdf`):**
  - Sentinels: `ClosureNull`, `ClosureOpaqueBlocker`.
  - Diffuse (`DiffuseArg`): `ClosureDiffuse`, `ClosureBurley`, `ClosureSheen`,
    `ClosureTranslucent`.
  - Microfacet (`MicrofacetArg` prefix + lobe args): `ClosureDielectric`,
    `ClosureConductor`, `ClosureGenSchlick`.
  - Hair (`HairArg`): `ClosureChiangHair`.
  - Combinators (`CombArg`): `ClosureLayer`, `ClosureAdd`, `ClosureMix`,
    `ClosureMultiply`.

---

## 5. Stage Details & Verification

- **Lowering (`shader_lower.cc`, `expr_lower.cc`, `graph_resolver.cc`):**
  `ProgramLowerState` holds program-wide state (`prog`, `images`,
  `attr_requests`, authored parameter handles) while `ScopeLowerState` scopes
  `IrBuilder` and expression caches per SSA scope (main program or
  `HeightToNormal` `Region`). `LowerSurface` walks the surface shader once to
  produce `{bsdf, opacity, edf}` roots.
- **Preload Discovery (`CollectLiveImages` in `compiler.cc`):** Runs
  `ComputeLiveMask(prog)` and narrows raw multi-channel images consumed solely
  through one `Op::Chan(k)` (plus alpha-only `Op::Chan(3)` on color-spaced
  images) to 1-channel textures, populating `LoweredMaterialX::texture_keys`.
- **Pass 1 (`ResolveImages`, `Unresolved -> Resolved`, in `compiler.cc`):**
  Replays live nodes through `IrBuilder`, replacing `Op::Image` with fallback or
  concrete `SampleInput` / `SampleInputUV` (with optional alpha `MakeVec` and
  OOB `Select`), collapsing `HeightToNormal` regions whose height becomes
  uniform.
- **Pass 2 (`SimplifyClosures`, in `optimizer.cc`):** Clips and folds
  `opacity_root == 0/1`, propagates `prog.thin_walled`, folds opaque/null
  combinators and zero-weight leaves, merges `Layer(Dielectric(R), Dielectric(T))`
  into `Dielectric(RT)` (including across `Mix`), clones paired `Dielectric(R)`
  tops with temporary `kScatterPairedRefl` so shared unpaired uses stay
  independent, marks `kScatterTwoSided` on unpaired `Dielectric(R)`, and sets
  top-down `kNodeClosureNeedsTp`.
- **Pass 3 (`ExpandClosureParams`, in `optimizer.cc`):** Expands `GenSchlick`
  `F0ToIor` (when `!two_sided`), `SafeDielectricIor`, roughness / weight /
  absorption clamps, and wraps closure spectral operands (plus `result_root`
  when `spectral_result` is true for EDF programs) in `Op::ToSpectrum`.
- **Pass 4 (`PruneAndSchedule`, in `optimizer.cc`):** Backward DCE via
  `ComputeLiveMask`, 4-band scheduling (+ varying region slices), selective
  hoisting of escaped uniform values and boundary `0.0`/`1.0` clones for
  `NormalMap` / `HeightToNormal` scale and microfacet roughness, and monotonic
  table compaction (`params`, `attr_names`, `inputs`).

### Stage Verification (`VerifyProgram(prog, stage)`)
- **`ProgramStage::Unresolved`**: Valid `consts`, `extra_args` bounds,
  topological order, `uniform_end == 0`, region isolation, no `Op::ToSpectrum`
  inside regions, `OpInfo` / closure arity, required-operand, and `imm` checks,
  closure vs. value operand types.
- **`ProgramStage::Resolved`**: `Unresolved` + zero `OpKind::Symbolic` nodes.
- **`ProgramStage::Scheduled`**: `Resolved` (replacing `uniform_end == 0` with
  valid 4-band boundaries and allowing region operands `< uniform_end`),
  uniform band contains only non-varying `Value` ops, closure band contains only
  `Closure` ops, non-scalar spectral closure operands are `Op::ToSpectrum`,
  `GenSchlickArg::kIor` valid whenever `!two_sided`, `kScatterPairedRefl`
  cleared on `ClosureDielectric`, every `ClosureLayer` top has
  `kNodeClosureNeedsTp`, `bsdf_root == nodes.size() - 1` (if set),
  `opacity_root < opacity_end` and `IsClipped01(opacity_root)` (if set),
  `uniform_offsets.size() == uniform_end`.

---

## 6. Runtime Execution Contract (`evaluator.cc`, `bsdf.cc`, `bsdf_detail.h`)

- **`Evaluator`**: Initialized via `Init(props)` and executes
  `[0 .. surface_end)` and `regions` (never inspecting
  `[surface_end .. nodes.size())`). `Op::ToSpectrum` clips bounded inputs to
  `[0, 1]` across all variants, then runs `FetchCoeffs` on spectral (which
  clamps unbounded inputs to `>= 0`), `luminance` on mono, and RGB passthrough
  on RGB; uniform `Op::ToSpectrum` nodes hoist into `uniform_scalars_` and
  re-evaluate attached under AD through the standard uniform pipeline (skipped
  inside `HeightToNormal` region re-evaluations). `Eval3` unwraps
  `Op::ToSpectrum` on `result_root` to return RGB.
- **`MtlxBsdf`**: Reads closures directly from
  `eval_.GetProgram().nodes[surface_end .. nodes.size())` and evaluates spectral
  operands via `eval_.EvalSpectrum(id, wavelengths, state)`.
