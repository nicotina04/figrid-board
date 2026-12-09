# figrid-board Agent & Engineering Rules

> Single source of truth for AI coding agents working in `nicotina04/figrid-board` (`https://github.com/nicotina04/figrid-board`). Keep `CLAUDE.md` as a thin pointer to this file.

## 1. Repository Role & Crate Boundaries

- `figrid-board` is the SSOT Gomoku library (`figrid_board`) and Piskvork engine (`pbrain-figrid`) supporting 15×15 (`size15`) and 20×20 (`size20`), rules `0` (Freestyle), `1` (Standard), `4` (Renju), `9` (Caro), and `17` (`RuleSet::Omok`).
- **crates.io packaging rules** (`Cargo.toml`):
  - `include = [...]` is an explicit allowlist. Do not add research outputs, experiment scripts, or large binaries to it.
  - `embed-weights` and `release-models` MUST stay OFF by default (`default = []`). Never upload private models or weights to public Git or crates.io.
  - Published `.crate` size must stay well under crates.io's 10 MiB limit (~3.2 MiB as of 1.6.1).
- **Git identity**: `nicotina04 <devherdson@gmail.com>` (never company email).

## 2. Public API & Release Default Invariants

- **Do not add fields to `Board`**: `Board` exposes 10 public fields without `#[non_exhaustive]` and is locked by `tests/board_public_api_compat.rs`.
- **Keep `SearchProfileSnapshot` and public `Searcher` signatures compatible** across patch/minor releases.
- **No dead hot-path remnants**: when removing discarded/rejected features, remove all branches and fields from `alpha_beta`, `qsearch`, `order_moves`, `vct`, and `codebook_eval`. Keep public setters only as empty no-op stubs if backwards compatibility requires them.
- **Release defaults must match verified defaults**: keep `Searcher::new()` and `bin/pbrain_engine.rs` aligned (e.g. `prior_reply`, `forced_skip_eval`, `qfive_prefilter`, `paired_threats`, `packed_open_twos`, `sparse_fives`, `direct_winning_child`, `retry_full`, `root_beta_cut`, `double_three_forcing`, `one_reply_ext` ON by default since 1.6.0–1.6.2). Always inspect the startup `MESSAGE config:` line when verifying binaries.
- **No research harness hooks in `src/` or `bin/` on `main`**: environment/diagnostic toggles such as `FIGRID_SERIES_*`, `PILOT_*`, or ad-hoc telemetry belong in isolated research sandboxes, never in public releases.

## 3. Hot-Path Performance Engineering Rules

Follow `noru-tactic` `docs/gomoku/measurement_protocol.md` (R1–R25), especially R21–R25:

1. **Seam audit (R21)**: whenever module A is optimized, inspect both its callers and callees for leftover heap allocations, full-board/per-direction rescans, integer division in inner loops, dual-color work when only one side is needed, or scalar fallbacks.
2. **Sub-stage profiling (R22)**: never sign off on coarse timers (`eval_ns`, `policy_ns`, `movegen_ns`) alone. Break any stage ≥10% of total search time into sub-stages (`forward`, `recompute`, `aggregate`, `restore`, `dirty_list`, allocations) before concluding optimization.
3. **Zero dynamic allocation in hot loops**: preallocate per-ply, qsearch, VCT, and policy scratch buffers (`PlyScratch`, `QSearchScratch`, `VctScratch`). No `Vec`, `HashMap`, or temporary `String` allocations inside `alpha_beta`, `qsearch`, `order_moves`, `vct_or`/`vct_and`, or incremental evaluation calls.
4. **Portable SIMD + exact scalar parity (R23)**:
   - Guard AVX2 intrinsics with `#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]`.
   - Always maintain an exact scalar fallback and unit test bit-exact / numerical agreement between AVX2 and scalar paths.
   - Verify compilation and tests under BOTH default portable `RUSTFLAGS` and `RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+crt-static"`.
5. **Zero warnings across feature combinations**: guard `codebook-eval`-only helpers/tests cleanly so `cargo check --lib` compiles with 0 warnings under default features as well as `codebook-eval`, `board20,codebook-eval`, and `embed-weights,codebook-eval`.
6. **Tree-preserving optimizations require bit identity**: any refactor/speedup not intended to change search decisions MUST match `(move, depth, eval, nodes)` 100% at fixed depth. Even a 1-node delta is a blocker to diagnose or separate into a tree-change experiment.

## 4. Required Verification Before Commit / Publish

On Windows MSVC, initialize `vcvars64.bat` before running `cargo`.

1. **Portable feature matrix** (default `RUSTFLAGS`, `--locked`):
   - `cargo check --lib --locked` (0 warnings)
   - `cargo test --lib --test board_public_api_compat --test codebook_public_api_compat --test multi_size --test public_codebook_asset --locked`
   - `cargo test --lib --bin pbrain-figrid --test board_public_api_compat --test codebook_public_api_compat --test multi_size --test public_codebook_asset --locked --features codebook-eval`
   - `cargo test --lib --bin pbrain-figrid --test board_public_api_compat --test codebook_public_api_compat --test multi_size --test public_codebook_asset --locked --features board20,codebook-eval`
   - `cargo test --lib --bin pbrain-figrid --test board_public_api_compat --test codebook_public_api_compat --test multi_size --test public_codebook_asset --locked --features embed-weights,codebook-eval`
   - `cargo check --lib --tests --benches --examples --bin pbrain-figrid --bin ngcb-convert --bin t1-eval-dump --bin rq582-search-profile --bin rq587-threat-field-check --bin cb-d1-ab --locked --features embed-weights,codebook-eval`
2. **Release `x86-64-v3` 100k invariant gates** (`RUSTFLAGS=-C target-cpu=x86-64-v3 -C target-feature=+crt-static`):
   - `cargo test --release --lib --locked --features embed-weights,codebook-eval quantized_directional_delta_100k_mixed_make_undo_full_rebuild_equality -- --ignored`
   - `cargo test --release --lib --locked --features embed-weights,codebook-eval packed_line_windows_100k_make_undo_full_rebuild_equality -- --ignored`
   - `cargo test --release --lib --locked --features embed-weights,codebook-eval full_vocab_quantized_incremental_matches_refresh_on_both_paths`
3. **Fixed-depth parity & packaging** (before release):
   - Fixed-depth benchmark check verifying 0 `(move, depth, eval, Node)` mismatches and expected NPS.
   - `cargo package --list` and `cargo publish --dry-run --locked`.

## 5. Governance References (`noru-tactic`)

- Measurement protocol SSOT: `docs/gomoku/measurement_protocol.md` (R1–R25, preregistration, verdict grades, reopening triggers).
- Closed card registry: `docs/gomoku/card_registry.toml` (check `engine_version` / NPS / depth baselines before citing prior `NEUTRAL` or `REJECTED` results).
