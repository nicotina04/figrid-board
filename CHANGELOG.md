# Changes

## 1.6.2 (2026-12-09)

* Two tactical search improvements, on by default in `Searcher` and `pbrain-figrid`:
  * Classify and expand double-three threats in forcing move ordering and quiescence search (`Searcher::set_use_double_three_forcing`, `NORU_DOUBLE_THREE_FORCING`, default ON).
  * Extend single forced replies (`SoundReply::OnlyBlock`) by +1 ply within bounded depth/ply limits (`Searcher::set_use_one_reply_ext`, `NORU_ONE_REPLY_EXT`, default ON, guarded by `ply < 24 && depth <= 10 && one_reply_ext_used < 6`).
* Verified in matched-opening external games (1,000 ms/move, KG12 balanced openings `806..999`, 194 openings × 2 colors = 388 games per arm):
  * Against Pela: `323.0/388 (83.25%)` vs `1.6.1` `300.0/388 (77.32%)` (`+23.0` points / `+5.93 pp`, paired 95% CI `[+4.5, +41.5]`, Black `+13.0`, White `+10.0`, 0 errors).
  * Exploratory benchmark vs Rapfi 0.43.01 (Mix9svq NNUE, 1 thread, 1,000 ms, KG12 `0..49`, 100 games/arm): `1.0/100 (1.00%)` for both `1.6.1` and `1.6.2`.

## 1.6.1 (2026-12-09)

* Bit-identical search, codebook evaluator, quiet policy and root VCT speedups with no public API changes:
  * Precomputed dirty-cell and direction tables with a zero-lookup `LinePatternUndoStack`, deferred full-vocabulary lookup, read-only 1-ply leaf delta evaluation and dirty-region mask backup/restore.
  * Per-color lazy codebook materialization and branchless AVX2 quantized scoring in `ExactI8Codebook`.
  * Zero-allocation quiet policy scoring (AVX2 kernel for dim-32 width-16), preallocated per-ply search/quiescence scratch buffers, and TT-move-first non-PV ordering.
  * Incremental `board.zobrist` and reusable transposition table / scratch buffers in root VCT.
* Verified identical `(move, depth, score, nodes)` across 64 fixed-depth-9 positions (`1,069,501` nodes) and 24 multi-rule + 20x20 parity checks; ~3.3x-3.5x higher NPS (-65% to -67% time) at fixed depth 9 and +1.09 mean completed ply at 1 s/move.

## 1.6.0 (2026-12-02)

* Speed up Freestyle threat classification, immediate-five checks, quiet move ordering and terminal-child search.
* Reuse packed patterns, reversible policy tokens and affected-cell lists in the codebook evaluator.
* Enable prior replies, forced-reply evaluation skipping, full-window retries and root beta cutoffs by default.

## 1.5.0 (2026-11-11)

* Four search changes, on by default in `Searcher` and in `pbrain-figrid`:
  * The transposition table is kept between searches (`Searcher::set_keep_transposition_table`, `NORU_KEEP_TT`)
    in the quantized codebook searches. It is cleared when the rule set, the weights or the evaluation scale
    change, by `Searcher::clear_transposition_table`, and by the engine at `START` and `RESTART`. A search result
    now depends on the searches made before it on the same `Searcher`; clear the table where a search has to be
    reproducible on its own.
  * When a search is interrupted inside an iteration, a root move which that iteration finished with a score above
    the lower bound of its window replaces the move of the last completed depth
    (`Searcher::set_use_partial_iteration`, `NORU_PARTIAL_ITERATION`). The reported depth stays the last completed one.
  * Reverse futility pruning at non-PV nodes with at most three remaining plies: the static evaluation is returned
    when it exceeds beta by 5 per remaining ply, unless the opponent has a cell that completes a five or makes an
    open four, a double four, a four-three or a double three (`Searcher::set_use_reverse_futility`,
    `NORU_REVERSE_FUTILITY`). Codebook searches only.
  * The forced-reply restriction that 1.4.0 carried as an opt-in switch is on
    (`Searcher::set_use_forced_restriction`, `NORU_FORCED_REPLY_RESTRICTION`): in front of a five-threat only the
    own five or the single block is searched. Freestyle and Standard; it changes nothing under the other rules.
* Each switch set to off restores the previous behaviour. With all four off the search is identical to 1.4.0: the
  same move, score, depth and node count on every fixed-node search compared (Freestyle, Standard, Omok, Caro,
  Renju, 20x20 and the flat evaluator, 171 to 180 searches each).
* Measured against 1.4.0 with the same release models in both builds:
  * Against Pela at 1000 ms per move, 200 balanced openings with both colours: 257.5/400 against 195.5/400
    (+15.5 percentage points, paired 95% interval +10.0 to +21.1). Mean completed depth in those games went from
    6.90 to 7.67 at the same time per move. The run was cut by a system restart after 300 of its 800 games and
    completed by cell; each part alone is positive.
  * Self-play against 1.4.0 at 200 ms per move, 1,200 games per setting: Freestyle 74.9%, Standard 69.3%,
    Omok 62.8%, Caro 63.0%, Renju 61.2%, 20x20 72.6%. Same-model self-play overstates the difference against
    another engine, as the two Freestyle figures show.
  * One opponent and one time control against an external engine; not a general ranking.

## 1.4.0 (2026-11-05)

* Quiescence search answers a forced reply before standing pat: when the opponent
  has exactly one five-completing cell, that block is searched before stand-pat,
  beta cutoff or the quiescence ply cap, and an immediate own five or a double
  five-threat is scored as a mate first. Applies to Freestyle and Standard, where
  the completing cell is the full reply set.
* Make 15x15 and 20x20 positions available together through the shared
  `bitboard::BitBoard` trait and generic `position::Board<B>`. Keep the existing
  two/four-word storage and statically specialized search/caches. Preserve old
  crate-root aliases, including the `board20` default-alias selector.
* Let one `pbrain-figrid` executable accept `START 15` and `START 20`, retaining
  the independently trained 20x20 model and all 15x15 rule models/scales.
  Preserve INFO before START and support size changes and RESTART in-process.
* Fixed-depth comparison against the published 1.3.0 binaries: identical move,
  depth, evaluation and displayed node count on all 248 positions across six configurations.

## 1.3.0 (2026-10-20)

### GitHub Windows binaries

* Promote the KataGomo-relabeled Freestyle 15x15 and Caro models. In preregistered
  2,400-game, 1-second-per-move comparisons against the prior model, point scores
  were 61.69% for Freestyle (paired 95% CI 59.77-63.54%) and 53.96% for Caro
  (52.13-55.77%). These are selected-opening same-engine comparisons, not a general
  ranking against KataGomo or other engines.
* Keep the 1.2.0 models and scales for Standard, Korean Omok, Renju and 20x20.
* Store all five embedding tables as exact INT8 values with per-channel INT16 offsets;
  retain the INT16 head/factors and established accumulator/scoring arithmetic.
  Every INT16 embedding value reconstructs exactly. Model storage and resident
  weight memory decrease; measured speed was effectively unchanged.
* Private model assets remain in the matching `models-1.3.0` release. Public source
  and crate default assets do not contain these weights. See [release builds](docs/release-models.md).

### Added

* `ExactI8Codebook` and `ngcb-convert --exact-i8 INPUT OUTPUT`. Invalid shapes,
  scales, bias, byte counts, reconstruction overflow and channels spanning more
  than 255 are rejected; there is no lossy clipping.
* `release-models` feature for self-contained GitHub builds using an explicit
  `FIGRID_RELEASE_MODEL_DIR`. External JSON/NGCB1 model loading remains supported;
  the pbrain also accepts the exact `.ngcb8` format.

### Search API

* `Searcher::set_stop_flag(Option<Arc<AtomicBool>>)`: stop a running search from another thread. The search checks
  the flag every 128 nodes and returns the best move of the last completed depth. The root VCT prover keeps its own
  time budget. The searcher never clears the flag.
* `Searcher::set_progress_callback(Option<ProgressCallback>)` with `SearchProgress { depth, score, best_move, nodes,
  elapsed }`: called on the searching thread after every completed iterative-deepening depth.
* Both are off by default; with them unset the search is identical to 1.2.0 (fixed-depth bestmove, depth, eval and
  nodes on 30 Freestyle and 20 Renju positions).

## 1.2.0 (2026-10-09)

### Added

* **Korean omok rule** (`RuleSet::Omok`; pbrain `INFO rule 17`, a figrid extension next to the Gomocup codes): both
  sides win only with exactly five, and neither side may play a double-three. Double-fours and overlines are legal; an
  overline does not win. The double-three test is the Renju detector run for the side to move without its double-four
  and overline checks: a three is a line that one more stone turns into an exact-five straight four, and it only
  counts if that completing move is not itself a double-three. Search candidates, both sides of the VCT prover and the
  final move are filtered for either colour. `renju::omok_foul` / `renju::is_forbidden_omok` and
  `Board::side_to_move_has_forbidden_points` are public.
* Checks: unit tests for both colours (double-three forbidden, double-four and overline legal, overline not a win);
  30 self-play games under rule 17 against an independent Python referee played no forbidden move. Search under rules
  0, 1, 4, 9 and on 20×20 is identical to 1.1.0 (fixed-depth bestmove, depth, eval and nodes, 30 positions each).

## 1.1.0 (2026-10-09)

### Changed

* **More selective search: about 1.3 plies deeper at 2 s per move.** Two changes, on by default in `pbrain-figrid`:
  * A move whose only threat value is occupying the square where the opponent would make an open or broken three is
    no longer forcing. Such moves were exempt from late-move pruning and reductions yet produced a beta cutoff less
    often than ordinary quiet moves (1.5% vs 3.8% at depth-1 nodes); they now sit in the quiet tier. Fives, fours,
    four blocks and own threes are unchanged.
  * A per-move quiet policy: a shared-weight MLP (213 → 16 → 1, about 3,400 parameters) scores every quiet legal
    move at nodes with at least two remaining plies from the codebook evaluator's own state (cell activation,
    direction embeddings and their pairwise interaction, threat kinds). Quiet moves are ordered by it; at non-PV
    nodes, quiet non-killer moves from rank 8 among quiet moves are pruned, and the policy-rank LMR/LMP schedule
    applies. Threat moves keep their tiers. The model is embedded (`models/policy_move_v1.pgm1`, 13.8 KB) and applies
    to full-vocabulary dim-32 codebooks, including the per-rule and 20×20 models of the release build.

  Mean depth on 40 positions at 2 s: 8.32 → 9.60. Against Pela at 2000 ms per move on matched seeds: +27.5 over 800
  games per arm (four blocks, all positive). Against Squirrel, KataGomo, JAX, Embryo and Rapfi: +30 over 1,000 games,
  every opponent positive. Renju +13, Caro +0.5 and 20×20 +6 over 200 games each against Pela. The release build
  matches the measured research build exactly: identical bestmove, depth, eval and node count at fixed depth on 40
  positions under rule 0 and 30 each under rules 4 and 9 and on 20×20.

### Added

* `policy_move::PolicyMove` (`PGM1` format) with `Searcher::set_policy_move`, and
  `Searcher::set_demote_preempt_three`. Both are off in a newly constructed `Searcher`.
* `pbrain-figrid` switches: `NORU_POLICY_MOVE` (unset: embedded model; `off`; or a `PGM1` file) and
  `NORU_DEMOTE_PREEMPT_THREE=off`. With both off the search is identical to 1.0.

## 1.0.1 (2026-10-08)

Packaging and documentation only; the library and the engine are identical to 1.0.0.

* The crate package now lists the files it ships (`include`) instead of excluding research material. It carries the
  library, `pbrain-figrid`, the `ngcb-convert` and `t1-eval-dump` model tools, the default models, the bench and the
  public-API tests. Research and audit binaries, examples, reports and experiment records stay in the repository only.
  `cargo install figrid-board` therefore installs three binaries instead of thirty.
* README updated for 1.0: download section for the 15×15 and 20×20 engines, `board20`, `search_vct_exact`, and the 1.0
  measurement row.

## 1.0.0 (2026-10-08)

### Added

* 20×20 board (Gomocup Freestyle / Fastgame) behind the `board20` cargo feature. The board side is a compile-time
  constant, so the 15×15 and 20×20 engines are separate builds of the same source; the 15×15 build is unchanged.
  Under `board20`, bitboards hold 400 cells in four 128-bit words, `Move` indices run to 399, and `pbrain-figrid`
  answers `START 20`. Build the 20×20 engine with `--features codebook-eval,board20` and ship it as
  `pbrain-figrid_20.exe` next to the 15×15 `pbrain-figrid.exe`. GomocupJudge picks the `_20` executable for 20×20
  games.
* `vct::search_vct_exact`: an analysis entry point to the VCT prover. Only an actual five ends a line, so open and
  double fours are played out, and the first attack can be pinned to one move. Iterating `max_depth = 2k − 1` gives
  the minimal number of attacker moves `k` to a five against every defence the prover considers. The engine's own
  prover is unchanged.

### Changed

* Search is about 1.4× faster at equal depth, with identical results. The full-vocabulary codebook state now
  recomputes, for each cell on a line through the move, only that line's window instead of all four. Re-reading the
  three unchanged windows had cost about a quarter of search time. qsearch also returns an immediate five's score
  without making the move. Fixed-depth bestmove, depth and eval are identical to 0.10.0 on 40 positions each under
  rules 0, 1, 4 and 9 and on 20×20 (1.25–1.55× faster). Against Pela at 2000 ms per move the faster build scored
  335.5/600 vs 313/600 for 0.10.0 on the same seeds.
* `cb2vec` 0.2.2 → 0.3.2 (codebook evaluation is bit-identical).

## 0.10.0 (2026-10-04)

### Added

* Renju (`rule 4`). New module `renju` (`foul`, `is_forbidden`, `Foul`): a black move is forbidden when it does
  not make an exact five and makes a double-four (same-line double fours included), a double-three (a three only
  counts if its straight-four completion is itself not forbidden, checked recursively) or an overline. Black never
  plays a forbidden point anywhere: `Board::is_legal_move`, search candidates, the VCT attacker and defender lists
  and the pbrain final move all filter it, so a white four whose only blocks are forbidden is a win for white.
  `pbrain-figrid` accepts `rule 4`.
* `Board::is_forbidden_for_side_to_move`.
* Per-rule models in `pbrain-figrid`: `FIGRID_CODEBOOK_WEIGHTS_{STANDARD,CARO,RENJU}` with a mandatory
  `NORU_CODEBOOK_EVAL_SCALE_{STANDARD,CARO,RENJU}` (a model without its scale refuses to start).
* `Searcher::set_codebook_eval_scale`, a per-searcher override of the process-wide codebook eval scale.

### Changed

* `Board::is_legal_move` returns `false` for a Renju forbidden point when black is to move. It is unchanged for
  every other rule and for white.

Validation: the forbidden-move detector agrees with GomocupJudge `check_forbid` on 513,504 empty cells of random
boards (5,550 forbidden, 0 mismatches); 1,000 Renju games refereed by the judge rule had 0 forbidden black moves;
GomocupJudge `test_zip_rules.py` passes Freestyle (15×15), Standard, Renju and Caro including self-play. Freestyle,
Standard and Caro play is unchanged: fixed-depth move, eval and node counts are identical to 0.9.2 on 180
position/rule pairs, and a process with per-rule models plays each rule exactly like that model alone.

## 0.9.2 (2026-10-01)

### Fixed

* Caro now follows GomocupJudge `rule 9`, the code the Gomocup Caro league
  sends: exactly five wins, an overline does not, and a five is void only when
  opponent stones block both ends; the board edge does not block. Before, Caro
  counted overlines as wins and treated the edge as blocking, and `pbrain`
  mapped `rule 9` to nothing and silently played Freestyle, failing the
  judge's `caro_specific` probe.
* `pbrain-figrid` answers `INFO rule` with `ERROR - unsupported rule N` for
  rules it does not model (Renju, continuous, bare `rule 8`), and refuses to
  move under them, instead of playing Freestyle. Managers send the rule after
  `START`, so the `START` check alone never fired.

### Added

* `RuleSet::line_wins_with_edges`, the win test with off-board terminals
  counted separately; `RuleSet::line_wins` keeps its signature.
* A randomized test that checks every five detector (`check_win`, the slow and
  pattern-table threat classifiers, and the immediate-five scan) against a port
  of the GomocupJudge win check for Freestyle, Standard and Caro.

Freestyle and Standard play is unchanged: fixed-depth move, eval and node
counts are identical to 0.9.1 on 120 positions.

## 0.9.1 (2026-09-30)

### Fixed

* `pbrain-figrid` now answers `START` with `OK` as its first line and prints the
  one-time `MESSAGE config:` line after it. 0.9.0 printed the config message
  first, which broke managers and harnesses that read the `START` reply
  strictly.

## 0.9.0 (2026-09-30)

### Breaking

* Removed closed, default-off experiment stacks together with their
  environment variables and modules: the root-candidate stack
  (`candidate_local_ensemble`, `candidate_ranker`, `codebook_sidecar`,
  `relation_fusion_gate`, `relation_lite`, and the public `rq423_root_accept`
  module; `NORU_CANDIDATE_LOCAL_*`, `NORU_CANDIDATE_RANKER*`,
  `NORU_MULTI_HEAD_SELECTOR`, `NORU_RQ423_*`, `NORU_RELATION_LITE_*`,
  `NORU_RELATION_FUSION_*`, `NORU_DEF_RELATION_*`, `NORU_CODEBOOK_SIDECAR`,
  `NORU_CODEBOOK_SCORE_MODE`, `NORU_CODEBOOK_SCORE_SCALE`,
  `NORU_CODEBOOK_MIN_PLY`, `NORU_CODEBOOK_ROOT_*`), relation UE features
  (`NORU_RELATION_UE`; `features::RELATION_UE_*`,
  `features::relation_ue_pair_index`, `features::relation_ue_multi_index`),
  the defensive open-four probe (`NORU_DEFENSIVE_OPEN4_PROBE*`), and the root
  defensive VCT veto (`NORU_ROOT_DEFENSIVE_VCT_VETO*`).
* Removed `Searcher::audit_root_candidates`, `search::RootSearchAudit`, and
  `search::RootCandidateAudit`, and the `relation-lite-val`,
  `relation-root-audit`, and `rq423-feature-dump` binaries.
* Removed switches whose default was the only behavior in use; that default
  is now hardcoded: `NORU_ROOT_VCT` (root VCT always runs),
  `NORU_WEAK_ATTACK_CAP` / `NORU_WEAK_ATTACK_CAP_ROOT_ONLY` (no cap),
  `NORU_FIVE_STONE`, `NORU_CONV_KERNELS`, and `NORU_NO_COMPOUND` (all NNUE
  feature sections always emitted), and the threat-field / staged move-picker
  environment switches (`NORU_USE_THREAT_FIELD`, `NORU_USE_LAZY_THREAT_FIELD`,
  `NORU_STRESS_THREAT_FIELD`, `NORU_USE_TAIL_THREAT_MATERIALIZE`,
  `NORU_USE_MOVE_PICKER`; the `Searcher::set_use_*` setters remain).
* `pbrain-figrid` always uses the quantized codebook kernel
  (`FIGRID_CODEBOOK_QUANT` / `NORU_CODEBOOK_EVAL_QUANT` removed), and
  `FIGRID_CODEBOOK_WEIGHTS` is the single codebook loader knob
  (`FIGRID_CODEBOOK_EVAL`, `NORU_CODEBOOK_EVAL`, and
  `NORU_CODEBOOK_EVAL_MODEL` removed; use `FIGRID_CODEBOOK_WEIGHTS=off` or a
  path instead).
* `pbrain-figrid` fails closed: any non-empty `NORU_*` / `FIGRID_*` variable
  outside its known list prints `ERROR unknown engine variable <NAME>` and
  exits with status 2. An empty value now means "default" for boolean
  switches (previously an empty value enabled some of them).

### Added

* Full-vocabulary codebook models: the untruncated 199,827-id pattern space
  (`pattern_table::FULL_PATTERN_NUM_IDS`, `full_ids_for_cell`,
  `full_swap_id`, `warm_full_vocab`) next to the legacy 4,266-id table. Codebook
  weights of either size load, quantize, and evaluate on both the float and
  the quantized incremental path, including the directional-delta journal;
  `CodebookWeights::num_ids`, `is_full_vocab`, and
  `deterministic_with_num_ids`. Legacy models evaluate bit-identically.
* NGCB1 binary codebook weight format (`CodebookWeights::from_ngcb1_bytes`,
  `to_ngcb1_bytes`, and `from_bytes_auto`, which detects NGCB1 or JSON), used
  by `pbrain-figrid` for external models. New `ngcb-convert` and
  `t1-eval-dump` (bit-exact static-eval dump) binaries.
* Opt-in search features, all off by default: policy-table quiet-move
  ordering (`NORU_POLICY_ORDER`, legacy or full-vocabulary `PCB1v1` tables,
  with order-preserving desaturation at load), policy-rank reductions
  (`NORU_POLICY_REDUCE`), and the sound forced-reply restriction
  (`NORU_FORCED_REPLY_RESTRICTION`, `Searcher::set_use_forced_restriction`)
  with the new `p4r0_census` module and `p4r0-forced-census` binary.
* `pbrain-figrid` announces its effective configuration once as a
  `MESSAGE config: ...` line before the first `START` reply and reports an
  invalid policy table at startup. New `search::runtime_config_summary`;
  `search::codebook_eval_scale` is now public.

### Fixed

* Aspiration windows in `Searcher::search` widen again on fail-low: the
  window-doubling statement had been lost inside a comment, so fail-low
  re-searches stepped by a constant margin. The codebook search paths were
  not affected.

## 0.8.8 (2026-09-16)

* Speed up `Board::candidate_moves` with precomputed neighborhood bitmasks,
  preserving the complete candidate order, public Board layout, and evaluator.
  The existing incremental candidate-frontier path remains unchanged.
* Verify 180,000 make/undo candidate vectors, 1,200 root replay records, and
  12 complete fixed-node games with root VCT disabled. Library/product tests
  pass with default and all features. See [the audit](docs/candidate_mask_0_8_8.md).
* Non-frontier search took about 4–5% less time in the measured corpus.
  The shipped pbrain already uses the frontier and showed no demonstrated
  speed improvement. This release makes no playing-strength claim.

## 0.8.7 (2026-09-13)

* Fix missing defender broken-four counters in VCT search. A move creating
  `X.XXX`, `XX.XX`, or `XXX.X` can force the attacker to respond even when
  optional attacking gap-fours are disabled. The indexed, fast, and scalar
  counter classifiers now include these threats independently of that attack
  option, preventing the reproduced false winning proofs.
* Add regression coverage for three recorded counterexamples, board
  restoration, both colors, and rotated/reflected positions. Attack generation,
  evaluator weights, and the deployed codebook runtime are unchanged.
* Fix builds of the optional graph and quantization census tools after the legacy engine
  removal by dropping its obsolete source references. Historical provenance
  snapshots and census calculations are unchanged.
* This is a correctness fix. A separate 256-game comparison using identical
  research Mix9svq weights finished 129 wins and 127 losses for the fix
  (50.39%; paired 95% interval 49.22%–51.56%). It did not establish a
  playing-strength improvement and is not a measurement of the deployed
  CB2Vec evaluator.

## 0.8.6 (2026-08-25)

* **Directional-delta codebook materialization is now the default** for
  `IncrementalQuantizedCodebookEval::new` and for `Searcher`. The path is
  bit-identical to the legacy full-recompute materialization (verified by
  replaying 500 archived games — 8,873 incremental evaluations — with
  byte-identical value dumps) and roughly halves materialization cost;
  in engine profiling the switch lifts search throughput by ~1.7x at a
  2-second time budget. `new_with_directional_delta(_, false)` and
  `Searcher::set_use_codebook_directional_delta(false)` remain available
  to A/B the legacy path; no new options are introduced.

## 0.8.5 (2026-07-27)

* Consume standalone
  [`cb2vec`](https://github.com/nicotina04/cb2vec) directly from
  crates.io and remove the temporary nested workspace copy. This changes
  dependency provenance only; FIGRID's public API and runtime behavior are
  unchanged.
* Preserve the historical 0.8.2 and 0.8.3 `Cargo.lock` bytes under
  `audit/provenance` for archival audit builds while the live dependency lock
  advances to registry CB2Vec.
* Advance the optional dependency to CB2Vec 0.2.2,
  making the current standalone training, PTQ, native binding, and adoption
  documentation discoverable without changing FIGRID's evaluator arithmetic.
* Describe the engine as a combination of a NORU NNUE ordering model and an
  optional CB2Vec codebook leaf evaluator. Update the crates.io package
  description so FIGRID is no longer presented as NNUE-only.

## 0.8.4 (2026-07-26)

* **Promote the reusable codebook runtime into the independent
  [`cb2vec`](https://crates.io/crates/cb2vec) crate.** CB2Vec 0.1.0 now owns
  the game-independent floating-point and quantized model representations,
  exact embedding lookup and replacement deltas, flat and factored artifacts,
  scoring helpers, and the preallocated reversible token journal.
* `figrid-board` consumes CB2Vec through the optional `codebook-eval` feature
  while preserving the 0.8.3 public codebook facade and legacy `NORUCBF1`
  artifact input. Pattern4 token mapping, action legality, search, and policy
  remain game-specific FIGRID responsibilities.
* The extraction is a numerical no-op, not a speed or playing-strength claim.
  The 100,000-operation journal, factored-model, and directional-transition
  audits retained zero mismatches. A fresh 1,022-root VCT-OFF comparison
  retained identical moves, scores, depths, and node fields over 4,488,455
  nodes.
* **Archive the bounded-DFPN codebook proofability census as an audit-only
  no-go.** The default-off CB-P1 implementation and its preregistered evidence
  remain reproducible, but the measured census did not justify promotion into
  product search.
* Crates.io packages retain a versioned CB2Vec journal provenance snapshot so
  the historical AL1, GH0, GH1, and QAT1 audit binaries remain buildable
  without relying on a nested workspace dependency source.

## 0.8.3 (2026-07-26)

* **Promote exact directional deltas for the quantized codebook evaluator.**
  Incremental make/undo now updates only changed `(cell, direction)`
  embeddings and applies one ReLU/region delta per affected cell. On the
  frozen 1,022-root product trace, deterministic VCT-OFF wall time fell
  19.68% and the sealed product VCT-ON rerun fell 9.25%, with identical best
  moves, scores, depths, and node counts in both comparisons. At two and
  30 seconds the engine visited 21.58% and 18.77% more nodes without median
  depth regression. A 100,000-operation mixed make/undo audit and a separate
  100,000-transition deployed-model audit had zero mismatches.
* The shipped pbrain enables this path by default. Library `Searcher` callers
  remain opt-in, and `NORU_CODEBOOK_DIRECTIONAL_DELTA=off` provides immediate
  product rollback. No model, feature, pooling, move-order, or proof rule
  changed.
* **Extract directional updates through a reusable reversible token journal.**
  The private fixed-capacity `TokenDelta` journal is now the sole CB-D1
  implementation, replacing its evaluator-specific undo ledger without
  changing arithmetic or policy. A 100,000-operation rebuild audit remained
  exact; the deterministic 1,022-root wall ratio was `1.00314` with one-sided
  95% upper `1.00707`, and the same-feature release binary shrank by 7 KiB.
  This is an internal architecture promotion, not a speed or playing-strength
  claim. The existing directional-delta rollback remains unchanged.
* **Pack the embedded codebook source without changing the normal runtime.**
  The shipped binary now embeds the exact factored CBF source instead of the
  larger JSON and reconstructs the established flat quantized evaluator by
  default. Source floats and deployed quantized weights remain bit-exact, while
  the matching x86-64-v3 product binary shrank by 59,904 bytes. Direct factored
  evaluation remains opt-in through `NORU_CODEBOOK_FACTORED=on`; it was not
  promoted as the normal runtime.

## 0.8.2 (2026-07-25)
* **Promote packed Pattern4 windows in `pbrain-figrid`.** Make/undo now
  changes the affected two-bit slots instead of rereading every 11-cell
  window. The hot update is about 15.3x faster; the registered fixed-depth
  product wall ratio was `0.78885` (21.11% less time, one-sided 95% upper
  `0.79932`). Two- and 30-second actual-visited NPS improved by 1.2796x and
  1.2957x respectively. The 100,000-operation full-rebuild audit had zero
  mismatches.
* **Add exact-order incremental candidate generation after root VCT.** On top
  of packed windows, the final product fixed-depth wall ratio was `0.98685`
  (1.31% additional saving, one-sided 95% upper `0.99157`) with identical
  best moves, results, depths, and node counts over 1,022 held-out roots.
  At 30 seconds it visited 3.28% more nodes at 3.33% higher NPS while
  preserving median depth 12. A same-binary 30-game sanity finished 17-13
  for the combined path with zero protocol errors.
* **Preserve the 0.8.1 `Board` API and add independent rollback.** The exact
  ten-field public `Board` layout remains unchanged, including compatibility
  with downstream exhaustive struct literals. Optional A2/A3 state now lives
  in a `Searcher` sidecar; the shipped pbrain enables both optimizations by
  default.
  `NORU_PACKED_LINE_WINDOWS=off` restores the 0.8.1 Pattern4 updater and
  `NORU_CANDIDATE_FRONTIER=off` restores legacy candidate generation.
  Evaluator weights, feature mapping, VCT proof rules, and move ordering are
  unchanged.

## 0.8.1 (2026-07-14)
* **Add built-in Freestyle White root quiet-move ordering for the shipped
  quantized codebook evaluator.** The model refines maximal quiet runs while preserving
  the engine's baseline-rank anchor and treating PV, killer, tactical,
  terminal, forced-defense, Black-root, and non-root moves as hard barriers.
  It is self-contained in `pbrain-figrid`, defaults to `auto`, and can be
  rolled back with `FIGRID_WHITE_ROOT_ORDER=off`. Custom or floating-point
  codebooks and non-Freestyle rules remain on the 0.8.0 ordering path.
* **Small measured arena lift, with no inflated strength claim.** In a fixed
  2-second paired A/B run of 4,000 games, the new ordering moved overall score
  from 797/2,000 to 811/2,000 games (39.85% to 40.55%). White score
  moved from 4.8% to 6.0%, Black from 74.9% to 75.1%, with 0 protocol errors.
* **Sanitize the embedded codebook asset.** Training-only metadata and local
  paths are no longer embedded in release binaries. A deterministic verifier
  and Rust integration test freeze both loader-visible f32 values and the
  deployed quantized weights, so this packaging cleanup does not alter eval.
* **Make the published `embed-weights` feature self-contained.** The compressed
  deployment weight is now included in the crates.io package while raw model
  files remain excluded, so downstream feature builds no longer depend on a
  repository-only asset.

## 0.8.0 (2026-07-08)
* **Promote the swap-closed quantized codebook evaluator to the pbrain default
  when built with `codebook-eval`.** The `pbrain-figrid` adapter now embeds
  `models/gomoku_codebook_v1_swapclosed.json`, quantizes it on startup, and
  uses it as the leaf evaluator without requiring `FIGRID_CODEBOOK_WEIGHTS`.
* **Deployment evidence:** RQ570 compared the 0.8 package candidate against the
  v52-lineage flat evaluator under the same 0.7.4+ search package: sanity 30g
  codebook `20/30`, primary 100g codebook `63/100` vs flat `37/100`, errors
  `0`, exact two-sided sign-test `p=0.0120`. The white-side defensive split also
  improved (`18/50` vs flat `5/50`).
* **Flat fallback remains available** for audits and downstream users: build
  without `codebook-eval`, or set `FIGRID_CODEBOOK_EVAL=off` (or
  `FIGRID_CODEBOOK_WEIGHTS=off`) at runtime.
## 0.7.4 (2026-07-08)
* **Swap-close the Pattern4 mapped-id table for codebook evaluation.** RQ568
  found that 169 of the original 4096 frequency-top-K Pattern4 ids mapped to
  `RARE` after color swap, creating a codebook-only color-swap asymmetry. RQ569
  keeps the original 4096 ids stable and appends the 169 missing swapped
  canonical partners, so non-RARE ids now form an exact swap involution.
* **Pattern id boundary changed:** `PATTERN_TOP_K = 4265`,
  `PATTERN_RARE_ID = 4265`, and `PATTERN_NUM_IDS = 4266`. Old 4097-row
  codebook artifacts are intentionally rejected by loader size checks unless
  migrated with the RQ569 rare-row copy rule.

## 0.7.3 (2026-07-05)
* **Fix a low-frequency root VCT false-positive proof bug.** Versions
  0.4.x through 0.7.2 could treat `FourThree` / `DoubleThree` as terminal
  VCT proof shortcuts and reuse positive TT proofs too aggressively. RQ547
  through RQ550 found the issue with recursive Rapfi-defender audits and
  proof-tree logging. The fix keeps those threat kinds as forcing moves, but
  only `Five`, `OpenFour`, and `DoubleFour` are terminal proof shortcuts;
  VCT TT reuse now keeps negative `Fails` cutoffs but does not shortcut on
  cached positive `AttackerWins` proofs.
* **Strength attribution:** RQ550b isolated the VCT change against the same
  build overlay and measured `+8.0 pp` vs. Pela over 100 paired games
  (`30/100` vs. `22/100`, discordant `9:1`, sign-test `p=0.021`). The
  earlier independent 200-game confirmation (`+9.0 pp`) is supporting
  evidence, but it compared against an older multi-commit baseline and is not
  the isolated strength claim.
* **Clean-checkout build restored.** The RQ550b audit exposed that the current
  checked-in tree depended on local support modules. Those support modules are
  now committed so release builds no longer depend on an uncommitted overlay.

## 0.7.2 (2026-06-09)
* **Honor the Standard rule (exact-five) in NNUE threat detection.** Threat
  scanning previously treated any line of five-or-more as a win, which is
  correct for Freestyle/Renju but wrong under the Standard rule where an
  overline (six or more in a row) does not count. The NNUE threat detector
  now respects the exact-five requirement so evaluations no longer credit
  illegal overline "wins" in Standard games.

## 0.7.1 (2026-05-08)
* **Phase-based time budget for tournament play.** The previous per-turn
  allocation burned 30 s on every move regardless of the match budget,
  which under Gomocup Freestyle-15-2 (180 s match cap + 30 s/move cap)
  left figrid with effectively no time once the random opening was over
  — the engine actually lost on time before reaching the midgame in 24
  out of 24 calibration games. The new code mirrors standard
  chess-engine time management:
    ```
    expected_per_side  = 35
    remaining_this_side = max(35 - played_this_side, 5)
    equal_share        = time_left / remaining_this_side

    phase multiplier (move_count, ×100):
      0..=5    -> 30   (random opening — minimal investment)
      6..=11   -> 80   (early midgame ramp-up)
      12..=24  -> 150  (tactical peak boost)
      25..=34  -> 100  (late midgame)
      35..     -> 60   (endgame, often forced)

    budget = clamp(equal_share * mul / 100,
                   lo = 100 ms,
                   hi = min(timeout_turn, time_left / 3))
    ```
  Arena environments that don't announce a match budget keep the
  original per-move-cap behaviour via a `timeout_match >= DEFAULT/2`
  short-circuit.
* Measured impact:
    - vs. Pela 100 g, random 4-ply opening, 2 s/move + 180 s match:
      0.7.0 = 19 % (figrid 18 black, 1 white) → 0.7.1 = 29 % (27 black,
      2 white). +10 pp overall, +18 pp on the black side.
    - vs. Pela 24 g (Gomocup 2025 freestyle openings, 180 s/30 s):
      0.7.0 = 0/24 → 0.7.1 = 4/24, back inside the random-opening
      baseline band.
    - Self-play sibling vs. 0.7.0, random 4-ply 2 s/move: 20/30
      (+16.7 pp).
* The previously-rejected leaf VCF gate was re-tested under the new
  budget and produced an exact 50 % sibling — its earlier −7 pp
  regression was the buggy budget cancelling the cost of the extra
  search, not a real engine signal. That code stays out of tree (no
  functional change on its own).

## 0.7.0 (2026-05-07)
* **Pattern4 fast `classify_move` (`pattern_table.rs` + `vct.rs`).**
  Reuses the per-cell `line_pattern_ids` cache that the board already
  maintains incrementally on every `make_move` / `undo_move` to replace
  `classify_move`'s four-direction `scan_line` pass with four O(1)
  array lookups. A precomputed `pattern_threat_after_my_play` table
  covers ~97.5 % of patterns; the RARE bucket falls back to a direct
  window read so the classification stays exact. A 1 500-position
  randomized test (~300 K comparisons) confirms identical output to
  the baseline. Hot paths in `search.rs` updated: qsearch's `opp_kind`
  cache + per-move `my_kind` probe, and `move_score_and_forcing`'s
  `my_kind` / `opp_kind` reads. Self-play sibling (30 g, swap-sides):
  19-11 (+13 pp vs. v0.6.10).
* **Continuation history (`search.rs`).** Stockfish-style 1-ply
  countermove and 2-ply follow-up tables, both 225 × 225 i32 (~200 KB
  each, allocated once and zeroed per `search()`). Gravity update on
  beta-cutoff: the cutting quiet move earns a positive bonus, all
  earlier quiet siblings receive a symmetric penalty. Shift / clamp
  constants reflect a SPSA-style sweep over the shift exponent — the
  shipped value was the local optimum among `{0, 1, 2, 3}`. Self-play
  sibling vs. the Pattern4 baseline (30 g, swap-sides): 18-12 (+10 pp).
  White-side sibling wins climb from 3/15 to 6/15; vs. Pela the result
  lands inside noise (within ±9 pp at this sample size).
* No NNUE / weight changes — v0.7 is a search-only ship on top of
  v0.6.10's v52 weights.

## 0.6.7 (2026-04-27)
* **Revert: 0.6.6's hidden-layer expansion is rolled back.** v23
  (hidden=[128, 64], PSQ-only) lost 5 of 5 against Pela in live play —
  worse than 0.6.5's 1-of-5. Hidden-vs-NNUE results suggested v23 was
  stronger than v14 (63.3 % over 30 head-to-head games at d4), but
  that signal failed to transfer.
* Probable cause is a training-data trap, not an architecture
  ceiling: PSQ heuristic-label scoring rewards line-extension shapes,
  so a wider hidden layer trained on it overfits to a "keep your stones
  connected" preference that Pela exploits with outside-pressure
  formations. The same recipe that produced v14 (PSQ heuristic + Rapfi
  distill) hits a real ceiling well before architecture matters.
* `GOMOKU_NNUE_CONFIG.hidden_sizes` reverts to `[64]`, weights revert
  to `gomoku_v14_broken_rapfi_wide.bin`. The `[128, 64]` weights file
  (`gomoku_v23_h128_64_psq.bin`) is preserved on disk for follow-up
  experiments with different label / loss strategies (game-result
  label, Pela self-sparring, etc.).
* No protocol or API change vs 0.6.5. Centre-distance-bonus removal,
  LMP, IIR, TT 256 K + push-down, Aspiration, qsearch, threat-gated
  LMR, and the 128-node deadline check all carry over from 0.6.5
  unchanged.

## 0.6.6 (2026-04-27)
* **NNUE architecture upgrade — hidden layer expanded from `[64]` to
  `[128, 64]`.** The accumulator stays at 512 features, the binary
  weights file grows from 4.3 MB to 4.5 MB, and forward latency rises
  ~20 % per node. Driven by a 4-game Pela analysis on 0.6.5 that put
  every losing position's killing mate inside the d4..d8 search
  window — the search reaches there but the static eval fails to
  *anticipate* the mate setup. Multi-step threat composition lives in
  the hidden layer, so the layer was widened first to test that
  hypothesis directly.
* **Weights swap to `gomoku_v23_h128_64_psq.bin`.** Trained from
  scratch on Gomocup PSQ (1 M positions, 15 epochs, lr 1e-3, heuristic
  label) — the same recipe v6-A used. No Rapfi distillation step in
  this release; an earlier `v23 + Rapfi distill` candidate
  (`v23_rapfi.bin`) measured worse against v14 in head-to-head
  (43.3 % over 30 games at d4 vs 63.3 % for the PSQ-only v23), so the
  shorter pipeline wins.
* Internal NNUE arena vs the depth-4 heuristic at 5 s/move drops 80 %
  → 76.7 %, but heuristic-arena scores have lost their meaning at this
  level. PSQ heuristic-label training makes any NNUE that follows the
  same recipe somewhat aligned with what the arena opponent is doing,
  so they cluster together. The honest measurement is NNUE-vs-NNUE:
  v23 beats v14 in 19 of 30 games (63.3 %, +13.3 percentage points,
  σ ≈ 9 %) at fixed depth 4. Pela re-runs are needed to confirm.
* The earlier v22 experiment (D4 augmentation + mate over-sample, same
  acc/hidden as v14) shows the same fixed-depth-4 head-to-head at
  43.3 % — i.e. it lost to v14. Together those two results say data
  augmentation at the input is not what this engine needs at this
  scale; capacity at the composition layer is.
* No protocol or API regression. Centre-distance-bonus removal, LMP,
  IIR, TT 256 K + push-down, Aspiration, qsearch, threat-gated LMR,
  and the 128-node deadline check all carry over from 0.6.5 unchanged.

## 0.6.5 (2026-04-27)
* **Center-distance bonus removed from quiet-move ordering.** A 4-game
  Pela analysis on 0.6.4 surfaced a clustering tendency: when given a
  non-standard (corner-seeded) opening, our pieces drifted back toward
  the centre and bunched up — a structurally losing pattern in Gomoku.
  Tracing it inside `move_score_and_forcing`, the culprit was the
  trailing `score += 14 - center_dist` line. Forcing moves are tier-
  separated by ≥10⁵ so the bonus never affected them, but for tier-0
  quiet moves the bonus dominated the killer/history/scan-line signals
  the rest of the function relies on, dragging ordering toward the
  centre on every empty board area. Deleting the line lets the quiet
  ordering fall back to genuine signals.
* Internal NNUE arena win rate at 5 s/move stays inside noise (80.0 % →
  **83.3 %**, +3.3 percentage points, σ ≈ 7 % over 30 games), but the
  more interesting effect is on game length: average game time drops
  60.62 s → 41.50 s (-32 %), TT hit rate rises 39.7 % → 42.5 %, mean
  completed depth holds at 6.06. The engine reaches decisive lines
  faster because the ordering no longer wastes its first-move slot on
  a cosmetic centre move.
* This change is targeted at the corner-opening (swap2-style) regime
  observed in live Pela matches, where the heuristic-arena ceiling does
  not measure the regression. Pela re-runs are needed to confirm the
  clustering itself is gone.
* No protocol or API regression. LMP, IIR, TT 256 K + push-down,
  Aspiration, qsearch, threat-gated LMR, and the 128-node deadline
  check all carry over from 0.6.4 unchanged.

## 0.6.4 (2026-04-27)
* **Late Move Pruning (LMP).** At non-PV nodes with depth in 1..=3,
  quiet (non-forcing, non-killer) moves whose `move_idx ≥ 8 + 4 × depth`
  are skipped outright. Count-based instead of eval-based, so it sidesteps
  the BCE-narrow eval-distribution problem that made 0.6.3's razoring /
  futility prototypes inert.
* Internal NNUE arena win rate at 5 s time budget stays at **80.0 %**
  (24 W − 6 L over 30 games) — the same as 0.6.3. The fixed-depth-4
  heuristic is the ceiling at this rate; the lift shows up elsewhere:
  * Mean completed depth 5.63 → **6.00**, p50 7 → 8, p95 9 → 10, max
    10 → 11. One extra ply at the high end and at the median.
  * Average game time 60.62 s → 42.37 s (-30 %), the engine reaches
    decisive lines faster.
* The lose-game analysis on 0.6.1 placed Pela's killing mate sequences
  7–9 ply ahead of our typical search horizon. Adding a ply at the high
  end is exactly where this matters; the arena ceiling does not capture it.
* No protocol or API regression. IIR, TT 256 K + push-down, Aspiration,
  qsearch, threat-gated LMR, and the 128-node deadline check all carry
  over from 0.6.3 unchanged.

## 0.6.3 (2026-04-27)
* **Internal Iterative Reduction (IIR).** TT-miss non-PV nodes at
  `depth ≥ 4` now search at `depth - 1`. The standard chess-engine
  trick: a node with no transposition entry has no good first-move
  guess, so its full-depth search wastes branching factor on weak
  ordering. Reducing one ply lets the search finish faster, and the
  resulting TT entry guides ordering at the same node when iterative
  deepening reaches it again the following iteration. One-line change
  inside `alpha_beta`.
* Internal NNUE arena win rate at 5 s time budget: 73.3 % (0.6.2) →
  **80.0 %** (24 W − 6 L over 30 games, σ ≈ 7 %, +6.7 percentage points).
  Mean completed depth 5.53 → 5.63, p95 8 → 9 — same time budget,
  one extra ply at the high end.
* Razoring and futility pruning were prototyped on the 0.6.2 base and
  did **not** make this release. Two configurations (margins 200 / 400
  and 80 / 150 for razor; 50 + 80 d and 20 + 30 d for futility) both
  measured at 73.3 % — identical to the 0.6.2 baseline down to the
  TT-cutoff rate. Our NNUE was trained against sigmoid (BCE) targets,
  so its static-eval distribution stays inside ±100 cp on quiet
  positions; razor/futility margins built for cp-regression engines
  (Stockfish-style) almost never trigger here. The code was reverted
  rather than left as dead-code.
* No protocol or API regression. TT, Aspiration, qsearch, threat-gated
  LMR, and the 128-node deadline check all carry over from 0.6.2
  unchanged.

## 0.6.2 (2026-04-27)
* **Transposition table grown from 64 K to 256 K buckets.** A diagnostic
  pass on 0.6.1 (5 s budget, 5-game arena) recorded 28.5 % of stores
  evicting an existing depth-preferred entry while the always-replace
  slot stayed at 2.1 % usage — a textbook bucket-shortage signature.
  `TT_BUCKET_BITS` rises from 16 to 18 (2 MB → 8 MB), still well inside
  Piskvork's ≥350 MB budget. Same diagnostic on the larger table drops
  displaced rate to 15.3 % and lifts hit rate from 36.6 % to 39.2 %.
* **Push-down replacement on the depth-preferred slot.** When a new
  store evicts a non-empty depth-preferred entry whose key differs from
  the incoming one, the evicted entry is now copied into the
  always-replace slot before being overwritten — instead of being
  silently discarded as in 0.6.1. The always-replace slot now actually
  acts as the second-best entry per bucket, the role its name implies.
  Same-key updates (the common case during iterative deepening) skip the
  push-down so a stale shallow entry doesn't shadow the fresh deep one.
* **TT diagnostic counters**: `probes`, `hits`, `stores`,
  `displaced_depth_pref`, `stored_to_always`, and a 16-bucket store
  depth histogram, exposed via `TranspositionTable::stats()` and
  `Searcher::tt_cutoffs`. Counters live in `Cell<u64>` so the hot
  `probe()` path stays `&self`. Cost is ~1 ns per probe and the
  Piskvork binary does not print them — the data is for the trainer's
  arena harness.
* No protocol or API regression. Engine algorithm is unchanged in 0.6.2;
  the ply budget materializes purely as fewer collisions plus a small
  cutoff-rate lift.

## 0.6.1 (2026-04-26)
* **Search overhaul** — internal NNUE arena win rate at 5 s time budget
  jumps from 40 % to 63.3 % (30-game), powered by four orthogonal changes
  layered on top of 0.6.0's PVS + TT + root VCT engine:
  * **Move ordering tier separation.** Threat priorities (win, must-block,
    open-four, double-four / four-three, double-three, closed-four,
    open-three) now live in absolute non-overlapping buckets ≥10⁵ apart so
    no killer / history / center bonus can ever lift a quiet move past a
    tactical one. The PVS first-move quality this guarantees is the gate
    every other search trick depends on.
  * **Aspiration windows.** From depth 4 onward the root iteration starts
    with `[score-50, score+50]` and re-searches with exponentially growing
    deltas only on fail-low / fail-high. Most iterations land first try.
  * **Quiescence lite.** When `alpha_beta` reaches depth 0 the leaf is
    handed to a forcing-only quiescence search (immediate win, must-block,
    open-four, double-four, four-three, open-four block) capped at 4 ply.
    The NNUE static eval still scores both the stand-pat and the leaf at
    the end of every quiet line — qsearch only changes *where* the eval
    is sampled, not what does the sampling.
  * **Threat-gated late-move reductions.** Non-PV / non-killer / non-
    forcing moves at depth ≥ 3 and `move_idx ≥ 3` are reduced by 1–2 ply
    in the null window; reduced fail-highs trigger a full-depth re-search
    before the PVS full-window verification. Forcing moves (open-three or
    higher, either side) are *never* reduced — that gating is what makes
    LMR safe here, where the naive 0.4.x experiment lost 43 percentage
    points.
* Combined effect on a 5 s/move arena vs the depth-4 heuristic: mean
  completed depth 3.73 → 5.67, p50 4 → 7, max 6 → 10. The new ply budget
  is what materializes as win rate; fixed-depth-4 arena stays at 50 %
  because there is nothing to reduce.
* **Weights revert to v14_broken_rapfi_wide.** Pattern4 mini (G section)
  emits are removed from `eval.rs`; `TOTAL_FEATURE_SIZE` returns to 4 096.
  v17–v20 retraining did not move the win rate against Rapfi-equivalent
  opponents (feature redundancy), and the larger 36 864-feature variant
  cost depth in the 5 s search budget. The `pattern_table` infrastructure
  (canonicalisation, top-K dense table, swap table, board-side
  `line_pattern_ids` maintained incrementally on make/undo) is preserved
  for future move-ordering / TT-augmentation experiments. The bundled
  top-K table shrinks to 4 096 entries (`data/topk.bin`, 16 KB);
  `top16k.bin` is removed.
* `pbrain_figrid_noru` now embeds `models/gomoku_v14_broken_rapfi_wide.bin`
  (4.3 MB, the same baseline used through 0.5.x).
* No protocol or API change. The 128-node deadline check, dynamic VCT
  budget, and 150 ms safety margin all carry over from 0.4.1 unchanged.

## 0.6.0 (2026-04-25)
* **Pattern4 mini integrated.** Eleven-cell line patterns are now part of
  the NNUE feature space. The new `pattern_table` module enumerates the
  ~200k canonical 11-cell windows, dumps the top 16 384 by frequency
  (measured on PSQ + Rapfi data, 99.24% coverage) into a 64 KB
  `data/top16k.bin`, and at runtime serves an O(1) `lookup_mapped_id` from
  a 4 M-entry lazy dense table. Each cell carries 4 line pattern IDs (one
  per direction) maintained incrementally on `make_move`/`undo_move` —
  black-relative storage, with a small swap table for stm-perspective
  lookups. A new G section in the feature layout adds 16 385 IDs ×
  perspective(2) = 32 770 features, growing `TOTAL_FEATURE_SIZE` from
  4 096 to 36 864.
* **Weights swap to v18_small_p4_rapfi.** Trained from scratch on the
  expanded feature space: small network (512 acc / 1×64 hidden) + PSQ 1 M
  base (15 epoch, lr 1e-3) + Rapfi 33 k distillation with PSQ 500 k
  anchor (3 epoch, lr 2e-6). Real-weights consistency harness passes 100
  trials × 160 plies with no saturation divergence.
* Internal arena puts v18 at 53.3 %, identical to v13. The Pattern4
  mini's contribution does not show up against the heuristic opponent —
  loss did drop further (0.564 → 0.472), but the win rate stays flat,
  consistent with feature redundancy against existing PS / LP-Rich /
  Compound / Cross-line / Broken sections. The arena alone cannot tell
  whether the new line patterns help in real play; this release ships
  the weights specifically so live Pela matches can be inspected.
* No engine algorithm change. TT, iterative deepening, VCT budget, and
  the Searcher plumbing all carry over from 0.5.5 unchanged. The 128-node
  deadline check remains figrid-specific.

## 0.5.5 (2026-04-25)
* **Transposition table on the α-β path.** A 2 MB table (16-bit bucket index,
  two slots per bucket: depth-preferred + always-replace) caches each node's
  result keyed by Zobrist hash. Iterative deepening now reuses the previous
  iteration's PV and cutoffs without re-searching the same positions, and
  the TT-best move is pulled to the front of the move list so the PVS
  null-window search hits the right move first. Empty bound, exact / lower
  / upper kinds are all handled; only entries whose stored depth meets or
  exceeds the current need can short-circuit.
* **Zobrist hashing on `Board`.** A new `zobrist: u64` field is updated
  incrementally in `make_move` / `undo_move` (XOR of the placed stone's
  `(color, square)` key plus the side-to-move toggle). Stone keys are
  generated at compile time from a deterministic splitmix64 seed schedule,
  so no runtime initialization or randomness is involved. Two regression
  tests cover make/undo round-trip back to zero and same-position-same-key
  invariance under move-order permutations.
* **Reverted the 1024-acc / 2×128 hidden network experiment.** It was
  shipped briefly as a 0.5.x prototype on noru-tactic v15/v16 weights, but
  the 30-game arena landed at 30 % (vs. v13's 53 %): a parameter-to-sample
  ratio of roughly 4-to-1 that was clearly over-fitting on our distillation
  set. `GOMOKU_NNUE_CONFIG` is back to 512-acc / 1×64 hidden, the same
  shape `v13_broken_rapfi.bin` was trained against, so existing v13/v14
  weights load cleanly again.
* The shipped binary still embeds `v14_broken_rapfi_wide.bin` from 0.5.4
  unchanged. The expected gain in this release is search-side: live
  Piskvork play should reach one or two extra plies inside the same time
  budget, and the TT/PV interaction should reduce the kind of "self
  re-discovery" patterns the 0.5.4 analyses showed in the middlegame.

## 0.5.4 (2026-04-25)
* **Weights swap: v13 → v14_broken_rapfi_wide**. v14 was trained on a
  12 999-game Rapfi corpus (9 999 + 3 000 with wider random openings,
  `--opening-moves 6`) versus v13's 9 999. Internal arena measured v14 at
  46.7% vs v13's 53.3%, but the arena uses a narrow balanced-opening set
  and that ~7 pp gap is inside the 30-game noise band (σ ≈ 9 pp). Live
  Pela matches against 0.5.3 (v13) kept losing with a "slow-grind"
  trajectory rather than sudden blunders, which points at eval-space
  blindness to Pela's more off-centre play. The wider-opening v14 saw a
  lot more of that distribution during distillation, so it's the better
  candidate to probe whether Pela's wins survive a broader training
  prior, despite the lower arena number.
* No engine code change: incremental NNUE, VCT budget, and deadline
  plumbing are all carried over unmodified from 0.5.3. This release is
  purely a weights replacement so the comparison stays clean.
* Default path for the real-weights consistency test is bumped to
  `models/gomoku_v14_broken_rapfi_wide.bin` to match the shipped binary.
* Real-game validation once again goes through Piskvork. The arena
  number on its own cannot decide between v13 and v14; Pela score is
  the tie-breaker.

## 0.5.3 (2026-04-25)
* **True incremental NNUE evaluation**. The 0.5.x pipeline had been paying
  for a full `compute_active_features` pass (225-cell × 6 feature sections)
  at every α-β leaf — almost all of the leaf cost. `analyze_psq` on 0.5.2
  losses showed a "slow grind" pattern: static_eval drifts between +200 and
  −100 while Pela assembles a winning row figrid's d4 α-β never sees. The
  only remaining lever is deeper search within the same turn budget, and the
  only way to get that without a faster CPU is to stop redoing the feature
  extraction at every leaf.
* Refactor: (1) `compute_active_features` is now a loop of a new
  `features_from_cell(my, opp, sq, …)` emitter that returns the A/B/C/E/F
  features produced *by that one cell*; density (D) stays global. Output is
  byte-identical to 0.5.2 (all existing tests pass). (2) `IncrementalEval`
  is rewritten from a snapshot wrapper into a real incremental state: it
  caches per-cell features (and density), and on `push_move(board_after,
  mv)` it recomputes only the 11×11 `affected_cells(mv)` window, diffs the
  emitted features against the cache, and applies chunked `FeatureDelta`s
  through `Accumulator::update_incremental`. Perspective swap (stm ↔ nstm)
  is applied to the accumulator, every cached cell, and density since the
  side-to-move just flipped. `pop_move` restores an accumulator snapshot
  plus per-cell rollback and unwinds the swap.
* `Searcher` now plumbs `&mut IncrementalEval` through `alpha_beta`: the
  root calls `refresh` once, recursive `make_move/push_move` and
  `undo_move/pop_move` stay paired. Leaf evaluation is pure forward pass.
* Correctness is guarded by two tests: the near-centre harness from 0.5.1
  plus a new far-apart harness that places moves at opposite corners so
  later moves fall outside each other's `affected_cells` window — this is
  what actually catches the perspective-swap bug in the partial-update path
  (the near-centre harness passes even with the bug present because every
  cell is re-emitted every ply). Both harnesses assert `inc.eval(weights)`
  equals `evaluate(board, weights)` over a 20-move sequence in both push
  and pop directions.
* Weights unchanged — v13_broken_rapfi.bin still shipped. A v14 trained on
  12 999-game data measured 46.7% arena vs v13's 53.3%, not adopted yet.
* Practical effect for Pela: same 5 s turn, more plies in α-β. Whether
  that translates to wins depends on how quickly Pela's plan reaches
  within reach of the extra depth — validation is live Piskvork play.

## 0.5.2 (2026-04-25)
* **Revert the VCT budget expansion from 0.5.1**. Live Pela matches with
  0.5.1 were *faster* losses than 0.5.0, not slower — games ended in 28-50
  plies (average 40) vs 48-66 plies (average 55) in 0.5.0. `analyze_psq` on
  the 0.5.1 losses showed a paradox: the d4 vs d8 disagreement rate dropped
  (30-54% → 14-23%), but static_eval stayed positive (Black-favor +150 to
  +200) right up to the move before Pela's mate completed. Classic
  "overconfident loss" pattern — d4 and d8 agreed on aggressive attacking
  moves while both missed Pela's 10+ ply mate preparation. On top of that
  the VCT's enlarged 1.25 s / 20-ply budget (from `ROOT_VCT_BUDGET_FRACTION
  = 4`, `ROOT_VCT_DEPTH = 20`) ate into α-β's time for defensive reading.
  Rolled back to `FRACTION = 8` (5 s turn → 625 ms VCT), `DEPTH = 14`, and
  `BUDGET_MS = 150` (no-time-limit default).
* **Keep the stone-driven feature extraction from 0.5.1**. That change was
  orthogonal — iter_ones only touches how the feature set is enumerated,
  not what gets emitted, and test outputs are byte-identical to 0.5.0. The
  speedup frees a few cycles for α-β, so keeping it is a pure gain.
* Weights unchanged — v13_broken_rapfi.bin still shipped. A v14 candidate
  trained on 12 999-game Rapfi data (9 999 + 3 000 with wider openings) was
  measured at 46.7% in arena vs v13's 53.3% — within the 30-game noise band
  (σ ≈ 9 pp) but directionally worse, so not adopted.

## 0.5.1 (2026-04-24)
* **VCT budget expanded**. Three Pela losses analysed via `analyze_psq` showed
  mate sequences were detected too late at α-β depth 4 (d4 vs d8 mismatch
  rate 30-54%), while VCT's 625 ms / 14-ply budget was not catching 10+ ply
  chains that Pela routinely builds. Adjusted to `ROOT_VCT_DEPTH = 20`
  (10-ply mutual search) and `ROOT_VCT_BUDGET_FRACTION = 4` (5 s turn →
  1.25 s VCT). `α-β` still gets the remaining 3.75 s.
* **Stone-driven feature extraction**. `compute_active_features` previously
  scanned all 225 cells × 6 feature sections with an `if empty` branch on
  every cell. Replaced with `BitBoard::iter_ones()` (u128×2 bit-walking
  iterator) so feature loops only visit actual stones. Order-preserving
  (lowest index first), so feature push order and downstream weights are
  identical. Net effect: fewer cycles per leaf evaluation, enabling the
  existing α-β to reach slightly deeper within the same turn budget.
* No weight changes — v13_broken_rapfi.bin still shipped.

## 0.5.0 (2026-04-24)
* **NNUE weights updated → v13_broken_rapfi**. Training backstory in short:
  - The 0.4.x "60% arena" baseline was found to be inflated by two bugs: (a) the
    `compound_combo_id` extractor was filtering threats to `is_line_start`
    stones only, so every cross-shaped double-three/four-three hotspot in a
    line's interior was silently invisible, and (b) the internal arena
    generated openings as "center + ±2 random", which is a narrow manifold
    that overestimates the NNUE's real-game generalization. After fixing both
    the clean `v10` baseline measured at **33.3%** on the new
    Gomocup-balanced opening arena — the "60%" figure from 0.4.x was not
    directly comparable.
  - On top of the fixed baseline we added Rapfi self-play distillation (9 999
    games, 222 k labeled positions) with a PSQ anchor to prevent catastrophic
    forgetting: `v11 = v10 + Rapfi` → **50.0%** (+17 pp).
  - Separately we added a **Broken / Jump** feature section covering gap-1
    patterns (`_●●_●_`, `_●●●_●_`, `_●_●_●_`) that the previous `scan_line`
    encoder could not see: `v12 = v10 + broken/jump` → **43.3%** (+10 pp).
  - Combined: `v13 = v12 + Rapfi distillation` → **53.3%** (+20 pp from v10).
* **Feature layout expanded** (same 4 096 slot budget): a new `[3416..3848)`
  section encodes three broken/jump shapes × open(2) × dir(4) × zone(9) ×
  perspective(2) = 432 slots. Reserved shrinks from 680 to 248. No change to
  A/B/C/D/E sections.
* **Engine-side bugfix** (inherited from noru-tactic's 2026-04-23 fix):
  `compute_compound_threats` no longer gates on `is_line_start`, so all four
  directions are scanned from every stone; single-direction threats are now
  excluded from compound (covered by LP-Rich), preventing double-counting.
* **noru bumped 1.2 → 2.0**. `NnueConfig.hidden_sizes` switched to
  `Cow<'static, [usize]>`, eliminating the `Box::leak` memory-leak pattern in
  FFI paths while keeping the const-friendly borrowed form at zero cost.
* **PSQ training filter** narrowed to Freestyle only. Standard (exact-5)
  games have a different winning-row semantics than our engine's `check_win`
  (≥ 5) and were label-polluting the training set. Standard support, if
  pursued, will be a separate branch.
* Real-game validation against Pela is the next step (see
  `docs/INHERITED_TODO.md`). The v13 weights are now the default model shipped
  in the `pbrain-figrid` binary.

## 0.4.4 (2026-04-22)
* **Principal Variation Search (PVS)** in `alpha_beta`: the first move from the ordered list is still searched with a full `[-β, -α]` window, but every subsequent move is first probed with a zero-width `[-α-1, -α]` null window. If the null-window result fails high (lies inside `(α, β)`), it is re-searched with the full window. When move ordering is accurate, this roughly halves the effective branching factor at interior nodes and lets the same per-turn time budget reach one to two plies deeper on average. No change when ordering is wrong (PVS degenerates to plain α-β plus one extra re-search).
* **PV-move priority at the root**: the best move from iteration `depth-1` is pulled to the front of the move list at iteration `depth`. Combined with the root PVS this makes the null-window pass on the remaining root moves almost always fail low, which is where PVS's speedup comes from in practice.
* **Motivation — `analyze_psq` PVS study (2026-04-22)**: running the new `analyze_psq` binary over ten Pela-loss games showed that in about 30% of positions the engine's depth-4 best move differed from the depth-8 teacher's pick — i.e. the engine was being out-searched rather than out-evaluated. These two changes target that gap directly.
* No weight changes; no API changes. Arena `psq-arena` at fixed depth 4 stays within noise of the 60% baseline (63.3% on 30 games, +3.3 pp). Real gain shows up on time-based play where the extra plies reached by PVS actually matter.

## 0.4.3 (2026-04-22)
* **Binary rename**: the NNUE engine is now shipped as `pbrain-figrid` (previously `pbrain-figrid-noru`). The original author requested withdrawal of his 0.3.1 Gomocup 2026 submission, which Gomocup processed on 2026-04-21, so the canonical binary name is free again. The previous symbolic engine remains available as `pbrain-figrid-legacy` — this preservation is a maintainer choice, not an API-stability promise, so downstream users who want the 0.3.x engine can still build it. Based on follow-up feedback from the original author, the `legacy::` module is intentionally kept under that name (an earlier draft had renamed it to `fpga::`, which was factually wrong — the serial calculators were the CPU-oriented variant of the design).
* **ABOUT response updated**: the `ABOUT` pbrain command now reports `name="figrid", version="0.4.3", author="nicotina04 (successor to wuwbobo2021)", country="KR"`, so matchmaking and tournament records cleanly identify this engine as the successor to the 0.3.x entry.
* **README build instructions split** into two clearly separated sections — "local / development" (may use `-C target-cpu=native` for host performance) and "Gomocup submission" (must target the tournament machine: `-C target-feature=+crt-static -C target-cpu=x86-64-v3`, matching the 2026 announcement's SSE4.1 / SSE4.2 / POPCNT / AVX / AVX2 guarantee). Also notes that an additional `x86-64-v4` (AVX-512) build may be submitted as a second zip entry.
* **`INHERITED_TODO.md` §1 resolved** — added a `debug_assert_eq!` on `cur_depth()` immediately after `$operation` in `traversal_in_depth!` (see `src/legacy/evaluator.rs`), matching the invariant the original author flagged in his handover notes. Release builds are unaffected (`debug_assert`). Existing test suite still passes, so the invariant was already respected by every `$operation` site — the assertion simply codifies it.
* No engine logic changes.

## 0.4.2 (2026-04-21)
* **Composite threat priority in move ordering**: `alpha_beta`'s `move_score` now adds per-move scores derived from the multi-direction `classify_move` (double-three, four-three, double-four, etc.) on both attack and defense sides. The previous `scan_line`-only evaluation could miss composite threats like 3-3 that require seeing all four directions at once, which in practice caused losses against mid-tier Gomocup engines (e.g. Pela) that make such threats. Attack-side weight is slightly higher than defense (10% bias) so the engine still prefers its own winning moves over blocking. Arena (baseline 60% vs heuristic) unchanged — heuristic opponent doesn't exercise these patterns; gains are expected only against engines that actually exploit composite threats.
* No API changes.

## 0.4.1 (2026-04-21)
* **Dynamic root VCT budget**: the root tactical search now scales its time budget with the turn time limit (1/8 of the per-turn budget, clamped to 100 ms–2 s). Under Piskvork's 5 s fastgame timing this gives the VCT ~625 ms instead of the previous fixed 150 ms, allowing deeper mate-sequence discovery; under the 30 s timing it scales to the 2 s cap. Arena (fixed depth, no time limit) behavior is unchanged — baseline 60% vs the heuristic is preserved.
* **Larger VCT transposition table**: root VCT's Zobrist TT initial capacity increased from 4 096 to 65 536 entries, reducing re-expansion of duplicate nodes on deeper searches. Memory impact negligible (< 2 MB per call).
* **Tighter time-check cadence in α-β**: deadline check frequency in `alpha_beta` increased from every 1 024 nodes to every 128. Combined with the 150 ms adapter safety margin already in `pbrain-figrid-noru`, overshoots of Piskvork's `timeout_turn` are now consistently kept under the limit (observed ~4.9 s finish under a 5 s budget, previously ~5.1 s).
* No API changes; `Searcher::search`'s signature is unchanged and the dynamic budget is derived from the existing `time_limit` parameter.

## 0.4.0 (2026-04-21)
* **NNUE engine integrated** (powered by the [noru](https://crates.io/crates/noru) core). New binary `pbrain-figrid-noru` targets Gomocup 2026 Freestyle 15×15. Binary name is tentative and may switch to `pbrain-figrid` once the original author's 0.3.1 submission withdrawal is confirmed.
* **Breaking:** the pre-0.4 symbolic evaluator, record keeper, rule checker, and `Eval<SZ>` / `Rec<SZ>` / `Tree` stack are now under `figrid_board::legacy::*`. Previously top-level imports like `use figrid_board::{Eval, FreeEvaluator15, Rec, Rows, ...}` must become `use figrid_board::legacy::{...}`.
* New top-level API: `Board`, `Stone`, `Move`, `BitBoard`, `to_idx`, `to_rc`, `BOARD_SIZE`, `NUM_CELLS`, `GameResult`, `Searcher`, `SearchResult`, `evaluate`, `IncrementalEval`, `search_vct`, `VctConfig`, `GOMOKU_NNUE_CONFIG`, `scan_line`, `LineInfo`, `DIR`. `Coord`, `Coord15`, `Coord20`, `CoordState`, `Rotation`, and `Error` keep their existing paths.
* Tactical search: root VCT (AND/OR threat tree with Zobrist TT), iterative-deepening α-β with killer/history heuristics, threat-aware move ordering, Piskvork-compatible `timeout_turn` budgeting. Addresses the engine-strength roadmap items in `docs/INHERITED_TODO.md`.
* NNUE weights (v6-A, 4096-feature PS + LP-Rich + Compound + Density → 512 accumulator → 64 hidden → 1 output, ~4.1 MB) are embedded into the `pbrain-figrid-noru` binary via `include_bytes!`. No external files or dependencies required at runtime.
* `Rows` is no longer at the crate root — it is now `legacy::Rows` and the crate-root `Board` type replaces its role (addresses `INHERITED_TODO.md` §6).
* Crate layout normalized under `src/`, with the legacy engine under `src/legacy/`. Remaining work on items §1 (depth assertion), §2 (RAM/cache), §3 (Tree safety), and §4/§5 (dynamic size/rule) is scoped to the legacy module and deferred.
* Only `rule = 0` (freestyle) is supported by `pbrain-figrid-noru`. Any other rule is rejected at `START` with `ERROR - unsupported rule`. The original `pbrain-figrid` binary continues to support all four rules via the legacy engine.

## 0.3.2 (2026-04-20)
* Maintainership transferred from wuwbobo2021 to nicotina04. Repository moved to <https://github.com/nicotina04/figrid-board>.
* No functional changes to the engine yet. Future 0.4+ releases will introduce an NNUE-based evaluator (via the [noru](https://crates.io/crates/noru) core) and stronger tactical search (VCF/VCT, iterative deepening, transposition table) for Gomocup 2026.
* Known technical debt inherited from 0.3.x is tracked in `docs/INHERITED_TODO.md`.

## 0.3.1 (2025-06-17)
* Fixes a bug that prevents the evaluator from making connection of 5 or blocking the opponent's 4/live3 under some situations.
* Tries to fix the timeout issue which affects the first 6 moves.
* Fixes the Caro rule.
* Fixes the `BOARD` command; allows rule setting after `START` command.
* Makes a few optimizations.
* Adds documentation.

## 0.3.0 (2025-05-31)
* Initial Rust version. The author has made this bold attempt in a hurry after catching a cold. Suffered in critical bugs, got the lowest ranking in Gomocup 2025.
