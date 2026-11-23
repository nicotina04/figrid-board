# Packed window reuse on figrid-board 1.5.0

Base: `6cc7d9de185feb2a800a6c050153ea5719557ec9`. Port only the validated
packed-window reuse. Both arms will run the same release-models executable,
with packed windows enabled. The control sets `NORU_SHARED_CODEBOOK_PATTERNS=0`.
Freeze the source and model hashes and the roster before running any searches.

Run the release library tests and pbrain tests. Check raw, activated and
regional sums for the two integer representations over move/undo sequences
on both board sizes. The direct test also checks exact value and policy bits.

Use the first 12 nonterminal positions per rule from the BE2 test corpus with
8 to 36 stones, excluding exact starts used in SP1 or SP2. Use rules 0 and 1.
Run a separate sanity check on the first four selected freestyle positions
recentered on 20×20. Prepare six embedded release assets before benchmarking.

Use depth 5 without a search deadline or root VCT in a separate diagnostic
build. Capture raw move, integer score, depth, total and main/qsearch node counts,
TT statistics, and search nanoseconds excluding protocol output, model load and
process launch. Check all observations for exact identity. Per position run
one untimed warmup per arm, then four samples per arm in ABBA BAAB order, reversing
order on alternate positions. Shuffle positions with seed 2026112301. Run one
search at a time, after builds and tests. Record Windows pending-update flags and
CPU load before measurement. Stop on an identity, process or timeout error.

Report the median of the 24 per-position median OFF/ON time ratios. Bootstrap
the same statistic with 10,000 position resamples and seed 2026112302. Ship
default on in pbrain if exactness and tests pass and the primary median is at
least 1.05×, its 95% interval lower limit exceeds 1, and both rule medians exceed
1. The 20×20 checks are correctness only. Record the outcome with engine and
model fingerprints. No rerun or adoption as a strength improvement.
