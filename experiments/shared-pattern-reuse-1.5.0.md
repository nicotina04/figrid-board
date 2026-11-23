# Packed window reuse on figrid-board 1.5.0

**Result.** The 15×15 median speed ratio was 1.17935×, with a 95% position
bootstrap interval of 1.16052–1.19539×. All 24 positions were faster.
**Decision.** Enable reuse in pbrain when packed windows are enabled. The
[registered exactness and speed gates](shared-pattern-reuse-1.5.0-prereg.md) passed.
**Base.** `6cc7d9de185feb2a800a6c050153ea5719557ec9` (figrid-board 1.5.0).
**Evidence.** The [measurement receipt](shared-pattern-reuse-1.5.0.json) records
the source, model and executable fingerprints and verifies the result below.

Both arms used the same diagnostic pbrain binary and embedded release models.
The control used `NORU_SHARED_CODEBOOK_PATTERNS=0` while keeping packed board
updates enabled. Measurements used depth 5 with root VCT disabled. Rust
1.88.0 built `release-models` for Windows x86-64-v3 with the static CRT.
The host was a Ryzen 7 7800X3D. Total CPU usage snapshots before and after were
14.4% and 26.5%. Neither snapshot reported a pending Windows update reboot.

| Rule | Positions | Median OFF/ON |
|---|---:|---:|
| Freestyle | 12 | 1.18842× |
| Standard | 12 | 1.17393× |
| Combined | 24 | 1.17935× |

The combined ratio corresponds to 15.2% less search time. A separate reviewer
recomputed the result from the raw records. All 248 observations matched their
position's exact returned move, score, depth, node counts and TT statistics.
Four 20×20 freestyle positions contributed only to the correctness check.
Release tests passed on both board sizes (374 library and 14 pbrain tests,
18 existing ignored). The final uninstrumented build passed eight protocol
checks with default, explicit ON and explicit OFF settings and default VCT.

The timing applies to fixed-depth 15×15 searches on this host. The earlier
engine's strength evidence and implementation history live in the
[noru-tactic research archive](https://github.com/nicotina04/noru-tactic-engine/tree/f0bf0864d520a991e942cfe745252f456564ee02/research/weight_space).
