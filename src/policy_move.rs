//! Per-move policy: a small shared-weight MLP that scores quiet candidate moves from the codebook evaluator's own
//! incremental state. The search uses the scores to order quiet moves and to prune and reduce late ones (see
//! [`engine::search::Searcher::set_policy_move`]).
//!
//! Inputs per empty cell, side-to-move perspective (`hin = 6·dim + 21`):
//! the cell's codebook activation `a_c` (dim), board planes (empty, own, opponent), ReLU of the four direction
//! embeddings (4·dim), their pairwise interaction `½[(Σe)² − Σe²]` (dim), and one-hot own and opponent threat kinds
//! (9 each). Hidden layer: `width` ReLU units; output: one logit.
//!
//! File format `PGM1` (little-endian): b"PGM1", u32 hin, u32 width, f32 w1[width][hin], f32 b1[width],
//! f32 w2[width], f32 b2.

/// The policy shipped with figrid 1.1 (width 16, trained on strong-engine moves over a dim-32 full-vocabulary
/// codebook). It applies to any full-vocabulary dim-32 codebook.
#[cfg(all(test, feature = "codebook-eval"))]
use super::engine;
#[cfg(feature = "codebook-eval")]
pub const EMBEDDED_POLICY_MOVE: &[u8] = include_bytes!("../models/policy_move_v1.pgm1");

pub struct PolicyMove {
    hin: usize,
    width: usize,
    /// `[hin][width]`
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// Precomputed bias for quiet empty cells (`b1 + w1[dim] + w1[6*dim+3] + w1[6*dim+12]`).
    #[cfg(feature = "codebook-eval")]
    quiet_b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

fn read_f32s(bytes: &[u8], at: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let end = *at + 4 * n;
    let slice = bytes.get(*at..end).ok_or("PGM1 file truncated")?;
    *at = end;
    Ok(slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    let s = bytes.get(*at..*at + 4).ok_or("PGM1 file truncated")?;
    *at += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

impl PolicyMove {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.get(..4) != Some(b"PGM1") {
            return Err("not a PGM1 policy file".into());
        }
        let mut at = 4;
        let hin = read_u32(bytes, &mut at)? as usize;
        let width = read_u32(bytes, &mut at)? as usize;
        if hin < 21 || (hin - 21) % 6 != 0 || width == 0 {
            return Err(format!(
                "PGM1 file has unsupported shape hin={hin} width={width}"
            ));
        }
        let raw = read_f32s(bytes, &mut at, width * hin)?;
        let mut w1 = vec![0f32; hin * width];
        for o in 0..width {
            for i in 0..hin {
                w1[i * width + o] = raw[o * hin + i];
            }
        }
        let b1 = read_f32s(bytes, &mut at, width)?;
        let w2 = read_f32s(bytes, &mut at, width)?;
        let b2 = read_f32s(bytes, &mut at, 1)?[0];
        if at != bytes.len() {
            return Err(format!("PGM1 file has {} trailing bytes", bytes.len() - at));
        }
        #[cfg(feature = "codebook-eval")]
        let quiet_b1: Vec<f32> = {
            let dim = (hin - 21) / 6;
            (0..width)
                .map(|o| {
                    b1[o]
                        + w1[dim * width + o]
                        + w1[(6 * dim + 3) * width + o]
                        + w1[(6 * dim + 12) * width + o]
                })
                .collect()
        };
        Ok(Self {
            hin,
            width,
            w1,
            b1,
            #[cfg(feature = "codebook-eval")]
            quiet_b1,
            w2,
            b2,
        })
    }

    /// The bundled model ([`EMBEDDED_POLICY_MOVE`]).
    #[cfg(feature = "codebook-eval")]
    pub fn embedded() -> Self {
        Self::from_bytes(EMBEDDED_POLICY_MOVE).expect("embedded policy model is valid")
    }

    /// Number of inputs per move (`6·dim + 21`).
    pub fn input_len(&self) -> usize {
        self.hin
    }

    /// The codebook embedding dimension this model expects.
    pub fn codebook_dim(&self) -> usize {
        (self.hin - 21) / 6
    }

    /// True when this policy matches the fast `dim == 32, width == 16` quiet-move kernel.
    #[cfg(feature = "codebook-eval")]
    #[inline]
    pub(crate) fn is_quiet_dim32_width16(&self) -> bool {
        self.hin == 6 * 32 + 21 && self.width == 16
    }

    /// Logit of a quiet empty cell for `dim == 32` models without materializing the 213-float input vector.
    #[cfg(feature = "codebook-eval")]
    #[inline]
    pub(crate) fn score_quiet_dim32(
        &self,
        a_c: &[f32; 32],
        dir_relu: &[[f32; 32]; 4],
        pair: &[f32; 32],
    ) -> f32 {
        debug_assert_eq!(self.hin, 6 * 32 + 21);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if self.width == 16 {
            // SAFETY: compiled with target_feature = "avx2" and shape verified above.
            return unsafe { self.score_quiet_dim32_width16_avx2(a_c, dir_relu, pair) };
        }
        self.score_quiet_dim32_scalar(a_c, dir_relu, pair)
    }

    #[cfg(feature = "codebook-eval")]
    fn score_quiet_dim32_scalar(
        &self,
        a_c: &[f32; 32],
        dir_relu: &[[f32; 32]; 4],
        pair: &[f32; 32],
    ) -> f32 {
        let mut hidden = self.quiet_b1.clone();
        let blocks: [(&[f32; 32], usize); 6] = [
            (a_c, 0),
            (&dir_relu[0], 35),
            (&dir_relu[1], 67),
            (&dir_relu[2], 99),
            (&dir_relu[3], 131),
            (pair, 163),
        ];
        for (block, base_row) in blocks {
            for (i, &v) in block.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let w = &self.w1[(base_row + i) * self.width..(base_row + i + 1) * self.width];
                for (h, &wv) in hidden.iter_mut().zip(w) {
                    *h += wv * v;
                }
            }
        }
        let mut logit = self.b2;
        for (h, &wv) in hidden.iter().zip(&self.w2) {
            logit += h.max(0.0) * wv;
        }
        logit
    }

    #[cfg(all(feature = "codebook-eval", target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    unsafe fn score_quiet_dim32_width16_avx2(
        &self,
        a_c: &[f32; 32],
        dir_relu: &[[f32; 32]; 4],
        pair: &[f32; 32],
    ) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let mut h0 = _mm256_loadu_ps(self.quiet_b1.as_ptr());
            let mut h1 = _mm256_loadu_ps(self.quiet_b1.as_ptr().add(8));
            let w1 = self.w1.as_ptr();

            macro_rules! accum_block {
                ($slice:expr, $base_row:expr) => {{
                    let base = $base_row * 16;
                    for i in 0..32 {
                        let v = *$slice.get_unchecked(i);
                        let vv = _mm256_set1_ps(v);
                        let row = w1.add(base + i * 16);
                        h0 = _mm256_add_ps(h0, _mm256_mul_ps(_mm256_loadu_ps(row), vv));
                        h1 = _mm256_add_ps(h1, _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), vv));
                    }
                }};
            }

            accum_block!(a_c, 0);
            accum_block!(dir_relu.get_unchecked(0), 35);
            accum_block!(dir_relu.get_unchecked(1), 67);
            accum_block!(dir_relu.get_unchecked(2), 99);
            accum_block!(dir_relu.get_unchecked(3), 131);
            accum_block!(pair, 163);

            let zero = _mm256_setzero_ps();
            h0 = _mm256_max_ps(h0, zero);
            h1 = _mm256_max_ps(h1, zero);
            let p0 = _mm256_mul_ps(h0, _mm256_loadu_ps(self.w2.as_ptr()));
            let p1 = _mm256_mul_ps(h1, _mm256_loadu_ps(self.w2.as_ptr().add(8)));
            let mut tmp = [0.0f32; 16];
            _mm256_storeu_ps(tmp.as_mut_ptr(), p0);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), p1);
            let mut logit = self.b2;
            for x in tmp {
                logit += x;
            }
            logit
        }
    }

    /// Logit of one candidate from its `hin` inputs; `hidden` is a reusable buffer.
    pub fn score(&self, x: &[f32], hidden: &mut Vec<f32>) -> f32 {
        debug_assert_eq!(x.len(), self.hin);
        hidden.clear();
        hidden.extend_from_slice(&self.b1);
        for (i, &v) in x.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let w = &self.w1[i * self.width..(i + 1) * self.width];
            for (h, &wv) in hidden.iter_mut().zip(w) {
                *h += wv * v;
            }
        }
        let mut logit = self.b2;
        for (h, &wv) in hidden.iter().zip(&self.w2) {
            logit += h.max(0.0) * wv;
        }
        logit
    }
}

#[cfg(all(test, feature = "codebook-eval"))]
mod tests {
    use super::engine;
    use super::*;
    use engine::board::{Board, NUM_CELLS, Stone};
    use engine::codebook_eval::{CodebookWeights, IncrementalQuantizedCodebookEval};

    #[test]
    fn embedded_model_loads() {
        let m = PolicyMove::embedded();
        assert_eq!(m.input_len(), 213);
        assert_eq!(m.codebook_dim(), 32);
    }

    #[test]
    fn quiet_dim32_matches_scalar_score() {
        let m = PolicyMove::embedded();
        assert!(m.is_quiet_dim32_width16());
        let mut a_c = [0.0f32; 32];
        let mut dir_relu = [[0.0f32; 32]; 4];
        let mut pair = [0.0f32; 32];
        for i in 0..32 {
            a_c[i] = ((i as f32 * 0.37).sin()).max(0.0);
            for k in 0..4 {
                dir_relu[k][i] = (((i * 7 + k * 13) as f32 * 0.19).cos()).max(0.0);
            }
            pair[i] = ((i as f32 * 0.11).sin()) * 0.5;
        }
        let mut x = vec![0.0f32; 213];
        x[0..32].copy_from_slice(&a_c);
        x[32] = 1.0;
        for k in 0..4 {
            x[35 + k * 32..35 + (k + 1) * 32].copy_from_slice(&dir_relu[k]);
        }
        x[163..195].copy_from_slice(&pair);
        x[195] = 1.0;
        x[204] = 1.0;

        let mut hidden = Vec::new();
        let expected = m.score(&x, &mut hidden);
        let got_fast = m.score_quiet_dim32(&a_c, &dir_relu, &pair);
        let got_scalar = m.score_quiet_dim32_scalar(&a_c, &dir_relu, &pair);
        assert!(
            (got_fast - expected).abs() <= 1e-5,
            "fast={got_fast} expected={expected}"
        );
        assert!(
            (got_scalar - expected).abs() <= 1e-5,
            "scalar={got_scalar} expected={expected}"
        );
        assert_eq!(got_fast.to_bits(), got_scalar.to_bits());
    }

    #[test]
    fn rejects_bad_files() {
        assert!(PolicyMove::from_bytes(b"PGC1").is_err());
        let mut bytes = EMBEDDED_POLICY_MOVE.to_vec();
        bytes.push(0);
        assert!(PolicyMove::from_bytes(&bytes).is_err());
        assert!(PolicyMove::from_bytes(&EMBEDDED_POLICY_MOVE[..100]).is_err());
    }

    /// End to end: engine inputs (codebook state + tokens) and MLP vs PyTorch logits on quiet empty cells.
    /// `PGM_MODEL=x.pgm1 PGM_FIXTURE=x.pgm1.fixture.bin PGM_CODEBOOK=ng3.ngcb cargo test --release --features
    /// codebook-eval engine_inputs_match_pytorch -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn engine_inputs_match_pytorch() {
        let (Ok(model), Ok(fixture), Ok(cb)) = (
            std::env::var("PGM_MODEL"),
            std::env::var("PGM_FIXTURE"),
            std::env::var("PGM_CODEBOOK"),
        ) else {
            return;
        };
        let pgm = PolicyMove::from_bytes(&std::fs::read(model).unwrap()).unwrap();
        let weights = CodebookWeights::from_bytes_auto(&std::fs::read(cb).unwrap()).unwrap();
        engine::pattern_table::warm_full_vocab();
        let q = weights.quantize_i16_s32_s64();
        let fx = std::fs::read(fixture).unwrap();
        let n = u32::from_le_bytes(fx[0..4].try_into().unwrap()) as usize;
        let rec = 2 + NUM_CELLS * 19;
        let (mut max_err, mut top_agree, mut scored) = (0f32, 0usize, 0usize);
        let mut x = vec![0f32; pgm.input_len()];
        let mut hidden = Vec::new();
        for k in 0..n {
            let base = 4 + k * (rec + NUM_CELLS * 4);
            let r = &fx[base..base + rec];
            let want: Vec<f32> = fx[base + rec..base + rec + NUM_CELLS * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let cells = &r[2..2 + NUM_CELLS];
            let my = &r[2 + NUM_CELLS + NUM_CELLS * 16..2 + NUM_CELLS * 18];
            let op = &r[2 + NUM_CELLS * 18..2 + NUM_CELLS * 19];
            let own: Vec<usize> = (0..NUM_CELLS).filter(|&c| cells[c] == 1).collect();
            let opp: Vec<usize> = (0..NUM_CELLS).filter(|&c| cells[c] == 2).collect();
            let black_to_move = own.len() == opp.len();
            let (black, white) = if black_to_move {
                (&own, &opp)
            } else {
                (&opp, &own)
            };
            let mut board = Board::new();
            for i in 0..black.len().max(white.len()) {
                if i < black.len() {
                    board.make_move(black[i]);
                }
                if i < white.len() {
                    board.make_move(white[i]);
                }
            }
            assert_eq!(board.side_to_move == Stone::Black, black_to_move);
            let mut inc = IncrementalQuantizedCodebookEval::new(&q);
            inc.refresh(&board, &q);
            inc.materialize_for_policy(board.side_to_move, &q);
            let (mut best_e, mut best_t) = ((f32::MIN, 0), (f32::MIN, 0));
            for c in 0..NUM_CELLS {
                if cells[c] != 0 || my[c] != 0 || op[c] != 0 {
                    continue;
                }
                inc.policy_move_inputs_with_access(&board, &q, c, 0, 0, &mut x);
                let got = pgm.score(&x, &mut hidden);
                max_err = max_err.max((got - want[c]).abs());
                scored += 1;
                if got > best_e.0 {
                    best_e = (got, c);
                }
                if want[c] > best_t.0 {
                    best_t = (want[c], c);
                }
            }
            top_agree += (best_e.1 == best_t.1) as usize;
        }
        eprintln!(
            "pgm parity: {n} positions, {scored} quiet cells, max |logit diff| {max_err:.3e}, quiet argmax agree {top_agree}/{n}"
        );
        assert!(top_agree * 10 >= n * 9);
    }
}
