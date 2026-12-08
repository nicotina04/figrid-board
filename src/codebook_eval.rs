//! Experimental no-message-passing codebook evaluator.
//!
//! This module mirrors the normal `IncrementalEval` shape for the RQ542
//! correctness gate. It is deliberately feature-gated and is not wired into
//! search by default.

use super::engine;
use cb2vec::{ReversibleTokenJournal, TokenDelta, TokenDeltaReplay, TokenDeltaSink};
use engine::board::{BOARD_SIZE, Board, BoardSearchState, Move, NUM_CELLS, Stone};
use engine::factored_codebook::FactoredQuantizedCodebookWeights;
use engine::pattern_table::{
    FULL_PATTERN_NUM_IDS, PATTERN_NUM_IDS, full_id_for_cell_dir, full_ids_for_cell, full_lookup_id,
    full_swap_id,
    swap_mapped_id,
};
pub use engine::search::EvalStateStepProfile;
use serde_json::Value;
use std::sync::OnceLock;

const MAX_DIRTY_CELLS: usize = 41;
// One move changes at most eleven Pattern4 windows in each of four directions.
const MAX_DIRECTION_DELTAS: usize = 44;
// Per component, a cell is the sum of four i16 embeddings. A region contains
// 25 cells. The wider intermediate bounds also cover one replacement delta
// and one activation delta before the exact invariant is restored.
const _: () = {
    let raw_abs_bound = 4 * (i16::MAX as i64 + 1);
    let replacement_delta_abs_bound = i16::MAX as i64 - i16::MIN as i64;
    let raw_intermediate_abs_bound = raw_abs_bound + replacement_delta_abs_bound;
    let region_abs_bound = MAX_REGION_CELLS as i64 * raw_abs_bound;
    let region_intermediate_abs_bound = region_abs_bound + raw_abs_bound;
    assert!(raw_intermediate_abs_bound <= i32::MAX as i64);
    assert!(region_intermediate_abs_bound <= i32::MAX as i64);
};
const REGIONS: usize = 9;
/// Cells in the largest region (25 on 15x15; 7x7 = 49 on 20x20).
#[allow(dead_code)] // read only by the overflow proof above
const MAX_REGION_CELLS: usize = (BOARD_SIZE + 2).div_ceil(3) * (BOARD_SIZE + 2).div_ceil(3);
pub const QUANT_EMBED_SCALE: i32 = 32;
pub const QUANT_HEAD_SCALE: i32 = 64;
pub const QUANT_FACTOR_SCALE: i32 = 64;

#[derive(Clone, Debug)]
pub struct CodebookWeights {
    pub dim: usize,
    pub fm_rank: usize,
    pub embeddings: Vec<f32>,
    pub head: Vec<f32>,
    pub factors: Vec<f32>,
    pub bias: f32,
}

impl CodebookWeights {
    pub fn deterministic(dim: usize, fm_rank: usize) -> Self {
        let weights =
            cb2vec::CodebookWeights::deterministic(PATTERN_NUM_IDS, REGIONS, dim, fm_rank);
        Self {
            dim: weights.dim,
            fm_rank: weights.fm_rank,
            embeddings: weights.embeddings,
            head: weights.head,
            factors: weights.factors,
            bias: weights.bias,
        }
    }

    /// Deterministic weights over either id space: [`PATTERN_NUM_IDS`]
    /// (legacy truncated vocabulary, identical to [`Self::deterministic`]) or
    /// [`FULL_PATTERN_NUM_IDS`] (full vocabulary). The generator is the same
    /// xorshift stream CB2Vec uses, so the legacy case is bit-identical.
    pub fn deterministic_with_num_ids(dim: usize, fm_rank: usize, num_ids: usize) -> Self {
        assert!(
            num_ids == PATTERN_NUM_IDS || num_ids == FULL_PATTERN_NUM_IDS,
            "unsupported codebook id-space size {num_ids}"
        );
        if num_ids == PATTERN_NUM_IDS {
            return Self::deterministic(dim, fm_rank);
        }
        let mut state = 0xC0DE_B00C_F00D_0542u64;
        let embeddings = deterministic_vec(&mut state, num_ids * dim, 0.02);
        let head = deterministic_vec(&mut state, REGIONS * dim, 0.02);
        let factors = deterministic_vec(&mut state, REGIONS * dim * fm_rank, 0.02);
        Self {
            dim,
            fm_rank,
            embeddings,
            head,
            factors,
            bias: 0.01,
        }
    }

    /// Magic of the NGCB1 binary weight format: `NGCB1\0\0\0`, then
    /// little-endian `u32` dim, fm_rank, num_ids, an `f32` bias, and the
    /// little-endian `f32` arrays embeddings (`num_ids * dim`), head
    /// (`9 * dim`) and factors (`9 * dim * fm_rank`), with nothing after them.
    pub const NGCB1_MAGIC: &'static [u8; 8] = b"NGCB1\0\0\0";

    /// Loads either an NGCB1 binary (detected by its magic) or a JSON model.
    /// The JSON path is exactly [`Self::from_json_bytes`].
    pub fn from_bytes_auto(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 8 && &data[..8] == Self::NGCB1_MAGIC {
            Self::from_ngcb1_bytes(data)
        } else {
            Self::from_json_bytes(data)
        }
    }

    /// Parses an NGCB1 binary. Both id spaces are accepted.
    pub fn from_ngcb1_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 + 12 + 4 || &data[..8] != Self::NGCB1_MAGIC {
            return Err("bad NGCB1 header".into());
        }
        let read_u32 =
            |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let dim = read_u32(8);
        let fm_rank = read_u32(12);
        let num_ids = read_u32(16);
        let bias = f32::from_le_bytes(data[20..24].try_into().unwrap());
        if dim == 0 {
            return Err("NGCB1 dim must be non-zero".into());
        }
        if fm_rank == 0 {
            return Err("fm_rank must be non-zero for the FIGRID evaluator".to_string());
        }
        if num_ids != PATTERN_NUM_IDS && num_ids != FULL_PATTERN_NUM_IDS {
            return Err(format!("NGCB1 num_ids {num_ids} unsupported"));
        }
        let n_emb = num_ids
            .checked_mul(dim)
            .ok_or("NGCB1 embedding length overflow")?;
        let n_head = REGIONS
            .checked_mul(dim)
            .ok_or("NGCB1 head length overflow")?;
        let n_fac = n_head
            .checked_mul(fm_rank)
            .ok_or("NGCB1 factor length overflow")?;
        let expected = n_emb
            .checked_add(n_head)
            .and_then(|n| n.checked_add(n_fac))
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(24))
            .ok_or("NGCB1 length overflow")?;
        if data.len() != expected {
            return Err(format!(
                "bad NGCB1 length: {} != {expected} (dim={dim} fm_rank={fm_rank} num_ids={num_ids})",
                data.len()
            ));
        }
        let read_f32s = |off: usize, n: usize| -> Vec<f32> {
            data[off..off + n * 4]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect()
        };
        let weights = Self {
            dim,
            fm_rank,
            embeddings: read_f32s(24, n_emb),
            head: read_f32s(24 + n_emb * 4, n_head),
            factors: read_f32s(24 + (n_emb + n_head) * 4, n_fac),
            bias,
        };
        weights.check_finite()?;
        Ok(weights)
    }

    /// Serializes to NGCB1 (see [`Self::NGCB1_MAGIC`]).
    pub fn to_ngcb1_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            24 + (self.embeddings.len() + self.head.len() + self.factors.len()) * 4,
        );
        out.extend_from_slice(Self::NGCB1_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.fm_rank as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_ids() as u32).to_le_bytes());
        out.extend_from_slice(&self.bias.to_le_bytes());
        for values in [&self.embeddings, &self.head, &self.factors] {
            for &value in values.iter() {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    pub fn from_json_bytes(data: &[u8]) -> Result<Self, String> {
        let root: Value = serde_json::from_slice(data)
            .map_err(|error| format!("failed to parse codebook json: {error}"))?;
        Self::from_json_value(&root)
    }

    pub fn from_json_value(root: &Value) -> Result<Self, String> {
        validate_figrid_json_schema(root)?;
        if json_embeddings_are_full_vocab(root) {
            return Self::from_full_vocab_json_value(root);
        }
        let weights =
            cb2vec::CodebookWeights::from_json_value(root).map_err(|error| error.to_string())?;
        Self::from_cb2vec(weights)
    }

    /// Full-vocabulary JSON models exceed CB2Vec's 16-bit token domain, so
    /// they are parsed here with the same field conventions as CB2Vec.
    fn from_full_vocab_json_value(root: &Value) -> Result<Self, String> {
        let metadata = root.get("metadata");
        let dim = metadata
            .and_then(|value| json_usize_opt(value, "embedding_dim"))
            .or_else(|| json_usize_opt(root, "embedding_dim"))
            .ok_or_else(|| "missing embedding_dim".to_string())?;
        let fm_rank = metadata
            .and_then(|value| json_usize_opt(value, "fm_rank"))
            .or_else(|| json_usize_opt(root, "fm_rank"))
            .unwrap_or(0);
        if dim == 0 {
            return Err("embedding_dim must be non-zero".to_string());
        }
        if fm_rank == 0 {
            return Err("fm_rank must be non-zero for the FIGRID evaluator".to_string());
        }
        let weights = root
            .get("weights")
            .ok_or_else(|| "missing weights object".to_string())?;
        let embeddings = json_f32_array(weights, "embeddings")?;
        let head = json_f32_array(weights, "head")?;
        let factors = json_f32_array(weights, "factors")?;
        let bias = weights
            .get("bias")
            .and_then(Value::as_f64)
            .map(|value| value as f32)
            .ok_or_else(|| "missing weights.bias".to_string())?;
        let expected_embeddings = FULL_PATTERN_NUM_IDS * dim;
        let expected_head = REGIONS * dim;
        let expected_factors = expected_head * fm_rank;
        if embeddings.len() != expected_embeddings {
            return Err(format!(
                "embedding length mismatch: got {}, expected {expected_embeddings}",
                embeddings.len()
            ));
        }
        if head.len() != expected_head {
            return Err(format!(
                "head length mismatch: got {}, expected {expected_head}",
                head.len()
            ));
        }
        if factors.len() != expected_factors {
            return Err(format!(
                "factor length mismatch: got {}, expected {expected_factors}",
                factors.len()
            ));
        }
        let weights = Self {
            dim,
            fm_rank,
            embeddings,
            head,
            factors,
            bias,
        };
        weights.check_finite()?;
        Ok(weights)
    }

    fn check_finite(&self) -> Result<(), String> {
        if !self.bias.is_finite() {
            return Err("non-finite bias".to_string());
        }
        for (name, values) in [
            ("embeddings", &self.embeddings),
            ("head", &self.head),
            ("factors", &self.factors),
        ] {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(format!("non-finite value in {name}"));
            }
        }
        Ok(())
    }

    fn from_cb2vec(weights: cb2vec::CodebookWeights) -> Result<Self, String> {
        let shape = weights.validate().map_err(|error| error.to_string())?;
        if shape.token_count() != PATTERN_NUM_IDS {
            return Err(format!(
                "embedding token count mismatch: got {}, expected {PATTERN_NUM_IDS}",
                shape.token_count()
            ));
        }
        if shape.group_count() != REGIONS {
            return Err(format!("unsupported region count: {}", shape.group_count()));
        }
        if shape.fm_rank() == 0 {
            return Err("fm_rank must be non-zero for the FIGRID evaluator".to_string());
        }
        Ok(Self {
            dim: weights.dim,
            fm_rank: weights.fm_rank,
            embeddings: weights.embeddings,
            head: weights.head,
            factors: weights.factors,
            bias: weights.bias,
        })
    }

    #[inline]
    pub fn feature_len(&self) -> usize {
        REGIONS * self.dim
    }

    /// Number of pattern ids the embedding table covers.
    #[inline]
    pub fn num_ids(&self) -> usize {
        self.embeddings.len() / self.dim
    }

    /// True when the embedding table covers the untruncated
    /// [`FULL_PATTERN_NUM_IDS`]-id vocabulary instead of the legacy
    /// [`PATTERN_NUM_IDS`]-id one.
    #[inline]
    pub fn is_full_vocab(&self) -> bool {
        self.num_ids() == FULL_PATTERN_NUM_IDS
    }

    pub fn quantize_i16_s32_s64(&self) -> QuantizedCodebookWeights {
        self.validate();
        if self.is_full_vocab() {
            // CB2Vec's quantizer validates a 16-bit token domain; the
            // rounding rule below is the same one it applies.
            return QuantizedCodebookWeights {
                dim: self.dim,
                fm_rank: self.fm_rank,
                embedding_scale: QUANT_EMBED_SCALE,
                head_scale: QUANT_HEAD_SCALE,
                factor_scale: QUANT_FACTOR_SCALE,
                embeddings: quantize_vec_i16(&self.embeddings, QUANT_EMBED_SCALE),
                head: quantize_vec_i16(&self.head, QUANT_HEAD_SCALE),
                factors: quantize_vec_i16(&self.factors, QUANT_FACTOR_SCALE),
                bias: self.bias,
            };
        }
        let weights = cb2vec::quantize_i16(
            self,
            QUANT_EMBED_SCALE,
            QUANT_HEAD_SCALE,
            QUANT_FACTOR_SCALE,
        )
        .expect("FIGRID codebook weights must be valid before quantization");
        QuantizedCodebookWeights {
            dim: weights.dim,
            fm_rank: weights.fm_rank,
            embedding_scale: weights.embedding_scale,
            head_scale: weights.head_scale,
            factor_scale: weights.factor_scale,
            embeddings: weights.embeddings,
            head: weights.head,
            factors: weights.factors,
            bias: weights.bias,
        }
    }

    fn validate(&self) {
        debug_assert!(
            self.embeddings.len() == PATTERN_NUM_IDS * self.dim
                || self.embeddings.len() == FULL_PATTERN_NUM_IDS * self.dim
        );
        debug_assert_eq!(self.head.len(), self.feature_len());
        debug_assert_eq!(self.factors.len(), self.feature_len() * self.fm_rank);
    }
}

/// True when `weights.embeddings` holds exactly `FULL_PATTERN_NUM_IDS * dim`
/// values, i.e. the model uses the full-vocabulary id space.
fn json_embeddings_are_full_vocab(root: &Value) -> bool {
    let dim = root
        .get("metadata")
        .and_then(|value| json_usize_opt(value, "embedding_dim"))
        .or_else(|| json_usize_opt(root, "embedding_dim"));
    let Some(dim) = dim.filter(|&dim| dim > 0) else {
        return false;
    };
    let len = root
        .get("weights")
        .and_then(|weights| weights.get("embeddings"))
        .and_then(Value::as_array)
        .map(Vec::len);
    FULL_PATTERN_NUM_IDS
        .checked_mul(dim)
        .is_some_and(|expected| len == Some(expected))
}

fn json_usize_opt(value: &Value, key: &str) -> Option<usize> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn json_f32_array(value: &Value, key: &str) -> Result<Vec<f32>, String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing weights.{key}"))?
        .iter()
        .map(|item| {
            item.as_f64()
                .map(|item| item as f32)
                .ok_or_else(|| format!("non-float value in weights.{key}"))
        })
        .collect()
}

fn deterministic_vec(state: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            let unit = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn quantize_vec_i16(values: &[f32], scale: i32) -> Vec<i16> {
    values
        .iter()
        .map(|&value| {
            (value * scale as f32)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16
        })
        .collect()
}

fn validate_figrid_json_schema(root: &Value) -> Result<(), String> {
    let format = root
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing format".to_string())?;
    if format != "noru-relation-fusion-eval-v1" && format != "noru-pattern4-codebook-eval-v1" {
        return Err(format!("unsupported codebook format: {format}"));
    }

    let model = root
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing model".to_string())?;
    if model != "codebook-region-fm" && model != "region-codebook-fm" {
        return Err(format!(
            "unsupported codebook model: {model}; expected codebook-region-fm"
        ));
    }

    let metadata = root.get("metadata");
    let regions = metadata
        .and_then(|value| value.get("regions"))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .or_else(|| {
            root.get("regions")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
        })
        .unwrap_or(REGIONS);
    if regions != REGIONS {
        return Err(format!("unsupported region count: {regions}"));
    }
    Ok(())
}

impl cb2vec::FloatCodebookAccess for CodebookWeights {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline(always)]
    fn fm_rank(&self) -> usize {
        self.fm_rank
    }

    #[inline(always)]
    fn embeddings(&self) -> &[f32] {
        &self.embeddings
    }

    #[inline(always)]
    fn head(&self) -> &[f32] {
        &self.head
    }

    #[inline(always)]
    fn factors(&self) -> &[f32] {
        &self.factors
    }

    #[inline(always)]
    fn bias(&self) -> f32 {
        self.bias
    }
}

#[derive(Clone, Debug)]
pub struct QuantizedCodebookWeights {
    pub dim: usize,
    pub fm_rank: usize,
    pub embedding_scale: i32,
    pub head_scale: i32,
    pub factor_scale: i32,
    pub embeddings: Vec<i16>,
    pub head: Vec<i16>,
    pub factors: Vec<i16>,
    pub bias: f32,
}

impl QuantizedCodebookWeights {
    #[inline]
    pub fn feature_len(&self) -> usize {
        REGIONS * self.dim
    }

    pub fn dequantized(&self) -> CodebookWeights {
        self.validate();
        CodebookWeights {
            dim: self.dim,
            fm_rank: self.fm_rank,
            embeddings: dequantize_vec_i16(&self.embeddings, self.embedding_scale),
            head: dequantize_vec_i16(&self.head, self.head_scale),
            factors: dequantize_vec_i16(&self.factors, self.factor_scale),
            bias: self.bias,
        }
    }

    /// Number of pattern ids the embedding table covers.
    #[inline]
    pub fn num_ids(&self) -> usize {
        self.embeddings.len() / self.dim
    }

    /// True when the embedding table covers the untruncated
    /// [`FULL_PATTERN_NUM_IDS`]-id vocabulary. Such weights are evaluated by
    /// this module only; CB2Vec's 16-bit token accessors cannot address them.
    #[inline]
    pub fn is_full_vocab(&self) -> bool {
        self.num_ids() == FULL_PATTERN_NUM_IDS
    }

    fn validate(&self) {
        debug_assert!(self.embedding_scale > 0);
        debug_assert!(self.head_scale > 0);
        debug_assert!(self.factor_scale > 0);
        debug_assert!(
            self.embeddings.len() == PATTERN_NUM_IDS * self.dim
                || self.embeddings.len() == FULL_PATTERN_NUM_IDS * self.dim
        );
        debug_assert_eq!(self.head.len(), self.feature_len());
        debug_assert_eq!(self.factors.len(), self.feature_len() * self.fm_rank);
    }
}

/// FIGRID-side view of quantized codebook weights over 32-bit pattern ids.
///
/// CB2Vec's [`cb2vec::QuantizedCodebookAccess`] addresses tokens as `u16`,
/// which covers the legacy [`PATTERN_NUM_IDS`] vocabulary but not the
/// [`FULL_PATTERN_NUM_IDS`] one. The incremental evaluator therefore works
/// on `u32` ids through this trait: the flat weights index their table
/// directly (either vocabulary), the factored weights (legacy only) forward
/// to their CB2Vec fast paths, and scoring always goes through CB2Vec's
/// grouped-uniform kernel so the arithmetic is shared.
pub(crate) trait QuantizedCodebookAccess {
    fn dim(&self) -> usize;
    fn embedding_scale(&self) -> i32;
    fn feature_len(&self) -> usize;
    fn pattern_count(&self) -> usize;
    fn validate_access(&self);
    #[inline(always)]
    fn prefetch_embedding(&self, _pattern_id: u32) {}
    fn add_embedding_to(&self, pattern_id: u32, out: &mut [i32]);
    fn add_embedding_delta_to(&self, old_pattern_id: u32, new_pattern_id: u32, out: &mut [i32]);
    fn score_uniform(&self, features: &[i32], group_divisor: usize) -> f32;

    #[inline(always)]
    fn is_full_vocab(&self) -> bool {
        self.pattern_count() == FULL_PATTERN_NUM_IDS
    }
}

impl QuantizedCodebookAccess for QuantizedCodebookWeights {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline(always)]
    fn embedding_scale(&self) -> i32 {
        self.embedding_scale
    }

    #[inline(always)]
    fn feature_len(&self) -> usize {
        self.head.len()
    }

    #[inline(always)]
    fn pattern_count(&self) -> usize {
        self.embeddings.len() / self.dim
    }

    #[inline]
    fn validate_access(&self) {
        cb2vec::QuantizedCodebookAccess::validate_access(self);
    }

    #[inline(always)]
    fn add_embedding_to(&self, pattern_id: u32, out: &mut [i32]) {
        let start = pattern_id as usize * self.dim;
        let embedding = &self.embeddings[start..start + self.dim];
        for (value, &component) in out.iter_mut().zip(embedding) {
            *value += i32::from(component);
        }
    }

    #[inline(always)]
    fn add_embedding_delta_to(&self, old_pattern_id: u32, new_pattern_id: u32, out: &mut [i32]) {
        let old_start = old_pattern_id as usize * self.dim;
        let new_start = new_pattern_id as usize * self.dim;
        let old = &self.embeddings[old_start..old_start + self.dim];
        let new = &self.embeddings[new_start..new_start + self.dim];
        for ((value, &old), &new) in out.iter_mut().zip(old).zip(new) {
            *value += i32::from(new) - i32::from(old);
        }
    }

    #[inline]
    fn score_uniform(&self, features: &[i32], group_divisor: usize) -> f32 {
        if self.is_full_vocab() {
            // Scoring reads only the head, factors, scales, and bias. The
            // head view keeps CB2Vec's shape validation within its 16-bit
            // token domain without touching the embedding table.
            cb2vec::score_quantized_uniform(features, &QuantizedHeadView(self), group_divisor)
        } else {
            cb2vec::score_quantized_uniform(features, self, group_divisor)
        }
        .expect("FIGRID quantized codebook shape is validated")
    }
}

impl QuantizedCodebookAccess for FactoredQuantizedCodebookWeights {
    #[inline(always)]
    fn dim(&self) -> usize {
        cb2vec::QuantizedCodebookAccess::dim(self)
    }

    #[inline(always)]
    fn embedding_scale(&self) -> i32 {
        cb2vec::QuantizedCodebookAccess::embedding_scale(self)
    }

    #[inline(always)]
    fn feature_len(&self) -> usize {
        cb2vec::QuantizedCodebookAccess::feature_len(self)
    }

    #[inline(always)]
    fn pattern_count(&self) -> usize {
        cb2vec::QuantizedCodebookAccess::pattern_count(self)
    }

    #[inline]
    fn validate_access(&self) {
        cb2vec::QuantizedCodebookAccess::validate_access(self);
    }

    #[inline(always)]
    fn add_embedding_to(&self, pattern_id: u32, out: &mut [i32]) {
        debug_assert!(pattern_id <= u32::from(u16::MAX));
        cb2vec::QuantizedCodebookAccess::add_embedding_to(self, pattern_id as u16, out);
    }

    #[inline(always)]
    fn add_embedding_delta_to(&self, old_pattern_id: u32, new_pattern_id: u32, out: &mut [i32]) {
        debug_assert!(old_pattern_id <= u32::from(u16::MAX));
        debug_assert!(new_pattern_id <= u32::from(u16::MAX));
        cb2vec::QuantizedCodebookAccess::add_embedding_delta_to(
            self,
            old_pattern_id as u16,
            new_pattern_id as u16,
            out,
        );
    }

    #[inline]
    fn score_uniform(&self, features: &[i32], group_divisor: usize) -> f32 {
        cb2vec::score_quantized_uniform(features, self, group_divisor)
            .expect("FIGRID quantized codebook shape is validated")
    }
}

/// Head/factor-only view of full-vocabulary quantized weights for CB2Vec's
/// scoring kernel. It reports a single token and never serves embeddings.
struct QuantizedHeadView<'a>(&'a QuantizedCodebookWeights);

impl cb2vec::QuantizedCodebookAccess for QuantizedHeadView<'_> {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.0.dim
    }

    #[inline(always)]
    fn fm_rank(&self) -> usize {
        self.0.fm_rank
    }

    #[inline(always)]
    fn embedding_scale(&self) -> i32 {
        self.0.embedding_scale
    }

    #[inline(always)]
    fn head_scale(&self) -> i32 {
        self.0.head_scale
    }

    #[inline(always)]
    fn factor_scale(&self) -> i32 {
        self.0.factor_scale
    }

    #[inline(always)]
    fn bias(&self) -> f32 {
        self.0.bias
    }

    #[inline(always)]
    fn token_count(&self) -> usize {
        1
    }

    #[inline(always)]
    fn head(&self) -> &[i16] {
        &self.0.head
    }

    #[inline(always)]
    fn factors(&self) -> &[i16] {
        &self.0.factors
    }

    fn embedding(&self, _token: u16, _component: usize) -> i16 {
        unreachable!("the scoring head view never serves embeddings")
    }
}

/// Head/factor-only view of full-vocabulary float weights for CB2Vec's
/// scoring kernel (see [`QuantizedHeadView`]).
struct FloatHeadView<'a>(&'a CodebookWeights);

impl cb2vec::FloatCodebookAccess for FloatHeadView<'_> {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.0.dim
    }

    #[inline(always)]
    fn fm_rank(&self) -> usize {
        self.0.fm_rank
    }

    #[inline(always)]
    fn embeddings(&self) -> &[f32] {
        // One row: CB2Vec derives the token count from this length only.
        &self.0.embeddings[..self.0.dim]
    }

    #[inline(always)]
    fn head(&self) -> &[f32] {
        &self.0.head
    }

    #[inline(always)]
    fn factors(&self) -> &[f32] {
        &self.0.factors
    }

    #[inline(always)]
    fn bias(&self) -> f32 {
        self.0.bias
    }
}

impl cb2vec::QuantizedCodebookAccess for QuantizedCodebookWeights {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline(always)]
    fn fm_rank(&self) -> usize {
        self.fm_rank
    }

    #[inline(always)]
    fn embedding_scale(&self) -> i32 {
        self.embedding_scale
    }

    #[inline(always)]
    fn head_scale(&self) -> i32 {
        self.head_scale
    }

    #[inline(always)]
    fn factor_scale(&self) -> i32 {
        self.factor_scale
    }

    #[inline(always)]
    fn bias(&self) -> f32 {
        self.bias
    }

    #[inline(always)]
    fn token_count(&self) -> usize {
        self.embeddings.len() / self.dim
    }

    #[inline(always)]
    fn head(&self) -> &[i16] {
        &self.head
    }

    #[inline(always)]
    fn factors(&self) -> &[i16] {
        &self.factors
    }

    #[inline(always)]
    fn embedding(&self, pattern_id: u16, component: usize) -> i16 {
        self.embeddings[pattern_id as usize * self.dim + component]
    }

    #[inline(always)]
    fn embedding_delta(&self, old_pattern_id: u16, new_pattern_id: u16, component: usize) -> i32 {
        let old = self.embeddings[old_pattern_id as usize * self.dim + component];
        let new = self.embeddings[new_pattern_id as usize * self.dim + component];
        i32::from(new) - i32::from(old)
    }

    #[inline(always)]
    fn add_embedding_to(&self, pattern_id: u16, out: &mut [i32]) {
        let start = pattern_id as usize * self.dim;
        let embedding = &self.embeddings[start..start + self.dim];
        for (value, &component) in out.iter_mut().zip(embedding) {
            *value += i32::from(component);
        }
    }

    #[inline(always)]
    fn add_embedding_delta_to(&self, old_pattern_id: u16, new_pattern_id: u16, out: &mut [i32]) {
        let old_start = old_pattern_id as usize * self.dim;
        let new_start = new_pattern_id as usize * self.dim;
        let old = &self.embeddings[old_start..old_start + self.dim];
        let new = &self.embeddings[new_start..new_start + self.dim];
        for ((value, &old), &new) in out.iter_mut().zip(old).zip(new) {
            *value += i32::from(new) - i32::from(old);
        }
    }
}

impl cb2vec::QuantizedCodebookAccess for FactoredQuantizedCodebookWeights {
    #[inline(always)]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline(always)]
    fn fm_rank(&self) -> usize {
        self.fm_rank()
    }

    #[inline(always)]
    fn embedding_scale(&self) -> i32 {
        self.embedding_scale()
    }

    #[inline(always)]
    fn head_scale(&self) -> i32 {
        self.head_scale()
    }

    #[inline(always)]
    fn factor_scale(&self) -> i32 {
        self.factor_scale()
    }

    #[inline(always)]
    fn bias(&self) -> f32 {
        self.bias()
    }

    #[inline(always)]
    fn token_count(&self) -> usize {
        self.token_count()
    }

    #[inline(always)]
    fn head(&self) -> &[i16] {
        self.head()
    }

    #[inline(always)]
    fn factors(&self) -> &[i16] {
        self.factors()
    }

    #[inline(always)]
    fn embedding(&self, pattern_id: u16, component: usize) -> i16 {
        let pattern_id = pattern_id as usize;
        let dim = self.dim();
        let class = self.classes()[pattern_id] as usize;
        let base = self.bases()[class * dim + component];
        let residual = self.residuals()[pattern_id * dim + component];
        (i32::from(base) + i32::from(residual)) as i16
    }

    #[inline(always)]
    fn embedding_delta(&self, old_pattern_id: u16, new_pattern_id: u16, component: usize) -> i32 {
        let old_pattern_id = old_pattern_id as usize;
        let new_pattern_id = new_pattern_id as usize;
        let dim = self.dim();
        let old_class = self.classes()[old_pattern_id] as usize;
        let new_class = self.classes()[new_pattern_id] as usize;
        let old_residual = self.residuals()[old_pattern_id * dim + component];
        let new_residual = self.residuals()[new_pattern_id * dim + component];
        let residual_delta = i32::from(new_residual) - i32::from(old_residual);
        if old_class == new_class {
            // The shared base cancels exactly and is not loaded.
            residual_delta
        } else {
            let old_base = self.bases()[old_class * dim + component];
            let new_base = self.bases()[new_class * dim + component];
            residual_delta + i32::from(new_base) - i32::from(old_base)
        }
    }

    #[inline(always)]
    fn add_embedding_to(&self, pattern_id: u16, out: &mut [i32]) {
        let pattern_id = pattern_id as usize;
        let dim = self.dim();
        let class = self.classes()[pattern_id] as usize;
        let base_start = class * dim;
        let residual_start = pattern_id * dim;
        let base = &self.bases()[base_start..base_start + dim];
        let residual = &self.residuals()[residual_start..residual_start + dim];
        for ((value, &base), &residual) in out.iter_mut().zip(base).zip(residual) {
            *value += i32::from(base) + i32::from(residual);
        }
    }

    #[inline(always)]
    fn add_embedding_delta_to(&self, old_pattern_id: u16, new_pattern_id: u16, out: &mut [i32]) {
        let old_pattern_id = old_pattern_id as usize;
        let new_pattern_id = new_pattern_id as usize;
        let dim = self.dim();
        let old_class = self.classes()[old_pattern_id] as usize;
        let new_class = self.classes()[new_pattern_id] as usize;
        let old_start = old_pattern_id * dim;
        let new_start = new_pattern_id * dim;
        let old_residual = &self.residuals()[old_start..old_start + dim];
        let new_residual = &self.residuals()[new_start..new_start + dim];
        if old_class == new_class {
            // The shared class base cancels for the whole vector.
            for ((value, &old), &new) in out.iter_mut().zip(old_residual).zip(new_residual) {
                *value += i32::from(new) - i32::from(old);
            }
        } else {
            let old_base_start = old_class * dim;
            let new_base_start = new_class * dim;
            let old_base = &self.bases()[old_base_start..old_base_start + dim];
            let new_base = &self.bases()[new_base_start..new_base_start + dim];
            for ((((value, &old_residual), &new_residual), &old_base), &new_base) in out
                .iter_mut()
                .zip(old_residual)
                .zip(new_residual)
                .zip(old_base)
                .zip(new_base)
            {
                *value += i32::from(new_residual) - i32::from(old_residual) + i32::from(new_base)
                    - i32::from(old_base);
            }
        }
    }
}

pub struct IncrementalCodebookEval {
    cell_black: Vec<f32>,
    cell_white: Vec<f32>,
    features_black: Vec<f32>,
    features_white: Vec<f32>,
    stack: Vec<UndoRecord>,
    last_dirty_cells: usize,
}

struct UndoRecord {
    changes: Vec<CellUndo>,
}

struct CellUndo {
    cell: usize,
    black: Vec<f32>,
    white: Vec<f32>,
}

impl IncrementalCodebookEval {
    pub fn new(weights: &CodebookWeights) -> Self {
        weights.validate();
        Self {
            cell_black: vec![0.0; NUM_CELLS * weights.dim],
            cell_white: vec![0.0; NUM_CELLS * weights.dim],
            features_black: vec![0.0; weights.feature_len()],
            features_white: vec![0.0; weights.feature_len()],
            stack: Vec::with_capacity(NUM_CELLS),
            last_dirty_cells: 0,
        }
    }

    pub fn refresh(&mut self, board: &Board, weights: &CodebookWeights) {
        weights.validate();
        self.cell_black.fill(0.0);
        self.cell_white.fill(0.0);
        self.features_black.fill(0.0);
        self.features_white.fill(0.0);

        for cell in 0..NUM_CELLS {
            compute_cell(
                board,
                weights,
                cell,
                Stone::Black,
                cell_slice_mut(&mut self.cell_black, cell, weights.dim),
            );
            add_cell_to_features(
                &self.cell_black,
                &mut self.features_black,
                cell,
                weights.dim,
                1.0,
            );

            compute_cell(
                board,
                weights,
                cell,
                Stone::White,
                cell_slice_mut(&mut self.cell_white, cell, weights.dim),
            );
            add_cell_to_features(
                &self.cell_white,
                &mut self.features_white,
                cell,
                weights.dim,
                1.0,
            );
        }

        self.stack.clear();
        self.last_dirty_cells = 0;
    }

    pub fn push_move(&mut self, board: &Board, mv: Move, weights: &CodebookWeights) {
        weights.validate();
        let dirty = dirty_cells_for_move(mv);
        let mut undo = UndoRecord {
            changes: Vec::with_capacity(dirty.len()),
        };

        for cell in dirty.iter().copied() {
            let old_black = cell_slice(&self.cell_black, cell, weights.dim).to_vec();
            let old_white = cell_slice(&self.cell_white, cell, weights.dim).to_vec();

            add_cell_to_features(
                &self.cell_black,
                &mut self.features_black,
                cell,
                weights.dim,
                -1.0,
            );
            add_cell_to_features(
                &self.cell_white,
                &mut self.features_white,
                cell,
                weights.dim,
                -1.0,
            );

            compute_cell(
                board,
                weights,
                cell,
                Stone::Black,
                cell_slice_mut(&mut self.cell_black, cell, weights.dim),
            );
            compute_cell(
                board,
                weights,
                cell,
                Stone::White,
                cell_slice_mut(&mut self.cell_white, cell, weights.dim),
            );

            add_cell_to_features(
                &self.cell_black,
                &mut self.features_black,
                cell,
                weights.dim,
                1.0,
            );
            add_cell_to_features(
                &self.cell_white,
                &mut self.features_white,
                cell,
                weights.dim,
                1.0,
            );

            undo.changes.push(CellUndo {
                cell,
                black: old_black,
                white: old_white,
            });
        }

        self.last_dirty_cells = dirty.len();
        self.stack.push(undo);
    }

    pub fn pop_move(&mut self, weights: &CodebookWeights) {
        let Some(undo) = self.stack.pop() else {
            return;
        };
        for change in undo.changes.into_iter().rev() {
            add_cell_to_features(
                &self.cell_black,
                &mut self.features_black,
                change.cell,
                weights.dim,
                -1.0,
            );
            add_cell_to_features(
                &self.cell_white,
                &mut self.features_white,
                change.cell,
                weights.dim,
                -1.0,
            );

            cell_slice_mut(&mut self.cell_black, change.cell, weights.dim)
                .copy_from_slice(&change.black);
            cell_slice_mut(&mut self.cell_white, change.cell, weights.dim)
                .copy_from_slice(&change.white);

            add_cell_to_features(
                &self.cell_black,
                &mut self.features_black,
                change.cell,
                weights.dim,
                1.0,
            );
            add_cell_to_features(
                &self.cell_white,
                &mut self.features_white,
                change.cell,
                weights.dim,
                1.0,
            );
        }
        self.last_dirty_cells = 0;
    }

    pub fn value(&self, board: &Board, weights: &CodebookWeights) -> f32 {
        let features = match board.side_to_move {
            Stone::Black => &self.features_black,
            Stone::White => &self.features_white,
        };
        value_from_features(features, weights)
    }

    pub fn last_dirty_cells(&self) -> usize {
        self.last_dirty_cells
    }

    pub fn last_dirty_ratio(&self) -> f32 {
        self.last_dirty_cells as f32 / NUM_CELLS as f32
    }
}

pub fn evaluate_full(board: &Board, weights: &CodebookWeights) -> f32 {
    let mut inc = IncrementalCodebookEval::new(weights);
    inc.refresh(board, weights);
    inc.value(board, weights)
}

pub struct IncrementalQuantizedCodebookEval {
    cell_black: Vec<i32>,
    cell_white: Vec<i32>,
    features_black: Vec<i32>,
    features_white: Vec<i32>,
    stack: Vec<QuantUndoRecord>,
    stack_len: usize,
    last_dirty_cells: usize,
    last_direction_deltas: usize,
    directional_delta: Option<QuantDirectionalDeltaState>,
}

struct QuantUndoRecord {
    len: usize,
    materialized: bool,
    cells: [usize; MAX_DIRTY_CELLS],
    /// Pattern ids captured at push time (legacy u16 ids are stored widened;
    /// the arithmetic is unchanged).
    pattern_ids: [[u32; 4]; MAX_DIRTY_CELLS],
    black: Vec<i32>,
    white: Vec<i32>,
}

struct QuantDirectionalDeltaState {
    raw_black: Vec<i32>,
    raw_white: Vec<i32>,
    journal: PatternJournal,
}

/// Reversible pattern-id journal in the id space of the loaded weights.
enum PatternJournal {
    /// Legacy vocabulary: journals the board's incrementally maintained
    /// `u16` ids directly.
    Legacy(ReversibleTokenJournal<u16, 4, MAX_DIRECTION_DELTAS>),
    /// Full vocabulary (`dim != 32` fallback): delegates to `cb2vec::ReversibleTokenJournal`.
    Full {
        journal: ReversibleTokenJournal<u32, 4, MAX_DIRECTION_DELTAS>,
        scratch: Vec<[u32; 4]>,
    },
    /// Full vocabulary (`dim == 32`): stores pre-allocated raw/feature snapshots per
    /// materialized ply so `pop` needs zero 6.4 MB embedding table reads.
    FullFast(Box<FullVocabDeltaJournal>),
}

#[derive(Clone, Copy, Default)]
struct DirtyDirEntry {
    cell: u16,
    dir: u8,
}

#[derive(Clone, Copy)]
struct DirtyDirList {
    len: u8,
    entries: [DirtyDirEntry; MAX_DIRECTION_DELTAS],
}

impl Default for DirtyDirList {
    fn default() -> Self {
        Self {
            len: 0,
            entries: [DirtyDirEntry::default(); MAX_DIRECTION_DELTAS],
        }
    }
}

#[inline]
fn dirty_dir_list_cached(mv: Move) -> &'static [DirtyDirEntry] {
    static LISTS: OnceLock<Box<[DirtyDirList; NUM_CELLS]>> = OnceLock::new();
    let table = LISTS.get_or_init(|| {
        let mut all = Box::new([DirtyDirList::default(); NUM_CELLS]);
        for m in 0..NUM_CELLS {
            let (mr, mc) = ((m / BOARD_SIZE) as i32, (m % BOARD_SIZE) as i32);
            let mut len = 0usize;
            for &cell in dirty_cells_cached(m) {
                if cell == m {
                    for dir in 0u8..4 {
                        all[m].entries[len] = DirtyDirEntry {
                            cell: cell as u16,
                            dir,
                        };
                        len += 1;
                    }
                    continue;
                }
                let dr = (cell / BOARD_SIZE) as i32 - mr;
                let dc = (cell % BOARD_SIZE) as i32 - mc;
                let dir = if dr == 0 {
                    0
                } else if dc == 0 {
                    1
                } else if dr == dc {
                    2
                } else {
                    debug_assert_eq!(dr, -dc, "dirty cell off the move's lines");
                    3
                };
                all[m].entries[len] = DirtyDirEntry {
                    cell: cell as u16,
                    dir,
                };
                len += 1;
            }
            all[m].len = len as u8;
        }
        all
    });
    let list = &table[mv];
    &list.entries[..list.len as usize]
}

#[derive(Clone)]
struct FullDeltaFrame {
    deltas_resolved: bool,
    materialized_black: bool,
    materialized_white: bool,
    sites_built: bool,
    pending_len: u8,
    delta_len: u8,
    site_len: u8,
    dirty_region_mask: u16,
    pending_cells: [u16; MAX_DIRECTION_DELTAS],
    pending_dirs: [u8; MAX_DIRECTION_DELTAS],
    pending_packed: [u32; MAX_DIRECTION_DELTAS],
    delta_cells: [u16; MAX_DIRECTION_DELTAS],
    delta_dirs: [u8; MAX_DIRECTION_DELTAS],
    old_ids: [u32; MAX_DIRECTION_DELTAS],
    new_ids: [u32; MAX_DIRECTION_DELTAS],
    site_cells: [u16; MAX_DIRTY_CELLS],
    old_raw_black: [[i32; 32]; MAX_DIRTY_CELLS],
    old_raw_white: [[i32; 32]; MAX_DIRTY_CELLS],
    old_features_black: [i32; REGIONS * 32],
    old_features_white: [i32; REGIONS * 32],
}

impl Default for FullDeltaFrame {
    fn default() -> Self {
        Self {
            deltas_resolved: false,
            materialized_black: false,
            materialized_white: false,
            sites_built: false,
            pending_len: 0,
            delta_len: 0,
            site_len: 0,
            dirty_region_mask: 0,
            pending_cells: [0; MAX_DIRECTION_DELTAS],
            pending_dirs: [0; MAX_DIRECTION_DELTAS],
            pending_packed: [0; MAX_DIRECTION_DELTAS],
            delta_cells: [0; MAX_DIRECTION_DELTAS],
            delta_dirs: [0; MAX_DIRECTION_DELTAS],
            old_ids: [0; MAX_DIRECTION_DELTAS],
            new_ids: [0; MAX_DIRECTION_DELTAS],
            site_cells: [0; MAX_DIRTY_CELLS],
            old_raw_black: [[0; 32]; MAX_DIRTY_CELLS],
            old_raw_white: [[0; 32]; MAX_DIRTY_CELLS],
            old_features_black: [0; REGIONS * 32],
            old_features_white: [0; REGIONS * 32],
        }
    }
}

impl FullDeltaFrame {
    #[inline(always)]
    fn push_delta(&mut self, cell: usize, dir: u8, old_id: u32, new_id: u32) {
        let i = self.delta_len as usize;
        debug_assert!(i < MAX_DIRECTION_DELTAS);
        self.delta_cells[i] = cell as u16;
        self.delta_dirs[i] = dir;
        self.old_ids[i] = old_id;
        self.new_ids[i] = new_id;
        self.delta_len = (i + 1) as u8;
    }

    #[inline]
    fn ensure_sites_built(&mut self) {
        if self.sites_built {
            return;
        }
        let delta_len = self.delta_len as usize;
        let mut site_idx = 0usize;
        let mut mask = 0u16;
        let mut i = 0usize;
        while i < delta_len {
            let cell = self.delta_cells[i] as usize;
            let mut end = i + 1;
            while end < delta_len && self.delta_cells[end] as usize == cell {
                end += 1;
            }
            self.site_cells[site_idx] = cell as u16;
            mask |= 1u16 << region_of_cell(cell);
            site_idx += 1;
            i = end;
        }
        self.site_len = site_idx as u8;
        self.dirty_region_mask = mask;
        self.sites_built = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_side<W: QuantizedCodebookAccess, const WHITE: bool>(
        &mut self,
        weights: &W,
        raw: &mut [i32],
        cell_buf: &mut [i32],
        features: &mut [i32],
        profile: &mut EvalStateStepProfile,
        profile_enabled: bool,
    ) {
        self.ensure_sites_built();
        let delta_len = self.delta_len as usize;
        let dirty_region_mask = self.dirty_region_mask;
        let (old_features, old_raw, mat_flag) = if WHITE {
            debug_assert!(!self.materialized_white);
            (
                &mut self.old_features_white,
                &mut self.old_raw_white,
                &mut self.materialized_white,
            )
        } else {
            debug_assert!(!self.materialized_black);
            (
                &mut self.old_features_black,
                &mut self.old_raw_black,
                &mut self.materialized_black,
            )
        };
        let mut rem = dirty_region_mask;
        while rem != 0 {
            let r = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let off = r * 32;
            old_features[off..off + 32].copy_from_slice(&features[off..off + 32]);
        }

        let mut site_idx = 0usize;
        let mut i = 0usize;
        while i < delta_len {
            let cell = self.delta_cells[i] as usize;
            let mut end = i + 1;
            while end < delta_len && self.delta_cells[end] as usize == cell {
                end += 1;
            }
            let cell_off = cell * 32;
            let raw_cell = &mut raw[cell_off..cell_off + 32];
            debug_assert_eq!(self.site_cells[site_idx], cell as u16);
            old_raw[site_idx].copy_from_slice(raw_cell);

            let numeric_start = EvalStateStepProfile::start(profile_enabled);
            for k in i..end {
                if k + 3 < delta_len {
                    let pf_old = self.old_ids[k + 3];
                    let pf_new = self.new_ids[k + 3];
                    weights.prefetch_embedding(if WHITE { full_swap_id(pf_old) } else { pf_old });
                    weights.prefetch_embedding(if WHITE { full_swap_id(pf_new) } else { pf_new });
                }
                let old_id = self.old_ids[k];
                let new_id = self.new_ids[k];
                weights.add_embedding_delta_to(
                    if WHITE { full_swap_id(old_id) } else { old_id },
                    if WHITE { full_swap_id(new_id) } else { new_id },
                    raw_cell,
                );
            }
            profile.add_recompute(numeric_start);

            let aggregate_start = EvalStateStepProfile::start(profile_enabled);
            refresh_quantized_cell_activation_dim32(
                raw_cell,
                &mut cell_buf[cell_off..cell_off + 32],
                features,
                cell,
            );
            profile.add_aggregate(aggregate_start);

            site_idx += 1;
            i = end;
        }
        debug_assert_eq!(self.site_len, site_idx as u8);
        *mat_flag = true;
    }
}

struct FullVocabDeltaJournal {
    logical: Vec<[u32; 4]>,
    frames: Vec<FullDeltaFrame>,
    depth: usize,
    resolved_depth: usize,
    materialized_depth_black: usize,
    materialized_depth_white: usize,
}

impl FullVocabDeltaJournal {
    fn new() -> Self {
        Self {
            logical: vec![[0u32; 4]; NUM_CELLS],
            frames: Vec::with_capacity(32),
            depth: 0,
            resolved_depth: 0,
            materialized_depth_black: 0,
            materialized_depth_white: 0,
        }
    }

    fn reset(&mut self, board: &Board) {
        for (cell, ids) in self.logical.iter_mut().enumerate() {
            *ids = full_ids_for_cell(&board.black, &board.white, cell);
        }
        self.depth = 0;
        self.resolved_depth = 0;
        self.materialized_depth_black = 0;
        self.materialized_depth_white = 0;
    }

    fn push_after(
        &mut self,
        board: &Board,
        mv: Move,
        _dirty: &[usize],
        board_search_state: Option<&BoardSearchState>,
    ) -> usize {
        let dir_entries = dirty_dir_list_cached(mv);
        let packed_state = board_search_state.filter(|state| state.packed_line_windows_enabled());
        debug_assert!(packed_state.is_none_or(|state| state.is_synchronized(board)));

        if let Some(state) = packed_state {
            if self.depth == self.frames.len() {
                self.frames.push(FullDeltaFrame::default());
            }
            let frame = &mut self.frames[self.depth];
            frame.deltas_resolved = false;
            frame.materialized_black = false;
            frame.materialized_white = false;
            frame.sites_built = false;
            frame.delta_len = 0;
            frame.site_len = 0;
            for (k, entry) in dir_entries.iter().enumerate() {
                frame.pending_cells[k] = entry.cell;
                frame.pending_dirs[k] = entry.dir;
                frame.pending_packed[k] = state
                    .packed_line_window(entry.cell as usize, entry.dir as usize)
                    .expect("enabled packed windows");
            }
            frame.pending_len = dir_entries.len() as u8;
            self.depth += 1;
            return dir_entries.len();
        }

        self.resolve_deltas_up_to(self.depth);
        if self.depth == self.frames.len() {
            self.frames.push(FullDeltaFrame::default());
        }
        let frame = &mut self.frames[self.depth];
        frame.deltas_resolved = true;
        frame.materialized_black = false;
        frame.materialized_white = false;
        frame.sites_built = false;
        frame.pending_len = 0;
        frame.delta_len = 0;
        frame.site_len = 0;
        frame.dirty_region_mask = 0;
        for entry in dir_entries {
            let cell = entry.cell as usize;
            let dir = entry.dir as usize;
            let new_id = full_id_for_cell_dir(&board.black, &board.white, cell, dir);
            let old_id = self.logical[cell][dir];
            if new_id != old_id {
                frame.push_delta(cell, entry.dir, old_id, new_id);
                self.logical[cell][dir] = new_id;
            }
        }
        self.depth += 1;
        self.resolved_depth = self.depth;
        frame.delta_len as usize
    }

    fn resolve_deltas_up_to(&mut self, target_depth: usize) {
        while self.resolved_depth < target_depth {
            let frame = &mut self.frames[self.resolved_depth];
            if !frame.deltas_resolved {
                let pending_len = frame.pending_len as usize;
                for k in 0..pending_len {
                    let cell = frame.pending_cells[k] as usize;
                    let dir_u8 = frame.pending_dirs[k];
                    let dir = dir_u8 as usize;
                    let new_id = full_lookup_id(frame.pending_packed[k]);
                    let old_id = self.logical[cell][dir];
                    if new_id != old_id {
                        frame.push_delta(cell, dir_u8, old_id, new_id);
                        self.logical[cell][dir] = new_id;
                    }
                }
                frame.deltas_resolved = true;
            }
            self.resolved_depth += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_1ply_readonly_side<W: QuantizedCodebookAccess, const WHITE: bool>(
        &self,
        weights: &W,
        raw: &[i32],
        cell_buf: &[i32],
        features: &[i32],
        profile: &mut EvalStateStepProfile,
        profile_enabled: bool,
    ) -> f32 {
        let frame = &self.frames[self.depth - 1];
        let mut temp_features = [0i32; REGIONS * 32];
        temp_features.copy_from_slice(features);

        let mut stack_cells = [0u16; MAX_DIRECTION_DELTAS];
        let mut stack_old = [0u32; MAX_DIRECTION_DELTAS];
        let mut stack_new = [0u32; MAX_DIRECTION_DELTAS];
        let (cells, old_ids, new_ids, dlen): (&[u16], &[u32], &[u32], usize) =
            if !frame.deltas_resolved {
                let mut len = 0usize;
                for k in 0..frame.pending_len as usize {
                    let cell = frame.pending_cells[k] as usize;
                    let dir = frame.pending_dirs[k] as usize;
                    let new_id = full_lookup_id(frame.pending_packed[k]);
                    let old_id = self.logical[cell][dir];
                    if new_id != old_id {
                        stack_cells[len] = cell as u16;
                        stack_old[len] = old_id;
                        stack_new[len] = new_id;
                        len += 1;
                    }
                }
                (&stack_cells, &stack_old, &stack_new, len)
            } else {
                (
                    &frame.delta_cells,
                    &frame.old_ids,
                    &frame.new_ids,
                    frame.delta_len as usize,
                )
            };

        let mut i = 0usize;
        while i < dlen {
            let cell = cells[i] as usize;
            let mut end = i + 1;
            while end < dlen && cells[end] as usize == cell {
                end += 1;
            }
            let cell_off = cell * 32;
            let mut tmp_raw = [0i32; 32];
            tmp_raw.copy_from_slice(&raw[cell_off..cell_off + 32]);

            let numeric_start = EvalStateStepProfile::start(profile_enabled);
            for k in i..end {
                if k + 3 < dlen {
                    let pf_old = old_ids[k + 3];
                    let pf_new = new_ids[k + 3];
                    weights.prefetch_embedding(if WHITE { full_swap_id(pf_old) } else { pf_old });
                    weights.prefetch_embedding(if WHITE { full_swap_id(pf_new) } else { pf_new });
                }
                let old_id = old_ids[k];
                let new_id = new_ids[k];
                weights.add_embedding_delta_to(
                    if WHITE { full_swap_id(old_id) } else { old_id },
                    if WHITE { full_swap_id(new_id) } else { new_id },
                    &mut tmp_raw,
                );
            }
            profile.add_recompute(numeric_start);

            let aggregate_start = EvalStateStepProfile::start(profile_enabled);
            add_quantized_cell_delta_readonly_dim32(
                &tmp_raw,
                &cell_buf[cell_off..cell_off + 32],
                &mut temp_features,
                cell,
            );
            profile.add_aggregate(aggregate_start);

            i = end;
        }

        let start = EvalStateStepProfile::start(profile_enabled);
        let value = quant_value_from_features(&temp_features, weights);
        profile.add_forward(start);
        value
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_pending_for_color<W: QuantizedCodebookAccess>(
        &mut self,
        color: Stone,
        weights: &W,
        raw_black: &mut [i32],
        raw_white: &mut [i32],
        cell_black: &mut [i32],
        cell_white: &mut [i32],
        features_black: &mut [i32],
        features_white: &mut [i32],
        profile: &mut EvalStateStepProfile,
        profile_enabled: bool,
    ) {
        debug_assert_eq!(weights.dim(), 32);
        debug_assert_eq!(features_black.len(), REGIONS * 32);
        debug_assert_eq!(features_white.len(), REGIONS * 32);
        self.resolve_deltas_up_to(self.depth);
        match color {
            Stone::Black => {
                while self.materialized_depth_black < self.depth {
                    self.frames[self.materialized_depth_black].materialize_side::<W, false>(
                        weights,
                        raw_black,
                        cell_black,
                        features_black,
                        profile,
                        profile_enabled,
                    );
                    self.materialized_depth_black += 1;
                }
            }
            Stone::White => {
                while self.materialized_depth_white < self.depth {
                    self.frames[self.materialized_depth_white].materialize_side::<W, true>(
                        weights,
                        raw_white,
                        cell_white,
                        features_white,
                        profile,
                        profile_enabled,
                    );
                    self.materialized_depth_white += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_pending<W: QuantizedCodebookAccess>(
        &mut self,
        weights: &W,
        raw_black: &mut [i32],
        raw_white: &mut [i32],
        cell_black: &mut [i32],
        cell_white: &mut [i32],
        features_black: &mut [i32],
        features_white: &mut [i32],
        profile: &mut EvalStateStepProfile,
        profile_enabled: bool,
    ) {
        self.materialize_pending_for_color(
            Stone::Black,
            weights,
            raw_black,
            raw_white,
            cell_black,
            cell_white,
            features_black,
            features_white,
            profile,
            profile_enabled,
        );
        self.materialize_pending_for_color(
            Stone::White,
            weights,
            raw_black,
            raw_white,
            cell_black,
            cell_white,
            features_black,
            features_white,
            profile,
            profile_enabled,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn pop(
        &mut self,
        raw_black: &mut [i32],
        raw_white: &mut [i32],
        cell_black: &mut [i32],
        cell_white: &mut [i32],
        features_black: &mut [i32],
        features_white: &mut [i32],
        profile: &mut EvalStateStepProfile,
        profile_enabled: bool,
    ) -> Option<usize> {
        if self.depth == 0 {
            return None;
        }
        self.depth -= 1;
        let frame = &self.frames[self.depth];
        if !frame.deltas_resolved {
            debug_assert!(!frame.materialized_black && !frame.materialized_white);
            return Some(frame.pending_len as usize);
        }
        self.resolved_depth -= 1;
        let delta_len = frame.delta_len as usize;
        for k in (0..delta_len).rev() {
            let cell = frame.delta_cells[k] as usize;
            let dir = frame.delta_dirs[k] as usize;
            self.logical[cell][dir] = frame.old_ids[k];
        }
        if frame.materialized_black {
            self.materialized_depth_black -= 1;
            let aggregate_start = EvalStateStepProfile::start(profile_enabled);
            let mut rem = frame.dirty_region_mask;
            while rem != 0 {
                let r = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let off = r * 32;
                features_black[off..off + 32].copy_from_slice(&frame.old_features_black[off..off + 32]);
            }
            profile.add_aggregate(aggregate_start);

            let restore_start = EvalStateStepProfile::start(profile_enabled);
            for s in 0..frame.site_len as usize {
                let cell = frame.site_cells[s] as usize;
                let cell_off = cell * 32;
                restore_quantized_cell_dim32(
                    &frame.old_raw_black[s],
                    &mut raw_black[cell_off..cell_off + 32],
                    &mut cell_black[cell_off..cell_off + 32],
                );
            }
            profile.add_restore(restore_start);
        }
        if frame.materialized_white {
            self.materialized_depth_white -= 1;
            let aggregate_start = EvalStateStepProfile::start(profile_enabled);
            let mut rem = frame.dirty_region_mask;
            while rem != 0 {
                let r = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let off = r * 32;
                features_white[off..off + 32].copy_from_slice(&frame.old_features_white[off..off + 32]);
            }
            profile.add_aggregate(aggregate_start);

            let restore_start = EvalStateStepProfile::start(profile_enabled);
            for s in 0..frame.site_len as usize {
                let cell = frame.site_cells[s] as usize;
                let cell_off = cell * 32;
                restore_quantized_cell_dim32(
                    &frame.old_raw_white[s],
                    &mut raw_white[cell_off..cell_off + 32],
                    &mut cell_white[cell_off..cell_off + 32],
                );
            }
            profile.add_restore(restore_start);
        }
        Some(delta_len)
    }
}

impl PatternJournal {
    fn new(dim: usize, full_vocab: bool) -> Self {
        if full_vocab && dim == 32 {
            Self::FullFast(Box::new(FullVocabDeltaJournal::new()))
        } else if full_vocab {
            Self::Full {
                journal: ReversibleTokenJournal::new(NUM_CELLS, NUM_CELLS),
                scratch: vec![[0u32; 4]; NUM_CELLS],
            }
        } else {
            Self::Legacy(ReversibleTokenJournal::new(NUM_CELLS, NUM_CELLS))
        }
    }

    fn reset(&mut self, board: &Board) {
        match self {
            Self::Legacy(journal) => journal.reset(board.line_pattern_ids.as_ref()),
            Self::Full { journal, scratch } => {
                for (cell, ids) in scratch.iter_mut().enumerate() {
                    *ids = full_ids_for_cell(&board.black, &board.white, cell);
                }
                journal.reset(scratch);
            }
            Self::FullFast(journal) => journal.reset(board),
        }
    }

    /// `mv` is the stone just placed (the dirty cells are the ones on its four lines).
    fn push_after(
        &mut self,
        board: &Board,
        mv: Move,
        dirty: &[usize],
        board_search_state: Option<&BoardSearchState>,
    ) -> usize {
        match self {
            Self::Legacy(journal) => journal.push_after(board.line_pattern_ids.as_ref(), dirty),
            Self::Full { journal, scratch } => {
                let packed = board_search_state.filter(|state| state.packed_line_windows_enabled());
                debug_assert!(packed.is_none_or(|state| state.is_synchronized(board)));
                let directional_id = |cell, dir| match packed {
                    Some(state) => full_lookup_id(
                        state.packed_line_window(cell, dir).expect("enabled packed windows"),
                    ),
                    None => full_id_for_cell_dir(&board.black, &board.white, cell, dir),
                };
                let logical = journal.logical_tokens();
                let (mr, mc) = ((mv / BOARD_SIZE) as i32, (mv % BOARD_SIZE) as i32);
                for &cell in dirty {
                    scratch[cell] = logical[cell];
                    if cell == mv {
                        scratch[cell] = match packed {
                            Some(_) => std::array::from_fn(|dir| directional_id(cell, dir)),
                            None => full_ids_for_cell(&board.black, &board.white, cell),
                        };
                        debug_assert_eq!(scratch[cell], full_ids_for_cell(&board.black, &board.white, cell));
                        continue;
                    }
                    let dr = (cell / BOARD_SIZE) as i32 - mr;
                    let dc = (cell % BOARD_SIZE) as i32 - mc;
                    let dir = if dr == 0 {
                        0
                    } else if dc == 0 {
                        1
                    } else if dr == dc {
                        2
                    } else {
                        debug_assert_eq!(dr, -dc, "dirty cell off the move's lines");
                        3
                    };
                    scratch[cell][dir] = directional_id(cell, dir);
                    debug_assert_eq!(scratch[cell], full_ids_for_cell(&board.black, &board.white, cell));
                }
                journal.push_after(scratch, dirty)
            }
            Self::FullFast(journal) => journal.push_after(board, mv, dirty, board_search_state),
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::Legacy(journal) => journal.depth(),
            Self::Full { journal, .. } => journal.depth(),
            Self::FullFast(journal) => journal.depth,
        }
    }

    #[inline]
    fn logical_full_tokens(&self) -> Option<&[[u32; 4]]> {
        match self {
            Self::Full { journal, .. } => Some(journal.logical_tokens()),
            Self::FullFast(journal) => (journal.resolved_depth == journal.depth).then_some(&journal.logical),
            Self::Legacy(_) => None,
        }
    }
}

impl QuantDirectionalDeltaState {
    fn new(dim: usize, full_vocab: bool) -> Self {
        Self {
            raw_black: vec![0; NUM_CELLS * dim],
            raw_white: vec![0; NUM_CELLS * dim],
            journal: PatternJournal::new(dim, full_vocab),
        }
    }

    #[cfg(test)]
    fn logical_pattern_ids(&self) -> &[[u16; 4]] {
        match &self.journal {
            PatternJournal::Legacy(journal) => journal.logical_tokens(),
            PatternJournal::Full { .. } | PatternJournal::FullFast(_) => {
                panic!("full-vocabulary journal holds u32 ids")
            }
        }
    }

    #[cfg(test)]
    fn logical_full_pattern_ids(&self) -> &[[u32; 4]] {
        self.journal
            .logical_full_tokens()
            .expect("legacy journal holds u16 ids")
    }
}

struct QuantizedCodebookTokenSink<'a, W: QuantizedCodebookAccess> {
    weights: &'a W,
    raw_black: &'a mut [i32],
    raw_white: &'a mut [i32],
    cell_black: &'a mut [i32],
    cell_white: &'a mut [i32],
    features_black: &'a mut [i32],
    features_white: &'a mut [i32],
    profile: &'a mut EvalStateStepProfile,
    profile_enabled: bool,
    restore: bool,
    full_vocab: bool,
}

impl<'a, W: QuantizedCodebookAccess> QuantizedCodebookTokenSink<'a, W> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        weights: &'a W,
        raw_black: &'a mut [i32],
        raw_white: &'a mut [i32],
        cell_black: &'a mut [i32],
        cell_white: &'a mut [i32],
        features_black: &'a mut [i32],
        features_white: &'a mut [i32],
        profile: &'a mut EvalStateStepProfile,
        profile_enabled: bool,
        restore: bool,
    ) -> Self {
        Self {
            weights,
            raw_black,
            raw_white,
            cell_black,
            cell_white,
            features_black,
            features_white,
            profile,
            profile_enabled,
            restore,
            full_vocab: weights.is_full_vocab(),
        }
    }

    #[inline(always)]
    fn apply_delta<T: Copy + Into<u32>>(
        weights: &W,
        full_vocab: bool,
        site: u16,
        delta: TokenDelta<T>,
        raw_black: &mut [i32],
        raw_white: &mut [i32],
    ) {
        debug_assert_eq!(site, delta.site());
        debug_assert!((delta.lane() as usize) < 4);
        let old: u32 = delta.old().into();
        let new: u32 = delta.new_token().into();
        apply_quantized_token_delta_to_raw(old, new, weights, full_vocab, Stone::Black, raw_black);
        apply_quantized_token_delta_to_raw(old, new, weights, full_vocab, Stone::White, raw_white);
    }
}

impl<W: QuantizedCodebookAccess, T: Copy + Into<u32>> TokenDeltaSink<T>
    for QuantizedCodebookTokenSink<'_, W>
{
    #[inline]
    fn apply_site(&mut self, site: u16, deltas: &[TokenDelta<T>], replay: TokenDeltaReplay) {
        let cell = site as usize;
        let numeric_start = EvalStateStepProfile::start(self.profile_enabled);
        let weights = self.weights;
        let full_vocab = self.full_vocab;
        let raw_black = quant_cell_slice_mut(self.raw_black, cell, weights.dim());
        let raw_white = quant_cell_slice_mut(self.raw_white, cell, weights.dim());
        match replay {
            TokenDeltaReplay::Forward => {
                for &delta in deltas {
                    Self::apply_delta(weights, full_vocab, site, delta, raw_black, raw_white);
                }
            }
            TokenDeltaReplay::Reverse => {
                for &delta in deltas.iter().rev() {
                    Self::apply_delta(
                        weights,
                        full_vocab,
                        site,
                        delta.reversed(),
                        raw_black,
                        raw_white,
                    );
                }
            }
        }
        if self.restore {
            self.profile.add_restore(numeric_start);
        } else {
            self.profile.add_recompute(numeric_start);
        }

        let aggregate_start = EvalStateStepProfile::start(self.profile_enabled);
        refresh_quantized_cell_activation(
            self.raw_black,
            self.cell_black,
            self.features_black,
            cell,
            self.weights.dim(),
        );
        refresh_quantized_cell_activation(
            self.raw_white,
            self.cell_white,
            self.features_white,
            cell,
            self.weights.dim(),
        );
        self.profile.add_aggregate(aggregate_start);
    }
}

impl QuantUndoRecord {
    fn new(dim: usize) -> Self {
        Self {
            len: 0,
            materialized: false,
            cells: [0; MAX_DIRTY_CELLS],
            pattern_ids: [[0u32; 4]; MAX_DIRTY_CELLS],
            black: vec![0; MAX_DIRTY_CELLS * dim],
            white: vec![0; MAX_DIRTY_CELLS * dim],
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.materialized = false;
    }
}

impl IncrementalQuantizedCodebookEval {
    /// 0.8.6: the directional-delta materialization path (bit-identical to
    /// the legacy full-recompute path, roughly 2x faster on it) is now the
    /// default for every consumer. Use [`Self::new_with_directional_delta`]
    /// with `false` only to A/B the legacy path.
    pub fn new(weights: &QuantizedCodebookWeights) -> Self {
        Self::new_with_directional_delta(weights, true)
    }

    pub fn new_with_directional_delta(
        weights: &QuantizedCodebookWeights,
        directional_delta: bool,
    ) -> Self {
        Self::new_with_access(weights, directional_delta)
    }

    pub(crate) fn new_with_access<W: QuantizedCodebookAccess>(
        weights: &W,
        directional_delta: bool,
    ) -> Self {
        weights.validate_access();
        let dim = weights.dim();
        Self {
            cell_black: vec![0; NUM_CELLS * dim],
            cell_white: vec![0; NUM_CELLS * dim],
            features_black: vec![0; weights.feature_len()],
            features_white: vec![0; weights.feature_len()],
            stack: if directional_delta {
                Vec::new()
            } else {
                (0..NUM_CELLS).map(|_| QuantUndoRecord::new(dim)).collect()
            },
            stack_len: 0,
            last_dirty_cells: 0,
            last_direction_deltas: 0,
            directional_delta: directional_delta
                .then(|| QuantDirectionalDeltaState::new(dim, weights.is_full_vocab())),
        }
    }

    pub fn directional_delta_enabled(&self) -> bool {
        self.directional_delta.is_some()
    }

    pub fn refresh(&mut self, board: &Board, weights: &QuantizedCodebookWeights) {
        self.refresh_with_access(board, weights);
    }

    pub(crate) fn refresh_with_access<W: QuantizedCodebookAccess>(
        &mut self,
        board: &Board,
        weights: &W,
    ) {
        weights.validate_access();
        let dim = weights.dim();
        let full_vocab = weights.is_full_vocab();
        self.cell_black.fill(0);
        self.cell_white.fill(0);
        self.features_black.fill(0);
        self.features_white.fill(0);

        for cell in 0..NUM_CELLS {
            let pattern_ids = ids_for_cell(board, cell, full_vocab);
            compute_cell_quantized_from_pattern_ids(
                &pattern_ids,
                weights,
                Stone::Black,
                quant_cell_slice_mut(&mut self.cell_black, cell, dim),
            );
            add_quant_cell_to_features(&self.cell_black, &mut self.features_black, cell, dim, 1);

            compute_cell_quantized_from_pattern_ids(
                &pattern_ids,
                weights,
                Stone::White,
                quant_cell_slice_mut(&mut self.cell_white, cell, dim),
            );
            add_quant_cell_to_features(&self.cell_white, &mut self.features_white, cell, dim, 1);

            if let Some(state) = self.directional_delta.as_mut() {
                compute_cell_quantized_raw_from_pattern_ids(
                    &pattern_ids,
                    weights,
                    Stone::Black,
                    quant_cell_slice_mut(&mut state.raw_black, cell, dim),
                );
                compute_cell_quantized_raw_from_pattern_ids(
                    &pattern_ids,
                    weights,
                    Stone::White,
                    quant_cell_slice_mut(&mut state.raw_white, cell, dim),
                );
            }
        }

        if let Some(state) = self.directional_delta.as_mut() {
            state.journal.reset(board);
        }

        self.stack_len = 0;
        self.last_dirty_cells = 0;
        self.last_direction_deltas = 0;
    }

    pub fn push_move(&mut self, board: &Board, mv: Move, weights: &QuantizedCodebookWeights) {
        let _ = self.push_move_profiled_with_access(board, mv, weights, false);
    }

    pub fn push_move_profiled(
        &mut self,
        board: &Board,
        mv: Move,
        weights: &QuantizedCodebookWeights,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        self.push_move_profiled_with_access(board, mv, weights, profile_enabled)
    }

    pub(crate) fn push_move_profiled_with_access<W: QuantizedCodebookAccess>(
        &mut self,
        board: &Board,
        mv: Move,
        weights: &W,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        self.push_move_profiled_with_search_state(board, mv, weights, profile_enabled, None)
    }

    /// A supplied sidecar must describe `board` after the move.
    pub(crate) fn push_move_profiled_with_search_state<W: QuantizedCodebookAccess>(
        &mut self,
        board: &Board,
        mv: Move,
        weights: &W,
        profile_enabled: bool,
        board_search_state: Option<&BoardSearchState>,
    ) -> EvalStateStepProfile {
        weights.validate_access();
        if self.directional_delta.is_some() {
            return self.push_move_directional_delta(board, mv, weights, profile_enabled, board_search_state);
        }
        let mut profile = EvalStateStepProfile {
            push_calls: 1,
            ..EvalStateStepProfile::default()
        };
        let start = EvalStateStepProfile::start(profile_enabled);
        let dirty = dirty_cells_for_move(mv);
        profile.add_dirty_list(start);
        debug_assert!(dirty.len() <= MAX_DIRTY_CELLS);
        debug_assert!(
            self.stack_len < self.stack.len(),
            "quantized codebook undo stack overflow"
        );
        let undo = &mut self.stack[self.stack_len];
        undo.clear();

        let full_vocab = weights.is_full_vocab();
        let start = EvalStateStepProfile::start(profile_enabled);
        for cell in dirty.iter().copied() {
            let undo_idx = undo.len;
            undo.cells[undo_idx] = cell;
            undo.pattern_ids[undo_idx] = ids_for_cell(board, cell, full_vocab);
            undo.len += 1;
        }
        profile.add_frame_write(start);

        self.last_dirty_cells = dirty.len();
        self.stack_len += 1;
        profile
    }

    fn push_move_directional_delta<W: QuantizedCodebookAccess>(
        &mut self,
        board: &Board,
        mv: Move,
        weights: &W,
        profile_enabled: bool,
        board_search_state: Option<&BoardSearchState>,
    ) -> EvalStateStepProfile {
        weights.validate_access();
        let mut profile = EvalStateStepProfile {
            push_calls: 1,
            ..EvalStateStepProfile::default()
        };
        let start = EvalStateStepProfile::start(profile_enabled);
        let dirty = dirty_cells_cached(mv);
        profile.add_dirty_list(start);
        debug_assert!(dirty.len() <= MAX_DIRTY_CELLS);

        let start = EvalStateStepProfile::start(profile_enabled);
        let state = self
            .directional_delta
            .as_mut()
            .expect("directional delta state enabled");
        debug_assert!(state.journal.depth() < NUM_CELLS);
        let direction_deltas = state.journal.push_after(board, mv, dirty, board_search_state);
        profile.add_frame_write(start);

        self.last_dirty_cells = dirty.len();
        self.last_direction_deltas = direction_deltas;
        profile
    }

    fn materialize_pending_for_color<W: QuantizedCodebookAccess>(
        &mut self,
        color: Option<Stone>,
        weights: &W,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        if self.directional_delta.is_some() {
            return self.materialize_pending_directional_delta(color, weights, profile_enabled);
        }
        let mut profile = EvalStateStepProfile::default();
        let dim = weights.dim();
        for frame_idx in 0..self.stack_len {
            if self.stack[frame_idx].materialized {
                continue;
            }
            let undo = &mut self.stack[frame_idx];
            for undo_idx in 0..undo.len {
                let cell = undo.cells[undo_idx];
                let undo_base = undo_idx * dim;

                let start = EvalStateStepProfile::start(profile_enabled);
                undo.black[undo_base..undo_base + dim].copy_from_slice(quant_cell_slice(
                    &self.cell_black,
                    cell,
                    dim,
                ));
                undo.white[undo_base..undo_base + dim].copy_from_slice(quant_cell_slice(
                    &self.cell_white,
                    cell,
                    dim,
                ));
                profile.add_backup(start);

                let start = EvalStateStepProfile::start(profile_enabled);
                add_quant_cell_to_features(
                    &self.cell_black,
                    &mut self.features_black,
                    cell,
                    dim,
                    -1,
                );
                add_quant_cell_to_features(
                    &self.cell_white,
                    &mut self.features_white,
                    cell,
                    dim,
                    -1,
                );
                profile.add_aggregate(start);

                let start = EvalStateStepProfile::start(profile_enabled);
                compute_cell_quantized_from_pattern_ids(
                    &undo.pattern_ids[undo_idx],
                    weights,
                    Stone::Black,
                    quant_cell_slice_mut(&mut self.cell_black, cell, dim),
                );
                compute_cell_quantized_from_pattern_ids(
                    &undo.pattern_ids[undo_idx],
                    weights,
                    Stone::White,
                    quant_cell_slice_mut(&mut self.cell_white, cell, dim),
                );
                profile.add_recompute(start);

                let start = EvalStateStepProfile::start(profile_enabled);
                add_quant_cell_to_features(
                    &self.cell_black,
                    &mut self.features_black,
                    cell,
                    dim,
                    1,
                );
                add_quant_cell_to_features(
                    &self.cell_white,
                    &mut self.features_white,
                    cell,
                    dim,
                    1,
                );
                profile.add_aggregate(start);
            }
            undo.materialized = true;
        }
        profile
    }

    fn materialize_pending_directional_delta<W: QuantizedCodebookAccess>(
        &mut self,
        color: Option<Stone>,
        weights: &W,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        let mut profile = EvalStateStepProfile::default();
        let Self {
            cell_black,
            cell_white,
            features_black,
            features_white,
            directional_delta,
            ..
        } = self;
        let state = directional_delta
            .as_mut()
            .expect("directional delta state enabled");
        let QuantDirectionalDeltaState {
            raw_black,
            raw_white,
            journal,
            ..
        } = state;
        match journal {
            PatternJournal::FullFast(fast) => {
                if let Some(side) = color {
                    fast.materialize_pending_for_color(
                        side,
                        weights,
                        raw_black,
                        raw_white,
                        cell_black,
                        cell_white,
                        features_black,
                        features_white,
                        &mut profile,
                        profile_enabled,
                    );
                } else {
                    fast.materialize_pending(
                        weights,
                        raw_black,
                        raw_white,
                        cell_black,
                        cell_white,
                        features_black,
                        features_white,
                        &mut profile,
                        profile_enabled,
                    );
                }
            }
            PatternJournal::Legacy(j) => {
                let mut sink = QuantizedCodebookTokenSink::new(
                    weights,
                    raw_black,
                    raw_white,
                    cell_black,
                    cell_white,
                    features_black,
                    features_white,
                    &mut profile,
                    profile_enabled,
                    false,
                );
                j.materialize_pending(&mut sink);
            }
            PatternJournal::Full { journal: j, .. } => {
                let mut sink = QuantizedCodebookTokenSink::new(
                    weights,
                    raw_black,
                    raw_white,
                    cell_black,
                    cell_white,
                    features_black,
                    features_white,
                    &mut profile,
                    profile_enabled,
                    false,
                );
                j.materialize_pending(&mut sink);
            }
        }
        profile
    }

    pub fn pop_move(&mut self, weights: &QuantizedCodebookWeights) {
        let _ = self.pop_move_profiled_with_access(weights, false);
    }

    pub fn pop_move_profiled(
        &mut self,
        weights: &QuantizedCodebookWeights,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        self.pop_move_profiled_with_access(weights, profile_enabled)
    }

    pub(crate) fn pop_move_profiled_with_access<W: QuantizedCodebookAccess>(
        &mut self,
        weights: &W,
        profile_enabled: bool,
    ) -> EvalStateStepProfile {
        let mut profile = EvalStateStepProfile {
            pop_calls: 1,
            ..EvalStateStepProfile::default()
        };
        if let Some(state) = self.directional_delta.as_ref() {
            if state.journal.depth() == 0 {
                return profile;
            }
            return self.pop_move_directional_delta(weights, profile_enabled, profile);
        }
        if self.stack_len == 0 {
            return profile;
        }
        self.stack_len -= 1;
        let undo = &self.stack[self.stack_len];
        let dim = weights.dim();
        if !undo.materialized {
            self.last_dirty_cells = 0;
            return profile;
        }
        for undo_idx in (0..undo.len).rev() {
            let cell = undo.cells[undo_idx];
            let undo_base = undo_idx * dim;
            let start = EvalStateStepProfile::start(profile_enabled);
            add_quant_cell_to_features(&self.cell_black, &mut self.features_black, cell, dim, -1);
            add_quant_cell_to_features(&self.cell_white, &mut self.features_white, cell, dim, -1);
            profile.add_aggregate(start);

            let start = EvalStateStepProfile::start(profile_enabled);
            quant_cell_slice_mut(&mut self.cell_black, cell, dim)
                .copy_from_slice(&undo.black[undo_base..undo_base + dim]);
            quant_cell_slice_mut(&mut self.cell_white, cell, dim)
                .copy_from_slice(&undo.white[undo_base..undo_base + dim]);
            profile.add_restore(start);

            let start = EvalStateStepProfile::start(profile_enabled);
            add_quant_cell_to_features(&self.cell_black, &mut self.features_black, cell, dim, 1);
            add_quant_cell_to_features(&self.cell_white, &mut self.features_white, cell, dim, 1);
            profile.add_aggregate(start);
        }
        self.last_dirty_cells = 0;
        profile
    }

    fn pop_move_directional_delta<W: QuantizedCodebookAccess>(
        &mut self,
        weights: &W,
        profile_enabled: bool,
        mut profile: EvalStateStepProfile,
    ) -> EvalStateStepProfile {
        let Self {
            cell_black,
            cell_white,
            features_black,
            features_white,
            directional_delta,
            ..
        } = self;
        let state = directional_delta
            .as_mut()
            .expect("directional delta state enabled");
        let QuantDirectionalDeltaState {
            raw_black,
            raw_white,
            journal,
            ..
        } = state;
        match journal {
            PatternJournal::FullFast(fast) => {
                let deltas = fast
                    .pop(
                        raw_black,
                        raw_white,
                        cell_black,
                        cell_white,
                        features_black,
                        features_white,
                        &mut profile,
                        profile_enabled,
                    )
                    .expect("TokenDelta stack underflow");
                debug_assert!(deltas <= MAX_DIRECTION_DELTAS);
                debug_assert!(fast.resolved_depth <= fast.depth);
                debug_assert!(fast.materialized_depth_black <= fast.resolved_depth);
                debug_assert!(fast.materialized_depth_white <= fast.resolved_depth);
            }
            PatternJournal::Legacy(j) => {
                let mut sink = QuantizedCodebookTokenSink::new(
                    weights,
                    raw_black,
                    raw_white,
                    cell_black,
                    cell_white,
                    features_black,
                    features_white,
                    &mut profile,
                    profile_enabled,
                    true,
                );
                let popped = j.pop(&mut sink).expect("TokenDelta stack underflow");
                debug_assert!(popped.deltas() <= MAX_DIRECTION_DELTAS);
                debug_assert!(j.materialized_depth() <= j.depth());
            }
            PatternJournal::Full { journal: j, .. } => {
                let mut sink = QuantizedCodebookTokenSink::new(
                    weights,
                    raw_black,
                    raw_white,
                    cell_black,
                    cell_white,
                    features_black,
                    features_white,
                    &mut profile,
                    profile_enabled,
                    true,
                );
                let popped = j.pop(&mut sink).expect("TokenDelta stack underflow");
                debug_assert!(popped.deltas() <= MAX_DIRECTION_DELTAS);
                debug_assert!(j.materialized_depth() <= j.depth());
            }
        }
        self.last_dirty_cells = 0;
        self.last_direction_deltas = 0;
        profile
    }

    /// Materialise pending updates so that [`Self::policy_move_inputs_with_access`] reads current cells.
    pub(crate) fn materialize_for_policy<W: QuantizedCodebookAccess>(
        &mut self,
        color: Stone,
        weights: &W,
    ) {
        let _ = self.materialize_pending_for_color(Some(color), weights, false);
    }

    /// The per-move policy inputs of empty `cell` (side-to-move perspective), `6·dim + 21` floats; see
    /// [`engine::policy_move::PolicyMove`]. Requires [`Self::materialize_for_policy`] since the last move.
    pub(crate) fn policy_move_inputs_with_access<W: QuantizedCodebookAccess>(
        &self,
        board: &Board,
        weights: &W,
        cell: usize,
        my_kind: u8,
        opp_kind: u8,
        out: &mut [f32],
    ) {
        let dim = weights.dim();
        debug_assert_eq!(out.len(), 6 * dim + 21);
        let dequant = 1.0 / weights.embedding_scale() as f32;
        let full_vocab = weights.is_full_vocab();
        let white = board.side_to_move == Stone::White;
        let cells = if white {
            &self.cell_white
        } else {
            &self.cell_black
        };
        out.fill(0.0);
        for d in 0..dim {
            out[d] = cells[cell * dim + d] as f32 * dequant;
        }
        out[dim] = 1.0; // empty plane (only empty cells are scored)
        let dir_base = dim + 3;
        let pair_base = dir_base + 4 * dim;
        let ids = if full_vocab {
            self.directional_delta
                .as_ref()
                .and_then(|s| s.journal.logical_full_tokens())
                .map_or_else(|| ids_for_cell(board, cell, full_vocab), |t| t[cell])
        } else {
            ids_for_cell(board, cell, full_vocab)
        };
        if dim == 32 {
            let mut row = [0i32; 32];
            let mut sum = [0f32; 32];
            let mut sq = [0f32; 32];
            for (k, id) in ids.into_iter().enumerate() {
                let id = if white { swap_id(id, full_vocab) } else { id };
                row.fill(0);
                weights.add_embedding_to(id, &mut row);
                for d in 0..32 {
                    let e = row[d] as f32 * dequant;
                    out[dir_base + k * 32 + d] = e.max(0.0);
                    sum[d] += e;
                    sq[d] += e * e;
                }
            }
            for d in 0..32 {
                out[pair_base + d] = 0.5 * (sum[d] * sum[d] - sq[d]);
            }
        } else {
            let mut row = vec![0i32; dim];
            let mut sum = vec![0f32; dim];
            let mut sq = vec![0f32; dim];
            for (k, id) in ids.into_iter().enumerate() {
                let id = if white { swap_id(id, full_vocab) } else { id };
                row.fill(0);
                weights.add_embedding_to(id, &mut row);
                for d in 0..dim {
                    let e = row[d] as f32 * dequant;
                    out[dir_base + k * dim + d] = e.max(0.0);
                    sum[d] += e;
                    sq[d] += e * e;
                }
            }
            for d in 0..dim {
                out[pair_base + d] = 0.5 * (sum[d] * sum[d] - sq[d]);
            }
        }
        let thr = pair_base + dim;
        out[thr + my_kind as usize] = 1.0;
        out[thr + 9 + opp_kind as usize] = 1.0;
    }

    /// Score a quiet empty cell directly with zero heap allocations on `dim == 32` codebooks.
    pub(crate) fn score_policy_quiet_with_access<W: QuantizedCodebookAccess>(
        &self,
        board: &Board,
        weights: &W,
        cell: usize,
        model: &engine::policy_move::PolicyMove,
        input_buf: &mut Vec<f32>,
        hidden_buf: &mut Vec<f32>,
    ) -> f32 {
        if weights.dim() == 32 && model.is_quiet_dim32_width16() {
            let dequant = 1.0 / weights.embedding_scale() as f32;
            let full_vocab = weights.is_full_vocab();
            let white = board.side_to_move == Stone::White;
            let cells = if white {
                &self.cell_white
            } else {
                &self.cell_black
            };
            let ids = if full_vocab {
                self.directional_delta
                    .as_ref()
                    .and_then(|s| s.journal.logical_full_tokens())
                    .map_or_else(|| ids_for_cell(board, cell, full_vocab), |t| t[cell])
            } else {
                ids_for_cell(board, cell, full_vocab)
            };
            let swapped_ids: [u32; 4] = if white {
                [
                    swap_id(ids[0], full_vocab),
                    swap_id(ids[1], full_vocab),
                    swap_id(ids[2], full_vocab),
                    swap_id(ids[3], full_vocab),
                ]
            } else {
                ids
            };
            for &id in &swapped_ids {
                weights.prefetch_embedding(id);
            }
            let cell_slice = &cells[cell * 32..cell * 32 + 32];
            let mut a_c = [0f32; 32];
            let mut dir_relu = [[0f32; 32]; 4];
            let mut pair = [0f32; 32];
            let mut row = [0i32; 32];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                use std::arch::x86_64::*;
                // SAFETY: all local/cell slices have length 32 and target_feature="avx2".
                unsafe {
                    let v_dequant = _mm256_set1_ps(dequant);
                    let v_zero = _mm256_setzero_ps();
                    for chunk in 0..4 {
                        let off = chunk * 8;
                        let ci = _mm256_loadu_si256(cell_slice.as_ptr().add(off) as *const __m256i);
                        let cf = _mm256_mul_ps(_mm256_cvtepi32_ps(ci), v_dequant);
                        _mm256_storeu_ps(a_c.as_mut_ptr().add(off), cf);
                    }
                    let mut sum0 = v_zero;
                    let mut sum1 = v_zero;
                    let mut sum2 = v_zero;
                    let mut sum3 = v_zero;
                    let mut sq0 = v_zero;
                    let mut sq1 = v_zero;
                    let mut sq2 = v_zero;
                    let mut sq3 = v_zero;
                    for (k, &id) in swapped_ids.iter().enumerate() {
                        row.fill(0);
                        weights.add_embedding_to(id, &mut row);
                        let r0 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(row.as_ptr() as *const __m256i)),
                            v_dequant,
                        );
                        let r1 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(row.as_ptr().add(8) as *const __m256i)),
                            v_dequant,
                        );
                        let r2 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(row.as_ptr().add(16) as *const __m256i)),
                            v_dequant,
                        );
                        let r3 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(row.as_ptr().add(24) as *const __m256i)),
                            v_dequant,
                        );
                        _mm256_storeu_ps(dir_relu[k].as_mut_ptr(), _mm256_max_ps(r0, v_zero));
                        _mm256_storeu_ps(dir_relu[k].as_mut_ptr().add(8), _mm256_max_ps(r1, v_zero));
                        _mm256_storeu_ps(dir_relu[k].as_mut_ptr().add(16), _mm256_max_ps(r2, v_zero));
                        _mm256_storeu_ps(dir_relu[k].as_mut_ptr().add(24), _mm256_max_ps(r3, v_zero));
                        sum0 = _mm256_add_ps(sum0, r0);
                        sum1 = _mm256_add_ps(sum1, r1);
                        sum2 = _mm256_add_ps(sum2, r2);
                        sum3 = _mm256_add_ps(sum3, r3);
                        sq0 = _mm256_add_ps(sq0, _mm256_mul_ps(r0, r0));
                        sq1 = _mm256_add_ps(sq1, _mm256_mul_ps(r1, r1));
                        sq2 = _mm256_add_ps(sq2, _mm256_mul_ps(r2, r2));
                        sq3 = _mm256_add_ps(sq3, _mm256_mul_ps(r3, r3));
                    }
                    let v_half = _mm256_set1_ps(0.5);
                    _mm256_storeu_ps(
                        pair.as_mut_ptr(),
                        _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_mul_ps(sum0, sum0), sq0)),
                    );
                    _mm256_storeu_ps(
                        pair.as_mut_ptr().add(8),
                        _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_mul_ps(sum1, sum1), sq1)),
                    );
                    _mm256_storeu_ps(
                        pair.as_mut_ptr().add(16),
                        _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_mul_ps(sum2, sum2), sq2)),
                    );
                    _mm256_storeu_ps(
                        pair.as_mut_ptr().add(24),
                        _mm256_mul_ps(v_half, _mm256_sub_ps(_mm256_mul_ps(sum3, sum3), sq3)),
                    );
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                for d in 0..32 {
                    a_c[d] = cell_slice[d] as f32 * dequant;
                }
                let mut sum = [0f32; 32];
                let mut sq = [0f32; 32];
                for (k, &id) in swapped_ids.iter().enumerate() {
                    row.fill(0);
                    weights.add_embedding_to(id, &mut row);
                    for d in 0..32 {
                        let e = row[d] as f32 * dequant;
                        dir_relu[k][d] = e.max(0.0);
                        sum[d] += e;
                        sq[d] += e * e;
                    }
                }
                for d in 0..32 {
                    pair[d] = 0.5 * (sum[d] * sum[d] - sq[d]);
                }
            }
            return model.score_quiet_dim32(&a_c, &dir_relu, &pair);
        }
        self.policy_move_inputs_with_access(board, weights, cell, 0, 0, input_buf);
        model.score(input_buf, hidden_buf)
    }

    pub fn value(&mut self, board: &Board, weights: &QuantizedCodebookWeights) -> f32 {
        self.value_profiled_with_access(board, weights, false).0
    }

    pub fn value_profiled(
        &mut self,
        board: &Board,
        weights: &QuantizedCodebookWeights,
        profile_enabled: bool,
    ) -> (f32, EvalStateStepProfile) {
        self.value_profiled_with_access(board, weights, profile_enabled)
    }

    pub(crate) fn value_profiled_with_access<W: QuantizedCodebookAccess>(
        &mut self,
        board: &Board,
        weights: &W,
        profile_enabled: bool,
    ) -> (f32, EvalStateStepProfile) {
        if let Some(state) = self.directional_delta.as_ref() {
            if let PatternJournal::FullFast(fast) = &state.journal {
                if fast.depth > 0 {
                    match board.side_to_move {
                        Stone::Black if fast.materialized_depth_black + 1 == fast.depth => {
                            let mut profile = EvalStateStepProfile::default();
                            let value = fast.eval_1ply_readonly_side::<W, false>(
                                weights,
                                &state.raw_black,
                                &self.cell_black,
                                &self.features_black,
                                &mut profile,
                                profile_enabled,
                            );
                            return (value, profile);
                        }
                        Stone::White if fast.materialized_depth_white + 1 == fast.depth => {
                            let mut profile = EvalStateStepProfile::default();
                            let value = fast.eval_1ply_readonly_side::<W, true>(
                                weights,
                                &state.raw_white,
                                &self.cell_white,
                                &self.features_white,
                                &mut profile,
                                profile_enabled,
                            );
                            return (value, profile);
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut profile =
            self.materialize_pending_for_color(Some(board.side_to_move), weights, profile_enabled);
        let features = match board.side_to_move {
            Stone::Black => &self.features_black,
            Stone::White => &self.features_white,
        };
        let start = EvalStateStepProfile::start(profile_enabled);
        let value = quant_value_from_features(features, weights);
        profile.add_forward(start);
        (value, profile)
    }

    /// Materialize the quantized 9x16 cache and return its D4-invariant
    /// corner/edge/center orbit sums from an explicit color perspective.
    ///
    /// This deliberately does not consult side-to-move: the White root
    /// ordering model scores the position after a candidate White move, when
    /// the child itself is Black-to-move.
    #[allow(dead_code)]
    pub(crate) fn explicit_orbit48(
        &mut self,
        weights: &QuantizedCodebookWeights,
        perspective: Stone,
    ) -> Result<[i64; 48], String> {
        self.explicit_orbit48_with_access(weights, perspective)
    }

    pub(crate) fn explicit_orbit48_with_access<W: QuantizedCodebookAccess>(
        &mut self,
        weights: &W,
        perspective: Stone,
    ) -> Result<[i64; 48], String> {
        if weights.dim() != 16 {
            return Err(format!(
                "white root ordering requires codebook dim 16, got {}",
                weights.dim()
            ));
        }
        if weights.embedding_scale() != QUANT_EMBED_SCALE || weights.embedding_scale() != 32 {
            return Err(format!(
                "white root ordering requires embedding scale 32, got {}",
                weights.embedding_scale()
            ));
        }
        let expected_features = REGIONS * 16;
        if self.features_black.len() != expected_features
            || self.features_white.len() != expected_features
            || self.cell_black.len() != NUM_CELLS * 16
            || self.cell_white.len() != NUM_CELLS * 16
            || weights.feature_len() != expected_features
            || weights.pattern_count() != PATTERN_NUM_IDS
        {
            return Err("white root ordering codebook shape mismatch".to_string());
        }

        let _ = self.materialize_pending_for_color(Some(perspective), weights, false);
        let features = match perspective {
            Stone::Black => &self.features_black,
            Stone::White => &self.features_white,
        };
        let mut result = [0i64; 48];
        const CORNERS: [usize; 4] = [0, 2, 6, 8];
        const EDGES: [usize; 4] = [1, 3, 5, 7];
        for dim in 0..16 {
            let mut corner = 0i64;
            for region in CORNERS {
                corner = corner
                    .checked_add(i64::from(features[region * 16 + dim]))
                    .ok_or_else(|| format!("corner orbit overflow at dimension {dim}"))?;
            }
            let mut edge = 0i64;
            for region in EDGES {
                edge = edge
                    .checked_add(i64::from(features[region * 16 + dim]))
                    .ok_or_else(|| format!("edge orbit overflow at dimension {dim}"))?;
            }
            result[dim] = corner;
            result[16 + dim] = edge;
            result[32 + dim] = i64::from(features[4 * 16 + dim]);
        }
        Ok(result)
    }

    pub fn last_dirty_cells(&self) -> usize {
        self.last_dirty_cells
    }

    pub fn last_direction_deltas(&self) -> usize {
        self.last_direction_deltas
    }
}

pub fn evaluate_full_quantized(board: &Board, weights: &QuantizedCodebookWeights) -> f32 {
    let mut inc = IncrementalQuantizedCodebookEval::new(weights);
    inc.refresh(board, weights);
    inc.value(board, weights)
}

/// CB-AL1-only full-refresh audit entry point for the deployed factored
/// access path. It is deliberately unavailable to ordinary product builds.
#[cfg(feature = "cb-al1-audit")]
#[doc(hidden)]
pub fn evaluate_full_factored_quantized_for_audit(
    board: &Board,
    weights: &FactoredQuantizedCodebookWeights,
) -> f32 {
    let mut inc = IncrementalQuantizedCodebookEval::new_with_access(weights, false);
    inc.refresh_with_access(board, weights);
    inc.value_profiled_with_access(board, weights, false).0
}

#[inline]
pub(crate) fn dirty_cells_cached(mv: Move) -> &'static [usize] {
    static CELLS: OnceLock<Vec<Vec<usize>>> = OnceLock::new();
    &CELLS.get_or_init(|| (0..NUM_CELLS).map(dirty_cells_for_move).collect())[mv]
}

pub fn dirty_cells_for_move(mv: Move) -> Vec<usize> {
    const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
    let row = (mv / BOARD_SIZE) as i32;
    let col = (mv % BOARD_SIZE) as i32;
    let mut seen = [false; NUM_CELLS];
    let mut cells = Vec::with_capacity(MAX_DIRTY_CELLS);
    for &(dr, dc) in &DIRS {
        for offset in -5i32..=5 {
            let r = row + dr * offset;
            let c = col + dc * offset;
            if !in_bounds(r, c) {
                continue;
            }
            let cell = r as usize * BOARD_SIZE + c as usize;
            if !seen[cell] {
                seen[cell] = true;
                cells.push(cell);
            }
        }
    }
    cells
}

#[inline]
fn in_bounds(row: i32, col: i32) -> bool {
    row >= 0 && row < BOARD_SIZE as i32 && col >= 0 && col < BOARD_SIZE as i32
}

fn compute_cell(
    board: &Board,
    weights: &CodebookWeights,
    cell: usize,
    perspective: Stone,
    out: &mut [f32],
) {
    let full_vocab = weights.is_full_vocab();
    out.fill(0.0);
    let swap = perspective == Stone::White;
    for pid in ids_for_cell(board, cell, full_vocab) {
        let pid = if swap { swap_id(pid, full_vocab) } else { pid };
        let emb_base = pid as usize * weights.dim;
        for d in 0..weights.dim {
            out[d] += weights.embeddings[emb_base + d];
        }
    }
    for x in out {
        *x = x.max(0.0);
    }
}

/// The four directional pattern ids of `cell` in the weights' id space.
/// Legacy ids are the board's incrementally maintained `u16` ids widened
/// (arithmetic identical); full-vocabulary ids are computed from the
/// bitboards on demand.
#[inline]
fn ids_for_cell(board: &Board, cell: usize, full_vocab: bool) -> [u32; 4] {
    if full_vocab {
        full_ids_for_cell(&board.black, &board.white, cell)
    } else {
        board.line_pattern_ids[cell].map(u32::from)
    }
}

/// Color-swapped (mine <-> opponent) id in the weights' id space.
#[inline(always)]
fn swap_id(id: u32, full_vocab: bool) -> u32 {
    if full_vocab {
        full_swap_id(id)
    } else {
        debug_assert!(id <= u32::from(u16::MAX));
        u32::from(swap_mapped_id(id as u16))
    }
}

fn compute_cell_quantized_from_pattern_ids<W: QuantizedCodebookAccess>(
    pattern_ids: &[u32; 4],
    weights: &W,
    perspective: Stone,
    out: &mut [i32],
) {
    compute_cell_quantized_raw_from_pattern_ids(pattern_ids, weights, perspective, out);
    for x in out {
        *x = (*x).max(0);
    }
}

fn compute_cell_quantized_raw_from_pattern_ids<W: QuantizedCodebookAccess>(
    pattern_ids: &[u32; 4],
    weights: &W,
    perspective: Stone,
    out: &mut [i32],
) {
    let full_vocab = weights.is_full_vocab();
    out.fill(0);
    let swap = perspective == Stone::White;
    for &pid in pattern_ids {
        let pid = if swap { swap_id(pid, full_vocab) } else { pid };
        weights.add_embedding_to(pid, out);
    }
}

#[inline]
fn apply_quantized_token_delta_to_raw<W: QuantizedCodebookAccess>(
    old_pattern_id: u32,
    new_pattern_id: u32,
    weights: &W,
    full_vocab: bool,
    perspective: Stone,
    raw: &mut [i32],
) {
    let (old_pattern_id, new_pattern_id) = if perspective == Stone::White {
        (
            swap_id(old_pattern_id, full_vocab),
            swap_id(new_pattern_id, full_vocab),
        )
    } else {
        (old_pattern_id, new_pattern_id)
    };
    weights.add_embedding_delta_to(old_pattern_id, new_pattern_id, raw);
}

#[inline(always)]
fn add_quantized_cell_delta_readonly_dim32(
    raw_cell: &[i32; 32],
    old_activated_cell: &[i32],
    features: &mut [i32; REGIONS * 32],
    cell: usize,
) {
    let feature_base = region_of_cell(cell) * 32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        debug_assert!(old_activated_cell.len() >= 32 && feature_base + 32 <= features.len());
        // SAFETY: lengths checked and compiled with target_feature = "avx2".
        unsafe {
            add_quantized_cell_delta_readonly_dim32_avx2(
                raw_cell.as_ptr(),
                old_activated_cell.as_ptr(),
                features.as_mut_ptr().add(feature_base),
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    for d in 0..32 {
        features[feature_base + d] += raw_cell[d].max(0) - old_activated_cell[d];
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn add_quantized_cell_delta_readonly_dim32_avx2(
    raw_cell: *const i32,
    old_activated_cell: *const i32,
    features: *mut i32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        for chunk in 0..4 {
            let off = chunk * 8;
            let raw = _mm256_loadu_si256(raw_cell.add(off) as *const __m256i);
            let new_val = _mm256_max_epi32(raw, zero);
            let old_val = _mm256_loadu_si256(old_activated_cell.add(off) as *const __m256i);
            let diff = _mm256_sub_epi32(new_val, old_val);
            let feat = _mm256_loadu_si256(features.add(off) as *const __m256i);
            _mm256_storeu_si256(features.add(off) as *mut __m256i, _mm256_add_epi32(feat, diff));
        }
    }
}

#[inline(always)]
fn refresh_quantized_cell_activation_dim32(
    raw_cell: &[i32],
    activated_cell: &mut [i32],
    features: &mut [i32],
    cell: usize,
) {
    let region = region_of_cell(cell);
    let feature_base = region * 32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        assert!(raw_cell.len() >= 32 && activated_cell.len() >= 32 && feature_base + 32 <= features.len());
        // SAFETY: lengths verified above and compiled with target_feature = "avx2".
        unsafe {
            refresh_quantized_cell_activation_dim32_avx2(
                raw_cell.as_ptr(),
                activated_cell.as_mut_ptr(),
                features.as_mut_ptr().add(feature_base),
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    for d in 0..32 {
        let new_value = raw_cell[d].max(0);
        let old_value = activated_cell[d];
        activated_cell[d] = new_value;
        features[feature_base + d] += new_value - old_value;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn refresh_quantized_cell_activation_dim32_avx2(
    raw_cell: *const i32,
    activated_cell: *mut i32,
    features: *mut i32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        for chunk in 0..4 {
            let off = chunk * 8;
            let raw = _mm256_loadu_si256(raw_cell.add(off) as *const __m256i);
            let new_val = _mm256_max_epi32(raw, zero);
            let old_val = _mm256_loadu_si256(activated_cell.add(off) as *const __m256i);
            _mm256_storeu_si256(activated_cell.add(off) as *mut __m256i, new_val);
            let diff = _mm256_sub_epi32(new_val, old_val);
            let feat = _mm256_loadu_si256(features.add(off) as *const __m256i);
            _mm256_storeu_si256(features.add(off) as *mut __m256i, _mm256_add_epi32(feat, diff));
        }
    }
}

#[inline(always)]
fn restore_quantized_cell_dim32(
    old_raw: &[i32; 32],
    raw_cell: &mut [i32],
    activated_cell: &mut [i32],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        assert!(raw_cell.len() >= 32 && activated_cell.len() >= 32);
        // SAFETY: lengths verified above and compiled with target_feature = "avx2".
        unsafe {
            restore_quantized_cell_dim32_avx2(
                old_raw.as_ptr(),
                raw_cell.as_mut_ptr(),
                activated_cell.as_mut_ptr(),
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    for d in 0..32 {
        let r = old_raw[d];
        raw_cell[d] = r;
        activated_cell[d] = r.max(0);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn restore_quantized_cell_dim32_avx2(
    old_raw: *const i32,
    raw_cell: *mut i32,
    activated_cell: *mut i32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        for chunk in 0..4 {
            let off = chunk * 8;
            let r = _mm256_loadu_si256(old_raw.add(off) as *const __m256i);
            _mm256_storeu_si256(raw_cell.add(off) as *mut __m256i, r);
            _mm256_storeu_si256(
                activated_cell.add(off) as *mut __m256i,
                _mm256_max_epi32(r, zero),
            );
        }
    }
}

fn refresh_quantized_cell_activation(
    raw_cells: &[i32],
    activated_cells: &mut [i32],
    features: &mut [i32],
    cell: usize,
    dim: usize,
) {
    let region = region_of_cell(cell);
    let cell_base = cell * dim;
    let feature_base = region * dim;
    for d in 0..dim {
        let new_value = raw_cells[cell_base + d].max(0);
        let old_value = activated_cells[cell_base + d];
        activated_cells[cell_base + d] = new_value;
        features[feature_base + d] += new_value - old_value;
    }
}

fn add_cell_to_features(cells: &[f32], features: &mut [f32], cell: usize, dim: usize, scale: f32) {
    let region = region_of_cell(cell);
    let denom = region_cell_count(region) as f32;
    let cell_base = cell * dim;
    let feature_base = region * dim;
    for d in 0..dim {
        features[feature_base + d] += scale * cells[cell_base + d] / denom;
    }
}

fn add_quant_cell_to_features(
    cells: &[i32],
    features: &mut [i32],
    cell: usize,
    dim: usize,
    sign: i32,
) {
    let region = region_of_cell(cell);
    let cell_base = cell * dim;
    let feature_base = region * dim;
    for d in 0..dim {
        features[feature_base + d] += sign * cells[cell_base + d];
    }
}

fn value_from_features(features: &[f32], weights: &CodebookWeights) -> f32 {
    if weights.is_full_vocab() {
        cb2vec::score_f32(features, &FloatHeadView(weights))
    } else {
        cb2vec::score_f32(features, weights)
    }
    .expect("FIGRID floating codebook shape is validated")
}

fn quant_value_from_features<W: QuantizedCodebookAccess>(features: &[i32], weights: &W) -> f32 {
    weights.score_uniform(features, region_cell_count(0))
}

/// A cheap content fingerprint of quantized weights: their shape, embedding rows spread over the table and one
/// evaluation of the head. The search uses it to notice that it has been handed a different model.
pub(crate) fn quantized_weights_fingerprint<W: QuantizedCodebookAccess>(weights: &W) -> u64 {
    const ROWS: usize = 64;
    fn mix(hash: u64, value: u64) -> u64 {
        (hash ^ value).wrapping_mul(0x0000_0100_0000_01B3)
    }
    weights.validate_access();
    let dim = weights.dim();
    let count = weights.pattern_count();
    let features = weights.feature_len();
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for value in [dim, count, features] {
        hash = mix(hash, value as u64);
    }
    hash = mix(hash, weights.embedding_scale() as u64);
    let mut row = vec![0i32; dim];
    for k in 0..ROWS.min(count) {
        let id = (k * count / ROWS.min(count)).min(count - 1);
        row.fill(0);
        weights.add_embedding_to(id as u32, &mut row);
        for &value in &row {
            hash = mix(hash, value as u32 as u64);
        }
    }
    let probe: Vec<i32> = (0..features)
        .map(|i| ((i * 37 + 11) % 97) as i32 - 48)
        .collect();
    mix(
        hash,
        u64::from(quant_value_from_features(&probe, weights).to_bits()),
    )
}

#[inline]
fn cell_slice(cells: &[f32], cell: usize, dim: usize) -> &[f32] {
    let start = cell * dim;
    &cells[start..start + dim]
}

#[inline]
fn cell_slice_mut(cells: &mut [f32], cell: usize, dim: usize) -> &mut [f32] {
    let start = cell * dim;
    &mut cells[start..start + dim]
}

#[inline]
fn quant_cell_slice(cells: &[i32], cell: usize, dim: usize) -> &[i32] {
    let start = cell * dim;
    &cells[start..start + dim]
}

#[inline]
fn quant_cell_slice_mut(cells: &mut [i32], cell: usize, dim: usize) -> &mut [i32] {
    let start = cell * dim;
    &mut cells[start..start + dim]
}

fn region_of_cell(cell: usize) -> usize {
    let row = cell / BOARD_SIZE;
    let col = cell % BOARD_SIZE;
    // 3x3 regions, symmetric under D4: 5/5/5 on 15x15 (identical to `row / 5`), 7/6/7 on 20x20.
    let rr = (row * 3 + 1) / BOARD_SIZE;
    let cc = (col * 3 + 1) / BOARD_SIZE;
    rr * 3 + cc
}

fn region_cell_count(_region: usize) -> usize {
    // Uniform pooling denominator: 25 on 15x15 (every region), 44 on 20x20.
    NUM_CELLS / REGIONS
}

fn dequantize_vec_i16(values: &[i16], scale: i32) -> Vec<f32> {
    let denom = scale as f32;
    values.iter().map(|&x| x as f32 / denom).collect()
}

#[cfg(test)]
mod tests {
    use super::engine;
    use super::*;

    const FULL_VOCAB_MOVES: [Move; 20] = [
        112, 113, 97, 98, 127, 128, 111, 114, 96, 99, 126, 129, 82, 83, 84, 85, 100, 101, 115, 116,
    ];

    #[test]
    fn ngcb1_roundtrip_is_bit_exact_and_auto_detected() {
        let weights = CodebookWeights::deterministic(4, 2);
        let bytes = weights.to_ngcb1_bytes();
        assert_eq!(&bytes[..8], CodebookWeights::NGCB1_MAGIC);
        assert_eq!(
            bytes.len(),
            24 + (PATTERN_NUM_IDS * 4 + REGIONS * 4 + REGIONS * 4 * 2) * 4
        );
        let back = CodebookWeights::from_bytes_auto(&bytes).unwrap();
        assert_eq!(back.dim, weights.dim);
        assert_eq!(back.fm_rank, weights.fm_rank);
        assert_eq!(back.bias.to_bits(), weights.bias.to_bits());
        for (a, b) in [
            (&back.embeddings, &weights.embeddings),
            (&back.head, &weights.head),
            (&back.factors, &weights.factors),
        ] {
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        assert!(!back.is_full_vocab());
        assert!(CodebookWeights::from_ngcb1_bytes(&bytes[..bytes.len() - 4]).is_err());
        let mut bad_ids = bytes.clone();
        bad_ids[16..20].copy_from_slice(&7u32.to_le_bytes());
        assert!(CodebookWeights::from_ngcb1_bytes(&bad_ids).is_err());
        // Non-magic input takes the JSON path.
        assert!(CodebookWeights::from_bytes_auto(b"{}").is_err());
    }

    #[test]
    fn deterministic_with_legacy_num_ids_matches_deterministic() {
        let a = CodebookWeights::deterministic(3, 2);
        let b = CodebookWeights::deterministic_with_num_ids(3, 2, PATTERN_NUM_IDS);
        assert_eq!(a.embeddings, b.embeddings);
        assert_eq!(a.head, b.head);
        assert_eq!(a.factors, b.factors);
        assert_eq!(a.bias.to_bits(), b.bias.to_bits());
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "full-vocabulary table build is slow in debug; runs under --release"
    )]
    fn full_vocab_swap_involution_and_size() {
        for id in (0..FULL_PATTERN_NUM_IDS as u32).step_by(97) {
            let s = full_swap_id(id);
            assert!((s as usize) < FULL_PATTERN_NUM_IDS);
            assert_eq!(full_swap_id(s), id, "swap not an involution at id {id}");
        }
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "full-vocabulary table build is slow in debug; runs under --release"
    )]
    fn full_vocab_quantized_incremental_matches_refresh_on_both_paths() {
        let weights = CodebookWeights::deterministic_with_num_ids(8, 4, FULL_PATTERN_NUM_IDS);
        assert!(weights.is_full_vocab());
        let quantized = weights.quantize_i16_s32_s64();
        assert!(quantized.is_full_vocab());
        let mut board = Board::new();
        let mut delta = IncrementalQuantizedCodebookEval::new(&quantized);
        let mut legacy =
            IncrementalQuantizedCodebookEval::new_with_directional_delta(&quantized, false);
        assert!(delta.directional_delta_enabled());
        delta.refresh(&board, &quantized);
        legacy.refresh(&board, &quantized);
        let check = |board: &Board,
                     delta: &mut IncrementalQuantizedCodebookEval,
                     legacy: &mut IncrementalQuantizedCodebookEval| {
            let full = evaluate_full_quantized(board, &quantized);
            let d = delta.value(board, &quantized);
            let l = legacy.value(board, &quantized);
            assert_eq!(d.to_bits(), full.to_bits());
            assert_eq!(l.to_bits(), full.to_bits());
            let state = delta.directional_delta.as_ref().unwrap();
            for cell in 0..NUM_CELLS {
                assert_eq!(
                    state.logical_full_pattern_ids()[cell],
                    full_ids_for_cell(&board.black, &board.white, cell)
                );
            }
        };
        check(&board, &mut delta, &mut legacy);
        for &mv in &FULL_VOCAB_MOVES {
            board.make_move(mv);
            delta.push_move(&board, mv, &quantized);
            legacy.push_move(&board, mv, &quantized);
            check(&board, &mut delta, &mut legacy);
        }
        for _ in 0..FULL_VOCAB_MOVES.len() {
            board.undo_move();
            delta.pop_move(&quantized);
            legacy.pop_move(&quantized);
            check(&board, &mut delta, &mut legacy);
        }
        // The legacy geometry of the same seed is a different model.
        let legacy_weights = CodebookWeights::deterministic_with_num_ids(8, 4, PATTERN_NUM_IDS)
            .quantize_i16_s32_s64();
        assert!(!legacy_weights.is_full_vocab());
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "full-vocabulary table build is slow in debug; runs under --release"
    )]
    fn full_vocab_float_incremental_and_loaders() {
        let weights = CodebookWeights::deterministic_with_num_ids(2, 1, FULL_PATTERN_NUM_IDS);
        let mut board = Board::new();
        let mut inc = IncrementalCodebookEval::new(&weights);
        inc.refresh(&board, &weights);
        for &mv in &FULL_VOCAB_MOVES[..8] {
            board.make_move(mv);
            inc.push_move(&board, mv, &weights);
            assert_close(inc.value(&board, &weights), evaluate_full(&board, &weights));
        }

        let from_bin = CodebookWeights::from_bytes_auto(&weights.to_ngcb1_bytes()).unwrap();
        assert!(from_bin.is_full_vocab());
        assert_eq!(from_bin.embeddings, weights.embeddings);

        let root = serde_json::json!({
            "format": "noru-pattern4-codebook-eval-v1",
            "model": "codebook-region-fm",
            "embedding_dim": weights.dim,
            "fm_rank": weights.fm_rank,
            "regions": REGIONS,
            "weights": {
                "embeddings": weights.embeddings,
                "head": weights.head,
                "factors": weights.factors,
                "bias": weights.bias,
            }
        });
        let from_json = CodebookWeights::from_json_value(&root).unwrap();
        assert!(from_json.is_full_vocab());
        assert_eq!(from_json.embeddings, weights.embeddings);
        assert_eq!(from_json.head, weights.head);
        assert_eq!(from_json.factors, weights.factors);
    }
    use engine::board::GameResult;
    use engine::factored_codebook::PackedCodebookArtifact;
    use std::path::Path;

    const TOL: f32 = 1e-4;

    #[test]
    fn codebook_incremental_matches_full_refresh_smoke() {
        let weights = CodebookWeights::deterministic(16, 8);
        let moves = [
            112, 113, 97, 98, 127, 128, 111, 114, 96, 99, 126, 129, 82, 83, 84, 85, 100, 101, 115,
            116,
        ];
        let mut board = Board::new();
        let mut inc = IncrementalCodebookEval::new(&weights);
        inc.refresh(&board, &weights);

        assert_close(inc.value(&board, &weights), evaluate_full(&board, &weights));

        for &mv in &moves {
            if !board.is_empty(mv) {
                continue;
            }
            board.make_move(mv);
            inc.push_move(&board, mv, &weights);
            assert_close(inc.value(&board, &weights), evaluate_full(&board, &weights));
        }

        for _ in 0..moves.len() {
            board.undo_move();
            inc.pop_move(&weights);
            assert_close(inc.value(&board, &weights), evaluate_full(&board, &weights));
        }
    }

    #[test]
    fn quantized_codebook_matches_fake_dequantized_smoke() {
        let weights = CodebookWeights::deterministic(16, 8);
        let quantized = weights.quantize_i16_s32_s64();
        let dequantized = quantized.dequantized();
        let moves = [
            112, 113, 97, 98, 127, 128, 111, 114, 96, 99, 126, 129, 82, 83, 84, 85, 100, 101, 115,
            116,
        ];
        let mut board = Board::new();
        let mut inc = IncrementalQuantizedCodebookEval::new(&quantized);
        inc.refresh(&board, &quantized);

        assert_close(
            inc.value(&board, &quantized),
            evaluate_full_quantized(&board, &quantized),
        );
        assert_close(
            inc.value(&board, &quantized),
            evaluate_full(&board, &dequantized),
        );

        for &mv in &moves {
            if !board.is_empty(mv) {
                continue;
            }
            board.make_move(mv);
            inc.push_move(&board, mv, &quantized);
            assert_close(
                inc.value(&board, &quantized),
                evaluate_full_quantized(&board, &quantized),
            );
            assert_close(
                inc.value(&board, &quantized),
                evaluate_full(&board, &dequantized),
            );
        }

        for _ in 0..moves.len() {
            board.undo_move();
            inc.pop_move(&quantized);
            assert_close(
                inc.value(&board, &quantized),
                evaluate_full_quantized(&board, &quantized),
            );
            assert_close(
                inc.value(&board, &quantized),
                evaluate_full(&board, &dequantized),
            );
        }
    }

    #[test]
    fn factored_quantized_incremental_is_bit_exact_to_reconstructed_flat() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/gomoku_codebook_v1_swapclosed_factored.cbf");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
        let factored = PackedCodebookArtifact::parse(&bytes)
            .expect("valid CB-F1 artifact")
            .into_factored_quantized()
            .expect("factored payload");
        let flat = factored.reconstruct_flat();

        for &(old, new) in &[(0u16, 1u16), (1, 2), (585, 586), (4096, 4265)] {
            for component in 0..factored.dim() {
                assert_eq!(
                    cb2vec::QuantizedCodebookAccess::embedding_delta(
                        &factored, old, new, component
                    ),
                    cb2vec::QuantizedCodebookAccess::embedding_delta(&flat, old, new, component),
                    "embedding delta {old}->{new}, component {component}"
                );
            }
        }

        let moves = [
            112, 113, 97, 98, 127, 128, 111, 114, 96, 99, 126, 129, 82, 83, 84, 85, 100, 101, 115,
            116,
        ];
        let mut board = Board::new();
        let mut factored_inc = IncrementalQuantizedCodebookEval::new_with_access(&factored, true);
        let mut flat_inc = IncrementalQuantizedCodebookEval::new_with_access(&flat, true);
        factored_inc.refresh_with_access(&board, &factored);
        flat_inc.refresh_with_access(&board, &flat);
        assert_factored_matches_flat(&board, &mut factored_inc, &factored, &mut flat_inc, &flat);

        for &mv in &moves {
            board.make_move(mv);
            factored_inc.push_move_profiled_with_access(&board, mv, &factored, false);
            flat_inc.push_move_profiled_with_access(&board, mv, &flat, false);
            assert_factored_matches_flat(
                &board,
                &mut factored_inc,
                &factored,
                &mut flat_inc,
                &flat,
            );
        }
        for _ in 0..moves.len() {
            board.undo_move();
            factored_inc.pop_move_profiled_with_access(&factored, false);
            flat_inc.pop_move_profiled_with_access(&flat, false);
            assert_factored_matches_flat(
                &board,
                &mut factored_inc,
                &factored,
                &mut flat_inc,
                &flat,
            );
        }
    }

    #[test]
    #[ignore = "CB-F1 benchmark: run in release mode with x86-64-v3"]
    fn cb_f1_reusable_full_refresh_microbenchmark() {
        fn timed_refresh<W: QuantizedCodebookAccess>(
            roots: &[Board],
            weights: &W,
            eval: &mut IncrementalQuantizedCodebookEval,
            repeats: usize,
        ) -> (u128, i64) {
            let start = std::time::Instant::now();
            let mut checksum = 0i64;
            for _ in 0..repeats {
                for board in roots {
                    eval.refresh_with_access(board, weights);
                    std::hint::black_box(&eval.cell_black);
                    std::hint::black_box(&eval.cell_white);
                    std::hint::black_box(&eval.features_black);
                    std::hint::black_box(&eval.features_white);
                    let cell_last = eval.cell_black.len() - 1;
                    let feature_last = eval.features_black.len() - 1;
                    for value in [
                        eval.cell_black[0],
                        eval.cell_black[cell_last / 2],
                        eval.cell_black[cell_last],
                        eval.cell_white[17],
                        eval.cell_white[cell_last / 2],
                        eval.features_black[0],
                        eval.features_black[feature_last],
                        eval.features_white[feature_last / 2],
                    ] {
                        checksum = checksum
                            .wrapping_mul(0x517c_c1b7_2722_0a95)
                            .wrapping_add(i64::from(value))
                            .wrapping_add(1);
                    }
                }
            }
            (start.elapsed().as_nanos(), std::hint::black_box(checksum))
        }

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let artifact_path = manifest_dir.join("models/gomoku_codebook_v1_swapclosed_factored.cbf");
        let artifact_bytes = std::fs::read(&artifact_path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", artifact_path.display()));
        let artifact =
            PackedCodebookArtifact::parse(&artifact_bytes).expect("valid CB-F1 factored artifact");
        let source_sha256 = artifact
            .source_sha256()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let factored = artifact
            .into_factored_quantized()
            .expect("factored payload");
        let flat = factored.reconstruct_flat();

        let holdout_path = std::env::var_os("CB_F1_HOLDOUT_JSONL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                manifest_dir.join(
                    "../figrid-dp-campaign/experiments/2026-07-25/dp_a1_fresh_holdout_64g.jsonl",
                )
            });
        let trace = std::fs::read_to_string(&holdout_path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", holdout_path.display()));
        let mut roots = Vec::with_capacity(1_022);
        'games: for line in trace.lines().filter(|line| !line.trim().is_empty()) {
            let game: Value = serde_json::from_str(line).expect("valid holdout JSONL row");
            let black = game["black_engine"].as_str().expect("black_engine");
            let white = game["white_engine"].as_str().expect("white_engine");
            let product_side = match (
                black.to_ascii_lowercase().contains("figrid"),
                white.to_ascii_lowercase().contains("figrid"),
            ) {
                (true, false) => Stone::Black,
                (false, true) => Stone::White,
                other => panic!("expected exactly one figrid side, got {other:?}"),
            };
            let mut board = Board::new();
            for move_json in game["moves"].as_array().expect("moves array") {
                let source = move_json["source"].as_str().unwrap_or("unknown");
                if source == "engine" && board.side_to_move == product_side {
                    roots.push(board.clone());
                    if roots.len() == 1_022 {
                        break 'games;
                    }
                }
                let x = move_json["x"].as_u64().expect("move x") as usize;
                let y = move_json["y"].as_u64().expect("move y") as usize;
                let mv = y * BOARD_SIZE + x;
                assert!(board.is_empty(mv), "holdout contains an occupied move");
                board.make_move(mv);
            }
        }
        assert_eq!(roots.len(), 1_022, "frozen product-root count drift");

        let classes = factored.classes();
        let mut same_class = 0u64;
        let mut mixed_class = 0u64;
        for board in &roots {
            for pattern_ids in &board.line_pattern_ids[..] {
                for swap in [false, true] {
                    let ids = if swap {
                        pattern_ids.map(swap_mapped_id)
                    } else {
                        *pattern_ids
                    };
                    let class = classes[ids[0] as usize];
                    if ids[1..]
                        .iter()
                        .all(|&pattern_id| classes[pattern_id as usize] == class)
                    {
                        same_class += 1;
                    } else {
                        mixed_class += 1;
                    }
                }
            }
        }

        let mut flat_eval = IncrementalQuantizedCodebookEval::new_with_access(&flat, true);
        let mut factored_eval = IncrementalQuantizedCodebookEval::new_with_access(&factored, true);
        const WARMUP_REPEATS: usize = 2;
        const REPEATS: usize = 24;
        let _ = timed_refresh(&roots, &flat, &mut flat_eval, WARMUP_REPEATS);
        let _ = timed_refresh(&roots, &factored, &mut factored_eval, WARMUP_REPEATS);
        let (a1_ns, a1_checksum) = timed_refresh(&roots, &flat, &mut flat_eval, REPEATS);
        let (b1_ns, b1_checksum) = timed_refresh(&roots, &factored, &mut factored_eval, REPEATS);
        let (b2_ns, b2_checksum) = timed_refresh(&roots, &factored, &mut factored_eval, REPEATS);
        let (a2_ns, a2_checksum) = timed_refresh(&roots, &flat, &mut flat_eval, REPEATS);
        assert_eq!(a1_checksum, b1_checksum, "A1/B1 checksum mismatch");
        assert_eq!(a1_checksum, b2_checksum, "A1/B2 checksum mismatch");
        assert_eq!(a1_checksum, a2_checksum, "A1/A2 checksum mismatch");

        let total_class_cells = same_class + mixed_class;
        let ratio = (b1_ns + b2_ns) as f64 / (a1_ns + a2_ns) as f64;
        println!(
            "{}",
            serde_json::json!({
                "format": "cb-f1-full-refresh-v1",
                "kind": "result",
                "arm_order": ["a1", "b1", "b2", "a2"],
                "holdout": holdout_path.to_string_lossy(),
                "factored_artifact": artifact_path.to_string_lossy(),
                "source_sha256": source_sha256,
                "roots": roots.len(),
                "warmup_repeats": WARMUP_REPEATS,
                "repeats": REPEATS,
                "a1_ns": a1_ns,
                "b1_ns": b1_ns,
                "b2_ns": b2_ns,
                "a2_ns": a2_ns,
                "ratio_b_over_a": ratio,
                "checksum": a1_checksum,
                "same_class": same_class,
                "mixed_class": mixed_class,
                "same_class_ratio": same_class as f64 / total_class_cells as f64,
            })
        );
    }

    #[test]
    #[ignore = "CB-F1 release gate: run explicitly with --release --ignored"]
    fn quantized_factored_100k_mixed_make_undo_full_rebuild_equality() {
        const OPERATIONS: usize = 100_000;
        const FULL_REBUILD_PERIOD: usize = 97;

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/gomoku_codebook_v1_swapclosed_factored.cbf");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
        let factored = PackedCodebookArtifact::parse(&bytes)
            .expect("valid CB-F1 artifact")
            .into_factored_quantized()
            .expect("factored payload");
        let flat = factored.reconstruct_flat();

        let mut board = Board::new();
        let mut factored_inc = IncrementalQuantizedCodebookEval::new_with_access(&factored, true);
        let mut flat_inc = IncrementalQuantizedCodebookEval::new_with_access(&flat, true);
        factored_inc.refresh_with_access(&board, &factored);
        flat_inc.refresh_with_access(&board, &flat);
        let mut rng = TestRng::new(0xCBD1_2026_0725_0001);
        let mut makes = 0usize;
        let mut undos = 0usize;
        let mut materializations = 0usize;
        let mut full_rebuilds = 0usize;

        for operation in 1..=OPERATIONS {
            let should_undo =
                !board.history.is_empty() && (board.move_count >= 180 || rng.usize(4) == 0);
            if should_undo {
                board.undo_move();
                factored_inc.pop_move_profiled_with_access(&factored, false);
                flat_inc.pop_move_profiled_with_access(&flat, false);
                undos += 1;
            } else {
                let moves = board.legal_moves();
                let mv = moves[rng.usize(moves.len())];
                board.make_move(mv);
                factored_inc.push_move_profiled_with_access(&board, mv, &factored, false);
                flat_inc.push_move_profiled_with_access(&board, mv, &flat, false);
                makes += 1;
            }

            {
                let factored_state = factored_inc.directional_delta.as_ref().unwrap();
                let flat_state = flat_inc.directional_delta.as_ref().unwrap();
                assert_eq!(
                    factored_state.logical_pattern_ids(),
                    board.line_pattern_ids.as_ref(),
                    "factored logical Pattern4 IDs at operation {operation}"
                );
                assert_eq!(
                    flat_state.logical_pattern_ids(),
                    board.line_pattern_ids.as_ref(),
                    "flat logical Pattern4 IDs at operation {operation}"
                );
            }

            let materialize = rng.usize(8) == 0
                || operation % FULL_REBUILD_PERIOD == 0
                || operation == OPERATIONS;
            if materialize {
                {
                    let factored_state = factored_inc.directional_delta.as_ref().unwrap();
                    let flat_state = flat_inc.directional_delta.as_ref().unwrap();
                    assert_eq!(factored_state.raw_black, flat_state.raw_black);
                    assert_eq!(factored_state.raw_white, flat_state.raw_white);
                }
                assert_factored_matches_flat(
                    &board,
                    &mut factored_inc,
                    &factored,
                    &mut flat_inc,
                    &flat,
                );
                materializations += 1;
            }

            if operation % FULL_REBUILD_PERIOD == 0 || operation == OPERATIONS {
                let mut factored_full =
                    IncrementalQuantizedCodebookEval::new_with_access(&factored, true);
                let mut flat_full = IncrementalQuantizedCodebookEval::new_with_access(&flat, true);
                factored_full.refresh_with_access(&board, &factored);
                flat_full.refresh_with_access(&board, &flat);

                assert_factored_matches_flat(
                    &board,
                    &mut factored_full,
                    &factored,
                    &mut flat_full,
                    &flat,
                );
                assert_eq!(factored_inc.cell_black, factored_full.cell_black);
                assert_eq!(factored_inc.cell_white, factored_full.cell_white);
                assert_eq!(factored_inc.features_black, factored_full.features_black);
                assert_eq!(factored_inc.features_white, factored_full.features_white);
                let factored_state = factored_inc.directional_delta.as_ref().unwrap();
                let factored_full_state = factored_full.directional_delta.as_ref().unwrap();
                assert_eq!(factored_state.raw_black, factored_full_state.raw_black);
                assert_eq!(factored_state.raw_white, factored_full_state.raw_white);
                assert_eq!(
                    factored_inc
                        .value_profiled_with_access(&board, &factored, false)
                        .0
                        .to_bits(),
                    factored_full
                        .value_profiled_with_access(&board, &factored, false)
                        .0
                        .to_bits()
                );
                full_rebuilds += 1;
            }
        }

        while !board.history.is_empty() {
            board.undo_move();
            factored_inc.pop_move_profiled_with_access(&factored, false);
            flat_inc.pop_move_profiled_with_access(&flat, false);
        }
        let mut factored_root = IncrementalQuantizedCodebookEval::new_with_access(&factored, true);
        let mut flat_root = IncrementalQuantizedCodebookEval::new_with_access(&flat, true);
        factored_root.refresh_with_access(&board, &factored);
        flat_root.refresh_with_access(&board, &flat);
        assert_factored_matches_flat(&board, &mut factored_inc, &factored, &mut flat_inc, &flat);
        assert_eq!(factored_inc.cell_black, factored_root.cell_black);
        assert_eq!(factored_inc.cell_white, factored_root.cell_white);
        assert_eq!(factored_inc.features_black, factored_root.features_black);
        assert_eq!(factored_inc.features_white, factored_root.features_white);
        assert_eq!(
            factored_inc.directional_delta.as_ref().unwrap().raw_black,
            factored_root.directional_delta.as_ref().unwrap().raw_black
        );
        assert_eq!(
            factored_inc.directional_delta.as_ref().unwrap().raw_white,
            factored_root.directional_delta.as_ref().unwrap().raw_white
        );
        assert_factored_matches_flat(&board, &mut factored_root, &factored, &mut flat_root, &flat);

        eprintln!(
            "CB-F1 operations={OPERATIONS} makes={makes} undos={undos} \
             materializations={materializations} full_rebuilds={full_rebuilds}"
        );
    }

    #[test]
    fn quantized_directional_delta_matches_legacy_and_full_smoke() {
        let weights = CodebookWeights::deterministic(16, 8).quantize_i16_s32_s64();
        let moves = [
            112, 113, 97, 98, 127, 128, 111, 114, 96, 99, 126, 129, 82, 83, 84, 85, 100, 101, 115,
            116,
        ];
        let mut board = Board::new();
        let mut legacy = IncrementalQuantizedCodebookEval::new(&weights);
        let mut delta =
            IncrementalQuantizedCodebookEval::new_with_directional_delta(&weights, true);
        legacy.refresh(&board, &weights);
        delta.refresh(&board, &weights);
        assert!(delta.directional_delta_enabled());
        assert_quantized_directional_state(&board, &mut delta, &weights);

        for (ply, &mv) in moves.iter().enumerate() {
            if !board.is_empty(mv) {
                continue;
            }
            board.make_move(mv);
            legacy.push_move(&board, mv, &weights);
            delta.push_move(&board, mv, &weights);
            assert_eq!(
                delta
                    .directional_delta
                    .as_ref()
                    .unwrap()
                    .logical_pattern_ids(),
                board.line_pattern_ids.as_ref()
            );
            if ply % 3 == 2 {
                let delta_value = delta.value(&board, &weights);
                assert_eq!(
                    delta_value.to_bits(),
                    legacy.value(&board, &weights).to_bits()
                );
                assert_quantized_directional_state(&board, &mut delta, &weights);
            }
        }
        assert_quantized_directional_state(&board, &mut delta, &weights);

        for ply in (0..moves.len()).rev() {
            if board.history.is_empty() {
                break;
            }
            board.undo_move();
            legacy.pop_move(&weights);
            delta.pop_move(&weights);
            assert_eq!(
                delta
                    .directional_delta
                    .as_ref()
                    .unwrap()
                    .logical_pattern_ids(),
                board.line_pattern_ids.as_ref()
            );
            if ply % 4 == 0 {
                let delta_value = delta.value(&board, &weights);
                assert_eq!(
                    delta_value.to_bits(),
                    legacy.value(&board, &weights).to_bits()
                );
                assert_quantized_directional_state(&board, &mut delta, &weights);
            }
        }
        assert_quantized_directional_state(&board, &mut delta, &weights);
    }

    #[test]
    #[ignore = "CB-D1 TokenDelta release gate: run explicitly with --release --ignored"]
    fn quantized_directional_delta_100k_mixed_make_undo_full_rebuild_equality() {
        const OPERATIONS: usize = 100_000;
        const FULL_REBUILD_PERIOD: usize = 97;

        let weights = CodebookWeights::deterministic(16, 8).quantize_i16_s32_s64();
        let mut board = Board::new();
        let mut legacy = IncrementalQuantizedCodebookEval::new(&weights);
        let mut delta =
            IncrementalQuantizedCodebookEval::new_with_directional_delta(&weights, true);
        legacy.refresh(&board, &weights);
        delta.refresh(&board, &weights);
        let mut rng = TestRng::new(0xCBD1_2026_0725_0001);
        let mut makes = 0usize;
        let mut undos = 0usize;
        let mut materializations = 0usize;
        let mut direction_deltas = 0usize;

        for operation in 1..=OPERATIONS {
            let should_undo =
                !board.history.is_empty() && (board.move_count >= 180 || rng.usize(4) == 0);
            if should_undo {
                board.undo_move();
                legacy.pop_move(&weights);
                delta.pop_move(&weights);
                undos += 1;
            } else {
                let moves = board.legal_moves();
                let mv = moves[rng.usize(moves.len())];
                board.make_move(mv);
                legacy.push_move(&board, mv, &weights);
                delta.push_move(&board, mv, &weights);
                direction_deltas += delta.last_direction_deltas();
                makes += 1;
            }

            let state = delta.directional_delta.as_ref().unwrap();
            assert_eq!(
                state.logical_pattern_ids(),
                board.line_pattern_ids.as_ref(),
                "logical Pattern4 IDs at operation {operation}"
            );

            if rng.usize(8) == 0 || operation % FULL_REBUILD_PERIOD == 0 || operation == OPERATIONS
            {
                let delta_value = delta.value(&board, &weights);
                let legacy_value = legacy.value(&board, &weights);
                assert_eq!(delta_value.to_bits(), legacy_value.to_bits());
                materializations += 1;
            }
            if operation % FULL_REBUILD_PERIOD == 0 || operation == OPERATIONS {
                assert_quantized_directional_state(&board, &mut delta, &weights);
            }
        }

        while !board.history.is_empty() {
            board.undo_move();
            legacy.pop_move(&weights);
            delta.pop_move(&weights);
        }
        assert_quantized_directional_state(&board, &mut delta, &weights);
        assert_eq!(
            delta.value(&board, &weights).to_bits(),
            legacy.value(&board, &weights).to_bits()
        );
        eprintln!(
            "CB-D1/TokenDelta operations={OPERATIONS} makes={makes} undos={undos} \
             materializations={materializations} direction_deltas={direction_deltas}"
        );
    }

    #[test]
    #[ignore = "RQ542 gate: run explicitly with --release --features codebook-eval"]
    fn codebook_incremental_100k_transition_gate() {
        let weights = CodebookWeights::deterministic(16, 8);
        let mut rng = TestRng::new(0x5420_0001);
        let mut board = Board::new();
        let mut inc = IncrementalCodebookEval::new(&weights);
        inc.refresh(&board, &weights);

        let mut transitions = 0usize;
        let mut mismatch = 0usize;
        let mut undo_fail = 0usize;
        let mut dirty_counts = Vec::with_capacity(100_000);

        while transitions < 100_000 {
            if board.move_count >= 160
                || board.game_result() != GameResult::Ongoing
                || board.candidate_moves().is_empty()
            {
                while board.move_count > 0 {
                    board.undo_move();
                    inc.pop_move(&weights);
                    if !close(inc.value(&board, &weights), evaluate_full(&board, &weights)) {
                        undo_fail += 1;
                    }
                }
                board = Board::new();
                inc.refresh(&board, &weights);
            }

            let moves = board.candidate_moves();
            let mv = moves[rng.usize(moves.len())];
            board.make_move(mv);
            inc.push_move(&board, mv, &weights);
            dirty_counts.push(inc.last_dirty_cells());
            transitions += 1;

            if !close(inc.value(&board, &weights), evaluate_full(&board, &weights)) {
                mismatch += 1;
            }
        }

        while board.move_count > 0 {
            board.undo_move();
            inc.pop_move(&weights);
            if !close(inc.value(&board, &weights), evaluate_full(&board, &weights)) {
                undo_fail += 1;
            }
        }

        dirty_counts.sort_unstable();
        let avg_dirty = dirty_counts.iter().sum::<usize>() as f32 / dirty_counts.len() as f32;
        let p95_dirty = dirty_counts[dirty_counts.len() * 95 / 100] as f32;
        let avg_ratio = avg_dirty / NUM_CELLS as f32;
        let p95_ratio = p95_dirty / NUM_CELLS as f32;
        eprintln!(
            "RQ542 transitions={transitions} mismatch={mismatch} undo_fail={undo_fail} \
             avg_dirty_ratio={avg_ratio:.6} p95_dirty_ratio={p95_ratio:.6}"
        );

        assert_eq!(mismatch, 0, "full-vs-increment mismatch count");
        assert_eq!(undo_fail, 0, "undo roundtrip failure count");
        assert!(
            (0.12..=0.16).contains(&avg_ratio),
            "avg dirty ratio {avg_ratio:.6} is outside random-play sanity range"
        );
        assert!(
            (0.17..=0.20).contains(&p95_ratio),
            "p95 dirty ratio {p95_ratio:.6} is outside random-play sanity range"
        );
    }

    fn assert_close(a: f32, b: f32) {
        assert!(
            close(a, b),
            "left={a:.9} right={b:.9} diff={:.9}",
            (a - b).abs()
        );
    }

    fn assert_factored_matches_flat(
        board: &Board,
        factored_inc: &mut IncrementalQuantizedCodebookEval,
        factored: &FactoredQuantizedCodebookWeights,
        flat_inc: &mut IncrementalQuantizedCodebookEval,
        flat: &QuantizedCodebookWeights,
    ) {
        let factored_value = factored_inc
            .value_profiled_with_access(board, factored, false)
            .0;
        let flat_value = flat_inc.value_profiled_with_access(board, flat, false).0;
        assert_eq!(factored_value.to_bits(), flat_value.to_bits());
        assert_eq!(factored_inc.cell_black, flat_inc.cell_black);
        assert_eq!(factored_inc.cell_white, flat_inc.cell_white);
        assert_eq!(factored_inc.features_black, flat_inc.features_black);
        assert_eq!(factored_inc.features_white, flat_inc.features_white);
        for perspective in [Stone::Black, Stone::White] {
            assert_eq!(
                factored_inc
                    .explicit_orbit48_with_access(factored, perspective)
                    .unwrap(),
                flat_inc
                    .explicit_orbit48_with_access(flat, perspective)
                    .unwrap()
            );
        }
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= TOL
    }

    fn assert_quantized_directional_state(
        board: &Board,
        delta: &mut IncrementalQuantizedCodebookEval,
        weights: &QuantizedCodebookWeights,
    ) {
        let actual_value = delta.value(board, weights);
        let mut full = {
            let mut full = IncrementalQuantizedCodebookEval::new(weights);
            full.refresh(board, weights);
            full
        };
        assert_eq!(
            actual_value.to_bits(),
            quant_value_from_features(
                match board.side_to_move {
                    Stone::Black => &full.features_black,
                    Stone::White => &full.features_white,
                },
                weights
            )
            .to_bits()
        );
        assert_eq!(delta.cell_black, full.cell_black);
        assert_eq!(delta.cell_white, full.cell_white);
        assert_eq!(delta.features_black, full.features_black);
        assert_eq!(delta.features_white, full.features_white);
        for perspective in [Stone::Black, Stone::White] {
            assert_eq!(
                delta.explicit_orbit48(weights, perspective).unwrap(),
                full.explicit_orbit48(weights, perspective).unwrap()
            );
        }

        let state = delta.directional_delta.as_ref().unwrap();
        assert_eq!(state.logical_pattern_ids(), board.line_pattern_ids.as_ref());
        let mut expected = vec![0i32; weights.dim];
        for cell in 0..NUM_CELLS {
            compute_cell_quantized_raw_from_pattern_ids(
                &board.line_pattern_ids[cell].map(u32::from),
                weights,
                Stone::Black,
                &mut expected,
            );
            assert_eq!(
                quant_cell_slice(&state.raw_black, cell, weights.dim),
                expected.as_slice(),
                "Black raw cell {cell}"
            );
            compute_cell_quantized_raw_from_pattern_ids(
                &board.line_pattern_ids[cell].map(u32::from),
                weights,
                Stone::White,
                &mut expected,
            );
            assert_eq!(
                quant_cell_slice(&state.raw_white, cell, weights.dim),
                expected.as_slice(),
                "White raw cell {cell}"
            );
        }
    }

    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn usize(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 as usize) % n
        }
    }
}

include!("exact_i8.rs");

#[cfg(test)]
#[path = "packed_codebook_tests.rs"]
mod packed_codebook_tests;
