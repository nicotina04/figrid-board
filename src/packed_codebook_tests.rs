use super::*;

fn fixture() -> QuantizedCodebookWeights {
    let dim = 32;
    let fm_rank = 8;
    QuantizedCodebookWeights {
        dim,
        fm_rank,
        embedding_scale: 32,
        head_scale: 64,
        factor_scale: 64,
        embeddings: (0..FULL_PATTERN_NUM_IDS * dim)
            .map(|i| ((i * 37 + (i / dim >> 7)) & 255) as i16 - 128 + (i % dim) as i16)
            .collect(),
        head: (0..9 * dim).map(|i| (i % 15) as i16 - 7).collect(),
        factors: (0..9 * dim * fm_rank).map(|i| (i % 9) as i16 - 4).collect(),
        bias: 0.375,
    }
}

fn compare_state(a: &IncrementalQuantizedCodebookEval, b: &IncrementalQuantizedCodebookEval) {
    assert_eq!(a.cell_black, b.cell_black);
    assert_eq!(a.cell_white, b.cell_white);
    assert_eq!(a.features_black, b.features_black);
    assert_eq!(a.features_white, b.features_white);
    let a = a.directional_delta.as_ref().unwrap();
    let b = b.directional_delta.as_ref().unwrap();
    assert_eq!(a.raw_black, b.raw_black);
    assert_eq!(a.raw_white, b.raw_white);
}

fn exercise<W: QuantizedCodebookAccess>(weights: &W) {
    let mut board = Board::new();
    let mut sidecar = BoardSearchState::new();
    sidecar.set_packed_line_windows_enabled(&board, true);
    let mut baseline = IncrementalQuantizedCodebookEval::new_with_access(weights, true);
    let mut shared = IncrementalQuantizedCodebookEval::new_with_access(weights, true);
    baseline.refresh_with_access(&board, weights);
    shared.refresh_with_access(&board, weights);
    let mut expected = vec![0.0; 6 * weights.dim() + 21];
    let mut actual = expected.clone();
    for step in 0..768 {
        let stones = board.history.len();
        if stones >= 96 || (stones > 0 && (step % 5 >= 3 || step % 19 == 0)) {
            baseline.pop_move_profiled_with_access(weights, false);
            shared.pop_move_profiled_with_access(weights, false);
            sidecar.undo_move_synchronized(&mut board);
        } else {
            let first = if step % 13 == 0 {
                NUM_CELLS - 1
            } else {
                (step * 37) % NUM_CELLS
            };
            let mv = (0..NUM_CELLS)
                .map(|i| (first + i) % NUM_CELLS)
                .find(|&cell| board.is_empty(cell))
                .unwrap();
            sidecar.make_move_synchronized(&mut board, mv);
            baseline.push_move_profiled_with_access(&board, mv, weights, false);
            shared.push_move_profiled_with_search_state(&board, mv, weights, false, Some(&sidecar));
        }
        assert!(sidecar.is_synchronized(&board));
        if step % 7 == 0 {
            for side in [Stone::Black, Stone::White] {
                baseline.materialize_for_policy(side, weights);
                shared.materialize_for_policy(side, weights);
            }
            compare_state(&baseline, &shared);
            let mv = (0..NUM_CELLS).find(|&cell| board.is_empty(cell)).unwrap();
            for color in [Stone::Black, Stone::White] {
                let mut view = board.clone();
                view.side_to_move = color;
                baseline.policy_move_inputs_with_access(&view, weights, mv, 0, 0, &mut expected);
                shared.policy_move_inputs_with_access(&view, weights, mv, 0, 0, &mut actual);
                assert!(
                    expected
                        .iter()
                        .zip(&actual)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(
                    baseline
                        .value_profiled_with_access(&view, weights, false)
                        .0
                        .to_bits(),
                    shared
                        .value_profiled_with_access(&view, weights, false)
                        .0
                        .to_bits(),
                );
            }
        }
    }
    while !board.history.is_empty() {
        baseline.pop_move_profiled_with_access(weights, false);
        shared.pop_move_profiled_with_access(weights, false);
        sidecar.undo_move_synchronized(&mut board);
    }
    let mut rebuilt = IncrementalQuantizedCodebookEval::new_with_access(weights, true);
    rebuilt.refresh_with_access(&board, weights);
    compare_state(&rebuilt, &shared);
}

#[test]
fn packed_windows_match_bitboard_extraction() {
    let flat = fixture();
    let exact = ExactI8Codebook::from_quantized(&flat).unwrap();
    exercise(&flat);
    exercise(&exact);
}
