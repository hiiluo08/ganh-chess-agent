"""
Tests cho src/encoding.py — encode_state, encode_move, decode_move, legal_action_mask.
Chạy: pytest tests/test_encoding.py -v
"""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.encoding import (
    encode_state, encode_move, decode_move,
    legal_action_mask, N_ACTIONS, N_PLANES, DIRECTIONS
)
from src.game import initial_state, legal_moves, apply_move, terminal


# ---------------------------------------------------------------------------
# encode_state
# ---------------------------------------------------------------------------

class TestEncodeState:

    def test_output_shape(self):
        state = initial_state()
        enc = encode_state(state)
        assert enc.shape == (N_PLANES, 5, 5), f"Expected ({N_PLANES},5,5), got {enc.shape}"

    def test_output_dtype(self):
        state = initial_state()
        enc = encode_state(state)
        assert enc.dtype == np.float32

    def test_piece_planes_partition_board(self):
        """Plane 0 + 1 + 2 phải == 1 tại mọi ô (mỗi ô thuộc đúng 1 loại)."""
        state = initial_state()
        enc = encode_state(state)
        combined = enc[0] + enc[1] + enc[2]
        np.testing.assert_array_almost_equal(
            combined, np.ones((5, 5)),
            err_msg="planes 0+1+2 must sum to 1 everywhere"
        )

    def test_plane0_current_player_pieces(self):
        """Plane 0 = quân của current player."""
        state = initial_state()
        board, player, mo, _ = state
        enc = encode_state(state)
        for i in range(5):
            for j in range(5):
                expected = 1.0 if board[i][j] == player else 0.0
                assert enc[0, i, j] == expected, \
                    f"Plane 0 mismatch at ({i},{j}): expected {expected}, got {enc[0,i,j]}"

    def test_plane1_opponent_pieces(self):
        """Plane 1 = quân đối thủ."""
        state = initial_state()
        board, player, mo, _ = state
        enc = encode_state(state)
        enemy = -player
        for i in range(5):
            for j in range(5):
                expected = 1.0 if board[i][j] == enemy else 0.0
                assert enc[1, i, j] == expected

    def test_plane2_empty_cells(self):
        """Plane 2 = ô trống."""
        state = initial_state()
        board, _, _, _ = state
        enc = encode_state(state)
        for i in range(5):
            for j in range(5):
                expected = 1.0 if board[i][j] == 0 else 0.0
                assert enc[2, i, j] == expected

    def test_plane4_initial_move_count_zero(self):
        """move_count = 0 ở trạng thái khởi đầu → plane 4 = 0."""
        state = initial_state()
        enc = encode_state(state)
        assert (enc[4] == 0.0).all(), "Plane 4 should be 0 at move_count=0"

    def test_plane4_increases_with_move_count(self):
        """Sau 10 nước, plane 4 = 10/100 = 0.1."""
        state = initial_state()
        for _ in range(10):
            is_over, _ = terminal(state)
            if is_over:
                break
            moves = legal_moves(state)
            state = apply_move(state, moves[0])
        enc = encode_state(state)
        _, _, _, move_count = state
        expected = move_count / 100.0
        np.testing.assert_array_almost_equal(enc[4], np.full((5, 5), expected))

    def test_plane5_constant_one(self):
        """Plane 5 = 1.0 ở mọi ô."""
        state = initial_state()
        enc = encode_state(state)
        np.testing.assert_array_equal(enc[5], np.ones((5, 5)))

    def test_plane3_empty_when_no_mo(self):
        """Không có nước mở → plane 3 = 0."""
        state = initial_state()
        enc = encode_state(state)
        assert (enc[3] == 0.0).all(), "Plane 3 should be 0 when mo is empty"

    def test_piece_values_binary(self):
        """Các plane 0, 1, 2 chỉ chứa 0.0 hoặc 1.0."""
        state = initial_state()
        enc = encode_state(state)
        for plane in range(3):
            unique = set(enc[plane].flatten())
            assert unique.issubset({0.0, 1.0}), \
                f"Plane {plane} contains non-binary values: {unique}"


# ---------------------------------------------------------------------------
# encode_move / decode_move
# ---------------------------------------------------------------------------

class TestEncodeDecode:

    def test_encode_range(self):
        """Tất cả legal move phải encode trong [0, 199]."""
        state = initial_state()
        for move in legal_moves(state):
            idx = encode_move(move)
            assert 0 <= idx < N_ACTIONS, f"encode_move({move}) = {idx} out of range"

    def test_roundtrip_all_legal_moves(self):
        """encode → decode phải trả về đúng move ban đầu."""
        state = initial_state()
        for move in legal_moves(state):
            idx = encode_move(move)
            decoded = decode_move(idx)
            assert decoded == move, \
                f"Roundtrip failed: {move} → {idx} → {decoded}"

    def test_decode_returns_none_for_out_of_board(self):
        """decode_move không được trả về move ra ngoài bàn cờ."""
        for idx in range(N_ACTIONS):
            result = decode_move(idx)
            if result is not None:
                (si, sj), (ei, ej) = result
                assert 0 <= si < 5 and 0 <= sj < 5, f"Start out of board: {result}"
                assert 0 <= ei < 5 and 0 <= ej < 5, f"End out of board: {result}"

    def test_decode_valid_moves_in_dict_nei(self):
        """Mọi move do decode_move trả về phải là neighbor hợp lệ trong DICT_NEI."""
        from src.game import DICT_NEI
        for idx in range(N_ACTIONS):
            result = decode_move(idx)
            if result is not None:
                (si, sj), (ei, ej) = result
                assert (ei, ej) in DICT_NEI[(si, sj)], \
                    f"decode_move({idx}) = {result}: end not in DICT_NEI[start]"

    def test_encode_move_deterministic(self):
        """encode_move phải cho cùng kết quả khi gọi 2 lần."""
        state = initial_state()
        move = legal_moves(state)[0]
        assert encode_move(move) == encode_move(move)

    def test_encode_different_moves_different_idx(self):
        """2 nước đi khác nhau phải có index khác nhau."""
        state = initial_state()
        moves = legal_moves(state)
        if len(moves) < 2:
            pytest.skip("Need at least 2 legal moves")
        idx0 = encode_move(moves[0])
        idx1 = encode_move(moves[1])
        assert idx0 != idx1, "Different moves encoded to same index"


# ---------------------------------------------------------------------------
# legal_action_mask
# ---------------------------------------------------------------------------

class TestLegalActionMask:

    def test_mask_shape(self):
        state = initial_state()
        mask = legal_action_mask(state)
        assert mask.shape == (N_ACTIONS,), f"Expected ({N_ACTIONS},), got {mask.shape}"

    def test_mask_dtype_bool(self):
        state = initial_state()
        mask = legal_action_mask(state)
        assert mask.dtype == bool

    def test_mask_count_equals_legal_moves(self):
        """Số True trong mask == len(legal_moves)."""
        state = initial_state()
        mask = legal_action_mask(state)
        moves = legal_moves(state)
        assert mask.sum() == len(moves), \
            f"mask.sum()={mask.sum()} != len(legal_moves)={len(moves)}"

    def test_legal_moves_are_true_in_mask(self):
        """Mỗi legal move phải có True ở vị trí index của nó."""
        state = initial_state()
        mask = legal_action_mask(state)
        for move in legal_moves(state):
            idx = encode_move(move)
            assert mask[idx], f"Legal move {move} (idx={idx}) not in mask"

    def test_mask_true_only_for_legal(self):
        """Mask không được True ở vị trí của illegal move."""
        state = initial_state()
        mask = legal_action_mask(state)
        legal_idxs = {encode_move(m) for m in legal_moves(state)}
        for idx in range(N_ACTIONS):
            if mask[idx]:
                assert idx in legal_idxs, \
                    f"mask[{idx}] = True but idx not in legal moves"

    def test_mask_after_applying_move(self):
        """Mask thay đổi sau khi apply 1 nước đi."""
        state = initial_state()
        move = legal_moves(state)[0]
        state2 = apply_move(state, move)

        mask1 = legal_action_mask(state)
        mask2 = legal_action_mask(state2)
        # Hai trạng thái khác nhau, mask có thể khác nhau
        assert mask2.sum() == len(legal_moves(state2))
