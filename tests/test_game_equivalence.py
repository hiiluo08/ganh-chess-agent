import random
import sys
sys.path.insert(0, '..')

from a2_260408 import copy_board, get_valid_moves, act_moves
from src.game import initial_state, legal_moves, apply_move, MutableGame

BOARD_SIZE = 5

def boards_equal(our_board_tuple, ref_board_list):
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if our_board_tuple[i][j] != ref_board_list[i][j]:
                return False
    return True

def mo_equal(our_mo_frozenset, ref_mo_list):
    return set(our_mo_frozenset) == set(ref_mo_list)

def test_1000_random_games_match_reference():
    for seed in range(1000):
        random.seed(seed)

        # Create 2 engines
        my_state = initial_state()

        ref_board = [[+1, +1, +1, +1, +1],
                    [+1, 0, 0, 0, +1],
                    [+1, 0, 0, 0, -1],
                    [-1, 0, 0, 0, -1],
                    [-1, -1, -1, -1, -1]]
        ref_player = 1
        ref_mo = []
        
        for _ in range(50):
            my_moves = legal_moves(my_state)

            if not my_moves:
                break

            # Chọn nước ngẫu nhiên từ legal_moves của ta
            move = random.choice(my_moves)

            # Apply trên engine của ta
            my_state = apply_move(my_state, move)
            my_board, my_player, my_mo, my_counter = my_state

            # Apply trên engine của đối thủ
            ref_mo = act_moves(move, ref_player, ref_board)
            ref_player = -ref_player

            # So sánh
            assert boards_equal(my_board, ref_board), \
                f"Seed {seed}: board mismatch sau move {move}."
            assert mo_equal(my_mo, ref_mo), \
                f"Seed {seed}: mo mismatch sau move{move}\n my_mo={my_mo}\n ref_mo={ref_mo}"
        
    print('PASS: 1000 games identical.')

def test_mutable_game_push_pop():
    """Push rồi pop phải trả về state ban đầu"""
    import random
    random.seed(0)

    for seed in range(200):
        random.seed(seed)
        game = MutableGame()

        # Đi 10 nước ngẫu nhiên, lưu undo_info
        undo_stack = []
        snapshots = []  # lưu board+player+mo trước mỗi push để kiểm tra

        for _ in range(10):
            moves = game.legal_moves()
            if not moves:
                break
            snapshots.append((
                [row[:] for row in game.board],
                game.player,
                game.mo.copy(),
                game.move_count
            ))
            move = random.choice(moves)
            undo = game.push(move)
            undo_stack.append(undo)

        # Pop ngược lại, kiểm tra từng bước
        while undo_stack:
            game.pop(undo_stack.pop())
            old_board, old_player, old_mo, old_count = snapshots.pop()

            assert game.board == old_board, f"Seed {seed}: board sai sau pop"
            assert game.player == old_player, f"Seed {seed}: player sai sau pop"
            assert game.mo == old_mo, f"Seed {seed}: mo sai sau pop"
            assert game.move_count == old_count, f"Seed {seed}: move_count sai sau pop"

    print("PASS: MutableGame push/pop 200 games")


def test_mutable_equals_immutable():
    """MutableGame.push() phải cho kết quả giống apply_move()"""
    import random

    for seed in range(200):
        random.seed(seed)
        state = initial_state()
        game = MutableGame(state)

        for _ in range(20):
            moves = legal_moves(state)
            if not moves:
                break
            move = random.choice(moves)

            state = apply_move(state, move)
            game.push(move)

            imm_board = state[0]
            for i in range(BOARD_SIZE):
                for j in range(BOARD_SIZE):
                    assert game.board[i][j] == imm_board[i][j], \
                        f"Seed {seed}: board mismatch tại ({i},{j})"
            assert game.player == state[1], f"Seed {seed}: player mismatch"
            assert set(game.mo) == set(state[2]), f"Seed {seed}: mo mismatch"

    print("PASS: MutableGame == apply_move 200 games")

if __name__ == '__main__':
    test_1000_random_games_match_reference()
    test_mutable_game_push_pop()
    test_mutable_equals_immutable()
