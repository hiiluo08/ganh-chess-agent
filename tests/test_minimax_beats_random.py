import sys
import os
import random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.game import initial_state, legal_moves, apply_move, terminal
from src.minimax import MinimaxAgent


def play_game(minimax_player, random_player, minimax_side):
    """
    Chạy 1 ván. minimax_side = +1 nếu Minimax đóng vai X, -1 nếu đóng vai O.
    Trả về +1 nếu Minimax thắng, -1 nếu thua, 0 nếu hòa.
    """
    state = initial_state()
    agent = MinimaxAgent(max_time=0.2)

    while True:
        is_over, score = terminal(state)
        if is_over:
            # score là từ góc nhìn X (+1 = X thắng, -1 = O thắng)
            if score == 0:
                return 0
            return 1 if score == minimax_side else -1

        _, player, _, _ = state

        if player == minimax_side:
            move = agent.choose(state, remain_time=10)
        else:
            moves = legal_moves(state)
            move = random.choice(moves)

        state = apply_move(state, move)


def test_minimax_beats_random_100():
    wins = 0
    losses = 0
    draws = 0

    # 50 ván Minimax đóng vai X (+1)
    for seed in range(50):
        random.seed(seed)
        result = play_game(minimax_player=1, random_player=-1, minimax_side=+1)
        if result == 1:
            wins += 1
        elif result == -1:
            losses += 1
        else:
            draws += 1

    # 50 ván Minimax đóng vai O (-1)
    for seed in range(50):
        random.seed(seed + 50)
        result = play_game(minimax_player=-1, random_player=+1, minimax_side=-1)
        if result == 1:
            wins += 1
        elif result == -1:
            losses += 1
        else:
            draws += 1

    print(f"Wins: {wins}/100  Losses: {losses}  Draws: {draws}")
    assert losses == 0, f"Minimax thua {losses} ván vs random!"
    assert wins == 100, f"Minimax chỉ thắng {wins}/100 ván!"
    print("PASS: Minimax wins 100/100 vs random")


if __name__ == '__main__':
    test_minimax_beats_random_100()
