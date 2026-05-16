import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.game import initial_state, terminal, apply_move, legal_moves
from src.mcts import MCTS
from src.encoding import decode_move


def play_match(net_x, net_o, sims=50):
    """
    Chơi 1 ván: net_x đóng vai X (+1), net_o đóng vai O (-1).
    Cả hai đều dùng MCTS greedy (argmax visit counts).

    Output: score từ góc nhìn X (+1 / -1 / 0)
    """
    state = initial_state()
    mcts_x = MCTS(net_x)
    mcts_o = MCTS(net_o)

    while True:
        is_over, score = terminal(state)
        if is_over:
            return score

        player = state[1]
        mcts = mcts_x if player == 1 else mcts_o
        pi = mcts.search(state, sims)

        action = int(np.argmax(pi))
        move = decode_move(action)

        # Fallback nếu decode_move trả None (action không hợp lệ trên bàn này)
        if move is None:
            move = legal_moves(state)[0]

        state = apply_move(state, move)


def evaluate_nets(net_new, net_old, n_games=40, sims=50):
    """
    Tournament n_games ván giữa net_new và net_old, cân bằng màu.
    Trả về winrate của net_new (0.0 – 1.0).

    n_games nên là số chẵn để mỗi bên chơi X và O bằng nhau.
    """
    wins = 0
    for g in range(n_games):
        if g % 2 == 0:
            # net_new đóng vai X
            score = play_match(net_new, net_old, sims)
            if score > 0:
                wins += 1
        else:
            # net_new đóng vai O
            score = play_match(net_old, net_new, sims)
            if score < 0:
                wins += 1

    winrate = wins / n_games
    return winrate
