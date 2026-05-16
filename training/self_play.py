import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.game import initial_state, terminal, apply_move
from src.mcts import MCTS
from src.encoding import encode_state, decode_move, N_ACTIONS


def play_one_game(net, sims_per_move=100, temp_threshold=10):
    """
    Chơi 1 ván self-play, trả về list training examples.

    Output: list of (encoded_state, pi, z)
        encoded_state: np.ndarray (6,5,5)
        pi:            np.ndarray (200,) — MCTS visit distribution
        z:             float ∈ {-1, 0, +1} — kết quả từ góc nhìn player tại state đó
    """
    state = initial_state()
    history = []    # list of (encoded_state, pi, player)
    mcts = MCTS(net, dirichlet_eps=DIRICHLET_EPS_TRAIN)
    move_count = 0

    while True:
        is_over, score = terminal(state)
        if is_over:
            break

        temp = 1.0 if move_count < temp_threshold else 0.0
        pi = mcts.search(state, sims_per_move)
        history.append((encode_state(state), pi, state[1]))

        if temp > 0:
            action = np.random.choice(N_ACTIONS, p=pi)
        else:
            action = int(np.argmax(pi))

        move = decode_move(action)
        state = apply_move(state, move)
        move_count += 1

    # Gán kết quả cho từng bước: z = score (góc nhìn X) * player → góc nhìn player đó
    examples = []
    for enc_state, pi, player in history:
        z = float(score * player)
        examples.append((enc_state, pi, z))

    return examples


def run_self_play_batch(net, n_games=200, sims_per_move=100, verbose=True):
    """
    Chạy n_games ván self-play tuần tự, gộp tất cả examples lại.

    Output: list of (encoded_state, pi, z)
    """
    all_examples = []
    for i in range(n_games):
        examples = play_one_game(net, sims_per_move=sims_per_move)
        all_examples.extend(examples)
        if verbose and (i + 1) % 10 == 0:
            print(f"  Self-play {i+1}/{n_games} done  ({len(all_examples)} examples total)")
    return all_examples


DIRICHLET_EPS_TRAIN = 0.25
