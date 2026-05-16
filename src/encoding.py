import numpy as np
from typing import TypeAlias

from .game import Board, State, Move, DICT_NEI, legal_moves

BOARD_SIZE = 5
MAX_MOVES = 100
N_PLANES = 6
N_ACTIONS = 200 # 25 from-squares x 8 directions

# Direction index: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
DIRECTIONS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def encode_state(state) -> np.ndarray:
    """
    Shape: (6, 5, 5) float 32.
    - Plane 0: current player pieces.
    - Plane 1: opponent pieces.
    - Plane 2: empty_cells.
    - Plane 3: mở mask (1.0 tại các ô là start hoặc end của nước mở).
    - Plane 4: move_count / 100.
    - Plane 5: constant 1.0.
    """

    board, player, mo, move_count = state
    enemy = -player

    plane_0 = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    plane_1 = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    plane_2 = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    # Khởi tạo plane 0 và plane 1 và plane 2:
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == player:
                plane_0[i][j] = 1
            elif board[i][j] == enemy:
                plane_1[i][j] = 1
            else:
                plane_2[i][j] = 1
    
    plane_3 = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    for (start, end) in mo:
        plane_3[start[0]][start[1]] = 1
        plane_3[end[0]][end[1]] = 1
    
    plane_4 = np.full((BOARD_SIZE, BOARD_SIZE), fill_value= move_count / MAX_MOVES, dtype=np.float32)
    plane_5 = np.full((BOARD_SIZE, BOARD_SIZE), fill_value=1.0, dtype=np.float32)

    return np.stack([plane_0, plane_1, plane_2, plane_3, plane_4, plane_5], axis=0)

def encode_move(move) -> int:
    """ Move (start, end) -> index in [0, 199]"""
    (si, sj), (ei, ej) = move
    delta = (ei - si, ej - sj)

    dir_idx = DIRECTIONS.index(delta)
    idx = si * 40 + sj * 8 + dir_idx

    return idx

def decode_move(idx) -> Move or None:
    si = idx // 40
    sj = (idx % 40) // 8
    dir_idx = idx % 8

    delta = DIRECTIONS[dir_idx]
    ei = si + delta[0]
    ej = sj + delta[1]

    if not (0 <= ei < BOARD_SIZE and 0 <= ej < BOARD_SIZE):
        return None
    if (ei, ej) not in DICT_NEI[(si, sj)]:
        return None

    return ((si, sj), (ei, ej))

def legal_action_mask(state) -> np.ndarray:
    """ Shape (200, ) bool. True tại index của các legal moves."""
    mask = np.zeros(200, dtype=bool)
    for move in legal_moves(state):
        idx = encode_move(move)
        if idx is not None:
            mask[idx] = True
    return mask