import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from a2_260408 import dict_neighbors
from typing import TypeAlias


BOARD_SIZE = 5
MAX_MOVES = 100

DICT_NEI: dict[tuple[int, int], list[tuple[int, int]]]
GANH_LINES: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int]]]]
ZOBRIST: np.ndarray

DICT_NEI = dict_neighbors()

def _build_ganh_lines():
    result = {}
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            pairs = []
            neighbors = DICT_NEI[(i, j)]

            for ni in range(len(neighbors)):
                for nj in range(ni+1, len(neighbors)):
                    a, b = neighbors[ni]
                    c, d = neighbors[nj]

                    # Kiểm tra (a, b) và (c, d) đối xứng qua (i, j)
                    if (a + c == 2*i) and (b + d == 2*j):
                        pairs.append(((a,b), (c,d)))
            result[(i, j)] = pairs
    return result

GANH_LINES = _build_ganh_lines()

rng = np.random.default_rng(seed=42)
ZOBRIST = rng.integers(0, 2**64, size=(5, 5, 3), dtype=np.uint64)
_PLAYER2_HASH = rng.integers(0, 2**64, dtype=np.uint64)

def compute_hash(board):
    h = np.uint64(0)
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            v = board[i][j]
            piece = 0 if v == 0 else (1 if v == 1 else 2)

            h ^= ZOBRIST[i][j][piece]

    return h

def _find_component(board, start, player):
    """ BFS tìm cụm liên thông của player bắt đầu từ start """
    component = [start]
    candidates = list(DICT_NEI[start])
    for cell in candidates:
        r, c = cell
        if board[r][c] == player and cell not in component:
            component.append(cell)
            for nb in DICT_NEI[cell]:
                if nb not in candidates:
                    candidates.append(nb)
    
    return component

def _count_liberties(board, component):
    """ Đếm số ô trống kề cụm liên thông (không trùng lặp)"""
    liberties = set()
    for (r, c) in component:
        for (nr, nc) in DICT_NEI[(r, c)]:
            if board[nr][nc] == 0:
                liberties.add((nr, nc))
    return len(liberties)

def _apply_vay(board, enemy):
    """ 
    Phát hiện và xử lý vây/chẹt. Trả về list ô bị đổi màu (để undo).
    board: mutable list of list, được sửa in-place.
    """
    player = -enemy
    visited = set()
    flipped = []

    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == enemy and (i, j) not in visited:
                component = _find_component(board, (i, j), enemy)
                visited.update(component)

                if _count_liberties(board, component) == 0:
                    for (r, c) in component:
                        board[r][c] = player
                        flipped.append((r, c))
    
    return flipped

def _apply_ganh(board, end, player):
    """ Xử lý gánh """
    ganh_list = GANH_LINES[end]
    flipped = []
    for ((a,b), (c,d)) in ganh_list:
        if board[a][b] == -player and board[c][d] == -player:
            board[a][b] = player
            board[c][d] = player
            flipped.append([(a,b), (c,d)])
    return flipped

def _compute_mo(board, start, player):
    mo = []
    enemy = -player
    for nei in DICT_NEI[start]:
        if board[nei[0]][nei[1]] == enemy:
            for (a,b), (c,d) in GANH_LINES[start]:
                if board[a][b] == player and board[c][d] == player:
                    mo.append((nei, start))
                    break
    return mo


Board = tuple[tuple[int, ...], ...]
Move  = tuple[tuple[int, int], tuple[int, int]]
State = tuple[Board, int, frozenset, int]



def initial_state() -> State:
    board = (
        (+1, +1, +1, +1, +1),
        (+1, 0, 0, 0, +1),
        (+1, 0, 0, 0, -1),
        (-1, 0, 0, 0, -1),
        (-1, -1, -1, -1, -1)
    )
    return (board, +1, frozenset(), 0)

def legal_moves(state) -> list[Move]:
    board, player, mo, move_count = state
    if mo:
        return list(mo)
    moves = []
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == player:
                start = (i, j)
                neighbors = DICT_NEI[(i, j)]
                for nei in neighbors:
                    if board[nei[0]][nei[1]] == 0:
                        moves.append((start, nei))
    return moves

def apply_move(state, move) -> State:
    board, player, mo, move_count = state

    # Mutable board
    b = [list(row) for row in board]
    (si, sj), (ei, ej) = move

    # Move
    b[si][sj] = 0
    b[ei][ej] = player

    # Xử lý gánh
    ganh_flipped = _apply_ganh(b, (ei, ej), player)
    
    # Xử lý vây/chẹt
    vay_flipped = _apply_vay(b, -player)

    # Tính mo cho đối thủ
    if not ganh_flipped and not vay_flipped:
        new_mo = frozenset(_compute_mo(b, (si, sj), player))
    else:
        new_mo = frozenset()

    new_board = tuple(tuple(row) for row in b)
    
    new_state = (new_board, -player, new_mo, move_count + 1)
    return new_state

def terminal(state) -> tuple[bool, float]:
    """ 
    return (is_over, score_for_X)
    - Hết nước đi cho current player -> thua.
    - move_count > MAX_MOVES -> Đếm quân: >8 X thắng, <8 O thắng, =8 hòa.
    - score_for_X ∈ {-1, 0, +1}.
    """

    board, player, mo, move_count = state
    if move_count >= MAX_MOVES:
        X_sum = sum(sum(row) for row in board)
        if X_sum > 0:
            return (True, 1.0)
        elif X_sum < 0:
            return (True, -1.0)
        else:
            return (True, 0.0)
    if not legal_moves(state):
        return (True, -1.0 if player == 1 else 1.0)
    return (False, 0.0)

def zobrist_hash(state) -> int:
    board, player, mo, move_count = state
    h = compute_hash(board)
    if player == -1:
        h ^= _PLAYER2_HASH
    return int(h)

class MutableGame:
    """ Undo-stack based: chạy nhanh hơn tạo immutable state mới mỗi lần. """
    def __init__(self, state=None):
        if state is None:
            state = initial_state()
        self.board = [list(row) for row in state[0]]
        self.player = state[1]
        self.mo = list(state[2])
        self.move_count = state[3]
        # Incremental Zobrist hash
        h = np.uint64(0)
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                v = self.board[i][j]
                p = 0 if v == 0 else (1 if v == 1 else 2)
                h ^= ZOBRIST[i][j][p]
        if self.player == -1:
            h ^= _PLAYER2_HASH
        self._hash = int(h)

    def push(self, move):
        old_player = self.player
        old_mo = self.mo
        old_hash = self._hash

        (si, sj), (ei, ej) = move
        # Save original cell values for correct undo (even with invalid mo moves)
        old_si_val = self.board[si][sj]
        old_ei_val = self.board[ei][ej]

        # Incremental hash: move piece from (si,sj) to (ei,ej)
        piece_p = 1 if old_player == 1 else 2
        h = old_hash
        h ^= int(ZOBRIST[si][sj][piece_p])   # remove piece from start
        h ^= int(ZOBRIST[si][sj][0])           # empty at start
        h ^= int(ZOBRIST[ei][ej][0])           # remove empty from end
        h ^= int(ZOBRIST[ei][ej][piece_p])     # place piece at end

        self.board[si][sj] = 0
        self.board[ei][ej] = old_player

        ganh_flipped = _apply_ganh(self.board, (ei, ej), old_player)
        enemy_piece = 2 if old_player == 1 else 1
        for pair in ganh_flipped:
            for (r, c) in pair:
                h ^= int(ZOBRIST[r][c][enemy_piece])
                h ^= int(ZOBRIST[r][c][piece_p])

        vay_flipped = _apply_vay(self.board, -old_player)
        for (r, c) in vay_flipped:
            h ^= int(ZOBRIST[r][c][enemy_piece])
            h ^= int(ZOBRIST[r][c][piece_p])

        if not ganh_flipped and not vay_flipped:
            self.mo = _compute_mo(self.board, (si, sj), old_player)
        else:
            self.mo = []

        h ^= int(_PLAYER2_HASH)   # flip player bit
        self._hash = h
        self.player = -old_player
        self.move_count += 1

        return (si, sj, old_si_val, ei, ej, old_ei_val, ganh_flipped, vay_flipped, old_mo, old_player, old_hash)

    def pop(self, undo_info):
        si, sj, old_si_val, ei, ej, old_ei_val, ganh_flipped, vay_flipped, old_mo, old_player, old_hash = undo_info

        self.board[ei][ej] = old_ei_val
        self.board[si][sj] = old_si_val

        for pair in ganh_flipped:
            for (r, c) in pair:
                self.board[r][c] = -old_player

        for (r, c) in vay_flipped:
            self.board[r][c] = -old_player

        self.mo = old_mo
        self.player = old_player
        self._hash = old_hash
        self.move_count -= 1

    def push_null(self):
        """Null move for null-move pruning."""
        old_hash, old_mo, old_player = self._hash, self.mo, self.player
        self._hash ^= int(_PLAYER2_HASH)
        self.mo = []
        self.player = -old_player
        self.move_count += 1
        return (old_hash, old_mo, old_player)

    def pop_null(self, null_undo):
        old_hash, old_mo, old_player = null_undo
        self._hash = old_hash
        self.mo = old_mo
        self.player = old_player
        self.move_count -= 1

    def legal_moves(self) -> list[Move]:
        if self.mo:
            return list(self.mo)
        moves = []
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                if self.board[i][j] == self.player:
                    for nei in DICT_NEI[(i, j)]:
                        if self.board[nei[0]][nei[1]] == 0:
                            moves.append(((i, j), nei))
        return moves

    def hash(self) -> int:
        return self._hash

    def terminal(self) -> tuple[bool, float]:
        if self.move_count >= MAX_MOVES:
            X_sum = sum(self.board[i][j] for i in range(BOARD_SIZE) for j in range(BOARD_SIZE))
            if X_sum > 0: return (True, 1.0)
            elif X_sum < 0: return (True, -1.0)
            else: return (True, 0.0)
        if not self.legal_moves():
            return (True, -1.0 if self.player == 1 else 1.0)
        return (False, 0.0)

    def get_state(self) -> State:
        return (tuple(tuple(r) for r in self.board), self.player, frozenset(self.mo), self.move_count)

    def get_current_player(self) -> int:
        return self.player




                
    