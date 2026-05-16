# MSSV: 2311997 - 2311805 - 2313488
# Co Ganh AI — Minimax
# v2: Minimax with conservative safety fixes
# Entry point: move(board, player, remain_time)

import time
import numpy as np

# ==============================================================================
# GAME ENGINE
# ==============================================================================

_BOARD_SIZE = 5
_MAX_MOVES = 100


def _dict_neighbors():
    dict_n = {}
    for i in range(5):
        for j in range(5):
            temp = []
            if j == 0:
                temp.append((i, j + 1))
            if j == 4:
                temp.append((i, j - 1))
            if j > 0 and j < 4:
                temp.append((i, j - 1))
                temp.append((i, j + 1))
            if i == 0:
                temp.append((i + 1, j))
            if i == 4:
                temp.append((i - 1, j))
            if i > 0 and i < 4:
                temp.append((i - 1, j))
                temp.append((i + 1, j))
            if i == j:
                if i == 0:
                    temp.append((i + 1, j + 1))
                elif i == 4:
                    temp.append((i - 1, j - 1))
                else:
                    temp.append((i - 1, j - 1))
                    temp.append((i + 1, j + 1))
                    temp.append((i + 1, j - 1))
                    temp.append((i - 1, j + 1))
            elif i + j == 4:
                if i == 0:
                    temp.append((i + 1, j - 1))
                elif i == 4:
                    temp.append((i - 1, j + 1))
                else:
                    temp.append((i - 1, j - 1))
                    temp.append((i + 1, j + 1))
                    temp.append((i + 1, j - 1))
                    temp.append((i - 1, j + 1))
            if i == 0 and j == 2:
                temp.append((i + 1, j - 1))
                temp.append((i + 1, j + 1))
            if i == 4 and j == 2:
                temp.append((i - 1, j - 1))
                temp.append((i - 1, j + 1))
            if i == 2 and j == 0:
                temp.append((i + 1, j + 1))
                temp.append((i - 1, j + 1))
            if i == 2 and j == 4:
                temp.append((i + 1, j - 1))
                temp.append((i - 1, j - 1))
            dict_n[(i, j)] = temp
    return dict_n


_DICT_NEI = _dict_neighbors()


def _build_ganh_lines():
    result = {}
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            pairs = []
            neighbors = _DICT_NEI[(i, j)]
            for ni in range(len(neighbors)):
                for nj in range(ni + 1, len(neighbors)):
                    a, b = neighbors[ni]
                    c, d = neighbors[nj]
                    if (a + c == 2 * i) and (b + d == 2 * j):
                        pairs.append(((a, b), (c, d)))
            result[(i, j)] = pairs
    return result


_GANH_LINES = _build_ganh_lines()

_rng = np.random.default_rng(seed=42)
_ZOBRIST = _rng.integers(0, 2**64, size=(5, 5, 3), dtype=np.uint64)
_PLAYER2_HASH = _rng.integers(0, 2**64, dtype=np.uint64)

_INITIAL_BOARD_TUPLE = (
    (+1, +1, +1, +1, +1),
    (+1,  0,  0,  0, +1),
    (+1,  0,  0,  0, -1),
    (-1,  0,  0,  0, -1),
    (-1, -1, -1, -1, -1),
)


def _compute_hash_board(board):
    h = np.uint64(0)
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            v = board[i][j]
            piece = 0 if v == 0 else (1 if v == 1 else 2)
            h ^= _ZOBRIST[i][j][piece]
    return h


def _find_component(board, start, player):
    component = [start]
    candidates = list(_DICT_NEI[start])
    for cell in candidates:
        r, c = cell
        if board[r][c] == player and cell not in component:
            component.append(cell)
            for nb in _DICT_NEI[cell]:
                if nb not in candidates:
                    candidates.append(nb)
    return component


def _count_liberties(board, component):
    liberties = set()
    for (r, c) in component:
        for (nr, nc) in _DICT_NEI[(r, c)]:
            if board[nr][nc] == 0:
                liberties.add((nr, nc))
    return len(liberties)


def _apply_vay(board, enemy):
    player = -enemy
    visited = set()
    flipped = []
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            if board[i][j] == enemy and (i, j) not in visited:
                component = _find_component(board, (i, j), enemy)
                visited.update(component)
                if _count_liberties(board, component) == 0:
                    for (r, c) in component:
                        board[r][c] = player
                        flipped.append((r, c))
    return flipped


def _apply_ganh(board, end, player):
    flipped = []
    for ((a, b), (c, d)) in _GANH_LINES[end]:
        if board[a][b] == -player and board[c][d] == -player:
            board[a][b] = player
            board[c][d] = player
            flipped.append(((a, b), (c, d)))
    return flipped


def _compute_mo(board, start, player):
    mo = []
    enemy = -player
    for nei in _DICT_NEI[start]:
        if board[nei[0]][nei[1]] == enemy:
            for (a, b), (c, d) in _GANH_LINES[start]:
                if board[a][b] == player and board[c][d] == player:
                    mo.append((nei, start))
                    break
    return mo


def _legal_moves(state):
    board, player, mo, move_count = state
    if mo:
        return list(mo)
    moves = []
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            if board[i][j] == player:
                start = (i, j)
                for nei in _DICT_NEI[(i, j)]:
                    if board[nei[0]][nei[1]] == 0:
                        moves.append((start, nei))
    return moves


def _apply_move(state, move):
    board, player, mo, move_count = state
    b = [list(row) for row in board]
    (si, sj), (ei, ej) = move
    b[si][sj] = 0
    b[ei][ej] = player
    ganh_flipped = _apply_ganh(b, (ei, ej), player)
    vay_flipped = _apply_vay(b, -player)
    if not ganh_flipped and not vay_flipped:
        new_mo = frozenset(_compute_mo(b, (si, sj), player))
    else:
        new_mo = frozenset()
    new_board = tuple(tuple(row) for row in b)
    return (new_board, -player, new_mo, move_count + 1)


def _terminal(state):
    board, player, mo, move_count = state
    if move_count >= _MAX_MOVES:
        X_sum = sum(cell for row in board for cell in row)
        if X_sum > 0:
            return (True, 1.0)
        elif X_sum < 0:
            return (True, -1.0)
        else:
            return (True, 0.0)
    if not _legal_moves(state):
        return (True, -1.0 if player == 1 else 1.0)
    return (False, 0.0)


def _zobrist_hash(state):
    h = _compute_hash_board(state[0])
    if state[1] == -1:
        h ^= _PLAYER2_HASH
    return int(h)


class _MutableGame:
    def __init__(self, state):
        self.board = [list(row) for row in state[0]]
        self.player = state[1]
        self.mo = list(state[2])
        self.move_count = state[3]
        # Incremental Zobrist hash
        h = np.uint64(0)
        for i in range(_BOARD_SIZE):
            for j in range(_BOARD_SIZE):
                v = self.board[i][j]
                p = 0 if v == 0 else (1 if v == 1 else 2)
                h ^= _ZOBRIST[i][j][p]
        if self.player == -1:
            h ^= _PLAYER2_HASH
        self._hash = int(h)

    def push(self, move):
        old_player = self.player
        old_mo = self.mo
        old_hash = self._hash

        (si, sj), (ei, ej) = move
        old_si_val = self.board[si][sj]
        old_ei_val = self.board[ei][ej]

        piece_p = 1 if old_player == 1 else 2
        h = old_hash
        h ^= int(_ZOBRIST[si][sj][piece_p])
        h ^= int(_ZOBRIST[si][sj][0])
        h ^= int(_ZOBRIST[ei][ej][0])
        h ^= int(_ZOBRIST[ei][ej][piece_p])

        self.board[si][sj] = 0
        self.board[ei][ej] = old_player

        ganh = _apply_ganh(self.board, (ei, ej), old_player)
        enemy_piece = 2 if old_player == 1 else 1
        for pair in ganh:
            for (r, c) in pair:
                h ^= int(_ZOBRIST[r][c][enemy_piece])
                h ^= int(_ZOBRIST[r][c][piece_p])

        vay = _apply_vay(self.board, -old_player)
        for (r, c) in vay:
            h ^= int(_ZOBRIST[r][c][enemy_piece])
            h ^= int(_ZOBRIST[r][c][piece_p])

        self.mo = [] if (ganh or vay) else _compute_mo(self.board, (si, sj), old_player)

        h ^= int(_PLAYER2_HASH)
        self._hash = h
        self.player = -old_player
        self.move_count += 1

        return (si, sj, old_si_val, ei, ej, old_ei_val, ganh, vay, old_mo, old_player, old_hash)

    def pop(self, undo):
        si, sj, old_si_val, ei, ej, old_ei_val, ganh, vay, old_mo, old_player, old_hash = undo

        self.board[ei][ej] = old_ei_val
        self.board[si][sj] = old_si_val

        for pair in ganh:
            for (r, c) in pair:
                self.board[r][c] = -old_player

        for (r, c) in vay:
            self.board[r][c] = -old_player

        self.mo = old_mo
        self.player = old_player
        self._hash = old_hash
        self.move_count -= 1

    def push_null(self):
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

    def legal_moves(self):
        if self.mo:
            return list(self.mo)
        moves = []
        for i in range(_BOARD_SIZE):
            for j in range(_BOARD_SIZE):
                if self.board[i][j] == self.player:
                    for nei in _DICT_NEI[(i, j)]:
                        if self.board[nei[0]][nei[1]] == 0:
                            moves.append(((i, j), nei))
        return moves

    def hash(self):
        return self._hash

    def terminal(self):
        if self.move_count >= _MAX_MOVES:
            X_sum = sum(self.board[i][j] for i in range(_BOARD_SIZE) for j in range(_BOARD_SIZE))
            if X_sum > 0: return (True, 1.0)
            elif X_sum < 0: return (True, -1.0)
            else: return (True, 0.0)
        if not self.legal_moves():
            return (True, -1.0 if self.player == 1 else 1.0)
        return (False, 0.0)

    def get_state(self):
        return (tuple(tuple(r) for r in self.board),
                self.player, frozenset(self.mo), self.move_count)

    def get_current_player(self):
        return self.player


# ==============================================================================
# MINIMAX
# ==============================================================================

_MATE = 10000
_W_MATERIAL       = 100
_W_MOBILITY       = 5
_W_LIBERTY        = 3
_W_LIBERTY_DANGER = -25
_W_VAY_THREAT     = 60
_W_GANH_THREAT    = 25
_W_GANH_RISK      = -25
_W_CENTER         = 15
_CENTER_CELLS = [(1, 1), (2, 2), (3, 3), (3, 1), (1, 3)]

_LMR_MIN_DEPTH = 3
_LMR_MOVE_IDX  = 4

_NULL_REDUCE     = 2
_NULL_MIN_DEPTH  = 3
_NULL_MIN_PIECES = 3


class _TT:
    EXACT, LOWER, UPPER = 0, 1, 2

    def __init__(self, max_size=300_000):
        self.tt = {}
        self.max_size = max_size

    def probe(self, h):
        return self.tt.get(h)

    def store(self, h, depth, score, flag, mv):
        e = self.tt.get(h)
        if e is None or depth >= e[0]:
            if len(self.tt) >= self.max_size:
                self.tt.clear()
            self.tt[h] = (depth, score, flag, mv)


class _MinimaxAgent:
    def __init__(self, max_time=2.5):
        self.tt = _TT()
        self.killers = [[None, None] for _ in range(32)]
        self.history = {}
        self.max_time = max_time
        self.deadline = None

    def choose(self, state, remain_time):
        _, _, _, move_count = state
        my_moves_left = max((100 - move_count) // 2, 1)
        self.deadline = time.time() + min(self.max_time, remain_time / my_moves_left)
        game = _MutableGame(state)
        moves = game.legal_moves()
        if not moves:
            return None
        best_move = moves[0]
        prev_score = 0
        for depth in range(1, 20):
            try:
                if depth <= 2:
                    score, mv = self._negamax(game, depth, -_MATE, _MATE, ply=0)
                else:
                    delta = 50
                    lo, hi = prev_score - delta, prev_score + delta
                    while True:
                        score, mv = self._negamax(game, depth, lo, hi, ply=0)
                        if score <= lo:
                            lo = max(lo - delta * 2, -_MATE)
                            delta *= 2
                        elif score >= hi:
                            hi = min(hi + delta * 2, _MATE)
                            delta *= 2
                        else:
                            break
                prev_score = score
                if mv is not None and mv in moves:
                    best_move = mv
                if abs(score) >= _MATE - 100:
                    break
            except TimeoutError:
                break
        return best_move

    def _negamax(self, game, depth, alpha, beta, ply):
        alpha_orig = alpha
        if time.time() > self.deadline:
            raise TimeoutError()
        is_over, score = game.terminal()
        if is_over:
            return score * game.player * _MATE, None
        if depth == 0:
            return self._qsearch(game, alpha, beta, 4), None
        tt = self.tt.probe(game.hash())
        tt_move = None
        if tt and tt[0] >= depth:
            stored_mv = tt[3]
            legal = game.legal_moves()
            mv_ok = stored_mv is not None and stored_mv in legal
            if mv_ok:
                if tt[2] == _TT.EXACT:
                    return tt[1], stored_mv
                if tt[2] == _TT.LOWER and tt[1] >= beta:
                    return tt[1], stored_mv
                if tt[2] == _TT.UPPER and tt[1] <= alpha:
                    return tt[1], stored_mv
                tt_move = stored_mv
            else:
                if tt[2] == _TT.LOWER and tt[1] >= beta:
                    return tt[1], None
                if tt[2] == _TT.UPPER and tt[1] <= alpha:
                    return tt[1], None
        # Null move pruning
        if (depth >= _NULL_MIN_DEPTH and not game.mo and beta < _MATE - 100):
            my_pieces = sum(1 for i in range(_BOARD_SIZE) for j in range(_BOARD_SIZE)
                            if game.board[i][j] == game.player)
            if my_pieces >= _NULL_MIN_PIECES:
                null_undo = game.push_null()
                null_score, _ = self._negamax(game, depth - 1 - _NULL_REDUCE, -beta, -beta + 1, ply + 1)
                null_score = -null_score
                game.pop_null(null_undo)
                if null_score >= beta:
                    return null_score, None

        moves, capture_set = self._order(game.legal_moves(), tt_move, ply, game)
        best_score, best_move = -_MATE, moves[0]
        for i, mv in enumerate(moves):
            is_capture = mv in capture_set
            is_killer  = mv in self.killers[ply]
            reduce = (depth >= _LMR_MIN_DEPTH and i >= _LMR_MOVE_IDX
                      and not is_capture and not is_killer)
            undo = game.push(mv)
            if i == 0:
                s, _ = self._negamax(game, depth - 1, -beta, -alpha, ply + 1)
                s = -s
            else:
                lmr_depth = depth - 1 - (1 if reduce else 0)
                s, _ = self._negamax(game, lmr_depth, -alpha - 1, -alpha, ply + 1)
                s = -s
                if s > alpha:
                    s, _ = self._negamax(game, depth - 1, -beta, -alpha, ply + 1)
                    s = -s
            game.pop(undo)
            if s > best_score:
                best_score, best_move = s, mv
            alpha = max(alpha, s)
            if alpha >= beta:
                if not is_capture:
                    self._update_killer(mv, ply)
                    self.history[mv] = self.history.get(mv, 0) + depth ** 2
                break
        flag = (_TT.EXACT if alpha_orig < best_score < beta
                else (_TT.LOWER if best_score >= beta else _TT.UPPER))
        self.tt.store(game.hash(), depth, best_score, flag, best_move)
        return best_score, best_move

    def _qsearch(self, game, alpha, beta, max_d):
        stand = self._eval(game)
        if stand >= beta:
            return beta
        alpha = max(alpha, stand)
        if max_d == 0:
            return alpha
        for mv in self._captures(game):
            undo = game.push(mv)
            s = -self._qsearch(game, -beta, -alpha, max_d - 1)
            game.pop(undo)
            if s >= beta:
                return beta
            alpha = max(alpha, s)
        return alpha

    def _eval(self, game):
        board, player = game.board, game.player

        # Material + fast mobility (no state-tuple creation)
        my_count = opp_count = my_mob = opp_mob = 0
        for i in range(_BOARD_SIZE):
            for j in range(_BOARD_SIZE):
                v = board[i][j]
                if v == player:
                    my_count += 1
                    for ni, nj in _DICT_NEI[(i, j)]:
                        if board[ni][nj] == 0:
                            my_mob += 1
                elif v == -player:
                    opp_count += 1
                    for ni, nj in _DICT_NEI[(i, j)]:
                        if board[ni][nj] == 0:
                            opp_mob += 1

        if game.mo:
            my_mob = len(game.mo)

        # Compute components ONCE per player
        my_comps  = _mm_all_comps(board, player)
        opp_comps = _mm_all_comps(board, -player)
        my_libs = my_atari = 0
        for comp in my_comps:
            l = _count_liberties(board, comp)
            my_libs += l
            if l <= 1:
                my_atari += 1
        opp_libs = opp_atari = 0
        for comp in opp_comps:
            l = _count_liberties(board, comp)
            opp_libs += l
            if l <= 1:
                opp_atari += 1

        ctr = _mm_center(board, player) - _mm_center(board, -player)
        gt  = _mm_ganh_avail(board, player)
        gr  = _mm_ganh_avail(board, -player)
        return (
            _W_MATERIAL       * (my_count - opp_count)
            + _W_MOBILITY       * (my_mob - opp_mob)
            + _W_LIBERTY        * (my_libs - opp_libs)
            + _W_LIBERTY_DANGER * my_atari
            + _W_VAY_THREAT     * opp_atari
            + _W_CENTER         * ctr
            + _W_GANH_THREAT    * gt
            + _W_GANH_RISK      * gr
        )

    def _order(self, moves, tt_mv, ply, game):
        capture_set = set()
        scores = {}
        for mv in moves:
            if mv == tt_mv:
                scores[mv] = 10000
                continue
            b = [row[:] for row in game.board]
            (si, sj), (ei, ej) = mv
            b[si][sj] = 0
            b[ei][ej] = game.player
            g = _apply_ganh(b, (ei, ej), game.player)
            v = _apply_vay(b, -game.player)
            if g or v:
                capture_set.add(mv)
                scores[mv] = 500 + len(g) * 2 + len(v)
            elif mv in self.killers[ply]:
                scores[mv] = 30
            else:
                scores[mv] = self.history.get(mv, 0)
        return sorted(moves, key=lambda m: scores.get(m, 0), reverse=True), capture_set

    def _update_killer(self, mv, ply):
        if mv not in self.killers[ply]:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = mv

    def _captures(self, game):
        result = []
        for mv in game.legal_moves():
            b = [row[:] for row in game.board]
            (si, sj), (ei, ej) = mv
            b[si][sj] = 0
            b[ei][ej] = game.player
            if _apply_ganh(b, (ei, ej), game.player) or _apply_vay(b, -game.player):
                result.append(mv)
        return result


def _mm_count(board, player):
    return sum(board[i][j] == player for i in range(_BOARD_SIZE) for j in range(_BOARD_SIZE))


def _mm_mobility(board, player, mo):
    state = (tuple(tuple(row) for row in board), player, frozenset(mo), 0)
    return len(_legal_moves(state))


def _mm_all_comps(board, player):
    visited, comps = set(), []
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            if board[i][j] == player and (i, j) not in visited:
                comp = _find_component(board, (i, j), player)
                visited.update(comp)
                comps.append(comp)
    return comps


def _mm_sum_lib(board, player):
    return sum(_count_liberties(board, c) for c in _mm_all_comps(board, player))


def _mm_danger(board, player):
    return sum(1 for c in _mm_all_comps(board, player) if _count_liberties(board, c) <= 1)


def _mm_center(board, player):
    return sum(1 for r, c in _CENTER_CELLS if board[r][c] == player)


def _mm_ganh_avail(board, player):
    count = 0
    for i in range(_BOARD_SIZE):
        for j in range(_BOARD_SIZE):
            if board[i][j] == player:
                for nei in _DICT_NEI[(i, j)]:
                    if board[nei[0]][nei[1]] == 0:
                        for (a, b), (c, d) in _GANH_LINES[nei]:
                            if board[a][b] == -player and board[c][d] == -player:
                                count += 1
                                break
    return count


# ==============================================================================
# MODULE STATE & HELPERS
# ==============================================================================

_last_board = None       # list-of-lists after our last move was applied
_move_count = 0          # approximate total move count in current game
_minimax_obj = None


def _get_minimax():
    global _minimax_obj
    if _minimax_obj is None:
        _minimax_obj = _MinimaxAgent(max_time=2.5)
    return _minimax_obj


def _is_initial_board(board):
    for i in range(5):
        for j in range(5):
            if board[i][j] != _INITIAL_BOARD_TUPLE[i][j]:
                return False
    return True


def _is_valid_single_move_transition(prev_board, curr_board, opponent):
    """Return (is_valid, start_cell, end_cell).
    A valid single-move transition has exactly one cell where opponent piece
    disappeared (start) and exactly one where it appeared (end).
    Ganh/vay only flip opponent→player, never create/destroy pieces."""
    starts = []
    ends = []
    for i in range(5):
        for j in range(5):
            pv, cv = prev_board[i][j], curr_board[i][j]
            if pv == opponent and cv == 0:
                starts.append((i, j))
            elif pv == 0 and cv == opponent:
                ends.append((i, j))
    if len(starts) == 1 and len(ends) == 1:
        return True, starts[0], ends[0]
    return False, None, None


def _reconstruct_mo(prev_board, curr_board, player):
    """Infer mo for `player` by analysing what the opponent did since prev_board.
    Returns frozenset() if the transition is not a valid single move."""
    opponent = -player
    valid, start_cell, end_cell = _is_valid_single_move_transition(prev_board, curr_board, opponent)
    if not valid:
        return frozenset()
    # Simulate opponent's move to check for ganh/vay
    b = [list(row) for row in prev_board]
    b[start_cell[0]][start_cell[1]] = 0
    b[end_cell[0]][end_cell[1]] = opponent
    ganh = _apply_ganh(b, end_cell, opponent)
    vay = _apply_vay(b, player)
    if ganh or vay:
        return frozenset()
    return frozenset(_compute_mo(b, start_cell, opponent))


def _board_to_tuple(board):
    return tuple(tuple(int(cell) for cell in row) for row in board)


def _new_game(player):
    global _last_board, _move_count
    _last_board = [list(row) for row in _INITIAL_BOARD_TUPLE]
    _move_count = 0 if player == 1 else 1


# ==============================================================================
# ENTRY POINT
# ==============================================================================

def move(board, player, remain_time):
    global _last_board, _move_count

    if _is_initial_board(board):
        _new_game(player)
        mo = frozenset()
    elif _last_board is None:
        _last_board = [list(row) for row in _INITIAL_BOARD_TUPLE]
        _move_count = 1
        mo = _reconstruct_mo(_last_board, board, player)
    elif _is_valid_single_move_transition(_last_board, board, -player)[0]:
        mo = _reconstruct_mo(_last_board, board, player)
    elif _is_valid_single_move_transition(_INITIAL_BOARD_TUPLE, board, -player)[0]:
        _last_board = [list(row) for row in _INITIAL_BOARD_TUPLE]
        _move_count = 1
        mo = _reconstruct_mo(_last_board, board, player)
    else:
        _new_game(player)
        mo = frozenset()

    board_tuple = _board_to_tuple(board)
    state = (board_tuple, player, mo, _move_count)

    legal = _legal_moves(state)
    if not legal:
        basic = [((i, j), nei)
                 for i in range(5) for j in range(5)
                 if board[i][j] == player
                 for nei in _DICT_NEI[(i, j)]
                 if board[nei[0]][nei[1]] == 0]
        if basic:
            return basic[0]
        return None

    if remain_time <= 0.3:
        chosen_move = legal[0]
    else:
        mm = _get_minimax()
        chosen_move = mm.choose(state, remain_time)
        if chosen_move is None:
            chosen_move = legal[0]

    if chosen_move not in legal:
        chosen_move = legal[0]

    new_state = _apply_move(state, chosen_move)
    _last_board = [list(row) for row in new_state[0]]
    _move_count += 2

    return chosen_move
