import time
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.game import *
from src.game import _apply_ganh, _apply_vay, _find_component, _count_liberties, _compute_mo

BOARD_SIZE = 5

MATE = 10000
CAPTURE_BONUS = 50

#=============== HEURISTIC WEIGHTS ==================
W_MATERIAL       = 100   # piece advantage (dominant)
W_MOBILITY       = 5     # legal move count advantage
W_LIBERTY        = 3     # liberty count advantage
W_LIBERTY_DANGER = -25   # penalty: our groups with ≤1 liberty (at risk)
W_VAY_THREAT     = 60    # reward: opponent groups with ≤1 liberty (capture opportunity)
W_GANH_THREAT    = 25    # our immediate ganh opportunities
W_GANH_RISK      = -25   # opponent immediate ganh opportunities
W_CENTER         = 15    # center control {(1,1),(2,2),(3,3),(3,1),(1,3)}
#====================================================

# LMR (Late Move Reduction) parameters
LMR_MIN_DEPTH = 3   # only apply LMR when depth >= this
LMR_MOVE_IDX  = 4   # start reducing after this many moves (0-indexed)

# Null move pruning
NULL_REDUCE      = 2   # depth reduction for null move
NULL_MIN_DEPTH   = 3   # only apply when depth >= this
NULL_MIN_PIECES  = 3   # don't null-move in very thin endgames


class TranspositionTable:
    EXACT, LOWER, UPPER = 0, 1, 2

    def __init__(self, max_size=500_000):
        self.tt = {}
        self.max_size = max_size

    def probe(self, hash_val):
        return self.tt.get(hash_val, None)

    def store(self, hash_val, depth, score, flag, best_move):
        entry = self.tt.get(hash_val)
        if entry is None or depth >= entry[0]:
            if len(self.tt) >= self.max_size:
                self.tt.clear()
            self.tt[hash_val] = (depth, score, flag, best_move)


class MinimaxAgent:
    def __init__(self, max_time=2.8):
        self.tt = TranspositionTable()
        self.killers = [[None, None] for _ in range(32)]
        self.history = {}
        self.max_time = max_time
        self.deadline = None

    def choose(self, state, remain_time):
        _, _, _, move_count = state
        my_moves_left = max((100 - move_count) // 2, 1)
        self.deadline = time.time() + min(self.max_time, remain_time / my_moves_left)
        game = MutableGame(state)

        legal = legal_moves(state)
        best_move = legal[0]
        prev_score = 0
        for depth in range(1, 20):
            try:
                if depth <= 2:
                    score, mv = self._negamax(game, depth, -MATE, MATE, ply=0)
                else:
                    # Aspiration windows: start narrow, widen on fail
                    delta = 50
                    lo, hi = prev_score - delta, prev_score + delta
                    while True:
                        score, mv = self._negamax(game, depth, lo, hi, ply=0)
                        if score <= lo:
                            lo = max(lo - delta * 2, -MATE)
                            delta *= 2
                        elif score >= hi:
                            hi = min(hi + delta * 2, MATE)
                            delta *= 2
                        else:
                            break
                prev_score = score
                if mv is not None and mv in legal:
                    best_move = mv
                if abs(score) >= MATE - 100:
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
            return score * game.player * MATE, None
        if depth == 0:
            return self._quiescence(game, alpha, beta, ply, max_q_depth=4), None

        # TT probe
        tt_entry = self.tt.probe(game.hash())
        tt_move = None
        if tt_entry and tt_entry[0] >= depth:
            flag = tt_entry[2]
            stored_move = tt_entry[3]
            legal = game.legal_moves()
            move_ok = stored_move is not None and stored_move in legal
            if move_ok:
                if flag == TranspositionTable.EXACT: return tt_entry[1], stored_move
                if flag == TranspositionTable.LOWER and tt_entry[1] >= beta: return tt_entry[1], stored_move
                if flag == TranspositionTable.UPPER and tt_entry[1] <= alpha: return tt_entry[1], stored_move
                tt_move = stored_move
            else:
                if flag == TranspositionTable.LOWER and tt_entry[1] >= beta: return tt_entry[1], None
                if flag == TranspositionTable.UPPER and tt_entry[1] <= alpha: return tt_entry[1], None

        # Null move pruning: skip our turn; if still >= beta, prune
        if (depth >= NULL_MIN_DEPTH and not game.mo and beta < MATE - 100):
            my_pieces = sum(1 for i in range(BOARD_SIZE) for j in range(BOARD_SIZE)
                            if game.board[i][j] == game.player)
            if my_pieces >= NULL_MIN_PIECES:
                null_undo = game.push_null()
                null_score, _ = self._negamax(game, depth - 1 - NULL_REDUCE, -beta, -beta + 1, ply + 1)
                null_score = -null_score
                game.pop_null(null_undo)
                if null_score >= beta:
                    return null_score, None

        moves, capture_set = self._order_moves(game.legal_moves(), tt_move, ply, game)

        best_score = -MATE
        best_move = moves[0]

        for i, mv in enumerate(moves):
            is_capture = mv in capture_set
            is_killer  = mv in self.killers[ply]
            reduce = (depth >= LMR_MIN_DEPTH and i >= LMR_MOVE_IDX
                      and not is_capture and not is_killer)

            undo = game.push(mv)

            if i == 0:
                # PVS: first (best-ordered) move gets full window, full depth
                score, _ = self._negamax(game, depth - 1, -beta, -alpha, ply + 1)
                score = -score
            else:
                # Null-window search (PVS), with optional LMR depth reduction
                lmr_depth = depth - 1 - (1 if reduce else 0)
                score, _ = self._negamax(game, lmr_depth, -alpha - 1, -alpha, ply + 1)
                score = -score
                # Failed high → re-search at full depth with full window
                if score > alpha:
                    score, _ = self._negamax(game, depth - 1, -beta, -alpha, ply + 1)
                    score = -score

            game.pop(undo)

            if score > best_score:
                best_score = score
                best_move = mv

            alpha = max(alpha, score)
            if alpha >= beta:
                if not is_capture:
                    self._update_killer(mv, ply)
                    self.history[mv] = self.history.get(mv, 0) + depth ** 2
                break

        flag = (TranspositionTable.EXACT if alpha_orig < best_score < beta
                else TranspositionTable.LOWER if best_score >= beta
                else TranspositionTable.UPPER)
        self.tt.store(game.hash(), depth, best_score, flag, best_move)

        return best_score, best_move

    def _quiescence(self, game, alpha, beta, ply, max_q_depth):
        stand = self._evaluate(game)
        if stand >= beta:
            return beta
        alpha = max(alpha, stand)
        if max_q_depth == 0:
            return alpha

        for mv in self._capture_moves(game):
            undo = game.push(mv)
            score = -self._quiescence(game, -beta, -alpha, ply + 1, max_q_depth - 1)
            game.pop(undo)

            if score >= beta:
                return beta
            alpha = max(alpha, score)

        return alpha

    def _evaluate(self, game):
        board, player = game.board, game.player

        # Material + fast mobility (no state-tuple creation)
        my_count = opp_count = my_mob = opp_mob = 0
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                v = board[i][j]
                if v == player:
                    my_count += 1
                    for ni, nj in DICT_NEI[(i, j)]:
                        if board[ni][nj] == 0:
                            my_mob += 1
                elif v == -player:
                    opp_count += 1
                    for ni, nj in DICT_NEI[(i, j)]:
                        if board[ni][nj] == 0:
                            opp_mob += 1

        # If current player is in mo, their real mobility = len(mo)
        if game.mo:
            my_mob = len(game.mo)

        # Compute all_components ONCE per player
        my_comps  = all_components(board, player)
        opp_comps = all_components(board, -player)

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

        center   = center_control(board, player) - center_control(board, -player)
        my_ganh  = ganh_available(board, player)
        opp_ganh = ganh_available(board, -player)

        return (W_MATERIAL       * (my_count - opp_count)
              + W_MOBILITY       * (my_mob - opp_mob)
              + W_LIBERTY        * (my_libs - opp_libs)
              + W_LIBERTY_DANGER * my_atari
              + W_VAY_THREAT     * opp_atari
              + W_CENTER         * center
              + W_GANH_THREAT    * my_ganh
              + W_GANH_RISK      * opp_ganh)

    def _order_moves(self, moves, tt_move, ply, game):
        """Order: tt_move → captures (most pieces first) → killers → history → rest.
        Returns (sorted_moves, capture_set) — capture_set reused for LMR."""
        capture_set = set()
        scores = {}

        for mv in moves:
            if mv == tt_move:
                scores[mv] = 10000
                continue

            b = [row[:] for row in game.board]
            (si, sj), (ei, ej) = mv
            b[si][sj] = 0
            b[ei][ej] = game.player
            ganh = _apply_ganh(b, (ei, ej), game.player)
            vay  = _apply_vay(b, -game.player)

            if ganh or vay:
                capture_set.add(mv)
                captured = len(ganh) * 2 + len(vay)
                scores[mv] = CAPTURE_BONUS + captured
            elif mv in self.killers[ply]:
                scores[mv] = 30
            else:
                scores[mv] = self.history.get(mv, 0)

        return sorted(moves, key=lambda m: scores.get(m, 0), reverse=True), capture_set

    def _update_killer(self, mv, ply):
        if mv not in self.killers[ply]:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = mv

    def _capture_moves(self, game):
        result = []
        for mv in game.legal_moves():
            b = [row[:] for row in game.board]
            (si, sj), (ei, ej) = mv
            b[si][sj] = 0
            b[ei][ej] = game.player
            if _apply_ganh(b, (ei, ej), game.player) or _apply_vay(b, -game.player):
                result.append(mv)
        return result


def count_chess(board, player):
    return sum(board[i][j] == player for i in range(BOARD_SIZE) for j in range(BOARD_SIZE))

def mobility(board, player, mo):
    state = (tuple(tuple(row) for row in board), player, frozenset(mo), 0)
    return len(legal_moves(state))

def all_components(board, player):
    visited = set()
    components = []
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == player and (i, j) not in visited:
                comp = _find_component(board, (i, j), player)
                visited.update(comp)
                components.append(comp)
    return components

def sum_liberties(board, player):
    return sum(_count_liberties(board, comp) for comp in all_components(board, player))

def component_nearly_captured(board, player):
    return sum(1 for comp in all_components(board, player)
               if _count_liberties(board, comp) <= 1)

def center_control(board, player):
    CENTER = [(1, 1), (2, 2), (3, 3), (3, 1), (1, 3)]
    return sum(1 for r, c in CENTER if board[r][c] == player)

def ganh_available(board, player):
    count = 0
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == player:
                for nei in DICT_NEI[(i, j)]:
                    if board[nei[0]][nei[1]] == 0:
                        for (a, b), (c, d) in GANH_LINES[nei]:
                            if board[a][b] == -player and board[c][d] == -player:
                                count += 1
                                break
    return count
