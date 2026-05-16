# -*- coding: utf-8 -*-
"""
Created on Thu Apr  8 18:59:30 2021

@author: AZ
"""

from __future__ import annotations

import random
import time
import zlib
from collections import defaultdict
from typing import Any, DefaultDict, Dict, List, Optional, Sequence, Tuple

# --- Kiểu dữ liệu ----------------------------------------------------------
Board = List[List[int]]
Move = Tuple[Tuple[int, int], Tuple[int, int]]
Mo = List[Move]
UndoLog = List[Tuple[int, int, int]]

MAX_SCORE = 10**7
PIECE_VAL = 100
_MOVE_BUDGET_S = 2.75
_MOVE_HARD_CAP_S = 2.60
_DEADLINE_SAFE_MARGIN_S = 0.03
_MOBILITY_WEIGHT = 4
_PRESSURE_WEIGHT = 8

_MOVE_HISTORY: DefaultDict[Move, int] = defaultdict(int)
_KILLERS_BY_DEPTH: Dict[int, List[Move]] = {}

# --- Zobrist + Transposition Table (tối ưu alpha-beta) ---------------------
_TT: Dict[int, Tuple[int, int, int]] = {}
_TT_EXACT, _TT_LOWER, _TT_UPPER = 0, 1, 2
_TT_MAX_ENTRIES = 250_000


def _zobrist_tables() -> Tuple[Any, Any, int]:
    rng = random.Random(0xC0C0CAFE2026)
    # zc[i][j][k]: ô (i,j); k = board[i][j] + 1 ∈ {0,1,2} ↔ {-1,0,1} → đúng 5×5×3.
    zc = [
        [[rng.getrandbits(64) for _ in range(3)] for _ in range(5)]
        for _ in range(5)
    ]
    zs = {1: rng.getrandbits(64), -1: rng.getrandbits(64)}
    zm0 = rng.getrandbits(64)
    return zc, zs, zm0


_ZCELL, _ZSIDE, _ZMO0 = _zobrist_tables()


def _mo_zob_xor(mo: Optional[Mo]) -> int:
    if not mo:
        return _ZMO0
    blob = repr(tuple(sorted(mo))).encode()
    return zlib.adler32(blob) ^ (zlib.crc32(blob) << 1)


def _zobrist_key(board: Board, current: int, mo: Optional[Mo]) -> int:
    h = 0
    for i in range(5):
        for j in range(5):
            h ^= _ZCELL[i][j][board[i][j] + 1]
    h ^= _ZSIDE[current]
    h ^= _mo_zob_xor(mo)
    return h & 0xFFFFFFFFFFFFFFFF


def _tt_store(pk: int, depth: int, value: int, alpha0: int, beta0: int) -> None:
    if len(_TT) >= _TT_MAX_ENTRIES:
        _TT.clear()
    if value <= alpha0:
        fl = _TT_UPPER
    elif value >= beta0:
        fl = _TT_LOWER
    else:
        fl = _TT_EXACT
    old = _TT.get(pk)
    if old is None or depth >= old[0]:
        _TT[pk] = (depth, value, fl)


def _tt_probe(
    pk: int, depth: int, alpha: int, beta: int
) -> Optional[int]:
    te = _TT.get(pk)
    if te is None:
        return None
    sd, val, fl = te
    if sd < depth:
        return None
    if fl == _TT_EXACT:
        return val
    if fl == _TT_LOWER and val >= beta:
        return val
    if fl == _TT_UPPER and val <= alpha:
        return val
    return None


# ===========================================================================
# I. ENGINE CỜ GÁNH (bàn 5×5)
# ===========================================================================

def dict_neighbors() -> dict:
    dict_n = {}
    for i in range(5):
        for j in range(5):
            temp: List[Tuple[int, int]] = []
            if j == 0:
                temp.append((i, j + 1))
            if j == 4:
                temp.append((i, j - 1))
            if 0 < j < 4:
                temp.append((i, j - 1))
                temp.append((i, j + 1))
            if i == 0:
                temp.append((i + 1, j))
            if i == 4:
                temp.append((i - 1, j))
            if 0 < i < 4:
                temp.append((i - 1, j))
                temp.append((i + 1, j))
            if i == j:
                if i == 0:
                    temp.append((i + 1, j + 1))
                elif i == 4:
                    temp.append((i - 1, j - 1))
                else:
                    temp.extend(
                        [(i - 1, j - 1), (i + 1, j + 1), (i + 1, j - 1), (i - 1, j + 1)]
                    )
            elif i + j == 4:
                if i == 0:
                    temp.append((i + 1, j - 1))
                elif i == 4:
                    temp.append((i - 1, j + 1))
                else:
                    temp.extend(
                        [(i - 1, j - 1), (i + 1, j + 1), (i + 1, j - 1), (i - 1, j + 1)]
                    )
            if i == 0 and j == 2:
                temp.extend([(i + 1, j - 1), (i + 1, j + 1)])
            if i == 4 and j == 2:
                temp.extend([(i - 1, j - 1), (i - 1, j + 1)])
            if i == 2 and j == 0:
                temp.extend([(i + 1, j + 1), (i - 1, j + 1)])
            if i == 2 and j == 4:
                temp.extend([(i + 1, j - 1), (i - 1, j - 1)])
            dict_n[(i, j)] = temp
    return dict_n


DICT_NEI = dict_neighbors()


def copy_board(board: Board) -> Board:
    return [row[:] for row in board]


def _restore_board(board: Board, undo: UndoLog) -> None:
    for r, c, prev in reversed(undo):
        board[r][c] = prev


def ngang(board: Board, i: int, j: int, enemy: int) -> List[Tuple[int, int]]:
    ret = []
    if j - 1 >= 0 and j + 1 < 5:
        if board[i][j - 1] == enemy and board[i][j - 1] == board[i][j + 1]:
            ret.extend([(i, j - 1), (i, j + 1)])
    return ret


def doc(board: Board, i: int, j: int, enemy: int) -> List[Tuple[int, int]]:
    ret = []
    if i - 1 >= 0 and i + 1 < 5:
        if board[i + 1][j] == enemy and board[i + 1][j] == board[i - 1][j]:
            ret.extend([(i + 1, j), (i - 1, j)])
    return ret


def cheo_1(board: Board, i: int, j: int, enemy: int) -> List[Tuple[int, int]]:
    ret = []
    if i - 1 >= 0 and i + 1 < 5 and j - 1 >= 0 and j + 1 < 5:
        if board[i + 1][j - 1] == enemy and board[i + 1][j - 1] == board[i - 1][j + 1]:
            ret.extend([(i + 1, j - 1), (i - 1, j + 1)])
    return ret


def cheo_2(board: Board, i: int, j: int, enemy: int) -> List[Tuple[int, int]]:
    ret = []
    if i - 1 >= 0 and i + 1 < 5 and j - 1 >= 0 and j + 1 < 5:
        if board[i + 1][j + 1] == enemy and board[i + 1][j + 1] == board[i - 1][j - 1]:
            ret.extend([(i + 1, j + 1), (i - 1, j - 1)])
    return ret


def ganh(board: Board, i: int, j: int, enemy: int) -> List[Tuple[int, int]]:
    ret: List[Tuple[int, int]] = []
    if (i, j) in [(1, 1), (2, 2), (3, 3), (3, 1), (1, 3)]:
        ret = doc(board, i, j, enemy) + ngang(board, i, j, enemy) + cheo_1(
            board, i, j, enemy
        ) + cheo_2(board, i, j, enemy)
    if (i, j) in [(2, 1), (2, 3), (1, 2), (3, 2)]:
        ret = doc(board, i, j, enemy) + ngang(board, i, j, enemy)
    if (i, j) in [(0, 1), (0, 2), (0, 3), (4, 1), (4, 2), (4, 3)]:
        ret = ngang(board, i, j, enemy)
    if (i, j) in [(1, 0), (2, 0), (3, 0), (1, 4), (2, 4), (3, 4)]:
        ret = doc(board, i, j, enemy)
    return ret


def tim_lien_thong(i: int, j: int, enemy: int, board: Board) -> List[Tuple[int, int]]:
    ret = [(i, j)]
    candidates = list(DICT_NEI[(i, j)])
    idx = 0
    while idx < len(candidates):
        item = candidates[idx]
        idx += 1
        if board[item[0]][item[1]] == enemy and item not in ret:
            ret.append(item)
            for k in DICT_NEI[item]:
                if k not in candidates:
                    candidates.append(k)
    return ret


def thanh_phan_lien_thong(board: Board, enemy: int) -> List[List[Tuple[int, int]]]:
    lien_thong: List[List[Tuple[int, int]]] = []
    for i in range(5):
        for j in range(5):
            if board[i][j] == enemy:
                if any((i, j) in lt for lt in lien_thong):
                    continue
                lien_thong.append(tim_lien_thong(i, j, enemy, board))
    return lien_thong


def tim_khi(
    tplt: Sequence[Sequence[Tuple[int, int]]], board: Board
) -> dict:
    tap_khi = {}
    for i in range(len(tplt)):
        item_set = tplt[i]
        temp = []
        for item in item_set:
            for nei in DICT_NEI[item]:
                if nei not in temp and board[nei[0]][nei[1]] == 0:
                    temp.append(nei)
        tap_khi[i] = len(temp)
    return tap_khi


def chet(board: Board, enemy: int, undo: Optional[UndoLog] = None) -> bool:
    player = -1 * enemy
    tplt = thanh_phan_lien_thong(board, enemy)
    khi = tim_khi(tplt, board)
    ret = False
    for idx in range(len(khi)):
        if khi[idx] == 0:
            ret = True
            for (ii, jj) in tplt[idx]:
                if undo is not None:
                    undo.append((ii, jj, board[ii][jj]))
                board[ii][jj] = player
    return ret


def act_moves(
    mv: Move, player: int, board: Board, undo: Optional[UndoLog] = None
) -> Mo:
    start, end = mv
    if undo is not None:
        undo.append((start[0], start[1], board[start[0]][start[1]]))
    board[start[0]][start[1]] = 0
    if undo is not None:
        undo.append((end[0], end[1], board[end[0]][end[1]]))
    board[end[0]][end[1]] = player
    list_ganh = ganh(board, end[0], end[1], player * -1)
    for item in list_ganh:
        if undo is not None:
            undo.append((item[0], item[1], board[item[0]][item[1]]))
        board[item[0]][item[1]] = player
    ret2 = chet(board, player * -1, undo)
    mo: Mo = []
    if len(list_ganh) == 0 and not ret2:
        for item in DICT_NEI[start]:
            if board[item[0]][item[1]] == -1 * player:
                board_copy = copy_board(board)
                move_temp: Move = (item, start)
                ret_temp = ganh(board_copy, start[0], start[1], player)
                if len(ret_temp) > 0:
                    mo.append(move_temp)
    return mo


def get_valid_moves(board: Board, player: int, mo: Optional[Mo] = None) -> List[Move]:
    re: List[Move] = []
    for i in range(5):
        for j in range(5):
            if board[i][j] == player:
                start = (i, j)
                for item in DICT_NEI[start]:
                    if board[item[0]][item[1]] == 0:
                        re.append((start, item))
    if mo is not None and len(mo) > 0:
        re = [m for m in re if m in mo]
    return re


# --- Đánh giá & sắp thứ tự nước ------------------------------------------------

_CELL_WEIGHT: List[List[int]] = [
    [2, 3, 4, 3, 2],
    [3, 5, 6, 5, 3],
    [4, 6, 8, 6, 4],
    [3, 5, 6, 5, 3],
    [2, 3, 4, 3, 2],
]


def _reset_ordering_state() -> None:
    _MOVE_HISTORY.clear()
    _KILLERS_BY_DEPTH.clear()


def _record_killer(depth: int, mv: Move) -> None:
    lst = _KILLERS_BY_DEPTH.setdefault(depth, [])
    if mv in lst:
        lst.remove(mv)
    lst.insert(0, mv)
    del lst[2:]


def _killer_rank(depth: int, mv: Move) -> int:
    lst = _KILLERS_BY_DEPTH.get(depth, [])
    for idx, km in enumerate(lst[:2]):
        if km == mv:
            return 2 - idx
    return 0


def evaluate_board(board: Board, perspective: int) -> int:
    """
    Heuristic nhẹ O(25): vật chất + ô + đếm ô trống kề quân (proxy mobility / áp lực cục bộ).
    Tránh get_valid_moves ×2 và BFS liên thông mỗi node lá — quá đắt cho iterative deepening.
    """
    enemy = -perspective
    s = 0
    my_adj_empty = 0
    op_adj_empty = 0
    enemy_tight = 0
    for i in range(5):
        for j in range(5):
            v = board[i][j]
            w = _CELL_WEIGHT[i][j]
            if v == perspective:
                s += PIECE_VAL + w
            elif v == enemy:
                s -= PIECE_VAL + w
            if v == 0:
                continue
            adj_empty = sum(
                1 for ni, nj in DICT_NEI[(i, j)] if board[ni][nj] == 0
            )
            if v == perspective:
                my_adj_empty += adj_empty
            else:
                op_adj_empty += adj_empty
                enemy_tight += max(0, 4 - adj_empty)
    s += _MOBILITY_WEIGHT * (my_adj_empty - op_adj_empty)
    s += _PRESSURE_WEIGHT * enemy_tight
    return s


def _quick_ganh_count(board: Board, player: int, mv: Move) -> int:
    """Heuristic ordering: tạm đổi 2 ô rồi khôi phục — không copy cả bàn."""
    start, end = mv
    sr, sc = start
    er, ec = end
    os, oe = board[sr][sc], board[er][ec]
    board[sr][sc] = 0
    board[er][ec] = player
    try:
        return len(ganh(board, er, ec, -player))
    finally:
        board[sr][sc] = os
        board[er][ec] = oe


def _material_delta_on_scratch(scratch: Board, player: int, mv: Move) -> Tuple[int, bool]:
    """Đầy đủ ganh/chet trên bản sao có thể mutate + undo (một ``copy_board`` cho cả vòng)."""
    orig_my = sum(1 for r in scratch for x in r if x == player)
    orig_op = sum(1 for r in scratch for x in r if x == -player)
    undo: UndoLog = []
    act_moves(mv, player, scratch, undo)
    my, op = 0, 0
    for row in scratch:
        for c in row:
            if c == player:
                my += 1
            elif c == -player:
                op += 1
    delta = (my - op) - (orig_my - orig_op)
    sudden = delta != 0
    _restore_board(scratch, undo)
    return delta, sudden


def order_moves(
    board: Board,
    player: int,
    moves: Sequence[Move],
    remaining_depth: int = 0,
) -> List[Move]:
    scored: List[Tuple[int, int, int, int, Move]] = []
    for idx, m in enumerate(moves):
        kr = _killer_rank(remaining_depth, m)
        hist = _MOVE_HISTORY[m]
        gq = _quick_ganh_count(board, player, m)
        scored.append((kr, hist, gq, idx, m))
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    return [x[4] for x in scored]


# ===========================================================================
# II. IDAS + Minimax + Alpha-Beta + TT (Zobrist) + PV — engine chính
# ===========================================================================


def _alphabeta(
    board: Board,
    current: int,
    mo: Optional[Mo],
    depth: int,
    alpha: int,
    beta: int,
    ai_player: int,
    deadline: float,
) -> int:
    if time.perf_counter() > deadline:
        raise TimeoutError()
    alpha0, beta0 = alpha, beta
    pk = _zobrist_key(board, current, mo)
    hit = _tt_probe(pk, depth, alpha, beta)
    if hit is not None:
        return hit

    moves = get_valid_moves(board, current, mo)
    if not moves:
        v = -MAX_SCORE if current == ai_player else MAX_SCORE
        _tt_store(pk, depth, v, alpha0, beta0)
        return v
    if depth == 0:
        v = evaluate_board(board, ai_player)
        _tt_store(pk, depth, v, alpha0, beta0)
        return v

    moves = order_moves(board, current, moves, depth)

    if current == ai_player:
        value = -MAX_SCORE - 1
        for mv in moves:
            undo: UndoLog = []
            nmo = act_moves(mv, current, board, undo)
            try:
                v = _alphabeta(
                    board, -current, nmo, depth - 1, alpha, beta, ai_player, deadline
                )
            finally:
                _restore_board(board, undo)
            value = max(value, v)
            if value > alpha:
                alpha = value
            if alpha >= beta:
                _MOVE_HISTORY[mv] += depth * depth
                _record_killer(depth, mv)
                break
        _tt_store(pk, depth, value, alpha0, beta0)
        return value

    value = MAX_SCORE + 1
    for mv in moves:
        undo = []
        nmo = act_moves(mv, current, board, undo)
        try:
            v = _alphabeta(
                board, -current, nmo, depth - 1, alpha, beta, ai_player, deadline
            )
        finally:
            _restore_board(board, undo)
        value = min(value, v)
        if value < beta:
            beta = value
        if alpha >= beta:
            _MOVE_HISTORY[mv] += depth * depth
            _record_killer(depth, mv)
            break
    _tt_store(pk, depth, value, alpha0, beta0)
    return value


def search_best_move_ab(
    board: Board,
    player: int,
    mo: Optional[Mo],
    max_depth: int,
    deadline: float,
) -> Move:
    moves = get_valid_moves(board, player, mo)
    if not moves:
        raise RuntimeError("Không có nước hợp lệ")
    work = copy_board(board)
    best_move = moves[0]
    # Tránh bắt đầu một depth mới khi không còn đủ thời gian.
    soft_break_window = 0.02
    for d in range(1, max_depth + 1):
        if time.perf_counter() + soft_break_window >= deadline:
            break
        moves = order_moves(work, player, moves, d)
        try:
            local_best: Optional[Move] = None
            local_score = -MAX_SCORE - 1
            alpha = -MAX_SCORE
            beta = MAX_SCORE
            for mv in moves:
                undo: UndoLog = []
                nmo = act_moves(mv, player, work, undo)
                try:
                    sc = _alphabeta(
                        work, -player, nmo, d - 1, alpha, beta, player, deadline
                    )
                finally:
                    _restore_board(work, undo)
                if sc > local_score:
                    local_score = sc
                    local_best = mv
                if local_score > alpha:
                    alpha = local_score
            if local_best is not None:
                best_move = local_best
                moves = [local_best] + [x for x in moves if x != local_best]
        except TimeoutError:
            break
        if time.perf_counter() > deadline:
            break
    return best_move


def _time_plan(remain_time: float, legal_count: int) -> Tuple[float, int, bool]:
    """
    Lập kế hoạch thời gian:
    - giới hạn cứng để tránh sát mốc 3s,
    - giảm độ sâu khi thời gian ít hoặc branching lớn,
    - bật/tắt pre-check bắt quân nhanh.
    """
    rt = max(0.0, float(remain_time))
    if rt <= 1.0:
        budget = min(0.25, rt * 0.70)
        max_depth = 4
        use_capture_probe = False
    elif rt <= 3.0:
        budget = min(0.75, rt * 0.55)
        max_depth = 6
        use_capture_probe = legal_count <= 18
    elif rt <= 8.0:
        budget = min(1.25, rt * 0.45)
        max_depth = 10
        use_capture_probe = legal_count <= 20
    elif rt <= 20.0:
        budget = min(1.90, rt * 0.30)
        max_depth = 14
        use_capture_probe = True
    else:
        budget = min(_MOVE_BUDGET_S, rt * 0.20)
        max_depth = 18
        use_capture_probe = True

    # Ván có nhiều nước hợp lệ -> giảm nhẹ để tránh timeout.
    if legal_count >= 20:
        budget *= 0.88
        max_depth = max(4, max_depth - 2)

    budget = min(budget, _MOVE_HARD_CAP_S)
    budget = max(0.05, budget)
    return budget, max_depth, use_capture_probe


# ===========================================================================
# III. API nộp bài — move(board, player, remain_time)
# ===========================================================================


def move(board, player, remain_time):
    """
    Cờ Gánh — hàm yêu cầu trong đề BTL.

    """
    mo: Optional[Mo] = None
    _reset_ordering_state()
    _TT.clear()
    leg = get_valid_moves(board, player, mo)
    if not leg:
        return ((0, 0), (0, 0))
    t0 = time.perf_counter()
    budget, max_depth, use_capture_probe = _time_plan(float(remain_time), len(leg))
    deadline = t0 + budget - _DEADLINE_SAFE_MARGIN_S
    if deadline <= t0:
        deadline = t0 + 0.01

    if use_capture_probe and len(leg) <= 24:
        scratch = copy_board(board)
        for mv in order_moves(board, player, leg, max_depth):
            if time.perf_counter() >= deadline:
                break
            delta, sudden = _material_delta_on_scratch(scratch, player, mv)
            if sudden and delta > 0:
                return mv

    return search_best_move_ab(board, player, mo, max_depth, deadline)
