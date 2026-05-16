# -*- coding: utf-8 -*-
"""
Created on Thu Apr  8 18:59:30 2021

@author: AZ
"""

from __future__ import annotations

import random
import time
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
_SAFETY_WEIGHT = 7
_ISOLATION_WEIGHT = 6
_TACTICAL_EMPTY_WEIGHT = 10
_ONE_PLY_SWING_WEIGHT = 16
_ONE_PLY_SCAN_LIMIT = 8
_USE_HEAVY_EVAL = True

_MOVE_HISTORY: DefaultDict[Move, int] = defaultdict(int)
_KILLERS_BY_DEPTH: Dict[int, List[Move]] = {}

# Bộ nhớ trạng thái giữa các lần gọi move() để suy luận luật "mở" (mo).
_LAST_PLAYER: Optional[int] = None
_LAST_AFTER_OUR_MOVE: Optional[Board] = None
_LAST_EXPECTED_OPP_MO: Optional[Mo] = None
_LAST_SEEN_BOARD: Optional[Board] = None
_LAST_SEEN_PLAYER: Optional[int] = None

_INITIAL_BOARD: Board = [
    [+1, +1, +1, +1, +1],
    [+1, 0, 0, 0, +1],
    [+1, 0, 0, 0, -1],
    [-1, 0, 0, 0, -1],
    [-1, -1, -1, -1, -1],
]

# --- Zobrist + Transposition Table (tối ưu alpha-beta) ---------------------
_TT: Dict[int, Tuple[int, int, int]] = {}
_TT_EXACT, _TT_LOWER, _TT_UPPER = 0, 1, 2
_TT_MAX_ENTRIES = 250_000
_LEAF_TACTICAL_CANDIDATES = 6


def _zobrist_tables() -> Tuple[Any, Any, int, Dict[Move, int]]:
    rng = random.Random(0xC0C0CAFE2026)
    # zc[i][j][k]: ô (i,j); k = board[i][j] + 1 ∈ {0,1,2} ↔ {-1,0,1} → đúng 5×5×3.
    zc = [
        [[rng.getrandbits(64) for _ in range(3)] for _ in range(5)]
        for _ in range(5)
    ]
    zs = {1: rng.getrandbits(64), -1: rng.getrandbits(64)}
    zm0 = rng.getrandbits(64)
    zmv: Dict[Move, int] = {}
    for start, nei in DICT_NEI.items():
        for end in nei:
            zmv[(start, end)] = rng.getrandbits(64)
    return zc, zs, zm0, zmv


def _mo_zob_xor(mo: Optional[Mo]) -> int:
    if not mo:
        return _ZMO0
    # XOR là giao hoán -> không cần sort/repr/CRC; nhẹ hơn rõ ở mỗi node.
    h = _ZMO0
    for mv in mo:
        h ^= _ZMOVE.get(mv, 0x9E3779B97F4A7C15)
    return h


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
_ZCELL, _ZSIDE, _ZMO0, _ZMOVE = _zobrist_tables()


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


def _decay_ordering_state() -> None:
    """
    Giảm dần lịch sử cũ để giữ lợi ích tích lũy giữa các lượt
    nhưng tránh bias quá lâu từ các thế cờ trước.
    """
    stale = []
    for mv, sc in _MOVE_HISTORY.items():
        ns = sc // 2
        if ns <= 0:
            stale.append(mv)
        else:
            _MOVE_HISTORY[mv] = ns
    for mv in stale:
        del _MOVE_HISTORY[mv]


def _reset_all_search_state() -> None:
    global _LAST_PLAYER, _LAST_AFTER_OUR_MOVE, _LAST_EXPECTED_OPP_MO
    global _LAST_SEEN_BOARD, _LAST_SEEN_PLAYER
    _LAST_PLAYER = None
    _LAST_AFTER_OUR_MOVE = None
    _LAST_EXPECTED_OPP_MO = None
    _LAST_SEEN_BOARD = None
    _LAST_SEEN_PLAYER = None
    _reset_ordering_state()
    _TT.clear()


def _is_initial_position(board: Board) -> bool:
    return _board_equal(board, _INITIAL_BOARD)


def _is_new_game_or_desynced(board: Board, player: int) -> bool:
    """
    Phát hiện bắt đầu ván mới / state rò:
    - board quay về initial (không phụ thuộc đi trước/đi sau),
    - đã lưu trạng thái kỳ trước nhưng không thể khớp chuyển tiếp.
    """
    global _LAST_SEEN_BOARD, _LAST_SEEN_PLAYER
    if _is_initial_position(board):
        return True
    if _LAST_SEEN_BOARD is None:
        return False
    if _LAST_AFTER_OUR_MOVE is not None and _LAST_PLAYER == player:
        prev = _LAST_AFTER_OUR_MOVE
        opp = -player
        inferred = _infer_mo_for_current_turn(board, player)

        # Kiểm tra nhất quán chuyển tiếp thực sự:
        # phải tồn tại ít nhất 1 nước của đối thủ từ prev tạo ra board hiện tại.
        # Nếu không có, state đang lệch và cần reset cứng.
        matched = False
        forced = inferred if inferred else (_LAST_EXPECTED_OPP_MO if _LAST_EXPECTED_OPP_MO else None)
        legal = get_valid_moves(prev, opp, forced)
        for mv in legal:
            tmp = copy_board(prev)
            act_moves(mv, opp, tmp)
            if _board_equal(tmp, board):
                matched = True
                break
        if not matched and forced is not None:
            # forced có thể sai do mơ hồ lịch sử -> thử toàn bộ legal để xác nhận.
            legal = get_valid_moves(prev, opp, None)
            for mv in legal:
                tmp = copy_board(prev)
                act_moves(mv, opp, tmp)
                if _board_equal(tmp, board):
                    matched = True
                    break
        if not matched:
            return True
    return False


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
    local_safety = 0
    for i in range(5):
        for j in range(5):
            v = board[i][j]
            w = _CELL_WEIGHT[i][j]
            if v == perspective:
                s += PIECE_VAL + w
                local_safety += _local_safety_score(board, i, j, perspective)
            elif v == enemy:
                s -= PIECE_VAL + w
                local_safety -= _local_safety_score(board, i, j, enemy)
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
    s += local_safety
    if _USE_HEAVY_EVAL:
        tactical_my = _empty_cell_tactical_potential(board, perspective)
        tactical_op = _empty_cell_tactical_potential(board, enemy)
        one_ply_swing = _one_ply_tactical_swing(board, perspective)
        s += _TACTICAL_EMPTY_WEIGHT * (tactical_my - tactical_op)
        s += _ONE_PLY_SWING_WEIGHT * one_ply_swing
    return s


def _local_safety_score(board: Board, i: int, j: int, side: int) -> int:
    """
    Điểm an toàn cục bộ:
    - nhiều đồng minh kề thì ổn định,
    - bị áp lực địch cao thì giảm điểm,
    - quân cô lập/ít khí bị phạt.
    """
    friends = 0
    enemies = 0
    empties = 0
    for ni, nj in DICT_NEI[(i, j)]:
        v = board[ni][nj]
        if v == side:
            friends += 1
        elif v == -side:
            enemies += 1
        else:
            empties += 1

    safety = _SAFETY_WEIGHT * (friends - enemies)
    if friends == 0:
        safety -= _ISOLATION_WEIGHT * (2 + max(0, 2 - empties))
    if empties == 0:
        safety -= _ISOLATION_WEIGHT * 3
    elif empties == 1:
        safety -= _ISOLATION_WEIGHT
    return safety


def _empty_cell_tactical_potential(board: Board, side: int) -> int:
    """
    Đánh giá tiềm năng đòn gánh trong 1 nước:
    xét các ô trống mà side có thể bước vào và đếm số quân có thể gánh.
    """
    total = 0
    for i in range(5):
        for j in range(5):
            if board[i][j] != 0:
                continue

            can_step = False
            for ni, nj in DICT_NEI[(i, j)]:
                if board[ni][nj] == side:
                    can_step = True
                    break
            if not can_step:
                continue

            board[i][j] = side
            g = len(ganh(board, i, j, -side))
            board[i][j] = 0
            if g > 0:
                total += g
    return total


def _one_ply_tactical_swing(board: Board, perspective: int) -> int:
    """
    Ước lượng chiến thuật 1-ply:
    - lực gánh tốt nhất của ta ngay lượt kế,
    - lực gánh tốt nhất của địch ngay lượt kế.
    Quét giới hạn để giữ hiệu năng.
    """
    def best_gain(side: int) -> int:
        moves = get_valid_moves(board, side, None)
        if not moves:
            return 0
        best = 0
        checked = 0
        step = max(1, len(moves) // max(1, _ONE_PLY_SCAN_LIMIT))
        for idx in range(0, len(moves), step):
            g = _quick_ganh_count(board, side, moves[idx])
            if g > best:
                best = g
            checked += 1
            if checked >= _ONE_PLY_SCAN_LIMIT:
                break
        return best

    my_best = best_gain(perspective)
    op_best = best_gain(-perspective)
    return my_best - op_best


def _piece_counts(board: Board) -> Tuple[int, int]:
    my = 0
    op = 0
    for row in board:
        for x in row:
            if x == 1:
                my += 1
            elif x == -1:
                op += 1
    return my, op


def _leaf_tactical_eval(
    board: Board,
    current: int,
    mo: Optional[Mo],
    ai_player: int,
    deadline: float,
) -> int:
    """
    Giảm horizon effect tại depth cutoff:
    - lấy evaluate tĩnh làm base,
    - mở rộng chọn lọc 1 ply cho các nước chiến thuật ở leaf,
    - ưu tiên phát hiện trạng thái gần-thắng/gần-thua (khóa hết nước đi đối thủ).
    """
    stand_pat = evaluate_board(board, ai_player)
    if time.perf_counter() >= deadline:
        return stand_pat

    moves = get_valid_moves(board, current, mo)
    if not moves:
        return -MAX_SCORE if current == ai_player else MAX_SCORE

    ordered = order_moves(board, current, moves, 0)
    tactical = ordered[: min(_LEAF_TACTICAL_CANDIDATES, len(ordered))]

    if current == ai_player:
        best = stand_pat
        for mv in tactical:
            if time.perf_counter() >= deadline:
                break
            undo: UndoLog = []
            nmo = act_moves(mv, current, board, undo)
            try:
                opp_moves = get_valid_moves(board, -current, nmo)
                if not opp_moves:
                    score = MAX_SCORE - 1
                else:
                    score = evaluate_board(board, ai_player)
                if score > best:
                    best = score
            finally:
                _restore_board(board, undo)
        return best

    worst = stand_pat
    for mv in tactical:
        if time.perf_counter() >= deadline:
            break
        undo = []
        nmo = act_moves(mv, current, board, undo)
        try:
            opp_moves = get_valid_moves(board, -current, nmo)
            if not opp_moves:
                score = -MAX_SCORE + 1
            else:
                score = evaluate_board(board, ai_player)
            if score < worst:
                worst = score
        finally:
            _restore_board(board, undo)
    return worst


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

    p1, p2 = _piece_counts(board)
    if p1 == 0:
        return -MAX_SCORE if ai_player == 1 else MAX_SCORE
    if p2 == 0:
        return MAX_SCORE if ai_player == 1 else -MAX_SCORE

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
        v = _leaf_tactical_eval(board, current, mo, ai_player, deadline)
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
        budget = min(0.20, rt * 0.60)
        max_depth = 3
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


def _board_equal(a: Board, b: Board) -> bool:
    for i in range(5):
        if a[i] != b[i]:
            return False
    return True


def _remember_after_our_move(board: Board, player: int, mv: Move) -> None:
    global _LAST_PLAYER, _LAST_AFTER_OUR_MOVE, _LAST_EXPECTED_OPP_MO
    nxt = copy_board(board)
    next_mo = act_moves(mv, player, nxt)
    _LAST_PLAYER = player
    _LAST_AFTER_OUR_MOVE = nxt
    _LAST_EXPECTED_OPP_MO = list(next_mo)


def _infer_mo_for_current_turn(board: Board, player: int) -> Optional[Mo]:
    """
    Suy luận mo cho lượt hiện tại bằng cách khớp chuyển tiếp:
    (bàn sau nước đi trước của ta) -> (bàn hiện tại do đối thủ đã đi).
    """
    global _LAST_PLAYER, _LAST_AFTER_OUR_MOVE, _LAST_EXPECTED_OPP_MO
    if _LAST_PLAYER != player or _LAST_AFTER_OUR_MOVE is None:
        return None

    prev = _LAST_AFTER_OUR_MOVE
    opp = -player
    candidate_sets: List[Mo] = []

    def collect_matches(forced_mo: Optional[Mo]) -> None:
        legal = get_valid_moves(prev, opp, forced_mo)
        for mv in legal:
            temp = copy_board(prev)
            mo_for_us = act_moves(mv, opp, temp)
            if _board_equal(temp, board):
                candidate_sets.append(mo_for_us)

    expected = _LAST_EXPECTED_OPP_MO if _LAST_EXPECTED_OPP_MO else None
    collect_matches(expected)
    if not candidate_sets:
        # fallback khi có lệch trạng thái/không đồng bộ mo
        collect_matches(None)
    if not candidate_sets:
        return None

    # Nếu khớp duy nhất thì trả trực tiếp tập mo đó.
    uniq = {tuple(sorted(mo)) for mo in candidate_sets}
    if len(uniq) == 1:
        return list(candidate_sets[0])

    # Trường hợp mơ hồ: không dùng intersection vì dễ over-prune.
    # Trả union như một "soft hint"; lớp high-confidence phía trên
    # sẽ quyết định có được phép dùng để constrain search hay không.
    base: set = set()
    for mo in candidate_sets:
        base |= set(mo)
    return list(base) if base else None


def _is_inferred_mo_high_confidence(
    board: Board, player: int, inferred_mo: Optional[Mo]
) -> bool:
    """
    Chỉ coi mo suy luận là đáng tin khi chuyển tiếp lịch sử khớp duy nhất.
    Nếu mơ hồ (nhiều lịch sử khả dĩ), không dùng mo để constrain search.
    """
    if not inferred_mo or _LAST_AFTER_OUR_MOVE is None or _LAST_PLAYER != player:
        return False

    prev = _LAST_AFTER_OUR_MOVE
    opp = -player
    uniq: set = set()

    def collect(forced: Optional[Mo]) -> None:
        legal = get_valid_moves(prev, opp, forced)
        for mv in legal:
            tmp = copy_board(prev)
            mo_for_us = act_moves(mv, opp, tmp)
            if _board_equal(tmp, board):
                uniq.add(tuple(sorted(mo_for_us)))

    expected = _LAST_EXPECTED_OPP_MO if _LAST_EXPECTED_OPP_MO else None
    collect(expected)
    if not uniq:
        collect(None)
    if len(uniq) != 1:
        return False
    return tuple(sorted(inferred_mo)) in uniq


# ===========================================================================
# III. API nộp bài — move(board, player, remain_time)
# ===========================================================================


def move(board, player, remain_time):
    """
    Cờ Gánh — hàm yêu cầu trong đề BTL.

    """
    global _LAST_SEEN_BOARD, _LAST_SEEN_PLAYER
    if _is_new_game_or_desynced(board, player):
        _reset_all_search_state()
    else:
        _decay_ordering_state()

    global _USE_HEAVY_EVAL
    leg_all = get_valid_moves(board, player, None)
    if not leg_all:
        # Không còn nước hợp lệ; reset chắc để tránh rò state sang ván sau.
        _reset_all_search_state()
        return None

    inferred_mo: Optional[Mo] = _infer_mo_for_current_turn(board, player)
    use_mo = _is_inferred_mo_high_confidence(board, player, inferred_mo)
    if use_mo and inferred_mo:
        leg_mo = [m for m in leg_all if m in inferred_mo]
        # Guard rail: nếu mo suy luận làm rỗng tập nước đi thì bỏ mo,
        # tránh false-negative do lịch sử mơ hồ/desync nhẹ.
        if leg_mo:
            mo: Optional[Mo] = inferred_mo
            leg = leg_mo
        else:
            mo = None
            leg = leg_all
    else:
        mo = None
        leg = leg_all

    t0 = time.perf_counter()
    budget, max_depth, use_capture_probe = _time_plan(float(remain_time), len(leg))
    # Adaptive heuristic:
    # - thiếu thời gian hoặc branching lớn -> tắt phần eval tactical nặng
    # - còn dư thời gian -> bật lại để tăng chất lượng chiến thuật.
    _USE_HEAVY_EVAL = not (budget < 1.20 or len(leg) >= 18)
    deadline = t0 + budget - _DEADLINE_SAFE_MARGIN_S
    if deadline <= t0:
        deadline = t0 + 0.01

    probe_best: Optional[Move] = None
    probe_gain = -10**9
    if use_capture_probe and len(leg) <= 24:
        scratch = copy_board(board)
        for mv in order_moves(board, player, leg, max_depth):
            if time.perf_counter() >= deadline:
                break
            delta, sudden = _material_delta_on_scratch(scratch, player, mv)
            if sudden and delta > probe_gain:
                probe_gain = delta
                probe_best = mv

    # Không return sớm theo greedy capture:
    # chỉ dùng probe để bias ordering rồi vẫn qua minimax để tránh bẫy phản đòn.
    if probe_best is not None and probe_gain > 0:
        _MOVE_HISTORY[probe_best] += max_depth * max_depth

    best = search_best_move_ab(board, player, mo, max_depth, deadline)
    # Safety net: luôn verify best trước khi trả ra ngoài.
    if best not in leg:
        best = order_moves(board, player, leg, 0)[0] if leg else None
        if best is None:
            _reset_all_search_state()
            return None
    _remember_after_our_move(board, player, best)
    _LAST_SEEN_BOARD = copy_board(board)
    _LAST_SEEN_PLAYER = player
    return best
