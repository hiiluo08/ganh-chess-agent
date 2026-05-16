# -*- coding: utf-8 -*-

import random
import time
from typing import Dict, List, Optional, Tuple


Board = List[List[int]]
Move = Tuple[Tuple[int, int], Tuple[int, int]]
Mo = List[Move]
Undo = List[Tuple[int, int, int]]

INF = 10 ** 8
WIN_SCORE = 10 ** 6

# Time control — đề bài: 99s/bên, ≤3s/nước
HARD_CAP_S = 2.55
SAFE_MARGIN_S = 0.05

# ---------------------------------------------------------------------------
# Bàn cờ + neighbor graph
# ---------------------------------------------------------------------------

def init_board() -> Board:
    return [
        [+1, +1, +1, +1, +1],
        [+1,  0,  0,  0, +1],
        [+1,  0,  0,  0, -1],
        [-1,  0,  0,  0, -1],
        [-1, -1, -1, -1, -1],
    ]


def copy_board(b: Board) -> Board:
    return [row[:] for row in b]


def print_board(b: Board) -> None:
    for i in range(5):
        for j in range(5):
            v = b[4 - i][j]
            print('X' if v == 1 else ('O' if v == -1 else '-'), end=' ')
        print()
    print()


def _build_neighbors():
    d: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i in range(5):
        for j in range(5):
            t = []
            if j > 0: t.append((i, j - 1))
            if j < 4: t.append((i, j + 1))
            if i > 0: t.append((i - 1, j))
            if i < 4: t.append((i + 1, j))
            if i == j:
                if i > 0: t.append((i - 1, j - 1))
                if i < 4: t.append((i + 1, j + 1))
                if 0 < i < 4:
                    t.append((i + 1, j - 1)); t.append((i - 1, j + 1))
            if i + j == 4:
                if i > 0: t.append((i - 1, j + 1))
                if i < 4: t.append((i + 1, j - 1))
                if 0 < i < 4:
                    t.append((i - 1, j - 1)); t.append((i + 1, j + 1))
            if i == 0 and j == 2: t.extend([(1, 1), (1, 3)])
            if i == 4 and j == 2: t.extend([(3, 1), (3, 3)])
            if i == 2 and j == 0: t.extend([(1, 1), (3, 1)])
            if i == 2 and j == 4: t.extend([(1, 3), (3, 3)])
            seen = set()
            d[(i, j)] = [x for x in t if not (x in seen or seen.add(x))]
    return d


dict_nei = _build_neighbors()
_LAST_SELF_STATE: Dict[int, Board] = {}


# ---------------------------------------------------------------------------
# Luật chơi: gánh / chết / act_moves / valid moves
# ---------------------------------------------------------------------------

def ngang(b, i, j, e):
    if 0 < j < 4 and b[i][j - 1] == e == b[i][j + 1]:
        return [(i, j - 1), (i, j + 1)]
    return []


def doc(b, i, j, e):
    if 0 < i < 4 and b[i + 1][j] == e == b[i - 1][j]:
        return [(i + 1, j), (i - 1, j)]
    return []


def cheo_1(b, i, j, e):
    if 0 < i < 4 and 0 < j < 4 and b[i + 1][j - 1] == e == b[i - 1][j + 1]:
        return [(i + 1, j - 1), (i - 1, j + 1)]
    return []


def cheo_2(b, i, j, e):
    if 0 < i < 4 and 0 < j < 4 and b[i + 1][j + 1] == e == b[i - 1][j - 1]:
        return [(i + 1, j + 1), (i - 1, j - 1)]
    return []


def ganh(b, i, j, e):
    if (i, j) in {(1, 1), (2, 2), (3, 3), (3, 1), (1, 3)}:
        return doc(b, i, j, e) + ngang(b, i, j, e) + cheo_1(b, i, j, e) + cheo_2(b, i, j, e)
    if (i, j) in {(2, 1), (2, 3), (1, 2), (3, 2)}:
        return doc(b, i, j, e) + ngang(b, i, j, e)
    if (i, j) in {(0, 1), (0, 2), (0, 3), (4, 1), (4, 2), (4, 3)}:
        return ngang(b, i, j, e)
    if (i, j) in {(1, 0), (2, 0), (3, 0), (1, 4), (2, 4), (3, 4)}:
        return doc(b, i, j, e)
    return []


def tim_lien_thong(i, j, e, b):
    ret = [(i, j)]
    cands = list(dict_nei[(i, j)])
    idx = 0
    while idx < len(cands):
        item = cands[idx]; idx += 1
        if b[item[0]][item[1]] == e and item not in ret:
            ret.append(item)
            for k in dict_nei[item]:
                if k not in cands:
                    cands.append(k)
    return ret


def thanh_phan_lien_thong(b, e):
    seen = set()
    out = []
    for i in range(5):
        for j in range(5):
            if b[i][j] == e and (i, j) not in seen:
                g = tim_lien_thong(i, j, e, b)
                out.append(g)
                seen.update(g)
    return out


def tim_khi(groups, b):
    res = {}
    for k, g in enumerate(groups):
        empties = set()
        for (r, c) in g:
            for (nr, nc) in dict_nei[(r, c)]:
                if b[nr][nc] == 0:
                    empties.add((nr, nc))
        res[k] = len(empties)
    return res


def chet(b, e, undo: Optional[Undo] = None) -> bool:
    p = -e
    grps = thanh_phan_lien_thong(b, e)
    khi = tim_khi(grps, b)
    killed = False
    for idx, k in khi.items():
        if k == 0:
            killed = True
            for r, c in grps[idx]:
                if undo is not None:
                    undo.append((r, c, b[r][c]))
                b[r][c] = p
    return killed


def act_moves(mv: Move, p: int, b: Board, undo: Optional[Undo] = None) -> Mo:
    """Apply nước đi. Sinh mò (mở) cho lượt kế."""
    (sr, sc), (er, ec) = mv
    if undo is not None:
        undo.append((sr, sc, b[sr][sc]))
    b[sr][sc] = 0
    if undo is not None:
        undo.append((er, ec, b[er][ec]))
    b[er][ec] = p
    captured = ganh(b, er, ec, -p)
    for (r, c) in captured:
        if undo is not None:
            undo.append((r, c, b[r][c]))
        b[r][c] = p
    killed = chet(b, -p, undo)
    mo: Mo = []
    if not captured and not killed:
        # Luật mở: nếu kề ô start có quân địch, và địch nếu đi vào start
        # sẽ gánh được quân mình → địch BUỘC PHẢI đi vào start (mò)
        for (nr, nc) in dict_nei[(sr, sc)]:
            if b[nr][nc] == -p:
                tmp = copy_board(b)
                if ganh(tmp, sr, sc, p):
                    mo.append(((nr, nc), (sr, sc)))
    return mo


def _undo(b: Board, undo: Undo) -> None:
    for r, c, v in reversed(undo):
        b[r][c] = v


def _validated_mo_moves(b: Board, p: int, mo: Optional[Mo]) -> Mo:
    """
    Chỉ giữ các nước 'mở' thật sự hợp lệ cho người chơi p trên trạng thái b hiện tại.
    Không tin mù quáng mo từ bên ngoài (main/test harness).
    """
    if not mo:
        return []

    forced: Mo = []
    for mv in mo:
        (sr, sc), (er, ec) = mv
        if b[sr][sc] != p or b[er][ec] != 0:
            continue
        if (er, ec) not in dict_nei[(sr, sc)]:
            continue

        os, oe = b[sr][sc], b[er][ec]
        b[sr][sc] = 0
        b[er][ec] = p
        g = ganh(b, er, ec, -p)
        b[sr][sc] = os
        b[er][ec] = oe

        # Luật mở: quân bị buộc phải đi vào ô mở để tạo gánh.
        if g:
            forced.append(mv)
    return forced


def _infer_forced_open_from_last_self_state(b: Board, p: int) -> Mo:
    """
    Fallback khi harness không truyền mo:
    suy ngược nước vừa đi của đối thủ từ trạng thái sau lượt trước của chính mình.
    """
    prev = _LAST_SELF_STATE.get(p)
    if prev is None:
        return []

    inferred: List[Mo] = []
    for opp_mv in get_valid_moves(prev, -p):
        sim = copy_board(prev)
        mo_after_opp = act_moves(opp_mv, -p, sim)
        if sim == b:
            inferred.append(mo_after_opp)

    if not inferred:
        return []
    if len(inferred) == 1:
        return inferred[0]

    # Nhiều cách khớp trạng thái: chỉ lấy phần giao để tránh ép sai.
    common = set(inferred[0])
    for item in inferred[1:]:
        common &= set(item)
    return list(common)


def _remember_self_state_after_move(b: Board, p: int, mv: Move) -> None:
    """
    Lưu bàn cờ sau khi p thực hiện mv để lượt sau suy ngược được nước đối thủ.
    """
    sim = copy_board(b)
    act_moves(mv, p, sim)
    _LAST_SELF_STATE[p] = sim


def get_valid_moves(b: Board, p: int, mo: Optional[Mo] = None) -> List[Move]:
    out = []
    for i in range(5):
        for j in range(5):
            if b[i][j] == p:
                for (nr, nc) in dict_nei[(i, j)]:
                    if b[nr][nc] == 0:
                        out.append(((i, j), (nr, nc)))

    if mo:
        forced = _validated_mo_moves(b, p, mo)
        if forced:
            return [m for m in out if m in forced]

    return out


# ---------------------------------------------------------------------------
# Đánh giá thế cờ — phong cách positional + threat-aware
# ---------------------------------------------------------------------------

# Trọng số ô: trung tâm > rìa, ô gánh-mạnh (góc-chéo) > rìa thường
_POS_W = (
    (3, 4, 5, 4, 3),
    (4, 8, 6, 8, 4),
    (5, 6, 10, 6, 5),
    (4, 8, 6, 8, 4),
    (3, 4, 5, 4, 3),
)

PIECE_V = 100
KHI_PEN = 14   # phạt nhóm 1 khí
KHI_PEN_2 = 5  # phạt nhóm 2 khí
MOBI_W = 2
THREAT_W = 25  # mỗi nước đi có gánh thực = một mối đe dọa


def _count_pieces(b: Board) -> Tuple[int, int]:
    me = op = 0
    for row in b:
        for v in row:
            if v == 1: me += 1
            elif v == -1: op += 1
    return me, op


def _count_threats(b: Board, p: int) -> int:
    """Số nước đi của p mà gánh được ≥1 quân địch (kể cả chầu 4/6)."""
    total = 0
    for i in range(5):
        for j in range(5):
            if b[i][j] != p:
                continue
            for (nr, nc) in dict_nei[(i, j)]:
                if b[nr][nc] != 0:
                    continue
                os, oe = b[i][j], b[nr][nc]
                b[i][j] = 0; b[nr][nc] = p
                g = len(ganh(b, nr, nc, -p))
                b[i][j] = os; b[nr][nc] = oe
                if g > 0:
                    total += g  # chầu 4 = +4, chầu 2 = +2
    return total


def evaluate(b: Board, p: int) -> int:
    """Eval từ góc nhìn của p (>0 = lợi cho p)."""
    e = -p
    me_n, op_n = (0, 0)
    pos_score = 0
    me_mobi = op_mobi = 0
    for i in range(5):
        for j in range(5):
            v = b[i][j]
            if v == 0:
                continue
            w = _POS_W[i][j]
            if v == p:
                me_n += 1
                pos_score += w
                for (nr, nc) in dict_nei[(i, j)]:
                    if b[nr][nc] == 0:
                        me_mobi += 1
            else:
                op_n += 1
                pos_score -= w
                for (nr, nc) in dict_nei[(i, j)]:
                    if b[nr][nc] == 0:
                        op_mobi += 1

    if op_n == 0:
        return WIN_SCORE
    if me_n == 0:
        return -WIN_SCORE

    score = (me_n - op_n) * PIECE_V + pos_score + (me_mobi - op_mobi) * MOBI_W

    # Khí: nhóm sắp chết
    me_g = thanh_phan_lien_thong(b, p)
    op_g = thanh_phan_lien_thong(b, e)
    me_k = tim_khi(me_g, b)
    op_k = tim_khi(op_g, b)
    for k in me_k.values():
        if k == 1: score -= KHI_PEN
        elif k == 2: score -= KHI_PEN_2
    for k in op_k.values():
        if k == 1: score += KHI_PEN
        elif k == 2: score += KHI_PEN_2

    # Threat-aware: số quân có thể gánh được trong 1 ply
    # (mình muốn nhiều threat của mình, ít threat của địch).
    my_threats = _count_threats(b, p)
    op_threats = _count_threats(b, e)
    score += (my_threats - op_threats) * THREAT_W

    return score


# ---------------------------------------------------------------------------
# Move ordering: gánh > giết > mở > others
# ---------------------------------------------------------------------------

# History heuristic table
_HIST: Dict[Move, int] = {}
_KILLER: Dict[int, List[Move]] = {}


def _reset_search_state():
    _HIST.clear()
    _KILLER.clear()
    _TT.clear()


def _record_killer(d: int, mv: Move):
    lst = _KILLER.setdefault(d, [])
    if mv in lst:
        lst.remove(mv)
    lst.insert(0, mv)
    del lst[2:]


def _is_killer(d: int, mv: Move) -> int:
    lst = _KILLER.get(d, ())
    if not lst: return 0
    if mv == lst[0]: return 2
    if len(lst) > 1 and mv == lst[1]: return 1
    return 0


def _move_score_quick(b: Board, mv: Move, p: int, depth: int) -> int:
    """Static estimate cho ordering. Không apply đầy đủ (chỉ ganh)."""
    (sr, sc), (er, ec) = mv
    os, oe = b[sr][sc], b[er][ec]
    b[sr][sc] = 0; b[er][ec] = p
    g = len(ganh(b, er, ec, -p))
    b[sr][sc] = os; b[er][ec] = oe

    s = g * 1000  # gánh = ưu tiên cao
    s += _is_killer(depth, mv) * 200
    s += _HIST.get(mv, 0)
    # Nước về trung tâm tốt hơn
    s += _POS_W[er][ec] - _POS_W[sr][sc]
    return s


def order_moves(b: Board, moves: List[Move], p: int, depth: int) -> List[Move]:
    return sorted(moves, key=lambda m: -_move_score_quick(b, m, p, depth))


# ---------------------------------------------------------------------------
# Transposition Table — tuple key, 3 flag (exact / lower / upper)
# ---------------------------------------------------------------------------

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2
_TT: Dict[Tuple, Tuple[int, int, int, Optional[Move]]] = {}
_TT_LIMIT = 300_000


def _key(b: Board, p: int, mo: Optional[Mo]) -> Tuple:
    flat = tuple(v for row in b for v in row)
    if mo:
        mk = tuple(sorted(mo))
    else:
        mk = ()
    return (flat, p, mk)


def _tt_put(k, depth, value, flag, best):
    if len(_TT) >= _TT_LIMIT:
        _TT.clear()
    old = _TT.get(k)
    if old is None or depth >= old[0]:
        _TT[k] = (depth, value, flag, best)


def _tt_get(k, depth, alpha, beta):
    e = _TT.get(k)
    if e is None: return None, None
    sd, val, fl, mv = e
    if sd < depth:
        return None, mv
    if fl == TT_EXACT:
        return val, mv
    if fl == TT_LOWER and val >= beta:
        return val, mv
    if fl == TT_UPPER and val <= alpha:
        return val, mv
    return None, mv


# ---------------------------------------------------------------------------
# Quiescence search — đào sâu thêm ở các nước có gánh thực
# ---------------------------------------------------------------------------

class _Timeout(Exception):
    pass


def _capture_moves(b: Board, p: int, mo: Optional[Mo]) -> List[Move]:
    moves = get_valid_moves(b, p, mo)
    out = []
    for mv in moves:
        (sr, sc), (er, ec) = mv
        os, oe = b[sr][sc], b[er][ec]
        b[sr][sc] = 0; b[er][ec] = p
        gained = len(ganh(b, er, ec, -p))
        b[sr][sc] = os; b[er][ec] = oe
        if gained > 0:
            out.append(mv)
    return out


def _qsearch(b: Board, cur: int, mo: Optional[Mo], alpha: int, beta: int,
             ai: int, deadline: float, qdepth: int = 4) -> int:
    if time.perf_counter() > deadline:
        raise _Timeout()
    stand = evaluate(b, ai)
    if cur == ai:
        if stand >= beta: return stand
        if stand > alpha: alpha = stand
    else:
        if stand <= alpha: return stand
        if stand < beta: beta = stand
    if qdepth == 0:
        return stand

    caps = _capture_moves(b, cur, mo)
    if not caps:
        return stand

    if cur == ai:
        best = stand
        for mv in caps:
            undo: Undo = []
            nmo = act_moves(mv, cur, b, undo)
            try:
                v = _qsearch(b, -cur, nmo or None, alpha, beta, ai, deadline, qdepth - 1)
            finally:
                _undo(b, undo)
            if v > best: best = v
            if best > alpha: alpha = best
            if alpha >= beta: break
        return best
    else:
        best = stand
        for mv in caps:
            undo = []
            nmo = act_moves(mv, cur, b, undo)
            try:
                v = _qsearch(b, -cur, nmo or None, alpha, beta, ai, deadline, qdepth - 1)
            finally:
                _undo(b, undo)
            if v < best: best = v
            if best < beta: beta = best
            if alpha >= beta: break
        return best


# ---------------------------------------------------------------------------
# PVS / NegaScout — alpha-beta với null-window scout
# ---------------------------------------------------------------------------

def _pvs(b: Board, cur: int, mo: Optional[Mo], depth: int,
         alpha: int, beta: int, ai: int, deadline: float,
         allow_null: bool = True) -> int:
    if time.perf_counter() > deadline:
        raise _Timeout()

    a0, b0 = alpha, beta
    k = _key(b, cur, mo)
    hit, tt_best = _tt_get(k, depth, alpha, beta)
    if hit is not None:
        return hit

    if depth <= 0:
        v = _qsearch(b, cur, mo, alpha, beta, ai, deadline, qdepth=4)
        return v

    moves = get_valid_moves(b, cur, mo)
    if not moves:
        v = -WIN_SCORE if cur == ai else WIN_SCORE
        _tt_put(k, depth, v, TT_EXACT, None)
        return v

    # Null-move pruning: nếu mình đang lợi rất nhiều, "pass" lượt vẫn lợi
    # → cắt nhánh nhanh. Không bật khi bị mò (mo) hoặc số quân quá ít.
    if (allow_null and depth >= 3 and not mo
            and cur == ai):
        me_n, op_n = _count_pieces(b)
        if me_n >= 5 and op_n >= 3:
            R = 2
            try:
                v = _pvs(b, -cur, None, depth - 1 - R, beta - 1, beta, ai, deadline,
                         allow_null=False)
            except _Timeout:
                raise
            if v >= beta:
                _tt_put(k, depth, v, TT_LOWER, None)
                return v

    moves = order_moves(b, moves, cur, depth)
    if tt_best is not None and tt_best in moves:
        moves.remove(tt_best)
        moves.insert(0, tt_best)

    best_move = moves[0]
    best_val = -INF if cur == ai else INF
    first = True

    if cur == ai:
        for mv in moves:
            undo: Undo = []
            nmo = act_moves(mv, cur, b, undo)
            try:
                if first:
                    v = _pvs(b, -cur, nmo or None, depth - 1, alpha, beta, ai, deadline)
                    first = False
                else:
                    # Null-window scout
                    v = _pvs(b, -cur, nmo or None, depth - 1, alpha, alpha + 1, ai, deadline)
                    if alpha < v < beta:
                        # Re-search với cửa sổ đầy đủ
                        v = _pvs(b, -cur, nmo or None, depth - 1, v, beta, ai, deadline)
            finally:
                _undo(b, undo)
            if v > best_val:
                best_val = v; best_move = mv
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                _HIST[mv] = _HIST.get(mv, 0) + depth * depth
                _record_killer(depth, mv)
                break
    else:
        for mv in moves:
            undo = []
            nmo = act_moves(mv, cur, b, undo)
            try:
                if first:
                    v = _pvs(b, -cur, nmo or None, depth - 1, alpha, beta, ai, deadline)
                    first = False
                else:
                    v = _pvs(b, -cur, nmo or None, depth - 1, beta - 1, beta, ai, deadline)
                    if alpha < v < beta:
                        v = _pvs(b, -cur, nmo or None, depth - 1, alpha, v, ai, deadline)
            finally:
                _undo(b, undo)
            if v < best_val:
                best_val = v; best_move = mv
            if best_val < beta:
                beta = best_val
            if alpha >= beta:
                _HIST[mv] = _HIST.get(mv, 0) + depth * depth
                _record_killer(depth, mv)
                break

    if best_val <= a0:
        flag = TT_UPPER
    elif best_val >= b0:
        flag = TT_LOWER
    else:
        flag = TT_EXACT
    _tt_put(k, depth, best_val, flag, best_move)
    return best_val


# ---------------------------------------------------------------------------
# Iterative Deepening + Aspiration Window
# ---------------------------------------------------------------------------

def _id_search(b: Board, p: int, mo: Optional[Mo],
               max_depth: int, deadline: float) -> Move:
    moves = get_valid_moves(b, p, mo)
    if not moves:
        return ((0, 0), (0, 0))
    if len(moves) == 1:
        return moves[0]

    best = moves[0]
    last_score = 0
    work = copy_board(b)

    for d in range(1, max_depth + 1):
        if time.perf_counter() + 0.02 >= deadline:
            break

        # Aspiration: cửa sổ hẹp quanh score lần trước
        delta = 50 if d >= 3 else INF
        alpha = last_score - delta
        beta = last_score + delta

        try:
            ordered = order_moves(work, moves, p, d)
            if best in ordered:
                ordered.remove(best); ordered.insert(0, best)

            local_best = ordered[0]
            local_val = -INF

            while True:
                local_val_iter = -INF
                local_best_iter = ordered[0]
                a = alpha
                first_root = True
                for mv in ordered:
                    undo: Undo = []
                    nmo = act_moves(mv, p, work, undo)
                    try:
                        if first_root:
                            v = _pvs(work, -p, nmo or None, d - 1, a, beta, p, deadline)
                            first_root = False
                        else:
                            v = _pvs(work, -p, nmo or None, d - 1, a, a + 1, p, deadline)
                            if a < v < beta:
                                v = _pvs(work, -p, nmo or None, d - 1, v, beta, p, deadline)
                    finally:
                        _undo(work, undo)
                    if v > local_val_iter:
                        local_val_iter = v
                        local_best_iter = mv
                    if local_val_iter > a:
                        a = local_val_iter

                # Aspiration fail handling
                if local_val_iter <= alpha:
                    alpha = -INF; continue
                if local_val_iter >= beta:
                    beta = INF; continue
                local_val = local_val_iter
                local_best = local_best_iter
                break

            best = local_best
            last_score = local_val
            # Nếu đã thấy thắng → dừng sớm
            if local_val >= WIN_SCORE - 100:
                break

        except _Timeout:
            break

    return best


# ---------------------------------------------------------------------------
# Time management
# ---------------------------------------------------------------------------

def _budget(remain: float, n_moves: int) -> Tuple[float, int]:
    rt = max(0.0, remain)
    if rt <= 1.0:
        budget, max_d = min(0.20, rt * 0.7), 4
    elif rt <= 4.0:
        budget, max_d = min(0.70, rt * 0.5), 6
    elif rt <= 12.0:
        budget, max_d = min(1.40, rt * 0.35), 9
    elif rt <= 30.0:
        budget, max_d = min(2.10, rt * 0.25), 12
    else:
        budget, max_d = min(HARD_CAP_S, rt * 0.18), 16

    if n_moves >= 22:
        budget *= 0.85
        max_d = max(4, max_d - 2)
    budget = max(0.05, min(budget, HARD_CAP_S))
    return budget, max_d


# ---------------------------------------------------------------------------
# Public API — đề bài yêu cầu signature này
# ---------------------------------------------------------------------------

def move(board: Board, player: int, remain_time: float) -> Move:
    _reset_search_state()
    try:
        # API nộp bài 3 tham số: tự suy ngược nước mở từ lịch sử nội bộ.
        forced_mo = _validated_mo_moves(
            board, player, _infer_forced_open_from_last_self_state(board, player)
        )
        legal = get_valid_moves(board, player, forced_mo)

        if not legal:
            return ((0, 0), (0, 0))
        if len(legal) == 1:
            chosen = legal[0]
            _remember_self_state_after_move(board, player, chosen)
            return chosen

        t0 = time.perf_counter()
        budget, max_d = _budget(float(remain_time), len(legal))
        deadline = t0 + budget - SAFE_MARGIN_S

        # quick move (giữ nguyên)
        if budget < 0.3:
            scratch = copy_board(board)
            for mv in order_moves(scratch, legal, player, 0):
                (sr, sc), (er, ec) = mv
                os, oe = scratch[sr][sc], scratch[er][ec]
                scratch[sr][sc] = 0; scratch[er][ec] = player
                gained = len(ganh(scratch, er, ec, -player))
                scratch[sr][sc] = os; scratch[er][ec] = oe
                if gained >= 2:
                    _remember_self_state_after_move(board, player, mv)
                    return mv

        best = _id_search(board, player, forced_mo or None, max_d, deadline)
        chosen = best if best in legal else legal[0]
        _remember_self_state_after_move(board, player, chosen)
        return chosen
    except Exception:
        # Chốt an toàn: không được trả None dù có lỗi runtime bất ngờ.
        fallback = get_valid_moves(board, player)
        if not fallback:
            return ((0, 0), (0, 0))
        chosen = fallback[0]
        _remember_self_state_after_move(board, player, chosen)
        return chosen

# ---------------------------------------------------------------------------
# Helpers (giữ tương thích với battle.py / grader)
# ---------------------------------------------------------------------------

def npc_move(board: Board, player: int, mo: Optional[Mo] = None) -> Optional[Move]:
    moves = get_valid_moves(board, player, mo)
    if not moves: return None
    for mv in moves:
        (sr, sc), (er, ec) = mv
        tmp = copy_board(board)
        tmp[sr][sc] = 0; tmp[er][ec] = player
        if ganh(tmp, er, ec, -player) or chet(tmp, -player):
            return mv
    return random.choice(moves)


def count_X(b: Board) -> int:
    return sum(1 for row in b for v in row if v == 1)


def main2(first='X', verbose=False):
    board = init_board()
    p = 1 if first == 'X' else -1
    mo: Mo = []
    rt = 99.0
    for cnt in range(1, 201):
        if verbose:
            print(f"--- Move {cnt} | {'X' if p==1 else 'O'} ---"); print_board(board)
        if p == 1:
            t = time.time()
            mv = move(board, p, rt)
            rt -= time.time() - t
            if rt < 0: return -1
        else:
            
            mv = npc_move(board, p, mo)
        if mv is None:
            return 1 if p == -1 else -1
        if mv not in get_valid_moves(board, p):
            return -1 if p == 1 else 1
        mo = act_moves(mv, p, board)
        p *= -1
    x = count_X(board)
    return 1 if x > 8 else (-1 if x < 8 else 0)


def run_tournament(n=10, verbose=False):
    w = l = d = 0
    for i in range(n):
        first = 'X' if i % 2 == 0 else 'O'
        r = main2(first=first, verbose=verbose)
        if r == 1: w += 1
        elif r == -1: l += 1
        else: d += 1
        tag = 'WIN' if r == 1 else ('LOSS' if r == -1 else 'DRAW')
        print(f"Game {i+1} ({first} first): {tag}")
    print(f"\n{n} games: W={w} L={l} D={d}")


if __name__ == '__main__':
    run_tournament(n=10, verbose=False)
