# -*- coding: utf-8 -*-
import random
import time


def init_board():
    board = [[+1, +1, +1, +1, +1],
             [+1,  0,  0,  0, +1],
             [+1,  0,  0,  0, -1],
             [-1,  0,  0,  0, -1],
             [-1, -1, -1, -1, -1]]
    return board

def copy_board(board):
    return [row[:] for row in board]

def print_board(board):
    for i in range(5):
        for j in range(5):
            if board[4-i][j] == 1:
                print('X', end=' ')
            elif board[4-i][j] == -1:
                print('O', end=' ')
            else:
                print('-', end=' ')
        print()
    print()

def dict_neighbors():
    dict_n = {}
    for i in range(5):
        for j in range(5):
            temp = []
            if j == 0: temp.append((i, j+1))
            if j == 4: temp.append((i, j-1))
            if j > 0 and j < 4:
                temp.append((i, j-1))
                temp.append((i, j+1))
            if i == 0: temp.append((i+1, j))
            if i == 4: temp.append((i-1, j))
            if i > 0 and i < 4:
                temp.append((i-1, j))
                temp.append((i+1, j))
            if i == j:
                if i == 0: temp.append((i+1, j+1))
                elif i == 4: temp.append((i-1, j-1))
                else:
                    temp.append((i-1, j-1))
                    temp.append((i+1, j+1))
                    temp.append((i+1, j-1))
                    temp.append((i-1, j+1))
            elif i+j == 4:
                if i == 0: temp.append((i+1, j-1))
                elif i == 4: temp.append((i-1, j+1))
                else:
                    temp.append((i-1, j-1))
                    temp.append((i+1, j+1))
                    temp.append((i+1, j-1))
                    temp.append((i-1, j+1))
            if i == 0 and j == 2:
                temp.append((i+1, j-1))
                temp.append((i+1, j+1))
            if i == 4 and j == 2:
                temp.append((i-1, j-1))
                temp.append((i-1, j+1))
            if i == 2 and j == 0:
                temp.append((i+1, j+1))
                temp.append((i-1, j+1))
            if i == 2 and j == 4:
                temp.append((i+1, j-1))
                temp.append((i-1, j-1))
            dict_n[(i, j)] = temp
    return dict_n

dict_nei = dict_neighbors()

def get_valid_moves(board, player):
    re = []
    for i in range(5):
        for j in range(5):
            if board[i][j] == player:
                start = (i, j)
                for item in dict_nei[start]:
                    if board[item[0]][item[1]] == 0:
                        re.append((start, item))
    return re

def ngang(board, i, j, enemy):
    ret = []
    if (board[i][j-1] == enemy) and (board[i][j-1] == board[i][j+1]):
        ret.append((i, j-1))
        ret.append((i, j+1))
    return ret

def doc(board, i, j, enemy):
    ret = []
    if (board[i+1][j] == enemy) and (board[i+1][j] == board[i-1][j]):
        ret.append((i+1, j))
        ret.append((i-1, j))
    return ret

def cheo_1(board, i, j, enemy):
    ret = []
    if (board[i+1][j-1] == enemy) and (board[i+1][j-1] == board[i-1][j+1]):
        ret.append((i+1, j-1))
        ret.append((i-1, j+1))
    return ret

def cheo_2(board, i, j, enemy):
    ret = []
    if (board[i+1][j+1] == enemy) and (board[i+1][j+1] == board[i-1][j-1]):
        ret.append((i+1, j+1))
        ret.append((i-1, j-1))
    return ret

def ganh(board, i, j, enemy):
    ret = []
    if (i, j) in [(1, 1), (2, 2), (3, 3), (3, 1), (1, 3)]:
        ret = doc(board, i, j, enemy) + ngang(board, i, j, enemy) + \
              cheo_1(board, i, j, enemy) + cheo_2(board, i, j, enemy)
    if (i, j) in [(2, 1), (2, 3), (1, 2), (3, 2)]:
        ret = doc(board, i, j, enemy) + ngang(board, i, j, enemy)
    if (i, j) in [(0, 1), (0, 2), (0, 3), (4, 1), (4, 2), (4, 3)]:
        ret = ngang(board, i, j, enemy)
    if (i, j) in [(1, 0), (2, 0), (3, 0), (1, 4), (2, 4), (3, 4)]:
        ret = doc(board, i, j, enemy)
    return ret

def tim_lien_thong(i, j, enemy, board):
    ret = [(i, j)]
    candidates = list(dict_nei[(i, j)])
    for item in candidates:
        if board[item[0]][item[1]] == enemy and item not in ret:
            ret.append(item)
            for k in dict_nei[item]:
                if k not in candidates:
                    candidates.append(k)
    return ret

def thanh_phan_lien_thong(board, enemy):
    lien_thong = []
    for i in range(5):
        for j in range(5):
            if board[i][j] == enemy:
                add = all((i, j) not in lt for lt in lien_thong)
                if add:
                    lien_thong.append(tim_lien_thong(i, j, enemy, board))
    return lien_thong

def tim_khi(tplt, board):
    tap_khi = {}
    for i, item_set in enumerate(tplt):
        temp = []
        for item in item_set:
            for nei in dict_nei[item]:
                if nei not in temp and board[nei[0]][nei[1]] == 0:
                    temp.append(nei)
        tap_khi[i] = len(temp)
    return tap_khi

def chet(board, enemy):
    player = -enemy
    tplt = thanh_phan_lien_thong(board, enemy)
    khi = tim_khi(tplt, board)
    ret = False
    for i in range(len(khi)):
        if khi[i] == 0:
            ret = True
            for (r, c) in tplt[i]:
                board[r][c] = player
    return ret

def act_moves(mv, player, board):
    start, end = mv[0], mv[1]
    board[start[0]][start[1]] = 0
    board[end[0]][end[1]] = player
    list_ganh = ganh(board, end[0], end[1], player * -1)
    for item in list_ganh:
        board[item[0]][item[1]] = player
    ret2 = chet(board, player * -1)
    mo = []
    if len(list_ganh) == 0 and not ret2:
        for item in dict_nei[start]:
            if board[item[0]][item[1]] == -1 * player:
                board_copy = copy_board(board)
                if len(ganh(board_copy, start[0], start[1], player)) > 0:
                    mo.append((item, start))
    return mo

def npc_move(board, player, mo=None):
    moves = get_valid_moves(board, player)
    if not moves:
        return None
    if mo and len(mo) > 0:
        for mv in moves:
            if mv in mo:
                return mv
    chose_move = moves[random.randint(0, len(moves) - 1)]
    for item in moves:
        start, end = item[0], item[1]
        board_copy = copy_board(board)
        enemy = player * -1
        if len(ganh(board_copy, end[0], end[1], enemy)) > 0:
            return item
        board_copy = copy_board(board)
        board_copy[start[0]][start[1]] = 0
        board_copy[end[0]][end[1]] = player
        if chet(board_copy, -player):
            return item
    return chose_move

def count_X(board):
    return sum(board[i][j] == 1 for i in range(5) for j in range(5))



DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

ADJ = [[] for _ in range(25)]
for _r in range(5):
    for _c in range(5):
        _p = _r*5+_c
        for _dr, _dc in DIRS:
            _nr, _nc = _r+_dr, _c+_dc
            if 0 <= _nr < 5 and 0 <= _nc < 5:
                if (_r+_c) % 2 != 0:
                    if abs(_dr)+abs(_dc) == 1:
                        ADJ[_p].append(_nr*5+_nc)
                else:
                    ADJ[_p].append(_nr*5+_nc)

GANH_PAIRS = [[] for _ in range(25)]
for _r in range(5):
    for _c in range(5):
        _p = _r*5+_c
        _dirs_ganh = [(0,-1,0,1),(-1,0,1,0)]
        if (_r+_c) % 2 == 0:
            _dirs_ganh += [(-1,-1,1,1),(-1,1,1,-1)]
        for _d1r,_d1c,_d2r,_d2c in _dirs_ganh:
            _r1,_c1 = _r+_d1r, _c+_d1c
            _r2,_c2 = _r+_d2r, _c+_d2c
            if 0<=_r1<5 and 0<=_c1<5 and 0<=_r2<5 and 0<=_c2<5:
                GANH_PAIRS[_p].append((_r1*5+_c1, _r2*5+_c2))

_W = [
    [120,-20, 80,-20,120],
    [-20,-50, 10,-50,-20],
    [ 80, 10,200, 10, 80],
    [-20,-50, 10,-50,-20],
    [120,-20, 80,-20,120],
]
WFLAT = [_W[r][c] for r in range(5) for c in range(5)]

_TT            = {}
_board_history = []
_killer_moves  = {}
_turn_count    = 0
_MAX_HISTORY   = 16
_EXACT = 0; _LOWER = 1; _UPPER = 2
_last_board_flat = None


def _calc_time(remain_time, ratio, my_count, opp_count):
    if opp_count == 1: return max(0.10, min(0.20, remain_time * 0.03))
    if opp_count == 2: return max(0.10, min(0.35, remain_time * 0.05))
    if opp_count == 3: return max(0.12, min(0.60, remain_time * 0.07))

    total = my_count + opp_count
    if   total <= 4:  est = 4
    elif total <= 8:  est = 8
    elif total <= 12: est = max(8,  int(remain_time / 2.0))
    else:             est = max(12, int(remain_time / 1.5))

    fair = remain_time / max(est, 1)
    if   ratio >= 3.0: base = fair * 1.2
    elif ratio >= 1.5: base = fair * 1.1
    elif ratio >= 1.0: base = fair * 1.0
    else:              base = fair * 0.6

    tl = max(0.15, min(2.8, base))

    if remain_time < 8.0: tl = max(0.10, min(tl, remain_time * 0.15))
    if remain_time < 3.0: tl = max(0.10, min(tl, remain_time * 0.10))
    return tl


def _ab(flat, depth, alpha, beta, maxing, player, t0, tl, my_c, opp_c, current_mo):
    if time.time() - t0 > tl:
        raise TimeoutError

    if opp_c == 0: return  100000, None
    if my_c  == 0: return -100000, None

    key      = (tuple(flat), player, current_mo)
    tt_entry = _TT.get(key)
    tt_move  = None
    if tt_entry:
        tt_d, tt_s, tt_f, tt_m = tt_entry
        tt_move = tt_m
        if tt_d >= depth:
            if tt_f == _EXACT:                   return tt_s, tt_m
            if tt_f == _LOWER and tt_s >= beta:  return tt_s, tt_m
            if tt_f == _UPPER and tt_s <= alpha: return tt_s, tt_m

    if depth == 0:
        s = _eval(flat, player, my_c, opp_c)
        _TT[key] = (0, s, _EXACT, None)
        return s, None

    cur   = player if maxing else -player
    moves = _ordered_moves(flat, cur, current_mo)

    killers = _killer_moves.get(depth, [])
    priority, rest = [], []
    for m in moves:
        if m == tt_move or m in killers: priority.append(m)
        else:                            rest.append(m)
    moves = priority + rest

    if not moves:
        s = _eval(flat, player, my_c, opp_c)
        _TT[key] = (depth, s, _EXACT, None)
        return s, None

    best_move  = moves[0]
    orig_alpha = alpha

    if maxing:
        max_val = -10**7
        for m in moves:
            nb, next_mo = _sim(flat, m, cur)
            n_my, n_opp = _count(nb, player), _count(nb, -player)
            val, _ = _ab(nb, depth-1, alpha, beta, False, player,
                         t0, tl, n_my, n_opp, next_mo)
            if val > max_val: max_val = val; best_move = m
            alpha = max(alpha, val)
            if beta <= alpha: _store_killer(depth, m); break
        flag = _EXACT if orig_alpha < max_val < beta else \
               (_LOWER if max_val >= beta else _UPPER)
        _TT[key] = (depth, max_val, flag, best_move)
        return max_val, best_move
    else:
        min_val = 10**7
        for m in moves:
            nb, next_mo = _sim(flat, m, cur)
            n_my, n_opp = _count(nb, player), _count(nb, -player)
            val, _ = _ab(nb, depth-1, alpha, beta, True, player,
                         t0, tl, n_my, n_opp, next_mo)
            if val < min_val: min_val = val; best_move = m
            beta = min(beta, val)
            if beta <= alpha: _store_killer(depth, m); break
        flag = _EXACT if alpha < min_val < beta else \
               (_UPPER if min_val <= alpha else _LOWER)
        _TT[key] = (depth, min_val, flag, best_move)
        return min_val, best_move


def _store_killer(depth, m):
    if depth not in _killer_moves: _killer_moves[depth] = []
    if m not in _killer_moves[depth]:
        _killer_moves[depth].insert(0, m)
        if len(_killer_moves[depth]) > 2: _killer_moves[depth].pop()


def _eval(flat, player, my_c, opp_c):
    if opp_c == 0: return  100000
    if my_c  == 0: return -100000

    enemy   = -player
    score   = (my_c - opp_c) * 5000
    opp_pos = []

    for p in range(25):
        v = flat[p]
        if   v == player: score += WFLAT[p]
        elif v == enemy:  score -= WFLAT[p]; opp_pos.append(p)

    if my_c >= opp_c * 2 and opp_pos:
        my_pos = [p for p in range(25) if flat[p] == player]
        score -= sum(min(abs(p//5-q//5)+abs(p%5-q%5) for q in opp_pos)
                     for p in my_pos) * 4

    if opp_c <= 3 and opp_pos:
        for q in opp_pos:
            free = sum(1 for nb in ADJ[q] if flat[nb] == 0)
            score += (len(ADJ[q]) - free) * 25

    return score


def _ordered_moves(flat, cur, current_mo):
    moves = list(current_mo) if current_mo else _valid_moves(flat, cur)
    if len(moves) <= 1: return moves

    enemy   = -cur
    my_c    = _count(flat, cur)
    opp_c   = _count(flat, enemy)
    opp_pos = [p for p in range(25) if flat[p] == enemy]

    def qs(m):
        sp, ep = m
        score  = WFLAT[ep]
        for p1, p2 in GANH_PAIRS[ep]:
            if flat[p1] == enemy and flat[p2] == enemy: score += 800
        if my_c >= opp_c*2 and opp_pos:
            od = min(abs(sp//5-q//5)+abs(sp%5-q%5) for q in opp_pos)
            nd = min(abs(ep//5-q//5)+abs(ep%5-q%5) for q in opp_pos)
            score += (od-nd)*30
        return score - WFLAT[sp]//3

    return sorted(moves, key=qs, reverse=True)


def _valid_moves(flat, player):
    return [(p, nb) for p in range(25) if flat[p] == player
                    for nb in ADJ[p] if flat[nb] == 0]


def _sim(flat, mv, player):
    nb     = flat[:]
    sp, ep = mv
    enemy  = -player
    nb[sp] = 0; nb[ep] = player

    g_hap = False
    for p1, p2 in GANH_PAIRS[ep]:
        if nb[p1] == enemy and nb[p2] == enemy:
            nb[p1] = player; nb[p2] = player; g_hap = True

    c_hap   = False
    changed = True
    while changed:
        changed = False
        checked = [False]*25
        for start in range(25):
            if nb[start] != enemy or checked[start]: continue
            group, queue   = [], [start]
            visited        = [False]*25
            visited[start] = True
            has_lib        = False
            while queue:
                cur = queue.pop(); group.append(cur)
                for nb_pos in ADJ[cur]:
                    if nb[nb_pos] == 0: has_lib = True
                    elif nb[nb_pos] == enemy and not visited[nb_pos]:
                        visited[nb_pos] = True; queue.append(nb_pos)
            for p in range(25):
                if visited[p]: checked[p] = True
            if not has_lib:
                for p in group: nb[p] = player
                changed = True; c_hap = True

    mo_list = []
    if not g_hap and not c_hap:
        for p1, p2 in GANH_PAIRS[sp]:
            if nb[p1] == player and nb[p2] == player:
                for nb_pos in ADJ[sp]:
                    if nb[nb_pos] == enemy: mo_list.append((nb_pos, sp))
                break

    return nb, tuple(mo_list)


def _avoid_rep(flat, player, best_move, current_mo):
    if best_move is None: return best_move
    if current_mo and len(current_mo) == 1: return best_move
    nb, _   = _sim(flat, best_move, player)
    if _board_history.count(tuple(nb)) < 2: return best_move
    for m in _ordered_moves(flat, player, current_mo):
        if m == best_move: continue
        nb2, _ = _sim(flat, m, player)
        if _board_history.count(tuple(nb2)) < 2: return m
    return best_move


def _emergency(flat, player, current_mo):
    moves = _ordered_moves(flat, player, current_mo)
    if not moves: return None
    enemy   = -player
    opp_pos = [p for p in range(25) if flat[p] == enemy]
    def es(m):
        sp, ep = m; s = WFLAT[ep]
        for p1, p2 in GANH_PAIRS[ep]:
            if flat[p1] == enemy and flat[p2] == enemy: s += 10000
        if opp_pos:
            s += (min(abs(sp//5-q//5)+abs(sp%5-q%5) for q in opp_pos) -
                  min(abs(ep//5-q//5)+abs(ep%5-q%5) for q in opp_pos)) * 50
        return s
    return max(moves, key=es)


def _count(flat, player): return flat.count(player)


def move(board, player, remain_time, mo=None):
    global _TT, _killer_moves, _turn_count, _last_board_flat
    _TT = {}; _killer_moves = {}; _turn_count += 1

    flat = [board[r][c] for r in range(5) for c in range(5)]

    if _count(flat, 1) + _count(flat, -1) == 16:
        _last_board_flat = None

    flat_mo = []
    
    if mo: 
        for (r1, c1), (r2, c2) in mo:
            flat_mo.append((r1*5+c1, r2*5+c2))
            
    else:
        if _last_board_flat is not None:
            enemy = -player
            diff_enemy_to_0 = []
            diff_0_to_enemy = []
            
            for p in range(25):
                if _last_board_flat[p] == enemy and flat[p] == 0:
                    diff_enemy_to_0.append(p)
                elif _last_board_flat[p] == 0 and flat[p] == enemy:
                    diff_0_to_enemy.append(p)
            
            if len(diff_enemy_to_0) == 1 and len(diff_0_to_enemy) == 1:
                sp = diff_enemy_to_0[0]
                ep = diff_0_to_enemy[0]
                _, deduced_mo = _sim(_last_board_flat, (sp, ep), enemy)
                flat_mo = list(deduced_mo)

    flat_mo = tuple(flat_mo)
    # ---------------------------------------------------

    start_time = time.time()
    best_move  = None
    my_count   = _count(flat, player)
    opp_count  = _count(flat, -player)
    ratio      = my_count / max(opp_count, 1)
    time_limit = _calc_time(remain_time, ratio, my_count, opp_count)
    MIN_DEPTH  = 2 if opp_count <= 4 else 3

    for depth in range(1, 25):
        if depth >= MIN_DEPTH and time.time() - start_time > time_limit * 0.82:
            break
        try:
            tl_this = time_limit if depth >= MIN_DEPTH else 10.0
            val, m  = _ab(flat, depth, -10**7, 10**7,
                          True, player, start_time, tl_this,
                          my_count, opp_count, flat_mo)
            if m is not None: best_move = m
            if val >=  90000 or val <= -90000: break
        except TimeoutError:
            break

    best_move = _avoid_rep(flat, player, best_move, flat_mo)
    if best_move is None:
        best_move = _emergency(flat, player, flat_mo)

    if best_move is not None:
        nb, _ = _sim(flat, best_move, player)
        _board_history.append(tuple(nb))
        if len(_board_history) > _MAX_HISTORY:
            _board_history.pop(0)
            
        _last_board_flat = nb
        
        sp, ep    = best_move
        best_move = ((sp//5, sp%5), (ep//5, ep%5))

    return best_move


def main2(first='X'):
    board  = init_board()
    player = 1 if first == 'X' else -1
    mo     = []
    count  = 0
    limit  = 100
    time_p1 = 99.0  
    time_p2 = 99.0  

    while True:
        count += 1
        if count > limit:
            X_pieces = count_X(board)
            if X_pieces > 8:   return 1
            elif X_pieces < 8:
                print("So nuoc di ca van vuot 100, va so quan co cua ban < 8")
                return -1
            else:
                print("So nuoc di ca van vuot 100, va so quan co cua ban = 8")
                return 0

        if player == -1:
            t = time.time()
            chose_move = npc_move(board, player, mo)
            time_p2 -= time.time() - t
            if time_p2 <= 0:
                print("Bot O het thoi gian! X thang.")
                return 1
        else:
            t = time.time()
            chose_move = move(copy_board(board), player, time_p1, mo if mo else None)
            e = time.time() - t
            time_p1 -= e
            if e > 3.2:
                print(f"Thoi gian xu ly 1 nuoc vuot 3.2s: {e:.3f}s")
                return -1
            if time_p1 <= 0:
                print("X het tong thoi gian 99s! O thang.")
                return -1

        if chose_move is None:
            return -1 if player == 1 else 1

        if len(mo) > 0 and chose_move not in mo:
            print("Nuoc di mo:", mo)
            print("Lua chon cua ban:", chose_move, "sai")
            return -1

        valid_moves = get_valid_moves(board, player)
        if chose_move not in valid_moves:
            print("Cac nuoc di hop le:", valid_moves)
            print("Lua chon cua ban:", chose_move, "sai")
            return -1

        mo = act_moves(chose_move, player, board)
        player *= -1

    return 0

def test():
    b = init_board()
    print_board(b)
    b[2][2] = 1
    print_board(b)

    mv = ((3, 3), (3, 2))
    ret = act_moves(mv, -1, b)
    b[3][1] = 1
    print_board(b)
    print(ret)

    mv = ((2, 2), (3, 3))
    ret = act_moves(mv, 1, b)
    print_board(b)
    print(ret)

if __name__ == "__main__":
    print(main2())