# -*- coding: utf-8 -*-
"""
Created on Thu Apr  8 18:59:30 2021

@author: AZ
"""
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
    new_board = [row[:] for row in board]
    return new_board

def print_board(board):
    for i in range(5):
        for j in range(5):
            if board[4-i][j] == 1:
                print('X', end = ' ')
            elif board[4-i][j] == -1:
                print('O', end = ' ')
            else:
                print('-', end = ' ')
        print()
    print()
    
def dict_neighbors():
    dict_n = {}
    for i in range(5):
        for j in range(5):
            temp = []
            if j == 0:
                temp.append((i, j+1))
            if j == 4:
                temp.append((i, j-1))
            if j > 0 and j < 4:
                temp.append((i, j-1))
                temp.append((i, j+1))
            if i == 0:
                temp.append((i+1, j))
            if i == 4:
                temp.append((i-1, j))
            if i > 0 and i < 4:
                temp.append((i-1, j))
                temp.append((i+1, j))
            if i == j:
                if i == 0:
                    temp.append((i+1, j+1))
                elif i == 4:
                    temp.append((i-1, j-1))
                else:
                    temp.append((i-1, j-1))
                    temp.append((i+1, j+1))
                    temp.append((i+1, j-1))
                    temp.append((i-1, j+1))
            elif i+j == 4:
                if i == 0:
                    temp.append((i+1, j-1))
                elif i == 4:
                    temp.append((i-1, j+1))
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
            dict_n[(i,j)] = temp
    return dict_n

dict_nei = dict_neighbors()

# for item in dict_nei:
#     print(item, dict_nei[item])


def get_valid_moves(board, player):
    re = []
    for i in range(5):
        for j in range(5):
            if board[i][j] == player:
                start = (i,j)
                nei = dict_nei[start]
                for item in nei:
                    if board[item[0]][item[1]] == 0:
                        re.append((start,item))
    return re

def ngang(board, i , j, enemy):
    ret = []
    if (board[i][j-1] == enemy) and (board[i][j-1] == board[i][j+1]):
        ret.append((i, j-1))
        ret.append((i, j+1)) 
    #print("ngang")
    return ret

def doc(board, i, j, enemy):
    ret = []
    if (board[i+1][j] == enemy) and (board[i+1][j] == board[i-1][j]):
        ret.append((i+1, j))
        ret.append((i-1, j))
    #print("doc")
    return ret

def cheo_1(board, i, j, enemy):
    ret = []
    if (board[i+1][j-1] == enemy) and (board[i+1][j-1] == board[i-1][j+1]):
        ret.append((i+1, j-1))
        ret.append((i-1, j+1))
    #print("cheo_1")
    return ret

def cheo_2(board, i, j, enemy):
    ret = []
    if (board[i+1][j+1] == enemy) and (board[i+1][j+1] == board[i-1][j-1]):
        ret.append((i+1, j+1))
        ret.append((i-1, j-1)) 
    #print("cheo_2")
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
    ret = [(i,j)]
    candidates = list(dict_nei[(i,j)])
    for item in candidates:
        if board[item[0]][item[1]] == enemy and item not in ret:
            ret.append(item)
            temp = dict_nei[item]
            for k in temp:
                if k not in candidates:
                    candidates.append(k)
    return ret

def thanh_phan_lien_thong(board, enemy):
    lien_thong = []
    for i in range(5):
        for j in range(5):
            add = True
            if board[i][j] == enemy:
                for l_temp in lien_thong:
                    if (i, j) in l_temp:
                        add = False
                if(add):
                    lien_thong.append(tim_lien_thong(i, j, enemy, board))
    return lien_thong

def tim_khi(tplt, board):
    tap_khi = dict()
    for i in range(len(tplt)):
        item_set = tplt[i]
        temp = []
        for item in item_set:
            neighbors = dict_nei[item]
            for nei in neighbors:
                if nei not in temp and board[nei[0]][nei[1]] == 0:
                    temp.append(nei)
        tap_khi[i] = len(temp)
    return tap_khi
                    

def chet(board, enemy):
    player = -1*enemy
    tplt = thanh_phan_lien_thong(board, enemy)
    khi = tim_khi(tplt, board) 
    ret = False # khong chet duoc
    for i in range(len(khi)):
        if khi[i] == 0:
            ret = True
            for (i, j) in tplt[i]:
                board[i][j] = player
    return ret
            
def act_moves(move, player, board):
    start = move[0]
    end = move[1]
    
    board[start[0]][start[1]] = 0   
    board[end[0]][end[1]] = player
    # ganh
    list_ganh = ganh(board, end[0], end[1], player*-1)
    for item in list_ganh:
        board[item[0]][item[1]] = player
    # chet
    ret2 = chet(board, player*-1)
    # mo
    mo = []
    if len(list_ganh) == 0 and not ret2:
        list_nei = dict_nei[start]
        for item in list_nei:
            if board[item[0]][item[1]] == -1 * player:
                board_copy = copy_board(board)
                move_temp = (item, start)
                ret_temp = ganh(board_copy, start[0], start[1], player)
                if len(ret_temp) > 0:
                    mo.append(move_temp)
    return mo

def npc_move(board, player, mo = None):
    moves = get_valid_moves(board, player)
    if len(moves) == 0:
        return None
    if len(mo) > 0:
        for move in moves:
            if move in mo:
                return move
    index_move = random.randint(0, len(moves) - 1)
    chose_move = moves[index_move]
    for item in moves:
        end = item[1]
        board_copy = copy_board(board)
        enemy = player * (-1)
        l_ganh = ganh(board_copy, end[0], end[1], enemy)
        if len(l_ganh) > 0:
            chose_move = item
            return chose_move

        start = item[0]
        end = item[1]
        board_copy = copy_board(board)
        board_copy[start[0]][start[1]] = 0   
        board_copy[end[0]][end[1]] = player
        if chet(board_copy, -1*player):
            return item
    return chose_move               



def count_X(board):
    count = 0
    for i in range(5):
        for j in range(5):
            if board[i][j] == 1:
                count = count + 1
    return count

def main2(first = 'X'):
    board = init_board()
    count = 0
    limit = 100
    if first == 'X':
        player = 1
    else:
        player = -1
    mo = []
    while(True):
        count = count + 1
        # print(count)
        # print_board(board)
        if(count > limit):
            X_pieces = count_X(board)
            if X_pieces > 8:
                return 1
            elif X_pieces < 8:
                print("So nuoc di ca van vuot 100, va so quan co cua ban < 8")
                return -1
            else:
                print("So nuoc di ca van vuot 100, va so quan co cua ban = 8")
                return 0
        b_copy = copy_board(board)
        if player == -1:
            chose_move = npc_move(board, player, mo)
        else:
            t = time.time()
            chose_move = move(b_copy, player, 99)
            #chose_move = npc_move(board, player, mo)
            e = time.time() - t
            if e > 3.2:
                print("Thoi gian xu ly vuot 3.2 giay")
                return -1
        if chose_move == None:
            if player == 1:
                print("Khong chon duoc nuoc di")
                return -1
            else:
                return 1
        if player == 1 or player == -1:
            if len(mo) > 0:
                # print(mo)
                if chose_move not in mo:
                    print("Nuoc di mo: ", mo)
                    print("Lua chon cua ban: ", chose_move, " sai")
                    return -1
            valid_moves = get_valid_moves(board, player)
            if chose_move not in valid_moves:
                print("Cac nuoc di hop le: ", valid_moves)
                print("Lua chon cua ban: ", chose_move, " sai")
                return -1
        mo = act_moves(chose_move, player, board)
        player = player * -1
        
    return 0          




def test():
    b = init_board()
    print_board(b)
    b[2][2] = 1
    
    print_board(b)
    
    move = ((3, 3), (3, 2))
    ret = act_moves(move, -1, b)
    b[3][1] = 1
    print_board(b)
    print(ret)
    move = ((2, 2), (3, 3))
    ret = act_moves(move, 1, b)
    print_board(b)
    print(ret)


history = []

def simulate(board, move, player):
    b = copy_board(board)

    start, end = move

    b[start[0]][start[1]] = 0
    b[end[0]][end[1]] = player

    # ganh
    g = ganh(b, end[0], end[1], -player)
    for i, j in g:
        b[i][j] = player

    # chet
    chet(b, -player)

    return b


# ================= EVALUATION =================
def evaluate(board, player):
    my = 0
    opp = 0
    center_bonus = 0
    mobility = len(get_valid_moves(board, player)) - len(get_valid_moves(board, -player))

    center = [(2,2),(2,1),(2,3),(1,2),(3,2)]

    for i in range(5):
        for j in range(5):
            if board[i][j] == player:
                my += 1
                if (i, j) in center:
                    center_bonus += 1
            elif board[i][j] == -player:
                opp += 1
                if (i, j) in center:
                    center_bonus -= 1

    return 100*(my - opp) + 15*mobility + 30*center_bonus


# ================= MO DETECTION =================
def get_mo_moves(board, player):
    mo = []

    for m in get_valid_moves(board, player):
        temp = copy_board(board)
        act_moves(m, player, temp)

        before = sum(board[i][j] == -player for i in range(5) for j in range(5))
        after  = sum(temp[i][j] == -player for i in range(5) for j in range(5))

        if after < before:
            mo.append(m)

    return mo


# ================= MOVE ORDERING =================
def order_moves(board, moves, player):
    def score(m):
        b = simulate(board, m, player)
        my = sum(b[i][j] == player for i in range(5) for j in range(5))
        opp = sum(b[i][j] == -player for i in range(5) for j in range(5))
        return my - opp

    return sorted(moves, key=score, reverse=True)


# ================= ALPHA-BETA =================
def alphabeta(board, depth, alpha, beta, maximizing, player, start_time, time_limit):
    if time.time() - start_time > time_limit or depth == 0:
        return evaluate(board, player), None

    cur = player if maximizing else -player
    moves = get_valid_moves(board, cur)

    if not moves:
        return evaluate(board, player), None

    mo = get_mo_moves(board, cur)
    if mo:
        moves = mo

    moves = order_moves(board, moves, cur)

    best_move = None

    if maximizing:
        value = -10**9
        for m in moves:
            b = simulate(board, m, cur)

            score, _ = alphabeta(b, depth-1, alpha, beta, False, player, start_time, time_limit)

            if score > value:
                value = score
                best_move = m

            alpha = max(alpha, value)
            if beta <= alpha:
                break

        return value, best_move

    else:
        value = 10**9
        for m in moves:
            b = simulate(board, m, cur)

            score, _ = alphabeta(b, depth-1, alpha, beta, True, player, start_time, time_limit)

            if score < value:
                value = score
                best_move = m

            beta = min(beta, value)
            if beta <= alpha:
                break

        return value, best_move


# ================= MOVE =================
def move(board, player, remain_time):
    global history

    moves = get_valid_moves(board, player)
    if not moves:
        return None

    start_time = time.time()

    mo_moves = get_mo_moves(board, player)

    if mo_moves:
        moves = mo_moves

    if remain_time > 40:
        depth = 4
    elif remain_time > 15:
        depth = 3
    else:
        depth = 2

    best_score = -10**9
    best_moves = []

    for m in moves:
        b = simulate(board, m, player)

        score, _ = alphabeta(
            b,
            depth-1,
            -10**9,
            10**9,
            False,
            player,
            start_time,
            2.7
        )

        if score > best_score:
            best_score = score
            best_moves = [m]
        elif score == best_score:
            best_moves.append(m)

    if not best_moves:
        best_moves = moves

    chosen = random.choice(best_moves)

    history.append(copy_board(board))
    return chosen
 
# ================= MAIN TEST =================
if __name__ == "__main__":
    win = 0
    lose = 0

    for i in range(100):
        history.clear()
        result = main2('X')

        if result == 1:
            win += 1
        else:
            lose += 1

        print(f"Game {i+1}: {'WIN' if result == 1 else 'LOSE'}")
        print("Win:", win, "Lose:", lose)
        print("-"*30)

    print("FINAL:", win, lose)