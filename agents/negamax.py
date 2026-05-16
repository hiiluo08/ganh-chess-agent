import random
import time
from a2_260408 import *

def check_end(board):
    x_has_piece = count_X(board) > 0
    o_has_piece = any(board[i][j] == -1 for i in range(5) for j in range(5))
    x_can_move = len(get_valid_moves(board, 1)) > 0
    o_can_move = len(get_valid_moves(board, -1)) > 0

    x_lost = (not x_has_piece) or (not x_can_move)
    o_lost = (not o_has_piece) or (not o_can_move)

    if x_lost and not o_lost:
        return -1
    if o_lost and not x_lost:
        return 1
    if x_lost and o_lost:
        return 0
    return 0

def move1(board, player, remain_time, mo=None):
    valid_moves = get_valid_moves(board, player)
    
    if len(valid_moves) == 0:
        return None

    if mo is not None and len(mo) > 0:
        forced_moves = [m for m in valid_moves if m in mo]
        if len(forced_moves) > 0:
            valid_moves = forced_moves

    scored_moves = []
    for item in valid_moves:
        start = item[0]
        end = item[1]

        board_copy = copy_board(board)
        board_copy[start[0]][start[1]] = 0
        board_copy[end[0]][end[1]] = player

        score = 0

        enemy = -player
        ganh_targets = ganh(board_copy, end[0], end[1], enemy)
        score += len(ganh_targets) * 30

        board_after = copy_board(board_copy)
        for pos in ganh_targets:
            board_after[pos[0]][pos[1]] = player

        if chet(board_after, enemy):
            score += 50

        own_moves = len(get_valid_moves(board_after, player))
        enemy_moves = len(get_valid_moves(board_after, enemy))
        score += (own_moves - enemy_moves) * 2

        if end in [(2, 2), (1, 2), (2, 1), (2, 3), (3, 2)]:
            score += 3

        scored_moves.append((score, item))

    max_score = max(item[0] for item in scored_moves)
    best_moves = [item[1] for item in scored_moves if item[0] == max_score]
    return random.choice(best_moves)


def main2(first = 'X'):
    board = init_board()
    count = 0
    limit = 100
    
    # THÊM MỚI: Khởi tạo thời gian theo yêu cầu đề bài
    remain_time_player = 99.0 
    
    if first == 'X':
        player = 1
    else:
        player = -1
    mo = []
    
    while(True):
        count = count + 1

        # Hiển thị bàn cờ để dễ theo dõi khi demo
        print(f"--- Lượt {count} ---")
        print_board(board)
        time.sleep(0.3) # Nghỉ xíu cho dễ nhìn
        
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
                
        #b_copy = copy_board(board)
        if player == -1:
            chose_move = npc_move(board, player, mo)
        else:
            t = time.time()
            chose_move = move(board, player, remain_time_player, mo)
            
            e = time.time() - t
            remain_time_player -= e
            
            if e > 3.2: # Thầy để 3.2s thì mình giữ nguyên 3.2s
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
        winner = check_end(board)
        if winner != 0:
            return winner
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



# start


def main_minimax(first='X', max_depth=3):
    """
    Play game with Minimax AI
    first: 'X' or 'O' - who plays first
    max_depth: search depth for minimax
    Returns: 1 if X wins, -1 if O wins, 0 if draw
    """
    board = init_board()
    count = 0
    limit = 100
    
    if first == 'X':
        player = 1
    else:
        player = -1
    
    mo = []
    
    while True:
        count += 1
        
        if count > limit:
            X_pieces = count_X(board)
            if X_pieces > 8:
                print(f"Game over after {count} moves. X wins (pieces: {X_pieces})")
                return 1
            elif X_pieces < 8:
                print(f"Game over after {count} moves. O wins (pieces: {X_pieces})")
                return -1
            else:
                print(f"Game over after {count} moves. Draw (pieces: {X_pieces})")
                return 0
        
        # Choose move using minimax
        chose_move = npc_move_minimax(board, player, depth=max_depth, mo=mo)
        
        if chose_move is None:
            if player == 1:
                print(f"Move {count}: X has no valid moves. O wins!")
                return -1
            else:
                print(f"Move {count}: O has no valid moves. X wins!")
                return 1
        
        # Validate move
        valid_moves = get_valid_moves(board, player)
        if chose_move not in valid_moves:
            print(f"Invalid move: {chose_move}")
            return -1
        
        # Execute move
        mo = act_moves(chose_move, player, board)
        player = player * -1
        
        # Optional: print every 20 moves
        if count % 20 == 0:
            print(f"Move {count}, X has {count_X(board)} pieces")



                         
                
# ============ MINIMAX WITH ALPHA-BETA PRUNING ============

def count_piece(board, player):
    count = 0
    for i in range(5):
        for j in range(5):
            if board[i][j] == player:
                count += 1
    return count


def legal_moves(board, player, mo=None):
    moves = get_valid_moves(board, player)
    if mo and len(mo) > 0:
        forced_moves = [move for move in moves if move in mo]
        if len(forced_moves) > 0:
            return forced_moves
    return moves


def board_to_key(board):
    return tuple(tuple(row) for row in board)


def player_position_score(board, player):
    enemy = -player
    pieces = count_piece(board, player)

    if pieces == 0 or len(get_valid_moves(board, player)) == 0:
        return -100000
    if count_piece(board, enemy) == 0 or len(get_valid_moves(board, enemy)) == 0:
        return 100000

    score = pieces * 120
    score += len(get_valid_moves(board, player)) * 6

    center_weights = {
        (2, 2): 12,
        (1, 2): 6, (2, 1): 6, (2, 3): 6, (3, 2): 6,
        (1, 1): 4, (1, 3): 4, (3, 1): 4, (3, 3): 4,
    }
    for pos, weight in center_weights.items():
        if board[pos[0]][pos[1]] == player:
            score += weight

    components = thanh_phan_lien_thong(board, player)
    khi_map = tim_khi(components, board)
    score += sum(khi_map.values()) * 5

    for khi in khi_map.values():
        if khi <= 1:
            score -= 35

    return score


def evaluate(board, player=1):
    """
    Evaluate board from current player's perspective.
    Higher score means the given player is better.
    """
    return player_position_score(board, player) - player_position_score(board, -player)


def evaluate_detail(board, player=1):
    own_score = player_position_score(board, player)
    enemy_score = player_position_score(board, -player)
    return {
        "player": player,
        "own_score": own_score,
        "enemy_score": enemy_score,
        "evaluate": own_score - enemy_score,
    }


def simulate_move(board, player, move):
    board_copy = copy_board(board)
    next_mo = act_moves(move, player, board_copy)
    return board_copy, next_mo


def score_move_for_ordering(board, player, move):
    before = count_piece(board, player)
    board_after, next_mo = simulate_move(board, player, move)
    after = count_piece(board_after, player)
    end = move[1]
    enemy = -player

    score = (after - before) * 100
    score += len(ganh(board_after, end[0], end[1], enemy)) * 30
    score -= len(next_mo) * 15

    if end == (2, 2):
        score += 12
    elif end in [(1, 2), (2, 1), (2, 3), (3, 2)]:
        score += 6

    score += len(get_valid_moves(board_after, player)) * 2
    score -= len(get_valid_moves(board_after, enemy)) * 2
    return score


def order_moves(board, player, moves):
    return sorted(moves,
                  key=lambda move: score_move_for_ordering(board, player, move),
                  reverse=True)


def negamax(board, depth, alpha, beta, player, mo=None, deadline=None, cache=None):
    if deadline is not None and time.time() >= deadline:
        return evaluate(board, player), None, True

    moves = legal_moves(board, player, mo)
    if depth == 0 or len(moves) == 0:
        return evaluate(board, player), None, False

    if cache is None:
        cache = {}

    key = (board_to_key(board), player, depth, alpha, beta,
           tuple(mo) if mo else ())
    if key in cache:
        return cache[key][0], cache[key][1], False

    best_score = float('-inf')
    best_move = moves[0]

    for move in order_moves(board, player, moves):
        board_copy, next_mo = simulate_move(board, player, move)
        score, _, timed_out = negamax(board_copy, depth - 1, -beta, -alpha,
                                      -player, next_mo, deadline, cache)
        if timed_out:
            return best_score, best_move, True

        score = -score
        if score > best_score:
            best_score = score
            best_move = move

        alpha = max(alpha, score)
        if alpha >= beta:
            break

    cache[key] = (best_score, best_move)
    return best_score, best_move, False


def minimax_move(board, player, depth=4, mo=None, deadline=None, cache=None):
    """
    Find best move using negamax + alpha-beta.
    The mo list is propagated so forced "mo" moves stay legal in search.
    """
    _, best_move, timed_out = negamax(board, depth, float('-inf'), float('inf'),
                                      player, mo, deadline, cache)
    if timed_out:
        return None
    return best_move


def npc_move_minimax(board, player, depth=4, mo=None):
    moves = legal_moves(board, player, mo)
    if len(moves) == 0:
        return None

    best_move = minimax_move(copy_board(board), player, depth, mo)
    return best_move if best_move in moves else moves[0]


# ============ END MINIMAX ============


def move(board, player, remain_time, mo=None):
    """
    AI chính - Minimax with time control
    mo: danh sách các nước bắt buộc (forced moves)
    """
    start_time = time.time()
    deadline = start_time + min(2.75, max(0.2, remain_time - 0.1))

    # Xác định độ sâu
    if remain_time > 50:
        max_depth = 4
    elif remain_time > 20:
        max_depth = 3
    elif remain_time > 8:
        max_depth = 2
    else:
        max_depth = 1

    # ====================== XỬ LÝ FORCED MOVES ======================
    valid_moves = legal_moves(board, player, mo)   

    if not valid_moves:
        return None

    # Nếu chỉ có 1 nước (bắt buộc hoặc duy nhất) → trả về luôn
    if len(valid_moves) == 1:
        return valid_moves[0]

    # Nếu có nhiều nước forced move
    cache = {}
    best_move = valid_moves[0]

    for depth in range(1, max_depth + 1):
        if time.time() >= deadline:
            break
            
        candidate = minimax_move(board, player, depth=depth, 
                                 mo=mo, deadline=deadline, cache=cache)
        
        if candidate and candidate in valid_moves:
            best_move = candidate

    return best_move


                
# Cuối cùng là gọi hàm test
if __name__ == "__main__":
    main2()
                
# print(main2())          
                
                
            