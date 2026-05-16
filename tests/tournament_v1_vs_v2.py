"""
Tournament: submission/2311997.py (v1) vs submission/2311997_2.py (v2).
Usage: python tests/tournament_v1_vs_v2.py --games 50 [--debug]
"""
import argparse
import importlib.util
import io
import os
import sys
import time
from collections import Counter

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


print('Loading agents...', flush=True)
v1_mod = _load(os.path.join(ROOT, 'submission', '2311997.py'), 'v1_agent')
v2_mod = _load(os.path.join(ROOT, 'submission', '2311997_2.py'), 'v2_agent')
ref_mod = _load(os.path.join(ROOT, 'a2_260408.py'), 'ref_engine')
print('Done.', flush=True)
print('Both agents are minimax-only.\n', flush=True)

_init_board = ref_mod.init_board
_copy_board = ref_mod.copy_board
_valid_moves = ref_mod.get_valid_moves
_act_moves = ref_mod.act_moves
_count_X = ref_mod.count_X

MAX_MOVES = 100
TIME_PER_PLAYER = 160.0
TIME_LIMIT_MOVE = 3.2

AGENTS = {
    'v1': {'fn': v1_mod.move, 'label': 'v1 (2311997)'},
    'v2': {'fn': v2_mod.move, 'label': 'v2 (2311997_2)'},
}


def _format_board(board):
    symbols = {1: 'X', -1: 'O', 0: '.'}
    return '\n'.join('    ' + ' '.join(symbols[cell] for cell in row) for row in board)


def _reason_key(note):
    n = note.lower()
    if 'violated mo rule' in n:
        return 'vi_pham_mo'
    if 'illegal move' in n:
        return 'illegal_move'
    if 'returned none' in n:
        return 'returned_none'
    if 'tle' in n:
        return 'tle'
    if 'crash' in n:
        return 'crash'
    if '100-move' in n:
        return '100_move'
    return 'other'


def _print_failure_debug(game_no, move_no, label, side, player, board, chosen, valid, mo, note, elapsed=None, remain_before=None):
    print('\n[DEBUG FAILURE]')
    print(f'  game={game_no} move={move_no} agent={label} side={side} player={player}')
    print(f'  reason={note}')
    if elapsed is not None and remain_before is not None:
        print(f'  elapsed={elapsed:.3f}s remain_before={remain_before:.3f}s')
    print(f'  chosen={chosen}')
    print(f'  required_mo={mo}')
    print(f'  valid_moves={valid}')
    print('  board:')
    print(_format_board(board), flush=True)


def play_game(x_name, o_name, game_no=None, debug=False):
    board = _init_board()
    player = 1
    mo = []
    count = 0
    remain = {1: TIME_PER_PLAYER, -1: TIME_PER_PLAYER}

    while True:
        count += 1
        if count > MAX_MOVES:
            n_x = _count_X(board)
            if n_x > 8:
                return x_name, '100-move limit (X leads)', count
            if n_x < 8:
                return o_name, '100-move limit (O leads)', count
            return None, '100-move limit (draw)', count

        is_x = player == 1
        name = x_name if is_x else o_name
        loser = o_name if is_x else x_name
        label = AGENTS[name]['label']
        side = 'X' if is_x else 'O'
        fn = AGENTS[name]['fn']

        b_copy = _copy_board(board)
        remain_before = remain[player]
        t0 = time.time()
        try:
            chosen = fn(b_copy, player, remain_before)
        except Exception as exc:
            note = f'{label}({side}) crash: {exc}'
            if debug:
                valid = _valid_moves(board, player)
                _print_failure_debug(game_no, count, label, side, player, board, None, valid, mo, note)
            return loser, note, count

        elapsed = time.time() - t0
        remain[player] -= elapsed
        valid = _valid_moves(board, player)

        if elapsed > TIME_LIMIT_MOVE:
            note = f'{label}({side}) TLE {elapsed:.2f}s'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return loser, note, count
        if chosen is None:
            note = f'{label}({side}) returned None'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return loser, note, count
        if mo and chosen not in mo:
            note = f'{label}({side}) violated mo rule'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return loser, note, count
        if chosen not in valid:
            note = f'{label}({side}) illegal move'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return loser, note, count

        mo = _act_moves(chosen, player, board)
        player = -player


def run_tournament(total_games=50, debug=False):
    half = total_games // 2
    sep = '=' * 72
    sep2 = '-' * 72

    print(sep)
    print('  v1 2311997.py vs v2 2311997_2.py')
    print(f'  {half} games v1=X + {total_games - half} games v2=X = {total_games} total')
    print(sep)

    wins = {'v1': 0, 'v2': 0, None: 0}
    notes = []
    move_counts = []

    for g in range(1, total_games + 1):
        if g <= half:
            x_name, o_name = 'v1', 'v2'
        else:
            x_name, o_name = 'v2', 'v1'

        winner, note, move_count = play_game(x_name, o_name, game_no=g, debug=debug)
        wins[winner] += 1
        notes.append((g, x_name, o_name, winner, note))
        move_counts.append(move_count)

        if winner is None:
            w_str = 'DRAW'
        else:
            w_str = f'{AGENTS[winner]["label"]} wins'
        side_str = f'[{x_name}=X|{o_name}=O]'
        print(f'  G{g:3d} {side_str:<18} -> {w_str}')
        print(f'       {note}  (move {move_count})', flush=True)

    print(f'\n{sep}')
    print('  RESULTS')
    print(sep2)
    print(f'  v1 wins     : {wins["v1"]:>3}')
    print(f'  v2 wins     : {wins["v2"]:>3}')
    print(f'  Draws       : {wins[None]:>3}')
    print(f'  Total games : {total_games}')

    v1_wr = 100 * wins['v1'] / total_games if total_games else 0.0
    v2_wr = 100 * wins['v2'] / total_games if total_games else 0.0
    avg_moves = sum(move_counts) / len(move_counts) if move_counts else 0.0
    print(f'\n  Win rate  v1: {v1_wr:.1f}%  |  v2: {v2_wr:.1f}%')
    print(f'  Avg game length: {avg_moves:.1f} moves')

    losses = {'v1': Counter(), 'v2': Counter()}
    detailed_losses = []
    for g, x_name, o_name, winner, note in notes:
        if winner is None:
            continue
        loser = o_name if winner == x_name else x_name
        losses[loser][_reason_key(note)] += 1
        detailed_losses.append((g, loser, note))

    print(f'\n{sep2}')
    print('  LOSS BREAKDOWN')
    print(sep2)
    print(f'  v1 losses ({wins["v2"]} total): {dict(losses["v1"]) or "none"}')
    print(f'  v2 losses ({wins["v1"]} total): {dict(losses["v2"]) or "none"}')

    print(f'\n{sep2}')
    print('  DETAILED LOSS REASONS')
    print(sep2)
    if detailed_losses:
        for g, loser, note in detailed_losses:
            print(f'  G{g:3d}: {AGENTS[loser]["label"]} lost — {note}')
    else:
        print('  No losses; all games were draws.')

    print(f'\n{sep}')
    if wins['v2'] > wins['v1']:
        diff = wins['v2'] - wins['v1']
        print(f'  VERDICT: v2 is BETTER by {diff} wins ({v2_wr:.1f}% vs {v1_wr:.1f}%)')
    elif wins['v1'] > wins['v2']:
        diff = wins['v1'] - wins['v2']
        print(f'  VERDICT: v1 is BETTER by {diff} wins ({v1_wr:.1f}% vs {v2_wr:.1f}%)')
    else:
        print(f'  VERDICT: TIED at {wins["v1"]} wins each')
    print(sep)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=50, help='Total number of games to play')
    parser.add_argument('--debug', action='store_true', help='Print board details on failures')
    parser.add_argument('--debug-mo', action='store_true', help='Alias for --debug')
    args = parser.parse_args()
    run_tournament(total_games=args.games, debug=args.debug or args.debug_mo)
