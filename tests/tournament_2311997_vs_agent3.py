"""
Tournament: submission/2311997_2.py vs agents/agent_6.py.
Usage: python tests/tournament_2311997_2_vs_agent6.py --games 50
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
my_mod = _load(os.path.join(ROOT, 'submission', '2311997_2.py'), 'agent_2311997_2')
agent6_mod = _load(os.path.join(ROOT, 'agents', 'agent_6.py'), 'agent_6')
ref_mod = _load(os.path.join(ROOT, 'a2_260408.py'), 'ref_engine')
print('Done.\n', flush=True)

_init_board = ref_mod.init_board
_copy_board = ref_mod.copy_board
_valid_moves = ref_mod.get_valid_moves
_act_moves = ref_mod.act_moves
_count_X = ref_mod.count_X

MAX_MOVES = 100
TIME_PER_PLAYER = 160.0
TIME_LIMIT_MOVE = 3.2

AGENTS = {
    '2311997_2': {'fn': my_mod.move, 'label': '2311997_2'},
    'agent6': {'fn': agent6_mod.move, 'label': 'agent_6'},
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


def _print_failure_debug(game_no, move_no, label, side, board, chosen, valid, mo, note):
    print('\n[DEBUG FAILURE]')
    print(f'  game={game_no} move={move_no} agent={label} side={side}')
    print(f'  reason={note}')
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
            return loser, f'{label}({side}) crash: {exc}', count

        elapsed = time.time() - t0
        remain[player] -= elapsed

        if elapsed > TIME_LIMIT_MOVE:
            return loser, f'{label}({side}) TLE {elapsed:.2f}s', count
        if chosen is None:
            return loser, f'{label}({side}) returned None', count

        valid = _valid_moves(board, player)
        if mo and chosen not in mo:
            note = f'{label}({side}) violated mo rule'
            if debug:
                _print_failure_debug(game_no, count, label, side, board, chosen, valid, mo, note)
            return loser, note, count
        if chosen not in valid:
            note = f'{label}({side}) illegal move'
            if debug:
                _print_failure_debug(game_no, count, label, side, board, chosen, valid, mo, note)
            return loser, note, count

        mo = _act_moves(chosen, player, board)
        player = -player


def run_tournament(total_games=50, debug=False):
    half = total_games // 2
    sep = '=' * 72
    sep2 = '-' * 72

    print(sep)
    print('  2311997_2.py vs agent_6.py')
    print(f'  {half} games 2311997_2=X + {total_games - half} games agent_6=X = {total_games} total')
    print(sep)

    wins = {'2311997_2': 0, 'agent6': 0, None: 0}
    notes = []
    move_counts = []

    for g in range(1, total_games + 1):
        if g <= half:
            x_name, o_name = '2311997_2', 'agent6'
        else:
            x_name, o_name = 'agent6', '2311997_2'

        winner, note, move_count = play_game(x_name, o_name, game_no=g, debug=debug)
        wins[winner] += 1
        notes.append((g, x_name, o_name, winner, note))
        move_counts.append(move_count)

        if winner is None:
            w_str = 'DRAW'
        else:
            w_str = f'{AGENTS[winner]["label"]} wins'
        side_str = f'[{x_name}=X|{o_name}=O]'
        print(f'  G{g:3d} {side_str:<24} -> {w_str}')
        print(f'       {note}  (move {move_count})', flush=True)

    print(f'\n{sep}')
    print('  RESULTS')
    print(sep2)
    print(f'  2311997_2 wins : {wins["2311997_2"]:>3}')
    print(f'  agent_6 wins : {wins["agent6"]:>3}')
    print(f'  Draws        : {wins[None]:>3}')
    print(f'  Total games  : {total_games}')

    my_wr = 100 * wins['2311997_2'] / total_games if total_games else 0.0
    agent6_wr = 100 * wins['agent6'] / total_games if total_games else 0.0
    avg_moves = sum(move_counts) / len(move_counts) if move_counts else 0.0
    print(f'\n  Win rate  2311997_2: {my_wr:.1f}%  |  agent_6: {agent6_wr:.1f}%')
    print(f'  Avg game length: {avg_moves:.1f} moves')

    losses = {'2311997_2': Counter(), 'agent6': Counter()}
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
    print(f'  2311997_2 losses ({wins["agent6"]} total): {dict(losses["2311997_2"]) or "none"}')
    print(f'  agent_6 losses ({wins["2311997_2"]} total): {dict(losses["agent6"]) or "none"}')

    print(f'\n{sep2}')
    print('  DETAILED LOSS REASONS')
    print(sep2)
    if detailed_losses:
        for g, loser, note in detailed_losses:
            print(f'  G{g:3d}: {AGENTS[loser]["label"]} lost — {note}')
    else:
        print('  No losses; all games were draws.')

    print(f'\n{sep}')
    if wins['2311997_2'] > wins['agent6']:
        diff = wins['2311997_2'] - wins['agent6']
        print(f'  VERDICT: 2311997_2 is BETTER by {diff} wins ({my_wr:.1f}% vs {agent6_wr:.1f}%)')
    elif wins['agent6'] > wins['2311997_2']:
        diff = wins['agent6'] - wins['2311997_2']
        print(f'  VERDICT: agent_6 is BETTER by {diff} wins ({agent6_wr:.1f}% vs {my_wr:.1f}%)')
    else:
        print(f'  VERDICT: TIED at {wins["2311997_2"]} wins each')
    print(sep)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=50, help='Total number of games to play')
    parser.add_argument('--debug', action='store_true', help='Print board details on illegal/mo failures')
    args = parser.parse_args()
    run_tournament(total_games=args.games, debug=args.debug)
