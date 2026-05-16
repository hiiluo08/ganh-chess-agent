"""
Tournament: submission/2311997_2311805_2313488.py vs random_agent.py from teacher files.
Usage: python tests/tournament_submission_vs_teacher.py --games 50 [--debug]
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
submission_mod = _load(os.path.join(ROOT, 'submission', '2311997_2311805_2313488.py'), 'submission_2311997_2311805_2313488')
teacher_mod = _load(os.path.join(ROOT, 'random_agent.py'), 'teacher_random_agent')
ref_mod = _load(os.path.join(ROOT, 'a2_260408.py'), 'teacher_ref_engine')
print('Done.\n', flush=True)

_init_board = ref_mod.init_board
_copy_board = ref_mod.copy_board
_valid_moves = ref_mod.get_valid_moves
_act_moves = ref_mod.act_moves
_count_X = ref_mod.count_X

MAX_MOVES = 100
TIME_PER_PLAYER = 99.0
TIME_LIMIT_MOVE = 3.0

AGENTS = {
    'submission': {'fn': submission_mod.move, 'label': '2311997_2311805_2313488'},
    'teacher': {'fn': teacher_mod.move, 'label': 'teacher random_agent'},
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
    if 'time budget exhausted' in n:
        return 'out_of_total_time'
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
        winner_on_failure = o_name if is_x else x_name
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
            return winner_on_failure, note, count

        elapsed = time.time() - t0
        remain[player] -= elapsed
        valid = _valid_moves(board, player)

        if remain[player] < 0:
            note = f'{label}({side}) time budget exhausted'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return winner_on_failure, note, count
        if elapsed > TIME_LIMIT_MOVE:
            note = f'{label}({side}) TLE {elapsed:.2f}s'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return winner_on_failure, note, count
        if chosen is None:
            note = f'{label}({side}) returned None'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return winner_on_failure, note, count
        if mo and chosen not in mo:
            note = f'{label}({side}) violated mo rule'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return winner_on_failure, note, count
        if chosen not in valid:
            note = f'{label}({side}) illegal move'
            if debug:
                _print_failure_debug(game_no, count, label, side, player, board, chosen, valid, mo, note, elapsed, remain_before)
            return winner_on_failure, note, count

        mo = _act_moves(chosen, player, board)
        player = -player


def run_tournament(total_games=50, debug=False):
    half = total_games // 2
    sep = '=' * 72
    sep2 = '-' * 72

    print(sep)
    print('  submission/2311997_2311805_2313488.py vs teacher random_agent.py')
    print(f'  {half} games submission=X + {total_games - half} games teacher=X = {total_games} total')
    print(sep)

    wins = {'submission': 0, 'teacher': 0, None: 0}
    notes = []
    move_counts = []

    for g in range(1, total_games + 1):
        if g <= half:
            x_name, o_name = 'submission', 'teacher'
        else:
            x_name, o_name = 'teacher', 'submission'

        winner, note, move_count = play_game(x_name, o_name, game_no=g, debug=debug)
        wins[winner] += 1
        notes.append((g, x_name, o_name, winner, note))
        move_counts.append(move_count)

        if winner is None:
            w_str = 'DRAW'
        else:
            w_str = f'{AGENTS[winner]["label"]} wins'
        side_str = f'[{x_name}=X|{o_name}=O]'
        print(f'  G{g:3d} {side_str:<28} -> {w_str}')
        print(f'       {note}  (move {move_count})', flush=True)

    print(f'\n{sep}')
    print('  RESULTS')
    print(sep2)
    print(f'  submission wins : {wins["submission"]:>3}')
    print(f'  teacher wins    : {wins["teacher"]:>3}')
    print(f'  Draws           : {wins[None]:>3}')
    print(f'  Total games     : {total_games}')

    submission_wr = 100 * wins['submission'] / total_games if total_games else 0.0
    teacher_wr = 100 * wins['teacher'] / total_games if total_games else 0.0
    avg_moves = sum(move_counts) / len(move_counts) if move_counts else 0.0
    print(f'\n  Win rate  submission: {submission_wr:.1f}%  |  teacher: {teacher_wr:.1f}%')
    print(f'  Avg game length: {avg_moves:.1f} moves')

    losses = {'submission': Counter(), 'teacher': Counter()}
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
    print(f'  submission losses ({wins["teacher"]} total): {dict(losses["submission"]) or "none"}')
    print(f'  teacher losses ({wins["submission"]} total): {dict(losses["teacher"]) or "none"}')

    print(f'\n{sep2}')
    print('  DETAILED LOSS REASONS')
    print(sep2)
    if detailed_losses:
        for g, loser, note in detailed_losses:
            print(f'  G{g:3d}: {AGENTS[loser]["label"]} lost — {note}')
    else:
        print('  No losses; all games were draws.')

    print(f'\n{sep}')
    if wins['submission'] > wins['teacher']:
        diff = wins['submission'] - wins['teacher']
        print(f'  VERDICT: submission is BETTER by {diff} wins ({submission_wr:.1f}% vs {teacher_wr:.1f}%)')
    elif wins['teacher'] > wins['submission']:
        diff = wins['teacher'] - wins['submission']
        print(f'  VERDICT: teacher is BETTER by {diff} wins ({teacher_wr:.1f}% vs {submission_wr:.1f}%)')
    else:
        print(f'  VERDICT: TIED at {wins["submission"]} wins each')
    print(sep)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=50, help='Total number of games to play')
    parser.add_argument('--debug', action='store_true', help='Print board details on failures')
    parser.add_argument('--debug-mo', action='store_true', help='Alias for --debug')
    args = parser.parse_args()
    run_tournament(total_games=args.games, debug=args.debug or args.debug_mo)
