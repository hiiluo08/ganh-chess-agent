"""
3-way Round-Robin Tournament
=============================
Participants:
  Luong  (2311997)  : submission/2311997.py   -- MCTS/Minimax, mo-aware
  Toan   (agent_1)  : agents/agent_1.py       -- alpha-beta, mo partially handled
  Lam    (agent_2)  : agents/agent_2.py       -- negamax+TT+ID, mo ignored at root

Format: Full round-robin.
  Each of the 3 pairs plays GAMES_PER_SIDE games with agent A as X
  and GAMES_PER_SIDE games with agent A as O.
  Default GAMES_PER_SIDE=20 -> 3 pairs * 2 sides * 20 = 120 games total.

Scoring: Win=2pts, Draw=1pt, Loss=0pt
Rule enforcement: a2_260408 reference engine (all mo/ganh/chet rules).

Each game records the loss reason for per-agent analysis at the end.

Usage:
    python tests/tournament_3way.py
    python tests/tournament_3way.py --per-side 20
"""

import sys, os, time, importlib.util, argparse, collections

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)


# ── Load modules ──────────────────────────────────────────────────────────────

def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


print("Loading agents...", flush=True)
luong_mod = _load(os.path.join(ROOT, 'submission', '2311997.py'),  'luong_agent')
toan_mod  = _load(os.path.join(ROOT, 'agents', 'agent_1.py'),      'toan_agent')
lam_mod   = _load(os.path.join(ROOT, 'agents', 'agent_2.py'),      'lam_agent')
ref_mod   = _load(os.path.join(ROOT, 'a2_260408.py'),              'ref_engine')
print("Done.\n", flush=True)

_init_board  = ref_mod.init_board
_copy_board  = ref_mod.copy_board
_valid_moves = ref_mod.get_valid_moves
_act_moves   = ref_mod.act_moves
_count_X     = ref_mod.count_X

# ── Agent registry ────────────────────────────────────────────────────────────

AGENTS = {
    'Luong': {'fn': luong_mod.move, 'label': 'Luong (2311997)'},
    'Toan':  {'fn': toan_mod.move,  'label': 'Toan  (agent_1)'},
    'Lam':   {'fn': lam_mod.move,   'label': 'Lam   (agent_2)'},
}
AGENT_NAMES = ['Luong', 'Toan', 'Lam']

# ── Game constants ────────────────────────────────────────────────────────────

MAX_MOVES       = 100
TIME_PER_PLAYER = 160.0   # 3.2s x 50 moves
TIME_LIMIT_MOVE = 3.2


# ── Loss reason categories ────────────────────────────────────────────────────

def _categorize(note):
    n = note.lower()
    if 'vi pham luat mo' in n or 'vi ph' in n:
        return 'vi_pham_mo'
    if 'tle' in n or 'thoi gian' in n:
        return 'tle'
    if 'crash' in n or 'exception' in n:
        return 'crash'
    if 'khong hop le' in n or 'nuoc di' in n:
        return 'illegal_move'
    if 'tra ve none' in n or 'none' in n:
        return 'returned_none'
    if '100-move' in n or 'limit' in n:
        return '100_move_limit'
    return 'other'


# ── Single game ───────────────────────────────────────────────────────────────

def play_game(x_name, o_name):
    """Play one game. Returns (winner_name_or_None, note, reason_category).
    winner=None means draw."""
    x_fn = AGENTS[x_name]['fn']
    o_fn = AGENTS[o_name]['fn']
    x_label = AGENTS[x_name]['label']
    o_label = AGENTS[o_name]['label']

    board  = _init_board()
    player = 1
    mo     = []
    count  = 0
    remain = {1: TIME_PER_PLAYER, -1: TIME_PER_PLAYER}

    while True:
        count += 1

        if count > MAX_MOVES:
            n_x = _count_X(board)
            if n_x > 8:
                note = f"100-move limit, X={n_x} pieces"
                return x_name, note, '100_move_limit'
            elif n_x < 8:
                note = f"100-move limit, X={n_x} pieces"
                return o_name, note, '100_move_limit'
            else:
                note = "100-move limit, X=8 pieces (draw)"
                return None, note, '100_move_limit'

        is_x   = (player == 1)
        fn     = x_fn    if is_x else o_fn
        label  = x_label if is_x else o_label
        name   = x_name  if is_x else o_name
        loser  = o_name  if is_x else x_name
        side   = "X"     if is_x else "O"

        b_copy = _copy_board(board)
        t0 = time.time()
        try:
            chosen = fn(b_copy, player, remain[player])
        except Exception as exc:
            note = f"{label} ({side}) crash: {exc}"
            return loser, note, 'crash'

        elapsed = time.time() - t0
        remain[player] -= elapsed

        if elapsed > TIME_LIMIT_MOVE:
            note = f"{label} ({side}) TLE {elapsed:.2f}s"
            return loser, note, 'tle'

        if chosen is None:
            note = f"{label} ({side}) returned None"
            return loser, note, 'returned_none'

        valid = _valid_moves(board, player)
        if mo and chosen not in mo:
            note = f"{label} ({side}) violated mo rule"
            return loser, note, 'vi_pham_mo'
        if chosen not in valid:
            note = f"{label} ({side}) illegal move"
            return loser, note, 'illegal_move'

        mo     = _act_moves(chosen, player, board)
        player = -player


# ── Tournament ────────────────────────────────────────────────────────────────

GameResult = collections.namedtuple('GameResult', [
    'game_no', 'x_name', 'o_name', 'winner', 'note', 'reason'
])


def run_tournament(games_per_side=20):
    results = []
    game_no = 0

    # Standings: points, wins, draws, losses per agent
    pts   = {n: 0 for n in AGENT_NAMES}
    wins  = {n: 0 for n in AGENT_NAMES}
    draws = {n: 0 for n in AGENT_NAMES}
    losses= {n: 0 for n in AGENT_NAMES}

    # Head-to-head wins[A][B] = games A won against B
    h2h = {a: {b: 0 for b in AGENT_NAMES} for a in AGENT_NAMES}

    # Loss reasons per agent: {agent: Counter}
    loss_reasons = {n: collections.Counter() for n in AGENT_NAMES}

    total_games = 3 * 2 * games_per_side

    SEP  = "=" * 72
    SEP2 = "-" * 72

    print(SEP)
    print(f"  3-WAY ROUND-ROBIN TOURNAMENT  --  {total_games} games total")
    print(f"  Luong (2311997)  vs  Toan (agent_1)  vs  Lam (agent_2)")
    print(f"  {games_per_side} games per side per pair  |  Scoring: Win=2, Draw=1, Loss=0")
    print(SEP)

    pairs = [
        ('Luong', 'Toan'),
        ('Luong', 'Lam'),
        ('Toan',  'Lam'),
    ]

    for a_name, b_name in pairs:
        a_label = AGENTS[a_name]['label']
        b_label = AGENTS[b_name]['label']
        print(f"\n{'─'*72}")
        print(f"  MATCHUP: {a_label}  vs  {b_label}")
        print(f"  Games 1-{games_per_side}: {a_name}=X  |  Games {games_per_side+1}-{2*games_per_side}: {b_name}=X")
        print(f"{'─'*72}")

        for side_round in range(2):
            if side_round == 0:
                x_name, o_name = a_name, b_name
            else:
                x_name, o_name = b_name, a_name

            for g in range(games_per_side):
                game_no += 1
                winner, note, reason = play_game(x_name, o_name)

                # Update scores
                if winner is None:
                    pts[x_name] += 1
                    pts[o_name] += 1
                    draws[x_name] += 1
                    draws[o_name] += 1
                    w_str = "DRAW"
                else:
                    loser = o_name if winner == x_name else x_name
                    pts[winner]  += 2
                    wins[winner] += 1
                    losses[loser]+= 1
                    h2h[winner][loser] += 1
                    loss_reasons[loser][reason] += 1
                    w_str = f"{AGENTS[winner]['label']} wins"

                results.append(GameResult(game_no, x_name, o_name, winner, note, reason))

                # Per-game line
                side_info = f"[{x_name}=X | {o_name}=O]"
                print(f"  G{game_no:3d} {side_info:<28} -> {w_str}")
                print(f"       Reason: {note}")

                # Running score after this matchup game
                ga = wins[a_name] + draws[a_name]*0.5
                gb = wins[b_name] + draws[b_name]*0.5
                print(f"       Cumul pts: {a_name} {pts[a_name]}  {b_name} {pts[b_name]}", flush=True)

    # ── Final standings ────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  FINAL STANDINGS")
    print(SEP2)
    print(f"  {'Agent':<25} {'Pts':>4} {'W':>4} {'D':>4} {'L':>4}  {'Win%':>6}")
    print(SEP2)

    ranked = sorted(AGENT_NAMES, key=lambda n: (pts[n], wins[n]), reverse=True)
    for rank, name in enumerate(ranked, 1):
        total = wins[name] + draws[name] + losses[name]
        wp = 100 * wins[name] / total if total > 0 else 0
        print(f"  {rank}. {AGENTS[name]['label']:<22} {pts[name]:>4} {wins[name]:>4} {draws[name]:>4} {losses[name]:>4}  {wp:>5.1f}%")

    # ── Head-to-head matrix ────────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print("  HEAD-TO-HEAD  (row won against column)")
    print(SEP2)
    col_w = 10
    header = f"  {'':20}" + "".join(f"{AGENTS[n]['label'][:col_w]:>{col_w}}" for n in AGENT_NAMES)
    print(header)
    for a in AGENT_NAMES:
        row = f"  {AGENTS[a]['label']:<20}"
        for b in AGENT_NAMES:
            if a == b:
                row += f"{'---':>{col_w}}"
            else:
                row += f"{h2h[a][b]:>{col_w}}"
        print(row)

    # ── Loss reason breakdown ──────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print("  LOSS REASON BREAKDOWN PER AGENT")
    print(SEP2)

    reason_labels = {
        'vi_pham_mo':   'Violated mo rule',
        'tle':          'Time limit exceeded',
        'crash':        'Exception/crash',
        'illegal_move': 'Illegal move',
        'returned_none':'Returned None',
        '100_move_limit':'100-move limit (lost by count)',
        'other':        'Other',
    }

    for name in AGENT_NAMES:
        total_losses = losses[name]
        print(f"\n  {AGENTS[name]['label']}  (total losses: {total_losses})")
        if total_losses == 0:
            print(f"    No losses!")
        else:
            for reason, label in reason_labels.items():
                cnt = loss_reasons[name].get(reason, 0)
                if cnt > 0:
                    pct = 100 * cnt / total_losses
                    print(f"    {label:<35}: {cnt:>3}  ({pct:.1f}%)")

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  SUMMARY")
    print(SEP2)
    champion = ranked[0]
    print(f"  Champion : {AGENTS[champion]['label']}  ({pts[champion]} pts / {wins[champion]} wins)")
    print(f"  Total    : {total_games} games played")

    draws_total = sum(1 for r in results if r.winner is None)
    if draws_total:
        print(f"  Draws    : {draws_total}")

    # Top loss reason for each non-champion
    for name in ranked[1:]:
        if losses[name] > 0:
            top_reason = loss_reasons[name].most_common(1)[0]
            print(f"  {AGENTS[name]['label']:<25}: main weakness = {reason_labels.get(top_reason[0], top_reason[0])} ({top_reason[1]}x)")
    print(SEP)

    return results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-side', type=int, default=20,
                        help='Games per side per pair (default 20 => 120 total)')
    args = parser.parse_args()
    run_tournament(games_per_side=args.per_side)
